use super::*;

/// MLA head-fusion factor for a PREFILL packet. The decode `glm_gf` returns 8 above its crossover
/// AND the decode interpreter now runs it, but `exec_flash_mla_prefill` (runtime/amd/interp.hip)
/// still instantiates the prefill wrapper at GF 2 and 4 ONLY — `if (gf == 2) … else <4>` — so
/// baking 8 into i[7] would not select a GF=8 body, it would silently run GF=4 under a packet that
/// claims otherwise. Emit what the object actually has. **The decode and prefill twins diverged
/// deliberately when the decode GF=8 arm landed**, for two independent reasons: the prefill bucket
/// is at 256 VGPR / occ 2 / spill 2 with no headroom for a third instantiation, and prefill pins
/// `nsplit = 1` and gets its parallelism from `n_tok`, so raising GF there halves the work-item
/// count with no split axis to win it back. If a prefill GF=8 arm is ever added, this clamp and
/// that `if` are the two places that have to move together.
///
/// The second clamp is `nh_l`: the kernel computes `n_grp = n_head / GF` and its work-item count is
/// `n_batch*n_tok*n_grp*nsplit`, so a GF larger than this rank's head count makes `n_grp == 0` and
/// the flash silently does NOTHING. That is reachable — it is the per-rank-head-count rule the
/// `glm_nsplit` header records, one level up: at tp=8 a 64-head model has nh_l=8, at tp=16 it has 4.
///
/// And as on the decode twin, `nh_l >= 4` is the divide-to-zero guard, NOT a guarantee that GF=4
/// partitions the shard. `nh_l = 6` (Kimi-K3 at tp16) satisfies it and drops heads 4 and 5. See
/// [`glm_gf`]'s header for the full argument; the predicate here is divisibility for the same
/// reason, and it is byte-identical on every power-of-two `nh_l` in the tree.
/// Workgroup list for the T-row norm/residual packets of a PREFILL bucket.
///
/// Decode keeps `spine_cus` (one workgroup) because its bodies are ~µs and widening a producer
/// makes the consumer wait on a max over k stragglers (knob-contract §6b-i). Prefill is the
/// opposite regime, measured on the 2026-08-07 T=2048 trace: the b=1 RmsNorm/Residual packets are
/// 2.5–3.3 ms EACH while 303 CUs idle — 17.8 of every 24.4 ms layer span, 73% of TTFT. Both
/// kernels stride their work by `nblk` (`d_rmsnorm` rows, `d_residual` elements), each row still
/// reduces inside one workgroup, so any width is BIT-IDENTICAL. `rows` caps the norm width at one
/// workgroup per row (the 128-row bucket cannot fill 304). `PLOW_GLM_PF_WIDE=0` restores the
/// single-workgroup emit for A/B.
pub(super) fn pf_wide_cus(n_cu: u32, rows: u32) -> Vec<u32> {
    if rows <= 1 || !emit_config::active().glm_pf_wide {
        vec![0u32]
    } else {
        (0..n_cu.min(rows)).collect()
    }
}

/// Band count for a prefill TP seam (`PLOW_GLM_XR_BAND=K`, 2..=8; unset/1 = the unbanded
/// emit, byte-identical to before the knob existed).
///
/// K row-bands pipeline the TP data movement against the producer: band 0's two-shot starts
/// its fabric transfer as soon as band 0's producer rows are done, while bands 1..K-1 still
/// compute — see `emit_xreduce_twoshot_band`. The floor (`t/K >= 512`) keeps a band's GEMM
/// from under-filling 304 CUs into oblivion; small buckets emit unbanded.
/// PLOW_GLM_XR_RES=1: fold the post-collective Residual into the two-shot's all-gather
/// (`emit_xreduce_twoshot_band`'s `res` operands). Deletes one packet and a full [T,H]
/// round trip per TP seam; bit-identical to the split emit (the gathered value is already
/// bf16 and the add order is d_residual's). Default off.
pub(super) fn xr_res_fold() -> bool {
    emit_config::active().glm_xr_res
}

/// `PLOW_GLM_PF_SMALL_CUS`: workgroup cap for a plain prefill bucket below [`GLM_SP_MIN_ROWS`].
/// Measured on GLM-5.3 TP8 gfx942: 64 is best at 128 rows, 128 at 512 (64 regresses 512 by 11%).
pub(super) fn glm_pf_small_cus(t: u32) -> Option<u32> {
    let v = emit_config::active().glm_pf_small_cus.as_deref()?;
    (t < GLM_SP_MIN_ROWS).then(|| match v {
        "auto" => (t / 4).max(64),
        _ => v.parse().unwrap_or_else(|_| {
            panic!("PLOW_GLM_PF_SMALL_CUS must be `auto` or a workgroup count, got {v:?}")
        }),
    })
}

/// Smallest prefill bucket the sequence-parallel seams cover (the 2048 and 8192 rungs). The
/// small rungs run on their own objects and carry little seam work.
pub(super) const GLM_SP_MIN_ROWS: u32 = 2048;

/// `PLOW_GLM_SEQ_PAR`: this prefill program's TP seams are sequence-parallel. Between seams the
/// residual stream is valid only on this rank's `t/tp` row band, so every seam of a program —
/// layer input norm, attention, FFN, final norm — must take the same answer; all of them derive
/// it from these inputs alone.
///
/// A token-batch body takes its bucket's seams: every seam op is row-local between the
/// reduce-scatter and the all-gather, so rows of different requests and the leading decode band
/// (rank 0's row band) need nothing special. Without them the 8192 body ran full-width two-shots
/// and served +114 ms per middle chunk against the seams prefill program (tier 4, tb-t4). The
/// GLM-5.3 packed siblings (KDA hybrid, `softmax_layers` non-empty) take them for the same
/// reason. A seam norm's rows are band-local, so the loader keeps it off the packed-norm object
/// and gives its segment no span table or parked mask (`derive_packed_plain_segments`): it
/// norms every band row, parked ones included.
/// Other packed siblings without a band keep the two-shot seams.
pub(super) fn glm_sp(c: &GlmCfg, n: &GlmTn, b: &Builder, t: u32) -> bool {
    n.h2_tp != TENSOR_NONE
        && t >= GLM_SP_MIN_ROWS
        && t % c.tp == 0
        && (!b.packed_prefill_segments()
            || b.token_batch_band().is_some()
            || !c.softmax_layers.is_empty())
}

/// Rank-relative band view `<base>@band<t>`: rows `[rank*t/tp, (rank+1)*t/tp)` of a `[t][row]`
/// tensor, bound by the host at `base + rank * bytes`. Declared once per program and bucket.
pub(super) fn glm_band(b: &mut Builder, base: u32, t: u32, tp: u32, row_bytes: u64) -> u32 {
    glm_band_as(b, base, t, tp, row_bytes, "")
}

/// [`glm_band`] under its own name, for a second row width over the same base (the host binds
/// every `<base>@band...` view at `base + rank * bytes`).
pub(super) fn glm_band_as(
    b: &mut Builder,
    base: u32,
    t: u32,
    tp: u32,
    row_bytes: u64,
    tag: &str,
) -> u32 {
    let name = format!("{}@band{t}{tag}", b.tensor_name(base));
    match (0..b.n_tensors() as u32).find(|&h| b.tensor_name(h) == name) {
        Some(h) => h,
        None => b.tensor(&name, (t / tp) as u64 * row_bytes),
    }
}

/// Band half of a sequence-parallel seam: `out = resid + reduced` on this rank's rows, where
/// `reduced` is the reduce-scatter's in-place band of peer slot `slot`.
#[allow(clippy::too_many_arguments)]
pub(super) fn glm_sp_residual(
    b: &mut Builder,
    t: u32,
    tp: u32,
    h: u32,
    out: u32,
    resid: u32,
    slot: u32,
    deps: &[u32],
) -> u32 {
    let rowb = h as u64 * 2;
    let o = glm_band(b, out, t, tp, rowb);
    let r = glm_band(b, resid, t, tp, rowb);
    let s = glm_band(b, slot, t, tp, rowb);
    let e = t / tp * h;
    b.emit(DevOp::Residual, pf_wide_cus(b.n_cu(), e), deps, |d| {
        d.t[0] = o;
        d.t[1] = r;
        d.t[2] = s;
        d.i[0] = e;
        d.f[0] = 1.0;
    })
}

/// PLOW_GLM_FUSE_SEAM_RN: [`glm_sp_residual`] and the band RMSNorm of [`glm_sp_norm_gather`] as one
/// `AddNorm` in band mode (i2 = 1): `out` = f2bf(resid + slot) on the band, normed into peer slot 3.
#[allow(clippy::too_many_arguments)]
pub(super) fn glm_sp_residual_norm(
    b: &mut Builder,
    n: &GlmTn,
    t: u32,
    tp: u32,
    h: u32,
    eps: f32,
    out: u32,
    resid: u32,
    slot: u32,
    weight: u32,
    deps: &[u32],
) -> u32 {
    let rowb = h as u64 * 2;
    let o = glm_band(b, out, t, tp, rowb);
    let r = glm_band(b, resid, t, tp, rowb);
    let s = glm_band(b, slot, t, tp, rowb);
    let hb = glm_band(b, n.h2_tp, t, tp, rowb);
    let rows = t / tp;
    b.emit(DevOp::AddNorm, pf_wide_cus(b.n_cu(), rows), deps, |d| {
        d.t[0] = hb;
        d.t[1] = o;
        d.t[2] = r;
        d.t[3] = s;
        d.t[4] = weight;
        d.i[0] = rows;
        d.i[1] = h;
        d.i[2] = 1;
        d.f[0] = eps;
    })
}

/// RMSNorm this rank's band of `x` into its band of peer slot 3, then all-gather the normed rows
/// into `out` on every rank.
#[allow(clippy::too_many_arguments)]
pub(super) fn glm_sp_norm_gather(
    b: &mut Builder,
    n: &GlmTn,
    t: u32,
    tp: u32,
    h: u32,
    eps: f32,
    out: u32,
    x: u32,
    weight: u32,
    deps: &[u32],
    xgate: &mut u32,
    xr_cus: &[u32],
) -> u32 {
    let rowb = h as u64 * 2;
    let xb = glm_band(b, x, t, tp, rowb);
    let hb = glm_band(b, n.h2_tp, t, tp, rowb);
    let rows = t / tp;
    let c_n = b.emit(DevOp::RmsNorm, pf_wide_cus(b.n_cu(), rows), deps, |d| {
        d.t[0] = hb;
        d.t[1] = xb;
        d.t[2] = weight;
        d.i[0] = rows;
        d.i[1] = h;
        d.f[0] = eps;
    });
    crate::emit_xall_gather(b, xgate, xr_cus, &[c_n], &[(out, t * h, 3 * n.slot_b)], tp)
}

/// The band norm behind a [`glm_sp_norm_gather`] result: it is the op emitted just before the gather.
pub(super) fn glm_sp_gather_norm(gather: u32) -> u32 {
    gather - 1
}

/// Causal KV-split factor for the V2 MLA prefill flash (`PLOW_GLM_PF_NS=k`, 2..=8; unset/1 =
/// the un-split emit, byte-identical to before the knob existed).
///
/// Splits each (q-tile, head) work item into k near-equal shares of ITS OWN causal range, so
/// the item count multiplies and the tail-round quantization dissolves (measured @8k: 1024
/// items on 304 CUs = 3.37 rounds, 34% of the machine idle inside the flash packet). Dense V2
/// arm only — the emitter keeps it off the sparse and fp8-KV arms, sizes `opart`/`mlpart` by
/// it, and the blob grows a `PLOW_MLA_PF_NS` requires (old objects refuse; serving without
/// PLOW_MLA_PF_V2 routing refuses at load rather than degrading onto the 8-wave kernel).
pub(super) fn glm_pf_ns() -> u32 {
    let k = emit_config::active().glm_pf_ns.unwrap_or(1);
    if (2..=8).contains(&k) {
        k
    } else {
        1
    }
}

/// Per-band collective WIDTH for a banded prefill TP seam (`PLOW_GLM_XR_BAND_CUS=c`,
/// 1..=n_cu; unset = the full `xr_cus` set, i.e. today's banded emit byte-for-byte).
///
/// THIS IS WHAT MAKES BANDING A PIPELINE INSTEAD OF K SERIAL BARRIERS. A packet's workgroup
/// count IS its `cus` list length (`devbuild::Builder::emit` → `inst.blocks`), the global
/// queue hands packets out on ONE monotonic cursor, and a two-shot's `gate_ag` blocks every
/// participating workgroup until `nranks*nblk` arrivals. So a band collective emitted on all
/// 304 CUs consumes the whole grid: no workgroup is left to claim the NEXT band's producer,
/// and K bands cost K full-grid cross-GPU barriers back to back — measured +3-8% TTFT, which
/// is why the band axis shipped default-off. Emitting the band collective on a PREFIX of
/// `xr_cus` leaves `304 - c` workgroups free to walk past it in the stream and claim band
/// i+1's GEMM/combine, which is the overlap the whole construction is for.
///
/// It also makes the K EXTRA BARRIERS affordable, which is the half that actually moved the
/// number. One rendezvous PAIR costs 13.6 + 0.0227*nblk us (measured, probes/xrwg.hip): 82.7
/// us at nblk=304 but 65 us at 112 — so K=4 bands at the shipped full width spend 331 us of
/// barrier per seam where the unbanded seam spends 82, i.e. ~52 ms per 8k prefill chunk of
/// pure added synchronisation. At c=112 the four barriers cost LESS than the one they replace.
/// (The same prefix on the UNBANDED seam is the existing `PLOW_XR_CUS` knob.)
///
/// MEASURED, and this knob exists to RECORD A NULL, not to ship one. Interleaved served A/B,
/// control round-to-round spread 0.2-0.5%, TTFT vs the unbanded control:
///   band4, no subset  +7.9% @4k / +4.6% @8k        (what shipped default-off)
///   band4, c=112      +1.2% / +0.7% / +1.0% @16k
///   band4, c=76       +1.7% / +1.2% / +1.5%
/// The subset removes 85% of the penalty and does not cross zero. The overlap it enables is
/// REAL — the trace shows band i+1's o_proj starting 500+ us INSIDE band i's collective — but
/// on a SATURATED grid "overlap" is a static partition of the same CUs, and the producer pays
/// 1:1 for what the collective gains: the banded o_proj chain goes 643 -> 1407 us while the
/// collective chain goes 1063 -> 1996. Do not re-commission this lever; see
/// perf-data/plow-gfx942/glm52-band-pipeline-cusubset.md.
///
/// Bit-identical at every width: `d_xreduce_twoshot_mega` gives each element to exactly one
/// thread and sums `r = 0..nranks-1` in order, so only the element→workgroup partition moves.
/// `PLOW_XR_CUS` applied to a CU set: a PREFIX of `all`, or `all` when the knob is unset.
///
/// The decode program has honoured this since the TP8 NUMA-crossing lever; the
/// PREFILL program did not — it hardcoded `pall`, so every prefill two-shot ran on
/// all 304 CUs and the knob was silently decode-only. That is not a tuning oversight, it is
/// the whole cost: the two-shot is FABRIC bound, and 304 workgroups x 512 threads
/// OVERSUBSCRIBE the fabric badly. Measured on this box with the shipped kernel at the @8k
/// GLM-5.2 shape (n = 8192*6144 bf16 = 100.7 MB partial, probe in
/// perf-data/plow-gfx942/glm52-band-pipeline-cusubset.md):
///
///   nblk  304    256    224    192    176    152    128     96     76     38
///   us   1279    974    918    873    873    863    894    992   1133   2028
///
/// A broad optimum at 152-192 and the shipped 304 is 48% past it. Note the earlier stagger
/// report's "233 GB/s ceiling" was probed at 304 WGs x 256 THREADS = 77,824 threads; the
/// kernel runs 512 threads/WG, so at 304 workgroups it is at 155,648 and on the far side of
/// the peak. The controlling variable is threads in flight, and the only handle the emitter
/// has on it is the workgroup count.
///
/// AND THE ISOLATED PROBE OVERSTATES IT — do not re-derive this lever from the
/// microbenchmark alone. IN SITU (trace @8k, same objects, same layer) the collective's
/// wall time is FLAT between 152 and 304: 1063/1167 us at nblk=304 vs 1115/1120 at 152,
/// while its CU-time halves (634,275 -> 362,762 CU-us per layer). Inside the megakernel the
/// two-shot is already saturated at 152 workgroups, so narrowing it frees half the machine
/// for free -- and the freed half has nothing to do, because the only packet after the
/// collective is the Residual that depends on it. Served A/B is accordingly a NULL
/// (-0.9% @4k, +0.2% @8k, +0.5% @16k against a 0.2-0.5% control spread). Kept because it is
/// correct, cheap, and halves the collective's CU-time; not adopted into the emit recipe.
///
/// Bit-identical at every width: `d_xreduce_twoshot_mega` (and `d_xreduce`) give each element
/// to exactly one thread and sum `r = 0..nranks-1` in order, so only the element->workgroup
/// partition moves. Decode is unaffected above 12: its one-shot message is `hidden` = 6144
/// elements and `emit_xreduce_gather` already saturates it at `ceil(6144/512)` = 12
/// workgroups, so any cap >= 12 leaves the decode packets byte-identical.
pub(super) fn xr_cus_capped(n_cu: u32, all: &[u32]) -> Vec<u32> {
    match emit_config::active().xr_cus {
        Some(k) if k > 0 && k < n_cu => (0..k).collect(),
        _ => all.to_vec(),
    }
}

pub(super) fn xr_band_cus(xr_cus: &[u32]) -> Vec<u32> {
    match emit_config::active().glm_xr_band_cus {
        Some(c) if c > 0 && (c as usize) < xr_cus.len() => xr_cus[..c as usize].to_vec(),
        _ => xr_cus.to_vec(),
    }
}

pub(super) fn xr_band_k(t: u32) -> u32 {
    let k = emit_config::active().glm_xr_band.unwrap_or(1);
    if (2..=8).contains(&k) && t % k == 0 && t / k >= 512 {
        k
    } else {
        1
    }
}

/// `PLOW_MOE_PF_DET=1`: FUSE the grouped MoE prefill's ops 86 -> 87 deterministically. Op 86
/// stops scattering `part[T*k, H]` and accumulates `rint(gate * value * 2^32)` into a `[T, H]`
/// **f64** accumulator (the head of the same `act.part` allocation) with a device-scope f64
/// atomic; every partial sum is an integer below 2^53, hence exact, hence INDEPENDENT of the
/// order the k workgroups arrive in. Op 83 zeroes the accumulator as a prologue and op 87 reads
/// one contiguous stream with `k = 1` and scales by 2^-32. Requires a power-of-two top-k
/// (`tok = pidx >> log2(k)`) and an object built with `-DPLOW_MOE_PF_DET=1`
/// (`plow_moe_pf_det_arm`). See op_moe.h's header and
/// perf-data/plow-gfx942/glm52-moe-deterministic-writer.md.
pub(super) fn moe_pf_det() -> bool {
    emit_config::active().moe_pf_det
}

/// Whether the fused 86 -> 87 decomposition is in force. ONE function because the `act.part`
/// SIZE and the packet FIELDS are two halves of the same decision: a sizing that disagreed with
/// the kernel arm is a silent k-fold heap overrun. `k` must be a power of two
/// (`tok = pidx >> log2(k)`) and at most 16 (the f64 exact-integer bound, op_moe.h
/// MPF_DET_SCALE).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MoePfFuse {
    None,
    Det,
}
pub(crate) fn moe_pf_fuse(tk: u32) -> MoePfFuse {
    if moe_pf_det() && tk != 0 && tk.is_power_of_two() && tk <= 16 {
        MoePfFuse::Det
    } else {
        MoePfFuse::None
    }
}

pub(super) fn glm_gf_prefill(ctx: u32, nh_l: u32) -> u32 {
    let gf = if nh_l % 4 == 0 && ctx > GLM_GF_CROSSOVER {
        4
    } else {
        2
    };
    require_gf_divides(gf, nh_l, "prefill");
    gf
}

pub(super) fn glm_prefill_projection_op(
    c: &GlmCfg,
    rows: u32,
    n: u32,
    k: u32,
    n_cu: u32,
    quant: kernelcaps::QuantScheme,
) -> DevOp {
    // Prefill objects already carry MM1 GEMV; larger rows need a different compiled width.
    if crate::emit_is_amd()
        && c.tp == 8
        && c.hidden == 6144
        && n_cu == 304
        && rows == 1
        && quant == kernelcaps::QuantScheme::None
        && matches!(
            (n, k),
            (2048, 6144)
                | (512, 6144)
                | (64, 6144)
                | (4096, 2048)
                | (512, 2048)
                | (6144, 2048)
                | (256, 6144)
        )
    {
        return DevOp::Gemv;
    }
    pick_tile(rows, n, k, n_cu, quant)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm_lt_gemm(
    b: &mut Builder,
    c: &GlmCfg,
    out: u32,
    x: u32,
    weight: u32,
    t: u32,
    nn: u32,
    k: u32,
    deps: &[u32],
) -> Option<u32> {
    if !emit_config::active().glm_gemm_lt()
        || t < 2048
        || !matches!((nn, k), (2048, 6144) | (512, 6144) | (4096, 2048))
    {
        return None;
    }
    assert!(
        c.tp == 8 && c.hidden == 6144 && b.n_cu() == 304 && t <= 8192,
        "PLOW_GLM_GEMM_LT requires gfx942 TP8 GLM prefill"
    );
    let counter = b.emit(DevOp::GemmLtPf, vec![0], deps, |d| {
        d.t[0] = out;
        d.t[1] = x;
        d.t[2] = weight;
        d.i[0] = t;
        d.i[1] = nn;
        d.i[2] = k;
    });
    b.isolate(counter);
    Some(counter)
}

/// `PLOW_GLM53_GEMM_LT`: one GLM-5.3-Flash gfx950 prefill projection on the pinned hipBLASLt
/// object (`GemmLtPf` mode 4), alone in its segment. The six shapes are distinct per rank, so the
/// shape names the projection.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_glm53_lt_gemm(
    b: &mut Builder,
    out: u32,
    x: u32,
    weight: u32,
    t: u32,
    nn: u32,
    k: u32,
    deps: &[u32],
) -> Option<u32> {
    let ec = emit_config::active();
    let spec = ec.glm53_gemm_lt.as_deref()?;
    let name = match (nn, k) {
        (1536, 4096) => "q_a",
        (512, 4096) => "kv_a",
        (4096, 1536) => "q_absorb",
        (4096, 2048) => "mla_o",
        (4096, 1024) => "kda_o",
        (1024, 128) => "kda_gb",
        _ => return None,
    };
    if t < ec.glm53_gemm_lt_min_rows
        || t > ec.glm53_gemm_lt_max_rows.min(8192)
        || !crate::emit_is_amd()
        || crate::amd_target::active().1 != hwspec::IsaLevel::Gfx950
        || !spec.split(',').any(|s| s.trim() == name)
    {
        return None;
    }
    let counter = b.emit(DevOp::GemmLtPf, vec![0], deps, |d| {
        d.t[0] = out;
        d.t[1] = x;
        d.t[2] = weight;
        d.i[0] = t;
        d.i[1] = nn;
        d.i[2] = k;
        d.i[3] = 4;
    });
    b.isolate(counter);
    Some(counter)
}

/// `PLOW_GLM53_GEMM_LT_DEC`: whether a `rows`-row decode rung routes any projection.
pub(crate) fn glm53_lt_dec_rung(rows: u32) -> bool {
    let ec = emit_config::active();
    ec.glm53_gemm_lt_dec.is_some()
        && crate::emit_is_amd()
        && crate::amd_target::active().1 == hwspec::IsaLevel::Gfx950
        && ec
            .glm53_gemm_lt_dec_rungs
            .split(',')
            .any(|r| r.trim().parse() == Ok(rows))
}

pub(crate) fn glm53_lt_dec_routes(rows: u32, nn: u32, k: u32) -> bool {
    let name = match (nn, k) {
        (1536, 4096) => "q_a",
        (512, 4096) => "kv_a",
        (4096, 1536) => "q_absorb",
        (4096, 2048) => "mla_o",
        (4096, 1024) => "kda_o",
        (1024, 4096) => "kda_qkv",
        (128, 4096) => "kda_gfa",
        (1024, 128) => "kda_gb",
        (8, 4096) => "kda_b",
        (19360, 4096) => "lm_head",
        _ => return false,
    };
    glm53_lt_dec_rung(rows)
        && emit_config::active()
            .glm53_gemm_lt_dec
            .as_deref()
            .is_some_and(|s| s.split(',').any(|s| s.trim() == name))
}

/// One `PLOW_GLM53_GEMM_LT_DEC` decode projection (`GemmLtPf` mode 4 at the rung's rows), alone
/// in its segment.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_glm53_lt_dec(
    b: &mut Builder,
    out: u32,
    x: u32,
    weight: u32,
    rows: u32,
    nn: u32,
    k: u32,
    deps: &[u32],
) -> Option<u32> {
    if !glm53_lt_dec_routes(rows, nn, k) {
        return None;
    }
    let counter = b.emit(DevOp::GemmLtPf, vec![0], deps, |d| {
        d.t[0] = out;
        d.t[1] = x;
        d.t[2] = weight;
        d.i[0] = rows;
        d.i[1] = nn;
        d.i[2] = k;
        d.i[3] = 4;
    });
    b.isolate(counter);
    Some(counter)
}

/// `PLOW_GLM_GEMM_LT_PF_EXT`: prefill GEMMs `PLOW_GLM_GEMM_LT` leaves on interpreter tiles that
/// take the same pinned hipBLASLt route. Each becomes its own native segment, so every group
/// trades its tile for up to two segment boundaries.
#[derive(Clone, Copy, Default)]
pub(super) struct GlmLtExt {
    pub(super) o_proj: bool,
    pub(super) shared: bool,
    pub(super) router: bool,
    pub(super) band: bool,
}

impl GlmLtExt {
    /// The groups a `t`-row prefill bucket takes: the parent route's rows only.
    pub(super) fn at(self, t: u32) -> Self {
        if (2048..=8192).contains(&t) {
            self
        } else {
            Self::default()
        }
    }
}

pub(super) fn glm_lt_pf_ext() -> GlmLtExt {
    let cfg = emit_config::active();
    let mut set = GlmLtExt::default();
    let spec = cfg.glm_gemm_lt_pf_ext_spec();
    for name in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match name {
            "1" | "true" => {
                set = GlmLtExt {
                    o_proj: true,
                    shared: true,
                    router: true,
                    band: true,
                }
            }
            "0" | "false" => {}
            "o_proj" => set.o_proj = true,
            "shared" => set.shared = true,
            "router" => set.router = true,
            "band" => set.band = true,
            other => panic!(
                "PLOW_GLM_GEMM_LT_PF_EXT: unknown group {other:?} (o_proj, shared, router, band)"
            ),
        }
    }
    if cfg.glm_gemm_lt() {
        set
    } else {
        GlmLtExt::default()
    }
}

/// One `PLOW_GLM_GEMM_LT_PF_EXT` projection, alone in its segment. `rows` is the bucket's `t`
/// (`i3 = 0`, rebased by the host to the chunk's rows) or the sequence-parallel band `t / tp`
/// (`i3 = 2`, fixed: the host never shrinks a band view).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm_lt_ext(
    b: &mut Builder,
    c: &GlmCfg,
    out: u32,
    x: u32,
    weight: u32,
    t: u32,
    rows: u32,
    [nn, k]: [u32; 2],
    deps: &[u32],
) -> u32 {
    let band = rows != t;
    assert!(
        c.tp == 8
            && c.hidden == 6144
            && b.n_cu() == 304
            && (2048..=8192).contains(&t)
            && (!band || (rows * c.tp == t && matches!(rows, 256 | 1024))),
        "PLOW_GLM_GEMM_LT_PF_EXT requires gfx942 TP8 GLM prefill (band rows 256 or 1024)"
    );
    let pinned = if band {
        matches!((nn, k), (2048 | 512 | 256 | 128 | 64 | 32, 6144))
            || (rows == 1024 && matches!((nn, k), (32768 | 4096, 2048) | (6144, 16384)))
    } else {
        matches!((nn, k), (6144, 2048) | (256, 6144) | (6144, 256))
    };
    assert!(
        pinned,
        "PLOW_GLM_GEMM_LT_PF_EXT has no pinned kernel for {rows}x{nn}x{k}"
    );
    let counter = b.emit(DevOp::GemmLtPf, vec![0], deps, |d| {
        d.t[0] = out;
        d.t[1] = x;
        d.t[2] = weight;
        d.i[0] = rows;
        d.i[1] = nn;
        d.i[2] = k;
        d.i[3] = if band { 2 } else { 0 };
    });
    b.isolate(counter);
    counter
}

/// `PLOW_GLM_GEMM_BLK`: one projection on the native block-scale FP8 route, alone in its
/// segment. `quantize` makes this instruction quantize `x` into the shared FP8 scratch first;
/// without it the instruction reads what the previous quantizing instruction wrote from the
/// same `x`, so the caller must order the two. `None` (the bf16 arm) when the projection is
/// not selected or the bucket is outside the route's rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm_blk_gemm(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    out: u32,
    x: u32,
    [weight, scale]: [u32; 2],
    t: u32,
    [nn, k]: [u32; 2],
    quantize: bool,
    deps: &[u32],
) -> Option<u32> {
    if weight == TENSOR_NONE || !(2048..=8192).contains(&t) {
        return None;
    }
    assert!(
        c.tp == 8 && c.hidden == 6144 && b.n_cu() == 304 && scale != TENSOR_NONE,
        "PLOW_GLM_GEMM_BLK requires gfx942 TP8 GLM prefill"
    );
    let counter = b.emit(DevOp::GemmBlkPf, vec![0], deps, |d| {
        d.t[0] = out;
        d.t[1] = x;
        d.t[2] = weight;
        d.t[3] = scale;
        d.t[4] = n.blk_xq;
        d.t[5] = n.blk_xs;
        d.t[6] = n.blk_bias;
        d.i[0] = t;
        d.i[1] = nn;
        d.i[2] = k;
        d.i[3] = u32::from(quantize);
    });
    b.isolate(counter);
    Some(counter)
}

/// Emit the MLA attention sub-block for a PREFILL bucket of `t` query rows: the T-row twin of
/// [`emit_glm_mla`]. Writes `n.xn2` (what the FFN would consume) and returns its completion dep.
///
/// ## Why this is a twin and not a `Mode` flag on the decode emitter
///
/// The two streams share no ops. Decode's shape is what earns it `GemvQkv` (fusions A and G:
/// three, then two, projections that share an activation collapse into one packet) and the whole
/// `Gemv*` family; NEITHER has a GEMM counterpart in the ISA, so at T rows every one of those emits
/// splits back into separate tiled GEMMs. Threading a mode through would have produced a function
/// whose every branch is taken by exactly one caller, and would have put the decode path — which is
/// op-for-op pinned to a validated gfx950 result by `glm_block_matches_reference_*` — one editing
/// mistake away from moving. The dense path's `Mode` enum earns its keep because prefill and decode
/// there genuinely share a spine; here they do not.
///
/// ## What this does NOT emit: the FFN
///
/// This ends at the post-attention norm, and that is a KERNEL gap, not an oversight. Every FFN op
/// this family uses takes ONE activation row:
///
///   * `d_moe_expert_glu_fp8_blk` / `d_moe_group_glu_fp8_blk` / `d_moe_expert_glu` / `d_moe_combine`
///     and `d_dense_glu_fp8_blk` (runtime/amd/op_moe.h) all take a single `const bf16* x`. The
///     GROUPED op is the near miss: pass `k' = T*top_k` and its `slot`-major `fu`/`part` indexing is
///     already the [T][k][…] layout — only the activation base, fixed at `x` for every slot instead
///     of `x + (slot/k)*H`, is single-row.
///   * There is no block-fp8 GEMM opcode at all: 8/14/15/20 are bf16 and 33-36 carry a PER-CHANNEL
///     fp8 scale, not DeepSeek's [128,128] `weight_scale_inv` grid, so the dense (first_k_dense) FFN
///     and the routed experts have no tiled arm to lower to either.
///   * The routed-expert weights are not declared tensors — the loader fills
///     `expert_weight_table`/`expert_scale_table` with device pointers — so an emitter cannot route
///     around the missing kernel by addressing them from a GEMM.
///
/// The dense-GQA path already takes exactly this position for the same reason, one line:
/// `if c.moe && !moe_pf { break; }` — a MoE model gets a decode-only blob unless grouped-MoE prefill
/// kernels exist. The difference here is that the ATTENTION half has kernels (`FLASH_MLA_PREFILL`,
/// `MLA_MERGE_FOLD`, built into `interp_prefill_mla`), and that half is the one whose absence meant
/// these models could not prefill through their own attention at all.
#[allow(clippy::too_many_arguments)]
/// Emit the DSA SPARSE-PREFILL selection chain for one 'full' indexer layer: the T-row indexer
/// projections + RoPE, the per-query score (117), the per-row exact top-k (118), and the
/// per-64-query-tile union table (119). Returns the union's completion dep — what the gathered
/// flash gates on.
///
/// The projections are the DECODE chain's, at T rows instead of one:
///   q_idx = interleaved_rope(reshape_HIxDI(wq_b @ q_lat))     [T][HI*DI]
///   k_idx = interleaved_rope(k_norm(wk @ xn))                 [T][DI], written at the chunk base
///   w     = weights_proj @ xn                                 [T][HI]
/// `wq_b`/`wk`/`weights_proj` are all DECLARED bf16, so all three take the plain tiled GEMM. A
/// block-fp8 checkpoint (GLM-5.3-FP8) stores `wq_b` and `wk` as F8_E4M3 with a `weight_scale_inv`
/// grid, and the loader upcasts them at bind (`plowrt::asset::dsa_indexer`); see the field doc
/// comments on `GlmLW::iwqb`/`iwk`.
///
/// KEY CACHE. The scorer reads the indexer keys for the WHOLE context `[0, kv_len)`, of which this
/// chunk contributes rows `[q_pos0, q_pos0 + t)` — the same append discipline `kv.{l}.kidx` already
/// has on the decode path, which is why the k_idx rope writes straight into that cache (`out_row0`
/// = the chunk base, patched per chunk by the host exactly as `ckv`/`krot` are). `kidx_pf` is the
/// pre-rope staging only.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm_dsa_prefill_select(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    w: &GlmLW,
    slot: usize,
    ctx: u32,
    t: u32,
    all: &[u32],
    pre: &[u32],
    xgate: &mut u32,
    xr_cus: &[u32],
    select: bool,
    // `PLOW_GLM_SEQ_PAR_PROJ`: `kidx_pf` (and `widx_pf` under `select`) were projected on the
    // band and all-gathered by this packet; the T-row projections from `xn` are not emitted.
    gathered: Option<u32>,
    query_quant: Option<u32>,
) -> u32 {
    let native_fp8 = emit_config::active().glm_indexer_fp8;
    assert!(
        !native_fp8
            || (!b.packed_prefill_segments()
                && !b.rowsplit_attn()
                && matches!(t, 128 | 512 | 1024 | 2048 | 4096 | 8192)),
        "native FP8 indexer prefill topology/rung"
    );
    assert!(gathered.is_none() || c.index_kpool == 1);
    let (hi, di, h, ql) = (c.index_heads, c.index_dim, c.hidden, c.q_lora);
    let itk = c.index_topk.min(ctx);
    let n_cu = b.n_cu();
    // Both weights are dequantized at bind. vLLM 0.29 retains FP8 for wq_b;
    // matching its BF16 wk path does not establish precision parity for q.
    let bf16_gemm =
        |b: &mut Builder, out: u32, x: u32, wt: u32, nn: u32, k: u32, deps: &[u32]| -> u32 {
            if let Some(counter) = emit_glm_lt_gemm(b, c, out, x, wt, t, nn, k, deps) {
                return counter;
            }
            let op = pick_tile(t, nn, k, n_cu, kernelcaps::QuantScheme::None);
            b.emit(op, all.to_vec(), deps, |d| {
                d.t[0] = out;
                d.t[1] = x;
                d.t[2] = wt;
                d.i[0] = t;
                d.i[1] = nn;
                d.i[2] = k;
            })
        };
    // PLOW_GLM_DSA_PF_SHARD: the query side (projection, rope, weights, quant, score, top-k) runs
    // on this rank's `T/tp` band; the selected pool ids travel through peer slot 4 (`act.xe_tp`,
    // unused by the pooled chain, whose band projections stay off) and one all-gather.
    // Under the row-split sibling (PLOW_GLM_DSA_PF_A2A) the band selection stays local: the
    // band's own rows feed its one-query gather tables, nothing is all-gathered.
    let shard = select
        && c.index_kpool > 1
        && (emit_config::active().glm_dsa_pf_shard || b.rowsplit_attn());
    let gather_ids = shard && !b.rowsplit_attn();
    let tp = c.tp;
    let tb = t / tp.max(1);
    if shard {
        let ids_bytes = u64::from(t) * u64::from(itk / c.index_kpool) * 4;
        assert!(
            tp > 1
                && t % tp == 0
                && (!gather_ids || n.xe_tp != TENSOR_NONE)
                && !b.packed_prefill_segments()
                && !native_fp8
                && !emit_config::active().glm_indexer_wq_w8a8
                && ids_bytes <= u64::from(n.slot_b),
            "PLOW_GLM_DSA_PF_SHARD needs TP > 1, the sequence-parallel seam slots, an ordinary \
             bucket divisible by tp, the bf16 indexer query and pool ids within one peer slot"
        );
    }
    let band = |b: &mut Builder, base: u32, row_bytes: u64, tag: &str| {
        glm_band_as(b, base, t, tp, row_bytes, tag)
    };
    // q_idx: [T][HI*DI] from the q-latent; k_idx: [T][DI] from the input norm.
    let c_qi = shard.then(|| {
        let qi_b = band(b, n.qidx_pf, u64::from(hi * di) * BF16, ".qi");
        let ql_b = band(b, n.qlat, u64::from(ql) * BF16, ".ql");
        let pos_b = band(b, n.pos, 4, "");
        let op = pick_tile(tb, hi * di, ql, n_cu, kernelcaps::QuantScheme::None);
        let c_q0 = b.emit(op, all.to_vec(), &[pre[1]], |d| {
            d.t[0] = qi_b;
            d.t[1] = ql_b;
            d.t[2] = w.iwqb;
            d.i[0] = tb;
            d.i[1] = hi * di;
            d.i[2] = ql;
        });
        b.emit(DevOp::HeadNormRope, all.to_vec(), &[c_q0], |d| {
            d.t[0] = qi_b;
            d.t[1] = qi_b;
            d.t[2] = TENSOR_NONE;
            d.t[3] = n.icos;
            d.t[4] = n.isin;
            d.t[5] = pos_b;
            d.i[0] = tb;
            d.i[1] = hi;
            d.i[2] = di;
            d.i[3] = 0;
            d.i[4] = 1;
            d.i[5] = 1;
            d.f[0] = c.eps;
            d.j[0] = 0;
            d.j[1] = KV_MASK_NONE;
        })
    });
    let c_qi = c_qi.or_else(|| {
        select.then(|| {
            let blk_q0 = if emit_config::active().glm_indexer_wq_w8a8 {
                Some(emit_glm_indexer_wq_w8a8(
                    b,
                    all,
                    n,
                    w,
                    n.qidx_pf,
                    t,
                    query_quant.expect("shared MLA query quantization"),
                ))
            } else {
                emit_glm_blk_gemm(
                    b,
                    c,
                    n,
                    n.qidx_pf,
                    n.qlat,
                    [w.blk_iwqb, w.blk_iwqb_s],
                    t,
                    [hi * di, ql],
                    true,
                    &[pre[1]],
                )
            };
            let c_q0 = match blk_q0 {
                Some(counter) => counter,
                None => bf16_gemm(b, n.qidx_pf, n.qlat, w.iwqb, hi * di, ql, &[pre[1]]),
            };
            b.emit(DevOp::HeadNormRope, all.to_vec(), &[c_q0], |d| {
                d.t[0] = n.qidx_pf;
                d.t[1] = n.qidx_pf;
                d.t[2] = TENSOR_NONE;
                d.t[3] = n.icos;
                d.t[4] = n.isin;
                d.t[5] = n.pos;
                d.i[0] = t;
                d.i[1] = hi;
                d.i[2] = di;
                d.i[3] = 0;
                d.i[4] = 1;
                d.i[5] = 1;
                d.f[0] = c.eps;
                d.j[0] = 0;
                d.j[1] = KV_MASK_NONE;
            })
        })
    });
    // PLOW_GLM_DSA_KW_DUAL: wk and weights_proj as ONE GemmSmall packet (t3/t4/i3 = the second
    // GEMM), their tiles sharing the workgroups; per-element arithmetic unchanged.
    let small =
        |nn: u32| pick_tile(t, nn, h, n_cu, kernelcaps::QuantScheme::None) == DevOp::GemmSmall;
    let c_kw = (emit_config::active().glm_dsa_kw_dual
        && select
        && gathered.is_none()
        && c.index_kpool == 1
        && small(di)
        && small(hi))
    .then(|| {
        b.emit(DevOp::GemmSmall, all.to_vec(), &[pre[0]], |d| {
            d.t[0] = n.kidx_pf;
            d.t[1] = n.xn;
            d.t[2] = w.iwk;
            d.t[3] = n.widx_pf;
            d.t[4] = w.iwp;
            d.i[0] = t;
            d.i[1] = di;
            d.i[2] = h;
            d.i[3] = hi;
        })
    });
    let c_k0 = match (gathered, c_kw) {
        (Some(g), _) | (None, Some(g)) => g,
        (None, None) => bf16_gemm(b, n.kidx_pf, n.xn, w.iwk, di, h, &[pre[0]]),
    };
    // PLOW_GLM_DSA_KPREP: the key LayerNorm folds into the rope write below (pair_mode 3).
    let kprep = emit_config::active().glm_dsa_kprep
        && !native_fp8
        && c.index_kpool == 1
        && di == 128
        && !b.packed_prefill_segments();
    let c_kn = if kprep {
        c_k0
    } else {
        b.emit(DevOp::LayerNorm, pf_wide_cus(n_cu, t), &[c_k0], |d| {
            d.t[0] = n.kidx_pf;
            d.t[1] = n.kidx_pf;
            d.t[2] = w.iknw;
            d.t[3] = w.iknb;
            d.i[0] = t;
            d.i[1] = di;
            d.i[3] = 0;
            d.f[0] = 1e-6; // k_norm eps, the decode chain's constant
        })
    };
    if c.index_kpool > 1 {
        assert_eq!(
            di, 128,
            "pooled indexer Hadamard kernel requires index_dim=128"
        );
        assert_eq!(
            t % c.index_kpool,
            0,
            "pooled prefill bucket must be pool-aligned"
        );
        let c_ki = b.emit(DevOp::HeadNormRope, all.to_vec(), &[c_kn], |d| {
            d.t[0] = n.kidx_pf;
            d.t[1] = n.kidx_pf;
            d.t[2] = TENSOR_NONE;
            d.t[3] = n.icos;
            d.t[4] = n.isin;
            d.t[5] = n.pos;
            d.i[0] = t;
            d.i[1] = 1;
            d.i[2] = di;
            d.i[4] = 1;
            d.i[5] = 1;
            d.f[0] = c.eps;
            d.j[1] = 0;
        });
        let c_gs = b.emit(
            pick_tile(t, di, h, n_cu, kernelcaps::QuantScheme::None),
            all.to_vec(),
            &[pre[0]],
            |d| {
                d.t[0] = n.gate_score_pf;
                d.t[1] = n.xn;
                d.t[2] = w.ikpg;
                d.i[0] = t;
                d.i[1] = di;
                d.i[2] = h;
            },
        );
        let c_w = select.then(|| {
            let (wo, xi, rows) = if shard {
                (
                    band(b, n.widx_f32_pf, u64::from(hi) * 4, ".w"),
                    band(b, n.xn, u64::from(h) * BF16, ".xn"),
                    tb,
                )
            } else {
                (n.widx_f32_pf, n.xn, t)
            };
            b.emit(DevOp::GemvF32, all.to_vec(), &[pre[0]], |d| {
                d.t[0] = wo;
                d.t[1] = xi;
                d.t[2] = w.iwp_f32;
                d.i[0] = rows;
                d.i[1] = hi;
                d.i[2] = h;
            })
        });
        let chunk_pools = t / c.index_kpool;
        let packed = b.packed_prefill_segments();
        assert!(
            !(packed && select),
            "pooled sparse prefill has no per-span selection"
        );
        let c_comp = b.emit(DevOp::DsaPoolCompress, all.to_vec(), &[c_ki, c_gs], |d| {
            d.t[0] = n.kidx_pool[slot];
            d.t[1] = n.kidx_pool_scale[slot];
            d.t[2] = n.kidx_pf;
            d.t[3] = n.gate_score_pf;
            d.t[4] = w.ikpa;
            d.i[0] = chunk_pools;
            d.i[1] = c.index_kpool;
            d.i[2] = di;
            d.i[3] = 0; // token-granular chunk base, patched by plowrt
            if packed {
                // Per-span form: each span's complete pools into its slot's cache (i5 = pools
                // per slot); the span table supplies slot, row0 and the absolute position.
                d.i[5] = ctx.div_ceil(c.index_kpool);
                d.i[6] = 1;
            }
        });
        if packed {
            // Per-span tail seed: every span's trailing incomplete-pool rows into its slot's ring.
            b.emit(DevOp::DsaPoolStash, all.to_vec(), &[c_comp], |d| {
                d.t[0] = n.kidx_ring[slot];
                d.t[1] = n.kidx_ring_score[slot];
                d.t[2] = n.kidx_pf;
                d.t[3] = n.gate_score_pf;
                d.t[4] = n.pos;
                d.i[0] = c.index_kpool;
                d.i[1] = di;
                d.i[4] = 1;
            });
            return c_comp;
        }
        // Prefill tail-seed: a real chunk whose length isn't pool-aligned (the common
        // case — chat-templated prompts essentially never land on a multiple of
        // `index_kpool`) leaves its trailing `clen % index_kpool` real tokens
        // uncompressed above — `plowrt::exec::amd::rebase_chunk_rows` shrinks
        // `DsaPoolCompress`'s `chunk_pools` to `clen / index_kpool` so the boundary
        // pool is never built from a mix of real tokens and padding garbage. Those
        // trailing tokens must not simply be dropped: carry their already-roped
        // `kidx_pf`/`gate_score_pf` rows into this layer's decode-side ring
        // (`kidx_ring`/`kidx_ring_score`, the same ring `emit_glm_dsa_decode_select`'s
        // per-step stash writes) so the boundary pool completes correctly once decode
        // contributes the rest, instead of starting from whatever the ring held.
        //
        // `t` (this bucket's compiled width) is always a multiple of `index_kpool`
        // (asserted above), so only the LAST `index_kpool - 1` rows of a chunk can
        // ever be a trailing remainder — bake exactly that many, each pinned to a
        // fixed offset from the bucket's END (`row = t - 1 - k`). The real chunk
        // length is runtime-only, so `rebase_chunk_rows` rebases `row` from an
        // offset-from-`t` to an offset-from-`clen` and `Nop`s whichever of these
        // are surplus for THIS chunk's real length (fewer trailing rows than
        // `index_kpool - 1`, or none at all on a pool-aligned/full chunk).
        for k in 0..c.index_kpool.saturating_sub(1) {
            let row = t - 1 - k;
            b.emit(DevOp::DsaPoolStash, all.to_vec(), &[c_ki, c_gs], |d| {
                d.t[0] = n.kidx_ring[slot];
                d.t[1] = n.kidx_ring_score[slot];
                d.t[2] = n.kidx_pf;
                d.t[3] = n.gate_score_pf;
                d.t[4] = n.pos;
                d.i[0] = c.index_kpool;
                d.i[1] = di;
                d.i[2] = row;
            });
        }
        // Dense bucket under sparse decode: the pool cache and tail ring are all decode needs.
        let Some(c_w) = c_w else {
            return c_comp;
        };
        let (qf, qs, qr, qrows) = if shard {
            (
                band(b, n.q_fp8_pf, u64::from(hi * di), ".qf"),
                band(b, n.q_scale_pf, u64::from(hi) * 4, ".qs"),
                band(b, n.qidx_pf, u64::from(hi * di) * BF16, ".qi"),
                tb,
            )
        } else {
            (n.q_fp8_pf, n.q_scale_pf, n.qidx_pf, t)
        };
        let c_qq = b.emit(DevOp::DsaQQuant, all.to_vec(), &[c_qi.unwrap()], |d| {
            d.t[0] = qf;
            d.t[1] = qs;
            d.t[2] = qr;
            d.i[0] = qrows * hi;
            d.i[1] = di;
        });
        let pool_stride = ctx.div_ceil(c.index_kpool);
        let c_sc = b.emit(
            DevOp::IndexScoreKpool,
            all.to_vec(),
            &[c_comp, c_qq, c_w],
            |d| {
                d.t[0] = n.iscore_pf;
                d.t[1] = n.q_fp8_pf;
                d.t[2] = n.q_scale_pf;
                d.t[3] = n.kidx_pool[slot];
                d.t[4] = n.kidx_pool_scale[slot];
                d.t[5] = n.widx_f32_pf;
                d.t[6] = n.kvlen;
                d.i[0] = t;
                d.i[1] = hi;
                d.i[2] = pool_stride;
                d.i[3] = di;
                d.i[4] = c.index_kpool;
                d.i[5] = 1;
                d.i[6] = if shard { tb } else { 0 };
                d.f[0] = (di as f32).powf(-0.5) * (hi as f32).powf(-0.5);
            },
        );
        assert!(
            !b.packed_prefill_segments(),
            "the pooled DSA prefill selection has no per-span form; packed sparse prefill needs index_kpool == 1"
        );
        let itk_pool = itk / c.index_kpool;
        let c_se = b.emit(
            DevOp::IndexSelectPf,
            (0..n_cu.min(t)).collect::<Vec<_>>(),
            &[c_sc],
            |d| {
                d.t[0] = if gather_ids { n.xe_tp } else { n.iidx_pool_pf };
                d.t[1] = n.iscore_pf;
                d.t[2] = n.kvlen;
                d.i[0] = t;
                d.i[1] = itk_pool;
                d.i[2] = pool_stride;
                d.i[3] = c.index_kpool;
                d.i[6] = if shard { tb } else { 0 };
            },
        );
        if b.rowsplit_attn() {
            return b.emit(DevOp::DsaPoolExpand, all.to_vec(), &[c_se], |d| {
                d.t[0] = n.iuni;
                d.t[1] = n.iidx_pool_pf;
                d.t[2] = n.kvlen;
                d.i[0] = t;
                d.i[1] = itk_pool;
                d.i[2] = c.index_kpool;
                d.i[3] = 2;
                d.i[4] = tb;
                d.i[5] = glm_dsa_a2a_cap(c, ctx);
            });
        }
        let c_se = if gather_ids {
            crate::emit_xall_gather(
                b,
                xgate,
                xr_cus,
                &[c_se],
                &[(n.iidx_pool_pf, t * itk_pool * 2, 4 * n.slot_b)],
                tp,
            )
        } else {
            c_se
        };
        // INDEX TABLE (prefill, consumed by IndexUnionPf and sparse prefill flash): `n.iidx_pf`
        // is i32 [t][W], W = glm_dsa_select_width = (index_topk/kpool)*kpool + kpool-1 = 2051.
        // Row r (query position kv_len-t+r) holds slots [0, 2048) = the selected pools p in
        // arbitrary order, each as tokens p*4..p*4+3 (slot g*4+o); -1 where the row has fewer
        // complete pools than 512; slots [2048, 2051) = the incomplete-pool tail tokens
        // (pool_len*4 + j for j < row_len % 4), else -1. Every non-negative entry is < row_len.
        let c_ex = b.emit(DevOp::DsaPoolExpand, all.to_vec(), &[c_se], |d| {
            d.t[0] = n.iidx_pf;
            d.t[1] = n.iidx_pool_pf;
            d.t[2] = n.kvlen;
            d.i[0] = t;
            d.i[1] = itk_pool;
            d.i[2] = c.index_kpool;
        });
        let n_qt = t.div_ceil(GLM_DSA_PF_PACK);
        return b.emit(
            DevOp::IndexUnionPf,
            (0..n_cu.min(n_qt)).collect::<Vec<_>>(),
            &[c_ex],
            |d| {
                d.t[0] = n.iuni;
                d.t[1] = n.iumask;
                d.t[2] = n.iidx_pf;
                d.t[3] = n.kvlen;
                d.i[0] = t;
                d.i[1] = glm_dsa_select_width(c, ctx);
                d.i[2] = ctx;
                d.i[3] = glm_dsa_pf_cap(c, ctx);
                d.i[4] = GLM_DSA_PF_PACK;
            },
        );
    }
    // ...into the SHARED key cache at the chunk base (out_row0), like krot.
    //
    // PACKED TOPOLOGY: `i7 = ctx` is the per-slot cache row stride the packed norm arm uses to
    // place span (and slot-band) rows at `slot * ctx + position`, exactly as the latent and rope
    // writers above carry it. Without it every span's index keys landed in slot 0's cache at
    // DENSE-ROW offsets and sparse decode ranked garbage keys (found on the first fired
    // token-batch step). Ordinary programs keep 0 so their packet bytes are unchanged; the
    // ordinary object never reads the field.
    let packed_stride = if b.packed_prefill_segments() { ctx } else { 0 };
    let c_ki = b.emit(DevOp::HeadNormRope, all.to_vec(), &[c_kn], |d| {
        d.t[0] = if native_fp8 { n.kidx_pf } else { n.kidx[slot] };
        d.t[1] = n.kidx_pf;
        d.t[2] = TENSOR_NONE;
        d.t[3] = n.icos;
        d.t[4] = n.isin;
        d.t[5] = n.pos;
        d.i[0] = t;
        d.i[1] = 1;
        d.i[2] = di;
        d.i[3] = 0;
        d.i[4] = 1;
        d.i[5] = 1;
        d.i[7] = packed_stride;
        d.f[0] = c.eps;
        d.j[0] = 0;
        d.j[1] = KV_MASK_NONE;
        if kprep {
            d.t[2] = w.iknw;
            d.t[6] = w.iknb;
            d.i[5] = packet::dev::ROPE_PAIR_DSA_KPREP;
            d.f[0] = 1e-6; // k_norm eps (the LayerNorm's)
        }
    });
    if !select {
        if native_fp8 {
            let counter = b.emit(DevOp::IndexFp8Prefill, vec![0], &[c_ki], |d| {
                d.t = [
                    TENSOR_NONE,
                    TENSOR_NONE,
                    n.kidx_pf,
                    TENSOR_NONE,
                    n.kidx[slot],
                    n.pos,
                    n.kvlen,
                    TENSOR_NONE,
                ];
                d.i[0] = t;
                d.i[1] = ctx;
                d.i[2] = 1;
            });
            b.isolate(counter);
            return counter;
        }
        return c_ki;
    }
    let c_qi = c_qi.unwrap();
    let c_w = match gathered.or(c_kw) {
        Some(g) => g,
        None => b.emit(
            pick_tile(t, hi, h, n_cu, kernelcaps::QuantScheme::None),
            all.to_vec(),
            &[pre[0]],
            |d| {
                d.t[0] = n.widx_pf;
                d.t[1] = n.xn;
                d.t[2] = w.iwp;
                d.i[0] = t;
                d.i[1] = hi;
                d.i[2] = h;
                d.f[0] = c.eps;
            },
        ),
    };
    let zero_ctr = u32::from(emit_config::active().glm_dsa_pf_b8 && !glm_fp8_kv());
    let sel_union = emit_config::active().glm_dsa_sel_union
        && !(emit_config::active().glm_index_tp() && t >= 2048)
        && !b.packed_prefill_segments()
        && !b.rowsplit_attn();
    assert!(
        !sel_union || GLM_DSA_PF_PACK == 8,
        "fused select+union builds 8-query packs"
    );
    let c_se =
        if emit_config::active().glm_index_tp() && t >= 2048 {
            // Under the packed topology the runtime hands this kernel the launch's PlowKvSpan
            // table (dsa_tp_adapter ABI 2): every row's position, causal bound and key base
            // come from its span, so a packed sibling / body may carry it. `t5 = kvlen` is the
            // isolated form's scalar and is unread under a table.
            assert!(
            c.tp == 8 && n_cu == 304 && h == 6144
                && hi == 32 && di == 128 && itk == 2048 && t <= 8192,
            "PLOW_GLM_INDEX_TP requires a gfx942 TP8 GLM H6144/HI32/DI128/top2048 prefill program"
        );
            let enter = *xgate;
            *xgate = enter.checked_add(3).expect("indexer TP gate overflow");
            // Row-split sibling: a rank's attention reads only its own row band, so the indexer
            // copies that band to rows [0, t/tp) and skips the gather (its gates stay reserved).
            let local_band = u32::from(b.rowsplit_attn());
            let counter = b.emit(DevOp::IndexTpPf, vec![0], &[c_qi, c_ki, c_w], |d| {
                d.t = [
                    n.iidx_pf,
                    n.iscore_pf,
                    n.qidx_pf,
                    n.kidx[slot],
                    n.widx_pf,
                    n.kvlen,
                    n.dg_tp,
                    TENSOR_NONE,
                ];
                d.i = [t, ctx, itk, c.tp, n.slot_b, enter, enter + 2, local_band];
                d.f[0] = (di as f32).powf(-0.5) * (hi as f32).powf(-0.5);
            });
            b.isolate(counter);
            counter
        } else {
            assert!(
                !b.packed_prefill_segments(),
                "packed sparse prefill requires the native TP indexer (PLOW_GLM_INDEX_TP=1): the \
                 interpreter selectors derive every row's position from kv_len[0]"
            );
            let c_sc = if native_fp8 {
                let counter = b.emit(DevOp::IndexFp8Prefill, vec![0], &[c_qi, c_ki, c_w], |d| {
                    d.t = [
                        n.iscore_pf,
                        n.qidx_pf,
                        n.kidx_pf,
                        n.widx_pf,
                        n.kidx[slot],
                        n.pos,
                        n.kvlen,
                        TENSOR_NONE,
                    ];
                    d.i[0] = t;
                    d.i[1] = ctx;
                });
                b.isolate(counter);
                counter
            } else {
                b.emit(DevOp::IndexScorePf, all.to_vec(), &[c_qi, c_ki, c_w], |d| {
                    d.t[0] = n.iscore_pf;
                    d.t[1] = n.qidx_pf;
                    d.t[2] = n.kidx[slot];
                    d.t[3] = n.widx_pf;
                    d.t[4] = n.kvlen;
                    d.i[0] = t;
                    d.i[1] = hi;
                    d.i[2] = ctx;
                    d.i[3] = di;
                    d.f[0] = (di as f32).powf(-0.5) * (hi as f32).powf(-0.5);
                })
            };
            // One workgroup per query row; grid-strided, so any width is correct and `min(t, n_cu)` is
            // the point where extra workgroups would idle.
            let c_se = b.emit(
                DevOp::IndexSelectPf,
                (0..n_cu.min(t)).collect::<Vec<_>>(),
                &[c_sc],
                |d| {
                    d.t[0] = n.iidx_pf;
                    d.t[1] = n.iscore_pf;
                    d.t[2] = n.kvlen;
                    d.i[0] = t;
                    d.i[1] = itk;
                    d.i[2] = ctx;
                    // Fused select + union (PLOW_DSA_SELECT_V3 objects): op 119's operands.
                    if sel_union {
                        d.t[3] = n.iuni;
                        d.i[4] = glm_dsa_pf_cap(c, ctx);
                        d.i[5] = zero_ctr;
                    }
                },
            );
            c_se
        };
    // PACKED TOPOLOGY: no union. An 8-query tile could straddle two request spans (the band is
    // 20 rows, spans are ragged), and the AITER sparse route gathers `iidx_pf` per row anyway —
    // the flash names the per-row selection directly (`fj[1] = iidx_pf + 1`) and the runtime
    // refuses a packed sparse program whose flash is not AITER-routed.
    if b.packed_prefill_segments() {
        return c_se;
    }
    // Row-split sibling: no union either; the flash names the local-band TP selection.
    if b.rowsplit_attn() {
        assert!(
            emit_config::active().glm_index_tp() && t >= 2048,
            "PLOW_GLM_ROWSPLIT_ATTN needs the native TP indexer (PLOW_GLM_INDEX_TP=1)"
        );
        return c_se;
    }
    // One workgroup per query PACK (B2: 8 queries share a union; all 8 heads share the walk).
    let n_qt = t.div_ceil(GLM_DSA_PF_PACK);
    b.emit(
        DevOp::IndexUnionPf,
        (0..n_cu.min(n_qt)).collect::<Vec<_>>(),
        &[c_se],
        |d| {
            d.t[0] = n.iuni;
            d.t[1] = n.iumask;
            d.t[2] = n.iidx_pf;
            d.t[3] = n.kvlen;
            d.i[0] = t;
            d.i[1] = itk;
            d.i[2] = ctx;
            d.i[3] = glm_dsa_pf_cap(c, ctx);
            d.i[4] = GLM_DSA_PF_PACK; // queries per union tile (kernel: 0 = legacy 64)
                                      // Zero the B8 sparse flash's pack ticket counter (mla_sparse_pf.h).
            d.i[5] = zero_ctr;
            d.i[6] = u32::from(sel_union);
        },
    )
}

/// The row-band sibling's scratch and full-width weights, declared on first use by the sibling's
/// own emit. They land after every handle the ordinary and decode programs hold, so turning the arm
/// on renumbers nothing those programs reference. The host binds each column shard of a full-width
/// weight as a view into it (`exec/amd.rs` `column_twins`).
pub(super) struct RowBandTn {
    pub(super) qa: u32,
    pub(super) qr: u32,
    pub(super) qrr: u32,
    pub(super) oat: u32,
    pub(super) wqa: u32,
    pub(super) wqr: u32,
    pub(super) wo: u32,
    pub(super) wuv: u32,
}

impl RowBandTn {
    pub(super) fn declare(b: &mut Builder, c: &GlmCfg, layer: usize, t: u32) -> Self {
        let (nh, dk, dr, vd, ql, h) = (
            u64::from(c.heads),
            u64::from(c.kv_lora),
            u64::from(c.qk_rope),
            u64::from(c.v_head),
            u64::from(c.q_lora),
            u64::from(c.hidden),
        );
        let rows = u64::from(t / c.tp);
        let mut named = |name: String, bytes: u64| match (0..b.n_tensors() as u32)
            .find(|&h| b.tensor_name(h) == name && b.tensor_bytes(h) == bytes)
        {
            Some(h) => h,
            None => b.tensor(&name, bytes),
        };
        let w = |s: &str| format!("{}layers.{layer}.{s}", c.prefix);
        Self {
            qa: named("act.qa_rs".into(), rows * nh * dk * BF16),
            qr: named("act.qr_rs".into(), rows * nh * dr * BF16),
            qrr: named("act.qrr_rs".into(), rows * nh * dr * BF16),
            oat: named("act.oat_rs".into(), rows * nh * vd * BF16),
            wqa: named(w("self_attn.derived.q_absorb.weight"), nh * dk * ql * BF16),
            wqr: named(w("self_attn.derived.q_rope.weight"), nh * dr * ql * BF16),
            wo: named(w("self_attn.o_proj.weight"), h * nh * vd * BF16),
            wuv: named(w("self_attn.derived.v_absorb.weight"), nh * dk * vd * BF16),
        }
    }
}

/// Row-band arm (`PLOW_GLM_ROWBAND_ATTN`): this rank's q over its own `t/tp` rows at every head.
/// q_absorb and q_rope run at full width from the band's q latents (`qlat_s`, the band half of
/// the layer-input seam), then the q RoPE at the band's own positions. Writes `rb.qa`/`rb.qr`,
/// the row-split flash's Q operands, and returns the `(q_absorb, q RoPE)` counters.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm_rowband_q(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    rb: &RowBandTn,
    t: u32,
    all: &[u32],
    c_qn: u32,
    qlat_s: u32,
) -> (u32, u32) {
    let (tp, nh, dk, dr, ql) = (c.tp, c.heads, c.kv_lora, c.qk_rope, c.q_lora);
    let rows = t / tp;
    assert!(dr > 0, "row-band q requires the rope half of q");
    let c_qa = emit_glm_lt_ext(b, c, rb.qa, qlat_s, rb.wqa, t, rows, [nh * dk, ql], &[c_qn]);
    let c_qrr = emit_glm_lt_ext(
        b,
        c,
        rb.qrr,
        qlat_s,
        rb.wqr,
        t,
        rows,
        [nh * dr, ql],
        &[c_qn],
    );
    let pos = glm_band(b, n.pos, t, tp, I32);
    let c_qr = b.emit(DevOp::HeadNormRope, all.to_vec(), &[c_qrr], |d| {
        d.t[0] = rb.qr;
        d.t[1] = rb.qrr;
        d.t[2] = TENSOR_NONE;
        d.t[3] = n.cos;
        d.t[4] = n.sin;
        d.t[5] = pos;
        d.i[0] = rows;
        d.i[1] = nh;
        d.i[2] = dr;
        d.i[3] = 0;
        d.i[4] = 1;
        d.f[0] = c.eps;
        d.j[0] = 0;
        d.j[1] = KV_MASK_NONE;
    });
    (c_qa, c_qr)
}

/// `PLOW_GLM_DSA_PF_A2A` gather-table width: one query's selection, padded to the gather
/// kernel's 64-key chunk.
pub(super) fn glm_dsa_a2a_cap(c: &GlmCfg, ctx: u32) -> u32 {
    glm_dsa_select_width(c, ctx).div_ceil(64) * 64
}

/// `PLOW_GLM_DSA_PF_A2A` (GLM-5.3 NoPE pooled sparse prefill, row-split sibling): the q
/// all-to-all turns this rank's `[t][nh_l][dk]` (peer slot 6) into its band `[t/tp][nh][dk]`;
/// the gather flash walks each band query's own selection with that query's `nh` heads as
/// `nh/nh_l` eight-head groups (virtual 8-query packs, `d_dsa_pool_expand_table`); the fold runs
/// at `nh` heads against the full W_uv; the O all-to-all (peer slot 8) returns `[t][nh_l][vd]`
/// to `n.oat`, so o_proj and the seam are unchanged.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm53_a2a_attn(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    w: &GlmLW,
    t: u32,
    ctx: u32,
    slot: usize,
    fl_deps: &[u32],
    xgate: &mut u32,
    xr_cus: &[u32],
) -> u32 {
    let (tp, nh, dk, vd) = (c.tp, c.heads, c.kv_lora, c.v_head);
    let nh_l = nh / tp;
    let rows = t / tp;
    assert!(
        c.qk_rope == 0
            && dk == 512
            && nh_l == 8
            && nh % nh_l == 0
            && t % tp == 0
            && !glm_fp8_kv()
            && n.qa_tp != TENSOR_NONE
            && n.qa_rs != TENSOR_NONE
            && n.oat_rs != TENSOR_NONE
            && w.wuv_full != TENSOR_NONE
            && w.wqa_full != TENSOR_NONE,
        "PLOW_GLM_DSA_PF_A2A needs the bf16 NoPE latent-512 MLA at 8 heads per rank"
    );
    let all = b.all();
    // q is already this band's at every head (the q_absorb band GEMM above).
    let c_fl = b.emit(DevOp::FlashMlaPrefill, all.clone(), fl_deps, |d| {
        d.t[0] = n.opart;
        d.t[1] = n.mlpart;
        d.t[2] = n.qa_rs;
        d.t[3] = n.qa_rs;
        d.t[4] = n.ckv[slot];
        d.t[5] = n.ckv[slot];
        d.t[6] = n.kvlen;
        d.t[7] = n.iuni;
        d.i[0] = 1;
        d.i[1] = nh_l;
        d.i[2] = ctx;
        d.i[3] = 1u32 << 31;
        d.i[4] = rows * (nh / nh_l);
        d.i[5] = KV_MASK_NONE;
        d.i[6] = glm_dsa_a2a_cap(c, ctx);
        d.i[7] = glm_gf_prefill(ctx, nh_l);
        d.f[0] = c.attn_scale;
    });
    let c_fold = b.emit(
        DevOp::MlaMergeFold,
        mla_fold_cus(&all, rows * nh, vd),
        &[c_fl],
        |d| {
            d.t[0] = n.oat_rs;
            d.t[1] = n.opart;
            d.t[2] = n.mlpart;
            d.t[3] = w.wuv_full;
            d.i[0] = rows;
            d.i[1] = nh;
            d.i[2] = vd;
            d.i[4] = 1;
        },
    );
    crate::emit_xalltoall_heads(
        b,
        xgate,
        xr_cus,
        &[c_fold],
        n.oat,
        rows,
        nh_l,
        vd,
        nh,
        tp,
        8 * n.slot_b,
        1,
        nh,
    )
}

/// Query-row-split sparse attention for the GLM 8192 rung (`PLOW_GLM_ROWSPLIT_ATTN`,
/// `reports/rowsplit-attention-design.md`). Two all-to-alls over heads (`DevOp::XAllToAllHeads`,
/// opcode 160) bracket one sparse attention call and its merge-fold, all run at `nh` (every
/// head, replicated latent KV) over this rank's `t/tp` row band instead of `nh_l` heads over
/// every row:
///
///   1. Q all-to-all (dir=0), twice — `qa` (`dk`-wide) and `qr` (`dr`-wide) are separate
///      tensors, so each needs its own instance: this rank's own un-gathered `[t][nh_l][d]`
///      (peer-visible at `act.qa_tp`/`act.qr_tp`, see `declare_glm_rows_batched`) becomes
///      `[t/tp][nh][d]` (`qa_rs`/`qr_rs`, local).
///   2. ONE sparse attention call at `nh` heads, `t/tp` rows — the same `FlashMlaPrefill(Fp8)`
///      shape the dense sparse arm emits, just wider. `opart`/`mlpart` are reused UNCHANGED:
///      `nh * t/tp == nh_l * t`, the same total element count the dense arm needs. Runtime
///      dispatch to four 16-head native launches (`crates/plowrt/src/exec/amd_sparse_mla.rs`)
///      is a later step; this emits the same instruction shape and trusts that dispatch to
///      interpret `i1=nh` as its cue.
///   3. `MlaMergeFold` at `nh` heads against the full-head `w.wuv_full` replica (option 4,
///      keeping the fold on the rank that computed the attention instead of gathering raw
///      partials across ranks — see the design doc's discussion of the two rejected
///      alternatives). `opart`/`mlpart` stay local; no cross-rank traffic here.
///   4. O all-to-all (dir=1): `oat_rs` (`[t/tp][nh][vd]`, peer-visible) becomes `n.oat`
///      (`[t][nh_l][vd]`, this rank's ordinary head-sharded slot) — `o_proj` and everything
///      after it in `emit_glm_mla_prefill` is UNCHANGED and reads `n.oat` exactly as today.
///
/// Peer-slot numbering (`n.slot_b`-multiples, `crates/plowrt/src/exec/amd.rs`'s hardcoded
/// peer-slot table): slots 0-5 are taken (og_tp/dg_tp/ug_tp/h2_tp/xe_tp/rt_tp); this arm claims
/// 6 (`qa_tp`), 7 (`qr_tp`) and 8 (`oat_rs_tp`) — NEW entries step 3 owns adding to that table
/// and to the region's slot count, exactly like the design doc's "add to the seam slot-hazard
/// table" item. Not yet wired: this function only emits the packet: the runtime pieces
/// (peer-slot table entries, the region-size bump, and `amd_sparse_mla.rs`'s 64-head ->
/// four-16-head dispatch and its own per-row CSR/selection offset) are step 3.
///
/// Returns the counter `o_proj` (and the sequence-parallel seam, if any) should depend on — the
/// same role `emit_glm_mla_prefill`'s `c_uv` plays on the dense path.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm_rowsplit_attn(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    w: &GlmLW,
    rb: Option<&RowBandTn>,
    t: u32,
    ctx: u32,
    slot: usize,
    fp8kv: bool,
    sparse_sel: u32,
    fl_deps: &[u32],
    xgate: &mut u32,
    xr_cus: &[u32],
) -> u32 {
    let tp = c.tp;
    let nh = c.heads;
    let (dk, dr, vd) = (c.kv_lora, c.qk_rope, c.v_head);
    let rows = t / tp;
    assert!(
        t % tp == 0 && (rb.is_some() || (n.qa_rs != TENSOR_NONE && n.oat_rs != TENSOR_NONE)),
        "row-split attention requires t % tp == 0 and its scratch declared (t={t}, tp={tp})"
    );
    let replicated = rb.is_some();
    let (qa_in, qr_in) = rb.map_or((n.qa_rs, n.qr_rs), |r| (r.qa, r.qr));
    // Row-band arm: `qa_rs`/`qr_rs` were computed on this rank's band (`emit_glm_rowband_q`).
    let fl_in: Vec<u32> = if replicated {
        fl_deps.to_vec()
    } else {
        // 1. Q all-to-all, twice (qa/qr are separate tensors — see the function doc). One
        //    interleaved group: Q has an independent row stride, so it needs no splitting.
        let c_qa2a = crate::emit_xalltoall_heads(
            b,
            xgate,
            xr_cus,
            fl_deps,
            n.qa_rs,
            rows,
            8,
            dk,
            nh,
            tp,
            6 * n.slot_b,
            0,
            nh,
        );
        let c_qr2a = if dr > 0 {
            crate::emit_xalltoall_heads(
                b,
                xgate,
                xr_cus,
                fl_deps,
                n.qr_rs,
                rows,
                8,
                dr,
                nh,
                tp,
                7 * n.slot_b,
                0,
                nh,
            )
        } else {
            c_qa2a
        };
        vec![c_qa2a, c_qr2a]
    };
    // 2. Sparse attention at nh heads over this rank's row band. Same operand shape as the
    //    dense sparse arm's `c_fl` (`emit_glm_mla_prefill`), just wider.
    let c_fl = b.emit(
        if fp8kv {
            DevOp::FlashMlaPrefillFp8
        } else {
            DevOp::FlashMlaPrefill
        },
        xr_cus.to_vec(),
        &fl_in,
        |d| {
            d.t[0] = n.opart;
            d.t[1] = n.mlpart;
            d.t[2] = qa_in;
            d.t[3] = if dr > 0 { qr_in } else { qa_in };
            d.t[4] = n.ckv[slot];
            d.t[5] = if dr > 0 { n.krot[slot] } else { n.ckv[slot] };
            d.t[6] = n.kvlen;
            if fp8kv {
                d.t[7] = n.kv_scale[slot];
                d.j[0] = sparse_sel + 1;
            } else {
                d.t[7] = n.iuni;
            }
            d.i[6] = glm_dsa_pf_cap(c, ctx);
            d.i[0] = 1; // n_batch
            d.i[1] = nh; // ALL heads, not this rank's nh_l
            d.i[2] = ctx; // kv_stride
            d.i[3] = if dr == 0 { 1u32 << 31 } else { 0 };
            d.i[4] = rows; // this rank's row band, not the full t
            d.i[5] = KV_MASK_NONE;
            d.i[7] = glm_gf_prefill(ctx, nh);
            d.f[0] = c.attn_scale;
        },
    );
    // 3. MlaMergeFold against the full-head W_uv replica, once per 16-head group (option 4: the
    //    fold stays on this rank, no raw-partial all-to-all). The attention kernel that filled
    //    opart/mlpart has no independent row stride to interleave its head-groups (see
    //    amd_sparse_mla.rs's rowsplit_launch_args), so its output is group-major and the fold
    //    follows it group by group: i3=group selects that group's dense slice of opart/mlpart/
    //    oat_rs and of wuv_full (interp.hip's exec_mla_merge_fold applies the offset).
    const ROWSPLIT_HG: u32 = 16;
    if let Some(rb) = rb {
        // Row-band arm: ONE native fold over the group-major partials (`i[6]` = heads per
        // attention launch), writing this rank's token-major `[T/8][nh][vd]` for o_proj.
        assert!(
            emit_config::active().glm_fold_lt(),
            "PLOW_GLM_ROWBAND_ATTN requires the native MLA fold (PLOW_GLM_FOLD_LT)"
        );
        let c_fold = b.emit(DevOp::MlaMergeFold, vec![0], &[c_fl], |d| {
            d.t[0] = rb.oat;
            d.t[1] = n.opart;
            d.t[2] = n.mlpart;
            d.t[3] = rb.wuv;
            d.i[0] = rows;
            d.i[1] = nh;
            d.i[2] = vd;
            d.i[4] = 1;
            d.i[5] = 1;
            d.i[6] = ROWSPLIT_HG;
        });
        b.isolate(c_fold);
        return c_fold;
    }
    let groups = nh / ROWSPLIT_HG;
    let c_folds: Vec<u32> = (0..groups)
        .map(|g| {
            b.emit(
                DevOp::MlaMergeFold,
                mla_fold_cus(xr_cus, rows * ROWSPLIT_HG, vd),
                &[c_fl],
                |d| {
                    d.t[0] = n.oat_rs;
                    d.t[1] = n.opart;
                    d.t[2] = n.mlpart;
                    d.t[3] = w.wuv_full;
                    d.i[0] = rows;
                    d.i[1] = ROWSPLIT_HG;
                    d.i[2] = vd;
                    d.i[3] = g;
                    d.i[4] = 1; // nsplit: the sparse arm always forces ns=1
                },
            )
        })
        .collect();
    // 4. O all-to-all back to this rank's ordinary head-sharded `oat`, reading the group-major
    //    fold output directly (no transpose).
    crate::emit_xalltoall_heads(
        b,
        xgate,
        xr_cus,
        &c_folds,
        n.oat,
        rows,
        8,
        vd,
        nh,
        tp,
        8 * n.slot_b,
        1,
        ROWSPLIT_HG,
    )
}

pub(crate) fn emit_glm_mla_prefill(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    slot: usize,
    ctx: u32,
    t: u32,
    enc: MoeEnc,
    x_in: u32,
    pre: &[u32],
    raw_output: bool,
    xgate: &mut u32,
    xr_cus: &[u32],
    band: Option<u32>,
) -> u32 {
    assert!(t > 0, "prefill bucket must carry at least one row");
    let enc = if c.quark_mixed { MoeEnc::Bf16 } else { enc };
    // TOKEN-BATCH BODY: rows `[0, band)` are a slot-indexed decode band. Every T-row packet
    // below covers them too (projections, norms, cache writes — the packed cache-write arms
    // resolve band rows by slot); the attention over them is the batched DECODE chain emitted
    // by `emit_glm_band_attention` behind the prefill fold.
    assert!(
        band.is_none_or(|bw| bw > 0 && bw < t),
        "token-batch band must be narrower than the bucket (band={band:?}, t={t})"
    );
    let all = b.all();
    let n_cu = b.n_cu();
    let (h, nh, dk, dr, vd, ql) = (c.hidden, c.heads, c.kv_lora, c.qk_rope, c.v_head, c.q_lora);
    let tp = c.tp;
    // PER-RANK head count. Everything head-dimensioned below — the q projections' N, the flash's
    // i[1], the merge-fold's i[1], o_proj's K — is this rank's shard, never the global c.heads.
    // Sizing any of them from the global count is the measured tp=8 bug the `glm_nsplit` header
    // records (the flash ran on 32 of 256 CUs); prefill has strictly more work items than decode, so
    // the same mistake would be just as invisible and just as expensive here.
    let nh_l = nh / tp;
    let w = &n.lw[slot];
    let eps = c.eps;
    let lt_ext = glm_lt_pf_ext().at(t);
    // Tiled GEMM at prefill shapes. `pick_tile` is the same static cost model the dense prefill path
    // uses, so a narrow M (the 128-row bucket) reaches GemmSmall/GemmMed rather than paying for a
    // 256x256 tile that leaves most of the chip idle.
    let gemm = |b: &mut Builder,
                out: u32,
                x: u32,
                wt: u32,
                sc: u32,
                nn: u32,
                k: u32,
                deps: &[u32]|
     -> u32 {
        // MXFP4 prefill USED to be one opcode (93) with no tile family, and this line pinned it
        // to whatever `GM_BM`/`GM_BN` the object was built with — 256x256 — for every shape.
        // The comment that justified it read: "`d_gemm_mxfp4` reuses the bf16 wide-K MFMA and
        // only the weight fetch differs, so `pick_tile`'s choice does not apply and there is
        // nothing to pick." The premise is right and the conclusion is backwards: because only
        // the weight fetch differs, the tiling geometry — and therefore the CU-fill problem the
        // selector exists to solve — is IDENTICAL to bf16's. "Nothing to pick" followed from
        // there being one opcode, not from any property of the kernel.
        //
        // What it cost: Kimi's `kv_a_proj` (M=128, N=576) is THREE 256x256 tiles on 256 CUs,
        // measured at ≈0.4% of peak — the worst number in the campaign. `op_gemm.h` now
        // instantiates the fp4 body at all five rungs, so the selection applies.
        if enc != MoeEnc::Mxfp4 {
            if let Some(counter) = emit_glm53_lt_gemm(b, out, x, wt, t, nn, k, deps) {
                return counter;
            }
            if let Some(counter) = emit_glm_lt_gemm(b, c, out, x, wt, t, nn, k, deps) {
                return counter;
            }
        }
        let op = glm_prefill_projection_op(c, t, nn, k, n_cu, mxfp4_quant(enc));
        b.emit(op, all.clone(), deps, |d| {
            d.t[0] = out;
            d.t[1] = x;
            d.t[2] = wt;
            if enc == MoeEnc::Mxfp4 {
                d.t[3] = sc;
            }
            d.i[0] = t;
            d.i[1] = nn;
            d.i[2] = k;
            d.i[3] = 0;
            d.i[4] = 0;
            d.f[0] = eps;
        })
    };

    // SPARSE (PLOW_GLM_DSA_PF) selection for this layer; see the flash below.
    // SPAN: 0 = indexer layers only, 1 = one successor, 3 = every GLM-5.3 layer.
    // Keep the default at 1 while qualifying all-layer reuse after the row-count fix.
    let cfg = emit_config::active();
    let span = cfg.glm_dsa_pf_span as usize;
    // Exact-distance selection holds the sparse layer count constant for a reuse bisect.
    let dexact = cfg.glm_dsa_pf_dexact.map(|d| d as usize);
    let reuses = match dexact {
        Some(d) => slot >= d && c.indexer_is_full((slot - d) as u32),
        None => (1..=span).any(|d| slot >= d && c.indexer_is_full((slot - d) as u32)),
    };
    // Pooled packed programs stay dense (the pooled selection has no per-span form) and only
    // write the pool cache per span.
    // PLOW_GLM_DSA_PF_A2A: only the row-split sibling is sparse; the ordinary rung is dense.
    let a2a = cfg.glm_dsa_pf_a2a && tp > 1;
    let sparse = glm_dsa_pf_bucket(c, t)
        && (w.iwk != TENSOR_NONE || reuses)
        && nh_l == 8
        && !(b.packed_prefill_segments() && c.index_kpool > 1)
        && (!a2a || b.rowsplit_attn());
    // Row-split sparse attention (`PLOW_GLM_ROWSPLIT_ATTN`, the 8192 rung only): only the
    // bucket's row-split sibling program carries it (`Builder::rowsplit_attn`); `w.wuv_full` is
    // TENSOR_NONE unless `glm_rowsplit_attn_eligible` agreed this layer reaches the sparse arm.
    let use_rowsplit = sparse
        && t == 8192
        && b.rowsplit_attn()
        && (w.wuv_full != TENSOR_NONE
            || b.rowsplit_arm() == Some(packet::devbuild::RowSplitArm::Replicated));
    assert!(
        !(sparse && b.rowsplit_attn()) || use_rowsplit,
        "a row-split sibling has no union table for an ordinary sparse flash to read"
    );
    // Row-band arm (`PLOW_GLM_ROWBAND_ATTN`): this rank's band computes its own q at full width
    // and its own o_proj rows, so neither the q latents nor the attention output cross ranks.
    let rowband =
        use_rowsplit && b.rowsplit_arm() == Some(packet::devbuild::RowSplitArm::Replicated);
    let rb = rowband.then(|| RowBandTn::declare(b, c, slot, t));
    // Dense prefill still feeds sparse decode's key cache, including short tail buckets.
    // ...and the dense A2A rung still writes the pool cache the sibling's later chunks score.
    let idx_chain = w.iwk != TENSOR_NONE
        && (sparse
            || c.dsa(ctx)
            || (a2a && glm_dsa_pf_bucket(c, t) && !b.packed_prefill_segments()));

    // 1 input_layernorm, T rows (on the band + all-gather under the sequence-parallel seams).
    // Under `raw_output` (GLM-5.3's hyper-connection program) the seam is the mHC band seam:
    // `x_in` is valid on this rank's band only and the o_proj partial is reduce-scattered,
    // not residualised — see `Glm53Band`.
    let sp = glm_sp(c, n, b, t);
    // The row-band fold writes `rb.oat`, but the o_proj that reads it lives inside the `sp`
    // arm; with `sp` off, o_proj reads `n.oat` and nothing wrote it that layer — legal,
    // deterministic, wrong. Fail the emit instead of shipping silent long-context corruption.
    assert!(
        !rowband || sp,
        "row-band attention requires sequence parallelism: the full-width o_proj that consumes \
         the band fold's `rb.oat` is emitted only under `sp`. Enable PLOW_GLM_SEQ_PAR or disable \
         PLOW_GLM_ROWBAND_ATTN (token_batch_tp forces seq_par off — they cannot both be on)."
    );
    // A body's band indexer needs its rows' indexer weights, which only the sparse chain gathers.
    let band_indexer = band.is_some() && c.dsa(ctx) && w.iwk != TENSOR_NONE;
    // Band projections: `widx` rides slot 0, whose next writer (this layer's o_proj) is ordered
    // behind every peer's gather only by the TP indexer's rendezvous.
    let sp_proj = sp
        && !emit_config::active().glm_qkva_w8a8
        && (!band_indexer || sparse)
        && n.ug_tp != TENSOR_NONE
        && dr > 0
        && w.blk_qad == TENSOR_NONE
        && w.blk_ckvd == TENSOR_NONE
        && (!idx_chain
            || (c.index_kpool == 1
                && (!sparse || (emit_config::active().glm_index_tp() && t >= 2048))));
    let mut proj_g: Option<(u32, Option<u32>)> = None;
    let mut band_q: Option<(u32, u32)> = None;
    let prenormed = MLA_PF_PRENORMED.with(|f| f.take());
    assert!(
        prenormed.is_none() || (sp && !sp_proj),
        "PLOW_GLM53_PF_HC_AITER: a prenormed MLA input needs the band norm + gather seam"
    );
    let c_rn1 = if let Some(gather) = prenormed {
        gather
    } else if sp_proj {
        let tb = t / tp;
        let xb = glm_band(b, x_in, t, tp, h as u64 * 2);
        let xnb = glm_band(b, n.xn, t, tp, h as u64 * 2);
        let c_n = b.emit(DevOp::RmsNorm, pf_wide_cus(n_cu, tb), pre, |d| {
            d.t[0] = xnb;
            d.t[1] = xb;
            d.t[2] = w.gin;
            d.i[0] = tb;
            d.i[1] = h;
            d.f[0] = eps;
        });
        let quant = mxfp4_quant(enc);
        let bgemm = |b: &mut Builder, out: u32, wt: u32, sc: u32, nn: u32, bf16: bool| {
            if lt_ext.band && (bf16 || enc != MoeEnc::Mxfp4) {
                return emit_glm_lt_ext(b, c, out, xnb, wt, t, tb, [nn, h], &[c_n]);
            }
            let op = if bf16 {
                pick_tile(tb, nn, h, n_cu, kernelcaps::QuantScheme::None)
            } else {
                glm_prefill_projection_op(c, tb, nn, h, n_cu, quant)
            };
            b.emit(op, all.clone(), &[c_n], |d| {
                d.t[0] = out;
                d.t[1] = xnb;
                d.t[2] = wt;
                if !bf16 && enc == MoeEnc::Mxfp4 {
                    d.t[3] = sc;
                }
                d.i[0] = tb;
                d.i[1] = nn;
                d.i[2] = h;
                d.f[0] = eps;
            })
        };
        let qlr_b = glm_band(b, n.qlr, t, tp, ql as u64 * 2);
        let c_q = bgemm(b, qlr_b, w.qad, w.qad_s, ql, false);
        let slot_b = n.slot_b;
        let kv_proj = |b: &mut Builder| {
            let ckv_s = glm_band_as(b, n.xe_tp, t, tp, dk as u64 * 2, ".kv");
            let c_kv = bgemm(b, ckv_s, w.ckvd, w.ckvd_s, dk, false);
            let krr_s = glm_band_as(b, n.rt_tp, t, tp, dr as u64 * 2, ".kr");
            (c_kv, bgemm(b, krr_s, w.krotd, w.krotd_s, dr, false))
        };
        let idx_proj = |b: &mut Builder| {
            let (hi, di) = (c.index_heads, c.index_dim);
            let ki_s = glm_band_as(b, n.ug_tp, t, tp, di as u64 * 2, ".ki");
            let mut deps = vec![bgemm(b, ki_s, w.iwk, TENSOR_NONE, di, true)];
            let mut pairs = vec![(n.kidx_pf, t * di, 2 * slot_b)];
            if sparse {
                let w_s = glm_band_as(b, n.og_tp, t, tp, hi as u64 * 2, ".w");
                deps.push(bgemm(b, w_s, w.iwp, TENSOR_NONE, hi, true));
                pairs.push((n.widx_pf, t * hi, 0));
            }
            (deps, pairs)
        };
        // PLOW_GLM_GEMM_LT_PF_EXT: the native band projections go back to back ahead of the q
        // norm, one run of segments instead of each splitting the interpreter segment.
        let mut early = None;
        if lt_ext.band {
            let kv = kv_proj(b);
            let idx = if idx_chain { Some(idx_proj(b)) } else { None };
            early = Some((kv, idx));
        }
        let qlat_s = glm_band_as(b, n.h2_tp, t, tp, ql as u64 * 2, ".q");
        let c_qn = b.emit(DevOp::RmsNorm, pf_wide_cus(n_cu, tb), &[c_q], |d| {
            d.t[0] = qlat_s;
            d.t[1] = qlr_b;
            d.t[2] = w.gqa;
            d.i[0] = tb;
            d.i[1] = ql;
            d.f[0] = eps;
        });
        let ((c_kv, c_kr), idx) = match early {
            Some(e) => e,
            None => (kv_proj(b), None),
        };
        let q_pair = (n.qlat, t * ql, 3 * slot_b);
        let kv_pairs = [(n.ckvraw, t * dk, 4 * slot_b), (n.krr, t * dr, 5 * slot_b)];
        // The row band's q projections read its own `qlat_s`; only an indexer layer still needs
        // every rank's q latents.
        let pairs: Vec<_> = if rowband && !idx_chain {
            kv_pairs.to_vec()
        } else {
            std::iter::once(q_pair).chain(kv_pairs).collect()
        };
        let g = crate::emit_xall_gather(b, xgate, xr_cus, &[c_qn, c_kv, c_kr], &pairs, tp);
        if rowband {
            band_q = Some((c_qn, qlat_s));
        }
        let gi = if idx_chain {
            let (deps, pairs) = match idx {
                Some(p) => p,
                None => idx_proj(b),
            };
            Some(crate::emit_xall_gather(b, xgate, xr_cus, &deps, &pairs, tp))
        } else {
            None
        };
        proj_g = Some((g, gi));
        c_n
    } else if sp {
        glm_sp_norm_gather(b, n, t, tp, h, eps, n.xn, x_in, w.gin, pre, xgate, xr_cus)
    } else {
        b.emit(DevOp::RmsNorm, pf_wide_cus(n_cu, t), pre, |d| {
            d.t[0] = n.xn;
            d.t[1] = x_in;
            d.t[2] = w.gin;
            d.i[0] = t;
            d.i[1] = h;
            d.f[0] = eps;
        })
    };
    // 2/6/8 the three down-projections. Decode fuses these into ONE GemvQkv (fusion A); there is no
    // GemmQkv, so prefill keeps them split — the same call the dense path makes ("prefill keeps the
    // split; T rows already parallelise"). Each is a separate tiled GEMM over the whole machine.
    // PLOW_GLM_GEMM_BLK: q_a quantizes `xn` into the shared FP8 scratch and kv_a reads it back,
    // after q_a by an explicit edge.
    // PLOW_GLM_NORM_Q128: the q_a norm also writes q_b's block-128 FP8 input (d_rmsnorm_q128).
    let pf_norm_q = emit_config::active().glm_norm_q128
        && emit_config::active().glm_mla_w8a8
        && proj_g.is_none()
        && ql % 128 == 0;
    let (c_ckvd, c_krr, c_rnq) = if let Some((g, _)) = proj_g {
        (g, g, g)
    } else if emit_config::active().glm_qkva_w8a8 {
        let done = emit_glm_qkva_w8a8(b, &all, n, w, t, h, ql, dk, dr, c_rn1, false);
        let norm = b.emit(DevOp::RmsNorm, pf_wide_cus(n_cu, t), &[done], |d| {
            d.t[..3].copy_from_slice(&[n.qlat, n.qlr, w.gqa]);
            d.i[..2].copy_from_slice(&[t, ql]);
            d.f[0] = eps;
            if pf_norm_q {
                d.t[3] = n.qb_xq;
                d.t[4] = n.qb_xs;
                d.i[4] = 128;
            }
        });
        (done, done, norm)
    } else if w.qkva_cat != TENSOR_NONE && t > 1 {
        let g = b.emit(DevOp::GemmGroupPf, vec![0], &[c_rn1], |d| {
            d.t[..4].copy_from_slice(&[n.xn, w.qkva_cat, n.qlr, n.ckvraw]);
            d.t[4..].fill(TENSOR_NONE);
            d.i[..4].copy_from_slice(&[t, h, ql, dk]);
        });
        b.isolate(g);
        let c_rnq = b.emit(DevOp::RmsNorm, pf_wide_cus(n_cu, t), &[g], |d| {
            d.t[0] = n.qlat;
            d.t[1] = n.qlr;
            d.t[2] = w.gqa;
            d.i[0] = t;
            d.i[1] = ql;
            d.f[0] = eps;
        });
        (g, g, c_rnq)
    } else {
        let blk_qad = emit_glm_blk_gemm(
            b,
            c,
            n,
            n.qlr,
            n.xn,
            [w.blk_qad, w.blk_qad_s],
            t,
            [ql, h],
            true,
            &[c_rn1],
        );
        let c_qad = match blk_qad {
            Some(counter) => counter,
            None => gemm(b, n.qlr, n.xn, w.qad, w.qad_s, ql, h, &[c_rn1]),
        };
        let kv_deps: &[u32] = if blk_qad.is_some() {
            &[c_rn1, c_qad]
        } else {
            &[c_rn1]
        };
        let blk_ckvd = emit_glm_blk_gemm(
            b,
            c,
            n,
            n.ckvraw,
            n.xn,
            [w.blk_ckvd, w.blk_ckvd_s],
            t,
            [dk, h],
            blk_qad.is_none(),
            kv_deps,
        );
        let c_ckvd = match blk_ckvd {
            Some(counter) => counter,
            None => gemm(b, n.ckvraw, n.xn, w.ckvd, w.ckvd_s, dk, h, &[c_rn1]),
        };
        let c_krr = if dr > 0 {
            gemm(b, n.krr, n.xn, w.krotd, w.krotd_s, dr, h, &[c_rn1])
        } else {
            c_rn1
        };
        // 3 q_a_layernorm, T rows.
        let c_rnq = b.emit(DevOp::RmsNorm, pf_wide_cus(n_cu, t), &[c_qad], |d| {
            d.t[0] = n.qlat;
            d.t[1] = n.qlr;
            d.t[2] = w.gqa;
            d.i[0] = t;
            d.i[1] = ql;
            d.f[0] = eps;
            if pf_norm_q {
                // PLOW_GLM_NORM_Q128: q_b's block-128 activation quant rides the q_a norm.
                d.t[3] = n.qb_xq;
                d.t[4] = n.qb_xs;
                d.i[4] = 128;
            }
        });
        (c_ckvd, c_krr, c_rnq)
    };
    // 4/5 absorbed q_nope and raw q_rope (decode's fusion G, likewise unfused here). Output layout
    // [T][nh_l*DK] is exactly the [b][t][head][DK] the flash indexes with b=1.
    let rowband_q = rowband.then(|| {
        let (c_qn, qlat_s) = band_q
            .expect("PLOW_GLM_ROWBAND_ATTN requires the band projections (PLOW_GLM_SEQ_PAR_PROJ)");
        emit_glm_rowband_q(
            b,
            c,
            n,
            rb.as_ref().expect("declared with the arm"),
            t,
            &all,
            c_qn,
            qlat_s,
        )
    });
    assert!(
        !emit_config::active().glm_mla_w8a8 || (band.is_none() && !rowband && !use_rowsplit),
        "PLOW_GLM_MLA_W8A8 excludes token bands and row-split attention"
    );
    // PLOW_GLM_MLA_MHA: the expanded (MHA) prefill form — kv_b GEMM, D=256 flash with the q
    // RoPE folded in, fused bf16 output straight into o_proj (mla_mha_pf.h, FlashMlaPrefill i6
    // bit 9). Fresh single-chunk prefill only: the device refuses kv_len != t. Dense buckets only.
    let mla_mha =
        emit_config::active().glm_mla_mha && emit_config::active().glm_mla_w8a8 && !sparse;
    let fp8_q = emit_config::active()
        .glm_mla_w8a8
        .then(|| emit_glm_mla_query_w8a8(b, &all, n, w, t, c_rnq, mla_mha, pf_norm_q));
    let c_qa = match fp8_q.map(|(done, _)| (done, done)).or(rowband_q) {
        Some((c_qa, _)) => c_qa,
        None if w.qkva_cat != TENSOR_NONE && emit_config::active().pf_gemm_route_all => {
            crate::kda::emit_pf_gemm_route(
                b,
                if use_rowsplit && a2a { n.qa_tp } else { n.qa },
                n.qlat,
                w.wqa,
                t,
                nh_l * dk,
                ql,
                &[c_rnq],
            )
        }
        // A2A sibling: this rank's band q at every head, straight into the flash's operand.
        None if use_rowsplit && a2a => {
            let ql_b = glm_band_as(b, n.qlat, t, tp, u64::from(ql) * BF16, ".ql");
            let op = pick_tile(t / tp, nh * dk, ql, n_cu, kernelcaps::QuantScheme::None);
            b.emit(op, all.clone(), &[c_rnq], |d| {
                d.t[0] = n.qa_rs;
                d.t[1] = ql_b;
                d.t[2] = w.wqa_full;
                d.i[0] = t / tp;
                d.i[1] = nh * dk;
                d.i[2] = ql;
            })
        }
        None => gemm(
            b,
            if use_rowsplit && a2a { n.qa_tp } else { n.qa },
            n.qlat,
            w.wqa,
            w.wqa_s,
            nh_l * dk,
            ql,
            &[c_rnq],
        ),
    };
    // PLOW_GLM_FUSE_POST: the q RoPE rides the q_rope `GemmMed` store (t3..t5, i3 = first roped
    // column), so its `HeadNormRope` is not emitted.
    let fuse_post = !rowband
        && fp8_q.is_none()
        && emit_config::active().glm_fuse_post
        && dr == 64
        && enc != MoeEnc::Mxfp4
        && !b.packed_prefill_segments()
        && b.token_batch_band().is_none()
        && matches!(
            glm_prefill_projection_op(c, t, nh_l * dr, ql, n_cu, mxfp4_quant(enc)),
            DevOp::GemmMed
        );
    let c_qrr = if fp8_q.is_some() || rowband_q.is_some() {
        c_qa
    } else if fuse_post {
        b.emit(DevOp::GemmMed, all.clone(), &[c_rnq], |d| {
            d.t[0] = n.qr;
            d.t[1] = n.qlat;
            d.t[2] = w.wqr;
            d.t[3] = n.cos;
            d.t[4] = n.sin;
            d.t[5] = n.pos;
            d.i[0] = t;
            d.i[1] = nh_l * dr;
            d.i[2] = ql;
            d.i[3] = 0;
            d.i[4] = 0;
            d.f[0] = eps;
        })
    } else if dr > 0 {
        gemm(b, n.qrr, n.qlat, w.wqr, w.wqr_s, nh_l * dr, ql, &[c_rnq])
    } else {
        c_qa
    };
    // q_rope: dynamic interleaved RoPE over T tokens. i[0]=t is the only change from decode — the
    // per-token angle comes from in.pos[t], which the host already fills for a prefill chunk.
    // The B8 sparse flash ropes q on load (mla_sparse_pf.h), so it reads the raw strip.
    let sparse_b8 = sparse && !glm_fp8_kv() && emit_config::active().glm_dsa_pf_b8;
    let c_qr = if let Some((_, c_qr)) = rowband_q {
        c_qr
    } else if dr == 0 || mla_mha || sparse_b8 {
        c_qa
    } else if fuse_post {
        c_qrr
    } else {
        b.emit(DevOp::HeadNormRope, all.clone(), &[c_qrr], |d| {
            d.t[0] = n.qr;
            d.t[1] = n.qrr;
            d.t[2] = TENSOR_NONE;
            d.t[3] = n.cos;
            d.t[4] = n.sin;
            d.t[5] = n.pos;
            d.i[0] = t;
            d.i[1] = nh_l;
            d.i[2] = dr;
            d.i[3] = 0;
            d.i[4] = 1;
            d.f[0] = eps;
            d.j[0] = 0;
            d.j[1] = KV_MASK_NONE;
        })
    };
    // 7 kv_a_layernorm -> T latent cache rows, written at out_row0 (the chunk base; 0 for a fresh
    //   prompt, rebased by the host for a later chunk exactly as the decode step's row is).
    //   Under [`glm_fp8_kv`]: HeadNormRopeFp8 with no trig (the K3 form) — RMSNorm + quantize +
    //   per-row scale in one pass, T rows; the chunk rebase patches its i[3] (kv_write_row_field).
    let fp8kv = glm_fp8_kv();
    let dcp = n.dcp.enabled();
    assert!(
        !dcp || (fp8kv && band.is_none() && !use_rowsplit && !b.packed_prefill_segments()),
        "PLOW_DCP prefill (t={t}) requires FP8 KV and no token-batch body, row-split or packed \
         prefill: those read the local cache directly"
    );
    let c_rnkv = if fp8kv {
        b.emit(
            DevOp::HeadNormRopeFp8,
            pf_wide_cus(n_cu, t),
            &[c_ckvd],
            |d| {
                d.t[0] = n.ckv[slot];
                d.t[1] = n.ckvraw;
                d.t[2] = w.gkva;
                d.t[5] = n.pos;
                d.t[6] = n.kv_scale[slot];
                d.i[0] = t;
                d.i[1] = 1;
                d.i[2] = dk;
                d.i[3] = 0; // chunk base, patched per chunk
                d.i[4] = 0; // apply RMSNorm before quantizing
                d.i[7] = ctx; // packed-prefill per-slot cache row stride
                d.f[0] = eps;
                d.j[1] = KV_MASK_NONE;
                if dcp {
                    // Staged at row t; not `kv.*`, so the chunk rebase leaves i[3] at 0.
                    d.t[0] = n.dcp_ckv_st;
                    d.t[6] = n.dcp_scale_st;
                }
            },
        )
    } else {
        b.emit(DevOp::RmsNorm, pf_wide_cus(n_cu, t), &[c_ckvd], |d| {
            d.t[0] = n.ckv[slot];
            d.t[1] = n.ckvraw;
            d.t[2] = w.gkva;
            d.i[0] = t;
            d.i[1] = dk;
            d.i[7] = ctx; // packed-prefill per-slot cache row stride
            d.f[0] = eps;
        })
    };
    // 8 k_rope: T rows of the shared (1-head) rope key, straight into the rope cache.
    let c_krd = if dr == 0 {
        c_rnkv
    } else {
        b.emit(DevOp::HeadNormRope, all.clone(), &[c_krr], |d| {
            d.t[0] = n.krot[slot];
            d.t[1] = n.krr;
            d.t[2] = TENSOR_NONE;
            d.t[3] = n.cos;
            d.t[4] = n.sin;
            d.t[5] = n.pos;
            d.i[0] = t;
            d.i[1] = 1;
            d.i[2] = dr;
            d.i[3] = 0;
            d.i[4] = 1;
            d.i[7] = ctx; // packed-prefill per-slot cache row stride
            d.f[0] = eps;
            d.j[0] = 0;
            d.j[1] = KV_MASK_NONE;
            if dcp {
                d.t[0] = n.dcp_krot_st;
            }
        })
    };
    let (c_rnkv, c_krd) = if dcp {
        let c_sc = emit_glm_dcp_scatter(b, n, slot, t, false, &[c_rnkv, c_krd]);
        (c_sc, c_sc)
    } else {
        (c_rnkv, c_krd)
    };
    // 9 FLASH_MLA_PREFILL. Operands are the decode twin's, with ONE reinterpretation: i[4] carried
    //   `nsplit` and now carries `n_tok`. That is forced, not opportunistic — nsplit MUST be 1 here,
    //   because under a per-token causal bound an early token's later splits cover nothing and an
    //   empty split emits l=0 for the merge to divide by (runtime/amd/op_attention.h, the
    //   d_flash_mla_prefill header). Prefill has n_tok*n_grp work items and does not need the split.
    //
    //   SPARSE (PLOW_GLM_DSA_PF): the per-query selector this comment used to say did not exist
    //   is ops 117/118/119 below — T-row indexer score, per-row exact top-k, and the per-64-query
    //   UNION table the V2 flash's GATHER arm walks (t7). The blocker was never the flash kernel;
    //   it was that `IndexScore` scores ONE query and `IndexSelect` emits ONE row, so a gather
    //   against them gave every query the LAST token's selection. Dense stays the arm at every
    //   bucket the gate does not cover (`glm_dsa_pf_bucket`), and a sparse blob run WITHOUT the V2
    //   routing degrades to dense (the 8-wave kernel ignores t7) rather than corrupting.
    // B2's head-batched gather fills the 64 M-rows with (8 queries x 8 heads); a shard with
    // any other per-rank head count has no row map, so those configs stay dense.
    //
    // Shared layers consume the last full layer's union. Ragged chunks must patch the
    // selection chain and flash to the same live row count: both derive causal query
    // positions and the union header from it (see plowrt::exec::kvrow).
    // The selection decision (`sparse`, `idx_chain`) is taken above the input norm.
    let c_sel_pf = if idx_chain {
        Some(emit_glm_dsa_prefill_select(
            b,
            c,
            n,
            w,
            slot,
            ctx,
            t,
            &all,
            &[c_rn1, c_rnq],
            xgate,
            xr_cus,
            sparse,
            proj_g.and_then(|(_, gi)| gi),
            fp8_q.map(|(_, quant)| quant),
        ))
    } else {
        None
    };
    // OFOLD (fusion-audit seam 1): flash writes normalized bf16 partials (i[6]), the merge
    // packet disappears, o_proj becomes the fused W_ofold GEMM. Refuse the arms it cannot
    // compose with rather than silently downgrade — both would corrupt (sparse/fp8kv own
    // t7/i6 meanings on their packets).
    //
    // `t >= 2048` MIRRORS THE HOST'S V2 ROUTING GUARD (exec/amd.rs derive_segments:
    // `v2 = env && prog.t >= 2048`): a smaller bucket runs the 8-WAVE kernel, which ignores
    // i[6] and leaves unnormalized f32 partials — the fused GEMM then reads them as bf16 and
    // every short prompt serves garbage (measured: '!!!!' on the quality gate, which rides
    // the t=128 bucket, while the t>=2048 amd-bench runs looked plausible). Small buckets
    // keep the split merge+o_proj emit; the two arms coexist per bucket in one blob.
    // Per-bucket policy when BOTH knobs are on: ofold owns t in [2048, 8192) (measured
    // -4.0% @4k vs ns2's -3.2%) and the causal KV-split owns t >= 8192 (measured -7.7/-9.2%
    // @8k/16k vs ofold's -4.1%) — they are mutually exclusive on a bucket because the fold
    // consumes the UN-SPLIT l (ns==1 is its premise).
    let ofold = glm_ofold(enc) && t >= 2048 && !(glm_pf_ns() > 1 && t >= 8192);
    assert!(
        !(ofold && (sparse || fp8kv)),
        "PLOW_GLM_OFOLD=1 cannot combine with PLOW_GLM_DSA_PF or PLOW_GLM_FP8_KV: the ofold \
         epilogue is the dense V2 arm's i[6], and the fused GEMM reads bf16 partials. Unset one."
    );
    // The band's decode fold rewrites O rows [0, band) behind the prefill fold; under ofold
    // there is no prefill fold to order behind. A sparse bucket takes the packed topology only
    // with the span-aware chain (`glm_sparse_spans`) — `glm_emit_full` filters, this is the
    // backstop.
    assert!(
        band.is_none() || !ofold,
        "token-batch body cannot carry the ofold epilogue (t={t})"
    );
    assert!(
        !(sparse && b.packed_prefill_segments()) || glm_sparse_spans(c),
        "packed sparse prefill (t={t}) requires PLOW_PACKED_SPARSE_PF=1 with PLOW_GLM_INDEX_TP=1, \
         an unpooled indexer and FP8 KV"
    );
    let mut fl_deps = vec![c_qa, c_qr, c_rnkv, c_krd];
    if let Some(d) = c_sel_pf {
        fl_deps.push(d);
    }
    if mla_mha {
        assert!(
            !fp8kv
                && !sparse
                && !dcp
                && !use_rowsplit
                && band.is_none()
                && !b.packed_prefill_segments()
                && dr == 64
                && dk == 512
                && vd == 256
                && nh_l == 8,
            "PLOW_GLM_MLA_MHA (t={t}) requires dense BF16-KV single-chunk TP8 prefill"
        );
        let quant = b.emit(
            DevOp::QuantFp8Block128,
            glm_quant128_cus(&all, t, dk),
            &[c_rnkv],
            |d| {
                d.t[..3].copy_from_slice(&[n.ckv_xq, n.ckv[slot], n.ckv_xs]);
                d.i[..2].copy_from_slice(&[t, dk]);
            },
        );
        fl_deps.push(b.emit(DevOp::GemmFp8Block128, all.clone(), &[quant], |d| {
            d.t[..5].copy_from_slice(&[n.kvx, n.ckv_xq, w.kvb, n.ckv_xs, w.kvb_s]);
            d.i[..4].copy_from_slice(&[t, nh_l * 448, dk, 16]);
        }));
    }
    // Causal KV-split (PLOW_GLM_PF_NS, V2 flash only): items become (q-tile, head, split),
    // each split a ceil-equal share of ITS tile's causal range — what fixes the tail-round
    // quantization (1024 items on 304 CUs = 3.37 rounds, 34% of the machine idle inside the
    // packet, 8k trace). i[6] carries it on the DENSE arm only; the sparse arm owns i[6]=cap.
    // Small dense FP8 rungs use a separate four-wave object; fj[2] carries its
    // split capacity and the runtime rebases it together with the matching merge.
    // A body's flash runs the packed per-span arm, which has no KV-split axis; the fold must
    // expect ONE partial per row, as under the global packed emit (`glm_small_pf_split_cap`).
    let small_pf_ns = if band.is_some() {
        1
    } else {
        glm_small_pf_split_cap(c, n_cu, t, b.packed_prefill_segments())
    };
    let sparse_sel = if b.packed_prefill_segments() || b.rowsplit_attn() {
        n.iidx_pf
    } else {
        n.iuni
    };
    assert!(
        !sparse_b8
            || (emit_config::active().glm_mla_w8a8
                && nh_l == 8
                && dr == 64
                && dk == 512
                && !dcp
                && !use_rowsplit
                && !b.packed_prefill_segments()),
        "PLOW_GLM_DSA_PF_B8 requires the W8A8 MLA TP8 single-chunk sparse prefill"
    );
    let pf_ns = if fp8kv && !sparse {
        small_pf_ns
    } else if fp8kv || sparse || t < 2048 || ofold {
        1 // ofold owns this bucket: the fold consumes the un-split l (ns==1 premise)
    } else {
        glm_pf_ns()
    };
    if dcp {
        let g = emit_glm_dcp_gather(b, xgate, n, slot, false, t, ctx, &fl_deps.clone());
        fl_deps.push(g);
    }
    let c_uv = if use_rowsplit && a2a {
        emit_glm53_a2a_attn(b, c, n, w, t, ctx, slot, &fl_deps, xgate, xr_cus)
    } else if use_rowsplit {
        emit_glm_rowsplit_attn(
            b,
            c,
            n,
            w,
            rb.as_ref(),
            t,
            ctx,
            slot,
            fp8kv,
            sparse_sel,
            &fl_deps,
            xgate,
            xr_cus,
        )
    } else {
        let c_fl = b.emit(
            if fp8kv {
                DevOp::FlashMlaPrefillFp8
            } else {
                DevOp::FlashMlaPrefill
            },
            all.clone(),
            &fl_deps,
            |d| {
                d.t[0] = n.opart;
                d.t[1] = n.mlpart;
                d.t[2] = n.qa;
                d.t[3] = if dr > 0 { n.qr } else { n.qa };
                d.t[4] = n.ckv[slot];
                d.t[5] = if dr > 0 { n.krot[slot] } else { n.ckv[slot] };
                d.t[6] = n.kvlen;
                if fp8kv {
                    d.t[7] = n.kv_scale[slot];
                    if small_pf_ns > 1 && !sparse {
                        d.j[1] = small_pf_ns;
                    }
                    if sparse {
                        // The selection the gather walks: the per-8-query union table, or — under
                        // the packed topology, which emits no union — the TP indexer's per-row
                        // selection (`emit_glm_dsa_prefill_select`).
                        d.j[0] = sparse_sel + 1;
                        d.i[6] = glm_dsa_pf_cap(c, ctx);
                    }
                } else if sparse {
                    d.t[7] = n.iuni; // the union table; its presence selects the GATHER arm
                    d.i[6] = glm_dsa_pf_cap(c, ctx);
                    if sparse_b8 {
                        // mla_sparse_pf.h: normalized bf16 latent straight into `olat`, no merge;
                        // raw q rope (t3) roped on load with t1=cos, i7=sin (demoted handle).
                        d.t[0] = n.olat;
                        d.t[1] = n.cos;
                        d.t[3] = n.qrr;
                        d.i[6] |= 1 << 31;
                    }
                } else if ofold {
                    // Dense V2 arm bitfield, bit 8: the W_ofold fused epilogue (normalized bf16
                    // partials for the fused o-GEMM; requires ns==1 — the fold consumes the
                    // un-split l). Low 8 bits stay 0 (unsplit). manifest `requires` PLOW_GLM_OFOLD.
                    d.i[6] = 1 << 8;
                } else if pf_ns > 1 {
                    // Dense V2 arm bitfield, low 8 bits: the causal KV-split ns.
                    // manifest `requires` PLOW_MLA_PF_NS.
                    d.i[6] = pf_ns;
                }
                d.i[0] = 1; // n_batch (single sequence per prefill chunk)
                d.i[1] = nh_l; // PER-RANK heads
                d.i[2] = ctx; // kv_stride
                d.i[3] = if dr == 0 { 1u32 << 31 } else { 0 };
                d.i[4] = t; // n_tok — the slot decode used for nsplit
                d.i[5] = KV_MASK_NONE;
                d.i[7] = if sparse_b8 {
                    n.sin
                } else {
                    glm_gf_prefill(ctx, nh_l)
                };
                d.f[0] = c.attn_scale;
                if mla_mha {
                    d.t[0] = n.oat;
                    d.t[1] = n.pos;
                    d.t[2] = n.qb;
                    d.t[3] = n.kvx;
                    d.t[4] = n.cos;
                    d.t[5] = n.krot[slot];
                    d.i[6] = 1 << 9;
                    d.i[7] = n.sin; // demoted tensor handle (the t slots are full)
                }
                if dcp {
                    // The owner gather assembled the prefix at its global rows, so every flash arm
                    // (dense small buckets, the interpreter and native sparse routes) reads it at the
                    // same `kv_stride = ctx` and global selection it read the replicated cache at.
                    d.t[4] = n.dcp_pckv;
                    d.t[5] = n.dcp_pkrot;
                    d.t[7] = n.dcp_pscale;
                }
            },
        );
        // 10 FUSED MLA MERGE+FOLD, nsplit=1. The partials are [b][t][head][nsplit][DK] and the fold
        //    indexes them as (b*n_head + h) — so the token axis is folded into i[0]: n_batch := 1*t.
        //    That is the same identity the flash uses (`qrow = (b*n_tok + t)*n_head`), not a trick.
        //    At nsplit=1 the online-softmax merge is a pass-through and the op is purely the W_uv fold,
        //    which is why the separate OUvFold opcode is not emitted: MlaMergeFold subsumes it and the
        //    AMD prefill object carries both, so this costs one dependency gate less.
        //    Same sizing rule as decode. INERT at every real prefill bucket: `bh = t*nh_l` and
        //    `bh*8 > n_cu` for any t >= 16, so VT is 256, `need = bh >= 256` and the clamp hands the
        //    whole machine straight back. It is here so the invariant does not have to be rediscovered
        //    on this emitter the way `emit_xreduce`'s sizing had to be (knob-contract §7c).
        // Under OFOLD the merge packet does not exist: the flash's normalized bf16 partials ARE
        // the fused GEMM's A operand, so the o-GEMM deps straight on the flash.
        let native_fold = emit_config::active().glm_fold_lt() && t >= 2048;
        if native_fold {
            assert!(
            crate::emit_is_amd()
                && b.n_cu() == 304
                && c.tp == 8
                && nh_l == 8
                && dk == 512
                && vd == 256
                && (1..8).contains(&pf_ns)
                && !ofold,
            "native MLA fold requires gfx942 TP8 latent512/value256, splits<8, and no ofold fusion"
        );
        }
        if ofold || mla_mha {
            c_fl
        } else if emit_config::active().glm_mla_w8a8 {
            emit_glm_mla_value_w8a8(b, &all, n, w, t, pf_ns, c_fl, sparse_b8)
        } else {
            let counter = b.emit(
                DevOp::MlaMergeFold,
                if native_fold {
                    vec![0]
                } else {
                    mla_fold_cus(&all, t * nh_l, vd)
                },
                &[c_fl],
                |d| {
                    d.t[0] = n.oat;
                    d.t[1] = n.opart;
                    d.t[2] = n.mlpart;
                    d.t[3] = w.wuv;
                    d.i[0] = t;
                    d.i[1] = nh_l;
                    d.i[2] = vd;
                    // nsplit: 1 unless the causal KV-split is on — its dead splits carry
                    // m=-inf/l=0, which this merge weighs 0 branch-free (the "empty split"
                    // precondition the old comment described predates that merge rewrite).
                    d.i[4] = pf_ns;
                    d.i[5] = u32::from(native_fold);
                },
            );
            if native_fold {
                b.isolate(counter);
            }
            counter
        }
    };
    // TOKEN-BATCH BODY: the band rows take the batched decode attention chain over the same
    // projections. Its fold writes O rows [0, band) AFTER the prefill fold has written all T
    // rows (the two chains share `opart`/`mlpart`), so o_proj below depends on the band fold.
    let c_uv = match band {
        Some(bw) => emit_glm_band_attention(
            b,
            c,
            n,
            w,
            slot,
            ctx,
            bw,
            &all,
            eps,
            ql,
            h,
            c_rn1,
            c_rnq,
            c_sel_pf,
            proj_g
                .and_then(|(_, gi)| gi)
                .filter(|_| sparse)
                .map(|g| (n.widx_pf, g)),
            &[c_qa, c_qr, c_rnkv, c_krd],
            c_uv,
        ),
        None => c_uv,
    };
    // 12 o_proj, row-parallel over this rank's head shard. Under TP the [T,hidden] partial goes
    //    through the TWO-SHOT all-reduce (reduce-scatter + all-gather), not decode's one-shot: the
    //    partial is bandwidth-bound at T rows, so the two-shot moves ~tp/2x less over the fabric
    //    (see the design notes). `emit_xreduce(decode=false)` is that path, already in the tree.
    //
    //    Under GLM_LINEAR_FP8 `w.wo`/`w.wo_s` are the CHECKPOINT's block-fp8 bytes and its
    //    [128,128] weight_scale_inv grid, not the bf16 the prep dequantises to — the same pair the
    //    decode emitter binds to `GemvFp8Blk` (44). This is the T-row arm; before it existed
    //    `declare_glm_rows` refused the combination rather than put a bf16 `Gemm` on fp8 bytes.
    //    It is on the DENSE layers too: `emit_glm_dense_block_prefill` calls this same emitter.
    let lin_fp8 = glm_linear_fp8(enc);
    let oproj = |b: &mut Builder, out: u32, deps: &[u32]| -> u32 {
        if ofold {
            // Fused W_ofold GEMM: A = the flash's normalized bf16 partials in the opart
            // allocation ([T, nh_l*DK] row-major), K = nh_l*DK. Replaces merge + o_proj.
            gemm(b, out, n.opart, w.wofold, TENSOR_NONE, h, nh_l * dk, deps)
        } else if let Some(counter) = emit_glm_blk_gemm(
            b,
            c,
            n,
            out,
            n.oat,
            [w.blk_wo, w.blk_wo_s],
            t,
            [h, nh_l * vd],
            true,
            deps,
        ) {
            counter
        } else if emit_config::active().glm_oproj_w8a8 {
            emit_glm_oproj_w8a8(b, &all, n, out, w.wo, w.wo_s, t, h, nh_l * vd, deps)
        } else if lin_fp8 {
            emit_pf_gemm_fp8_blk(b, &all, out, n.oat, w.wo, w.wo_s, t, h, nh_l * vd, deps)
        } else if lt_ext.o_proj && enc != MoeEnc::Mxfp4 {
            emit_glm_lt_ext(b, c, out, n.oat, w.wo, t, t, [h, nh_l * vd], deps)
        } else {
            if w.qkva_cat != TENSOR_NONE && emit_config::active().pf_gemm_route_all {
                crate::kda::emit_pf_gemm_route(b, out, n.oat, w.wo, t, h, nh_l * vd, deps)
            } else {
                gemm(b, out, n.oat, w.wo, w.wo_s, h, nh_l * vd, deps)
            }
        }
    };
    // Banding is bf16-GEMM-only: the five tiled bf16 wrappers carry c_row0 (i[5]); the
    // block-fp8 and MXFP4 GEMM families do not, and banding them would silently overwrite
    // band 0's rows.
    // (ofold also forces kb=1: the banded arm's inline GEMMs hardcode oat/wo.)
    let blk_oproj = w.blk_wo != TENSOR_NONE && (2048..=8192).contains(&t);
    let kb = if lin_fp8
        || enc == MoeEnc::Mxfp4
        || ofold
        || blk_oproj
        || emit_config::active().glm_oproj_w8a8
    {
        1
    } else {
        xr_band_k(t)
    };
    if sp {
        // Sequence-parallel attention seam: reduce-scatter the o_proj partial in place, residual
        // and post_attention_layernorm on the owned band, all-gather the normed rows.
        assert!(
            kb == 1,
            "PLOW_GLM_SEQ_PAR cannot combine with PLOW_GLM_XR_BAND"
        );
        if rowband {
            // Row-band arm: the fold already wrote this rank's `[T/8][nh][vd]` rows, so the
            // full-width o_proj writes the band the reduce-scatter would have left in `og_tp`.
            assert!(
                !raw_output,
                "row-band attention has no raw_output (mHC) arm"
            );
            let rb = rb.as_ref().expect("declared with the arm");
            let og_band = glm_band(b, n.og_tp, t, tp, h as u64 * 2);
            let c_p = emit_glm_lt_ext(
                b,
                c,
                og_band,
                rb.oat,
                rb.wo,
                t,
                t / tp,
                [h, nh * vd],
                &[c_uv],
            );
            let c_res = glm_sp_residual(b, t, tp, h, n.xmid, x_in, n.og_tp, &[c_p]);
            return glm_sp_norm_gather(
                b,
                n,
                t,
                tp,
                h,
                eps,
                n.xn2,
                n.xmid,
                w.gpost,
                &[c_res],
                xgate,
                xr_cus,
            );
        }
        let c_p = oproj(b, n.og_tp, &[c_uv]);
        let c_rs = crate::emit_xreduce_scatter(
            b,
            xgate,
            xr_cus,
            &[c_p],
            n.og_tp,
            t * h,
            tp,
            0,
            None,
            None,
        );
        if raw_output {
            // mHC band seam: the caller reads this rank's band of `og_tp`.
            return c_rs;
        }
        if emit_config::active().glm_fuse_seam_rn {
            let c_n =
                glm_sp_residual_norm(b, n, t, tp, h, eps, n.xmid, x_in, n.og_tp, w.gpost, &[c_rs]);
            return crate::emit_xall_gather(
                b,
                xgate,
                xr_cus,
                &[c_n],
                &[(n.xn2, t * h, 3 * n.slot_b)],
                tp,
            );
        }
        let c_res = glm_sp_residual(b, t, tp, h, n.xmid, x_in, n.og_tp, &[c_rs]);
        return glm_sp_norm_gather(
            b,
            n,
            t,
            tp,
            h,
            eps,
            n.xn2,
            n.xmid,
            w.gpost,
            &[c_res],
            xgate,
            xr_cus,
        );
    }
    let xr_deps: Vec<u32> = if tp > 1 && kb > 1 {
        // BANDED TP seam (see emit_xreduce_twoshot_band): K row-band o_proj GEMMs, each
        // feeding its own two-shot — band 0's fabric transfer overlaps bands 1..K-1's
        // compute. a_row0/c_row0 keep the bands inside the ONE og_tp partial, so the
        // per-band slot/e0 arithmetic below is the same [T,h] layout the unbanded emit uses.
        let rows = t / kb;
        // CU-SUBSET SCHEDULING (see `xr_band_cus`): the band collectives run on a PREFIX of
        // `xr_cus` so the workgroups outside it walk past them on the global queue and claim
        // the next band's o_proj. The producer keeps `all` — it is a plain counter-gated
        // packet, so whatever workgroups are free drain its 304 slices.
        let bcus = xr_band_cus(xr_cus);
        (0..kb)
            .map(|i| {
                let op = pick_tile(rows, h, nh_l * vd, n_cu, mxfp4_quant(enc));
                let c_p = b.emit(op, all.clone(), &[c_uv], |d| {
                    d.t[0] = n.og_tp;
                    d.t[1] = n.oat;
                    d.t[2] = w.wo;
                    if enc == MoeEnc::Mxfp4 {
                        d.t[3] = w.wo_s;
                    }
                    d.i[0] = rows;
                    d.i[1] = h;
                    d.i[2] = nh_l * vd;
                    d.i[4] = i * rows; // a_row0
                    d.i[5] = i * rows; // c_row0
                    d.f[0] = eps;
                });
                emit_xreduce_twoshot_band(
                    b,
                    xgate,
                    &bcus,
                    &[c_p],
                    n.attn,
                    rows * h,
                    tp,
                    0, // region base — the band offset rides in e0 (loader infers slot_bytes from max i2)
                    i * rows * h,
                    None,
                )
            })
            .collect()
    } else if tp > 1 {
        let c_p = oproj(b, n.og_tp, &[c_uv]);
        if xr_res_fold() {
            // XR+Residual fold: the all-gather writes xmid = x_in + reduced directly and the
            // Residual packet below is not emitted. Same packet fields as emit_xreduce plus
            // t1/t2 — kb==1 through the band fn is the proven-identical emit shape.
            vec![emit_xreduce_twoshot_band(
                b,
                xgate,
                xr_cus,
                &[c_p],
                n.attn,
                t * h,
                tp,
                0,
                0,
                Some((x_in, n.xmid)),
            )]
        } else {
            vec![emit_xreduce(
                b,
                xgate,
                false,
                xr_cus,
                c_p,
                n.attn,
                t * h,
                tp,
                0,
            )]
        }
    } else {
        vec![oproj(b, n.attn, &[c_uv])]
    };
    if raw_output {
        return if xr_deps.len() == 1 {
            xr_deps[0]
        } else {
            b.emit(DevOp::Nop, vec![0], &xr_deps, |_| {})
        };
    }
    // 13/14 post-attn residual + post_attention_layernorm. The decode path can fuse these into one
    //   AddNorm (fusion B1, opt-in); prefill keeps them split for the same reason the dense path
    //   does — T rows already parallelise the norm, so the fusion buys a gate and costs the
    //   byte-identity that made B1 opt-in in the first place. Under the XR_RES fold the
    //   Residual was folded into the collective above and the norm gates on the XR directly.
    let folded_attn = tp > 1 && kb == 1 && xr_res_fold();
    let rs_deps: Vec<u32> = if folded_attn {
        xr_deps
    } else {
        vec![
            b.emit(DevOp::Residual, pf_wide_cus(n_cu, t * h), &xr_deps, |d| {
                d.t[0] = n.xmid;
                d.t[1] = x_in;
                d.t[2] = n.attn;
                d.i[0] = t * h;
                d.f[0] = 1.0;
            }),
        ]
    };
    b.emit(DevOp::RmsNorm, pf_wide_cus(n_cu, t), &rs_deps, |d| {
        d.t[0] = n.xn2;
        d.t[1] = n.xmid;
        d.t[2] = w.gpost;
        d.i[0] = t;
        d.i[1] = h;
        d.f[0] = eps;
    })
}

/// Emit ONE MoE (sparse) decoder block for a PREFILL bucket of `t` rows: MLA attention at T rows
/// then the TOKEN-SORTED grouped-expert FFN. Returns the combine's completion dep; writes `x_out`.
///
/// The FFN here is not the decode FFN with a row loop — it is a different decomposition, and it has
/// to be. Decode routes ONE token, so `top_k` expert packets each stream one expert's weights for a
/// single activation row: pure weight bandwidth, no reuse to find. At T rows the same experts are
/// hit by many tokens, so the win is to SORT the `T*k` (token, expert) slots by expert and run one
/// grouped GEMM whose A operand is gathered — every expert's weights cross HBM once for all the
/// tokens that chose it. That is what ops 83-87 implement and why they are separate opcodes rather
/// than a row count on ops 45/46.
///
/// The pieces that are NOT expert-routed stay ordinary prefill GEMMs: the router score is a plain
/// `[T,n_exp]` `Gemm` (the top-k tail is the only new router op), and the shared expert is
/// `GemmGlu` + `Gemm` on bf16 weights.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm_block_prefill(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    slot: usize,
    ctx: u32,
    t: u32,
    enc: MoeEnc,
    x_in: u32,
    x_out: u32,
    pre: &[u32],
    xgate: &mut u32,
    xr_cus: &[u32],
    band: Option<u32>,
) -> u32 {
    let c_rn2 = emit_glm_mla_prefill(
        b, c, n, slot, ctx, t, enc, x_in, pre, false, xgate, xr_cus, band,
    );
    emit_glm_moe_ffn_prefill(
        b,
        c,
        n,
        slot,
        t,
        enc,
        x_out,
        c_rn2,
        xgate,
        xr_cus,
        false,
        None,
        GLM_ROUTER_FLAGS,
    )
}

/// The grouped-MoE prefill scratch, and the row bound that sizes it.
pub(crate) struct MoePfScratch {
    /// `[T*k, H]` f32 expert output the combine reduces (or the `MoePfFuse::Det` fixed-point form).
    pub(crate) part: u32,
    /// `MoeAlignPf`'s per-expert row-count table.
    pub(crate) meta: u32,
    /// Per-GATHERED-ROW maps: which token a row came from, which partial it scatters to, and the
    /// router gate that scales it.
    pub(crate) row_token: u32,
    pub(crate) row_partidx: u32,
    pub(crate) row_gate: u32,
    /// The gathered GLU output the DOWN GEMM consumes, and its E8M0 scale rows under A4W4.
    pub(crate) fu_g: u32,
    pub(crate) fu_scale: u32,
}

/// Declare the grouped-MoE prefill scratch for `rows` tokens.
///
/// Split out of `declare_glm_rows_batched` so a family with its own tensor table can size this
/// buffer set the same way rather than re-deriving it. The sizing is the part worth sharing: the
/// padded row bound below is not `T*k`, and every wrong answer here is an out-of-bounds DEVICE
/// write, which is silent at small expert counts and certain at 384.
#[allow(clippy::too_many_arguments)]
pub(crate) fn declare_moe_pf_scratch(
    b: &mut Builder,
    rows: u64,
    h: u32,
    tk: u32,
    tk_all: u32,
    e_all: u32,
    imoe_e: u32,
    enc: MoeEnc,
) -> MoePfScratch {
    let ac = |b: &mut Builder, n: &str, sz: u64| b.tensor(&format!("act.{n}"), sz);
    let part_pf = match moe_pf_fuse(tk) {
        MoePfFuse::Det => rows * h as u64 * 8,
        MoePfFuse::None => rows * (tk * h) as u64 * F32,
    };
    let part = ac(b, "part", part_pf.max((tk * h) as u64 * F32));
    let (meta, row_token, row_partidx, row_gate, fu_g, fu_scale) =
        if rows > 1 || emit_config::active().glm_moe_resident() {
            let pad_rows = rows * tk_all as u64 + (e_all * (MPF_BM - 1)) as u64;
            let fug_bytes = match enc {
                MoeEnc::Mxfp4 => pad_rows * (imoe_e / 2) as u64,
                _ => pad_rows * imoe_e as u64 * BF16,
            };
            const ALIGN_BLOCKS: u64 = 64;
            let align_extra = if emit_config::active().moe_align_par && rows >= 1024 {
                ALIGN_BLOCKS * e_all as u64
            } else {
                0
            };
            (
                ac(b, "moe_meta", ((3 * e_all + 1) as u64 + align_extra) * I32),
                ac(b, "moe_rowtok", pad_rows * I32),
                ac(b, "moe_rowpart", pad_rows * I32),
                ac(b, "moe_rowgate", pad_rows * F32),
                ac(b, "moe_fug", fug_bytes),
                if enc == MoeEnc::Mxfp4 {
                    ac(b, "moe_fuscale", pad_rows * (imoe_e / MX_BLOCK) as u64)
                } else {
                    TENSOR_NONE
                },
            )
        } else {
            (
                TENSOR_NONE,
                TENSOR_NONE,
                TENSOR_NONE,
                TENSOR_NONE,
                TENSOR_NONE,
                TENSOR_NONE,
            )
        };
    MoePfScratch {
        part,
        meta,
        row_token,
        row_partidx,
        row_gate,
        fu_g,
        fu_scale,
    }
}

/// Emit ONE MoE FFN for a PREFILL bucket of `t` rows, given the attention output's completion dep
/// `c_rn2` (`n.xn2`, the post-attention norm, already written by the caller). Writes `x_out` — or,
/// under `raw_output`, the TP-reduced sum BEFORE residualization, into `n.attn` instead, mirroring
/// [`emit_glm_mla_prefill`]'s own `raw_output` convention exactly (same destination tensor, same
/// zero-residual combine, same `Nop`-joined multi-band completion) so GLM-5.3's hyperconnection
/// wrap can read it. Returns the completion dep.
///
/// Extracted from [`emit_glm_block_prefill`] (GLM-5.2's whole-block prefill emitter, which now
/// just calls this with `raw_output=false` and stays byte-identical) so GLM-5.3's `emit_glm53_program`
/// can call the SAME wide, `pick_tile`-based prefill MoE body GLM-5.2 already uses, instead of
/// (as it did before this fix) routing through [`emit_glm_moe_ffn`]'s `rows > 1` branch — which is
/// the BATCHED-DECODE seam ([`emit_glm_moe_ffn_rows`]), never meant for a genuine prefill bucket
/// wider than `PLOW_GEMV_MAXM` (16): its router-gate/shared-expert projections are `Gemv`-family
/// ops whose PREFILL object is always compiled at `op_gemm.h`'s hard `PLOW_GEMV_MM=1` default —
/// confirmed in `runtime/CMakeLists.txt`, where the `PLOW_GEMV_WALK`/`PLOW_DECODE_BATCH` axes that
/// widen it apply ONLY to the decode build, never prefill. A `t=8192` GLM-5.3 prefill chunk through
/// that seam was refused at load by `check_gemv_capacity` ("packet's widest GEMV asks for M=8192
/// rows, but ... was compiled PLOW_GEMV_MM=1") — correctly: the kernel has no outer loop over
/// `M > 16`, so it is not a build-flag gap, there is no object that could have served it.
#[allow(clippy::too_many_arguments)]
/// Partition count of the native MoE align (`PLOW_GLM_MOE_NATIVE_ALIGN`), 64 or 304. At 8192 rows
/// 64 measured 90.0 us per layer and 304 118.2 (the single-workgroup prefix grows faster than the
/// scatter shrinks).
pub(super) const GLM_MOE_NATIVE_ALIGN_NPART: u32 = 64;

pub(crate) fn emit_glm_moe_ffn_prefill(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    slot: usize,
    t: u32,
    enc: MoeEnc,
    x_out: u32,
    c_rn2: u32,
    xgate: &mut u32,
    xr_cus: &[u32],
    raw_output: bool,
    shared_pre: Option<u32>,
    router_flags: u32,
) -> u32 {
    let all = b.all();
    let one = vec![0u32];
    let n_cu = b.n_cu();
    // IS THE ROUTER MICROSCALED? Read from whether the caller bound a router SCALE, not from `enc`.
    // `enc` describes the EXPERTS. GLM prequantises its router alongside them and binds `wr_s`;
    // DeepSeek-V4.1 ships `ffn.gate.weight` as BF16 next to MXFP4 experts and has no scale to bind.
    // Keying on `enc` emitted the MXFP4 arm with a null scale operand, and that arm writes nothing.
    let router_mx = enc == MoeEnc::Mxfp4 && !c.quark_mixed && n.lw[slot].wr_s != TENSOR_NONE;
    let (h, e, tk, imoe) = (c.hidden, c.n_exp, c.top_k, c.moe_inter);
    let tp = c.tp;
    let imoe_l = imoe / tp;
    // EP: routed experts are distributed WHOLE across ranks (n_exp/tp per rank, full moe_inter), so
    // no rank ever runs a CU-starved fragment of an expert. Without EP they are TP-sliced. Identical
    // rule to the decode block — the grouped prefill GEMM resolves its weight bases from the same
    // expert_weight_table, and the host binds NULL for a non-local expert either way.
    let imoe_e = if c.ep { imoe } else { imoe_l };
    let w = &n.lw[slot];
    let lt_ext = glm_lt_pf_ext().at(t);
    // EXPERT-COUNT BOUND. Two LDS carves scale with n_exp and neither is checked on device: the
    // align op's `cnt[n_exp] | cur[n_exp] | tot` and the router tail's `scores[n_exp] | keys[n_exp]`.
    // Both fit the AMD raw arena at 384 (the largest, keys, is 384*8 = 3 KiB against ~144 KiB), which
    // is the number Kimi K2.7 actually routes; `d_moe_align_pf`'s header states the bound it was
    // written for as 512. Asserting it HERE is the only place it can be checked at all — the kernel
    // sizes from the runtime operand and would just overrun. Note the sm_120 twin hardcodes
    // `PLOW_MOE_MAXE 256` (runtime/nvidia/op_moe.cuh), so this family is gfx950-only past 256.
    const MOE_PF_MAX_EXPERTS: u32 = 512;
    assert!(
        e <= MOE_PF_MAX_EXPERTS,
        "n_routed_experts={e} exceeds the grouped MoE prefill LDS bound of {MOE_PF_MAX_EXPERTS} \
         (the align histogram and the router key array are both carved from the shared arena)"
    );
    let gemm = |b: &mut Builder,
                out: u32,
                x: u32,
                wt: u32,
                sc: u32,
                nn: u32,
                k: u32,
                deps: &[u32]|
     -> u32 {
        // Same fix as the sibling emitter above: the fp4 prefill GEMM goes through `pick_tile`
        // like every other encoding, instead of being pinned to the object's default tile.
        let op = glm_prefill_projection_op(c, t, nn, k, n_cu, mxfp4_quant(enc));
        b.emit(op, all.clone(), deps, |d| {
            d.t[0] = out;
            d.t[1] = x;
            d.t[2] = wt;
            if enc == MoeEnc::Mxfp4 {
                d.t[3] = sc;
            }
            d.i[0] = t;
            d.i[1] = nn;
            d.i[2] = k;
        })
    };

    // 15a router SCORE: the [T, n_exp] logit matrix is an ordinary tiled GEMM — the router split's
    //     decode half was already "the ordinary multi-CU GEMV", and this is its T-row twin.
    //     Emitted below, once `det` is known (the band router needs it off).
    // 15b router TOP-K tail, block-per-token. Bit-identical PER TOKEN to the decode tail (the kernel
    //     is literally that kernel under a token loop), so the 8-of-384 selection a prefill chunk
    //     makes is the selection decode would have made for the same row.
    // PLOW_MOE_PF_DET: this packet also zeroes the [T, H] f64 accumulator op 86 will add into.
    // It is the earliest packet of the MoE chain (router -> align -> GLU -> DOWN), so the
    // existing edges already order the zero before every writer — no new packet, no new gate.
    // `tk.is_power_of_two()` is what makes `tok = pidx >> log2(k)` exact.
    let resident = emit_config::active().glm_moe_resident();
    let native_moe = emit_config::active().glm_moe_aiter() || resident;
    if native_moe {
        assert!(
            enc == MoeEnc::Fp8Blk
                && tp == 8
                && (1..=8192).contains(&t)
                && ((n_cu == 304 && (h, imoe_e, e, tk) == (6144, 256, 256, 8))
                    || glm_aiter_gfx950(c, n_cu, enc)),
            "PLOW_GLM_MOE_AITER requires gfx942 TP8 GLM-5.2 or gfx950 TP8 GLM-5.3-Flash (resident) \
             block-FP8 prefill, rows 1..8192"
        );
    }
    // PLOW_GLM_MOE_SHARED_FOLD — see `glm_shared_fold`. `e_all`/`tk_all` are what the ROUTING
    // chain (router tail -> align -> the fused call) is shaped for; `e`/`tk` stay what the router
    // SCORES, because the [T, n_exp] logit matrix has no column for the shared expert.
    let fold = glm_shared_fold(c, enc);
    assert!(
        !fold || native_moe || enc == MoeEnc::Mxfp4 || emit_config::active().moe_pf_w8a8,
        "PLOW_GLM_MOE_SHARED_FOLD needs the native MoE route, the grouped A4W4 chain or the \
         grouped W8A8 chain: nothing else reads a {}-entry expert table or a top-{} routing slot",
        e + 1,
        tk + 1
    );
    let (e_all, tk_all) = (e + u32::from(fold), tk + u32::from(fold));
    let det = !native_moe && moe_pf_fuse(tk) == MoePfFuse::Det;
    // Op 86's det epilogue recovers the token as `row_partidx >> log2(k)`; k+1 is not a power of 2.
    assert!(
        !fold || !det,
        "PLOW_GLM_MOE_SHARED_FOLD excludes PLOW_MOE_PF_DET"
    );
    let align_par = emit_config::active().moe_align_par && t >= 1024;
    // PLOW_GLM_SEQ_PAR_PROJ: score and top-k on the owned band, then gather the route table out
    // of peer slot 5 (free between this layer's attention reduce-scatter and the next layer's
    // input seam). Needs `!det`: the det prologue zeroes an accumulator over all T rows.
    // PLOW_GLM53_SP_ROUTER: the same band router on GLM-5.3's mHC seam, whose FFN partial is
    // reduce-scattered (`raw_output`) and which leaves `ug_tp` undeclared.
    let sp53_router = emit_config::active().glm53_sp_router;
    let band_router = tp > 1
        && (!raw_output || sp53_router)
        && !det
        && (n.ug_tp != TENSOR_NONE || sp53_router)
        && glm_sp(c, n, b, t);
    // PLOW_GLM_ROUTER_OVERLAP: slot 3's band holds the bytes the hidden gather copies into
    // `xn2@band`, and its next writer is behind this layer's FFN reduce-scatter.
    let overlap = if band_router {
        emit_config::active().glm_router_overlap.unwrap_or(0).min(2)
    } else {
        0
    };
    let (tr, rlogit, tab, c_score) = if band_router {
        let tb = t / tp;
        let (src, dep) = if overlap > 0 {
            (n.h2_tp, glm_sp_gather_norm(c_rn2))
        } else {
            (n.xn2, c_rn2)
        };
        let xb = glm_band(b, src, t, tp, h as u64 * 2);
        let lb = glm_band(b, n.rlogit, t, tp, e as u64 * F32);
        // PREFILL. `rlogit` is f32 for every model on this emitter (GLM_ROUTER_FLAGS always
        // carries F32_LOGIT), so the router projection must both write f32 and be a prefill-legal
        // op. `Gemv` is neither — it is decode-only and writes bf16, which is what
        // `mla_full_prefill_bucket_op_sequence` reports.
        let score_op = if router_mx {
            DevOp::GemvMxfp4
        } else {
            DevOp::GemmF32
        };
        let cs = b.emit(score_op, all.clone(), &[dep], |d| {
            d.t[0] = lb;
            d.t[1] = xb;
            d.t[2] = w.wr;
            if router_mx {
                d.t[3] = w.wr_s;
            }
            d.i[0] = tb;
            d.i[1] = e;
            d.i[2] = h;
        });
        let tab_b = glm_band_as(b, n.rt_tp, t, tp, tk_all as u64 * 8, ".rt");
        (tb, lb, tab_b, cs)
    } else {
        // PREFILL. `rlogit` is f32 for every model on this emitter (GLM_ROUTER_FLAGS always
        // carries F32_LOGIT), so the router projection must both write f32 and be a prefill-legal
        // op. `Gemv` is neither — it is decode-only and writes bf16, which is what
        // `mla_full_prefill_bucket_op_sequence` reports.
        let score_op = if router_mx {
            DevOp::GemvMxfp4
        } else {
            DevOp::GemmF32
        };
        let cs = b.emit(score_op, all.clone(), &[c_rn2], |d| {
            d.t[0] = n.rlogit;
            d.t[1] = n.xn2;
            d.t[2] = w.wr;
            if router_mx {
                d.t[3] = w.wr_s;
            }
            d.i[0] = t;
            d.i[1] = e;
            d.i[2] = h;
        });
        (t, n.rlogit, n.tab, cs)
    };
    // PLOW_GLM_GEMM_LT_PF_EXT: the shared expert's gate and up go next to the router score so the
    // native segments form one run; their GLU is emitted below as its own op.
    let want_shared_lt = lt_ext.shared && !fold && enc != MoeEnc::Mxfp4 && !glm_linear_fp8(enc);
    let shared_pair = |b: &mut Builder| {
        let gate = emit_glm_lt_ext(b, c, n.shfu, n.xn2, w.shg, t, t, [imoe_l, h], &[c_rn2]);
        let up = emit_glm_lt_ext(b, c, n.shfu_up, n.xn2, w.shu, t, t, [imoe_l, h], &[c_rn2]);
        (gate, up)
    };
    let mut shared_lt = (want_shared_lt && overlap == 0).then(|| shared_pair(b));
    let router_blocks: Vec<_> = (0..tr.min(n_cu)).collect();
    let c_router = b.emit(DevOp::MoeRouterTopkPf, router_blocks, &[c_score], |d| {
        d.t[0] = tab;
        d.t[1] = rlogit;
        d.t[3] = w.bias;
        if det {
            d.t[2] = n.part;
            d.i[0] = h;
        }
        d.i[1] = e;
        d.i[2] = tk;
        d.i[3] = router_flags;
        d.i[4] = tr;
        // PLOW_GLM_MOE_SHARED_FOLD: the table stride becomes k+1 slots per token and the tail
        // slot is written `{expert n_exp, gate 1.0}`. The SELECTION is untouched — the same
        // top-k over the same n_exp logits, so a folded and an unfolded packet route every token
        // to the same routed experts and differ only by the appended constant slot.
        d.i[5] = u32::from(fold);
        // Same group operands as the decode tail — the prefill kernel is that kernel under a token
        // loop, so an emitter that set them on one and not the other would make prefill and decode
        // route the same token to DIFFERENT experts.
        d.i[6] = c.n_group;
        d.i[7] = c.topk_group;
        d.f[0] = c.route_scale;
    });
    if overlap == 1 && want_shared_lt {
        shared_lt = Some(shared_pair(b));
    }
    // 8-byte table entries gathered as bf16 pairs: each rank's slice is still its band's rows.
    let c_router = if band_router {
        let pairs = [(n.tab, t * tk_all * 4, 5 * n.slot_b)];
        crate::emit_xall_gather(b, xgate, xr_cus, &[c_router], &pairs, tp)
    } else {
        c_router
    };
    let align = |b: &mut Builder, blocks: Vec<u32>, deps: &[u32], phase: u32| {
        b.emit(DevOp::MoeAlignPf, blocks, deps, |d| {
            d.t[0] = n.meta;
            d.t[1] = n.tab;
            d.t[2] = n.row_token;
            d.t[3] = n.row_partidx;
            d.t[4] = n.row_gate;
            d.i[0] = t;
            d.i[1] = e_all;
            d.i[2] = tk_all;
            d.i[3] = phase;
            d.i[4] = u32::from(phase != 0) * 64;
        })
    };
    // PLOW_GLM_MOE_NATIVE_ALIGN: the AITER call sorts the gathered table itself (j0 = tab + 1,
    // j1 = the align's partition count), so no MoeAlignPf is emitted.
    let native_align = emit_config::active().glm_moe_native_align
        && native_moe
        && align_par
        && (e_all, tk_all) == (256, 8);
    let c_align = if native_align {
        c_router
    } else if align_par {
        let par_blocks: Vec<u32> = all.iter().copied().take(64).collect();
        let c_count = align(b, par_blocks.clone(), &[c_router], 1);
        let c_prefix = align(b, one.clone(), &[c_count], 2);
        let c_init = align(b, par_blocks.clone(), &[c_prefix], 3);
        align(b, par_blocks, &[c_init], 4)
    } else {
        align(b, one.clone(), &[c_router], 0)
    };
    if overlap == 2 && want_shared_lt {
        shared_lt = Some(shared_pair(b));
    }
    // 16 shared expert gate|up — GemmGlu, the T-row twin of decode's GemvGlu (same operand slots,
    //    M in i[0]). Column-parallel: this rank's imoe_l lanes. Routing-independent, so it gates
    //    only on the post-attn norm and overlaps the whole router/align/expert chain.
    // MXFP4 now HAS a fused prefill arm (`DevOp::GemmGluMxfp4`, op 109), the T-row twin of decode's
    // op 92, so the pair fuses whenever 256x256 is the winning fp4 rung for this shape — the same
    // test the bf16 path applies, because the epilogue is instantiated at that tile only. When a
    // narrower rung wins the pair still UNFUSES into two GemmMxfp4 plus a Glu (op 5): that is a
    // tile decision, not a precision one, and `glu_fusion_wins_mxfp4` prices it (the unfused triple
    // materialises gate AND up to HBM and reads both back — ~8 B per output element).
    // BLOCK-FP8 (GLM_LINEAR_FP8) still unfuses ALWAYS, because there is no `GemmGluFp8Blk`: gate
    // and up are two `GemmFp8Blk` (107) against the checkpoint's own fp8 bytes + [128,128]
    // weight_scale_inv, with an explicit `Glu`. Same operand slots, same `n.shfu_up`. This is the
    // T-row arm the decode side has had as op 47 all along. Its fused twin is NOT the same edit as
    // the mxfp4 one: an arbitrary-f32 block scale must be PROMOTED into a second f32 accumulator
    // every 128 K rather than folded into the convert, so a fused gate|up would need TWO promotion
    // sets on top of two accumulators and cannot be built at 8 waves (see `d_gemm_fp8_blk`'s note
    // on why that family has one tile rung at all). MXFP4 has no such cost — its E8M0 scale folds
    // into the cvt exactly — which is why the fp4 arm falls out and the block-fp8 one does not.
    // PLOW_GLM_MOE_SHARED_FOLD: the shared expert is expert `e` of the fused call now, so these
    // two packets — the 54 ms per 8192-row chunk the fold exists to remove — are not emitted and
    // the combine's `shared` operand goes away with them.
    let lin_fp8 = glm_linear_fp8(enc);
    let c_shglu = if let Some(dep) = shared_pre {
        dep
    } else if fold {
        c_rn2
    } else if emit_config::active().glm_shared_w8a8 {
        emit_glm_shared_w8a8_glu(b, c, &all, n, w, t, h, imoe_l, c_rn2)
    } else if enc == MoeEnc::Mxfp4 && glu_fusion_wins_mxfp4(t, imoe_l, h, n_cu) {
        b.emit(DevOp::GemmGluMxfp4, all.clone(), &[c_rn2], |d| {
            d.t[0] = n.shfu;
            d.t[1] = n.xn2;
            d.t[2] = w.shg;
            d.t[3] = w.shg_s;
            d.t[4] = w.shu_s;
            d.t[5] = w.shu;
            d.i[0] = t;
            d.i[1] = imoe_l;
            d.i[2] = h;
            glm_require_gate_only_act(c, DevOp::GemmGluMxfp4);
            d.i[5] = GLM_ACT_SILU;
        })
    } else if enc == MoeEnc::Mxfp4 || lin_fp8 || shared_lt.is_some() || c.swiglu_limit.is_some() {
        // A clamped checkpoint (swiglu_limit) cannot take the gate-only GemmGlu epilogue below:
        // the bf16 shared expert unfuses into two GEMMs and the pair-form Glu carries the clamp.
        let (c_g, c_u) = if let Some(pair) = shared_lt {
            pair
        } else if lin_fp8 {
            (
                emit_pf_gemm_fp8_blk(
                    b,
                    &all,
                    n.shfu,
                    n.xn2,
                    w.shg,
                    w.shg_s,
                    t,
                    imoe_l,
                    h,
                    &[c_rn2],
                ),
                emit_pf_gemm_fp8_blk(
                    b,
                    &all,
                    n.shfu_up,
                    n.xn2,
                    w.shu,
                    w.shu_s,
                    t,
                    imoe_l,
                    h,
                    &[c_rn2],
                ),
            )
        } else {
            (
                gemm(b, n.shfu, n.xn2, w.shg, w.shg_s, imoe_l, h, &[c_rn2]),
                gemm(b, n.shfu_up, n.xn2, w.shu, w.shu_s, imoe_l, h, &[c_rn2]),
            )
        };
        b.emit(DevOp::Glu, all.clone(), &[c_g, c_u], |d| {
            d.t[0] = n.shfu;
            d.t[1] = n.shfu;
            d.t[2] = n.shfu_up;
            d.i[0] = t * imoe_l;
            let (act, limit) = glm_glu_act(c);
            d.i[1] = act;
            d.f[1] = limit;
        })
    } else {
        b.emit(DevOp::GemmGlu, all.clone(), &[c_rn2], |d| {
            d.t[0] = n.shfu;
            d.t[1] = n.xn2;
            d.t[2] = w.shg;
            d.t[5] = w.shu;
            d.i[0] = t;
            d.i[1] = imoe_l;
            d.i[2] = h;
            glm_require_gate_only_act(c, DevOp::GemmGlu);
            d.i[5] = GLM_ACT_SILU;
        })
    };
    // PLOW_GLM_MOE_SHARED_SEED: the shared down writes the seam's reduce-scatter source and the
    // AITER call accumulates the routed partials onto it, so no MoeCombinePf runs.
    let seed = emit_config::active().glm_moe_shared_seed
        && native_moe
        && shared_lt.is_some()
        && tp > 1
        && !raw_output
        && glm_sp(c, n, b, t);
    // PLOW_MOE_FP8_PF_ACC: the dedicated W8A8 down adds its gated rows straight into the FFN
    // reduce-scatter source `dg_tp`, so the shared down writes there (or, under the fold, a
    // zero fill does) and no MoeCombinePf runs. `dg_tp`'s last readers are the peers of the
    // previous FFN reduce-scatter, all of which finished before this layer's input gather landed.
    let routed_w8a8 = emit_config::active().glm_routed_w8a8;
    let lean_fp8 = b.lean_moe_fp8_segments();
    let pf_w8a8_xq = !routed_w8a8
        && !native_moe
        && t > 1
        && glm_moe_pf_w8a8(c, enc, native_moe, tk, imoe_e, h)
        && !glm_moe_pf_w8a8_split();
    let pf_acc = emit_config::active().moe_fp8_pf_acc
        && lean_fp8
        && emit_config::active().moe_fp8_pf_xq
        && pf_w8a8_xq
        && !det
        && !seed
        && tp > 1
        && glm_sp(c, n, b, t)
        && xr_band_k(t) == 1;
    let sh_out = if pf_acc { n.dg_tp } else { n.shared };
    // 17 shared expert down — row-parallel (imoe_l input): a PARTIAL [T,H] under TP.
    let c_shd = if shared_pre.is_some() {
        c_shglu
    } else if fold && pf_acc {
        b.emit(DevOp::ZeroF32, all.clone(), &[c_rn2], |d| {
            d.t[0] = n.dg_tp;
            d.i[..2].copy_from_slice(&[t, h / 2]);
        })
    } else if fold {
        c_shglu
    } else if emit_config::active().glm_shared_w8a8 {
        emit_glm_shared_w8a8_down(b, &all, n, w, t, h, imoe_l, sh_out, c_shglu)
    } else if lin_fp8 {
        emit_pf_gemm_fp8_blk(
            b,
            &all,
            sh_out,
            n.shfu,
            w.shd,
            w.shd_s,
            t,
            h,
            imoe_l,
            &[c_shglu],
        )
    } else if shared_lt.is_some() {
        let out = if seed { n.dg_tp } else { sh_out };
        emit_glm_lt_ext(b, c, out, n.shfu, w.shd, t, t, [h, imoe_l], &[c_shglu])
    } else {
        gemm(b, sh_out, n.shfu, w.shd, w.shd_s, h, imoe_l, &[c_shglu])
    };
    // 18 grouped gate/up + GLU over the sorted rows. A is gathered from xn2 by row_token, so an
    //    expert's gate|up crosses HBM ONCE for every token that chose it — the reuse decode cannot
    //    have. i[3] picks the block-fp8 or bf16 weight arm from the same tables decode uses.
    let c_d = if routed_w8a8 {
        emit_glm_routed_w8a8(b, c, n, w, t, h, imoe_e, e, tk, c_rn2, c_align)
    } else if native_moe {
        let aiter_deps = [c_align, c_rn2, c_shd];
        let aiter_deps = &aiter_deps[..2 + usize::from(seed)];
        let counter = b.emit(DevOp::MoeAiterFp8Pf, one.clone(), aiter_deps, |d| {
            d.t = [
                if seed { n.dg_tp } else { n.part },
                n.xn2,
                if w.ewt_ai != TENSOR_NONE {
                    w.ewt_ai
                } else {
                    w.ewt
                },
                w.est,
                n.meta,
                n.row_token,
                n.row_partidx,
                n.row_gate,
            ];
            // Mode 3: `out` already holds the shared partial (amd_moe_aiter.rs `SharedBf16`).
            d.i = [
                t,
                h,
                imoe_e,
                e_all,
                tk_all,
                64,
                2 + u32::from(seed),
                if w.ewt_ai != TENSOR_NONE {
                    2
                } else {
                    u32::from(resident)
                },
            ];
            if native_align {
                d.j[0] = n.tab + 1;
                d.j[1] = GLM_MOE_NATIVE_ALIGN_NPART;
            }
        });
        b.isolate(counter);
        counter
    } else {
        // Same predicate as the scratch declaration (`rows > 1`), or the tensors are absent.
        let pf_w8a8 = t > 1 && glm_moe_pf_w8a8(c, enc, native_moe, tk, imoe_e, h);
        let pf_split = pf_w8a8 && glm_moe_pf_w8a8_split();
        // The dedicated object has no staging-quant arm (PLOW_MOE_FP8_PF_XQ).
        let pf_fq = pf_w8a8
            && !pf_split
            && emit_config::active().moe_pf_w8a8_fq
            && !(lean_fp8 && emit_config::active().moe_fp8_pf_xq);
        let c_x = if pf_w8a8 && !pf_split && !pf_fq {
            b.emit(
                DevOp::QuantFp8Block128,
                glm_quant128_cus(&all, t, h),
                &[c_rn2],
                |d| {
                    d.t[..3].copy_from_slice(&[n.routed_xq, n.xn2, n.routed_xs]);
                    // i2 = the scale pitch the W8A8 GLU reads xs at (its i4 = t).
                    d.i[..3].copy_from_slice(&[t, h, t]);
                },
            )
        } else {
            c_rn2
        };
        let c_g = b.emit(DevOp::MoeGroupGluPf, all.clone(), &[c_align, c_x], |d| {
            d.t[0] = n.fu_g;
            d.t[1] = n.xn2;
            d.t[2] = w.ewt;
            d.t[3] = w.est;
            d.t[4] = n.meta;
            d.t[5] = n.row_token;
            // A4W4 binds two more: t6 = row_partidx, so the fused bridge can tell a PAD row from a live
            // one and skip it (the bf16/fp8 arms let pad rows fall out in DOWN's scatter instead, but a
            // bridge that quantized them would write E8M0 bytes for rows nothing reads); t7 = the E8M0
            // scale rows it WRITES, because the bridge is this op's epilogue rather than a separate op.
            if enc == MoeEnc::Mxfp4 {
                d.t[6] = n.row_partidx;
                d.t[7] = n.fu_scale;
            }
            d.i[0] = imoe_e;
            d.i[1] = h;
            d.i[2] = e_all;
            d.i[MoeEnc::PREFILL_SLOT] = enc.code();
            let (act, limit) = glm_glu_act(c);
            d.i[5] = act;
            d.f[1] = limit;
            // W8A8: A = the 1x128 fp8 rows + their [H/128][T] scales; the GLU writes fp8 `fu_g`
            // and its own 1x128 scales into `fu_scale`.
            // SPLIT: A stays the bf16 `xn2`; `fu_g` (bf16-sized) takes the [hi | lo] fp8 rows.
            if pf_split || pf_fq {
                d.t[7] = n.fu_scale;
                d.i[4] = t;
                d.i[7] = if pf_split { 4 } else { 6 };
            } else if pf_w8a8 {
                d.t[1] = n.routed_xq;
                d.t[6] = n.routed_xs;
                d.t[7] = n.fu_scale;
                d.i[4] = t;
                d.i[7] = 2;
            }
        });
        // 19 grouped down + gate-scale + SCATTER into part[T*k, H]. row_partidx carries each gathered
        //    row's fixed destination, so the align op's nondeterministic within-expert row ORDER does
        //    not reach the output — the combine below still sums part in FIXED slot order.
        let down_deps = if pf_acc { vec![c_g, c_shd] } else { vec![c_g] };
        let c_d = b.emit(DevOp::MoeGroupDownPf, all.clone(), &down_deps, |d| {
            d.t[0] = if pf_acc { n.dg_tp } else { n.part };
            d.t[1] = n.fu_g;
            d.t[2] = w.ewt;
            d.t[3] = w.est;
            d.t[4] = n.meta;
            // t5 = the E8M0 rows the bridge wrote — DOWN's A operand is fp4 + these, so under A4W4 the
            // activation never returns to bf16 between the two GEMMs.
            if enc == MoeEnc::Mxfp4 {
                d.t[5] = n.fu_scale;
            }
            d.t[6] = n.row_partidx;
            d.t[7] = n.row_gate;
            d.i[0] = h;
            d.i[1] = imoe_e;
            d.i[2] = e_all;
            d.i[MoeEnc::PREFILL_SLOT] = enc.code();
            // PLOW_MOE_PF_DET: log2(k)+1 in i[5]. `row_partidx[row] == token*k + slot`
            // (d_moe_align_pf), so the epilogue recovers the token with one shift and adds into
            // acc[token][H]. i[4] was the retired atomic arm's field; an object carrying one arm can
            // never read a blob emitted for the other as its own.
            if det {
                d.i[5] = tk.trailing_zeros() + 1;
            }
            if pf_w8a8 {
                d.t[5] = n.fu_scale;
                d.i[7] = if pf_split { 4 } else { 2 };
            }
            if pf_acc {
                d.i[4] = tk_all;
                d.i[7] = 3;
            }
        });
        assert!(
            !pf_acc || packet::devbuild::lean_moe_fp8_down_inst(b.inst(c_d)),
            "PLOW_MOE_FP8_PF_ACC's down must be the dedicated object's"
        );
        c_d
    };
    // 20 T-token combine. Under TP `shared`/`part` are PARTIALS, so the combine residual must NOT be
    //    xmid (XReduce would sum it tp times): it writes the partial with a zero residual, the
    //    two-shot all-reduce folds the ranks, and a Residual then adds the real xmid. tp==1 keeps
    //    the fused xmid combine — the same structure the decode block uses, one phase up.
    if tp > 1 {
        // Banded TP seam (see emit_xreduce_twoshot_band): K row-band combines, each feeding
        // its own two-shot, so a band's fabric transfer overlaps the later bands' combines
        // — and, K>1 aside, the LAST band's transfer is all that stays exposed before the
        // Residual. kb==1 emits the exact pre-banding packets.
        let kb = xr_band_k(t);
        let rows = t / kb;
        // Sequence-parallel FFN seam: reduce-scatter, then the residual on the owned band only;
        // the next layer's input norm (or the tail's final norm) gathers. Under `raw_output`
        // (mHC band seam) the reduce-scatter is the result: the caller reads its `dg_tp` band.
        let sp = glm_sp(c, n, b, t);
        assert!(
            !sp || kb == 1,
            "PLOW_GLM_SEQ_PAR cannot combine with PLOW_GLM_XR_BAND"
        );
        // CU-SUBSET SCHEDULING — see `xr_band_cus` and the attn seam's twin. Gated on kb>1
        // so `PLOW_GLM_XR_BAND_CUS` never narrows the UNBANDED collective (that is
        // `PLOW_XR_CUS`'s job) and the two seams stay symmetric under every knob combination.
        let bcus = if kb > 1 {
            xr_band_cus(xr_cus)
        } else {
            xr_cus.to_vec()
        };
        let xr_deps: Vec<u32> = (0..kb)
            .map(|i| {
                let c_cmb = if seed || pf_acc {
                    c_d
                } else {
                    b.emit(DevOp::MoeCombinePf, all.clone(), &[c_shd, c_d], |d| {
                        d.t[0] = n.dg_tp;
                        // Under TP the combine's residual must be ZERO
                        // (xmid is added after the all-reduce, or XReduce would sum it tp times) —
                        // and `d_moe_combine_pf` ALREADY spells zero as a null pointer
                        // (`residual ? bf2f(residual[i]) : 0.0f`). Naming a [T,H] bf16 buffer of
                        // literal zeros made the kernel READ 100.7 MB per layer per rank at T=8192
                        // (7.5 GB per 8k chunk over 75 MoE layers) to add 0.0f. Bit-identical by
                        // inspection of that ternary, and it removes one of this op's four streams.
                        d.t[1] = TENSOR_NONE;
                        // Under the fold the shared expert is inside `part`; `d_moe_combine_pf`
                        // already spells "no shared partial" as a null pointer (`if (shared)`).
                        d.t[2] = if fold { TENSOR_NONE } else { n.shared };
                        d.t[3] = n.part;
                        d.i[0] = h;
                        // PLOW_MOE_PF_DET: op 86 already summed the k slots in place, so this
                        // reads ONE contiguous stream. Same kernel, same expression, k = 1.
                        d.i[1] = if det || native_moe || routed_w8a8 {
                            1
                        } else {
                            tk_all
                        };
                        d.i[2] = rows;
                        d.i[3] = i * rows; // t_row0
                        d.i[4] = u32::from(det); // f64 fixed-point accumulator (PLOW_MOE_PF_DET)
                        d.i[7] = u32::from(native_moe || routed_w8a8);
                    })
                };
                if sp {
                    return crate::emit_xreduce_scatter(
                        b,
                        xgate,
                        &bcus,
                        &[c_cmb],
                        n.dg_tp,
                        t * h,
                        tp,
                        n.slot_b,
                        None,
                        None,
                    );
                }
                // `n.slot_b`, NOT `t * h * 2`: the offset is a property of the BLOB (where
                // the host binds `act.dg_tp`), not of this bucket. See GlmTn.
                emit_xreduce_twoshot_band(
                    b,
                    xgate,
                    &bcus,
                    &[c_cmb],
                    n.attn,
                    rows * h,
                    tp,
                    n.slot_b, // region base — the band offset rides in e0
                    i * rows * h,
                    (!raw_output && kb == 1 && xr_res_fold()).then_some((n.xmid, x_out)),
                )
            })
            .collect();
        if sp && raw_output {
            // The reduced band sits in `n.dg_tp`; the caller reads it through a band view. kb == 1
            // under sp (asserted above), so there is exactly one dep to hand back.
            xr_deps[0]
        } else if sp {
            glm_sp_residual(b, t, tp, h, x_out, n.xmid, n.dg_tp, &xr_deps)
        } else if raw_output {
            // Mirrors emit_glm_mla_prefill's own raw_output tail exactly: n.attn (this rank's
            // band of `dg_tp` under `sp`) already holds the correct zero-residual TP-summed
            // result (the per-band MoeCombinePf above always passes a null residual), so there
            // is nothing left to add — just join every band's completion into one dep for the
            // caller to wait on. A single band returns its own dep directly; more than one
            // needs an explicit (data-free) fan-in, since nothing else here depends on every
            // band the way the Residual op below does.
            if xr_deps.len() == 1 {
                xr_deps[0]
            } else {
                b.emit(DevOp::Nop, vec![0], &xr_deps, |_| {})
            }
        } else if kb == 1 && xr_res_fold() {
            // XR+Residual fold — the collective wrote x_out = xmid + reduced itself.
            xr_deps[0]
        } else {
            b.emit(DevOp::Residual, pf_wide_cus(n_cu, t * h), &xr_deps, |d| {
                d.t[0] = x_out;
                d.t[1] = n.xmid;
                d.t[2] = n.attn;
                d.i[0] = t * h;
                d.f[0] = 1.0;
            })
        }
    } else {
        b.emit(DevOp::MoeCombinePf, all.clone(), &[c_shd, c_d], |d| {
            d.t[0] = if raw_output { n.attn } else { x_out };
            d.t[1] = if raw_output { TENSOR_NONE } else { n.xmid };
            d.t[2] = if fold { TENSOR_NONE } else { n.shared }; // see the banded twin
            d.t[3] = n.part;
            d.i[0] = h;
            d.i[1] = if det || native_moe || routed_w8a8 {
                1
            } else {
                tk_all
            }; // see the banded twin
            d.i[2] = t;
            d.i[4] = u32::from(det); // see the banded twin
            d.i[7] = u32::from(native_moe || routed_w8a8);
        })
    }
}

/// How much of a layer a requested prefill bucket is asked to cover.
///
/// Attention-only and full-layer prefill have different output contracts; a model packet
/// must request the latter so every bucket writes the residual stream and logits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PrefillScope {
    /// MLA attention only, ending at `post_attention_layernorm`. What is emittable today.
    Attn,
    /// Whole layer, attention + FFN.
    Full,
}

/// MXFP4 dense FFN at T rows using W4A16 direct GEMM and TP reduction.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm_dense_mxfp4_rows(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    slot: usize,
    rows: u32,
    x_out: u32,
    c_rn2: u32,
    xgate: &mut u32,
    xr_cus: &[u32],
    prefill: bool,
    raw_output: bool,
) -> u32 {
    let all = b.all();
    let n_cu = b.n_cu();
    let h = c.hidden;
    let di_l = c.dense_inter / c.tp;
    let w = &n.lw[slot];
    let quant = mxfp4_quant(MoeEnc::Mxfp4);
    let c_glu = if glu_fusion_wins_mxfp4(rows, di_l, h, n_cu) {
        b.emit(DevOp::GemmGluMxfp4, all.clone(), &[c_rn2], |d| {
            d.t[..6].copy_from_slice(&[n.dfu, n.xn2, w.dgate, w.dgate_s, w.dup_s, w.dup]);
            d.i[..3].copy_from_slice(&[rows, di_l, h]);
            glm_require_gate_only_act(c, DevOp::GemmGluMxfp4);
            d.i[5] = GLM_ACT_SILU;
        })
    } else {
        assert_ne!(
            n.dfu_up, TENSOR_NONE,
            "unfused MXFP4 dense GLU needs T-row up scratch"
        );
        let op = glm_prefill_projection_op(c, rows, di_l, h, n_cu, quant);
        let gate = b.emit(op, all.clone(), &[c_rn2], |d| {
            d.t[..4].copy_from_slice(&[n.dfu, n.xn2, w.dgate, w.dgate_s]);
            d.i[..3].copy_from_slice(&[rows, di_l, h]);
        });
        let up = b.emit(op, all.clone(), &[c_rn2], |d| {
            d.t[..4].copy_from_slice(&[n.dfu_up, n.xn2, w.dup, w.dup_s]);
            d.i[..3].copy_from_slice(&[rows, di_l, h]);
        });
        b.emit(DevOp::Glu, elem_cus(&all, rows * di_l), &[gate, up], |d| {
            d.t[..3].copy_from_slice(&[n.dfu, n.dfu, n.dfu_up]);
            d.i[0] = rows * di_l;
            let (act, limit) = glm_glu_act(c);
            d.i[1] = act;
            d.f[1] = limit;
        })
    };
    let partial = if c.tp > 1 {
        n.dg_tp
    } else if raw_output {
        n.attn
    } else {
        n.shared
    };
    let down_op = glm_prefill_projection_op(c, rows, h, di_l, n_cu, quant);
    let c_down = b.emit(down_op, all.clone(), &[c_glu], |d| {
        d.t[..4].copy_from_slice(&[partial, n.dfu, w.ddown, w.ddown_s]);
        d.i[..3].copy_from_slice(&[rows, h, di_l]);
    });
    if c.tp > 1 {
        if prefill && glm_sp(c, n, b, rows) {
            assert!(
                !raw_output,
                "sequence-parallel dense prefill needs residual output"
            );
            let c_rs = crate::emit_xreduce_scatter(
                b,
                xgate,
                xr_cus,
                &[c_down],
                n.dg_tp,
                rows * h,
                c.tp,
                n.slot_b,
                None,
                None,
            );
            return glm_sp_residual(b, rows, c.tp, h, x_out, n.xmid, n.dg_tp, &[c_rs]);
        }
        let c_xr = emit_xreduce(
            b,
            xgate,
            !prefill,
            xr_cus,
            c_down,
            n.attn,
            rows * h,
            c.tp,
            n.slot_b,
        );
        if raw_output {
            c_xr
        } else if !prefill {
            if let Some(gin_next) = seam_next_gin(b, n, slot, c.tp) {
                b.emit(DevOp::AddNorm, decode_norm_cus(n_cu, rows), &[c_xr], |d| {
                    d.t[..5].copy_from_slice(&[n.xn, x_out, n.xmid, n.attn, gin_next]);
                    d.i[..2].copy_from_slice(&[rows, h]);
                    d.f[0] = c.eps;
                })
            } else {
                b.emit(DevOp::Residual, spine_cus(n_cu), &[c_xr], |d| {
                    d.t[..3].copy_from_slice(&[x_out, n.xmid, n.attn]);
                    d.i[0] = rows * h;
                    d.f[0] = 1.0;
                })
            }
        } else {
            b.emit(DevOp::Residual, pf_wide_cus(n_cu, rows * h), &[c_xr], |d| {
                d.t[..3].copy_from_slice(&[x_out, n.xmid, n.attn]);
                d.i[0] = rows * h;
                d.f[0] = 1.0;
            })
        }
    } else if raw_output {
        c_down
    } else {
        let cus = if prefill {
            pf_wide_cus(n_cu, rows * h)
        } else {
            spine_cus(n_cu)
        };
        b.emit(DevOp::Residual, cus, &[c_down], |d| {
            d.t[..3].copy_from_slice(&[x_out, n.xmid, n.shared]);
            d.i[0] = rows * h;
            d.f[0] = 1.0;
        })
    }
}

/// Dense full-layer prefill: MXFP4 uses direct GEMM; bf16/block-FP8 reuse the grouped
/// expert path with one synthetic expert and unit routing weight.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm_dense_block_prefill(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    slot: usize,
    ctx: u32,
    t: u32,
    enc: MoeEnc,
    x_in: u32,
    x_out: u32,
    pre: &[u32],
    xgate: &mut u32,
    xr_cus: &[u32],
    band: Option<u32>,
) -> u32 {
    let c_rn2 = emit_glm_mla_prefill(
        b, c, n, slot, ctx, t, enc, x_in, pre, false, xgate, xr_cus, band,
    );
    if enc == MoeEnc::Mxfp4 && !c.quark_mixed {
        return emit_glm_dense_mxfp4_rows(
            b, c, n, slot, t, x_out, c_rn2, xgate, xr_cus, true, false,
        );
    }
    let all = b.all();
    let one = vec![0u32];
    let n_cu = b.n_cu();
    let (h, di) = (c.hidden, c.dense_inter);
    let tp = c.tp;
    let di_l = di / tp; // this rank's dense-FFN intermediate lanes (column-parallel gate/up)
    let w = &n.lw[slot];
    assert!(
        w.dwt != TENSOR_NONE,
        "dense prefill needs the dense weight-pointer table; declare_glm_rows only emits it for \
         rows > 1, so this layer was declared decode-only"
    );

    // The DEGENERATE routing. `n_exp = 1`, `k = 1`, table = TENSOR_NONE => `d_moe_align_pf`
    // synthesises "every token -> expert 0, gate 1" instead of reading a router's output. It still
    // writes the same meta/row_token/row_partidx/row_gate the MoE path uses, so ops 85/86 below are
    // the identical emits with a different expert count.
    const DENSE_N_EXP: u32 = 1;
    const DENSE_TOP_K: u32 = 1;
    let c_align = b.emit(DevOp::MoeAlignPf, one.clone(), &[c_rn2], |d| {
        d.t[0] = n.meta;
        d.t[1] = TENSOR_NONE; // no routing table — see d_moe_align_pf's header
        d.t[2] = n.row_token;
        d.t[3] = n.row_partidx;
        d.t[4] = n.row_gate;
        d.i[0] = t;
        d.i[1] = DENSE_N_EXP;
        d.i[2] = DENSE_TOP_K;
    });
    // gate/up + SwiGLU over the (identity-)gathered rows. Column-parallel: this rank's di_l lanes.
    let c_g = b.emit(DevOp::MoeGroupGluPf, all.clone(), &[c_align, c_rn2], |d| {
        d.t[0] = n.fu_g;
        d.t[1] = n.xn2;
        d.t[2] = w.dwt;
        d.t[3] = w.dst;
        d.t[4] = n.meta;
        d.t[5] = n.row_token;
        if enc == MoeEnc::Mxfp4 {
            d.t[6] = n.row_partidx;
            d.t[7] = n.fu_scale;
        }
        d.i[0] = di_l;
        d.i[1] = h;
        d.i[2] = DENSE_N_EXP;
        d.i[MoeEnc::PREFILL_SLOT] = enc.code();
        let (act, limit) = glm_glu_act(c);
        d.i[5] = act;
        d.f[1] = limit;
    });
    // down + scatter. Row-parallel (di_l input) => a PARTIAL [T,H] under TP. row_gate is all 1s, so
    // the DOWN op's unconditional gate multiply is the identity here.
    let c_d = b.emit(DevOp::MoeGroupDownPf, all.clone(), &[c_g], |d| {
        d.t[0] = n.part;
        d.t[1] = n.fu_g;
        d.t[2] = w.dwt;
        d.t[3] = w.dst;
        d.t[4] = n.meta;
        if enc == MoeEnc::Mxfp4 {
            d.t[5] = n.fu_scale;
        }
        d.t[6] = n.row_partidx;
        d.t[7] = n.row_gate;
        d.i[0] = h;
        d.i[1] = di_l;
        d.i[2] = DENSE_N_EXP;
        d.i[MoeEnc::PREFILL_SLOT] = enc.code();
    });
    // Combine. Identical TP structure to the MoE prefill block: under TP the partial is combined
    // with a ZERO residual, two-shot all-reduced, and the real residual added after — folding xmid
    // in before the all-reduce would sum it tp times.
    if tp > 1 {
        let c_cmb = b.emit(DevOp::MoeCombinePf, all.clone(), &[c_d], |d| {
            d.t[0] = n.dg_tp;
            d.t[1] = TENSOR_NONE; // see the MoE twin — a null residual IS the zero residual
            d.t[2] = TENSOR_NONE; // no shared expert on a dense layer
            d.t[3] = n.part;
            d.i[0] = h;
            d.i[1] = DENSE_TOP_K;
            d.i[2] = t;
        });
        // `n.slot_b`, NOT `t * h * 2`: the offset is a property of the BLOB (where the host binds
        // `act.dg_tp`), not of this bucket. See the field's header on GlmTn.
        if glm_sp(c, n, b, t) {
            let c_rs = crate::emit_xreduce_scatter(
                b,
                xgate,
                xr_cus,
                &[c_cmb],
                n.dg_tp,
                t * h,
                tp,
                n.slot_b,
                None,
                None,
            );
            glm_sp_residual(b, t, tp, h, x_out, n.xmid, n.dg_tp, &[c_rs])
        } else if xr_res_fold() {
            // XR+Residual fold — same seam shape as the MoE block's, degenerate routing aside.
            emit_xreduce_twoshot_band(
                b,
                xgate,
                xr_cus,
                &[c_cmb],
                n.attn,
                t * h,
                tp,
                n.slot_b,
                0,
                Some((n.xmid, x_out)),
            )
        } else {
            let c_xr = emit_xreduce(b, xgate, false, xr_cus, c_cmb, n.attn, t * h, tp, n.slot_b);
            b.emit(DevOp::Residual, pf_wide_cus(n_cu, t * h), &[c_xr], |d| {
                d.t[0] = x_out;
                d.t[1] = n.xmid;
                d.t[2] = n.attn;
                d.i[0] = t * h;
                d.f[0] = 1.0;
            })
        }
    } else {
        b.emit(DevOp::MoeCombinePf, all.clone(), &[c_d], |d| {
            d.t[0] = x_out;
            d.t[1] = n.xmid;
            d.t[2] = TENSOR_NONE; // no shared expert on a dense layer
            d.t[3] = n.part;
            d.i[0] = h;
            d.i[1] = DENSE_TOP_K;
            d.i[2] = t;
        })
    }
}
