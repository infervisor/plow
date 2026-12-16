use super::*;

/// LAYER-SEAM FOLD (`PLOW_GLM_FUSE_SEAM=1`, opt-in): the MoE/dense tail's `Residual` and the NEXT
/// layer's `input_layernorm` `RmsNorm` are the SAME `AddNorm` pair the attention seam already fuses
/// under `PLOW_GLM_FUSE_B1` — `x_out = xmid + ffn` immediately followed by `xn = rmsnorm(x_out)`,
/// with nothing in between and no other consumer. One `AddNorm` packet writes both.
///
/// It deletes ONE single-workgroup packet per layer. That shape is the whole point: on the traced
/// decode step (perf-data/plow-gfx942/glm52-decode-packet-folds.md) the tail `Residual` and the
/// next layer's `RmsNorm` are b=1 packets of 4.1 and 5.8 us sitting back-to-back on the serial
/// chain, and the census's standing rule is that a 1-workgroup packet is a pure CAUSE of gate
/// stall — it waits for nothing (0.001 ms/CU blocked) and everything waits for it.
///
/// It needs NO new plumbing, which is why it is cheap: the next layer's gamma is `n.lw[slot+1].gin`
/// (the blocks are emitted in `slot` order over the same table), and "my input is already normed"
/// is exactly `slot > 0`. The LAST layer keeps the plain `Residual` — `emit_glm_tail`'s final
/// `model.norm` is a different gamma and a different consumer — and so does any single-block
/// bring-up program, where `n.lw.len() == 1`.
///
/// NOT byte-identical, same reason `PLOW_GLM_FUSE_B1` is not: `d_add_norm` reduces over the
/// UN-ROUNDED `a + b` while the split path norms the bf16-rounded `x_out`. The residual stream
/// itself is unchanged (still the bf16 `x_out`), so the drift is confined to one norm per layer —
/// but it is a logit-gate change, not a `cmp` change, and it ships opt-in behind the HF-coherence
/// gate like B1 did.
/// TP-ONLY, and that is structural rather than a scope cut. At `tp == 1` there IS no tail
/// `Residual` to fold: the `MoeCombine`/dense-down packet writes `x_out = xmid + ffn` itself
/// (the collective is what forces the partial+Residual split in the first place), so the seam is
/// a lone `RmsNorm` and folding it would need a norm epilogue inside the combine — a different
/// change. Both ends of the seam ask this one predicate, so producer and consumer cannot disagree.
///
/// `gin` is the `input_layernorm` the seam's `AddNorm` normalizes with. Under `PLOW_EMIT_REWRITE`
/// the rewrite's extracted fused graph decides each seam in place of the knob.
pub(super) fn glm_fuse_seam(b: &Builder, tp: u32, gin: u32) -> bool {
    crate::rewrite_lower::fused(b, crate::rewrite_lower::Lowering::AddNorm, gin)
        .unwrap_or(emit_config::active().glm_fuse_seam)
        && tp > 1
}

/// The Q-NORM FOLD gate (`PLOW_GLM_FUSE_QNORM`): may `q_a_layernorm` be computed inside fusion
/// G's `GemvQkv` staging instead of as its own one-workgroup packet?
///
/// Every condition here is a REFUSAL, not a silent downgrade, except the knob itself — a fold
/// that quietly did not happen would show up only as a missing win, and a fold that quietly DID
/// happen on a shape the kernel cannot take would read an LDS arena it never filled.
///
/// * `fuse_g` — the fold has exactly one consumer only because A/G fusion made it one. The split
///   form has two (`q_absorb` and `q_rope` as separate GEMVs), and op_gemm.h's `norm == 2` note
///   is explicit that a fold across N consumers costs (N-1) extra reductions. `fuse_g` is
///   hardcoded on today; this states the dependency rather than assuming it.
/// * `!mx` — under MXFP4 fusion G is `GemvQkvMxfp4` (op 114), whose i5/i6/i7 already carry the
///   three E8M0 scale rows and whose body has no fold arm. Refuse rather than emit a packet
///   whose reading depends on which opcode the object happens to implement.
/// * `!dsa` — an armed DSA gate gives `n.qlat` a SECOND consumer, the lightning indexer's
///   `q_idx` projection (`gemv_blk(.., n.qidx, n.qlat, w.iwqb, ..)`). Folding the norm into
///   fusion G alone would leave that GEMV reading a tensor nothing writes.
/// * the shape — mirrors `d_gemv_t`'s `fold` test and `d_rmsnorm`'s `fits` test, the same pair
///   [`crate::k3::fuse_norm_gemv`] checks. The arena comes from [`crate::gm_lds_halves`], i.e.
///   the arena the DECODE OBJECT FOR THIS PART actually has — 15,360 halves on gfx942's shipped
///   `PLOW_OCC4` profile, 73,728 on CDNA4. It was written against the flat CDNA4 constant, which
///   made the bound optimistic by 4.8× on gfx942 and left the kernel's trap as the only thing
///   standing between a too-large `ql` and a silent LDS overrun. GLM's `ql` is 1536 and clears
///   either, so this is exact-instead-of-lucky rather than a behaviour change.
pub(super) fn glm_fuse_qnorm(fuse_g: bool, mx: bool, dsa: bool, ql: u32) -> bool {
    if !emit_config::active().glm_fuse_qnorm {
        return false;
    }
    assert!(
        fuse_g && !mx,
        "PLOW_GLM_FUSE_QNORM=1 needs the A/G-fused bf16 `GemvQkv` (op 22): fuse_g={fuse_g}          mxfp4={mx}. The split form gives q_a_layernorm two consumers and op 114 has no fold arm."
    );
    assert!(
        !dsa,
        "PLOW_GLM_FUSE_QNORM=1 with an armed DSA gate: the lightning indexer's q_idx projection          is a SECOND consumer of n.qlat, so deleting the q_a_layernorm packet would leave it          reading a tensor nothing writes. Emit with PLOW_GLM_DSA=0 (the shipped best config) or          without this knob."
    );
    assert!(
        ql as u64 + crate::GV_NORM_SCRATCH <= crate::gm_lds_halves()
            && ql <= crate::RN_REG * crate::PLOW_THREADS
            && ql % 8 == 0,
        "PLOW_GLM_FUSE_QNORM=1 at q_lora_rank={ql}: the fold needs the LDS-staged arm          (ql + GV_NORM_SCRATCH <= GM_LDS_HALVES) and d_rmsnorm's register path          (ql <= RN_REG*PLOW_THREADS, ql % 8 == 0)."
    );
    true
}

/// The gamma the layer-seam fold's `AddNorm` normalizes with: the NEXT layer's `input_layernorm`,
/// or `None` when there is no next layer in this program (last layer, or a single-block bring-up).
pub(super) fn seam_next_gin(b: &Builder, n: &GlmTn, slot: usize, tp: u32) -> Option<u32> {
    let gin = n.lw.get(slot + 1)?.gin;
    glm_fuse_seam(b, tp, gin).then_some(gin)
}

/// Workgroup list for the ELEMENTWISE spine ops (`Residual`).
///
/// They ship on `vec![0u32]` — ONE workgroup of 256 — and that is not a correctness
/// requirement: `d_residual` is a pure elementwise `out = (a+b)*scale` strided by
/// `nblk * PLOW_THREADS * 8`, so any width covers every element exactly once and the output
/// is BIT-IDENTICAL. It is, per the 2026-07-28 stall census, the second-largest single cause
/// of gate stall in GLM decode: 156 packets/token, 3.7 us each, during which the other 255
/// CUs spin.
///
/// `GLM_SPINE_CUS=k` is a CEILING INSTRUMENT, not a default. knob-contract §6b-i is the reason
/// it is opt-in: widening a producer takes its consumer from waiting on a max over 1 straggler
/// to a max over k, and that has already cost more than it saved once (`flash_merge` 32->256,
/// +0.555 ms). Measure before changing the default.
pub(super) fn spine_cus(n_cu: u32) -> Vec<u32> {
    match emit_config::active()
        .glm_spine_cus
        .as_deref()
        .and_then(|v| v.parse::<u32>().ok())
    {
        Some(k) if k > 1 => (0..k.min(n_cu)).collect(),
        _ => vec![0u32],
    }
}

pub(super) fn decode_norm_cus(n_cu: u32, rows: u32) -> Vec<u32> {
    if emit_config::active().glm_decode_norm_rows() {
        (0..rows.min(n_cu)).collect()
    } else {
        vec![0]
    }
}

/// The workgroups a `HeadNormRope` packet can actually use, as a slice of `cus` starting at
/// `start`.
///
/// `d_headnorm_rope` gives one WAVE per work item —
/// `for (w = slice*PLOW_WAVES + wave_in_blk; w < ntok*nhead; w += nblk*PLOW_WAVES)` — so the
/// packet saturates at `ceil(ntok*nhead / PLOW_WAVES)` workgroups. Every workgroup past that
/// runs the loop ZERO times: it polls the packet's arrival counter, takes the acquire fence,
/// and exits. GLM decode hands all 256 to a q-side rope that needs **2** (`nh_l` = 16 heads over
/// 8 waves) and a k-side rope that needs **1** (the shared single-head rope).
///
/// This is knob-contract §4's recurring bug shape and the dense emitter already knows the rule
/// (`lib.rs` `headnorm_items`/`WAVES`, and the load-bearing `8` at `lib.rs:2504`); the MLA
/// emitter never got it, exactly as it never got `emit_xreduce`'s sizing.
///
/// MEASURED, GLM-5.2 TP4 decode, ctx 1024, one lease, control interleaved at positions 1/4/6
/// (26.768 / 26.799 / 26.650, mean 26.739, sd 0.076): **−1.148 ms/token (−4.3%) on its own**,
/// −1.674 together with `elem_cus`, and **token-identical over 24 generated ids with 0
/// cross-rank disagreements** on every arm. On the shipping blob's own trace the 254 empty
/// workgroups burn 0.968 ms/CU/token — the same estimator that said 1.779 for the collective
/// before `xrfit` took 1.82 ms out. (`perf-data/glm52-narrow-op-sizing.md`)
///
/// `start` is load-bearing. The q and k ropes are CONCURRENT siblings — both gated only on the
/// QKV GEMV, and all 78 pairs overlap in the shipping trace. Narrowing both onto `cus[..need]`
/// would land them on the SAME workgroups, and the interpreter walks the packet stream per
/// workgroup, so they would run one after the other. `glm_glu_halves` exists for precisely this
/// reason; disjoint slices keep the pair concurrent.
///
/// Pure narrowing of whatever the caller allowed, and BIT-IDENTICAL: slices `0..need` own
/// exactly the work items they own today, only the empty slices go away. Prefill needs no arm —
/// its `ntok*nhead` exceeds `PLOW_WAVES * cus.len()`, so `need` saturates at `cus.len()`,
/// `start` clamps to 0, and the packet is unchanged.
pub(super) fn rope_cus(cus: &[u32], start: usize, ntok: u32, nhead: u32) -> Vec<u32> {
    let items = ntok as u64 * nhead as u64;
    let need = (items.div_ceil(WG_WAVES as u64).max(1) as usize).min(cus.len());
    let start = start.min(cus.len() - need);
    cus[start..start + need].to_vec()
}

/// The workgroups a flat elementwise `[n]` packet can actually use.
///
/// `d_moe_combine` gives one element per thread (`gid = slice*PLOW_THREADS + threadIdx.x`,
/// stepped by `nblk*PLOW_THREADS`), so it saturates at `ceil(n / PLOW_THREADS)` — **12** for
/// GLM's hidden 6144, against the 256 the MLA emitter hands it. Same rule and same constant as
/// `emit_xreduce`'s `ceil(xr_elems/512)`, and the same reason the dense emitter's
/// *"Elementwise ops sized to their ACTUAL work, not handed the whole machine"* comment exists.
///
/// No `start`: the combine is the MoE block's join, gated on every expert plus the shared
/// branch, so it has no concurrent sibling to be disjoint from.
///
/// MEASURED on the same lease as `rope_cus`: **−0.506 ms/token (−1.9%) on its own**, and the two
/// compose additively (−1.148 + −0.506 = −1.654 predicted, **−1.674 measured**, inside the
/// control's own 0.076 sd). Token-identical, 0 cross-rank disagreements.
///
/// **This is an EMIT-TIME change: every already-built `.pkt` keeps the old width until it is
/// re-emitted** — the same caveat `xrfit` carries.
pub(super) fn elem_cus(cus: &[u32], n: u32) -> Vec<u32> {
    let need = (n.div_ceil(WG_THREADS).max(1) as usize).min(cus.len());
    cus[..need].to_vec()
}

/// `PLOW_GLM_WGFIT=0` restores the un-narrowed widths for the three sizing rules below
/// (`mla_fold_cus`, `flash_mla_cus`, `blocked_gemv_cus`), so the control arm of an A/B comes out
/// of the SAME `plowc` binary as the fixed one. Default ON: all three are pure narrowings of a
/// work-item map the kernel already owns, so the emitted arithmetic is unchanged and the only
/// thing that goes away is empty workgroups. Same shape as `PLOW_GLM_FUSE_A`, and the same reason
/// it exists.
///
/// Default ON. `PLOW_GLM_WGFIT=0` disables the narrowing for the A/B control arm.
pub(super) fn wgfit() -> bool {
    emit_config::active().glm_wgfit
}

/// V-tile `exec_mla_merge_fold` (runtime/amd/interp.hip) picks for a fold packet of `bh` =
/// `n_batch * n_head_local` rows at width `v`, dispatched on `nblk` workgroups.
///
/// Mirrored here, and NOT approximated, because the tile decides the packet's work-item count AND
/// its fold map — `NV`/`LS`/`BL` are all functions of VT, so two VTs reassociate the `l` sum
/// differently and do not agree bit for bit. A width that flipped the branch would therefore be a
/// numerics change wearing a dispatch change's clothes.
pub(super) const MLA_FOLD_VT: u32 = 32; // matches the op_attention.h PLOW_MLA_FOLD_VT default
pub(super) fn mla_fold_vt(bh: u32, nblk: u32, v: u32) -> u32 {
    if bh != 0 && bh * 8 <= nblk {
        MLA_FOLD_VT
    } else if (128..256).contains(&v) {
        128
    } else {
        256
    }
}

/// The workgroups a `MlaMergeFold` packet can actually use.
///
/// `d_mla_merge_fold` grid-strides `for (w = slice; w < n_work; w += nblk)` over
/// `n_work = n_batch * n_head * ceil(v / VT)` — one (row, V-tile) item per step — so the packet
/// saturates at `n_work` workgroups, and every one past that polls the arrival counter, takes the
/// system-scope acquire fence and exits without touching a float. GLM-5.2 at TP4 is
/// `1 * 16 * ceil(256/32)` = **128**, against the 256 the MLA emitter hands it.
///
/// MEASURED on the shipping trace (`glm52_skew/tr/xrfit`, the post-`xrfit` control): **exactly
/// 128.0 empty workgroups per packet** on all 78 packets — bodies split cleanly at ~2700 ticks
/// (slices 0..127) against ~550 (slices 128..255) — burning **0.220 ms/CU/token**. That is the
/// same estimator that read 0.968 for `rope_cus` (measured −1.148 ms on the token) and 1.779 for
/// the collective before `xrfit` (measured −1.820), so it is calibrated near 1:1.
///
/// After the narrowing `n_work == nblk`: workgroup `slice` owns work item `slice` and nothing
/// else, exactly as it does today, so the packet is BIT-IDENTICAL — and no straggler max grows,
/// because knob-contract §6b-i is about WIDENING a producer and the workgroups removed here did
/// no work to be waited on.
///
/// The refusal at the end is load-bearing. At `v = 128` (Kimi-K3) with `bh*8 <= nblk`, VT is 32
/// and `need = bh*4`, which no longer satisfies `bh*8 <= need` — the interpreter would re-pick
/// VT=128, a different fold map and a different sum order. Narrowing is legal only when it leaves
/// the branch where it found it.
pub(super) fn mla_fold_cus(cus: &[u32], bh: u32, v: u32) -> Vec<u32> {
    let nblk = cus.len() as u32;
    if !wgfit() || nblk == 0 || bh == 0 || v == 0 {
        return cus.to_vec();
    }
    let vt = mla_fold_vt(bh, nblk, v);
    let need = (bh * v.div_ceil(vt)).clamp(1, nblk);
    if mla_fold_vt(bh, need, v) != vt {
        return cus.to_vec();
    }
    cus[..need as usize].to_vec()
}

/// The workgroups a `FlashMlaDecode` / `FlashGatherDecode` packet can actually use.
///
/// `d_flash_mla_decode` grid-strides `for (w = slice; w < n_work; w += nblk)` over
/// `n_work = n_batch * n_tok * (n_head / GF) * nsplit`, so the packet saturates there.
///
/// `GF` is read LITERALLY from `i[7]`, because the interpreter now dispatches every value it can
/// carry. It did not always: `exec_flash_mla_decode` used to instantiate `GF ∈ {2, 4}` only, so an
/// `i[7]` of 8 ran the GF=4 body and this helper had to MIRROR THE DISPATCH rather than the field
/// — reading 8 literally would have halved the width and DROPPED WORK. With the GF=8 arm in place
/// the mirror is gone and the field is the truth.
///
/// At GF=4 the narrowing is INERT, and that is not luck: `glm_nsplit`'s chip-fill cap is
/// `ceil(n_cu / (nh_l / GLM_MLA_GF))` with the same `GLM_MLA_GF = 4`, so the two cancel and
/// `n_work` lands exactly on `n_cu`. It does not cancel at either end:
///
/// - **GF=2** (max_ctx <= 4096): `n_grp` doubles to `nh_l/2` while `nsplit` stays capped for GF=4,
///   so GLM-5.2 TP4 at max_ctx 1024 is `(16/2) * 16 = 128` work items on 256 workgroups. Short-ctx
///   GLM blobs — which the ctx sweeps emit — carried the same 2x over-dispatch `MlaMergeFold` had.
/// - **GF=8** (max_ctx > 4096): `n_grp` HALVES to `nh_l/8`, so TP4 at ctx 32768 is `2 * 64 = 128`
///   work items where GF=4 had 256. Narrowing to 128 stops launching 128 workgroups that grid-
///   stride straight past `n_work` and exit — the §6c/L6 shape, pure narrowing, bit-identical —
///   but it does NOT recover the parallelism: at GF=8 half the chip has no flash work to do
///   unless `PLOW_MLA_NS` doubles nsplit. That is the whole GF=8 trade and it is why the arm has
///   to be measured end-to-end rather than argued from latent bytes.
pub(super) fn flash_mla_cus(
    cus: &[u32],
    n_batch: u32,
    n_tok: u32,
    nh_l: u32,
    gf_field: u32,
    nsplit: u32,
) -> Vec<u32> {
    let nblk = cus.len() as u32;
    if !wgfit() || nblk == 0 {
        return cus.to_vec();
    }
    let gf = if gf_field == 0 { GLM_MLA_GF } else { gf_field };
    // `n_head / GF`, integer, NO clamp — the kernel does not clamp either, and a shape where this
    // is 0 runs no work at all today. Narrowing must not paper over that; hand the list back.
    // (`glm_gf` clamps GF to `nh_l` so the emitter never produces that shape; this stays defensive
    // because `flash_mla_cus` is also reachable from tests with a hand-written `gf_field`.)
    let n_work = n_batch * n_tok * (nh_l / gf) * nsplit;
    if n_work == 0 {
        return cus.to_vec();
    }
    cus[..n_work.min(nblk) as usize].to_vec()
}

/// The workgroups a GV_BLOCKED gemv-family packet can use for `n` output columns.
///
/// `gemv_rows` / `gemv_qkv_rows` / `gemv_glu_rows` all own columns in CONTIGUOUS runs (op_gemm.h,
/// `GV_BLOCKED=1`, the default and the form `PLOW_FINE`'s dependency map assumes): workgroup
/// `slice` takes `[slice*per, slice*per + per)` with `per = ceil(n / nblk)`. When `n` is not a
/// multiple of `nblk` that CEILING leaves a tail of workgroups whose `n0` is already past `n` —
/// GLM's fused q_a|kv_a|k_rope packet is `n = 2624` over 256 workgroups, `per = 11`, so slices
/// 239..255 own **nothing**. Measured on the same trace: 17 empty workgroups on each of the 78
/// fusion-A packets, ~950 ticks each (they still stage `x` into LDS before finding no columns),
/// **0.049 ms/CU/token**.
///
/// `need = ceil(n / per)` is a FIXED POINT of the kernel's own arithmetic —
/// `ceil(n / ceil(n / per)) == per` — so `per`, and therefore every surviving workgroup's
/// `[n0, n1)`, is unchanged and the packet is bit-identical. Under `GV_BLOCKED=0` the interleaved
/// map covers every column at any `nblk`, so the narrowing stays CORRECT there; it is simply not
/// the shape it was derived for.
pub(crate) fn blocked_gemv_cus(cus: &[u32], n: u32) -> Vec<u32> {
    let mut nblk = cus.len() as u32;
    if !wgfit() || nblk == 0 || n == 0 {
        return cus.to_vec();
    }
    // PLOW_GLM_GEMV_WG caps the dispatch width of every blocked GEMV — a
    // rows-per-wave probe (gemv-mlp-and-tensile.md: GEMV efficiency tracks work
    // per wave; at 304 wgs the narrow fusions run ~1 row/wave). Unset ⇒
    // byte-identical.
    if let Some(cap) = emit_config::active().glm_gemv_wg {
        nblk = nblk.min(cap.max(1));
    }
    let per = n.div_ceil(nblk);
    let need = n.div_ceil(per).clamp(1, nblk);
    cus[..need as usize].to_vec()
}

/// Apply an opt-in shape-keyed cap, then reuse the standard fixed-point mapping.
pub(crate) fn blocked_gemv_cus_tuned(cus: &[u32], n: u32, k: u32) -> Vec<u32> {
    let Some(cap) = emit_config::active().gemv_wg_for(n, k) else {
        return blocked_gemv_cus(cus, n);
    };
    if !wgfit() || cus.is_empty() || n == 0 {
        return cus.to_vec();
    }
    let mut scoped = cus.to_vec();
    scoped.truncate(cap.min(scoped.len() as u32).max(1) as usize);
    let per = n.div_ceil(scoped.len() as u32);
    let need = n.div_ceil(per).clamp(1, scoped.len() as u32);
    scoped.truncate(need as usize);
    scoped
}

/// `PLOW_GLM_DECODE_GEMM_ROWS`: the prefill GEMM tile a `rows`-row decode projection of
/// `[n, k]` takes instead of the row-bucketed GEMV, or `None` when the rung is not routed.
/// Row-pure ops: a decode row is a sequence here and a token at prefill, and the tile reads
/// rows `0..rows` of `x` either way. Restricted to the tiles the decode object's LDS arena
/// (`PLOW_GM_ARENA` = max of the default and 64x128 rungs) is sized for.
pub(crate) fn glm_decode_gemm_tile(rows: u32, n: u32, k: u32, n_cu: u32) -> Option<DevOp> {
    if !crate::emit_is_amd() || !emit_config::active().glm_decode_gemm_rows_on(rows) {
        return None;
    }
    Some(glm_decode_tile_of(crate::pick_tile(
        rows,
        n,
        k,
        n_cu,
        kernelcaps::QuantScheme::None,
    )))
}

/// The decode object's tile for a prefill pick. Not GemmMed: the GLM_SHARD_HEAD B=128 shard
/// (N = vocab/8) picked it, and on the gfx950 decode object it ran in 8 us (floor ~30 us) and
/// every sequence sampled garbage. Nothing showed the failure to be specific to the head shape.
pub(super) fn glm_decode_tile_of(op: DevOp) -> DevOp {
    if matches!(op, DevOp::GemmSmall | DevOp::Gemm) {
        op
    } else {
        DevOp::GemmSmall
    }
}

pub(super) fn glm_decode_gemv_cus(cus: &[u32], op: DevOp, n: u32, k: u32) -> Vec<u32> {
    if matches!(op, DevOp::Gemv | DevOp::GemmF32)
        && emit_config::active().gemv_wg_for(n, k).is_some()
    {
        blocked_gemv_cus_tuned(cus, n, k)
    } else {
        cus.to_vec()
    }
}

/// Decode rungs that may carry native GEMMs at all.
///
/// The single source of truth for the rung half of the native-GEMM predicate. The decode builder
/// must call `deny_uniseg` for exactly these rungs (`glm_emit_decode`): a raw Tensile kernel
/// cannot join the interpreter's counter protocol, so it needs its own ordered segment. Deriving
/// the two independently is how rung 32 came to emit 15 native GEMMs into a single segment.
///
/// 32 is the widest rung, and serving `capacity` is exactly that width — a rung that misses this
/// route sets the concurrency ceiling while running the GEMV arithmetic the rung sweep measured at
/// 2.4x the Tensile path. `glm_lt_decode_gfx942.json` pins MT32x16x256, MT32x16x512 and
/// MT32x32x256, which lost their only consumer when the ladder dropped rung 20.
pub(super) fn glm_decode_lt_rung(rows: u32) -> bool {
    let cfg = emit_config::active();
    matches!(rows, 16 | 32) || (cfg.glm_gemm_lt_decode_ext() && rows == 8)
}

/// Whether [`emit_glm_decode_gemm_lt`] routes a `rows`-row decode projection of `shape` to the
/// native GEMM.
pub(super) fn glm_decode_lt_routes(rows: u32, shape: [u32; 2]) -> bool {
    let cfg = emit_config::active();
    // The EXT set: rung 8, and the narrow projections whose MM16 GEMV moves 14-65 GB/s
    // (k_rope, q_rope, indexer k/weights, lm_head). Measured against the pinned kernels on one
    // MI300X; see docs/flags-reference.md `PLOW_GLM_GEMM_LT_DECODE_EXT`.
    let ext = cfg.glm_gemm_lt_decode_ext();
    let rows_ok = glm_decode_lt_rung(rows);
    let shape_ok = matches!(
        shape,
        [2048, 6144] | [512, 6144] | [4096, 2048] | [6144, 2048] | [256, 6144] | [6144, 256]
    ) || (ext
        && matches!(
            shape,
            [64, 6144] | [512, 2048] | [128, 6144] | [32, 6144] | [19360, 6144]
        ));
    cfg.glm_gemm_lt_decode() && rows_ok && shape_ok
}

pub(super) fn emit_glm_decode_gemm_lt(
    b: &mut Builder,
    c: &GlmCfg,
    enc: MoeEnc,
    rows: u32,
    operands: [u32; 3],
    shape: [u32; 2],
    deps: &[u32],
) -> Option<u32> {
    if !glm_decode_lt_routes(rows, shape) {
        return None;
    }
    assert!(
        crate::emit_is_amd()
            && c.tp == 8
            && c.hidden == 6144
            && b.n_cu() == 304
            && enc != MoeEnc::Mxfp4,
        "native GLM decode GEMM requires gfx942 TP8 BF16 projections"
    );
    let counter = b.emit(DevOp::GemmLtPf, vec![0], deps, |d| {
        d.t[..3].copy_from_slice(&operands);
        d.i[..4].copy_from_slice(&[rows, shape[0], shape[1], 1]);
    });
    b.isolate(counter);
    Some(counter)
}

/// Emit the shared MLA attention sub-block (input norm -> q/kv down + absorbed folds -> dynamic
/// interleaved RoPE on the 64 rope dims -> FLASH_MLA_DECODE -> merge -> O_UV_FOLD -> o_proj ->
/// residual -> post-attention norm). Writes `n.xn2` (the FFN input) and returns the post-attn-norm
/// completion dep. IDENTICAL for the dense (0-2) and MoE (3-77) layers, so both blocks call it.
///
/// `rows` is the DECODE BATCH — sequences, one new token each, not a token axis. At `rows == 1`
/// every packet below is byte-identical to before the parameter existed. At `rows > 1`:
///   * every projection runs at `M = rows` (all in `GEMV_BUCKET_OPS`, object `PLOW_GEMV_MM` must
///     cover it — `check_gemv_capacity` refuses the mismatch at load);
///   * the two KV writers switch to the batch-major ring form (`i[6] = n_batch_kv`, `j[0] = ctx`):
///     row `t` writes ITS OWN slot's ring at `pos[t]`, which is what frees the host from patching
///     `i[2]`/`i[3]` per step (`patch_kvrow` runs only at batch 1);
///   * the flash reads per-row `kv_len` (ragged, proven by `probes/raggedkv_*`).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_glm_mla(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    slot: usize,
    ctx: u32,
    rows: u32,
    dbatch: u32,
    enc: MoeEnc,
    x_in: u32,
    pre: &[u32],
    raw_output: bool,
    xgate: &mut u32,
    xr_cus: &[u32],
) -> u32 {
    emit_glm_mla_ex(
        b, c, n, slot, ctx, rows, dbatch, enc, x_in, pre, raw_output, xgate, xr_cus, false,
    )
}

/// `prenormed`: the single `pre` dep already wrote `n.xn = rmsnorm(x_in) * gin`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm_mla_ex(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    slot: usize,
    ctx: u32,
    rows: u32,
    dbatch: u32,
    enc: MoeEnc,
    x_in: u32,
    pre: &[u32],
    raw_output: bool,
    xgate: &mut u32,
    xr_cus: &[u32],
    prenormed: bool,
) -> u32 {
    let enc = if c.quark_mixed { MoeEnc::Bf16 } else { enc };
    let all = b.all();
    let one = vec![0u32];
    let (h, nh, dk, dr, vd, ql) = (c.hidden, c.heads, c.kv_lora, c.qk_rope, c.v_head, c.q_lora);
    let tp = c.tp;
    let nh_l = nh / tp; // this rank's head-shard (column-parallel by head); tp==1 => nh
    let w = &n.lw[slot];
    let eps = c.eps;
    // GEMV helper (M=1 decode, no norm fold) — the bf16 projection form both B4 passes used, or its
    // MXFP4 (w4a16) twin. `sc` is the E8M0 scale handle, TENSOR_NONE off the MXFP4 arm. w4a16 and
    // not A4W4 here on purpose: at M=1 this is weight-bandwidth-bound, and the MX scale folds into
    // the fp4->bf16 convert EXACTLY (E8M0 is a power of two), so there is no dequant in the epilogue
    // to pay for — the same conclusion `d_gemv_mxfp4` reached.
    let gemv = |b: &mut Builder,
                out: u32,
                x: u32,
                wt: u32,
                sc: u32,
                nn: u32,
                k: u32,
                deps: &[u32]|
     -> u32 {
        let op = if enc == MoeEnc::Mxfp4 {
            DevOp::GemvMxfp4
        } else {
            DevOp::Gemv
        };
        if enc != MoeEnc::Mxfp4 {
            if let Some(counter) = emit_glm53_lt_dec(b, out, x, wt, rows, nn, k, deps) {
                return counter;
            }
        }
        if let Some(counter) = emit_glm_decode_gemm_lt(b, c, enc, rows, [out, x, wt], [nn, k], deps)
        {
            return counter;
        }
        if enc != MoeEnc::Mxfp4 {
            if let Some(tile) = glm_decode_gemm_tile(rows, nn, k, b.n_cu()) {
                return b.emit(tile, all.clone(), deps, |d| {
                    d.t[0] = out;
                    d.t[1] = x;
                    d.t[2] = wt;
                    d.i[0] = rows;
                    d.i[1] = nn;
                    d.i[2] = k;
                });
            }
        }
        b.emit(op, glm_decode_gemv_cus(&all, op, nn, k), deps, |d| {
            d.t[0] = out;
            d.t[1] = x;
            d.t[2] = wt;
            if enc == MoeEnc::Mxfp4 {
                d.t[3] = sc;
            }
            d.i[0] = rows;
            d.i[1] = nn;
            d.i[2] = k;
            d.f[0] = 1.0;
        })
    };
    // Standard Gemma-proven decode fusions. Each defaults ON; set the
    // env to "0" to emit the unfused baseline for a before/after measurement. A and G are byte-exact
    // (GemvQkv concatenates output columns — identical per-column dot/wave_sum/f2bf as the split
    // GEMVs); B1 is algebraically exact (AddNorm reduces over the un-rounded sum — see note below).
    // MXFP4 now has its own GEMV_QKV twin (`DevOp::GemvQkvMxfp4`, op 110), so A and G fuse under it
    // as well. The three E8M0 scale rows the fused bf16 op had nowhere to put ride i5/i6/i7 as
    // TENSOR HANDLES — the demotion `DevOp::GemvQkvg` established, applied to the operand that is
    // strictly safer to demote than the weight it belongs to (read-only, and a wrong one is off by
    // a per-block power of two, i.e. visible in the first token). Byte-exact to the split
    // `GemvMxfp4` calls for the same reason the bf16 pair is byte-exact to its split Gemvs.
    let mx = enc == MoeEnc::Mxfp4;
    let lin_fp8 = glm_linear_fp8(enc);
    // TASK-9 FIT GATE (perf-data glm52-batched-decode-r4.md, TASK 9 ROOT CAUSE). GemvQkv
    // stages rows*K halves of x in LDS unconditionally — op_gemm.h: "x is ALWAYS staged in
    // LDS here: plowc emits this op only when M*K fits GM_LDS_HALVES" — so choosing the fused
    // opcode IS that promise, and at rows > 1 it must be checked, not assumed (the dense-GQA
    // path grew this gate at §6g-WALK; this emitter never called it — the separate-path
    // disease). The walking object stages one MM-row band at a time; without a walk, the
    // whole packet's rows must fit. The unfused arms below route through DevOp::Gemv, whose
    // body has its own per-op fit fallback and is correct at any M. rows=1 fits both products
    // on every arch in the tree, so single-row emits stay byte-identical.
    let lds_fit = crate::gm_lds_halves();
    let tile_route = emit_config::active().glm_decode_gemm_rows_on(rows) && !mx;
    let fuse_a = (crate::gemv_staged_rows(rows) as u64) * (h as u64) <= lds_fit && !tile_route;
    let fuse_g = (rows as u64) * (ql as u64) <= lds_fit && !tile_route;
    // B1 defaults OFF (opt-in): AddNorm reduces over the un-rounded a+b sum, so unlike A/G it is NOT
    // byte-identical to the split Residual+RmsNorm — a reorder-level fp diff that flips one early
    // greedy argmax and cascades. Ship it only behind the HF-coherence gate; PLOW_GLM_FUSE_B1=1 opts in.
    let fuse_b1 = crate::rewrite_lower::fused(b, crate::rewrite_lower::Lowering::AddNorm, w.gpost)
        .unwrap_or(emit_config::active().glm_fuse_b1);

    // --- MLA ---
    // 1 input_layernorm
    // `pre` chains this layer's first op to the PREVIOUS layer's output (x_in), so the 78 layers run
    // in sequence rather than racing on the shared scratch/x buffers. Empty for the single-layer gate
    // (x_in is pre-uploaded before the launch, so no on-device producer to wait on).
    // LAYER-SEAM FOLD: under `PLOW_GLM_FUSE_SEAM` the PREVIOUS layer's tail already wrote
    // `n.xn = rmsnorm(x_in)` in the same `AddNorm` that produced `x_in` itself, so this packet is
    // not emitted and the chain hangs straight off `pre`. `slot > 0` is the whole condition: the
    // blocks are emitted in slot order, layer 0's input comes from the embedding (nothing upstream
    // to fold into), and `seam_next_gin` is what guarantees the producer actually did it (it
    // returns None for the last slot, so the two ends of the seam agree by construction).
    let seam_fold = prenormed || (slot > 0 && glm_fuse_seam(b, tp, w.gin));
    let dec_norm_q = emit_config::active().glm_norm_q128
        && emit_config::active().glm_qkva_w8a8
        && !seam_fold
        && h % 128 == 0;
    let c_rn1 = if seam_fold {
        assert_eq!(
            pre.len(),
            1,
            "layer-seam fold expects exactly one upstream dep (the previous block's AddNorm); \
             got {} — the chain shape changed and the fold's producer is no longer identifiable",
            pre.len()
        );
        pre[0]
    } else {
        b.emit(DevOp::RmsNorm, decode_norm_cus(b.n_cu(), rows), pre, |d| {
            d.t[0] = n.xn;
            d.t[1] = x_in;
            d.t[2] = w.gin;
            d.i[0] = rows;
            d.i[1] = h;
            d.f[0] = eps;
            if dec_norm_q {
                // PLOW_GLM_NORM_Q128: the block-128 quant rides the norm (d_rmsnorm_q128).
                d.t[3] = n.qkva_xq;
                d.t[4] = n.qkva_xs;
                d.i[4] = 128;
            }
        })
    };
    // 2/6/8 down-projections. FUSION A (audit §A): q_a, kv_a and k_rope ALL read n.xn with K=h, so
    //   their output columns concatenate into ONE GemvQkv (Nq=ql q_a, Nk=dk kv_a, Nv=dr k_rope) that
    //   fills every wave (fixing the k_rope/kv_a CU-starvation) and deletes 2 gates/layer. Byte-exact
    //   to the three Gemvs. Legal: M*K = h fits GM_LDS_HALVES.
    let (c_qad, c_ckvd, c_krr) = if emit_config::active().glm_qkva_w8a8 {
        let done = emit_glm_qkva_w8a8(b, &all, n, w, rows, h, ql, dk, dr, c_rn1, dec_norm_q);
        (done, done, done)
    } else if fuse_a {
        // n = ql + dk + dr concatenated columns; `blocked_gemv_cus` drops the ceiling tail that
        // owns none of them (GLM TP4: 2624 over 256 => slices 239..255 are empty).
        let fa_cus = blocked_gemv_cus(&all, ql + dk + dr);
        let fa_op = if mx {
            DevOp::GemvQkvMxfp4
        } else {
            DevOp::GemvQkv
        };
        let c_fa = b.emit(fa_op, fa_cus, &[c_rn1], |d| {
            d.t[0] = n.qlr;
            d.t[1] = n.xn;
            d.t[2] = w.qad; // q_a   -> Nq=ql
            d.t[3] = n.ckvraw;
            d.t[4] = w.ckvd; // kv_a  -> Nk=dk
            d.t[5] = n.krr;
            d.t[6] = w.krotd; // k_rope-> Nv=dr
            d.i[0] = rows;
            d.i[1] = ql;
            d.i[2] = h;
            d.i[3] = dk;
            d.i[4] = dr;
            if !mx && crate::gemv_staged_rows(rows) < rows {
                d.j[0] = crate::gemv_row_bucket(rows);
            }
            // The tenth, eleventh and twelfth pointers. `t[8]` holds seven of them; the three
            // E8M0 scale rows go in the three integer slots op 22 leaves empty, as handles.
            if mx {
                d.i[5] = w.qad_s;
                d.i[6] = w.ckvd_s;
                d.i[7] = w.krotd_s;
            }
        });
        (c_fa, c_fa, c_fa)
    } else if let Some(g) = (dr == 0
        && !mx
        && emit_config::active().glm_kda_proj_group
        && !glm_decode_lt_routes(rows, [ql, h])
        && !glm_decode_lt_routes(rows, [dk, h])
        && !glm53_lt_dec_routes(rows, ql, h)
        && !glm53_lt_dec_routes(rows, dk, h)
        && glm_decode_gemm_tile(rows, ql, h, b.n_cu()) == Some(DevOp::GemmSmall)
        && glm_decode_gemm_tile(rows, dk, h, b.n_cu()) == Some(DevOp::GemmSmall))
    .then(|| {
        // PLOW_GLM_KDA_PROJ_GROUP: the NoPE q_a / kv_a pair (both from xn) as one group.
        b.emit_gemm_small_group(
            rows,
            &[(n.qlr, n.xn, w.qad, ql, h), (n.ckvraw, n.xn, w.ckvd, dk, h)],
            &[c_rn1],
        )
    })
    .flatten()
    {
        (g, g, g)
    } else {
        (
            gemv(b, n.qlr, n.xn, w.qad, w.qad_s, ql, h, &[c_rn1]),
            gemv(b, n.ckvraw, n.xn, w.ckvd, w.ckvd_s, dk, h, &[c_rn1]),
            if dr > 0 {
                gemv(b, n.krr, n.xn, w.krotd, w.krotd_s, dr, h, &[c_rn1])
            } else {
                c_rn1
            },
        )
    };
    // PLOW_GLM_DECODE_GEMM_GROUP: on a full-indexer layer the indexer's k and weights projections
    // read `xn` like q_a/kv_a/k_rope, and its q projection reads `qlat` like q_absorb/q_rope. Emit
    // each next to its siblings so the native GEMMs form two adjacent runs. Same instructions and
    // dependencies as `emit_glm_dsa_decode_select`, which then skips them.
    let (idx_hi, idx_di) = (c.index_heads, c.index_dim);
    let idx_group = emit_config::active().glm_decode_gemm_group()
        && c.dsa(ctx)
        && enc != MoeEnc::Mxfp4
        && w.iwk != TENSOR_NONE
        && c.index_kpool <= 1
        && [[idx_hi * idx_di, ql], [idx_di, h], [idx_hi, h]]
            .into_iter()
            .all(|s| glm_decode_lt_routes(rows, s));
    // A dense-exact rung keeps only the k projection, which feeds the indexer key cache.
    let dense_exact = dense_exact_emit();
    let pre_idx_kw = (idx_group && !dense_exact).then(|| {
        [
            ([n.kidx_raw, n.xn, w.iwk], [idx_di, h]),
            ([n.widx, n.xn, w.iwp], [idx_hi, h]),
        ]
        .map(|(ops, shape)| {
            emit_glm_decode_gemm_lt(b, c, enc, rows, ops, shape, &[c_rn1])
                .expect("routed to the native GEMM")
        })
    });
    let pre_idx_k = (idx_group && dense_exact).then(|| {
        emit_glm_decode_gemm_lt(
            b,
            c,
            enc,
            rows,
            [n.kidx_raw, n.xn, w.iwk],
            [idx_di, h],
            &[c_rn1],
        )
        .expect("routed to the native GEMM")
    });
    // 3 q_a_layernorm
    //
    // Q-NORM FOLD (`PLOW_GLM_FUSE_QNORM=1`, opt-in): fusion G's GemvQkv computes this norm
    // into the LDS copy of `x` it already stages, and the packet is not emitted at all.
    //
    // WHY THIS ONE. It is the biggest packet-boundary window left on the decode chain. The
    // census (perf-data/plow-gfx942/glm52-decode-packet-folds.md §1b) traces `GemvQkv-A` end
    // -> `GemvQkv-G` start at **12.2 us** for a **4.6 us** one-workgroup body: a b=1 packet
    // between two ~149-wide GEMVs, so the chain pays a full gate round trip and then runs on
    // one CU while 303 idle. 63.7% of all in-packet CU time in that census is gate-wait, and
    // the serial packet-boundary dead time is 78.2 us of a 355 us layer — removing a BOUNDARY
    // pays more than removing work.
    //
    // THE FAN-OUT LAW (op_gemm.h's `norm == 2` note) IS SATISFIED, and it is the first thing
    // to check: folding a norm into its consumer costs (N-1) extra reductions, which is why
    // the same fold LOST on Gemma (one norm, five consumers). Here `n.qlat` has exactly ONE
    // consumer, the fused G packet — the split (unfused) form has two, which is why `fuse_g`
    // is a precondition and not an optimisation, and the DSA indexer's q projection is a
    // SECOND consumer, which is why an armed DSA gate refuses below. Every workgroup of the
    // one surviving packet recomputes the reduction redundantly (149 of them at
    // PLOW_GLM_GEMV_WG=152), but each does so over a row it has ALREADY staged, off the
    // weight-stream pipe, and none of them is a new chain level.
    //
    // BIT-EXACT BY CONSTRUCTION, the `gemv_norm_lds` argument verbatim: the fold normalizes
    // the staged copy IN PLACE, rounding to bf16 exactly as `d_rmsnorm`'s `fits` path does
    // (same PLOW_THREADS, same per-thread element map, same serial accumulation order, same
    // `block_sum`, same `rsqrtf(ss/feat + eps)`), and the ORDINARY un-normed hot loop then
    // runs over LDS bytes identical to the HBM bytes the deleted packet would have written.
    // It is NOT mode 1: multiplying `x*rms*gamma` inside the k-loop in f32 is a different
    // number from the bf16-rounded value the deleted packet stored.
    let fuse_qnorm = glm_fuse_qnorm(fuse_g, mx, c.dsa(ctx), ql);
    // The q-norm fold's `norm == 2` mechanism normalizes the STAGED x row in place; its M>1
    // behaviour has never been checked. Refuse rather than serve rows 1.. an un-normed q_a.
    assert!(
        !(fuse_qnorm && rows > 1),
        "PLOW_GLM_FUSE_QNORM=1 with a batched decode program (rows={rows}): the fold's \
         per-row staging is unvalidated at M>1. Emit the ladder blob without the fold."
    );
    let c_rnq = if fuse_qnorm {
        c_qad
    } else {
        b.emit(
            DevOp::RmsNorm,
            decode_norm_cus(b.n_cu(), rows),
            &[c_qad],
            |d| {
                d.t[0] = n.qlat;
                d.t[1] = n.qlr;
                d.t[2] = w.gqa;
                d.i[0] = rows;
                d.i[1] = ql;
                if emit_config::active().glm_mla_w8a8 {
                    assert!(
                        ql == 2048 && eps == 1e-5,
                        "GLM Q-A reference norm requires K2048 epsilon1e-5"
                    );
                    d.i[3] = 1;
                }
                d.f[0] = eps;
            },
        )
    };
    // 4/5 absorbed q_nope (Wqa: QL -> NH_l*DK) and q_rope raw down (Wqr: QL -> NH_l*DR). FUSION G
    //   (audit §G): both read n.qlat with K=ql, so fuse into ONE GemvQkv with Nv=0 (q half + k half).
    //   Byte-exact. q_rope then gets a dynamic INTERLEAVED RoPE per head at pos (no norm); HD=64
    //   selects the interleaved template; q is not cached (out_row0/stride 0).
    let fp8_q = emit_config::active()
        .glm_mla_w8a8
        .then(|| emit_glm_mla_query_w8a8(b, &all, n, w, rows, c_rnq, false, false));
    let (c_qa, c_qrr) = if let Some((done, _)) = fp8_q {
        (done, done)
    } else if fuse_g {
        let fg_cus = blocked_gemv_cus(&all, nh_l * dk + nh_l * dr);
        let fg_op = if mx {
            DevOp::GemvQkvMxfp4
        } else {
            DevOp::GemvQkv
        };
        let c_fg = b.emit(fg_op, fg_cus, &[c_rnq], |d| {
            d.t[0] = n.qa;
            d.t[1] = n.qlat;
            d.t[2] = w.wqa; // q_nope   -> Nq=nh_l*dk
            d.t[3] = n.qrr;
            d.t[4] = w.wqr; // q_rope raw-> Nk=nh_l*dr
            d.t[5] = TENSOR_NONE;
            d.t[6] = TENSOR_NONE; // Nv=0 (v branch never taken)
            d.i[0] = rows;
            d.i[1] = nh_l * dk;
            d.i[2] = ql;
            d.i[3] = nh_l * dr;
            d.i[4] = 0;
            if fuse_qnorm {
                // Q-NORM FOLD. `t[1]` carries the RAW q_a projection instead of the normed
                // one — SAME SLOT — and `t[7]` the gamma, which is the ONLY slot this costs:
                // op 22's three streams spend t[0..6] and t[7] has never been used on it
                // (op 108 `GemvQkvg`'s t[7] is `g_out`, a DIFFERENT opcode, and ops 114/115
                // put their scale rows in i5/i6/i7 and leave t[7] alone). The interpreter
                // discriminates on `t[7] != NONE`, which is unambiguous for the same reason
                // it is on op 50: no other feature of op 22 reads that slot.
                //
                // NOT A BITFIELD, and nothing here is: op 51's `i[6]` (low 8 bits = causal
                // KV-split `ns`, bit 8 = W_ofold; the sparse GATHER arm reuses it whole as
                // `cap`, discriminated by t7) is a prefill opcode and never meets this one.
                d.t[1] = n.qlr;
                d.t[7] = w.gqa;
                d.f[0] = eps;
            }
            // The TWO-STREAM form. `i7` must carry the sentinel and not be left 0: 0 is a legal
            // handle, and the arm's absence check is what stops a packet missing a scale row from
            // running a narrower sweep than it names.
            if mx {
                d.i[5] = w.wqa_s;
                d.i[6] = w.wqr_s;
                d.i[7] = TENSOR_NONE_I;
            }
        });
        (c_fg, c_fg)
    } else {
        let qa_dep = gemv(b, n.qa, n.qlat, w.wqa, w.wqa_s, nh_l * dk, ql, &[c_rnq]);
        let qr_dep = if dr > 0 {
            gemv(b, n.qrr, n.qlat, w.wqr, w.wqr_s, nh_l * dr, ql, &[c_rnq])
        } else {
            qa_dep
        };
        (qa_dep, qr_dep)
    };
    let pre_idx = pre_idx_kw
        .map(|[c_k0, c_w]| {
            let c_q0 = if emit_config::active().glm_indexer_wq_w8a8 {
                emit_glm_indexer_wq_w8a8(
                    b,
                    &all,
                    n,
                    w,
                    n.qidx,
                    rows,
                    fp8_q.expect("shared MLA query quantization").1,
                )
            } else {
                emit_glm_decode_gemm_lt(
                    b,
                    c,
                    enc,
                    rows,
                    [n.qidx, n.qlat, w.iwqb],
                    [idx_hi * idx_di, ql],
                    &[c_rnq],
                )
                .expect("routed to the native GEMM")
            };
            [c_q0, c_k0, c_w]
        })
        .or(pre_idx_k.map(|c_k0| [0, c_k0, 0]));
    // The decode ropes take DISJOINT slices of `all` (see `rope_cus`): q needs ceil(nh_l/8)
    // workgroups, the shared-head k rope needs 1, and the two are concurrent siblings.
    let rq = if dr > 0 {
        rope_cus(&all, 0, rows, nh_l)
    } else {
        Vec::new()
    };
    let rk = if dr > 0 {
        rope_cus(&all, rq.len(), rows, 1)
    } else {
        Vec::new()
    };
    // Q-ROPE FOLD (`PLOW_GLM_FUSE_ROPE=1`, opt-in): the flash applies this rope itself, inside
    // the staging that already reads every one of these `nh_l*dr` elements, and the packet is
    // not emitted at all. `rk`'s CU slice is computed from `rq.len()` either way so the k rope
    // and the DSA indexer ropes keep the CU allocation they have today — the fold must not move
    // a packet it does not delete.
    //
    // WHY THE Q ROPE AND NOT THE K ROPE. Measured, not assumed (perf-data/plow-gfx942/
    // glm52-decode-packet-folds.md): on the traced decode step the k rope and the kv_a norm run
    // CONCURRENTLY with the q_a norm and finish ~30 us before the flash gate opens — they are
    // not on the critical path, and folding them would buy nothing while taking on the KV-cache
    // write hazard (the current row must be written for FUTURE steps, and the writer would have
    // to be the one split whose range covers `pos`). The q rope IS on the path: it is a
    // single-workgroup packet sitting between a 149-wide GEMV and the 128-wide flash, so the
    // chain pays a full gate round trip plus a 1-CU body for 512 elements of work.
    let fuse_rope = emit_config::active().glm_fuse_rope;
    let c_qr = if dr == 0 {
        c_qa
    } else if fuse_rope {
        c_qrr
    } else {
        b.emit(DevOp::HeadNormRope, rq.clone(), &[c_qrr], |d| {
            d.t[0] = n.qr;
            d.t[1] = n.qrr;
            d.t[2] = TENSOR_NONE;
            d.t[3] = n.cos;
            d.t[4] = n.sin;
            d.t[5] = n.pos;
            // Row t's angle comes from pos[t] on BOTH arms: at out_stride == 0 the write is the
            // plain row-major ((out_row0 + t)*nhead + hh)*hd, which is exactly the [b][head][dr]
            // layout the flash reads its Q from — q is not cached, so no batch-ring form needed.
            d.i[0] = rows;
            d.i[1] = nh_l;
            d.i[2] = dr;
            d.i[3] = 0;
            d.i[4] = 1;
            d.f[0] = eps;
            d.j[0] = 0;
            d.j[1] = KV_MASK_NONE;
        })
    };
    // 7 kv_a_layernorm -> writes the latent cache (current row = row 0 here; the loader/decode
    //   step rebases the output to the current position, matching the ckv-row write of a decode step).
    //   Reads n.ckvraw from the fused (or split) down-projection above.
    //   Under [`glm_fp8_kv`] the fp8 spelling reuses HeadNormRopeFp8 with no trig tables (the K3
    //   form): same RMSNorm, then quantize the row and record its scale in one pass. The loader's
    //   kv_row_writer scan patches its i[3]; the bf16 RmsNorm writer's row is i[2].
    let fp8kv = glm_fp8_kv();
    assert!(
        !(fp8kv && dbatch > 1 && !c.dsa(ctx)),
        "batched GLM FP8 KV requires the qualified sparse AMD decode path"
    );
    // PLOW_GLM_DECODE_GLUE_CUS: the fp8 writer is one WAVE per row (`d_headnorm_rope_fp8`
    // strides `w` by `nblk*PLOW_WAVES`), so at rows > 8 one workgroup serialises rows; size it
    // like the k-rope beside it. Bit-identical: only the row->wave partition moves.
    let kvw_cus = if emit_config::active().glm_decode_glue_cus {
        rope_cus(&all, 0, rows, 1)
    } else {
        one.clone()
    };
    let dcp = n.dcp.enabled();
    assert!(!dcp || fp8kv, "PLOW_DCP requires PLOW_GLM_FP8_KV");
    let c_rnkv = if fp8kv {
        b.emit(DevOp::HeadNormRopeFp8, kvw_cus, &[c_ckvd], |d| {
            d.t[0] = n.ckv[slot];
            d.t[1] = n.ckvraw;
            d.t[2] = w.gkva;
            d.t[5] = n.pos;
            d.t[6] = n.kv_scale[slot];
            d.i[0] = rows;
            d.i[1] = 1;
            d.i[2] = dk;
            d.i[3] = 0; // row, patched per step
            d.i[4] = 0; // apply RMSNorm before quantizing
            d.f[0] = eps;
            if rows > 1 || dbatch > 1 {
                d.i[6] = rows;
                d.j[0] = ctx;
            }
            d.j[1] = KV_MASK_NONE;
            if dcp {
                // Staged at row t (`act.*`, so the host's kvrow patching skips it); the
                // owner-only write below places it.
                d.t[0] = n.dcp_ckv_st;
                d.t[6] = n.dcp_scale_st;
                d.i[6] = 0;
                d.j[0] = 0;
            }
        })
    } else if rows > 1 || dbatch > 1 {
        // BATCHED latent writer. The single-row form is a plain RmsNorm whose write row is a
        // host-patched immediate (`i[2]`) — no per-row form exists on that op, and `patch_kvrow`
        // deliberately does not run at ENGINE batch > 1. That skip is keyed on the BLOB batch,
        // not the rung: on a laddered blob even the rows==1 rung must take this form, or every
        // rung-1 step writes its KV into ring row 0 (measured: needle@3000 answers '741' — the
        // model retrieves from prefill rows and loses every decode-written one). This is the
        // same kernel family as the k-rope below: HeadNormRope at HD=dk, ONE head, gamma armed
        // (RMSNorm over the head), trig tables ABSENT (rope skipped), and the batch-major ring
        // write `((t*nhead + hh)*out_stride + pos[t]) * hd` selected by `i[6] != 0 && j[0] != 0`.
        b.emit(
            DevOp::HeadNormRope,
            rope_cus(&all, rq.len() + rk.len(), rows, 1),
            &[c_ckvd],
            |d| {
                d.t[0] = n.ckv[slot];
                d.t[1] = n.ckvraw;
                d.t[2] = w.gkva;
                d.t[3] = TENSOR_NONE;
                d.t[4] = TENSOR_NONE;
                d.t[5] = n.pos;
                d.i[0] = rows;
                d.i[1] = 1;
                d.i[2] = dk;
                d.i[3] = 0;
                // i[4] is SKIP_NORM on this op (interleave is selected by HD, not a field).
                // The rope packets pass 1 because they must NOT norm; this writer exists to
                // apply kv_a_layernorm, so it passes 0 — the one-field difference that, wrong,
                // caches an unnormalized latent and turns every batched row to garbage.
                d.i[4] = 0;
                d.i[6] = rows; // n_batch_kv: row t writes slot t's ring at pos[t]
                d.f[0] = eps;
                d.j[0] = ctx; // out_stride = the per-slot ring length
                d.j[1] = KV_MASK_NONE;
            },
        )
    } else {
        b.emit(DevOp::RmsNorm, one.clone(), &[c_ckvd], |d| {
            d.t[0] = n.ckv[slot];
            d.t[1] = n.ckvraw;
            d.t[2] = w.gkva;
            d.i[0] = 1;
            d.i[1] = dk;
            d.f[0] = eps;
        })
    };
    // 8 k_rope dynamic INTERLEAVED RoPE (shared 1-head) on n.krr from the fused (or split) down-proj,
    //   writing the rope cache at row=out_row0 (i[3]; the decode step patches it to the current pos).
    //   At rows > 1 the write switches to the batch-major ring form (i[6]/j[0]), same as the latent
    //   writer above — row t's angle AND write row both come from pos[t].
    let c_krd = if dr == 0 {
        c_rnkv
    } else {
        b.emit(DevOp::HeadNormRope, rk.clone(), &[c_krr], |d| {
            d.t[0] = n.krot[slot];
            d.t[1] = n.krr;
            d.t[2] = TENSOR_NONE;
            d.t[3] = n.cos;
            d.t[4] = n.sin;
            d.t[5] = n.pos;
            d.i[0] = rows;
            d.i[1] = 1;
            d.i[2] = dr;
            d.i[3] = 0;
            d.i[4] = 1;
            if rows > 1 || dbatch > 1 {
                d.i[6] = rows;
                d.j[0] = ctx;
            } else {
                d.j[0] = 0;
            }
            d.f[0] = eps;
            d.j[1] = KV_MASK_NONE;
            if dcp {
                // Rope angle stays on the global pos[t]; the write lands at staging row t.
                d.t[0] = n.dcp_krot_st;
                d.i[6] = 0;
                d.j[0] = 0;
            }
        })
    };
    let (c_rnkv, c_krd) = if dcp {
        let c_sc = emit_glm_dcp_scatter(b, n, slot, rows, true, &[c_rnkv, c_krd]);
        (c_sc, c_sc)
    } else {
        (c_rnkv, c_krd)
    };
    // --- DSA lightning indexer (G2/G5): ctx>2048 => project q_idx/k_idx/w, score, top-k select ->
    //     idx table, then FLASH_GATHER over the top_k selected latent rows. ctx<=2048 => dense flash
    //     (top-k is a no-op). See `emit_glm_dsa_decode_select`.
    let dsa = c.dsa(ctx);
    let full = dsa && w.iwk != TENSOR_NONE; // 'full' indexer layer (weights bound only there)
    let itk = c.index_topk.min(ctx);
    let sparse = dsa && !dense_exact;
    if emit_config::active().glm_mla_bf16_ps && (rows <= 32 || rows == 64) {
        assert!(!dcp && !fuse_rope && ctx <= 131072 && (sparse || ctx <= 2048)
            && (!sparse || glm_dsa_select_width(c, ctx) == 2048),
            "PLOW_GLM_MLA_BF16_PS requires separate BF16 Q/KV and top2048 (or short dense) attention");
        b.set_decode_mla_bf16_segments();
    }
    let c_sel = emit_glm_dsa_decode_select(
        b,
        c,
        n,
        w,
        slot,
        ctx,
        rows,
        dbatch,
        enc,
        &all,
        eps,
        ql,
        h,
        c_rnq,
        c_rn1,
        &rq,
        &rk,
        pre_idx,
        fp8_q.map(|(_, quant)| quant),
    );
    let c_sel = if dcp && full {
        assert!(
            itk <= 2048,
            "DCP canonical selection supports at most 2048 keys"
        );
        b.emit(DevOp::IndexSelect, (0..rows).collect(), &[c_sel], |d| {
            d.t[0] = n.iidx;
            d.t[4] = n.kvlen;
            d.i[1] = itk;
            d.i[4] = 3;
        })
    } else {
        c_sel
    };
    // 9 FLASH (MLA) DECODE — dense (ctx<=2048) or GATHER over the top_k selected latent rows (ctx>2048).
    //   Runs this rank's nh_l head-shard; the latent ckv/krot caches are REPLICATED (all heads read
    //   the same shared latent), so the cache stays full-width on every rank. Under DSA the flash reads
    //   ONLY the top_k rows via n.iidx (constant work ~ top_k regardless of ctx).
    // PLOW_GLM53_MLA_HPACK_ROWS: GF = nh_l (8), one work item per (row, split), run by the
    // decode-MLA segment object's head-packed MFMA arm.
    // PLOW_GLM53_MLA_HPACK_GATHER: the same head-packed kernel walks the DSA index table.
    let hpack = dr == 0
        && nh_l == 8
        && !fp8kv
        && !fuse_rope
        && !dcp
        && !emit_config::active().glm_mla_w8a8
        && if sparse {
            emit_config::active()
                .glm53_mla_hpack_gather
                .or(emit_config::active().glm53_mla_hpack_rows)
                .is_some_and(|min| rows >= min.max(2))
        } else {
            emit_config::active()
                .glm53_mla_hpack_rows
                .is_some_and(|min| rows >= min.max(2))
        };
    let gf = if hpack { nh_l } else { glm_gf(ctx, nh_l) };
    let ns_attn = if hpack {
        let walk = if sparse {
            glm_dsa_select_width(c, ctx)
        } else {
            ctx
        };
        (1u32 << (b.n_cu() / rows).max(1).ilog2())
            .min(glm_nsplit(walk, nh_l))
            .max(1)
    } else if sparse {
        glm_dsa_decode_nsplit(rows, nh_l, glm_gf(ctx, nh_l), b.n_cu())
    } else if rows > 1
        && emit_config::active().glm_mla_ns_rows
        && crate::emit_is_amd()
        && crate::amd_target::active().1 == hwspec::IsaLevel::Gfx950
    {
        glm_rows_nsplit(ctx, rows, nh_l, b.n_cu())
    } else {
        glm_nsplit(ctx, nh_l)
    };
    // Under the q-rope fold `c_qr` IS `c_qrr` (= the fused q GEMV, which is also `c_qa`), so the
    // list would name one producer twice. Dedup: a repeated dep is not wrong, but it inflates the
    // packet's wait set and the counter analysis reads it as a wider gate than it is.
    let mut fl_deps = vec![c_qa, c_qr, c_rnkv, c_krd];
    fl_deps.dedup();
    if full {
        fl_deps.push(c_sel);
    }
    //   Sized to `n_batch*n_tok*(nh_l/GF)*nsplit` (`flash_mla_cus`), which is exactly `n_cu` at
    //   GF=4 and half of it at GF=2 — see the helper for why the two do not cancel.
    // The q-rope fold spends `t[7]` (cos) and `i[6]` (sin, as a demoted handle — the
    // `DevOp::GemvQkvg` rule). BOTH other features on this packet already own those two slots:
    // GATHER puts its idx table in t7 and its top_k in i6, fp8-KV puts its per-row scale strip
    // in t7. The three are therefore SLOT-EXCLUSIVE, exactly as op 51's i[6] bitfield makes
    // ofold and the causal KV-split exclusive. Refuse at emit rather than emit a packet whose
    // reading depends on which arm the object happens to take.
    assert!(
        !(fuse_rope && (dsa || fp8kv)),
        "PLOW_GLM_FUSE_ROPE=1 with {} (ctx={ctx}): the q-rope fold needs t[7] for the cos table \
         and i[6] for the sin handle, which that arm already spends (GATHER: idx/top_k, fp8-KV: \
         kv_scale). Pick one.",
        if dsa {
            "an armed DSA gate"
        } else {
            "PLOW_GLM_FP8_KV=1"
        }
    );
    if sparse && fp8kv {
        assert!(
            nh_l == 8
                && dk == 512
                && dr == 64
                && matches!(rows, 1 | 2 | 4 | 8 | 16 | 32 | 64)
                && glm_gf(ctx, nh_l) == 4
                && glm_dsa_select_width(c, ctx) == 2048,
            "sparse FP8 decode requires supported QH8 latent512/rope64 GF4 geometry"
        );
    }
    assert!(
        !dcp || (sparse && !emit_config::active().glm_mla_dec_aiter),
        "PLOW_DCP decode requires the interpreter sparse DSA flash (ctx > the DSA gate, no \
         PLOW_GLM_DECODE_DENSE_EXACT, no PLOW_GLM_MLA_DEC_AITER)"
    );
    if dcp {
        fl_deps.push(emit_glm_dcp_gather(
            b,
            xgate,
            n,
            slot,
            true,
            rows,
            glm_dsa_select_width(c, ctx),
            &fl_deps.clone(),
        ));
    }
    let c_fl = b.emit(
        match (sparse, fp8kv) {
            (_, true) => DevOp::FlashMlaDecodeFp8,
            (true, false) => DevOp::FlashGatherDecode,
            (false, false) => DevOp::FlashMlaDecode,
        },
        flash_mla_cus(&all, rows, 1, nh_l, gf, ns_attn),
        &fl_deps,
        |d| {
            d.t[0] = n.opart;
            d.t[1] = n.mlpart;
            d.t[2] = n.qa;
            d.t[3] = if dr > 0 { n.qr } else { n.qa };
            d.t[4] = n.ckv[slot];
            d.t[5] = if dr > 0 { n.krot[slot] } else { n.ckv[slot] };
            d.t[6] = n.kvlen;
            d.i[0] = rows;
            d.i[1] = nh_l;
            d.i[2] = ctx;
            d.i[3] = if dr == 0 { 1u32 << 31 } else { 0 };
            d.i[4] = ns_attn;
            d.i[5] = KV_MASK_NONE;
            d.i[7] = gf; // per-pkt head-fusion factor (interp dispatches 2/4/8 on this)
            d.f[0] = c.attn_scale;
            if fuse_rope {
                // Q-ROPE FOLD. `t[3]` carries the RAW q_rope projection instead of the roped
                // one — SAME SLOT, so the fold costs one t and one i, not three: the position
                // needs no operand (`qpos = kv_len[b] - 1`, and every decode entry in plowrt
                // calls with `kvlen == pos + 1`, so that is bit-exactly the `pos[0]` the rope
                // packet read), and `kv_len` is already t[6].
                //
                // `i[6]` AS A TENSOR HANDLE is the demotion `DevOp::GemvQkvg` established and
                // `GemvQkvMxfp4` reuses for its three E8M0 scale rows: legal for a read-only
                // generated table, which both trig tables are. It is NOT a bitfield here and
                // must not be confused with op 51's `i[6]` (low 8 = causal KV-split ns, bit 8 =
                // W_ofold) — different opcode, different meaning, and the two never meet
                // because op 50 is decode and op 51 is prefill.
                //
                // The interpreter discriminates on `t[7] != NONE`, which is unambiguous on op
                // 50: the GATHER and fp8 twins are separate opcodes, and dense op 50 has never
                // carried a t[7]. `i[6]` cannot be the discriminator — 0 is a legal handle.
                d.t[3] = n.qrr;
                d.t[7] = n.cos;
                d.i[6] = n.sin;
            }
            if fp8kv {
                d.t[7] = n.kv_scale[slot]; // per-row dequant scales; the kernel traps on NULL
                d.i[6] = 0; // krot stays bf16 (the shipped K3 form)
            }
            if sparse {
                if fp8kv {
                    d.j[0] = n.iidx + 1;
                } else {
                    d.t[7] = n.iidx;
                }
                d.i[6] = glm_dsa_select_width(c, ctx); // fixed selection-row width
            }
            if dcp {
                // DENSE fp8 flash over the owner gather: `kv_len = glen = min(itk, len)` walks
                // exactly the selected rows, in selection order, every row kept — the rows and
                // accumulation order of the GATHER arm above, so bit-identical to it.
                d.t[4] = n.dcp_gckv;
                d.t[5] = n.dcp_gkrot;
                d.t[6] = n.dcp_glen;
                d.t[7] = n.dcp_gscale;
                d.i[2] = glm_dsa_select_width(c, ctx);
                d.i[6] = 0;
                d.j[0] = 0;
            }
        },
    );
    // Native sparse decode boundary (PLOW_GLM_MLA_DEC_AITER): the runtime routes the isolated
    // segment through the pinned AITER QH8 object and runs this arm on steps where any row
    // holds fewer than 2048 keys.
    if sparse && fp8kv && emit_config::active().glm_mla_dec_aiter {
        b.isolate(c_fl);
    }
    // 10 FUSED MLA MERGE+FOLD: online-softmax-merge the ns_attn latent partials (Opart/mlpart) in
    //    LDS, then fold olat @ W_uv straight to v_head_dim — replaces FLASH_MERGE<512> + O_UV_FOLD,
    //    killing the Olat[nh_l*DK] HBM round-trip and one dependency gate (validated rms ~0.004;
    //    ~1.1-1.24x on the MLA chain, composing with the ctx-scaled nsplit to 1.59x at 32k).
    //    Sized to its own work items (`mla_fold_cus`): the fold grid-strides
    //    `n_batch * nh_l * ceil(vd/VT)` times, which is 128 at GLM TP4 — half the machine used to
    //    sit in this packet's gate doing nothing. n_batch is 1 for every decode packet here.
    let c_uv = if emit_config::active().glm_mla_w8a8 {
        emit_glm_mla_value_w8a8(b, &all, n, w, rows, ns_attn, c_fl, false)
    } else {
        b.emit(
            DevOp::MlaMergeFold,
            mla_fold_cus(&all, rows * nh_l, vd),
            &[c_fl],
            |d| {
                d.t[0] = n.oat;
                d.t[1] = n.opart;
                d.t[2] = n.mlpart;
                d.t[3] = w.wuv;
                d.i[0] = rows;
                d.i[1] = nh_l;
                d.i[2] = vd;
                d.i[4] = ns_attn;
            },
        )
    };
    // 12 o_proj (NH_l*VD -> H)  [row-parallel]: each rank sums its head-shard into a PARTIAL H-vector.
    //   Under TP the partial goes to the peer-mapped og_tp slot and an XReduce all-reduces the N
    //   partials into n.attn; at tp==1 o_proj writes n.attn directly (byte-identical).
    // GLM_LINEAR_FP8: `o_proj` is a whole block-fp8 checkpoint tensor the prep dequantises. On the
    // fp8 arm it goes through GEMV_FP8_BLK (44) reading the checkpoint's own [128,128] grid from
    // t5 — the same opcode/slot the dense-FFN down projection already uses (`dense_down_op`).
    let o_gemv = |b: &mut Builder, out: u32, deps: &[u32]| -> u32 {
        if emit_config::active().glm_oproj_w8a8 {
            emit_glm_oproj_w8a8(b, &all, n, out, w.wo, w.wo_s, rows, h, nh_l * vd, deps)
        } else if lin_fp8 {
            b.emit(DevOp::GemvFp8Blk, all.clone(), deps, |d| {
                d.t[0] = out;
                d.t[1] = n.oat;
                d.t[2] = w.wo;
                d.t[5] = w.wo_s;
                d.i[0] = rows;
                d.i[1] = h;
                d.i[2] = nh_l * vd;
                d.i[4] = 0;
            })
        } else {
            gemv(b, out, n.oat, w.wo, w.wo_s, h, nh_l * vd, deps)
        }
    };
    // FUSION XRN (GLM_FUSE_XRN=1, needs B1 + TP): the all-reduce AND the AddNorm as ONE
    // single-workgroup packet (DevOp::XReduceAddNorm, op 116) — the kernel rounds the peer
    // reduction to bf16 before the residual add, so this is BIT-IDENTICAL to the
    // [XReduce -> AddNorm] pair below and deletes one packet + one gate per layer. n.attn is
    // never materialised on this arm (its only consumer was the seam itself).
    // XReduceAddNorm is a one-row kernel (feat in i[0]); at rows > 1 fall back to the unfused
    // pair, which it is bit-identical to by construction — no numerics change, one packet more.
    let fuse_xrn = fuse_b1 && tp > 1 && rows == 1 && emit_config::active().glm_fuse_xrn;
    if fuse_xrn {
        assert!(
            h <= 2 * 8 * 512 && h % 8 == 0,
            "XReduceAddNorm mirrors d_add_norm's fits path at XRN_VEC=2: feat <= 8192 and \
             8-aligned; h={h}"
        );
        let c_p = o_gemv(b, n.og_tp, &[c_uv]);
        let gate = *xgate;
        *xgate += 1;
        return b.emit(DevOp::XReduceAddNorm, one.clone(), &[c_p], |d| {
            d.t[0] = n.xn2;
            d.t[1] = n.xmid;
            d.t[2] = x_in;
            d.t[3] = w.gpost;
            d.i[0] = h;
            d.i[1] = tp;
            d.i[2] = 0; // attn-seam partial slot (same as the unfused emit_xreduce call)
            d.i[3] = gate;
            d.f[0] = eps;
        });
    }
    let c_op = if tp > 1 {
        let c_p = o_gemv(b, n.og_tp, &[c_uv]);
        emit_xreduce(b, xgate, true, xr_cus, c_p, n.attn, rows * h, tp, 0)
    } else {
        o_gemv(b, n.attn, &[c_uv])
    };
    if raw_output {
        return c_op;
    }
    // 13/14 post-attn residual + post_attention_layernorm. FUSION B1 (audit §B1): the plain add
    //   (xmid = x_in + attn) and the RmsNorm that re-reads it are the Qwen/Llama AddNorm pair — ONE
    //   packet writes BOTH the residual stream (xmid, consumed by the FFN combine) and its norm (xn2,
    //   the FFN input), deleting a gate/layer. NOTE: d_add_norm reduces over the UN-rounded a+b sum
    //   whereas the split path norms the bf16-rounded xmid, so this is algebraically exact but NOT
    //   guaranteed byte-identical to the split — the decode stream is verified before it is kept.
    if fuse_b1 {
        b.emit(
            DevOp::AddNorm,
            decode_norm_cus(b.n_cu(), rows),
            &[c_op],
            |d| {
                d.t[0] = n.xn2;
                d.t[1] = n.xmid;
                d.t[2] = x_in;
                d.t[3] = n.attn;
                d.t[4] = w.gpost;
                d.i[0] = rows;
                d.i[1] = h;
                d.f[0] = eps;
            },
        )
    } else {
        let c_rs = b.emit(DevOp::Residual, spine_cus(b.n_cu()), &[c_op], |d| {
            d.t[0] = n.xmid;
            d.t[1] = x_in;
            d.t[2] = n.attn;
            d.i[0] = rows * h;
            d.f[0] = 1.0;
        });
        b.emit(DevOp::RmsNorm, one.clone(), &[c_rs], |d| {
            d.t[0] = n.xn2;
            d.t[1] = n.xmid;
            d.t[2] = w.gpost;
            d.i[0] = rows;
            d.i[1] = h;
            d.f[0] = eps;
        })
    }
}

thread_local! {
    static DENSE_EXACT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// PLOW_GLM53_PF_HC_AITER: the next `emit_glm_mla_prefill` input is already normed and
    /// gathered into `n.xn` by this counter.
    pub(super) static MLA_PF_PRENORMED: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Marks the decode program being emitted as a dense-exact rung (`PLOW_GLM_DECODE_DENSE_EXACT`).
pub(super) struct DenseExactEmit;

impl DenseExactEmit {
    pub(super) fn set() -> Self {
        DENSE_EXACT.with(|f| f.set(true));
        DenseExactEmit
    }
}

impl Drop for DenseExactEmit {
    fn drop(&mut self) {
        DENSE_EXACT.with(|f| f.set(false));
    }
}

/// Narrowest decode rung that gets a dense-exact twin: production TP never dispatches below rung 8, and
/// rung 1 stalled on a shared-expert GEMV at full depth.
pub(crate) const GLM_DENSE_EXACT_MIN_RUNG: u32 = 8;

pub(super) fn dense_exact_emit() -> bool {
    DENSE_EXACT.with(|f| f.get())
}

/// Emit the DSA lightning indexer's DECODE-path selection chain for one layer (G2/G5):
/// ctx>2048 => project q_idx/k_idx/w, score, top-k select -> idx table, consumed by
/// `FlashGatherDecode` back in `emit_glm_mla`. ctx<=2048 => dense flash (this returns 0, a
/// no-op). 'full' layers own the indexer; 'shared' layers reuse the last full layer's idx
/// (sequential layer chain => n.iidx already holds it). q_idx/k_idx use a HD=DI GPT-J
/// interleaved RoPE with the identity-tail table (rope the first qk_rope=DR dims, pass the
/// rest). Mirrors the prefill twin, [`emit_glm_dsa_prefill_select`].
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm_dsa_decode_select(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    w: &GlmLW,
    slot: usize,
    ctx: u32,
    rows: u32,
    dbatch: u32,
    enc: MoeEnc,
    all: &[u32],
    eps: f32,
    ql: u32,
    h: u32,
    c_rnq: u32,
    c_rn1: u32,
    rq: &[u32],
    rk: &[u32],
    pre: Option<[u32; 3]>,
    query_quant: Option<u32>,
) -> u32 {
    let native_fp8 = emit_config::active().glm_indexer_fp8;
    assert!(
        !native_fp8 || matches!(rows, 1 | 8 | 16 | 32 | 64),
        "native FP8 indexer decode rung"
    );
    let one = vec![0u32];
    let dsa = c.dsa(ctx);
    let dense_exact = dense_exact_emit();
    // Batched DSA decode hands `IndexSelect` a per-row offset in `i[3]`. Both objects honour
    // it behind `PLOW_DSA_DECODE_BATCH` (`d_index_select_sm120` takes `batch_row`/`kv_len`;
    // the gfx942 arm likewise), and the manifest requires that arm on BOTH backends
    // (`manifest.rs` `backend_amd`/`backend_nvcc`), so an object without it is refused at load
    // rather than reading row 0's scores for every row.
    // Quark's mixed checkpoint keeps weights_proj BF16 and upcasts FP8 wq_b/wk at bind. Its
    // indexer must use BF16 projections even though its experts are MXFP4. Other MXFP4 layouts
    // have no such checkpoint contract and still refuse DSA.
    assert!(
        !(dsa && enc == MoeEnc::Mxfp4 && !c.quark_mixed),
        "MXFP4 with the DSA indexer armed (ctx={ctx}) would leave the indexer's bf16 wq_b/wk/ \
         weights_proj inside an otherwise all-MXFP4 packet. Missing capability: \
         `dsa_indexer_mxfp4` (an encoding parameter on INDEX_SCORE's producers). Use \
         PLOW_GLM_DSA=0 to hold the gate off, or emit block-fp8."
    );
    let full = dsa && w.iwk != TENSOR_NONE; // 'full' indexer layer (weights bound only there)
    let itk = c.index_topk.min(ctx);
    let (hi, di) = (c.index_heads, c.index_dim);
    // WK and the legacy WQ route use BF16 weights, dequantized at bind when needed.
    let gemv_blk =
        |b: &mut Builder, out: u32, x: u32, wt: u32, nn: u32, k: u32, deps: &[u32]| -> u32 {
            if enc != MoeEnc::Mxfp4 {
                if let Some(counter) =
                    emit_glm_decode_gemm_lt(b, c, enc, rows, [out, x, wt], [nn, k], deps)
                {
                    return counter;
                }
            }
            b.emit(DevOp::Gemv, all.to_vec(), deps, |d| {
                d.t[0] = out;
                d.t[1] = x;
                d.t[2] = wt;
                d.i[0] = rows;
                d.i[1] = nn;
                d.i[2] = k;
            })
        };
    if full {
        // q_idx = interleaved_rope(reshape_HIxDI(wq_b @ q_lat)); rope in-place (reads staged first).
        // `pre`: the q/k/weights projections were emitted beside their siblings.
        let c_q0 = match pre {
            Some([c_q0, _, _]) => c_q0,
            None if dense_exact => 0,
            None if emit_config::active().glm_indexer_wq_w8a8 => emit_glm_indexer_wq_w8a8(
                b,
                all,
                n,
                w,
                n.qidx,
                rows,
                query_quant.expect("shared MLA query quantization"),
            ),
            None => gemv_blk(b, n.qidx, n.qlat, w.iwqb, hi * di, ql, &[c_rnq]),
        };
        // The indexer ropes are concurrent with each other AND with the q/k pair above (all four
        // hang off the input norm), so they continue the same disjoint allocation.
        let riq = rope_cus(all, rq.len() + rk.len(), rows, hi);
        let rik = rope_cus(all, rq.len() + rk.len() + riq.len(), rows, 1);
        let c_qi = if dense_exact {
            0
        } else {
            b.emit(DevOp::HeadNormRope, riq.clone(), &[c_q0], |d| {
                d.t[0] = n.qidx;
                d.t[1] = n.qidx;
                d.t[2] = TENSOR_NONE;
                d.t[3] = n.icos;
                d.t[4] = n.isin;
                d.t[5] = n.pos;
                d.i[0] = rows;
                d.i[1] = hi;
                d.i[2] = di;
                d.i[3] = 0;
                d.i[4] = 1;
                d.i[5] = 1;
                d.f[0] = eps;
                d.j[0] = 0;
                d.j[1] = KV_MASK_NONE;
            })
        };
        // k_idx pre-rope: wk @ xn, k_norm. Shared by both the dense (GLM-5.2) and pooled
        // (GLM-5.3-Flash) paths below — only what the rope writes INTO differs.
        let c_k0 = match pre {
            Some([_, c_k0, _]) => c_k0,
            None => gemv_blk(b, n.kidx_raw, n.xn, w.iwk, di, h, &[c_rn1]),
        };
        // PLOW_GLM_DECODE_GLUE_CUS: `d_layernorm_bias` is one workgroup per row striding by
        // `nblk`, so give it `rows` workgroups on a slice past the ropes beside it. Bit-identical:
        // each row is still reduced by one workgroup.
        let kn_cus = if emit_config::active().glm_decode_glue_cus {
            let start =
                (rq.len() + rk.len() + riq.len() + rik.len()).min(all.len() - rows as usize);
            all[start..start + rows as usize].to_vec()
        } else {
            one.clone()
        };
        let c_kn = b.emit(DevOp::LayerNorm, kn_cus, &[c_k0], |d| {
            d.t[0] = n.kidx_normed;
            d.t[1] = n.kidx_raw;
            d.t[2] = w.iknw;
            d.t[3] = w.iknb;
            d.i[0] = rows;
            d.i[1] = di;
            d.i[3] = 0;
            d.f[0] = 1e-6; // k_norm eps
        });
        if c.index_kpool > 1 {
            // --- POOLED indexer (GLM-5.3-Flash, index_kpool>1): decode-time. k_idx ropes
            // IN PLACE into `kidx_normed` (the same per-step scratch the pre-rope norm just
            // wrote — no dense `n.kidx[slot]` cache in this path, only the pool cache below),
            // becoming DsaPoolStash's `cur_k`. `gate_score` is a plain bf16 Gemv from `xn`
            // (feeds DsaPoolCompress's softmax, NOT the fp32-precision weight — see
            // `GlmLW::iwp_f32`'s doc comment for why those two are easy to confuse and must
            // not be). Both are independent of the q-side chain above, so they run detached
            // off `c_rn1` and only join at the stash.
            let c_ki = b.emit(DevOp::HeadNormRope, rik.clone(), &[c_kn], |d| {
                d.t[0] = n.kidx_normed;
                d.t[1] = n.kidx_normed;
                d.t[2] = TENSOR_NONE;
                d.t[3] = n.icos;
                d.t[4] = n.isin;
                d.t[5] = n.pos;
                d.i[0] = rows;
                d.i[1] = 1;
                d.i[2] = di;
                d.i[3] = 0;
                d.i[4] = 1;
                d.i[5] = 1;
                d.f[0] = eps;
                d.j[0] = 0;
                d.j[1] = KV_MASK_NONE;
            });
            let c_gs = b.emit(DevOp::Gemv, all.to_vec(), &[c_rn1], |d| {
                d.t[0] = n.gate_score;
                d.t[1] = n.xn;
                d.t[2] = w.ikpg;
                d.i[0] = rows;
                d.i[1] = di;
                d.i[2] = h;
                d.f[0] = 1.0;
            });
            let fuse = emit_config::active().glm_dsa_fuse;
            let n_pools = ctx.div_ceil(c.index_kpool.max(1));
            let c_stash = if fuse {
                None
            } else {
                Some(
                    b.emit(DevOp::DsaPoolStash, all.to_vec(), &[c_ki, c_gs], |d| {
                        d.t[0] = n.kidx_ring[slot];
                        d.t[1] = n.kidx_ring_score[slot];
                        d.t[2] = n.kidx_normed;
                        d.t[3] = n.gate_score;
                        d.t[4] = n.pos;
                        d.i[0] = c.index_kpool;
                        d.i[1] = di;
                        if rows > 1 {
                            d.i[3] = rows;
                        }
                    }),
                )
            };
            let stash_deps = match c_stash {
                Some(c_stash) => vec![c_stash],
                None => vec![c_ki, c_gs],
            };
            // Decode-mode DsaPoolCompress: n_pools=1 (per its own contract), gated on
            // `pos` — a no-op except at a pool boundary. Reads the ring the stash above
            // just wrote (dep), writes into this layer's GROWING pool cache at `pos`'s
            // pool slot (internal `pool_idx = pos/pool_size` addressing — see the kernel's
            // own doc comment for the historical bug this fixed).
            let c_compress = b.emit(DevOp::DsaPoolCompress, all.to_vec(), &stash_deps, |d| {
                d.t[0] = n.kidx_pool[slot];
                d.t[1] = n.kidx_pool_scale[slot];
                d.t[2] = n.kidx_ring[slot];
                d.t[3] = n.kidx_ring_score[slot];
                d.t[4] = w.ikpa;
                d.t[5] = n.pos;
                d.i[0] = 1;
                d.i[1] = c.index_kpool;
                d.i[2] = di;
                if rows > 1 {
                    d.i[4] = rows;
                    d.i[5] = n_pools;
                }
                if fuse {
                    d.t[6] = n.kidx_normed;
                    d.t[7] = n.gate_score;
                    d.i[4] = rows;
                    d.i[5] = n_pools;
                    d.i[7] = 1;
                }
            });
            // A dense-exact twin only keeps the pool cache current for later sparse steps.
            if dense_exact {
                return c_compress;
            }
            // weights_proj @ xn, fp32 (IndexScoreKpool's W — see GemvF32's doc comment for
            // why this must NOT be the bf16 `iwp`/`c_w` GEMV plain IndexScore uses: the
            // reference computes this exact weight in fp32 throughout, a documented
            // accuracy requirement, not an optimization to skip).
            let c_wf32 = b.emit(DevOp::GemvF32, all.to_vec(), &[c_rn1], |d| {
                d.t[0] = n.widx_f32;
                d.t[1] = n.xn;
                d.t[2] = w.iwp_f32;
                d.i[0] = rows;
                d.i[1] = hi;
                d.i[2] = h;
            });
            let c_qquant = b.emit(DevOp::DsaQQuant, all.to_vec(), &[c_qi], |d| {
                d.t[0] = n.q_fp8;
                d.t[1] = n.q_scale;
                d.t[2] = n.qidx;
                d.i[0] = rows * hi;
                d.i[1] = di;
            });
            // The cache's ALLOCATED pool width (`kidx_pool`'s own sizing, `declare_glm`) —
            // IndexScoreKpool/IndexSelect's `pool_stride`/`len_max` walk THIS, not the live
            // count; `kv_len`/`pool_size` are what narrow it to the live occupancy internally.
            let c_sc = b.emit(
                DevOp::IndexScoreKpool,
                all.to_vec(),
                &[c_qquant, c_compress, c_wf32],
                |d| {
                    d.t[0] = n.iscore;
                    d.t[1] = n.q_fp8;
                    d.t[2] = n.q_scale;
                    d.t[3] = n.kidx_pool[slot];
                    d.t[4] = n.kidx_pool_scale[slot];
                    d.t[5] = n.widx_f32;
                    d.t[6] = n.kvlen;
                    d.i[0] = rows;
                    d.i[1] = hi;
                    d.i[2] = n_pools;
                    d.i[3] = di;
                    d.i[4] = c.index_kpool;
                    d.f[0] = (di as f32).powf(-0.5) * (hi as f32).powf(-0.5);
                },
            );
            // top_k in POOLS, floor-divided — matches the reference's own
            // `select_k = topk_tokens // index_kpool` (sparse_attn_indexer_kpool.py).
            let itk_pool = itk / c.index_kpool;
            // Batched: one workgroup per row (op 59 `i[4] = 4`, the per-row exact radix).
            // Every decode rung: the coop radix leaves slots past a short row's pool count stale.
            let sel_wgs: Vec<u32> = (0..rows.min(b.n_cu())).collect();
            let c_sel = b.emit(DevOp::IndexSelect, sel_wgs, &[c_sc], |d| {
                d.t[0] = n.iidx_pool;
                d.t[1] = n.iscore;
                d.t[2] = n.ighist;
                d.t[3] = n.igctl;
                d.t[4] = n.kvlen;
                d.i[0] = n_pools;
                d.i[1] = itk_pool;
                d.i[2] = c.index_kpool;
                d.i[4] = 4;
                d.i[5] = rows;
                if fuse {
                    d.t[5] = n.iidx;
                    d.i[6] = 1;
                }
            });
            if fuse {
                return c_sel;
            }
            // INDEX TABLE (decode): `n.iidx` i32 [rows][2051], COMPACT per row: the selected
            // pools' tokens first (slot g*4+o = pool*4+o, pools in arbitrary order), then the
            // incomplete-pool tail tokens, then -1. The gather walks min(2051, kv_len) slots and
            // masks -1.
            // Pool ids -> token ids (+ trailing incomplete-pool tail-append), into `n.iidx`
            // ITSELF — its allocation already carries the `+ (index_kpool-1)` headroom this
            // needs (see its own declare-time comment), so the downstream flash-gather that
            // already reads `n.iidx` needs no change at all.
            b.emit(DevOp::DsaPoolExpand, all.to_vec(), &[c_sel], |d| {
                d.t[0] = n.iidx;
                d.t[1] = n.iidx_pool;
                d.t[2] = n.kvlen;
                d.i[0] = rows;
                d.i[1] = itk_pool;
                d.i[2] = c.index_kpool;
                d.i[3] = 1;
            })
        } else {
            let c_ki = b.emit(DevOp::HeadNormRope, rik.clone(), &[c_kn], |d| {
                d.t[0] = if native_fp8 {
                    n.kidx_normed
                } else {
                    n.kidx[slot]
                };
                d.t[1] = n.kidx_normed;
                d.t[2] = TENSOR_NONE;
                d.t[3] = n.icos;
                d.t[4] = n.isin;
                d.t[5] = n.pos;
                d.i[0] = rows;
                d.i[1] = 1;
                d.i[2] = di;
                d.i[3] = 0;
                d.i[4] = 1;
                d.i[5] = 1;
                d.f[0] = eps;
                if !native_fp8 && (rows > 1 || dbatch > 1) {
                    d.i[6] = rows;
                    d.j[0] = ctx;
                }
                d.j[1] = KV_MASK_NONE;
            });
            if dense_exact {
                return c_ki;
            }
            // w = weights_proj @ xn  [HI]  (bf16 GEMV)
            // Plain bf16 GEMV, explicitly — NOT the encoding-aware helper. Under MXFP4 that helper
            // would emit GEMV_MXFP4 against a bf16 weight with a null scale; the assert above makes the
            // combination unreachable, and this keeps it that way if the assert is ever relaxed.
            let c_w = match pre {
                Some([_, _, c_w]) => c_w,
                None => (enc != MoeEnc::Mxfp4)
                    .then(|| {
                        emit_glm_decode_gemm_lt(
                            b,
                            c,
                            enc,
                            rows,
                            [n.widx, n.xn, w.iwp],
                            [hi, h],
                            &[c_rn1],
                        )
                    })
                    .flatten()
                    .unwrap_or_else(|| {
                        b.emit(DevOp::Gemv, all.to_vec(), &[c_rn1], |d| {
                            d.t[0] = n.widx;
                            d.t[1] = n.xn;
                            d.t[2] = w.iwp;
                            d.i[0] = rows;
                            d.i[1] = hi;
                            d.i[2] = h;
                            d.f[0] = 1.0;
                        })
                    }),
            };
            // score[t] = Σ_h w[h]·ReLU(q_idx[h]·k_idx[t]) · scale  (scale = 1/√DI · 1/√HI; selection is
            // scale-invariant, this reproduces HF numerically).
            let c_sc = if native_fp8 {
                let counter = b.emit(DevOp::IndexFp8Decode, vec![0], &[c_qi, c_ki, c_w], |d| {
                    d.t = [
                        n.iscore,
                        n.qidx,
                        n.kidx_normed,
                        n.widx,
                        n.kidx[slot],
                        n.pos,
                        n.kvlen,
                        n.parked,
                    ];
                    d.i[0] = rows;
                    d.i[1] = ctx;
                });
                b.isolate(counter);
                counter
            } else {
                b.emit(DevOp::IndexScore, all.to_vec(), &[c_qi, c_ki, c_w], |d| {
                    d.t[0] = n.iscore;
                    d.t[1] = n.qidx;
                    d.t[2] = n.kidx[slot];
                    d.t[3] = n.widx;
                    d.t[4] = n.kvlen;
                    d.i[0] = rows;
                    // i1/i3 are the indexer geometry the ISA contract has always specified (dev_isa.h:419)
                    // and that this emitter left at ZERO, while `interp.hip` hardcoded `DI_=128, HI_=32`.
                    // They are now WRITTEN — see `glm_assert_indexer_geom` for why writing them is not the
                    // same as making them free.
                    d.i[1] = hi;
                    d.i[3] = di;
                    d.i[2] = ctx;
                    d.f[0] = (di as f32).powf(-0.5) * (hi as f32).powf(-0.5);
                })
            };
            match emit_config::active().glm_select_split() {
                Some(g) if glm_select_split_on() && rows > 1 => {
                    emit_glm_dsa_select_split(b, c, n, ctx, rows, itk, c_sc, g)
                }
                _ => emit_glm_dsa_select_rows(b, c, n, ctx, rows, itk, c_sc),
            }
        }
    } else {
        0
    }
}

/// u32 per decode row in the split selection's control strip (`SEL_SPLIT_CTL`,
/// runtime/amd/op_attention_common.h).
pub(super) const GLM_SELECT_SPLIT_CTL: usize = 16;
/// Histogram bins per decode row in the split selection (`SEL_SPLIT_NB`, the top 12 key bits).
pub(super) const GLM_SELECT_SPLIT_NB: usize = 4096;

pub(super) fn glm_select_split_on() -> bool {
    let cfg = emit_config::active();
    cfg.glm_select_local() && cfg.glm_select_split().is_some()
}

/// `PLOW_GLM_SELECT_SPLIT`: the batched decode selection as three gated packets (op 59 `i[4] = 2`,
/// `i[6]` = phase), `g` workgroups per row in phases 1-2 (capped so `rows * g` fits the machine)
/// and one in phase 3 — key-prefix histogram, boundary bitmap and candidates, then candidate
/// selection and ascending compaction. No workgroup waits on another inside a packet; the gates
/// order the phases. Same key as the local form, so the same set, listed in ascending position
/// order. Decode rungs only: the token-batch band keeps `emit_glm_dsa_select_rows`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm_dsa_select_split(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    ctx: u32,
    rows: u32,
    itk: u32,
    c_sc: u32,
    g: u32,
) -> u32 {
    assert!(
        c.tp == 8 && b.n_cu() == 304 && matches!(rows, 2 | 4 | 8 | 16 | 32),
        "split GLM decode selection requires gfx942 TP8 with 2/4/8/16/32 rows"
    );
    let g = g.min(b.n_cu() / rows);
    let phase = |b: &mut Builder, blocks: u32, phase: u32, dep: u32| {
        b.emit(DevOp::IndexSelect, (0..blocks).collect(), &[dep], |d| {
            d.t[0] = n.iidx;
            d.t[1] = n.iscore;
            d.t[2] = n.ighist;
            d.t[3] = n.igctl;
            d.t[4] = n.kvlen;
            d.t[5] = n.ibits;
            d.t[6] = n.icand;
            d.i[0] = ctx;
            d.i[1] = itk;
            d.i[4] = 2;
            d.i[5] = g;
            d.i[6] = phase;
        })
    };
    let c_hist = phase(b, rows * g, 1, c_sc);
    let c_mark = phase(b, rows * g, 2, c_hist);
    phase(b, rows, 3, c_mark)
}

/// The DSA top-k SELECT over `rows` scored rows -> `n.iidx`, shared by the decode chain and the
/// token-batch band. Byte-identical to the decode emit it was lifted from.
/// DCP owner-only KV write (op 183): the latent/rope writers staged this step's `rows` at row t;
/// place row t in the local cache iff this rank's shard owns `pos[t]`. `batched`: row t is decode
/// slot t; otherwise every row belongs to the one prefilling sequence.
pub(super) fn emit_glm_dcp_scatter(
    b: &mut Builder,
    n: &GlmTn,
    slot: usize,
    rows: u32,
    batched: bool,
    deps: &[u32],
) -> u32 {
    let cus: Vec<u32> = (0..rows.div_ceil(512).clamp(1, 48).min(b.n_cu())).collect();
    b.emit(DevOp::DcpKvScatter, cus, deps, |d| {
        d.t[0] = n.pos;
        d.t[1] = n.dcp_ckv_st;
        d.t[2] = n.dcp_krot_st;
        d.t[3] = n.dcp_scale_st;
        d.t[4] = n.ckv[slot];
        d.t[5] = n.krot[slot];
        d.t[6] = n.kv_scale[slot];
        d.i[0] = rows;
        d.i[1] = n.kv_ctx;
        d.i[2] = n.dcp.page_rows.trailing_zeros();
        d.i[3] = n.dcp.degree.trailing_zeros();
        d.i[5] = u32::from(batched);
    })
}

/// DCP owner gather (ops 181 + 182): every rank packs the records its shard owns into the DCP peer
/// slot, then pulls each from its owner. Decode gathers the `[rows][k]` DSA selection into
/// `act.dcp_g*` and writes `glen`; prefill gathers the prefix rows `[0, kv_len)` of the one
/// prefilling sequence (`k` = ctx) into `act.dcp_p*`. Workgroups per form are the measured
/// optimum (op_collective.h): 152 decode, 96 prefill.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm_dcp_gather(
    b: &mut Builder,
    xgate: &mut u32,
    n: &GlmTn,
    slot: usize,
    decode: bool,
    rows: u32,
    k: u32,
    deps: &[u32],
) -> u32 {
    let n_batch = if decode { rows } else { 1 };
    let rec_bytes = u64::from(n_batch) * u64::from(k) * 656;
    let slot_b = n.dcp_slot / if n.h2_tp != TENSOR_NONE { 6 } else { 3 };
    assert!(
        rec_bytes <= u64::from(slot_b),
        "DCP record slot needs {rec_bytes} B but a peer slot is {slot_b} B (rows_max * hidden * 2)"
    );
    let cus: Vec<u32> = (0..(if decode { 152 } else { 96 }).min(b.n_cu())).collect();
    let (ps, ds) = (
        n.dcp.page_rows.trailing_zeros(),
        n.dcp.degree.trailing_zeros(),
    );
    let idx = if decode { n.iidx } else { TENSOR_NONE };
    let pack = b.emit(DevOp::DcpKvPack, cus.clone(), deps, |d| {
        d.t[0] = idx;
        d.t[1] = n.kvlen;
        d.t[2] = n.ckv[slot];
        d.t[3] = n.krot[slot];
        d.t[4] = n.kv_scale[slot];
        d.i[0] = n_batch;
        d.i[1] = k;
        d.i[2] = n.kv_ctx;
        d.i[3] = ps;
        d.i[4] = ds;
        d.i[5] = n.dcp_slot;
    });
    let gate = *xgate;
    *xgate += 1;
    b.emit(DevOp::XDcpGather, cus, &[pack], |d| {
        d.t[0] = idx;
        d.t[1] = n.kvlen;
        if decode {
            d.t[2] = n.dcp_gckv;
            d.t[3] = n.dcp_gkrot;
            d.t[4] = n.dcp_gscale;
            d.t[5] = n.dcp_glen;
        } else {
            d.t[2] = n.dcp_pckv;
            d.t[3] = n.dcp_pkrot;
            d.t[4] = n.dcp_pscale;
            d.t[5] = TENSOR_NONE;
        }
        d.i[0] = n_batch;
        d.i[1] = k;
        d.i[3] = ps;
        d.i[4] = ds;
        d.i[5] = n.dcp_slot;
        d.i[6] = gate;
        d.i[7] = n.dcp.world_size;
    })
}

pub(super) fn emit_glm_dsa_select_rows(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    ctx: u32,
    rows: u32,
    itk: u32,
    c_sc: u32,
) -> u32 {
    if emit_config::active().glm_select_local() && rows > 1 {
        assert!(
            c.tp == 8 && b.n_cu() == 304 && matches!(rows, 2 | 4 | 8 | 16 | 32),
            "local GLM decode selection requires gfx942 TP8 with 2/4/8/16/32 rows"
        );
        return b.emit(DevOp::IndexSelect, (0..rows).collect(), &[c_sc], |d| {
            d.t[0] = n.iidx;
            d.t[1] = n.iscore;
            d.t[4] = n.kvlen;
            d.i[0] = ctx;
            d.i[1] = itk;
            d.i[4] = 1;
        });
    }
    // top-k SELECT -> n.iidx (ONE cooperative launch: grid-sync radix). Perf floor 2: emit on a
    // 32-CU slice, NOT all 256. The selector is grid-barrier CONTENTION-bound, not bandwidth-bound
    // (the score array is only ctx*4 B); cutting the co-resident WG count 256->32 drops the atomic
    // contention on the grid-sync counter and the shared histogram bins (~204->144us @128k, STILL
    // set-EXACT). The kernel reads nwg from in->blocks (=32) and partitions the score array by the
    // entry's LOGICAL SLICE (0..31) — not by blockIdx.x, which under the global-queue decode
    // scheduler is whichever workgroup claimed the entry (that confusion is the end-to-end DSA bug;
    // see d_index_select_coop). All 32 are co-resident under the persistent interp (256 CUs
    // resident, this op gates on INDEX_SCORE, so its 32 WGs run together).
    let sel_wgs: Vec<u32> = (0..32.min(b.n_cu())).collect();
    let mut selected = c_sc;
    // Each row owns the shared radix histogram/control until its successor starts.
    for row in 0..rows {
        selected = b.emit(DevOp::IndexSelect, sel_wgs.clone(), &[selected], |d| {
            d.t[0] = n.iidx;
            d.t[1] = n.iscore;
            d.t[2] = n.ighist;
            d.t[3] = n.igctl;
            // The LIVE kv occupancy. `i[0]` below is only the packet's max ctx, and INDEX_SCORE
            // writes `iscore[pos]` for `pos < kvlen` ONLY — so without this operand the radix
            // ranked `ctx - kvlen` never-written words and selected rows past the end of the
            // latent cache, which the gather then read unmasked. DSA arms only above a 64k
            // crossover, so that gap was the overwhelming majority of every scan.
            d.t[4] = n.kvlen;
            d.i[0] = ctx;
            d.i[1] = itk;
            d.i[3] = row;
        });
    }
    selected
}

/// The token-batch band's attention: the batched DECODE chain over rows `[0, band)` of a
/// prefill-width program, on the projections that program already computed for every row.
///
/// What is reused and what is not, deliberately:
/// * `q_a`/`q_nope`/`q_rope` and the KV cache writes are the T-row prefill packets — band rows
///   are ordinary rows of them (the packed cache-write arms resolve a band row by slot).
/// * The indexer's key cache is written by the prefill chain's key writer (`c_kidx`), so only
///   the QUERY side is projected here, over the band rows alone, as a tiled GEMM: the body runs
///   on prefill objects whose `Gemv` bucket is one row.
/// * Score, select, flash and fold are the decode packets at `rows = band`, unchanged — that
///   is what "row t is slot t" buys, and why the band cannot be compacted.
/// * The band's flash writes `opart`/`mlpart` in the decode layout over the same allocation the
///   prefill flash used, so it waits for the prefill fold (`c_uv_prefill`); its own fold then
///   rewrites O rows `[0, band)`, which the prefill fold had filled with garbage.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm_band_attention(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    w: &GlmLW,
    slot: usize,
    ctx: u32,
    band: u32,
    all: &[u32],
    eps: f32,
    ql: u32,
    h: u32,
    c_rn1: u32,
    c_rnq: u32,
    c_kidx: Option<u32>,
    widx_gathered: Option<(u32, u32)>,
    q_deps: &[u32],
    c_uv_prefill: u32,
) -> u32 {
    assert!(
        !emit_config::active().glm_indexer_fp8,
        "native FP8 indexer excludes token-batch attention bands"
    );
    let (nh, dk, dr, vd) = (c.heads, c.kv_lora, c.qk_rope, c.v_head);
    let nh_l = nh / c.tp;
    let n_cu = b.n_cu();
    let dsa = c.dsa(ctx);
    let fp8kv = glm_fp8_kv();
    let full = dsa && w.iwk != TENSOR_NONE;
    let itk = c.index_topk.min(ctx);
    let (hi, di) = (c.index_heads, c.index_dim);
    assert!(
        !(dsa && c.index_kpool > 1),
        "token-batch band: the pooled DSA indexer (index_kpool={}) has no batched decode path",
        c.index_kpool
    );
    if dsa && fp8kv {
        assert!(
            nh_l == 8
                && dk == 512
                && dr == 64
                && matches!(band, 1 | 2 | 4 | 8 | 16 | 32 | 64)
                && glm_gf(ctx, nh_l) == 4
                && glm_dsa_select_width(c, ctx) == 2048,
            "sparse FP8 decode requires supported QH8 latent512/rope64 GF4 geometry"
        );
    }
    let small = |b: &mut Builder, out: u32, x: u32, wt: u32, nn: u32, k: u32, deps: &[u32]| {
        let op = pick_tile(band, nn, k, n_cu, kernelcaps::QuantScheme::None);
        b.emit(op, all.to_vec(), deps, |d| {
            d.t[0] = out;
            d.t[1] = x;
            d.t[2] = wt;
            d.i[0] = band;
            d.i[1] = nn;
            d.i[2] = k;
        })
    };
    let mut fl_deps: Vec<u32> = q_deps.to_vec();
    if full {
        let c_kidx = c_kidx.expect("a full indexer layer's prefill chain writes its key cache");
        // q_idx for the band rows: rows [0, band) of the T-row q-latent norm, roped per row.
        let c_q0 = small(b, n.qidx, n.qlat, w.iwqb, hi * di, ql, &[c_rnq]);
        let c_qi = b.emit(
            DevOp::HeadNormRope,
            rope_cus(all, 0, band, hi),
            &[c_q0],
            |d| {
                d.t[0] = n.qidx;
                d.t[1] = n.qidx;
                d.t[2] = TENSOR_NONE;
                d.t[3] = n.icos;
                d.t[4] = n.isin;
                d.t[5] = n.pos;
                d.i[0] = band;
                d.i[1] = hi;
                d.i[2] = di;
                d.i[3] = 0;
                d.i[4] = 1;
                d.i[5] = 1;
                d.f[0] = eps;
                d.j[0] = 0;
                d.j[1] = KV_MASK_NONE;
            },
        );
        // Under the band projections `xn` holds this rank's rows only: the band rows' indexer
        // weights are then rows [0, band) of the prefill chain's gathered weights.
        let (widx, c_w) = match widx_gathered {
            Some(gathered) => gathered,
            None => (n.widx, small(b, n.widx, n.xn, w.iwp, hi, h, &[c_rn1])),
        };
        let c_sc = b.emit(DevOp::IndexScore, all.to_vec(), &[c_qi, c_kidx, c_w], |d| {
            d.t[0] = n.iscore;
            d.t[1] = n.qidx;
            d.t[2] = n.kidx[slot];
            d.t[3] = widx;
            d.t[4] = n.kvlen;
            d.i[0] = band;
            d.i[1] = hi;
            d.i[2] = ctx;
            d.i[3] = di;
            d.f[0] = (di as f32).powf(-0.5) * (hi as f32).powf(-0.5);
        });
        fl_deps.push(emit_glm_dsa_select_rows(b, c, n, ctx, band, itk, c_sc));
    }
    // The prefill fold must have consumed the T-row partials before the band's flash rewrites
    // the same allocation in the decode layout.
    fl_deps.push(c_uv_prefill);
    fl_deps.dedup();
    let ns_attn = if dsa {
        glm_nsplit(itk, nh_l)
    } else {
        glm_nsplit(ctx, nh_l)
    };
    let gf = glm_gf(ctx, nh_l);
    let c_fl = b.emit(
        match (dsa, fp8kv) {
            (_, true) => DevOp::FlashMlaDecodeFp8,
            (true, false) => DevOp::FlashGatherDecode,
            (false, false) => DevOp::FlashMlaDecode,
        },
        flash_mla_cus(all, band, 1, nh_l, gf, ns_attn),
        &fl_deps,
        |d| {
            d.t[0] = n.opart;
            d.t[1] = n.mlpart;
            d.t[2] = n.qa;
            d.t[3] = if dr > 0 { n.qr } else { n.qa };
            d.t[4] = n.ckv[slot];
            d.t[5] = if dr > 0 { n.krot[slot] } else { n.ckv[slot] };
            d.t[6] = n.kvlen;
            d.i[0] = band;
            d.i[1] = nh_l;
            d.i[2] = ctx;
            d.i[3] = if dr == 0 { 1u32 << 31 } else { 0 };
            d.i[4] = ns_attn;
            d.i[5] = KV_MASK_NONE;
            d.i[7] = gf;
            d.f[0] = c.attn_scale;
            if fp8kv {
                d.t[7] = n.kv_scale[slot];
                d.i[6] = 0;
            }
            if dsa {
                if fp8kv {
                    d.j[0] = n.iidx + 1;
                } else {
                    d.t[7] = n.iidx;
                }
                d.i[6] = glm_dsa_select_width(c, ctx);
            }
        },
    );
    b.emit(
        DevOp::MlaMergeFold,
        mla_fold_cus(all, band * nh_l, vd),
        &[c_fl],
        |d| {
            d.t[0] = n.oat;
            d.t[1] = n.opart;
            d.t[2] = n.mlpart;
            d.t[3] = w.wuv;
            d.i[0] = band;
            d.i[1] = nh_l;
            d.i[2] = vd;
            d.i[4] = ns_attn;
        },
    )
}
