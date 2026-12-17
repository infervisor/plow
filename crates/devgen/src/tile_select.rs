use crate::*;

/// Flash-decode GQA fusion factor on FULL-attention layers. **This must equal the
/// kernel constant** (`PLOW_NV_FA_GF` on sm_120, `PLOW_FA_GF_FULL` on AMD) or the
/// compiler and kernel disagree about how many query heads one work item carries.
/// Previously a bare `let gf = 2` used only in an assertion — it never reached the
/// packet, so it read like a knob and controlled nothing. Qwen3 is gqa=4 and the
/// sm_120 build ships GF=4 (worth a measured 1.71x on flash-decode); GF=2 is a
/// Gemma artifact. The binding invariant is `gqa_local % FA_GF_FULL == 0`.
pub(super) const FA_GF_FULL: u32 = 2;

/// The GF the packet must be built for — `PLOW_FA_GF_FULL` if set, else the
/// constant above.
///
/// WHY THIS EXISTS. `FA_GF_FULL` is documented as "must equal the kernel
/// constant", and the two derive different things from it: the kernel decides
/// how many query heads one flash work item carries, the compiler decides
/// `nsplit` so that `n_grp * nsplit` fills the resident grid. Nothing enforced
/// the equality, and nothing could: `PLOW_NV_FA_GF_FULL` is an nvcc `-D` on the
/// object while this is a Rust constant in the emitter. They are already out of
/// step on main — `scripts/build_sm120_cubin.sh` ships `-DPLOW_NV_FA_GF_FULL=4`
/// against this `2`.
///
/// For a TUNER the consequence is worse than a wrong constant. Sweeping
/// `-DPLOW_NV_FA_GF_FULL` alone re-splits the work in the kernel while the
/// packet keeps sizing `nsplit` for GF=2, so every arm measures a
/// compiler/kernel DISAGREEMENT rather than the knob — and the sweep would
/// faithfully report the mismatch as the knob's effect. Measured on the
/// Gemma-4-12B full block (layer 5, kv_heads 1) at B=1/ctx 130560 with the
/// packet pinned at 2: GF 2 → 971.8 us, 4 → 689.3, 8 → 986.9, i.e. the widest
/// fusion looked WORST while it was the one furthest from the packet's
/// assumption.
///
/// So GF_FULL is a PAIR — object define plus packet env — in exactly the way
/// `(PLOW_NV_FORCE_MINBLK, --n-cu)` already is, and `DecodeKnobs::emit_env`
/// renders both halves together. Unset leaves every packet byte-identical.
pub(crate) fn fa_gf_full() -> u32 {
    if let Some(gf) = emit_config::active().attention_decode_balance_gf {
        assert!(
            matches!(gf, 2 | 4 | 8 | 16),
            "unsupported full-HD attention GF {gf}"
        );
        return gf;
    }
    emit_config::active()
        .fa_gf_full
        .filter(|v| matches!(v, 1 | 2 | 4 | 8 | 16))
        .unwrap_or(FA_GF_FULL)
}

/// GF for a GQA group the power-of-two GFs do not divide: the whole group when it fits one work
/// item (the decode kernel allows GF <= warps), else no fusion.
pub(crate) fn odd_group_gf(gqa: u32) -> u32 {
    if gqa <= 8 {
        gqa
    } else {
        1
    }
}

/// NVIDIA dense decode with no FLASH_MERGE packet: the hd128 row-group flash body
/// (`fa_decode_rg_item`, op_attention.cuh) normalizes in its own fold at one split and merges on
/// the last-arriving split otherwise, through the `mrgc` counters. Per packet, not per rung: the
/// decode ladder requires every rung's instruction list to match.
pub(crate) fn nv_decode_merge_fold(c: &Cfg, fp8_kv: bool) -> bool {
    // hd256/512 ride the row-group body only on the E-series objects (manifest `fa_rg_wide`).
    let wide = !fp8_kv
        && emit_config::active().nv_fa_fold_wide
        && c.ple > 0
        && matches!(c.hd_full, 256 | 512)
        && matches!(c.hd_slide, 256 | 512);
    let hd128 = c.hd_full == 128 && c.hd_slide == 128 && emit_config::active().nv_fa_fold;
    !emit_is_amd()
        && !emit_is_apple()
        && c.tp == 1
        && (hd128 || wide)
        && c.kvh_full == c.kvh_slide
        && c.kvh_full > 0
        && c.heads % c.kvh_full == 0
        && (2..=4).contains(&(c.heads / c.kvh_full))
}

pub(crate) fn attention_decode_ns(
    batch: u32,
    heads: u32,
    kv_heads: u32,
    n_cu: u32,
    fallback: u32,
) -> u32 {
    let Some(gf) = emit_config::active().attention_decode_balance_gf else {
        return fallback;
    };
    balanced_attention_ns(batch, heads, kv_heads, n_cu, gf)
}

pub(super) fn balanced_attention_ns(
    batch: u32,
    heads: u32,
    kv_heads: u32,
    n_cu: u32,
    gf: u32,
) -> u32 {
    assert!(
        matches!(gf, 2 | 4 | 8 | 16),
        "unsupported attention decode GF {gf}"
    );
    assert!(batch > 0 && heads > 0 && kv_heads > 0 && n_cu > 0);
    assert_eq!(heads % kv_heads, 0);
    assert_eq!((heads / kv_heads) % gf, 0, "attention GF must divide GQA");
    let groups = batch
        .checked_mul(heads / gf)
        .expect("attention work overflow");
    n_cu / gcd(groups, n_cu)
}

#[cfg(test)]
mod attention_decode_balance_tests {
    use super::*;

    #[test]
    fn complete_waves_for_actual_head_groups_and_decode_rungs() {
        for batch in [1, 2, 4, 8, 16] {
            for (heads, kv_heads, gf, expected) in [
                (
                    16,
                    1,
                    16,
                    if batch == 1 {
                        132
                    } else if batch == 2 {
                        66
                    } else {
                        33
                    },
                ),
                (32, 4, 8, 33),
            ] {
                let ns = balanced_attention_ns(batch, heads, kv_heads, 132, gf);
                assert_eq!(ns, expected);
                assert_eq!(batch * (heads / gf) * ns % 132, 0);
                assert!((1..ns).all(|smaller| batch * (heads / gf) * smaller % 132 != 0));
            }
        }
    }

    #[test]
    fn incompatible_sliding_gqa_is_rejected() {
        assert!(std::panic::catch_unwind(|| balanced_attention_ns(1, 24, 4, 132, 6)).is_err());
        assert!(std::panic::catch_unwind(|| balanced_attention_ns(1, 16, 0, 132, 2)).is_err());
    }
}

/// Greatest common divisor (Euclid). Used to grid-align the full-layer flash-decode
/// nsplit to the resident-block count (T9b).
pub(super) fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a.max(1)
}

pub(super) const BF16: u64 = 2;
pub(super) const F32: u64 = 4;
pub(super) const I32: u64 = 4;
pub(super) const BM: u32 = 256;
pub(super) const BN: u32 = 256;

#[cfg(test)]
pub(super) const GFX950_TILES: [(DevOp, u64, u64, u64); 3] = [
    (DevOp::Gemm, 256, 256, 64), // 144 KiB LDS — best when the shape SATURATES the 256 CUs
    (DevOp::GemmMed, 128, 128, 64), //  72 KiB LDS — fills the chip when a 256-tile leaves CUs idle
    (DevOp::GemmSmall, 64, 128, 64), // 55 KiB LDS — narrow M (short prompts / small chunks)
];

/// LDS the double-buffered A|B staging of a `BMxBNxBK` tile occupies, in bytes. Mirrors
/// `GM_LDS_HALVES_T` in `op_gemm.h`: 2 buffers x (BM+BN) rows x (BK+8 pad) halves x 2 B/half.
pub fn gemm_lds_bytes(bm: u64, bn: u64, bk: u64) -> u64 {
    gemm_lds_bytes_buffered(bm, bn, bk, 2)
}

/// The same stage, with the buffer count named.
///
/// THIS MUST TRACK `GM_DBUF` IN `runtime/amd/op_gemm.h`, and for a while it did not. The kernel's
/// `GM_LDS_HALVES_T` used to hardcode a `2 *` double buffer and so did this; then CDNA3 got a
/// single-buffered stage, because on a 64 KiB part double-buffering IS the tile ceiling and no
/// tile wider than 64x128 fits with it. The compiler kept the old arithmetic, which does not
/// fail loudly -- it silently REJECTS the tile the kernel can actually run:
///
///   192x256x64  double-buffered 129,024 B -> over 65,536, filtered out
///               single-buffered  64,512 B -> fits, and measures 2.8x the 64x128 rung
///
/// So a stale `2` here does not produce a wrong answer, it produces a slow one, chosen
/// confidently. The buffer count is a property of the object being built, so it comes from the
/// ISA the emitter is targeting.
pub fn gemm_lds_bytes_buffered(bm: u64, bn: u64, bk: u64, buffers: u64) -> u64 {
    buffers * (bm + bn) * (bk + 8) * 2
}

/// Stage buffers the interpreter is built with for `isa`. CDNA3 single-buffers to buy the tile
/// back (see [`gemm_lds_bytes_buffered`]); everything else double-buffers so the operand fill
/// hides behind the matrix compute.
pub fn stage_buffers(isa: hwspec::IsaLevel) -> u64 {
    isa.geometry().map_or(2, |g| g.gemm_stage_buffers as u64)
}

/// Wall-clock cost of one GEMM tile for one shape — the single ranking used by
/// both `plowc tune` and the device-blob emitters (`pick_tile`).
///
/// Output tiles run in parallel, `n_units` at a time, so wall time is
/// `rounds x (cost of ONE tile)` and one tile costs `max(compute, dma)`: the
/// tile is double-buffered and SRAM-resident, so its operand fill hides behind
/// its matrix compute. Two opposing effects fall out with no hand-tuned
/// constants — a bigger tile has better arithmetic intensity `BM*BN/(BM+BN)`, a
/// smaller one makes more tiles and fills more units.
///
/// A tile whose working set overflows SRAM scores [`u64::MAX`] rather than being
/// dropped, so the ranking stays total. Ties resolve toward the larger tile via
/// a rank term in the low bits; without it, equal-cost shapes would resolve by
/// opcode number, and `GemmSmall` is 14 while `GemmMed` is 15.
pub fn tile_cost(
    spec: &hwspec::GpuSpec,
    kernel: &kernelcaps::KernelSpec,
    m: i64,
    n: i64,
    k: i64,
    n_units: u32,
) -> u64 {
    use costmodel::cost::{dma_cycles, macs_cycles};

    let Some(tile) = kernel.tile else {
        return u64::MAX;
    };
    let (bm, bn, bk) = (tile.bm as u64, tile.bn as u64, tile.bk as u64);
    let (m, n, k) = (m.max(1) as u64, n.max(1) as u64, k.max(1) as u64);
    let n_units = (n_units as u64).max(1);

    // Filter against the stage this TARGET is built with, not a fixed double buffer -- see
    // `gemm_lds_bytes_buffered`. Costing CDNA3 as double-buffered rejects every tile the
    // single-buffered object can hold.
    //
    // DERIVED FROM `spec`, NOT FROM THE AMBIENT `amd_target` THREAD-LOCAL, and that is the whole
    // point: this function already takes the part to cost against as an argument, so reading the
    // buffer count from somewhere else lets the two disagree. They did. `plowc tune select`
    // (crates/plowc/src/tune/mod.rs) looks the spec up from the fingerprint and never calls
    // `set_amd_target`, so `spec` was MI300X (64 KiB) while `active()` still answered the MI350X
    // default -- buffers 2 -- and every rung except 64x128 scored `u64::MAX`. `tune select` then
    // reported PLOW_DOP_GEMM_SMALL for EVERY gfx942 shape, including 8192x32768x2048 where the
    // measured ladder puts 64x128 at roughly HALF of 192x256 (247 vs 481 TF/s). The emitters were never wrong
    // (both `run_verified` and the direct entry call `set_amd_target` first), but the command
    // whose doc-comment promises "the SAME ranking the compiler uses" quietly disagreed with it.
    // Taking the ISA from `spec` makes the function self-consistent for every caller.
    let buffers = hwspec::IsaLevel::from_spec(spec).map_or(2, stage_buffers);
    if gemm_lds_bytes_buffered(bm, bn, bk, buffers) > spec.sm.shared_mem.0 {
        return u64::MAX;
    }

    let tiles = m.div_ceil(bm) * n.div_ceil(bn);
    let rounds = tiles.div_ceil(n_units);
    let k_iters = k.div_ceil(bk);
    let compute = k_iters * macs_cycles(spec, bm * bn * bk, hwspec::MmaDtype::Bf16);
    let dma = dma_cycles(spec, (bm * k + k * bn) * 2, false);
    let cost = rounds.saturating_mul(compute.max(dma));

    // Larger tile first on a tie: rank by descending BM*BN. Continuous rather
    // than the three hand-written brackets it replaces — those bracketed the
    // three tiles that existed, so the two rungs added by the tile-inventory
    // campaign (192x256 = 49152 and 128x256 = 32768) both fell in the SAME
    // bracket as 256x256 and would have tied with it, then resolved by opcode
    // NUMBER, which is exactly what the rank term exists to prevent. 65536 is
    // the largest tile's BM*BN, so rank stays in 0..=7 and inside the x8
    // headroom the cost is shifted by.
    let rank = 7 - (7 * (bm * bn).min(65536) / 65536);
    cost.saturating_mul(8).saturating_add(rank)
}

/// Pick the GEMM tile + inner-loop kernel for one `(M,N,K)` shape STATICALLY, from the gfx950
/// hardware spec — every shape in a `plow` schedule is known at compile time, so this is a
/// closed-form choice, not a runtime autotuner.
///
/// The choice is driven entirely by [`hwspec`] quantities, funnelled through the shared
/// [`costmodel`]: the bf16 MFMA rate (`sm.mma.bf16` x `tensor_cores`, via [`macs_cycles`]), the
/// HBM bandwidth (`mem.bandwidth`, via [`dma_cycles`]), the per-CU LDS budget
/// (`sm.shared_mem` = 160 KiB) and the CU count (`sm_count` = 256).
///
/// The model is WALL-CLOCK, not total-work — and that distinction is the whole point. Output
/// tiles run in PARALLEL, `n_cu` at a time, so wall time is `rounds x (cost of ONE tile)` where
/// `rounds = ceil(tiles / n_cu)`. One tile costs `max(compute, dma)`: the tile is double-buffered
/// and LDS-resident, so its HBM operand fill hides behind its MFMA compute. Two opposing effects
/// then fall straight out of the arithmetic, with no hand-tuned constants:
///
///   * a BIGGER tile has better arithmetic intensity (`BM*BN/(BM+BN)`), so lower per-tile DMA —
///     it wins once the shape SATURATES the CUs (q/o/gate/up/down at M=4096: >=256 tiles);
///   * a SMALLER tile makes MORE tiles, so it wins when the big tile leaves CUs idle — the
///     Llama/Qwen k/v projections (N=1024) are only 16x4 = 64 tiles at 256x256 (a quarter of the
///     256 CUs), and drop to a full 16x8 = 256 tiles at 128x128.
///
/// So `pick_tile` now returns `GemmMed` (128x128) for k/v and `Gemm` (256x256) for the wide
/// projections, filling all 256 CUs on both — where the old 3-candidate heuristic, blind to the
/// MFMA rate and to CU fill, pinned k/v to 256x256 and ran them on 64 CUs. It matches the
/// measured T=4096 optima (256x256 best) and generalises: Gemma-31B's kv_proj is N=4096, already
/// saturating, so it stays 256x256 — no regression.
/// # Precision is an input, not a label
///
/// `quant` selects which rungs are even legal: `KernelSpec::accepts` compares it, so a
/// `W8A8` signature matches the fp8 instantiations and a `Mxfp4` one the fp4 instantiations.
/// Before this it was hard-wired to `QuantScheme::None`, the inventory registered bf16 tiles
/// only, and the fp8 emit site recovered the encoding *after the fact* by mapping the bf16
/// opcode `pick_tile` returned onto its fp8 twin — a three-arm `match` that had to be kept in
/// sync by hand and that silently mapped anything it did not recognise to the 256x256 tile.
/// That mapping is gone; the selector returns the opcode to emit.
///
/// It matters numerically and not only structurally: fp8 halves the operand bytes without
/// halving the MFMA work, so `tile_cost`'s `max(compute, dma)` tips toward compute and the
/// balance point between CU fill and arithmetic intensity moves. mxfp4 is w4a16 — quarter-byte
/// weights, bf16 activations and a bf16 MFMA — so it moves further again, in the same
/// direction, and it is the encoding whose single hard-coded tile produced the worst measured
/// number in the campaign (Kimi `kv_a_proj`, ≈0.4% of peak).
///
/// # Measured, when a measurement exists
///
/// `NoMeasurements` used to be passed here verbatim, so the analytical model decided every
/// tile on every shape and the `tunedb` the tuning architecture specifies was consulted by the
/// generic `plowc` path only (`plowc/src/tuned.rs`) and never by the AMD emitters. It now
/// reads the same store, for the gfx950 cell, keyed by the same `(m,n,k,quant)` op case a
/// campaign files under. No records, wrong hardware, or digests that have moved since the
/// interpreter was recompiled all degrade to the analytical model — that is what the store's
/// staleness rules are for, and a stale record is more dangerous than none.

/// Ambient emit target for [`pick_tile`]. Default `true` keeps gfx950 unit tests / tune reporting
/// byte-stable when no emit wrapper is installed; NVIDIA emit MUST call [`with_emit_target_amd`]
/// `(false, …)` or the gfx950 analytical inventory re-selects `GemmWide`/`GemmC5` and Hopper
/// prefills trap.
pub(crate) fn emit_is_amd() -> bool {
    EMIT_IS_AMD.with(|c| c.get())
}

thread_local! {
    pub(super) static EMIT_IS_AMD: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Run `f` with [`pick_tile`] bound to an AMD (`true`) or NVIDIA (`false`) inventory.
pub(crate) fn with_emit_target_amd<R>(amd: bool, f: impl FnOnce() -> R) -> R {
    EMIT_IS_AMD.with(|c| {
        let prev = c.replace(amd);
        let out = f();
        c.set(prev);
        out
    })
}

/// RAII form of [`with_emit_target_amd`] for long emit functions that cannot be wrapped as a
/// single closure without a large extract.
pub(super) struct EmitAmdGuard {
    pub(super) prev: bool,
}

impl EmitAmdGuard {
    pub(super) fn set(amd: bool) -> Self {
        let prev = EMIT_IS_AMD.with(|c| c.replace(amd));
        Self { prev }
    }
}

impl Drop for EmitAmdGuard {
    fn drop(&mut self) {
        EMIT_IS_AMD.with(|c| c.set(self.prev));
    }
}

pub(super) fn pick_tile(
    m: u32,
    n: u32,
    k: u32,
    n_cu: u32,
    quant: kernelcaps::QuantScheme,
) -> DevOp {
    pick_tile_tiered(m, n, k, n_cu, quant).0
}

thread_local! {
    pub(super) static EMIT_IS_APPLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn emit_is_apple() -> bool {
    EMIT_IS_APPLE.with(|c| c.get())
}

/// `PLOW_FUSE_KV_HNR` (HeadNormRope `i[7] = 1`: the K op also writes the V cache from t7) has a
/// device arm only in the NVIDIA interpreters (interp_sm120.cu, included by sm89/sm90a). The
/// AMD, Metal and CPU-golden ops never read `i[7]`, so an emit for them keeps the separate V
/// writer.
pub(crate) fn fuse_kv_hnr_target_supported() -> bool {
    !emit_is_amd() && !emit_is_apple() && !EMIT_IS_CPU.with(|c| c.get())
}

thread_local! {
    pub(super) static EMIT_IS_CPU: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Scoped "the target is the plowrt CPU engine" flag ([`target_is_cpu`]). A CPU target takes the
/// NVIDIA emit decisions, so neither of the other two guards marks it.
pub(super) struct EmitCpuGuard {
    pub(super) prev: bool,
}

impl EmitCpuGuard {
    pub(super) fn set(cpu: bool) -> Self {
        let prev = EMIT_IS_CPU.with(|c| c.replace(cpu));
        Self { prev }
    }
}

impl Drop for EmitCpuGuard {
    fn drop(&mut self) {
        EMIT_IS_CPU.with(|c| c.set(self.prev));
    }
}

/// Scoped "the target is an Apple GPU (metal3)" flag, as [`EmitAmdGuard`] for AMD.
pub(super) struct EmitAppleGuard {
    pub(super) prev: bool,
}

impl EmitAppleGuard {
    pub(super) fn set(apple: bool) -> Self {
        let prev = EMIT_IS_APPLE.with(|c| c.replace(apple));
        Self { prev }
    }
}

impl Drop for EmitAppleGuard {
    fn drop(&mut self) {
        EMIT_IS_APPLE.with(|c| c.set(self.prev));
    }
}

/// Apple prefill GEMM tile: the Metal interpreter partitions work in 128x128 or 64x128 tiles
/// (ops GemmMed/GemmSmall and their fp8 twins; Gemm = 256x256 is never chosen here), one
/// threadgroup per tile, on a 16-core part: 128x128 unless it leaves cores idle.
pub(super) fn apple_prefill_tile(
    m: u32,
    n: u32,
    n_cu: u32,
    quant: kernelcaps::QuantScheme,
) -> DevOp {
    let fp8 = matches!(
        quant,
        kernelcaps::QuantScheme::W8A16 | kernelcaps::QuantScheme::W8A8
    );
    let mx4 = matches!(quant, kernelcaps::QuantScheme::Mxfp4);
    assert!(
        matches!(quant, kernelcaps::QuantScheme::None) || fp8 || mx4,
        "Apple pick_tile: no prefill GEMM opcode for quant {quant:?}"
    );
    // Measured (v3 tiles, M4 Pro): 128x128 beats 256x256 at every shape (3.8 vs 2.9 TFLOPS at
    // 512x3072x3072); the 64x64 small tile (Metal geometry of GemmSmall) is for the narrow
    // projections where 128x128 leaves cores idle.
    let tiles = |bm: u32, bn: u32| m.div_ceil(bm) * n.div_ceil(bn);
    if tiles(128, 128) >= n_cu {
        if fp8 {
            DevOp::GemmMedFp8
        } else if mx4 {
            DevOp::GemmMedMxfp4
        } else {
            DevOp::GemmMed
        }
    } else if fp8 {
        DevOp::GemmSmallFp8
    } else if mx4 {
        DevOp::GemmSmallMxfp4
    } else {
        DevOp::GemmSmall
    }
}

pub(crate) fn pick_gemm_emit_plan(
    m: u32,
    n: u32,
    k: u32,
    n_cu: u32,
    quant: kernelcaps::QuantScheme,
) -> (DevOp, u32, u32) {
    let c8 = tunedb::gemm_rung_emit_plan("128x384x64", quant);
    // The tagged tile is DERIVED, not configured: an exact BF16 shape takes it when its qualified
    // TuneDB measurement names c8 the winner AND its grid fills every CU AND it is the ladder-cap
    // chunk (`MAX_CHUNK_MAX` rows). The row restriction is the network-gate boundary — the c8
    // promotion (TP8 2026-09-04, exact) served the widest chunk; interior buckets such as
    // `2048x6144x1536` also win in isolation but were never gated in the network, and an
    // isolated win is not a promotion.
    let c8 = c8.filter(|plan| {
        let blocks = plan.blocks(m, n);
        emit_is_amd()
            && amd_target::active().1 == hwspec::IsaLevel::Gfx950
            && quant == kernelcaps::QuantScheme::None
            && m == 8192
            && m.is_multiple_of(plan.bm)
            && n.is_multiple_of(plan.bn)
            && k.is_multiple_of(plan.bk)
            && blocks == n_cu
            && emit_config::active().gemm_wide_c8
            && gfx950_gemm_measurements().variant_is_winner(
                m as i64,
                n as i64,
                k as i64,
                quant,
                plan.measurement_id,
            )
    });
    if let Some(plan) = c8 {
        // The tagged path queried the same qualified/current shape table as `pick_tile`, but it
        // bypasses `select_kernel` because the implementation shares an opcode with c2. Preserve
        // the one-lookup/one-decision accounting contract at this alternate decision boundary.
        tune_demand::record(m as i64, n as i64, k as i64, quant, true);
        tune_demand::note_decision(true);
        return (plan.op, plan.blocks(m, n), plan.packet_tag);
    }
    (gfx950_prefill_tile(m, n, k, n_cu, quant), n_cu, 0)
}

/// [`pick_tile`] plus WHAT DECIDED IT. One implementation, because two copies of this function
/// is exactly how the pair in `plowc/src/bin/` drifted apart.
pub(super) fn pick_tile_tiered(
    m: u32,
    n: u32,
    k: u32,
    n_cu: u32,
    quant: kernelcaps::QuantScheme,
) -> (DevOp, kernelcaps::CalibrationTier) {
    // NVIDIA sm_90a / sm_120a objects dispatch Gemm / GemmMed / GemmSmall as ALIASES of ONE
    // body (one object-wide BM×BN×BK). GemmWide / GemmC5 exist only on gfx950. Selecting them
    // from the gfx950 analytical inventory while emitting for Hopper/Blackwell put
    // `PLOW_DOP_GEMM_WIDE` into GH200 packets; the NVIDIA interp has no case → `default:
    // __trap()` → `CUDA_ERROR_LAUNCH_FAILED` on first prefill.
    if emit_is_apple() {
        return (
            apple_prefill_tile(m, n, n_cu, quant),
            kernelcaps::CalibrationTier::Portable,
        );
    }
    if !emit_is_amd() {
        return (
            nvidia_prefill_gemm_op(quant),
            kernelcaps::CalibrationTier::Portable,
        );
    }
    select_gemm_over(gfx950_gemm_inventory(), m, n, k, n_cu, quant)
}

/// Canonical NVIDIA prefill GEMM opcode for `quant`.
///
/// Tile geometry is fixed by the cubin’s `PGM_*` / `PGM90_*` macros; the three Gemm{,Med,Small}
/// opcodes share that body, so the emitted op only needs to be one the switch dispatches.
pub(super) fn nvidia_prefill_gemm_op(quant: kernelcaps::QuantScheme) -> DevOp {
    match quant {
        kernelcaps::QuantScheme::None | kernelcaps::QuantScheme::W8A16 => DevOp::Gemm,
        // Prefill fp8 projections (w8a16 or w8a8 cubin) share GEMM_*_FP8 opcodes; body selected
        // by cubin `-D`, not by a fifth DevOp.
        kernelcaps::QuantScheme::W8A8 => DevOp::GemmFp8,
        kernelcaps::QuantScheme::Mxfp4 => DevOp::GemmMxfp4,
        other => panic!(
            "NVIDIA pick_tile: no prefill GEMM opcode for quant {other:?} — refuse rather than \
             emit a gfx950-only rung the sm_90a/sm_120a interpreter would trap on"
        ),
    }
}

/// [`pick_tile`], public, so a caller outside the emitters can ask what this build would emit.
///
/// `plowc tune` reports a selection it re-derives with `NoMeasurements`, which is how it came
/// to print a different tile than the build emits. Anything that wants to *report* the choice
/// should ask the same function that *makes* it.
pub fn gfx950_prefill_tile(
    m: u32,
    n: u32,
    k: u32,
    n_cu: u32,
    quant: kernelcaps::QuantScheme,
) -> DevOp {
    // Public AMD entry — always the gfx950 inventory regardless of ambient emit target.
    with_emit_target_amd(true, || pick_tile(m, n, k, n_cu, quant))
}

/// What DECIDED the tile for this shape: `SkuCalibrated` if a measurement did, `Portable` if
/// the analytical model did.
///
/// Distinct from [`gfx950_measured_rungs`] on purpose, and conflating the two is a bug this
/// tree has now shipped twice. A rung count is a LOOKUP; `select_kernel` uses measurements
/// "only if EVERY candidate has one" (`kernelcaps::select.rs:175`), so 4 measured rungs out of
/// 5 candidates is a fallback that every lookup still reports as a hit. Ask this when the
/// question is "was this build measured", and ask that when the question is "what does the
/// store hold".
pub fn gfx950_prefill_tile_tier(
    m: u32,
    n: u32,
    k: u32,
    n_cu: u32,
    quant: kernelcaps::QuantScheme,
) -> kernelcaps::CalibrationTier {
    // Asked DIRECTLY rather than by differencing `tune_demand::tally()`. The first version of
    // this function did the latter and was racy in exactly the way it was written to avoid:
    // the tally is process-global and sibling test threads bump it between the two reads.
    with_emit_target_amd(true, || pick_tile_tiered(m, n, k, n_cu, quant).1)
}

/// Whether a qualified measurement was found for this shape, and how many rungs it covers.
///
/// Reported rather than inferred: "the analytical model chose this" and "a measurement chose
/// this" are different claims with different calibration tiers, and a build that silently
/// degrades from the second to the first — because the interpreter was recompiled and every
/// record went stale — looks identical from the outside otherwise.
pub fn gfx950_measured_rungs(m: i64, n: i64, k: i64, quant: kernelcaps::QuantScheme) -> usize {
    gfx950_gemm_measurements()
        .lookup(&tunedb::gemm_op_case(m, n, k, quant))
        .map(|t| t.len())
        .unwrap_or(0)
}

/// [`pick_tile`] against a caller-supplied inventory.
///
/// Factored out for the two callers that need a RESTRICTED candidate set: [`glu_fusion_wins`],
/// which may only consider tiles the GLU epilogue is instantiated at, and the differential test
/// that pins the three original rungs still ranking among themselves exactly as the
/// pre-registry picker did. Both need the real ranking, not a copy of it — a second copy is how
/// the two `pick_tile` implementations in `plowc/src/bin/` drifted apart.
pub(super) fn select_gemm_over(
    inv: &kernelcaps::Inventory,
    m: u32,
    n: u32,
    k: u32,
    n_cu: u32,
    quant: kernelcaps::QuantScheme,
) -> (DevOp, kernelcaps::CalibrationTier) {
    let measurements = gfx950_gemm_measurements();
    let measured = measurements.for_shape(m as i64, n as i64, k as i64, quant);
    let selected = select_gemm_with(inv, m, n, k, n_cu, quant, measured);
    let (spec, _) = amd_target::active();
    // The legacy store does not encode reduced-CU launches or inactive-row domains.
    if selected.1 == kernelcaps::CalibrationTier::SkuCalibrated && n_cu == spec.sm_count {
        let case = tunedb::gemm_op_case(m.into(), n.into(), k.into(), quant);
        if let (Some(costs), Some(hardware)) = (
            measurements.by_case.get(&case),
            kernelcaps::HardwareFingerprint::from_spec(spec),
        ) {
            if let Some(request) =
                gemm_policy::request(inv, [m, n, k], &hardware, n_cu, quant, costs, selected.0)
            {
                GEMM_POLICIES.with(|policies| policies.borrow_mut().push(request));
            }
        }
    }
    selected
}

/// The analytical tier alone: the answer with no qualified record for the shape.
#[cfg(test)]
pub(super) fn select_gemm_analytical(
    inv: &kernelcaps::Inventory,
    m: u32,
    n: u32,
    k: u32,
    n_cu: u32,
    quant: kernelcaps::QuantScheme,
) -> DevOp {
    select_gemm_with(inv, m, n, k, n_cu, quant, &ShapeCosts(None)).0
}

pub(super) fn select_gemm_with(
    inv: &kernelcaps::Inventory,
    m: u32,
    n: u32,
    k: u32,
    n_cu: u32,
    quant: kernelcaps::QuantScheme,
    measured: &dyn kernelcaps::MeasuredCosts,
) -> (DevOp, kernelcaps::CalibrationTier) {
    let (spec, _isa) = amd_target::active();
    let hw = kernelcaps::HardwareFingerprint::from_spec(spec)
        .unwrap_or_else(|| panic!("no hardware fingerprint for {}", spec.name));
    let mut op =
        kernelcaps::OpSignature::gemm(kernelcaps::Phase::Prefill, m as i64, n as i64, k as i64);
    op.quant = quant;

    // The registry decides what is *executable*; the closure decides which of
    // those is fastest. Fusing both halves into one loop over a constant table
    // is what let this function name a tile the target does not implement
    // whenever it ran for a build that was not gfx950.
    let realization = kernelcaps::select_kernel(
        inv,
        &op,
        &hw,
        kernelcaps::ProfileId::PrefillDense,
        measured,
        |kernel| tile_cost(spec, kernel, m as i64, n as i64, k as i64, n_cu),
    )
    .unwrap_or_else(|e| {
        panic!(
            "{e}\nThe gfx950 prefill inventory carries no {quant:?} GEMM rung. Either the \
             probe could not preprocess the object that holds them (interp_prefill_fp8 / \
             interp_prefill_mxfp4 — `kernelcaps::targets::GFX950_QUANT_OBJECTS`), or the \
             emitter is asking for an encoding this build does not dispatch. Emitting the \
             bf16 tile instead would be silently wrong: it would read fp4 bytes as bf16."
        )
    });

    // Provenance for build.json: what DECIDED this tile, not what a lookup found. See
    // `tune_demand::note_decision`.
    let tier = realization.rationale.tier();
    tune_demand::note_decision(tier == kernelcaps::CalibrationTier::SkuCalibrated);
    (realization.kernel.0, tier)
}

/// Whether the prefill gate|up GEMM should take the FUSED [`DevOp::GemmGlu`] path.
///
/// # Why this is not just `pick_tile(..) == DevOp::Gemm`
///
/// It used to be, and that spelling stopped being correct the moment the inventory grew rungs
/// the GLU epilogue is not instantiated at. `d_gemm_glu` exists at 256x256 only, so once
/// `pick_tile` can answer `GemmWide` or `GemmC5` the old test goes false and gate|up silently
/// falls back to the UNFUSED triple — three packets instead of one, and `gt`/`ut`
/// (M x inter x 2 B each) materialised to HBM and read back. On Gemma-31B at M=2048 that is
/// ~176 MB of traffic bought for a **+6%** tile (measured standalone: c5 1033 TF/s vs c0 974 on
/// `2048x21504x5376`). A clear net loss, and it would have looked like an improvement in every
/// per-tile number.
///
/// So the question this asks is the one the old spelling MEANT: among the tiles that can carry
/// the epilogue, is the 256x256 one the winner — i.e. does the shape fill the machine at
/// 256x256. Restricting the candidate set is what makes it mean that, and it keeps this
/// decision byte-identical to before the new rungs existed.
///
/// **Named residual, not an oversight:** instantiating `d_gemm_glu` at 128x256 and 192x256
/// would let gate|up have both. Both have BN=256, so `SN == 2` holds and the wave->column remap
/// the epilogue needs is legal at either. It is left out here to keep this change surgical; the
/// prize is the +6% above, on the largest GEMM in the model.
pub(super) fn glu_fusion_wins(m: u32, n: u32, k: u32, n_cu: u32) -> bool {
    // On NVIDIA the fused GemmGlu body is the only prefill GLU+GEMM tile; the gfx950
    // "is 256×256 the winner among GLU-capable rungs" question does not apply — and asking
    // it would refuse fusion whenever Wide/C5 ranked higher, then emit those as separate
    // GEMMs and trap. PLOW_NO_GLU_FUSE=1 opts out (occ-2 experiments: the fused body's
    // 128 f32 accumulators cannot live under a 128-register launch-bounds cap, two plain
    // 64-acc GEMMs can).
    if !emit_is_amd() {
        return !emit_config::active().no_glu_fuse;
    }
    select_gemm_over(
        glu_era_inventory(),
        m,
        n,
        k,
        n_cu,
        kernelcaps::QuantScheme::None,
    )
    .0 == DevOp::Gemm
}

/// [`glu_fusion_wins`] for the MXFP4 (w4a16) family — asked at the shape the fused arm ACTUALLY
/// runs, which is not the shape it is emitted for.
///
/// [`DevOp::GemmGluMxfp4`] exists at 256x256 only, for the reason its bf16 twin does: the
/// epilogue's wave->column remap needs `SN == 2`, i.e. `BN = 256`. So the candidate set is the
/// three fp4 rungs over which "the winner is 256x256" means "this shape fills the machine at
/// 256x256" — the restriction [`glu_era_inventory`] documents, one encoding over.
///
/// # The width is `2n`, and that is the whole correction
///
/// Under `GLU` a tile emits `BN/2` output columns, not `BN` (`op_gemm.h`: `NB = GLU ? BN/2 : BN`,
/// and `tn = ceil(N / NB)`). So the fused arm's tile grid at output width `n` is
/// `ceil(m/256) x ceil(n/128)` — EXACTLY a plain 256x256 GEMM's grid at width `2n`, which is also
/// exactly the two unfused GEMMs' grids added together. Asking the selector about `(m, n, k)`
/// therefore asks about a machine fill the fused arm never has: it under-counts the tiles by 2x and
/// refuses the fusion on shapes that do fill the machine.
///
/// That is not a theoretical correction. At Kimi-K3's TP8 shared-expert prefill (`n = 768`,
/// `k = 7168`, `t = 8192`) the `(m, n, k)` spelling refuses, and the fused arm measures **-35.2%**
/// against the best unfused rung; at `n = 1536, t = 4096` it refuses and the arm measures -34.7%.
/// See `crates/devgen/tests/mxfp4_glu_fusion.rs` for the table.
///
/// **Named residual:** [`glu_fusion_wins`] has the same `NB = BN/2` property and asks at `n`. Left
/// alone deliberately — correcting it would move bf16 emission for every Gemma/Llama/Qwen shape,
/// which is a separate change with its own measurements to take.
pub fn glu_fusion_wins_mxfp4(m: u32, n: u32, k: u32, n_cu: u32) -> bool {
    if !emit_is_amd() {
        return true;
    }
    select_gemm_over(
        glu_era_inventory_mxfp4(),
        m,
        2 * n,
        k,
        n_cu,
        kernelcaps::QuantScheme::Mxfp4,
    )
    .0 == DevOp::GemmMxfp4
}

/// The fp4 rungs [`glu_fusion_wins_mxfp4`] ranks — the three that mirror [`glu_era_inventory`]'s.
pub(super) fn glu_era_inventory_mxfp4() -> &'static kernelcaps::Inventory {
    use std::sync::OnceLock;
    const RUNGS: [DevOp; 3] = [DevOp::GemmMxfp4, DevOp::GemmMedMxfp4, DevOp::GemmSmallMxfp4];
    static INV: OnceLock<kernelcaps::Inventory> = OnceLock::new();
    INV.get_or_init(|| {
        let src = gfx950_gemm_inventory();
        kernelcaps::Inventory::probed(
            src.build().clone(),
            src.iter().filter(|s| RUNGS.contains(&s.id.0)).cloned(),
        )
    })
}

/// The bf16 rungs that existed when the GLU epilogue was written.
///
/// The only set over which "the winner is 256x256" means "this shape fills the machine at
/// 256x256" — which is the question [`glu_fusion_wins`] is really asking, and the question the
/// pre-campaign `pick_tile(..) == DevOp::Gemm` happened to answer because those were the only
/// tiles there were.
pub(super) fn glu_era_inventory() -> &'static kernelcaps::Inventory {
    use std::sync::OnceLock;
    const RUNGS: [DevOp; 3] = [DevOp::Gemm, DevOp::GemmMed, DevOp::GemmSmall];
    static CDNA3: OnceLock<kernelcaps::Inventory> = OnceLock::new();
    static CDNA4: OnceLock<kernelcaps::Inventory> = OnceLock::new();
    static RDNA4: OnceLock<kernelcaps::Inventory> = OnceLock::new();
    let cell = match amd_target::active().1 {
        hwspec::IsaLevel::Gfx942 => &CDNA3,
        hwspec::IsaLevel::Gfx1201 => &RDNA4,
        _ => &CDNA4,
    };
    cell.get_or_init(|| {
        let src = gfx950_gemm_inventory();
        kernelcaps::Inventory::probed(
            src.build().clone(),
            src.iter().filter(|s| RUNGS.contains(&s.id.0)).cloned(),
        )
    })
}

/// Qualified GEMM measurements for the gfx950 cell, loaded once.
///
/// Location comes from `PLOW_TUNEDB` (default `tuning/`, the tree
/// `tuning/README.md` documents and where the sm_120a and sm_90a cells already
/// live). A missing store is not an error: it is the cold-start case, and the
/// analytical model is the declared fallback tier.
pub(super) struct GemmMeasurements {
    /// `op_case -> (opcode -> median ns)`, records whose digests match the probed build.
    pub(super) by_case: std::collections::HashMap<String, std::collections::HashMap<u16, f64>>,
    /// The same for records whose digests have moved. Consulted only for op cases absent from
    /// `by_case`, and only when `PLOW_TUNE_IGNORE_DIGEST` is on — decided per lookup, not when
    /// this cache is built, so the first emit in a process does not fix the rule for every
    /// later one (tests install their own config).
    pub(super) parked: std::collections::HashMap<String, std::collections::HashMap<u16, f64>>,
}

impl GemmMeasurements {
    pub(super) fn lookup(&self, case: &str) -> Option<&std::collections::HashMap<u16, f64>> {
        self.by_case.get(case).or_else(|| {
            emit_config::active()
                .tune_ignore_digest
                .then(|| self.parked.get(case))
                .flatten()
        })
    }
}

/// The measured costs that apply to ONE shape. `select_kernel` asks per kernel,
/// so the shape has to be bound before the trait object is handed over.
pub(super) struct ShapeCosts<'a>(Option<&'a std::collections::HashMap<u16, f64>>);

impl kernelcaps::MeasuredCosts for ShapeCosts<'_> {
    fn median_ns(&self, kernel: kernelcaps::KernelId) -> Option<f64> {
        self.0?.get(&kernel.raw()).copied()
    }
}

impl GemmMeasurements {
    pub(super) fn for_shape(
        &self,
        m: i64,
        n: i64,
        k: i64,
        quant: kernelcaps::QuantScheme,
    ) -> &dyn kernelcaps::MeasuredCosts {
        // Leaked rather than returned by value so the borrow outlives the call
        // without threading a lifetime through `pick_tile`; there is one per
        // distinct shape in a compile, and a compile is a process.
        let case = tunedb::gemm_op_case(m, n, k, quant);
        let hit = self.lookup(&case);
        // THE ONE PLACE the compiler asks the store about a dense GEMM, and therefore the one
        // place its demand can be observed. `tune_demand` both prints the `PLOW_TUNE_DUMP=1`
        // line (unchanged) and records the lookup as typed data for `plowc tune gemm
        // --shapes auto`.
        //
        // The campaign's shape list in scripts/rebench_tune_gemm.sh was authored BY HAND, and
        // that is how GLM-5.2 came to have exactly two measured shapes (M=128 N=256 K=6144,
        // M=128 N=576 K=6144) while every M>=256 record in the store was a Gemma-31B or Qwen
        // shape with K in {2560,4096,5376,8192,21504} — never GLM's K=6144. So GLM prefill above
        // the smallest bucket selected tiles from the ANALYTICAL MODEL, and `tuned_tile_selection`
        // still passed because SOME qualified record existed. Deriving the list from this call
        // site instead of by hand is what stops that recurring.
        tune_demand::record(m, n, k, quant, hit.is_some());
        Box::leak(Box::new(ShapeCosts(hit)))
    }

    pub(super) fn variant_is_winner(
        &self,
        m: i64,
        n: i64,
        k: i64,
        quant: kernelcaps::QuantScheme,
        measurement_id: u16,
    ) -> bool {
        let Some(costs) = self.lookup(&tunedb::gemm_op_case(m, n, k, quant)) else {
            return false;
        };
        let Some(candidate) = costs.get(&measurement_id) else {
            return false;
        };
        costs.values().all(|cost| candidate <= cost)
    }
}

/// Whether the qualified/current c8 measurement wins this exact BF16 shape.
pub fn gfx950_c8_is_measured_winner(m: i64, n: i64, k: i64) -> bool {
    gfx950_gemm_measurements().variant_is_winner(
        m,
        n,
        k,
        kernelcaps::QuantScheme::None,
        tunedb::GEMM_WIDE_C8_MEASUREMENT_ID,
    )
}

/// Qualified, non-stale GEMM measurements for the ACTIVE AMD target.
///
/// MEMOISED PER ISA, for exactly the reason `amd_gemm_inventory` is: a single global
/// `OnceLock` means whichever target resolved FIRST decides what every other target sees. That
/// is worse here than it is for the inventory, because the failure is silent in both
/// directions — a gfx942 compile that ran after a gfx950 one would read gfx950's cell contents
/// under gfx942's cell NAME, and a gfx950 compile that ran second would find gfx942's records
/// and call them stale. `amd_gemm_inventory` already carries this fix and this function, one
/// over, did not.
///
/// In `plowc` today one process compiles one target, so this was latent rather than live. It
/// is not latent in test binaries, which is what made a gfx942 tuning guard impossible to add
/// beside the gfx950 one.
pub(super) fn gfx950_gemm_measurements() -> &'static GemmMeasurements {
    use std::sync::OnceLock;
    static CDNA3: OnceLock<GemmMeasurements> = OnceLock::new();
    static CDNA4: OnceLock<GemmMeasurements> = OnceLock::new();
    static RDNA4: OnceLock<GemmMeasurements> = OnceLock::new();
    let slot = match amd_target::active().1 {
        hwspec::IsaLevel::Gfx942 => &CDNA3,
        hwspec::IsaLevel::Gfx1201 => &RDNA4,
        _ => &CDNA4,
    };
    slot.get_or_init(|| {
        let mut by_case: std::collections::HashMap<String, std::collections::HashMap<u16, f64>> =
            Default::default();
        // EMPTY means "no store", which is how `plowc --no-tuning` reaches here. Unset means
        // "the default tree" — the two are deliberately different: a compile that never asked
        // about tuning should still get the calibrated answer, and one that explicitly asked
        // for the analytical model must get it.
        let root = match emit_config::active().tunedb_root() {
            None => {
                return GemmMeasurements {
                    by_case,
                    parked: Default::default(),
                }
            }
            Some(s) => s,
        };
        let store = tunedb::TuneStore::new(std::path::PathBuf::from(root.clone()));
        let source_root = kernelcaps::source_root();
        let Ok(build) = kernelcaps::dense_gemm_tuning_build(&source_root, amd_target::active().1)
        else {
            return GemmMeasurements {
                by_case,
                parked: Default::default(),
            };
        };
        // The sweep launches standalone GEMM kernels. Its key covers the
        // preprocessed dense family across all supported encodings, not
        // unrelated arms in the persistent interpreter.
        let want = tunedb::Digests {
            execution: None,
            implementation: build.label(),
            interpreter: build.label(),
            toolchain: build.toolchain.clone(),
            oracle: tunedb::gemm_oracle(amd_target::active().1).to_string(),
        };
        let cell = amd_tuning_cell();
        let Ok(records) = store.load_kernels(&cell) else {
            return GemmMeasurements {
                by_case,
                parked: Default::default(),
            };
        };
        let mut stale = 0usize;
        // `PLOW_TUNE_IGNORE_DIGEST` (default on): records whose digests have moved are parked
        // here rather than dropped, and fill only the op cases that end with NO current-digest
        // record. The strict rule -- "a stale record is more dangerous than none" -- is right
        // when the choice is between two measurements, but the digest covers the whole
        // preprocessed dense family, so ANY kernel edit invalidates the entire campaign at
        // once and every tile silently degrades to the analytical model. For a case with no
        // current record the real comparison is measured-but-older against never-measured.
        let mut parked: std::collections::HashMap<String, std::collections::HashMap<u16, f64>> =
            Default::default();
        for r in records {
            if !r.state.is_selectable()
                || !r.qualification_blockers().is_empty()
                || r.hardware != cell
                || r.profile != "prefill_dense"
            {
                continue;
            }
            let target = if r.digests.stale_against(&want).is_empty() {
                &mut by_case
            } else {
                stale += 1;
                &mut parked
            };
            let e = target.entry(r.op_case.clone()).or_default();
            // Best-of, so a re-measured campaign does not depend on file order.
            let cur = e.entry(r.kernel_id).or_insert(f64::INFINITY);
            *cur = cur.min(r.stats.median_ns);
        }
        // Current-digest records are never displaced: `lookup` takes a parked case whole, and
        // only when the case is absent from `by_case` entirely. Mixing kernel ids from two
        // builds within one case would rank medians that were never measured against each
        // other. Counted here for the staleness line; applied per lookup.
        parked.retain(|case, _| !by_case.contains_key(case));
        let relaxed_cases = parked.len();
        // TOTAL staleness must be LOUDER than partial staleness, not silent.
        //
        // This was gated on `!by_case.is_empty()`, so the one case that actually matters --
        // EVERY record stale, nothing usable, silent fallback to the analytical model --
        // printed nothing at all. "Fell back to analytical" and "was never measured" produce
        // identical bytes, so silence reads as success. A wholly stale campaign is a
        // re-measure request and has to say so.
        if stale > 0 {
            // NAME THE INPUTS, not just the verdict. A digest alone is unfalsifiable: it
            // cannot distinguish "the source really changed" from "this binary is
            // fingerprinting a different checkout than the campaign published against",
            // and the second is what a shared CARGO_TARGET_DIR across worktrees produces.
            // Three agents chased the first reading of this line while the second was true.
            eprintln!(
                "  tunedb {}: {stale} record(s) skipped as STALE against the probed build {}{}\n\
                 \x20   probed source root : {}\n\
                 \x20   tuning store       : {}",
                cell,
                want.interpreter,
                if by_case.is_empty() {
                    " -- NO usable records remain, so tile selection fell back to the \
                     analytical model. Re-run the campaign or this compile is unmeasured."
                        .to_string()
                } else if relaxed_cases > 0 {
                    format!(
                        " -- PLOW_TUNE_IGNORE_DIGEST is on: {relaxed_cases} op case(s) with no \
                         current-digest record were filled from those measurements instead of \
                         the analytical model. Re-run the campaign to make this build's own \
                         numbers decide."
                    )
                } else {
                    String::new()
                },
                source_root.display(),
                root,
            );
        }
        GemmMeasurements { by_case, parked }
    })
}

/// Hand the GEMV op cases this build has qualified, non-stale measurements for down to
/// [`packet::devbuild`], so its `PLOW_TUNE_DUMP` census can report HIT/MISS.
///
/// # Why the answer is pushed down instead of pulled up
///
/// The GEMV census hook lives in `packet::devbuild::Builder::emit_dep` — the one function
/// every GEMV emit site in this crate, `mla.rs` and `kda.rs` funnels through — because the
/// alternative is instrumenting thirty-odd call sites by hand, which is the same mistake as
/// the hand-authored GEMM shape list one level down. `packet` has no dependencies by design
/// (it is shared with the C/CUDA runtime), so it cannot read the store; this function is the
/// seam.
///
/// The staleness rule is the GEMM one, for the GEMM reason: records are keyed by the
/// PREPROCESSED interpreter digest, and a stale record is more dangerous than none because
/// "fell back to the analytical model" and "was never measured" otherwise produce identical
/// output. Here it is only a census label — a MISS costs nothing but a MISS mislabelled HIT
/// would make an unmeasured campaign look complete, which is the exact failure being fixed.
///
/// Call once per emit. Idempotent: `packet` stores it in a `OnceLock`.
pub fn install_gfx950_gemv_cases() {
    let mut cases: std::collections::HashSet<String> = Default::default();
    let root = match emit_config::active().tunedb_root() {
        None => {
            packet::devbuild::set_tuned_gemv_cases(cases);
            return;
        }
        Some(s) => s,
    };
    let want = tunedb::Digests {
        execution: None,
        implementation: gfx950_gemm_inventory().build().label(),
        interpreter: gfx950_gemm_inventory().build().label(),
        toolchain: gfx950_gemm_inventory().build().toolchain.clone(),
        oracle: tunedb::GEMV_ORACLE.to_string(),
    };
    if let Ok(records) =
        tunedb::TuneStore::new(std::path::PathBuf::from(root)).load_kernels(&amd_tuning_cell())
    {
        for r in records {
            // Every GEMV family, not just the plain one: `DevOp::gemv_case` puts the arm in
            // the key (`gemv`/`gemvglu`/`gemvqkv`/`gemvblk`/`gemvargmax`) so the store cannot
            // rank a fused op against an unfused one. `profile` is the field that separates
            // this cell from the prefill-GEMM one inside the same file.
            if r.profile == "decode_gemv"
                && r.state.is_selectable()
                && r.digests.stale_against(&want).is_empty()
            {
                cases.insert(r.op_case);
            }
        }
    }
    packet::devbuild::set_tuned_gemv_cases(cases);
}

/// The gfx950 dense-GEMM inventory, derived by probing the interpreter object.
///
/// Probed when possible, analytical fallback otherwise. A hand-written tile
/// table is exactly what drifts from the object being compiled for, and AMD's
/// dispatch default silently no-ops an opcode with no arm
/// (`runtime/amd/interp.hip:785`), so drift would surface as slightly wrong
/// output rather than a crash. However, **requiring hipcc on a machine that
/// only targets NVIDIA** is a worse ergonomic failure than using known-stable
/// tile constants, so when the probe fails (hipcc missing) we fall back to
/// the analytical inventory — the same tiles the test fixture locks in.
/// THE ACTIVE AMD TARGET.
///
/// `select_gemm_over` used to open with `hwspec::registry::lookup("MI350X")`, so EVERY AMD tile
/// decision was costed against CDNA4 no matter what `--gpu` said: 160 KiB of LDS and double-rate
/// bf16 MFMA, on a part that has 64 KiB and half the MFMA rate. It did not fail, it chose badly
/// and silently -- the exact failure mode `kernelcaps` exists to prevent, one layer up.
///
/// Why ambient state and not a parameter: `pick_tile` is reached from dozens of call sites deep
/// inside the emitters, and threading a `&GpuSpec` through all of them would bury the fix in
/// mechanical churn. It is set once, at emit entry, from the `(arch, gpu)` the caller asked for,
/// and defaults to MI350X/Gfx950 so any path that never sets it behaves exactly as before.
///
/// THREAD-LOCAL, not a global. A global `RwLock` was tried first and is wrong for two reasons
/// that are really one: `cargo test` runs tests in parallel threads of ONE process, so an emit
/// test that set MI300X changed the tile another test was mid-way through asserting -- caught
/// immediately by `every_shape_resolves_on_cost_rather_than_opcode_number`, which costs against
/// its own `lookup("MI350X")` and started disagreeing with `pick_tile`. Emit itself is
/// single-threaded (devgen pulls in no rayon and spawns nothing), so a thread-local is exactly
/// as correct for production and isolates the tests for free.
pub(super) mod amd_target {
    use hwspec::{GpuSpec, IsaLevel};
    use std::cell::Cell;

    thread_local! {
        static ACTIVE: Cell<Option<(&'static GpuSpec, IsaLevel)>> = const { Cell::new(None) };
    }

    /// Point the AMD emitters at a specific part. Unknown names leave the default in place and
    /// say so, rather than silently costing against the wrong hardware.
    pub fn set(gpu: &str) {
        set_for("", gpu)
    }

    /// The same, with `--arch` as the FALLBACK when `--gpu` cannot answer.
    ///
    /// The `--gpu`-only form had a hole that reads as a warning and behaves as a wrong answer:
    /// an emit with `--arch gfx942` and an absent or unrecognised `--gpu` fell through the
    /// `None` arm, which only `eprintln!`s, and left the MI350X/Gfx950 default active. The
    /// build then costed CDNA3 tiles against 160 KiB of LDS and double-rate MFMA and resolved
    /// its tuning cell to `amd/gfx950/mi350x` — the same silent wrong-arch costing that put a
    /// stale gfx950 cell in front of a gfx942 compile in the first place.
    ///
    /// `--arch` is the authority the caller already stated, so it decides. The representative
    /// part per arch is the one the repo's records are keyed to: gfx942 → MI300X, gfx950 →
    /// MI350X (which is also the pre-existing default, so a caller that names neither is
    /// unchanged). The warning is LOUD and names the part now in force, because "stays on the
    /// default" does not tell a reader which default that is.
    pub fn set_for(arch: &str, gpu: &str) {
        if let Some(spec) = hwspec::registry::lookup(gpu) {
            if let Some(isa) = IsaLevel::from_spec(spec) {
                if matches!(isa, IsaLevel::Gfx942 | IsaLevel::Gfx950 | IsaLevel::Gfx1201) {
                    ACTIVE.with(|a| a.set(Some((spec, isa))));
                    return;
                }
            }
        }
        let why = if gpu.is_empty() {
            "--gpu was not given".to_string()
        } else if hwspec::registry::lookup(gpu).is_none() {
            format!("--gpu {gpu} is not in the hwspec registry")
        } else {
            format!("--gpu {gpu} is not a CDNA/RDNA4 part")
        };
        // Fall back to the arch the caller DID state, rather than to a constant.
        let (sku, isa) = match arch {
            "gfx942" => ("MI300X", IsaLevel::Gfx942),
            "gfx950" => ("MI350X", IsaLevel::Gfx950),
            "gfx1201" => ("R9700", IsaLevel::Gfx1201),
            _ => {
                eprintln!(
                    "warning: {why} and --arch {arch:?} names no CDNA part; AMD tiles will be \
                     costed against MI350X (gfx950, 160 KiB LDS, double-rate MFMA) and the \
                     tuning cell resolved to {}. Pass --gpu.",
                    tunedb::GFX950_CELL
                );
                return;
            }
        };
        let spec = hwspec::registry::lookup(sku).expect("representative part in registry");
        ACTIVE.with(|a| a.set(Some((spec, isa))));
        eprintln!(
            "warning: {why}; costing AMD tiles against {sku} as the representative {} part. \
             Pass --gpu to name the actual SKU — the tuning cell follows it.",
            isa.arch_flag()
        );
    }

    /// The part AMD tiles are costed against. MI350X when nothing was set.
    pub fn active() -> (&'static GpuSpec, IsaLevel) {
        if let Some(t) = ACTIVE.with(|a| a.get()) {
            return t;
        }
        let spec = hwspec::registry::lookup("MI350X").expect("MI350X in registry");
        (spec, IsaLevel::Gfx950)
    }
}

/// Point the AMD emitters at `gpu` (see [`amd_target`]).
pub fn set_amd_target(gpu: &str) {
    amd_target::set(gpu);
}

/// Point the AMD emitters at `(arch, gpu)`, with `arch` as the fallback (see
/// [`amd_target::set_for`]). This is what the two emit entries call: they already know both.
pub fn set_amd_target_for(arch: &str, gpu: &str) {
    amd_target::set_for(arch, gpu);
}

#[cfg(not(test))]
pub(super) fn gfx950_gemm_inventory() -> &'static kernelcaps::Inventory {
    amd_gemm_inventory(amd_target::active().1)
}

/// The tuning cell for the ACTIVE AMD target, e.g. `amd/gfx942/mi300x`.
///
/// A CONSTANT here (`tunedb::GFX950_CELL`) meant every target read MI350X's cell: a gfx942
/// compile probed a gfx942 build digest, compared it against gfx950's records, found all 3080
/// stale and fell back to the analytical model -- while reporting the mismatch as staleness
/// rather than as "you are reading another GPU's cell". The digest already follows
/// `amd_target::active()`; this makes the cell follow it too, so the two agree.
///
/// The RULE itself is `tunedb::amd_tuning_cell` and not written out here, because the campaign
/// binaries that WRITE records need the same answer this reader looks up — `tunedb-gemv` had it
/// hardcoded to gfx950 and would have published a gfx942 campaign into a cell this function
/// never opens.
pub(super) fn amd_tuning_cell() -> String {
    tunedb::amd_tuning_cell(amd_target::active().0)
}

#[derive(Clone, Debug)]
pub(super) struct AttentionDecisionReport {
    pub(super) hardware: String,
    pub(super) n_cu: u32,
    pub(super) decode_rung: u32,
    pub(super) kv_bucket: &'static str,
    pub(super) shape: String,
    pub(super) compiled_max_nsplit: u32,
    pub(super) compiled_persistent: bool,
    pub(super) selected_nsplit: u32,
    pub(super) selected_algorithm: &'static str,
    pub(super) selected_source: &'static str,
    pub(super) measured_policy: Option<serde_json::Value>,
}

thread_local! {
    pub(super) static ATTENTION_DECISIONS: std::cell::RefCell<Vec<AttentionDecisionReport>> = const {
        std::cell::RefCell::new(Vec::new())
    };
    pub(super) static MOE_ROUTE_POLICIES: std::cell::RefCell<Vec<serde_json::Value>> = const {
        std::cell::RefCell::new(Vec::new())
    };
    pub(super) static GEMM_POLICIES: std::cell::RefCell<Vec<serde_json::Value>> = const {
        std::cell::RefCell::new(Vec::new())
    };
}

pub(super) fn clear_attention_decisions() {
    ATTENTION_DECISIONS.with(|d| d.borrow_mut().clear());
    MOE_ROUTE_POLICIES.with(|d| d.borrow_mut().clear());
    GEMM_POLICIES.with(|d| d.borrow_mut().clear());
}

pub(super) fn attention_decisions() -> Vec<AttentionDecisionReport> {
    ATTENTION_DECISIONS.with(|d| d.borrow().clone())
}

pub fn measured_policy_requests() -> Vec<serde_json::Value> {
    let mut requests = std::collections::BTreeMap::new();
    for decision in attention_decisions() {
        if let Some(request) = decision.measured_policy {
            let bytes = serde_json::to_vec(&request).expect("measured policy request");
            requests.insert(plow_asset::decode_objects::image_sha256(&bytes), request);
        }
    }
    MOE_ROUTE_POLICIES.with(|policies| {
        for request in policies.borrow().iter() {
            let bytes = serde_json::to_vec(request).expect("measured MoE policy request");
            requests.insert(
                plow_asset::decode_objects::image_sha256(&bytes),
                request.clone(),
            );
        }
    });
    GEMM_POLICIES.with(|policies| {
        for request in policies.borrow().iter() {
            let bytes = serde_json::to_vec(request).expect("measured GEMM policy request");
            requests.insert(
                plow_asset::decode_objects::image_sha256(&bytes),
                request.clone(),
            );
        }
    });
    requests.into_values().collect()
}

pub fn mla_layout_requests(
    model: &packet::devbuild::Model,
) -> Result<Vec<(usize, serde_json::Value)>, String> {
    let mut requests = Vec::new();
    for (program, p) in model.progs.iter().enumerate() {
        for (index, producer) in p.insts.iter().enumerate() {
            if producer.op == DevOp::MlaBmmFp8 as u16 && producer.i[5] == 1024 {
                let prior = index
                    .checked_sub(1)
                    .and_then(|i| p.insts.get(i))
                    .ok_or("strided WV consumer has no padded producer")?;
                if prior.op != DevOp::FlashMerge as u16
                    || prior.i[4] != 1024
                    || prior.t[0] != producer.t[1]
                {
                    return Err("strided WV consumer has no matching padded producer".into());
                }
            }
            if producer.op != DevOp::FlashMerge as u16 || producer.i[4] != 1024 {
                continue;
            }
            let consumer = p
                .insts
                .get(index + 1)
                .ok_or("padded MLA output has no consumer")?;
            let capacity = model
                .tensors
                .get(producer.t[0] as usize)
                .ok_or("padded MLA output handle is absent")?
                .bytes;
            let request = plow_asset::certificates::mla_layout_obligation(
                index,
                &producer.pack(),
                &consumer.pack(),
                capacity,
            )?;
            requests.push((program, request));
        }
    }
    Ok(requests)
}

/// Exact-cell attention selection. This is compile-time packet policy, not an
/// online tuner: only qualified records for this arch/CU/rung/KV bucket and
/// operator geometry can replace the fixed fallback.
/// Grouped-MoE decode route for one exact geometry, from qualified measurements
/// of BOTH routes only. The standalone pair is charged the measured segment
/// handoff; missing or stale evidence keeps the interpreter route.
pub(crate) fn select_amd_moe_decode_route(
    n_cu: u32,
    decode_rung: u32,
    topk: u32,
    hidden: u32,
    inter_local: u32,
    experts: u32,
    weight_enc: &str,
) -> tunedb::MoeDecodeSelection {
    let hardware = amd_tuning_cell();
    let records = emit_config::active()
        .tunedb_root()
        .and_then(|root| {
            tunedb::TuneStore::new(std::path::PathBuf::from(root))
                .load_moe_decode(&hardware)
                .ok()
        })
        .unwrap_or_default();
    let cell = tunedb::MoeDecodeCell {
        hardware,
        n_cu,
        decode_rung,
        topk,
        hidden,
        inter_local,
        experts,
        weight_enc: weight_enc.into(),
    };
    #[cfg(test)]
    let want = tunedb::Digests {
        execution: None,
        implementation: "test-unprobed".into(),
        interpreter: "test-unprobed".into(),
        toolchain: "test-unprobed".into(),
        oracle: tunedb::MOE_DECODE_ORACLE.into(),
    };
    #[cfg(not(test))]
    let want = tunedb::Digests {
        execution: None,
        implementation: gfx950_gemm_inventory().build().label(),
        interpreter: gfx950_gemm_inventory().build().label(),
        toolchain: gfx950_gemm_inventory().build().toolchain.clone(),
        oracle: tunedb::MOE_DECODE_ORACLE.into(),
    };
    let selected = tunedb::select_moe_decode_route(
        &records,
        &cell,
        &want,
        tunedb::GFX950_SEGMENT_HANDOFF_NS,
        tunedb::MIN_GAIN_FRACTION,
    );
    if let Some(request) = tunedb::moe_decode::policy_witness(
        &records,
        &cell,
        &want,
        tunedb::GFX950_SEGMENT_HANDOFF_NS,
        tunedb::MIN_GAIN_FRACTION,
        selected,
    ) {
        MOE_ROUTE_POLICIES.with(|policies| policies.borrow_mut().push(request));
    }
    if selected.source == tunedb::MoeDecodeSource::Qualified {
        eprintln!(
            "  grouped-MoE decode route: {} -> {:?} (projected {:+.2} us/layer after handoff)",
            cell.key(),
            selected.route,
            selected.projected_gain_ns / 1000.0
        );
    } else if !records.is_empty() {
        // Same shape as the GEMM tuner's STALE report: records exist, none serve this cell.
        let same_cell = records.iter().filter(|r| r.cell == cell).count();
        let stale: Vec<String> = records
            .iter()
            .filter(|r| r.cell == cell)
            .map(|r| format!("{:?}:{}", r.route, r.digests.stale_against(&want).join("+")))
            .collect();
        eprintln!(
            "  grouped-MoE decode route: {} record(s), {} for cell {}, none usable (stale fields per route: {:?}; want {}/{}/{}) -- interpreter route kept",
            records.len(),
            same_cell,
            cell.key(),
            stale,
            want.implementation,
            want.toolchain,
            want.oracle
        );
    }
    selected
}

pub(super) fn select_amd_attention(
    n_cu: u32,
    decode_rung: u32,
    kv_len: u32,
    shape: String,
    max_nsplit: u32,
    fallback_nsplit: u32,
) -> tunedb::AttentionSelection {
    let fallback = || tunedb::AttentionSelection {
        algorithm: tunedb::AttentionAlgorithm::SplitReduce,
        nsplit: fallback_nsplit.clamp(1, max_nsplit.max(1)),
        source: tunedb::AttentionSource::FixedFallback,
    };
    let hardware = amd_tuning_cell();
    let records = emit_config::active()
        .tunedb_root()
        .and_then(|root| {
            tunedb::TuneStore::new(std::path::PathBuf::from(root))
                .load_attention(&hardware)
                .ok()
        })
        .unwrap_or_default();
    #[cfg(test)]
    let want = tunedb::Digests {
        execution: None,
        implementation: "test-unprobed".into(),
        interpreter: "test-unprobed".into(),
        toolchain: "test-unprobed".into(),
        oracle: tunedb::ATTENTION_ORACLE.into(),
    };
    #[cfg(not(test))]
    let want = tunedb::Digests {
        execution: None,
        implementation: gfx950_gemm_inventory().build().label(),
        interpreter: gfx950_gemm_inventory().build().label(),
        toolchain: gfx950_gemm_inventory().build().toolchain.clone(),
        oracle: tunedb::ATTENTION_ORACLE.into(),
    };
    let cell = tunedb::AttentionCell {
        hardware,
        n_cu,
        decode_rung,
        kv_bucket: tunedb::KvBucket::of(kv_len),
        shape,
    };
    let selected = if records.is_empty() {
        fallback()
    } else {
        tunedb::select_attention(
            &records,
            &cell,
            &want,
            tunedb::AttentionCapabilities {
                max_nsplit,
                // No distinct persistent-attention body is compiled in the AMD
                // interpreter today. A record requesting one stays ineligible.
                persistent: false,
            },
            fallback_nsplit,
        )
    };
    if selected.source == tunedb::AttentionSource::Qualified {
        eprintln!(
            "  attention tuned: {} -> {:?}/ns{}",
            cell.key(),
            selected.algorithm,
            selected.nsplit
        );
    }
    ATTENTION_DECISIONS.with(|d| {
        d.borrow_mut().push(AttentionDecisionReport {
            hardware: cell.hardware.clone(),
            n_cu,
            decode_rung,
            kv_bucket: cell.kv_bucket.label(),
            shape: cell.shape.clone(),
            compiled_max_nsplit: max_nsplit,
            compiled_persistent: false,
            selected_nsplit: selected.nsplit,
            selected_algorithm: match selected.algorithm {
                tunedb::AttentionAlgorithm::SplitReduce => "split_reduce",
                tunedb::AttentionAlgorithm::Persistent => "persistent",
            },
            selected_source: match selected.source {
                tunedb::AttentionSource::FixedFallback => "fixed_fallback",
                tunedb::AttentionSource::Qualified => "qualified",
            },
            measured_policy: tunedb::attention::policy_witness(
                &records,
                &cell,
                &want,
                tunedb::AttentionCapabilities {
                    max_nsplit,
                    persistent: false,
                },
                selected,
            ),
        });
    });
    selected
}

/// The prefill GEMM inventory for `isa`, probed once per ISA.
///
/// Memoised per level rather than once globally: the rungs carry their ISA and `runs_on` demands
/// an exact match, so one shared inventory means whichever target ran first decides what every
/// other target is allowed to select.
#[cfg(not(test))]
pub(super) fn amd_gemm_inventory(isa: hwspec::IsaLevel) -> &'static kernelcaps::Inventory {
    use std::sync::OnceLock;
    static CDNA3: OnceLock<kernelcaps::Inventory> = OnceLock::new();
    static CDNA4: OnceLock<kernelcaps::Inventory> = OnceLock::new();
    static RDNA4: OnceLock<kernelcaps::Inventory> = OnceLock::new();
    let cell = match isa {
        hwspec::IsaLevel::Gfx942 => &CDNA3,
        hwspec::IsaLevel::Gfx1201 => &RDNA4,
        _ => &CDNA4,
    };
    cell.get_or_init(|| {
        let root = kernelcaps::source_root();
        match kernelcaps::dense_gemm_inventory(&root, isa) {
            Ok(inv) => inv,
            Err(e) => {
                eprintln!(
                    "warning: cannot probe {} kernel inventory ({e}); \
                     using analytical fallback (known tile constants)",
                    isa.arch_flag()
                );
                amd_analytical_inventory(isa)
            }
        }
    })
}

/// Every gfx950 prefill GEMM rung, in each of the three weight encodings, exactly as a probe
/// of `runtime/amd/op_gemm.h` would report it: `(bf16, fp8, mxfp4, BM, BN, BK)`.
///
/// ONE table, because there were two identical copies of the three-tile version — the
/// analytical fallback and the test fixture — and a rung added to one and not the other gives
/// a compiler that selects differently under test than in production. That is the same class
/// of drift `kernelcaps` exists to prevent; it just happened to be inside this file.
///
/// These are compile-time constants in the interpreter object and change only with an
/// intentional edit to `op_gemm.h`.
pub(super) const GFX950_RUNGS: [(DevOp, DevOp, DevOp, i64, i64, i64); 5] = [
    (DevOp::Gemm, DevOp::GemmFp8, DevOp::GemmMxfp4, 256, 256, 64),
    (
        DevOp::GemmMed,
        DevOp::GemmMedFp8,
        DevOp::GemmMedMxfp4,
        128,
        128,
        64,
    ),
    (
        DevOp::GemmSmall,
        DevOp::GemmSmallFp8,
        DevOp::GemmSmallMxfp4,
        64,
        128,
        64,
    ),
    (
        DevOp::GemmWide,
        DevOp::GemmWideFp8,
        DevOp::GemmWideMxfp4,
        128,
        256,
        64,
    ),
    (
        DevOp::GemmC5,
        DevOp::GemmC5Fp8,
        DevOp::GemmC5Mxfp4,
        192,
        256,
        64,
    ),
];

/// The (BM, BN) a tiled prefill GEMM opcode actually runs, and the half-bytes one weight
/// element costs in its encoding.
///
/// Derived from [`GFX950_RUNGS`] for the same reason [`gemm_family_ops`] is: a hand-listed
/// copy is what went stale when the 128x256/192x256 rungs landed. Half-bytes rather than
/// bytes so mxfp4 (4 bits) is an integer — the dispatch audit's cost ordering must be exact
/// integer arithmetic or two emits of one blob stop being byte-identical.
///
/// `i7` is the instruction's seventh immediate, read ONLY to honour [`GEMM_WIDE_C8_TAG`]:
/// a `GemmWide` carrying it is the gfx950 128x384x64 body, not the 128x256 the table names.
/// `arm_of` in `crates/devgen/src/manifest.rs` already decodes the same tag into an arm
/// variant; the two must not disagree.
///
/// `None` for every opcode whose tile is NOT a compile-time constant this compiler chose:
/// the GLU-fused GEMMs take their tile from `GM_BM`/`GM_BN`, which are `-D` defines of the
/// object (192 or 256 depending on the build), and the grouped-MoE ops carry no token count
/// in the packet at all. Reporting a guessed tile for those would put a fabricated occupancy
/// in the manifest, which is worse than reporting none.
pub(crate) fn gemm_tile_of(op: DevOp, i7: u32) -> Option<(u32, u32, u32)> {
    if op == DevOp::GemmWide && i7 == packet::dev::GEMM_WIDE_C8_TAG {
        return Some((128, 384, 4));
    }
    GFX950_RUNGS.iter().find_map(|&(bf16, fp8, mx, bm, bn, _)| {
        let half_bytes = if op == bf16 {
            4
        } else if op == fp8 {
            2
        } else if op == mx {
            1
        } else {
            return None;
        };
        Some((bm as u32, bn as u32, half_bytes))
    })
}

/// Every opcode [`pick_tile`] can answer with, in any encoding — the set a test asks "is this a
/// tiled prefill GEMM?" about.
///
/// Derived from [`GFX950_RUNGS`] rather than hand-listed, because a hand-listed copy is exactly
/// what went stale when the two 128x256/192x256 rungs landed: a gate naming only
/// `Gemm`/`GemmMed`/`GemmSmall` silently stopped matching the shapes the selector had started
/// choosing for. Add a rung to the table and every caller here follows.
#[allow(dead_code)] // read by the emitter TESTS; production code names its rung directly
pub(crate) fn gemm_family_ops() -> Vec<u16> {
    GFX950_RUNGS
        .iter()
        .flat_map(|&(b, f, m, ..)| [b as u16, f as u16, m as u16])
        .collect()
}

/// [`GFX950_RUNGS`] as `KernelSpec`s, tagged with the encoding each serves and the ISA they are
/// being offered for.
///
/// The `mma_dtype` for mxfp4 is bf16 and not fp4: the fp4 prefill GEMM is w4a16 and dequantizes
/// in the B-fetch, so the matrix instruction it issues is the ordinary bf16 MFMA. Mirrors
/// `kernelcaps::targets::GFX950_QUANT_OBJECTS`, which is what the real probe uses.
///
/// The tag is load-bearing, not decoration: `KernelSpec::runs_on` requires the kernel's ISA to
/// EQUAL the target fingerprint's, so a rung tagged Gfx950 is invisible to an MI300X target and
/// `select_kernel` fails with "no rung" rather than picking badly. That is the correct behaviour
/// for a kernel that genuinely does not exist on the part -- and the wrong one here, where the
/// same `op_gemm.h` builds for both.
pub(super) fn amd_rung_specs(
    build_label: &str,
    isa: hwspec::IsaLevel,
) -> Vec<kernelcaps::KernelSpec> {
    use hwspec::MmaDtype;
    use kernelcaps::{KernelSpec, QuantScheme};
    let mut out = Vec::with_capacity(GFX950_RUNGS.len() * 3);
    for (bf16, fp8, mx, bm, bn, bk) in GFX950_RUNGS {
        // The SATURATING rung is the one rung whose geometry is a `-D` of the object rather
        // than a header constant, so it is the one that differs per part: CDNA3's 64 KiB
        // workgroup cannot hold 256x256x64 (73,728 B single-buffered), and the object is
        // therefore built GM_BM=192 GM_BN=256. Naming gfx950's 256x256 here handed gfx942 an
        // inventory whose top rung does not fit the part, and the store disagreed with it —
        // a timing filed against the real 192x256x64 `Gemm` selected a tile this table said
        // was 256 wide. `hwspec` already declares the per-ISA answer; take it from there
        // rather than restating it, which is the drift `kernelcaps` exists to prevent.
        let (bm, bn, bk) = match (bf16, isa.geometry()) {
            (DevOp::Gemm, Some(g)) => (
                g.gemm_tile.bm as i64,
                g.gemm_tile.bn as i64,
                g.gemm_tile.bk as i64,
            ),
            _ => (bm, bn, bk),
        };
        for (op, quant, mma) in [
            (bf16, QuantScheme::None, MmaDtype::Bf16),
            (fp8, QuantScheme::W8A8, MmaDtype::Fp8),
            (mx, QuantScheme::Mxfp4, MmaDtype::Bf16),
        ] {
            let body = format!("{}:{}@{build_label}", isa.arch_flag(), op.c_name());
            out.push(KernelSpec::gemm_tile(op, isa, bm, bn, bk, &body).with_quant(quant, mma));
        }
    }
    out
}

/// Analytical fallback inventory for `isa`, used when the probe cannot run (no hipcc).
pub(super) fn amd_analytical_inventory(isa: hwspec::IsaLevel) -> kernelcaps::Inventory {
    let build = kernelcaps::BuildId::new(
        isa,
        ["PLOW_BUCKET_DECODE=0".to_string()],
        "analytical-fallback",
        "analytical-fallback",
    );
    let specs = amd_rung_specs(&build.label(), isa);
    kernelcaps::Inventory::probed(build, specs)
}

/// Test fixture standing in for a probe.
///
/// This is a test *input*, not shipped data: it never reaches a compiled
/// artifact, and production has no path to it. It exists so the tile-selection
/// regression tests can run on a machine without ROCm, which is the only reason
/// the real probe is unavailable here.
#[cfg(test)]
pub(super) fn gfx950_gemm_inventory() -> &'static kernelcaps::Inventory {
    amd_gemm_inventory(amd_target::active().1)
}

#[cfg(test)]
pub(super) fn amd_gemm_inventory(isa: hwspec::IsaLevel) -> &'static kernelcaps::Inventory {
    use std::sync::OnceLock;
    static CDNA3: OnceLock<kernelcaps::Inventory> = OnceLock::new();
    static CDNA4: OnceLock<kernelcaps::Inventory> = OnceLock::new();
    static RDNA4: OnceLock<kernelcaps::Inventory> = OnceLock::new();
    let cell = match isa {
        hwspec::IsaLevel::Gfx942 => &CDNA3,
        hwspec::IsaLevel::Gfx1201 => &RDNA4,
        _ => &CDNA4,
    };
    cell.get_or_init(|| {
        let build = kernelcaps::BuildId::new(
            isa,
            ["PLOW_BUCKET_PREFILL=1".to_string()],
            "test-fixture",
            "test-fixture",
        );
        let specs = amd_rung_specs(&build.label(), isa);
        kernelcaps::Inventory::probed(build, specs)
    })
}

pub(super) fn tiles(m: u32, n: u32) -> u32 {
    m.div_ceil(BM) * n.div_ceil(BN)
}

/// Every tensor the model touches. Prefill and decode SHARE this table: the KV cache is
/// written by prefill and appended to by decode, and the 57 GiB of weights is not getting
/// loaded twice.
#[allow(dead_code)]
/// Span-mode decode rows are declared only for FP8-KV packets; other KV formats refuse the knob.
pub(super) fn span_verify_on(fp8_kv: bool) -> bool {
    let on = emit_config::active().span_verify;
    assert!(!on || fp8_kv, "PLOW_EMIT_SPAN_VERIFY needs PLOW_FP8_KV");
    on
}
