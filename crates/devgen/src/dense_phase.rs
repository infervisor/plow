use crate::*;

/// Which program `emit_phase` is building. This used to be a `decode: bool`, which conflated two
/// INDEPENDENT axes — and the whole point of the enum is to pull them apart:
///
///   * **shape** — one query row, KV *append* + ring mask, decode's nsplit. (`decode_shape`)
///   * **kernel family** — the GEMV opcodes and the fusions that only exist because of them
///     (fold / fuse_norm / gfuse / fuse_qkv / glu_fused), plus flash-DECODE attention. (`gemv`)
///
/// `Decode` is (shape, gemv) = (true, true) and `Prefill` is (false, false) — the only two
/// combinations that existed before — so both stay BYTE-IDENTICAL to the pre-enum emitter.
/// `DecodeTiled` is the new third corner: (true, false), a decode-shaped step built from prefill
/// kernels. See the design notes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Prefill,
    Decode,
    RowDecode,
    /// Decode shape, prefill kernels: tiled GEMM + FlashPrefill at one query row. Targets long
    /// context, where GEMV does not scale with batch (its split is over N, not M) and FlashDecode
    /// caps at n_cu. **Requires prefill opcodes in the interpreter** — the sm_120 build traps on
    /// FlashPrefill(11)/GemmSmall(14)/GemmMed(15)/GemmGlu(20), so this mode is AMD-only today.
    DecodeTiled,
}

impl Mode {
    /// One query row, KV append + ring mask, decode's nsplit and one-shot all-reduce.
    pub(super) fn decode_shape(self) -> bool {
        matches!(self, Mode::Decode | Mode::DecodeTiled | Mode::RowDecode)
    }
    /// The GEMV opcode family and every fusion that exists only to serve it, plus flash-decode.
    pub(super) fn gemv(self) -> bool {
        matches!(self, Mode::Decode | Mode::RowDecode)
    }
}

/// Split router is DEFAULT-ON: the 128-expert score GEMV runs on 16 CTAs (8 experts/CTA)
/// instead of serializing on one CTA. The fused single-CTA path is the escape hatch.
pub(super) fn gemma_moe_router_split_enabled() -> bool {
    !emit_config::active().gemma_moe_router_fused
}

/// `nrow` = decode batch B: the score work space is the (row, expert) PAIR space, so B rows
/// scale the useful CTA count (16 CTAs at B=1/E=128, capped at n_cu from B=12 up).
pub(super) fn gemma_moe_router_split_plan(
    n_cu: u32,
    n_exp: u32,
    nrow: u32,
) -> Option<(u32, DevOp)> {
    if !gemma_moe_router_split_enabled() {
        return None;
    }
    let max_useful = (nrow * n_exp).div_ceil(8).max(1).min(n_cu.max(1));
    let blocks = emit_config::active()
        .gemma_moe_router_blocks
        .unwrap_or(max_useful)
        .clamp(1, max_useful);
    Some((blocks, DevOp::MoeRouterGemmaScoreFast))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_gemma_moe_router(
    b: &mut Builder,
    dep: u32,
    table: u32,
    resid: u32,
    proj: u32,
    scale: u32,
    pes: u32,
    score: u32,
    hidden: u32,
    n_exp: u32,
    top_k: u32,
    root: f32,
    eps: f32,
    split_plan: Option<(u32, DevOp)>,
    nrow: u32,
) -> u32 {
    // BATCH B>1: the batch row count rides a spare immediate, emitted ONLY when B>1 so the
    // B=1 instruction bytes are untouched (the kernels read 0 as "one row").
    let nb = if nrow > 1 { nrow } else { 0 };
    if let Some((blocks, score_op)) = split_plan {
        assert_ne!(
            score, TENSOR_NONE,
            "split Gemma router requires f32 score scratch"
        );
        let c_score = b.emit(score_op, (0..blocks).collect(), &[dep], |d| {
            d.t[0] = score;
            d.t[1] = resid;
            d.t[2] = proj;
            d.t[3] = scale;
            d.i[0] = hidden;
            d.i[1] = n_exp;
            d.i[2] = nb;
            d.f[0] = root;
            d.f[1] = eps;
        });
        // top-k is serial per row; give it one CTA per row so B rows run concurrently.
        let topk_cus: Vec<u32> = (0..nrow.max(1)).collect();
        b.emit(DevOp::MoeRouterGemmaTopk, topk_cus, &[c_score], |d| {
            d.t[0] = table;
            d.t[1] = score;
            d.t[2] = pes;
            d.i[1] = n_exp;
            d.i[2] = top_k;
            d.i[3] = nb;
        })
    } else {
        b.emit(DevOp::MoeRouterGemma, vec![0], &[dep], |d| {
            d.t[0] = table;
            d.t[1] = resid;
            d.t[2] = proj;
            d.t[3] = scale;
            d.t[4] = pes;
            d.i[0] = hidden;
            d.i[1] = n_exp;
            d.i[2] = top_k;
            d.i[3] = nb;
            d.f[0] = root;
            d.f[1] = eps;
        })
    }
}

/// Emit one phase. `t == 1 && decode` is the decode step; otherwise a prefill bucket.
pub(super) fn emit_phase(
    b: &mut Builder,
    c: &Cfg,
    ls: &[f32],
    n: &Tn,
    t: u32,
    ctx: u32,
    mode: Mode,
    n_cu: u32,
    kv_rows: &mut Vec<u32>,
    fp8: bool,
    w8a8: bool,
    fp8_kv: bool,
    fp8_kv_full: bool,
    block: std::ops::Range<usize>,
    block_mode: bool,
    // Target is AMD (gfx950). Only the prefill lm_head arm reads it — see `pf_gemv_head`.
    amd: bool,
    // Shared GEN_TMAP_BF16 mint registry (see TmapMint). Inert unless PLOW_TMA_GEMM=1.
    tmaps: &std::cell::RefCell<TmapMint>,
    // Heterogeneous prefill lane collector (Apple SoC row split); `None` for decode.
    hetero: Option<&std::cell::RefCell<hetero::ProgCollector>>,
    channel: Option<&std::cell::RefCell<Vec<plow_asset::hetero_channel::Span>>>,
) {
    // The two axes the old `decode` bool used to carry at once. Every former use site below is
    // now one or the other: `decode` for shape, `gemv_family` for kernel family. (Not `gemv` —
    // the `hn_dep` closure below already binds a `gemv: u32` parameter that would shadow it.)
    let decode = mode.decode_shape();
    let row_decode = mode == Mode::RowDecode;
    let input_decode = decode && !row_decode;
    let gemv_family = mode.gemv();
    let fp8_lt_decode = gemv_family && fp8 && emit_config::active().decode_cublaslt_at(t);
    // The mixed AMD object has one GEMM tile, shared with its four-wave attention body.
    // MXFP4 dense decode (PLOW_MXFP4=1): q/k/v/o/down through GemvMxfp4 (91), gate|up through
    // GemvGluMxfp4 (92). Exclusive with the fp8 axis.
    let mx4 = emit_config::active().mxfp4;
    // MXFP4 dense PREFILL: the tiled projections and the fused gate|up GLU take the fp4 rungs, so
    // the bf16 twins are dead and `declare()` stops emitting them (see `wproj`).
    let mx4_pf = mx4_prefill_on();
    let affine_q4 = emit_config::active().affine_q4;
    // A decode LADDER makes every rung — the one-row rung included — address the KV cache per
    // sequence out of `pos[]`. See the two `i[6] = n_batch_kv` sites below for why.
    let seq_rows = emit_config::active().decode_ladder_on();
    // Fused w8a8 activation quant (PLOW_FUSE_QUANT=0 opts out): the two hidden-width
    let all = b.all();
    // TENSOR-PARALLEL local shards. For tp==1 these equal the full dims,
    // so the whole emit is byte-identical to the pre-TP path; for tp>1 (decode only) every head-,
    // intermediate- and vocab-dimensioned op runs 1/N wide, and o_proj/down get an XReduce.
    let tp = c.tp;
    let heads = c.heads / tp; // this rank's q-heads
                              // inter_l is per-layer (E2B doubles the dense MLP on trailing KV-shared layers); defined inside
                              // the layer loop below as `c.inter_for_layer(l) / tp`.
    let vocab_l = c.out_vocab(); // lm_head REPLICATED under TP (Phase 2); see declare() note above
    let mut xgate: u32 = 0; // xctr gate-id allocator for XReduce (unique per collective)
                            // XReduce runs on a REDUCED CU set (F-lever). The all-reduce is a
                            // tiny memory-bound sum over the H-vector, but EVERY participating workgroup takes a SYSTEM-scope
                            // acquire (a full L2 invalidate) per collective — 2L=120 collectives/token at 31B. Fewer CUs =>
                            // fewer redundant system-acquires and less cross-XCD invalidation, at no bandwidth cost (H=5376
                            // saturates on a handful of workgroups). Default keeps `all` (byte-identical to Phase-2); set
                            // PLOW_XR_CUS=k to cap it (measured lever for the TP=8 NUMA-crossing all-reduce). tp==1 unused.
                            //
                            // The default is 32, NOT n_cu. Measured on MI355X (Gemma-4 31B bf16, ctx 1024, TP4):
                            //   blocks    16     32     64    128    256(=n_cu)
                            //   us/coll  0.575  0.565  0.563  0.636  0.717
                            // and end-to-end the win is LARGER than the microbench, because the collateral is the
                            // L2 the surrounding GEMV wanted: 11.74 ms/token at 256 vs 10.93 at 32, a 6.9% token-level
                            // win. At 256 blocks a token pays 120 collectives x 256 workgroups = 30,720 system-scope
                            // L2 invalidates. H=5376 saturates on a handful of workgroups, so the extra 224 buy no
                            // bandwidth and cost the cache.
                            //
                            // Bit-identical to the old default: each element's sum still runs over the same N peer
                            // slots in the same order; only the element->workgroup partition changes.
    let xr_cus: Vec<u32> = {
        let k = emit_config::active().xr_cus.unwrap_or(32).clamp(1, n_cu);
        (0..k).collect()
    };
    // TP prefill: the all-reduce partials are [T, hidden], not decode's
    // [1, hidden], so the XReduce reduces `xr_elems = t*hidden` elements. The two peer-scratch
    // partial slots (og_tp/dg_tp, §7a) must not overlap: partial_A occupies [0, rows_max*hidden*2),
    // partial_B starts at `slot_b = rows_max*hidden*2`. rows_max = the largest chunk (= og_tp's
    // declared row count in declare()), so the slot is IDENTICAL across every prefill bucket AND
    // the decode program — the host binds dg_tp at that one fixed offset for all of them. For
    // decode t==1 so xr_elems==hidden and the layout is a superset of the old decode path.
    let rows_max = chunk_rows(c, ctx);
    let xr_elems = t * c.hidden;
    let slot_b = rows_max * c.hidden * BF16 as u32;
    let rows: Vec<u32> = (0..t.min(n_cu).max(1)).collect();
    // Elementwise ops sized to their ACTUAL work, not handed the whole machine.
    //
    // A decode residual is 5376 elements. On 256 CUs that is 21 elements each -- the op is
    // pure gate overhead, and all 256 workgroups still have to be counted into the barrier.
    // One workgroup (512 threads x 8) covers it. Fewer participants, cheaper gate, less
    // counter contention.
    //
    // `rows` is the ONLY parallel axis these ops have, so at decode (t == 1) NormResidualNorm
    // runs on ONE workgroup 120 times per token, 0.71 ms with 255 CUs idle. A feature axis was
    // added to it and MEASURED, and it loses by a wide margin at every k -- the two extra
    // counter-gated packets it needs cost more than the whole op. The numbers, the mechanism,
    // and why knob-contract 7a's "a gate is <=0.64 us" does not apply to a SERIAL split are
    // recorded above d_norm_residual_norm in runtime/amd/op_norm.h. Read that before widening
    // this. At decode batch B the row axis already gives it B workgroups for free.
    let elem = |n: u32| -> Vec<u32> { (0..n.div_ceil(512 * 8).max(1).min(n_cu)).collect() };
    // HETEROGENEOUS PREFILL ROW SPLIT (hetero.rs). The GPU packet keeps rows [0, tg) of every
    // projection/norm/residual; the ANE/CPU lanes take the rest concurrently, joined by host
    // segments (`Builder::host_join`). Dense, single-GPU, bf16-activation prefill only.
    let split = hetero
        .and_then(|_| hetero::RowSplit::from_env())
        // E-series (per-layer inputs, KV sharing) is not in the ANE lane's layer graph yet.
        .filter(|_| {
            !gemv_family
                && tp == 1
                && !c.moe
                && !block_mode
                && !w8a8
                && (!mx4 || mx4_pf)
                && c.ple == 0
                && c.kv_shared == 0
        });
    let tg = split.map_or(t, |s| s.rows(t).0);
    let rows_g: Vec<u32> = (0..tg.min(n_cu).max(1)).collect();
    let hj = split.is_some();
    let rec = |ctr: u32| {
        if hj {
            hetero.unwrap().borrow_mut().split_op(ctr);
        }
    };
    let join = || {
        if hj {
            hetero.unwrap().borrow_mut().flush();
        }
    };
    let (ns, fused_epilogue) = dense_flash_split(
        gemv_family,
        emit_config::active().packed_prefill_on(),
        n_cu,
        heads,
        t,
    );
    let fused = fused_epilogue;

    let escale = c.emb_scale;
    let emit_frame = |b: &mut Builder, f: &FrameEmbed| {
        assert!(escale == 1.0, "a frame embedding has its own divisor");
        b.emit(DevOp::EmbedFrameBf16, rows.clone(), &[], |d| {
            let codes = if input_decode {
                n.frame_dcodes
            } else {
                n.frame_codes
            };
            // Maya 2: every decode row is a frame (token row dropped); prefill frame rows are the
            // reference's, marked by their token.
            let norm = if f.norm.is_some() { 2 } else { 0 };
            let (lo, frame_rows, mode) = match (f.decode_only, input_decode) {
                (false, _) => (f.lo, f.rows, 0),
                (true, false) => (f.lo, f.rows, 1 | norm),
                (true, true) => (0, c.vocab, 1 | norm),
            };
            d.t[..6].copy_from_slice(&[n.x, n.emb, n.ids, n.frame_cb, codes, n.frame_norm]);
            d.i[..8].copy_from_slice(&[
                t,
                c.hidden,
                c.vocab,
                f.codebooks,
                f.cb_size,
                lo,
                frame_rows,
                mode,
            ]);
            d.f[0] = f.div;
            d.f[1] = f.norm.as_ref().map_or(0.0, |&(_, eps)| eps);
        })
    };
    // Block mode: no token embedding — `act.x` is uploaded by the harness (the
    // residual-stream input), so Embed would overwrite it. The first in-block
    // layer's RmsNorm reads `act.x` directly (its dep is `&[]`; see below).
    let mut dep = if block_mode {
        0u32
    } else if !input_decode && c.encoder_overlay_rows > 0 {
        // A frame-embedding prompt embeds its frame rows first; their overlay index keeps them.
        let frame: Vec<u32> = c.frame.iter().map(|f| emit_frame(b, f)).collect();
        b.emit(DevOp::EmbedOverlayBf16, rows.clone(), &frame, |d| {
            d.t[..5].copy_from_slice(&[
                n.x,
                n.emb,
                n.ids,
                n.encoder_overlay,
                n.encoder_overlay_index,
            ]);
            d.i[..4].copy_from_slice(&[t, c.hidden, c.vocab, c.encoder_overlay_rows]);
        })
    } else if let Some(f) = &c.frame {
        emit_frame(b, f)
    } else if decode && c.speech_pos_rows > 0 {
        b.emit(DevOp::EmbedPosBf16, rows.clone(), &[], |d| {
            d.t[..6].copy_from_slice(&[n.x, n.emb, n.ids, n.speech_pos, n.pos, n.pos_base]);
            d.i[..4].copy_from_slice(&[t, c.hidden, c.vocab, c.speech_pos_rows]);
        })
    } else {
        b.emit(DevOp::Embed, rows.clone(), &[], |d| {
            d.t[0] = n.x;
            d.t[1] = n.emb;
            d.t[2] = n.ids;
            d.i[0] = t;
            d.i[1] = c.hidden;
            d.i[2] = c.mm_pad;
            d.f[0] = escale;
        })
    };
    // Multimodal soft-token rows replace their embedded rows before anything reads `x` (the
    // E-series per-layer projection reads the merged rows; its token part embeds them as pad).
    if !decode && !block_mode && c.mm_slab_rows > 0 {
        dep = b.emit(DevOp::MmRowsBf16, rows.clone(), &[dep], |d| {
            d.t[..4].copy_from_slice(&[n.x, n.ids, n.mm_table, n.mm_slab]);
            d.i[..4].copy_from_slice(&[t, c.hidden, mm_table_capacity(c), c.mm_slab_rows]);
        });
        if c.mm_spans {
            dep = b.emit(DevOp::MmSpanExtent, rows.clone(), &[dep], |d| {
                d.t[..2].copy_from_slice(&[n.mm_span, n.ids]);
                d.i[0] = t;
            });
        }
    }
    // Gemma-4 E-series PER-LAYER INPUTS (dev_isa.h op 155), once per token for all layers:
    // ple_raw = embed_per_layer[ids] * sqrt(P); ple_pp = x . Wproj^T (the 1/sqrt(H) is dropped:
    // the RMSNorm that follows is scale-invariant); ple = (RMSNorm_P(ple_pp) * gamma + ple_raw) / sqrt(2).
    // Every layer's block then reads its P-column slice of `ple`. Emitted before the hetero
    // join so the CPU lane's rows see it.
    // Block mode uploads act.x only: the per-layer-input prologue needs token ids and the
    // whole-model tables, so the block's layers read `act.ple` as an input (timing only).
    if block_mode {
        for l in block.clone().filter(|&l| c.kv_is_shared(l)) {
            assert!(
                block.contains(&c.kv_source(l)),
                "block {block:?}: KV-shared layer {l} reads layer {}'s cache; start the block at or \
                 before it",
                c.kv_source(l)
            );
        }
    }
    let (c_ple, c_pp) = if c.ple > 0 && !block_mode {
        let lp = c.layers * c.ple;
        let c_pe = b.emit(DevOp::Embed, rows.clone(), &[], |d| {
            d.t[0] = n.ple_raw;
            d.t[1] = n.ple_tab;
            d.t[2] = n.ids;
            d.i[0] = t;
            d.i[1] = lp;
            d.i[2] = c.mm_pad;
            // HF casts the scale to the weight dtype (bf16) before multiplying.
            d.f[0] = crate::config::bf16_round((c.ple as f32).sqrt());
        });
        let fill = |d: &mut DevInst| {
            d.t[0] = n.ple_pp;
            d.t[1] = n.x;
            d.t[2] = n.ple_proj;
            d.i[0] = t;
            d.i[1] = lp;
            d.i[2] = c.hidden;
        };
        let c_pp = if gemv_family {
            b.emit(DevOp::Gemv, gemv_wg_cap(all.clone()), &[dep], fill)
        } else {
            let op = pick_tile(t, lp, c.hidden, n_cu, kernelcaps::QuantScheme::None);
            b.emit(op, all.clone(), &[dep], fill)
        };
        let nrows = t * c.layers;
        let c_pn = b.emit(
            DevOp::RmsNorm,
            (0..nrows.min(n_cu).max(1)).collect(),
            &[c_pp],
            |d| {
                d.t[0] = n.ple;
                d.t[1] = n.ple_pp;
                d.t[2] = n.ple_norm;
                d.i[0] = nrows;
                d.i[1] = c.ple;
                d.f[0] = c.eps;
            },
        );
        let c_ple = b.emit(DevOp::Residual, elem(t * lp), &[c_pn, c_pe], |d| {
            d.t[0] = n.ple;
            d.t[1] = n.ple;
            d.t[2] = n.ple_raw;
            d.i[0] = t * lp;
            d.f[0] = std::f32::consts::FRAC_1_SQRT_2;
        });
        (c_ple, Some(c_pp))
    } else {
        (0, None)
    };
    if hj {
        b.host_join();
        join();
    }

    // In decode, every projection is a GEMV (M=1): a 32x32 matrix core would run with 1 of
    // 32 M-lanes live, and the step is bandwidth-bound on the 57 GiB of weights anyway.
    // In DECODE the RMSNorm is folded into the consuming GEMV (norm mode 2: the GEMV computes
    // the row RMS itself, from the x it already staged in LDS). That deletes the RMSNORM
    // packet, its gate, AND its single-CU serialisation -- a decode norm is a row reduction,
    // so exactly ONE workgroup could do it while the other 255 waited on the counter.
    //
    // In PREFILL the norm stays its own packet: it has T rows, so it already parallelises, and
    // folding it into the GEMM (GEMM_NORM) is a measured LOSS -- the A tile is re-fetched once
    // per N-tile, so the per-element norm work gets multiplied by N/BN.
    let eps = c.eps;
    // `w8`/`scale` are the fp8 twin of the bf16 weight `w` and its per-channel dequant scale; they
    // are used ONLY on the decode fp8 path (DevOp::GemvFp8). Prefill and bf16 decode ignore them.
    // `xq`/`ascale_t` are the T8 w8a8 fp8-quantized activation twin of `a` and its per-row a_scale;
    // they are TENSOR_NONE (and ignored) off the w8a8 path. On the w8a8 path the caller has already
    // emitted the shared QuantFp8 (once per activation site) and threaded its id into `deps`.
    // sm_90a TMA prefill GEMM (PLOW_TMA_GEMM=1 emit opt-in; pairs with the cubin's
    // PLOW_NV_TMA_GEMM): mint one GEN_TMAP_BF16 descriptor tensor per (target, rows, K)
    // and thread its handle through the GEMM's spare i6/i7 words (dev_isa.h GEMM doc).
    // `rows` is what the op touches — TMA zero-fills the box tail past globalDim, so a
    // shorter-rows map stays correct for a shorter chunk. Unset (default): packets are
    // byte-identical. Handles come from the SHARED [`TmapMint`] registry, NOT this
    // program's Builder: each program adopts a CLONE of the declared tensor list, so a
    // builder-local tensor_gen would die with the program (measured: n_tensor stayed at
    // the declare()-time count and every map decl vanished from the blob). run_verified
    // folds the registry into the Model after all programs are emitted.
    let tma_gemm = emit_config::active().tma_gemm;
    let tmap = |target: u32, rows: u32, k: u32| -> u32 {
        tmaps.borrow_mut().handle(target, rows, k, false)
    };
    let tmap8 = |target: u32, rows: u32, k: u32| -> u32 {
        tmaps.borrow_mut().handle(target, rows, k, true)
    };
    let tmap_kv = |kt: u32, vt: u32, ring: u32, hd: u32, nkv: u32, box_rows: u32| -> u32 {
        tmaps.borrow_mut().kv_pair(kt, vt, ring, hd, nkv, box_rows)
    };

    let proj = |b: &mut Builder,
                out: u32,
                a: u32,
                w: u32,
                w8: u32,
                scale: u32,
                affine_bias: u32,
                xq: u32,
                ascale_t: u32,
                m: u32,
                nn: u32,
                k: u32,
                gamma: u32,
                cus: Vec<u32>,
                deps: &[u32]|
     -> u32 {
        if affine_q4 {
            assert_eq!(
                gamma, TENSOR_NONE,
                "affine Q4 projections require a separate norm"
            );
            assert!(w8 != TENSOR_NONE && scale != TENSOR_NONE && affine_bias != TENSOR_NONE);
            let op = if gemv_family {
                DevOp::GemvAffineQ4
            } else {
                DevOp::GemmAffineQ4
            };
            return b.emit(op, cus, deps, |d| {
                d.t[0] = out;
                d.t[1] = a;
                d.t[2] = w8;
                d.t[3] = scale;
                d.t[4] = affine_bias;
                d.i[0] = m;
                d.i[1] = nn;
                d.i[2] = k;
            });
        }
        // THE CU BUDGET THIS OP ACTUALLY GETS, not the whole machine.
        //
        // `tile_cost` ranks by `rounds x per-tile cost` with `rounds = ceil(tiles / n_units)`, so
        // `n_units` decides where the "more tiles fill more CUs" term stops paying. Passing the
        // global `n_cu` there was a compiled ceiling in the same shape as `PLOW_GEMV_MM`: q/k/v
        // and gate/up are emitted as CONCURRENT ops over DISJOINT CU sets (`split3`/`split2`
        // below), so an op sized for 304 CUs is then handed 76 or 152 and runs its tiles in two
        // or four rounds instead of one. Measured on Gemma-4-31B/MI300X: gate at T=128 is
        // 168 GemmMed tiles on 152 slices — two rounds of a 128x128 tile where one round of a
        // 128x256 tile moves strictly fewer bytes per CU; k/v at T=512 are 256 GemmSmall tiles
        // on 76 slices, four rounds where GemmWide needs one.
        //
        // ONLY WHERE THE OP IS CU-STARVED AT THE NOMINAL TILE, and that bound is measured, not
        // caution. `rounds = ceil(tiles / n_units)`: once `tiles > n_units` the budget is very
        // nearly a common divisor across every candidate and cancels out of the RANKING, so
        // substituting it there re-decides the shape on ceiling quantization alone. Doing that
        // unconditionally flipped q/k/v at T=2048 from GemmWide to the 192x256 rung — which the
        // byte model prefers (3 rounds x 448 against 4 x 384) and the machine does not: +1.3%
        // TTFT at 2048, +0.2% at 8192, against -5.2% at 128 and -4.7% at 512. Where the op
        // cannot fill even its own share, every viable candidate is single-round, the ranking is
        // per-tile bytes, and the budget is the only honest `n_units`.
        let budget = if tiles(m, nn) <= cus.len() as u32 {
            cus.len() as u32
        } else {
            n_cu
        };
        // A projection without an fp8 twin (a checkpoint's bf16 linear in an fp8 model, e.g. the
        // E-series per-layer input gate/projection) takes the bf16 arms.
        let fp8 = fp8 && w8 != TENSOR_NONE;
        if gemv_family && fp8 && !fp8_lt_decode {
            return b.emit(DevOp::GemvFp8, gemv_wg_cap(cus), deps, |d| {
                d.t[0] = out;
                d.t[1] = a;
                d.t[2] = w8;
                d.t[5] = scale;
                d.i[0] = m;
                d.i[1] = nn;
                d.i[2] = k;
                d.i[4] = 0;
            });
        }
        if gemv_family && mx4 {
            // Op 91 has no norm-fold slot; every caller passes TENSOR_NONE (the norm is a shared
            // packet), so a gamma here would be a silently dropped norm — refuse instead.
            assert_eq!(
                gamma, TENSOR_NONE,
                "mxfp4 GEMV cannot fold a norm (gamma) — emit it as a packet"
            );
            return b.emit(DevOp::GemvMxfp4, gemv_wg_cap(cus), deps, |d| {
                d.t[0] = out;
                d.t[1] = a;
                d.t[2] = w8;
                d.t[3] = scale;
                d.i[0] = m;
                d.i[1] = nn;
                d.i[2] = k;
            });
        }
        // PREFILL at fp4 (`PLOW_MX4_PREFILL`): the same tile rungs one encoding over, w4a16 —
        // bf16 activations against the e2m1 twin and its E8M0 scale rows. Without this arm the
        // bf16 weight stays live for prefill alone and the blob carries both encodings.
        if !gemv_family && mx4_pf {
            assert!(
                w8 != TENSOR_NONE && scale != TENSOR_NONE,
                "mxfp4 prefill GEMM has no fp4 twin for this projection — the bf16 weight it \
                 would fall back to is no longer declared"
            );
            let op = pick_tile(m, nn, k, budget, kernelcaps::QuantScheme::Mxfp4);
            return b.emit(op, cus, deps, |d| {
                d.t[0] = out;
                d.t[1] = a;
                d.t[2] = w8;
                d.t[3] = scale;
                d.i[0] = m;
                d.i[1] = nn;
                d.i[2] = k;
            });
        }
        // PREFILL fp8 tiled GEMM. Two builds share the GEMM_FP8 opcodes; the interp cubin picks the
        // kernel by PLOW_NV_W8A8. T6 w8a16 (default cubin): bf16 activation (t1=a), e4m3 weight (t2)
        // + per-channel dequant scale (t4). T8 w8a8 (PLOW_NV_W8A8 cubin, PLOW_W8A8 emit): BOTH
        // operands e4m3 — t1=xq (per-row-quantized activation), t3=a_scale, t2=w8, t4=w_scale — true
        // mma.sync.m16n8k32.
        //
        // The tile now comes from `pick_tile` ASKED FOR fp8, rather than from mapping the bf16
        // answer onto an fp8 twin afterwards. The old three-arm `match` was §4's bug shape in
        // miniature: its `_` arm sent every unrecognised opcode to `GemmFp8` (256x256), so the
        // two rungs added by the tile-inventory campaign would have silently collapsed to the
        // largest tile on exactly the fp8 shapes they were added for. Asking the selector for
        // the encoding also lets the answer DIFFER from bf16's, which is the point of making
        // precision an input.
        if (!gemv_family || fp8_lt_decode) && fp8 {
            let op = if fp8_lt_decode {
                DevOp::GemmFp8
            } else {
                pick_tile(m, nn, k, budget, kernelcaps::QuantScheme::W8A8)
            };
            // sm_90a TMA (see `tmap` above): w8a8 only — both operands are e4m3 tensors
            // the TMA e4m3 maps can describe. The w8a16 body keeps cp.async (its A is
            // bf16 and its weight is dequanted in-kernel; no TMA arm exists for it).
            // The e4m3 maps use a 128-wide inner box: K = 2112 (26B-A4B down_proj) keeps
            // cp.async, as the live-KV manifest requires.
            let tm8 = (tma_gemm
                && !fp8_lt_decode
                && w8a8
                && k % 128 == 0
                && matches!(op, DevOp::GemmFp8 | DevOp::GemmMedFp8 | DevOp::GemmSmallFp8))
            .then(|| (tmap8(xq, m, k), tmap8(w8, nn, k)));
            return b.emit(op, cus, deps, |d| {
                d.t[0] = out;
                d.t[2] = w8;
                d.t[4] = scale;
                if w8a8 {
                    d.t[1] = xq;
                    d.t[3] = ascale_t;
                } else {
                    d.t[1] = a;
                }
                d.i[0] = m;
                d.i[1] = nn;
                d.i[2] = k;
                d.i[4] = 0;
                if let Some((ma, mb)) = tm8 {
                    d.i[6] = ma;
                    d.i[7] = mb;
                }
            });
        }
        if !gemv_family
            && !fp8
            && !mx4_pf
            && emit_config::active().gemma_gemm_lt
            && amd
            && amd_target::active().1 == hwspec::IsaLevel::Gfx942
            && c.arch == config::Arch::Gemma4
            && c.tp == 1
            && c.hidden == 5376
            && c.inter == 21504
            && n_cu == 304
            && matches!(m, 2048 | 4096 | 8192)
            && matches!(
                (m, nn, k),
                (2048, 5376, 8192 | 21504) | (4096 | 8192, 5376, 8192 | 16384 | 21504)
            )
        {
            let counter = b.emit(DevOp::GemmLtPf, vec![0], deps, |d| {
                d.t[0] = out;
                d.t[1] = a;
                d.t[2] = w;
                d.i[0] = m;
                d.i[1] = nn;
                d.i[2] = k;
                d.i[3] = 3;
            });
            b.isolate(counter);
            return counter;
        }
        let fold = gemv_family && gamma != TENSOR_NONE;
        let op = if gemv_family {
            DevOp::Gemv
        } else {
            pick_tile(m, nn, k, budget, kernelcaps::QuantScheme::None)
        };
        // Only the three plain-tile rungs have the sm_90a TMA arm; Wide/C5 (gfx950) and
        // GLU/fp8 keep i6/i7 zero until their forks land.
        let tm = (tma_gemm && matches!(op, DevOp::Gemm | DevOp::GemmMed | DevOp::GemmSmall))
            .then(|| (tmap(a, m, k), tmap(w, nn, k)));
        b.emit(op, cus, deps, |d| {
            d.t[0] = out;
            d.t[1] = a;
            d.t[2] = w;
            if fold {
                d.t[4] = gamma;
            }
            d.i[0] = m;
            d.i[1] = nn;
            d.i[2] = k;
            d.i[3] = if fold { 2 } else { 0 };
            d.i[4] = 0;
            if let Some((ma, mb)) = tm {
                d.i[6] = ma;
                d.i[7] = mb;
            }
            d.f[0] = eps;
        })
    };

    // T8 w8a8: emit the ONE shared per-row fp8 activation quant (DevOp::QuantFp8) that a group of
    // GEMMs reading the same activation depends on — the linchpin of correctness. A per-proj quant
    // would race (q's quant would overwrite the xq that k/v read); the single shared quant is
    // required, not merely an optimization. `after` is the producer of `src` (the norm/attn output);
    // the returned id is what the consuming GEMMs must wait on. Off the w8a8 path it is inert and
    // returns `after`, so every caller can thread it uniformly. Row-sliced across `rows` blocks.
    let quant = |b: &mut Builder, xq: u32, ascale_t: u32, src: u32, k: u32, after: u32| -> u32 {
        if !w8a8 {
            return after;
        }
        b.emit(DevOp::QuantFp8, rows.clone(), &[after], |d| {
            d.t[0] = xq;
            d.t[1] = src;
            d.t[2] = ascale_t;
            d.i[0] = t;
            d.i[1] = k;
        })
    };
    // T11 QUANT-INTO-NORM (PLOW_QNORM_FUSE=1, prefill w8a8 only): the two hidden-width
    // activation quants that directly follow an RmsNorm (pre-qkv, pre-gate/up) ride the norm
    // packet's registers instead of re-reading the normed row from HBM as a separate
    // QuantFp8 packet (t3=xq, t4=ascale on the RmsNorm — see d_rmsnorm). Deletes a packet +
    // gate + a full activation read per site per layer. PAIRING: needs a cubin whose RMSNORM
    // arm reads t3/t4 (this campaign's); an older cubin ignores them and the GEMMs read a
    // stale xq — same cubin/packet pairing contract as PLOW_W8A8 itself.
    // Two spellings, one fold: PLOW_QNORM_FUSE=1 is the opt-in either backend can take;
    // on AMD the fold is DEFAULT-ON (opt out with PLOW_FUSE_QUANT=0) — that default is the
    // measured Gemma <=4k TTFT win (PR #56) and every gfx942 object since carries the
    // RMSNORM t3/t4 arm.
    // IT PRODUCED WRONG OUTPUT ON gfx942, AND THE FAULT WAS NOT THIS NORM FOLD. Recorded because
    // the symptom pointed at the wrong half for a while. Gemma-4-12B fp8/w8a8, gfx942:
    //
    //   fold ON                "capital of France" -> ',1___....1.111111111111'
    //   PLOW_FUSE_QUANT=0      "capital of France" -> 'Paris'
    //
    // `qnorm_fuse` gates TWO folds, not one. The RMSNORM t3/t4 fold below is the one it is named
    // for and it was always fine. The other is the GLU-into-quant fold further down (QuantFp8
    // t3=gate t4=up i2=act), which DELETES the `Glu` packet — and the AMD dispatch ignored t3/t4,
    // so it quantized an `fu` nothing had written. NVIDIA honoured them; AMD never did.
    //
    // Why it looked arch-specific: the GLU fold is only taken when `gemm_glu` is false, i.e. when
    // the fused GLU prefill GEMM does NOT win the tile selection. On both AMD parts that is the
    // SMALLEST prefill bucket only (t=128 here) — so short prompts broke and the long-prompt TTFT
    // benchmarks that motivated PR #56 never touched the broken arm. gfx950 was not immune, it was
    // untested at that length.
    //
    // Fixed in `d_quant_fp8` (runtime/amd/op_gemm.h) with an unconditional
    // `plow_t11_gluquant_arm` marker + a `PLOW_T11_GLUQUANT` entry in the packet's `requires`, so
    // an object predating the fix is REFUSED at load instead of serving garbage.
    //
    // GLM/Kimi/DeepSeek/Nemotron ARE NOT AFFECTED, by construction: `qnorm_fuse` is local to
    // `emit_phase`, which only the dense-GQA family reaches (`mla.rs` and `k3.rs` contain zero
    // calls to it), and those families do not set `w8a8` at all — GLM's fp8 is block-scaled via
    // `glm_linear_fp8`. The blast radius is dense GQA (Gemma-4 / Llama / Qwen) at w8a8.
    let qnorm_fuse = w8a8
        && !gemv_family
        && (emit_config::active().qnorm_fuse || (amd && emit_config::active().fuse_quant));
    // Library-routed (cuBLASLt/CUTLASS) decode rungs take the GLU fold too: their down quant
    // otherwise waits on a separate Glu packet in the same segment.
    let glu_quant_fuse = qnorm_fuse
        || (w8a8 && (!gemv_family || fp8_lt_decode) && emit_config::active().glu_quant_fuse);

    // Qwen/Llama PRE-NORM decode fuses each (residual add, RMSNorm) pair into ONE AddNorm packet
    // (see the AddNorm emits in the loop). Deletes 72 packets/token and, more importantly, 72
    // global gates off the critical path — decode here is fixed per-gate tax, not weight streaming.
    let fuse_norm = !c.arch.is_gemma() && gemv_family;
    // Gemma SANDWICH decode fuses each (NormResidual, following RMSNorm) pair into ONE
    // NormResidualNorm packet (Experiment N1) — the narrow→narrow successor to AddNorm. Same two
    // sites as fuse_norm (post-attn→pre-ffn, and end-of-layer→next input norm), but the residual is
    // a post-normed sandwich add with a per-layer scale, not a plain sum. Deletes a gate + an HBM
    // round trip per fused pair. Decode only; prefill keeps the split (T rows parallelise the norm).
    // PLOW_PF_GFUSE=1 extends the sandwich fusion to PREFILL: the "T rows parallelise the
    // norm" rationale addressed serialization, but the GH200 per-op trace showed the real
    // cost is the extra HBM round trip + packet per pair, which holds at any T (norms ~9%
    // of a 4k chunk). Opt-in until token-gated on hardware.
    let gfuse = c.arch.is_gemma() && (gemv_family || emit_config::active().pf_gfuse);
    // Is the seam whose norm uses `gamma` fused? The family flags are the structural gate; under
    // PLOW_EMIT_REWRITE the rewrite's extracted fused graph decides each seam. Producer and
    // consumer of a seam ask with the same gamma, so they agree.
    let seam_fused = |b: &Builder, gamma: u32| -> bool {
        if fuse_norm {
            rewrite_lower::fused(b, rewrite_lower::Lowering::AddNorm, gamma).unwrap_or(true)
        } else if gfuse && !gemv_family && gamma == n.fin {
            // The packed terminal (plowrt packed_terminal::layout) starts at the final RmsNorm.
            false
        } else if gfuse {
            rewrite_lower::fused(b, rewrite_lower::Lowering::NormResidualNorm, gamma)
                .unwrap_or(gemv_family || emit_config::active().pf_gfuse)
        } else {
            false
        }
    };
    // NRN2 -> q/k/v FOLD (Experiment N2, the item "norm fusion capped at 0.43 ms by t[8]"):
    // delete the END-OF-LAYER NormResidualNorm packet by computing it inside the NEXT layer's
    // q/k/v GemvFp8 staging (op 30 i3; gemv_nrn_lds in op_gemm.h — bit-exact replication of
    // op 23's `fits` arm). Each of the trio computes the NRN redundantly; the q packet's slice 0
    // stores the residual, into the PING-PONG twin `n.xr` <-> `n.x` because the trio is
    // concurrent and an in-place store would race the siblings' loads. One fewer serial gate on
    // the 9-deep decode chain per layer. NRN1 cannot fold the same way: GemvGluFp8 has two free
    // t slots against the four operands. `n.xr` is TENSOR_NONE unless declare() enabled the
    // fold (AMD + fp8 + dense Gemma + env), and the shape bounds mirror the kernel's `fits`
    // preconditions, which the kernel re-checks and TRAPS on rather than staging garbage.
    let fuse_nrn = gemv_family
        && !fp8_lt_decode
        && gfuse
        && (if amd { fp8 } else { true })
        && c.ple == 0
        && !block_mode
        && n.xr != TENSOR_NONE
        && (c.hidden & 7) == 0
        && c.hidden <= if amd { 16 * 512 } else { 24 * 256 } /* RN_REG * PLOW_NV_THREADS */
        && (if amd { (gemv_staged_rows(t) as u64 * c.hidden as u64 + 16) <= gm_lds_halves() } else { true })
        // The fold's two halves cross layers, so it needs every sandwich seam of the block.
        && block.clone().all(|l| {
            let next = if l + 1 < block.end { n.lw[l + 1].g_in } else { n.fin };
            seam_fused(b, n.lw[l].g_pf) && seam_fused(b, next)
        });
    // (b tensor, gamma_b, gamma_n, layer_scale) of a skipped NRN2, consumed by the next
    // iteration's q/k/v emission. Crosses loop iterations by construction.
    let mut nrn_pending: Option<(u32, u32, u32, f32)> = None;
    // DSpark context (dspark.rs): the last tapped-residual copy, and this program's last full
    // layer's K/V writers, which the tail clones onto the drafter's KV layers.
    let mut ds_copy: Option<u32> = None;
    let mut ds_writers: Option<(DevInst, DevInst)> = None;
    assert!(
        n.dspark.is_none() || (!block_mode && !hj && !fuse_nrn),
        "DSpark context needs whole-model, unsplit programs without the NRN fold"
    );
    // ADDNORM FOLD (PLOW_DECODE_NORM_FOLD; op_gemv_mma.cuh GvFoldOut / GvFoldIn): both AddNorm
    // packets of a layer and their gates leave the chain. o_proj / down add into `n.x` and write
    // x * gamma to `n.hn` plus row-block sums of squares to `n.nfp`; the GemvGlu / GemvQkv that
    // read `n.hn` scale by 1/rms. The last layer keeps its AddNorm (the final norm feeds the head).
    // bf16 interpreter GEMVs on every rung it applies to, fused q|k|v and gate|up on every layer,
    // hidden <= 2048 (the consumer reads K float4s of partials in one pass).
    let norm_fold = decode
        && fuse_norm
        && !amd
        && !emit_is_apple()
        && n.nfp != TENSOR_NONE
        && tp == 1
        && !hj
        && !block_mode
        && !fp8
        && !w8a8
        && !mx4
        && !affine_q4
        && !c.moe
        && c.ple == 0
        && t <= 32
        && !emit_config::active().decode_cublaslt_at(t)
        && !emit_config::active().decode_native_tc
        && !emit_config::active().no_fuse_qkv
        && gemv_fused_input_fits(amd, t, c.hidden)
        && c.hidden % 32 == 0
        && c.hidden <= 2048
        && block.clone().all(|l| {
            let w = &n.lw[l];
            let next = if l + 1 < block.end {
                n.lw[l + 1].g_in
            } else {
                n.fin
            };
            !c.kv_is_shared(l)
                && !(c.is_full[l] && c.k_eq_v)
                && (c.heads / tp * if c.is_full[l] { c.hd_full } else { c.hd_slide }) % 32 == 0
                && (c.inter_for_layer(l) / tp) % 32 == 0
                && w.bo == TENSOR_NONE
                && w.bd == TENSOR_NONE
                && seam_fused(b, w.g_pa)
                && seam_fused(b, next)
        });
    // First layer of the trailing KV-shared run: a prefill program marks where its row-local
    // tail begins (plow_asset::kv_shared_tail).
    let shared_tail_start = (!hj && tp == 1 && block.end == c.layers as usize)
        .then(|| {
            (0..c.layers as usize)
                .rev()
                .take_while(|&l| c.kv_is_shared(l))
                .last()
        })
        .flatten()
        .filter(|&l| l > 0 && block.contains(&l));

    for l in block.clone() {
        let full = c.is_full[l];
        // KV sharing (E-series): no k/v projection, norm or cache write; attention reads the
        // source layer's cache (`n.kc[l]` aliases it, see declare()).
        let shared = c.kv_is_shared(l);
        // Per-layer dense-MLP width: E2B doubles it on the trailing KV-shared layers.
        let inter_l = c.inter_for_layer(l) / tp;
        // MIXED fp8-KV (PLOW_FP8_KV_FULL=1): per-layer effective flag — see declare(). Ops keyed
        // on it (HeadNormRope[Fp8], FlashDecode[Fp8], FlashPrefill[Fp8], the fp8-tuned nsplit
        // gates) all follow the LAYER's cache dtype.
        let fp8_kv = fp8_kv && (full || !fp8_kv_full);
        let hd = if full { c.hd_full } else { c.hd_slide };
        // this rank's kv-heads, with shared-kv-head replication for tp > kvh (§3a/§13.2, kvh_local).
        let kvh = kvh_local(if full { c.kvh_full } else { c.kvh_slide }, tp, l as u32);
        let qd = heads * hd; // column-parallel q output shard
        let kd = kvh * hd; // column-parallel k/v output shard
        let (cs, sn) = if full {
            (n.cos_f, n.sin_f)
        } else {
            (n.cos_s, n.sin_s)
        };
        let win = if full { 0 } else { c.window };
        let w = &n.lw[l];
        // k_eq_v is Gemma-full-layer only; Llama/Qwen always have a real v_proj even though every
        // layer is "full". skip_norm bypasses the RMS in HeadNormRope: Llama has no q/k norm and
        // neither model norms V.
        let keqv = full && c.k_eq_v;
        let qk_skip: u32 = if c.has_qk_norm { 0 } else { 1 };
        let v_skip: u32 = if c.has_v_norm { 0 } else { 1 };
        // FUSED Q|K|V (decode, real v_proj): one GEMV packet computes all three projections, on
        // all CUs. Two fewer gates than split3 AND uniform fill instead of the 171/42/43 CU split.
        // Gemma's k_eq_v layers keep the old path (no v_proj to fuse). See DevOp::GemvQkv.
        // FP8 has no QKV-fusion arm (opcode 26 deferred): q/k/v run as three separate GEMV_FP8.
        // T11 packet-reduction probe: PLOW_NO_FUSE_QKV=1 reverts to the historical split3 path
        // (q/k/v as three separate bf16 Gemv packets = +2 packets/layer, uneven CU fill). Tokens
        // are bit-identical (each output column is the same per-column dot). Off by default =>
        // byte-identical stream. Measures the marginal TPOT cost of a 2-gate/layer reduction.
        // AMD has the same LDS precondition as `glu_fused`: its `gemv_qkv_rows` reads x only
        // through LDS. CUDA's batched overload reads x from global memory through `gemv_walk`,
        // so applying that constraint there changes ladder composition without protecting memory.
        //
        // MEASURED, Gemma-4-31B (hidden 5376), PLOW_DECODE_BATCH=16: the arena
        // holds 73728 halves, `M*K` is 16*5376 = 86016, and row `m` lives at
        // `lds[m*K ..]` — so rows 0..12 fit and rows 13, 14, 15 run past the
        // end. Sequences 13/14/15 decoded fluent-but-WRONG streams (correct
        // first token from prefill, divergent from the second) while 0..12 were
        // token-identical to a batch-1 run. §4's bug shape: a documented
        // precondition with nothing checking it.
        let fuse_qkv = gemv_family
            && !keqv
            && !shared
            && !fp8
            && !mx4
            && !emit_config::active().decode_cublaslt_at(t)
            && !emit_config::active().decode_native_tc
            && !affine_q4
            && gemv_fused_input_fits(amd, t, c.hidden)
            && !emit_config::active().no_fuse_qkv
            && !fuse_nrn;
        // FUSED Q|K|V, per-channel fp8 (DevOp::GemvQkvFp8, op 115) — the arm the comment above
        // called "opcode 26 deferred", landed but OFF BY DEFAULT, because it MEASURES SLOWER.
        // Same output-axis merge and same LDS precondition as the bf16 form; the three f32
        // dequant-scale rows ride in i5/i6/i7 as TENSOR HANDLES, GemvQkvMxfp4's demotion.
        //
        // MEASURED (MI300X gfx942, Gemma-4-12B fp8 occ4, global queue, 48 steps, 3 interleaved
        // reps, ms/token): split3 12.080 vs fused 12.232 at ctx 4096 (+1.3%), 12.150 vs 12.273
        // at 8192 (+0.9%) — token-IDENTICAL on the serve gate, so this is schedule, not math.
        // Same verdict the T11 probe recorded for the bf16 form ("the split version measured
        // faster"), and the mechanism is the same: the traced q/k/v packets already start within
        // 0.3 us of each other on disjoint CU sets, so the two deleted gates were free — while
        // fusing coarsens the gemv->headnorm dependency from the fine per-head producer map to a
        // wait on the whole 304-WG packet. The op stays in the ISA (correct, golden-tested,
        // byte-exact to split3) because the trade flips where the fine map does not exist:
        // the static scheduler, and batched decode. Opt in with PLOW_FUSE_QKV_FP8=1.
        // Metal also implements op 115 without staging x. CUDA has no arm.
        let fuse_qkv_fp8 = gemv_family
            && !keqv
            && !shared
            && fp8
            && (emit_is_apple()
                || (amd && (gemv_staged_rows(t) as u64 * c.hidden as u64) <= gm_lds_halves()))
            && emit_config::active().fuse_qkv_fp8;

        // GQA FUSION changes the decode split, and the two have to agree or the machine idles.
        //
        // A fused flash-decode work item is (kv_head, split), not (query_head, split) — it reads
        // each KV row ONCE and dots it against all GF query heads sharing it. That divides
        // n_work by GF, so `nsplit` must be multiplied by it to keep 256 work units on 256 CUs.
        // The kernel picks GF from head_dim (PLOW_FA_GF in dev_isa.h); here we derive nsplit from
        // kv_heads, which is the same statement from the other side.
        //
        // It is PER LAYER because kv_heads is: 16 on a sliding layer (GQA 2), 4 on a full one
        // (GQA 8). A single nsplit for both would leave the full layers on 4 of 256 CUs.
        // The sliding layers' cache is a RING; the full layers' is linear. `kvm` is 0xFFFFFFFF
        // for a full layer, so the AND in the kernels is a no-op there. See kv_rows().
        let (kvr, kvm) = kv_ring_for(c, full, ctx, c.window, write_chunk(c, ctx));
        // GF is the flash-decode GQA fusion factor: query heads carried by ONE work item, and it is
        // the KERNEL constant PLOW_FA_GF(hd) = PLOW_FA_GF_FULL (default 2) — NOT 8. The compiler and
        // kernel must agree (dev_isa.h). GF=2 fuses sliding layers fully (GQA 2) and full layers
        // partially (GQA 8 -> reads each row 4x). Under tp=8 shared-kv-head replication a full layer
        // is GQA 4 locally, still a clean multiple of GF=2. The binding invariant is gqa_local % GF.
        let gqa = heads / kvh;
        let gf = if gqa < 2 {
            1
        } else if full {
            // A group the configured GF does not divide (Llama-3.2-3B / Veena: 24 heads over 8
            // KV heads = 3) fuses WHOLE: one work item reads each KV row once for all its heads.
            // The manifest pairs the object's hd128 arm at the same PLOW_NV_FA_GF.
            let g = fa_gf_full().min(gqa);
            if gqa % g == 0 {
                g
            } else {
                odd_group_gf(gqa)
            }
        } else {
            2.min(gqa)
        };
        assert_eq!(
            (heads / kvh) % gf,
            0,
            "layer {l}: GF {gf} must divide GQA {}",
            heads / kvh
        );
        // n_work = n_head/GF * nsplit. Filling all 256 CUs would want nsplit = n_cu*GF/n_head
        // (= 64 on a full layer), and that is WRONG in both directions: it fragments flash into
        // 52-row work items whose per-item overhead swamps them, and it multiplies flash_merge's
        // partials by GF (merge is only 32 workgroups, so it scales with nsplit).
        //
        // We do not need to refill the machine: the fusion cut the traffic by GF, so fewer CUs
        // each doing GF-times-less work can still finish sooner. Swept on the real model:
        //
        //     nsplit   8     16     32     64
        //     token   16.8  16.8   17.8   19.3   ms
        //
        // 16 it is. Above that, flash fragments and merge (only 32 workgroups, and it scales
        // with nsplit) takes back everything the fusion won.
        // CONTEXT-ADAPTIVE default (short-ctx-flash lever). At SHORT ctx the KV is small, so ns16
        // OVER-splits: flash_merge's crit-path busy scales with nsplit (MEASURED Gemma-4-31B TP=1
        // ctx1k: merge busy 1010us@ns16 vs 764us@ns8) and the Opart f32 partials scale with it too,
        // while flash_decode barely benefits from >8 splits when there is little KV to read. At LONG
        // ctx the big full-layer KV read DOES need the fuller split. MEASURED decode ms/tok (ns8/ns16):
        //   ctx    1k          8k           64k
        //   ns8    18.06       18.82        24.67
        //   ns16   18.34       18.82        22.01
        // ns8 wins <=8k (-0.28ms @1k), ties at 8k, and REGRESSES >8k — so gate on the pkt's max_ctx.
        // ns1/ns2 lose EVERYWHERE (flash_decode serialization: busy 3541us@1k, 45189us@64k) — the
        // merge-elision path is a dead end: split-KV PARALLELISM, not the merge, is the ceiling.
        // Default mul: 1 (ns8) for a short-ctx pkt, 2 (ns16) otherwise. PLOW_NS_MUL / PLOW_NS_ABS
        // still override. Crossover measured at ~8k; a pkt compiled for <=8k is a short-ctx pkt.
        let mul_default: u32 = if ctx <= 8192 { 1 } else { 2 };
        let mul: u32 = emit_config::active().ns_mul.unwrap_or(mul_default);
        // DECODE nsplit fill target uses the UNSHARDED head count (c.heads), NOT this rank's
        // sharded `heads` (= c.heads/tp). Under Megatron TP the KV cache is HEAD-partitioned (each
        // rank owns c.heads/tp q-heads over the FULL ctx per head), not context-split — so the right
        // per-head split of the KV context is tp-INDEPENDENT. The old `div_ceil(heads)` inflated
        // nsplit by tp (16->64 at tp=4) to refill 256 CUs, which quadrupled flash_merge: merge runs
        // on only heads/tp workgroups, each then reducing tp× the partials — MEASURED 1.00->3.05 ms
        // of a 14.55 ms tp=4 token. Basing the fill on c.heads keeps nsplit=16 at every tp (merge
        // per head unchanged), recovering ~2.3 ms at tp=4 (14.55->12.2). tp==1: c.heads==heads, so
        // byte-identical to the pre-TP path. Decode fragments flash_decode's fill under TP (fewer
        // work-items than CUs) but per-rank flash work is 1/tp anyway; merge, on the crit path, wins.
        let ns = if gemv_family {
            (n_cu * mul).div_ceil(t * c.heads).max(1)
        } else {
            ns
        };
        // sm_120 (188 SMs) 31B FULL-LAYER OVERSPLIT (campaign T7-31b-decode, RTX PRO 6000). The
        // CU-fill formula gives ns=12 on the 188-SM card at 32 heads (188*2/32), a 1.0x flash fill
        // (n_grp*ns = 16*12 = 192 ≈ 188 SMs). MEASURED: ns16 (1.36x oversubscribe) beats ns12 at
        // EVERY ctx for the dense 31B — the fine full-layer KV splits (10 layers × kv4 × hd512) hide
        // the long-ctx read latency and the 32-workgroup merge still absorbs the extra partials:
        //   ctx      1k      4k      16k     32k     64k     128k    (bf16 ms/tok)
        //   ns12     47.58   47.95   49.58   51.84   55.93   64.11
        //   ns16     47.49   47.79   48.98   50.73   53.95   60.37   (-0.2% .. -5.8%)
        //   ns24     -       -       -       51.16   -       61.59   (over-split: worse than 16)
        // fp8 (weight-only, so identical KV/flash bytes) gains MORE at long ctx: 64k -5.6%, 128k too.
        // Gated to the 31B signature — mixed sliding/full attention with 4-KV full layers — so 12B
        // (kvh_full=1 → ns24 already), Qwen/Llama (kvh_full==kvh_slide, want ns4-8), and short-ctx
        // pkts (<=8192, untested here) are byte-identical. PLOW_NS_MUL/PLOW_NS_ABS still override.
        let ns = if gemv_family && ctx > 8192 && c.kvh_full >= 4 && c.kvh_slide != c.kvh_full {
            ns.max(16)
        } else {
            ns
        };
        // GRID-ALIGNED FULL-LAYER nsplit (T9b-31b-tune, RTX PRO 6000 / 188 SMs). The full
        // layers' flash-decode work is n_grp*nsplit = (heads/GF)*nsplit items spread over n_cu
        // resident blocks. With n_grp=16 and n_cu=188 (gcd 4) that count is RAGGED at every
        // nsplit that is not a multiple of n_cu/gcd = 47: ceil() leaves ~68 blocks doing 2x the
        // work while the rest do 1x, and FLASH_MERGE waits for the slow 2x blocks (MEASURED
        // block-0 gate 658k cyc/op @128k, T9b trace). Rounding the fill target UP to a multiple
        // of `aligned` makes every block do exactly the same number of items.
        //   MEASURED 31B decode @128k (method of record, 120 timed): ns16(base) 58.57 ->
        //   ns47(aligned) 56.60 ms = -3.4%. ns24 (=384 items, ceil 3/block, WORSE imbalance)
        //   was 59.59, SLOWER than base — proving ALIGNMENT, not split count, is the lever
        //   (H2 stopped at ns24 and missed this). Only the 10 hd512/kv4 FULL layers change;
        //   the 50 hd256 sliding layers keep ns16 (their window-1024 KV is tiny, so 47-way
        //   over-splitting them would only add merge partials). Gated to the same 31B long-ctx
        //   signature as the ns.max(16) floor above, plus `full`, plus a <=64 sanity cap so a
        //   shape whose n_grp is coprime to n_cu (aligned would jump to n_cu) falls back.
        //   PLOW_NS_FULL_ABS still overrides for sweeps.
        let ns =
            if gemv_family && full && ctx > 8192 && c.kvh_full >= 4 && c.kvh_slide != c.kvh_full {
                let n_grp = (heads / fa_gf_full()).max(1);
                let aligned = n_cu / gcd(n_grp, n_cu); // smallest grid-aligned nsplit step
                let cand = ns.div_ceil(aligned) * aligned; // round the ns16 target up to it
                if cand <= 64 {
                    cand
                } else {
                    ns
                }
            } else {
                ns
            };
        // GRID-ALIGNED FULL-LAYER nsplit, 12B SINGLE-GLOBAL-KV-HEAD signature (beat12b-fp8-margin).
        // Gemma-4-12B full layers are kvh_full=1 (ONE kv head serves all 16 q heads): the CU-fill
        // formula gives ns=24 -> n_grp(8)*24 = 192 items on 188 SMs — RAGGED: 4 blocks run 2 items,
        // 184 run 1, and FLASH_MERGE waits for the 2x stragglers, so the full-layer flash runs at
        // ~2x its aligned latency at long ctx. Rounding to a multiple of n_cu/gcd(n_grp,n_cu)=47
        // (376 items = exactly 2/block) fixes it. MEASURED (flashdec_fp8_bw_12b microbench +
        // gemma4_sm120_chat, fp8 weights + fp8 head + fp8-KV, method of record n=112):
        //   decode ms/tok @128k: ns24 16.163 -> ns47 13.988 (-13.5%);  @1k 11.219 -> 11.213 (free)
        // Gated on fp8_kv (an emit-time flag) because the bf16-KV optimum differs (bf16 @128k
        // prefers ns23; microbench 0.436 vs 0.497) — with PLOW_FP8_KV unset the packet stays
        // byte-identical. Same <=128 sanity cap idea as the 31B block; PLOW_NS_ABS/PLOW_NS_FULL_ABS
        // still override below.
        // The Gemma-4 H100 packets widen this to bf16 KV, kvh_full 1/2 and ctx >= 4096. AMD keeps
        // the measured signature above, so its packets are unchanged.
        let aligned_full = if amd {
            ctx > 8192 && c.kvh_full == 1 && fp8_kv
        } else {
            ctx >= 4096 && (c.kvh_full == 1 || c.kvh_full == 2 || fp8_kv)
        };
        let ns = if gemv_family && full && aligned_full {
            let n_grp = (heads / fa_gf_full()).max(1);
            let aligned = n_cu / gcd(n_grp, n_cu);
            let cand = ns.div_ceil(aligned) * aligned;
            if cand <= 128 {
                cand
            } else {
                ns
            }
        } else {
            ns
        };
        // WINDOWED-LAYER nsplit cap (beat12b-fp8-margin). A sliding layer's flash span never
        // exceeds `win` rows, so the CU-fill ns=24 over-splits it into 43-row items AND lands on
        // the same ragged 192-items-on-188-SMs grid as the full layers — a FIXED per-token cost
        // (the window doesn't grow with ctx). Cap ns so an item keeps >= 64 rows (a quarter
        // FA_DEC_TILE): win=1024 -> ns 16, n_work = 8*16 = 128 <= 188, no 2x tail. MEASURED
        // (12B fp8kv decode, sliding ns sweep at full ns=47, ms/tok @1k):
        //   ns8 10.937 | ns12 10.956 | ns16 10.921 | ns23 10.990 | ns24 (base) 11.221 | ns47 11.212
        // -0.30 ms at EVERY ctx (@128k 13.978 -> 13.684). fp8_kv-gated like the block above so
        // flag-unset packets stay byte-identical; PLOW_NS_ABS still overrides below.
        // THE fp8_kv GATE IS DROPPED, and the measurement that forced it is on BF16 KV.
        //
        // The cap's own argument -- a sliding layer's flash span never exceeds `win` rows, so
        // splitting it below 64 rows/item is a FIXED per-token waste -- says nothing about the KV
        // DTYPE. The gate was conservatism ("flag-unset packets stay byte-identical"), and it left
        // the common Gemma-4 config (fp8 WEIGHTS, bf16 KV) on the uncapped path, where the
        // grid-alignment above rounds nsplit up to n_cu/gcd(n_grp,n_cu) = 304/8 = 38 on MI300X --
        // 27 rows of a 512-row FA_DEC_TILE.
        //
        // MEASURED on MI300X, Gemma-4-12B fp8 weights + BF16 KV, L2-placed blob + PLOW_GATE_HIER +
        // FA_DEC_ILV, `amd-bench --steps 48`, 3 reps, via the PLOW_NS_ABS override (ms/token):
        //
        //     ctx     ns8      ns16     ns38 (grid-aligned, was shipped)
        //     4096    12.433   12.132   12.428
        //     8192    12.730   12.325   12.490
        //
        // `win/64` at win=1024 is exactly 16 -- the cap was already computing the right number and
        // was simply switched off for this dtype. ns8 LOSES, reproducing the note above that
        // split-KV parallelism, not merge cost, is the ceiling.
        //
        // SCOPE: the bf16-KV extension is keyed to the ACTIVE gfx942 target (where the table
        // above was measured). gfx950 and sm_120 keep the fp8_kv-gated cap and stay
        // byte-identical (the dense goldens pin this); extend the key when the cap is
        // re-measured on those parts — the fp8-KV sweep above picks the same value, so the
        // extension is expected to hold.
        let cap_bf16_kv = (amd && amd_target::active().1 == hwspec::IsaLevel::Gfx942)
            || emit_config::active().sliding_ns_cap;
        let ns = if gemv_family && !full && win > 0 && (fp8_kv || cap_bf16_kv) {
            ns.min((win / 64).max(1))
        } else {
            ns
        };
        // BATCHED RUNGS, sliding layers (PLOW_SLIDING_NS_GRID). The CU-fill above is a CEIL, and at
        // t >= 2 it overshoots the grid: t = 2/4/8/16 -> ns 9/5/3/2 -> 144/160/192/256 items on 132
        // blocks, so some blocks run TWO items and FLASH_MERGE waits for them. The full layers are
        // grid-aligned below; this floors the sliding ones to one item per block (ns 8/4/2/1 = 128
        // items). MEASURED h100-sxm5, step at ctx 1024, B=2/4/8: Gemma-4-12B 11.92/12.55/13.71 ->
        // 11.45/11.98/13.04 ms, 26B-A4B 7.90/9.94/13.13 -> 7.57/9.57/12.72 ms; B=1 and B=16 unchanged.
        let ns =
            if gemv_family && !full && win > 0 && t > 1 && emit_config::active().sliding_ns_grid {
                ns.min(((n_cu * mul) / (t * c.heads)).max(1))
            } else {
                ns
            };
        // DECODE nsplit ABSOLUTE OVERRIDE (occupancy tuning). PLOW_NS_MUL scales the CU-fill target;
        let ns = if gemv_family && full {
            // Compute the single-batch balanced split count once, then divide by `t` so
            // `t * (heads / gf) * ns` stays near one full wave without double-dividing gcd(t, n_cu).
            let base_ns = attention_decode_ns(1, heads, kvh, n_cu, ns);
            (base_ns / t).max(1)
        } else {
            ns
        };
        // Row-group flash + merge fold (nv_decode_merge_fold): about one work item per SM, at
        // most 8 splits. H100 Veena ctx 1024 measured best at ns 6-8/8/4/2/1 for B=1/2/4/8/16.
        let nv_fold = gemv_family && !amd && n.mrgc != TENSOR_NONE;
        // hd256/512 (E4B h100, standalone fold sweep, B=1..32): the fold tail merges up to 33
        // splits for less than a split's KV costs; best at one wave, 16 splits of a 512-row
        // window, 33 of a full layer (hd512 B=1 ctx 4096 ns 8/16/33: 43.8/26.7/20.0 us).
        let ns_cap = match hd {
            256 | 512 if win > 0 => 16,
            256 | 512 => 33,
            _ => 8,
        };
        let ns = if nv_fold {
            (n_cu / (t * (heads / gf))).clamp(1, ns_cap)
        } else {
            ns
        };
        // PLOW_NS_ABS pins nsplit directly. MEASURED on Qwen3-4B (all-global, GQA 4, MI350X):
        // the default mul=2 (ns=16) OVER-SPLITS flash_decode — each split's fixed overhead (Q
        // re-staging + the flash_merge partial + its barriers) dominates the tiny per-split KV
        // work, so summed flash_decode work grows with nsplit (ns 4/8/16/32/64 -> 59/80/112/174/285
        // ms) and decode ms/tok is best at ns=4-8 (4.3-4.4) vs 4.6 at ns=16. flash_decode is
        // over-fragmented, not under-filled. Inert by default; leaves Gemma's tuned mul path alone.
        let ns = emit_config::active()
            .ns_abs
            .filter(|_| gemv_family)
            .unwrap_or(ns);
        // Full-attention-only decode split override. Unlike PLOW_NS_ABS this does not also
        // over-split Gemma's many hd256 sliding layers. It is the controlled sweep knob for
        // full-layer GQA-fusion experiments on sm_120 (GF4/ns24 => 8 groups * 24 = 192 work
        // items on the 188-SM RTX PRO 6000). Default unset preserves every existing packet.
        let ns = emit_config::active()
            .ns_full_abs
            .filter(|_| gemv_family && full)
            .map(|abs| (abs / t).max(1))
            .unwrap_or(ns);
        // Library-routed rungs run their hd512 attention as light launches at PLOW_FA_GF_LIGHT512
        // (manifest `gf_light512`): split as many more ways as the group is wider, so the layer
        // keeps its work-item count. The interpreter rungs keep `gf` and this split.
        let ns = match emit_config::active().fa_gf_light512 {
            Some(light)
                if gemv_family
                    && full
                    && hd == 512
                    && !nv_fold
                    && light > gf
                    && gqa % light == 0
                    && emit_config::active().decode_cublaslt_at(t) =>
            {
                ns * (light / gf)
            }
            _ => ns,
        };

        // The norm is ONE packet whose result all of q/k/v share.
        //
        // Folding it into each GEMV instead (norm mode 2, where the GEMV recomputes the row RMS
        // from its LDS-staged x) is CORRECT and deletes the packet and its gate -- and it was
        // MEASURED SLOWER: 22.4 -> 24.4 ms/token. Five consumers (q, k, v, gate, up) then each
        // redo the reduction, so one shared 10 us norm becomes five redundant ones on the
        // critical path, and the two gates saved do not pay for it. The op still supports mode
        // 2 (it is right for a single consumer), but the compiler does not use it here.
        // The end-of-layer AddNorm ALSO produces the NEXT layer's normed input, so for l>0 the
        // input RMSNorm is already done and `dep` carries n.hn directly.
        let c_n = if l > block.start && seam_fused(b, w.g_in) {
            dep // previous layer's end-of-layer fused norm already wrote the normed n.hn
        } else {
            // The block's FIRST layer reads the uploaded `act.x` with no producer
            // (Embed was skipped), so its RmsNorm depends on `&[]`. Full model =>
            // block.start==0 and this only affects l==0, whose dep IS the Embed.
            // Layer 0 overwrites `act.x` after the per-layer projection read it.
            let first_x = [dep, c_pp.unwrap_or(dep)];
            let nd: &[u32] = if block_mode && l == block.start {
                &[]
            } else if l == 0 && c_pp.is_some() {
                &first_x
            } else {
                &[dep]
            };
            let cn = b.emit(DevOp::RmsNorm, rows_g.clone(), nd, |d| {
                d.t[0] = n.hn;
                d.t[1] = n.x;
                d.t[2] = w.g_in;
                if qnorm_fuse {
                    d.t[3] = n.xqh; // fused w8a8 activation quant (T11): xq out
                    d.t[4] = n.ash; //   + per-row a_scale out
                }
                d.i[0] = tg;
                d.i[1] = c.hidden;
                d.f[0] = c.eps;
            });
            rec(cn);
            cn
        };
        if shared_tail_start == Some(l) {
            b.mark_shared_tail();
        }
        let (qkv_src, qkv_g) = (n.hn, TENSOR_NONE);

        // q, k and v are INDEPENDENT. Running all three on all 256 CUs makes them serialise
        // behind three separate counter gates for no reason: they are bandwidth-bound, so
        // total time is (total weight bytes / aggregate bandwidth) either way -- but disjoint
        // CU sets put them in flight together and cost ONE gate instead of three. Split in
        // proportion to weight bytes so they finish together.
        let (nq, nk, nv);
        let (c_q, c_k, c_v, v_src);
        if fuse_qkv || fuse_qkv_fp8 {
            // ONE packet on all CUs: cols [0,qd) -> q, [qd,qd+kd) -> k, [qd+kd,qd+2kd) -> v.
            (nq, nk, nv) = (n_cu, n_cu, n_cu); // unused: fused headnorm deps are coarse
            let fused = if fuse_qkv_fp8 {
                b.emit(DevOp::GemvQkvFp8, all.clone(), &[c_n], |d| {
                    d.t[0] = n.qg;
                    d.t[1] = qkv_src;
                    d.t[2] = w.wq8;
                    d.t[3] = n.kg;
                    d.t[4] = w.wk8;
                    d.t[5] = n.vg;
                    d.t[6] = w.wv8;
                    d.i[0] = t;
                    d.i[1] = qd;
                    d.i[2] = c.hidden;
                    d.i[3] = kd;
                    d.i[4] = kd;
                    // The tenth, eleventh and twelfth pointers: the three per-channel f32
                    // dequant-scale rows, as handles in the integer slots op 22 leaves empty.
                    d.i[5] = w.sq;
                    d.i[6] = w.sk;
                    d.i[7] = w.sv;
                })
            } else {
                b.emit(DevOp::GemvQkv, all.clone(), &[c_n], |d| {
                    d.t[0] = n.qg;
                    d.t[1] = qkv_src;
                    d.t[2] = w.wq;
                    d.t[3] = n.kg;
                    d.t[4] = w.wk;
                    d.t[5] = n.vg;
                    d.t[6] = w.wv;
                    d.i[0] = t;
                    d.i[1] = qd;
                    d.i[2] = c.hidden;
                    d.i[3] = kd;
                    d.i[4] = kd;
                    if norm_fold && l > block.start {
                        d.t[7] = n.nfp; // AddNorm fold consumer: the previous down wrote x * gamma
                        d.f[0] = c.eps;
                    }
                })
            };
            (c_q, c_k, c_v, v_src) = (fused, fused, fused, n.vg);
            let _ = qkv_g; // norm is a shared packet here, never folded into the fused GEMV
        } else {
            let (cq, ck, cv) = if shared {
                (all.clone(), Vec::new(), Vec::new())
            } else if gemv_family {
                split3(gemv_wg_n(n_cu), qd, kd, if keqv { 0 } else { kd })
            } else {
                split3(
                    n_cu,
                    tiles(tg, qd),
                    tiles(tg, kd),
                    if keqv { 0 } else { tiles(tg, kd) },
                )
            };
            (nq, nk, nv) = (cq.len() as u32, ck.len() as u32, cv.len() as u32);
            // w8a8: ONE quant of the (hidden-width) attn input, shared by q/k/v.
            // PLOW_QNORM_FUSE: the quant already rode the RmsNorm (t3/t4 above) — c_n IS it.
            let dq = if qnorm_fuse {
                c_n
            } else {
                quant(b, n.xqh, n.ash, qkv_src, c.hidden, c_n)
            };
            // A pending NRN fold from the previous layer's skipped NormResidualNorm: emit the
            // trio as GemvFp8 WITH the fold slots (op 30 i3; see exec_gemv_fp8/gemv_nrn_lds)
            // instead of through `proj`. Each packet computes the NRN redundantly from a=n.xr;
            // ONLY the q packet stores the residual to n.x (i3 bit 1) — its siblings would
            // otherwise race the store against their own loads of the same row.
            let nrn = nrn_pending.take();
            let fold_proj = |b: &mut Builder,
                             out: u32,
                             w_bf16: u32,
                             w8: u32,
                             sc: u32,
                             nn: u32,
                             cus: Vec<u32>,
                             store: bool,
                             f: &(u32, u32, u32, f32)|
             -> u32 {
                if fp8 {
                    b.emit(DevOp::GemvFp8, cus, &[dq], |d| {
                        d.t[0] = out;
                        d.t[1] = n.xr; // a: the residual NRN1 wrote (no normed hn exists to read)
                        d.t[2] = w8;
                        d.t[3] = n.x; // resid_out: the ping-pong twin
                        d.t[4] = f.0; // b: the down/ffn output
                        d.t[5] = sc;
                        d.t[6] = f.1; // gamma_b (post-FFN norm)
                        d.t[7] = f.2; // gamma_n (next input norm)
                        d.i[0] = t;
                        d.i[1] = nn;
                        d.i[2] = c.hidden;
                        d.i[3] = if store { 3 } else { 1 };
                        d.f[0] = eps;
                        d.f[1] = f.3; // layer_scalar
                    })
                } else {
                    b.emit(DevOp::Gemv, cus, &[dq], |d| {
                        d.t[0] = out;
                        d.t[1] = n.xr; // a: the residual NRN1 wrote (no normed hn exists to read)
                        d.t[2] = w_bf16;
                        d.t[3] = n.x; // resid_out: the ping-pong twin
                        d.t[4] = f.0; // b: the down/ffn output
                        d.t[6] = f.1; // gamma_b (post-FFN norm)
                        d.t[7] = f.2; // gamma_n (next input norm)
                        d.i[0] = t;
                        d.i[1] = nn;
                        d.i[2] = c.hidden;
                        d.i[3] = if store { 3 } else { 1 };
                        d.f[0] = eps;
                        d.f[1] = f.3; // layer_scalar
                    })
                }
            };
            let cqc = if let Some(f) = &nrn {
                fold_proj(b, n.qg, w.wq, w.wq8, w.sq, qd, cq, true, f)
            } else {
                proj(
                    b,
                    n.qg,
                    qkv_src,
                    w.wq,
                    w.wq8,
                    w.sq,
                    w.bq,
                    n.xqh,
                    n.ash,
                    tg,
                    qd,
                    c.hidden,
                    qkv_g,
                    cq,
                    &[dq],
                )
            };
            rec(cqc);
            let ckc = if shared {
                cqc
            } else if let Some(f) = &nrn {
                fold_proj(b, n.kg, w.wk, w.wk8, w.sk, kd, ck, false, f)
            } else {
                proj(
                    b,
                    n.kg,
                    qkv_src,
                    w.wk,
                    w.wk8,
                    w.sk,
                    w.bk,
                    n.xqh,
                    n.ash,
                    tg,
                    kd,
                    c.hidden,
                    qkv_g,
                    ck,
                    &[dq],
                )
            };
            if !shared {
                rec(ckc);
            }
            let (vsrc, cvc) = if shared {
                (n.vg, cqc)
            } else if keqv {
                (n.kg, ckc) // k_eq_v: V is the RAW k_proj output
            } else if let Some(f) = &nrn {
                (
                    n.vg,
                    fold_proj(b, n.vg, w.wv, w.wv8, w.sv, kd, cv, false, f),
                )
            } else {
                (
                    n.vg,
                    proj(
                        b,
                        n.vg,
                        qkv_src,
                        w.wv,
                        w.wv8,
                        w.sv,
                        w.bv,
                        n.xqh,
                        n.ash,
                        tg,
                        kd,
                        c.hidden,
                        qkv_g,
                        cv,
                        &[dq],
                    ),
                )
            };
            if !keqv && !shared {
                rec(cvc);
            }
            (c_q, c_k, c_v, v_src) = (cqc, ckc, cvc, vsrc);
        }
        // J1: every unit's q/k/v rows are in place before RoPE / the KV append / attention.
        if hj {
            let mut h = hetero.unwrap().borrow_mut();
            h.ane = match h.ane.take() {
                Some(prev) => Some(hetero::AneLane {
                    kind: "mid".into(),
                    layer: prev.layer,
                }),
                None => Some(hetero::AneLane {
                    kind: "pre".into(),
                    layer: l as u32,
                }),
            };
            h.flush();
            b.host_join();
        }

        // headnorm+RoPE for q; and for k/v the store goes STRAIGHT INTO THE KV CACHE at
        // out_row0. In decode that row is the current position, which the runtime patches.
        // The `8` is PLOW_WAVES and it is LOAD-BEARING: a headnorm work item is one HEAD, and a
        // head is exactly one wave's 64 lanes x E elements — the layout that keeps each RoPE pair
        // (i, i+hd/2) inside one lane. So `t*heads` waves is all the parallelism the op has, and
        // spreading them one-per-workgroup instead of eight only adds workgroups to the gate.
        // MEASURED (n=6 interleaved, Gemma-4-31B bf16, ctx 1024): 4 -> 32 workgroups is
        // 18.057 -> 18.460 ms/token, a REGRESSION. Do not widen this without first changing the
        // head->wave map, which cannot be done at hd=256 without breaking pair locality.
        let hn_cus: Vec<u32> = (0..((t * heads).div_ceil(8)).min(n_cu).max(1)).collect();
        let nhn = hn_cus.len() as u32;

        // gemv -> headnorm. headnorm workgroup j owns whole HEADS, and head h is the 256 (or
        // 512) consecutive output columns [h*hd, h*hd+hd) of the projection — so it needs only
        // the handful of gemv workgroups that produced those columns, not all 128.
        //
        // This is ONLY sparse under GV_BLOCKED (op_gemm.h). With the default wave-interleaved
        // column assignment a gemv workgroup's columns are scattered across all of N, and the
        // fan-in is 128 of 128 — measured, and the reason the first attempt at a fine chain
        // bought nothing.
        let hn_dep = |gemv: u32, nblk_g: u32, nheads: u32| -> Vec<Dep> {
            if !gemv_family || fuse_qkv || fuse_qkv_fp8 {
                // the gemv column map assumes d_gemv (GV_BLOCKED); prefill is
                // a GEMM. The fused q|k|v op concatenates all three projections' columns across the
                // SAME 256 workgroups, so a head's per-workgroup producer set is no longer the
                // single-projection map below — fall back to coarse (the fused op is one uniform
                // packet, so all workgroups finish together and coarse costs ~nothing).
                // NOTE: we DECLARE the fine edge; `select_granularity` decides if it survives.
                return vec![Dep::Coarse(gemv)];
            }
            let dim = nheads * hd; // the projection's N
            let map = (0..nhn)
                .map(|j| {
                    let mut s: Vec<u32> = headnorm_items(nhn, t * nheads, j)
                        .into_iter()
                        .flat_map(|w| {
                            let h = w % nheads; // item = token*nheads + head
                            gemv_wgs_for_cols(dim, nblk_g, h * hd, (h + 1) * hd)
                        })
                        .collect();
                    s.sort_unstable();
                    s.dedup();
                    s
                })
                .collect();
            vec![Dep::Fine {
                producer: gemv,
                map,
            }]
        };

        // NRF: fold ALL THREE HeadNormRope packets into d_flash_decode's NRF template arm (see
        // op_attention.h). The freed integer slots carry the fold operands, so several fields
        // ship PACKED (the exec unpacks): i0 = n_batch | window<<8, i3 = kv_stride | nsplit<<20,
        // i1 bit16 = flag; gamma handles in i4/i5, cos/sin handles in j0/j1 (fj1.u/fj2.u), and
        // f0 becomes eps — legal only because Gemma's decode attn_scale is exactly 1.0.
        //
        // OFF BY DEFAULT: MEASURED A NULL, the same verdict as op 115 and for the same reason.
        // Gemma-4-12B fp8 occ4, 48 steps x 3 interleaved reps, ms/token, token-identical serve:
        //   coarse deps onto q/k/v:  11.36 -> 11.99 with an agent-scope fence per owner item
        //     (its buffer_inv is a FULL L1+L2 invalidate — see the kernel note), 11.36 -> 11.40
        //     with the workgroup release that is actually required;
        //   FINE per-head deps (this map): 11.33 -> 11.37 (+0.3%).
        // The deleted chain level was already almost fully OVERLAPPED: the hnr packets' fine
        // producer maps let them start before the slowest gemv workgroup, so their wall-clock
        // cost was ~the post-producer tail, not a 10 us gate. The fold trades three nearly-free
        // packets for equivalent staging work inside every flash item. It stays in the tree
        // (correct, token-identical, and the trade flips where fine deps do not exist — the
        // static scheduler, or a launch-per-op backend). Opt in with PLOW_FUSE_HNR=1.
        let fuse_hnr = gemv_family
            && !shared
            && amd
            && t == 1
            && !fp8_kv
            // The fine nrf_dep maps below are built per-projection (q/k/v as three GEMV
            // packets). A fused-QKV packet (bf16 default, or the op-115 opt-in) spans all
            // three projections, so the per-projection maps under-synchronize the flash
            // read — require the split3 emission the fold was designed against.
            && fp8
            && !fuse_qkv_fp8
            && c.arch.is_gemma()
            && qk_skip == 0
            && v_skip == 0
            && c.attn_scale == 1.0
            && win < (1 << 24)
            && kvr < (1 << 20)
            && ns < (1 << 12)
            && heads < (1 << 16)
            && emit_config::active().fuse_hnr;
        // Every model this dense emitter serves (Gemma, Llama, Qwen, Chatterbox T3) rotates
        // NeoX-style (rotate_half). HEADNORM_ROPE's legacy pairing is GPT-J interleaved at hd 64
        // (GLM/Kimi k_rope, emitted elsewhere), so hd 64 must force the half split, on AMD too
        // (its hd-64 half-split arm pairs across lanes, lane ^ 32).
        let rope_pair = if hd == 64 {
            packet::dev::ROPE_PAIR_HALF
        } else {
            0
        };
        // HEADNORMROPE FOLD (PLOW_DECODE_HNR_FOLD; op_attention.cuh d_flash_decode `nrf`): no
        // HeadNormRope packets; each flash item norms+ropes its GF q heads into smem, and the item
        // whose split holds the new row writes k/v into the cache first. One item per KV head
        // (gqa == GF) and pos[]-addressed writes (n_batch_kv armed) are kernel preconditions.
        let hnr_fold = decode
            && !row_decode
            && fuse_qkv
            && l < n.hnrd.len()
            && emit_config::active()
                .decode_hnr_fold
                .is_some_and(|rows| t >= rows)
            && !fp8_kv
            && heads / kvh == gf
            && hd == 128
            && rope_pair == 0
            && (t > 1 || seq_rows);
        let c_qn = if fuse_hnr || hnr_fold {
            0 // no packet: the fold computes q's norm+rope in flash's staging
        } else {
            b.emit_dep(
                DevOp::HeadNormRope,
                hn_cus.clone(),
                hn_dep(c_q, nq, heads),
                |d| {
                    d.t[0] = n.q;
                    d.t[1] = n.qg;
                    d.t[2] = w.qn;
                    d.t[3] = cs;
                    d.t[4] = sn;
                    d.t[5] = n.pos;
                    d.i[0] = t;
                    d.i[1] = heads;
                    d.i[2] = hd;
                    d.i[3] = 0;
                    d.i[4] = qk_skip;
                    d.i[5] = rope_pair;
                    d.f[0] = c.eps;
                },
            )
        };
        // fp8-KV: the k/v norm STORES the cache as e4m3 with a per-row scale (t6). q is unchanged
        // (it is not cached — flash reads it as bf16), so it stays plain HeadNormRope.
        let hn_op = if fp8_kv {
            DevOp::HeadNormRopeFp8
        } else {
            DevOp::HeadNormRope
        };
        // [KV-PAIR FUSION] On a fused-QKV decode program k and v are the SAME instruction twice:
        // identical immediates (t / kvh / hd / skip / kvr / kvm / i6), the same block set, the
        // same Coarse dep on the one GEMV_QKV packet — and v carries no gamma, no cos, no sin.
        // ONE instruction with v's (out, in) in the spare t6/t7 and i7=1 computes exactly what
        // two did, and the chain loses one coarse gate per layer. A live coarse-gated op costs
        // 3.01 us on this packet (measured by injection: 30 and 90 duplicate live ops, slope
        // 3.01 us/op), so 30 layers is 0.090 ms of a 5.378 ms B=1 step.
        // t6 carries the fp8 per-row scale, so this needs bf16 KV.
        let span_kv = decode && n.rowslot != TENSOR_NONE;
        assert!(
            !span_kv || (fp8_kv && gemv_family && !fuse_hnr && !shared),
            "PLOW_EMIT_SPAN_VERIFY needs the FP8-KV GEMV decode family"
        );
        // The fused-V arm (`i[7] = 1`, t6/t7) exists only in interp_sm120.cu, which the sm89
        // and sm90a interpreters include; the AMD, Metal and CPU-golden HeadNormRope ignore
        // i[7], so there the V cache would never be written.
        let fuse_kv = decode
            && !fuse_hnr
            && !shared
            && !fp8_kv
            && (fuse_qkv || fuse_qkv_fp8)
            && c_k == c_v
            && qk_skip == v_skip
            && emit_config::active().fuse_kv_hnr
            && fuse_kv_hnr_target_supported();
        let scratch_kv = !gemv_family && !decode && !full && !shared && n.pf_sk != TENSOR_NONE;
        let c_kn = if fuse_hnr || shared || hnr_fold {
            0
        } else {
            b.emit_dep(hn_op, hn_cus.clone(), hn_dep(c_k, nk, kvh), |d| {
                d.t[0] = if scratch_kv { n.pf_sk } else { n.kc[l] };
                d.t[1] = n.kg;
                d.t[2] = w.kn;
                d.t[3] = cs;
                d.t[4] = sn;
                d.t[5] = n.pos;
                d.t[6] = if scratch_kv { n.pf_sks } else { n.kcs[l] };
                if span_kv {
                    d.t[7] = n.rowslot;
                }
                d.i[0] = t;
                d.i[1] = kvh;
                d.i[2] = hd;
                d.i[3] = 0;
                d.i[4] = qk_skip;
                d.i[5] = rope_pair;
                d.f[0] = c.eps;
                // j0 = the KV cache's row stride (the RING size on a sliding layer, or
                // `pf_scratch_rows` when writing the layer-shared transient prefill scratch);
                // j1 = the row mask (`KV_MASK_NONE` for linear scratch writes).
                d.j[0] = if scratch_kv { n.pf_scratch_rows } else { kvr };
                d.j[1] = if scratch_kv { KV_MASK_NONE } else { kvm };
                // BATCH>1 decode: i6 = n_batch_kv selects the per-sequence KV ring (each seq writes at
                // its own pos[t]). 0 for prefill/B=1 => legacy single-ring, byte-identical.
                //
                // UNDER A LADDER IT IS ARMED AT t == 1 TOO, and that is a correctness
                // requirement, not tidiness. The legacy arm takes its write row from `out_row0`,
                // a HOST-PATCHED immediate (`patch_kvrow`) that `decode_step_batched` never
                // writes — and a laddered blob is always a batched engine — so the one-row rung
                // would rewrite KV row 0 on every step. Armed, it reads `pos[0]`, which at one
                // row is the same address the legacy formula computes (`d_headnorm_rope`).
                if decode && (t > 1 || seq_rows) {
                    d.i[6] = t;
                }
                if fuse_kv {
                    // v's (out, in). t6 held the fp8 scale, TENSOR_NONE under bf16 KV.
                    d.t[6] = n.vc[l];
                    d.t[7] = v_src;
                    d.i[7] = 1;
                }
            })
        };
        if decode && !fuse_hnr && !shared && !hnr_fold {
            kv_rows.push(c_kn);
        }
        // v_norm: WEIGHTLESS (gamma NONE) and NO RoPE (cos NONE).
        // On a full layer V comes from the RAW k_proj output, so its producer is c_k (nk wgs).
        let vn_dep = if shared {
            Vec::new()
        } else if keqv {
            hn_dep(c_v, nk, kvh)
        } else {
            hn_dep(c_v, nv, kvh)
        };
        let c_vn = if fuse_kv {
            c_kn // ONE instruction writes both rows; i[3] (the write row) is shared
        } else if fuse_hnr || shared || hnr_fold {
            0
        } else {
            b.emit_dep(hn_op, hn_cus.clone(), vn_dep, |d| {
                d.t[0] = if scratch_kv { n.pf_sv } else { n.vc[l] };
                d.t[1] = v_src;
                d.t[5] = n.pos;
                d.t[6] = if scratch_kv { n.pf_svs } else { n.vcs[l] };
                if span_kv {
                    d.t[7] = n.rowslot;
                }
                d.i[0] = t;
                d.i[1] = kvh;
                d.i[2] = hd;
                d.i[3] = 0;
                d.i[4] = v_skip;
                d.f[0] = c.eps;
                d.j[0] = if scratch_kv { n.pf_scratch_rows } else { kvr };
                d.j[1] = if scratch_kv { KV_MASK_NONE } else { kvm };
                if decode && (t > 1 || seq_rows) {
                    d.i[6] = t;
                }
            })
        };
        if decode && !fuse_hnr && !shared && !fuse_kv && !hnr_fold {
            kv_rows.push(c_vn);
        }
        if n.dspark.is_some() && full && !shared {
            assert!(
                !fuse_hnr && !fuse_kv && c_kn != c_vn,
                "DSpark context clones separate K and V cache writers"
            );
            ds_writers = Some((*b.inst(c_kn), *b.inst(c_vn)));
        }

        // headnorm -> flash. A flash work item is (batch, head, split); it reads Q for its own
        // head and the KV cache for head/gqa. Every OTHER row of the cache was written by a
        // PREVIOUS decode step (a previous launch), so within this program flash depends only on
        // the three headnorms' work for its own head — not on all of them.
        let fa_dep = || -> Vec<Dep> {
            if hnr_fold {
                return vec![Dep::Coarse(c_q)];
            }
            if shared {
                return vec![Dep::Coarse(c_qn)];
            }
            if !gemv_family || row_decode {
                return vec![Dep::Coarse(c_qn), Dep::Coarse(c_kn), Dep::Coarse(c_vn)];
            }
            let nblk_f = all.len() as u32;
            let gqa = heads / kvh;
            let n_work = t * heads * ns; // d_flash_decode: n_batch * n_head * nsplit
            let mk = |kv: bool| -> Vec<Vec<u32>> {
                (0..nblk_f)
                    .map(|f| {
                        let mut s: Vec<u32> = (0..n_work)
                            .filter(|w| w % nblk_f == f) // the items THIS workgroup runs
                            .map(|w| {
                                let h = (w / ns) % heads;
                                let bb = w / (ns * heads);
                                if kv {
                                    headnorm_wg_of(nhn, bb * kvh + h / gqa)
                                } else {
                                    headnorm_wg_of(nhn, bb * heads + h)
                                }
                            })
                            .collect();
                        s.sort_unstable();
                        s.dedup();
                        s
                    })
                    .collect()
            };
            // Span mode: rows of one sequence read each other's K/V rows written in this launch,
            // so the K/V edges wait for every row's store (all heads' items, scales included).
            let kv_edge = |producer: u32| {
                if span_kv || row_decode {
                    Dep::Coarse(producer)
                } else {
                    Dep::Fine {
                        producer,
                        map: mk(true),
                    }
                }
            };
            let mut deps = vec![
                Dep::Fine {
                    producer: c_qn,
                    map: mk(false),
                },
                kv_edge(c_kn),
            ];
            // fuse_kv makes c_vn == c_kn: one producer, one edge (the K map is the V map).
            if c_vn != c_kn {
                deps.push(kv_edge(c_vn));
            }
            deps
        };
        // [MERGE-FOLD] per-layer arm: rides the NRF packet (its spare i1/i6 bits carry the two
        // handles), so it exists only where the hnr fold does. When on, the FlashMerge packet
        // below is NOT emitted — the last-arriving split workgroup merges in d_flash_decode's
        // epilogue and the packet's own coarse completion signal covers the merge, so o_proj
        // just re-points its dep at the flash op with no threshold change.
        let fuse_merge = fuse_hnr && n.mrgc != TENSOR_NONE;
        // See nv_decode_merge_fold: flash writes `n.at` itself, j[1] = at | mrgc << 16.
        let dec_fused = nv_fold && !row_decode;
        let mut c_fa = if fuse_hnr {
            // NRF fold packet: flash depends on the three RAW projections directly (the hnr
            // level is gone). Operands per the exec's unpacking map; kv_rows gets nothing —
            // the fold reads the write position from the kv_len TENSOR (qpos = len-1), so
            // these layers leave the per-step host-patch surface entirely.
            // FINE deps onto the RAW projections, per flash work item's heads — the same
            // per-head producer map the deleted HeadNormRopes carried. With a coarse dep the
            // fold measured +0.3% (flash waited the SLOWEST gemv workgroup where hnr had
            // started early); the fine map restores that overlap. Item mapping mirrors the
            // kernel: w -> (sp = w % ns, hg = (w/ns) % n_grp, b), WG f runs items w ≡ f (mod nblk).
            let nrf_dep = {
                let nblk_f = all.len() as u32;
                let n_grp = heads / gf;
                let n_work = t * n_grp * ns;
                let gqa = heads / kvh;
                let mkc = |q: bool, nblk_g: u32| -> Vec<Vec<u32>> {
                    (0..nblk_f)
                        .map(|f| {
                            let mut s: Vec<u32> = (0..n_work)
                                .filter(|w| w % nblk_f == f)
                                .flat_map(|w| {
                                    let h0 = ((w / ns) % n_grp) * gf;
                                    if q {
                                        gemv_wgs_for_cols(
                                            heads * hd,
                                            nblk_g,
                                            h0 * hd,
                                            (h0 + gf) * hd,
                                        )
                                    } else {
                                        let hkv = h0 / gqa;
                                        gemv_wgs_for_cols(
                                            kvh * hd,
                                            nblk_g,
                                            hkv * hd,
                                            (hkv + 1) * hd,
                                        )
                                    }
                                })
                                .collect();
                            s.sort_unstable();
                            s.dedup();
                            s
                        })
                        .collect()
                };
                vec![
                    Dep::Fine {
                        producer: c_q,
                        map: mkc(true, nq),
                    },
                    Dep::Fine {
                        producer: c_k,
                        map: mkc(false, nk),
                    },
                    Dep::Fine {
                        producer: c_v,
                        map: mkc(false, if keqv { nk } else { nv }),
                    },
                ]
            };
            b.emit_dep(DevOp::FlashDecode, all.clone(), nrf_dep, |d| {
                d.t[0] = n.opart;
                d.t[1] = n.mlpart;
                d.t[2] = n.qg; // RAW q projection
                d.t[3] = n.kc[l];
                d.t[4] = n.vc[l];
                d.t[5] = n.kvlen;
                d.t[6] = n.kg; // RAW k projection
                d.t[7] = v_src; // RAW v projection (= kg on k_eq_v layers)
                d.i[0] = t | (win << 8);
                d.i[1] = heads | (1 << 16); // bit16 = NRF flag (bit17 = skip_norm, 0 here)
                d.i[2] = kvh;
                d.i[3] = kvr | (ns << 20);
                d.i[4] = w.qn; // gamma_q handle
                d.i[5] = w.kn; // gamma_k handle
                d.i[6] = hd;
                d.i[7] = kvm;
                if fuse_merge {
                    // [MERGE-FOLD] handles in the layout's spare bits (every whole slot is
                    // taken): counter tensor in i1[18..32) — 14 bits, asserted — and the bf16
                    // attention output in i6[16..32). Zero = fold off on the exec side, and
                    // neither is ever tensor 0 (both are compiler-declared activations).
                    assert!(
                        n.mrgc != 0 && n.mrgc < (1 << 14),
                        "mrgc handle {} overflows i1[18..32)",
                        n.mrgc
                    );
                    assert!(
                        n.at != 0 && n.at < (1 << 16),
                        "at handle {} overflows i6[16..32)",
                        n.at
                    );
                    assert!(hd < (1 << 16), "hd {hd} collides with the packed at handle");
                    d.i[1] |= n.mrgc << 18;
                    d.i[6] |= n.at << 16;
                }
                d.f[0] = c.eps; // the scale slot, repurposed: attn_scale asserted 1.0
                d.j[0] = cs; // cos handle -> fj[1].u
                d.j[1] = sn; // sin handle -> fj[2].u
            })
        } else if gemv_family {
            let fa_op = if fp8_kv {
                DevOp::FlashDecodeFp8
            } else {
                DevOp::FlashDecode
            };
            b.emit_dep(fa_op, all.clone(), fa_dep(), |d| {
                d.t[0] = n.opart;
                d.t[1] = n.mlpart;
                d.t[2] = n.q;
                d.t[3] = n.kc[l];
                d.t[4] = n.vc[l];
                d.t[5] = n.kvlen;
                d.t[6] = n.kcs[l];
                d.t[7] = n.vcs[l]; // fp8-KV per-row scales (NONE in bf16 mode)
                                   // BATCH>1: n_batch = t (one query row per sequence, each with its own KV ring).
                if hnr_fold {
                    d.t[7] = n.hnrd[l];
                }
                d.i[0] = t;
                d.i[1] = heads;
                d.i[2] = kvh;
                d.i[3] = kvr;
                d.i[4] = win;
                d.i[5] = ns;
                d.i[6] = hd;
                d.i[7] = kvm;
                d.f[0] = c.attn_scale;
                // KV row-capacity for the PLOW_NV_KVBOUNDS trap: the b>=1 OOB read past an
                // under-sized KV allocation traps here instead of reading fluent wrong text. Set
                // only for B>1 so the B=1 packet stays byte-identical (j[0] default 0 => no check).
                if t > 1 {
                    d.j[0] = t * kvh * kvr;
                }
                if row_decode {
                    d.j[0] = n.rowslot_rows * kvh * kvr;
                }
                if span_kv {
                    // A row's slot is any engine slot, not a row of this rung.
                    assert!(!dec_fused, "span mode has no merge-fold arm");
                    d.j[0] = n.rowslot_rows * kvh * kvr;
                    d.j[1] = n.rowslot;
                }
                if dec_fused {
                    assert!(
                        n.at < (1 << 16) && n.mrgc < (1 << 16),
                        "fold handles overflow j[1]"
                    );
                    d.j[1] = n.at | (n.mrgc << 16);
                }
            })
        } else {
            let fa_op = if fp8_kv {
                DevOp::FlashPrefillFp8
            } else {
                DevOp::FlashPrefill
            };
            // sm_90a TMA K/V staging for the hd256 wgmma arm: t[7] carries the
            // GEN_TMAP_KV_PAIR handle. Safe overload: t[7] is the fp8-KV V-scale slot, and
            // the TMA arm is bf16-KV-only (the cubin #errors on the combination), so on a
            // bf16-KV packet the slot was always TENSOR_NONE.
            // T33: hd512 (full-attn) too — the stager is HD-generic (NSUB sub-tiles), and
            // k_eq_v just encodes the same base at both pair slots.
            let box_rows = if hd == 512
                && matches!(t, 4096 | 8192)
                && emit_config::active().gemma4_sm90_hd512_px4_bq64_role
            {
                16
            } else {
                32
            };
            let fa_tm = (tma_gemm && !fp8_kv && (hd == 256 || hd == 512) && !gemv_family)
                .then(|| tmap_kv(n.kc[l], n.vc[l], kvr, hd, kvh, box_rows));
            // Bidirectional media spans attend on the sliding layers only (Gemma-4: the full
            // layers stay causal), through the span-extent rows in i7's high half.
            let span_attention = if c.mm_spans && win > 0 {
                assert!(
                    fp8_kv && fused && ns == 1 && n.mm_span != 0 && n.mm_span < TENSOR_NONE,
                    "bidirectional media spans need the fused FP8-KV prefill attention (PLOW_FP8_KV)"
                );
                n.mm_span
            } else if c.encoder && !decode {
                assert!(
                    !fp8_kv && fused && ns == 1,
                    "encoder attention needs the fused one-split bf16-KV prefill"
                );
                n.enc_span[usize::from(full)]
            } else {
                0
            };
            // Encoder: keys `q - (window+1)/2 + 1 ..= q + span` (T5Gemma2's bidirectional local
            // window); a full layer sees its whole segment.
            let att_win = match (c.encoder && !decode, full) {
                (true, true) => t,
                (true, false) => c.window.div_ceil(2),
                _ => win,
            };
            let fa_deps: Vec<u32> = if shared {
                vec![c_qn]
            } else if c_vn == c_kn {
                vec![c_qn, c_kn]
            } else {
                vec![c_qn, c_kn, c_vn]
            };
            b.emit(fa_op, all.clone(), &fa_deps, |d| {
                d.t[0] = n.opart;
                d.t[1] = n.mlpart;
                d.t[2] = n.q;
                d.t[3] = n.kc[l];
                d.t[4] = n.vc[l];
                d.t[6] = n.kcs[l];
                d.t[7] = n.vcs[l]; // fp8-KV per-row scales (NONE in bf16 mode)
                if let Some(h) = fa_tm {
                    d.t[7] = h;
                    if fused && n.fa_ws != TENSOR_NONE {
                        d.t[1] = n.fa_ws;
                    }
                }
                // Fused epilogue: t[5] is the final bf16 attention output (n.at). When !fused
                // it stays NONE and flash_prefill writes the f32 partial for d_flash_merge.
                if fused {
                    d.t[5] = n.at;
                }
                // n_head is THIS RANK's sharded head count under TP (§3a): Q/O buffers hold
                // heads=c.heads/tp heads and flash_merge reads the same `heads`. Passing the
                // unsharded c.heads here read past the sharded Q buffer (the prefill-TP bug).
                d.i[0] = t;
                d.i[1] = t;
                d.i[2] = heads;
                d.i[3] = kvh;
                d.i[4] = 0;
                d.i[5] = att_win;
                d.i[6] = hd;
                d.i[7] = ns | span_attention << 16;
                d.f[0] = c.attn_scale;
                d.j[0] = kvr;
                d.j[1] = kvm; // head-major; RING on a sliding layer
            })
        };
        if !gemv_family && b.packed_prefill_segments() {
            b.isolate(c_fa);
        }
        // STAGED SLIDING PREFILL (`stage_rows`): stage k writes rows [k*S, (k+1)*S) of every
        // request (its own slot mask) and attends them (its own span table) before stage k+1
        // writes, so the ring holds `window + S - 1` rows instead of a whole request chunk while
        // the projections still run the full launch. The runtime binds each stage's tables by
        // position (`packed_prefill::stage_map`), which its validate proves.
        let stages = match stage_rows(c) {
            Some(s) if !gemv_family && !decode && !full && !shared && !amd && !c.encoder => {
                t.min(request_chunk(c.window)).div_ceil(s)
            }
            _ => 1,
        };
        if stages > 1 {
            assert!(
                fused && c_kn != c_vn,
                "staged prefill needs the fused attention epilogue and separate K/V writers"
            );
            let (dk, dv) = (b.deps_of(c_kn), b.deps_of(c_vn));
            for _ in 1..stages {
                let gate = Dep::Coarse(c_fa);
                let kn = b.repeat(c_kn, [dk.clone(), vec![gate.clone()]].concat(), |_| {});
                let vn = b.repeat(c_vn, [dv.clone(), vec![gate]].concat(), |_| {});
                let deps = vec![Dep::Coarse(c_qn), Dep::Coarse(kn), Dep::Coarse(vn)];
                c_fa = b.repeat(c_fa, deps, |_| {});
            }
        }
        // When fused, flash_prefill already wrote the normalized bf16 to n.at, so there is no
        // FlashMerge op and o_proj depends on the flash op directly. Coarse: n.at row r needs
        // every head of its q-tile, which is spread across the flash workgroups.
        let attn_deps = if fused || fuse_merge || dec_fused {
            vec![c_fa]
        } else {
            // `flash_merge_map` and `d_flash_merge` both RE-DERIVE the D-chunk split from this
            // length. Widening past `t*heads` (dsplit > 1) MEASURED SLOWER on MI355X Gemma-4-31B
            // decode (+0.555 ms/token at dsplit=8): it widens o_proj's coarse gate.
            let mg_cus: Vec<u32> = (0..(t * heads).min(n_cu).max(1)).collect();
            let fill = |d: &mut DevInst| {
                d.t[0] = n.at;
                d.t[1] = n.opart;
                d.t[2] = n.mlpart;
                d.i[0] = t;
                d.i[1] = heads;
                d.i[2] = ns;
                d.i[3] = hd;
            };
            // A merge workgroup folds the `ns` partials of its own (row, head) and reads
            // nothing else, so make it wait for exactly those flash slices instead of all 256.
            let map = flash_merge_map(
                t * heads,
                ns,
                if gemv_family { 1 } else { FLASH_Q_TILE_ROWS },
                heads,
                all.len() as u32,
                mg_cus.len() as u32,
            );
            vec![b.emit_dep(
                DevOp::FlashMerge,
                mg_cus,
                vec![Dep::Fine {
                    producer: c_fa,
                    map,
                }],
                fill,
            )]
        };

        // o_proj is ROW-parallel: input = this rank's qd heads, output =
        // the FULL H-vector but only a PARTIAL sum (this rank's head contribution). Under TP it
        // writes that partial into the peer-mapped og_tp slot and an XReduce sums the N peers'
        // partials into the replicated `og` that NormResidual consumes — all-reduce #1 of the layer.
        // proj() picks the fp8 (GemvFp8) arm on the decode fp8 path via the wo8/so operands.
        // w8a8: quant the (qd-width) attention output feeding o_proj.
        // J2: attention over all rows is complete; the post-attention part is row-split again.
        if hj {
            join();
            b.host_join();
        }
        let o_deps = if w8a8 {
            vec![quant(b, n.xqo, n.aso, n.at, qd, attn_deps[0])]
        } else {
            attn_deps
        };
        let c_o = if tp > 1 {
            let c_op = proj(
                b,
                n.og_tp,
                n.at,
                w.wo,
                w.wo8,
                w.so,
                w.bo,
                n.xqo,
                n.aso,
                t,
                c.hidden,
                qd,
                TENSOR_NONE,
                all.clone(),
                &o_deps,
            );
            emit_xreduce(b, &mut xgate, decode, &xr_cus, c_op, n.og, xr_elems, tp, 0)
        } else if norm_fold {
            // AddNorm fold producer: x += o in place, hn = x * post_attention_layernorm gamma.
            let co = b.emit(DevOp::Gemv, all.clone(), &o_deps, |d| {
                d.t[0] = n.hn;
                d.t[1] = n.at;
                d.t[2] = w.wo;
                d.t[3] = n.x;
                d.t[4] = w.g_pa;
                d.t[5] = n.nfp;
                d.i[0] = tg;
                d.i[1] = c.hidden;
                d.i[2] = qd;
                d.i[3] = 8;
            });
            rec(co);
            co
        } else {
            let co = proj(
                b,
                n.og,
                n.at,
                w.wo,
                w.wo8,
                w.so,
                w.bo,
                n.xqo,
                n.aso,
                tg,
                c.hidden,
                qd,
                TENSOR_NONE,
                all.clone(),
                &o_deps,
            );
            rec(co);
            if hj {
                hetero.unwrap().borrow_mut().ane = Some(hetero::AneLane {
                    kind: "post".into(),
                    layer: l as u32,
                });
            }
            co
        };
        // FIRST RESIDUAL + PRE-MLP NORM — the biggest structural fork.
        //   Gemma SANDWICH: x = x + post_attn_norm(o); then hn = pre_feedforward_norm(x).
        //   Llama/Qwen PRE-NORM: x = x + o (plain); then hn = post_attention_layernorm(x).
        // Gemma applies its post-attn norm to the ATTENTION OUTPUT before the add; Llama/Qwen add
        // the raw output and normalize the residual stream going INTO the MLP.
        let gemma = c.arch.is_gemma();
        // Pre-MLP norm. Gemma: sandwich (NormResidual) then a separate pre-FF norm. Qwen/Llama
        // decode: x += o, then post_attention_layernorm(x) — fused into ONE AddNorm. Qwen/Llama
        // prefill keeps the split (T rows already parallelise the norm; a parallel agent owns it).
        let mut nrn1_fold = false;
        let c_pf = if norm_fold {
            c_o
        } else if fuse_norm && seam_fused(b, w.g_pa) {
            b.emit(DevOp::AddNorm, rows.clone(), &[c_o], |d| {
                d.t[0] = n.hn;
                d.t[1] = n.x;
                d.t[2] = n.x;
                d.t[3] = n.og;
                d.t[4] = w.g_pa;
                d.i[0] = t;
                d.i[1] = c.hidden;
                d.f[0] = c.eps;
            })
        } else if gfuse && fuse_nrn {
            // NRN1 FOLD: the sandwich packet is computed inside the GemvGluFp8's staging instead
            // (fj[2].u; gemv_nrn_lds). `fuse_nrn` implies fp8 + the staged-LDS bound, so the GLU
            // below is guaranteed to be the GemvGluFp8 arm this fold lives in. One packet, so no
            // sibling race — its slice 0 stores the residual to n.xr, which the NRN2 fold in the
            // next layer's q/k/v reads back. The GLU's dep becomes o_proj directly: one fewer
            // serial gate on the decode chain.
            nrn1_fold = true;
            c_o
        } else if gfuse && seam_fused(b, w.g_pf) {
            // x = x + post_attn_norm(o); hn = pre_feedforward_norm(x) — Gemma sandwich in ONE packet.
            // Under the NRN fold the residual PING-PONGS: this packet writes its residual to
            // `n.xr`, which the folded NRN2 inside the next layer's q/k/v reads back and stores
            // to `n.x` — never in place, because the q/k/v trio is concurrent (see fuse_nrn).
            b.emit(DevOp::NormResidualNorm, rows.clone(), &[c_o], |d| {
                d.t[0] = n.hn;
                d.t[1] = if fuse_nrn { n.xr } else { n.x };
                d.t[2] = n.x;
                d.t[3] = n.og;
                d.t[4] = w.g_pa;
                d.t[5] = w.g_pf;
                d.i[0] = t;
                d.i[1] = c.hidden;
                d.f[0] = c.eps;
                d.f[1] = 1.0;
            })
        } else {
            let c_r1 = if gemma {
                b.emit(DevOp::NormResidual, rows_g.clone(), &[c_o], |d| {
                    d.t[0] = n.x;
                    d.t[1] = n.x;
                    d.t[2] = n.og;
                    d.t[3] = w.g_pa;
                    d.i[0] = tg;
                    d.i[1] = c.hidden;
                    d.f[0] = c.eps;
                    d.f[1] = 1.0;
                })
            } else {
                b.emit(DevOp::Residual, elem(tg * c.hidden), &[c_o], |d| {
                    d.t[0] = n.x;
                    d.t[1] = n.x;
                    d.t[2] = n.og;
                    d.i[0] = tg * c.hidden;
                    d.f[0] = 1.0;
                })
            };
            rec(c_r1);
            let pre_mlp_norm = if gemma { w.g_pf } else { w.g_pa };
            let cpf = b.emit(DevOp::RmsNorm, rows_g.clone(), &[c_r1], |d| {
                d.t[0] = n.hn;
                d.t[1] = n.x;
                d.t[2] = pre_mlp_norm;
                if qnorm_fuse {
                    d.t[3] = n.xqh; // fused w8a8 activation quant (T11) — see the pre-qkv site
                    d.t[4] = n.ash;
                }
                d.i[0] = tg;
                d.i[1] = c.hidden;
                d.f[0] = c.eps;
            });
            rec(cpf);
            cpf
        };
        let (mlp_src, mlp_g) = (n.hn, TENSOR_NONE);
        let mlp_start = b.n_insts() as u32;
        // GATE|UP AS ONE GEMV WITH A FUSED GLU EPILOGUE -- the fusion every BLAS ships.
        //
        // gate and up read the same x and have the same shape, so one GEMV can compute BOTH
        // halves of its own output columns and apply act(gate)*up as it writes them. The GLU is
        // then output-stationary: the workgroup owning column n is the only one that touches it,
        // so the GLU runs exactly once per element and NOTHING is replicated. Three packets
        // (gemv, gemv, glu) collapse to one, and the GLU's global gate -- which 250 of 256 CUs
        // stalled behind, it ran on 6 workgroups -- disappears with it.
        //
        // The DIRECTION is the whole thing. Folding the GLU into the *down* GEMV's LDS staging
        // instead (the consumer's PROLOGUE) was measured at a 39x LOSS: `fu` is down's K
        // dimension, so all 256 of its workgroups stage the whole of it and each recomputes the
        // entire GLU. Fuse into the producer's EPILOGUE, never into the consumer's PROLOGUE.
        //
        // Needs x staged on-chip (its A-operand is read once per output column), so it is a
        // decode-path op; prefill keeps the tiled GEMM triple, where the GLU amortises anyway.
        // Prefill fuses too, via the GEMM epilogue (DevOp::GemmGlu) -- same fusion, same law.
        // The GEMV form needs x staged on-chip; the GEMM form has no such constraint, it just
        // stages a different B tile. Requires the 256x256 tile (its SN axis is what carries
        // gate-vs-up), so only when pick_tile would have chosen Gemm anyway.
        // gate/up are COLUMN-parallel (inter_l lanes on this rank); the GLU is elementwise on the
        // rank's own lanes, so no communication. `c_gl` is the dependency feeding down_proj.
        // Same backend-specific bound as `fuse_qkv` above.
        let glu_fused = !affine_q4
            && gemv_family
            && gemv_fused_input_fits(amd, t, c.hidden)
            && !emit_config::active().decode_cublaslt_at(t)
            && !emit_config::active().decode_native_tc;
        let gemma4_glu_role = !gemv_family
            && emit_config::active().gemma4_sm90_gemm_glu_role
            && gemma4_gemm_glu_role::exact_shape(tg, inter_l, c.hidden);
        let gemma4_w8a8_glu_role = !gemv_family
            && w8a8
            && emit_config::active().gemma4_sm90_w8a8_gemm_glu_role
            && gemma4_w8a8_gemm_glu_role::exact_shape(tg, inter_l, c.hidden);
        let gemm_glu = !affine_q4
            && !gemv_family
            && gemma4_w8a8_gemm_glu_role::select_fused(
                gemma4_gemm_glu_role::select_fused(
                    // PLOW_NO_GLU_FUSE is an OBJECT constraint, so it outranks what the rewrite
                    // extracted: the fused body's 128 accumulators do not fit the 128-register
                    // FATLITE launch, FATLITE compiles the GemmGlu arm out, and the GLU role object
                    // covers only its own rungs. Asking the rewrite first emitted GemmGlu at every
                    // rung and the 12B's 128-row prefill trapped on its first launch.
                    !(!emit_is_amd() && emit_config::active().no_glu_fuse)
                        && rewrite_lower::fused(b, rewrite_lower::Lowering::GatedMlp, w.wg)
                            .unwrap_or_else(|| glu_fusion_wins(tg, inter_l, c.hidden, n_cu)),
                    gemma4_glu_role,
                    tg,
                    inter_l,
                    c.hidden,
                ),
                gemma4_w8a8_glu_role,
                tg,
                inter_l,
                c.hidden,
            );
        // w8a8: quant the (hidden-width) pre-FF norm output feeding gate/up. Reuses xqh/ash (q/k/v
        // already consumed them; the c_pf→o_proj→flash→qkv chain serializes the reuse). Inert
        // (returns c_pf) off the w8a8 path, so glu_fused/bf16 arms below keep their c_pf dep.
        // P9 hoist: emit the MoE router (score + topk) BEFORE the dense-MLP packets. Streams
        // execute in emission order per block, so with the router emitted after the MLP the
        // score/topk blocks only reach it once their dense slices retire — serializing
        // dense + router + expert-GLU. Hoisting turns that into max(dense, router) + GLU.
        // The DAG (deps: c_pf only) is unchanged; only stream position moves.
        let c_rt_hoist = if c.moe && decode {
            let root = (c.hidden as f32).powf(-0.5);
            Some(emit_gemma_moe_router(
                b,
                c_pf,
                n.moe_tab,
                n.x,
                w.rproj,
                w.rscale,
                w.rpes,
                n.moe_rscore,
                c.hidden,
                c.n_exp,
                c.top_k,
                root,
                c.eps,
                gemma_moe_router_split_plan(n_cu, c.n_exp, t),
                t,
            ))
        } else {
            None
        };
        // PLOW_GEMMA_MOE_GQ_HOIST: queue the router tail right behind its score slices. The
        // global queue ranks it one step later than the dense GLU, so every workgroup claimed a
        // dense slice first and the tail sat unclaimed (measured 3-16 us/layer at B=4..16) on
        // the path the expert GLU waits on. Order-only.
        let gq_hoist = decode && emit_config::active().gemma_moe_gq_hoist;
        if let (Some(c_rt), true) = (c_rt_hoist, gq_hoist) {
            b.gq_hoist(c_rt);
        }
        // PLOW_QNORM_FUSE: the pre-FF RmsNorm carried the quant (t3/t4) — c_pf IS it. The
        // fuse_norm (decode) arm never fuses, so only the RmsNorm branch can set qnorm_fuse.
        let dmlp = if qnorm_fuse {
            c_pf
        } else {
            quant(b, n.xqh, n.ash, mlp_src, c.hidden, c_pf)
        };
        let c_gl = if glu_fused {
            // FP8 decode: gate|up fused GEMV+GLU on fp8 weights, each with its own dequant scale.
            if fp8 {
                b.emit(DevOp::GemvGluFp8, gemv_wg_cap(all.clone()), &[c_pf], |d| {
                    d.t[0] = n.fu;
                    d.t[1] = if nrn1_fold { n.x } else { mlp_src };
                    d.t[2] = w.wg8;
                    d.t[5] = w.wu8;
                    d.t[3] = w.sg;
                    d.t[4] = w.su;
                    d.i[0] = t;
                    d.i[1] = inter_l;
                    d.i[2] = c.hidden;
                    d.i[5] = c.mlp_act; // 0 GeGLU (Gemma), 1 SwiGLU (Llama/Qwen)
                    if nrn1_fold {
                        // NRN1 fold operands (see exec_gemv_glu_fp8): resid_out/b/gammas as
                        // TENSOR HANDLES in the free integer slots; the flag rides fj[2].u (j1).
                        d.i[3] = n.xr; // resid_out: the ping-pong twin NRN2's fold reads
                        d.i[4] = n.og; // b: the attention output
                        d.i[6] = w.g_pa; // gamma_b (post-attention norm)
                        d.i[7] = w.g_pf; // gamma_n (pre-feedforward norm)
                        d.f[0] = c.eps;
                        d.f[1] = 1.0; // NRN1's layer scale is always 1
                        d.j[1] = 1;
                    }
                })
            } else if mx4 {
                // w.wg8/wu8 and w.sg/su carry the mxfp4 twins (e2m1 rows + E8M0 scale rows).
                b.emit(
                    DevOp::GemvGluMxfp4,
                    gemv_wg_cap(all.clone()),
                    &[c_pf],
                    |d| {
                        d.t[0] = n.fu;
                        d.t[1] = mlp_src;
                        d.t[2] = w.wg8;
                        d.t[5] = w.wu8;
                        d.t[3] = w.sg;
                        d.t[4] = w.su;
                        d.i[0] = t;
                        d.i[1] = inter_l;
                        d.i[2] = c.hidden;
                        d.i[5] = c.mlp_act;
                    },
                )
            } else {
                b.emit(DevOp::GemvGlu, all.clone(), &[c_pf], |d| {
                    d.t[0] = n.fu;
                    d.t[1] = if nrn1_fold { n.x } else { mlp_src };
                    d.t[2] = w.wg;
                    d.t[5] = w.wu;
                    d.i[0] = t;
                    d.i[1] = inter_l;
                    d.i[2] = c.hidden;
                    d.i[5] = c.mlp_act; // 0 GeGLU (Gemma), 1 SwiGLU (Llama/Qwen)
                    if norm_fold {
                        d.t[7] = n.nfp; // AddNorm fold consumer: scale by 1/rms
                        d.f[0] = c.eps;
                    }
                    if nrn1_fold {
                        d.i[3] = n.xr; // resid_out: the ping-pong twin NRN2's fold reads
                        d.i[4] = n.og; // b: the attention output
                        d.i[6] = w.g_pa; // gamma_b (post-attention norm)
                        d.i[7] = w.g_pf; // gamma_n (pre-feedforward norm)
                        d.f[0] = c.eps;
                        d.f[1] = 1.0; // NRN1's layer scale is always 1
                        d.j[1] = 1;
                    }
                })
            }
        } else if gemm_glu && fp8 {
            // PREFILL fp8 GLU: w8a16 (default cubin) OR w8a8 (PLOW_NV_W8A8 cubin), same GEMM_GLU_FP8
            // opcode. w8a16: A bf16 (t1=mlp_src), Wg/Wu e4m3 (t2/t5), per-channel g/u scales (t4/t6).
            // w8a8: A e4m3 (t1=xqh) + per-row a_scale (t3=ash); Wg/Wu e4m3 + g/u scales — the
            // epilogue folds a_scale*sg (and a_scale*su) into both streams. Same fusion law.
            // sm_90a TMA GLU ring (see `tmap`): w8a8 only, 3 e4m3 maps in i6/i7/i3.
            let tmg8 = (tma_gemm && w8a8).then(|| {
                (
                    tmap8(n.xqh, t, c.hidden),
                    tmap8(w.wg8, inter_l, c.hidden),
                    tmap8(w.wu8, inter_l, c.hidden),
                )
            });
            let cg = b.emit(DevOp::GemmGluFp8, all.clone(), &[dmlp], |d| {
                d.t[0] = n.fu;
                d.t[2] = w.wg8;
                d.t[5] = w.wu8;
                d.t[4] = w.sg;
                d.t[6] = w.su;
                if w8a8 {
                    d.t[1] = n.xqh;
                    d.t[3] = n.ash;
                } else {
                    d.t[1] = mlp_src;
                }
                d.i[0] = tg;
                d.i[1] = inter_l;
                d.i[2] = c.hidden;
                d.i[5] = c.mlp_act; // 0 GeGLU (Gemma), 1 SwiGLU (Llama/Qwen)
                if let Some((ma, mg, mu)) = tmg8 {
                    d.i[6] = ma;
                    d.i[7] = mg;
                    d.i[3] = mu;
                }
            });
            if gemma4_w8a8_glu_role {
                b.keep_single_grid(cg);
            }
            rec(cg);
            cg
        } else if mx4_pf && !gemv_family && glu_fusion_wins_mxfp4(t, inter_l, c.hidden, n_cu) {
            // PREFILL fp4 GLU (op 113): gate|up as two e2m1 matrices with their own E8M0 scale
            // rows, SwiGLU/GeGLU fused in the epilogue. Same slot map as the decode twin (92).
            assert!(
                w.wg8 != TENSOR_NONE && w.sg != TENSOR_NONE,
                "mxfp4 prefill GLU has no fp4 twin"
            );
            let cg = b.emit(DevOp::GemmGluMxfp4, all.clone(), &[c_pf], |d| {
                d.t[0] = n.fu;
                d.t[1] = mlp_src;
                d.t[2] = w.wg8;
                d.t[5] = w.wu8;
                d.t[3] = w.sg;
                d.t[4] = w.su;
                d.i[0] = tg;
                d.i[1] = inter_l;
                d.i[2] = c.hidden;
                d.i[5] = c.mlp_act;
            });
            rec(cg);
            cg
        } else if gemm_glu && !mx4_pf {
            // Not under mx4_pf: the bf16 gate/up weights are no longer declared, so the shapes the
            // fp4 GLU epilogue does not cover (op 113 is 256x256 only) must take the UNFUSED fp4
            // pair below, not this arm with two TENSOR_NONE weights.
            // sm_90a TMA GLU ring: bf16 maps in i6/i7/i3.
            let tmg = tma_gemm.then(|| {
                (
                    tmap(mlp_src, t, c.hidden),
                    tmap(w.wg, inter_l, c.hidden),
                    tmap(w.wu, inter_l, c.hidden),
                )
            });
            let cg = b.emit(DevOp::GemmGlu, all.clone(), &[c_pf], |d| {
                d.t[0] = n.fu;
                d.t[1] = mlp_src;
                d.t[2] = w.wg;
                d.t[5] = w.wu;
                d.i[0] = tg;
                d.i[1] = inter_l;
                d.i[2] = c.hidden;
                d.i[5] = c.mlp_act; // 0 GeGLU (Gemma), 1 SwiGLU (Llama/Qwen)
                if let Some((ma, mg, mu)) = tmg {
                    d.i[6] = ma;
                    d.i[7] = mg;
                    d.i[3] = mu;
                }
            });
            if gemma4_glu_role {
                b.keep_single_grid(cg);
            }
            rec(cg);
            cg
        } else {
            // gate and up: same argument as q/k/v -- independent, so disjoint CU sets.
            let (cg, cu) = if gemv_family {
                split2(n_cu, 1, 1)
            } else {
                split2(n_cu, tiles(tg, inter_l), tiles(tg, inter_l))
            };
            let c_g = proj(
                b,
                n.gt,
                mlp_src,
                w.wg,
                w.wg8,
                w.sg,
                w.bg,
                n.xqh,
                n.ash,
                tg,
                inter_l,
                c.hidden,
                mlp_g,
                cg,
                &[dmlp],
            );
            rec(c_g);
            let c_u = proj(
                b,
                n.ut,
                mlp_src,
                w.wu,
                w.wu8,
                w.su,
                w.bu,
                n.xqh,
                n.ash,
                tg,
                inter_l,
                c.hidden,
                mlp_g,
                cu,
                &[dmlp],
            );
            rec(c_u);
            if glu_quant_fuse {
                // T11 GLU-INTO-QUANT: one row-owning packet computes fu = act(g)*u AND its
                // fp8 quant (QuantFp8 t3/t4/i2 — see d_quant_fp8), deleting the elementwise
                // Glu packet + gate + the inter-width fu re-read. bf16-rounded before quant,
                // so token-identical to the split form.
                b.emit(DevOp::QuantFp8, rows.clone(), &[c_g, c_u], |d| {
                    d.t[0] = n.xqi;
                    d.t[1] = n.fu;
                    d.t[2] = n.asi;
                    d.t[3] = n.gt;
                    d.t[4] = n.ut;
                    d.i[0] = t;
                    d.i[1] = inter_l;
                    d.i[2] = c.mlp_act; // 0 GeGLU (Gemma), 1 SwiGLU
                })
            } else {
                let cgl = b.emit(DevOp::Glu, elem(tg * inter_l), &[c_g, c_u], |d| {
                    d.t[0] = n.fu;
                    d.t[1] = n.gt;
                    d.t[2] = n.ut;
                    d.i[0] = tg * inter_l;
                    d.i[1] = c.mlp_act; // 0 GeGLU (Gemma), 1 SwiGLU
                });
                rec(cgl);
                cgl
            }
        };
        // down_proj is ROW-parallel (input = inter_l lanes) → a PARTIAL H-vector. Under TP it
        // writes dg_tp and an XReduce sums the N peers into `dg` — all-reduce #2 of the layer,
        // at the second NormResidual boundary. proj() picks the fp8
        // (GemvFp8) arm on the decode fp8 path via the wd8/sd operands.
        // w8a8: quant the (inter-width) GLU output feeding down_proj.
        // glu_quant_fuse (+ unfused GLU): c_gl IS the fused GLU+quant packet above.
        let dfu = if glu_quant_fuse && !glu_fused && !gemm_glu {
            c_gl
        } else {
            quant(b, n.xqi, n.asi, n.fu, inter_l, c_gl)
        };
        let c_d = if tp > 1 {
            let c_dp = proj(
                b,
                n.dg_tp,
                n.fu,
                w.wd,
                w.wd8,
                w.sd,
                w.bd,
                n.xqi,
                n.asi,
                t,
                c.hidden,
                inter_l,
                TENSOR_NONE,
                all.clone(),
                &[dfu],
            );
            emit_xreduce(
                b, &mut xgate, decode, &xr_cus, c_dp, n.dg, xr_elems, tp, slot_b,
            )
        } else if norm_fold && l + 1 < block.end {
            // AddNorm fold producer: x += down in place, hn = x * the next input_layernorm gamma.
            let cd = b.emit(DevOp::Gemv, all.clone(), &[dfu], |d| {
                d.t[0] = n.hn;
                d.t[1] = n.fu;
                d.t[2] = w.wd;
                d.t[3] = n.x;
                d.t[4] = n.lw[l + 1].g_in;
                d.t[5] = n.nfp;
                d.i[0] = tg;
                d.i[1] = c.hidden;
                d.i[2] = inter_l;
                d.i[3] = 8;
            });
            rec(cd);
            cd
        } else {
            let cd = proj(
                b,
                n.dg,
                n.fu,
                w.wd,
                w.wd8,
                w.sd,
                w.bd,
                n.xqi,
                n.asi,
                tg,
                c.hidden,
                inter_l,
                TENSOR_NONE,
                all.clone(),
                &[dfu],
            );
            rec(cd);
            cd
        };
        // ===== Gemma-4 26B-A4B MoE branch (decode, B=1) =====
        // The dense MLP above produced `n.dg`. The MoE block adds a routed-expert branch and sums
        // the two through the sandwich: combined = post_ffn_norm(post_ffn_1(dense) + post_ffn_2(moe)).
        // Router & experts both read the RESIDUAL (n.x, set by c_pf), NOT the pre-MLP norm. The
        // second residual below then consumes `ffn_out` (= moe_comb) instead of n.dg.
        // P9 op72: when the MoE tail is fused (combine+resid+next-norm in one packet), this
        // carries its counter and the SECOND RESIDUAL block below is skipped entirely.
        let mut moe_fused_tail: Option<u32> = None;
        let (ffn_out, c_d) = if c.moe {
            let root = (c.hidden as f32).powf(-0.5);
            // BATCH>1 DECODE: `t` IS the batch B here. Every decode MoE op carries B in a spare
            // immediate, emitted only when B>1 so the B=1 packet stays byte-identical. The routed
            // work space becomes B*k slots; the kernels sweep it CHANNEL-MAJOR so slots that share
            // an expert read that expert's weight rows once from HBM (op_moe.cuh ordering note).
            let nb = if decode && t > 1 { t } else { 0 };
            assert!(
                !decode || t <= 128,
                "MoE decode batch is capped at 128 (per-CTA inv[] scratch, PLOW_MOE_MAXB)"
            );
            if decode {
                // h1 = post_feedforward_layernorm_1(dense MLP output)
                let c_h1 = b.emit(DevOp::RmsNorm, rows.clone(), &[c_d], |d| {
                    d.t[0] = n.moe_h1;
                    d.t[1] = n.dg;
                    d.t[2] = w.g_pf1;
                    d.i[0] = t;
                    d.i[1] = c.hidden;
                    d.f[0] = c.eps;
                });
                // router(residual): weightless-rms -> ·scale·root -> softmax -> top-k (lowest-id tie)
                // -> norm_topk -> ·per_expert_scale -> routing_table[k]. The default remains the
                // historical one-block opcode. The opt-in split scores eight experts per CTA, then a
                // one-CTA tail performs the exact serial softmax/top-k/gate ordering.
                let c_rt = c_rt_hoist.expect("router hoisted before dense MLP for moe");
                let _ = root;
                // Expert gate/up (fused) -> mfu[k,I]; expert down + gate scale -> part[k,H].
                // GluNorm fusion (op 71): fuse the pre-feedforward-norm-2 INTO the expert GLU,
                // eliminating a separate RmsNorm op + counter gate. Each CTA redundantly computes
                // the RMS of the residual (5.6 KB @ H=2816, hot in L2 from the router read).
                // Falls back to separate norm + GLU when fp8 (no fused fp8 variant yet).
                let glu_cus: Vec<u32> = (0..n_cu).collect();
                let down_cus: Vec<u32> = (0..n_cu).collect();
                let mut moe_dec_group: Option<u32> = None;
                let _glu_op = if fp8 {
                    DevOp::MoeExpertGluGemmaFp8
                } else {
                    DevOp::MoeExpertGluNormGemma
                };
                let c_dn = if mx4 {
                    // MXFP4 experts: separate norm, then the GPT-OSS flat-expert ops (147/148)
                    // over Gemma's route table; layout 1 = gate rows [0,I) then up rows [I,2I).
                    let c_xn2_local = b.emit(DevOp::RmsNorm, rows.clone(), &[c_pf], |d| {
                        d.t[0] = n.moe_xn2;
                        d.t[1] = n.x;
                        d.t[2] = w.g_pre2;
                        d.i[0] = t;
                        d.i[1] = c.hidden;
                        d.f[0] = c.eps;
                    });
                    let c_glu = b.emit(DevOp::MoeGluMx, glu_cus, &[c_rt, c_xn2_local], |d| {
                        d.t[0] = n.moe_mfu;
                        d.t[1] = n.moe_xn2;
                        d.t[2] = n.moe_tab;
                        d.t[3] = w.egu8;
                        d.t[4] = w.egus;
                        d.i[0] = c.top_k;
                        d.i[1] = c.moe_inter / c.tp;
                        d.i[2] = c.hidden;
                        d.i[3] = c.n_exp;
                        d.i[4] = 1;
                        d.i[5] = c.mlp_act;
                        d.i[6] = nb;
                    });
                    vec![b.emit(DevOp::MoeDownMx, down_cus, &[c_glu], |d| {
                        d.t[0] = n.moe_part;
                        d.t[1] = n.moe_mfu;
                        d.t[2] = n.moe_tab;
                        d.t[3] = w.edn8;
                        d.t[4] = w.edns;
                        d.i[0] = c.top_k;
                        d.i[1] = c.hidden;
                        d.i[2] = c.moe_inter / c.tp;
                        d.i[3] = c.n_exp;
                        d.i[6] = nb;
                    })]
                } else {
                    let c_glu = if fp8 {
                        // fp8 path: separate norm + expert GLU (no fused fp8 norm variant).
                        // When PLOW_GEMMA_MOE_DEC_GROUP is set on W8A8, emit the align op and
                        // attach the align handles to GLU/DOWN so PLOW_EMIT_MOE_DEC_LT can route
                        // wide decode rungs through cuBLASLt FP8 grouped GEMMs while narrow rungs
                        // (and non-Lt runtimes) run the native FP8 bodies untouched.
                        let c_xn2_local = b.emit(DevOp::RmsNorm, rows.clone(), &[c_pf], |d| {
                            d.t[0] = n.moe_xn2;
                            d.t[1] = n.x;
                            d.t[2] = w.g_pre2;
                            d.i[0] = t;
                            d.i[1] = c.hidden;
                            d.f[0] = c.eps;
                        });
                        // The expert GLU's other input: same queue starvation as the router tail.
                        if gq_hoist {
                            b.gq_hoist(c_xn2_local);
                        }
                        let grp = emit_config::active().gemma_moe_dec_group.filter(|_| {
                            emit_config::active().w8a8
                                && n.moe_meta != TENSOR_NONE
                                && n.moe_fug != TENSOR_NONE
                        });
                        let c_sel = match grp {
                            Some(min) => b.emit(DevOp::MoeAlignGemmaPf, vec![0], &[c_rt], |d| {
                                d.t[0] = n.moe_meta;
                                d.t[1] = n.moe_tab;
                                d.t[2] = n.moe_rowtok;
                                d.t[3] = n.moe_rowpart;
                                d.t[4] = n.moe_rowgate;
                                d.i[0] = t;
                                d.i[1] = c.n_exp;
                                d.i[2] = c.top_k;
                                d.i[3] = min;
                            }),
                            None => c_rt,
                        };
                        moe_dec_group = grp;
                        let c_tab = if grp.is_some_and(|min| t >= min) {
                            c_sel
                        } else {
                            c_rt
                        };
                        b.emit(
                            DevOp::MoeExpertGluGemmaFp8,
                            glu_cus,
                            &[c_tab, c_xn2_local],
                            |d| {
                                d.t[0] = if grp.is_some() { n.moe_fug } else { n.moe_mfu };
                                d.t[1] = n.moe_xn2;
                                d.t[2] = n.moe_tab;
                                d.t[3] = w.ewt;
                                d.t[4] = w.est;
                                d.i[0] = c.top_k;
                                d.i[1] = c.moe_inter / c.tp;
                                d.i[2] = c.hidden;
                                d.i[3] = c.n_exp;
                                d.i[5] = nb; // BATCH B (0 at B=1: byte-identical)
                                if let Some(min) = grp {
                                    d.t[6] = n.moe_meta;
                                    d.t[7] = n.moe_rowtok;
                                    d.i[6] = min;
                                    d.i[7] = c.mlp_act;
                                }
                            },
                        )
                    } else {
                        // GROUPED DECODE (PLOW_GEMMA_MOE_DEC_GROUP=min rows). A rung with >= min
                        // rows sorts its B*k slots by expert and runs the routed experts through
                        // the prefill grouped tensor-core GEMMs: each touched expert's weights
                        // stream ONCE per step instead of once per slot-dot. The align op and the
                        // extra operands ride EVERY rung (the decode-ladder validator compares op
                        // lists and operands across rungs); below `min` the align returns at once
                        // and GLU/down keep the per-slot walk. Needs the grouped-prefill scratch.
                        let grp = emit_config::active()
                            .gemma_moe_dec_group
                            .filter(|_| n.moe_meta != TENSOR_NONE && n.moe_fug != TENSOR_NONE);
                        let c_sel = match grp {
                            Some(min) => b.emit(DevOp::MoeAlignGemmaPf, vec![0], &[c_rt], |d| {
                                d.t[0] = n.moe_meta;
                                d.t[1] = n.moe_tab;
                                d.t[2] = n.moe_rowtok;
                                d.t[3] = n.moe_rowpart;
                                d.t[4] = n.moe_rowgate;
                                d.i[0] = t;
                                d.i[1] = c.n_exp;
                                d.i[2] = c.top_k;
                                d.i[3] = min;
                            }),
                            None => c_rt,
                        };
                        moe_dec_group = grp;
                        // bf16 path: fused norm + expert GLU (one fewer gate)
                        // A rung below the threshold still carries the align op, but nothing waits
                        // on it: on the router -> GLU chain its 30 no-op packets cost 0.27 ms of a
                        // 5.9 ms B=1 step. Dependencies are not part of what the validator compares.
                        let c_tab = if grp.is_some_and(|min| t >= min) {
                            c_sel
                        } else {
                            c_rt
                        };
                        b.emit(DevOp::MoeExpertGluNormGemma, glu_cus, &[c_tab, c_pf], |d| {
                            d.t[0] = if grp.is_some() { n.moe_fug } else { n.moe_mfu };
                            d.t[1] = n.x;
                            d.t[2] = n.moe_tab;
                            d.t[3] = w.ewt;
                            d.t[4] = w.g_pre2;
                            // B>1 stages the normed rows here so the vector GLU body can run.
                            // On EVERY rung: the decode-ladder validator requires identical
                            // operands across rungs, else it keeps widest-only execution.
                            d.t[5] = n.moe_xn2;
                            d.i[0] = c.top_k;
                            d.i[1] = c.moe_inter / c.tp;
                            d.i[2] = c.hidden;
                            d.i[3] = c.n_exp;
                            d.i[5] = nb; // BATCH B (0 at B=1)
                            d.f[0] = c.eps;
                            if let Some(min) = grp {
                                d.t[6] = n.moe_meta;
                                d.t[7] = n.moe_rowtok;
                                d.i[4] = c.mlp_act;
                                d.i[6] = min;
                            }
                        })
                    };
                    let down_op = if fp8 {
                        DevOp::MoeExpertDownGemmaFp8
                    } else {
                        DevOp::MoeExpertDownGemma
                    };
                    vec![b.emit(down_op, down_cus, &[c_glu], |d| {
                        d.t[0] = n.moe_part;
                        d.t[1] = if moe_dec_group.is_some() {
                            n.moe_fug
                        } else {
                            n.moe_mfu
                        };
                        d.t[2] = n.moe_tab;
                        d.t[3] = w.ewt;
                        d.t[4] = w.est;
                        d.i[0] = c.top_k;
                        d.i[1] = c.hidden;
                        d.i[2] = c.moe_inter / c.tp;
                        d.i[3] = c.n_exp;
                        d.i[5] = nb; // BATCH B (0 at B=1: byte-identical)
                        if let Some(min) = moe_dec_group {
                            d.t[5] = n.moe_meta;
                            d.t[6] = n.moe_rowpart;
                            d.t[7] = n.moe_rowgate;
                            d.i[6] = min;
                        }
                    })]
                };
                // fused combine + rmsnorm + residual: saves 2 counter gates per layer.
                let mut comb_deps: Vec<u32> = c_dn;
                comb_deps.push(c_h1);
                // op72 MEASURED NEGATIVE in its scalar form (P9, 2026-07-20): +0.18 ms/token on
                // BOTH bf16 (8.04→8.22) and fp8 (6.03→6.21) @40ctx — the 1-block 4-pass scalar
                // body costs more than the packet boundary it removes, and its reduction order
                // differs from the vectorized NormResidualNorm (last-ulp bf16 flips → token
                // drift vs the pair). The NVIDIA body is now op70's body + NRN's body in one CTA
                // (b staged in smem), bit-exact to the pair by construction. Opt in:
                // PLOW_GEMMA_MOE_TAIL_FUSE=1.
                let tail_fuse = emit_config::active().gemma_moe_tail_fuse && tp == 1;
                // op72 IS batched now (op_moe.cuh: per-row block loop, `part` rows k*H apart),
                // so the old B=1-only assert is gone. At B=1 it still emits one block and runs
                // one row, so the B=1 program is unchanged and the fusion can be A/B'd at C1
                // without the batching being a second variable.
                let c_comb = if tp > 1 {
                    emit_moe_tp_reduce(
                        b, &mut xgate, decode, &xr_cus, &comb_deps, &n, w.g_pf2, t, c, tp, slot_b,
                    )
                } else if gfuse && tail_fuse {
                    // op72: fused combine + post_ffn norm + sandwich residual + NEXT input norm.
                    // One 1-block packet replaces the (op70, NormResidualNorm) pair on the layer
                    // tail — the chain next-QKV gates on loses a packet boundary. Bit-exact.
                    let next_gin = if l + 1 < block.end {
                        n.lw[l + 1].g_in
                    } else {
                        n.fin
                    };
                    // One CTA per row at B>1, one at B=1 (widening the B=1 combine is a
                    // measured regression -- see the comment on comb_cus below).
                    let tail_cus: Vec<u32> = if t > 1 { (0..t).collect() } else { vec![0] };
                    let ct = b.emit(DevOp::MoeCombineResidNormGemma, tail_cus, &comb_deps, |d| {
                        d.t[0] = n.hn;
                        d.t[1] = n.x;
                        d.t[2] = n.moe_part;
                        d.t[3] = n.moe_h1;
                        d.t[4] = w.g_pf2;
                        d.t[5] = w.g_po;
                        d.t[6] = next_gin;
                        d.i[0] = c.hidden;
                        d.i[1] = c.top_k;
                        d.i[2] = nb; // BATCH B (0 at B=1: byte-identical), as op70
                        d.f[0] = c.eps;
                        d.f[1] = ls[l];
                    });
                    moe_fused_tail = Some(ct);
                    ct
                } else {
                    // BATCH B>1: one CTA per row (the body is a per-row block loop). ONE ROW: a
                    // single CTA. An all-block combine MEASURED NEGATIVE 2026-09-24 (26B B=1
                    // ctx128 step_bench, +4.4 us per layer at 8 or 32 blocks): the consumer then
                    // waits the MAX over N blocks and every extra block pays the coarse gate.
                    let comb_cus: Vec<u32> = if t == 1 { vec![0] } else { (0..t).collect() };
                    b.emit(DevOp::MoeCombineNormGemma, comb_cus, &comb_deps, |d| {
                        d.t[0] = n.moe_comb;
                        d.t[1] = n.moe_part;
                        d.t[2] = n.moe_h1;
                        d.t[3] = w.g_pf2;
                        d.i[0] = c.hidden;
                        d.i[1] = c.top_k;
                        d.i[2] = nb; // BATCH B (0 at B=1: byte-identical)
                        d.f[0] = c.eps;
                    })
                };
                (n.moe_comb, c_comb)
            } else {
                // ===== GROUPED-MoE PREFILL (T rows) =====
                // h1 = post_ffn_norm_1(dense), T rows. xn2 = pre_ffn_norm_2(residual), T rows.
                let c_h1 = b.emit(DevOp::RmsNorm, rows.clone(), &[c_d], |d| {
                    d.t[0] = n.moe_h1;
                    d.t[1] = n.dg;
                    d.t[2] = w.g_pf1;
                    d.i[0] = t;
                    d.i[1] = c.hidden;
                    d.f[0] = c.eps;
                });
                // PLOW_EMIT_MOE_PF_LT_ROUTE: order the expert-input norm and the router after
                // the dense branch's post-norm, so they sit next to the grouped GEMMs in the queue
                // and `dense_cublaslt::apply_moe_prefill` can put them in the library segment.
                let route_deps = if w8a8 && emit_config::active().moe_pf_lt_route {
                    vec![c_pf, c_h1]
                } else {
                    vec![c_pf]
                };
                let c_xn2 = b.emit(DevOp::RmsNorm, rows.clone(), &route_deps, |d| {
                    d.t[0] = n.moe_xn2;
                    d.t[1] = n.x;
                    d.t[2] = w.g_pre2;
                    d.i[0] = t;
                    d.i[1] = c.hidden;
                    d.f[0] = c.eps;
                });
                // T-token router -> routing_table[T*k] (block-per-token, bit-identical to decode).
                let c_rt = b.emit(DevOp::MoeRouterGemmaPf, all.clone(), &route_deps, |d| {
                    d.t[0] = n.moe_tab;
                    d.t[1] = n.x;
                    d.t[2] = w.rproj;
                    d.t[3] = w.rscale;
                    d.t[4] = w.rpes;
                    d.i[0] = c.hidden;
                    d.i[1] = c.n_exp;
                    d.i[2] = c.top_k;
                    d.i[3] = t;
                    d.f[0] = root;
                    d.f[1] = c.eps;
                });
                // align/sort: histogram -> padded prefix -> scatter gather maps. BF16 CUDA scatters
                // across every block from 1024 rows: every block histograms all T*k slots, and
                // below that the single block measured the same (26B H100 packed prefill, 128-512
                // tie; 1024 / 4096 / 15K -0.4 / -2.0 / -6.9 ms multi-block). The AMD op is
                // single-block; on W8A8 a full-width align lets the shared-expert GEMMs interleave
                // into the MoE cuBLASLt chain's stream window.
                let align_cus = if emit_is_amd() || w8a8 || t < 1024 {
                    vec![0]
                } else {
                    all.clone()
                };
                let c_align = b.emit(DevOp::MoeAlignGemmaPf, align_cus, &[c_rt], |d| {
                    d.t[0] = n.moe_meta;
                    d.t[1] = n.moe_tab;
                    d.t[2] = n.moe_rowtok;
                    d.t[3] = n.moe_rowpart;
                    d.t[4] = n.moe_rowgate;
                    d.i[0] = t;
                    d.i[1] = c.n_exp;
                    d.i[2] = c.top_k;
                });
                // grouped gate/up GEMM + GeGLU (gathered A, expert-selected B) -> fu_gathered.
                // beat26b: w8a8 arm = native fp8 tensor-core GEMM (both operands e4m3). xn2 is quantized
                // to e4m3 (fuq/xas, hidden width) once; the grouped GLU gathers e4m3 rows and dequants
                // with a_scale[token]*w_scale[chan] in the epilogue. bf16 arm unchanged.
                let c_dn = if w8a8 {
                    // total_pad rows the align op touched for THIS bucket (matches align's write extent).
                    let moe_total_pad = t * c.top_k + c.n_exp * 128;
                    let fuq_bytes = b.tensor_bytes(n.moe_fuq);
                    let xn2_bytes = t as u64 * c.hidden as u64;
                    assert!(
                        xn2_bytes <= fuq_bytes,
                        "moe.fuq ({fuq_bytes} B = max(total_pad*moe_inter_local, rows*hidden)) cannot stage xn2 e4m3 ({t} rows x {} = {xn2_bytes} B)",
                        c.hidden
                    );
                    let c_xn2q = quant(b, n.moe_fuq, n.moe_xas, n.moe_xn2, c.hidden, c_xn2);
                    let c_glu = b.emit(
                        DevOp::MoeGroupGluGemmaPfW8a8,
                        all.clone(),
                        &[c_align, c_xn2q],
                        |d| {
                            d.t[0] = n.moe_fug;
                            d.t[1] = n.moe_fuq; // xn2 e4m3
                            d.t[2] = w.ewt; // fp8 expert weights
                            d.t[3] = n.moe_meta;
                            d.t[4] = n.moe_rowtok;
                            d.t[5] = n.moe_xas; // per-token a_scale
                            d.t[6] = w.est; // per-channel weight scales
                            d.i[0] = c.moe_inter / c.tp;
                            d.i[1] = c.hidden;
                            d.i[2] = c.n_exp;
                            d.i[5] = c.mlp_act;
                        },
                    );
                    // quant the gathered GLU output (total_pad rows, moe_inter width) for the down GEMM.
                    let c_fuq = b.emit(DevOp::QuantFp8, all.clone(), &[c_glu], |d| {
                        d.t[0] = n.moe_fuq;
                        d.t[1] = n.moe_fug;
                        d.t[2] = n.moe_fus;
                        d.i[0] = moe_total_pad;
                        d.i[1] = c.moe_inter / c.tp;
                    });
                    b.emit(
                        DevOp::MoeGroupDownGemmaPfW8a8,
                        all.clone(),
                        &[c_fuq, c_align],
                        |d| {
                            d.t[0] = n.moe_part;
                            d.t[1] = n.moe_fuq; // fu e4m3
                            d.t[2] = w.ewt;
                            d.t[3] = n.moe_meta;
                            d.t[4] = n.moe_rowpart;
                            d.t[5] = n.moe_rowgate;
                            d.t[6] = w.est;
                            d.t[7] = n.moe_fus; // per-row fu scale
                            d.i[0] = c.hidden;
                            d.i[1] = c.moe_inter / c.tp;
                            d.i[2] = c.n_exp;
                        },
                    )
                } else if mx4 {
                    // MXFP4 experts: GPT-OSS grouped flat-expert prefill (149/150) over Gemma's
                    // align tables; no bias, layout 1, GeGLU.
                    let c_glu = b.emit(DevOp::MoeGluMxPf, all.clone(), &[c_align, c_xn2], |d| {
                        d.t[0] = n.moe_fug;
                        d.t[1] = n.moe_xn2;
                        d.t[2] = w.egu8;
                        d.t[3] = w.egus;
                        d.t[4] = n.moe_meta;
                        d.t[5] = n.moe_rowtok;
                        d.i[0] = c.moe_inter / c.tp;
                        d.i[1] = c.hidden;
                        d.i[2] = c.n_exp;
                        d.i[3] = 1;
                        d.i[5] = c.mlp_act;
                    });
                    b.emit(DevOp::MoeDownMxPf, all.clone(), &[c_glu, c_align], |d| {
                        d.t[0] = n.moe_part;
                        d.t[1] = n.moe_fug;
                        d.t[2] = w.edn8;
                        d.t[3] = w.edns;
                        d.t[4] = n.moe_meta;
                        d.t[6] = n.moe_rowpart;
                        d.t[7] = n.moe_rowgate;
                        d.i[0] = c.hidden;
                        d.i[1] = c.moe_inter / c.tp;
                        d.i[2] = c.n_exp;
                    })
                } else {
                    let c_glu = b.emit(
                        DevOp::MoeGroupGluGemmaPf,
                        all.clone(),
                        &[c_align, c_xn2],
                        |d| {
                            d.t[0] = n.moe_fug;
                            d.t[1] = n.moe_xn2;
                            d.t[2] = w.ewt;
                            d.t[3] = n.moe_meta;
                            d.t[4] = n.moe_rowtok;
                            d.i[0] = c.moe_inter / c.tp;
                            d.i[1] = c.hidden;
                            d.i[2] = c.n_exp;
                            d.i[5] = c.mlp_act; // 0 GeGLU (Gemma)
                        },
                    );
                    // grouped down GEMM + gate-scale + scatter -> part[T,k,H].
                    b.emit(
                        DevOp::MoeGroupDownGemmaPf,
                        all.clone(),
                        &[c_glu, c_align],
                        |d| {
                            d.t[0] = n.moe_part;
                            d.t[1] = n.moe_fug;
                            d.t[2] = w.ewt;
                            d.t[3] = n.moe_meta;
                            d.t[4] = n.moe_rowpart;
                            d.t[5] = n.moe_rowgate;
                            d.i[0] = c.hidden;
                            d.i[1] = c.moe_inter / c.tp;
                            d.i[2] = c.n_exp;
                        },
                    )
                };
                // T-row combine + sandwich: out[t] = RMSNorm(Σ_slot part[t][slot], g_pf2) + h1[t].
                let c_comb = if tp > 1 {
                    emit_moe_tp_reduce(
                        b,
                        &mut xgate,
                        decode,
                        &xr_cus,
                        &[c_dn, c_h1],
                        &n,
                        w.g_pf2,
                        t,
                        c,
                        tp,
                        slot_b,
                    )
                } else {
                    b.emit(
                        DevOp::MoeCombineNormGemmaPf,
                        all.clone(),
                        &[c_dn, c_h1],
                        |d| {
                            d.t[0] = n.moe_comb;
                            d.t[1] = n.moe_part;
                            d.t[2] = n.moe_h1;
                            d.t[3] = w.g_pf2;
                            d.i[0] = c.hidden;
                            d.i[1] = c.top_k;
                            d.i[2] = t;
                            d.f[0] = c.eps;
                        },
                    )
                };
                (n.moe_comb, c_comb)
            }
        } else {
            (n.dg, c_d)
        };
        // SECOND RESIDUAL.
        //   Gemma: x = (x + post_ffn_norm(d)) * layer_scalar — the learned scalar folds in.
        //   Llama/Qwen: x = x + d (plain).
        // E-series per-layer input block (op 155) after the sandwich residual; `hn_out`/`gnext`
        // fold the next layer's input norm in (decode), TENSOR_NONE leaves it to a RmsNorm packet.
        let ple_block = |b: &mut Builder,
                         cus: Vec<u32>,
                         nrows: u32,
                         dep: u32,
                         hn_out: u32,
                         gnext: u32|
         -> u32 {
            if ple_split_on(c) {
                assert!(
                    !mx4 && !affine_q4,
                    "E-series per-layer input split: bf16 or fp8 models only (bf16 projections)"
                );
                let none = TENSOR_NONE;
                let (h, p) = (c.hidden, c.ple);
                let cg = proj(
                    b,
                    n.ple_g,
                    n.x,
                    w.plg,
                    none,
                    none,
                    none,
                    none,
                    none,
                    nrows,
                    p,
                    h,
                    none,
                    all.clone(),
                    &[dep, c_ple],
                );
                let ca = b.emit(
                    DevOp::GluStrided,
                    (0..nrows.min(n_cu).max(1)).collect(),
                    &[cg],
                    |d| {
                        d.t[0] = n.ple_a;
                        d.t[1] = n.ple_g;
                        d.t[2] = n.ple;
                        d.i[0] = nrows;
                        d.i[1] = p;
                        d.i[2] = l as u32 * p;
                        d.i[3] = c.layers * p;
                        d.i[4] = 0;
                    },
                );
                let cy = proj(
                    b,
                    n.ple_y,
                    n.ple_a,
                    w.plp,
                    none,
                    none,
                    none,
                    none,
                    none,
                    nrows,
                    h,
                    p,
                    none,
                    all.clone(),
                    &[ca],
                );
                return if hn_out != TENSOR_NONE {
                    b.emit(DevOp::NormResidualNorm, cus, &[cy], |d| {
                        d.t[0] = hn_out;
                        d.t[1] = n.x;
                        d.t[2] = n.x;
                        d.t[3] = n.ple_y;
                        d.t[4] = w.g_pl;
                        d.t[5] = gnext;
                        d.i[0] = nrows;
                        d.i[1] = h;
                        d.f[0] = c.eps;
                        d.f[1] = ls[l];
                    })
                } else {
                    b.emit(DevOp::NormResidual, cus, &[cy], |d| {
                        d.t[0] = n.x;
                        d.t[1] = n.x;
                        d.t[2] = n.ple_y;
                        d.t[3] = w.g_pl;
                        d.i[0] = nrows;
                        d.i[1] = h;
                        d.f[0] = c.eps;
                        d.f[1] = ls[l];
                    })
                };
            }
            b.emit(DevOp::PerLayerInput, cus, &[dep, c_ple], |d| {
                d.t[0] = n.x;
                d.t[1] = w.plg;
                d.t[2] = w.plp;
                d.t[3] = w.g_pl;
                d.t[4] = n.ple;
                d.t[5] = hn_out;
                d.t[6] = gnext;
                d.i[0] = nrows;
                d.i[1] = c.hidden;
                d.i[2] = c.ple;
                d.i[3] = l as u32 * c.ple;
                d.i[4] = c.layers * c.ple;
                d.f[0] = c.eps;
                d.f[1] = ls[l];
            })
        };
        let next_norm = if l + 1 < block.end {
            n.lw[l + 1].g_in
        } else {
            n.fin
        };
        dep = if let Some(ct) = moe_fused_tail {
            // op72 already produced the new residual (n.x) AND the next input norm (n.hn).
            ct
        } else if norm_fold && l + 1 < block.end {
            c_d // the fold producer wrote n.x, x * gamma and the partials
        } else if fuse_norm && seam_fused(b, next_norm) {
            // x += down; then normalise for the NEXT sublayer's attention (the next layer's
            // input_layernorm, or the model's final norm after the last layer). One packet does
            // the end-of-layer residual AND the next input norm, so the loop top skips c_n.
            let next_gin = if l + 1 < block.end {
                n.lw[l + 1].g_in
            } else {
                n.fin
            };
            b.emit(DevOp::AddNorm, rows.clone(), &[c_d], |d| {
                d.t[0] = n.hn;
                d.t[1] = n.x;
                d.t[2] = n.x;
                d.t[3] = ffn_out;
                d.t[4] = next_gin;
                d.i[0] = t;
                d.i[1] = c.hidden;
                d.f[0] = c.eps;
            })
        } else if gfuse && seam_fused(b, next_norm) {
            // x = (x + post_ffn_norm(down)) * layer_scalar; hn = input_norm(x) for the NEXT layer
            // (or the final norm after the last layer). One packet does the end-of-layer sandwich
            // residual AND the next input norm, so the loop top skips c_n (same as fuse_norm).
            let next_gin = if l + 1 < block.end {
                n.lw[l + 1].g_in
            } else {
                n.fin
            };
            if fuse_nrn && l + 1 < block.end {
                // NRN FOLD: skip the packet; the next layer's q/k/v GemvFp8s compute it in
                // their staging (they read a = n.xr and the q packet stores resid to n.x).
                // The chain dep becomes the down GEMV, which transitively covers NRN1 (the
                // n.xr writer) via GLU. LAST layer keeps the packet: its second norm is the
                // model's FINAL norm, consumed by the lm_head, not a GEMV. A k_eq_v next
                // layer folds into q+k only (no v proj exists).
                nrn_pending = Some((ffn_out, w.g_po, next_gin, ls[l]));
                c_d
            } else if c.ple > 0 {
                // E-series: the sandwich residual, then the per-layer input block carrying the
                // layer scalar AND the next layer's input norm (t5/t6), so the packet count per
                // layer stays at the fused pair's.
                let cr = b.emit(DevOp::NormResidual, rows.clone(), &[c_d], |d| {
                    d.t[0] = n.x;
                    d.t[1] = n.x;
                    d.t[2] = ffn_out;
                    d.t[3] = w.g_po;
                    d.i[0] = t;
                    d.i[1] = c.hidden;
                    d.f[0] = c.eps;
                    d.f[1] = 1.0;
                });
                ple_block(b, rows.clone(), t, cr, n.hn, next_gin)
            } else {
                b.emit(DevOp::NormResidualNorm, rows.clone(), &[c_d], |d| {
                    d.t[0] = n.hn;
                    d.t[1] = n.x;
                    d.t[2] = if fuse_nrn { n.xr } else { n.x };
                    d.t[3] = ffn_out;
                    d.t[4] = w.g_po;
                    d.t[5] = next_gin;
                    d.i[0] = t;
                    d.i[1] = c.hidden;
                    d.f[0] = c.eps;
                    d.f[1] = ls[l];
                })
            }
        } else if gemma {
            let cr = b.emit(DevOp::NormResidual, rows_g.clone(), &[c_d], |d| {
                d.t[0] = n.x;
                d.t[1] = n.x;
                d.t[2] = ffn_out;
                d.t[3] = w.g_po;
                d.i[0] = tg;
                d.i[1] = c.hidden;
                d.f[0] = c.eps;
                // E-series: the layer scalar applies after the per-layer input block below.
                d.f[1] = if c.ple > 0 { 1.0 } else { ls[l] };
            });
            rec(cr);
            if c.ple > 0 {
                let cp = ple_block(b, rows_g.clone(), tg, cr, TENSOR_NONE, TENSOR_NONE);
                rec(cp);
                cp
            } else {
                cr
            }
        } else {
            let cr = b.emit(DevOp::Residual, elem(tg * c.hidden), &[c_d], |d| {
                d.t[0] = n.x;
                d.t[1] = n.x;
                d.t[2] = ffn_out;
                d.i[0] = tg * c.hidden;
                d.f[0] = 1.0;
            });
            rec(cr);
            cr
        };
        // DSpark tap: copy the post-layer residual (after layer_scalar) before the next layer
        // rewrites n.x; the chain waits on the copy, so that write cannot overtake its read.
        if let Some(ds) = n.dspark.as_ref() {
            if let Some(j) = ds.tap_of(l) {
                assert!(moe_fused_tail.is_none(), "DSpark taps a dense residual");
                dep = b.emit(DevOp::Residual, elem(t * c.hidden), &[dep], |d| {
                    d.t[0] = ds.tap[j];
                    d.t[1] = n.x;
                    d.t[2] = n.x;
                    d.i[0] = t * c.hidden;
                    d.f[0] = 0.5;
                });
                ds_copy = Some(dep);
            }
        }
        if let Some(channel) = channel {
            channel.borrow_mut().push(plow_asset::hetero_channel::Span {
                layer: l as u32,
                insts: [mlp_start, b.n_insts() as u32],
                input: b.tensor_name(mlp_src).into(),
                residual: b.tensor_name(n.x).into(),
                intermediate: b.tensor_name(n.fu).into(),
                down_output: b.tensor_name(n.dg).into(),
            });
        }
    }
    // J3: the residual stream is complete on every unit before the final norm reads it.
    if hj && !block_mode {
        join();
        b.host_join();
    }

    // BLOCK MODE: stop here. `act.x` (n.x) — the post-FFN residual the loop's
    // last layer wrote — IS the block output the harness downloads. The final
    // norm, lm_head, softcap and argmax tail belongs to the whole-model run; a
    // single block emits neither logits nor a sampled token (act.logits stays
    // declared-but-unwritten, satisfying GpuEngine's mandatory-handle check).
    if block_mode {
        return;
    }

    if let Some(ds) = n.dspark.as_ref() {
        let ds_lt = w8a8 && (!gemv_family || fp8_lt_decode);
        emit_dspark_tail(
            b,
            c,
            ds,
            t,
            ds_copy.expect("DSpark context: no tapped layer in this program"),
            ds_writers.expect("DSpark context: no full-layer K/V writer in this program"),
            &elem,
            &|b: &mut Builder, j: usize, src: u32, after: u32| {
                if ds_lt {
                    quant(b, ds.xq[j], ds.xs[j], src, c.hidden, after)
                } else {
                    after
                }
            },
            &|b: &mut Builder, j: usize, out: u32, a: u32, p: dspark::Proj, dep: u32| {
                proj(
                    b,
                    out,
                    a,
                    p.w,
                    p.w8,
                    p.scale,
                    TENSOR_NONE,
                    ds.xq[j],
                    ds.xs[j],
                    t,
                    p.n,
                    c.hidden,
                    TENSOR_NONE,
                    all.clone(),
                    &[dep],
                )
            },
            rows.clone(),
            ds_lt,
        );
    }
    // In the fused path the last layer's end-of-layer fused norm already applied the FINAL norm
    // (its next_gin was n.fin), so n.hn holds the final-normed row and c_f is just that dep.
    let c_f = if seam_fused(b, n.fin) {
        dep
    } else {
        b.emit(DevOp::RmsNorm, rows.clone(), &[dep], |d| {
            d.t[0] = n.hn;
            d.t[1] = n.x;
            d.t[2] = n.fin;
            d.i[0] = t;
            d.i[1] = c.hidden;
            d.f[0] = c.eps;
        })
    };
    let head_src = n.hn;
    // lm_head over the LAST row only (i4 = a_row0). Weight is the tied embedding table, or the
    // separate lm_head.weight when the checkpoint does not tie (Llama).
    let head_w = if c.tied { n.emb } else { n.head };
    // lm_head is COLUMN(vocab)-parallel: each rank produces its
    // vocab_l logit lanes. tp-host binds the rank's vocab slice of the (replicated) weight.
    // PLOW_PF_GEMV_HEAD=1 (PX-6 recommendation A): prefill lm_head is M=1 (see `lm_m` below), but
    // `pick_tile` hands it to the TILED arm, which computes BM=128 rows to keep one — 0.78% row
    // efficiency. Measured 1.991 -> 1.213 ms (-39%) on the FFMA GEMV arm, which reaches 98% of the
    // 5090's 1695.6 GB/s ceiling against the tiled arm's 60%. Decode already takes `DevOp::Gemv`
    // via `gemv_family`; this only redirects the PREFILL emit, hence the `!decode` guard.
    //
    // REQUIRES the prefill cubin built with `-DPLOW_NV_PF_GEMV_HEAD=1` — `case PLOW_DOP_GEMV` is
    // otherwise compiled out of that object (`#if !PLOW_NV_PREFILL`, interp_sm120.cu) and the
    // packet hits `default: __trap()`. That is the loud failure, not a silent wrong answer.
    // Unset = byte-identical. See perf-data/px6-sm-quantization.md.
    // DEFAULT ON for gfx950. The argument is the row efficiency above and it does not depend on
    // dtype: at M=1 the narrowest tile still computes BM=64 rows to keep one, so 1.5% of the work
    // is used. The AMD prefill object carries `case PLOW_DOP_GEMV` unconditionally, so the arm is
    // simply there — unlike sm_120, where it is compiled out unless `-DPLOW_NV_PF_GEMV_HEAD=1` and
    // a packet using it would `__trap()`. Hence: on by default where the arm exists, opt-in where
    // it does not. `PLOW_PF_GEMV_HEAD` still forces it either way (=1 on, =0 off), so the sm_120
    // A/B and the AMD escape hatch are both preserved, and an empty `--arch` (the golden tests)
    // keeps the old emission byte for byte.
    let pf_gemv_head = !decode
        && match emit_config::active().pf_gemv_head.as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => amd,
        };
    // Encoder mode: the head projects every prefill row (Breeze's text_encoder_proj); no logits,
    // no sampling.
    if c.encoder && !decode {
        let op = pick_tile(t, vocab_l, c.hidden, n_cu, kernelcaps::QuantScheme::None);
        let tm = (tma_gemm && matches!(op, DevOp::Gemm | DevOp::GemmMed | DevOp::GemmSmall))
            .then(|| (tmap(head_src, t, c.hidden), tmap(head_w, vocab_l, c.hidden)));
        b.emit(op, all.clone(), &[c_f], |d| {
            d.t[0] = n.enc_out;
            d.t[1] = head_src;
            d.t[2] = head_w;
            d.i[0] = t;
            d.i[1] = vocab_l;
            d.i[2] = c.hidden;
            if let Some((ma, mb)) = tm {
                d.i[6] = ma;
                d.i[7] = mb;
            }
        });
        return;
    }
    let (lm_m, lm_row0) = if decode { (t, 0) } else { (1, t - 1) };
    let lm_op = if gemv_family || pf_gemv_head {
        DevOp::Gemv
    } else {
        pick_tile(lm_m, vocab_l, c.hidden, n_cu, kernelcaps::QuantScheme::None)
    };
    // PREFILL takes only the LAST prompt row's logits (M=1, a_row0=t-1). DECODE takes ALL t rows,
    // one per sequence (M=t, a_row0=0) — batch>1 samples a token per sequence. Decode B=1 gives
    // (M=1, a_row0=0), identical to the old (1, t-1) since t==1 there.
    // PLOW_FP8_HEAD: weight-only fp8 lm_head (GemvFp8, dequant-on-load, per-row scale).
    // The tied embedding LOOKUP stays bf16 (reads the original table); only the head GEMV
    // reads the fp8 twin. Own reporting row — vLLM's fp8 recipe keeps lm_head bf16.
    // Rungs on the cuBLASLt head keep the bf16 table: the library has no weight-only FP8 GEMM.
    let lt_head =
        emit_config::active().decode_cublaslt_at(t) && emit_config::active().decode_cublaslt_head;
    let lt_fp8_head = decode && lt_head && w8a8 && n.head8 != TENSOR_NONE;
    let fp8_head = decode && n.head8 != TENSOR_NONE && !lt_head;
    // PLOW_MX4_HEAD: the same trade at w4 — 2.01 GB of bf16 tied head -> 0.53 GB of e2m1
    // + E8M0 block scales. Decode only; the tied EMBED lookup still reads the bf16 table.
    let mx4_head = decode && n.head4 != TENSOR_NONE;
    // E5 (rtx-19) PLOW_FUSE_ARGMAX: fuse the greedy-argmax epilogue (+ softcap) into the lm_head
    // GEMV, folding each block's owned vocab slice into an amax partial and dropping the SoftCap +
    // Argmax packets. Greedy B=1 decode on the bf16 head only (fp8 head keeps the classic path).
    // In a multi-rung decode ladder, all rungs must share the same instruction sequence shape,
    // so GemvArgmax is prohibited under ladders.
    let fuse_am = fuse_argmax_on()
        && !lt_head
        && decode
        && gemv_family
        && !fp8_head
        && !mx4_head
        && !affine_q4;
    let lm_op = if affine_q4 {
        DevOp::GemvAffineQ4
    } else if fuse_am {
        DevOp::GemvArgmax
    } else if mx4_head {
        DevOp::GemvMxfp4
    } else if lt_fp8_head {
        DevOp::GemmFp8
    } else if fp8_head {
        DevOp::GemvFp8
    } else {
        lm_op
    };
    let c_lm_dep = if lt_fp8_head {
        quant(b, n.xqh, n.ash, head_src, c.hidden, c_f)
    } else {
        c_f
    };
    // sm_90a TMA (see `tmap` above): prefill lm_head reads A at a_row0=t-1, so its map
    // must span lm_row0 + lm_m rows; the weight map spans the vocab slice.
    let lm_tm = (tma_gemm && matches!(lm_op, DevOp::Gemm | DevOp::GemmMed | DevOp::GemmSmall))
        .then(|| {
            (
                tmap(head_src, lm_row0 + lm_m, c.hidden),
                tmap(head_w, vocab_l, c.hidden),
            )
        });
    let c_lm = b.emit(lm_op, all.clone(), &[c_lm_dep], |d| {
        d.t[0] = n.logits;
        d.t[1] = if lt_fp8_head { n.xqh } else { head_src };
        d.t[2] = if affine_q4 {
            n.affine_head[0]
        } else if mx4_head {
            n.head4
        } else if lt_fp8_head || fp8_head {
            n.head8
        } else {
            head_w
        };
        if affine_q4 {
            d.t[3] = n.affine_head[1];
            d.t[4] = n.affine_head[2];
        } else if mx4_head {
            d.t[3] = n.head4s;
        } else if lt_fp8_head {
            d.t[3] = n.ash;
            d.t[4] = n.head8s;
        } else if fp8_head {
            d.t[5] = n.head8s;
        }
        if fuse_am {
            d.t[3] = n.amax; // packed-u64 partials, one per block
            d.f[0] = c.softcap; // reproduced in the epilogue; 0 = none
        }
        d.i[0] = lm_m;
        d.i[1] = vocab_l;
        d.i[2] = c.hidden;
        d.i[3] = 0;
        d.i[4] = lm_row0;
        if let Some((ma, mb)) = lm_tm {
            d.i[6] = ma;
            d.i[7] = mb;
        }
    });
    // Final-logit softcap: Gemma only (cap 30). Llama/Qwen have none, and d_softcap divides by
    // cap, so it must be SKIPPED (not emitted with cap 0) for them. Fused into GemvArgmax above.
    let c_logits = if fuse_am {
        c_lm
    } else if c.softcap > 0.0 {
        // BATCH>1: softcap the [t][vocab] logit tile (flat t*vocab). B=1 => vocab_l, identical.
        b.emit(DevOp::SoftCap, elem(lm_m * vocab_l), &[c_lm], |d| {
            d.t[0] = n.logits;
            d.t[1] = n.logits;
            d.i[0] = lm_m * vocab_l;
            d.f[0] = c.softcap;
        })
    } else {
        c_lm
    };

    // Greedy sample on device, and write the id into `in.ids` -- the very tensor the NEXT
    // step's EMBED reads. The host never sees the 512 KB logit row: it reads 4 bytes to print
    // the token and to check for EOS, and writes nothing back.
    // BATCH>1: i1 = n_batch. Each sequence argmaxes its OWN [vocab] row into amax[b][*] and
    // ArgmaxFin folds it into ids[b] — one token per sequence, no cross-sequence bleed. i1==0
    // (B=1/prefill) is the single-sequence path, byte-identical.
    // `decode` guard: in a PREFILL program t is the BUCKET SIZE (128..8192), not a batch —
    // without the guard every prefill bucket emitted argmax over t "sequences", reading
    // t*vocab logits from the [dbatch][vocab] tensor (a 64 MiB OOB read at t=8192) and
    // clobbering ids[0..t]. Prefill is always single-sequence (lm_head M=1 → logits row 0).
    let nb_argmax = if lm_m > 1 { lm_m } else { 0 };
    // FUSED (fuse_am): GemvArgmax already wrote the `all.len()` partials — skip the Argmax packet
    // and fold that many. CLASSIC: the 64-block Argmax strides the full vocab, folding AMAX_BLOCKS.
    let (c_am, nparts) = if fuse_am {
        (c_lm, all.len() as u32)
    } else {
        let amax_cus: Vec<u32> = (0..AMAX_BLOCKS).collect();
        let c_am = b.emit(DevOp::Argmax, amax_cus, &[c_logits], |d| {
            d.t[0] = n.amax;
            d.t[1] = n.logits;
            d.i[0] = vocab_l;
            d.i[1] = nb_argmax;
        });
        (c_am, AMAX_BLOCKS)
    };
    let c_fin = b.emit(DevOp::ArgmaxFin, vec![0], &[c_am], |d| {
        d.t[0] = n.ids;
        d.t[1] = n.amax;
        d.i[0] = nparts;
        d.i[1] = nb_argmax;
    });
    // lm_head is REPLICATED under TP (see declare() note): every rank computes the full-vocab
    // argmax and thus the SAME global token id, so no cross-rank XArgmaxFin fold is needed here —
    // c_fin already wrote the correct global id into in.ids on every rank. The fold itself exists
    // now (`d_xargmax_fin_mega`, and `mla.rs`'s `GLM_SHARD_HEAD` arm uses it); what blocks this
    // emitter is the TIED head's `emb` read, not the collective. See the declare() note.
    let _ = c_fin;
}

/// Blocks the argmax partial reduction is spread over. 64 x 512 threads covers a 262144-entry
/// vocab in one strided pass per thread.
pub(super) const AMAX_BLOCKS: u32 = 64;

/// The DSpark context tail (dspark.rs): `s = sum_j fc_j(tap_j)`, `xn = hidden_norm(s)`, then per
/// drafter layer `k = k_proj(xn)` stored through clones of the program's own last full-layer K/V
/// writers (`rope(k_norm(k))` and the weightless `v_norm(k)`), so every row lands at its own
/// position and slot exactly as the target's does. `phased` (the cuBLASLt rungs: decode 128,
/// prefill) quantizes all of a phase's inputs first and runs its projections back to back on
/// per-tap buffers, one library run per phase instead of one per projection; the GEMV rungs keep
/// one serial project-then-add chain, measured faster there (ctx 1K B4 +0.68% vs +1.19% step
/// time, B32 +0.81% vs +1.59%). Either way the sum keeps the tap order, so the drafter KV bytes
/// match. `after` is the last tap copy, which every earlier copy precedes.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_dspark_tail(
    b: &mut Builder,
    c: &Cfg,
    ds: &dspark::Tensors,
    t: u32,
    after: u32,
    (kw, vw): (DevInst, DevInst),
    elem: &dyn Fn(u32) -> Vec<u32>,
    quant: &dyn Fn(&mut Builder, usize, u32, u32) -> u32,
    proj: &dyn Fn(&mut Builder, usize, u32, u32, dspark::Proj, u32) -> u32,
    rows: Vec<u32>,
    phased: bool,
) {
    let n = ds.fc.len();
    let add = |b: &mut Builder, j: usize, sum: u32, g: u32| {
        let a = if j == 1 { ds.y[0] } else { ds.s };
        b.emit(DevOp::Residual, elem(t * c.hidden), &[sum, g], |d| {
            d.t[0] = ds.s;
            d.t[1] = a;
            d.t[2] = ds.y[j];
            d.i[0] = t * c.hidden;
            d.f[0] = 1.0;
        })
    };
    let mut sum = after;
    if phased {
        let dq: Vec<u32> = (0..n).map(|j| quant(b, j, ds.tap[j], after)).collect();
        let g: Vec<u32> = (0..n)
            .map(|j| proj(b, j, ds.y[j], ds.tap[j], ds.fc[j], dq[j]))
            .collect();
        sum = g[0];
        for j in 1..n {
            sum = add(b, j, sum, g[j]);
        }
    } else {
        for j in 0..n {
            let dq = quant(b, j, ds.tap[j], sum);
            let g = proj(b, j, ds.y[j], ds.tap[j], ds.fc[j], dq);
            sum = if j == 0 { g } else { add(b, j, sum, g) };
        }
    }
    let s = if n == 1 { ds.y[0] } else { ds.s };
    let cn = b.emit(DevOp::RmsNorm, rows, &[sum], |d| {
        d.t[0] = ds.xn;
        d.t[1] = s;
        d.t[2] = ds.hidden_norm;
        d.i[0] = t;
        d.i[1] = c.hidden;
        d.f[0] = ds.eps();
    });
    let dq = quant(b, 0, ds.xn, cn);
    let clone = |b: &mut Builder, src: &DevInst, dep: u32, f: &dyn Fn(&mut DevInst)| {
        let op = DevOp::from_u16(src.op).expect("KV writer opcode");
        b.emit(op, (0..src.blocks as u32).collect(), &[dep], |d| {
            d.t = src.t;
            d.i = src.i;
            d.f = src.f;
            d.j = src.j;
            f(d);
        });
    };
    let write = |b: &mut Builder, i: usize, ck: u32| {
        let [kc, vc, ks, vs] = ds.kv[i];
        clone(b, &kw, ck, &|d| {
            d.t[0] = kc;
            d.t[1] = ds.k[i];
            d.t[2] = ds.k_norm[i];
            d.t[6] = ks;
        });
        clone(b, &vw, ck, &|d| {
            d.t[0] = vc;
            d.t[1] = ds.k[i];
            d.t[6] = vs;
        });
    };
    let mut ck = Vec::with_capacity(ds.k_proj.len());
    for (i, &kp) in ds.k_proj.iter().enumerate() {
        ck.push(proj(b, 0, ds.k[i], ds.xn, kp, dq));
        if !phased {
            write(b, i, ck[i]);
        }
    }
    if phased {
        for (i, &ck) in ck.iter().enumerate() {
            write(b, i, ck);
        }
    }
}

/// L2 — FINER DECODE-GEMV SLICES. `PLOW_GEMV_SPLIT=S` emits `S * n_cu` slices for the
/// machine-filling `Gemv` / `GemvGlu` / `GemvQkv` packets of the DECODE program instead of `n_cu`,
/// so a workgroup that finishes early claims another slice off the global queue instead of waiting
/// at the barrier. Decode only — see [`Builder::set_gemv_split`] for why prefill is excluded.
///
/// **DEFAULT 1, and it stays 1: S=2 is measured a LOSS.** The hypothesis was the straggler tail —
/// Σ(max−mean) over the ≥128-slice decode instructions is 1.80 ms/token, ±19% on identical work,
/// and that spread is random per-(CU, packet) rather than per-CU systematic, which is exactly the
/// shape finer dynamic slicing removes. Ideal-schedule simulation on the real 676-packet DAG with
/// the measured durations predicted 16.622 → 14.023 ms at S=2 against a 12.92 ms work bound.
///
/// It does not survive contact, and the reason is in the kernel, not the scheduler. `gemv_rows`
/// hands column `n` of its slice to wave `n % PLOW_WAVES`, so a slice costs `ceil(per/8)`
/// column-times with `per = ceil(N/nblk)` — halving `per` does NOT halve the slice, it rounds up
/// against 8 waves, and the two rounds then cost MORE than the one they replaced. Gemma-4-31B
/// o_proj (N=5376) goes 21 columns/slice → `ceil(21/8)=3` at S=1 versus 11 → `ceil(11/8)=2` ×2
/// rounds at S=2, and N=5376 is not even divisible by 512 (23 of the 512 slices get no work).
///
/// MEASURED, MI355X, Gemma-4-31B bf16 real weights, 1024-token prompt, 64 greedy decode steps,
/// interleaved arms under `perf-data/tools/gpulease -n 1`, contended (rc=76) runs discarded.
/// Objects `build-amd/l2-hsaco2`, blobs `build-amd/l2-s{1,2,4}`, harness `gemma4_chat.c`:
///
/// | S | slices/gemv | wg-packets/token | decode ms/token (median, n) | spread | Δ |
/// |---|---|---|---|---|---|
/// | **1** (ships) | 256 | 79,947 | **17.0** (n=8) | 17.0–17.3 | — |
/// | 2 | 512 | 139,083 | 19.8 (n=7) | 19.5–19.9 | **+2.8** |
/// | 4 | 1024 | 257,355 | 24.7 (n=7) | 24.6–25.2 | +7.7 |
///
/// Prefill is untouched (162 ms at every S) because the split is scoped to the decode builder.
///
/// Isolated-kernel confirmation (same `d_gemv_t`, grid = S·256, `build-amd/l2-hsaco2/gemmtest`):
/// o_proj 0.027 → 0.030 → 0.032 ms, down 0.046 → 0.048 → 0.052, gate/up 0.044 → 0.046 → 0.048.
/// Every shape is monotonically worse, so the loss is in the op and not in the packet protocol.
/// Charging the queue-claim cost back honestly: 59,136 extra workgroup-packets × 2.2 µs / 256 CUs
/// = +0.51 ms/token at S=2, which is under a fifth of the observed +2.8 ms. The rest is the
/// rounding above.
///
/// Tokens are BIT-IDENTICAL at S=1/2/4 (same md5 over 64 greedy tokens), as the output-stationary
/// argument in [`Builder::set_gemv_split`] requires, so this is a clean performance null and not a
/// correctness question. **Attacking the straggler tail needs the wave assignment inside
/// `gemv_rows` to become dynamic too; splitting packets alone cannot pay for the rounding.**
pub(super) fn gemv_split() -> u32 {
    emit_config::active().gemv_split
}

/// E5 (rtx-19): PLOW_FUSE_ARGMAX fuses the greedy-argmax epilogue into the lm_head GEMV
/// (`DevOp::GemvArgmax`), replacing the `SoftCap` + `Argmax` packets. Default off → byte-identical.
///
/// The Apple/Metal interpreter has no `GemvArgmax` (op 80) arm, so a fused decode faults with
/// `unimplemented op` (see runtime/apple/interp.metal). The knob defaulted on in the gemma4
/// campaign merge; force it off for the Metal target so E2B decode keeps running there.
pub(super) fn fuse_argmax_on() -> bool {
    emit_config::active().fuse_argmax && !emit_is_apple()
}

/// MXFP4 tied lm_head (`PLOW_MX4_HEAD`). Default ON under `--mxfp4`: the mxfp4 twin already
/// carries the head (`quantize_mxfp4.py` writes it for a tied checkpoint) and the bf16 head is
/// the single largest tensor a decode step reads. Off by default on every other body, where the
/// twin is produced by a different quantizer and would not have it. "1"/"0" forces either way.
pub(super) fn mx4_head_on() -> bool {
    match emit_config::active().mx4_head.as_deref() {
        Some("1") => true,
        Some("0") => false,
        _ => emit_config::active().mxfp4,
    }
}

/// MXFP4 dense PREFILL (`PLOW_MX4_PREFILL`). Default ON under `--mxfp4` on gfx950 and the CPU
/// tier: with prefill on the fp4 rungs the bf16 projections are dead weight the blob no longer has
/// to declare, which is the difference between an mxfp4 asset that is smaller than its bf16
/// original and one that is larger. Off (or without `--mxfp4`) the emit is byte-identical.
///
/// Default OFF on sm_90a/sm_120a for the same reason `pf_gemv_head` defaults per target: the fp4
/// prefill rungs (93/96..99, 113) exist in `runtime/amd/op_gemm.h` and in the CPU tier, and the
/// NVIDIA interpreter would take `default: __trap()` on them. "1" forces it either way, so the
/// NVIDIA arm can still be A/B'd once its kernels land.
pub(super) fn mx4_prefill_on() -> bool {
    emit_config::active().mxfp4
        && match emit_config::active().mx4_prefill.as_deref() {
            Some("1") => true,
            Some("0") => false,
            // The Metal interpreter carries the fp4 prefill rungs (93/96/97/98, 113) too.
            _ => emit_is_amd() || emit_is_apple(),
        }
}

/// Argmax-partial slot count: when fused the lm_head runs on all `n_cu` blocks (one partial each),
/// so the buffer and `ArgmaxFin` fold must cover `max(AMAX_BLOCKS, n_cu)`; classic keeps AMAX_BLOCKS.
pub(super) fn fuse_argmax_parts(n_cu: u32) -> u32 {
    if fuse_argmax_on() {
        n_cu.max(AMAX_BLOCKS)
    } else {
        AMAX_BLOCKS
    }
}
