use super::*;

/// The one weight that stays bf16 under `MoeEnc::Mxfp4`, and why that is an EXCEPTION rather than
/// a mixed packet.
///
/// `W_uv` — the derived v_absorb the MLA epilogue folds with — is `const bf16*` in
/// `d_mla_merge_fold` and `d_o_uv_fold`, neither of which takes an encoding parameter. There is
/// nowhere to put an fp4 form, so it stays bf16 on every arm.
///
/// The reason this is safe where the decode experts were not: `W_uv` is DERIVED by host weight-prep
/// (a fold of `kv_b_proj`), not read from the checkpoint. Weight-prep dequantizes to compute the
/// fold regardless, so a bf16 copy exists whatever the checkpoint stores. The expert weights were
/// the opposite case — fp4 bytes on disk read as bf16 by an op with no fp4 arm, which is noise.
///
/// Size, so nobody has to guess how much of the model this is: `n_head * kv_lora * v_head`. On Kimi
/// K2.7 that is 64*512*128 = 4.19M values against ~16.9G in one layer's experts — about 0.025%.
///
/// It is reported through `build.json` rather than left implicit, because "all-MXFP4 except one
/// derived 4M tensor" is a fact a benchmark comparison needs to state, and the alternative — a
/// number nobody can reconcile with the claimed dtype — is the failure this whole line of work
/// exists to prevent. Closing it needs an encoding parameter on ops 52/57.
pub(super) fn mxfp4_bf16_exceptions() -> &'static [&'static str] {
    &["MlaMergeFold/Wuv", "OUvFold/Wuv"]
}

/// What the CHECKPOINT says its weights are, read from `config.json`.
///
/// `None` = no `quantization_config`, i.e. an unquantized checkpoint or a host-prepped bf16 dir —
/// the historical case, where the env flags decide and nothing changes.
///
/// WHY THIS EXISTS. The first real GLM-5.2 emit produced a bf16 block from a checkpoint that is
/// block-fp8 on disk: `weight_enc: "bf16"`, `MoeExpertGlu` instead of `MoeExpertGluFp8Blk`. Nothing
/// on this path read `quantization_config` at all — the encoding came only from `PLOW_FP8`, so
/// omitting the flag silently asked for bf16 weights THAT DO NOT EXIST, and the block-fp8 expert
/// arms built for this exact model family were never reached.
///
/// Two traps in the parsing, both live in this file's target config:
///
///   * the dtype key is `dtype`, not `torch_dtype` — HF renamed it, and GLM-5.2-FP8 carries only
///     the new spelling. A `torch_dtype`-keyed probe finds nothing and falls back to bf16;
///   * `dtype` is `"bfloat16"` on this checkpoint ANYWAY, because it describes the COMPUTE dtype.
///     The storage dtype is in `quantization_config`. Inferring the weight encoding from the dtype
///     field would read "bfloat16" off an fp8 checkpoint and be confidently wrong.
///
/// So this reads `quantization_config` and nothing else.
pub(super) fn mla_ckpt_enc(dir: &Path) -> Option<MoeEnc> {
    let v: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).ok()?).ok()?;
    // A multimodal wrapper nests `quantization_config` under `text_config` with the rest of the
    // text geometry. Reading only the root found NOTHING on such a checkpoint and returned None,
    // which this function's caller reads as "unquantized" and answers with the flags — so a
    // Kimi-K2.7-Code emit produced bf16 expert ops for a checkpoint whose routed experts are
    // 4-bit. That is the exact substitution the refusal below exists to prevent, reached by
    // looking in the wrong place rather than by a missing arm.
    let root = &v;
    let v = match root["model_type"].as_str() {
        Some("glm5_next") | Some("kimi_k25") => root.get("text_config").unwrap_or(root),
        _ => root,
    };
    // GLM-5.3-Flash keeps `quantization_config` at the ROOT of its wrapper config (the quantizer
    // writes it beside `text_config`, with `modules_to_not_convert` spelled on the wrapper's module
    // names), so the nested probe alone answers "unquantized" for a block-fp8 checkpoint.
    let q = v
        .get("quantization_config")
        .or_else(|| root.get("quantization_config"))?;
    let method = q.get("quant_method").and_then(|m| m.as_str()).unwrap_or("");
    let fmt = q.get("fmt").and_then(|m| m.as_str()).unwrap_or("");
    // The block-fp8 the expert/dense arms implement: e4m3 with a [128,128] scale grid. The 128 is
    // not a parameter anywhere in this emitter — `div_ceil(128)` is written into every scale-grid
    // size — so a checkpoint quantized at any other block size would bind grids of the wrong shape.
    // Check it rather than assume it; the field exists precisely because it can vary.
    if method == "fp8" {
        let blk: Vec<u64> = q
            .get("weight_block_size")
            .and_then(|b| b.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
            .unwrap_or_default();
        assert!(
            fmt.is_empty() || fmt == "e4m3",
            "checkpoint quantization_config.fmt = {fmt:?}; the block-fp8 arms are e4m3 only. \
             Missing capability: `fp8_fmt_{fmt}`."
        );
        assert!(
            blk == vec![128, 128],
            "checkpoint quantization_config.weight_block_size = {blk:?}, but every scale-grid size \
             in this emitter is written as div_ceil(128) — a different block size would bind grids \
             of the wrong shape against weights that look fine. Missing capability: \
             `fp8_block_size_{blk:?}`."
        );
        return Some(MoeEnc::Fp8Blk);
    }
    if method == "quark" {
        let w = &q["global_quant_config"]["weight"];
        assert!(
            v["model_type"] == "glm_moe_dsa"
                && w["dtype"] == "fp4"
                && w["group_size"] == 32
                && w["scale_format"] == "e8m0",
            "Quark checkpoint requires GLM MLA with fp4/group32/e8m0 weights"
        );
        let layers = v["num_hidden_layers"].as_u64().expect("num_hidden_layers");
        for layer in 0..layers {
            for proj in [
                "q_a_proj",
                "q_b_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
                "o_proj",
            ] {
                let name = format!("model.layers.{layer}.self_attn.{proj}");
                let weight = &q["layer_quant_config"][&name]["weight"];
                assert!(
                    weight["dtype"] == "fp8_e4m3"
                        && weight["block_size"] == serde_json::json!([128, 128]),
                    "Quark attention projection {name} must be block-FP8 [128,128]"
                );
            }
        }
        return Some(MoeEnc::Mxfp4);
    }
    // compressed-tensors `pack-quantized` int4 (Kimi-K2.7-Code's routed experts). Every field is
    // CHECKED rather than assumed, because each one that differs is a different kernel: the
    // container is only byte-compatible with the mxfp4 load at 4 bits, the fragment only covers
    // exactly one scale at group_size 32, and the offset-8 decode in `plow_int4x8_to_f16x4` is
    // only correct for a SYMMETRIC scheme (an asymmetric one carries its own zero point per
    // group, which nothing here binds).
    if method == "compressed-tensors" {
        let g = q.get("config_groups").and_then(|g| g.as_object());
        let w = g
            .and_then(|g| g.values().next())
            .and_then(|v| v.get("weights"))
            .unwrap_or_else(|| {
                panic!("checkpoint quantization_config.config_groups has no weights entry")
            });
        let num = |k: &str| w.get(k).and_then(|v| v.as_u64());
        let fmt = q.get("format").and_then(|f| f.as_str()).unwrap_or("");
        let ty = w.get("type").and_then(|t| t.as_str()).unwrap_or("");
        let sym = w
            .get("symmetric")
            .and_then(|t| t.as_bool())
            .unwrap_or(false);
        let bits = num("num_bits").unwrap_or(0);
        let group = num("group_size").unwrap_or(0);
        assert!(
            fmt == "pack-quantized" && ty == "int" && sym && bits == 4 && group == 32,
            "checkpoint compressed-tensors weights are format={fmt:?} type={ty:?}              symmetric={sym} num_bits={bits} group_size={group}; the int4 arm reads              pack-quantized int4, symmetric, group_size 32 and nothing else. Missing              capability: `ckpt_quant_ct_{ty}{bits}_g{group}`."
        );
        return Some(MoeEnc::Int4G32);
    }
    // Anything else is a quantization we cannot emit. REFUSE rather than fall back to bf16: the
    // weights on disk are not bf16, so a bf16 packet is a WRONG packet, not an unoptimised one —
    // the same rule that makes w8a16-on-gfx950 a refusal rather than a silent substitution.
    panic!(
        "checkpoint quantization_config.quant_method = {method:?}, which this emitter cannot emit \
         for the MLA+MoE family. Missing capability: `ckpt_quant_{method}`. It supports \
         quant_method \"fp8\" with fmt e4m3 and weight_block_size [128,128] (ops 45/46/48/49), or \
         an unquantized checkpoint. Emitting bf16 here would ask the loader to bind bf16 weights \
         that do not exist in this checkpoint."
    )
}

/// The MoE weight encoding an emit run asks for, from the environment.
///
/// `PLOW_MXFP4=1` now RETURNS [`MoeEnc::Mxfp4`] — both blockers are cleared. The decode experts
/// took an encoding field (`i[6]`, not `i[3]`; see [`MoeEnc::DECODE_SLOT`]) and the combined object
/// carries the A4W4 experts and the w4a16 projections together, so the packet no longer strands
/// half its ops in an object that cannot run them.
///
/// Setting `PLOW_FP8=1` alongside asks for two encodings in one packet and is refused: a run is all
/// of one thing. The single documented exception is [`mxfp4_bf16_exceptions`].
pub(super) fn mla_moe_enc_env(dir: &Path) -> MoeEnc {
    // THE AXIS NAMES MEAN THE SAME THING HERE AS ON THE DENSE PATH — which is why one of them is
    // refused rather than aliased.
    //
    // `PLOW_W8A16` IS this family's fp8 profile: the block-fp8 expert arms take fp8 weights and
    // leave the activation bf16 ("x stays bf16 (w8a16)", runtime/amd/op_moe.h). So it is a true
    // alias for `PLOW_FP8` and accepted as one.
    //
    // `PLOW_W8A8` is NOT. There is no activation-quantized fp8 expert arm: ops 45/46/48/49 are
    // w8a16 in every instantiation. Accepting it as an alias would hand back w8a16 when w8a8 was
    // asked for — silently substituting a different computation under a flag that named one
    // precisely, which is the failure this renaming existed to remove. The activation-quantizing
    // option for this family is A4W4 (`PLOW_MXFP4`), where BOTH operands are 4-bit.
    let cfg = emit_config::active();
    let w8a16 = cfg.w8a16;
    assert!(
        !cfg.w8a8,
        "PLOW_W8A8=1 is not implementable for the MLA+MoE family: its block-fp8 expert arms (ops \
         45/46/48/49) are w8a16 in every instantiation — fp8 weights, bf16 activations — so there \
         is nothing to quantize the activation with. Missing capability: `moe_w8a8`. Use \
         PLOW_W8A16=1 (or PLOW_FP8=1) for this family's fp8 profile, or PLOW_MXFP4=1 for A4W4, \
         which is the one path here that narrows the activation too."
    );
    let use_fp8 = cfg.fp8 || w8a16;
    let mxfp4 = cfg.mxfp4;
    assert!(
        !(mxfp4 && use_fp8),
        "PLOW_MXFP4=1 and PLOW_FP8=1 together would ask for two weight encodings in one packet. \
         A run is ALL-mxfp4 or ALL-fp8 or ALL-bf16; pick one."
    );
    let asked = MoeEnc::from_flags(use_fp8, mxfp4);
    // THE CHECKPOINT WINS, because it is a FACT and the flags are a REQUEST. What is on disk
    // decides what the ops can read; a flag can only ask. Where they agree this is a no-op, where
    // the checkpoint is unquantized the flags decide exactly as before, and where they CONTRADICT
    // the request is refused rather than silently granted or silently ignored.
    match mla_ckpt_enc(dir) {
        None => asked,
        Some(ck) if ck == asked => ck,
        // Nothing was asked for and the checkpoint is quantized: adopt it. This is the case that
        // was silently emitting bf16 against fp8 weights.
        Some(ck) if asked == MoeEnc::Bf16 => {
            eprintln!(
                "  weight encoding {ck:?} detected from the checkpoint's quantization_config \
                 (no PLOW_FP8/PLOW_MXFP4 set)."
            );
            ck
        }
        Some(ck) => panic!(
            "the checkpoint's quantization_config says its weights are {ck:?}, but the environment \
             asked for {asked:?}. The bytes on disk decide what the ops can read, so this cannot be \
             honoured either way round — unset the flag to use the checkpoint as quantized, or \
             point at a checkpoint in the requested encoding."
        ),
    }
}

/// Why `FlashGatherPrefill` (op 55) still has no emit site, and what would give it one.
///
/// NOT an emitter oversight and NOT a missing flash kernel — `d_flash_gather_prefill` exists, is
/// dispatched, and is correct. What is missing is its `idx` operand. Its own header states the
/// shape: "`idx` is one top_k row PER QUERY — `[b][t][top_k]` — because a sparse prefill selects a
/// different set for every query token, which is exactly the axis the dense decode gather did not
/// have." Nothing in the tree produces that array.
///
/// The two ops that would have to grow a token axis, with what they are today:
///
/// | op | today | what a T-row form needs |
/// |----|-------|--------------------------|
/// | `IndexScore` (58) | `t0=Score(f32[ctx])` for ONE query; `i0=n_batch i1=index_heads i2=kv_stride i3=index_head_dim`, `f0=scale` | `t0=Score(f32[T][ctx])`, `t1=Qidx(bf16[T][HI][DI])`, plus `i4=n_tok`. The MFMA form already tiles the key matrix through LDS and re-streams it per query; at T rows that key tile is shared by every query in the tile, so this should get FASTER per token, not slower — the same reuse the grouped MoE GEMM found. |
/// | `IndexSelect` (59) | `t0=iidx(i32[top_k])`, one cooperative launch, 7 radix passes over `ctx` packed keys, `i0=ctx i1=top_k` | `t0=iidx(i32[T][top_k])` and `i2=n_tok`. The grid-barrier structure is the hard part: today ONE selection owns the whole 32-CU slice and its `ighist`/`igctl` scratch. T selections either serialize over that (T grid-syncs, likely far too slow) or need per-token histogram/ctl scratch (`[T][7][256]` u32 and `[T][3]` u32) so tokens can be selected concurrently across the slice. The second is the interesting one and is a real design question, not a mechanical widening — which is why this is a kernel-side scoping note and not something to guess at from here. |
///
/// A causality constraint comes with it that decode never had to state: query token `t` sits at
/// `kv_len - n_tok + t`, so token `t`'s selection must be drawn only from KV rows `<= that`. The
/// gather flash applies NO mask (`window = 0`, and the dense `keep` predicate is bypassed under
/// `GATHER`) precisely because "the selected set is assumed causal — the selector produced it". So
/// a T-row selector owns causality entirely; a flat top-k over all `ctx` for every query would let
/// early tokens attend to the future, and the flash would not catch it.
///
/// Until then this family's prefill emits the DENSE `FlashMlaPrefill` at every ctx, including with
/// the DSA gate armed. That is correct — it is the baseline the crossover was measured against —
/// and ctx-linear rather than ctx-constant, so the gather's win at long prompts is unclaimed.
///
/// The emitter side is ready: `n.iidx` would be declared `[T][index_topk]` by the same `rows`
/// widening every other prefill activation already goes through, and the flash emit is one branch
/// (`if dsa { FlashGatherPrefill } else { FlashMlaPrefill }` with `t7 = n.iidx`, `i6 = itk`) exactly
/// as the decode path already does.
pub(super) fn _flash_gather_prefill_contract() {}

/// The prefill bucket ladder for the MLA family, capped at `ctx`.
///
/// Same rungs as the dense-GQA path's shipped ladder — a 20-token prompt must not pay for a
/// 4096-row program, and T is a compile-time constant of a packet, so the compiler emits several and
/// the runtime picks the smallest that fits. The rungs are not re-derived here: the wave-quantised
/// ladder (`PLOW_PF_LADDER=wave`) is tied to the sm_120 128x128 tile, and this family's prefill
/// object is gfx950-only, so guessing tread positions for it would be worse than the power-of-two
/// default until there is a measurement to place them.
pub(crate) fn glm_prefill_buckets(ctx: u32) -> Vec<u32> {
    [128u32, 512, 1024, 2048, 4096, 8192]
        .into_iter()
        .filter(|&x| x <= ctx)
        .collect()
}

/// Prefill buckets requested for the MLA `--block` emit, from the environment, plus the scope.
///
/// OFF by default, and deliberately: the prefill program stops at the post-attention norm (no FFN
/// kernel exists — see [`emit_glm_mla_prefill`]), so a blob carrying prefill buckets makes
/// `Engine::has_prefill()` true and flips the block harness onto a path whose output tensor the
/// program never writes. Opting in is how a bring-up run asks for the MLA prefill arm without
/// changing what every existing decode asset emits.
///
///   * unset / `0`      — decode-only, byte-identical to before this change;
///   * `1`              — attention-only buckets on the ladder above;
///   * `128,512`        — attention-only buckets on the given rungs;
///   * `full`           — whole-layer prefill (attention + FFN) on the whole ladder;
///   * `full:128,512`   — whole-layer prefill on the given rungs only.
///
/// Every list also gets the 8192 rung once ctx reaches it ([`crate::ALWAYS_RUNG`]), although every
/// activation is declared for the WIDEST bucket and `act.part` alone is `T * top_k * hidden` f32 —
/// 1.6 GiB at T=8192 on GLM-5.2. The scoped-list form still trims the rungs below it, and before it
/// the only way to limit the ladder also silently downgraded the scope to attention-only, which
/// for a MODEL emit produces a blob that cannot sample.
pub(crate) fn glm_prefill_buckets_env(ctx: u32) -> (Vec<u32>, PrefillScope) {
    let parse_list = |list: &str| -> Vec<u32> {
        list.split(',')
            .filter_map(|s| s.trim().parse::<u32>().ok())
            .filter(|&x| x > 0 && x <= ctx)
            .collect()
    };
    match emit_config::active().mla_prefill.as_deref() {
        None | Some("") | Some("0") => (Vec::new(), PrefillScope::Attn),
        Some("1") => (glm_prefill_buckets(ctx), PrefillScope::Attn),
        Some("full") => (glm_prefill_buckets(ctx), PrefillScope::Full),
        Some(s) if s.starts_with("full:") => (
            crate::with_always_rung(parse_list(&s["full:".len()..]), ctx),
            PrefillScope::Full,
        ),
        Some(list) => (
            crate::with_always_rung(parse_list(list), ctx),
            PrefillScope::Attn,
        ),
    }
}

/// Emit ONE MoE (sparse) GLM decoder block — the exact block validated by the B4 harness. `slot`
/// indexes `tn.lw`/`tn.ckv`/`tn.krot`. `use_fp8` selects the block-fp8 expert opcodes (45/46) over
/// the bf16 ones (41/42). Returns the MoeCombine completion dep.
/// The BATCHED-DECODE MoE FFN seam: `rows` sequences, one token each, routed through the
/// PREFILL grouped-expert family at `T = rows`.
///
/// Exists because the decode MoE ops carry no token dimension at all (`glm52-batched-decode-scope.md`
/// correction 3), and extending four decode kernels with one would also be the wrong shape: at
/// B=16 with top-8 of 256 experts the grouped form reads each touched expert's weights ONCE for
/// every row that chose it, which is the amortisation batching exists for. Direct precedent for
/// reusing the `*Pf` family on a non-prefill shape: `emit_glm_dense_block_prefill`'s degenerate
/// `n_exp = 1, top_k = 1` dense FFN.
///
/// Differences from the prefill seam, each deliberate:
///   * projections use GEMV-family at `M = rows`, with optional native BF16 GEMMs at
///     qualified decode rungs; `check_gemv_capacity` gates the interpreter pairing;
///   * the TP fold is the decode ONE-SHOT `XReduce` over `rows*h` elements, not the row-banded
///     two-shot — banding exists to overlap an 8k-row chunk's fabric time, and at 16 rows the
///     band bookkeeping costs more than it hides;
///   * the `PLOW_MOE_PF_A8` gathered-fp8-A arm is NOT taken: its producer is the prefill
///     AddNorm's quant epilogue, which the decode chain does not emit.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm_moe_ffn_rows(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    slot: usize,
    rows: u32,
    enc: MoeEnc,
    x_out: u32,
    c_rn2: u32,
    xgate: &mut u32,
    xr_cus: &[u32],
    raw_output: bool,
) -> u32 {
    let all = b.all();
    let one = vec![0u32];
    let (h, e, tk, imoe) = (c.hidden, c.n_exp, c.top_k, c.moe_inter);
    let tp = c.tp;
    let imoe_l = imoe / tp;
    let imoe_e = if c.ep { imoe } else { imoe_l };
    let w = &n.lw[slot];
    let lin_fp8 = glm_linear_fp8(enc);
    assert!(
        n.meta != TENSOR_NONE,
        "batched decode FFN needs the grouped-prefill scratch (meta/row_token/...) — \
         declare_glm_rows_batched gates it on max(rows, dbatch) > 1"
    );

    // Router score at M = rows, then the PREFILL top-k tail (the decode tail under a token loop,
    // bit-identical per token) and the align/sort that the grouped ops read.
    let score_op = if c.has_dsa || c.quark_mixed {
        DevOp::GemmF32
    } else if enc == MoeEnc::Mxfp4 {
        DevOp::GemvMxfp4
    } else {
        glm_decode_gemm_tile(rows, e, h, b.n_cu()).unwrap_or(DevOp::Gemv)
    };
    // PLOW_GLM_ROUTER_RAW at <= 8 rows on the gfx950 AITER route only: its table needs no align,
    // and the fold's tail slot is the AITER call's (`dfold` below).
    let router_raw = (rows <= 8 && glm_aiter_gfx950(c, b.n_cu(), enc))
        .then(|| glm_router_raw_ctr(b, score_op, rows))
        .flatten();
    let raw_fold = glm_shared_fold(c, enc);
    let c_score = b.emit(
        score_op,
        glm_decode_gemv_cus(&all, score_op, e, h),
        &[c_rn2],
        |d| {
            d.t[0] = n.rlogit;
            d.t[1] = n.xn2;
            d.t[2] = w.wr;
            if enc == MoeEnc::Mxfp4 && !c.quark_mixed {
                d.t[3] = w.wr_s;
            }
            d.i[0] = rows;
            d.i[1] = e;
            d.i[2] = h;
            if let Some(ctr) = router_raw {
                glm_router_raw_fields(d, c, n.tab, w.bias, ctr, raw_fold);
            }
        },
    );
    // PLOW_GLM_DECODE_GEMM_GROUP: the shared gate/up read only `xn2`, so emit them straight after
    // the router GEMM. The three native GEMMs become adjacent (one overlap run under
    // PLOW_AMD_DECODE_GEMM_OVERLAP) and top-k and Glu share one interpreter segment.
    let pre_gu = (emit_config::active().glm_decode_gemm_group()
        && !lin_fp8
        && (rows as u64) * (h as u64) > crate::gm_lds_halves()
        && glm_decode_lt_routes(rows, [imoe_l, h]))
    .then(|| {
        [(n.shfu, w.shg), (n.shfu_up, w.shu)].map(|(out, wt)| {
            emit_glm_decode_gemm_lt(b, c, enc, rows, [out, n.xn2, wt], [imoe_l, h], &[c_rn2])
                .expect("routed to the native GEMM")
        })
    });
    let aiter950 = glm_aiter_gfx950(c, b.n_cu(), enc);
    let resident = emit_config::active().glm_moe_resident() && !aiter950;
    assert!(
        !resident || matches!(rows, 1 | 2 | 4 | 8 | 16 | 32),
        "resident GLM MoE decode requires rows 1/2/4/8/16/32"
    );
    assert!(
        !aiter950 || rows <= 8192,
        "gfx950 AITER MoE decode rows exceed 8192"
    );
    let flat = resident || (emit_config::active().glm_moe_flat_decode && matches!(rows, 2 | 4 | 8));
    if flat {
        assert!(
            enc == MoeEnc::Fp8Blk
                && tp == 8
                && !c.ep
                && b.n_cu() == 304
                && (h, imoe_e, e, tk) == (6144, 256, 256, 8),
            "flat GLM MoE requires gfx942 TP8 H6144/I256/E256/top8"
        );
    }
    // PLOW_GLM_MOE_SHARED_FOLD is a PREFILL fold: decode keeps its own shared-expert GEMV pair
    // (one row has no reuse to win back), and expert `e` is simply never selected here. What the
    // decode route must agree on is the TABLE LENGTH — `i[3]` is what `bind_packed_experts` sizes
    // the packed slab from, and a decode instruction claiming 256 against a 257-entry table would
    // make the two disagree about which allocation the pointers describe.
    let e_all = e + u32::from(glm_shared_fold(c, enc));
    let det = !flat && !aiter950 && moe_pf_fuse(tk) == MoePfFuse::Det;
    // PLOW_GLM_DECODE_SHARED_FOLD: route the shared expert as the constant tail slot here too
    // (the prefill fold's router i[5]), so it runs A4W4 in the grouped ops like vLLM's routed
    // path instead of the W4A16 GEMV pair, and its two decode packets disappear.
    // The gfx950 AITER call folds the shared expert at decode too, as vLLM's does: one more
    // top-9 slot in the same kernel instead of the shared GEMV pair.
    let dfold =
        emit_config::active().glm_decode_shared_fold || (aiter950 && glm_shared_fold(c, enc));
    assert!(!dfold || aiter950 || (glm_shared_fold(c, enc) && enc == MoeEnc::Mxfp4 && !flat && !det
        && !emit_config::active().glm_routed_w8a8 && !emit_config::active().glm_shared_w8a8),
        "PLOW_GLM_DECODE_SHARED_FOLD requires PLOW_GLM_MOE_SHARED_FOLD on the grouped MXFP4 decode path");
    let (e_route, tk_route) = if dfold { (e_all, tk + 1) } else { (e, tk) };
    // PLOW_GLM_DECODE_GLUE_CUS: the top-k tail is block-per-token, so `rows` workgroups is
    // its saturation point (the prefill twin already sizes it so); the combine saturates at
    // one thread per element (`elem_cus`). Both are pure narrowings, bit-identical.
    let glue_cus = emit_config::active().glm_decode_glue_cus;
    let router_cus: Vec<u32> = if glue_cus {
        (0..rows.min(b.n_cu())).collect()
    } else {
        all.clone()
    };
    let combine_cus = if glue_cus {
        elem_cus(&all, rows * h)
    } else {
        all.clone()
    };
    let c_router = if router_raw.is_some() {
        assert!(
            dfold == raw_fold && !det && !flat,
            "PLOW_GLM_ROUTER_RAW: AITER route only"
        );
        b.isolate(c_score);
        c_score
    } else {
        b.emit(DevOp::MoeRouterTopkPf, router_cus, &[c_score], |d| {
            d.t[0] = n.tab;
            d.t[1] = n.rlogit;
            d.t[3] = w.bias;
            if det {
                d.t[2] = n.part;
                d.i[0] = h;
            }
            d.i[1] = e;
            d.i[2] = tk;
            d.i[3] = GLM_ROUTER_FLAGS;
            d.i[4] = rows;
            d.i[5] = u32::from(dfold);
            d.i[6] = c.n_group;
            d.i[7] = c.topk_group;
            d.f[0] = c.route_scale;
        })
    };
    // The gfx950 AITER call sorts the router's table itself (`plow_moe_aiter_prepare_table`).
    let c_routes = if flat || aiter950 {
        c_router
    } else {
        b.emit(DevOp::MoeAlignPf, one.clone(), &[c_router], |d| {
            d.t[0] = n.meta;
            d.t[1] = n.tab;
            d.t[2] = n.row_token;
            d.t[3] = n.row_partidx;
            d.t[4] = n.row_gate;
            d.i[0] = rows;
            d.i[1] = e_route;
            d.i[2] = tk_route;
        })
    };

    // Shared expert at M = rows. The decode fused ops that cannot carry M (`DenseGluFp8Blk` is
    // i0=N) unfuse into their GEMV halves; the plain arm is `GemvGlu`, which takes M directly.
    // PLOW_GLM_DECODE_GLU_ROWS: d_glu is a grid-stride map of 8 elements per thread, so the
    // workgroup count changes only who computes each element.
    let glu_cus = if emit_config::active().glm_decode_glu_rows {
        elem_cus(&all, (rows * imoe_l).div_ceil(8))
    } else {
        one.clone()
    };
    let c_shglu = if dfold {
        c_routes
    } else if emit_config::active().glm_shared_w8a8 {
        emit_glm_shared_w8a8_glu(b, c, &all, n, w, rows, h, imoe_l, c_rn2)
    } else if lin_fp8 {
        let gemv_half = |b: &mut Builder, out: u32, wt: u32, ws: u32| {
            b.emit(DevOp::GemvFp8Blk, all.clone(), &[c_rn2], |d| {
                d.t[0] = out;
                d.t[1] = n.xn2;
                d.t[2] = wt;
                d.t[5] = ws;
                d.i[0] = rows;
                d.i[1] = imoe_l;
                d.i[2] = h;
                d.i[4] = 0;
            })
        };
        let c_g = gemv_half(b, n.shfu, w.shg, w.shg_s);
        let c_u = gemv_half(b, n.shfu_up, w.shu, w.shu_s);
        b.emit(DevOp::Glu, glu_cus.clone(), &[c_g, c_u], |d| {
            d.t[0] = n.shfu;
            d.t[1] = n.shfu;
            d.t[2] = n.shfu_up;
            d.i[0] = rows * imoe_l;
            let (act, limit) = glm_glu_act(c);
            d.i[1] = act;
            d.f[1] = limit;
        })
    } else if (rows as u64) * (h as u64) > crate::gm_lds_halves() || c.swiglu_limit.is_some() {
        // A clamped checkpoint takes this split unconditionally: GemvGlu's epilogue is gate-only.
        // TASK-9 FIT GATE, GemvGlu leg: gemv_glu_rows is in op_gemm.h's always-staged family
        // ("read x ONLY through LDS"), so the fused form carries the same rows*K promise the
        // GemvQkv gate above enforces. Past the fit, split into two GEMV halves + Glu.
        // GemvMxfp4 and plain Gemv both have a non-LDS fallback at this shape.
        let gemv_half = |b: &mut Builder, out: u32, wt: u32, scale: u32| {
            if let Some(counter) =
                emit_glm_decode_gemm_lt(b, c, enc, rows, [out, n.xn2, wt], [imoe_l, h], &[c_rn2])
            {
                return counter;
            }
            let op = if enc == MoeEnc::Mxfp4 {
                DevOp::GemvMxfp4
            } else {
                glm_decode_gemm_tile(rows, imoe_l, h, b.n_cu()).unwrap_or(DevOp::Gemv)
            };
            b.emit(
                op,
                glm_decode_gemv_cus(&all, op, imoe_l, h),
                &[c_rn2],
                |d| {
                    d.t[0] = out;
                    d.t[1] = n.xn2;
                    d.t[2] = wt;
                    if enc == MoeEnc::Mxfp4 {
                        d.t[3] = scale;
                    }
                    d.i[0] = rows;
                    d.i[1] = imoe_l;
                    d.i[2] = h;
                },
            )
        };
        // PLOW_GLM_KDA_PROJ_GROUP: the shared gate/up GemmSmall pair as one grouped packet pair.
        let group = (pre_gu.is_none()
            && emit_config::active().glm_kda_proj_group
            && enc != MoeEnc::Mxfp4
            && !glm_decode_lt_routes(rows, [imoe_l, h])
            && glm_decode_gemm_tile(rows, imoe_l, h, b.n_cu()) == Some(DevOp::GemmSmall))
        .then(|| {
            b.emit_gemm_small_group(
                rows,
                &[
                    (n.shfu, n.xn2, w.shg, imoe_l, h),
                    (n.shfu_up, n.xn2, w.shu, imoe_l, h),
                ],
                &[c_rn2],
            )
        })
        .flatten();
        let [c_g, c_u] = match (pre_gu, group) {
            (Some(pre), _) => pre,
            (None, Some(g)) => [g, g],
            (None, None) => [
                gemv_half(b, n.shfu, w.shg, w.shg_s),
                gemv_half(b, n.shfu_up, w.shu, w.shu_s),
            ],
        };
        b.emit(DevOp::Glu, glu_cus.clone(), &[c_g, c_u], |d| {
            d.t[0] = n.shfu;
            d.t[1] = n.shfu;
            d.t[2] = n.shfu_up;
            d.i[0] = rows * imoe_l;
            let (act, limit) = glm_glu_act(c);
            d.i[1] = act;
            d.f[1] = limit;
        })
    } else {
        let shglu_op = if enc == MoeEnc::Mxfp4 {
            DevOp::GemvGluMxfp4
        } else {
            DevOp::GemvGlu
        };
        b.emit(shglu_op, all.clone(), &[c_rn2], |d| {
            d.t[0] = n.shfu;
            d.t[1] = n.xn2;
            d.t[2] = w.shg;
            d.t[5] = w.shu;
            if enc == MoeEnc::Mxfp4 {
                d.t[3] = w.shg_s;
                d.t[4] = w.shu_s;
            }
            d.i[0] = rows;
            d.i[1] = imoe_l;
            d.i[2] = h;
            glm_require_gate_only_act(c, DevOp::GemvGlu);
            d.i[5] = GLM_ACT_SILU;
        })
    };
    let c_shd = if dfold {
        c_shglu
    } else if emit_config::active().glm_shared_w8a8 {
        emit_glm_shared_w8a8_down(
            b,
            &all,
            n,
            w,
            rows,
            h,
            imoe_l,
            if raw_output { n.attn } else { n.shared },
            c_shglu,
        )
    } else if lin_fp8 {
        b.emit(DevOp::GemvFp8Blk, all.clone(), &[c_shglu], |d| {
            d.t[0] = if raw_output { n.attn } else { n.shared };
            d.t[1] = n.shfu;
            d.t[2] = w.shd;
            d.t[5] = w.shd_s;
            d.i[0] = rows;
            d.i[1] = h;
            d.i[2] = imoe_l;
            d.i[4] = 0;
        })
    } else if let Some(counter) = emit_glm_decode_gemm_lt(
        b,
        c,
        enc,
        rows,
        [if raw_output { n.attn } else { n.shared }, n.shfu, w.shd],
        [h, imoe_l],
        &[c_shglu],
    ) {
        counter
    } else {
        let shd_op = if enc == MoeEnc::Mxfp4 {
            DevOp::GemvMxfp4
        } else {
            glm_decode_gemm_tile(rows, h, imoe_l, b.n_cu()).unwrap_or(DevOp::Gemv)
        };
        b.emit(shd_op, all.clone(), &[c_shglu], |d| {
            // The combine below reads the shared partial from `n.attn` under `raw_output`
            // (the fp8/W8A8 arms above already write there); the bf16 arm wrote `n.shared`,
            // so every rung wider than one row summed the attention output instead of the
            // shared expert — first token right, garbage after it. Same fix as the one-row
            // decode block.
            d.t[0] = if raw_output { n.attn } else { n.shared };
            d.t[1] = n.shfu;
            d.t[2] = w.shd;
            if enc == MoeEnc::Mxfp4 {
                d.t[3] = w.shd_s;
            }
            d.i[0] = rows;
            d.i[1] = h;
            d.i[2] = imoe_l;
            d.f[0] = 1.0;
        })
    };

    let routed_w8a8 = emit_config::active().glm_routed_w8a8;
    // gfx950 AITER at TP: BF16 rows straight into the reduce source (mode 4, no combine);
    // otherwise into `part` (mode 2) for the one-partial combine below.
    let aiter_direct = aiter950 && tp > 1;
    let c_d = if aiter950 {
        let counter = b.emit(DevOp::MoeAiterFp8Pf, one.clone(), &[c_routes, c_rn2], |d| {
            d.t = [
                if aiter_direct { n.dg_tp } else { n.part },
                n.xn2,
                w.ewt_ai,
                w.est,
                n.meta,
                n.row_token,
                n.row_partidx,
                n.row_gate,
            ];
            let mode = if aiter_direct { 4 } else { 2 };
            d.i = [rows, h, imoe_e, e_route, tk_route, 64, mode, 2];
            d.j[0] = n.tab + 1;
            d.j[1] = GLM_MOE_NATIVE_ALIGN_NPART;
        });
        b.isolate(counter);
        counter
    } else if routed_w8a8 {
        emit_glm_routed_w8a8(b, c, n, w, rows, h, imoe_e, e, tk, c_rn2, c_routes)
    } else if flat {
        let counter = b.emit(DevOp::MoeAiterFp8Pf, one.clone(), &[c_routes, c_rn2], |d| {
            d.t = [
                n.part,
                n.xn2,
                w.ewt,
                w.est,
                n.tab,
                TENSOR_NONE,
                TENSOR_NONE,
                TENSOR_NONE,
            ];
            d.i = [rows, h, imoe_e, e_all, tk, 0, 1, u32::from(resident)];
        });
        b.isolate(counter);
        counter
    } else {
        let pf_w8a8 =
            !dfold && !det && glm_moe_dec_w8a8() && glm_moe_pf_w8a8(c, enc, false, tk, imoe_e, h);
        let pf_split = pf_w8a8 && glm_moe_pf_w8a8_split();
        let pf_fq = pf_w8a8 && !pf_split && emit_config::active().moe_pf_w8a8_fq;
        let c_x = if pf_w8a8 && !pf_split && !pf_fq {
            b.emit(
                DevOp::QuantFp8Block128,
                glm_quant128_cus(&all, rows, h),
                &[c_rn2],
                |d| {
                    d.t[..3].copy_from_slice(&[n.routed_xq, n.xn2, n.routed_xs]);
                    d.i[..3].copy_from_slice(&[rows, h, rows]);
                },
            )
        } else {
            c_rn2
        };
        // PLOW_MOE_W8A8_DEC: j1 = mark | bound on the align's 64-row tiles.
        let dec_mark = (pf_fq && emit_config::active().moe_w8a8_dec).then(|| {
            let slots = rows * tk_route;
            let tiles = e_route.min(slots) + slots / 64;
            assert!(
                tiles < 0x1_0000,
                "PLOW_MOE_W8A8_DEC tile bound {tiles} overflows j1"
            );
            packet::dev::MOE_W8A8_DEC_MARK | tiles
        });
        let c_g = b.emit(DevOp::MoeGroupGluPf, all.clone(), &[c_routes, c_x], |d| {
            if let Some(m) = dec_mark {
                d.j[1] = m;
            }
            d.t[0] = n.fu_g;
            d.t[1] = n.xn2;
            d.t[2] = w.ewt;
            d.t[3] = w.est;
            d.t[4] = n.meta;
            d.t[5] = n.row_token;
            if enc == MoeEnc::Mxfp4 {
                d.t[6] = n.row_partidx;
                d.t[7] = n.fu_scale;
            }
            d.i[0] = imoe_e;
            d.i[1] = h;
            d.i[2] = e_route;
            d.i[MoeEnc::PREFILL_SLOT] = enc.code();
            let (act, limit) = glm_glu_act(c);
            d.i[5] = act;
            d.f[1] = limit;
            if pf_split || pf_fq {
                d.t[7] = n.fu_scale;
                d.i[4] = rows;
                d.i[7] = if pf_split { 4 } else { 6 };
            } else if pf_w8a8 {
                d.t[1] = n.routed_xq;
                d.t[6] = n.routed_xs;
                d.t[7] = n.fu_scale;
                d.i[4] = rows;
                d.i[7] = 2;
            }
        });
        b.emit(DevOp::MoeGroupDownPf, all.clone(), &[c_g], |d| {
            d.t[0] = n.part;
            d.t[1] = n.fu_g;
            d.t[2] = w.ewt;
            d.t[3] = w.est;
            d.t[4] = n.meta;
            if enc == MoeEnc::Mxfp4 {
                d.t[5] = n.fu_scale;
            }
            d.t[6] = n.row_partidx;
            d.t[7] = n.row_gate;
            d.i[0] = h;
            d.i[1] = imoe_e;
            d.i[2] = e_route;
            d.i[MoeEnc::PREFILL_SLOT] = enc.code();
            if det {
                d.i[5] = tk.trailing_zeros() + 1;
            }
            if pf_w8a8 {
                d.t[5] = n.fu_scale;
                d.i[7] = if pf_split { 4 } else { 2 };
            }
            if let Some(m) = dec_mark {
                d.j[1] = m;
            }
        })
    };

    // Combine + the decode-shaped TP seam: one-shot XReduce over rows*h, then the layer-seam
    // AddNorm (or Residual), exactly as the single-row decode block ends.
    if tp > 1 {
        let c_cmb = if aiter_direct {
            c_d
        } else {
            b.emit(DevOp::MoeCombinePf, combine_cus, &[c_shd, c_d], |d| {
                d.t[0] = n.dg_tp;
                d.t[1] = TENSOR_NONE; // residual rides AFTER the all-reduce (else summed tp times)
                d.t[2] = if dfold {
                    TENSOR_NONE
                } else if raw_output {
                    n.attn
                } else {
                    n.shared
                };
                d.t[3] = n.part;
                d.i[0] = h;
                d.i[1] = if det || flat || routed_w8a8 || aiter950 {
                    1
                } else {
                    tk_route
                };
                d.i[2] = rows;
                d.i[3] = 0;
                d.i[4] = u32::from(det);
                d.i[7] = u32::from(flat || routed_w8a8 || aiter950);
            })
        };
        let c_xr = emit_xreduce(
            b,
            xgate,
            true,
            xr_cus,
            c_cmb,
            n.attn,
            rows * h,
            tp,
            n.slot_b,
        );
        if raw_output {
            c_xr
        } else if let Some(gin_next) = seam_next_gin(b, n, slot, tp) {
            b.emit(
                DevOp::AddNorm,
                decode_norm_cus(b.n_cu(), rows),
                &[c_xr],
                |d| {
                    d.t[0] = n.xn;
                    d.t[1] = x_out;
                    d.t[2] = n.xmid;
                    d.t[3] = n.attn;
                    d.t[4] = gin_next;
                    d.i[0] = rows;
                    d.i[1] = h;
                    d.f[0] = c.eps;
                },
            )
        } else {
            b.emit(DevOp::Residual, spine_cus(b.n_cu()), &[c_xr], |d| {
                d.t[0] = x_out;
                d.t[1] = n.xmid;
                d.t[2] = n.attn;
                d.i[0] = rows * h;
                d.f[0] = 1.0;
            })
        }
    } else {
        b.emit(DevOp::MoeCombinePf, all.clone(), &[c_shd, c_d], |d| {
            d.t[0] = if raw_output { n.attn } else { x_out };
            d.t[1] = if raw_output { TENSOR_NONE } else { n.xmid };
            d.t[2] = if dfold { TENSOR_NONE } else { n.shared };
            d.t[3] = n.part;
            d.i[0] = h;
            d.i[1] = if det || flat || routed_w8a8 || aiter950 {
                1
            } else {
                tk_route
            };
            d.i[2] = rows;
            d.i[3] = 0;
            d.i[4] = u32::from(det);
            d.i[7] = u32::from(flat || routed_w8a8 || aiter950);
        })
    }
}

pub(crate) fn emit_glm_block(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    slot: usize,
    ctx: u32,
    rows: u32,
    dbatch: u32,
    enc: MoeEnc,
    x_in: u32,
    x_out: u32,
    pre: &[u32],
    xgate: &mut u32,
    xr_cus: &[u32],
) -> u32 {
    assert!(slot < n.lw.len(), "slot out of range");
    // The MXFP4 arm lives INSIDE the block-fp8 kernels (`d_moe_expert_glu_fp8_blk` dispatches on
    // the encoding), so MXFP4 rides the same opcodes 45/46/48/49 that block-fp8 does and differs
    // only in `i[6]`. bf16 keeps the separate 41/42 opcodes. `use_fp8` therefore means "the
    // scale-table-carrying opcode pair", which is true for both quantized encodings.
    let c_rn2 = emit_glm_mla(
        b, c, n, slot, ctx, rows, dbatch, enc, x_in, pre, false, xgate, xr_cus,
    );
    emit_glm_moe_ffn(b, c, n, slot, rows, enc, x_out, c_rn2, xgate, xr_cus, false)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_glm_moe_ffn(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    slot: usize,
    rows: u32,
    enc: MoeEnc,
    x_out: u32,
    c_rn2: u32,
    xgate: &mut u32,
    xr_cus: &[u32],
    raw_output: bool,
) -> u32 {
    let use_fp8 = enc != MoeEnc::Bf16;
    let lin_fp8 = glm_linear_fp8(enc);
    let glu_split = glm_shared_glu_split(enc);
    // gfx950's AITER route keeps the row-major slab, so one row stays on the single-row MoE.
    if rows > 1
        || (emit_config::active().glm_moe_resident() && !glm_aiter_gfx950(c, b.n_cu(), enc))
        || emit_config::active().glm_routed_w8a8
    {
        // BATCHED DECODE FFN: the decode MoE op family carries no token dimension
        // (`MoeRouterTopk`/`MoeGroupGluFp8Blk`/`MoeGroupDownFp8Blk`/`MoeCombine` are all
        // single-row), so at rows > 1 the seam is emitted with the PREFILL family at T = rows —
        // the grouped form also happens to be the right shape: each touched expert's weights
        // cross HBM once for all the rows that chose it. Same move as the dense twin's
        // `emit_glm_dense_block_prefill` degenerate routing.
        return emit_glm_moe_ffn_rows(
            b, c, n, slot, rows, enc, x_out, c_rn2, xgate, xr_cus, raw_output,
        );
    }
    let all = b.all();
    let one = vec![0u32];
    let (h, e, tk, imoe) = (c.hidden, c.n_exp, c.top_k, c.moe_inter);
    let tp = c.tp;
    let imoe_l = imoe / tp; // this rank's SHARED-expert intermediate lanes (TP-sharded); tp==1 => imoe
                            // Routed-expert intermediate width: full moe_inter under EP (whole experts distributed across
                            // ranks — no CU-starve), else the TP shard. Under EP the host binds LOCAL experts (256/tp) whole,
                            // NULL for remote, and the kernel skips a null base; the combine XReduce folds the per-rank whole-
                            // expert partials in the same collective that already sums the shared partials.
    let imoe_e = if c.ep { imoe } else { imoe_l };
    let w = &n.lw[slot];
    // CONCURRENT EXPERT SEGMENTS: the M=1 experts underfill 256 CUs
    // (latency-starved, ~12x above the weight-bandwidth roofline), so run the top_k chosen experts as
    // CO-RESIDENT segments — each owns a DISJOINT CU slice (tk experts x 256/tk CUs), all gated on the
    // SAME router counter, so all tk run at once instead of serially on all-256. Pure work-PARTITION
    // change (the kernel's slice/nblk mechanism does the rest): 0 = serial all-256 baseline, 1 =
    // concurrent experts (shared serial), 2 = concurrent experts + co-resident (proactive) shared expert.
    // SHIP DEFAULT = 1 (co-resident experts): bit-exact, measured -17.4% on the MoE block (the M=1
    // experts collapse from serial-all-256 to tk concurrent 256/tk-CU segments). GLM_MOE_CORESIDENT=0
    // restores the serial baseline; =2 adds the proactive co-resident shared expert (marginal, opt-in).
    let cores: u32 = emit_config::active().glm_moe_coresident.unwrap_or(1);
    // Under cores>=2 the shared expert gets its own slice (parts = tk+1, slot tk), concurrent with the
    // tk routed experts; else it stays on all-256 (serial, ahead of the experts in the stream).
    //
    // GLM_SHARED_CUS makes that slice's WIDTH a knob instead of a consequence of `split(tk+1, ·)`.
    // `split` floors, so `tk+1 = 9` parts of 256 gives the tk routed experts 28 CUs each and the
    // shared expert the 32-CU remainder — the co-resident arrangement is ALREADY non-uniform, and
    // 28 is what costs the routed experts their even 2-channels-per-wave fill
    // (perf-data/glm52-kernel-review.md §4: GLU 24.72 -> 19.58 us, DOWN 25.94 -> 22.72 us at 32 CU).
    // The default below reproduces `split(tk+1, ·)` EXACTLY, so nothing moves unless asked.
    let n_cu = b.n_cu();
    let shared_w: u32 = emit_config::active()
        .glm_shared_cus
        .filter(|&s| s > 0 && s < n_cu)
        .unwrap_or(n_cu - tk * (n_cu / (tk + 1)));
    let routed_w = (n_cu - shared_w) / tk;
    assert!(
        routed_w > 0,
        "GLM_SHARED_CUS={shared_w} leaves no CUs for the {tk} routed experts"
    );
    let shared_cus: Vec<u32> = if cores >= 2 {
        ((n_cu - shared_w)..n_cu).collect()
    } else {
        all.clone()
    };
    // Per-slot routed-expert CU set: disjoint 1/tk (cores 1) or the `routed_w`-wide slice below the
    // shared expert's (cores 2), else all-256.
    let expert_cus = |b: &Builder, sl: u32| -> Vec<u32> {
        if cores >= 2 {
            (sl * routed_w..(sl + 1) * routed_w).collect()
        } else if cores >= 1 {
            b.split(tk, sl)
        } else {
            (0..n_cu).collect()
        }
    };
    // The router keeps all CUs: narrowing it off the shared expert's slice MEASURED +0.12 ms
    // (perf-data/glm52-decode-emitter-abs.md §3).
    let router_cus: Vec<u32> = all.clone();

    // --- MoE ---
    // 15 router. DEFAULT (split): the 256-expert x K=6144 score matmul is the ordinary MULTI-CU
    //   wave-cooperative GEMV (all.clone()) — was the single-CU scalar dot that measured 73% of the
    //   MoE layer — feeding a cheap 1-CU MoeRouterTopk tail (bit-exact selection).
    let c_router = {
        let score_op = if c.has_dsa || c.quark_mixed {
            DevOp::GemmF32
        } else if enc == MoeEnc::Mxfp4 {
            DevOp::GemvMxfp4
        } else {
            DevOp::Gemv
        };
        let raw = glm_router_raw_ctr(b, score_op, 1);
        let c_score = b.emit(score_op, router_cus.clone(), &[c_rn2], |d| {
            d.t[0] = n.rlogit;
            d.t[1] = n.xn2;
            d.t[2] = w.wr;
            if enc == MoeEnc::Mxfp4 && !c.quark_mixed {
                d.t[3] = w.wr_s;
            }
            d.i[0] = 1;
            d.i[1] = e;
            d.i[2] = h;
            if let Some(ctr) = raw {
                glm_router_raw_fields(d, c, n.tab, w.bias, ctr, false);
                if emit_config::active().glm_router_signal {
                    d.i[5] |= packet::dev::ROUTER_RAW_SIGNAL;
                }
            }
        });
        if raw.is_some() {
            b.isolate(c_score);
            c_score
        } else {
            b.emit(DevOp::MoeRouterTopk, one.clone(), &[c_score], |d| {
                d.t[0] = n.tab;
                d.t[1] = n.rlogit;
                d.t[3] = w.bias;
                d.i[1] = e;
                d.i[2] = tk;
                d.i[3] = GLM_ROUTER_FLAGS;
                // GROUP-LIMITED top-k (noaux_tc). Inert at n_group<=1, which is every GLM/Qwen/Mixtral
                // packet — so this stays byte-identical there and fixes Kimi/DeepSeek, which group.
                d.i[6] = c.n_group;
                d.i[7] = c.topk_group;
                d.f[0] = c.route_scale;
            })
        }
    };
    // 16 shared expert gate|up (fused GLU) — column-parallel: this rank's imoe_l lanes. Under cores>=2
    //   it runs on its OWN slice (shared_cus), CO-RESIDENT with the routed experts (it is routing-
    //   independent — gated only on c_rn2 — so it overlaps the expert chain instead of preceding it).
    // The shared expert HAS a fused MXFP4 GLU arm at decode (op 92) — unlike prefill, where there is
    // no GemmGluMxfp4 and the pair has to unfuse. Same operand slots, plus the two E8M0 scale rows.
    // GLM_LINEAR_FP8: the shared expert is three whole block-fp8 checkpoint tensors the prep
    // dequantises. On the fp8 arm gate/up go through DENSE_GLU_FP8_BLK (47) and down through
    // GEMV_FP8_BLK (44) — the exact pair `emit_glm_dense_block` already uses for the dense FFN,
    // same operand slots (t2/t5 weights, t3/t4 grids on 47; t5 grid on 44) and same i[] meanings.
    // Op 47 is i0=N i1=K where GemvGlu is i0=M i1=N i2=K, which is why this is a separate emit.
    // PLOW_GLM_SHARED_GLU_DOWN: the up half's counter, when the down GEMV applies the GLU.
    let glu_down = emit_config::active().glm_shared_glu_down && enc != MoeEnc::Mxfp4;
    let mut glu_down_up: Option<u32> = None;
    let c_shglu = if emit_config::active().glm_shared_w8a8 {
        emit_glm_shared_w8a8_glu(b, c, &shared_cus, n, w, 1, h, imoe_l, c_rn2)
    } else if glu_split {
        // GLM_SHARED_GLU_SPLIT (see `glm_shared_glu_split`): op 47 leaves 192 of 256 workgroups
        // empty at N=imoe_l and keeps one load in flight per wave. Run gate and up as two
        // GEMV_FP8_BLK on DISJOINT halves of the shared slice — same weights, same scale grids, no
        // concatenation on disk — so both halves are in flight at once at 4 waves/CU, then a
        // one-workgroup Glu folds them. Operand slots are the shared DOWN's exactly (t2 weight,
        // t5 [128,128] f32 grid; i0=M i1=N i2=K i4=x_row).
        let (sh_g, sh_u) = glm_glu_halves(&shared_cus);
        let gemv_half = |b: &mut Builder, cus: Vec<u32>, out: u32, wt: u32, ws: u32| {
            b.emit(DevOp::GemvFp8Blk, cus, &[c_rn2], |d| {
                d.t[0] = out;
                d.t[1] = n.xn2;
                d.t[2] = wt;
                d.t[5] = ws;
                d.i[0] = 1;
                d.i[1] = imoe_l;
                d.i[2] = h;
                d.i[4] = 0;
            })
        };
        let c_g = gemv_half(b, sh_g, n.shfu, w.shg, w.shg_s);
        let c_u = gemv_half(b, sh_u, n.shfu_up, w.shu, w.shu_s);
        // On the SHARED slice's first CU, not `one` (= CU 0). Under `GLM_MOE_CORESIDENT=2` the
        // shared expert owns the TOP of the machine and CU 0 belongs to a routed expert, so a Glu
        // on CU 0 would put the shared chain behind a routed expert's queue.
        b.emit(DevOp::Glu, shared_cus[..1].to_vec(), &[c_g, c_u], |d| {
            d.t[0] = n.shfu;
            d.t[1] = n.shfu;
            d.t[2] = n.shfu_up;
            d.i[0] = imoe_l;
            let (act, limit) = glm_glu_act(c);
            d.i[1] = act;
            d.f[1] = limit;
        })
    } else if lin_fp8 {
        b.emit(DevOp::DenseGluFp8Blk, shared_cus.clone(), &[c_rn2], |d| {
            d.t[0] = n.shfu;
            d.t[1] = n.xn2;
            d.t[2] = w.shg;
            d.t[5] = w.shu;
            d.t[3] = w.shg_s;
            d.t[4] = w.shu_s;
            d.i[0] = imoe_l;
            d.i[1] = h;
            let (act, limit) = glm_glu_act(c);
            d.i[5] = act;
            d.f[1] = limit;
        })
    } else if c.swiglu_limit.is_some() {
        // A clamped checkpoint: the fused GemvGlu epilogue is gate-only, so gate and up run as two
        // bf16 (or MXFP4) GEMVs on disjoint halves of the shared slice and the pair-form Glu clamps,
        // on the slice's first CU as the fp8 split above.
        let (sh_g, sh_u) = glm_glu_halves(&shared_cus);
        let gemv_half = |b: &mut Builder, cus: Vec<u32>, out: u32, wt: u32, ws: u32| {
            let op = if enc == MoeEnc::Mxfp4 {
                DevOp::GemvMxfp4
            } else {
                DevOp::Gemv
            };
            b.emit(op, cus, &[c_rn2], |d| {
                d.t[0] = out;
                d.t[1] = n.xn2;
                d.t[2] = wt;
                if enc == MoeEnc::Mxfp4 {
                    d.t[3] = ws;
                }
                d.i[0] = 1;
                d.i[1] = imoe_l;
                d.i[2] = h;
            })
        };
        let c_g = gemv_half(b, sh_g, n.shfu, w.shg, w.shg_s);
        let c_u = gemv_half(b, sh_u, n.shfu_up, w.shu, w.shu_s);
        if glu_down {
            glu_down_up = Some(c_u);
            c_g
        } else {
            b.emit(DevOp::Glu, shared_cus[..1].to_vec(), &[c_g, c_u], |d| {
                d.t[0] = n.shfu;
                d.t[1] = n.shfu;
                d.t[2] = n.shfu_up;
                d.i[0] = imoe_l;
                let (act, limit) = glm_glu_act(c);
                d.i[1] = act;
                d.f[1] = limit;
            })
        }
    } else {
        let shglu_op = if enc == MoeEnc::Mxfp4 {
            DevOp::GemvGluMxfp4
        } else {
            DevOp::GemvGlu
        };
        b.emit(shglu_op, shared_cus.clone(), &[c_rn2], |d| {
            d.t[0] = n.shfu;
            d.t[1] = n.xn2;
            d.t[2] = w.shg;
            d.t[5] = w.shu;
            if enc == MoeEnc::Mxfp4 {
                d.t[3] = w.shg_s;
                d.t[4] = w.shu_s;
            }
            d.i[0] = 1;
            d.i[1] = imoe_l;
            d.i[2] = h;
            glm_require_gate_only_act(c, DevOp::GemvGlu);
            d.i[5] = GLM_ACT_SILU;
        })
    };
    // 17 shared expert down — row-parallel (imoe_l input): writes a PARTIAL H-vector under TP
    let c_shd = if emit_config::active().glm_shared_w8a8 {
        emit_glm_shared_w8a8_down(
            b,
            &shared_cus,
            n,
            w,
            1,
            h,
            imoe_l,
            if raw_output { n.attn } else { n.shared },
            c_shglu,
        )
    } else if lin_fp8 {
        b.emit(DevOp::GemvFp8Blk, shared_cus.clone(), &[c_shglu], |d| {
            d.t[0] = if raw_output { n.attn } else { n.shared };
            d.t[1] = n.shfu;
            d.t[2] = w.shd;
            d.t[5] = w.shd_s;
            d.i[0] = 1;
            d.i[1] = h;
            d.i[2] = imoe_l;
            d.i[4] = 0;
        })
    } else {
        let shd_op = if enc == MoeEnc::Mxfp4 {
            DevOp::GemvMxfp4
        } else {
            DevOp::Gemv
        };
        let deps: Vec<u32> = std::iter::once(c_shglu).chain(glu_down_up).collect();
        b.emit(shd_op, shared_cus.clone(), &deps, |d| {
            // Same destination rule as the fp8/W8A8 arms above: the combine below reads the
            // shared partial from `n.attn` under `raw_output`. A bf16 shared expert
            // (GLM-5.3-Flash) wrote `n.shared` here and the combine summed the attention
            // output instead — plausible first token, garbage from the second.
            d.t[0] = if raw_output { n.attn } else { n.shared };
            d.t[1] = n.shfu;
            d.t[2] = w.shd;
            if enc == MoeEnc::Mxfp4 {
                d.t[3] = w.shd_s;
            }
            d.i[0] = 1;
            d.i[1] = h;
            d.i[2] = imoe_l;
            d.f[0] = 1.0;
            if glu_down_up.is_some() {
                let (act, limit) = glm_glu_act(c);
                d.t[4] = n.shfu_up;
                d.i[3] = 3 + act;
                d.f[1] = limit;
            }
        })
    };
    // 18..33 the top-8 routed experts (gate/up GLU then down). imoe_e = full moe_inter under EP (whole
    //   experts, host binds the LOCAL 256/tp experts + NULL for remote; the kernel skips a null base),
    //   else the imoe_l TP shard. Each expert's part[slot] is an H-vector partial the combine XReduce
    //   folds. c.group collapses the 2*tk per-slot packets into 2 grouped packets (ops 48/49, fp8 only).
    let downs: Vec<u32> = if c.group && use_fp8 {
        // ONE grouped gate/up packet + ONE grouped down packet (op-count collapse for M=1 decode).
        let c_g = b.emit(DevOp::MoeGroupGluFp8Blk, all.clone(), &[c_router], |d| {
            d.t[0] = n.fu;
            d.t[1] = n.xn2;
            d.t[2] = n.tab;
            d.t[3] = w.ewt;
            d.t[4] = w.est;
            d.i[0] = tk;
            d.i[1] = imoe_e;
            d.i[2] = h;
            d.i[3] = e;
            let (act, limit) = glm_glu_act(c);
            d.i[5] = act;
            d.f[1] = limit;
            d.i[MoeEnc::DECODE_SLOT] = enc.code(); // NOT the prefill slot — see MoeEnc::DECODE_SLOT
        });
        let c_d = b.emit(DevOp::MoeGroupDownFp8Blk, all.clone(), &[c_g], |d| {
            d.t[0] = n.part;
            d.t[1] = n.fu;
            d.t[2] = n.tab;
            d.t[3] = w.ewt;
            d.t[4] = w.est;
            d.i[0] = tk;
            d.i[1] = h;
            d.i[2] = imoe_e;
            d.i[3] = e;
            d.i[MoeEnc::DECODE_SLOT] = enc.code();
        });
        vec![c_d]
    } else {
        // Int4G32 is DETECTED (mla_ckpt_enc) and has decode primitives (amd_common.h
        // [INT4-G32-DECODE]), but no emit site routes to them yet, and the `else` below is bf16.
        // Falling through would emit bf16 expert ops against 4-bit weights — the substitution
        // `mla_ckpt_enc` exists to refuse, arrived at from the other side. Refuse here instead.
        assert!(
            enc != MoeEnc::Int4G32,
            "MoeEnc::Int4G32 has no decode emit site yet: the kernel primitives exist              (plow_int4x8_to_f16x4 / int4_dot32 / wave_dot_int4_g32) but no DevOp selects them,              so this would emit bf16 expert ops against 4-bit weights. Missing capability:              `moe_decode_int4_g32`. Convert the experts to block-fp8 for a single-block bringup              (scripts/kimi_k27_prep.py), or wire the arm."
        );
        let (glu_op, down_op) = if use_fp8 {
            (DevOp::MoeExpertGluFp8Blk, DevOp::MoeExpertDownFp8Blk)
        } else {
            (DevOp::MoeExpertGlu, DevOp::MoeExpertDown)
        };
        let mut downs = Vec::with_capacity(tk as usize);
        for sl in 0..tk {
            // cores 0: all-256 (serial). cores 1: 256/tk each. cores 2: `routed_w` each, with the
            //   shared expert co-resident on the remainder. All gated on c_router, so they run
            //   concurrently on disjoint CU sets.
            let ecus = expert_cus(b, sl);
            let c_g = b.emit(glu_op, ecus.clone(), &[c_router], |d| {
                d.t[0] = n.fu;
                d.t[1] = n.xn2;
                d.t[2] = n.tab;
                d.t[3] = w.ewt;
                if use_fp8 {
                    d.t[4] = w.est;
                }
                d.i[0] = sl;
                d.i[1] = imoe_e;
                d.i[2] = h;
                d.i[3] = e;
                let (act, limit) = glm_glu_act(c);
                d.i[5] = act;
                d.f[1] = limit;
                d.i[MoeEnc::DECODE_SLOT] = enc.code();
            });
            let c_d = b.emit(down_op, ecus, &[c_g], |d| {
                d.t[0] = n.part;
                d.t[1] = n.fu;
                d.t[2] = n.tab;
                d.t[3] = w.ewt;
                if use_fp8 {
                    d.t[4] = w.est;
                }
                d.i[0] = sl;
                d.i[1] = h;
                d.i[2] = imoe_e;
                d.i[3] = e;
                d.i[MoeEnc::DECODE_SLOT] = enc.code();
            });
            downs.push(c_d);
        }
        downs
    };
    // 34 combine: sum shared + Σ gate·expert (f32 acc, fixed slot order). Under TP shared/part are
    //   PARTIALS, so the combine residual must NOT be xmid (it would be summed N times by XReduce);
    //   it writes the partial (null residual) into dg_tp, XReduce all-reduces into n.attn, and a
    //   Residual then adds the real xmid -> x_out. tp==1 keeps the fused xmid combine (byte-identical).
    let mut deps = Vec::with_capacity(1 + downs.len());
    deps.push(c_shd);
    deps.extend_from_slice(&downs);
    if tp > 1 {
        let shared_src = if raw_output { n.attn } else { n.shared };
        // PLOW_GLM_XR_COMBINE: the tagged publish sums shared + slots itself (no dg_tp write).
        let c_xr = if emit_config::active().glm_xr_combine && tk <= 16 {
            crate::emit_xreduce_combine_fold(
                b, xgate, xr_cus, &deps, n.attn, h, tp, n.slot_b, n.part, tk, shared_src,
            )
        } else {
            let c_cmb = b.emit(DevOp::MoeCombine, elem_cus(&all, h), &deps, |d| {
                d.t[0] = n.dg_tp;
                d.t[1] = TENSOR_NONE;
                d.t[2] = shared_src;
                d.t[3] = n.part;
                d.i[0] = h;
                d.i[1] = tk;
            });
            // partial_A = og_tp @ 0, partial_B = dg_tp @ n.slot_b. Blob-wide, so a decode program
            // sharing a tensor table with prefill buckets names the SAME offset they do.
            emit_xreduce(b, xgate, true, xr_cus, c_cmb, n.attn, h, tp, n.slot_b)
        };
        // LAYER-SEAM FOLD: one AddNorm writes the residual stream AND the next layer's normed
        // input, deleting the next block's `RmsNorm` packet. See `glm_fuse_seam`.
        if raw_output {
            c_xr
        } else if let Some(gin_next) = seam_next_gin(b, n, slot, tp) {
            b.emit(DevOp::AddNorm, one.clone(), &[c_xr], |d| {
                d.t[0] = n.xn; // the NEXT layer's input_layernorm output
                d.t[1] = x_out; // the residual stream, unchanged (still bf16)
                d.t[2] = n.xmid;
                d.t[3] = n.attn;
                d.t[4] = gin_next;
                d.i[0] = 1;
                d.i[1] = h;
                d.f[0] = c.eps;
            })
        } else {
            b.emit(DevOp::Residual, spine_cus(b.n_cu()), &[c_xr], |d| {
                d.t[0] = x_out;
                d.t[1] = n.xmid;
                d.t[2] = n.attn;
                d.i[0] = h;
                d.f[0] = 1.0;
            })
        }
    } else {
        b.emit(DevOp::MoeCombine, elem_cus(&all, h), &deps, |d| {
            d.t[0] = if raw_output { n.attn } else { x_out };
            d.t[1] = if raw_output { TENSOR_NONE } else { n.xmid };
            d.t[2] = n.shared;
            d.t[3] = n.part;
            d.i[0] = h;
            d.i[1] = tk;
        })
    }
}

/// The dense-FFN down projection's opcode for an encoding. Block-fp8 and bf16 both go through
/// `GEMV_FP8_BLK` (the dense down has no bf16-specific op); MXFP4 has its own.
pub(super) fn dense_down_op(enc: MoeEnc) -> DevOp {
    match enc {
        MoeEnc::Mxfp4 => DevOp::GemvMxfp4,
        // A BF16 dense layer is not block-fp8 with the scales left off: `GemvFp8Blk` casts its
        // weight to `const unsigned char*` and its scale to `const float*`, so pointing it at a
        // bf16 weight reads half the bytes and dereferences a null grid. Kimi-K2.7-Code's
        // `ignore` list excludes `mlp.(gate|up|gate_up|down)_proj`, so its dense FFN really is
        // bf16 and needs the plain arm. The operand slots already line up -- `Gemv` is
        // [C, x, W] with i = [M, N, K], which is what this call site binds -- so only the opcode
        // changes; `ddown_s` is TENSOR_NONE on this arm and the t5 bind below is inert.
        MoeEnc::Bf16 => DevOp::Gemv,
        _ => DevOp::GemvFp8Blk,
    }
}

/// Emit ONE DENSE (first_k_dense_replace) GLM decoder block — layers 0-2. The MLA attention is
/// identical to the MoE block; the FFN is a straight block-fp8 SwiGLU (no router/experts/shared):
/// DENSE_GLU_FP8_BLK (gate/up, H->dense_inter) -> GEMV_FP8_BLK (down, dense_inter->H) -> residual.
/// Returns the final residual completion dep (writes `n.xnext`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_glm_dense_block(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    slot: usize,
    ctx: u32,
    rows: u32,
    dbatch: u32,
    enc: MoeEnc,
    x_in: u32,
    x_out: u32,
    pre: &[u32],
    xgate: &mut u32,
    xr_cus: &[u32],
) -> u32 {
    assert!(slot < n.lw.len(), "slot out of range");
    let c_rn2 = emit_glm_mla(
        b, c, n, slot, ctx, rows, dbatch, enc, x_in, pre, false, xgate, xr_cus,
    );
    emit_glm_dense_ffn(b, c, n, slot, rows, enc, x_out, c_rn2, xgate, xr_cus, false)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_glm_dense_ffn(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    slot: usize,
    rows: u32,
    enc: MoeEnc,
    x_out: u32,
    c_rn2: u32,
    xgate: &mut u32,
    xr_cus: &[u32],
    raw_output: bool,
) -> u32 {
    if rows > 1 {
        // BATCHED DECODE dense FFN. `DenseGluFp8Blk` (op 47) is i0=N — it has no M axis at all —
        // so at rows > 1 the FFN takes the same degenerate grouped-`*Pf` route the dense PREFILL
        // does (`emit_glm_dense_block_prefill`: n_exp = 1, top_k = 1, align synthesises the
        // routing), with the decode-shaped one-shot TP seam.
        return emit_glm_dense_ffn_rows(
            b, c, n, slot, rows, enc, x_out, c_rn2, xgate, xr_cus, raw_output, false,
        );
    }
    let all = b.all();
    let (h, di) = (c.hidden, c.dense_inter);
    let tp = c.tp;
    let di_l = di / tp; // this rank's dense-FFN intermediate lanes; tp==1 => di
    let w = &n.lw[slot];
    // dense SwiGLU gate|up (block-fp8, op 47) — column-parallel: this rank's di_l lanes
    // Under MXFP4 the dense SwiGLU becomes the w4a16 fused GLU (op 92) — same operand slots, and
    // the E8M0 rows land in t3/t4 exactly where the block-fp8 grids did. i[0]/i[1] swap meaning
    // between the two ops (op 47 is i0=N i1=K; op 92 is i0=M i1=N i2=K), which is why this is a
    // separate emit rather than an opcode substitution.
    let c_glu = if enc == MoeEnc::Bf16 {
        // BF16 dense SwiGLU: the plain fused GLU (`GemvGlu`), same operands minus the scale
        // grids. The index meanings DIFFER from op 47 -- `GemvGlu` is i0=M i1=N i2=K where
        // block-fp8 is i0=N i1=K -- which is why this is its own emit and not an opcode swap,
        // exactly as the MXFP4 arm below is.
        b.emit(DevOp::GemvGlu, all.clone(), &[c_rn2], |d| {
            d.t[0] = n.dfu;
            d.t[1] = n.xn2;
            d.t[2] = w.dgate;
            d.t[5] = w.dup;
            d.i[0] = 1;
            d.i[1] = di_l;
            d.i[2] = h;
            glm_require_gate_only_act(c, DevOp::GemvGlu);
            d.i[5] = GLM_ACT_SILU;
        })
    } else if enc == MoeEnc::Mxfp4 {
        b.emit(DevOp::GemvGluMxfp4, all.clone(), &[c_rn2], |d| {
            d.t[0] = n.dfu;
            d.t[1] = n.xn2;
            d.t[2] = w.dgate;
            d.t[5] = w.dup;
            d.t[3] = w.dgate_s;
            d.t[4] = w.dup_s;
            d.i[0] = 1;
            d.i[1] = di_l;
            d.i[2] = h;
            glm_require_gate_only_act(c, DevOp::GemvGluMxfp4);
            d.i[5] = GLM_ACT_SILU;
        })
    } else {
        b.emit(DevOp::DenseGluFp8Blk, all.clone(), &[c_rn2], |d| {
            d.t[0] = n.dfu;
            d.t[1] = n.xn2;
            d.t[2] = w.dgate;
            d.t[5] = w.dup;
            d.t[3] = w.dgate_s;
            d.t[4] = w.dup_s;
            d.i[0] = di_l;
            d.i[1] = h;
            let (act, limit) = glm_glu_act(c);
            d.i[5] = act;
            d.f[1] = limit;
        })
    };
    // dense down (block-fp8 GEMV, op 44) — row-parallel (di_l input). Under TP writes a PARTIAL into
    //   the dg_tp peer slot, XReduce all-reduces into n.attn, then residual; at tp==1 writes n.shared
    //   and the residual reads it directly (byte-identical).
    if tp > 1 {
        let c_down = b.emit(dense_down_op(enc), all.clone(), &[c_glu], |d| {
            d.t[0] = n.dg_tp;
            d.t[1] = n.dfu;
            d.t[2] = w.ddown;
            // GEMV_FP8_BLK reads its scale from t5; GEMV_MXFP4 reads E8M0 from t3. Different slot,
            // so bind by encoding rather than assuming the quantized arms agree.
            if enc == MoeEnc::Mxfp4 {
                d.t[3] = w.ddown_s;
            } else {
                d.t[5] = w.ddown_s;
            }
            d.i[0] = 1;
            d.i[1] = h;
            d.i[2] = di_l;
            d.i[4] = 0;
        });
        let c_xr = emit_xreduce(b, xgate, true, xr_cus, c_down, n.attn, h, tp, n.slot_b);
        // LAYER-SEAM FOLD, dense-FFN twin of the MoE tail's. Same packet, same argument.
        if raw_output {
            c_xr
        } else if let Some(gin_next) = seam_next_gin(b, n, slot, tp) {
            b.emit(DevOp::AddNorm, vec![0u32], &[c_xr], |d| {
                d.t[0] = n.xn;
                d.t[1] = x_out;
                d.t[2] = n.xmid;
                d.t[3] = n.attn;
                d.t[4] = gin_next;
                d.i[0] = 1;
                d.i[1] = h;
                d.f[0] = c.eps;
            })
        } else {
            b.emit(DevOp::Residual, spine_cus(b.n_cu()), &[c_xr], |d| {
                d.t[0] = x_out;
                d.t[1] = n.xmid;
                d.t[2] = n.attn;
                d.i[0] = h;
                d.f[0] = 1.0;
            })
        }
    } else {
        let c_down = b.emit(dense_down_op(enc), all.clone(), &[c_glu], |d| {
            d.t[0] = n.shared;
            d.t[1] = n.dfu;
            d.t[2] = w.ddown;
            // GEMV_FP8_BLK reads its scale from t5; GEMV_MXFP4 reads E8M0 from t3. Different slot,
            // so bind by encoding rather than assuming the quantized arms agree.
            if enc == MoeEnc::Mxfp4 {
                d.t[3] = w.ddown_s;
            } else {
                d.t[5] = w.ddown_s;
            }
            d.i[0] = 1;
            d.i[1] = h;
            d.i[2] = di_l;
            d.i[4] = 0;
        });
        if raw_output {
            c_down
        } else {
            b.emit(DevOp::Residual, spine_cus(b.n_cu()), &[c_down], |d| {
                d.t[0] = x_out;
                d.t[1] = n.xmid;
                d.t[2] = n.shared;
                d.i[0] = h;
                d.f[0] = 1.0;
            })
        }
    }
}

/// The BATCHED-DECODE dense FFN: `rows` sequences through the degenerate grouped-`*Pf` route
/// (n_exp = 1, top_k = 1) — see [`emit_glm_dense_block_prefill`] for why that route exists and
/// [`emit_glm_moe_ffn_rows`] for the decode-shaped seam conventions this follows.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm_dense_ffn_rows(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    slot: usize,
    rows: u32,
    enc: MoeEnc,
    x_out: u32,
    c_rn2: u32,
    xgate: &mut u32,
    xr_cus: &[u32],
    raw_output: bool,
    prefill: bool,
) -> u32 {
    if enc == MoeEnc::Mxfp4 && !c.quark_mixed {
        return emit_glm_dense_mxfp4_rows(
            b, c, n, slot, rows, x_out, c_rn2, xgate, xr_cus, false, raw_output,
        );
    }
    let all = b.all();
    let one = vec![0u32];
    let (h, di) = (c.hidden, c.dense_inter);
    let tp = c.tp;
    let di_l = di / tp;
    let w = &n.lw[slot];
    assert!(
        w.dwt != TENSOR_NONE,
        "batched dense decode needs the dense weight-pointer table; declare_glm_rows_batched \
         emits it for max(rows, dbatch) > 1"
    );
    const DENSE_N_EXP: u32 = 1;
    const DENSE_TOP_K: u32 = 1;
    let c_align = b.emit(DevOp::MoeAlignPf, one.clone(), &[c_rn2], |d| {
        d.t[0] = n.meta;
        d.t[1] = TENSOR_NONE;
        d.t[2] = n.row_token;
        d.t[3] = n.row_partidx;
        d.t[4] = n.row_gate;
        d.i[0] = rows;
        d.i[1] = DENSE_N_EXP;
        d.i[2] = DENSE_TOP_K;
    });
    // PLOW_MOE_PF_W8A8 covers the dense FFN of a PREFILL program too (vLLM runs layers 0-2 W8A8
    // like the experts): the same op pair over one expert on the routed scratch. Never decode:
    // decode objects carry no W8A8 arm.
    let pf_w8a8 = (prefill || glm_moe_dec_w8a8())
        && rows > 1
        && glm_moe_pf_w8a8(c, enc, false, DENSE_TOP_K, di_l, h);
    let pf_split = pf_w8a8 && glm_moe_pf_w8a8_split();
    let pf_fq = pf_w8a8 && !pf_split && emit_config::active().moe_pf_w8a8_fq;
    let c_x = if pf_w8a8 && !pf_split && !pf_fq {
        b.emit(
            DevOp::QuantFp8Block128,
            glm_quant128_cus(&all, rows, h),
            &[c_rn2],
            |d| {
                d.t[..3].copy_from_slice(&[n.routed_xq, n.xn2, n.routed_xs]);
                d.i[..3].copy_from_slice(&[rows, h, rows]);
            },
        )
    } else {
        c_rn2
    };
    let c_g = b.emit(DevOp::MoeGroupGluPf, all.clone(), &[c_align, c_x], |d| {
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
        if pf_split || pf_fq {
            d.t[7] = n.fu_scale;
            d.i[4] = rows;
            d.i[7] = if pf_split { 4 } else { 6 };
        } else if pf_w8a8 {
            d.t[1] = n.routed_xq;
            d.t[6] = n.routed_xs;
            d.t[7] = n.fu_scale;
            d.i[4] = rows;
            d.i[7] = 2;
        }
    });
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
        if pf_w8a8 {
            d.t[5] = n.fu_scale;
            d.i[7] = if pf_split { 4 } else { 2 };
        }
    });
    if tp > 1 {
        let c_cmb = b.emit(DevOp::MoeCombinePf, all.clone(), &[c_d], |d| {
            d.t[0] = n.dg_tp;
            d.t[1] = TENSOR_NONE;
            d.t[2] = TENSOR_NONE; // no shared expert on a dense layer
            d.t[3] = n.part;
            d.i[0] = h;
            d.i[1] = DENSE_TOP_K;
            d.i[2] = rows;
        });
        if raw_output && glm_sp(c, n, b, rows) {
            // mHC band seam (prefill buckets only): the caller reads its band of `dg_tp`.
            return crate::emit_xreduce_scatter(
                b,
                xgate,
                xr_cus,
                &[c_cmb],
                n.dg_tp,
                rows * h,
                tp,
                n.slot_b,
                None,
                None,
            );
        }
        let c_xr = emit_xreduce(
            b,
            xgate,
            true,
            xr_cus,
            c_cmb,
            n.attn,
            rows * h,
            tp,
            n.slot_b,
        );
        if raw_output {
            c_xr
        } else if let Some(gin_next) = seam_next_gin(b, n, slot, tp) {
            b.emit(
                DevOp::AddNorm,
                decode_norm_cus(b.n_cu(), rows),
                &[c_xr],
                |d| {
                    d.t[0] = n.xn;
                    d.t[1] = x_out;
                    d.t[2] = n.xmid;
                    d.t[3] = n.attn;
                    d.t[4] = gin_next;
                    d.i[0] = rows;
                    d.i[1] = h;
                    d.f[0] = c.eps;
                },
            )
        } else {
            b.emit(DevOp::Residual, spine_cus(b.n_cu()), &[c_xr], |d| {
                d.t[0] = x_out;
                d.t[1] = n.xmid;
                d.t[2] = n.attn;
                d.i[0] = rows * h;
                d.f[0] = 1.0;
            })
        }
    } else {
        b.emit(DevOp::MoeCombinePf, all.clone(), &[c_d], |d| {
            d.t[0] = if raw_output { n.attn } else { x_out };
            d.t[1] = if raw_output { TENSOR_NONE } else { n.xmid };
            d.t[2] = TENSOR_NONE;
            d.t[3] = n.part;
            d.i[0] = h;
            d.i[1] = DENSE_TOP_K;
            d.i[2] = rows;
        })
    }
}

/// GLM-5.2 emit entry (Stack B: .pkt bound by name from the host-prepped weight dir). Milestone-1
/// emits the SINGLE-layer MoE block program the validation harness runs against the HF oracle; the
/// full 78-layer decode + dense layers + TP sharding are the next milestones.
/// Full 78-layer GLM-5.2 DECODE program (M=1): embed -> [dense 0-2 | MoE 3-77] ping-ponged -> final
/// norm -> lm_head -> argmax (writes the sampled id back into in.ids). Layers 0-77 (78 = MTP head,
/// skipped). Per-layer ckv/krot caches; the decode loop patches the current-token cache row per step
/// (k_rope HeadNormRope out_row0 via kv_row_insts; ckv RMSNORM output via a per-step pointer rebind).
/// `use_fp8` selects the block-fp8 expert kernels (45/46) for the MoE layers.
#[allow(clippy::too_many_arguments)]
pub(super) fn glm_emit_full(
    dir: &Path,
    ctx: u32,
    out: &str,
    n_cu: u32,
    tp: u32,
    use_fp8: bool,
    rope_gen: bool,
    target: &str,
    l2_layout: Option<packet::devbuild::L2Layout>,
    verify: Option<&crate::VerifyHook>,
) {
    // The decode-batch ladder: one decode program per rung, ascending, after the prefill
    // buckets (a non-increasing boundary separates the two ascending ladders). Unset, this is
    // `[1]` and the emit is byte-identical to the pre-ladder one; that anchor is the gate the
    // batched path is validated against.
    let rungs: Vec<u32> = emit_config::active().decode_rungs();
    let dbatch: u32 = *rungs.last().expect("decode_rungs is non-empty");
    let mut c = cfg_glm(dir);
    c.tp = tp;
    let enc = if c.quark_mixed {
        MoeEnc::Mxfp4
    } else {
        MoeEnc::from_flags(use_fp8, false)
    };
    let _expert_shard = c.expert_shard_layout();
    // --layers cap truncates the model to the first N layers — a single-GPU smoke test of the
    // decode LOOP mechanics (embed/chain/KV-row patch/argmax/multi-step) that fits without TP or
    // all 78 layers' weights. Default = full 0..77 (layer 78 = MTP, skipped).
    let (_full, cap, _single) = emit_config::active().layer_cfg();
    let nl = cap.unwrap_or(c.layers).min(c.layers);
    let layers: Vec<u32> = (0..nl).collect();
    assert!(
        !emit_config::active().glm_seq_par()
            || (!emit_config::active().glm_xr_res
                && emit_config::active().glm_xr_band.unwrap_or(1) <= 1),
        "PLOW_GLM_SEQ_PAR replaces the two-shot seams; it cannot combine with PLOW_GLM_XR_RES \
         or PLOW_GLM_XR_BAND"
    );
    assert!(
        !emit_config::active().glm_seq_par_proj() || emit_config::active().glm_seq_par(),
        "PLOW_GLM_SEQ_PAR_PROJ extends PLOW_GLM_SEQ_PAR; set both"
    );
    if emit_config::active().glm_moe_resident() {
        assert!(
            crate::emit_is_amd()
                && matches!(target, "gfx942" | "gfx950")
                && tp == 8
                && enc == MoeEnc::Fp8Blk
                && !c.ep
                && !emit_config::active().moe_prefill_ep,
            "resident GLM MoE requires gfx942/gfx950 TP8 block-FP8 without EP"
        );
    }

    // PREFILL BUCKETS. `PLOW_MLA_PREFILL=full` turns the serving blob from decode-only (n_prog = 1)
    // into a bucket ladder + decode. Decode-only is what made GLM's TTFT 20x vLLM's: with no
    // prefill program the runtime walks the prompt through the DECODE program one token at a time
    // (`AmdServe::prefill`'s `decode_only` arm), i.e. one dispatch per prompt token.
    //
    // A MODEL emit only accepts the whole-layer scope. `Attn` stops at the post-attention norm and
    // never writes `act.logits`, so it would produce a blob whose prefill programs cannot sample —
    // and `Engine::has_prefill()` would still be true, so the runtime would USE them. Refuse.
    let (pf, scope) = glm_prefill_buckets_env(ctx);
    assert!(
        pf.is_empty() || scope == PrefillScope::Full,
        "GLM_FULL emits a whole MODEL: its prefill buckets must cover the whole layer \
         (PLOW_MLA_PREFILL=full). PLOW_MLA_PREFILL=1 is the attention-only scope, which ends at \
         post_attention_layernorm and never writes act.logits — the runtime would select those \
         programs and sample from a buffer nothing wrote."
    );
    let max_rows = pf
        .iter()
        .copied()
        .max()
        .map(|rows| rows.max(2))
        .unwrap_or(1);

    let mut tb = Builder::new(n_cu);
    // Row-parameterised declare: activations are sized for the WIDEST bucket, so one tensor table
    // serves every program. max_rows == 1 reproduces `declare_glm` exactly, which is what keeps a
    // decode-only emit byte-identical to one from before this path existed. `dbatch` widens only
    // the KV rings, `in.kvlen`, the lm_head tail and the flash partials — see the declare's doc.
    let tn =
        declare_glm_rows_batched_for_prefill(&mut tb, &c, ctx, &layers, max_rows, dbatch, enc, &pf);
    let mut tensors = tb.tensors();
    let gen = tb.gen_tensors();

    // One program per prefill bucket, ahead of decode. Same layer chain, same dense/MoE split, the
    // T-row emitters throughout; the lm_head tail samples the LAST row (see `emit_glm_tail`).
    let mut progs = Vec::new();
    let mut prog_t = Vec::new();
    // THE PACKED-PREFILL SIBLING TOPOLOGY, and why it is a second pass rather than a flag on the
    // first. `PLOW_PACKED_PREFILL_ROUTE=1` can only route a segment whose operator family is PURE
    // (exec/amd.rs `packed_family_segments_cover`), and GLM's ordinary prefill program is not:
    // its RmsNorm/HeadNormRope sit in the same segment as the Gemms and the MoE chain. Splitting
    // them THERE would change the shipped packet for every serve. So under
    // `PLOW_EMIT_PACKED_PREFILL=1` the same buckets are emitted a SECOND time with the family
    // split on, tagged `packed_prefill_program_t`, and the runtime resolves an ordinary rung to
    // its packed sibling only while a packed binding is being staged. Flag unset ⇒ the blob is
    // byte-identical to one from before this existed, which is the property that bounds the risk.
    //
    // This mirrors what `mla/kimi_k3.rs` already does for K3; GLM simply never had it, which is
    // why `PLOW_PACKED_PREFILL_ROUTE=1` on a GLM blob loaded three family objects and then
    // refused every rung with "MLA consumer is in a mixed segment".
    // TOKEN-BATCH BODIES (`PLOW_TOKEN_BATCH_TP=1`, third pass): the packed sibling of each
    // bucket wider than the decode band, plus the batched decode attention chain and a
    // band-sampling tail over rows `[0, dbatch)` — `plans/unified-token-batch.md`, "AMD TP8
    // lowering decision". Flag unset ⇒ byte-identical blob.
    // The body sets the packed-segment topology on ITS OWN builder; it does not need the global
    // `PLOW_EMIT_PACKED_PREFILL` siblings. Both passes carry the native AITER MoE and hipBLASLt
    // segments unchanged — they are row-agnostic over the dense live rows (class A).
    // SPARSE (DSA) BUCKETS join both passes only under `glm_sparse_spans`: the TP indexer takes
    // a per-span table and the AITER flash runs per span at the runtime; the interpreter
    // selectors derive every row's position from one scalar (class C) and keep those buckets
    // out of the packed passes.
    let token_batch_tp = emit_config::active().token_batch_tp;
    let sparse_spans = glm_sparse_spans(&c);
    if token_batch_tp {
        assert!(
            crate::emit_is_amd() && dbatch > 1,
            "PLOW_TOKEN_BATCH_TP=1 needs an AMD emit with a decode ladder wider than one row"
        );
    }
    #[derive(Clone, Copy, PartialEq)]
    enum PfKind {
        Plain,
        Packed,
        TokenBatch,
        RowSplit,
    }
    let pf_plan: Vec<(u32, PfKind)> = pf
        .iter()
        .map(|&t| (t, PfKind::Plain))
        .chain(
            (crate::emit_is_amd() && emit_config::active().packed_prefill_on())
                .then_some(&pf)
                .into_iter()
                .flatten()
                .filter(|&&t| sparse_spans || !glm_dsa_pf_bucket(&c, t))
                .map(|&t| (t, PfKind::Packed)),
        )
        .chain(
            token_batch_tp
                .then_some(&pf)
                .into_iter()
                .flatten()
                .filter(|&&t| t > dbatch && (sparse_spans || !glm_dsa_pf_bucket(&c, t)))
                .map(|&t| (t, PfKind::TokenBatch)),
        )
        // PLOW_GLM_ROWSPLIT_ATTN: the 8192 bucket stays the ordinary program; its row-split
        // attention is a sibling the runtime selects per chunk (`ROWSPLIT_PREFILL_PROG`).
        .chain(
            (crate::emit_is_amd() && emit_config::active().glm_rowsplit_arm().is_some())
                .then_some(8192)
                .filter(|&t| pf.contains(&t) && glm_dsa_pf_bucket(&c, t))
                .map(|t| (t, PfKind::RowSplit)),
        )
        .collect();
    if emit_config::active().packed_prefill_on() && token_batch_tp && sparse_spans {
        for &t in &pf {
            assert!(
                pf_plan.contains(&(t, PfKind::Packed))
                    && pf_plan.contains(&(t, PfKind::TokenBatch)),
                "GLM prefill rung {t} must carry both a packed-prefill sibling and packed-decode body"
            );
        }
    }
    for &(t, kind) in &pf_plan {
        let packed_segments = matches!(kind, PfKind::Packed | PfKind::TokenBatch);
        let band = (kind == PfKind::TokenBatch).then_some(dbatch);
        let mut pb = Builder::new(n_cu);
        if let (PfKind::Plain | PfKind::RowSplit, Some(k)) = (kind, glm_pf_small_cus(t)) {
            pb.set_cu_cap(k);
        }
        pb.set_packed_prefill_segments(packed_segments);
        pb.set_rowsplit_arm(if kind == PfKind::RowSplit {
            emit_config::active().glm_rowsplit_arm()
        } else {
            None
        });
        if let Some(bw) = band {
            pb.set_token_batch_band(bw);
        }
        pb.set_lean_moe_stage2_segments(
            crate::emit_is_amd() && emit_config::active().moe_stage2_lean,
        );
        let native_moe_stage1 = crate::emit_is_amd()
            && emit_config::active().glm_moe_stage1_native
            && emit_config::active().moe_stage1_lean;
        pb.set_lean_moe_stage1_segments(native_moe_stage1);
        if native_moe_stage1 {
            pb.deny_uniseg();
        }
        pb.set_lean_moe_combine_segments(
            crate::emit_is_amd() && emit_config::active().moe_combine_lean,
        );
        pb.set_moe_prefill_ep_degree(
            (crate::emit_is_amd() && emit_config::active().moe_prefill_ep).then_some(c.tp),
        );
        // Placed AMD prefill must retain the native-kernel segment boundaries and
        // pair with objects built under PLOW_L2HIER_PF=1.
        if emit_config::active().glm_place_pf {
            if crate::emit_is_amd() {
                pb.deny_uniseg();
            }
            pb.set_l2_placement(l2_layout);
        }
        if (emit_config::active().glm_fold_lt() && t >= 2048)
            || emit_config::active().glm_moe_resident()
        {
            assert!(
                crate::emit_is_amd()
                    && (target == "gfx942"
                        || (target == "gfx950" && emit_config::active().glm_moe_resident())),
                "native GLM prefill requires gfx942 (or the gfx950 resident AITER MoE)"
            );
            pb.deny_uniseg();
        }
        pb.adopt_tensors(tensors.clone());
        let pall = pb.all();
        // PLOW_XR_CUS caps the PREFILL two-shots too — see `xr_cus_capped`. This used to be
        // `pall.clone()` unconditionally, which pinned every prefill collective to 304
        // workgroups on the wrong side of the fabric's concurrency peak.
        let pxr: Vec<u32> = xr_cus_capped(n_cu, &pall);
        let mut pxgate = 0u32;
        let c_emb = pb.emit(DevOp::Embed, pall.clone(), &[], |d| {
            d.t[0] = tn.x;
            d.t[1] = tn.emb;
            d.t[2] = tn.ids;
            d.i[0] = t;
            d.i[1] = c.hidden;
            d.f[0] = 1.0;
        });
        let mut cur = tn.x;
        let mut dep = vec![c_emb];
        for (slot, &l) in layers.iter().enumerate() {
            let nxt = if cur == tn.x { tn.xnext } else { tn.x };
            let d = if c.is_dense(l) {
                emit_glm_dense_block_prefill(
                    &mut pb,
                    &c,
                    &tn,
                    slot,
                    ctx,
                    t,
                    enc,
                    cur,
                    nxt,
                    &dep,
                    &mut pxgate,
                    &pxr,
                    band,
                )
            } else {
                emit_glm_block_prefill(
                    &mut pb,
                    &c,
                    &tn,
                    slot,
                    ctx,
                    t,
                    enc,
                    cur,
                    nxt,
                    &dep,
                    &mut pxgate,
                    &pxr,
                    band,
                )
            };
            dep = vec![d];
            cur = nxt;
        }
        emit_glm_tail(&mut pb, &c, &tn, cur, &dep, t, false, &mut pxgate, band);
        let prog = pb.finish();
        // The sequence-parallel seams declare their band views inside the program.
        if tn.h2_tp != TENSOR_NONE {
            tensors = prog.tensors.clone();
        }
        progs.push(prog);
        prog_t.push(match kind {
            PfKind::Plain => t,
            PfKind::Packed => packet::devbuild::packed_prefill_program_t(t),
            PfKind::TokenBatch => packet::devbuild::token_batch_program_t(t),
            PfKind::RowSplit => packet::devbuild::rowsplit_prefill_program_t(t),
        });
    }

    let widths: Vec<_> = prog_t.iter().chain(&rungs).copied().collect();
    assert_eq!(
        packet::devbuild::decode_rung_lo(&widths),
        prog_t.len(),
        "prefill and decode ladders require a non-increasing phase boundary"
    );
    // One decode program per rung, ascending. 78 decoder layers each, ping-ponging x <-> xnext so
    // layer l+1 reads layer l's output; each layer's first op waits on the previous layer's
    // completion (`dep`). XReduce collectives (decode one-shot): each o_proj + FFN-down
    // all-reduce takes a unique xctr gate id per program. At tp==1 no XReduce is emitted.
    // PLOW_GLM_DECODE_DENSE_EXACT: a dense-exact rung per width >= GLM_DENSE_EXACT_MIN_RUNG, between the
    // prefill-side programs
    // and the ladder. Its role bit stops the positional ladder walk before it.
    let dense_exact = emit_config::active().glm_decode_dense_exact;
    assert!(
        !dense_exact || (c.dsa(ctx) && glm_fp8_kv() && c.index_kpool <= 1),
        "PLOW_GLM_DECODE_DENSE_EXACT needs the unpooled sparse FP8-KV DSA decode (DSA gate armed \
         at ctx={ctx}, PLOW_GLM_FP8_KV=1)"
    );
    let mut n_ops = 0;
    for (rb, dense) in rungs
        .iter()
        .filter(|&&rb| dense_exact && rb >= GLM_DENSE_EXACT_MIN_RUNG)
        .map(|&rb| (rb, true))
        .chain(rungs.iter().map(|&rb| (rb, false)))
    {
        let _dense_exact = dense.then(DenseExactEmit::set);
        let mut b = Builder::new(n_cu);
        if (emit_config::active().glm_moe_flat_decode && matches!(rb, 2 | 4 | 8))
            || emit_config::active().glm_moe_resident()
        {
            assert!(
                crate::emit_is_amd() && target == "gfx942",
                "flat GLM MoE requires gfx942"
            );
            b.deny_uniseg();
        }
        if emit_config::active().glm_gemm_lt_decode() && glm_decode_lt_rung(rb) {
            assert!(
                crate::emit_is_amd() && target == "gfx942",
                "native GLM decode GEMM requires gfx942"
            );
            b.deny_uniseg();
        }
        b.set_l2_placement(l2_layout); // PLOW_L2_PLACE: None ⇒ byte-identical
        b.adopt_tensors(tensors.clone());
        let all = b.all();

        // embed: in.ids[0..rb] -> x  (GLM has no embedding scale)
        let c_emb = b.emit(DevOp::Embed, all.clone(), &[], |d| {
            d.t[0] = tn.x;
            d.t[1] = tn.emb;
            d.t[2] = tn.ids;
            d.i[0] = rb;
            d.i[1] = c.hidden;
            d.f[0] = 1.0;
        });
        let mut xgate: u32 = 0;
        let xr_cus: Vec<u32> = xr_cus_capped(n_cu, &all);
        let mut cur = tn.x;
        let mut dep = c_emb;
        for (slot, &l) in layers.iter().enumerate() {
            let nxt = if cur == tn.x { tn.xnext } else { tn.x };
            dep = if c.is_dense(l) {
                emit_glm_dense_block(
                    &mut b,
                    &c,
                    &tn,
                    slot,
                    ctx,
                    rb,
                    dbatch,
                    enc,
                    cur,
                    nxt,
                    &[dep],
                    &mut xgate,
                    &xr_cus,
                )
            } else {
                emit_glm_block(
                    &mut b,
                    &c,
                    &tn,
                    slot,
                    ctx,
                    rb,
                    dbatch,
                    enc,
                    cur,
                    nxt,
                    &[dep],
                    &mut xgate,
                    &xr_cus,
                )
            };
            cur = nxt;
        }
        // final RMSNorm (model.norm) -> xn, then lm_head GEMV -> logits, greedy argmax -> in.ids.
        emit_glm_tail(&mut b, &c, &tn, cur, &[dep], rb, true, &mut xgate, None);
        let prog = b.finish();
        n_ops = prog.insts.len();
        progs.push(prog);
        prog_t.push(if dense {
            packet::devbuild::dense_exact_program_t(rb)
        } else {
            rb
        });
    }

    let mut m = Model {
        n_cu,
        target: 0, // GLM/Kimi/DeepSeek/Nemotron: GPU fingerprint not threaded here yet
        tensors,
        progs,
        kv_row_insts: Vec::new(),
        prog_t,
        gen,
    };
    if !rope_gen {
        m.bake_gen();
    }
    // PLOW_DECODE_BATCH IS SILENTLY DROPPED ON THIS PATH — SAY SO. The GLM emitter builds its
    // decode chain at one row (`declare_glm_rows(rows = 1)`) and never consults `decode_batch`,
    // so `PLOW_DECODE_BATCH=4` emits `decode M=1` and the operator gets an UNBATCHED blob that
    // looks exactly like a batched one from the outside.
    //
    // IGNORED RATHER THAN REFUSED, by this tree's own rule (`lib.rs` "REFUSE vs IGNORE is decided
    // by one question: what does the caller get if the flag is dropped?"): dropping it yields a
    // CORRECT packet, merely a single-row one, so refusing would deny the caller a blob they can
    // use. But it MUST be loud — `PLOW_L2_PLACE` sets that precedent on the dense-GQA path.
    //
    // Silence here is the expensive failure: someone sets the flag, measures concurrency, and
    // reports a batching result from a run that never batched. That is `LESSONS.md` §1 exactly —
    // "a null has two explanations: the work is free, or the work was never removed".
    let dec_batch = emit_config::active().decode_batch;
    if dec_batch > 1 {
        eprintln!(
            "  PLOW_DECODE_BATCH={dec_batch} IGNORED: the GLM decode chain is emitted at one row \
             and never reads it — this blob is `decode M=1`. Concurrency against it measures \
             QUEUEING, not batching. See task #24 / `glm52-experiments.md`."
        );
    }
    // Gate BEFORE the bytes land: a rejected program must never exist on disk.
    let lean = crate::apply_verify_gate(&m, verify);
    std::fs::write(out, m.to_blob_v6(&[crate::serve_section::section_for(dir)])).unwrap();
    eprintln!(
        "glm52-FULL: {} layers (0-{}) hidden={} experts={}/top{} vocab={} {} -> {out}\n  \
         {n_ops} ops, decode M=1, ctx={ctx}, tp={tp}",
        layers.len(),
        layers.len().saturating_sub(1),
        c.hidden,
        c.n_exp,
        c.top_k,
        c.vocab,
        if enc == MoeEnc::Mxfp4 {
            "MXFP4/Quark"
        } else if use_fp8 {
            "block-fp8"
        } else {
            "bf16"
        }
    );
    report_mla_prefill(&m, &pf, scope, enc, c.quark_mixed);
    write_mla_manifest(&m, out, target, enc, c.quark_mixed, &lean);
}

/// The program tail shared by the decode program and every prefill bucket: final RMSNorm
/// (`model.norm`) -> lm_head GEMV -> greedy argmax -> `in.ids`.
///
/// `rows` is the bucket width. The norm runs over all `rows` rows (cheap, and the whole residual is
/// live), but the lm_head deliberately does NOT: sampling needs exactly ONE row — the LAST real one
/// — so `i[0]` stays M=1 and `i[4]` (`a_row0`) selects `rows - 1`. Emitting a [T, vocab] logit
/// matrix instead would cost a 152k-wide GEMM per prompt token to throw all but one row away.
///
/// `a_row0` is also the ONE field the host rewrites per chunk (`patch_prefill` sets it to
/// `clen - 1`), because a chunked prompt's last real row is not the bucket's last row. Baking
/// `rows - 1` here keeps a single-chunk prompt correct even if that patch never ran, and makes the
/// packet readable statically — the value is the right one, not a placeholder zero.
///
/// ## Why the sharded-lm_head fold lives HERE and is not gated to decode
///
/// Under `GLM_SHARD_HEAD` this rank owns `vocab/tp` logits, so the argmax over them is a LOCAL
/// winner and `ArgmaxFin` would write it straight into `in.ids` — four ranks, four different
/// tokens, no fault. That is true of EVERY program that argmaxes a sharded head, prefill buckets
/// included. So the fold is not a decode feature to be switched on per program: **sharding the
/// head and folding the maxima are one change**, and the only safe shapes are "replicated head +
/// `ArgmaxFin`" or "sharded head + `XArgmaxFin`". Gating the fold off in prefill would leave the
/// strictly worse of the two.
///
/// `rows > 1` is fine and does not touch the fold's batch bound: `rows` is a TOKEN axis, and the
/// lm_head collapses it to ONE logit row (`i[0] = 1`, `i[4] = rows - 1`) before the argmax ever
/// runs, so `n_batch` is 1 in every bucket. The batch axis is SEQUENCES, and prefill is
/// single-sequence.
///
/// `xgate` is the program's xctr id allocator, threaded in because each prefill bucket is its own
/// `Builder` with its own counter — the tail cannot invent ids without colliding with the layer
/// collectives of whichever program it was emitted into.
///
/// NOT YET MEASURED ON A PREFILL BUCKET: `GLM_SHARD_HEAD` is validated on the decode program
/// (256/256 tokens bit-identical vs the replicated head, 11 of them outside rank 0's shard). The
/// prefill tail is emitted by the same code and is structurally identical, but the TP4 prefill
/// path has not been run with a sharded head.
/// `dec_batch` flips `rows` from a TOKEN axis to a SEQUENCE axis: the prefill tail norms all
/// rows but samples only the LAST (`i[0]=1, a_row0=rows-1`); a batched decode tail produces one
/// logit row and one argmax PER ROW (`i[0]=rows, a_row0=0`, `n_batch=rows` on the argmax pair).
/// `rows == 1` is byte-identical on both settings, which is what the B=1 ladder rung's
/// re-emit gate leans on.
pub(super) fn emit_glm_tail(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    x_final: u32,
    dep: &[u32],
    rows: u32,
    dec_batch: bool,
    xgate: &mut u32,
    band: Option<u32>,
) {
    let all = b.all();
    // TOKEN-BATCH BODY (`band = Some(B)`): the sampled rows are the slot band `[0, B)` of a
    // `rows`-wide prefill program. The norm and the head run over the band only, and the head
    // is a TILED GEMM rather than `Gemv`: this program runs on PREFILL objects, whose GEMV row
    // bucket is compiled at one row (`PLOW_GEMV_MM=1`), so a `Gemv` at `i0 = B` would be
    // refused at load by `check_gemv_capacity`. Every row of the band samples (`nb = B`),
    // parked rows included — the host reads only the rows it planned.
    let norm_rows = band.unwrap_or(rows);
    // `vocab_l` is the full vocab when replicated and vocab/tp under GLM_SHARD_HEAD. The GEMV, the
    // argmax and the tensor declarations all read this same helper, so the arms cannot drift.
    let vocab_l = glm_vocab_l(c);
    // At prefill (`rows` = the bucket's T) this norms every row of the chunk even though the head
    // GEMV reads only the last — d_rmsnorm has no input row offset — so at least spread the rows
    // across the machine; decode (rows=1) keeps the single workgroup.
    // Sequence-parallel prefill: `x_final` is valid on this rank's band only.
    let c_f = if !dec_batch && glm_sp(c, n, b, rows) {
        let xr = xr_cus_capped(b.n_cu(), &all);
        glm_sp_norm_gather(
            b, n, rows, c.tp, c.hidden, c.eps, n.xn, x_final, n.fin, dep, xgate, &xr,
        )
    } else {
        b.emit(DevOp::RmsNorm, pf_wide_cus(b.n_cu(), norm_rows), dep, |d| {
            d.t[0] = n.xn;
            d.t[1] = x_final;
            d.t[2] = n.fin;
            d.i[0] = norm_rows;
            d.i[1] = c.hidden;
            d.f[0] = c.eps;
        })
    };
    // Batched decode: per-sequence logits. The Gemma reference for the argmax batching is
    // `lib.rs`' `nb_argmax` (`if decode && t > 1 { t } else { 0 }`) — 0 at one row keeps the
    // packet byte-identical to the pre-batch emit.
    let nb = match band {
        Some(bw) => bw,
        None if dec_batch && rows > 1 => rows,
        None => 0,
    };
    // Batched decode only: the prefill tail's `a_row0 = rows - 1` has no native form, and the
    // helper's shape whitelist (GLM-5.3 vocab/8) is what keeps every other model byte-identical.
    // A token-batch body samples its band through a tiled GEMM (see above), never through the
    // native decode route: the body runs on prefill objects.
    let lt = if nb > 0 && band.is_none() {
        emit_glm53_lt_dec(b, n.logits, n.xn, n.head, rows, vocab_l, c.hidden, &[c_f]).or_else(
            || {
                emit_glm_decode_gemm_lt(
                    b,
                    c,
                    MoeEnc::Bf16,
                    rows,
                    [n.logits, n.xn, n.head],
                    [vocab_l, c.hidden],
                    &[c_f],
                )
            },
        )
    } else {
        None
    };
    let c_lm = if let Some(bw) = band {
        let op = pick_tile(
            bw,
            vocab_l,
            c.hidden,
            b.n_cu(),
            kernelcaps::QuantScheme::None,
        );
        b.emit(op, all, &[c_f], |d| {
            d.t[0] = n.logits;
            d.t[1] = n.xn;
            d.t[2] = n.head;
            d.i[0] = bw;
            d.i[1] = vocab_l;
            d.i[2] = c.hidden;
        })
    } else if let Some(counter) = lt {
        counter
    } else if let Some(tile) = (nb > 0)
        .then(|| glm_decode_gemm_tile(rows, vocab_l, c.hidden, b.n_cu()))
        .flatten()
    {
        b.emit(tile, all, &[c_f], |d| {
            d.t[0] = n.logits;
            d.t[1] = n.xn;
            d.t[2] = n.head;
            d.i[0] = rows;
            d.i[1] = vocab_l;
            d.i[2] = c.hidden;
        })
    } else {
        b.emit(DevOp::Gemv, all, &[c_f], |d| {
            d.t[0] = n.logits;
            d.t[1] = n.xn;
            d.t[2] = n.head;
            d.i[0] = if nb > 0 { rows } else { 1 };
            d.i[1] = vocab_l;
            d.i[2] = c.hidden;
            // a_row0: the last real row (host re-patches per chunk); 0 on the batched decode
            // tail — every row samples.
            d.i[4] = if nb > 0 { 0 } else { rows - 1 };
        })
    };
    let c_am = b.emit(DevOp::Argmax, (0..AMAX_BLOCKS).collect(), &[c_lm], |d| {
        d.t[0] = n.amax;
        d.t[1] = n.logits;
        d.i[0] = vocab_l;
        d.i[1] = nb;
    });
    if glm_shard_head(c) {
        // XARGMAX_FIN SUBSUMES ArgmaxFin: it folds the AMAX_BLOCKS partials itself, rebases the
        // winning index by rank*vocab_l and takes the cross-rank max, so emitting both would fold
        // twice and write the LOCAL winner's id first. The program allocator reserves one arrival
        // gate plus the peer-visible value lines; the gate is an atomic counter and the lines are
        // data.
        // The fold publishes one u64 per sequence, 16 keys per 128-byte xctr counter line.
        // Additional consecutive ids are allocated only when the rung needs them, so a narrow
        // blob's id map is unchanged.
        let n_batch = nb.max(1);
        let value_lines = packet::devbuild::xargmax_value_lines(n_batch).unwrap_or_else(|| {
            panic!(
                "XARGMAX_FIN carries at most {} sequences (asked for {n_batch})",
                packet::devbuild::XARGMAX_MAX_BATCH
            )
        });
        let gate = *xgate;
        *xgate = xgate
            .checked_add(1 + value_lines)
            .expect("XArgmaxFin counter id overflow");
        b.emit(DevOp::XArgmaxFin, vec![0u32], &[c_am], |d| {
            d.t[0] = n.ids;
            d.t[1] = n.amax;
            d.i[0] = AMAX_BLOCKS;
            d.i[1] = n_batch;
            d.i[2] = vocab_l;
            d.i[3] = gate;
            d.i[4] = gate + 1;
        });
    } else {
        b.emit(DevOp::ArgmaxFin, vec![0u32], &[c_am], |d| {
            d.t[0] = n.ids;
            d.t[1] = n.amax;
            d.i[0] = AMAX_BLOCKS;
            d.i[1] = nb;
        });
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn glm_main(
    dir: &Path,
    ctx: u32,
    out: &str,
    n_cu: u32,
    tp: u32,
    rope_gen: bool,
    target: &str,
    l2_layout: Option<packet::devbuild::L2Layout>,
    verify: Option<&crate::VerifyHook>,
) {
    let enc = mla_moe_enc_env(dir);
    let use_fp8 = enc == MoeEnc::Fp8Blk;
    // Full 78-layer serving decode program (GLM_FULL=1) vs the single-layer validation gate (default).
    let (glm_full, _glm_cap, glm_single) = emit_config::active().layer_cfg();
    if glm_full {
        glm_emit_full(
            dir, ctx, out, n_cu, tp, use_fp8, rope_gen, target, l2_layout, verify,
        );
        return;
    }
    assert!(
        enc != MoeEnc::Mxfp4,
        "single-layer GLM MXFP4 emit is not qualified; use PLOW_GLM_FULL=1"
    );
    let mut c = cfg_glm(dir);
    c.tp = tp;
    assert_eq!(
        tp, 1,
        "GLM TP sharding is milestone-3; use --tp 1 for the single-layer bring-up"
    );
    // Which layer to emit for the single-layer vs-HF gate (default = first MoE layer, matching the
    // B4 oracle's layer 3).
    let layer: u32 = glm_single.unwrap_or(c.first_k_dense);
    let dense = c.is_dense(layer);

    let mut tb = Builder::new(n_cu);
    let tn = declare_glm(&mut tb, &c, ctx, &[layer]);
    let tensors = tb.tensors();
    let gen = tb.gen_tensors();
    let mut b = Builder::new(n_cu);
    b.adopt_tensors(tensors.clone());
    let mut xgate = 0u32; // tp==1 single-layer gate: no XReduce, so xgate/xr_cus are unused
    if dense {
        emit_glm_dense_block(
            &mut b,
            &c,
            &tn,
            0,
            ctx,
            1,
            1,
            MoeEnc::from_flags(use_fp8, false),
            tn.x,
            tn.xnext,
            &[],
            &mut xgate,
            &[],
        );
    } else {
        emit_glm_block(
            &mut b,
            &c,
            &tn,
            0,
            ctx,
            1,
            1,
            MoeEnc::from_flags(use_fp8, false),
            tn.x,
            tn.xnext,
            &[],
            &mut xgate,
            &[],
        );
    }
    let prog = b.finish();

    let n_ops = prog.insts.len();
    let mut m = Model {
        n_cu,
        target: 0, // GLM/Kimi/DeepSeek/Nemotron: GPU fingerprint not threaded here yet
        tensors,
        progs: vec![prog],
        kv_row_insts: Vec::new(),
        prog_t: vec![1],
        gen,
    };
    if !rope_gen {
        m.bake_gen();
    }
    // Single-layer bring-up gate: verified like every other path, but it writes
    // NO `build.json`, so there is no artifact to record the outcome in. That is
    // acceptable only because there is also nothing here to over-claim — a
    // consumer that finds no manifest cannot read a verification status off it.
    let _lean = crate::apply_verify_gate(&m, verify);
    std::fs::write(out, m.to_blob_v6(&[crate::serve_section::section_for(dir)])).unwrap();
    eprintln!(
        "glm52: GlmMoeDsa {} layers hidden={} heads={} kv_lora={} q_lora={} qk={}+{} v={} \
         experts={}/top{} moe_inter={} scale={:.4}",
        c.layers,
        c.hidden,
        c.heads,
        c.kv_lora,
        c.q_lora,
        c.qk_nope,
        c.qk_rope,
        c.v_head,
        c.n_exp,
        c.top_k,
        c.moe_inter,
        c.attn_scale
    );
    eprintln!(
        "  single-layer {} {} block: layer {layer}, {n_ops} ops, max_ctx={ctx} -> {out}",
        if dense {
            "block-fp8 DENSE"
        } else if use_fp8 {
            "block-fp8 MoE"
        } else {
            "bf16 MoE"
        },
        if dense {
            "SwiGLU (op47/44)"
        } else if use_fp8 {
            "MoeExpertGluFp8Blk/DownFp8Blk"
        } else {
            "MoeExpertGlu/Down"
        }
    );
    let _ = c.qk_head();
}

/// MLA+MoE emit flavor. The Model build (declare_glm + emit_glm_block/dense) is IDENTICAL across
/// these — only the descriptor's arch tag, mixer `kind`, and whether the DSA indexer role/dims/
/// carried indices apply differ. GLM-5.2 has the DSA lightning indexer; Kimi K2.7 / DeepSeek-V3 are
/// plain MLA (their cfg holds `has_dsa=false`, so the shared emit never takes the DSA path).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum MlaArch {
    Glm,
    Kimi,
    DeepSeek,
}

/// Build a single-block (layers `block`) MLA+MoE program + its descriptor, no file IO — the testable
/// core of `--block` on the GLM emit path and, via `arch`,
/// the Kimi/DeepSeek reuse of that same emit (§5.0, M3). No embed / no final-norm+lm_head+argmax
/// tail: `act.x` in, the last layer's residual out. The emitter is slot-indexed (per-layer vectors
/// are built from `layer_ids`), so a range extraction is the existing single-layer bring-up
/// (glm_main default) generalized to N layers. `arch` selects only descriptor metadata — the ops
/// come from the shared GLM emit, DSA-gated on `c.dsa(ctx)` (held off for Kimi via cfg `has_dsa`).
// Decode-only shorthand. The CLI entry points go through `glm_build_block_pf` (they have prefill
// buckets to pass); this stays because it is what the op-sequence tests assert against, and those
// assertions are the offline proof that the decode stream still matches the validated gfx950 block.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn glm_build_block(
    c: &GlmCfg,
    ctx: u32,
    n_cu: u32,
    block: std::ops::Range<usize>,
    use_fp8: bool,
    model: &str,
    arch: MlaArch,
) -> (Model, plow_asset::BlockDescriptor) {
    let enc = MoeEnc::from_flags(use_fp8, false);
    glm_build_block_pf(
        c,
        ctx,
        n_cu,
        block,
        use_fp8,
        model,
        arch,
        &[],
        PrefillScope::Attn,
        enc,
    )
}

/// As [`glm_build_block`], plus one PREFILL bucket program per entry of `pf` ahead of the decode
/// program.
///
/// Program order is buckets-then-decode, which is not a convention this function is free to choose:
/// `devgen::manifest` derives `kind` from `pi == progs.len()-1` and `plowrt`'s loader reads
/// `progs[..len-1]` as the prefill set. `prog_t` carries each bucket's T and the decode 1.
///
/// `pf` is a PARAMETER rather than an environment read so tests can drive it deterministically —
/// process-global env under a parallel test runner is a race, and the emitted program set is exactly
/// what these tests exist to pin. The CLI entry points do the env read (`glm_prefill_buckets_env`).
///
/// A prefill bucket is emitted only for a SINGLE-layer block: the program ends at the
/// post-attention norm (`act.xn2`) because the FFN has no T-row kernel, so it does not produce a
/// residual stream a following layer could read. Asking for prefill on a multi-layer extraction is a
/// request that cannot be honoured, so it asserts rather than silently emitting a broken chain.
#[allow(clippy::too_many_arguments)]
pub(crate) fn glm_build_block_pf(
    c: &GlmCfg,
    ctx: u32,
    n_cu: u32,
    block: std::ops::Range<usize>,
    use_fp8: bool,
    model: &str,
    arch: MlaArch,
    pf: &[u32],
    scope: PrefillScope,
    enc: MoeEnc,
) -> (Model, plow_asset::BlockDescriptor) {
    glm_build_block_pf_rungs(
        c,
        ctx,
        n_cu,
        block,
        use_fp8,
        model,
        arch,
        pf,
        scope,
        enc,
        &[1],
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn glm_build_block_pf_rungs(
    c: &GlmCfg,
    ctx: u32,
    n_cu: u32,
    block: std::ops::Range<usize>,
    use_fp8: bool,
    model: &str,
    arch: MlaArch,
    pf: &[u32],
    scope: PrefillScope,
    enc: MoeEnc,
    rungs: &[u32],
) -> (Model, plow_asset::BlockDescriptor) {
    use plow_asset::*;
    let _expert_shard = c.expert_shard_layout();
    let layers: Vec<u32> = block.clone().map(|l| l as u32).collect();
    // ATTENTION-ONLY buckets stop at the post-attention norm, so they produce no residual stream for
    // a following layer — that scope is single-layer by construction. `Full` chains like decode does.
    assert!(
        pf.is_empty() || scope == PrefillScope::Full || layers.len() == 1,
        "attention-only MLA prefill buckets need a single-layer --block: the program ends at the \
         post-attention norm, so block {:?} has no residual stream to hand the next layer. Use \
         PLOW_MLA_PREFILL=full for the whole-layer (MoE) prefill, which chains.",
        block
    );

    let dbatch = *rungs.last().expect("decode_rungs is non-empty");
    let mut tb = Builder::new(n_cu);
    let tn = declare_glm_rows_batched_for_prefill(
        &mut tb,
        c,
        ctx,
        &layers,
        pf.iter().copied().max().unwrap_or(1),
        dbatch,
        enc,
        pf,
    );
    let tensors = tb.tensors();
    let gen = tb.gen_tensors();

    // PREFILL bucket programs, ahead of decode.
    let mut progs = Vec::new();
    let mut prog_t = Vec::new();
    for &t in pf {
        let mut pb = Builder::new(n_cu);
        pb.set_lean_moe_stage2_segments(
            crate::emit_is_amd() && emit_config::active().moe_stage2_lean,
        );
        let native_moe_stage1 = crate::emit_is_amd()
            && emit_config::active().glm_moe_stage1_native
            && emit_config::active().moe_stage1_lean;
        pb.set_lean_moe_stage1_segments(native_moe_stage1);
        if native_moe_stage1 {
            pb.deny_uniseg();
        }
        pb.set_lean_moe_combine_segments(
            crate::emit_is_amd() && emit_config::active().moe_combine_lean,
        );
        pb.set_moe_prefill_ep_degree(
            (crate::emit_is_amd() && emit_config::active().moe_prefill_ep).then_some(c.tp),
        );
        if emit_config::active().glm_fold_lt() && t >= 2048 {
            assert!(
                crate::emit_is_amd() && n_cu == 304,
                "native MLA fold requires gfx942"
            );
            pb.deny_uniseg();
        }
        pb.adopt_tensors(tensors.clone());
        let pall = pb.all();
        let mut pxgate = 0u32;
        match scope {
            PrefillScope::Attn => {
                emit_glm_mla_prefill(
                    &mut pb,
                    c,
                    &tn,
                    0,
                    ctx,
                    t,
                    enc,
                    tn.x,
                    &[],
                    false,
                    &mut pxgate,
                    &pall,
                    None,
                );
            }
            PrefillScope::Full => {
                // Same ping-pong chain the decode program uses: layer l+1 reads layer l's residual.
                // Dense vs MoE is chosen per layer by exactly the rule the decode chain uses.
                let mut cur = tn.x;
                let mut dep: Vec<u32> = Vec::new();
                for (slot, &l) in layers.iter().enumerate() {
                    let nxt = if cur == tn.x { tn.xnext } else { tn.x };
                    let d = if c.is_dense(l) {
                        emit_glm_dense_block_prefill(
                            &mut pb,
                            c,
                            &tn,
                            slot,
                            ctx,
                            t,
                            enc,
                            cur,
                            nxt,
                            &dep,
                            &mut pxgate,
                            &pall,
                            None,
                        )
                    } else {
                        emit_glm_block_prefill(
                            &mut pb,
                            c,
                            &tn,
                            slot,
                            ctx,
                            t,
                            enc,
                            cur,
                            nxt,
                            &dep,
                            &mut pxgate,
                            &pall,
                            None,
                        )
                    };
                    dep = vec![d];
                    cur = nxt;
                }
            }
        }
        progs.push(pb.finish());
        prog_t.push(t);
    }

    let widths: Vec<_> = prog_t.iter().chain(rungs).copied().collect();
    assert_eq!(
        packet::devbuild::decode_rung_lo(&widths),
        prog_t.len(),
        "prefill and decode ladders require a non-increasing phase boundary"
    );
    for &rows in rungs {
        let mut b = Builder::new(n_cu);
        b.adopt_tensors(tensors.clone());
        let xr_cus = b.all();
        let mut xgate = 0u32;
        let mut cur = tn.x;
        let mut dep: Vec<u32> = Vec::new();
        for (slot, &l) in layers.iter().enumerate() {
            let nxt = if cur == tn.x { tn.xnext } else { tn.x };
            let d = if c.is_dense(l) {
                emit_glm_dense_block(
                    &mut b, c, &tn, slot, ctx, rows, dbatch, enc, cur, nxt, &dep, &mut xgate,
                    &xr_cus,
                )
            } else {
                emit_glm_block(
                    &mut b, c, &tn, slot, ctx, rows, dbatch, enc, cur, nxt, &dep, &mut xgate,
                    &xr_cus,
                )
            };
            dep = vec![d];
            cur = nxt;
        }
        progs.push(b.finish());
        prog_t.push(rows);
    }
    let out_name = if layers.len() % 2 == 0 {
        "act.x"
    } else {
        "act.xnext"
    };
    let m = Model {
        n_cu,
        target: 0, // GLM/Kimi/DeepSeek/Nemotron: GPU fingerprint not threaded here yet
        tensors,
        progs,
        kv_row_insts: Vec::new(),
        prog_t,
        gen,
    };

    // Descriptor. l0 = the extracted layer (block start); its DSA role + FFN kind
    // drive the arch-agnostic fields.
    let l0 = block.start as u32;
    let dsa_on = c.dsa(ctx);
    let full = c.indexer_is_full(l0);
    let dense = c.is_dense(l0);
    let hidden = c.hidden as i64;

    // MLA latent caches (ckv/krot) per layer; the indexer key cache (kidx) too on
    // 'full' indexer layers under an armed DSA gate.
    let mut kv_tensors = Vec::new();
    for l in block.clone() {
        kv_tensors.push(format!("kv.{l}.ckv"));
        kv_tensors.push(format!("kv.{l}.krot"));
        if glm_fp8_kv() {
            kv_tensors.push(format!("kv.{l}.scale"));
        }
        if dsa_on && c.indexer_is_full(l as u32) {
            kv_tensors.push(format!("kv.{l}.kidx"));
        }
    }
    let mut carried_state = vec![CarriedState {
        role: "kv".into(),
        tensors: kv_tensors,
        layout: "mla_latent".into(),
    }];
    // IndexShare (§7): a 'reuse' layer under an armed DSA gate consumes the previous
    // indexer layer's top-k selection — a carried INPUT, since the block does not
    // recompute it. (Gate off, or an 'indexer' layer => computed in-block => no carry.)
    if dsa_on && !full {
        carried_state.push(CarriedState {
            role: "dsa_indices".into(),
            tensors: vec!["act.iidx".into()],
            layout: "topk_positions".into(),
        });
    }

    // Arch-flavor metadata: GLM carries the DSA mixer kind + indexer role + index_* dims; Kimi/
    // DeepSeek are plain MLA (mla_attn, no dsa_role, no index_* dims). The ops are the same.
    let (arch_tag, mixer_kind) = match arch {
        MlaArch::Glm => ("glm_mla_dsa", "mla_dsa"),
        MlaArch::Kimi => ("kimi_mla_moe", "mla_attn"),
        MlaArch::DeepSeek => ("deepseek_mla_moe", "mla_attn"),
    };
    let is_glm = arch == MlaArch::Glm;
    let desc = BlockDescriptor {
        model: model.to_string(),
        arch: arch_tag.into(),
        layer: l0,
        kind: vec![
            mixer_kind.into(),
            if dense { "dense_ffn" } else { "moe_ffn" }.into(),
        ],
        hidden,
        dtype: if use_fp8 { "fp8".into() } else { "bf16".into() },
        dims: BlockDims {
            heads: Some(c.heads as i64),
            kv_lora: Some(c.kv_lora as i64),
            q_lora: Some(c.q_lora as i64),
            n_exp: (!dense).then_some(c.n_exp as i64),
            top_k: (!dense).then_some(c.top_k as i64),
            shared_exp: (!dense).then_some(1),
            moe_inter: (!dense).then_some(c.moe_inter as i64),
            index_heads: is_glm.then_some(c.index_heads as i64),
            index_dim: is_glm.then_some(c.index_dim as i64),
            index_topk: is_glm.then_some(c.index_topk as i64),
            ..Default::default()
        },
        // DSA role only on GLM; plain-MLA archs have no indexer (dsa_role absent).
        dsa_role: is_glm.then(|| {
            if full {
                "indexer".into()
            } else {
                "reuse".into()
            }
        }),
        inputs: vec![BlockTensor {
            name: "act.x".into(),
            shape: vec![Dim::Symbolic("T".into()), Dim::Fixed(hidden)],
            dtype: "bf16".into(),
        }],
        outputs: vec![BlockTensor {
            name: out_name.into(),
            shape: vec![Dim::Symbolic("T".into()), Dim::Fixed(hidden)],
            dtype: "bf16".into(),
        }],
        carried_state,
        weights: BlockWeights {
            mode: "symlink".into(),
            ckpt: model.to_string(),
            prefix: format!("{}layers.{l0}.", c.prefix),
        },
        programs: BlockPrograms {
            // Non-empty only under an explicit prefill request. These buckets carry the MLA
            // ATTENTION at T rows; the FFN half is still decode-only (no T-row kernel).
            prefill_buckets: pf.iter().map(|&t| t as i64).collect(),
            decode_t: dbatch as i64,
        },
    };
    (m, desc)
}

/// `--block` on the GLM (glm_moe_dsa) emit path. Emits ONE block (layers `spec`) as a
/// GPU-loadable PLOWDEV blob with a `SECT_METADATA` `block.json` descriptor + sibling
/// file — the GLM analogue of the gemma `--block` path (decode-only; the GLM emitter
/// has no prefill program).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn glm_emit_block(
    dir: &Path,
    ctx: u32,
    out: &str,
    n_cu: u32,
    tp: u32,
    spec: &str,
    rope_gen: bool,
    target: &str,
    verify: Option<&crate::VerifyHook>,
) {
    let mut c = cfg_glm(dir);
    c.tp = tp;
    // `--num-gpus N --parallel tp` reaches here as tp=N. The block emit is TP-parameterized end to
    // end — every head-dimensioned tensor and op field is this rank's nh_l = heads/tp shard, the
    // shared/dense intermediates are imoe_l/di_l, the routed experts stay WHOLE under EP, and the
    // o_proj / FFN-down partials go through XReduce — so the assert that used to pin this to tp=1
    // was describing an earlier state of the emitter, not a limitation of it. Verified by
    // `mla_prefill_tp_shapes_scale_with_tp` / `mla_prefill_tp_emits_two_shot_allreduce`.
    // The RUNTIME cannot serve tp>1 yet (no cross-GPU collectives); this is compiler-side emission.
    assert!(
        tp >= 1 && c.heads % tp == 0,
        "tp={tp} must divide n_head={} (each rank owns a whole head shard)",
        c.heads
    );
    let enc = mla_moe_enc_env(dir);
    let use_fp8 = enc == MoeEnc::Fp8Blk;
    let block = parse_block(spec, c.layers as usize);
    let model = dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| dir.to_string_lossy().into_owned());
    let (pf, scope) = glm_prefill_buckets_env(ctx);
    let (mut m, desc) = glm_build_block_pf_rungs(
        &c,
        ctx,
        n_cu,
        block.clone(),
        use_fp8,
        &model,
        MlaArch::Glm,
        &pf,
        scope,
        enc,
        &emit_config::active().decode_rungs(),
    );
    let section = write_block_descriptor(out, &desc);
    if !rope_gen {
        m.bake_gen();
    }
    let lean = crate::apply_verify_gate(&m, verify);
    std::fs::write(out, m.to_blob_v6(&[section])).unwrap();
    eprintln!(
        "glm52 --block {block:?}: {} block, {} layer(s), {} decode ops, dsa_role={} ctx={ctx} -> {out}",
        if use_fp8 { "block-fp8" } else { "bf16" },
        block.len(),
        m.progs.last().map(|p| p.insts.len()).unwrap_or(0),
        desc.dsa_role.as_deref().unwrap_or("-"),
    );
    report_mla_prefill(&m, &pf, scope, enc, c.quark_mixed);
    write_mla_manifest(&m, out, target, enc, c.quark_mixed, &lean);
    eprintln!("  block.json sibling written next to {out}");
}

/// Write `build.json` beside the emitted `.pkt` — what the packet REQUIRES of the object that runs
/// it, derived from the instruction stream that was just serialized.
///
/// The dense-GQA path has done this since the manifest landed; the MLA `--block` path never did, and
/// with a decode-only blob that was survivable because every decode arm is in every decode object.
/// It stops being survivable now: a prefill bucket needs `interp_prefill_mla`, and a WHOLE-LAYER one
/// needs the MoE arms on top (`interp_prefill_mla_moe`). Pairing a packet with an object that lacks
/// an arm is the failure this file exists to prevent — and on AMD it does not even trap, the
/// dispatch `default:` leaves the output untouched.
pub(super) fn write_mla_manifest(
    m: &Model,
    out: &str,
    target: &str,
    enc: MoeEnc,
    quark_mixed: bool,
    lean: &crate::LeanReport,
) {
    if target.is_empty() {
        return; // legacy CLI path: output unchanged
    }
    crate::write_lean_receipts(std::path::Path::new(out), lean);
    let mut man = crate::manifest::build_without_depth(m, target, lean);
    crate::report_dispatch_audit(&man);
    // The MXFP4 exception list, stated in the artifact a comparison reads rather than left to a
    // code comment. "all-MXFP4" with one derived 4M-value tensor in bf16 is a fact a dtype
    // comparison has to be able to quote; a number nobody can reconcile with the claimed encoding is
    // the failure this whole line of work exists to prevent.
    if quark_mixed {
        man["weight_encoding"] = serde_json::json!({
            "moe": "mxfp4_a4w4",
            "dense_prefill_and_batch_decode": "mxfp4_a4w4",
            "dense_decode_m1": "mxfp4_w4a16",
            "shared": "mxfp4_w4a16",
            "attention": "bf16_derived_from_block_fp8",
            "router": "bf16",
            "bf16_exceptions": ["MLA q_a/absorbed/o projections", "MoE router", "MlaMergeFold/Wuv", "OUvFold/Wuv"],
        });
    } else if enc == MoeEnc::Mxfp4 {
        man["weight_encoding"] = serde_json::json!({
            "moe": "mxfp4_a4w4",
            "projections": "mxfp4_w4a16",
            "bf16_exceptions": mxfp4_bf16_exceptions(),
            "note": "W_uv is DERIVED by weight-prep (a fold of kv_b_proj), so a bf16 copy exists                      whatever the checkpoint stores; MLA_MERGE_FOLD / O_UV_FOLD take it as                      `const bf16*` with no encoding parameter. Norms and the router bias are not                      matmul weights and stay bf16/f32 under every encoding.",
        });
    }
    let mpath = std::path::Path::new(out).with_file_name("build.json");
    let cpath = std::path::Path::new(out).with_file_name("plow_config.h");
    crate::manifest::write_config_header(&cpath, &man)
        .unwrap_or_else(|e| panic!("{}: compile config not written: {e}", cpath.display()));
    eprintln!("  compile config -> {}", cpath.display());
    match serde_json::to_vec_pretty(&man).map(|b| std::fs::write(&mpath, b)) {
        Ok(Ok(())) => eprintln!("  build manifest -> {}", mpath.display()),
        Ok(Err(e)) => eprintln!("  WARN: build.json not written: {e}"),
        Err(e) => eprintln!("  WARN: build.json not serialized: {e}"),
    }
}

/// One line per emitted prefill bucket, and a loud line about what they do NOT contain.
///
/// The gap is invisible in the blob — a bucket program looks like any other program — so state it
/// where the person who ran the emit will read it, not only in a doc comment.
pub(super) fn report_mla_prefill(
    m: &Model,
    pf: &[u32],
    scope: PrefillScope,
    enc: MoeEnc,
    quark_mixed: bool,
) {
    if quark_mixed {
        eprintln!(
            "  weight encoding: Quark MXFP4 routed/dense/shared; BF16 router and prepared MLA attention."
        );
    } else if enc == MoeEnc::Mxfp4 {
        eprintln!(
            "  weight encoding: MXFP4 — A4W4 experts (i[3]=2 prefill / i[6]=2 decode), w4a16 \
             projections. bf16 exceptions: {:?} (derived, no encoding parameter on ops 52/57).",
            mxfp4_bf16_exceptions()
        );
    }
    if pf.is_empty() {
        return;
    }
    for (i, &t) in pf.iter().enumerate() {
        eprintln!("  prefill bucket T={t}: {} ops", m.progs[i].insts.len());
    }
    match scope {
        PrefillScope::Attn => eprintln!(
            "  NOTE: these buckets cover the ATTENTION sub-block only (through \
             post_attention_layernorm -> act.xn2); the block output act.x/act.xnext is written by \
             the DECODE program only. PLOW_MLA_PREFILL=full emits the whole layer (MoE FFN too)."
        ),
        PrefillScope::Full => eprintln!(
            "  whole-layer prefill: MLA attention + token-sorted grouped MoE FFN (ops 83-87). \
             Requires an object built with PLOW_MLA_PREFILL=1 AND the MoE prefill arms."
        ),
    }
}

/// `--block` on the Kimi K2.7 / DeepSeek MLA+MoE path (M3).
/// Emits ONE block (layers `spec`) as a GPU-loadable PLOWDEV blob with a `SECT_METADATA` `block.json`
/// descriptor + sibling file. REUSES the GLM MLA + MoE emit verbatim (glm_build_block) with a Kimi
/// cfg (`has_dsa=false`) — no DSA, KV latent (ckv/krot) carried state, decode-only (the GLM emit has
/// no prefill program, so programs.prefill_buckets stays empty). `arch` picks the Kimi vs DeepSeek
/// descriptor tag.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn kimi_emit_block(
    dir: &Path,
    ctx: u32,
    out: &str,
    n_cu: u32,
    tp: u32,
    spec: &str,
    arch: MlaArch,
    rope_gen: bool,
    target: &str,
    verify: Option<&crate::VerifyHook>,
) {
    let mut c = cfg_kimi(dir);
    c.tp = tp;
    // See the note in `glm_emit_block`: the shared MLA+MoE emit is TP-parameterized, so `--num-gpus
    // N` sharding is emission-complete on this path too. tp must divide the head count.
    assert!(
        tp >= 1 && c.heads % tp == 0,
        "tp={tp} must divide n_head={} (each rank owns a whole head shard)",
        c.heads
    );
    let block = parse_block(spec, c.layers as usize);
    // The checkpoint's expert encoding is an authority over a block that HAS routed experts.
    // Consulting it unconditionally made a dense-FFN block inherit the refusal owed to the MoE
    // layers, which takes the single-block bringup path (docs/bringup/05-single-block-sweep.md)
    // away from exactly the checkpoints that need it most: a model whose experts are in an
    // encoding plow cannot emit is still worth extracting an attention block from.
    //
    // NARROWED HERE AND NOT IN `glm_emit_block`, and that asymmetry is the checkpoints, not an
    // oversight. Kimi-K2.7-Code quantizes ONLY the routed experts — its `ignore` list names
    // `self_attn`, `shared_experts`, `mlp.(gate|up|down)_proj` and `lm_head` — so its dense
    // layers really are bf16. GLM-5.3-FP8 is block-fp8 THROUGHOUT, dense FFN included, so the
    // same narrowing there would emit bf16 ops against fp8 dense weights: the very substitution
    // `mla_ckpt_enc` exists to refuse.
    //
    // A block that does carry routed experts still consults it and still refuses.
    let has_moe = (block.start..block.end).any(|l| !c.is_dense(l as u32));
    let enc = if has_moe {
        mla_moe_enc_env(dir)
    } else {
        MoeEnc::Bf16
    };
    let use_fp8 = enc == MoeEnc::Fp8Blk;
    let model = dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| dir.to_string_lossy().into_owned());
    let (pf, scope) = glm_prefill_buckets_env(ctx);
    let (mut m, desc) = glm_build_block_pf_rungs(
        &c,
        ctx,
        n_cu,
        block.clone(),
        use_fp8,
        &model,
        arch,
        &pf,
        scope,
        enc,
        &emit_config::active().decode_rungs(),
    );
    let section = write_block_descriptor(out, &desc);
    if !rope_gen {
        m.bake_gen();
    }
    let lean = crate::apply_verify_gate(&m, verify);
    std::fs::write(out, m.to_blob_v6(&[section])).unwrap();
    eprintln!(
        "{} --block {block:?}: {} block, {} layer(s), {} decode ops, ctx={ctx} tp={tp} -> {out}",
        desc.arch,
        if use_fp8 { "block-fp8" } else { "bf16" },
        block.len(),
        m.progs.last().map(|p| p.insts.len()).unwrap_or(0),
    );
    report_mla_prefill(&m, &pf, scope, enc, c.quark_mixed);
    write_mla_manifest(&m, out, target, enc, c.quark_mixed, &lean);
    eprintln!("  block.json sibling written next to {out}");
}
