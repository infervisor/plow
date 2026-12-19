use crate::*;

pub(super) struct Tn {
    pub(super) ids: u32,
    pub(super) encoder_overlay: u32,
    pub(super) encoder_overlay_index: u32,
    // Multimodal soft-token rows: `(id, slab row)` table and the bf16 slab (TENSOR_NONE: off).
    pub(super) mm_table: u32,
    pub(super) mm_slab: u32,
    // Per prefill row, the rows after it in its bidirectional media span (`MmSpanExtent`).
    pub(super) mm_span: u32,
    /// Encoder mode: per-row bidirectional reach (FlashPrefill span tables) of the sliding and
    /// the full layers, host-written per segment.
    pub(super) enc_span: [u32; 2],
    // Codec-frame input embedding: per-row frame codes and the codebook table (TENSOR_NONE: off).
    // Prefill reads host-written prompt rows; decode reads per-slot rows the depth stage writes.
    pub(super) frame_codes: u32,
    pub(super) frame_dcodes: u32,
    pub(super) frame_cb: u32,
    // Maya 2: the frame row's fp32 RMSNorm weight (TENSOR_NONE: none).
    pub(super) frame_norm: u32,
    // Chatterbox T3 decode: per-slot speech start and the learned speech-position table.
    pub(super) pos_base: u32,
    pub(super) speech_pos: u32,
    pub(super) pos: u32,
    pub(super) kvlen: u32,
    // Span-mode decode (PLOW_EMIT_SPAN_VERIFY): per-row KV slot map [dbatch], slot | bit-31 NO_STORE.
    pub(super) rowslot: u32,
    pub(super) rowslot_rows: u32,
    pub(super) cos_s: u32,
    pub(super) sin_s: u32,
    pub(super) cos_f: u32,
    pub(super) sin_f: u32,
    pub(super) emb: u32,
    pub(super) fin: u32,
    pub(super) head: u32,
    // fp8 weight-only lm_head twin (PLOW_FP8_HEAD=1; tied models only). Separately-
    // labelled variant: vLLM fp8 keeps lm_head bf16, so report as its own row.
    pub(super) head8: u32,
    pub(super) head8s: u32,
    // MXFP4 weight-only lm_head twin (PLOW_MX4_HEAD; default on under --mxfp4, tied models
    // only). Same split as head8: the EMBED lookup keeps the bf16 table, only the head GEMV
    // reads this one. Wins over head8 when both are asked for — 0.53 GB against 1.01 GB.
    pub(super) head4: u32,
    pub(super) head4s: u32,
    pub(super) affine_head: [u32; 3],
    pub(super) x: u32,
    // NRN-fold residual ping-pong twin of `x` (Gemma fp8 decode on AMD only; TENSOR_NONE
    // otherwise so every other blob stays byte-identical). NRN1 writes its residual here and
    // the folded NRN2 inside the next layer's q/k/v GemvFp8s reads it back — the two buffers
    // alternate at every half-layer because the q/k/v trio runs CONCURRENTLY and an in-place
    // residual store would race its siblings' loads. See gemv_nrn_lds in op_gemm.h.
    pub(super) xr: u32,
    // [MERGE-FOLD] per-(batch, head-group) done counters for the in-flash split merge (u32,
    // zeroed at load, SELF-CLEANING — the merging workgroup resets its slot before the packet's
    // own completion signal, and the next token's flash sits transitively behind that signal).
    // One shared tensor across layers for the same serial-chain reason. TENSOR_NONE unless the
    // fold is enabled, so every other blob stays byte-identical.
    pub(super) mrgc: u32,
    // Split-KV workspace of the sm_90a v3 flash prefill (PLOW_NV_FA_V3_SPLITKV): per slot a u32
    // counter, 128 rows of (m, l) and 128 x hd_max f32 of O; n_cu slots. Zeroed at load and
    // self-cleaning like `mrgc`. Carried in the fused prefill flash's t1 (mlpart, unused there).
    pub(super) fa_ws: u32,
    pub(super) hn: u32,
    // [hidden / 8][32] f32 row-block sums of squares of the AddNorm fold (PLOW_DECODE_NORM_FOLD):
    // the o_proj / down GEMV writes them, the GemvGlu / GemvQkv after it reads them. One tensor
    // across layers (each producer sits behind the previous consumer). TENSOR_NONE otherwise.
    pub(super) nfp: u32,
    // HeadNormRope fold (PLOW_DECODE_HNR_FOLD): per layer, the u32 descriptor FlashDecode's t7
    // reads ({qg, kg, vg, gamma_q, gamma_k, cos, sin, pos, eps bits, qk_skip, v_skip}). Declared
    // here because the decode rung builders' own tensors do not survive. Empty otherwise.
    pub(super) hnrd: Vec<u32>,
    // Gemma-4 E-series per-layer inputs (TENSOR_NONE elsewhere): the packed embedding table
    // [vocab][L*P], the context projection [L*P][H] and its norm gamma [P]; activations
    // `ple_raw` (token part), `ple_pp` (projection) and `ple` (combined) are [rows][L*P] bf16.
    pub(super) ple_tab: u32,
    pub(super) ple_proj: u32,
    pub(super) ple_norm: u32,
    pub(super) ple_raw: u32,
    pub(super) ple_pp: u32,
    pub(super) ple: u32,
    // NVIDIA has no op-155 arm: the block runs as Gemv/GluStrided/Gemv/NormResidual(Norm) through
    // gate `[rows][P]`, gated input `[rows][P]` and projection `[rows][H]`.
    pub(super) ple_g: u32,
    pub(super) ple_a: u32,
    pub(super) ple_y: u32,
    pub(super) qg: u32,
    pub(super) kg: u32,
    pub(super) vg: u32,
    pub(super) q: u32,
    pub(super) opart: u32,
    pub(super) mlpart: u32,
    pub(super) at: u32,
    pub(super) og: u32,
    pub(super) gt: u32,
    pub(super) ut: u32,
    pub(super) fu: u32,
    pub(super) dg: u32,
    pub(super) logits: u32,
    /// Encoder mode: every prefill row through the head (`[rows][head_rows]` bf16).
    pub(super) enc_out: u32,
    pub(super) amax: u32,
    // TP (n_gpu>1) peer-mapped partial slots: the row-parallel
    // o_proj/down write their partial H-vector here (tp-host binds them into peer_scratch),
    // and XReduce sums the N peers' slots into `og`/`dg`. TENSOR_NONE when tp==1.
    pub(super) og_tp: u32,
    pub(super) dg_tp: u32,
    /// The third peer slot (`2 * slot_b`): the routed-expert partial of a tensor-parallel MoE
    /// layer, reduced before its post-FFN norm. TENSOR_NONE unless tp > 1 and MoE.
    pub(super) mg_tp: u32,
    pub(super) kc: Vec<u32>,
    pub(super) vc: Vec<u32>,
    // fp8-KV: per-(token,kv_head) f32 dequant scales, one per KV row (TENSOR_NONE in bf16 mode).
    pub(super) kcs: Vec<u32>,
    pub(super) vcs: Vec<u32>,
    // MoE decode scratch (shared across layers, B=1). dense MLP reuses fu/dg; the MoE branch adds:
    // h1 = post_ffn_norm_1(dense down); routing_table[k]; xn2 = pre_ffn_norm_2(residual);
    // mfu[k,I]; part[k,H] (f32); moe_sum[H]; h2 = post_ffn_norm_2(moe_sum); comb = h1+h2.
    pub(super) moe_h1: u32,
    pub(super) moe_tab: u32,
    pub(super) moe_rscore: u32,
    pub(super) moe_xn2: u32,
    pub(super) moe_mfu: u32,
    pub(super) moe_part: u32,
    pub(super) moe_sum: u32,
    pub(super) moe_h2: u32,
    pub(super) moe_comb: u32,
    // Grouped-MoE PREFILL scratch. Declared only when moe && moe_pf;
    // TENSOR_NONE otherwise so the decode-only blob stays byte-identical. total_pad = rows*top_k +
    // n_exp*128 (PGM_BM). meta = int32[3*n_exp+2] align/sort table; rowtok/rowpart = u32[total_pad]
    // gather maps; rowgate = f32[total_pad]; fug = bf16[total_pad*moe_inter] gathered GLU output.
    pub(super) moe_meta: u32,
    pub(super) moe_rowtok: u32,
    pub(super) moe_rowpart: u32,
    pub(super) moe_rowgate: u32,
    pub(super) moe_fug: u32,
    // beat26b w8a8 grouped-MoE prefill: fp8 twin of the gathered GLU output `fug` (uint8
    // [total_pad*moe_inter] e4m3 + f32 fscale[total_pad]), quantized by QuantFp8 between the w8a8
    // GLU and DOWN. TENSOR_NONE unless moe_pf && w8a8. xn2's e4m3 rows also land in `fuq` (their
    // scales in `xas`), never in xqh/ash: the dense GLU reads xqh/ash on a branch that does not
    // order against the MoE one.
    pub(super) moe_fuq: u32,
    pub(super) moe_fus: u32,
    pub(super) moe_xas: u32,
    // T8 w8a8: reused-per-layer fp8 ACTIVATION quant scratch (uint8 xq + f32 row a_scale), one pair
    // per distinct activation width. Emitted only under PLOW_W8A8; TENSOR_NONE otherwise.
    //   xqh/ash  — hidden-width (q/k/v read n.hn; gate/up read n.hn again).
    //   xqo/aso  — qd-width (o_proj reads n.at).
    //   xqi/asi  — inter-width (down reads n.fu).
    // The three widths never alias in liveness within a layer (the DAG's existing edges serialize
    // qkv→flash→o→norm→gate/up→down), so each pair is reused across all 48 layers.
    pub(super) xqh: u32,
    pub(super) ash: u32,
    pub(super) xqo: u32,
    pub(super) aso: u32,
    pub(super) xqi: u32,
    pub(super) asi: u32,
    /// Layer-shared transient FP8-KV scratch for sliding prefill (`PLOW_SLIDING_PREFILL_SCRATCH`).
    /// `TENSOR_NONE` when off. Sized to `[kvh_slide][chunk_rows][hd_slide]` (and `[kvh_slide][chunk_rows]` f32).
    pub(super) pf_sk: u32,
    pub(super) pf_sv: u32,
    pub(super) pf_sks: u32,
    pub(super) pf_svs: u32,
    pub(super) pf_scratch_rows: u32,
    pub(super) lw: Vec<LW>,
    /// Fish S2 depth-stage tensors (a frame embedding's packet).
    pub(super) fish: Option<fish_depth::Tensors>,
    /// Speculative draft tensors (`PLOW_EMIT_SPEC`).
    pub(super) mtp: Option<mtp::Tensors>,
    /// DSpark context tail (`PLOW_EMIT_SPEC`, `PLOW_SPEC_KIND=gemma4_dspark`).
    pub(super) dspark: Option<dspark::Tensors>,
}
pub(super) struct LW {
    pub(super) bq: u32,
    pub(super) bk: u32,
    pub(super) bv: u32,
    pub(super) bo: u32,
    pub(super) bg: u32,
    pub(super) bu: u32,
    pub(super) bd: u32,
    pub(super) wq: u32,
    pub(super) wk: u32,
    pub(super) wv: u32,
    pub(super) wo: u32,
    pub(super) wg: u32,
    pub(super) wu: u32,
    pub(super) wd: u32,
    pub(super) g_in: u32,
    pub(super) g_pa: u32,
    pub(super) g_pf: u32,
    pub(super) g_po: u32,
    pub(super) qn: u32,
    pub(super) kn: u32,
    // E-series per-layer input block (op 155): gate [P][H], projection [H][P], post norm [H].
    pub(super) plg: u32,
    pub(super) plp: u32,
    pub(super) g_pl: u32,
    // Gemma-4 MoE (26B-A4B) per-layer weights + the loader-filled expert pointer table.
    // TENSOR_NONE on the dense 12B/31B path. rproj/rscale/rpes = router; g_pf1/g_pf2/g_pre2 = the
    // three extra sandwich norms. ewt = Persistent u64[E*2] {gate_up base, down base} per expert,
    // filled by the harness/loader from the two FUSED expert tensors' bound bases. The fused expert
    // weights (experts.gate_up_proj [E,2I,H], experts.down_proj [E,H,I]) are declared as pkt tensors
    // (so the loader binds them by name) but are NOT op operands — the SM reaches them via ewt.
    pub(super) rproj: u32,
    pub(super) rscale: u32,
    pub(super) rpes: u32,
    pub(super) g_pf1: u32,
    pub(super) g_pf2: u32,
    pub(super) g_pre2: u32,
    pub(super) ewt: u32,
    pub(super) est: u32,
    // MXFP4 experts (PLOW_MXFP4 on a MoE model): flat `mxfp4/…experts.gate_up_proj` [E*2I][H/2] +
    // `_scale` [E*2I][H/32] and the down twins, consumed by the GPT-OSS flat-expert ops 147–150
    // (layout 1 = gate block then up block). ewt/est stay NONE and no bf16 expert is bound.
    pub(super) egu8: u32,
    pub(super) egus: u32,
    pub(super) edn8: u32,
    pub(super) edns: u32,
    // FP8 DECODE weights (PLOW_FP8) + their per-output-channel f32 dequant scales. The bf16 wq..wd
    // above stay bound (from the bf16 checkpoint) and feed PREFILL's GEMM; these fp8 twins feed the
    // decode GEMV. TENSOR_NONE in bf16 mode. The fp8 weight/scale tensors are declared under an
    // ===== THE `fp8/` KEY CONTRACT (one spelling, no transformation) =====================
    //
    // A packet tensor named `fp8/<name>` is looked up in the fp8 twin checkpoint under the key
    // `fp8/<name>` — VERBATIM, prefix included. The prefix is part of the key, not a routing
    // marker to be stripped on the way in.
    //
    // It was ambiguous, and ambiguity here is not cosmetic: the emitter declared `fp8/<name>`,
    // `quantize_fp8.py` wrote `fp8/<name>`, and a loader stripped the prefix and looked up
    // `<name>` — so a freshly generated fp8 checkpoint could not load at all. A contract with two
    // accepted spellings is a bug waiting to resurface, so it is stated here once and pinned by
    // `fp8_key_tests` below.
    //
    // Verbatim rather than stripped, deliberately. Stripping is a TRANSFORMATION, and a
    // transformation applied in one place and not another is exactly the failure above; with the
    // key equal to the declared name there is nothing to apply. It also makes a twin file
    // self-describing — every key says `fp8/`, so it cannot be mistaken for a bf16 checkpoint, and
    // a bf16 name can never accidentally resolve against fp8 bytes.
    //
    // The ONE legitimate strip is in `checkpoint.rs`'s coverage gate, which maps a declared
    // `fp8/<name>` back to `<name>` to answer a different question — "is the bf16 weight <name>
    // covered by something?" — against the ORIGINAL checkpoint. That is a coverage mapping, not a
    // key lookup, and it is commented as such there.
    //
    // The scale twin is `fp8/<name>_scale`: f32, one per OUTPUT CHANNEL (row of the [out,in]
    // weight), and the dequant is `w8 * scale` — matching `quantize_fp8.py` (`scale = amax/448`,
    // `w8 = round_e4m3(w/scale)`) and the device epilogue (`acc * a_scale[m] * w_scale[n]`).
    pub(super) wq8: u32,
    pub(super) wk8: u32,
    pub(super) wv8: u32,
    pub(super) wo8: u32,
    pub(super) wg8: u32,
    pub(super) wu8: u32,
    pub(super) wd8: u32,
    pub(super) sq: u32,
    pub(super) sk: u32,
    pub(super) sv: u32,
    pub(super) so: u32,
    pub(super) sg: u32,
    pub(super) su: u32,
    pub(super) sd: u32,
}

pub(super) fn declare(
    b: &mut Builder,
    c: &Cfg,
    ctx: u32,
    ns_pre: u32,
    fp8: bool,
    w8a8: bool,
    fp8_kv: bool,
    fp8_kv_full: bool,
    dbatch: u32,
    moe_pf: bool,
    block: std::ops::Range<usize>,
    nrn_fold: bool,
    merge_fold: bool,
) -> Tn {
    let affine_q4 = emit_config::active().affine_q4;
    // A block packet has no token entry: the per-layer-input prologue (and its whole-model
    // tables) is dropped, the in-block layers read `act.ple` as an input.
    let partial = block != (0..c.layers as usize);
    if affine_q4 {
        assert!(
            c.hidden % 64 == 0 && c.inter % 64 == 0 && (c.heads * c.hd_full) % 64 == 0,
            "affine Q4 requires projection K dimensions divisible by 64"
        );
    }
    // ACTIVATIONS ARE SIZED BY THE CHUNK, NOT THE CONTEXT.
    //
    // Every activation used to be `ctx * ...`, which is 131072 rows of scratch for a machine
    // that never has more than MAX_CHUNK=4096 rows in flight (prefill chunk) or 1 (decode).
    // That is a 32x over-allocation and it was 45.7 GiB of the 119 GiB footprint -- more than
    // the KV cache and nearly as much as the weights.
    //
    // Only `ids`/`pos` and the KV cache legitimately span the context: the cache IS the context,
    // and ids/pos are i32 (a rounding error). Everything else holds the CURRENT chunk.
    let rows = chunk_rows(c, ctx);
    // TP head split: each rank owns heads/N q-heads and kvh/N kv-heads,
    // so every head-dimensioned activation and the KV cache shrink by N. Column/row-parallel
    // weights and the inter/vocab-dimensioned activations shrink by N too. tp==1 => /1, identical.
    let tp = c.tp;
    assert_eq!(c.heads % tp, 0, "--tp {tp} must divide n_head {}", c.heads);
    assert_eq!(
        c.inter % tp,
        0,
        "--tp {tp} must divide intermediate {}",
        c.inter
    );
    // Tensor-parallel MoE slices every expert's intermediate: each rank runs the same routed
    // experts over moe_inter/tp channels, so the expert GEMMs keep their K%16 (fp8/W8A8 staging)
    // contract on the local width. MXFP4 microscale blocks would split mid-block below 32.
    if c.moe && tp > 1 {
        assert_eq!(
            c.moe_inter % (tp * 16),
            0,
            "--tp {tp}: MoE intermediate {} must split into 16-aligned rank slices",
            c.moe_inter
        );
        // The routed prefill library route fuses the combine with the post-FFN norm, which
        // under TP must wait for the cross-rank reduction.
        assert!(
            !emit_config::active().moe_pf_lt,
            "PLOW_EMIT_MOE_PF_LT: the routed MoE library route is single-rank only"
        );
    }
    // GEMV 8-wide load contract (runtime/nvidia/op_gemm.cuh): the decode GEMV family loads the
    // contraction dim (K) in 8-element vectors guarded only by `k < K`, so a K that is not a
    // multiple of 8 over-reads the final vector past the row. Every dim that becomes a GEMV K —
    // hidden (qkv/gate/up/lm_head), intermediate (down), and each head_dim (attn out) — must be
    // 8-aligned. Holds for all supported checkpoints; enforce it so an unaligned dim fails at
    // emit time instead of silently over-reading on device.
    assert_eq!(
        c.hidden % 8,
        0,
        "hidden {} must be a multiple of 8 (GEMV 8-wide load)",
        c.hidden
    );
    assert_eq!(
        c.inter % 8,
        0,
        "intermediate {} must be a multiple of 8 (GEMV 8-wide load)",
        c.inter
    );
    assert_eq!(
        c.hd_slide % 8,
        0,
        "head_dim {} must be a multiple of 8 (GEMV 8-wide load)",
        c.hd_slide
    );
    assert_eq!(
        c.hd_full % 8,
        0,
        "global_head_dim {} must be a multiple of 8 (GEMV 8-wide load)",
        c.hd_full
    );
    let qd_max = (c.heads / tp) * c.hd_slide.max(c.hd_full);
    // kv activation shards use the per-rank LOCAL kv-head count (shared-kv-head replication clamps
    // it to 1 when tp>kvh, so kvh/tp would under-size to 0 at tp=8 on full layers — §3a/§13.2).
    let kd_max =
        (kvh_local(c.kvh_slide, tp, 0) * c.hd_slide).max(kvh_local(c.kvh_full, tp, 0) * c.hd_full);
    let hd_max = c.hd_slide.max(c.hd_full);
    let inter_sh = c.max_inter() / tp; // scratch/activation sized to the widest layer (E2B double-wide)
                                       // lm_head is REPLICATED under TP here, not vocab-sharded. ONE reason is left, and it is
                                       // specific to THIS emitter: Gemma TIES lm_head to embed_tokens, and the emitted lm_head Gemv
                                       // reads `emb` from offset 0 with no per-rank vocab offset, so a vocab shard would make every
                                       // rank argmax the SAME low-vocab slice (silently wrong). Replicating keeps the full-vocab
                                       // argmax correct on every rank (they agree), costs no extra memory (emb is already fully
                                       // resident for the embed lookup), and is one gemv/token.
                                       //
                                       // The OTHER reason this comment used to give — "XArgmaxFin (the cross-rank id-fold) is a stub"
                                       // — is no longer true: `d_xargmax_fin_mega` (runtime/amd/op_collective.h) is implemented and
                                       // GLM-5.2's untied head takes the column-parallel arm under `GLM_SHARD_HEAD=1` for a measured
                                       // -0.26 ms/token, bit-identical (perf-data/glm52-decode-emitter-abs.md §1). Sharding a TIED
                                       // head additionally needs the per-rank vocab offset on the `emb` read.
    let vocab_sh = c.out_vocab();
    assert!(
        c.head_rows == 0 || !c.tied,
        "plow_head_rows needs an untied lm_head of those rows"
    );
    let ac = |b: &mut Builder, n: &str, sz: u64| b.tensor(&format!("act.{n}"), sz);

    // RoPE tables are declared as RECIPES, not expanded bytes: at ctx=131072 the four
    // of them are ~403 MB, which dominated the blob, the load-time H2D, and nothing
    // else. The runtime materialises them from these scalars at bind time; `--no-rope-gen`
    // (Model::bake_gen) puts the bytes back for readers that predate v7.
    let [cs_s, sn_s] = GenTensor::rope_pair(ctx, c.hd_slide, c.theta_slide, 1.0, RopeScale::None);
    let [cs_f, sn_f] =
        GenTensor::rope_pair(ctx, c.hd_full, c.theta_full, c.rope_frac_full, c.rope_scale);

    // MoE row count for buffer sizing: 1 for the decode-only blob (byte-identical to the pre-prefill
    // path), the chunk `rows` when grouped-MoE prefill is enabled. total_pad bounds the token-sorted
    // gathered rows: rows*top_k routed slots + n_exp segments each padded up to the 128-row tile.
    let moe_pf_on = c.moe && moe_pf;
    // BATCH>1 DECODE: the decode MoE scratch is per-ROW ([B][k] table, [B][k][I] mfu,
    // [B][k][H] part, [B][n_exp] scores), so every per-token buffer is sized for B rows too.
    // dbatch==1 leaves every size exactly as it was => byte-identical blob.
    let moe_rows = (if moe_pf_on { rows } else { 1 }).max(dbatch);
    let total_pad = moe_rows * c.top_k + c.n_exp * 128;

    let t = Tn {
        ids: b.tensor("in.ids", ctx as u64 * I32),
        encoder_overlay: if c.encoder_overlay_rows > 0 {
            b.tensor(
                "in.encoder_overlay",
                u64::from(c.encoder_overlay_rows) * u64::from(c.hidden) * F32,
            )
        } else {
            TENSOR_NONE
        },
        encoder_overlay_index: if c.encoder_overlay_rows > 0 {
            b.tensor("in.encoder_overlay_index", ctx as u64 * I32)
        } else {
            TENSOR_NONE
        },
        mm_table: if c.mm_slab_rows > 0 {
            b.tensor(
                plow_asset::multimodal::TABLE_TENSOR,
                u64::from(mm_table_capacity(c)) * 8,
            )
        } else {
            TENSOR_NONE
        },
        mm_slab: if c.mm_slab_rows > 0 {
            b.tensor(
                plow_asset::multimodal::SLAB_TENSOR,
                u64::from(c.mm_slab_rows) * u64::from(c.hidden) * BF16,
            )
        } else {
            TENSOR_NONE
        },
        mm_span: if c.mm_spans {
            b.tensor("act.mm_span", rows as u64 * I32)
        } else {
            TENSOR_NONE
        },
        enc_span: if c.encoder {
            [
                b.tensor("in.enc.span_local", rows as u64 * I32),
                b.tensor("in.enc.span_full", rows as u64 * I32),
            ]
        } else {
            [TENSOR_NONE; 2]
        },
        frame_codes: match &c.frame {
            Some(f) => b.tensor("in.frame_codes", u64::from(ctx * f.codebooks) * I32),
            None => TENSOR_NONE,
        },
        frame_dcodes: match &c.frame {
            Some(f) => b.tensor("in.fish.dcodes", u64::from(dbatch * f.codebooks) * I32),
            None => TENSOR_NONE,
        },
        frame_cb: match &c.frame {
            Some(f) => b.tensor(
                &f.table,
                u64::from(f.codebooks * f.cb_size) * u64::from(c.hidden) * BF16,
            ),
            None => TENSOR_NONE,
        },
        frame_norm: match c.frame.as_ref().and_then(|f| f.norm.as_ref()) {
            Some((w, _)) => b.tensor(w, u64::from(c.hidden) * 4),
            None => TENSOR_NONE,
        },
        pos_base: if c.speech_pos_rows > 0 {
            b.tensor("in.pos_base", dbatch as u64 * I32)
        } else {
            TENSOR_NONE
        },
        speech_pos: if c.speech_pos_rows > 0 {
            b.tensor(
                &format!("{}speech_pos_emb.weight", c.prefix),
                u64::from(c.speech_pos_rows) * u64::from(c.hidden) * BF16,
            )
        } else {
            TENSOR_NONE
        },
        pos: b.tensor("in.pos", ctx as u64 * I32),
        // BATCH>1 (serving pending #4): one KV length per sequence. dbatch==1 => I32, identical.
        kvlen: b.tensor("in.kvlen", dbatch as u64 * I32),
        rowslot: if span_verify_on(fp8_kv) {
            b.tensor("in.rowslot", dbatch as u64 * I32)
        } else {
            TENSOR_NONE
        },
        rowslot_rows: dbatch,
        cos_s: b.tensor_gen("in.cos_slide", cs_s.byte_len(), cs_s),
        sin_s: b.tensor_gen("in.sin_slide", sn_s.byte_len(), sn_s),
        cos_f: b.tensor_gen("in.cos_full", cs_f.byte_len(), cs_f),
        sin_f: b.tensor_gen("in.sin_full", sn_f.byte_len(), sn_f),
        emb: b.tensor(
            &format!("{}embed_tokens.weight", c.prefix),
            (c.vocab * c.hidden) as u64 * BF16,
        ),
        fin: b.tensor(&format!("{}norm.weight", c.prefix), c.hidden as u64 * BF16),
        // Untied lm_head (Llama): a separate top-level "lm_head.weight". Tied models reuse emb.
        head: if c.tied || affine_q4 {
            TENSOR_NONE
        } else {
            b.tensor(
                if c.prefix == "thinker.model." {
                    "thinker.lm_head.weight"
                } else {
                    "lm_head.weight"
                },
                (c.out_vocab() * c.hidden) as u64 * BF16,
            )
        },
        head8: if c.tied && emit_config::active().fp8_head && !mx4_head_on() {
            b.tensor(
                &format!("fp8/{}embed_tokens.weight", c.prefix),
                (c.vocab * c.hidden) as u64,
            )
        } else {
            TENSOR_NONE
        },
        head8s: if c.tied && emit_config::active().fp8_head && !mx4_head_on() {
            b.tensor(
                &format!("fp8/{}embed_tokens.weight_scale", c.prefix),
                c.vocab as u64 * F32,
            )
        } else {
            TENSOR_NONE
        },
        head4: if c.tied && mx4_head_on() {
            b.tensor(
                &format!("mxfp4/{}embed_tokens.weight", c.prefix),
                (c.vocab * c.hidden) as u64 / 2,
            )
        } else {
            TENSOR_NONE
        },
        head4s: if c.tied && mx4_head_on() {
            b.tensor(
                &format!("mxfp4/{}embed_tokens.weight_scale", c.prefix),
                (c.vocab * c.hidden) as u64 / 32,
            )
        } else {
            TENSOR_NONE
        },
        affine_head: if affine_q4 {
            let name = if c.tied {
                format!("{}embed_tokens.weight", c.prefix)
            } else if c.prefix == "thinker.model." {
                "thinker.lm_head.weight".into()
            } else {
                "lm_head.weight".into()
            };
            let numel = c.vocab as u64 * c.hidden as u64;
            [
                b.tensor(&format!("affineq4/{name}"), numel / 2),
                b.tensor(&format!("affineq4/{name}_scale"), numel / 32),
                b.tensor(&format!("affineq4/{name}_bias"), numel / 32),
            ]
        } else {
            [TENSOR_NONE; 3]
        },
        x: ac(b, "x", (rows * c.hidden) as u64 * BF16),
        xr: if nrn_fold {
            ac(b, "xr", (rows * c.hidden) as u64 * BF16)
        } else {
            TENSOR_NONE
        },
        // Sized b × heads u32s — an upper bound on b × n_grp (n_grp = heads/GF), so every
        // (b, head-group) slot the kernel indexes exists whatever GF the hd selects.
        mrgc: if merge_fold {
            ac(b, "mrgc", (dbatch.max(1) * c.heads) as u64 * 4)
        } else {
            TENSOR_NONE
        },
        fa_ws: if emit_config::active().nv_fa_split_prefill
            && emit_config::active().tma_gemm
            && !emit_is_amd()
            && !emit_is_apple()
            && c.tp == 1
            && !fp8_kv
            && matches!(c.hd_full, 256 | 512)
            && matches!(c.hd_slide, 256 | 512)
        {
            let slots = b.n_cu() as u64;
            let hd_max = c.hd_full.max(c.hd_slide) as u64;
            ac(b, "fa_ws", slots * (1 + 128 * 2 + 128 * hd_max) * 4)
        } else {
            TENSOR_NONE
        },
        hn: ac(b, "hn", (rows * c.hidden) as u64 * BF16),
        nfp: if emit_config::active().decode_norm_fold && !emit_is_amd() && !emit_is_apple() {
            ac(b, "nfp", c.hidden as u64 / 8 * 32 * F32)
        } else {
            TENSOR_NONE
        },
        ple_tab: if c.ple > 0 && !partial {
            b.tensor(
                &format!("{}embed_tokens_per_layer.weight", c.prefix),
                (c.vocab as u64) * (c.layers * c.ple) as u64 * BF16,
            )
        } else {
            TENSOR_NONE
        },
        ple_proj: if c.ple > 0 && !partial {
            b.tensor(
                &format!("{}per_layer_model_projection.weight", c.prefix),
                (c.layers * c.ple) as u64 * c.hidden as u64 * BF16,
            )
        } else {
            TENSOR_NONE
        },
        ple_norm: if c.ple > 0 && !partial {
            b.tensor(
                &format!("{}per_layer_projection_norm.weight", c.prefix),
                c.ple as u64 * BF16,
            )
        } else {
            TENSOR_NONE
        },
        ple_raw: if c.ple > 0 {
            ac(b, "ple_raw", (rows * c.layers * c.ple) as u64 * BF16)
        } else {
            TENSOR_NONE
        },
        ple_pp: if c.ple > 0 {
            ac(b, "ple_pp", (rows * c.layers * c.ple) as u64 * BF16)
        } else {
            TENSOR_NONE
        },
        ple: if c.ple > 0 {
            ac(b, "ple", (rows * c.layers * c.ple) as u64 * BF16)
        } else {
            TENSOR_NONE
        },
        ple_g: if ple_split_on(c) {
            ac(b, "ple_g", (rows * c.ple) as u64 * BF16)
        } else {
            TENSOR_NONE
        },
        ple_a: if ple_split_on(c) {
            ac(b, "ple_a", (rows * c.ple) as u64 * BF16)
        } else {
            TENSOR_NONE
        },
        ple_y: if ple_split_on(c) {
            ac(b, "ple_y", (rows * c.hidden) as u64 * BF16)
        } else {
            TENSOR_NONE
        },
        qg: ac(b, "qg", (rows * qd_max) as u64 * BF16),
        kg: ac(b, "kg", (rows * kd_max) as u64 * BF16),
        vg: ac(b, "vg", (rows * kd_max) as u64 * BF16),
        q: ac(b, "q", (rows * qd_max) as u64 * BF16),
        // Sized for whichever phase needs more. Prefill: ctx * heads * ns_pre * hd.
        // Decode: 1 * heads * ns_dec * hd. Prefill wins for any sane ctx.
        // Sized as the MAX of what each phase needs, not as a product of both.
        //
        // It used to be `ctx * heads * ns_pre.max(8) * hd`. The `.max(8)` is there to cover the
        // DECODE program, whose nsplit is ~16 while prefill's is 1 at large T — but decode needs
        // only ONE row (`1 * heads * ns_dec * hd` = about 1 MB), and multiplying that 8x by CTX
        // is a 64 GiB over-allocation at ctx=128k. It is the difference between 239 GiB (does not
        // fit alongside 57 GiB of weights) and 183 GiB (does).
        // Head-split (heads/tp) attention partials.
        opart: ac(
            b,
            "opart",
            (rows.max(64) * (c.heads / tp) * ns_pre * hd_max).max((c.heads / tp) * 64 * hd_max)
                as u64
                * F32,
        ),
        mlpart: ac(
            b,
            "mlpart",
            (rows.max(64) * (c.heads / tp) * ns_pre * 2).max((c.heads / tp) * 64 * 2) as u64 * F32,
        ),
        at: ac(b, "at", (rows * qd_max) as u64 * BF16),
        og: ac(b, "og", (rows * c.hidden) as u64 * BF16),
        gt: ac(b, "gt", (rows * inter_sh) as u64 * BF16),
        ut: ac(b, "ut", (rows * inter_sh) as u64 * BF16),
        fu: ac(b, "fu", (rows * inter_sh) as u64 * BF16),
        dg: ac(b, "dg", (rows * c.hidden) as u64 * BF16),
        // Only the LAST row's logits are ever read in prefill (i4 = a_row0 on the lm_head), so
        // this is 512 KB, not the 2.1 GB a full-T lm_head would need at ctx=4096. Vocab-column-
        // sharded. BATCH>1 decode reads B rows (one per sequence), so *dbatch; dbatch==1 identical.
        logits: ac(b, "logits", (dbatch * vocab_sh) as u64 * BF16),
        enc_out: if c.encoder {
            ac(b, "enc_out", (rows * vocab_sh) as u64 * BF16)
        } else {
            TENSOR_NONE
        },
        // Per-block argmax partials, one packed u64 each. Needs no zeroing between steps:
        // every block writes its own slot unconditionally. BATCH>1: [dbatch][AMAX_BLOCKS].
        // E5 PLOW_FUSE_ARGMAX: the fused lm_head epilogue (GemvArgmax) runs on all n_cu blocks,
        // so it writes n_cu partials — size for max(AMAX_BLOCKS, n_cu). Gated on the flag, so the
        // default blob is byte-identical.
        amax: ac(
            b,
            "amax.part",
            dbatch as u64 * fuse_argmax_parts(b.n_cu()) as u64 * 8,
        ),
        // TP peer-mapped partials (§7a) — only declared under sharding; tp==1 leaves them absent
        // so the tensor table (and the whole blob) stays byte-identical to the pre-TP path.
        og_tp: if tp > 1 {
            ac(b, "og_tp", (rows * c.hidden) as u64 * BF16)
        } else {
            TENSOR_NONE
        },
        dg_tp: if tp > 1 {
            ac(b, "dg_tp", (rows * c.hidden) as u64 * BF16)
        } else {
            TENSOR_NONE
        },
        mg_tp: if tp > 1 && c.moe {
            // Slot 2 keeps the loaders' existing name for it (`act.ug_tp`).
            ac(b, "ug_tp", (rows * c.hidden) as u64 * BF16)
        } else {
            TENSOR_NONE
        },
        // MoE decode scratch (B=1). Only for the 26B-A4B MoE path; TENSOR_NONE otherwise so the
        // dense 12B/31B blob stays byte-identical. Sized by ONE token (decode); mfu/part are [k,·].
        // moe_rows scales the per-token MoE scratch (1 for decode, chunk `rows` for grouped prefill).
        moe_h1: if c.moe {
            ac(b, "moe.h1", (moe_rows * c.hidden) as u64 * BF16)
        } else {
            TENSOR_NONE
        },
        moe_tab: if c.moe {
            ac(b, "moe.table", (moe_rows * c.top_k) as u64 * 8)
        } else {
            TENSOR_NONE
        },
        moe_rscore: if c.moe {
            ac(b, "moe.router_score", (dbatch * c.n_exp) as u64 * F32)
        } else {
            TENSOR_NONE
        },
        moe_xn2: if c.moe {
            ac(b, "moe.xn2", (moe_rows * c.hidden) as u64 * BF16)
        } else {
            TENSOR_NONE
        },
        moe_mfu: if c.moe {
            ac(
                b,
                "moe.mfu",
                (dbatch * c.top_k * (c.moe_inter / c.tp)) as u64 * BF16,
            )
        } else {
            TENSOR_NONE
        },
        moe_part: if c.moe {
            ac(b, "moe.part", (moe_rows * c.top_k * c.hidden) as u64 * F32)
        } else {
            TENSOR_NONE
        },
        moe_sum: if c.moe {
            // Under TP it holds the reduced routed sum of every row.
            let r = if tp > 1 { moe_rows } else { 1 };
            ac(b, "moe.sum", (r * c.hidden) as u64 * BF16)
        } else {
            TENSOR_NONE
        },
        moe_h2: if c.moe {
            ac(b, "moe.h2", c.hidden as u64 * BF16)
        } else {
            TENSOR_NONE
        },
        moe_comb: if c.moe {
            ac(b, "moe.comb", (moe_rows * c.hidden) as u64 * BF16)
        } else {
            TENSOR_NONE
        },
        // Grouped-MoE prefill scratch: declared only when moe && moe_pf. Appended AFTER every existing
        // tensor so the decode-only path's handles (and thus its packet bytes) are unchanged.
        moe_meta: if moe_pf_on {
            ac(b, "moe.meta", (3 * c.n_exp + 2) as u64 * I32)
        } else {
            TENSOR_NONE
        },
        moe_rowtok: if moe_pf_on {
            ac(b, "moe.rowtok", total_pad as u64 * I32)
        } else {
            TENSOR_NONE
        },
        moe_rowpart: if moe_pf_on {
            ac(b, "moe.rowpart", total_pad as u64 * I32)
        } else {
            TENSOR_NONE
        },
        moe_rowgate: if moe_pf_on {
            ac(b, "moe.rowgate", total_pad as u64 * F32)
        } else {
            TENSOR_NONE
        },
        moe_fug: if moe_pf_on {
            ac(
                b,
                "moe.fug",
                (total_pad * (c.moe_inter / c.tp)) as u64 * BF16,
            )
        } else {
            TENSOR_NONE
        },
        moe_fuq: if moe_pf_on && w8a8 {
            // e4m3, 1 byte/elt; also stages the [rows, hidden] xn2 quant, which outgrows the
            // gathered intermediate once TP narrows it.
            ac(
                b,
                "moe.fuq",
                ((total_pad * (c.moe_inter / c.tp)).max(moe_rows * c.hidden)) as u64,
            )
        } else {
            TENSOR_NONE
        },
        moe_fus: if moe_pf_on && w8a8 {
            ac(b, "moe.fus", total_pad as u64 * F32)
        } else {
            TENSOR_NONE
        },
        moe_xas: if moe_pf_on && w8a8 {
            ac(b, "moe.xas", rows as u64 * F32)
        } else {
            TENSOR_NONE
        },
        // T8 w8a8 fp8 activation-quant scratch (uint8 xq [rows*width] + f32 a_scale [rows]). One pair
        // per activation width, reused across all layers. TENSOR_NONE unless w8a8.
        xqh: if w8a8 {
            ac(b, "xqh", (rows * c.hidden) as u64)
        } else {
            TENSOR_NONE
        },
        ash: if w8a8 {
            ac(b, "ash", rows as u64 * F32)
        } else {
            TENSOR_NONE
        },
        xqo: if w8a8 {
            ac(b, "xqo", (rows * qd_max) as u64)
        } else {
            TENSOR_NONE
        },
        aso: if w8a8 {
            ac(b, "aso", rows as u64 * F32)
        } else {
            TENSOR_NONE
        },
        xqi: if w8a8 {
            ac(b, "xqi", (rows * inter_sh) as u64)
        } else {
            TENSOR_NONE
        },
        asi: if w8a8 {
            ac(b, "asi", rows as u64 * F32)
        } else {
            TENSOR_NONE
        },
        pf_sk: if sliding_prefill_scratch(c) {
            ac(
                b,
                "pf.sk",
                (c.kvh_slide * rows * c.hd_slide) as u64,
            )
        } else {
            TENSOR_NONE
        },
        pf_sv: if sliding_prefill_scratch(c) {
            ac(
                b,
                "pf.sv",
                (c.kvh_slide * rows * c.hd_slide) as u64,
            )
        } else {
            TENSOR_NONE
        },
        pf_sks: if sliding_prefill_scratch(c) {
            ac(b, "pf.sks", (c.kvh_slide * rows) as u64 * F32)
        } else {
            TENSOR_NONE
        },
        pf_svs: if sliding_prefill_scratch(c) {
            ac(b, "pf.svs", (c.kvh_slide * rows) as u64 * F32)
        } else {
            TENSOR_NONE
        },
        pf_scratch_rows: if sliding_prefill_scratch(c) { rows } else { 0 },
        kc: Vec::new(),
        vc: Vec::new(),
        kcs: Vec::new(),
        vcs: Vec::new(),
        lw: Vec::new(),
        hnrd: Vec::new(),
        fish: None,
        mtp: None,
        dspark: None,
    };
    let mut t = t;
    for l in 0..c.layers {
        // Block extraction: only in-range layers ALLOCATE per-layer tensors; the
        // rest push TENSOR_NONE so the Tn vectors stay FULL length (emit_phase
        // indexes them by absolute `l`). Full model => in_block always true =>
        // byte-identical allocation.
        let in_block = block.contains(&(l as usize));
        // Per-layer dense-MLP width: E2B doubles it on the trailing KV-shared layers.
        let inter_l = c.inter_for_layer(l as usize) / tp;
        let full = c.is_full[l as usize];
        // MIXED fp8-KV (PLOW_FP8_KV_FULL=1, beat-fp8-mma): e4m3 cache on the hd512 FULL layers
        // only. Sliding rings are window-bounded (tiny), so fp8 buys them nothing; keeping them
        // bf16 keeps their shipped prefill/decode arms byte-identical and lets the fp8 PREFILL
        // object build PIPE=1 (the px4 fp8-mma arm is hd512-only).
        let fp8_kv = fp8_kv && (full || !fp8_kv_full);
        let hd = if full { c.hd_full } else { c.hd_slide };
        let kvh = if full { c.kvh_full } else { c.kvh_slide };
        // KV sharing (E-series): this layer reads the KV cache of `kv_src` and owns no k/v
        // projection, k norm or cache of its own.
        let kv_src = c.kv_source(l as usize);
        let shared = kv_src != l as usize;
        // KV CACHE, HEAD-MAJOR [kv_head][ctx][hd] (see dev_isa.h "THE KV CACHE IS HEAD-MAJOR").
        // Exactly the layout HeadNormRope writes (op_norm.h d_headnorm_rope, out_stride = kvr)
        // and the layout FlashDecode reads with kv_stride — so the cache write is not a separate
        // copy, it IS the norm's store. Head-major makes one head's rows contiguous for the
        // decode read; a byte-repack (token-major, or vLLM-style paging) is a measured null here.
        // Per-layer head split with SHARED-KV-HEAD REPLICATION.
        // Full layers have kvh_full=4 kv-heads: tp<=4 splits cleanly (kvh_local = kvh/tp); at tp=8 a
        // full layer's 4 kv-heads can't split 8 ways, so tp/kvh ranks SHARE (replicate) each kv-head
        // — each such rank owns 1 kv-head (kvh_local=1) plus its heads/tp q-heads. KV storage is then
        // 2x on full layers only (a minority), the design's chosen tradeoff. Sliding layers (16 kv)
        // still split cleanly at tp=8. Requires kvh|tp OR tp|kvh; anything else fails loudly.
        let kvh_local = kvh_local(kvh, tp, l);
        let (kvr, _) = kv_ring_for(c, full, ctx, c.window, write_chunk(c, ctx));
        let qd = (c.heads / tp) * hd; // column-parallel q output shard
        let kd = kvh_local * hd; // column-parallel k/v output shard (KV head-sharded/replicated)
                                 // fp8-KV: the cache is uint8 e4m3 (1 byte/elem, HALF the bf16 footprint) plus a per-row
                                 // f32 scale [kv_head][ctx] (head-major, same RING as the cache). Written by HeadNormRopeFp8,
                                 // read by FlashDecodeFp8 / FlashPrefillFp8. bf16 mode keeps the 2-byte cache and no scales.
        let kv_elt = if fp8_kv { 1 } else { BF16 };
        // BATCH>1 (serving pending #4): the KV cache is BATCH-MAJOR [dbatch][kv_head][ring][hd] —
        // each sequence owns its own ring. d_flash_decode/d_headnorm_rope index it per-batch as
        // ((b*n_kv_head+hkv)*kv_stride+row)*hd, so the per-batch stride is kv_head*ring*hd and the
        // tensor is dbatch* that. dbatch==1 => byte-identical to the single-sequence cache.
        let db = dbatch as u64;
        t.kc.push(if shared {
            t.kc[kv_src]
        } else if in_block {
            b.tensor(
                &format!("kv.{l}.k"),
                db * (kvr * kvh_local * hd) as u64 * kv_elt,
            )
        } else {
            TENSOR_NONE
        });
        t.vc.push(if shared {
            t.vc[kv_src]
        } else if in_block {
            b.tensor(
                &format!("kv.{l}.v"),
                db * (kvr * kvh_local * hd) as u64 * kv_elt,
            )
        } else {
            TENSOR_NONE
        });
        t.kcs.push(if shared {
            t.kcs[kv_src]
        } else if fp8_kv && in_block {
            b.tensor(
                &format!("kv.{l}.k_scale"),
                db * (kvr * kvh_local) as u64 * F32,
            )
        } else {
            TENSOR_NONE
        });
        t.vcs.push(if shared {
            t.vcs[kv_src]
        } else if fp8_kv && in_block {
            b.tensor(
                &format!("kv.{l}.v_scale"),
                db * (kvr * kvh_local) as u64 * F32,
            )
        } else {
            TENSOR_NONE
        });
        let prefix = c.prefix.clone();
        // All per-layer weight declarations funnel through these closures; gating
        // them on `in_block` drops out-of-range layers' weights from the tensor
        // table (the loader binds nothing for them). Full model => always alloc.
        let w = |b: &mut Builder, s: &str, sz: u64| {
            if in_block {
                b.tensor(&format!("{prefix}layers.{l}.{s}"), sz)
            } else {
                TENSOR_NONE
            }
        };
        // T6 L2: in fp8 mode BOTH prefill (GemmFp8) and decode (GemvFp8) consume the fp8 twins, so
        // the bf16 projection weight is DEAD — declaring it still made the loader stream 22 GiB of
        // never-read weight (fp8 pkt was 32.3 GiB = 22.2 bf16 + 10.1 fp8). Elide the bf16 projection
        // in fp8 mode (norms, embedding/lm_head, RoPE stay bf16). Verified: every w.wq..wd reference
        // (fused GemvQkv, bf16 GemmGlu/GemvGlu, bf16 proj arm) is under a `!fp8` guard.
        // MXFP4 dense twins (PLOW_MXFP4=1): `mxfp4/<name>` packed e2m1 (numel/2 bytes) +
        // `mxfp4/<name>_scale` E8M0 (numel/32 bytes) — quantize_mxfp4.py's layout, the GPT-OSS
        // expert byte order. Decode reads them through ops 91/92 and, under PLOW_MX4_PREFILL,
        // prefill reads them through ops 93/96..99/113 — at which point the bf16 projection is
        // dead and is elided exactly as the fp8 axis elides it. With prefill left on bf16 BOTH
        // encodings stay bound, which is how the fp4 twin came to outweigh the bf16 original.
        let mx4 = emit_config::active().mxfp4;
        let mx4_pf = mx4_prefill_on();
        let wproj = |b: &mut Builder, s: &str, sz: u64| {
            if fp8 || mx4_pf || affine_q4 || !in_block {
                TENSOR_NONE
            } else {
                b.tensor(&format!("{prefix}layers.{l}.{s}"), sz)
            }
        };
        // A weight that only some architectures ship: declared only when present, else NONE — so
        // the runtime never tries to bind a tensor the checkpoint does not have.
        let wopt = |b: &mut Builder, present: bool, s: &str, sz: u64| {
            if present && in_block {
                b.tensor(&format!("{prefix}layers.{l}.{s}"), sz)
            } else {
                TENSOR_NONE
            }
        };
        let keqv = full && c.k_eq_v;
        let gemma = c.arch.is_gemma();
        // MoE fused expert weights: declared so the loader binds them by name and the harness
        // derives per-expert ewt bases from their device addresses. Not referenced as op operands
        // (the SM indexes them through the ewt pointer table), so the handles are discarded here.
        let mut ex4 = [TENSOR_NONE; 4];
        if c.moe && in_block {
            assert!(
                !(mx4 && c.tp > 1),
                "MXFP4 experts are not sliced for tensor parallelism"
            );
            let gu_n = (c.n_exp * 2 * (c.moe_inter / c.tp)) as u64;
            let dn_n = (c.n_exp * c.hidden) as u64;
            if mx4 {
                let gu = gu_n * c.hidden as u64;
                let dn = dn_n * (c.moe_inter / c.tp) as u64;
                ex4 = [
                    b.tensor(
                        &format!("mxfp4/{prefix}layers.{l}.experts.gate_up_proj"),
                        gu / 2,
                    ),
                    b.tensor(
                        &format!("mxfp4/{prefix}layers.{l}.experts.gate_up_proj_scale"),
                        gu / 32,
                    ),
                    b.tensor(
                        &format!("mxfp4/{prefix}layers.{l}.experts.down_proj"),
                        dn / 2,
                    ),
                    b.tensor(
                        &format!("mxfp4/{prefix}layers.{l}.experts.down_proj_scale"),
                        dn / 32,
                    ),
                ];
            } else if fp8 {
                b.tensor(
                    &format!("fp8/{prefix}layers.{l}.experts.gate_up_proj"),
                    gu_n * c.hidden as u64,
                );
                b.tensor(
                    &format!("fp8/{prefix}layers.{l}.experts.gate_up_proj_scale"),
                    gu_n * F32,
                );
                b.tensor(
                    &format!("fp8/{prefix}layers.{l}.experts.down_proj"),
                    dn_n * (c.moe_inter / c.tp) as u64,
                );
                b.tensor(
                    &format!("fp8/{prefix}layers.{l}.experts.down_proj_scale"),
                    dn_n * F32,
                );
            } else {
                w(b, "experts.gate_up_proj", gu_n * c.hidden as u64 * BF16);
                w(
                    b,
                    "experts.down_proj",
                    dn_n * (c.moe_inter / c.tp) as u64 * BF16,
                );
            }
        }
        // FP8 decode twin of a projection: the quantized weight (1 byte/elt) under an "fp8/" name
        // the loader routes to the fp8 checkpoint, plus its per-output-channel f32 dequant scale
        // ("<name>_scale", [out]). `out` is the row count of the [out,in] weight = numel/in.
        let w8 = |b: &mut Builder, s: &str, numel: u64| -> u32 {
            if affine_q4 && in_block {
                b.tensor(&format!("affineq4/{prefix}layers.{l}.{s}"), numel / 2)
            } else if fp8 && in_block {
                b.tensor(&format!("fp8/{prefix}layers.{l}.{s}"), numel)
            } else if mx4 && in_block {
                b.tensor(&format!("mxfp4/{prefix}layers.{l}.{s}"), numel / 2)
            } else {
                TENSOR_NONE
            }
        };
        // Scale twin: fp8 = f32 per output channel; mxfp4 = one E8M0 byte per 32 K per row.
        let sc = |b: &mut Builder, s: &str, out: u64, numel: u64| -> u32 {
            if affine_q4 && in_block {
                b.tensor(
                    &format!("affineq4/{prefix}layers.{l}.{s}_scale"),
                    numel / 32,
                )
            } else if fp8 && in_block {
                b.tensor(&format!("fp8/{prefix}layers.{l}.{s}_scale"), out * F32)
            } else if mx4 && in_block {
                b.tensor(&format!("mxfp4/{prefix}layers.{l}.{s}_scale"), numel / 32)
            } else {
                TENSOR_NONE
            }
        };
        let bias = |b: &mut Builder, s: &str, numel: u64| -> u32 {
            if affine_q4 && in_block {
                b.tensor(&format!("affineq4/{prefix}layers.{l}.{s}_bias"), numel / 32)
            } else {
                TENSOR_NONE
            }
        };
        t.lw.push(LW {
            bq: bias(b, "self_attn.q_proj.weight", qd as u64 * c.hidden as u64),
            bk: bias(b, "self_attn.k_proj.weight", kd as u64 * c.hidden as u64),
            bv: bias(b, "self_attn.v_proj.weight", kd as u64 * c.hidden as u64),
            bo: bias(b, "self_attn.o_proj.weight", c.hidden as u64 * qd as u64),
            bg: bias(b, "mlp.gate_proj.weight", inter_l as u64 * c.hidden as u64),
            bu: bias(b, "mlp.up_proj.weight", inter_l as u64 * c.hidden as u64),
            bd: bias(b, "mlp.down_proj.weight", c.hidden as u64 * inter_l as u64),
            wq: wproj(b, "self_attn.q_proj.weight", (qd * c.hidden) as u64 * BF16),
            wk: if shared {
                TENSOR_NONE
            } else {
                wproj(b, "self_attn.k_proj.weight", (kd * c.hidden) as u64 * BF16)
            },
            // Gemma full layers have NO v_proj: V is the raw k_proj output (k_eq_v). Llama/Qwen
            // always have a real v_proj. (fp8 mode elides the bf16 twin like the other projections.)
            wv: wopt(
                b,
                !keqv && !fp8 && !mx4_pf && !affine_q4 && !shared,
                "self_attn.v_proj.weight",
                (kd * c.hidden) as u64 * BF16,
            ),
            wo: wproj(b, "self_attn.o_proj.weight", (c.hidden * qd) as u64 * BF16),
            wg: wproj(
                b,
                "mlp.gate_proj.weight",
                (inter_l * c.hidden) as u64 * BF16,
            ),
            wu: wproj(b, "mlp.up_proj.weight", (inter_l * c.hidden) as u64 * BF16),
            wd: wproj(
                b,
                "mlp.down_proj.weight",
                (c.hidden * inter_l) as u64 * BF16,
            ),
            // fp8 twins (numel bytes) + scales ([out] f32). k_eq_v layers have no v_proj to quantize.
            // Dims use the TP-sharded shard extents (qd/kd/inter_l); at tp==1 these equal the full
            // extents, so the single-GPU fp8 pkt is unaffected by the TP structure.
            wq8: w8(b, "self_attn.q_proj.weight", (qd * c.hidden) as u64),
            wk8: if shared {
                TENSOR_NONE
            } else {
                w8(b, "self_attn.k_proj.weight", (kd * c.hidden) as u64)
            },
            wv8: if keqv || shared {
                TENSOR_NONE
            } else {
                w8(b, "self_attn.v_proj.weight", (kd * c.hidden) as u64)
            },
            wo8: w8(b, "self_attn.o_proj.weight", (c.hidden * qd) as u64),
            wg8: w8(b, "mlp.gate_proj.weight", (inter_l * c.hidden) as u64),
            wu8: w8(b, "mlp.up_proj.weight", (inter_l * c.hidden) as u64),
            wd8: w8(b, "mlp.down_proj.weight", (c.hidden * inter_l) as u64),
            sq: sc(
                b,
                "self_attn.q_proj.weight",
                qd as u64,
                (qd * c.hidden) as u64,
            ),
            sk: if shared {
                TENSOR_NONE
            } else {
                sc(
                    b,
                    "self_attn.k_proj.weight",
                    kd as u64,
                    (kd * c.hidden) as u64,
                )
            },
            sv: if keqv || shared {
                TENSOR_NONE
            } else {
                sc(
                    b,
                    "self_attn.v_proj.weight",
                    kd as u64,
                    (kd * c.hidden) as u64,
                )
            },
            so: sc(
                b,
                "self_attn.o_proj.weight",
                c.hidden as u64,
                (c.hidden * qd) as u64,
            ),
            sg: sc(
                b,
                "mlp.gate_proj.weight",
                inter_l as u64,
                (inter_l * c.hidden) as u64,
            ),
            su: sc(
                b,
                "mlp.up_proj.weight",
                inter_l as u64,
                (inter_l * c.hidden) as u64,
            ),
            sd: sc(
                b,
                "mlp.down_proj.weight",
                c.hidden as u64,
                (c.hidden * inter_l) as u64,
            ),
            g_in: w(b, "input_layernorm.weight", c.hidden as u64 * BF16),
            g_pa: w(b, "post_attention_layernorm.weight", c.hidden as u64 * BF16),
            // Gemma's sandwich has two extra norms; Llama/Qwen do not.
            g_pf: wopt(
                b,
                gemma,
                "pre_feedforward_layernorm.weight",
                c.hidden as u64 * BF16,
            ),
            g_po: wopt(
                b,
                gemma,
                "post_feedforward_layernorm.weight",
                c.hidden as u64 * BF16,
            ),
            qn: wopt(
                b,
                c.has_qk_norm,
                "self_attn.q_norm.weight",
                hd as u64 * BF16,
            ),
            kn: wopt(
                b,
                c.has_qk_norm && !shared,
                "self_attn.k_norm.weight",
                hd as u64 * BF16,
            ),
            plg: wopt(
                b,
                c.ple > 0,
                "per_layer_input_gate.weight",
                (c.ple * c.hidden) as u64 * BF16,
            ),
            plp: wopt(
                b,
                c.ple > 0,
                "per_layer_projection.weight",
                (c.hidden * c.ple) as u64 * BF16,
            ),
            g_pl: wopt(
                b,
                c.ple > 0,
                "post_per_layer_input_norm.weight",
                c.hidden as u64 * BF16,
            ),
            // MoE (26B-A4B): router + FUSED 3D expert weights + the 3 extra sandwich norms. The
            // ewt pointer table is NOT a checkpoint tensor — it is a Persistent buffer the harness/
            // loader fills with per-expert bases derived from the two fused tensors' devp bases.
            rproj: wopt(
                b,
                c.moe,
                "router.proj.weight",
                (c.n_exp * c.hidden) as u64 * BF16,
            ),
            rscale: wopt(b, c.moe, "router.scale", c.hidden as u64 * BF16),
            rpes: wopt(b, c.moe, "router.per_expert_scale", c.n_exp as u64 * BF16),
            g_pf1: wopt(
                b,
                c.moe,
                "post_feedforward_layernorm_1.weight",
                c.hidden as u64 * BF16,
            ),
            g_pf2: wopt(
                b,
                c.moe,
                "post_feedforward_layernorm_2.weight",
                c.hidden as u64 * BF16,
            ),
            g_pre2: wopt(
                b,
                c.moe,
                "pre_feedforward_layernorm_2.weight",
                c.hidden as u64 * BF16,
            ),
            ewt: if c.moe && in_block && !mx4 {
                b.tensor(&format!("moe.ewt.{l}"), (c.n_exp * 2) as u64 * 8)
            } else {
                TENSOR_NONE
            },
            est: if c.moe && fp8 && in_block {
                b.tensor(&format!("moe.est.{l}"), (c.n_exp * 2) as u64 * 8)
            } else {
                TENSOR_NONE
            },
            egu8: ex4[0],
            egus: ex4[1],
            edn8: ex4[2],
            edns: ex4[3],
        });
    }
    if c.frame
        .as_ref()
        .and_then(|f| f.depth.as_ref())
        .is_some_and(|d| d.maya2.is_none())
    {
        t.fish = Some(fish_depth::declare(b, c, dbatch));
    }
    if dspark::enabled() {
        let src = (0..c.layers as usize)
            .rev()
            .find(|&l| c.is_full[l] && !c.kv_is_shared(l))
            .expect("DSpark context: the target has no full layer");
        let kv_src = [t.kc[src], t.vc[src], t.kcs[src], t.vcs[src]];
        t.dspark = Some(dspark::declare(
            b,
            c,
            rows.max(dbatch),
            fp8,
            w8a8,
            fp8_kv,
            kv_src,
            t.rowslot != TENSOR_NONE,
        ));
    } else if emit_config::active().emit_spec {
        t.mtp = Some(mtp::declare(b, c, dbatch, t.rowslot != TENSOR_NONE));
    }
    if emit_config::active().decode_hnr_fold.unwrap_or(0) > 0 && !emit_is_amd() && !emit_is_apple()
    {
        for l in 0..c.layers as usize {
            let (cs, sn) = if c.is_full[l] {
                (t.cos_f, t.sin_f)
            } else {
                (t.cos_s, t.sin_s)
            };
            let w = &t.lw[l];
            let words = [
                t.qg,
                t.kg,
                t.vg,
                w.qn,
                w.kn,
                cs,
                sn,
                t.pos,
                c.eps.to_bits(),
                u32::from(!c.has_qk_norm),
                u32::from(!c.has_v_norm),
            ];
            let desc = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            t.hnrd
                .push(b.tensor_init(&format!("in.hnr_fold.desc.{l}"), desc));
        }
    }
    t
}

/// KV-SPLIT HEURISTIC denominator: how many query rows the emitter *charges* to one flash work
/// item when sizing `nsplit`. NOT the kernel's tile height — see [`FLASH_Q_TILE_ROWS`], which is
/// half this. Left at 256 deliberately: `nsplit` here and the `Opart`/`mlpart` capacity in
/// `max_splits` are derived from the SAME number, so they cannot disagree with each other, and
/// changing it repartitions every prefill program (a measurement, not a correctness fix).
pub(super) const Q_TILE_ROWS: u32 = 8 * 32;

/// `nsplit` for a dense-GQA `FlashPrefill` packet, and whether the flash writes its own bf16
/// epilogue instead of leaving a `FlashMerge` to combine partials.
///
/// Extracted from `emit_phase` so the unified token-batch route's precondition is a TEST rather
/// than a device trap. That route (`plans/unified-token-batch.md` §8 Phase 2,
/// `docs/arch/17-unified-token-batch.md (Part II)`) schedules attention as one flat work list
/// over every span's query tiles, and that schedule is bit-identical to an isolated per-request
/// run only while the KV partition does not move with a span boundary — i.e. only at
/// `nsplit == 1`. `runtime/amd/interp.hip` traps a `FlashPrefill` packet with `i7 != 1` rather
/// than silently re-approximating, so an emitter change that reintroduced a split under packing
/// would turn every packed prefill into a hard stop. `packing_pins_an_unsplit_fused_flash`
/// catches that here instead.
///
/// When `nsplit == 1` there is nothing for `d_flash_merge` to combine: flash_prefill normalizes
/// in its own epilogue and writes the final bf16 straight to `n.at`, and the merge op is not
/// emitted at all. Prefill-only — decode always keeps `ns > 1`.
pub(super) fn dense_flash_split(
    gemv_family: bool,
    packed_prefill: bool,
    n_cu: u32,
    heads: u32,
    t: u32,
) -> (u32, bool) {
    let ns = if gemv_family {
        n_cu.div_ceil(heads).max(1)
    } else if packed_prefill {
        // Request packing must not change the softmax reduction with the bucket.
        1
    } else {
        // `PLOW_DENSE_PF_NS` CAPS this, it does not replace it: a cap can only ever remove
        // splits the heuristic asked for, so a value above the heuristic cannot over-split a
        // bucket past the `Opart`/`mlpart` capacity `max_splits` sized from the same formula.
        let heuristic = dense_pf_splits(n_cu, heads, t);
        match emit_config::active().dense_pf_ns {
            Some(cap) => heuristic.min(cap.max(1)),
            None => heuristic,
        }
    };
    (ns, !gemv_family && ns == 1)
}

/// The dense prefill split heuristic, raised to `PLOW_DENSE_PF_NS_MIN`. A floor of 2 keeps a
/// FLASH_MERGE in every bucket, which the CPU runtime's packed prefill needs: it splits the KV at
/// absolute positions into the merge's partials, whatever the bucket's own count. `max_splits`
/// sizes `Opart`/`mlpart` from this same function.
pub(super) fn dense_pf_splits(n_cu: u32, heads: u32, t: u32) -> u32 {
    n_cu.div_ceil((t.div_ceil(Q_TILE_ROWS) * heads).max(1))
        .max(emit_config::active().dense_pf_ns_min.unwrap_or(1))
        .max(1)
}

/// The q-tile height `d_flash_prefill` ACTUALLY uses: `PLOW_WAVES * FA_BQ`, with `PLOW_WAVES = 4`.
///
/// `FlashPrefill` is wave-class 4 (`Builder::wave_class` in `crates/packet/src/devbuild.rs`), so
/// it executes in the object built with `-DPLOW_WG_WAVES=4` (`scripts/build_gfx950.sh`), and
/// `runtime/amd/op_attention.h:49` says it in as many words — *"query rows per wave; 4 waves =>
/// 128-row q-tile"*. `runtime/amd/op_attention.h:221` then tiles with `PLOW_WAVES * FA_BQ`.
///
/// This — not [`Q_TILE_ROWS`] — is the number [`flash_merge_map`] must use to decide which flash
/// work item wrote a given query row. Charging 256 there attributes every row in `[128, 256)` of a
/// tile to the wrong q-tile, which puts the wrong producer slices in the merge's [`Dep::Fine`]
/// wait set: the merge is then gated on a flash workgroup that did not write its `(o, m, l)`
/// partials and ungated on the one that did. That is a silent wrong token, not a crash.
///
/// It is INERT for every head count shipped today (8/16/32/64) because `heads * nsplit` divides
/// `nblk_f`, so the producer indices alias mod `nblk_f` and the union comes out complete anyway —
/// the map is byte-identical at 256 and 128 for those shapes. It is NOT inert for a head count
/// that does not divide 256: at `heads = 40, t = 256` half the producer edges go missing.
pub(super) const FLASH_Q_TILE_ROWS: u32 = 4 * 32;

/// The GEMM arena the DECODE OBJECT will actually have, in halves, for the part being emitted for.
///
/// # This constant was the CDNA4 one on every part, and on gfx942 that is a silent-corruption bug
///
/// `gemv_qkv_rows` / `gemv_glu_rows` read `x` ONLY through LDS — `op_gemm.h` says so outright
/// ("x is ALWAYS staged in LDS here: plowc emits this op only when M*K fits GM_LDS_HALVES") — so
/// the emitter picking those fused opcodes is a PROMISE that `M*K` fits. On gfx942 it did not:
///
/// | part | decode tile | buffers | arena (halves) |
/// |---|---|--:|--:|
/// | gfx950 / sm_120 | 256x256x64 | 2 | 73,728 |
/// | gfx942, `scripts/build_gfx942.sh` default | 192x256x32 | 1 | 17,920 |
/// | gfx942, `PLOW_OCC4=1` (the SHIPPED decode profile) | 128x256x32 | 1 | **15,360** |
///
/// So an emitter believing 73,728 fuses up to `M*K = 73728`, and at Gemma-4-12B's `hidden = 3840`
/// that is every batch up to 19 — while the object it runs on holds four rows. Rows past the
/// arena are written past the end of `plow_smem`. Measured on this box: a `PLOW_DECODE_BATCH=16`
/// blob takes `HSA_STATUS_ERROR_EXCEPTION` at three concurrent requests on the occ4 objects, and
/// produces fluent-but-wrong text on the wider default tile. It is the same bug §6g-BATCH found
/// at `hidden = 5376` on gfx950 (slots 13/14/15 fluent-but-WRONG), with the gfx942 arena.
///
/// **gfx942 takes the OCC4 value, not the default tile's**, and deliberately: the object profile
/// is chosen when the OBJECTS are built (`PLOW_OCC4=1`, which is the shipped gfx942 decode
/// recipe), long after the blob is emitted, so the emitter cannot know which it will meet. The
/// smaller of the two is the only value that is right for both.
///
/// Every gfx950 and NVIDIA emit is UNCHANGED. So is every gfx942 emit at `PLOW_DECODE_BATCH=1`,
/// because `1 * hidden` fits both arenas for every model in the tree — which is why this went
/// unnoticed: batched decode had only ever been serve-gated on gfx950.
///
/// The table itself now lives in `hwspec::IsaLevel::geometry` — the fix above was a local
/// `match` here, which removes THIS bug and not its class. See [`arch_geometry`].
pub(crate) fn gm_lds_halves() -> u64 {
    arch_geometry().decode_arena_halves()
}

/// The device geometry of the part being emitted for. `hwspec` owns the table and
/// `crates/hwspec/tests/device_header_agreement.rs` holds it against `op_gemm.h` and the build
/// scripts, so this file no longer carries a second copy to go stale.
///
/// The AMD emitters only ever run with a CDNA target set ([`amd_target::active`] falls back to
/// MI350X), so the panic is unreachable rather than defensive.
pub(crate) fn arch_geometry() -> hwspec::ArchGeometry {
    let isa = amd_target::active().1;
    isa.geometry()
        .unwrap_or_else(|| panic!("no ArchGeometry for {}", isa.arch_flag()))
}

/// `PLOW_GEMV_MAXM` from `runtime/amd/op_gemm.h` — the widest row bucket the GEMV path has a
/// compiled arm for. Mirrored, not read: it is a static assert over there
/// (`PLOW_SASSERT(PLOW_GEMV_MM <= PLOW_GEMV_MAXM, ...)`) and a build-script clamp here.
pub(super) const GEMV_MAXM: u32 = 16;

/// `RN_REG` and `PLOW_THREADS` from `runtime/amd/amd_common.h`. Their product is the widest row
/// `d_rmsnorm` reduces on its register (`fits`) path, and therefore the widest row the fused-norm
/// GEMV ([`k3::fuse_norm_gemv`], `norm == 2`) may take: the fused arm is bit-exact only because it
/// walks the row with the SAME per-thread element map, which exists only on that path.
/// `GV_NORM_SCRATCH` from `op_gemm.h` — halves the fused-norm GEMV reserves at the TOP of the
/// arena for its cross-wave reduction, kept off the staged row (`plow_smem` is a union, so the
/// interpreter's `part` and `gm` are one buffer).
pub(crate) const GV_NORM_SCRATCH: u64 = 16;

pub(crate) const RN_REG: u32 = 16;
pub(crate) const PLOW_THREADS: u32 = 512;

/// The compiled GEMV row bucket (`PLOW_GEMV_MM`) the decode object will be built at.
///
/// Mirrors `scripts/build_gfx950.sh`: `next_pow2(PLOW_DECODE_BATCH)`, clamped to
/// [`GEMV_MAXM`], with an explicit `PLOW_GEMV_MM` override taking precedence. The override is
/// what makes an object NARROWER than the program it serves expressible at all, and that
/// combination is the whole subject of the design notes.
pub(super) fn gemv_row_bucket(t: u32) -> u32 {
    if let Some(v) = emit_config::active().gemv_mm {
        return v.clamp(1, GEMV_MAXM);
    }
    let mut p = 1u32;
    while p < t.max(1) {
        p *= 2;
    }
    p.min(GEMV_MAXM)
}

/// Rows a fused AMD decode GEMV stages in LDS at once — the quantity the fusion gate must bound.
///
/// # This is the §6g-WALK companion change, and without it the walk buys nothing
///
/// `gemv_qkv_rows` and `gemv_glu_rows` read `x` only through LDS — `op_gemm.h` says so
/// outright ("x is ALWAYS staged in LDS here: plowc emits this op only when M*K fits
/// GM_LDS_HALVES") — so the emitter must not choose the fused opcode unless the staged rows
/// fit. It gated on `t * hidden`, and at `t = 16, hidden = 5376` that is `86016 > 73728`, so
/// exactly 13 of 16 rows fit. That mis-gate is the third silent-corruption bug of the
/// campaign (§6g-BATCH: slots 13/14/15 fluent-but-WRONG), and the fix at the time was to
/// switch the fusion OFF at t=16 rather than to make it fit.
///
/// `PLOW_GEMV_WALK` (`op_gemm.h`, default 0) moves the staging INSIDE the row loop, so the
/// bound becomes `min(MM, M) * K` — **independent of M**. That is what this function
/// expresses, and it is still the right bound.
///
/// # THE PREDICTION THIS COMMENT CARRIED IS FALSIFIED — measured 2026-09-08, gfx942
///
/// It said: *"at MM=8 serving t=16, B=16 should recover from 142.4 toward 202.3, because the
/// walk restores both fusions. If it does not, the LDS/fusion explanation is wrong."* Both
/// halves failed, and the fusion half could never have held ON THIS PART.
///
/// **73,728 is gfx950's arena, not gfx942's.** [`dec_stage_halves`] reads `hwspec`'s gfx942
/// `decode_gemm_tile` — **15,360** halves. At `hidden = 5376` that admits t=2 and refuses
/// t=3, so the 4 and 8 rungs already shipping have no `fuse_qkv` and no `glu_fused` either,
/// and `min(MM, t) * 5376 > 15360` for every MM the walk can be built at. Measured: a
/// Gemma-4-31B B=16 blob emitted with `PLOW_GEMV_WALK=1` is BYTE-IDENTICAL to one emitted
/// without it on gfx942. The walk is an OBJECT change here and nothing else.
///
/// **And the walk costs throughput rather than recovering it.** `amd-bench --batched`,
/// n_cu 304, blob and object matched at each width, ctx 1024:
///
/// | blob | object | tok/s |
/// |---|---|--:|
/// | B=8  | MM=8, walk off  | 130.7 |
/// | B=16 | MM=16, walk off | **163.3** |
/// | B=16 | MM=8, walk on   | 143.8 |
/// | B=32 | MM=16, walk on  | 174.4 |
/// | B=32 | MM=8, walk on   | 153.5 |
///
/// Each halving of MM doubles the weight passes and costs ~12%, at B=16 and B=32 alike —
/// exactly the cost model `op_gemm.h` states, and no fusion term is needed to explain any of
/// it. The 202.3/142.4 pair itself does not reproduce: B=16 is a 25% WIN over B=8 here, and
/// the most likely reason the old pair looked otherwise is that it predates the
/// [`gm_lds_halves`] fix, so its B=8 blob fused (wrongly) and its B=16 blob did not.
///
/// What the walk IS worth is capacity: one MM=8 walking object serves B=16, B=24 and B=32
/// with a byte-identical `interp_decode.elf`, and it is the cheapest object in the set
/// (322 ISA scratch ops against MM=8/walk-off's 537 and MM=16's 777). Fewer registers buy
/// nothing on a step that is bandwidth-bound on 57 GiB of weights.
/// See docs/amd/gemma4-31b-mi300x.md, "Decode concurrency 16 and 32".
///
/// **Byte-identical when the walk is off, and byte-identical when it is on with no
/// `PLOW_GEMV_MM` override**, because then `gemv_row_bucket(t) >= t` and the `min` is `t`.
/// The gate only moves for the build that was built to move it.
pub(super) fn gemv_staged_rows(t: u32) -> u32 {
    if emit_config::active().gemv_walk {
        t.min(gemv_row_bucket(t))
    } else {
        t
    }
}

/// Whether the fused QKV/GLU input representation fits the backend body.
///
/// AMD's fused bodies stage every active row in LDS and therefore need the arena bound above.
/// NVIDIA's batched bodies use `gemv_walk` over global activation rows; only their separate M=1
/// overload stages one row in shared memory. Applying the AMD bound to CUDA made Gemma-4-31B's
/// B16 rung drop both fusions and invalidated the otherwise uniform decode-object ladder.
pub(super) fn gemv_fused_input_fits(amd: bool, t: u32, hidden: u32) -> bool {
    let staged_rows = if amd {
        gemv_staged_rows(t)
    } else if t <= 1 {
        t
    } else {
        return true;
    };
    staged_rows as u64 * hidden as u64 <= dec_stage_halves()
}

/// The decode object's GEMV staging arena, in halves.
///
/// [`gm_lds_halves`] reads `hwspec`'s `decode_gemm_tile`, which on gfx942 is the `PLOW_OCC4` /
/// `PLOW_DEC_SQUEEZE` re-cut (15,360 halves) and NOT what a default `build_gfx942.sh` decode
/// object is built at (192x256x64 -> 32,256). `PLOW_DEC_STAGE_HALVES` states the object's real
/// arena; the runtime refuses the pairing if the object turns out to be smaller, so an
/// overstated value cannot corrupt — see `EmitConfig::dec_stage_halves`.
pub(crate) fn dec_stage_halves() -> u64 {
    emit_config::active()
        .dec_stage_halves
        .map_or_else(gm_lds_halves, u64::from)
}

/// Largest prefill chunk. Mirrors `PLOW_MAX_CHUNK` in `dev_isa.h`.
///
/// The widest rung ([`rung_cap`]: `PLOW_MAX_CHUNK`, or [`ALWAYS_RUNG`] above it) is the largest
/// row count any single program processes, so it sizes every ACTIVATION tensor (they hold the
/// current chunk, not the context -- only the KV cache spans the context).
pub(super) const MAX_CHUNK_MAX: u32 = 16384;

/// Largest chunk the defaults pick (the runtime's `PLOW_MAX_CHUNK`); 16384 is explicit-only.
pub(super) const DEFAULT_CHUNK_MAX: u32 = 8192;

/// Smallest chunk the window-derived default will pick (the bucket ladder's floor).
pub(super) const MAX_CHUNK_MIN: u32 = 128;

/// Prefill rung every packet ships once its context reaches it, whatever `PLOW_MAX_CHUNK` says.
/// `PLOW_MAX_CHUNK` still sets the default per-request rows (and with them the sliding ring); a
/// wider launch packs several requests, or one uncapped request whose ring then holds it.
pub(crate) const ALWAYS_RUNG: u32 = 8192;

/// `ladder` plus [`ALWAYS_RUNG`] when the context reaches it, ascending and deduplicated.
pub(crate) fn with_always_rung(mut ladder: Vec<u32>, ctx: u32) -> Vec<u32> {
    if ctx >= ALWAYS_RUNG && !ladder.contains(&ALWAYS_RUNG) {
        ladder.push(ALWAYS_RUNG);
        ladder.sort_unstable();
    }
    ladder
}

/// Widest shipped-ladder rung: `PLOW_MAX_CHUNK`, raised to [`ALWAYS_RUNG`] when ctx reaches it.
pub(super) fn rung_cap(window: u32, ctx: u32) -> u32 {
    let cap = ctx.min(max_chunk(window));
    if ctx >= ALWAYS_RUNG {
        cap.max(ALWAYS_RUNG)
    } else {
        cap
    }
}

/// Default prefill chunk **derived from the model**, not a constant.
///
/// The chunk sizes the sliding-layer KV ring (`ring = next_pow2(window + chunk - 1)`), so on a
/// windowed model an oversized chunk inflates the ring for no benefit: Gemma-4 (window 1024)
/// rang 16384 rows at the old flat 8192 default purely because of the chunk. Picking the chunk
/// from the window puts the ring at `2 * next_pow2(window)` — the smallest it can be without
/// violating the `ring >= window + chunk - 1` invariant.
///
/// MEASURED (Gemma-4-12B, window 1024, RTX 5090, fp8 weights+KV, B=8, ctx 8192):
///
/// | chunk | KV cache  | activations | 4096-tok-prompt prefill run |
/// |-------|-----------|-------------|-----------------------------|
/// | 8192  | 10.66 GiB | 1.84 GiB    | 16.13 s                     |
/// | 1024  |  3.04 GiB | 0.30 GiB    | 16.45 s                     |
///
/// 3.5x less KV and 6x less activation for 2% on a deliberately prefill-dominated shape
/// (4096 in / 32 out), which is the worst case since it is what pays the extra launches.
///
/// **`window == 0` (all-global, e.g. Llama-style) keeps [`DEFAULT_CHUNK_MAX`].** `kv_ring`
/// returns `(ctx, MASK_NONE)` for full-attention layers, so the chunk does not size their cache
/// at all — lowering it there would buy no KV and only cost prefill launches. This is why the
/// default is a function of the model rather than the flat 1024 that Gemma alone would suggest.
pub(super) fn default_chunk(window: u32) -> u32 {
    if window == 0 {
        DEFAULT_CHUNK_MAX
    } else {
        window
            .next_power_of_two()
            .clamp(MAX_CHUNK_MIN, DEFAULT_CHUNK_MAX)
    }
}

/// Default rows per request per launch for this compile; the ladder still reaches
/// [`ALWAYS_RUNG`] (see [`rung_cap`]). `PLOW_MAX_CHUNK` lowers it to buy back
/// sliding-layer KV: the ring is sized `window + chunk - 1` (see [`kv_ring_rows`]), so on a
/// model whose window is far below the chunk it is the CHUNK that sets the ring, not the
/// model. Gemma-4 (window 1024) at the 8192 default rings 16384 rows = 320 KiB/token * 16384
/// = 5.0 GiB/seq; chunk 1024 rings 2048 and costs 0.625 GiB/seq — 8x, for more prefill
/// launches on long prompts. Once ctx reaches [`ALWAYS_RUNG`] that buyback needs
/// `PLOW_MAX_REQUEST_CHUNK` (or staging): uncapped, one request may fill the widest rung, so the
/// ring holds it ([`write_chunk`]).
///
/// Must be a power of two and no larger than [`MAX_CHUNK_MAX`] (the bucket ladder tops out
/// there). Unset = [`default_chunk`] for this model's window; pass `PLOW_MAX_CHUNK=8192` to
/// reproduce the blob this emitter produced before the default became window-derived.
pub(super) fn max_chunk(window: u32) -> u32 {
    let v = emit_config::active()
        .max_chunk
        .unwrap_or_else(|| default_chunk(window));
    assert!(
        v.is_power_of_two() && v <= MAX_CHUNK_MAX,
        "PLOW_MAX_CHUNK {v} must be a power of two <= {MAX_CHUNK_MAX}"
    );
    v
}

/// Whether this compile emits sliding prefill K/V into a layer-shared transient FP8-KV scratch
/// buffer (`PLOW_SLIDING_PREFILL_SCRATCH`), eliminating staging while shrinking persistent
/// sliding rings to `(window + 40).next_multiple_of(align)` (1088 for window 1024, align 64).
pub(super) fn sliding_prefill_scratch(c: &Cfg) -> bool {
    let ecfg = emit_config::active();
    if !ecfg.sliding_prefill_scratch {
        return false;
    }
    assert!(
        c.window > 0
            && ecfg.fp8_kv
            && !ecfg.fp8_kv_full
            && ecfg.packed_prefill_metadata_on()
            && !emit_is_amd()
            && c.kv_shared == 0
            && !c.encoder
            && c.tp == 1
            && c.is_full.iter().any(|&f| !f),
        "PLOW_SLIDING_PREFILL_SCRATCH requires a TP=1 NVIDIA packed FP8-KV sliding-window packet \
         without KV sharing"
    );
    assert!(
        ecfg.stage_rows.is_none_or(|r| r == 0),
        "PLOW_SLIDING_PREFILL_SCRATCH is mutually exclusive with PLOW_STAGE_ROWS"
    );
    true
}

/// Rows one request writes to a sliding ring per staged write, when the packed prefill stages
/// its sliding layers (`PLOW_STAGE_ROWS`; unset = the window-derived default chunk whenever the
/// request chunk exceeds it, `0` = never). The ring is sized against this instead of the request
/// chunk: window 1024 at request chunk 4096 rings 2048 rows, not 8192.
pub(super) fn stage_rows(c: &Cfg) -> Option<u32> {
    if sliding_prefill_scratch(c) {
        return None;
    }
    let ecfg = emit_config::active();
    let request = request_chunk(c.window);
    let eligible = c.window > 0
        && ecfg.max_request_chunk.is_some()
        && ecfg.packed_prefill_metadata_on()
        && !emit_is_amd()
        && c.kv_shared == 0;
    match ecfg.stage_rows {
        Some(0) => None,
        Some(rows) => {
            assert!(
                eligible && rows <= request,
                "PLOW_STAGE_ROWS {rows} needs a packed sliding-window packet without KV sharing \
                 and PLOW_MAX_REQUEST_CHUNK >= it"
            );
            (rows < request).then_some(rows)
        }
        None => {
            let auto = default_chunk(c.window);
            (eligible && request > auto).then_some(auto)
        }
    }
}

/// Rows one request writes to a sliding ring per launch (or per stage): what the ring holds.
/// Without `PLOW_MAX_REQUEST_CHUNK` the runtime lets one request fill the widest rung.
/// Under `PLOW_SLIDING_PREFILL_SCRATCH`, the ring is only written by the post-attention tail
/// commit, so prefill writes 1 row worth of ring pressure (`kv_ring_rows_for` reserves 40 rows
/// of slack past `window` for prefix alignment and speculative decode).
pub(super) fn write_chunk(c: &Cfg, ctx: u32) -> u32 {
    if sliding_prefill_scratch(c) {
        return 1;
    }
    stage_rows(c).unwrap_or_else(|| {
        if emit_config::active().max_request_chunk.is_some() {
            request_chunk(c.window)
        } else {
            rung_cap(c.window, ctx)
        }
    })
}

pub(super) fn request_chunk(window: u32) -> u32 {
    let aggregate = max_chunk(window);
    let rows = emit_config::active().max_request_chunk.unwrap_or(aggregate);
    // Not necessarily a power of two: the ring rounds `window + rows - 1` up itself, and the
    // bucket-ladder check below requires the cap to be a prefill rung (e.g. 4224, the rung that
    // takes a 4096-token prompt plus BOS in one launch, rings the same 8192 rows as 4096).
    assert!(
        rows > 0 && rows <= aggregate,
        "PLOW_MAX_REQUEST_CHUNK must be in 1..=PLOW_MAX_CHUNK"
    );
    rows
}

/// SLIDING-WINDOW KV RING. Mirrors `PLOW_KV_RING` / `PLOW_KV_MASK_NONE` in `dev_isa.h`.
///
/// Rows a sliding layer's ring needs for a `(window, chunk)` pair, from the dev_isa.h
/// invariant `ring >= window + chunk - 1`, rounded up to a power of two (the kernels index
/// `row & (ring-1)`). The kernel reads the mask per op out of the packet, so the ring size is
/// DATA, not a kernel constant — shrinking it here needs no cubin rebuild.
///
/// `window 1024 + chunk 8192` -> 16384, the historical `KV_RING`, so the default is
/// byte-identical. Every window <= 8193 lands on 16384 at the default chunk.
pub(super) fn kv_ring_rows(window: u32, chunk: u32) -> u32 {
    (window + chunk - 1).next_power_of_two()
}

/// Sliding ring rows for `c`, honoring `PLOW_SLIDING_PREFILL_SCRATCH` and `PLOW_KV_RING_ALIGN`.
/// Reserves at least 40 rows of slack past `window` (32-token prefix alignment + `k_max = 7` spec).
pub(super) fn kv_ring_rows_for(c: &Cfg, window: u32, chunk: u32) -> u32 {
    let scratch = sliding_prefill_scratch(c);
    if scratch || emit_config::active().kv_ring_align.is_some() {
        let align = emit_config::active().kv_ring_align.unwrap_or(64);
        assert!(
            align >= 64 && align % 64 == 0,
            "PLOW_KV_RING_ALIGN {align} must be a non-zero multiple of 64"
        );
        assert!(
            !emit_is_amd(),
            "PLOW_KV_RING_ALIGN is NVIDIA-only (AMD kernels require power-of-two sliding rings)"
        );
        assert!(
            scratch || stage_rows(c).is_some(),
            "PLOW_KV_RING_ALIGN requires PLOW_SLIDING_PREFILL_SCRATCH or staged packed prefill"
        );
        return (window + chunk - 1)
            .max(window + 32 + plow_asset::live_kv::SLIDING_SCRATCH_MIN_SLACK)
            .next_multiple_of(align);
    }
    kv_ring_rows(window, chunk)
}

/// The `PLOW_PF_LADDER_APPEND` rungs this compile admits.
///
/// A rung may exceed MAX_CHUNK when the sliding KV ring ALREADY holds it. The ring is
/// `next_pow2(window + chunk - 1)`, so it usually has slack: window 1024, chunk 4096 rings 8192
/// rows and a 4224 rung needs 5247. MAX_CHUNK must stay a power of two, and the next one would
/// double every slot's sliding KV just to admit 128 more rows. A staged or scratch-prefill packet
/// decouples the ring from the launch width, so any rung <= ctx fits.
pub(super) fn appended_rungs(c: &Cfg, ctx: u32) -> Vec<u32> {
    let window = c.window;
    let cap = rung_cap(window, ctx);
    let ring = kv_ring_rows_for(c, window, write_chunk(c, ctx));
    let staged = stage_rows(c);
    let scratch = sliding_prefill_scratch(c);
    emit_config::active()
        .pf_ladder_append
        .as_deref()
        .map(|s| {
            s.split(',')
                .filter_map(|x| x.trim().parse::<u32>().ok())
                .filter(|&x| {
                    x <= cap
                        || (window > 0
                            && x <= ctx
                            && (scratch || window + staged.unwrap_or(x) - 1 <= ring))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Rows every chunk-sized activation must hold: the WIDEST prefill rung, which an appended rung
/// can push past MAX_CHUNK. Sizing these from MAX_CHUNK alone lets a 4224-row launch overrun
/// tensors built for 4096 — the packed-prefill extent check is what caught it.
pub(super) fn chunk_rows(c: &Cfg, ctx: u32) -> u32 {
    appended_rungs(c, ctx)
        .into_iter()
        .fold(rung_cap(c.window, ctx), u32::max)
}
pub(super) const KV_MASK_NONE: u32 = 0xFFFF_FFFF;

/// How many rows a layer's KV cache actually needs, and the mask its row index is ANDed with.
///
/// A sliding layer never looks back further than `window`, so it needs a RING rather than the
/// full context — at ctx=128k that is 100 GiB of never-read cache. A full-attention layer keeps
/// a linear cache and gets `0xFFFFFFFF`, so the AND in the kernels is a no-op there.
///
/// The ring must be at least `window + max_chunk - 1`: a prefill chunk's queries span
/// `[c0, c0+C)` and between them read `[c0-window+1, c0+C-1]`, and the chunk writes all C of its
/// rows before flash reads any of them. See `PLOW_KV_RING` in dev_isa.h. It is a power of two so
/// the kernels can AND rather than divide.
pub(super) fn kv_ring(full: bool, ctx: u32, window: u32, chunk: u32) -> (u32, u32) {
    kv_ring_with_rows(full, ctx, window, chunk, kv_ring_rows(window, chunk))
}

pub(super) fn kv_ring_for(
    c: &Cfg,
    full: bool,
    ctx: u32,
    window: u32,
    chunk: u32,
) -> (u32, u32) {
    let rows = if full {
        ctx
    } else {
        kv_ring_rows_for(c, window, chunk)
    };
    kv_ring_with_rows(full, ctx, window, chunk, rows)
}

fn kv_ring_with_rows(full: bool, ctx: u32, window: u32, chunk: u32, ring_rows: u32) -> (u32, u32) {
    if full {
        (ctx, KV_MASK_NONE)
    } else {
        let r = ctx.min(ring_rows);
        assert!(
            plow_asset::live_kv::valid_sliding_stride(r),
            "kv_ring size {r} (ctx {ctx}) must be a power of two or multiple of 64"
        );
        // The wrap invariant binds ONLY when the ring is shorter than the context. At r == ctx
        // no position is ever reused (`row % ctx == row` for row < ctx), so the cache is
        // linear-equivalent and `window + chunk - 1` is vacuous — which is why a small-ctx
        // build is safe despite r < window + chunk - 1.
        assert!(
            r == ctx || r >= window + chunk - 1,
            "sliding ring {r} < window {window} + chunk {chunk} - 1 (ctx {ctx}): a chunk's rows \
             would wrap onto their own history — a silent wrong answer, not a crash"
        );
        (r, r - 1)
    }
}

/// This rank's local KV-head count under TP with SHARED-KV-HEAD REPLICATION.
/// Two regimes, both keep every rank's q-heads mapped to a kv-head it owns:
///   - `tp <= kvh_g` (clean split): each rank owns `kvh_g/tp` distinct kv-heads.
///   - `tp  > kvh_g` (replication): `tp/kvh_g` ranks share (replicate) one kv-head; each owns 1.
/// Anything else (neither divides) is unsupported and fails loudly rather than shard silently wrong.
pub(super) fn kvh_local(kvh_g: u32, tp: u32, l: u32) -> u32 {
    if tp <= kvh_g {
        assert_eq!(
            kvh_g % tp,
            0,
            "--tp {tp} must divide layer {l}'s kv-heads {kvh_g} (§3a/§13.2)"
        );
        kvh_g / tp
    } else {
        assert_eq!(
            tp % kvh_g,
            0,
            "--tp {tp} must be a multiple of layer {l}'s kv-heads {kvh_g} for shared-kv-head \
             replication (§3a/§13.2)"
        );
        1
    }
}

/// Which `d_gemv` workgroups produce output columns `[c0, c1)`?
///
/// Requires `GV_BLOCKED=1` in `op_gemm.h`, where workgroup `s` owns the contiguous run
/// `[s*per, s*per+per)`, `per = ceil(N/nblk)`. Under the DEFAULT interleaved assignment this
/// function would be a lie: a workgroup's columns are `[8s, 8s+8) (mod nblk*8)`, scattered
/// across all of N, so 256 consecutive columns touch EVERY workgroup and the answer is always
/// "all of them" (measured: 128 of 128).
pub(super) fn gemv_wgs_for_cols(n: u32, nblk: u32, c0: u32, c1: u32) -> Vec<u32> {
    let per = n.div_ceil(nblk);
    (c0 / per..=(c1 - 1) / per).filter(|&w| w < nblk).collect()
}

/// The work items (`token * nhead + head`) that `headnorm_rope` workgroup `j` runs.
///
/// `d_headnorm_rope` walks `for (w = slice*PLOW_WAVES + wave; w < total; w += nblk*PLOW_WAVES)`,
/// so workgroup `j` owns the items whose wave slot lands in `[8j, 8j+8)`.
pub(super) fn headnorm_items(nblk: u32, total: u32, j: u32) -> Vec<u32> {
    (0..total)
        .filter(|&w| (w % (nblk * WAVES)) / WAVES == j)
        .collect()
}

/// The headnorm workgroup that produces item `w`.
pub(super) fn headnorm_wg_of(nblk: u32, w: u32) -> u32 {
    (w % (nblk * WAVES)) / WAVES
}

pub(super) const WAVES: u32 = 8; // PLOW_WAVES

// `moe_down_fine_map` lived here: a GLU→Down fine dependency map that would have let a Down
// block wait only on the GLU blocks producing the slots it reads. It had no caller and had not
// had one for some time — the emitters use `Dep::Coarse` throughout, on the argument recorded
// in `devbuild.rs` (via `lean-plow/Plow/CounterGranularity.lean`'s `collapse`): where the work
// is UNIFORM across each stage's slices, the fine schedule's makespan is provably identical to
// the coarse one. Every MoE expert slice is identical, so the map bought nothing it could not
// already prove. Removed rather than left compiling as documentation of an unused idea.

/// The flash → merge edge is SPARSE, and today it is gated as if it were dense.
///
/// `flash_*` splits its work into `q_tiles * n_head * nsplit` items, item
/// `w = (qt * n_head + h) * nsplit + sp`, run by workgroup `w % nblk_f` (the kernels walk
/// `for (w = slice; w < n_work; w += nblk)`). `flash_merge` splits into `n_bh = n_batch *
/// n_head` items, item `w = b * n_head + h`, run by workgroup `w % nblk_m`. Merge item
/// `(b, h)` folds the `nsplit` partials of that same `(b, h)` and touches nothing else.
///
/// So a merge workgroup needs a handful of flash slices — at Gemma-31B decode, **8 of 256**.
/// Coarse counters make it wait for all 256, and the trace says that wait costs 0.83 ms of a
/// 16.9 ms token: the gate opens on the slowest CU, and 256 CUs doing this work spread over
/// 9.6-16.6 us.
///
/// `rows_per_item` is how many query rows one flash work item covers: [`FLASH_Q_TILE_ROWS`] in
/// prefill (flash tiles the q axis) and 1 in decode (there is one query row). It MUST be the
/// kernel's tile height, not the `nsplit` heuristic's [`Q_TILE_ROWS`] — see the former's docs for
/// what a mismatch costs.
///
/// D-SPLIT. `d_flash_merge` decomposes into `(b, h, d-chunk)` with
/// `dsplit = ceil(nblk_m / n_bh)`, item `w = (b*n_head + h)*dsplit + dp`. `dsplit` is DERIVED
/// from the workgroup count on both sides — here and in the kernel — precisely so the two cannot
/// drift: widening the merge's CU list is the only input. At `nblk_m <= n_bh` this is `dsplit==1`
/// and the map is identical to the pre-split one. The producer set of a merge item does not
/// depend on `dp` (every D-chunk of a `(b,h)` reads the same `nsplit` flash slices), so widening
/// adds no edges — it only spreads the same edges over more consumers.
pub(super) fn flash_merge_map(
    n_bh: u32,
    nsplit: u32,
    rows_per_item: u32,
    n_head: u32,
    nblk_f: u32,
    nblk_m: u32,
) -> Vec<Vec<u32>> {
    let dsplit = nblk_m.div_ceil(n_bh.max(1)).max(1);
    (0..nblk_m)
        .map(|j| {
            let mut s: Vec<u32> = (0..n_bh * dsplit)
                .filter(|w| w % nblk_m == j) // the merge items THIS workgroup runs
                .flat_map(|w| {
                    let hb = w / dsplit; // the (b, h) this D-chunk belongs to
                    let (b, h) = (hb / n_head, hb % n_head);
                    let qt = b / rows_per_item; // which flash q-tile covers this row
                    (0..nsplit).map(move |sp| ((qt * n_head + h) * nsplit + sp) % nblk_f)
                })
                .collect();
            s.sort_unstable();
            s.dedup();
            s
        })
        .collect()
}

/// Emit the layer all-reduce for a row-parallel producer (o_proj/down), all-reduce #1/#2.
/// PREFILL uses the TWO-SHOT (reduce-scatter + all-gather): the [T,hidden] partial is
/// bandwidth-bound, so ~N/2× less fabric than the one-shot. DECODE
/// keeps the one-shot — its tiny [1,hidden] message is latency-bound, so a single sync wins.
/// Two-shot consumes TWO xctr gate ids (reduce-scatter + all-gather rendezvous); one-shot
/// consumes one. `slot` is the byte offset of this collective's partial slot (0 or slot_b).
/// Result is BIT-IDENTICAL across the two variants (same f32-acc, r=0..N−1 order).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_xreduce(
    b: &mut Builder,
    xgate: &mut u32,
    decode: bool,
    xr_cus: &[u32],
    dep: u32,
    out: u32,
    xr_elems: u32,
    tp: u32,
    slot: u32,
) -> u32 {
    emit_xreduce_gather(
        b,
        xgate,
        decode,
        xr_cus,
        &[dep],
        out,
        xr_elems,
        tp,
        slot,
        None,
    )
}

/// The routed-expert half of a tensor-parallel Gemma MoE layer after its down GEMM. Each rank
/// holds `part[rows][k][H]` over its slice of the expert intermediate, so the sum over the k
/// selected experts is a partial: sum it into the rank's third peer slot (bf16), all-reduce it
/// into `moe_sum`, then `moe_comb = h1 + RMSNorm(moe_sum, g_pf2)` — the reduction must precede
/// the norm, which is nonlinear. Replaces the fused combine+norm packet at tp == 1.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_moe_tp_reduce(
    b: &mut Builder,
    xgate: &mut u32,
    decode: bool,
    xr_cus: &[u32],
    deps: &[u32],
    n: &Tn,
    g_pf2: u32,
    t: u32,
    c: &Cfg,
    tp: u32,
    slot_b: u32,
) -> u32 {
    let elems = t * c.hidden;
    let cus: Vec<u32> = (0..elems.div_ceil(4096).clamp(1, b.n_cu())).collect();
    let c_sum = b.emit(DevOp::MoeCombinePf, cus, deps, |d| {
        d.t[0] = n.mg_tp;
        d.t[3] = n.moe_part;
        d.i[0] = c.hidden;
        d.i[1] = c.top_k;
        d.i[2] = t;
    });
    let c_red = emit_xreduce(
        b,
        xgate,
        decode,
        xr_cus,
        c_sum,
        n.moe_sum,
        elems,
        tp,
        2 * slot_b,
    );
    let rows: Vec<u32> = (0..t.min(b.n_cu()).max(1)).collect();
    b.emit(DevOp::NormResidual, rows, &[c_red], |d| {
        d.t[0] = n.moe_comb;
        d.t[1] = n.moe_h1;
        d.t[2] = n.moe_sum;
        d.t[3] = g_pf2;
        d.i[0] = t;
        d.i[1] = c.hidden;
        d.f[0] = c.eps;
        d.f[1] = 1.0;
    })
}

/// [`emit_xreduce`] for the decode one-shot with the K3 latent `MoeCombine` folded into the
/// publish (lever L4, `PLOW_XR_COMBINE_FOLD`): the packet depends on the DOWN producers directly,
/// carries the `[k, elems]` f32 slot partials in `t1` and `k` in `i7`, and the tagged publish
/// sums them in the combine's fixed slot order before writing the words. Same gate and sizing
/// rules as the plain one-shot; `d_xreduce_tag_publish_combine` in `op_collective.h`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_xreduce_combine_fold(
    b: &mut Builder,
    xgate: &mut u32,
    xr_cus: &[u32],
    deps: &[u32],
    out: u32,
    xr_elems: u32,
    tp: u32,
    slot: u32,
    part: u32,
    k: u32,
    shared: u32,
) -> u32 {
    assert!(k > 0, "combine fold needs at least one routed slot");
    let need = (xr_elems.div_ceil(512).max(1) as usize).min(xr_cus.len());
    let xr_cus = &xr_cus[..need];
    let gate = *xgate;
    *xgate += 1;
    b.emit(DevOp::XReduce, xr_cus.to_vec(), deps, |d| {
        d.t[0] = out;
        d.t[1] = part;
        d.t[6] = shared;
        d.i[0] = xr_elems;
        d.i[1] = tp;
        d.i[2] = slot;
        d.i[3] = gate;
        d.i[7] = k;
    })
}

/// ONE BAND of a row-banded prefill TP seam: a two-shot all-reduce over `elems` elements of
/// the partial, at byte offset `slot` in the peer window and element offset `e0` into `out`.
///
/// This is what lets a collective take advantage of plow's counter design instead of
/// waiting on the whole tensor: the emitter splits the producer into K row-band packets
/// (the tiled GEMMs carry `a_row0`/`c_row0`, MoeCombinePf carries `t_row0` — all pure
/// pointer arithmetic) and each band's two-shot deps ONLY on its own band's producer, with
/// its OWN gate pair. Band 0's fabric transfer then runs while bands 1..K-1 still compute —
/// the TP data movement pipelines ahead of the compute instead of behind it. Disjoint rows,
/// same tiles, same per-element sum order: BIT-IDENTICAL to the unbanded emit.
///
/// Why not `Dep::Fine` on one unsplit producer: the tiled GEMM's workgroups claim tiles
/// round-robin across the whole M range, so every band would depend on nearly every
/// producer slice — the same collapse the M0 census measured. Splitting the PACKET is what
/// makes the edge genuinely band-structured.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_xreduce_twoshot_band(
    b: &mut Builder,
    xgate: &mut u32,
    xr_cus: &[u32],
    deps: &[u32],
    out: u32,
    elems: u32,
    tp: u32,
    slot: u32,
    e0: u32,
    // Fused-residual operands `(resid, out2)` — see the kernel's fused-residual note: the
    // all-gather writes `out2 = bf16(resid + reduced)` and the trailing Residual packet is
    // not emitted at all. Bit-identical to d_residual at scale=1.
    res: Option<(u32, u32)>,
) -> u32 {
    // Same saturation rule as emit_xreduce_gather: never more workgroups than elements/512.
    let need = (elems.div_ceil(512).max(1) as usize).min(xr_cus.len());
    let xr_cus = &xr_cus[..need];
    let gate_rs = *xgate;
    *xgate += 1;
    let gate_ag = *xgate;
    *xgate += 1;
    b.emit(DevOp::XReduceTwoShot, xr_cus.to_vec(), deps, |d| {
        d.t[0] = out;
        if let Some((r, o2)) = res {
            d.t[1] = r;
            d.t[2] = o2;
        }
        d.i[0] = elems;
        d.i[1] = tp;
        d.i[2] = slot; // the REGION base (0 or slot_b) — never band-advanced: the loader
                       // infers the blob's slot_bytes as the smallest nonzero i2 (asset/devblob.rs), so a
                       // band offset here would inflate it and shift the second partial's
                       // binding. The dispatch derives the band's window offset from e0.
        d.i[3] = gate_rs;
        d.i[4] = gate_ag;
        d.i[5] = e0; // this band's element offset into `out` AND (×2 B) into the window
    })
}

/// Reduce-scatter ONLY (sequence-parallel seam, [`DevOp::XReduceScatter`]): rendezvous, then
/// this rank's owned row band of the `[elems]` partial at byte offset `slot` is reduced in
/// place into its own peer slot. `slot_tensor` is that slot's handle, so the band consumers
/// that read it as a rank-relative view depend on this packet. `gather = (gslot, gcols)` folds
/// the column-parallel partial for the owned rows (rounded-then-added, as the two-shot's AG).
/// `copy` is a LOCAL band tensor the owned band is also stored to — for a reader that outlives
/// the slot's next writer (a snapshot layer's restarted prefix). One xctr gate. Bit-identical
/// to the two-shot's phase 1 (same body).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_xreduce_scatter(
    b: &mut Builder,
    xgate: &mut u32,
    xr_cus: &[u32],
    deps: &[u32],
    slot_tensor: u32,
    elems: u32,
    tp: u32,
    slot: u32,
    gather: Option<(u32, u32)>,
    copy: Option<u32>,
) -> u32 {
    // Phase 1 saturates at `elems / tp / 512` workgroups.
    let need = ((elems / tp.max(1)).div_ceil(512).max(1) as usize).min(xr_cus.len());
    let xr_cus = &xr_cus[..need];
    let gate_rs = *xgate;
    *xgate += 1;
    b.emit(DevOp::XReduceScatter, xr_cus.to_vec(), deps, |d| {
        d.t[0] = slot_tensor;
        d.t[1] = copy.unwrap_or(packet::dev::TENSOR_NONE);
        d.i[0] = elems;
        d.i[1] = tp;
        d.i[2] = slot;
        d.i[3] = gate_rs;
        if let Some((gslot, gcols)) = gather {
            d.i[6] = gslot;
            d.i[7] = gcols;
        }
    })
}

/// All-gather ONLY ([`DevOp::XAllGather`]) of up to three row-banded arrays under one
/// rendezvous: `pairs = (dst full tensor, elems, src slot byte offset)`. Every rank's band of
/// each array was written into the peer slot by earlier packets (the `deps`); slice `s` of each
/// is copied from peer `s`. One xctr gate.
pub(crate) fn emit_xall_gather(
    b: &mut Builder,
    xgate: &mut u32,
    xr_cus: &[u32],
    deps: &[u32],
    pairs: &[(u32, u32, u32)],
    tp: u32,
) -> u32 {
    assert!(
        !pairs.is_empty() && pairs.len() <= 3,
        "XAllGather carries 1..3 arrays"
    );
    let total: u32 = pairs.iter().map(|p| p.1).sum();
    let need = (total.div_ceil(512).max(1) as usize).min(xr_cus.len());
    let xr_cus = &xr_cus[..need];
    let gate = *xgate;
    *xgate += 1;
    b.emit(DevOp::XAllGather, xr_cus.to_vec(), deps, |d| {
        for (k, &(dst, n, src_slot)) in pairs.iter().enumerate() {
            d.t[k] = dst;
            d.i[k] = n;
            d.i[5 + k] = src_slot;
        }
        d.i[3] = gate;
        d.i[4] = tp;
    })
}

/// Row-split sparse attention's cross-GPU head/row transpose ([`DevOp::XAllToAllHeads`],
/// `reports/rowsplit-attention-design.md` §3.1 steps 2 and 4). `dir=0` (Q form) moves this
/// rank's own `[T][nh_l][d]` peer-visible source to a LOCAL `[rpr][nh_total][d]` `dst`; `dir=1`
/// (O form) moves the reverse, `[rpr][nh_total][d]` back to `[T][nh_l][d]`. The source was
/// written into this rank's own peer slot at `slot_bytes` by an earlier packet (the `deps`).
/// One xctr gate, one-workgroup rendezvous. TP8 only.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_xalltoall_heads(
    b: &mut Builder,
    xgate: &mut u32,
    xr_cus: &[u32],
    deps: &[u32],
    dst: u32,
    rpr: u32,
    nh_l: u32,
    d: u32,
    nh_total: u32,
    tp: u32,
    slot_bytes: u32,
    dir: u32,
    heads_per_group: u32,
) -> u32 {
    assert_eq!(
        nh_total,
        nh_l * tp,
        "XAllToAllHeads: nh_total must be nh_l * tp"
    );
    assert!(dir <= 1, "XAllToAllHeads: dir must be 0 (Q) or 1 (O)");
    assert!(
        heads_per_group > 0 && heads_per_group % nh_l == 0 && nh_total % heads_per_group == 0,
        "XAllToAllHeads: heads_per_group must divide nh_total and be a multiple of nh_l"
    );
    let elems = rpr * nh_total * d;
    let need = (elems.div_ceil(512).max(1) as usize).min(xr_cus.len());
    let xr_cus = &xr_cus[..need];
    let gate = *xgate;
    *xgate += 1;
    b.emit(DevOp::XAllToAllHeads, xr_cus.to_vec(), deps, |inst| {
        inst.t[0] = dst;
        inst.i[0] = rpr;
        inst.i[1] = nh_l;
        inst.i[2] = d;
        inst.i[3] = nh_total;
        inst.i[4] = gate;
        inst.i[5] = tp;
        inst.i[6] = slot_bytes;
        inst.i[7] = dir;
        inst.j[0] = heads_per_group;
    })
}

/// [`emit_xreduce`], plus an ALL-GATHER of a column-parallel partial folded into the same
/// packet: `out = sum_r reduced_r + concat_r gathered_r`.
///
/// `gather` is `(slot byte offset, per-rank column count, out row width)`. See
/// [`packet::dev::DevOp::XReduce`] for why the two collectives are one packet — the two
/// partials are ADDED, so the gather is one extra bf16 load per element on a rendezvous
/// that already happened, rather than its own packet (~5.3 us) and its own rendezvous.
///
/// A large prefill gather may opt into the two-shot path. Its all-gather already visits every
/// final element, so it can add the owner-derived second partial there without another packet
/// or rendezvous. The shape gate requires a complete column partition (`row_w = tp*gcols`).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_xreduce_gather(
    b: &mut Builder,
    xgate: &mut u32,
    decode: bool,
    xr_cus: &[u32],
    deps: &[u32],
    out: u32,
    xr_elems: u32,
    tp: u32,
    slot: u32,
    gather: Option<(u32, u32, u32)>,
) -> u32 {
    // SIZE THE COLLECTIVE TO ITS ACTUAL WORK. `d_xreduce` gives each thread ONE element
    // (`base = slice*512 + threadIdx.x`, `step = nblk*512`), so a reduction of `xr_elems`
    // saturates at `ceil(xr_elems/512)` workgroups and every workgroup past that does
    // literally nothing — while still polling the packet's SYSTEM-scope arrival counter and
    // taking a SYSTEM-scope acquire (a full L1/L2 invalidate across all 8 XCDs).
    //
    // MEASURED, GLM-5.2 TP4 decode, ctx 1024, interleaved control: `xr_elems` = 6144 needs 12
    // workgroups and the GLM emitter was handing it 256. 244 of 256 workgroups did zero
    // arithmetic in each of the 156 collectives and burned 1.78 ms/CU/token doing it; a token
    // paid 156 x 256 = 39,936 system-scope L2 invalidates to reduce 6144 elements.
    // 28.964 -> 27.041 ms/token, -1.82 (-6.3%), token-identical over 24 generated ids, interleaved
    // controls at 28.964 / 28.639. A flat PLOW_XR_CUS=32 -- the dense emitter's old default --
    // gets only -1.54 on its own interleaved control, because 32 is itself 2.7x wider than this
    // reduction can use. Sizing beats a constant.
    // (perf-data/glm52-gate-stall-attribution.md)
    //
    // This is a pure NARROWING of whatever the caller already allowed, so it can only remove
    // idle participants: `PLOW_XR_CUS` still caps, prefill's t*hidden still asks for the whole
    // machine and still gets it, and the reduction is BIT-IDENTICAL either way — each element's
    // sum runs over the same N peer slots in the same order, only the element->workgroup
    // partition changes.
    //
    // `ceil(xr_elems/512)` is the saturation point of BOTH bodies: the one-shot grid-strides the
    // full `n` by `nblk*PLOW_THREADS`, and the two-shot's all-gather does the same (its
    // reduce-scatter phase saturates even earlier, at `n/nranks`), so this never over-narrows.
    let mut need = (xr_elems.div_ceil(512).max(1) as usize).min(xr_cus.len());
    // PLOW_XR_DEC_CUS: at a batched decode rung the one-shot saturates at rows*hidden/512
    // workgroups (240 at rows 20, hidden 6144), every one of which polls the arrival gate
    // and takes a system-scope acquire; a cap trades that for a per-thread element loop.
    // Decode only — the prefill two-shot has its own width story (`xr_cus_capped`).
    if decode {
        if let Some(k) = emit_config::active().xr_dec_cus {
            need = need.min(k.max(1) as usize);
        }
    }
    let xr_cus = &xr_cus[..need];
    let xr2_gather = !decode
        && emit_config::active().xr2_gather
        && gather.is_some_and(|(_, gcols, row_w)| row_w == tp.saturating_mul(gcols));
    if decode || (gather.is_some() && !xr2_gather) {
        let gate = *xgate;
        *xgate += 1;
        let (gslot, gcols, row_w) = gather.unwrap_or((0, 0, 0));
        b.emit(DevOp::XReduce, xr_cus.to_vec(), deps, |d| {
            d.t[0] = out; // reduced [1,hidden] result (local)
            d.i[0] = xr_elems; // elements to reduce (decode: hidden)
            d.i[1] = tp; // n_gpu
            d.i[2] = slot; // partial slot byte offset (§7a)
            d.i[3] = gate; // xctr gate id (unique per collective)
            d.i[4] = gslot; // folded all-gather: its partial slot byte offset
            d.i[5] = gcols; // columns per rank (0 = no gather)
            d.i[6] = row_w; // `out`'s full row width, for the [T, row_w] case
        })
    } else {
        let gate_rs = *xgate;
        *xgate += 1;
        let gate_ag = *xgate;
        *xgate += 1;
        b.emit(DevOp::XReduceTwoShot, xr_cus.to_vec(), deps, |d| {
            d.t[0] = out; // reduced [t,hidden] result (local)
            d.i[0] = xr_elems; // elements to reduce (t*hidden)
            d.i[1] = tp; // n_gpu
            d.i[2] = slot; // partial slot byte offset (§7a)
            d.i[3] = gate_rs; // reduce-scatter rendezvous gate id
            d.i[4] = gate_ag; // all-gather rendezvous gate id
            if let Some((gslot, gcols, _)) = gather {
                d.i[6] = gslot; // folded all-gather partial slot
                d.i[7] = gcols; // columns per rank; row width = n_gpu*gcols
            }
        })
    }
}
