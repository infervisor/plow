use super::*;

/// Per-layer GLM weights. Derived (absorbed / rope-folded) tensors are bf16 and named under a
/// `.derived.` segment the host weight-prep writes; the block-fp8 projections, router, and experts
/// keep their checkpoint names. `TENSOR_NONE` for the sub-block a layer does not have (dense vs MoE).
pub(super) struct GlmLW {
    // MXFP4 (w4a16) E8M0 scale rows for the matmul weights below — one byte per 32 K-elements,
    // row stride K/32. TENSOR_NONE on the bf16 and block-fp8 arms, which have no such tensor: bf16
    // needs no scale and block-fp8 keeps its own [N/128][K/128] f32 grid under the checkpoint's
    // `weight_scale_inv` name. Norms and the router bias are NOT here — they are not matmul weights
    // and stay bf16/f32 under every encoding, exactly as they do in every fp4 checkpoint.
    pub(super) qad_s: u32,
    pub(super) qkva: u32,
    pub(super) qkva_s: u32,
    /// `PLOW_GLM_PF_QKVA_GROUP`: `[q_a | kv_a_latent]` bf16 rows (loader-stacked), NoPE only.
    pub(super) qkva_cat: u32,
    pub(super) qb: u32,
    pub(super) qb_s: u32,
    pub(super) wk: u32,
    pub(super) wk_s: u32,
    pub(super) wv: u32,
    pub(super) wv_s: u32,
    pub(super) kvb: u32, // kv_b_proj block-FP8 [nh_l*(DN+VD), DK] (PLOW_GLM_MLA_MHA)
    pub(super) kvb_s: u32,
    pub(super) wqa_s: u32,
    pub(super) wqr_s: u32,
    pub(super) ckvd_s: u32,
    pub(super) krotd_s: u32,
    pub(super) wo_s: u32,
    pub(super) shg_s: u32,
    pub(super) shu_s: u32,
    pub(super) shd_s: u32,
    // MLA attention (bf16 norms + derived absorbed/rope-folded weights).
    pub(super) gin: u32,   // input_layernorm
    pub(super) qad: u32,   // q_a_proj (H->QL)
    pub(super) gqa: u32,   // q_a_layernorm
    pub(super) wqa: u32,   // DERIVED absorbed q_nope   [NH*DK, QL]
    pub(super) wqr: u32, // DERIVED RAW q_rope down (q_b_rope, NOT folded) [NH*DR, QL]; RoPE applied dynamically
    pub(super) ckvd: u32, // DERIVED kv_a latent down    [DK, H]
    pub(super) gkva: u32, // kv_a_layernorm
    pub(super) krotd: u32, // DERIVED RAW k_rope down (kv_a rope slice, NOT folded) [DR, H]; RoPE applied dynamically
    pub(super) wuv: u32,   // DERIVED absorbed value       [NH*DK, VD]
    // ROW-SPLIT arm only (`PLOW_GLM_ROWSPLIT_ATTN`): the SAME derived checkpoint tensor as
    // `wuv`, requested at its FULL (un-sharded, all `nh` heads) size instead of this rank's
    // `nh_l` shard — see `glm_rowsplit_attn_eligible`. TENSOR_NONE unless the knob is on and
    // this layer reaches the sparse prefill arm at the 8192 rung.
    pub(super) wuv_full: u32,
    /// `PLOW_GLM_DSA_PF_A2A`: the full derived q_absorb, so the sibling projects its band's q at
    /// every head instead of all-to-alling it.
    pub(super) wqa_full: u32,
    pub(super) wo: u32,     // o_proj (NH*VD -> H)
    pub(super) wofold: u32, // DERIVED fused W_uv·W_o (NH*DK -> H), prefill ofold arm only; else NONE
    pub(super) gpost: u32,  // post_attention_layernorm
    // MoE (sparse layers): router + shared expert + the two loader-filled pointer tables.
    pub(super) wr: u32, // mlp.gate.weight [E,H], bf16 or packed MXFP4; accumulation/output stay f32
    pub(super) wr_s: u32, // mlp.gate.weight E8M0 scale rows, MXFP4 arm only; else NONE
    pub(super) bias: u32, // mlp.gate.e_score_correction_bias [E] f32
    pub(super) shg: u32, // shared_experts.gate_proj
    pub(super) shu: u32, // shared_experts.up_proj
    pub(super) shd: u32, // shared_experts.down_proj
    pub(super) ewt: u32, // expert_weight_table [E*3] u64 device ptrs (loader-filled from bound experts)
    pub(super) est: u32, // expert_scale_table  [E*3] u64 device ptrs (block-fp8 scale grids)
    // Optional gfx950 lean stage-2 companion tables. The loader fills only slot 2 (down) with
    // pointers to the validated shuffled MXFP4 payload/E8M0 layouts. Ordinary row-major tables
    // remain intact for decode and the interpreter fallback.
    pub(super) _ewt_moe2: u32,
    pub(super) _est_moe2: u32,
    // gfx950 AITER companion (`glm_aiter_gfx950`): the same [E][3] table over a SECOND slab
    // holding every projection in AITER's 16x16 shuffle; scales stay on `est`. The row-major
    // slab keeps serving the single-row decode MoE.
    pub(super) ewt_ai: u32,
    // Dense FFN (layers < first_k_dense): block-fp8 gate/up/down + their weight_scale_inv grids.
    // TENSOR_NONE on MoE layers.
    pub(super) dgate: u32,
    pub(super) dgate_s: u32,
    pub(super) dup: u32,
    pub(super) dup_s: u32,
    pub(super) ddown: u32,
    pub(super) ddown_s: u32,
    // PREFILL-ONLY pointer tables for the dense FFN, in the SAME [e*3] = {gate, up, down} layout
    // `ewt`/`est` use for the routed experts — because the dense prefill runs on the grouped
    // expert arms (ops 85/86) with n_exp = 1. See `emit_glm_dense_block_prefill`. Host-filled
    // with DEVICE ADDRESSES of `dgate`/`dup`/`ddown` (+ their `weight_scale_inv` grids), exactly
    // as `bind_packed_experts` fills `ewt`/`est`; they are not checkpoint tensors. TENSOR_NONE on
    // MoE layers AND on a decode-only emit, which is what keeps existing blobs byte-identical.
    pub(super) dwt: u32,
    pub(super) dst: u32,
    // DSA lightning indexer (TENSOR_NONE except on 'full' layers with the DSA gate on).
    // Legacy WQ and WK bind BF16. The native W8A8 query route uses blk_iwqb instead.
    pub(super) iwqb: u32, // indexer.wq_b.weight [HI*DI, QL]
    pub(super) iwk: u32, // indexer.wk.weight [DI, H] (the reference computes this projection in bf16)
    pub(super) iknw: u32, // indexer.k_norm.weight [DI] bf16
    pub(super) iknb: u32, // indexer.k_norm.bias   [DI] bf16
    pub(super) iwp: u32, // indexer.weights_proj.weight [HI, H] bf16
    // GLM-5.3-Flash `index_kpool>1` ONLY (TENSOR_NONE on every model shipping today, and on
    // 'shared' indexer layers even under index_kpool>1 — mirrors iwqb/iwk/etc exactly).
    pub(super) ikpg: u32, // indexer.index_kpool_compress_gate [DI, H] bf16, NO ".weight" suffix (bare nn.Parameter)
    pub(super) ikpa: u32, // indexer.index_kpool_compress_ape [pool_size, DI] f32, NO ".weight" suffix
    // SEPARATE fp32 copy of `iwp`'s SAME checkpoint tensor (`weights_proj.weight`) — the
    // reference computes this exact weight in fp32 throughout (`_wp_fp32`, `attention.py:
    // 327-336`, ~1e-2 logit error otherwise) and `DevOp::GemvF32`/`IndexScoreKpool`'s `t5=W`
    // both require a genuine f32 buffer, not a widened bf16. GLM-5.3-Flash's checkpoint prep
    // writes this name twice: bf16 bytes under `iwp` (unused when index_kpool>1) and f32
    // bytes here. `iwp` itself is UNTOUCHED — GLM-5.2 keeps reading it exactly as today.
    pub(super) iwp_f32: u32, // indexer.weights_proj.weight [HI, H] f32 (index_kpool>1 only)
    // PLOW_GLM_GEMM_BLK: checkpoint block-FP8 bytes (`.weight_fp8`) and `[N/128][K/128]` scale
    // grids of the prefill projections the native FP8 route reads. Native indexer W8A8
    // also uses blk_iwqb/blk_iwqb_s for decode, without the legacy BF16 handle.
    pub(super) blk_qad: u32,
    pub(super) blk_qad_s: u32,
    pub(super) blk_ckvd: u32,
    pub(super) blk_ckvd_s: u32,
    pub(super) blk_iwqb: u32,
    pub(super) blk_iwqb_s: u32,
    pub(super) blk_wo: u32,
    pub(super) blk_wo_s: u32,
}

/// The GLM tensor table. Decode-shaped activations (one row) + per-layer latent/rope caches +
/// per-layer weights. Prefill activations are a later (B-sweep) concern.
// ids/pos/emb/fin/head/logits/amax are the embed + lm_head scaffolding the SINGLE-layer gate
// declares but does not yet consume — the full 78-layer decode phase (next milestone) wires them.
#[allow(dead_code)]
pub(crate) struct GlmTn {
    pub(super) ids: u32,
    pub(super) pos: u32,
    pub(super) kvlen: u32,
    pub(super) parked: u32,
    pub(super) cos: u32,
    pub(super) sin: u32,
    pub(super) emb: u32,
    pub(super) fin: u32,
    pub(super) head: u32,
    // MLA activations
    pub(super) x: u32,
    pub(super) xn: u32,
    pub(super) qkva_xq: u32,
    pub(super) qkva_xs: u32,
    pub(super) qb: u32,
    pub(super) qb_xq: u32,
    pub(super) qb_xs: u32,
    pub(super) kvx: u32, // kv_b output [T][nh_l*(DN+VD)] (PLOW_GLM_MLA_MHA)
    pub(super) ckv_xq: u32,
    pub(super) ckv_xs: u32,
    pub(super) qlr: u32,
    pub(super) qlat: u32,
    pub(super) ckvraw: u32,
    pub(super) qa: u32,
    pub(super) qrr: u32, // raw q_rope (pre-RoPE) [NH*DR]
    pub(super) qr: u32,
    pub(super) krr: u32, // raw k_rope (pre-RoPE) [DR]
    pub(super) opart: u32,
    pub(super) mlpart: u32,
    pub(super) olat: u32,
    pub(super) oat: u32,
    // ROW-SPLIT arm only (`PLOW_GLM_ROWSPLIT_ATTN`, 8192 rung): the two all-to-alls' LOCAL
    // (non-peer) destinations, [T/8][64][dk|dr] and TENSOR_NONE otherwise. `qa`/`qr` above are
    // redirected to peer-slot names when the knob is on (see `declare_glm_rows_batched`) and
    // are this rank's un-gathered [T][nh_l][dk|dr] all-to-all SOURCE; `oat_rs` is the row-split
    // fold's PEER-VISIBLE source for the all-to-all back into `oat`.
    pub(super) qa_rs: u32,
    pub(super) qr_rs: u32,
    pub(super) oat_rs: u32,
    /// `PLOW_GLM_DSA_PF_A2A`: peer slot 6, the sibling's q_absorb output and q all-to-all source.
    pub(super) qa_tp: u32,
    pub(super) attn: u32,
    pub(super) xmid: u32,
    pub(super) xn2: u32,
    // MoE activations
    pub(super) tab: u32,
    pub(super) rlogit: u32, // router score output [n_exp] f32 (feeds MoeRouterTopk)
    pub(super) shfu: u32,
    /// `up` half of the shared-expert GLU — MXFP4 prefill only (no fused GemmGluMxfp4 exists).
    pub(super) shfu_up: u32,
    pub(super) sh_gate: u32,
    pub(super) sh_xq: u32,
    pub(super) sh_xs: u32,
    pub(super) sh_hq: u32,
    pub(super) sh_hs: u32,
    pub(super) routed_xq: u32,
    pub(super) routed_xs: u32,
    pub(super) routed_hq: u32,
    pub(super) routed_hs: u32,
    pub(super) shared: u32,
    pub(super) fu: u32,
    pub(super) dfu: u32, // dense-FFN intermediate [dense_inter] (layers 0-2)
    pub(super) dfu_up: u32,
    pub(super) part: u32,
    pub(super) xnext: u32,
    pub(super) logits: u32,
    pub(super) amax: u32,
    // TP peer partials + zero residual (TENSOR_NONE at tp==1)
    pub(super) og_tp: u32,
    pub(super) dg_tp: u32,
    /// Byte offset of peer partial slot **B** (`dg_tp`) inside the peer-scratch region — the
    /// `i[2]` operand of every FFN `XReduce`/`XReduceTwoShot` this tensor set emits.
    ///
    /// ONE value for the WHOLE blob, `rows_max * hidden * 2`, exactly as the non-MLA emitter
    /// computes it (`crates/devgen/src/lib.rs`, `slot_b = rows_max * c.hidden * BF16`) and exactly
    /// what the host binds `act.dg_tp` at (`exec/amd.rs`: `scratch_base + TpBind::slot_b`, taken
    /// from `DevBlob::tp.slot_bytes` = `max(i[2])` over EVERY program).
    ///
    /// It must not be per-program. This used to be `t * hidden * 2` in the prefill emitters and
    /// `hidden * 2` in the decode ones, so a bucket ladder + decode blob baked FOUR different
    /// offsets; the host can bind `dg_tp` at only one, so at most one program's FFN all-reduce
    /// found its own partial and the rest reduced whatever untouched peer memory sat at the offset
    /// they named. Zeros, silently: every layer's FFN contribution vanished in prefill AND in
    /// decode, which is why a decode-only blob (max(i[2]) == hidden*2, so the one baked value and
    /// the bound one agree) stayed healthy while the same decode program inside a prefill bundle
    /// emitted a constant token.
    pub(super) slot_b: u32,
    /// `PLOW_GLM_SEQ_PAR`: peer result slot 3 (`act.h2_tp`, bound at `3 * slot_b`), which every
    /// sequence-parallel seam writes its normed band into for the all-gather. TENSOR_NONE unless
    /// the knob is on under TP with a prefill bucket the seams cover.
    pub(super) h2_tp: u32,
    /// `PLOW_GLM_SEQ_PAR_PROJ`: the band projection results travel through slots 2..5 — this is
    /// slot 2 (`act.ug_tp`, `2 * slot_b`), and slots 4/5 below. TENSOR_NONE otherwise.
    pub(super) ug_tp: u32,
    pub(super) xe_tp: u32,
    pub(super) rt_tp: u32,
    /// Decode context parallelism (`PLOW_DCP`): the KV row layout, the per-rank cache stride
    /// (`dcp.local_capacity(ctx)`, = ctx when replicated), the byte offset of the DCP record peer
    /// slot, and the DCP staging/gathered activations (TENSOR_NONE unless `dcp.enabled()`).
    pub(super) dcp: packet::dcp::DcpLayout,
    pub(super) kv_ctx: u32,
    pub(super) dcp_slot: u32,
    pub(super) dcp_ckv_st: u32, // u8 [rows][512] this step's latent rows, before the owner-only write
    pub(super) dcp_krot_st: u32, // bf16 [rows][64] roped k rows
    pub(super) dcp_scale_st: u32, // f32 [rows] latent row scales
    pub(super) dcp_gckv: u32,   // u8 [dbatch][itk][512] decode owner gather of the DSA selection
    pub(super) dcp_gkrot: u32,  // bf16 [dbatch][itk][64]
    pub(super) dcp_gscale: u32, // f32 [dbatch][itk]
    pub(super) dcp_glen: u32, // i32 [dbatch] min(itk, kv_len): the dense flash's kv_len over the gather
    pub(super) dcp_pckv: u32, // u8 [ctx][512] prefill owner gather of the prefix
    pub(super) dcp_pkrot: u32, // bf16 [ctx][64]
    pub(super) dcp_pscale: u32, // f32 [ctx]
    // DSA indexer (TENSOR_NONE when the DSA gate is off). qidx/kidx_raw/kidx_normed/widx are per-step
    // scratch; iscore/iidx/ighist/igctl are the score+select scratch (shared across layers, sequential);
    // icos/isin are the [ctx][DI/2] identity-tail interleaved-RoPE tables (first qk_rope/2 real, rest 1/0).
    // DSA SPARSE PREFILL scratch (PLOW_GLM_DSA_PF, TENSOR_NONE otherwise). Sized for the widest
    // prefill bucket the ladder carries, like every other prefill activation.
    pub(super) qidx_pf: u32,     // rope'd indexer queries [T][HI*DI] bf16
    pub(super) kidx_pf: u32, // this chunk's indexer keys [T][DI] bf16 (written at the chunk base)
    pub(super) widx_pf: u32, // per-token indexer weights [T][HI] bf16
    pub(super) iscore_pf: u32, // f32 [T][ctx] per-query indexer scores
    pub(super) iidx_pf: u32, // i32 [T][top_k] per-query selection (-1 pads)
    pub(super) iuni: u32,    // per-64-query-tile union table (see op 119)
    pub(super) iumask: u32,  // u64 [n_qt][ctx] membership scratch for the union build
    pub(super) qidx: u32,    // rope'd indexer query [B][HI*DI]
    pub(super) kidx_raw: u32, // wk @ xn [B][DI] (pre-norm)
    pub(super) kidx_normed: u32, // k_norm(kidx_raw) [B][DI] (pre-rope)
    pub(super) widx: u32,    // weights_proj @ xn [B][HI]
    pub(super) iscore: u32,  // f32 [B][ctx] indexer scores
    pub(super) iidx: u32, // i32 [B][index_topk] selected positions (the gather idx; shared reuse target)
    pub(super) ighist: u32, // u32 [7*256] radix histograms (host-zeroed once)
    pub(super) igctl: u32, // u32 [3] grid-barrier ctl (host-zeroed once)
    // PLOW_GLM_SELECT_SPLIT: per-row position bitmap (u32 [rows][ceil(ctx/32)]) and candidate
    // keys (u64 [rows][ctx]); TENSOR_NONE otherwise.
    pub(super) ibits: u32,
    pub(super) icand: u32,
    pub(super) icos: u32,
    pub(super) isin: u32,
    // `index_kpool>1` DECODE-path per-step scratch (TENSOR_NONE otherwise). `iidx`/`iscore`
    // above are reused unchanged at pool granularity (both already sized [ctx]/[index_topk],
    // a strict superset of the pool-granular [n_pools]/[index_topk/index_kpool] this path
    // needs — see `emit_glm_dsa_decode_select`'s `>1` branch for the exact operand widths).
    pub(super) gate_score: u32, // index_kpool_compress_gate @ xn [DI] bf16 (DsaPoolStash's cur_score)
    pub(super) q_fp8: u32,      // DsaQQuant output [HI][DI] fp8_e4m3
    pub(super) q_scale: u32,    // DsaQQuant output [HI] f32
    pub(super) widx_f32: u32,   // weights_proj(f32) @ xn [HI] f32 (IndexScoreKpool's W)
    pub(super) iidx_pool: u32, // i32 [index_topk.div_ceil(index_kpool)] pool-granular IndexSelect output,
    // consumed by DsaPoolExpand (which writes token ids into `iidx`)
    pub(super) gate_score_pf: u32,
    pub(super) q_fp8_pf: u32,
    pub(super) q_scale_pf: u32,
    pub(super) widx_f32_pf: u32,
    pub(super) iidx_pool_pf: u32,
    // MoE PREFILL scratch (TENSOR_NONE when rows == 1). The token-sorted grouped-expert path:
    // `meta` is the [3*n_exp+1] i32 rowoff|cnt|tile-prefix the align op writes and both grouped
    // GEMMs read; row_token/row_partidx/row_gate are the per-GATHERED-ROW maps, sized for the
    // MPF_BM-padded upper bound; fu_g is the gathered GLU output the down GEMM consumes.
    pub(super) meta: u32,
    pub(super) row_token: u32,
    pub(super) row_partidx: u32,
    pub(super) row_gate: u32,
    pub(super) fu_g: u32,
    /// E8M0 scale rows for `fu_g` under A4W4 — WRITTEN by the gate/up epilogue, READ by DOWN.
    /// TENSOR_NONE on the bf16 / block-fp8 arms, which have no per-block scale.
    pub(super) fu_scale: u32,
    // PLOW_GLM_GEMM_BLK scratch: the quantized activation [T][K] fp8, its group-major [K/128][T]
    // f32 scales, and the zero [N] f32 bias the kernel requires. TENSOR_NONE otherwise.
    pub(super) blk_xq: u32,
    pub(super) blk_xs: u32,
    pub(super) blk_bias: u32,
    pub(super) blk_oproj_parts: [u32; 3],
    // per-emitted-layer caches + weights (index i <-> layer_ids[i]); kidx = indexer key cache [ctx][DI]
    // on 'full' layers (TENSOR_NONE otherwise).
    pub(super) ckv: Vec<u32>,
    pub(super) krot: Vec<u32>,
    /// Per-row f32 dequant scales for the fp8 latent cache ([`glm_fp8_kv`]); TENSOR_NONE per
    /// layer on the bf16 arm.
    pub(super) kv_scale: Vec<u32>,
    pub(super) kidx: Vec<u32>,
    // GLM-5.3-Flash `index_kpool>1` ONLY (empty/TENSOR_NONE on every model shipping today).
    // ADDITIONAL to `kidx` above, not a replacement — `kidx` stays exactly what GLM-5.2 reads/
    // writes, byte-identically, so its dense per-token bf16 cache code path is untouched.
    /// Pool-compressed indexer key cache, `[n_pools][DI]` fp8_e4m3, one per 'full' layer.
    /// `n_pools = ctx.div_ceil(index_kpool)` — see [`GlmCfg::index_kpool`].
    pub(super) kidx_pool: Vec<u32>,
    /// `DsaPoolCompress`'s per-pool dequant scale, `[n_pools]` f32, paired with `kidx_pool`.
    pub(super) kidx_pool_scale: Vec<u32>,
    /// DECODE-mode `DsaPoolStash` ring: this layer's un-pooled raw (roped k, gate_score) pairs
    /// for the CURRENT incomplete pool, `[index_kpool][DI]` bf16 each. One ring PER 'full' layer
    /// (not shared/global) — each layer's k/gate_score differ, and decode revisits every layer
    /// every step, so a shared ring would be overwritten mid-pool by the next layer's step.
    pub(super) kidx_ring: Vec<u32>,
    pub(super) kidx_ring_score: Vec<u32>,
    pub(super) lw: Vec<GlmLW>,
}

impl GlmLW {
    /// Every handle absent. See [`GlmTn::none`].
    pub(crate) fn none() -> Self {
        Self {
            qad_s: TENSOR_NONE,
            qkva: TENSOR_NONE,
            qkva_s: TENSOR_NONE,
            qkva_cat: TENSOR_NONE,
            qb: TENSOR_NONE,
            qb_s: TENSOR_NONE,
            wk: TENSOR_NONE,
            wk_s: TENSOR_NONE,
            wv: TENSOR_NONE,
            wv_s: TENSOR_NONE,
            kvb: TENSOR_NONE,
            kvb_s: TENSOR_NONE,
            wqa_s: TENSOR_NONE,
            wqr_s: TENSOR_NONE,
            ckvd_s: TENSOR_NONE,
            krotd_s: TENSOR_NONE,
            wo_s: TENSOR_NONE,
            shg_s: TENSOR_NONE,
            shu_s: TENSOR_NONE,
            shd_s: TENSOR_NONE,
            gin: TENSOR_NONE,
            qad: TENSOR_NONE,
            gqa: TENSOR_NONE,
            wqa: TENSOR_NONE,
            wqr: TENSOR_NONE,
            ckvd: TENSOR_NONE,
            gkva: TENSOR_NONE,
            krotd: TENSOR_NONE,
            wuv: TENSOR_NONE,
            wuv_full: TENSOR_NONE,
            wqa_full: TENSOR_NONE,
            wo: TENSOR_NONE,
            wofold: TENSOR_NONE,
            gpost: TENSOR_NONE,
            wr: TENSOR_NONE,
            wr_s: TENSOR_NONE,
            bias: TENSOR_NONE,
            shg: TENSOR_NONE,
            shu: TENSOR_NONE,
            shd: TENSOR_NONE,
            ewt: TENSOR_NONE,
            est: TENSOR_NONE,
            _ewt_moe2: TENSOR_NONE,
            _est_moe2: TENSOR_NONE,
            ewt_ai: TENSOR_NONE,
            dgate: TENSOR_NONE,
            dgate_s: TENSOR_NONE,
            dup: TENSOR_NONE,
            dup_s: TENSOR_NONE,
            ddown: TENSOR_NONE,
            ddown_s: TENSOR_NONE,
            dwt: TENSOR_NONE,
            dst: TENSOR_NONE,
            iwqb: TENSOR_NONE,
            iwk: TENSOR_NONE,
            iknw: TENSOR_NONE,
            iknb: TENSOR_NONE,
            iwp: TENSOR_NONE,
            ikpg: TENSOR_NONE,
            ikpa: TENSOR_NONE,
            iwp_f32: TENSOR_NONE,
            blk_qad: TENSOR_NONE,
            blk_qad_s: TENSOR_NONE,
            blk_ckvd: TENSOR_NONE,
            blk_ckvd_s: TENSOR_NONE,
            blk_iwqb: TENSOR_NONE,
            blk_iwqb_s: TENSOR_NONE,
            blk_wo: TENSOR_NONE,
            blk_wo_s: TENSOR_NONE,
        }
    }
}

impl GlmTn {
    /// Every handle absent (`TENSOR_NONE`), every list empty.
    ///
    /// For a caller that wants ONE sublayer of the GLM emitter rather than the whole tower:
    /// fill the handles that sublayer reads, leave the rest absent, and a field the body turns out
    /// to need shows up as `TENSOR_NONE` rather than as handle 0, which is a real tensor and would
    /// be read as silently wrong data.
    ///
    /// DeepSeek-V4.1 uses this to call [`emit_glm_moe_ffn_prefill`] -- 516 lines of measured,
    /// tile-picked prefill MoE that its routed experts want unchanged -- without a V4.1
    /// `declare_glm_rows_batched`, which is a rewrite it does not have yet.
    pub(crate) fn none() -> Self {
        Self {
            ids: TENSOR_NONE,
            pos: TENSOR_NONE,
            kvlen: TENSOR_NONE,
            parked: TENSOR_NONE,
            cos: TENSOR_NONE,
            sin: TENSOR_NONE,
            emb: TENSOR_NONE,
            fin: TENSOR_NONE,
            head: TENSOR_NONE,
            x: TENSOR_NONE,
            xn: TENSOR_NONE,
            qkva_xq: TENSOR_NONE,
            qkva_xs: TENSOR_NONE,
            qb: TENSOR_NONE,
            qb_xq: TENSOR_NONE,
            qb_xs: TENSOR_NONE,
            kvx: TENSOR_NONE,
            ckv_xq: TENSOR_NONE,
            ckv_xs: TENSOR_NONE,
            qlr: TENSOR_NONE,
            qlat: TENSOR_NONE,
            ckvraw: TENSOR_NONE,
            qa: TENSOR_NONE,
            qrr: TENSOR_NONE,
            qr: TENSOR_NONE,
            krr: TENSOR_NONE,
            opart: TENSOR_NONE,
            mlpart: TENSOR_NONE,
            olat: TENSOR_NONE,
            oat: TENSOR_NONE,
            qa_rs: TENSOR_NONE,
            qr_rs: TENSOR_NONE,
            oat_rs: TENSOR_NONE,
            qa_tp: TENSOR_NONE,
            attn: TENSOR_NONE,
            xmid: TENSOR_NONE,
            xn2: TENSOR_NONE,
            tab: TENSOR_NONE,
            rlogit: TENSOR_NONE,
            shfu: TENSOR_NONE,
            shfu_up: TENSOR_NONE,
            sh_gate: TENSOR_NONE,
            sh_xq: TENSOR_NONE,
            sh_xs: TENSOR_NONE,
            sh_hq: TENSOR_NONE,
            sh_hs: TENSOR_NONE,
            routed_xq: TENSOR_NONE,
            routed_xs: TENSOR_NONE,
            routed_hq: TENSOR_NONE,
            routed_hs: TENSOR_NONE,
            shared: TENSOR_NONE,
            fu: TENSOR_NONE,
            dfu: TENSOR_NONE,
            dfu_up: TENSOR_NONE,
            part: TENSOR_NONE,
            xnext: TENSOR_NONE,
            logits: TENSOR_NONE,
            amax: TENSOR_NONE,
            og_tp: TENSOR_NONE,
            dg_tp: TENSOR_NONE,
            slot_b: 0,
            h2_tp: TENSOR_NONE,
            ug_tp: TENSOR_NONE,
            xe_tp: TENSOR_NONE,
            rt_tp: TENSOR_NONE,
            dcp: packet::dcp::DcpLayout::replicated(1),
            kv_ctx: TENSOR_NONE,
            dcp_slot: TENSOR_NONE,
            dcp_ckv_st: TENSOR_NONE,
            dcp_krot_st: TENSOR_NONE,
            dcp_scale_st: TENSOR_NONE,
            dcp_gckv: TENSOR_NONE,
            dcp_gkrot: TENSOR_NONE,
            dcp_gscale: TENSOR_NONE,
            dcp_glen: TENSOR_NONE,
            dcp_pckv: TENSOR_NONE,
            dcp_pkrot: TENSOR_NONE,
            dcp_pscale: TENSOR_NONE,
            qidx_pf: TENSOR_NONE,
            kidx_pf: TENSOR_NONE,
            widx_pf: TENSOR_NONE,
            iscore_pf: TENSOR_NONE,
            iidx_pf: TENSOR_NONE,
            iuni: TENSOR_NONE,
            iumask: TENSOR_NONE,
            qidx: TENSOR_NONE,
            kidx_raw: TENSOR_NONE,
            kidx_normed: TENSOR_NONE,
            widx: TENSOR_NONE,
            iscore: TENSOR_NONE,
            iidx: TENSOR_NONE,
            ighist: TENSOR_NONE,
            igctl: TENSOR_NONE,
            ibits: TENSOR_NONE,
            icand: TENSOR_NONE,
            icos: TENSOR_NONE,
            isin: TENSOR_NONE,
            gate_score: TENSOR_NONE,
            q_fp8: TENSOR_NONE,
            q_scale: TENSOR_NONE,
            widx_f32: TENSOR_NONE,
            iidx_pool: TENSOR_NONE,
            gate_score_pf: TENSOR_NONE,
            q_fp8_pf: TENSOR_NONE,
            q_scale_pf: TENSOR_NONE,
            widx_f32_pf: TENSOR_NONE,
            iidx_pool_pf: TENSOR_NONE,
            meta: TENSOR_NONE,
            row_token: TENSOR_NONE,
            row_partidx: TENSOR_NONE,
            row_gate: TENSOR_NONE,
            fu_g: TENSOR_NONE,
            fu_scale: TENSOR_NONE,
            blk_xq: TENSOR_NONE,
            blk_xs: TENSOR_NONE,
            blk_bias: TENSOR_NONE,
            blk_oproj_parts: [TENSOR_NONE; 3],
            ckv: Vec::new(),
            krot: Vec::new(),
            kv_scale: Vec::new(),
            kidx: Vec::new(),
            kidx_pool: Vec::new(),
            kidx_pool_scale: Vec::new(),
            kidx_ring: Vec::new(),
            kidx_ring_score: Vec::new(),
            lw: Vec::new(),
        }
    }
}

/// Declare the GLM tensor set for the layers in `layer_ids` (real layer indices; the weight names
/// carry the real index so the prepped dir binds them). `lw[i]`/`ckv[i]`/`krot[i]` correspond to
/// `layer_ids[i]`. Activations are decode-shaped (one row).
pub(crate) fn declare_glm(b: &mut Builder, c: &GlmCfg, ctx: u32, layer_ids: &[u32]) -> GlmTn {
    declare_glm_rows(b, c, ctx, layer_ids, 1, MoeEnc::Fp8Blk)
}

/// As [`declare_glm`], but sizes the ROW-DIMENSIONED activations for `rows` — the largest prefill
/// bucket — instead of decode's single row.
///
/// A [`Model`] carries ONE tensor table for every program it holds, so prefill and decode SHARE it
/// and it has to be sized for whichever phase needs more. That is the same rule the dense-GQA
/// `declare` follows ("Prefill and decode SHARE this table"); getting it wrong is not a slowdown but
/// an out-of-bounds device write, which is exactly how the dense path's `ns_pre` under-estimate
/// showed up at tp=8. `rows == 1` reproduces the decode-only table byte-for-byte, so every existing
/// call site is unaffected.
///
/// Only the activations the PREFILL program actually widens are scaled. The ones that stay ONE ROW
/// wide are deliberate, and each for its own reason:
///   * `fu` / `dfu` are the DECODE per-slot expert buffers; prefill's equivalent is the gathered
///     `fu_g`, sized on the MPF_BM-padded row bound instead.
///   * `logits` / `amax` are the lm_head tail, and prefill samples exactly ONE row — the last real
///     one, selected by the lm_head's `a_row0` (see [`emit_glm_tail`]). A [T, vocab] logit matrix
///     would be a 152k-wide GEMM per prompt token thrown away.
///   * the DSA indexer scratch, because the gathered-prefill selector is per-QUERY and nothing
///     emits it yet (see the `FlashGatherPrefill` note on [`emit_glm_mla_prefill`]).
pub(crate) fn declare_glm_rows(
    b: &mut Builder,
    c: &GlmCfg,
    ctx: u32,
    layer_ids: &[u32],
    rows: u32,
    enc: MoeEnc,
) -> GlmTn {
    declare_glm_rows_batched(b, c, ctx, layer_ids, rows, 1, enc)
}

/// As [`declare_glm_rows`], with a DECODE batch: `dbatch` slots share the blob. Three families
/// scale on it and nothing else does:
///   * `in.kvlen` — `[dbatch]` i32. This is also how the loader learns the engine batch
///     (`AmdEngine::load` derives `batch` from `in.kvlen`'s byte length and cross-checks it
///     against the decode program's `t`).
///   * the per-layer KV caches — `[dbatch][ctx][...]`; slot `s`'s block is `s * bytes/dbatch`,
///     which is the stride contract `kv_slot_stride` rebases prefill onto.
///   * the lm_head tail (`logits`/`amax`) and the flash partials (`opart`/`mlpart`) — decode
///     produces one row PER SEQUENCE, unlike prefill's last-row-only sample.
/// Row-dimensioned activations take `max(rows, dbatch)`: a B<=16 decode row set fits inside any
/// real prefill bucket, so on a bucketed blob this is a no-op. `dbatch == 1` reproduces
/// [`declare_glm_rows`] byte-for-byte.
pub(crate) fn declare_glm_rows_batched(
    b: &mut Builder,
    c: &GlmCfg,
    ctx: u32,
    layer_ids: &[u32],
    rows: u32,
    dbatch: u32,
    enc: MoeEnc,
) -> GlmTn {
    declare_glm_rows_batched_for_prefill(b, c, ctx, layer_ids, rows, dbatch, enc, &[])
}

#[allow(clippy::too_many_arguments)]
pub(super) fn declare_glm_rows_batched_for_prefill(
    b: &mut Builder,
    c: &GlmCfg,
    ctx: u32,
    layer_ids: &[u32],
    rows: u32,
    dbatch: u32,
    enc: MoeEnc,
    prefill_rows: &[u32],
) -> GlmTn {
    let dbatch = dbatch.max(1);
    let sp_seams = c.tp > 1 && rows >= GLM_SP_MIN_ROWS && emit_config::active().glm_seq_par();
    let rows = (rows.max(1) as u64).max(dbatch as u64);
    let (h, nh, dk, dr, vd, ql, e, tk, imoe) = (
        c.hidden,
        c.heads,
        c.kv_lora,
        c.qk_rope,
        c.v_head,
        c.q_lora,
        c.n_exp,
        c.top_k,
        c.moe_inter,
    );
    // TENSOR-PARALLEL local shards (mirror the dense-GQA declare()): head-, expert- and
    // dense-intermediate-dimensioned tensors run 1/tp wide. tp==1 => *_l == full, byte-identical.
    let tp = c.tp;
    let nh_l = nh / tp; // this rank's q/v heads (column-parallel by head)
    let imoe_l = imoe / tp; // this rank's SHARED-expert/dense intermediate lanes (TP-sharded)
                            // Routed-expert intermediate width: full moe_inter under EP (whole experts, distributed across
                            // ranks — no CU-starve), else the TP shard. Sizes the `fu` gate/up buffer.
    let imoe_e = if c.ep { imoe } else { imoe_l };
    let di_l = c.dense_inter / tp; // this rank's dense-FFN intermediate lanes
    let ib = imoe.div_ceil(128); // expert scale-grid rows (I/128)
    let hb = h.div_ceil(128); // expert scale-grid cols (H/128)
    let db_l = di_l.div_ceil(128); // sharded dense scale-grid rows/cols (di_l/128)
    let db = c.dense_inter.div_ceil(128);
    let ac = |b: &mut Builder, n: &str, sz: u64| b.tensor(&format!("act.{n}"), sz);

    let ids = b.tensor("in.ids", ctx as u64 * I32);
    let pos = b.tensor("in.pos", ctx as u64 * I32);
    let kvlen = b.tensor("in.kvlen", dbatch as u64 * I32);
    let parked = if emit_config::active().glm_indexer_fp8 {
        b.tensor("in.parked", dbatch as u64 * I32)
    } else {
        TENSOR_NONE
    };
    // Interleaved partial-RoPE cos/sin tables for the 64 rope dims (GLM theta 8e6, from the
    // config — full rotation of DR).
    // Same [ctx][DR/2] layout the half-split path uses (freq index = element>>1); the interp's HD=64
    // dispatch selects the INTERLEAVE=true template. See rope_tables + op_norm.h.
    // `c.rope_theta()`, not the field: a NoPE cfg refuses here rather than materialising tables
    // for a rotation the model does not have.
    assert!(
        !emit_config::active().glm_rope_bf16 || c.qk_rope == 64,
        "BF16 RoPE requires rotary head64"
    );
    let (cos, sin) = if c.qk_rope > 0 {
        let [mut cos_t, mut sin_t] =
            GenTensor::rope_pair(ctx, c.qk_rope, c.rope_theta(), 1.0, c.rope_scale);
        if emit_config::active().glm_rope_bf16 {
            assert!(
                emit_config::active().glm_mla_w8a8,
                "PLOW_GLM_ROPE_BF16 requires PLOW_GLM_MLA_W8A8 on gfx950"
            );
            cos_t.kind = packet::rope::GEN_AMD_ROPE_BF16_COS;
            sin_t.kind = packet::rope::GEN_AMD_ROPE_BF16_SIN;
            assert!(
                cos_t.amd_rope_bf16() && sin_t.amd_rope_bf16(),
                "BF16 RoPE supports only plain GLM head64/theta8e6/context<=131072"
            );
        }
        (
            b.tensor_gen("in.cos", cos_t.byte_len(), cos_t),
            b.tensor_gen("in.sin", sin_t.byte_len(), sin_t),
        )
    } else {
        (TENSOR_NONE, TENSOR_NONE)
    };
    let emb = b.tensor(
        &format!("{}embed_tokens.weight", c.prefix),
        (c.vocab * h) as u64 * BF16,
    );
    let fin = b.tensor(&format!("{}norm.weight", c.prefix), h as u64 * BF16);
    // lm_head. REPLICATED by default (`crates/plowrt/src/asset/shard.rs`'s module note): every rank
    // computes the full-vocab argmax so they agree on the token without a cross-rank fold, at the
    // cost of all N ranks streaming the whole `vocab*hidden` table every step. GLM_SHARD_HEAD=1
    // takes the vocab-column-parallel arm instead — `glm_vocab_l` rows per rank, a local argmax over
    // this rank's shard, and an XARGMAX_FIN that rebases to global vocab space and folds the N
    // packed keys. Both the emit and the host bind change together; see `glm_emit_full`.
    let head = b.tensor("lm_head.weight", (glm_vocab_l(c) * h) as u64 * BF16);

    let x = ac(b, "x", rows * h as u64 * BF16);
    let xn = ac(b, "xn", rows * h as u64 * BF16);
    let qlr = ac(b, "qlr", rows * ql as u64 * BF16);
    let qlat = ac(b, "qlat", rows * ql as u64 * BF16);
    let ckvraw = ac(b, "ckvraw", rows * dk as u64 * BF16);
    // Head-dimensioned activations shrink to nh_l heads under TP (the flash/merge/uv/o-fold ops run
    // this rank's head-shard); expert/dense-intermediate activations shrink to imoe_l/di_l lanes.
    // ROW-SPLIT arm (`PLOW_GLM_ROWSPLIT_ATTN`): `qa`/`qr` become this rank's all-to-all SOURCE,
    // so they move to the peer-slot names `crates/plowrt/src/exec/amd.rs`'s hardcoded peer-slot
    // table recognizes (step 3 adds the two entries) instead of ordinary VRAM. Knob off keeps
    // the ordinary `act.qa`/`act.qr` names — zero extra bytes bound, byte-identical.
    // The all-to-all arm declares its scratch here; the row-band arm declares its own on first use
    // (`RowBandTn`), after every handle the other programs hold.
    let alltoall =
        emit_config::active().glm_rowsplit_arm() == Some(packet::devbuild::RowSplitArm::AllToAll);
    let rowsplit_attn = alltoall;
    let a2a_pf = emit_config::active().glm_dsa_pf_a2a && tp > 1;
    assert!(
        !(a2a_pf && alltoall),
        "PLOW_GLM_DSA_PF_A2A and PLOW_GLM_ROWSPLIT_ATTN are exclusive"
    );
    let qa_tp = if a2a_pf {
        // The all-to-all peer slots 7/8 must exist with it (`check_rowsplit_attn`); NoPE has no
        // q rope, so slot 7 is a placeholder.
        let _ = ac(b, "qr_tp", 256);
        ac(b, "qa_tp", rows * (nh_l * dk) as u64 * BF16)
    } else {
        TENSOR_NONE
    };
    let qa = if alltoall {
        ac(b, "qa_tp", rows * (nh_l * dk) as u64 * BF16)
    } else {
        ac(b, "qa", rows * (nh_l * dk) as u64 * BF16)
    };
    let qrr = ac(b, "qrr", rows * (nh_l * dr) as u64 * BF16);
    let qr = if alltoall {
        ac(b, "qr_tp", rows * (nh_l * dr) as u64 * BF16)
    } else {
        ac(b, "qr", rows * (nh_l * dr) as u64 * BF16)
    };
    let krr = ac(b, "krr", rows * dr as u64 * BF16);
    // TP-sharded head count (nh_l) x ctx-adaptive nsplit (glm_nsplit, from glm-tune-flash).
    // nh_l (not global c.heads) so the fill target matches this rank's actual work-item count.
    let ns = glm_nsplit(ctx, nh_l);
    // The flash partials are [b][t][head][nsplit][DK] on BOTH phases (`d_flash_mla_decode`'s `oh`
    // index; decode is its n_tok=1 case). Decode writes nh_l*ns of them, prefill writes rows*nh_l*1
    // — nsplit is FORCED to 1 there, because a per-token causal bound leaves an early token's later
    // splits empty and an empty split emits l=0 for the merge to divide by. So the buffer is the max
    // of the two, not their product.
    // PLOW_GLM_PF_NS widens the PREFILL share: the V2 flash's causal KV-split writes
    // rows*nh_l*pf_ns partials (each split a ceil-equal share of its tile's causal range;
    // dead splits carry m=-inf/l=0, which d_mla_merge_fold weighs 0 branch-free — the old
    // "empty split divides the merge" objection predates that merge rewrite).
    let small_cap = glm_small_pf_split_cap(c, b.n_cu(), 128, false);
    let small_partials = if small_cap > 1 { 128 * small_cap } else { 0 };
    let osplits = (ns * dbatch)
        .max(rows as u32 * glm_pf_ns())
        .max(small_partials);
    let opart = ac(b, "opart", (nh_l * osplits * dk) as u64 * F32);
    let mlpart = ac(b, "mlpart", (nh_l * osplits * 2) as u64 * F32);
    let olat_rows = if emit_config::active().glm_mla_w8a8 {
        rows
    } else {
        1
    };
    let olat_heads = nh_l
        * if emit_config::active().glm_mla_strided_wv {
            2
        } else {
            1
        };
    let olat = ac(b, "olat", olat_rows * (olat_heads * dk) as u64 * BF16);
    let oat = ac(b, "oat", rows * (nh_l * vd) as u64 * BF16);
    // ROW-SPLIT arm scratch. Same total element count as qa/qr/oat (`nh * rows/8 == nh_l * rows`
    // since `nh == nh_l * tp` and this rank's row band is `rows/tp`), so turning the knob on
    // costs exactly the peer-slot moves above plus these three buffers — no hidden growth.
    // `qa_rs`/`qr_rs` are the Q all-to-all's ordinary (non-peer) destinations; `oat_rs` is the
    // row-split fold's PEER-VISIBLE source for the all-to-all back into `oat`.
    assert!(
        !rowsplit_attn || rows % u64::from(tp) == 0,
        "PLOW_GLM_ROWSPLIT_ATTN requires the prefill row capacity to divide TP evenly (rows={rows}, tp={tp})"
    );
    let qa_rs = if rowsplit_attn || a2a_pf {
        ac(b, "qa_rs", (rows / u64::from(tp)) * (nh * dk) as u64 * BF16)
    } else {
        TENSOR_NONE
    };
    let qr_rs = if rowsplit_attn {
        ac(b, "qr_rs", (rows / u64::from(tp)) * (nh * dr) as u64 * BF16)
    } else {
        TENSOR_NONE
    };
    let oat_rs = if rowsplit_attn || a2a_pf {
        ac(
            b,
            "oat_rs_tp",
            (rows / u64::from(tp)) * (nh * vd) as u64 * BF16,
        )
    } else {
        TENSOR_NONE
    };
    let attn = ac(b, "attn", rows * h as u64 * BF16);
    let xmid = ac(b, "xmid", rows * h as u64 * BF16);
    let xn2 = ac(b, "xn2", rows * h as u64 * BF16);
    // MoE activations. Row-dimensioned ones widen for the prefill FFN (the grouped path is
    // token-sorted, so the routing table, the [T,n_exp] logits, the shared-expert lanes and the
    // per-slot partials all carry T tokens); `fu`/`dfu` are the DECODE per-slot buffers and stay
    // one row — prefill's gathered equivalent is `fu_g` below, sized on the padded row bound.
    // PLOW_GLM_MOE_SHARED_FOLD widens the routing SLOT count (`k+1` per token: the top-k plus the
    // constant shared slot) and the EXPERT count (`n_exp+1`) — `glm_shared_fold`. The router still
    // scores only the `n_exp` routed experts, so `rlogit` is untouched. These are arena
    // allocations shared with the decode programs, which keep routing top-k out of n_exp; a wider
    // buffer is a superset for them.
    let fold = glm_shared_fold(c, enc);
    let (e_all, tk_all) = (e + u32::from(fold), tk + u32::from(fold));
    let tab = ac(b, "tab", rows * tk_all as u64 * 8);
    let rlogit = ac(b, "rlogit", rows * e as u64 * F32); // router score output [T][n_exp] f32
    let shfu = ac(b, "shfu", rows * imoe_l as u64 * BF16);
    // The `up` half of the shared expert's GLU. Needed on the MXFP4 PREFILL arm, where the absence
    // of a GemmGluMxfp4 forces gate and up into separate GEMMs with an explicit Glu between; on the
    // block-fp8 PREFILL arm, where the absence of a GemmGluFp8Blk does the same; and on the
    // `GLM_SHARED_GLU_SPLIT` DECODE arm, which unfuses op 47 into two co-resident op-44 halves for
    // the same reason in reverse (op 47's fusion is what costs it the CU spread).
    let shfu_up = if (rows > 1
        && (enc == MoeEnc::Mxfp4
            || glm_linear_fp8(enc)
            // TASK-9 FIT GATE: the bf16 shared expert also splits into two halves + Glu
            // when rows*K exceeds the staged-LDS fit (see the emit site), and the up half
            // needs this buffer.
            || rows as u64 * h as u64 > crate::gm_lds_halves()
            || glm_lt_pf_ext().shared))
        || glm_shared_glu_split(enc)
        || emit_config::active().glm_shared_w8a8
    {
        ac(b, "shfu_up", rows * imoe_l as u64 * BF16)
    } else {
        TENSOR_NONE
    };
    let native_moe = enc == MoeEnc::Fp8Blk
        && (emit_config::active().glm_moe_aiter() || emit_config::active().glm_moe_resident());
    let has_dense = layer_ids.iter().copied().any(|l| c.is_dense(l));
    // Under the gfx950 AITER route the dense layers still run PLOW_MOE_PF_W8A8 on this scratch.
    let pf_w8a8 = rows > 1
        && (glm_moe_pf_w8a8(c, enc, native_moe, tk, imoe_e, h)
            || (has_dense && glm_moe_pf_w8a8(c, enc, false, tk, imoe_e, h)));
    let compact_native_scratch = native_moe
        && has_dense
        && !prefill_rows.is_empty()
        && !emit_config::active().packed_prefill_on();
    let shared_rows = if compact_native_scratch {
        let lt = glm_lt_pf_ext();
        let seedable = emit_config::active().glm_moe_shared_seed
            && lt.shared
            && !fold
            && tp > 1
            && emit_config::active().glm_seq_par();
        prefill_rows
            .iter()
            .copied()
            .filter(|&r| !seedable || r < GLM_SP_MIN_ROWS || r % tp != 0)
            .max()
            .unwrap_or(1)
            .max(dbatch) as u64
    } else {
        rows
    };
    let shared = ac(b, "shared", shared_rows * h as u64 * BF16);
    // Routed-expert gate/up buffer: full moe_inter width per slot under EP (whole experts), else TP shard.
    let fu = ac(b, "fu", (tk * imoe_e) as u64 * BF16);
    let dense_rows = if enc == MoeEnc::Mxfp4 { rows } else { 1 };
    let dfu = ac(b, "dfu", dense_rows * di_l as u64 * BF16);
    let dfu_up = if enc == MoeEnc::Mxfp4 && rows > 1 {
        ac(b, "dfu_up", rows * di_l as u64 * BF16)
    } else {
        TENSOR_NONE
    };
    // The FUSED 86 -> 87 arm collapses the k per-slot rows into ONE f64 accumulator row per
    // token, so the prefill side of this allocation drops by k/2 — 1.611 GB -> 0.403 GB per rank
    // at T=8192, H=6144, k=8. The size comes from `moe_pf_fuse`, the SAME function the packet
    // fields come from, because a size that disagreed with the kernel arm is a silent k-fold
    // heap overrun rather than a fault. The `.max()` term is the DECODE expert ops, which still
    // write f32 `part` for their single token out of this buffer.
    // The grouped (non-native) fold scatters k+1 slots per token into `part`.
    let tk_part = if native_moe { tk } else { tk_all };
    let part_pf = match moe_pf_fuse(tk) {
        MoePfFuse::Det => rows * h as u64 * 8,
        MoePfFuse::None => rows * (tk_part * h) as u64 * F32,
    };
    let part_bytes = if compact_native_scratch {
        let dense_pf = rows * h as u64 * F32;
        let native_pf = shared_rows * h as u64 * BF16;
        let decode = (dbatch as u64 * h as u64 * F32).max((tk * h) as u64 * F32);
        dense_pf.max(native_pf).max(decode)
    } else {
        part_pf.max((tk * h) as u64 * F32)
    };
    let part = ac(b, "part", part_bytes);
    // Grouped MoE prefill scratch. `MPF_MAX_ROWS(T,k,n_exp) = T*k + n_exp*(MPF_BM-1)` is the padded
    // gathered-row bound: the align op pads each expert's row range up to a whole MPF_BM tile, so
    // every expert can waste at most MPF_BM-1 rows. Sizing this from T*k alone is an out-of-bounds
    // device write with no symptom at low expert counts and a guaranteed one at 384.
    let (meta, row_token, row_partidx, row_gate, fu_g, fu_scale) = if rows > 1
        || emit_config::active().glm_moe_resident()
        || emit_config::active().glm_routed_w8a8
    {
        let pad_rows = rows * tk_all as u64 + (e_all * (MPF_BM - 1)) as u64;
        // The gathered GLU output is bf16 on the bf16/block-fp8 arms and PACKED fp4 under A4W4 —
        // half a byte per value plus one E8M0 byte per 32. The buffer is sized for whichever the
        // packet asks for; the fp4 form is SMALLER, so a bf16-sized allocation would merely waste,
        // but the E8M0 rows have no bf16 counterpart and must be declared or the bridge writes to a
        // null handle.
        let fug_bytes = match enc {
            MoeEnc::Mxfp4 => pad_rows * (imoe_e / 2) as u64,
            _ => pad_rows * imoe_e as u64 * BF16,
        };
        let fug_bytes = if compact_native_scratch {
            (rows + u64::from(MPF_BM - 1)) * di_l as u64 * BF16
        } else {
            fug_bytes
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
            } else if pf_w8a8 {
                ac(b, "moe_fuscale", pad_rows * (imoe_e / 128) as u64 * F32)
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
    let xnext = ac(b, "xnext", rows * h as u64 * BF16);
    let logits = ac(b, "logits", dbatch as u64 * glm_vocab_l(c) as u64 * BF16);
    let amax = ac(b, "amax.part", dbatch as u64 * AMAX_BLOCKS as u64 * 8);
    // TP peer-mapped partials (§7a) — only under sharding; the host binds these into peer scratch at
    // offset 0 / slot_b so the row-parallel o_proj + MoE/dense down write peer-visible partials that
    // XReduce sums. The combine uses a null residual under TP (the real residual xmid is added
    // AFTER the all-reduce, so it is not summed N times).
    // og_tp is the o_proj partial on BOTH phases — prefill all-reduces a [T,hidden] partial through
    // XReduceTwoShot, so it is row-dimensioned. dg_tp only ever carries the
    // decode FFN partial (the prefill FFN has no kernel), so it stays one row.
    let og_tp = if tp > 1 {
        ac(b, "og_tp", rows * h as u64 * BF16)
    } else {
        TENSOR_NONE
    };
    // ROW-DIMENSIONED, like og_tp. The prefill FFN's `MoeCombinePf` writes a [T, hidden] partial
    // here (`i[2] = t`), so a one-row declaration under-declares it by `rows`x. It is bound as a
    // VIEW into the peer region, so the short length never faulted — it just described the wrong
    // buffer to everything that reads `bytes`.
    let dg_tp = if tp > 1 {
        ac(b, "dg_tp", rows * h as u64 * BF16)
    } else {
        TENSOR_NONE
    };
    // The host lays out six peer slots once a packet carries the split collectives and requires
    // all three result names; only slot 3 is written here.
    let (h2_tp, xe_tp, rt_tp) = if sp_seams {
        (
            ac(b, "h2_tp", rows * h as u64 * BF16),
            ac(b, "xe_tp", rows * h as u64 * BF16),
            ac(b, "rt_tp", rows * h as u64 * BF16),
        )
    } else {
        (TENSOR_NONE, TENSOR_NONE, TENSOR_NONE)
    };
    let ug_tp = if sp_seams && emit_config::active().glm_seq_par_proj() {
        ac(b, "ug_tp", rows * h as u64 * BF16)
    } else {
        TENSOR_NONE
    };

    // --- DSA lightning indexer scratch (ctx>2048 only). qidx/kidx/widx are per-step; iscore/iidx/
    //     ighist/igctl are the score+select scratch (shared across layers — decode runs them
    //     sequentially); icos/isin are the identity-tail interleaved-RoPE tables. ighist/igctl are
    //     tensor_init'd to ZERO (the coop select requires them clean on entry and leaves them clean). ---
    let dsa = c.dsa(ctx);
    let (hi, di, itk) = (c.index_heads, c.index_dim, c.index_topk.min(ctx));
    let select_width = glm_dsa_select_width(c, ctx);
    // Anything the INDEXER needs regardless of which side (decode gate or sparse prefill)
    // consumes it: the wq_b/wk/k_norm/weights_proj weights, the per-layer key cache, and the
    // identity-tail RoPE tables.
    let idx_on = dsa || c.dsa_pf();
    // PLOW_GLM_SELECT_SPLIT selects every decode row at once, so each row gets its own
    // histogram, control, bitmap and candidate strip; otherwise the one strip the serialized
    // chain shares.
    let sel_rows = if dsa && dbatch > 1 && glm_select_split_on() {
        dbatch as usize
    } else {
        1
    };
    let (ibits, icand) = if sel_rows > 1 {
        (
            ac(b, "ibits", sel_rows as u64 * ctx.div_ceil(32) as u64 * 4),
            ac(b, "icand", sel_rows as u64 * ctx as u64 * 8),
        )
    } else {
        (TENSOR_NONE, TENSOR_NONE)
    };
    let (qidx, kidx_raw, kidx_normed, widx, iscore, iidx, ighist, igctl) = if dsa {
        (
            ac(b, "qidx", dbatch as u64 * (hi * di) as u64 * BF16),
            ac(b, "kidx_raw", dbatch as u64 * di as u64 * BF16),
            ac(b, "kidx_normed", dbatch as u64 * di as u64 * BF16),
            ac(b, "widx", dbatch as u64 * hi as u64 * BF16),
            ac(b, "iscore", dbatch as u64 * ctx as u64 * F32),
            // `+ (index_kpool - 1)` headroom for `DsaPoolExpand`'s tail-append (`topk +
            // pool_size - 1` output slots, see its packet doc comment) — a no-op at
            // index_kpool==1 (`c.index_kpool.max(1) - 1 == 0`), so GLM-5.2's `iidx` byte size
            // is unchanged.
            ac(b, "iidx", dbatch as u64 * select_width as u64 * I32),
            b.tensor_init(
                "act.ighist",
                vec![
                    0u8;
                    if sel_rows > 1 {
                        sel_rows * GLM_SELECT_SPLIT_NB * 4
                    } else {
                        7 * 256 * 4
                    }
                ],
            ),
            b.tensor_init(
                "act.igctl",
                vec![
                    0u8;
                    if sel_rows > 1 {
                        sel_rows * GLM_SELECT_SPLIT_CTL * 4
                    } else {
                        3 * 4
                    }
                ],
            ),
        )
    } else {
        (
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        )
    };
    // `index_kpool>1` DECODE per-step scratch — see the `GlmTn` field doc comments.
    let pool_dec_on = dsa && c.index_kpool > 1;
    let (gate_score, q_fp8, q_scale, widx_f32, iidx_pool) = if pool_dec_on {
        (
            ac(b, "gate_score", dbatch as u64 * di as u64 * BF16),
            ac(b, "q_fp8", dbatch as u64 * (hi * di) as u64),
            ac(b, "q_scale", dbatch as u64 * hi as u64 * F32),
            ac(b, "widx_f32", dbatch as u64 * hi as u64 * F32),
            ac(
                b,
                "iidx_pool",
                dbatch as u64 * itk.div_ceil(c.index_kpool.max(1)) as u64 * I32,
            ),
        )
    } else {
        (
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        )
    };
    let (icos, isin) = if idx_on {
        let [mut ct, mut st] =
            GenTensor::rope_idx_pair(ctx, dr, di, if dr > 0 { c.rope_theta() } else { 1.0 });
        if emit_config::active().glm_rope_bf16 {
            ct.kind = packet::rope::GEN_AMD_ROPE_IDX_BF16_COS;
            st.kind = packet::rope::GEN_AMD_ROPE_IDX_BF16_SIN;
            assert!(
                ct.amd_rope_bf16() && st.amd_rope_bf16(),
                "PLOW_GLM_ROPE_BF16 indexer requires rotary64/head128/theta8e6"
            );
        }
        (
            b.tensor_gen("in.icos", ct.byte_len(), ct),
            b.tensor_gen("in.isin", st.byte_len(), st),
        )
    } else {
        (TENSOR_NONE, TENSOR_NONE)
    };

    // --- DSA SPARSE PREFILL scratch. Sized for `rows` (the widest bucket) exactly as every other
    //     prefill activation is; all zero-init-free (each is fully written before it is read within
    //     one bucket's chain). `iuni`'s cap bounds a 64-query tile's union at min(64*top_k, ctx) —
    //     that bound is exact, not a heuristic, so the compaction can never truncate. ---
    let rows64 = rows as u64;
    let dsa_pf = c.dsa_pf() && rows as u32 >= 2048 && rows as u32 > c.index_topk;
    let (qidx_pf, kidx_pf, widx_pf, iscore_pf, iidx_pf, iuni, iumask) = if dsa_pf {
        let n_qt = rows64.div_ceil(GLM_DSA_PF_PACK as u64);
        let cap = glm_dsa_pf_cap(c, ctx) as u64;
        let hdr = (n_qt * 4).div_ceil(256) * 256;
        (
            ac(b, "qidx_pf", rows64 * hi as u64 * di as u64 * BF16),
            ac(b, "kidx_pf", rows64 * di as u64 * BF16),
            ac(b, "widx_pf", rows64 * hi as u64 * BF16),
            ac(b, "iscore_pf", rows64 * ctx as u64 * F32),
            ac(
                b,
                "iidx_pf",
                rows64 * glm_dsa_select_width(c, ctx) as u64 * I32,
            ),
            // + 256: the B8 sparse flash's pack ticket counter (IndexUnionPf i5 zeroes it).
            ac(b, "iuni", hdr + n_qt * cap * 12 + 256),
            // SLICE-indexed inside op 119 (one scratch row per in-flight workgroup), so the
            // size is bound by the op's block count (<= n_cu), not the 8x-denser pack count.
            ac(b, "iumask", b.n_cu() as u64 * ctx as u64 * 8),
        )
    } else {
        (
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        )
    };
    let kidx_pf = if kidx_pf == TENSOR_NONE && idx_on {
        ac(b, "kidx_pf", rows64 * di as u64 * BF16)
    } else {
        kidx_pf
    };
    let pool_pf_on = dsa_pf && c.index_kpool > 1;
    // Pooled sparse decode reads the pool cache every prefill bucket writes (write-only chain).
    let gate_score_pf = if !pool_pf_on && idx_on && c.index_kpool > 1 {
        ac(b, "gate_score_pf", rows64 * di as u64 * BF16)
    } else {
        TENSOR_NONE
    };
    let (gate_score_pf, q_fp8_pf, q_scale_pf, widx_f32_pf, iidx_pool_pf) = if pool_pf_on {
        (
            ac(b, "gate_score_pf", rows64 * di as u64 * BF16),
            ac(b, "q_fp8_pf", rows64 * hi as u64 * di as u64),
            ac(b, "q_scale_pf", rows64 * hi as u64 * F32),
            ac(b, "widx_f32_pf", rows64 * hi as u64 * F32),
            ac(
                b,
                "iidx_pool_pf",
                rows64 * itk.div_ceil(c.index_kpool.max(1)) as u64 * I32,
            ),
        )
    } else {
        (
            gate_score_pf,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        )
    };

    let lin_fp8 = glm_linear_fp8(enc);
    // Declared only where a >=2048-row prefill bucket exists; decode never reads them.
    let blk = if rows >= 2048 {
        glm_gemm_blk()
    } else {
        GlmBlk::default()
    };
    assert!(
        !blk.any() || (enc != MoeEnc::Mxfp4 && !lin_fp8 && !glm_ofold(enc)),
        "PLOW_GLM_GEMM_BLK excludes MXFP4, GLM_LINEAR_FP8 and PLOW_GLM_OFOLD"
    );
    let oproj_w8a8 = emit_config::active().glm_oproj_w8a8;
    let qkva_w8a8 = emit_config::active().glm_qkva_w8a8;
    let mla_w8a8 = emit_config::active().glm_mla_w8a8;
    let indexer_wq_w8a8 = emit_config::active().glm_indexer_wq_w8a8;
    let indexer_fp8 = emit_config::active().glm_indexer_fp8;
    assert!(!indexer_fp8 || (indexer_wq_w8a8 && emit_config::active().glm_mla_bf16_ps
        && c.dsa_pf() && c.dsa(ctx) && c.index_topk == 2048 && ctx == 131072 && !dense_exact_emit()
        && !emit_config::active().glm_index_tp()),
        "native FP8 indexer requires original W8A8 query, BF16 MLA, DSA prefill, ctx131072 and no dense-exact/TP indexer");
    assert!(
        !indexer_wq_w8a8
            || (mla_w8a8
                && c.has_dsa
                && c.index_kpool == 1
                && c.index_heads == 32
                && c.index_dim == 128
                && enc == MoeEnc::Fp8Blk),
        "PLOW_GLM_INDEXER_WQ_W8A8 requires PLOW_GLM_MLA_W8A8 and unpooled GLM FP8 indexer geometry"
    );
    assert!(
        !emit_config::active().glm_mla_strided_wv || emit_config::active().glm_mla_bf16_ps,
        "PLOW_GLM_MLA_STRIDED_WV requires PLOW_GLM_MLA_BF16_PS"
    );
    assert!(
        !emit_config::active().glm_mla_bf16_ps || (mla_w8a8 && !glm_fp8_kv()),
        "PLOW_GLM_MLA_BF16_PS requires PLOW_GLM_MLA_W8A8 and BF16 KV"
    );
    assert!(
        !mla_w8a8
            || (qkva_w8a8
                && c.tp == 8
                && nh_l == 8
                && h == 6144
                && ql == 2048
                && dk == 512
                && dr == 64
                && vd == 256
                && c.qk_nope == 192),
        "PLOW_GLM_MLA_W8A8 requires gfx950 GLM TP8 geometry and PLOW_GLM_QKVA_W8A8"
    );
    assert!(
        !mla_w8a8
            || (!emit_config::active().glm_fuse_qnorm
                && !emit_config::active().glm_ofold
                && !emit_config::active().glm_fold_lt()
                && emit_config::active().glm_rowsplit_arm().is_none()),
        "PLOW_GLM_MLA_W8A8 excludes absorbed norm, value and row-split fusions"
    );
    let mla_mha = emit_config::active().glm_mla_mha;
    // The MHA form is prefill-only and per bucket: sparse buckets keep the absorbed W8A8 gather.
    assert!(
        !mla_mha || (mla_w8a8 && !glm_fp8_kv()),
        "PLOW_GLM_MLA_MHA requires PLOW_GLM_MLA_W8A8 and BF16 KV"
    );
    let [kvx, ckv_xq, ckv_xs] = if mla_mha {
        [
            ac(b, "kvx", rows * 8 * 448 * BF16),
            ac(b, "ckv_xq", rows * 512),
            ac(b, "ckv_xs", rows * 4 * F32),
        ]
    } else {
        [TENSOR_NONE; 3]
    };
    let [qb, qb_xq, qb_xs] = if mla_w8a8 {
        [
            ac(b, "qb", rows * 2048 * BF16),
            ac(b, "qb_xq", rows * 2048),
            ac(b, "qb_xs", rows * 16 * F32),
        ]
    } else {
        [TENSOR_NONE; 3]
    };
    assert!(
        !qkva_w8a8
            || ((lin_fp8 || c.quark_mixed)
                && crate::emit_is_amd()
                && crate::amd_target::active().1 == hwspec::IsaLevel::Gfx950
                && h % 128 == 0
                && ql > 0
                && ql % 128 == 0
                && dk > 0
                && dr > 0),
        "PLOW_GLM_QKVA_W8A8 requires gfx950, block-FP8 QKV-A weights and aligned geometry"
    );
    assert!(
        !qkva_w8a8 || !emit_config::active().glm_fuse_seam,
        "PLOW_GLM_QKVA_W8A8 requires a materialized input norm boundary"
    );
    let [qkva_xq, qkva_xs] = if qkva_w8a8 {
        [
            ac(b, "qkva_xq", rows * h as u64),
            ac(b, "qkva_xs", rows * (h / 128) as u64 * F32),
        ]
    } else {
        [TENSOR_NONE; 2]
    };
    assert!(
        !oproj_w8a8
            || ((lin_fp8 || c.quark_mixed)
                && crate::emit_is_amd()
                && crate::amd_target::active().1 == hwspec::IsaLevel::Gfx950),
        "PLOW_GLM_OPROJ_W8A8 requires gfx950 block-FP8 o-projection weights"
    );
    assert!(
        !oproj_w8a8 || (nh_l * vd) % 128 == 0,
        "block128 GEMM requires K divisible by 128"
    );
    let shared_w8a8 = emit_config::active().glm_shared_w8a8;
    assert!(
        !shared_w8a8
            || (lin_fp8
                && crate::emit_is_amd()
                && crate::amd_target::active().1 == hwspec::IsaLevel::Gfx950),
        "PLOW_GLM_SHARED_W8A8 requires gfx950 and GLM_LINEAR_FP8 block-FP8 weights"
    );
    assert!(
        !shared_w8a8 || (h % 128 == 0 && imoe_l % 128 == 0),
        "shared block128 GEMM requires H and local intermediate divisible by 128"
    );
    assert!(
        !shared_w8a8 || !glm_shared_fold(c, enc),
        "PLOW_GLM_SHARED_W8A8 excludes shared-expert folding"
    );
    let [sh_gate, sh_xq, sh_xs, sh_hq, sh_hs] = if shared_w8a8 {
        [
            ac(b, "sh_gate", rows * imoe_l as u64 * BF16),
            ac(b, "sh_xq", rows * h as u64),
            ac(b, "sh_xs", rows * (h / 128) as u64 * F32),
            ac(b, "sh_hq", rows * imoe_l as u64),
            ac(b, "sh_hs", rows * (imoe_l / 128) as u64 * F32),
        ]
    } else {
        [TENSOR_NONE; 5]
    };
    let routed_w8a8 = emit_config::active().glm_routed_w8a8;
    assert!(
        !routed_w8a8
            || (lin_fp8
                && enc == MoeEnc::Fp8Blk
                && crate::emit_is_amd()
                && crate::amd_target::active().1 == hwspec::IsaLevel::Gfx950),
        "PLOW_GLM_ROUTED_W8A8 requires gfx950 and GLM_LINEAR_FP8 block-FP8 weights"
    );
    assert!(
        !routed_w8a8 || (h % 128 == 0 && imoe_l % 128 == 0 && tk > 0 && tk <= 8),
        "routed block128 requires aligned H/intermediate and topk1..8"
    );
    assert!(
        !routed_w8a8
            || (!c.ep
                && !fold
                && !native_moe
                && !emit_config::active().glm_moe_flat_decode
                && moe_pf_fuse(tk) == MoePfFuse::None),
        "PLOW_GLM_ROUTED_W8A8 excludes EP, shared folding, vendor MoE and fixed-point reduction"
    );
    let [routed_xq, routed_xs, routed_hq, routed_hs] = if pf_w8a8 && !glm_moe_pf_w8a8_split() {
        [
            ac(b, "routed_xq", rows * h as u64),
            ac(b, "routed_xs", rows * (h / 128) as u64 * F32),
            TENSOR_NONE,
            TENSOR_NONE,
        ]
    } else if routed_w8a8 {
        [
            ac(b, "routed_xq", rows * h as u64),
            ac(b, "routed_xs", rows * (h / 128) as u64 * F32),
            ac(b, "routed_hq", rows * tk as u64 * imoe_l as u64),
            ac(
                b,
                "routed_hs",
                rows * tk as u64 * (imoe_l / 128) as u64 * F32,
            ),
        ]
    } else {
        [TENSOR_NONE; 4]
    };
    // The checkpoint's weight namespace, from the cfg — NOT the literal `model.` these closures
    // used to carry. `kv.*` above stays compiler-owned and is deliberately not prefixed.
    let pfx = c.prefix.as_str();
    // NO `rows == 1` REFUSAL HERE ANY MORE, and the reason is a kernel that now exists rather than
    // a relaxed rule. This used to assert decode-only under `lin_fp8`, because the four handles
    // below are re-declared at 1 B/elt and only the DECODE emitters routed them to a block-fp8
    // opcode — a stacked blob would have read fp8 bytes as bf16 with no fault. Both prefill
    // emitters now route them to `GemmFp8Blk` (107); see `glm_linear_fp8`'s header.
    let fp8kv = glm_fp8_kv();
    let mut ckv = Vec::new();
    let mut krot = Vec::new();
    let mut kv_scale = Vec::new();
    let mut kidx = Vec::new();
    let mut kidx_pool = Vec::new();
    let mut kidx_pool_scale = Vec::new();
    let mut kidx_ring = Vec::new();
    let mut kidx_ring_score = Vec::new();
    let mut lw = Vec::new();
    // Rows of the shared latent KV cache THIS RANK holds. `local_capacity` is the identity at
    // DCP degree 1, so the replicated packet does not change by a byte. The indexer's `kidx`
    // cache stays replicated: its cross-rank combine is a distributed top-k, not an LSE merge.
    let dcp = emit_config::active().dcp_layout(c.tp);
    let kv_ctx =
        u32::try_from(dcp.local_capacity(u64::from(ctx))).expect("DCP local capacity fits u32");
    // DCP (`PLOW_DCP`): the owner-only write stages this step's rows, the owner gather assembles
    // the rows attention reads. Decode gathers the `[dbatch][itk]` DSA selection, prefill the
    // prefix `[ctx]` of the one prefilling sequence. See `emit_glm_dcp_*` and op_collective.h.
    let dcp_itk = c.index_topk.min(ctx) as u64;
    let dcp_t = |b: &mut Builder, n: &str, sz: u64| {
        if dcp.enabled() {
            b.tensor(&format!("act.dcp_{n}"), sz)
        } else {
            TENSOR_NONE
        }
    };
    let dcp_ckv_st = dcp_t(b, "ckv_st", rows * dk as u64);
    let dcp_krot_st = dcp_t(b, "krot_st", rows * dr as u64 * BF16);
    let dcp_scale_st = dcp_t(b, "scale_st", rows * 4);
    let dcp_gckv = dcp_t(b, "gckv", dbatch as u64 * dcp_itk * dk as u64);
    let dcp_gkrot = dcp_t(b, "gkrot", dbatch as u64 * dcp_itk * dr as u64 * BF16);
    let dcp_gscale = dcp_t(b, "gscale", dbatch as u64 * dcp_itk * 4);
    let dcp_glen = dcp_t(b, "glen", dbatch as u64 * I32);
    let has_prefill = prefill_rows.iter().any(|&t| t > 1) || rows > u64::from(dbatch);
    let dcp_pf = |b: &mut Builder, n: &str, sz: u64| {
        if has_prefill {
            dcp_t(b, n, sz)
        } else {
            TENSOR_NONE
        }
    };
    let dcp_pckv = dcp_pf(b, "pckv", ctx as u64 * dk as u64);
    let dcp_pkrot = dcp_pf(b, "pkrot", ctx as u64 * dr as u64 * BF16);
    let dcp_pscale = dcp_pf(b, "pscale", ctx as u64 * 4);
    for &l in layer_ids {
        let mla = c.is_softmax(l);
        // fp8 latent ([`glm_fp8_kv`]): 1 B/elt e4m3 plus one f32 scale per cached row, the K3
        // sizing exactly. bf16 keeps the historical 2 B/elt and no scale handle.
        ckv.push(if mla {
            b.tensor(
                &format!("kv.{l}.ckv"),
                dbatch as u64 * (kv_ctx * dk) as u64 * if fp8kv { 1 } else { BF16 },
            )
        } else {
            TENSOR_NONE
        });
        krot.push(if mla && dr > 0 {
            b.tensor(
                &format!("kv.{l}.krot"),
                dbatch as u64 * (kv_ctx * dr) as u64 * BF16,
            )
        } else {
            TENSOR_NONE
        });
        kv_scale.push(if mla && fp8kv {
            b.tensor(&format!("kv.{l}.scale"), dbatch as u64 * kv_ctx as u64 * 4)
        } else {
            TENSOR_NONE
        });
        // per-'full'-layer indexer key cache [ctx][DI] (accumulates like ckv/krot); shared layers none.
        let full = mla && idx_on && c.indexer_is_full(l);
        kidx.push(if full {
            b.tensor(
                &format!("kv.{l}.{}", if indexer_fp8 { "kidx_fp8" } else { "kidx" }),
                dbatch as u64 * ctx as u64 * if indexer_fp8 { 132 } else { di as u64 * BF16 },
            )
        } else {
            TENSOR_NONE
        });
        // `index_kpool>1` ONLY — see the field doc comments on `GlmTn`. `full` already gates
        // out 'shared' layers (they reuse the last full layer's selection, same as `kidx`).
        let pool_on = full && c.index_kpool > 1;
        let n_pools = ctx.div_ceil(c.index_kpool.max(1));
        kidx_pool.push(if pool_on {
            b.tensor(
                &format!("kv.{l}.kidx_pool"),
                dbatch as u64 * (n_pools * di) as u64,
            )
        } else {
            TENSOR_NONE
        });
        kidx_pool_scale.push(if pool_on {
            b.tensor(
                &format!("kv.{l}.kidx_pool_scale"),
                dbatch as u64 * n_pools as u64 * 4,
            )
        } else {
            TENSOR_NONE
        });
        kidx_ring.push(if pool_on {
            b.tensor(
                &format!("kv.{l}.kidx_ring"),
                dbatch as u64 * (c.index_kpool * di) as u64 * BF16,
            )
        } else {
            TENSOR_NONE
        });
        kidx_ring_score.push(if pool_on {
            b.tensor(
                &format!("kv.{l}.kidx_ring_score"),
                dbatch as u64 * (c.index_kpool * di) as u64 * BF16,
            )
        } else {
            TENSOR_NONE
        });
        let t = |b: &mut Builder, s: &str, sz: u64| b.tensor(&format!("{pfx}layers.{l}.{s}"), sz);
        // A MATMUL weight [N,K], sized for the packet's encoding: bf16 = 2 B/elt, MXFP4 = packed
        // fp4 at half a byte. `mxs` declares the matching E8M0 scale rows (one byte per 32 K), or
        // TENSOR_NONE off the MXFP4 arm. Keeping these two together is the point — a packed weight
        // whose scale handle was forgotten is a tensor the kernel reads as NULL.
        let tw = |b: &mut Builder, s: &str, n: u64, k: u64| match enc {
            MoeEnc::Mxfp4 => b.tensor(&format!("{pfx}layers.{l}.{s}"), n * k / 2),
            _ => b.tensor(&format!("{pfx}layers.{l}.{s}"), n * k * BF16),
        };
        let attn_tw = |b: &mut Builder, s: &str, n: u64, k: u64| {
            if c.quark_mixed {
                b.tensor(&format!("{pfx}layers.{l}.{s}"), n * k * BF16)
            } else {
                tw(b, s, n, k)
            }
        };
        let mxs = |b: &mut Builder, s: &str, n: u64, k: u64| {
            if enc == MoeEnc::Mxfp4 {
                b.tensor(
                    &format!("{pfx}layers.{l}.{s}_scale"),
                    n * k.div_ceil(MX_BLOCK as u64),
                )
            } else {
                TENSOR_NONE
            }
        };
        let dense = c.is_dense(l);
        // GLM_LINEAR_FP8: `o_proj` / shared-expert weights come from the checkpoint's block-fp8
        // bytes (1 B/elt) under a `.weight_fp8` name — the bf16 `.weight` still exists in the same
        // weight dir, so the two must not share a name — paired with the checkpoint's own
        // `[N/128][K/128]` f32 `weight_scale_inv` grid. Both names keep the projection substring
        // the host's column/row shard predicates match on, so the TP slicing of the weight and of
        // its scale grid needs no host change.
        let q8 = |b: &mut Builder, s: &str, n: u64, k: u64| {
            b.tensor(&format!("{pfx}layers.{l}.{s}.weight_fp8"), n * k)
        };
        let q8s = |b: &mut Builder, s: &str, n: u64, k: u64| {
            b.tensor(
                &format!("{pfx}layers.{l}.{s}.weight_scale_inv"),
                n.div_ceil(128) * k.div_ceil(128) * F32,
            )
        };
        let mat = |b: &mut Builder, s: &str, n: u64, k: u64| {
            if mla {
                attn_tw(b, s, n, k)
            } else {
                TENSOR_NONE
            }
        };
        let mats = |b: &mut Builder, s: &str, n: u64, k: u64| {
            if mla && !c.quark_mixed {
                mxs(b, s, n, k)
            } else {
                TENSOR_NONE
            }
        };
        // The 256 per-expert block-fp8 weights + scale grids are NOT declared as .pkt tensors: the
        // loader binds them by name-pattern (model.layers.{l}.mlp.experts.{e}.{proj}.weight[_scale_inv])
        // straight from the prepped dir, packs them, and fills expert_weight_table/expert_scale_table.
        // Declaring 75*256*6 handles would bloat the tensor table for zero emit benefit (the MoE ops
        // index the tables, never the individual expert handles). ib/hb below size the scale grids.
        let _ = (ib, db);
        // Weight tensors carry this rank's SHARDED byte size (the host binds the matching slice):
        //   column-parallel (q/v absorb, q_rope, shared+dense+expert gate/up) -> nh_l/imoe_l/di_l rows;
        //   row-parallel (o_proj, shared+dense down) -> nh_l/imoe_l/di_l input lanes. tp==1 => full.
        //   Replicated (norms, q_a_proj, kv_a_latent, k_rope, router, bias) keep full dims.
        assert!(
            emit_config::active().glm_rowsplit_arm()
                != Some(packet::devbuild::RowSplitArm::Replicated)
                || (enc != MoeEnc::Mxfp4 && !lin_fp8 && (!mla || dr > 0)),
            "PLOW_GLM_ROWBAND_ATTN requires bf16 q_absorb, q_rope and o_proj"
        );
        lw.push(GlmLW {
            qb: if mla && mla_w8a8 {
                t(b, "self_attn.q_b_proj.weight", 2048 * 2048)
            } else {
                TENSOR_NONE
            },
            qb_s: if mla && mla_w8a8 {
                t(b, "self_attn.q_b_proj.weight_scale_inv", 16 * 16 * F32)
            } else {
                TENSOR_NONE
            },
            wk: if mla && mla_w8a8 {
                t(b, "self_attn.derived.mla_fp8_tp8.wk.weight", 8 * 512 * 192)
            } else {
                TENSOR_NONE
            },
            wk_s: if mla && mla_w8a8 {
                t(b, "self_attn.derived.mla_fp8_tp8.wk.weight_scale", F32)
            } else {
                TENSOR_NONE
            },
            wv: if mla && mla_w8a8 {
                t(b, "self_attn.derived.mla_fp8_tp8.wv.weight", 8 * 256 * 512)
            } else {
                TENSOR_NONE
            },
            wv_s: if mla && mla_w8a8 {
                t(b, "self_attn.derived.mla_fp8_tp8.wv.weight_scale", F32)
            } else {
                TENSOR_NONE
            },
            kvb: if mla && emit_config::active().glm_mla_mha {
                t(b, "self_attn.kv_b_proj.weight", 8 * 448 * 512)
            } else {
                TENSOR_NONE
            },
            kvb_s: if mla && emit_config::active().glm_mla_mha {
                t(b, "self_attn.kv_b_proj.weight_scale_inv", 28 * 4 * F32)
            } else {
                TENSOR_NONE
            },
            qad_s: mats(b, "self_attn.q_a_proj.weight", ql as u64, h as u64),
            wqa_s: mats(
                b,
                "self_attn.derived.q_absorb.weight",
                (nh_l * dk) as u64,
                ql as u64,
            ),
            wqr_s: if mla && dr > 0 && !c.quark_mixed {
                mxs(
                    b,
                    "self_attn.derived.q_rope.weight",
                    (nh_l * dr) as u64,
                    ql as u64,
                )
            } else {
                TENSOR_NONE
            },
            ckvd_s: mats(
                b,
                "self_attn.derived.kv_a_latent.weight",
                dk as u64,
                h as u64,
            ),
            krotd_s: if mla && dr > 0 && !c.quark_mixed {
                mxs(b, "self_attn.derived.k_rope.weight", dr as u64, h as u64)
            } else {
                TENSOR_NONE
            },
            wo_s: if !mla || (c.quark_mixed && !oproj_w8a8) {
                TENSOR_NONE
            } else if lin_fp8 || (c.quark_mixed && oproj_w8a8) {
                q8s(b, "self_attn.o_proj", h as u64, (nh_l * vd) as u64)
            } else {
                mxs(b, "self_attn.o_proj.weight", h as u64, (nh_l * vd) as u64)
            },
            shg_s: if dense {
                TENSOR_NONE
            } else if lin_fp8 {
                q8s(b, "mlp.shared_experts.gate_proj", imoe_l as u64, h as u64)
            } else {
                mxs(
                    b,
                    "mlp.shared_experts.gate_proj.weight",
                    imoe_l as u64,
                    h as u64,
                )
            },
            shu_s: if dense {
                TENSOR_NONE
            } else if lin_fp8 {
                q8s(b, "mlp.shared_experts.up_proj", imoe_l as u64, h as u64)
            } else {
                mxs(
                    b,
                    "mlp.shared_experts.up_proj.weight",
                    imoe_l as u64,
                    h as u64,
                )
            },
            shd_s: if dense {
                TENSOR_NONE
            } else if lin_fp8 {
                q8s(b, "mlp.shared_experts.down_proj", h as u64, imoe_l as u64)
            } else {
                mxs(
                    b,
                    "mlp.shared_experts.down_proj.weight",
                    h as u64,
                    imoe_l as u64,
                )
            },
            gin: if mla {
                t(b, "input_layernorm.weight", h as u64 * BF16)
            } else {
                TENSOR_NONE
            },
            qad: mat(b, "self_attn.q_a_proj.weight", ql as u64, h as u64),
            gqa: if mla {
                t(b, "self_attn.q_a_layernorm.weight", ql as u64 * BF16)
            } else {
                TENSOR_NONE
            },
            wqa: mat(
                b,
                "self_attn.derived.q_absorb.weight",
                (nh_l * dk) as u64,
                ql as u64,
            ),
            wqr: if mla && dr > 0 {
                attn_tw(
                    b,
                    "self_attn.derived.q_rope.weight",
                    (nh_l * dr) as u64,
                    ql as u64,
                )
            } else {
                TENSOR_NONE
            },
            ckvd: mat(
                b,
                "self_attn.derived.kv_a_latent.weight",
                dk as u64,
                h as u64,
            ),
            gkva: if mla {
                t(b, "self_attn.kv_a_layernorm.weight", dk as u64 * BF16)
            } else {
                TENSOR_NONE
            },
            krotd: if mla && dr > 0 {
                attn_tw(b, "self_attn.derived.k_rope.weight", dr as u64, h as u64)
            } else {
                TENSOR_NONE
            },
            // W_uv stays bf16 under EVERY encoding: MLA_MERGE_FOLD / O_UV_FOLD take it as
            // `const bf16*` with no encoding parameter, so there is nowhere to put an fp4 form.
            // It is DERIVED by host weight-prep (a fold of kv_b_proj), not a checkpoint tensor, so
            // a bf16 copy exists whatever the checkpoint stores — unlike the expert weights, where
            // fp4 bytes read as bf16 would be noise. Recorded as an explicit exception rather than
            // hidden; see `mla_mxfp4_wuv_is_the_declared_exception`.
            wuv: if mla {
                t(
                    b,
                    "self_attn.derived.v_absorb.weight",
                    (nh_l * dk * vd) as u64 * BF16,
                )
            } else {
                TENSOR_NONE
            },
            // `full == want` in `crates/plowrt/src/asset/shard.rs`'s `slice_for` turns this
            // tensor's normally-Column shard into Replicated (the same mechanism Kimi-K3's
            // shared-expert weights already use), so no new binding-path code is needed to
            // present all `nh` heads. See `GlmLw::wuv_full`.
            wuv_full: if mla
                && (emit_config::active().glm_rowsplit_arm()
                    == Some(packet::devbuild::RowSplitArm::AllToAll)
                    || (emit_config::active().glm_dsa_pf_a2a && tp > 1))
                && glm_rowsplit_attn_eligible(c, l, full)
            {
                t(
                    b,
                    "self_attn.derived.v_absorb.weight",
                    (nh * dk * vd) as u64 * BF16,
                )
            } else {
                TENSOR_NONE
            },
            wqa_full: if mla
                && emit_config::active().glm_dsa_pf_a2a
                && tp > 1
                && glm_rowsplit_attn_eligible(c, l, full)
            {
                t(
                    b,
                    "self_attn.derived.q_absorb.weight",
                    (nh * dk * ql) as u64 * BF16,
                )
            } else {
                TENSOR_NONE
            },
            wo: if !mla {
                TENSOR_NONE
            } else if lin_fp8 || (c.quark_mixed && oproj_w8a8) {
                q8(b, "self_attn.o_proj", h as u64, (nh_l * vd) as u64)
            } else {
                attn_tw(b, "self_attn.o_proj.weight", h as u64, (nh_l * vd) as u64)
            },
            // bf16 under every encoding, like W_uv (its factor): the fused arm is bf16-GEMM
            // only, and the weight is DERIVED (prep multiplies the bf16 pair), never a
            // checkpoint quantization. Declared only when the arm emits — TENSOR_NONE keeps
            // every non-ofold blob byte-identical.
            wofold: if mla && glm_ofold(enc) {
                t(
                    b,
                    "self_attn.derived.o_fold.weight",
                    h as u64 * (nh_l * dk) as u64 * BF16,
                )
            } else {
                TENSOR_NONE
            },
            gpost: t(b, "post_attention_layernorm.weight", h as u64 * BF16),
            wr: if dense {
                TENSOR_NONE
            } else if c.quark_mixed {
                t(b, "mlp.gate.weight", e as u64 * h as u64 * BF16)
            } else {
                tw(b, "mlp.gate.weight", e as u64, h as u64)
            },
            wr_s: if dense || c.quark_mixed {
                TENSOR_NONE
            } else {
                mxs(b, "mlp.gate.weight", e as u64, h as u64)
            },
            bias: if dense {
                TENSOR_NONE
            } else {
                t(b, "mlp.gate.e_score_correction_bias", e as u64 * F32)
            },
            shg: if dense {
                TENSOR_NONE
            } else if lin_fp8 {
                q8(b, "mlp.shared_experts.gate_proj", imoe_l as u64, h as u64)
            } else {
                tw(
                    b,
                    "mlp.shared_experts.gate_proj.weight",
                    imoe_l as u64,
                    h as u64,
                )
            },
            shu: if dense {
                TENSOR_NONE
            } else if lin_fp8 {
                q8(b, "mlp.shared_experts.up_proj", imoe_l as u64, h as u64)
            } else {
                tw(
                    b,
                    "mlp.shared_experts.up_proj.weight",
                    imoe_l as u64,
                    h as u64,
                )
            },
            shd: if dense {
                TENSOR_NONE
            } else if lin_fp8 {
                q8(b, "mlp.shared_experts.down_proj", h as u64, imoe_l as u64)
            } else {
                tw(
                    b,
                    "mlp.shared_experts.down_proj.weight",
                    h as u64,
                    imoe_l as u64,
                )
            },
            // `_sf` under PLOW_GLM_MOE_SHARED_FOLD: same [E][3] u64 layout, one entry LONGER, and
            // its last entry is the SHARED expert. The suffix is the whole signal the loader gets
            // — `bind_packed_experts` resolves `{gate,up,down}` for entry `n_exp` under
            // `shared_experts.` instead of `experts.{e}.` — and it follows the `_ep` / `_pf` /
            // `_moe2` companion-table convention already in this table.
            ewt: if dense {
                TENSOR_NONE
            } else if fold {
                t(b, "mlp.expert_weight_table_sf", (e_all * 3) as u64 * 8)
            } else {
                t(b, "mlp.expert_weight_table", (e * 3) as u64 * 8)
            },
            est: if dense {
                TENSOR_NONE
            } else if fold {
                t(b, "mlp.expert_scale_table_sf", (e_all * 3) as u64 * 8)
            } else {
                t(b, "mlp.expert_scale_table", (e * 3) as u64 * 8)
            },
            _ewt_moe2: if dense
                || enc != MoeEnc::Mxfp4
                || imoe_e != 384
                || h % 16 != 0
                || !emit_config::active().moe_stage2_lean
            {
                TENSOR_NONE
            } else {
                t(b, "mlp.expert_weight_table_moe2", (e * 3) as u64 * 8)
            },
            _est_moe2: if dense
                || enc != MoeEnc::Mxfp4
                || imoe_e != 384
                || h % 16 != 0
                || !emit_config::active().moe_stage2_lean
            {
                TENSOR_NONE
            } else {
                t(b, "mlp.expert_scale_table_moe2", (e * 3) as u64 * 8)
            },
            ewt_ai: if dense || !glm_aiter_gfx950(c, b.n_cu(), enc) {
                TENSOR_NONE
            } else if fold {
                t(b, "mlp.expert_weight_table_sf_ai", (e_all * 3) as u64 * 8)
            } else {
                t(b, "mlp.expert_weight_table_ai", (e * 3) as u64 * 8)
            },
            // Dense-FFN weights. Block-fp8 keeps the checkpoint's own byte layout and its
            // [N/128][K/128] f32 `weight_scale_inv` grid; MXFP4 halves the weight and swaps the
            // grid for E8M0 rows. `mxd`/`mxd_s` pick per encoding so the two never disagree.
            //
            // BF16 IS ITS OWN ARM, and it has to be. The catch-all used to size every non-MXFP4
            // dense weight at ONE byte per element and declare a `weight_scale_inv` beside it,
            // which is block-fp8's layout, not bf16's. Kimi-K2.7-Code's `ignore` list excludes
            // `mlp.(gate|up|gate_up|down)_proj` from quantization, so its dense weights really
            // are BF16 [18432, 7168] with no scale grid at all -- and the catch-all declared
            // 132,120,576 bytes for a 264,241,152-byte tensor. The grouped prefill arm, correctly
            // told `fp8=0`, then read two bytes per element out of a half-sized allocation and
            // walked off the end: `Memory access fault by GPU node-8 ... Reason: Unknown` on the
            // dense block, while the MoE block in the same lease ran clean. Sizing follows the
            // encoding here so a bf16 dense layer cannot be handed an fp8 footprint again.
            dgate: if dense {
                match enc {
                    MoeEnc::Mxfp4 => t(b, "mlp.gate_proj.weight", (di_l * h) as u64 / 2),
                    MoeEnc::Bf16 => t(b, "mlp.gate_proj.weight", (di_l * h) as u64 * BF16),
                    _ => t(b, "mlp.gate_proj.weight", (di_l * h) as u64),
                }
            } else {
                TENSOR_NONE
            },
            dgate_s: if dense {
                match enc {
                    MoeEnc::Mxfp4 => mxs(b, "mlp.gate_proj.weight", di_l as u64, h as u64),
                    // bf16 dense carries NO scale grid; declaring one invents a tensor the
                    // checkpoint does not have and desynchronises the arm from the weight.
                    MoeEnc::Bf16 => TENSOR_NONE,
                    _ => t(
                        b,
                        "mlp.gate_proj.weight_scale_inv",
                        (db_l * hb) as u64 * F32,
                    ),
                }
            } else {
                TENSOR_NONE
            },
            dup: if dense {
                match enc {
                    MoeEnc::Mxfp4 => t(b, "mlp.up_proj.weight", (di_l * h) as u64 / 2),
                    MoeEnc::Bf16 => t(b, "mlp.up_proj.weight", (di_l * h) as u64 * BF16),
                    _ => t(b, "mlp.up_proj.weight", (di_l * h) as u64),
                }
            } else {
                TENSOR_NONE
            },
            dup_s: if dense {
                match enc {
                    MoeEnc::Mxfp4 => mxs(b, "mlp.up_proj.weight", di_l as u64, h as u64),
                    MoeEnc::Bf16 => TENSOR_NONE,
                    _ => t(b, "mlp.up_proj.weight_scale_inv", (db_l * hb) as u64 * F32),
                }
            } else {
                TENSOR_NONE
            },
            ddown: if dense {
                match enc {
                    MoeEnc::Mxfp4 => t(b, "mlp.down_proj.weight", (h * di_l) as u64 / 2),
                    MoeEnc::Bf16 => t(b, "mlp.down_proj.weight", (h * di_l) as u64 * BF16),
                    _ => t(b, "mlp.down_proj.weight", (h * di_l) as u64),
                }
            } else {
                TENSOR_NONE
            },
            ddown_s: if dense {
                match enc {
                    MoeEnc::Mxfp4 => mxs(b, "mlp.down_proj.weight", h as u64, di_l as u64),
                    MoeEnc::Bf16 => TENSOR_NONE,
                    _ => t(
                        b,
                        "mlp.down_proj.weight_scale_inv",
                        (hb * db_l) as u64 * F32,
                    ),
                }
            } else {
                TENSOR_NONE
            },
            // Only a PREFILL emit (`rows > 1`) runs the dense FFN on the grouped arms, so only a
            // prefill emit declares the tables. A decode-only blob declares neither and is
            // therefore byte-identical to one emitted before this path existed.
            dwt: if dense && rows > 1 {
                t(b, "mlp.dense_weight_table", 3 * 8)
            } else {
                TENSOR_NONE
            },
            dst: if dense
                && rows > 1
                && (enc == MoeEnc::Fp8Blk || (enc == MoeEnc::Mxfp4 && c.quark_mixed))
            {
                t(b, "mlp.dense_scale_table", 3 * 8)
            } else {
                TENSOR_NONE
            },
            // Both projections bind BF16 here, dequantizing checkpoint FP8 at load.
            // This is NOT vLLM 0.29 dtype parity: its fused wk/weights_proj is BF16,
            // but wq_b retains quant_config and uses FP8 activation quantization.
            // k_norm weight/bias + weights_proj are bf16 too. REPLICATED across TP ranks (the
            // indexer is tiny and its idx is head-shared). Only bound on 'full' layers with the
            // DSA gate on.
            iwqb: if full && !indexer_wq_w8a8 {
                // The byte count describes the bound tensor, not checkpoint storage.
                // asset::dsa_indexer validates and dequantizes its block scale grid.
                t(
                    b,
                    "self_attn.indexer.wq_b.weight",
                    (hi * di * ql) as u64 * BF16,
                )
            } else {
                TENSOR_NONE
            },
            iwk: if full {
                t(b, "self_attn.indexer.wk.weight", (di * h) as u64 * BF16)
            } else {
                TENSOR_NONE
            },
            iknw: if full {
                t(b, "self_attn.indexer.k_norm.weight", di as u64 * BF16)
            } else {
                TENSOR_NONE
            },
            iknb: if full {
                t(b, "self_attn.indexer.k_norm.bias", di as u64 * BF16)
            } else {
                TENSOR_NONE
            },
            // `iwp` (bf16, GLM-5.2's `IndexScore`) and `iwp_f32` (f32, GLM-5.3-Flash's
            // `IndexScoreKpool` — see the field doc comment) bind the SAME checkpoint name
            // under mutually exclusive gates: a 'full' layer runs one indexer variant or the
            // other, never both, so there is no name collision despite the shared source tensor.
            iwp: if full && c.index_kpool <= 1 {
                t(
                    b,
                    "self_attn.indexer.weights_proj.weight",
                    (hi * h) as u64 * BF16,
                )
            } else {
                TENSOR_NONE
            },
            // Bare nn.Parameter names (no ".weight") — see the field doc comments.
            ikpg: if full && c.index_kpool > 1 {
                t(
                    b,
                    "self_attn.indexer.index_kpool_compress_gate",
                    (di * h) as u64 * BF16,
                )
            } else {
                TENSOR_NONE
            },
            ikpa: if full && c.index_kpool > 1 {
                t(
                    b,
                    "self_attn.indexer.index_kpool_compress_ape",
                    (c.index_kpool * di) as u64 * F32,
                )
            } else {
                TENSOR_NONE
            },
            iwp_f32: if full && c.index_kpool > 1 {
                t(
                    b,
                    "self_attn.indexer.weights_proj.weight",
                    (hi * h) as u64 * F32,
                )
            } else {
                TENSOR_NONE
            },
            blk_qad: if mla && blk.q_a {
                q8(b, "self_attn.q_a_proj", ql as u64, h as u64)
            } else {
                TENSOR_NONE
            },
            qkva: if mla && qkva_w8a8 {
                q8(
                    b,
                    "self_attn.fused_qkv_a_proj",
                    (ql + dk + dr) as u64,
                    h as u64,
                )
            } else {
                TENSOR_NONE
            },
            qkva_cat: if mla
                && emit_config::active().glm_pf_qkva_group
                && dr == 0
                && !qkva_w8a8
                && !blk.any()
                && enc != MoeEnc::Mxfp4
                && !c.quark_mixed
                && crate::emit_is_amd()
                && crate::amd_target::active().1 == hwspec::IsaLevel::Gfx950
            {
                t(
                    b,
                    "self_attn.derived.qkv_a_cat.weight",
                    (ql + dk) as u64 * h as u64 * BF16,
                )
            } else {
                TENSOR_NONE
            },
            qkva_s: if mla && qkva_w8a8 {
                q8s(
                    b,
                    "self_attn.fused_qkv_a_proj",
                    (ql + dk + dr) as u64,
                    h as u64,
                )
            } else {
                TENSOR_NONE
            },
            blk_qad_s: if mla && blk.q_a {
                q8s(b, "self_attn.q_a_proj", ql as u64, h as u64)
            } else {
                TENSOR_NONE
            },
            blk_ckvd: if mla && blk.kv_a {
                q8(b, "self_attn.derived.kv_a_latent", dk as u64, h as u64)
            } else {
                TENSOR_NONE
            },
            blk_ckvd_s: if mla && blk.kv_a {
                q8s(b, "self_attn.derived.kv_a_latent", dk as u64, h as u64)
            } else {
                TENSOR_NONE
            },
            blk_iwqb: if full && indexer_wq_w8a8 {
                t(b, "self_attn.indexer.wq_b.weight", (hi * di * ql) as u64)
            } else if full && blk.wq_b {
                q8(b, "self_attn.indexer.wq_b", (hi * di) as u64, ql as u64)
            } else {
                TENSOR_NONE
            },
            blk_iwqb_s: if full && (blk.wq_b || indexer_wq_w8a8) {
                q8s(b, "self_attn.indexer.wq_b", (hi * di) as u64, ql as u64)
            } else {
                TENSOR_NONE
            },
            blk_wo: if mla && blk.o_proj {
                q8(b, "self_attn.o_proj", h as u64, (nh_l * vd) as u64)
            } else {
                TENSOR_NONE
            },
            blk_wo_s: if mla && blk.o_proj {
                q8s(b, "self_attn.o_proj", h as u64, (nh_l * vd) as u64)
            } else {
                TENSOR_NONE
            },
        });
    }

    let blk_width = if oproj_w8a8 { nh_l * vd } else { h };
    let blk_xq = if blk.any() || oproj_w8a8 {
        ac(b, "blk_xq", rows * blk_width as u64)
    } else {
        TENSOR_NONE
    };
    let blk_xs = if blk.any() || oproj_w8a8 {
        ac(b, "blk_xs", rows * (blk_width / 128) as u64 * F32)
    } else {
        TENSOR_NONE
    };
    let blk_bias = if blk.any() {
        ac(b, "blk_bias", h as u64 * F32)
    } else {
        TENSOR_NONE
    };
    let blk_oproj_parts = if oproj_w8a8 && h == 6144 && blk_width == 2048 {
        ["blk_oproj_part1", "blk_oproj_part2", "blk_oproj_part3"]
            .map(|name| ac(b, name, rows.min(16) * h as u64 * BF16))
    } else {
        [TENSOR_NONE; 3]
    };
    GlmTn {
        ids,
        pos,
        kvlen,
        parked,
        cos,
        sin,
        emb,
        fin,
        head,
        x,
        xn,
        qkva_xq,
        qkva_xs,
        qb,
        qb_xq,
        qb_xs,
        kvx,
        ckv_xq,
        ckv_xs,
        qlr,
        qlat,
        ckvraw,
        qa,
        qrr,
        qr,
        krr,
        opart,
        mlpart,
        olat,
        oat,
        qa_rs,
        qr_rs,
        oat_rs,
        qa_tp,
        attn,
        xmid,
        xn2,
        tab,
        rlogit,
        shfu,
        shfu_up,
        sh_gate,
        sh_xq,
        sh_xs,
        sh_hq,
        sh_hs,
        routed_xq,
        routed_xs,
        routed_hq,
        routed_hs,
        shared,
        fu,
        dfu,
        dfu_up,
        part,
        xnext,
        logits,
        amax,
        og_tp,
        dg_tp,
        // Slot A is [0, rows*h*2); slot B starts where it ends. `rows == 1` (a decode-only emit)
        // gives `h*2`, the value every shipped decode blob already carries.
        slot_b: rows as u32 * h * BF16 as u32,
        h2_tp,
        ug_tp,
        xe_tp,
        rt_tp,
        dcp,
        kv_ctx,
        // The DCP record slot follows every partial slot the host lays out for this packet:
        // 3 (`PARTIAL_SLOTS`) or 6 under the sequence-parallel seams (row-split is refused).
        dcp_slot: if sp_seams { 6 } else { 3 } * (rows as u32 * h * BF16 as u32),
        dcp_ckv_st,
        dcp_krot_st,
        dcp_scale_st,
        dcp_gckv,
        dcp_gkrot,
        dcp_gscale,
        dcp_glen,
        dcp_pckv,
        dcp_pkrot,
        dcp_pscale,
        meta,
        row_token,
        row_partidx,
        row_gate,
        fu_g,
        fu_scale,
        blk_xq,
        blk_xs,
        blk_bias,
        blk_oproj_parts,
        qidx_pf,
        kidx_pf,
        widx_pf,
        iscore_pf,
        iidx_pf,
        iuni,
        iumask,
        qidx,
        kidx_raw,
        kidx_normed,
        widx,
        iscore,
        iidx,
        ighist,
        igctl,
        ibits,
        icand,
        icos,
        isin,
        gate_score,
        q_fp8,
        q_scale,
        widx_f32,
        iidx_pool,
        gate_score_pf,
        q_fp8_pf,
        q_scale_pf,
        widx_f32_pf,
        iidx_pool_pf,
        ckv,
        krot,
        kv_scale,
        kidx,
        kidx_pool,
        kidx_pool_scale,
        kidx_ring,
        kidx_ring_score,
        lw,
    }
}
