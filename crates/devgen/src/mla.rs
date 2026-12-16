//! MLA + MoE emit family: GLM-5.2 / Kimi K2.7 / DeepSeek-V3 (shared MLA+MoE emit)
//! and Nemotron-3 (Mamba-2 hybrid). Split out of `lib.rs` (module breakdown). All
//! are `--block` extraction on this path; `run_verified` dispatches on model_type.
use std::path::Path;

use packet::dev::{DevOp, TENSOR_NONE, TENSOR_NONE_I, WG_THREADS, WG_WAVES};
use packet::devbuild::{Builder, Model};
use packet::rope::{GenTensor, RopeScale};
use serde_json::Value;

use super::*;
use crate::block::{parse_block, write_block_descriptor};

/// The design notes. `H`/`NH`/`DK`(kv_lora)/`QL`(q_lora)/`QN`(qk_nope)/`DR`(qk_rope)/
/// `VD`(v_head) name the MLA geometry the kernels carry as compile-time operands.
#[derive(Clone)]
pub(crate) struct GlmCfg {
    layers: u32,  // 78 (layer 78 = MTP head, skipped)
    hidden: u32,  // H 6144
    heads: u32,   // NH 64
    kv_lora: u32, // DK 512 (latent cache width)
    q_lora: u32,  // QL 2048
    qk_nope: u32, // QN 192 (absorbed into the latent)
    qk_rope: u32, // DR 64  (partial rope, interleaved)
    v_head: u32,  // VD 256
    vocab: u32,   // 154880
    eps: f32,     // 1e-5
    n_exp: u32,   // E 256 routed experts
    top_k: u32,   // 8
    // GROUP-LIMITED ROUTING (DeepSeek noaux_tc). Experts are partitioned into `n_group` contiguous
    // groups, each scored by the SUM OF ITS TOP-2 biased scores; the top `topk_group` groups are
    // kept and the top-k runs only inside them. `n_group <= 1` makes the rule the identity, which is
    // why GLM-5.2 (n_group=1) matched its HF oracle while the flat top-k was the only thing
    // implemented — and why Kimi/DeepSeek, which DO group, were selecting a different expert set.
    n_group: u32,
    topk_group: u32,
    moe_inter: u32,     // IMOE 2048 (per-expert intermediate)
    dense_inter: u32,   // 12288 (layers < first_k_dense)
    first_k_dense: u32, // 3 (layers 0,1,2 dense FFN; 3-77 MoE)
    route_scale: f32,   // 2.5 (routed_scaling_factor)
    attn_scale: f32,    // 1/sqrt(qk_head_dim = qk_nope+qk_rope = 256) = 0.0625
    /// Interleaved partial-RoPE theta for the `qk_rope` decoupled dims, or `None` for a **NoPE**
    /// MLA (`mla_use_nope`), where those dims are carried as extra CONTENT dims and never rotated.
    ///
    /// `Option`, and not defaulted, on purpose. This field read `v["rope_theta"].as_f64()
    /// .unwrap_or(8_000_000.0)`, which is wrong in both directions:
    ///
    /// * a NoPE checkpoint (Kimi-K3 sets `mla_use_nope: true` and ships no `rope_theta` at all)
    ///   picked up GLM's 8e6 and had a rotation applied that its own modeling code cannot express
    ///   — `self.rotary_emb = None`, `assert self.use_nope`. Plausible logits, wrong model;
    /// * and GLM-5.2 itself has NO top-level `rope_theta` either — transformers 5.x moved it to
    ///   `rope_parameters.rope_theta` — so the shipping model was riding the literal `8_000_000.0`
    ///   in this file. It happens to be the right number, which is exactly why nobody noticed; a
    ///   GLM variant retrained at a different theta would have been silently wrong.
    ///
    /// `cfg_glm` now REFUSES rather than defaulting, and [`GlmCfg::rope_theta`] is the only reader.
    rope_theta: Option<f64>,
    /// The RoPE frequency-scaling scheme, materialised into the cos/sin tables.
    /// `RopeScale::None` for GLM / a plain MLA checkpoint; `YarnDeepSeek` for the
    /// DeepSeek/Kimi family, whose `mscale` handling `require_mla_rope` validates.
    rope_scale: packet::rope::RopeScale,
    /// The namespace this checkpoint's weights live under, `.`-terminated — `model.` for GLM /
    /// DeepSeek / Kimi-K2.7, `language_model.model.` for a multimodal wrapper like Kimi-K3.
    ///
    /// A cfg PROPERTY, mirroring `Cfg::prefix` on the Gemma path, because it belongs to the
    /// checkpoint and not to this file. `declare_glm` used to spell `format!("model.layers.…")`
    /// at eight sites; a checkpoint under a wrapper prefix would have had every one of those
    /// names wrong at once, and the loader's answer to a name it cannot find used to be a zero
    /// fill rather than an error (see `packet::names`).
    prefix: String,
    tp: u32,
    // EP (expert-parallel) over the same `tp` world: attention/shared/dense stay TP-sharded (the
    // "floor" is parallelized), but the ROUTED experts are distributed WHOLE across ranks (256/tp
    // per rank, full moe_inter width — no CU-starve) instead of TP-sliced. Each rank fires only its
    // LOCAL chosen experts (host binds local expert bases, NULL for remote; the kernel skips a null
    // base). The combine XReduce (already summing shared partials over tp) folds the per-rank whole-
    // expert partials in the SAME collective — no new op. See the design notes.
    ep: bool,
    // Collapse the per-slot expert packets (2*top_k) into 2 grouped packets (ops 48/49) — the op-count
    // lever for M=1 decode. Bit-identical output; block-fp8 only.
    group: bool,
    // DSA lightning indexer (GlmMoeDsa). ctx>2048 => indexer->select->gather; ctx<=2048 => dense.
    index_heads: u32, // index_n_heads = 32
    index_dim: u32,   // index_head_dim = 128 (rope on the first qk_rope=64; pass the rest)
    index_topk: u32,  // index_topk = 2048
    /// Indexer key-cache pool granularity (`index_kpool`). `1` (every model shipping today) means
    /// the dense per-token cache/selection GLM-5.2 already runs — `emit_glm_dsa_{decode,prefill}_
    /// select` take their existing, unpooled path unconditionally. GLM-5.3-Flash sets this to `4`:
    /// the indexer key cache holds one softmax-pooled + Hadamard-rotated fp8 vector per `index_kpool`
    /// consecutive tokens (`DsaPoolCompress`/`DsaPoolExpand`, packet ops 123/124), not one per token.
    /// Selection then runs at pool granularity (`n_pools = ctx/index_kpool`,
    /// `top_k' = index_topk/index_kpool`) and is expanded back to token ids before the gather.
    index_kpool: u32,
    indexer_full: Vec<bool>, // per-layer: true='full' (owns an indexer), false='shared' (reuse last full)
    /// Empty means every layer uses MLA. Otherwise true marks the layers whose attention weights
    /// and KV cache exist; GLM5-Next uses KDA on the false entries.
    softmax_layers: Vec<bool>,
    // Whether this arch HAS the DSA lightning indexer at all. GLM-5.2 (glm_moe_dsa) => true.
    // Kimi K2.7 / DeepSeek-V3 are plain MLA (NO indexer), so `has_dsa=false` holds the DSA gate off
    // at EVERY ctx — declare_glm allocates no indexer scratch and emit_glm_mla stays on FlashMlaDecode
    // (the dense MLA path), reusing the same emit as GLM below the crossover.
    has_dsa: bool,
    quark_mixed: bool,
    // `swiglu_limit` (GLM-5.3-Flash: 10.0): every GLU is `silu(min(g, L)) * clamp(u, ±L)`. None =
    // plain SiLU (GLM-5.2 / Kimi), byte-identical to the emit before the field existed.
    swiglu_limit: Option<f32>,
}
impl GlmCfg {
    /// A config valid for [`emit_glm_moe_ffn_prefill`] AND NOTHING ELSE.
    ///
    /// That body reads nine fields. The other twenty-three describe an attention stack this
    /// caller is not emitting, and they are left at zero rather than at a plausible-looking
    /// value: a zero `heads` or an empty `softmax_layers` fails loudly the moment some other
    /// emitter is handed this, which is the point. DeepSeek-V4.1 uses it to run its routed
    /// experts through GLM's measured prefill MoE instead of growing a second copy.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_only(
        hidden: u32,
        n_exp: u32,
        top_k: u32,
        moe_inter: u32,
        tp: u32,
        ep: bool,
        route_scale: f32,
        n_group: u32,
        topk_group: u32,
    ) -> Self {
        Self {
            hidden,
            n_exp,
            top_k,
            moe_inter,
            tp,
            ep,
            quark_mixed: false,
            route_scale,
            n_group,
            topk_group,
            layers: 0,
            heads: 0,
            kv_lora: 0,
            q_lora: 0,
            qk_nope: 0,
            qk_rope: 0,
            v_head: 0,
            vocab: 0,
            eps: 0.0,
            dense_inter: 0,
            first_k_dense: 0,
            attn_scale: 0.0,
            rope_theta: None,
            rope_scale: packet::rope::RopeScale::None,
            prefix: String::new(),
            group: false,
            index_heads: 0,
            index_dim: 0,
            index_topk: 0,
            index_kpool: 0,
            indexer_full: Vec::new(),
            softmax_layers: Vec::new(),
            has_dsa: false,
            swiglu_limit: None,
        }
    }

    fn expert_shard_layout(&self) -> Option<packet::moe_ep::Moe2dLayout> {
        if !self.ep {
            return None;
        }
        assert!(self.tp > 1, "GLM_EP requires a multi-rank TP world");
        let layout = packet::moe_ep::Moe2dLayout {
            world_size: self.tp,
            expert_degree: self.tp,
        };
        layout
            .validate(self.n_exp, self.moe_inter)
            .unwrap_or_else(|reason| {
                panic!("GLM_EP expert-id shard geometry is invalid: {reason}")
            });
        Some(layout)
    }

    /// Full per-head qk width = nope + rope = 256. The attention softmax scale is
    /// 1/sqrt of THIS (0.0625) — NOT 1/sqrt(128); the absorbed MLA keeps the full-width scale.
    fn qk_head(&self) -> u32 {
        self.qk_nope + self.qk_rope
    }
    /// The RoPE theta, or a refusal. The MLA emit is CONDITIONAL on this being present, and the
    /// condition is enforced here rather than at the four `HeadNormRope` sites, because the k-side
    /// one is not a rotation that can simply be dropped — see the message.
    ///
    /// `require_mla_rope` fires first, at config-parse time, so in practice this is unreachable;
    /// it exists so a future cfg constructed in code cannot route a NoPE model into the rope emit.
    fn rope_theta(&self) -> f64 {
        self.rope_theta.unwrap_or_else(|| {
            panic!(
                "MLA NoPE reached the RoPE emit. This cfg carries no rope_theta \
                 (`mla_use_nope`), so there is no rotation to apply — but DROPPING the two \
                 HeadNormRope ops is NOT the emit: the k-side one at mla.rs `emit_glm_mla` is \
                 also the only writer of the `kv.{{l}}.krot` cache row (t[0] = n.krot[slot], \
                 t[1] = n.krr) — and the instruction the AMD loader's kv_row_writer scan and \
                 runtime/tests/glm52_decode.c both LOOK FOR to patch that row's position each \
                 step. Remove it and the rope half of every cached key stays uninitialised while \
                 FlashMlaDecode keeps reading it at i[5], and the layer silently drops out of the \
                 KV-row-writer list — garbage that grows with context and never faults. A NoPE \
                 MLA needs a raw row-write into krot (or an identity cos=1/sin=0 table, which \
                 makes HeadNormRope an exact copy); until one exists the emit refuses. See \
                 `require_mla_rope`."
            )
        })
    }
    /// Layers `[0, first_k_dense)` are dense-FFN (intermediate 12288); the rest are MoE.
    fn is_dense(&self, layer: u32) -> bool {
        layer < self.first_k_dense
    }
    fn is_softmax(&self, layer: u32) -> bool {
        self.softmax_layers.is_empty()
            || self
                .softmax_layers
                .get(layer as usize)
                .copied()
                .unwrap_or(false)
    }
    /// DSA gate: sparse (indexer->select->gather) only above the dense-attention CROSSOVER — the ctx
    /// where the gather's FIXED per-full-layer overhead (indexer score + top-k select on 21 layers)
    /// plus the constant top_k=2048 gather flash first UNDERCUTS the ctx-linear dense flash. MEASURED
    /// on the real full 78-layer model (TP4, MI350X 4-7, median-11) AFTER the MFMA-indexer + 32-WG-select
    /// interp wiring: gather tpot is flat ~48.6ms; dense grows ~0.136ms/1k-ctx from 41.4ms@16k, so the
    /// two cross at ~69k (BEFORE the wiring: ~91k). Below the crossover the whole-model tpot is
    /// MoE/projection-floor-dominated (~40ms) and dense-flash is cheap, so gather LOSES (0.85-0.90x
    /// across 16-32k) — those ctx are gated to dense, the measured winner. `CROSSOVER=65536` keeps the
    /// 16k-32k band (and up to 64k) on dense and arms gather only where it wins. NOTE: this is the TP4
    /// crossover (the session's GPU budget is 4 cards); a TP8 deployment halves the parallel floor and
    /// per-rank attention shrinks, lowering the crossover — recalibrate with an 8-GPU sweep before
    /// serving TP8 (design-doc projection puts the TP8 band nearer the crossover).
    /// PLOW_GLM_DSA=0 forces the dense path even at long ctx (the apples-to-apples decode baseline).
    fn dsa(&self, ctx: u32) -> bool {
        const CROSSOVER: u32 = 65536; // measured full-model TP4 dense/gather crossover (~69k, rounded)
        let crossover = match emit_config::active().glm_dsa.as_deref() {
            Some("1") | Some("topk") => self.index_topk,
            Some("crossover") | Some("65536") => CROSSOVER,
            Some(v) if v.parse::<u32>().is_ok() => v.parse::<u32>().unwrap(),
            _ if emit_config::active().glm_mla_bf16_ps => self.index_topk,
            _ => CROSSOVER,
        };
        let on = self.has_dsa
            && ctx > crossover
            && emit_config::active().glm_dsa.as_deref() != Some("0");
        if on {
            // THE ONE GATE every DSA arming passes through, so the geometry check lives here rather
            // than at each of the four sites that consume `index_heads`/`index_dim`.
            //
            // `cfg_glm` PARSES `index_n_heads`/`index_head_dim` out of config.json with no
            // validation, but the kernel does not read them: `interp.hip`'s INDEX_SCORE arm
            // hardcodes `constexpr int DI_ = 128, HI_ = 32`, and `d_index_score_mfma` carries
            // `static_assert(HIc == 32, "MFMA subtile assumes index_n_heads == 32")` — HI=32 is
            // baked into the 32x32 accumulator fragment layout, it is not a template knob that
            // happens to be instantiated at one value. So a checkpoint with a different indexer
            // geometry used to parse cleanly, size `qidx` as `hi*di`, and then be STRIDED by the
            // kernel as 32*128 — wrong scores, wrong top-2048, silently attending to wrong rows.
            // A repo fixture already carries `index_heads: 8` (`k3_ref_cfg`), so this is reachable,
            // not hypothetical.
            //
            // REFUSE rather than plumb: making HI a real template parameter means a second MFMA
            // fragment layout inside a megakernel measured at 254/256 VGPR. Nothing in the roadmap
            // needs it, and an emit-time panic is where this tree puts "loud" (see op_moe.h's
            // `moe_bound_topk`: the interpreter's dispatch `default:` is a deliberate silent NOP,
            // so the compile/emit refusal is the only loud failure available).
            assert_eq!(
                self.index_heads, 32,
                "DSA indexer: index_n_heads={} but d_index_score_mfma static_asserts HIc==32 and \
                 interp.hip hardcodes HI_=32. Refusing to emit a blob whose scores would be \
                 strided wrong. Plumb i[1] into a second MFMA layout or run with PLOW_GLM_DSA=0.",
                self.index_heads
            );
            assert_eq!(
                self.index_dim, 128,
                "DSA indexer: index_head_dim={} but interp.hip hardcodes DI_=128 (and the RoPE \
                 tables, qidx/kidx sizing and LDS tiles are all cut to it). Refusing to emit.",
                self.index_dim
            );
        }
        on
    }
    /// A 'full' indexer layer owns its own indexer; 'shared' layers reuse the last full layer's idx.
    fn indexer_is_full(&self, layer: u32) -> bool {
        self.indexer_full
            .get(layer as usize)
            .copied()
            .unwrap_or(false)
    }

    /// Is the DSA SPARSE PREFILL armed (`PLOW_GLM_DSA_PF=1`)? Independent of [`Self::dsa`],
    /// which gates the DECODE indexer at a 64k crossover.
    ///
    /// The prefill selection is per QUERY TOKEN, so its economics are the opposite of decode's:
    /// a dense prefill is O(T·S) while the gathered one is O(T·top_k) + the indexer's O(T·S)
    /// *small* GEMM (128-dim keys vs the 576-dim latent, and no PV), so it pays as soon as the
    /// causal mean row length exceeds `index_topk` — i.e. from T ≈ 2·2048 up. Below that the
    /// selection is the identity and dense must be kept (`glm_dsa_pf_bucket`).
    ///
    /// Requires the same 32×128 indexer geometry [`Self::dsa`] asserts, and the same 'full'
    /// layer weights — enforced where the chain is emitted.
    fn dsa_pf(&self) -> bool {
        self.has_dsa
            && emit_config::active().glm_dsa.as_deref() != Some("0")
            && emit_config::active().glm_dsa_pf
    }
}

/// (See GLM_DSA_PF_PACK below: unions are per 8-query PACK since B2; the cap stays the exact
/// bound so op 119's compaction can never silently drop a selected row.)
/// Union capacity per B2 query PACK (8 queries): the exact bound min(8*top_k, ctx), so the
/// compaction can never truncate. The pack width is 8 because the head-batched gather walk
/// fills the V2 kernel's 64 M-rows with (8 queries x 8 heads) — see d_flash_mla_prefill_v2.
pub(crate) const GLM_DSA_PF_PACK: u32 = 8;
fn glm_dsa_pf_cap(c: &GlmCfg, ctx: u32) -> u32 {
    (GLM_DSA_PF_PACK as u64 * glm_dsa_select_width(c, ctx) as u64).min(ctx as u64) as u32
}

/// Fixed row width produced by the indexer selection chain and consumed by gather/union.
/// The pooled path expands `floor(top_k / pool_size)` complete pools, then reserves the
/// trailing `pool_size - 1` positions that can hold the current incomplete pool.
fn glm_dsa_select_width(c: &GlmCfg, ctx: u32) -> u32 {
    let top_k = c.index_topk.min(ctx);
    if c.index_kpool <= 1 {
        top_k
    } else {
        let pooled = top_k / c.index_kpool * c.index_kpool;
        pooled
            .checked_add(c.index_kpool - 1)
            .expect("pooled indexer selection width overflow")
    }
}

/// Does prefill bucket `t` at context `ctx` run the SPARSE (gathered) attention arm?
///
/// Two floors, both structural rather than tuned:
///   * `t >= 2048` — the V2 flash's BQ=64 fill floor, and the same bound the host's segment
///     router applies (`exec/amd.rs derive_segments`). A smaller bucket has no V2 arm to
///     gather with, and the 8-wave dense kernel ignores `t7`.
///   * `t > index_topk` — below it the causal rows are shorter than the selection, every
///     top-k is the identity, and the indexer is pure overhead (the measured decode fact).
fn glm_dsa_pf_bucket(c: &GlmCfg, t: u32) -> bool {
    c.dsa_pf() && t >= 2048 && t > c.index_topk
}

/// Row-split sparse attention's per-layer eligibility (`PLOW_GLM_ROWSPLIT_ATTN`,
/// `reports/rowsplit-attention-design.md`): does layer `layer` reach the sparse (gathered)
/// prefill arm at the 8192 rung at all? Mirrors `emit_glm_mla_prefill`'s `sparse` flag at
/// `t=8192` (same "full indexer, or within the reuse window of one" test), computed here at
/// DECLARE time — before `t` is known — so the arm's extra per-layer W_uv replica
/// (`GlmLw::wuv_full`) is allocated only where it can be used. A layer with no sparse arm at
/// 8192 gets no gather to shrink and must not pay for the replica (`full` is the caller's
/// already-computed `mla && idx_on && c.indexer_is_full(layer)`).
fn glm_rowsplit_attn_eligible(c: &GlmCfg, layer: u32, full: bool) -> bool {
    glm_dsa_pf_bucket(c, 8192)
        && (full || {
            let cfg = emit_config::active();
            let span = cfg.glm_dsa_pf_span as usize;
            let dexact = cfg.glm_dsa_pf_dexact.map(|d| d as usize);
            let layer = layer as usize;
            match dexact {
                Some(d) => layer >= d && c.indexer_is_full((layer - d) as u32),
                None => (1..=span).any(|d| layer >= d && c.indexer_is_full((layer - d) as u32)),
            }
        })
}

/// May a sparse (DSA) prefill bucket be emitted with the packed-segment topology (a packed
/// sibling or a token-batch body)? Only when its whole selection chain has a per-span form at
/// the runtime: the native TP indexer (`IndexTpPf`, which takes a `PlowKvSpan` table) feeding
/// the AITER sparse FP8 flash directly (no per-8-query union, whose tiles could straddle two
/// requests). The interpreter selectors (`IndexScorePf`/`IndexSelectPf`/`IndexUnionPf`, the
/// pooled chain) derive every row's position from `kv_len[0]` and stay class C. Gated by
/// `PLOW_PACKED_SPARSE_PF` so the shipped blob is unchanged until the rung is qualified.
fn glm_sparse_spans(c: &GlmCfg) -> bool {
    let cfg = emit_config::active();
    c.dsa_pf() && cfg.packed_sparse_pf && cfg.glm_index_tp() && c.index_kpool == 1 && glm_fp8_kv()
}

/// `packed`: the program carries the packed-prefill family topology, whose flash arm has no
/// KV-split axis (one partial per row). Keyed on the BUILDER, not the global emit flag, so a
/// packed emit leaves the ordinary sibling's split — and its bytes — exactly as flag-off.
fn glm_small_pf_split_cap(c: &GlmCfg, n_cu: u32, rows: u32, packed: bool) -> u32 {
    if !crate::emit_is_amd() || n_cu != 304 || c.tp != 8 || c.heads != 64
        || c.kv_lora != 512 || c.qk_rope != 64 || !glm_fp8_kv()
        || rows == 0 || rows >= 2048 || packed
        // The split capacity must agree with the arm `packet::devbuild` routes the packet
        // to, so both read the builder's own knob snapshot.
        || packet::devbuild::knobs().mla_pf_v2 == Some(false)
        || emit_config::active().uniseg
    {
        return 1;
    }
    let capacity = (n_cu / (rows.div_ceil(64) * 8)).clamp(1, 32);
    1 << capacity.ilog2()
}

fn cfg_glm(dir: &Path) -> GlmCfg {
    let root: Value =
        serde_json::from_slice(&std::fs::read(dir.join("config.json")).expect("config.json"))
            .unwrap();
    let glm53 = root["model_type"].as_str() == Some("glm5_next");
    // Multimodal wrappers nest the text geometry under `text_config` AND move every
    // tensor under their own prefix. The two travel together — reading the nested
    // geometry while binding flat `model.` names yields MISSING WEIGHT on tensor one
    // — so one match decides both. `kimi_k25` is Kimi-K2.7-Code
    // (KimiK25ForConditionalGeneration): its text tower is `text_config` with
    // model_type "kimi_k2", and its checkpoint ships `language_model.model.layers.…`,
    // not the flat `model.layers.…` a text-only K2.7 export would carry.
    let wrapper = match root["model_type"].as_str() {
        Some("glm5_next") => Some("model.language_model."),
        Some("kimi_k25") => Some("language_model.model."),
        _ => None,
    };
    let v = if wrapper.is_some() {
        &root["text_config"]
    } else {
        &root
    };
    let g = |k: &str| {
        v[k].as_u64()
            .unwrap_or_else(|| panic!("config.json missing {k}")) as u32
    };
    let qk_head = g("qk_nope_head_dim") + g("qk_rope_head_dim");
    // GROUP-LIMITED ROUTING (DeepSeek `noaux_tc`). `MOE_ROUTER_TOPK`/`_PF` take these as i[6]/i[7]
    // and apply the rule as a mask on the packed selection key, so it stays one fused kernel. Absent
    // keys default to 1/1, which the kernel treats as the identity — every GLM/Qwen/Mixtral packet
    // stays bit-identical. `topk_group >= n_group` is also the identity (every group kept).
    let n_group = v["n_group"].as_u64().unwrap_or(1).max(1) as u32;
    let topk_group = v["topk_group"].as_u64().unwrap_or(n_group as u64) as u32;
    assert!(
        n_group <= 1 || g("n_routed_experts") % n_group == 0,
        "n_routed_experts={} is not divisible by n_group={n_group}; the kernel partitions experts \
         into CONTIGUOUS equal groups (gsz = n_exp / n_group) and a remainder would silently drop \
         the tail experts from every group score",
        g("n_routed_experts")
    );
    assert!(
        topk_group >= 1,
        "topk_group=0 would select no expert group at all (n_group={n_group})"
    );
    let model = v["model_type"].as_str().unwrap_or("<unknown model_type>");
    crate::require_moe_topk(g("num_experts_per_tok"), model);
    crate::require_moe_groups(
        g("n_routed_experts"),
        g("num_experts_per_tok"),
        n_group,
        topk_group,
        model,
    );
    // RoPE theta: READ, never defaulted. Both spellings, because transformers 5.x moved the key —
    // GLM-5.2's config.json has NO top-level `rope_theta` and carries
    // `rope_parameters: {rope_theta: 8000000, rope_type: "default"}`. `mla_use_nope` (Kimi-K3)
    // means there is no theta to find and none may be invented. `require_mla_rope` decides.
    let rp = &v["rope_parameters"];
    let rope_theta = v["rope_theta"]
        .as_f64()
        .or_else(|| rp["rope_theta"].as_f64());
    let mla_nope = v["mla_use_nope"].as_bool().unwrap_or(false);
    // DeepSeek-family YaRN. `rope_scaling.type` is the DeepSeek spelling, `rope_type` the HF one;
    // both appear in the wild and mean the same key. `attn_mscale` is the factor this family folds
    // into softmax_scale — `yarn_get_mscale(factor, mscale_all_dim)`, applied TWICE
    // (`softmax_scale = softmax_scale * mscale * mscale` in modeling_deepseek.py) — and is 1.0
    // when the config carries no `mscale_all_dim`, which is what makes the fold a no-op for every
    // checkpoint that does not use it.
    let rsc = &v["rope_scaling"];
    let rsc_type = rsc["type"].as_str().or_else(|| rsc["rope_type"].as_str());
    let (rope_scale, attn_mscale) = if rsc.is_object() && rsc_type == Some("yarn") {
        let f = |k: &str, d: f64| rsc[k].as_f64().unwrap_or(d);
        let factor = rsc["factor"]
            .as_f64()
            .unwrap_or_else(|| panic!("{model}: rope_scaling.factor"));
        let orig = rsc["original_max_position_embeddings"]
            .as_f64()
            .unwrap_or_else(|| panic!("{model}: rope_scaling.original_max_position_embeddings"));
        let mscale = f("mscale", 1.0);
        let mscale_all_dim = f("mscale_all_dim", 1.0);
        // The table factor is the RATIO of the two (see RopeScale::YarnDeepSeek). Only the equal
        // case is representable — the ratio is then exactly 1.0 and needs no field. An unequal
        // pair would need a per-table factor the ABI-locked GenTensor has no room for, so it is
        // refused rather than silently rounded to one of the two.
        assert!(
            (mscale - mscale_all_dim).abs() < 1e-12,
            "{model}: rope_scaling.mscale ({mscale}) != mscale_all_dim ({mscale_all_dim}). The \
             RoPE table factor is yarn_get_mscale(factor, mscale) / yarn_get_mscale(factor, \
             mscale_all_dim), which is only representable in GenTensor when the two are equal \
             (ratio 1.0). Add a per-table attention factor to the GenTensor ABI before accepting \
             this checkpoint."
        );
        let m = if factor > 1.0 {
            0.1 * mscale_all_dim * factor.ln() + 1.0
        } else {
            1.0
        };
        (
            packet::rope::RopeScale::YarnDeepSeek {
                factor,
                beta_fast: f("beta_fast", 32.0),
                beta_slow: f("beta_slow", 1.0),
                orig,
                truncate: rsc["truncate"].as_bool().unwrap_or(true),
            },
            m * m,
        )
    } else {
        (packet::rope::RopeScale::None, 1.0)
    };
    if qk_head != g("qk_nope_head_dim") || g("qk_rope_head_dim") != 0 {
        crate::require_mla_rope(
            rope_theta,
            mla_nope,
            rp["rope_type"].as_str(),
            // A scheme this parse RESOLVED is no longer an unhandled one. The gate still fires
            // for llama3/linear and for any yarn shape the branch above refused.
            v["rope_scaling"].as_object().is_some() && rope_scale == packet::rope::RopeScale::None,
            model,
        );
    } else {
        assert!(mla_nope, "qk_rope_head_dim=0 requires mla_use_nope=true");
    }
    // NO `require_mla_geometry` HERE, and the reason is a property of this tree rather than of
    // the check. THE CONFIG PARSE IS THE WRONG PLACE, on every MLA path, because devgen's tests
    // are built on FAITHFUL MINIATURES: `golden_blob.rs::write_kimi_config` is a 4-layer
    // kimi_k2 at hidden 256 / kv_lora 32 / qk_rope 16 whose job is quantization-axis naming
    // across two emitter families, and `kimi_k3.rs::k3_json` is the same idea at kv_lora 32 /
    // v_head 16. They describe models the kernels could not serve, which is FINE because they
    // are never served — no blob they emit is ever loaded onto a device.
    //
    // So the geometry gate belongs where every other capability gate in this audit ended up:
    // plowrt's LOAD path, which is exactly the boundary between "a blob was emitted" and "a
    // blob will be executed". `require_mla_geometry` (crates/devgen/src/lib.rs) is written and
    // tested for that use; what is missing is the wiring, because `kv_lora` currently reaches
    // the manifest only through `BlockDims`, not through the feature scan that builds
    // `requires`. See docs/amd/mla-arm-coverage-gfx942.md, hole 3.
    if glm53 {
        // The mHC emit hard-codes 4 streams, 20 Sinkhorn iterations and eps 1e-6
        // (`declare_glm53`, `emit_glm53_hc_pre`), and the pooled indexer always compresses and
        // appends the tail (`DsaPoolCompress`/`DsaPoolExpand`): refuse a checkpoint that says
        // otherwise rather than emit the wrong model.
        assert_eq!(
            v["mhc"].as_bool(),
            Some(true),
            "glm5_next requires mhc=true"
        );
        assert_eq!(
            v["hc_mult"].as_u64(),
            Some(4),
            "glm5_next mHC emit is n=4 streams only"
        );
        assert_eq!(
            v["hc_sinkhorn_iters"].as_u64(),
            Some(20),
            "glm5_next mHC emit is 20 Sinkhorn iterations only"
        );
        let hc_eps = v["hc_eps"].as_f64().expect("glm5_next text_config.hc_eps");
        assert!(
            (hc_eps - 1e-6).abs() < 1e-12,
            "glm5_next mHC emit is hc_eps=1e-6 only"
        );
        assert!(
            v["index_kpool_compress"].as_bool().unwrap_or(true)
                && v["index_kpool_always_select_tail"]
                    .as_bool()
                    .unwrap_or(true),
            "glm5_next pooled indexer emit always compresses and selects the tail"
        );
    }
    GlmCfg {
        layers: g("num_hidden_layers"),
        hidden: g("hidden_size"),
        heads: g("num_attention_heads"),
        kv_lora: g("kv_lora_rank"),
        q_lora: g("q_lora_rank"),
        qk_nope: g("qk_nope_head_dim"),
        qk_rope: g("qk_rope_head_dim"),
        v_head: g("v_head_dim"),
        vocab: g("vocab_size"),
        eps: v["rms_norm_eps"].as_f64().unwrap() as f32,
        n_exp: g("n_routed_experts"),
        top_k: g("num_experts_per_tok"),
        n_group,
        topk_group,
        moe_inter: g("moe_intermediate_size"),
        dense_inter: g("intermediate_size"),
        first_k_dense: g("first_k_dense_replace"),
        route_scale: v["routed_scaling_factor"].as_f64().unwrap() as f32,
        // 1/sqrt(qk_head_dim), times the DeepSeek-family YaRN softmax fold
        // (`yarn_get_mscale(factor, mscale_all_dim)^2`, 1.0 for every other checkpoint).
        // This is the half of the family's mscale that does NOT belong in the tables.
        attn_scale: (qk_head as f64).powf(-0.5) as f32 * attn_mscale as f32,
        rope_scale,
        rope_theta,
        // Flat checkpoint: GLM / DeepSeek / a text-only Kimi-K2.7 export all ship
        // `model.layers.…` at the root. A nested (multimodal) variant carries its own
        // wrapper prefix, decided with the `text_config` probe above.
        prefix: wrapper.unwrap_or("model.").to_string(),
        tp: 1,
        ep: emit_config::active().glm_ep,
        group: emit_config::active().glm_group,
        index_heads: v["index_n_heads"].as_u64().unwrap_or(32) as u32,
        index_dim: v["index_head_dim"].as_u64().unwrap_or(128) as u32,
        index_topk: v["index_topk"].as_u64().unwrap_or(2048) as u32,
        index_kpool: v["index_kpool"].as_u64().unwrap_or(1) as u32,
        indexer_full: v["indexer_types"]
            .as_array()
            .map(|a| a.iter().map(|t| t.as_str() == Some("full")).collect())
            .unwrap_or_default(),
        softmax_layers: if glm53 {
            let mut kinds = vec![false; g("num_hidden_layers") as usize];
            for l in v["linear_attn_config"]["full_attn_layers"]
                .as_array()
                .expect("glm5_next text_config.linear_attn_config.full_attn_layers")
            {
                kinds[l.as_u64().expect("full_attn layer index") as usize] = true;
            }
            kinds
        } else {
            Vec::new()
        },
        has_dsa: true, // GLM-5.2 (glm_moe_dsa) has the DSA lightning indexer.
        quark_mixed: v["quantization_config"]["quant_method"].as_str() == Some("quark"),
        swiglu_limit: if glm53 {
            Some(
                v["swiglu_limit"]
                    .as_f64()
                    .expect("glm5_next text_config.swiglu_limit") as f32,
            )
        } else {
            None
        },
    }
}

/// Kimi K2.7 / DeepSeek-V2/V3 cfg (M3). These are plain
/// MLA + MoE — the SAME DeepSeek-derived config schema GLM uses (q/kv_lora, qk_nope/rope, v_head,
/// n_routed_experts, moe_intermediate_size, first_k_dense_replace, routed_scaling_factor) but with
/// NO DSA lightning indexer. So the cfg reuses `cfg_glm`'s parse verbatim and only forces the DSA
/// gate off (`has_dsa=false`): the indexer fields default (indexer_types absent => empty) and never
/// fire, so declare_glm / emit_glm_mla take the dense-MLA path at every ctx. This is the reuse
/// seam — Kimi is GLM-below-the-crossover with different dims. NOT `rewrite/kimi.rs` (that lowers to
/// the wire-packet backend `GpuEngine` cannot load; see plan §5.0).
fn cfg_kimi(dir: &Path) -> GlmCfg {
    let mut c = cfg_glm(dir);
    c.has_dsa = false;
    c
}

mod declare;
mod decode;
mod ffn_emit;
mod glm53;
mod nemotron;
mod prefill;

use declare::*;
pub(crate) use declare::{declare_glm, declare_glm_rows, declare_glm_rows_batched, GlmTn};
use decode::*;
pub(crate) use decode::{
    blocked_gemv_cus, blocked_gemv_cus_tuned, emit_glm_mla, glm_decode_gemm_tile,
    GLM_DENSE_EXACT_MIN_RUNG,
};
use ffn_emit::*;
pub(crate) use ffn_emit::{
    emit_glm_block, emit_glm_dense_block, emit_glm_dense_ffn, emit_glm_moe_ffn, glm_build_block,
    glm_build_block_pf, glm_emit_block, glm_main, glm_prefill_buckets, glm_prefill_buckets_env,
    kimi_emit_block, MlaArch,
};
use glm53::*;
pub(crate) use glm53::{emit_mhc_post, emit_mhc_pre, glm53_emit_full, MhcHandles, MhcPre};
pub(crate) use nemotron::{
    dsv41_emit_block, nemotron_build_block, nemotron_emit_block, NemoCfg, NemoKind,
};
use prefill::*;
pub(crate) use prefill::{
    declare_moe_pf_scratch, emit_glm53_lt_dec, emit_glm53_lt_gemm, emit_glm_mla_prefill,
    emit_glm_moe_ffn_prefill, glm53_lt_dec_routes, glm53_lt_dec_rung, moe_pf_fuse, MoePfFuse,
    MoePfScratch, PrefillScope,
};

/// MLA head-fusion factor `d_flash_mla_decode<512,64,GF>`, chosen PER PACKET from the pkt's fixed
/// max_ctx and baked into FlashMlaDecode i[7] (the interp instantiates GF∈{2,4,8} and dispatches on
/// i[7]; LDS/registers are sized for the GF=8 max, so occ is unchanged). GLM's MLA latent is
/// HEAD-SHARED, so GF query heads re-stream the compact latent once per head-group => latent HBM
/// traffic ~ n_head/GF. TRADEOFF (measured, MI350X full-model TP4 decode): GF=4 CUTS long ctx
/// (128k 125 vs 140 ms/tok; 8k-32k 1.3-1.6x on the MLA chain) but ADDS split/merge overhead that
/// HURTS short ctx (1k 79 vs 58 ms/tok — the tiny 1k latent stream isn't worth the extra splits).
/// So: GF=2 for short-ctx pkts (preserve the router-split ~58ms@1k), GF=4 for long-ctx pkts.
/// PLOW_GLM_GF pins GF∈{2,4,8} (crossover sweeps). Crossover ~4k (see perf-data/glm52-plow-decode-tuned.json).
/// Long-ctx / DEFAULT head-fusion factor: the GF a packet gets when `i[7]` is 0, and the GF
/// `glm_nsplit`'s chip-fill cap is written against. It is NOT the max the interpreter can run —
/// `exec_flash_mla_decode` instantiates 2, 4 and 8, and `GLM_MLA_GF_MAX = 8` in op_attention.h is
/// what the LDS union is sized for.
pub(crate) const GLM_MLA_GF: u32 = 4;
const GLM_GF_CROSSOVER: u32 = 4096; // max_ctx <= this -> GF=2; else GLM_MLA_GF (4)

/// The head-fusion factor for a DECODE packet, clamped to a GF this rank's head shard can express.
///
/// ## `nh_l` is a HARD constraint, and it became one the moment the GF=8 arm landed
///
/// The kernel computes `n_grp = n_head / GF` with integer division and iterates
/// `n_batch*n_tok*n_grp*nsplit` work items, so `GF > nh_l` makes `n_grp == 0` and the flash does
/// **nothing at all** — no partials written, no error, garbage attention. That is reachable on
/// GLM-5.2 (n_head 64): tp8 gives nh_l=8 (GF=8 is exactly expressible), tp16 gives nh_l=4 (it is
/// not). Before the arm existed the bug was masked, because `i[7]=8` ran the GF=4 body and 4 <= 4.
/// **Implementing the arm converted a dead field into a live divide-to-zero, so the clamp is part
/// of the arm, not a nicety.** `glm_gf_prefill` has carried the same clamp for the same reason.
///
/// The clamp also applies to the `PLOW_GLM_GF` pin: a sweep that pins 8 on a tp16 blob would
/// otherwise emit silent all-zero attention rather than a slow arm.
///
/// ## `GF <= nh_l` IS NOT ENOUGH — it must DIVIDE. (Found on Kimi-K3, fixed for everyone.)
///
/// `n_grp = nh_l / GF` truncates, and the kernel's only head cursor is `h0 = hg * GF` for
/// `hg in [0, n_grp)`. So it visits exactly `n_grp * GF` heads and the remainder
/// `nh_l % GF` is **never visited at all**: no partials written for those heads, and
/// `FlashMerge`/`MlaMergeFold` then read uninitialised `opart`/`mlpart` for them. The old
/// predicate here was `g <= nh_l` — "leaves at least one head-group on this rank" — which is
/// exactly the condition that stops `n_grp` reaching zero and says nothing about the tail.
///
/// **This never fired on any shipping model, which is why it survived.** Every `nh_l` GLM-5.2,
/// Kimi-K2.7 and DeepSeek-V3 produce is a power of two (64/128 heads over a power-of-two tp), and
/// every power of two is divisible by 8, 4 and 2. The selection is therefore **byte-identical**
/// for all of them — this changes no emitted packet for any model in the tree today.
///
/// Kimi-K3 is the first model with a non-power-of-two head count: **96**. At the reference TP8
/// that is `nh_l = 12`, and above the crossover the old rule picked GF=8 because `8 <= 12` —
/// `n_grp = 1`, heads 8..11 dropped, **4 of every rank's 12 heads silently missing**. TP16
/// (`nh_l = 6`) picked 4 and dropped 2 of 6. Both produce fluent output from two thirds of the
/// attention, which is the failure mode this tree has shipped fourteen times.
///
/// So the predicate is divisibility, and `require_gf_divides` is the backstop for a shard no
/// instantiated GF can express at all (any odd `nh_l`, e.g. K3 at tp32 -> 3).
fn glm_gf(ctx: u32, nh_l: u32) -> u32 {
    // ORIGIN OF THE 1.5-1.9x CLAIM, AND ITS STATUS. The number comes from
    // the design notes, which is an **sm120 (NVIDIA)** measurement, and it travelled
    // into this comment as if it were a property of the op. On AMD it was never measurable at all
    // until now: the interpreter had no GF=8 arm, so every ctx>4096 GLM blob emitted i[7]=8 and
    // executed GF=4. Treat 1.5-1.9x as an NVIDIA result and an UNPROVEN hypothesis on gfx950.
    //
    // ## THE DEFAULT IS 4, NOT 8, AND THAT IS A MEASURED FIX. Read before changing it back.
    //
    // `PLOW_GLM_GF8_ARM` (op_attention.h) DEFAULTS TO 0 since 3344543 — the GF=8 instantiation is
    // a +32% decode regression merely by being compiled in (persistent megakernel, shared
    // instruction stream). With it compiled out `i[7]=8` runs the GF=4 body. Returning 8 anyway
    // does NOT then reproduce the pre-9dc27bb state, because 9dc27bb ALSO made `flash_mla_cus`
    // read `i[7]` literally instead of mirroring the dispatch:
    //
    //     emitted i[7]   kernel body   n_work = (nh_l/GF_body)*ns   workgroups dispatched
    //     8              GF=4          16/4 * 64 = 256              (16/8)*64 = 128   <- HALF
    //     4              GF=4          256                          256
    //
    // 256 work items on 128 workgroups is CORRECT (the body grid-strides) and runs at half the
    // parallelism. It is the original §6g-GF8 bug with the arrow reversed a second time: there the
    // SELECTOR existed and the ARM did not; here the arm is gone and the selector still narrows.
    //
    // MEASURED, GLM-5.2 TP4, default (arm-absent) object, `glm52_decode` trace, per-layer chain:
    //     live ctx   i[7]=8 (128 wg)   i[7]=4 (256 wg)
    //      8192        97.6 us           83.7 us     -14.2%
    //     32768       168.1 us          135.9 us     -19.2%
    // End-to-end, full 78 layers, plowrt + `vllm bench serve`, median ITL (control run twice,
    // drift 0.02 / 0.05 ms):
    //      8192       28.58 / 28.60 ms   27.45 ms    -1.14 ms  (-4.0%)
    //     32768       34.81 / 34.86 ms   31.49 ms    -3.35 ms  (-9.6%)
    // Token-identical at every arm (Plow.SplitK; the 24-token greedy generate matches exactly).
    //
    // So: 4 is what the DEFAULT OBJECT can run at full width. `PLOW_GLM_GF=8` still pins 8, and it
    // is only meaningful against an object built with `-DPLOW_GLM_GF8_ARM=1`; measured there, GF=8
    // at matched work items is NOT a win (see `glm_nsplit`'s table).
    // Read the pin from env directly (not from OnceLock) so that A/B measurement scripts
    // can override mid-process. The EmitConfig field is the production path via CLI; this
    // env read is the low-ceremony measurement path.
    let pin = std::env::var("PLOW_GLM_GF")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .or(emit_config::active().glm_gf);
    let want = pin
        .filter(|&v| v == 2 || v == 4 || v == 8)
        .unwrap_or(if ctx <= GLM_GF_CROSSOVER { 2 } else { 4 });
    // SAY SO WHEN GF=8 IS PINNED BY HAND. The default object is built with PLOW_GLM_GF8_ARM=0
    // (op_attention.h:1309), where the GF=8 `else if` is preprocessed away and an emitted gf=8
    // falls through to the GF=4 body — which is CORRECT, because that body grid-strides. What
    // does not fall through is `flash_mla_cus`: it sizes the CU list from the literal i[7], so
    // the packet dispatches (nh_l/8)*ns workgroups for (nh_l/4)*ns work items and runs at HALF
    // the parallelism. Measured -3.35 ms/token at ctx 32768; nothing faults and nothing warns.
    //
    // The emitter cannot see how the object was built, so this is a warning and not a refusal —
    // but the trap is one env var away from the defect three commits were just spent fixing, and
    // an unannounced 10% is worse than a noisy line here.
    if want == 8 {
        eprintln!(
            "  PLOW_GLM_GF=8: only meaningful against an object built -DPLOW_GLM_GF8_ARM=1. \
             The DEFAULT object compiles that arm out, and gf=8 there dispatches half the \
             workgroups for the same work (measured -3.35 ms/token at ctx 32768). Unset it \
             unless you built the arm."
        );
    }
    // Largest instantiated GF that EXACTLY PARTITIONS this rank's head shard. `g <= nh_l` is the
    // divide-to-zero guard and is implied by `nh_l % g == 0` for g >= 1; what it is NOT is a
    // guarantee that every head is visited (see the header).
    let gf = [8u32, 4, 2]
        .into_iter()
        .find(|&g| g <= want && nh_l % g == 0)
        .unwrap_or(2);
    require_gf_divides(gf, nh_l, "decode");
    gf
}

/// Refuse a head-fusion factor that does not partition this rank's head shard.
///
/// The backstop, not the mechanism: `glm_gf`/`glm_gf_prefill` already prefer a GF that divides, so
/// this only fires when NO instantiated GF does — i.e. an odd `nh_l`, which no `heads / tp` in the
/// tree produces today and which Kimi-K3 reaches at tp32 (96/32 = 3). Refusing at emit is the whole
/// point: the runtime cannot detect it, because unvisited heads are not an error condition
/// anywhere — they are simply memory nobody wrote, read back by the merge as if it were a partial.
fn require_gf_divides(gf: u32, nh_l: u32, phase: &str) {
    assert!(
        gf >= 1 && nh_l % gf == 0,
        "MLA {phase}: head-fusion factor GF={gf} does not divide this rank's head shard \
         nh_l={nh_l} (heads/tp). The flash kernel walks `n_grp = nh_l / GF` head-groups at \
         `h0 = hg * GF`, so it would visit only {} of {nh_l} heads and leave the remaining {} \
         with NO partial written — FlashMerge/MlaMergeFold then read uninitialised opart/mlpart \
         for them and the model is fluent with part of its attention missing. The interpreter \
         instantiates GF in {{2,4,8}} only, so an odd nh_l cannot be expressed at all: choose a \
         tensor-parallel width whose head shard is even (for 96 heads: tp 1/2/4/8/16, not 32).",
        (nh_l / gf) * gf,
        nh_l - (nh_l / gf) * gf,
    );
}

/// Split count for the SPARSE (DSA) decode flash. The gathered walk is `index_topk` rows per
/// (row, head-group) whatever the context, so this is a fill problem, not a stream problem, and
/// `glm_nsplit(index_topk, ..)` (= 16 for every rung) is the wrong instrument: it was fitted to
/// a dense latent stream. Measured on the shipped gfx942 decode object (exact-object replay,
/// FP8 latent, GF=4, top_k 2048, us per packet on one rank; the walk is context-independent):
///
/// ```text
/// rows   ns=4   ns=8   ns=16 (shipped)  ns=32
///   1     85     69     64               62
///   8    100     82     80              114
///  16    105     90    125              188
///  20    108    142    167              226
/// ```
///
/// Past one item per CU the second round costs more than the shorter walk saves (rows 16 and
/// 20 at ns=16 run 640 items on 304 CUs); below it the per-item fixed cost (Q staging, six
/// barriers, the epilogue) dominates. So: the largest power of two with
/// `rows * (nh_l / GF) * ns <= n_cu`, clamped to [4, 16] — 16 is where rows 1..4 already sit and
/// 32 never beat it by more than noise. `PLOW_MLA_NS` pins it, as it pins the dense rule.
pub(crate) fn glm_dsa_decode_nsplit(rows: u32, nh_l: u32, gf: u32, n_cu: u32) -> u32 {
    let n_grp = (nh_l / gf.max(1)).max(1);
    let items = (rows.max(1) * n_grp).max(1);
    let fill = (n_cu.max(1) / items).max(1);
    let ns = (1u32 << fill.ilog2()).clamp(4, 16);
    emit_config::active()
        .mla_ns
        .filter(|&v| v >= 1)
        .unwrap_or(ns)
}

/// MLA flash-decode KV-split count, CTX-ADAPTIVE (mirrors Gemma's PLOW_NS_MUL/ABS). The flash
/// splits its work into `n_grp*nsplit = (heads/GF)*nsplit` items over 256 CUs; nsplit must fill
/// the machine (n_grp*nsplit >= n_cu) without over-splitting short contexts (FlashMerge crit-path
/// busy scales with nsplit). fill_base = ceil(n_cu/n_grp); halve it below 2k ctx. Env PLOW_MLA_NS
/// pins nsplit directly (occupancy sweeps).
///
/// `heads` MUST be the PER-RANK head count (nh_l = n_head/tp), NOT the global n_head. The kernel
/// runs this rank's nh_l head-shard, so its work-item count is (nh_l/GF)*nsplit, and the chip-fill
/// CAP is `fill = ceil(n_cu / (nh_l/GF))`. Sizing that cap from the global n_head (the pre-TP bug)
/// pinned it to tp=1's 16 head-groups => the FlashMlaDecode op ran on 32 of 256 CUs at tp=8.
///
/// The split count is NOT simply "fill the chip": MLA decode is latent-HBM-reread-bound, so more
/// splits => more CUs streaming the latent in parallel => the decode OP drops ~1/nsplit (measured:
/// tp=8 ctx-32k decode 154->56us, 2.77x, decode_eff 244->676 GB/s at full fill). BUT plow's
/// FlashMerge is a SEPARATE O(nsplit) pass, so past a point its growth (tp=8 merge 28->54us at
/// ns 16->128) eats the decode saving — full fill REGRESSES the decode CHAIN at mid ctx (tp=8 8k
/// chain 123->155us at ns 128). The cost optimum balances the two: d/dns[ latent/nsplit + k*nsplit ]
/// = 0 => nsplit grows with the latent stream (~ctx), capped at `fill` (chip) and `kv_tiles` (no
/// empty splits). tp=1 is fill-capped to 16 (already chip-full), so byte-identical. See
/// the design notes and Plow.SplitK (the split reduction equals the sequential sum for
/// ANY nsplit; occupancy is monotone in the split count up to n_cu).
///
/// ## THE LADDER, RE-MEASURED END TO END (GLM-5.2 TP4, gfx950, default arm-absent object)
///
/// The previous constant (`ctx/512`) was fitted against a `MlaMergeFold` that no longer exists —
/// its body was rewritten and its dispatch then narrowed 256 -> 128 workgroups (3699ff1). The
/// docstring's argument is a BALANCE, so a cheaper merge moves the balance point. It did, by
/// exactly one doubling, and only at one rung. Per-layer CHAIN in us (min(t_ready) -> p90(t_end)
/// over the flash, the merge, and the gate between them, summed over layers; `glm52_decode
/// --sweep` + `scripts/glm52_trace_analyze.py --chain`, GLM_NLAYERS=8 search vehicle):
///
///  live ctx |   1024   2048   4096   8192  16384  32768  65536
///  ---------+------------------------------------------------
///  ns =  16 |  61.06  63.05  66.62  90.12 118.80 202.19 343.67
///  ns =  32 |  65.85  67.09  67.23  73.27 103.67 148.18 223.50
///  ns =  64 |  81.11  79.72  79.77  81.28  88.11 135.86 183.05
///  ns = 128 |      -      -      -  118.66 251.86 141.27 220.11
///  optimum  |     16     16     16     32     64     64     64
///
/// `ctx/512` picks 16 at 8192 (want 32) and 32 at 16384 (want 64) — WRONG at two of the seven
/// rungs. `ctx/256` reproduces ALL SEVEN. The floor stays 16: it is the measured optimum at 1024,
/// 2048 and 4096, and the two arms are within 5.6 us there, so lowering the knee costs nothing at
/// the short end. Nothing above 64 is ever wanted — ns=128 is the worst arm at every ctx it was
/// run at, which is the O(nsplit) merge growth this rule exists to bound, still intact.
///
/// The change is INERT for any blob whose `ctx` is >= 16384: `fill` = 64 at TP4/TP8 and the
/// clamp binds first. It moves the max_ctx-8192 blob (16 -> 32, -16.85 us/layer = -1.31 ms/token
/// over 78 layers) and the max_ctx-16384 blob (32 -> 64, -15.56 us/layer = -1.21 ms/token).
///
/// ## `ctx` HERE IS THE EMIT-TIME max_ctx, NOT THE LIVE LENGTH — and the table above says that
/// ## costs real time. `d_flash_mla_decode` splits over the LIVE `kv_len`, so ONE blob runs ONE
/// nsplit across every context it serves: a 135168-max-ctx server blob runs ns=64 at ctx 1024
/// (81.1 us vs 61.1 achievable, +33%) and at ctx 8192 (81.3 vs 73.3, +11%). Making `i[4]` track
/// `kv_len` is a runtime change, not a constant change — the AMD tick already re-patches
/// instruction fields per step (`glm52_decode.c` STEP patches ckv/krot `i[]`) so the mechanism
/// exists. It is NOT done here and is the largest remaining item in this knob.
///
/// That also makes the row picked above a CONVENTION, and it should be read as one: `ns(M)` is
/// sized for a decode AT `M`, the top of the range the blob serves and the most expensive point in
/// it. It is the same convention the previous constant used, and it is not free at the other end —
/// the max_ctx-8192 blob's 16 -> 32 is -16.85 us/layer at live 8192 and **+4.79 us/layer at live
/// 1024**. Worth revisiting only together with the live-`kv_len` change, which dissolves the
/// trade-off rather than re-balancing it.
pub(crate) fn glm_nsplit(ctx: u32, heads: u32) -> u32 {
    /// KV rows staged per flash step (op_attention.h FA_BKV) — the KV-tile granularity a split
    /// divides. A split covering zero whole tiles writes -inf and is pure overhead (a launched
    /// workgroup + an extra O(nsplit) merge input), so nsplit is capped at the tile count.
    const FA_BKV: u32 = 32;
    /// Latent bytes per split at which the decode saving stops beating the O(nsplit) merge growth.
    /// ns scales as ctx/NS_PER (measured knee) below the fill cap. 512 -> 256 is the re-measured
    /// knee after the `MlaMergeFold` rewrite + dispatch narrowing made the merge cheaper; see the
    /// ladder in the header. Do not move it without re-running that table — 512 and 256 differ on
    /// exactly two rungs and both of those rungs were measured, not interpolated.
    const NS_PER: u32 = 256;
    /// Split floor: below this the fixed decode overhead already dominates, so extra splits only
    /// add merge cost. RE-MEASURED and unchanged: ns=16 is still the chain optimum at ctx 1024,
    /// 2048 and 4096 (61.1/63.1/66.6 us vs ns=32's 65.9/67.1/67.2), so the cheaper merge did NOT
    /// move the short end — only the 8192 rung.
    const NS_FLOOR: u32 = 16;
    /// The largest split count ANY measured context preferred, and a deliberate limit on the blast
    /// radius of `NS_PER`. The ladder in the header is TP4 (nh_l=16), where `fill` is 64 and this
    /// ceiling never binds. It binds only where `fill` is larger — nh_l=8 (tp8, fill 128) and
    /// nh_l=4 (tp16, fill 256) — and THOSE WERE NOT SWEPT. Without it, halving `NS_PER` would
    /// silently double tp8's long-ctx nsplit 64 -> 128 on the strength of a tp4 measurement, and
    /// the tp8 trade is genuinely different: `mla_fold_cus` sizes the merge to `nh_l*ceil(v/VT)`,
    /// so tp8 reduces the same total merge work through HALF the workgroups at TWICE the depth.
    /// ns=128 was also the worst arm at every tp4 ctx it ran at (118.7 / 251.9 / 141.3 / 220.1 us
    /// at 8k / 16k / 32k / 64k). Raise it only with a tp8 ladder behind it.
    const NS_CEIL_MEASURED: u32 = 64;
    let n_grp = (heads / GLM_MLA_GF).max(1);
    let fill = ((256 + n_grp - 1) / n_grp).max(1); // chip-fill cap: splits to cover 256 CUs
    let kv_tiles = ctx.div_ceil(FA_BKV).max(1); // never split finer than there are KV tiles
                                                // ctx-scaled cost optimum, floored, then capped by the chip and the KV-tile count.
    let ns = (ctx / NS_PER)
        .max(NS_FLOOR)
        .min(NS_CEIL_MEASURED)
        .min(fill)
        .min(kv_tiles)
        .max(1);
    emit_config::active()
        .mla_ns
        .filter(|&v| v >= 1)
        .unwrap_or(ns)
}
/// `PLOW_GLM_MLA_NS_ROWS`: the dense decode split count of a batched rung. `glm_nsplit` sizes the
/// split for ONE row at max_ctx (64 at 65536), so a 128-row rung ran 128 x 2 x 64 = 16384 items
/// of 16 KV rows at 1k context on 256 workgroups, each paying the item's fixed cost (Q staging,
/// six barriers, the latent-wide epilogue; ~22 us measured) 64 times per workgroup: 1.40 ms per
/// layer, 15.4 ms of an 82 ms step. The rows already fill the machine, so split only to one item
/// per CU: the largest power of two with `rows * (nh_l / GF) * ns <= n_cu`, never above the
/// single-row count. Same KV bytes, 64x fewer items at B=128.
fn glm_rows_nsplit(ctx: u32, rows: u32, nh_l: u32, n_cu: u32) -> u32 {
    let n_grp = (nh_l / glm_gf(ctx, nh_l).max(1)).max(1);
    let fill = (n_cu / (rows.max(1) * n_grp)).max(1);
    (1u32 << fill.ilog2()).min(glm_nsplit(ctx, nh_l)).max(1)
}

/// Weight encoding for the MoE expert path — the `i[3]` field ops 85/86 dispatch on.
///
/// A runtime FIELD, not an opcode or a rebuild, and that is the measured design: the kernel side
/// carries bf16 + block-fp8 + A4W4 bodies in ONE object at 256 VGPR / 0 AGPR / occupancy 2 / spill 2,
/// identical to bf16 + block-fp8 alone. So a precision change is a field change. Values mirror
/// `PLOW_MOE_ENC_*` in `runtime/amd/op_moe.h`; `Bf16`/`Fp8Blk` reproduce today's emission byte for
/// byte, so nothing that does not ask for MXFP4 moves.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MoeEnc {
    Bf16 = 0,
    Fp8Blk = 1,
    /// A4W4: MXFP4 on BOTH operands. The gate/up op quantizes the gathered activation to fp4
    /// during its A-staging (so there is no separate activation-quant op) and its epilogue IS the
    /// bridge — SwiGLU, MXFP4 quantize and the E8M0 scale write all happen there, so `fu` is
    /// written already-fp4 in the sorted layout DOWN reads and no bf16 intermediate exists.
    Mxfp4 = 2,
    /// compressed-tensors `pack-quantized` int4: symmetric, `group_size` 32, stored as an unsigned
    /// nibble with an offset of 8, one BF16 scale per group. Kimi-K2.7-Code's routed experts, and
    /// the ONLY encoding that reads that checkpoint without re-quantizing it — measured
    /// alternatives cost 2.26% (block-fp8, and it does not fit this host) or 9.96% (mxfp4) mean
    /// weight error. w4a16: the activation stays bf16, as on the block-fp8 arms.
    Int4G32 = 3,
}

impl MoeEnc {
    /// The `i[]` slot the encoding travels in on the PREFILL grouped ops (85/86). There `n_exp` is
    /// `i[2]`, so `i[3]` was free.
    pub(crate) const PREFILL_SLOT: usize = 3;
    /// The `i[]` slot on the DECODE expert ops (45/46/48/49). It is NOT the same slot, and the
    /// difference is load-bearing rather than cosmetic: those four ops predate the encoding field
    /// and already use `i[3]` for `n_exp`. Writing the encoding there would set `n_exp = 2`, every
    /// expert id >= 2 would hit `if (eid >= n_exp) return;` — the sentinel skip — and the layer
    /// would produce ZEROS. No fault, no trap (the AMD dispatch default writes nothing either), just
    /// a dead MoE behind fluent-looking output. `i[6]` was free on all four.
    pub(crate) const DECODE_SLOT: usize = 6;

    fn code(self) -> u32 {
        self as u32
    }
    fn from_flags(use_fp8: bool, mxfp4: bool) -> Self {
        match (mxfp4, use_fp8) {
            (true, _) => MoeEnc::Mxfp4,
            (false, true) => MoeEnc::Fp8Blk,
            (false, false) => MoeEnc::Bf16,
        }
    }
}

/// The weight encoding of the DENSE prefill GEMM this MoE/MLA family emits, as the tile
/// selector sees it.
///
/// Only two answers, and that is not an oversight: the dense projections in this family are
/// either fp4-weight (`MoeEnc::Mxfp4`, w4a16 — the A operand and the MFMA stay bf16) or plain
/// bf16. `MoeEnc::Fp8Blk` is **block-scaled** fp8 over a `[128,128]` grid with arbitrary f32
/// scales, and there is no **DENSE** prefill GEMM arm for it on gfx950 — so mapping it to
/// `QuantScheme::W8A8` here would ask the selector for a per-row/per-channel fp8 rung that cannot
/// express this weight layout, and it would emit an opcode that reads the scales wrongly. `None`
/// keeps it on the bf16 path it already takes.
///
/// **CORRECTION (2026-07-28).** This comment used to justify itself with "every `*_FP8_BLK` opcode
/// is decode-only". **That is false**, and it had already propagated into an external code review.
/// Ops 85/86 (`MoeGroupGluPf` / `MoeGroupDownPf`) carry a genuine block-fp8 PREFILL arm —
/// `d_moe_group_pf_t<FP8=true, …>` at `runtime/amd/op_moe.h:1675,1701`, selected by `i[3] ==
/// PLOW_MOE_ENC_FP8BLK` and reading the real `[128,128]` grid via `KB = (K + 127) >> 7`. It is what
/// the whole-layer GLM prefill already runs its routed experts on.
///
/// The conclusion above survives the correction, because those two are **grouped-MoE** ops: their
/// contract is the expert weight/scale tables, `MoeAlignPf`'s `meta` row-count table, `row_token`
/// gather indices and `row_partidx`/`row_gate` scatter+scale maps, with DOWN writing an f32
/// `part[T*k, H]`. Nothing there can serve a plain `o_proj` or a dense GLU.
///
/// **SECOND CORRECTION (`GemmFp8Blk`, opcode 107).** The dense arm now exists, so
/// "block-fp8 has a grouped prefill arm and no dense one" is no longer the state of the world and
/// `glm_linear_fp8` is no longer refused on a prefill emit. This function is STILL right to answer
/// `None` for `Fp8Blk`, for a different reason than it used to have: `GemmFp8Blk` is not in
/// `gfx950_gemm_inventory` and is not tile-SELECTABLE at all. It carries ONE rung, because an
/// arbitrary-f32 block scale must be promoted into a second accumulator and the top two of the five
/// rungs cannot be built at 8 waves (see `emit_pf_gemm_fp8_blk` and `d_gemm_fp8_blk`). So the
/// emitters that need it call it DIRECTLY and never route through `pick_tile`; asking the selector
/// for a `BlockFp8` rung here would still be asking for something that does not exist.
fn mxfp4_quant(enc: MoeEnc) -> kernelcaps::QuantScheme {
    match enc {
        MoeEnc::Mxfp4 => kernelcaps::QuantScheme::Mxfp4,
        _ => kernelcaps::QuantScheme::None,
    }
}

/// MXFP4 block size: one E8M0 scale byte per 32 packed fp4 values (OCP microscaling). Mirrors the
/// `>> 5` block index in `op_moe.h`'s A/C staging.
pub(crate) const MX_BLOCK: u32 = 32;

/// `GLM_SHARD_HEAD=1` — vocab-column-parallel `lm_head`, and this rank's slice of the vocab.
///
/// The replicated default costs every rank the FULL `vocab*hidden` bf16 table on every decode step
/// — 1.90 GB/rank/token at GLM-5.2's 154880x6144, measured at 0.29-0.33 ms and **106% of the
/// 6200 GB/s ceiling**, i.e. entirely a sharding gap and not a kernel one. It is deliberate: the
/// column-parallel arm needs `XArgmaxFin` to fold the per-rank maxima, and that op was a no-op stub
/// (`runtime/amd/interp.hip`), so sharding without it gives every rank a quarter of the logits and
/// they disagree on the first token. The body now exists (`d_xargmax_fin_mega`), so this arm is
/// real — but the two must move TOGETHER, which is why one env var gates both.
///
/// Refuses a vocab that does not divide: a ragged last shard would need a per-rank vocab_l in the
/// packet, and the packet is rank-agnostic by construction.
///
/// **MEASURED −0.26 ms/token** on GLM-5.2 TP4 at ctx 1k, bit-identical over 256 generated tokens
/// including 11 whose ids fall outside rank 0's vocab shard (`perf-data/glm52-decode-emitter-abs.md`
/// §1). That matches the −0.230 ms of bandwidth floor the change removes, which is what an op at
/// 106% of the HBM ceiling is supposed to do. The host side must agree: `glm52_decode.c`'s
/// `glm_col` and `plowrt`'s `asset::shard::slice_for` both key it on the DECLARED size, so a packet
/// built without this knob still binds the full table.
fn glm_shard_head(c: &GlmCfg) -> bool {
    let on = c.tp > 1 && emit_config::active().glm_shard_head;
    assert!(
        !on || c.vocab % c.tp == 0,
        "GLM_SHARD_HEAD needs vocab ({}) divisible by tp ({}) — one blob serves every rank, so a \
         ragged last shard has no place to record its own width",
        c.vocab,
        c.tp
    );
    on
}

/// This rank's lm_head vocab shard (== `c.vocab` when replicated).
fn glm_vocab_l(c: &GlmCfg) -> u32 {
    if glm_shard_head(c) {
        c.vocab / c.tp
    } else {
        c.vocab
    }
}

/// `GLM_LINEAR_FP8=1` — keep `o_proj` and the shared expert on their CHECKPOINT block-fp8 form
/// instead of the bf16 the host prep dequantises them to.
///
/// GLM-5.2 is a block-fp8 checkpoint, but `scripts/glm52_prep.py` writes `o_proj` and the three
/// `shared_experts.*` projections as `p_bf16(dequant_blockfp8(...))` — 5.09 GB of the 19.10
/// GB/rank/token weight stream carried at 2 B/elt. The fp8 bytes and the `[128,128]`
/// `weight_scale_inv` grid are both on disk as WHOLE tensors, so republishing them is a byte copy:
/// verified element-wise, `bf16_round(fp8 * scale)` equals the prepped bf16 tensor bit for bit, so
/// this arm is the UN-ROUNDED form of the same weight, not a requantisation.
///
/// Scope, and why it is exactly these four projections: the conversion needs an opcode that reads a
/// `[128,128]` grid, and at decode that is `GEMV_FP8_BLK` (44) and `DENSE_GLU_FP8_BLK` (47). Those
/// cover `o_proj` (plain GEMV), the shared gate/up (fused GLU) and the shared down (plain GEMV).
/// The rest of the dequantised stream sits behind `GemvQkv` (fusions A and G) and `MlaMergeFold`,
/// neither of which has a block-fp8 arm — full accounting in
/// `perf-data/glm52-weight-stream-split.md`.
///
/// **PREFILL AND DECODE, since [`DevOp::GemmFp8Blk`] landed.** It was decode-only, and
/// `declare_glm_rows` REFUSED a stacked emit outright, for one reason: the knob re-declares these
/// four handles at 1 B/elt and only the decode emitters routed them to a block-fp8 opcode (44/47),
/// so `emit_glm_mla_prefill`'s `o_proj` and `emit_glm_block_prefill`'s shared expert would have put
/// a bf16 `Gemm`/`GemmGlu` on fp8 bytes and run off the end of all four tensors — no fault,
/// plausible output, wrong model. That is knob-contract §4's bug shape with the polarity reversed:
/// *the weight was swapped under an arm that was never told.*
///
/// Both prefill emitters now consult this function and route to [`emit_pf_gemm_fp8_blk`]:
/// `o_proj` on EVERY layer including the dense ones (`emit_glm_dense_block_prefill` calls the same
/// MLA emitter), and the shared expert as two `GemmFp8Blk` halves plus a `Glu` — unfused, because
/// there is no `GemmGluFp8Blk`, exactly as the MXFP4 prefill arm already unfuses for the same
/// reason. So the refusal is gone; the four handles have a T-row arm on both phases.
///
/// **MEASURED — and the recorded verdict has moved twice, in both directions.** It removes 2547
/// MB/rank/token = **−0.431 ms of floor** (`perf-data/glm52-weight-stream-split.md`). At the token,
/// against its own contemporaneous control each time:
///
/// | object | verdict |
/// |---|--:|
/// | pre-`MLA_MERGE_FOLD`-rewrite | −0.05 ms (noise) |
/// | post-fold-rewrite (`glm52-decode-emitter-abs.md` §2) | **+0.39 ms** (a regression) |
/// | 2026-07-28 12:19 object, `CORESIDENT=1` (`glm52-moe-tail-ab.md` §3.1) | **−0.44 ms** |
/// | `CORESIDENT=1`, decode-only (`glm52-linear-fp8-reeval.md` §3.1, n=3) | −0.13 ± 0.10 (noise) |
/// | SHIPPING decode knobs, decode-only (§3.2, n=6) | **−0.31 ± 0.14** (74% of floor) |
/// | **SHIPPING knobs, STACKED** (`glm52-gemm-fp8-blk.md` §8, n=6) | **−0.417 ± 0.175** (101%) |
///
/// This is §6b-STALE in both directions on one knob: the blob is unchanged and the interpreter
/// under it is not. **Do not quote a number here without checking which object produced it** —
/// re-derive against the current one with interleaved controls.
///
/// The reason it kept landing on both sides of zero is arithmetic, not sloppiness: `GemvFp8Blk` runs
/// at **966 GB/s** where bf16 `Gemv` on the same shapes runs at **1728**, so half the bytes through
/// a kernel 1.8x slower per byte is **break-even by construction** — the knob sits on the zero line
/// and the surrounding slack decides the sign. The last row is the first time it reached its whole
/// predicted floor, and that is the token around it having got ~9% shorter, NOT the kernel gap
/// closing. `gemv_rows_fp8_blk`'s memory-level parallelism is still the KERNEL item; it is now what
/// would take this knob PAST its floor rather than up to it.
///
/// Gate for shipping it is `scripts/glm52_prefill_gate.sh`'s single-block B4 oracle plus, for the
/// PREFILL arm this knob now carries, `runtime/tests/block_fp8_gfx950_test.c`'s `run_gemm_blk` —
/// NOT token identity: greedy decode on this checkpoint forks within 3 tokens between every arm
/// INCLUDING the bf16 control, so the token stream carries no signal about a precision change here.
///
/// Requires the weight dir published by `scripts/glm52_prep_fp8_linear.py` (`.weight_fp8` +
/// `.weight_scale_inv`, additive; the bf16 `.weight` stays where it is).
fn glm_linear_fp8(enc: MoeEnc) -> bool {
    enc == MoeEnc::Fp8Blk && emit_config::active().glm_linear_fp8
}

fn glm_oproj_split4(rows: u32, width: u32, k: u32) -> bool {
    // Pinned gfx950 AITER CK kernel 8 uses 1 << splitK (splitK=2) at these shapes.
    matches!(rows, 8 | 16) && width == 6144 && k == 2048
}

fn glm_quant128_cus(cus: &[u32], rows: u32, k: u32) -> Vec<u32> {
    // PLOW_GLM_QUANT_NARROW: every decode-sized row count takes only the workgroups that own a
    // group (128 per workgroup pass); an all-CU packet over 8 rows paid 256 workgroups' gate
    // maintenance for 3 workgroups of work.
    if rows == 16 || (emit_config::active().glm_quant_narrow && rows <= 128) {
        // Four lanes quantize each group of 128; the device loop handles the tail.
        elem_cus(cus, rows * (k / 32))
    } else {
        cus.to_vec()
    }
}

fn emit_glm_qkva_w8a8(
    b: &mut Builder,
    cus: &[u32],
    n: &GlmTn,
    w: &GlmLW,
    rows: u32,
    h: u32,
    ql: u32,
    dk: u32,
    dr: u32,
    dep: u32,
    norm_quantized: bool,
) -> u32 {
    let quant = if norm_quantized {
        dep
    } else {
        b.emit(
            DevOp::QuantFp8Block128,
            glm_quant128_cus(cus, rows, h),
            &[dep],
            |d| {
                d.t[..3].copy_from_slice(&[n.qkva_xq, n.xn, n.qkva_xs]);
                d.i[..2].copy_from_slice(&[rows, h]);
            },
        )
    };
    b.emit(DevOp::GemmFp8Block128, cus.to_vec(), &[quant], |d| {
        d.t[..7].copy_from_slice(&[
            n.qlr, n.qkva_xq, w.qkva, n.qkva_xs, w.qkva_s, n.ckvraw, n.krr,
        ]);
        d.i[..6].copy_from_slice(&[rows, ql + dk + dr, h, 16, ql, dk]);
    })
}

fn emit_glm_mla_query_w8a8(
    b: &mut Builder,
    cus: &[u32],
    n: &GlmTn,
    w: &GlmLW,
    rows: u32,
    dep: u32,
    mha: bool,
    norm_quantized: bool,
) -> (u32, u32) {
    let quant = if norm_quantized {
        dep
    } else {
        b.emit(
            DevOp::QuantFp8Block128,
            glm_quant128_cus(cus, rows, 2048),
            &[dep],
            |d| {
                d.t[..3].copy_from_slice(&[n.qb_xq, n.qlat, n.qb_xs]);
                d.i[..2].copy_from_slice(&[rows, 2048])
            },
        )
    };
    let zero = b.emit(DevOp::ZeroF32, elem_cus(cus, rows * 1024), &[dep], |d| {
        d.t[0] = n.qb;
        d.i[..2].copy_from_slice(&[rows, 1024]);
    });
    let qb = b.emit(DevOp::GemmFp8Block128, cus.to_vec(), &[quant, zero], |d| {
        d.t[..5].copy_from_slice(&[n.qb, n.qb_xq, w.qb, n.qb_xs, w.qb_s]);
        d.i[..7].copy_from_slice(&[rows, 2048, 2048, 16, 0, 0, 1]);
    });
    if mha {
        // The expanded form reads q_b's [nope | raw rope] rows directly (flash applies RoPE).
        return (qb, quant);
    }
    let done = b.emit(DevOp::MlaBmmFp8, cus.to_vec(), &[qb], |d| {
        d.t[..5].copy_from_slice(&[n.qa, n.qb, w.wk, w.wk_s, n.qrr]);
        d.i[..5].copy_from_slice(&[rows, 8, 512, 192, 1]);
    });
    (done, quant)
}

fn emit_glm_indexer_wq_w8a8(
    b: &mut Builder,
    cus: &[u32],
    n: &GlmTn,
    w: &GlmLW,
    out: u32,
    rows: u32,
    quant: u32,
) -> u32 {
    assert!(w.blk_iwqb != TENSOR_NONE && w.blk_iwqb_s != TENSOR_NONE);
    b.emit(DevOp::GemmFp8Block128, cus.to_vec(), &[quant], |d| {
        d.t[..5].copy_from_slice(&[out, n.qb_xq, w.blk_iwqb, n.qb_xs, w.blk_iwqb_s]);
        d.i[..4].copy_from_slice(&[rows, 4096, 2048, 16]);
    })
}

fn emit_glm_mla_value_w8a8(
    b: &mut Builder,
    cus: &[u32],
    n: &GlmTn,
    w: &GlmLW,
    rows: u32,
    splits: u32,
    dep: u32,
    normalized: bool,
) -> u32 {
    let strided = emit_config::active().glm_mla_strided_wv && rows < 32;
    let merge = if normalized {
        dep
    } else {
        b.emit(DevOp::FlashMerge, cus.to_vec(), &[dep], |d| {
            d.t[..3].copy_from_slice(&[n.olat, n.opart, n.mlpart]);
            d.i[..4].copy_from_slice(&[rows, 8, splits, 512]);
            d.i[4] = if strided { 1024 } else { 0 };
            // Coarse dependency and one split: the device may normalize flat over the whole
            // [rows, heads, 512] block instead of per (row, head) workgroup items.
            d.i[6] = u32::from(!strided && splits == 1);
        })
    };
    b.emit(DevOp::MlaBmmFp8, cus.to_vec(), &[merge], |d| {
        d.t[..4].copy_from_slice(&[n.oat, n.olat, w.wv, w.wv_s]);
        d.i[..4].copy_from_slice(&[rows, 8, 256, 512]);
        d.i[5] = if strided { 1024 } else { 0 };
    })
}

fn emit_glm_oproj_w8a8(
    b: &mut Builder,
    cus: &[u32],
    n: &GlmTn,
    out: u32,
    weight: u32,
    scale: u32,
    rows: u32,
    width: u32,
    k: u32,
    deps: &[u32],
) -> u32 {
    assert!(
        k > 0 && k % 128 == 0,
        "block128 GEMM requires K divisible by 128"
    );
    let quant = b.emit(
        DevOp::QuantFp8Block128,
        glm_quant128_cus(cus, rows, k),
        deps,
        |d| {
            d.t[0] = n.blk_xq;
            d.t[1] = n.oat;
            d.t[2] = n.blk_xs;
            d.i[0] = rows;
            d.i[1] = k;
        },
    );
    let split4 = glm_oproj_split4(rows, width, k);
    let split8 = rows == 1 && width == 6144 && k == 2048;
    let mut gemm_deps = vec![quant];
    if split8 {
        let zero = b.emit(DevOp::ZeroF32, elem_cus(cus, width / 2), deps, |d| {
            d.t[0] = out;
            d.i[..2].copy_from_slice(&[rows, width / 2]);
        });
        gemm_deps.push(zero);
    }
    let op = if split4 {
        DevOp::GemmFp8Block128Split4
    } else {
        DevOp::GemmFp8Block128
    };
    let mut done = b.emit(op, cus.to_vec(), &gemm_deps, |d| {
        d.t[0] = out;
        d.t[1] = n.blk_xq;
        d.t[2] = weight;
        d.t[3] = n.blk_xs;
        d.t[4] = scale;
        if split4 {
            assert!(n.blk_oproj_parts.iter().all(|&t| t != TENSOR_NONE));
            d.t[5..8].copy_from_slice(&n.blk_oproj_parts);
        }
        d.i[0] = rows;
        d.i[1] = width;
        d.i[2] = k;
        if split8 {
            d.i[3] = 16;
            d.i[6] = 2;
        }
    });
    if split4 {
        done = b.emit(DevOp::Sum4Bf16, spine_cus(b.n_cu()), &[done], |d| {
            d.t[0] = out;
            d.t[1..4].copy_from_slice(&n.blk_oproj_parts);
            d.i[0] = rows * width;
        });
    }
    done
}

fn emit_glm_shared_w8a8_glu(
    b: &mut Builder,
    c: &GlmCfg,
    cus: &[u32],
    n: &GlmTn,
    w: &GlmLW,
    rows: u32,
    h: u32,
    inter: u32,
    dep: u32,
) -> u32 {
    let quant = b.emit(
        DevOp::QuantFp8Block128,
        glm_quant128_cus(cus, rows, h),
        &[dep],
        |d| {
            d.t[..3].copy_from_slice(&[n.sh_xq, n.xn2, n.sh_xs]);
            d.i[..2].copy_from_slice(&[rows, h]);
        },
    );
    let halves =
        [(n.sh_gate, w.shg, w.shg_s), (n.shfu_up, w.shu, w.shu_s)].map(|(out, weight, scale)| {
            b.emit(DevOp::GemmFp8Block128, cus.to_vec(), &[quant], |d| {
                d.t[..5].copy_from_slice(&[out, n.sh_xq, weight, n.sh_xs, scale]);
                d.i[..3].copy_from_slice(&[rows, inter, h]);
                d.i[3] = if rows == 16 && h == 6144 && inter == 256 {
                    16
                } else {
                    0
                };
            })
        });
    b.emit(DevOp::Glu, elem_cus(cus, rows * inter), &halves, |d| {
        d.t[..3].copy_from_slice(&[n.shfu, n.sh_gate, n.shfu_up]);
        // 5 = BF16 SiLU result before the up multiply; the clamped form has no bf16-rounded twin.
        let (act, limit) = match c.swiglu_limit {
            Some(limit) => (packet::dev::ACT_SWIGLU_CLAMP, limit),
            None => (5, 0.0),
        };
        d.i[..2].copy_from_slice(&[rows * inter, act]);
        d.f[1] = limit;
    })
}

/// `PLOW_MOE_PF_W8A8` for one grouped prefill MoE (ops 85/86 `i[7] = 2`): 1x128 FP8 routed
/// input, fp8 x fp8 MFMA against the [128,128] weight grid, GLU output re-quantized 1x128 for
/// DOWN. Refuses rather than silently falling back when the knob meets a shape it cannot run.
fn glm_moe_pf_w8a8(
    c: &GlmCfg,
    enc: MoeEnc,
    native_moe: bool,
    tk: u32,
    imoe_e: u32,
    h: u32,
) -> bool {
    if !emit_config::active().moe_pf_w8a8 {
        return false;
    }
    assert!(
        enc == MoeEnc::Fp8Blk
            && crate::emit_is_amd()
            && crate::amd_target::active().1 == hwspec::IsaLevel::Gfx950,
        "PLOW_MOE_PF_W8A8 requires gfx950 and block-FP8 experts"
    );
    // The gfx950 AITER route owns the routed experts; PLOW_MOE_PF_W8A8 keeps the dense layers.
    if native_moe && emit_config::active().glm_moe_resident() {
        return false;
    }
    assert!(
        !c.ep
            && !native_moe
            && !emit_config::active().glm_routed_w8a8
            && moe_pf_fuse(tk) == MoePfFuse::None,
        "PLOW_MOE_PF_W8A8 excludes EP, vendor MoE, PLOW_GLM_ROUTED_W8A8 and fused reductions"
    );
    assert!(
        imoe_e % 256 == 0 && h % 128 == 0,
        "PLOW_MOE_PF_W8A8 needs intermediate % 256 == 0 and H % 128 == 0"
    );
    true
}

/// `PLOW_MOE_DEC_W8A8`: the grouped decode rungs (rows > 1) take the W8A8 pair too.
fn glm_moe_dec_w8a8() -> bool {
    let on = emit_config::active().moe_dec_w8a8;
    assert!(
        !on || emit_config::active().moe_pf_w8a8,
        "PLOW_MOE_DEC_W8A8 requires PLOW_MOE_PF_W8A8"
    );
    on
}

/// `PLOW_MOE_PF_W8A8_SPLIT`: the W8A8 pair runs two-term (hi + lo/16) fp8 activations.
fn glm_moe_pf_w8a8_split() -> bool {
    let on = emit_config::active().moe_pf_w8a8_split;
    assert!(
        !on || emit_config::active().moe_pf_w8a8,
        "PLOW_MOE_PF_W8A8_SPLIT requires PLOW_MOE_PF_W8A8"
    );
    on
}

fn emit_glm_routed_w8a8(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    w: &GlmLW,
    rows: u32,
    h: u32,
    inter: u32,
    experts: u32,
    topk: u32,
    norm: u32,
    aligned: u32,
) -> u32 {
    // `MoeGluFp8Block128` carries no act code: SiLU in the kernel, clamped when f[1] > 0.
    let all = b.all();
    let quant = b.emit(
        DevOp::QuantFp8Block128,
        glm_quant128_cus(&all, rows, h),
        &[norm],
        |d| {
            d.t[..3].copy_from_slice(&[n.routed_xq, n.xn2, n.routed_xs]);
            d.i[..2].copy_from_slice(&[rows, h]);
        },
    );
    let glu = b.emit(
        DevOp::MoeGluFp8Block128,
        all.clone(),
        &[quant, aligned],
        |d| {
            d.t[..7].copy_from_slice(&[
                n.fu_g,
                n.routed_xq,
                n.routed_xs,
                w.ewt,
                w.est,
                n.meta,
                n.row_token,
            ]);
            d.i[..4].copy_from_slice(&[inter, h, experts, rows]);
            d.f[1] = c.swiglu_limit.unwrap_or(0.0);
        },
    );
    let hidden = b.emit(DevOp::MoeQuantFp8Block128, all.clone(), &[glu], |d| {
        d.t[..6].copy_from_slice(&[
            n.routed_hq,
            n.fu_g,
            n.routed_hs,
            n.meta,
            n.row_partidx,
            n.part,
        ]);
        d.i[..5].copy_from_slice(&[inter, experts, topk, rows, h]);
    });
    b.emit(DevOp::MoeDownFp8Block128, all, &[hidden], |d| {
        d.t.copy_from_slice(&[
            n.part,
            n.routed_hq,
            n.routed_hs,
            w.ewt,
            w.est,
            n.meta,
            n.row_partidx,
            n.row_gate,
        ]);
        d.i[..5].copy_from_slice(&[inter, h, experts, topk, rows]);
    })
}

fn emit_glm_shared_w8a8_down(
    b: &mut Builder,
    cus: &[u32],
    n: &GlmTn,
    w: &GlmLW,
    rows: u32,
    h: u32,
    inter: u32,
    out: u32,
    dep: u32,
) -> u32 {
    let quant = b.emit(
        DevOp::QuantFp8Block128,
        glm_quant128_cus(cus, rows, inter),
        &[dep],
        |d| {
            d.t[..3].copy_from_slice(&[n.sh_hq, n.shfu, n.sh_hs]);
            d.i[..2].copy_from_slice(&[rows, inter]);
        },
    );
    b.emit(DevOp::GemmFp8Block128, cus.to_vec(), &[quant], |d| {
        d.t[..5].copy_from_slice(&[out, n.sh_hq, w.shd, n.sh_hs, w.shd_s]);
        d.i[..3].copy_from_slice(&[rows, h, inter]);
        d.i[3] = if rows == 16 && h == 6144 && inter == 256 {
            16
        } else {
            0
        };
    })
}

/// `PLOW_GLM_MOE_SHARED_FOLD=1` — the shared expert becomes routed expert `n_exp` with a
/// constant gate of 1.0, so the native MoE call runs top-(k+1) over n_exp+1 experts.
///
/// GLM's shared expert is shape-identical to one routed expert (`moe_intermediate_size` gate/up
/// and down, the same `[128,128]` block-fp8 grid), and every token passes through it with weight
/// 1. AITER and vLLM therefore fold it into the fused call as one extra expert — AITER's own
/// GLM-5 gfx942 tuning table (`a8w8_blockscale_tuned_fmoe_glm5_1.csv`) is indexed by
/// **expert 257, topk 9**, not 256/8, so the configuration plow already picks out of that table
/// was tuned with the shared expert inside the call. plow instead ran it as two interpreter
/// GEMMs — `GemmGlu` [T,256,6144] + `Gemm` [T,6144,256], 35 + 19 ms per 8192-row chunk at
/// ~105 TF/s against the fused call's 530 — and the fold buys that back for the cost of one
/// extra (token, expert) pair per token (+1/k on the fmoe k-loop).
///
/// THREE THINGS MOVE, and they have to move together:
///   * the ROUTER writes a `k+1`th slot per token, `{expert n_exp, gate 1.0}` (`i[5]`), so the
///     align/sort chain sees a genuine top-(k+1) table it can histogram without knowing why;
///   * every `n_exp`/`k`-shaped buffer (`tab`, `moe_meta`, the three row maps, the expert
///     pointer tables) is sized at `n_exp+1` / `k+1`;
///   * the shared expert's own GLU/down packets are NOT emitted and `MoeCombinePf`'s `shared`
///     operand becomes `TENSOR_NONE` (`d_moe_combine_pf` already spells "no shared" that way).
///
/// NOT bit-identical, and not only by reassociation: the shared expert stops being a bf16 GEMM
/// pair and becomes block-fp8 W8 against the A8 activation quant the routed experts already use
/// — the checkpoint's OWN fp8 bytes rather than the lite prep's bf16 dequant of them, which is
/// what vLLM serves. Block-FP8 requires the native AITER MoE route. MXFP4 folds into the
/// interpreter's grouped A4W4 chain (ops 85/86, or the lean stage-1 object): the shared expert
/// moves from W4A16 GEMMs to A4W4 like vLLM's, over its own MXFP4 bytes. Both require TP, not
/// EP (neither `c.ep` nor `PLOW_MOE_PREFILL_EP`): under EP the routed experts are distributed
/// whole across ranks while the shared expert is TP-sliced on every rank, so it has no single
/// owner to be expert 256 of.
/// GLM-5.3-Flash's native AITER route on gfx950 (`PLOW_GLM_MOE_RESIDENT`, H4096 / E288 top-8 /
/// I256 per rank at TP8 on 256 CUs): the SORTED call at every rung — decode included, where the
/// gfx942 route runs the flat object — over `GFX950_TILES` (plowrt `amd_moe_aiter.rs`).
fn glm_aiter_gfx950(c: &GlmCfg, n_cu: u32, enc: MoeEnc) -> bool {
    emit_config::active().glm_moe_resident()
        && enc == MoeEnc::Fp8Blk
        && c.tp == 8
        && !c.ep
        && n_cu == 256
        && (c.hidden, c.n_exp, c.top_k, c.moe_inter / c.tp) == (4096, 288, 8, 256)
}

fn glm_shared_fold(c: &GlmCfg, enc: MoeEnc) -> bool {
    let cfg = emit_config::active();
    cfg.glm_moe_shared_fold
        && match enc {
            // The grouped W8A8 chain (dedicated moe_fp8_pf object or the interpreter arms) reads
            // the `_sf` table as one more expert, like the native call.
            MoeEnc::Fp8Blk => {
                cfg.glm_moe_aiter()
                    || cfg.glm_moe_resident()
                    || (cfg.moe_pf_w8a8 && cfg.moe_fp8_pf_lean && !cfg.glm_routed_w8a8)
            }
            MoeEnc::Mxfp4 => !cfg.moe_prefill_ep,
            _ => false,
        }
        && !c.ep
        && c.tp > 1
}

/// OPT-IN (`PLOW_GLM_OFOLD=1`): the MlaMergeFold+o_proj fusion (fusion-audit seam 1).
///
/// At prefill nsplit==1 the merge is exactly `oat = normalize(opart) × W_uv`, so the pair
/// collapses to ONE GEMM `og_tp = opart_norm × W_ofold` against the prep-derived
/// `derived.o_fold.weight` (= W_uv·W_o per head, scripts/glm52_prep_ofold.py). The V2 flash
/// writes NORMALIZED bf16 rows via packet i[6] (its epilogue holds each row's `l`), the
/// merge packet disappears, and the [T, nh_l*VD] `oat` round trip plus the mlpart write go
/// with it. ~1.84× more o-GEMM FLOPs, but measured o_proj rate makes the fused GEMM cheaper
/// than the pair (audit table). bf16 GEMM path only — the block-fp8 and MXFP4 o_proj arms
/// have no fused weight; and it REQUIRES the V2 flash routing at serve (the 8-wave kernel
/// ignores i[6] and would leave unnormalized f32 partials for the GEMM to read as bf16) —
/// plowrt refuses an ofold blob unless PLOW_MLA_PF_V2=1 and the flash object carries
/// `plow_glm_ofold_arm`. Numerics: reassociated (fused weight, f32 carried through K),
/// logit-gate class, NOT bit-identical.
fn glm_ofold(enc: MoeEnc) -> bool {
    emit_config::active().glm_ofold && !glm_linear_fp8(enc) && enc != MoeEnc::Mxfp4
}

/// `PLOW_GLM_GEMM_BLK`: the prefill projections that take the native block-scale FP8 route
/// (`GemmBlkPf`). Only whole checkpoint block-FP8 tensors, or block-row-aligned slices of one,
/// are nameable: `q_absorb` and `q_rope` are prep products with no scale grid of their own.
#[derive(Clone, Copy, Default)]
struct GlmBlk {
    q_a: bool,
    kv_a: bool,
    wq_b: bool,
    o_proj: bool,
}

impl GlmBlk {
    fn any(self) -> bool {
        self.q_a || self.kv_a || self.wq_b || self.o_proj
    }
}

fn glm_gemm_blk() -> GlmBlk {
    let spec = emit_config::active()
        .glm_gemm_blk
        .clone()
        .unwrap_or_default();
    let mut set = GlmBlk::default();
    for name in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match name {
            "1" | "true" => {
                set = GlmBlk {
                    q_a: true,
                    kv_a: true,
                    wq_b: true,
                    o_proj: true,
                }
            }
            "0" | "false" => {}
            "q_a" => set.q_a = true,
            "kv_a" => set.kv_a = true,
            "wq_b" => set.wq_b = true,
            "o_proj" => set.o_proj = true,
            other => {
                panic!("PLOW_GLM_GEMM_BLK: unknown projection {other:?} (q_a, kv_a, wq_b, o_proj)")
            }
        }
    }
    set
}

/// OPT-IN (PLOW_GLM_FP8_KV=1): store the MLA latent cache (`kv.{l}.ckv`) as e4m3 with a per-row
/// f32 scale (`kv.{l}.scale`), exactly the K3 form — the latent writer becomes `HeadNormRopeFp8`
/// (RMSNorm + quantize + scale record in one pass) and the dense flash swaps to the `*Fp8` MLA
/// opcodes (109/110), which read half the KV bytes. The 64-wide rope cache (`krot`) stays bf16
/// (`i[6]=0`), matching the shipped K3 arm. NOT bit-identical to the bf16 arm — e4m3 has 3
/// mantissa bits — so this ships only behind its own serve gate. Unset = byte-identical emit.
///
/// Sparse FP8 uses the same opcodes with `j[0] = selected-handle + 1`; zero remains dense.
/// The runtime requires sparse-FP8 object markers before accepting that extension.
fn glm_fp8_kv() -> bool {
    emit_config::active().glm_fp8_kv()
}

/// One DENSE prefill GEMM against CHECKPOINT block-fp8 weights — [`DevOp::GemmFp8Blk`] (107).
///
/// `C[t, nn] bf16 = A[t, k] bf16 · W[nn, k] e4m3`, with the checkpoint's own `[128,128]`
/// `weight_scale_inv` grid at `t[3]`. The kernel indexes it `S[(n >> 7) * ceil(K/128) + (k >> 7)]`
/// — byte for byte the convention `gemv_rows_fp8_blk` (44), `d_dense_glu_fp8_blk` (47) and
/// `d_moe_group_pf_t<FP8=true>` (85/86) already read, which is why this takes the SAME handles the
/// decode emitters bind rather than a re-quantised copy.
///
/// # Why this exists rather than a re-route
///
/// It is the arm whose absence made [`glm_linear_fp8`] decode-only. `GemmFp8` (33) / `GemmGluFp8`
/// (36) are the **w8a8** rung — one f32 per output CHANNEL plus a per-row activation scale from
/// `QuantFp8` — so they can neither address a `[128,128]` grid nor run without an fp8 A operand
/// this path does not produce. Ops 85/86 do carry a real block-fp8 prefill body, but only under
/// the grouped-MoE contract (expert weight/scale TABLES, `MoeAlignPf`'s `meta`, `row_token` gather
/// indices, `row_partidx`/`row_gate` scatter+scale maps, f32 `part[T*k, H]` output). A plain
/// `o_proj` has none of that. See `d_gemm_fp8_blk` in `runtime/amd/op_gemm.h`.
///
/// # No tile selection, and it is a register fact
///
/// Emitted DIRECTLY, not through [`pick_tile`]. An arbitrary-f32 block scale cannot ride the cvt's
/// E8M0 `scalef32` operand, so it must be PROMOTED into a second f32 accumulator every 128 K —
/// which DOUBLES a tile's accumulator cost. Of the five rungs the bf16/w8a8/mxfp4 families carry,
/// 192x256 would need 192 accumulator registers and 256x256 would need 256 (the whole AGPR file,
/// i.e. it cannot run 8 waves at all). Only 64x128 / 128x128 / 128x256 are buildable, and a
/// `QuantScheme::BlockFp8` row in `gfx950_gemm_inventory` must name five opcodes. Adding rungs
/// there also re-stales every tunedb record. One rung, chosen once, recorded in the kernel header.
fn emit_pf_gemm_fp8_blk(
    b: &mut Builder,
    cus: &[u32],
    out: u32,
    x: u32,
    wt: u32,
    sc: u32,
    t: u32,
    nn: u32,
    k: u32,
    deps: &[u32],
) -> u32 {
    // A block-fp8 weight whose scale handle is TENSOR_NONE is a null pointer in the kernel's
    // promotion, i.e. a fault or garbage rather than a wrong number. Both handles come from the
    // same `lin_fp8` branch in `declare_glm_rows`, so this can only fire on a future edit that
    // splits them — which is exactly when it is worth having.
    assert!(
        wt != TENSOR_NONE && sc != TENSOR_NONE,
        "GemmFp8Blk needs BOTH the .weight_fp8 bytes and the .weight_scale_inv grid \
         (weight={wt}, scale={sc}); `declare_glm_rows` declares them as a pair under \
         GLM_LINEAR_FP8 and neither is optional"
    );
    // KEXACT. `d_gemm_fp8_blk` is instantiated with the exact-K B-fetch, so a K that is not a whole
    // number of BK=64 tiles reads 8 halves past the row end and the MFMA silently accumulates the
    // NEXT output channel's weights — plausible output, wrong model, no fault. A ragged N is fine
    // (guarded per element) and a ragged M is fine (guarded per row); only K is unforgiving.
    // Every real block-fp8 K is a 128-multiple by construction (the scale grid is [128,128]), so
    // this can only fire on a shape the checkpoint could not have quantised this way.
    assert!(
        k % 64 == 0,
        "GemmFp8Blk needs K % 64 == 0 (K = {k}); the kernel is the KEXACT instantiation and a \
         ragged K-tile would read past the weight row into the next output channel with no fault"
    );
    b.emit(DevOp::GemmFp8Blk, cus.to_vec(), deps, |d| {
        d.t[0] = out;
        d.t[1] = x;
        d.t[2] = wt;
        d.t[3] = sc;
        d.i[0] = t;
        d.i[1] = nn;
        d.i[2] = k;
    })
}

/// One DENSE prefill GEMM against DeepSeek-V4.1's `[32, 32]` **ue8m0** block-fp8 weights —
/// [`DevOp::GemmFp8Mx`] (216). The twin of [`emit_pf_gemm_fp8_blk`], and deliberately a separate
/// function for the same reason it is a separate opcode.
///
/// `C[t, nn] bf16 = A[t, k] bf16 · W[nn, k] e4m3`, with the checkpoint's own
/// `[ceil(N/32)][ceil(K/32)]` ue8m0 **byte** grid at `t[3]`. The kernel indexes it
/// `S[nsblk * ceil(K/32) + kb]` — see `d_gemm_t<WFP8MX>` in `runtime/amd/op_gemm_common.h`.
///
/// # Why not a flag on op 107
///
/// 107 reads **f32** entries over a grid blocked 128 on both axes; this reads **bytes** over one
/// blocked 32. Handing 107 a V4.1 scale handle does not fault — it rescales every output by a
/// number read out of the wrong type at the wrong stride, and the model merely gets worse. The
/// encoding lives in the opcode so that mismatch is a load-time refusal instead of a silent one.
///
/// # What gates the shapes
///
/// `K % 32 == 0`, and unlike 107's `K % 64` this is not a margin the checkpoint happens to
/// satisfy — it is the same fact twice. The kernel is the KEXACT instantiation at `BK = 32`, and
/// a V4.1 scale grid could not exist at all unless K were a whole number of 32-blocks, so any K
/// reaching here with a remainder means the grid bound to `t[3]` is not this weight's.
///
/// A ragged N is fine (guarded per element, and the kernel clamps its N-scale row so a tile whose
/// upper j-groups sit past `ceil(N/32)` does not read off the end — `attn.wkv` at N = 576 is
/// exactly that case). Only K is unforgiving.
pub(crate) fn emit_pf_gemm_fp8_mx(
    b: &mut Builder,
    cus: &[u32],
    out: u32,
    x: u32,
    wt: u32,
    sc: u32,
    t: u32,
    nn: u32,
    k: u32,
    deps: &[u32],
) -> u32 {
    emit_pf_gemm_fp8_mx_band(b, cus, out, x, wt, sc, t, nn, k, 0, deps)
}

/// [`emit_pf_gemm_fp8_mx`] over ONE row band: `t` rows starting at `row0` of both A and C. The
/// weight and its scale grid are indexed by N and K only, so they do not move with the rows, and
/// disjoint bands over the same tiles sum identically to the whole -- which is what lets the
/// caller start a band's all-reduce while later bands are still in the GEMM.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_pf_gemm_fp8_mx_band(
    b: &mut Builder,
    cus: &[u32],
    out: u32,
    x: u32,
    wt: u32,
    sc: u32,
    t: u32,
    nn: u32,
    k: u32,
    row0: u32,
    deps: &[u32],
) -> u32 {
    // Same pairing rule as 107: a block-fp8 weight whose scale handle is TENSOR_NONE is a null
    // pointer inside the kernel's promotion, i.e. a fault or garbage rather than a wrong number.
    assert!(
        wt != TENSOR_NONE && sc != TENSOR_NONE,
        "GemmFp8Mx needs BOTH the e4m3 weight bytes and the ue8m0 scale grid (weight={wt}, scale={sc}); they are declared as a pair and neither is optional"
    );
    assert!(
        k % 32 == 0,
        "GemmFp8Mx needs K % 32 == 0 (K = {k}); the kernel is the KEXACT instantiation at BK=32, and a V4.1 [32,32] scale grid could not exist for a K with a remainder — so this says the grid bound here is not this weight's, not merely that the tail is ragged"
    );
    // THE OPERAND MUST BE THE SHAPE WE ARE ABOUT TO CLAIM IT IS. A weight declared at one size
    // and read at another does not fault: the kernel reads whatever is at the handle, so a
    // full-size [8192, 4096] wo_a read with a per-rank N = 1024 hands EVERY rank group 0's rows
    // instead of its own. Checked here because it is cheap, and because it already happened once.
    let wb = b.tensor_bytes(wt);
    assert_eq!(
        wb,
        nn as u64 * k as u64,
        "GemmFp8Mx weight {:?} is declared {wb} bytes but this emit reads it as [{nn}, {k}] e4m3 \
         = {} bytes. A per-rank shape against a full-size declaration gives every rank the first \
         shard of the weight, silently.",
        b.tensor_name(wt),
        nn as u64 * k as u64
    );
    let sb = b.tensor_bytes(sc);
    let want_sc = (nn as u64).div_ceil(32) * (k as u64).div_ceil(32);
    assert_eq!(
        sb,
        want_sc,
        "GemmFp8Mx scale {:?} is declared {sb} bytes but a [{nn}, {k}] ue8m0 grid is {want_sc}",
        b.tensor_name(sc)
    );
    b.emit(DevOp::GemmFp8Mx, cus.to_vec(), deps, |d| {
        d.t[0] = out;
        d.t[1] = x;
        d.t[2] = wt;
        d.t[3] = sc;
        d.i[0] = t;
        d.i[1] = nn;
        d.i[2] = k;
        d.i[4] = row0; // a_row0
        d.i[5] = row0; // c_row0
    })
}

/// `GLM_SHARED_GLU_SPLIT=1` — run `GLM_LINEAR_FP8`'s shared gate/up as TWO CO-RESIDENT
/// `GEMV_FP8_BLK` (44) halves + a `Glu` (5) instead of ONE `DENSE_GLU_FP8_BLK` (47).
///
/// **MEASURED AT −0.017 ms, i.e. NOTHING, and OPT-IN for that reason.** GLM-5.2 TP4, 4x gfx950,
/// real weights, ctx 1024, 65 steps, 3 interleaved folds, own contemporaneous control:
/// 29.504 / 29.524 / 29.551 -> 29.493 / 29.513 / 29.521 ms/token. The kernel arithmetic below is
/// right and the isolated ratio is 3.8x; it did not survive contact with the interpreter, which is
/// the third instance of an isolated-kernel win being falsified at the endpoint
/// (`perf-data/glm52-moe-tail-ab.md` §3). It also costs ONE EXTRA bf16 ROUNDING — op 47 keeps `g`
/// and `u` in f32 registers through the SwiGLU, the split writes both to bf16 and re-reads them —
/// so with no time to show for it there is no reason to make it the default. Kept as the
/// instrument that priced it, and as the record of the mechanism.
///
/// **Op 47's kernel is genuinely 2.2x slower per byte, and the cause is its WORK WALK, not its
/// bytes.** Isolated, GLM TP4 shape `(imoe_l=512, H=6144)`, 6200 GB/s denominator:
///
/// | shared gate/up | us | % of ceiling |
/// |---|--:|--:|
/// | bf16 `GemvGlu` (19), shipped today | 3.26 | 62.2 |
/// | fp8 `DenseGluFp8Blk` (47) | **7.17** | 14.2 |
///
/// Half the weight bytes, 2.2x the wall time. `d_dense_glu_fp8_blk` walks
/// `n = slice*PLOW_WAVES + wave`, so at `N=512` over `nblk=256` only slices `0..63` get any output
/// at all: **192 of 256 workgroups run empty**, and the 512 waves that do run use
/// `wave_dot_fp8_blk`, which keeps ONE load in flight per wave and reads `x` from GLOBAL. Op 44's
/// `gemv_rows_fp8_blk` spreads the same outputs over ALL `nblk` workgroups
/// (`gv_per = ceil(N/nblk)`), keeps `UN=3` chunks in flight per column and stages `x` in LDS.
///
/// Splitting the two projections onto DISJOINT CU halves is what recovers the parallelism the
/// concatenated `[2*imoe_l, H]` block would have bought without touching a weight on disk: gate on
/// `shared_cus[..half]` and up on `shared_cus[half..]`, both gated only on the post-attn norm, is
/// `2 * (512 waves over 128 CUs)` = 4 waves/CU — the same wave-per-CU occupancy as one `N=1024`
/// packet over 256 CUs, and 4x the in-flight weight bytes of op 47. Emitting the two halves on the
/// SAME CU set instead would serialise them per workgroup and halve that back.
///
/// Cost: two extra gates per sparse layer (the second GEMV and the `Glu`). `Glu` is 512 elements on
/// ONE workgroup, so it is a gate, not work.
///
/// This is the same unfusing `emit_glm_moe_prefill_block` already does on the MXFP4 arm (two
/// matmuls + `Glu` because there is no `GemmGluMxfp4`) — same operand slots, same `n.shfu_up`.
fn glm_shared_glu_split(enc: MoeEnc) -> bool {
    glm_linear_fp8(enc) && emit_config::active().glm_shared_glu_split
}

/// The two DISJOINT CU halves the co-resident gate/up GEMVs run on.
///
/// Disjointness IS the mechanism. Two packets on the SAME workgroup set run one after the other on
/// each workgroup — the interpreter walks the stream per workgroup — so emitting both halves on
/// `shared_cus` would give 2 waves/CU in flight at a time, exactly the serialisation this exists to
/// undo. A 1-CU slice cannot be split and degenerates to the serial arrangement; `b.emit` refuses
/// an empty CU set, so returning the whole slice twice is the only legal answer there.
fn glm_glu_halves(cus: &[u32]) -> (Vec<u32>, Vec<u32>) {
    if cus.len() < 2 {
        return (cus.to_vec(), cus.to_vec());
    }
    let half = cus.len() / 2;
    (cus[..half].to_vec(), cus[half..].to_vec())
}

/// Gathered-row tile height of the grouped MoE prefill GEMM. Mirrors `MPF_BM` in
/// `runtime/amd/op_moe.h`: the align op pads each expert's gathered-row range up to a whole tile, so
/// the padded row bound is `T*k + n_exp*(MPF_BM-1)` and NOT `T*k`. Sizing the gathered arrays from
/// `T*k` would be an out-of-bounds device write that is invisible at small expert counts.
// 128, not 64: this is a SIZING upper bound, and the OCC4 batched-decode object builds the
// grouped tile at MPF_BM=128 (build_gfx942.sh) while the prefill objects keep 64. The align
// op pads each expert to the OBJECT'S tile height, so the host buffer bound must cover the
// largest variant — undersizing is an out-of-bounds device write with no symptom at low
// expert counts (the header note above). Costs ~25 MB/rank of fu_g at T=8192, n_exp=256.
pub(crate) const MPF_BM: u32 = 128;

/// `i[3]` on the router ops, bit by bit. Mirrors FLAGS in the B4 harness.
pub(crate) mod router_flag {
    pub(crate) const SIGMOID: u32 = 1;
    pub(crate) const NORM_TOPK: u32 = 2;
    pub(crate) const BIAS: u32 = 4;
    pub(crate) const F32_LOGIT: u32 = 8;
    pub(crate) const HASH_SELECT: u32 = 16;
    pub(crate) const SQRTSOFTPLUS: u32 = 32;
}

/// GLM/DeepSeek-V3/Kimi: sigmoid scoring, normalised gates, and a selection bias.
/// PLOW_GLM_ROUTER_RAW: the per-row arrival counters of a raw router at `rows`, when the knob is
/// on and the score op is the f32 GemmF32 the raw kernel reproduces.
fn glm_router_raw_ctr(b: &mut Builder, score_op: DevOp, rows: u32) -> Option<u32> {
    (emit_config::active().glm_router_raw && score_op == DevOp::GemmF32)
        .then(|| b.tensor(&format!("act.router_raw.{rows}.ctr"), u64::from(rows) * 128))
}

/// The top-k operands of a router GemmF32 marked `ROUTER_RAW_MARK` (packet/dev.rs).
fn glm_router_raw_fields(
    d: &mut DevInst,
    c: &GlmCfg,
    tab: u32,
    bias: u32,
    ctr: u32,
    shared_tail: bool,
) {
    d.t[3] = tab;
    d.t[4] = bias;
    d.t[5] = ctr;
    d.i[3] = c.top_k;
    d.i[4] = GLM_ROUTER_FLAGS;
    d.i[5] = u32::from(shared_tail);
    d.i[6] = c.n_group | (c.topk_group << 16);
    d.i[7] = packet::dev::ROUTER_RAW_MARK;
    d.f[0] = c.route_scale;
}

const GLM_ROUTER_FLAGS: u32 =
    router_flag::SIGMOID | router_flag::NORM_TOPK | router_flag::BIAS | router_flag::F32_LOGIT;
/// Expert/shared GLU activation = SiLU (SwiGLU). Mirrors ACT in the B4 harness.
const GLM_ACT_SILU: u32 = 1;

/// `(act, f1)` for this checkpoint's GLUs: the clamped pair form when the config carries
/// `swiglu_limit`, plain SiLU (and an untouched `f1`) otherwise.
fn glm_glu_act(c: &GlmCfg) -> (u32, f32) {
    match c.swiglu_limit {
        Some(limit) => (packet::dev::ACT_SWIGLU_CLAMP, limit),
        None => (GLM_ACT_SILU, 0.0),
    }
}

/// The bf16 / MXFP4 GEMM and GEMV GLU epilogues are gate-only (`act_gate_only`,
/// op_gemm_common.h) and poison the clamp code to NaN, so a clamped checkpoint must not reach them.
fn glm_require_gate_only_act(c: &GlmCfg, op: DevOp) {
    assert!(
        c.swiglu_limit.is_none(),
        "{op:?} cannot apply swiglu_limit={:?}: its GLU epilogue is gate-only; route this GLU \
         through a block-fp8 or MoE pair-form op",
        c.swiglu_limit
    );
}

mod kimi_k3;
pub(crate) use kimi_k3::{k3_emit_full, kimi_k3_emit};

mod dsv41;
pub(crate) use dsv41::{cfg_dsv41, dsv41_emit_block_plan, dsv41_gaps, dsv41_shard_check};

// ===== tests moved from lib.rs (module breakdown): access mla internals directly =====
#[cfg(test)]
#[path = "mla/ckpt_quant_tests.rs"]
mod ckpt_quant_tests;

#[cfg(test)]
#[path = "mla/ctx_bound_tests.rs"]
mod ctx_bound_tests;

#[cfg(test)]
#[path = "mla/glm_tests.rs"]
mod glm_tests;

#[cfg(test)]
#[path = "mla/kimi_tests.rs"]
mod kimi_tests;

#[cfg(test)]
#[path = "mla/nemotron_tests.rs"]
mod nemotron_tests;

#[cfg(test)]
#[path = "mla/dsv41_tests.rs"]
mod dsv41_tests;
