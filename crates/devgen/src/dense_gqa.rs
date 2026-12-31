use crate::*;

/// Is the emit target AMD? `--arch gfx*` or a `--gpu` the registry says is an AMD part.
///
/// Both signals, for the reason `check_fp8_a_scale_bound` documents: they can disagree, and the
/// assets that motivated that gate were emitted `--arch sm_120a` for an MI350X. An empty `--arch`
/// with an empty `--gpu` (the golden tests, the legacy CLI) answers false, so those emissions stay
/// byte for byte what they were.
pub(super) fn target_is_amd(arch: &str, gpu: &str) -> bool {
    arch.starts_with("gfx")
        || hwspec::registry::lookup(gpu).is_some_and(|s| s.vendor == hwspec::Vendor::Amd)
}

/// Is the emit target the plowrt CPU engine? `--arch amx|avx512|cpu` or a `--gpu` the registry
/// says is an Intel CPU. The CPU engine interprets the NVIDIA-format packet, so a CPU target takes
/// every `sm_120a` emit decision; only the labels (`--gpu`, `--arch`) differ.
pub fn target_is_cpu(arch: &str, gpu: &str) -> bool {
    hwspec::IsaLevel::from_arch_flag(arch).is_some_and(hwspec::IsaLevel::is_cpu)
        || hwspec::registry::lookup(gpu).is_some_and(|s| s.vendor == hwspec::Vendor::Intel)
}

/// The largest `top_k` the AMD MoE routers can select. Mirrors `PLOW_MOE_MAX_TOPK` in
/// `runtime/amd/op_moe.h`, and `moe_topk_matches_the_amd_kernel` PARSES that `#define` and fails
/// if the two drift — the same discipline `GFX950_DISPATCHED` applies to `interp.hip`.
///
/// This is the compile-time half of a two-part bound; `moe_bound_topk` in the kernel is the other.
/// Both routers select into a `[PLOW_MOE_MAX_TOPK]` array, and `d_moe_router_topk`'s rank pass
/// additionally writes `wl[rank]` into an LDS carve of exactly that many entries. Past the bound
/// the kernel cannot produce the routing the packet asked for, and the failure is not a crash: the
/// table slots above the bound are never written, every expert body loops to the packet's
/// (unbounded) `top_k` operand, and the renormalisation denominator covers only the slots that
/// were filled. Fluent output, wrong expert set, wrong gates.
///
/// So the emit refuses instead.
///
/// RAISED 8 -> 16 for Kimi-K3 (top-16 of 896), after measuring that the raise is free: the gfx950
/// decode object reports the identical budget at 8 and 16 (SGPR 106, VGPR 248, occupancy 2, spill
/// 80/0, LDS 147464), and the bound appears in no emitted instruction, so every existing packet is
/// byte-identical. `runtime/amd/op_moe.h` carries the measurement and the caveat that k > 8 has
/// not yet been executed on hardware.
pub(crate) const MOE_MAX_TOPK: u32 = 16;

/// Refuse to emit a MoE packet the AMD routers cannot execute.
///
/// Called from every `config.json` parse that produces a routed-expert count, so the refusal
/// happens once, at the earliest point that knows the model's name — not at the emit site, where
/// there are four of them and a fifth would be added without this check.
pub(crate) fn require_moe_topk(top_k: u32, model: &str) {
    assert!(
        top_k <= MOE_MAX_TOPK,
        "{model}: top_k = {top_k} exceeds PLOW_MOE_MAX_TOPK = {MOE_MAX_TOPK}, the width both AMD \
         MoE routers select into (runtime/amd/op_moe.h). Emitting anyway would route to the top \
         {MOE_MAX_TOPK} of {top_k} experts, renormalise the gates over that subset, and leave the \
         remaining {} table slots unwritten for the expert bodies to read as uninitialised \
         scratch — a model that is fluent and wrong, with nothing at runtime to say so. Raise \
         PLOW_MOE_MAX_TOPK and devgen::MOE_MAX_TOPK together (a drift test enforces the pair) \
         after re-checking the LDS carve at op_moe.h and the megakernel's register budget.",
        top_k - MOE_MAX_TOPK
    );
}

/// Refuse group-limited routing that keeps fewer than `top_k` experts (or groups too small for
/// the top-2 group score): the retained-expert half of `plow_route_group_ok` in
/// runtime/common/moe_route_key.h; divisibility is the caller's assert. Below it the routers'
/// rank select and the serial reference no longer pick the same experts.
pub(crate) fn require_moe_groups(
    n_exp: u32,
    top_k: u32,
    n_group: u32,
    topk_group: u32,
    model: &str,
) {
    if n_group <= 1 || topk_group == 0 || topk_group >= n_group {
        return;
    }
    let gsz = n_exp / n_group;
    assert!(
        gsz >= 2 && topk_group * gsz >= top_k,
        "{model}: group-limited routing keeps topk_group * n_exp / n_group = {topk_group} * \
         {gsz} experts (groups of {gsz}), fewer than top_k = {top_k} or groups smaller than the \
         top-2 group score needs; the selection would fall into masked experts"
    );
}

/// Refuse to emit an MLA packet whose positional encoding this compiler cannot determine.
///
/// Same discipline and same call site as [`require_moe_topk`]: run at the `config.json` parse,
/// once, where the model's name is still in hand — not at the emit, where there are four
/// `HeadNormRope` sites and a fifth would be added without the check.
///
/// # The three ways this went wrong silently
///
/// `cfg_glm` read the theta as `v["rope_theta"].as_f64().unwrap_or(8_000_000.0)`.
///
/// 1. **NoPE routed into the rope arm.** Kimi-K3 sets `mla_use_nope: true`; its modeling code has
///    `self.rotary_emb = None` and `assert self.use_nope`, and its config carries no `rope_theta`
///    anywhere. The default handed it GLM's 8e6 and rotated 64 dims the model uses as plain
///    content dims. This is the recurring bug shape with the polarity flipped — a *correct* arm
///    selected for a model that does not want it — and the output is fluent, not broken.
/// 2. **The default was load-bearing for the SHIPPING model.** GLM-5.2's `config.json` has no
///    top-level `rope_theta` either: transformers 5.x moved it to `rope_parameters.rope_theta`
///    (= 8000000). So the emitter was not reading GLM's theta at all — it matched only because
///    the literal in this tree happens to equal it. A retrain at a different theta reads exactly
///    the same and is wrong.
/// 3. **Scaling was ignored.** `rope_scaling` / a `rope_type` other than `"default"` (yarn,
///    linear, llama3) changes the frequencies, and `declare_glm` builds its tables with
///    `RopeScale::None`. An unhandled scheme is refused instead of being applied as `default`.
///
/// So: the theta must be FOUND, the NoPE flag must AGREE with whether one was found, and the
/// scaling scheme must be one the tables actually implement. Anything else is a refusal.
pub(crate) fn require_mla_rope(
    theta: Option<f64>,
    use_nope: bool,
    rope_type: Option<&str>,
    has_rope_scaling: bool,
    model: &str,
) {
    match (use_nope, theta) {
        (true, found) => panic!(
            "{model}: `mla_use_nope` is set — this MLA carries NO positional encoding, and plow's \
             MLA emit applies an interleaved partial RoPE unconditionally. Refusing rather than \
             rotating the qk_rope dims the model treats as content: the result would be plausible \
             logits from the wrong model, with nothing at runtime to say so. (config theta: {}.) \
             Implementing NoPE is not just deleting the two HeadNormRope ops — the k-side one is \
             also the only writer of the `kv.{{l}}.krot` cache row, AND the instruction the AMD \
             loader and glm52_decode.c both SCAN for to patch that row's position each step. \
             Dropping it leaves the rope half of every cached key uninitialised and quietly \
             removes the layer from the KV-row-writer list (see `GlmCfg::rope_theta`).",
            match found {
                Some(t) => format!("{t} — present AND `mla_use_nope`, which contradict"),
                None => "absent, consistent with NoPE".to_string(),
            }
        ),
        (false, None) => panic!(
            "{model}: no RoPE theta in config.json. Looked for `rope_theta` and \
             `rope_parameters.rope_theta` (transformers 5.x spelling) and found neither, and \
             `mla_use_nope` is not set, so this is not a NoPE model either. This used to default \
             to 8000000 — GLM's value — which meant the emitter silently substituted one model's \
             positional encoding for another's. Add the key, or set `mla_use_nope` if the model \
             genuinely has none."
        ),
        (false, Some(t)) => {
            assert!(
                t.is_finite() && t > 1.0,
                "{model}: rope_theta = {t} is not a usable base for cos(p / theta^(2i/d))"
            );
            // `declare_glm` materialises its tables with `RopeScale::None`. Any scheme that
            // rescales the frequencies would be dropped here and nowhere else.
            assert!(
                !has_rope_scaling && matches!(rope_type, None | Some("default")),
                "{model}: rope_type = {:?}, rope_scaling present = {has_rope_scaling}. The MLA \
                 tables are built with RopeScale::None, so a scaled scheme (yarn / linear / \
                 llama3) would be emitted as an UNSCALED RoPE at theta {t} — correct-looking \
                 tables, wrong long-context behaviour. Wire the scheme into \
                 `GenTensor::rope_pair` before accepting it.",
                rope_type.unwrap_or("default")
            );
        }
    }
}

/// The latent width every MLA kernel in the tree is instantiated at.
///
/// Not a tuning constant and not a default — a TEMPLATE ARGUMENT, at every dispatch site in
/// `runtime/amd/interp.hip` and `runtime/nvidia/`. See [`require_mla_geometry`].
pub(crate) const MLA_DK: u32 = 512;

/// The bf16 lane width `d_mla_merge_fold`'s fast map loads through (`PLOW_MLA_FOLD_VEC`). A
/// `v_head_dim` that is not a multiple of it makes the fast map unreachable in every arm.
pub(crate) const MLA_FOLD_VEC: u32 = 4;

/// Refuse to emit an MLA packet whose geometry no kernel in this tree is instantiated for.
///
/// Same discipline and same call site as [`require_mla_rope`]: at the `config.json` parse, once,
/// with the model's name still in hand.
///
/// # Why this is a refusal and not a generalization
///
/// `cfg_glm` reads `kv_lora_rank`, `qk_rope_head_dim` and `v_head_dim` straight from the config
/// and never compared them to anything. Every MLA dispatch site then hardcodes `<512, 64>` or
/// `<512, 0>`. A model at `kv_lora_rank = 384` would emit correctly-shaped tensors and have the
/// kernel read 512 elements out of each 384-wide row — past the end of the latent cache, into
/// whatever follows it. That is the worst class in this file: not a missing arm (which on AMD
/// merely writes nothing), but a present arm reading a shape it was not built for.
///
/// **`DK` cannot be made runtime-general and it is more honest to say so than to pretend.** It
/// sets the staged LDS slab (`FA_MLA_PF2_LDS_BYTES`), the QK k-tile count `NKT`, the output
/// n-tile count `NT` and therefore the size of the `oacc[NT]` register file, and the
/// `d_mla_merge_fold` fold map. A runtime `DK` costs the arm the register allocation that is its
/// entire reason to exist, and each additional compile-time `DK` is a full re-qualification of
/// the 4-wave flash object against its 512-register cliff. The reference implementations reach
/// the same conclusion: vLLM's ROCm sparse MLA asserts `nope_head_dim == 448 && rope_head_dim ==
/// 64` outright (`rocm_aiter_mla_sparse.py::_validate_dsv4_sparse_dims`), and AITER's MLA reduce
/// dispatches from a compile-time enumerated `(num_heads, head_dim)` table whose fallthrough is
/// `AITER_CHECK(false, ...)`.
///
/// `DR` **is** general as of the zero-rope V2 arm: 0, or any multiple of the 32-deep MFMA k-tile
/// shim that the emitter's rope tables can fill. Only 0 and 64 are exercised, so anything else is
/// refused as unqualified rather than as impossible — the message says which.
///
/// `v_head_dim` is checked here because it is the same class of silent degradation one level
/// down: `d_mla_merge_fold`'s fast map needs `V % PLOW_MLA_FOLD_VEC == 0`, and a `V` that misses
/// it takes the scalar body in every arm — measured 7.7x slower, with nothing to say so.
pub(crate) fn require_mla_geometry(kv_lora: u32, qk_rope: u32, v_head: u32, model: &str) {
    assert!(
        kv_lora == MLA_DK,
        "{model}: kv_lora_rank = {kv_lora}, but every MLA kernel in this tree is instantiated at \
         DK = {MLA_DK} as a TEMPLATE ARGUMENT (runtime/amd/op_attention.h: d_flash_mla_decode, \
         d_flash_mla_prefill, d_flash_mla_prefill_v2, d_mla_merge_fold; runtime/amd/interp.hip \
         hardcodes <512, ...> at every dispatch site). Emitting anyway would produce \
         correctly-shaped tensors and have the kernel read {MLA_DK} elements out of each \
         {kv_lora}-wide latent row — past the end of the cache, into whatever follows it. DK is \
         not a runtime knob: it sizes the staged LDS slab, the QK k-tile count, and the register \
         file of the output accumulator, so a new value is a new instantiation and a full \
         re-qualification of the 4-wave flash object's 512-register budget, not a config change."
    );
    assert!(
        qk_rope == 0 || qk_rope == 64,
        "{model}: qk_rope_head_dim = {qk_rope}. The MLA bodies are general in DR (0, or a \
         multiple of the 32-deep MFMA k-tile shim), but only 0 (NoPE) and 64 are instantiated and \
         oracle-qualified. Add the instantiation at the interp.hip dispatch sites and give it \
         coverage in runtime/tests/mla_gfx950_test.c before emitting for it — an uninstantiated \
         DR does not trap on AMD, it selects a neighbouring arm that reads the wrong stride."
    );
    assert!(
        v_head > 0 && v_head % MLA_FOLD_VEC == 0,
        "{model}: v_head_dim = {v_head} is not a positive multiple of {MLA_FOLD_VEC} \
         (PLOW_MLA_FOLD_VEC). d_mla_merge_fold's fast map requires `V % VEC == 0` and there is no \
         arm without it, so every workgroup would fall into the scalar fold body — measured 7.7x \
         slower, correct, and completely silent about it."
    );
}

/// The opcodes the gfx950 interpreter actually dispatches.
///
/// Kept as `PLOW_DOP_*` spellings so the drift test can compare them to `runtime/amd/interp.hip`
/// directly, with no name mapping in between to get wrong.
///
/// WHY THIS EXISTS. AMD's dispatch `default:` is `/* PLOW_DOP_NOP */` — it writes NOTHING. An
/// opcode with no arm therefore does not trap, it silently leaves the output buffer untouched, and
/// the failure surfaces as an accuracy bug somewhere downstream. sm_120's default is `__trap()`,
/// which is why the same class of mistake is loud there and silent here. Three separate instances
/// landed in one week (a bf16 `GemmSmall` compiled out of the fp8 prefill object; the flash object
/// chosen without following the KV axis; the KV axis dragging the weight axis), and a fourth was
/// found latent: `PLOW_FUSE_ARGMAX` emits `GEMV_ARGMAX`, which has no AMD arm at all, so a decode
/// would have argmaxed over an untouched buffer and returned token 0 forever.
///
/// The `deepseek_v41` refusal, with the checkpoint's own validated numbers in it.
///
/// The geometry comes from `nn_graph::models::config`, which parses and validates V4.1 once
/// and is tested against the released shards -- devgen does NOT re-read the config. A
/// checkpoint that fails to parse still gets the static half: the claim exists to keep V4.1
/// away from the Gemma probe and the `deepseek_v3` arm, and that job does not depend on the
/// config being readable.
pub(super) fn dsv41_refusal(dir: &std::path::Path) -> String {
    // One V4.1 reader, in `mla::dsv41`, going through nn-graph's verified parser. This used to
    // inline its own copy of the wrapper/`text_config` dance; the emit path needs exactly the same
    // resolution, and two copies of it is how the two drift on the fields that are hard to read.
    let cfg = match mla::cfg_dsv41(dir) {
        Ok(c) => c,
        // A config too partial to resolve still gets the ITEMISED list, just without the
        // checkpoint's own numbers in it. The list is the actionable half of this message -- a
        // reader who hands devgen a stub config needs to know what to build just as much as one
        // who hands it the real shards, and "did not resolve" alone tells them nothing.
        Err(e) => {
            return format!(
                "deepseek_v41: no device emit yet, and this refuses rather than emitting a wrong \
                 model. The checkpoint at {} did not resolve through nn-graph: {e}. What the \
                 EMITTER still needs, independent of this config: (1) CSA2 emit -- the compressor \
                 runs on the kv_source layers and every other layer READS that cache; (2) the \
                 two-level indexer, where only the kv_source layers own index KEYS; (3) Engram's \
                 host side -- the tokenizer-derived compressed-token map and lookback cache; (4) \
                 the grouped output LoRA, which is 8 ordinary GEMMs at prefill and wants one fused \
                 kernel only at decode; (5) a full-model emit forking glm53_emit_full. See \
                 docs/amd/deepseek-v41-flash-mi300x.md section 5.6 for the ordered path.",
                dir.display()
            )
        }
    };

    let mut out = format!(
        "deepseek_v41: no device emit yet, and this refuses rather than emitting a wrong model. \
         The checkpoint parses and VALIDATES: {} layers, {} kv_source layers {:?} whose compressed \
         cache all of them read, {} indexer layers {:?}, engram at {:?}. Attention is a FULLY \
         ABSORBED MLA -- one {}-wide latent per token shared by all {} heads, no kv_b tensor at \
         all -- with a grouped output LoRA ({} x {}).",
        cfg.layers,
        cfg.kv_source.len(),
        cfg.kv_source,
        cfg.index_source.len(),
        cfg.index_source,
        cfg.engram_layers,
        cfg.head_dim,
        cfg.heads,
        cfg.o_groups,
        cfg.o_lora_rank,
    );

    // A contradiction between the config and the tensors on disk outranks the gap list: it means
    // the geometry below is not this checkpoint's, so say so first and loudly.
    let bad = mla::dsv41_shard_check(&cfg, dir);
    if !bad.is_empty() {
        out.push_str(&format!(
            " WARNING -- the shards CONTRADICT the config on {} tensor(s): {}. Fix that before \
             reading anything below.",
            bad.len(),
            bad.join("; ")
        ));
    }

    out.push_str(
        " The runtime side is partly there -- mHC, the DSA indexer, the MXFP4 experts, the \
         clamped SwiGLU and the CSA2 output de-rotation (op 213) dispatch today; the CSA2 \
         compressor (ops 212/217) and Engram (ops 214/215) exist only as kernels \
         (op_compress.h, op_engram.h) with no interpreter case yet. What the EMITTER still needs:",
    );
    for (i, gap) in mla::dsv41_gaps(&cfg).iter().enumerate() {
        out.push_str(&format!(" ({}) {gap};", i + 1));
    }
    out.push_str(
        " See docs/amd/deepseek-v41-flash-mi300x.md section 5.6 for the ordered path. `--block` is \
         not a shortcut: `hc_mult` puts mHC on EVERY layer, so there is no mHC-free block to \
         extract.",
    );
    out
}

pub(super) const GFX950_DISPATCHED: &[&str] = &[
    "PLOW_DOP_ADD_NORM",
    "PLOW_DOP_ARGMAX",
    "PLOW_DOP_ARGMAX_FIN",
    "PLOW_DOP_ATTN_RES",
    "PLOW_DOP_ATTN_SELECT",
    "PLOW_DOP_DCP_KV_PACK",
    "PLOW_DOP_DCP_KV_SCATTER",
    // PLOW_DOP_COMPRESS_POOL / _COMPRESS_ROPE_QUANT / _ENGRAM_EMBED / _ENGRAM_GATE: their
    // interp.hip arms went with fb042f80 (op_compress.h / op_engram.h still hold the device
    // functions). Listed, a DeepSeek-V4.1 packet would pass the gate and write nothing; unlisted,
    // it is refused until the arms are restored.
    "PLOW_DOP_DENSE_GLU_FP8_BLK",
    "PLOW_DOP_DSA_POOL_COMPRESS",
    "PLOW_DOP_DSA_POOL_EXPAND",
    "PLOW_DOP_DSA_POOL_STASH",
    "PLOW_DOP_DSA_Q_QUANT",
    "PLOW_DOP_EMBED",
    "PLOW_DOP_FLASH_DECODE",
    "PLOW_DOP_FLASH_DECODE_FP8",
    "PLOW_DOP_FLASH_GATHER_DECODE",
    "PLOW_DOP_FLASH_GATHER_PREFILL",
    "PLOW_DOP_FLASH_MERGE",
    "PLOW_DOP_FLASH_MLA_DECODE",
    "PLOW_DOP_FLASH_MLA_DECODE_FP8",
    "PLOW_DOP_FLASH_MLA_PREFILL",
    "PLOW_DOP_FLASH_MLA_PREFILL_FP8",
    "PLOW_DOP_FLASH_PREFILL",
    "PLOW_DOP_FLASH_PREFILL_FP8",
    "PLOW_DOP_GEMM",
    "PLOW_DOP_GEMM_C5",
    "PLOW_DOP_GEMM_C5_FP8",
    "PLOW_DOP_GEMM_C5_MXFP4",
    "PLOW_DOP_GEMM_F32",
    "PLOW_DOP_GEMM_FP8",
    "PLOW_DOP_GEMM_FP8_BLK",
    "PLOW_DOP_GEMM_FP8_BLOCK128",
    "PLOW_DOP_GEMM_FP8_BLOCK128_SPLIT4",
    "PLOW_DOP_GEMM_FP8_MX",
    "PLOW_DOP_GEMM_GLU",
    "PLOW_DOP_GEMM_GLU_FP8",
    "PLOW_DOP_GEMM_GLU_MXFP4",
    "PLOW_DOP_GEMM_MED",
    "PLOW_DOP_GEMM_MED_FP8",
    "PLOW_DOP_GEMM_MED_MXFP4",
    "PLOW_DOP_GEMM_MXFP4",
    "PLOW_DOP_GEMM_SMALL",
    "PLOW_DOP_GEMM_SMALL_FP8",
    "PLOW_DOP_GEMM_SMALL_MXFP4",
    "PLOW_DOP_GEMM_WIDE",
    "PLOW_DOP_GEMM_WIDE_FP8",
    "PLOW_DOP_GEMM_WIDE_MXFP4",
    "PLOW_DOP_GEMV",
    "PLOW_DOP_GEMV_F32",
    "PLOW_DOP_GEMV_FP8",
    "PLOW_DOP_GEMV_FP8_BLK",
    "PLOW_DOP_GEMV_GLU",
    "PLOW_DOP_GEMV_GLU_FP8",
    "PLOW_DOP_GEMV_GLU_MXFP4",
    "PLOW_DOP_GEMV_MXFP4",
    "PLOW_DOP_GEMV_QKV",
    "PLOW_DOP_GEMV_QKVG",
    "PLOW_DOP_GEMV_QKV_FP8",
    "PLOW_DOP_GEMV_QKV_MXFP4",
    "PLOW_DOP_GLU",
    "PLOW_DOP_HEADNORM_ROPE",
    "PLOW_DOP_HEADNORM_ROPE_FP8",
    "PLOW_DOP_HYPER_CONN_POST",
    "PLOW_DOP_HYPER_CONN_PRE",
    "PLOW_DOP_INDEX_SCORE",
    "PLOW_DOP_INDEX_SCORE_KPOOL",
    "PLOW_DOP_INDEX_SELECT",
    "PLOW_DOP_INDEX_SCORE_PF",
    "PLOW_DOP_INDEX_SELECT_PF",
    "PLOW_DOP_INDEX_UNION_PF",
    "PLOW_DOP_KDA_CONV",
    "PLOW_DOP_KDA_CONV3",
    "PLOW_DOP_KDA_CONV_STATE_STEP_G",
    "PLOW_DOP_KDA_CHUNK_CARRY",
    "PLOW_DOP_KDA_CHUNK_INTRA",
    "PLOW_DOP_KDA_CHUNK_PREPARE",
    "PLOW_DOP_KDA_CHUNK_WU",
    "PLOW_DOP_KDA_GATE",
    "PLOW_DOP_KDA_GATED_NORM",
    "PLOW_DOP_KDA_STATE_STEP",
    "PLOW_DOP_KDA_STATE_STEP_G",
    "PLOW_DOP_LAYERNORM",
    "PLOW_DOP_MLA_BMM_FP8",
    "PLOW_DOP_MLA_MERGE_FOLD",
    "PLOW_DOP_MLA_OUT_GATE",
    "PLOW_DOP_MOE_ALIGN_GEMMA_PF",
    "PLOW_DOP_MOE_ALIGN_PF",
    "PLOW_DOP_MOE_COMBINE",
    "PLOW_DOP_MOE_COMBINE_GEMMA",
    "PLOW_DOP_MOE_COMBINE_NORM_GEMMA",
    "PLOW_DOP_MOE_COMBINE_NORM_GEMMA_PF",
    "PLOW_DOP_MOE_COMBINE_PF",
    "PLOW_DOP_MOE_COMBINE_RESID_NORM_GEMMA",
    "PLOW_DOP_MOE_DOWN_FP8_BLOCK128",
    "PLOW_DOP_MOE_EXPERT_DOWN",
    "PLOW_DOP_MOE_EXPERT_DOWN_FP8_BLK",
    "PLOW_DOP_MOE_EXPERT_DOWN_GEMMA",
    "PLOW_DOP_MOE_EXPERT_DOWN_GEMMA_FP8",
    "PLOW_DOP_MOE_EXPERT_GLU",
    "PLOW_DOP_MOE_EXPERT_GLU_FP8_BLK",
    "PLOW_DOP_MOE_EXPERT_GLU_GEMMA",
    "PLOW_DOP_MOE_EXPERT_GLU_GEMMA_FP8",
    "PLOW_DOP_MOE_EXPERT_GLU_NORM_GEMMA",
    "PLOW_DOP_MOE_GROUP_DOWN_FP8_BLK",
    "PLOW_DOP_MOE_GROUP_DOWN_GEMMA_PF",
    "PLOW_DOP_MOE_GROUP_DOWN_GEMMA_PF_W8A8",
    "PLOW_DOP_MOE_GROUP_DOWN_PF",
    "PLOW_DOP_MOE_GROUP_GLU_FP8_BLK",
    "PLOW_DOP_MOE_GROUP_GLU_GEMMA_PF",
    "PLOW_DOP_MOE_GROUP_GLU_GEMMA_PF_W8A8",
    "PLOW_DOP_MOE_GLU_FP8_BLOCK128",
    "PLOW_DOP_MOE_GROUP_GLU_PF",
    "PLOW_DOP_MOE_QUANT_FP8_BLOCK128",
    "PLOW_DOP_MOE_ROUTER",
    "PLOW_DOP_MOE_ROUTER_GEMMA",
    "PLOW_DOP_MOE_ROUTER_GEMMA_PF",
    "PLOW_DOP_MOE_ROUTER_GEMMA_SCORE",
    "PLOW_DOP_MOE_ROUTER_GEMMA_SCORE_FAST",
    "PLOW_DOP_MOE_ROUTER_GEMMA_TOPK",
    "PLOW_DOP_MOE_ROUTER_TOPK",
    "PLOW_DOP_MOE_ROUTER_TOPK_PF",
    "PLOW_DOP_MUSE_MOE_COMBINE_NORM",
    "PLOW_DOP_MUSE_NORM_GATE_NORM",
    "PLOW_DOP_MUSE_RESIDUAL_GATE",
    "PLOW_DOP_MUSE_RMSNORM",
    "PLOW_DOP_NORM_RESIDUAL",
    "PLOW_DOP_NORM_RESIDUAL_NORM",
    "PLOW_DOP_O_UV_FOLD",
    "PLOW_DOP_QUANT_FP8",
    "PLOW_DOP_QUANT_FP8_BLOCK128",
    "PLOW_DOP_QWEN_GATED_NORM",
    "PLOW_DOP_QWEN_GDN_CONV",
    "PLOW_DOP_QWEN_GDN_CONV_PREFILL",
    "PLOW_DOP_QWEN_GDN_GATE_PREP",
    "PLOW_DOP_QWEN_GDN_QKV_PREP",
    "PLOW_DOP_QWEN_GDN_STEP",
    "PLOW_DOP_QWEN_HEADNORM_ROPE",
    "PLOW_DOP_QWEN_Q_GATE_SPLIT",
    "PLOW_DOP_QWEN_RMSNORM",
    "PLOW_DOP_QWEN_SIGMOID_GATE",
    "PLOW_DOP_RESIDUAL",
    "PLOW_DOP_RMSNORM",
    "PLOW_DOP_ROPE_INVERSE_O",
    "PLOW_DOP_ROWRMS",
    "PLOW_DOP_ROW_GATHER",
    "PLOW_DOP_SITU_GLU",
    "PLOW_DOP_SOFTCAP",
    "PLOW_DOP_SUM4_BF16",
    "PLOW_DOP_XALLGATHER",
    "PLOW_DOP_XALLTOALL_HEADS",
    "PLOW_DOP_XARGMAX_FIN",
    "PLOW_DOP_XDCP_GATHER",
    "PLOW_DOP_XFLASHMERGE",
    "PLOW_DOP_XREDUCE",
    "PLOW_DOP_XREDUCE2",
    "PLOW_DOP_XREDUCESCATTER",
    "PLOW_DOP_XREDUCE_ADD_NORM",
    "PLOW_DOP_ZERO_F32",
];

/// Opcodes executed by isolated `AmdEngine` segments instead of `interp.hip`.
/// Opcodes whose interp.hip arms compile only into gfx12 objects (`#if PLOW_GFX12`): no CDNA
/// object has been gated with them, so a CDNA packet carrying one is refused.
pub(super) const GFX12_DISPATCHED: &[&str] = &[
    "PLOW_DOP_EMBED_FRAME_BF16",
    "PLOW_DOP_EMBED_OVERLAY_BF16",
    "PLOW_DOP_EMBED_POS_BF16",
    "PLOW_DOP_GEMV_ARGMAX",
    "PLOW_DOP_PER_LAYER_INPUT",
];

pub(super) const AMD_HOST_DISPATCHED: &[&str] = &[
    "PLOW_DOP_GEMM_BLK_PF",
    "PLOW_DOP_GEMM_LT_PF",
    "PLOW_DOP_MOE_AITER_FP8_PF",
];

/// Refuse a packet carrying an opcode the gfx950 interpreter has no arm for.
///
/// Coarse ON PURPOSE: "is there a `case` anywhere in interp.hip", not "is there one under the
/// defines this packet's manifest asks for". The finer question needs the cmake table, which
/// `scripts/gfx950_objects.py --cover` parses — restating that table here is the drift this file
/// exists to prevent. The coarse check is what catches an opcode with NO implementation, which is
/// the failure that produces silent zeros.
///
/// ONE DIRECTION ONLY, and that was a hole. This asks *emitted opcode ⇒ arm exists*. It cannot ask
/// *arm exists ⇒ something emits it*, because it sees ONE packet built under ONE flag combination —
/// an arm nothing routes to looks exactly like an arm this particular packet did not need. That is
/// why `PLOW_MXFP4=1` on a dense model shipped a bf16 packet for as long as it did with every gate
/// in this file green. The reverse direction is therefore a TEST over the sources, not a runtime
/// check: see `gfx950_coverage_tests::every_dispatched_arm_has_an_emit_site` and
/// `precision_knob_table_matches_the_emitters`.
/// Refuse a group-limited-routing packet on a target whose interpreter routes flat.
///
/// GROUP-LIMITED ROUTING (DeepSeek `noaux_tc`, and Kimi-K3) partitions the experts into `n_group`
/// contiguous groups, keeps the top `topk_group` of them by summed top-2 biased score, and runs
/// the top-k only inside those. The rule is carried on the router instruction as `i[6] = n_group`
/// and `i[7] = topk_group`, and `moe_group_mask` (`runtime/amd/op_moe.h:271`) implements it.
///
/// ONLY THE AMD INTERPRETER HAS IT. `runtime/nvidia/` and `runtime/cpu/` read neither operand —
/// they route flat top-k over all experts. So the SAME packet computes a different model on a
/// different backend, and nothing on either side says so: there is no missing opcode for
/// `check_gfx950_opcode_coverage`'s cousin to catch, because the op exists everywhere and only
/// its operands are ignored. The divergence surfaces as an accuracy gap between an AMD and an
/// NVIDIA rank, or against the CPU golden reference used to validate the kernel — and it looks
/// like a numerics bug rather than a missing feature, which is the expensive way to find it.
///
/// Refused rather than ignored, by the rule `warn_uniseg_on_amd` states: ignoring a flag is
/// acceptable when the caller still gets the CORRECT packet, and here they would not.
///
/// Inert for every model shipping today — `n_group <= 1` (GLM-5.2, Gemma-4, Qwen) and
/// `topk_group >= n_group` are both the identity, and pre-existing blobs carry `i[6] = 0`.
pub(super) fn check_group_routing_supported(m: &Model, amd: bool, arch: &str) {
    if amd {
        return;
    }
    let grouped = m.progs.iter().flat_map(|p| p.insts.iter()).find(|i| {
        (i.op == DevOp::MoeRouterTopk as u16 || i.op == DevOp::MoeRouterTopkPf as u16)
            && i.i[6] > 1
            && i.i[7] < i.i[6]
    });
    if let Some(i) = grouped {
        panic!(
            "group-limited MoE routing (n_group = {}, topk_group = {}) is not implemented for \
             {arch}. Missing capability: `moe_group_limited_routing` outside gfx950 — \
             `moe_group_mask` lives only in runtime/amd/op_moe.h, and the NVIDIA and CPU \
             interpreters ignore i[6]/i[7] and route FLAT top-{} over all experts. That is a \
             different expert set, so the same packet would compute a different model here than \
             it does on AMD, with no fault and no diagnostic on either side. Emit this model for \
             a gfx950 target, or implement the group mask in the target's router first.",
            i.i[6], i.i[7], i.i[2]
        );
    }
}

pub(super) fn check_gfx950_opcode_coverage(m: &Model, amd: bool) {
    check_amd_opcode_coverage(m, amd, false);
}

/// [`check_gfx950_opcode_coverage`] for a known AMD arch: a gfx12 target also has the
/// [`GFX12_DISPATCHED`] arms.
pub(super) fn check_amd_opcode_coverage(m: &Model, amd: bool, gfx12: bool) {
    if !amd {
        return;
    }
    let mut missing: Vec<&'static str> = Vec::new();
    for p in &m.progs {
        for inst in &p.insts {
            let Some(op) = DevOp::ALL.iter().copied().find(|o| *o as u16 == inst.op) else {
                continue;
            };
            let c = op.c_name();
            if !GFX950_DISPATCHED.contains(&c)
                && !(gfx12 && GFX12_DISPATCHED.contains(&c))
                && !AMD_HOST_DISPATCHED.contains(&c)
                && !missing.contains(&c)
            {
                missing.push(c);
            }
        }
    }
    assert!(
        missing.is_empty(),
        "this packet carries {} opcode(s) the gfx950 interpreter has no arm for: {missing:?}. \
         Missing capability: `gfx950_opcode_arm`. AMD's dispatch default writes NOTHING rather than \
         trapping, so such a packet would RUN and be silently wrong — an untouched output buffer \
         read as a result. Either emit the arm on the AMD side or stop emitting the opcode (check \
         which env flag selected it; several are sm_120-conditioned and ungated).",
        missing.len()
    );
}

/// gfx950-only dense-GEMM rungs. NVIDIA `plow_exec` has no `case` for these — `default: __trap()`.
pub(super) const NVIDIA_UNIMPLEMENTED_GEMM: &[&str] = &[
    "PLOW_DOP_GEMM_WIDE",
    "PLOW_DOP_GEMM_WIDE_FP8",
    "PLOW_DOP_GEMM_WIDE_MXFP4",
    "PLOW_DOP_GEMM_C5",
    "PLOW_DOP_GEMM_C5_FP8",
    "PLOW_DOP_GEMM_C5_MXFP4",
];

/// Refuse a packet that carries gfx950-only GEMM tiles when the emit target is NVIDIA.
///
/// Sibling of [`check_gfx950_opcode_coverage`]: AMD fails silent, NVIDIA fails loud with
/// `CUDA_ERROR_LAUNCH_FAILED` on first prefill. Catch it at emit.
pub(super) fn check_nvidia_opcode_coverage(m: &Model, amd: bool) {
    if amd {
        return;
    }
    let mut bad: Vec<&'static str> = Vec::new();
    for p in &m.progs {
        for inst in &p.insts {
            let Some(op) = DevOp::ALL.iter().copied().find(|o| *o as u16 == inst.op) else {
                continue;
            };
            let c = op.c_name();
            if NVIDIA_UNIMPLEMENTED_GEMM.contains(&c) && !bad.contains(&c) {
                bad.push(c);
            }
        }
    }
    assert!(
        bad.is_empty(),
        "this packet carries {} gfx950-only GEMM opcode(s) the NVIDIA interpreter has no arm for: \
         {bad:?}. Prefill would `__trap()` → CUDA_ERROR_LAUNCH_FAILED. `pick_tile` must run under \
         `with_emit_target_amd(false, …)` on sm_90a/sm_120a so only Gemm/GemmMed/GemmSmall (and \
         fp8/mxfp4 twins) are emitted.",
        bad.len()
    );
}

/// Warn when `PLOW_UNISEG` is set for an AMD target, where it is ignored.
///
/// THE THIRD sm_120-conditioned flag found with no arch gate, and the one that did the most damage:
/// the documented Gemma recipe passed it, so every asset built by following the documentation lost
/// AMD's wave-class split and produced zero logits in an 8.7 ms "prefill". See
/// [`packet::devbuild::Builder::deny_uniseg`] for the mechanism.
///
/// Ignored rather than refused, by the same rule as `PLOW_L2_PLACE`: ignoring it yields the CORRECT
/// packet, so the thing being dropped is not load-bearing for the result. Contrast w8a16-on-gfx950,
/// where ignoring the flag would have produced a WRONG packet and refusing was the only honest
/// option. The test is always "what does the caller get if I drop this?", not "how important does
/// the flag sound".
pub(super) fn warn_uniseg_on_amd(amd: bool) {
    if amd && emit_config::active().uniseg {
        eprintln!(
            "  PLOW_UNISEG ignored: it collapses every op into ONE segment, which is spurious on \
             sm_120 but destroys the wave-class split an AMD host relaunches on — the whole prefill \
             program would be dispatched on the 4-wave flash object, which silently drops every op \
             that is not a flash. Emitting with wave-class segmentation instead."
        );
    }
}

/// Report the dispatch audit's findings at emit — a WARN by default, a refusal under
/// `PLOW_AUDIT_STRICT=1`.
///
/// A warning and not a refusal by default, by the rule `warn_uniseg_on_amd` states: the test
/// is "what does the caller get if I ignore this?", and here the caller gets a CORRECT blob
/// that is slower than it needed to be. Refusing on a performance threshold would block good
/// packets on a judgement call — while saying nothing is exactly the condition that let a 4x
/// GEMV ceiling and a 27.6%-occupancy projection ship, each for weeks, each found only by
/// disassembling the object.
///
/// `PLOW_AUDIT_STRICT=1` is for the build that has already been tuned: a campaign re-emitting
/// a configuration it measured, or CI holding a blob to a floor it has met before.
pub(crate) fn report_dispatch_audit(man: &serde_json::Value) {
    let Some(audit) = man.get("dispatch_audit") else {
        return;
    };
    let Err(report) = dispatch_audit::check(audit) else {
        return;
    };
    if !emit_config::active().audit_strict {
        eprintln!(
            "  WARNING: dispatch audit findings (build.json: dispatch_audit.findings). These \
             cost throughput, not correctness — the blob is written and is right.\n{report}  \
             Retune the floor with PLOW_AUDIT_OCC_FLOOR / PLOW_AUDIT_GEMV_WASTE_MAX, or set \
             PLOW_AUDIT_STRICT=1 to make findings fatal."
        );
        return;
    }
    eprintln!(
        "dispatch audit refused this blob (PLOW_AUDIT_STRICT=1):\n{report}Missing capability: \
         `dispatch_audit_clean` — one or more matmuls do not meet the configured floor. Each \
         line above names the op and the number. Either fix the dispatch (a GEMV ceiling is \
         the decode object's PLOW_GEMV_MM against this blob's decode rungs; a low occupancy is \
         the CU set the op is emitted on against the tiles it has), raise the floor with \
         PLOW_AUDIT_OCC_FLOOR / PLOW_AUDIT_GEMV_WASTE_MAX, or drop PLOW_AUDIT_STRICT to emit \
         anyway. NOT auto-relaxed: a threshold that moves itself to fit the build it is \
         checking records nothing."
    );
    std::process::exit(1);
}

/// Warn when a segment would be relaunched on the four-wave flash object while carrying work
/// that object does not dispatch.
///
/// Unlike [`report_dispatch_audit`]'s findings, this one is not a throughput number: the flash
/// object skips every op it does not carry, so the stranded instructions do not execute and
/// nothing at runtime says so. Both production instances — `PLOW_L2_PLACE` overwriting the tag on
/// a multi-segment program, and `PLOW_UNISEG` collapsing the split — surfaced as zero logits.
///
/// A warning and not a refusal, for now: no shipped recipe has been shown clean by this check
/// yet, and a fresh tripwire that blocks emits is a worse failure than the one it guards. Promote
/// it once the qualified recipes are known to pass (see `plans/devgen-resource-model.md`).
pub(crate) fn report_segment_resource(man: &serde_json::Value) {
    let Some(section) = man.get("segment_resource") else {
        return;
    };
    let Err(report) = segment_resource::check(section) else {
        return;
    };
    eprintln!(
        "  WARNING: impure wave-class segments (build.json: segment_resource.findings). The \
         host relaunches each segment on ONE code object; a segment mixing a flash-prefill op \
         with anything else runs the whole segment on the four-wave flash object, which does \
         not dispatch the rest — they are silently skipped.\n{report}  This is a correctness \
         finding, not a tuning one. Check the emit knobs that rewrite the wave-class tag \
         (PLOW_UNISEG, PLOW_L2_PLACE) before serving this blob."
    );
}

/// Warn when `--arch` and `--gpu` name different vendors.
///
/// The manifest's whole job is to say what object a packet needs, and `arch` is what a backend
/// renders flags for — so an sm_120a manifest emitted for an MI350X describes a build for the wrong
/// TOOLCHAIN, not merely the wrong tuning. `build-amd/g31b-fp8` and `g31b-fp8kv` were both emitted
/// that way and then run on gfx950; the mismatch is how an sm_120-only w8a16 profile ended up in an
/// AMD build directory at all.
///
/// A warning rather than a refusal: emitting a manifest for a different target than the sizing GPU
/// is legitimate when cross-compiling, and `--n-cu` can be given explicitly. But it must never
/// happen SILENTLY, because the failure it produces — an object built with the wrong defines, or
/// with no arm for an opcode at all — surfaces as a fault at first launch with nothing pointing
/// back here.
pub(super) fn warn_arch_gpu_vendor_mismatch(arch: &str, gpu: &str) {
    let Some(spec) = hwspec::registry::lookup(gpu) else {
        return;
    };
    let arch_amd = arch.starts_with("gfx");
    let arch_nv = arch.starts_with("sm_");
    let arch_cpu = target_is_cpu(arch, "");
    let gpu_amd = spec.vendor == hwspec::Vendor::Amd;
    let gpu_cpu = spec.vendor == hwspec::Vendor::Intel;
    if (arch_amd && !gpu_amd) || (arch_nv && (gpu_amd || gpu_cpu)) || (arch_cpu && !gpu_cpu) {
        eprintln!(
            "  WARNING: --arch {arch} and --gpu {gpu} name different vendors. build.json will \
             describe an object for {arch}, but the packet is sized for {gpu} ({} CUs). If this is \
             not a deliberate cross-compile then one of the two is wrong — this exact mismatch is \
             how two w8a16 assets ended up in an AMD build directory and faulted on first launch.",
            spec.sm_count
        );
    }
}

/// Refuse a packet whose fp8 prefill GEMMs have no activation scale, when the target is gfx950.
///
/// `PLOW_FP8=1` alone emits **w8a16**: a bf16 activation in `t[1]` and `t[3]` (a_scale) left
/// `TENSOR_NONE`. That is a real profile — the sm_120 build has a w8a16 cubin for it. gfx950 does
/// not: `d_gemm_fp8` is **w8a8** unconditionally, it casts `t[1]` to `unsigned char*` and its
/// epilogue computes `acc * ascale[mm] * wscale[nn]` with NO null check
/// (`runtime/amd/op_gemm.h`). So a w8a16 packet on gfx950 dereferences a null pointer on the first
/// prefill GEMM — a GPU fault with no diagnostic, from a flag combination the README documented.
///
/// REFUSE rather than silently upgrade to w8a8. The two are not the same computation: w8a8
/// quantizes the ACTIVATIONS as well, so auto-substituting would change the numerics of a run under
/// a flag the caller set to mean something else, and any accuracy result from it would be
/// attributed to the wrong profile. Every substitution this emitter makes on its own —
/// `pick_tile`'s tile choice, say — is computation-preserving; this one would not be. The fix is
/// one flag and the message names it.
///
/// Derived from the EMITTED STREAM rather than from the flags, for the reason `manifest.rs` states
/// at length: an emitter flag says what was asked for, the stream says what the packet contains,
/// and only the second is what the object has to run. It also means the gate cannot drift if the
/// fp8 branching is ever restructured.
pub(super) fn check_fp8_a_scale_bound(m: &Model, arch: &str, gpu: &str) {
    // WHICH TARGET, and why `arch` alone is not enough to ask.
    //
    // `--arch` records the ISA the manifest is written FOR; `--gpu` records the part the packet is
    // sized for. They can disagree, and when they do the arch string is the less trustworthy of the
    // two — the assets that motivated this gate are exactly that case: `build-amd/g31b-fp8kv` was
    // emitted `--arch sm_120a` (where w8a16 is a real profile) with `n_cu = 256` (an MI350X), and
    // then run on gfx950, where it faulted. An arch-only gate would have let it straight through.
    //
    // So: AMD if EITHER signal says AMD. A false positive costs an sm_120 user one flag and a clear
    // message; a false negative is the null dereference this exists to stop.
    let gpu_is_amd = hwspec::registry::lookup(gpu).is_some_and(|s| s.vendor == hwspec::Vendor::Amd);
    if !arch.starts_with("gfx") && !gpu_is_amd {
        return;
    }
    // DERIVED FROM `GFX950_RUNGS`, not restated. A hand-written list of the fp8 opcodes is the
    // one part of this gate that COULD drift, and it did: the tile-inventory campaign added the
    // 128x256 (`GemmWideFp8`) and 192x256 (`GemmC5Fp8`) rungs to `GFX950_RUNGS` — so `pick_tile`
    // began emitting them — while this closure still named only the original three. The gate went
    // quiet on exactly the two shapes the rungs were added for. `manifest.rs`'s `FP8_WEIGHT_OPS`
    // was updated in the same change and this was not, which is what made the omission invisible.
    //
    // `GFX950_RUNGS` is the table `pick_tile` selects from, so reading the fp8 column of it asks
    // the same question the emitter answers. A sixth rung is now covered by construction.
    let fp8_gemm = |op: u16| {
        GFX950_RUNGS
            .iter()
            .any(|(_, fp8, _, _, _, _)| *fp8 as u16 == op)
    };
    let bad = m
        .progs
        .iter()
        .flat_map(|p| p.insts.iter())
        .find(|i| fp8_gemm(i.op) && i.t[3] == TENSOR_NONE);
    if let Some(i) = bad {
        panic!(
            "fp8 prefill GEMM (op {}) has no activation scale (t[3] = TENSOR_NONE) and the target \
             is {arch}. Missing capability: `fp8_w8a16_prefill` on gfx950 — `d_gemm_fp8` there is \
             w8a8 unconditionally: it reads t[1] as e4m3 bytes and its epilogue dereferences \
             ascale[m] with no null check, so this packet would fault on its first prefill GEMM. \
             PLOW_FP8=1 alone emits w8a16, which only the sm_120 objects implement. Use \
             `PLOW_FP8=1 PLOW_W8A8=1` for fp8 on gfx950 (it emits QuantFp8 and binds t[3]), or \
             build for an sm_120 target. NOT auto-upgraded: w8a8 quantizes activations too, so it \
             is a different computation and would silently change what a run measures.",
            i.op
        );
    }
}

/// Dense-GQA (Gemma / Llama / Qwen) full device-blob emit: parse config, size the
/// bucket ladder, declare tensors + emit every program via [`DenseGqaEmitter`],
/// then serialize + coverage-gate + write the blob. Split out of `run_verified` so
/// dispatch is a clean match; GLM/Kimi/Nemotron are their own emitters.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_dense_gqa(
    dir: PathBuf,
    ctx: u32,
    out: String,
    n_cu: u32,
    tp: u32,
    block_spec: Option<String>,
    embed_cubin: Option<String>,
    embed_hsaco: Option<String>,
    rope_gen: bool,
    l2_layout: Option<packet::devbuild::L2Layout>,
    gpu: String,
    arch: String,
    verify: Option<VerifyHook>,
) {
    // Empty --gpu ⇒ unknown target (0), not fnv("") — so the header stamp is 0
    // and unspecified-GPU blobs stay byte-stable (e.g. the golden test).
    let target_fp = if gpu.is_empty() {
        0
    } else {
        packet::devbuild::gpu_fingerprint(&gpu)
    };
    // Resolved ONCE, at the top, because several decisions below depend on it — the prefill bucket
    // ladder, the lm_head arm, `deny_uniseg`, and the opcode-coverage gate. Recomputing it per site
    // is how two of the three ungated sm_120 flags stayed ungated. Same predicate `run_verified`
    // uses; this function is also reached directly, so it does not inherit that one.
    let amd = target_is_amd(&arch, &gpu);
    // Same no-target rule as run_verified's guard: legacy (golden) emission stays AMD.
    let _emit_target = EmitAmdGuard::set(amd || (arch.is_empty() && gpu.is_empty()));
    let _apple_target = EmitAppleGuard::set(arch == "metal3");
    let _cpu_target = EmitCpuGuard::set(target_is_cpu(&arch, &gpu));
    // Same reason as the other entry: the tile selector must cost against THIS part, and
    // `--arch` is the fallback when --gpu cannot answer.
    if amd {
        set_amd_target_for(&arch, &gpu);
    }
    let mut c = cfg_from(&dir);
    if c.arch == Arch::Gemma3 {
        assert!(
            matches!(arch.as_str(), "sm_90a" | "sm_89"),
            "Gemma 3 norm-offset objects currently require sm_90a or sm_89 (got {arch})"
        );
    }
    assert!(tp >= 1, "--tp must be >= 1");
    c.tp = tp;
    let mm_towers = (ecfg_multimodal() && block_spec.is_none()).then(|| {
        mm::check_target(&arch, &gpu).unwrap_or_else(|e| panic!("multimodal: {e}"));
        let towers =
            mm::Towers::from_checkpoint(&dir).unwrap_or_else(|e| panic!("multimodal: {e}"));
        assert!(
            !towers.is_empty(),
            "PLOW_EMIT_MULTIMODAL=1: the checkpoint declares no tower"
        );
        assert!(tp == 1, "PLOW_EMIT_MULTIMODAL=1 is single-GPU");
        c.mm_slab_rows = emit_config::active()
            .mm_slab_rows
            .unwrap_or(mm::DEFAULT_SLAB_ROWS)
            .max(1);
        let contract = towers
            .contract(c.mm_slab_rows)
            .unwrap_or_else(|e| panic!("multimodal: {e}"));
        assert_eq!(contract.hidden, c.hidden, "multimodal contract width");
        assert_eq!(contract.table_capacity, mm_table_capacity(&c));
        c.mm_pad = contract.pad_token;
        c.mm_spans = contract.has_spans();
        (towers, contract)
    });
    // The span handle shares i7 with the split count; only the NVIDIA FlashPrefill arm reads it.
    assert!(
        !c.encoder || arch.starts_with("sm_"),
        "encoder-mode packets (plow_encoder) target sm_* only"
    );
    // Resolve the block range now that layer count is known. `l` -> l..l+1;
    // `l..r` -> that half-open range. Absent => the full model (0..layers),
    // which makes every gated site below byte-identical to the pre-block path.
    let block: std::ops::Range<usize> = match &block_spec {
        None => 0..c.layers as usize,
        Some(s) => parse_block(s, c.layers as usize),
    };
    let block_mode = block_spec.is_some();
    // FP8 (PLOW_FP8=1). The 7 projections gain an fp8 (w8a16) twin + per-channel scale. DECODE emits
    // GEMV_FP8 / GEMV_GLU_FP8; PREFILL emits GEMM_FP8 / GEMM_GLU_FP8 (T6 L2 — dequant-to-bf16-in-smem
    // + existing bf16 mma, per-channel scale in the epilogue). Both phases consume the fp8 twins, so
    // the bf16 projection weights are elided in fp8 mode (see `wproj`). The bf16 pkt is byte-identical
    // when unset. See runtime/nvidia/op_gemm.cuh, runtime/amd/op_gemm.h and gemma4_chat.c.
    // ===== THE FOUR PRECISION AXES =====================================================
    //
    // A packet's precision is FOUR independent choices — weight, activation, KV cache, experts —
    // and the flags did not say so. `PLOW_FP8` alone meant "fp8 weights", but the ACTIVATION axis
    // had no flag at all: it was decided by PHASE inside the weight axis (prefill w8a8, decode
    // w8a16), which is why a w8a16 packet could reach gfx950 with no way for the caller to say
    // otherwise, and why `check_fp8_a_scale_bound` has to exist. A distinction that cannot be
    // EXPRESSED cannot be checked at the point of request; it can only be caught afterwards.
    //
    // So the axes get names. `PLOW_FP8` stays an alias for the weight axis — every existing script
    // and every line of the README keeps working, and unset means unset:
    //
    //   weight      PLOW_W8A16=1 | PLOW_W8A8=1 | PLOW_MXFP4=1   (alias: PLOW_FP8=1 -> w8a16)
    //   activation  implied by the weight axis (w8a8 quantizes activations; the others do not)
    //   kv          PLOW_KV_FP8=1                               (alias: PLOW_FP8_KV=1)
    //   experts     derived from the weight axis                (MLA family; see mla::MoeEnc)
    //
    // The activation axis is deliberately NOT a separate flag: w8a8 is one profile, not a free
    // cross-product with w8a16, and the kernels instantiate exactly those. Naming it separately
    // would invent combinations no object implements — the opposite of the problem being fixed.
    //
    // The refusal gate stays regardless of naming. Names make the distinction expressible at the
    // point of request; the gate is derived from the emitted STREAM, so it is the thing that cannot
    // drift when the flags are restructured again.
    let ecfg = emit_config::active();
    let fp8 = ecfg.any_fp8_weights();
    if let Some(channels) = ecfg.ane_mlp_channels {
        assert!(
            !c.moe
                && c.mlp_act == 1
                && channels > 0
                && channels < c.inter
                && channels % 32 == 0
                && c.hidden % 32 == 0
                && c.inter % 32 == 0,
            "channel MLP requires dense SwiGLU and nonempty 32-aligned channel partitions"
        );
    }
    // T8 w8a8 (PLOW_W8A8=1, requires PLOW_FP8=1). PREFILL emits the true fp8 tensor-core path:
    // ONE per-row DevOp::QuantFp8 per activation site + GEMM_FP8/GEMM_GLU_FP8 re-pointed at the
    // fp8 activation (t1=xq) + a_scale (t3). The SAME opcodes serve T6 w8a16 (bf16 activation) —
    // the interp cubin selects the kernel by PLOW_NV_W8A8, so the w8a8 pkt MUST run against a
    // PLOW_NV_W8A8=1 prefill cubin (the T6 cubin would misread xq bytes as bf16). Weight side =
    // the same e4m3 twins + per-channel scales T6 declared. Unset => byte-identical emission.
    let w8a8 = ecfg.w8a8;
    assert!(
        !(w8a8 && ecfg.w8a16),
        "PLOW_W8A8=1 and PLOW_W8A16=1 name two activation profiles on one weight axis; pick one"
    );
    assert!(
        !w8a8 || fp8,
        "PLOW_W8A8=1 requires PLOW_FP8=1 (the fp8 weight twins + scales)"
    );
    // WEIGHT AXIS, 4-bit (`PLOW_MXFP4=1`) on the dense family: decode q/k/v/o/down go through
    // GemvMxfp4 (91) and gate|up through GemvGluMxfp4 (92) on `mxfp4/<name>` e2m1 twins with one
    // E8M0 scale per 32 K (`quantize_mxfp4.py`); PREFILL takes the fp4 tile rungs (93/96..99) and
    // the fused gate|up 113 unless `PLOW_MX4_PREFILL=0`, which is what lets the bf16 projections
    // be elided. The point of it is MEMORY — Gemma-4-12B went from 34.7 GiB resident (more than
    // its own bf16 build) to 14.3 — but on the CPU tier a dense prefill also streams the whole
    // weight set once per chunk, so quartering it measured -26%..-33% TTFT at 128/512/1024 rather
    // than the regression a purely compute-bound prefill would have shown. The manifest derives
    // `mxfp4_weights` from the emitted stream. Exclusive with the fp8 axis.
    assert!(
        !(ecfg.mxfp4 && fp8),
        "PLOW_MXFP4=1 and PLOW_FP8/W8A16/W8A8 name two weight encodings; pick one"
    );
    // FP8 KV-CACHE (PLOW_FP8_KV=1). Stores/reads K/V as e4m3 with a per-row f32 scale, halving the
    // decode KV stream (the HBM-bound part of flash-decode) and the KV footprint. Independent of the
    // fp8 WEIGHT path above so both can be A/B'd; the harness routes an fp8-KV pkt to the _fp8kv
    // interpreter objects (which carry the fp8 flash + HeadNormRopeFp8 arms).
    // KV axis. `PLOW_KV_FP8` is the axis-named spelling; `PLOW_FP8_KV` is the historical one and
    // stays an alias. This axis is INDEPENDENT of the weight axis — bf16 weights with an fp8 KV
    // cache is a real and useful profile (NVIDIA has always been able to build it), and the AMD
    // object matrix conflated the two until recently.
    let fp8_kv = ecfg.fp8_kv;
    // PLOW_FP8_KV_FULL=1: restrict the e4m3 cache to FULL-attention (hd512) layers — the shape
    // the beat-fp8-mma PIPE=1 fp8-mma prefill flash serves. Requires PLOW_FP8_KV=1.
    let fp8_kv_full = fp8_kv && ecfg.fp8_kv_full;
    // layer_scalar is a Gemma-only learned per-layer residual scale; Llama/Qwen fold nothing here.
    let ls = if c.arch == Arch::Gemma4 {
        layer_scalars(&dir, c.layers, &c.prefix)
    } else {
        vec![1.0f32; c.layers as usize]
    };

    // Prefill BUCKETS. A 20-token prompt must not pay for a 4096-token program, and T is a
    // compile-time constant of the packets — so the compiler emits several and the runtime
    // picks the smallest that fits. This is what a shape bucket IS.
    // CAPPED AT MAX_CHUNK. Chunked prefill never emits a chunk larger than PLOW_MAX_CHUNK, so a
    // program for T > MAX_CHUNK can never be invoked -- the ladder used to run to 131072 and
    // every rung above 4096 was dead code that still cost compile time and packet size.
    // Tensor-parallel now emits SHARDED PREFILL buckets too: every prefill
    // op is Megatron-sharded in emit_phase (q/k/v/gate/up column-parallel, o/down row-parallel with
    // an XReduce all-reduce, flash head-split) exactly as decode is — the [T,hidden] all-reduce is
    // the only new regime. The full ladder is emitted at every tp; tp==1 stays byte-identical.
    // PLOW_PF_LADDER=wave (PX-6): derive the rungs from this GPU's SM count instead of the
    // power-of-two ladder below. Prefill GEMM cost is a STAIRCASE in tm = ceil(t/BM) -- flat
    // between wave boundaries, so rows inside a tread are free and one row past a tread top
    // costs a whole extra wave. The power-of-two rungs are unrelated to where the treads are:
    // measured on a 170-SM 5090 with the real Gemma-4-12B op mix they give up 9.6% of prefill
    // GEMM time on average over L=128..4096 (worst cells +41.9% at 640 rows, which must be
    // served as 128+512, and +31.6% at 1280 -> 512+1024). The four tread-top rungs the model
    // picks -- 1408, 2176, 640, 1792 -- take the mean loss to 1.4%, and not one is a power of
    // two. See perf-data/px6-sm-quantization.md.
    //
    // Same rung COUNT as the shipped ladder, so blob size and compile time are unchanged; only
    // the rung POSITIONS move. Unset = byte-identical.
    //
    // BM/BN = 128 is the sm_120 tile (PGM_BM/PGM_BN, runtime/nvidia/op_gemm.cuh:712-720). The
    // AMD bodies tile differently, so the ladder is only derived on the NVIDIA path; gate it on
    // the flag rather than guessing the target's tile from here.
    const LADDER_BM: u32 = 128;
    const LADDER_BN: u32 = 128;
    let cap = rung_cap(c.window, ctx);
    // No sub-128 prefill rungs: they shipped on AMD and were withdrawn on measurement (zero in
    // two serving campaigns, +30.9% blob, and a 32 prefill rung collides with a 32 decode rung).
    let shipped: Vec<u32> = [128u32, 512, 1024, 2048, 4096, 8192, 16384]
        .into_iter()
        .filter(|&x| x <= cap)
        .collect();
    // PLOW_PF_LADDER is sm_120-only, and its own comment above says why: the rungs are derived from
    // the 128x128 sm_120 tile, and "the AMD bodies tile differently, so the ladder is only derived
    // on the NVIDIA path; gate it on the flag rather than guessing the target's tile from here."
    // The target is now known here, so gate on the TARGET instead of hoping nobody sets the flag.
    // Unlike the other three this one only mis-TUNES the rungs — no opcode moves and nothing is
    // dropped — so it is ignored quietly on AMD rather than warned about at every emit.
    let ladder_wave = !amd && ecfg.pf_ladder.as_deref() == Some("wave");
    // T32 (PLOW_PF_LADDER_APPEND=4224[,..]): extra rungs. The chat template pushes a
    // 4096-token benchmark prompt to ~4110 rows, which chunks [4096, 128] — and the 128
    // tail is a SECOND full-model pass (~36 ms measured, weight restream + packet floors).
    // A 4096+128 rung swallows it in one chunk for 114 pad rows; the runtime chunk-cost
    // model picks it automatically (fewer launches at equal padding). Needs PLOW_MAX_CHUNK
    // >= the rung (the cap below filters otherwise).
    let append: Vec<u32> = appended_rungs(&c, ctx);
    let buckets: Vec<u32> = if ladder_wave {
        let ops = ladder::ladder_ops(&c, LADDER_BN);
        let max_tm = cap.div_ceil(LADDER_BM).max(1);
        let l: Vec<u32> = ladder::wave_ladder(n_cu, &ops, max_tm, shipped.len())
            .into_iter()
            .map(|tm| tm * LADDER_BM)
            .filter(|&x| x <= cap)
            .collect();
        println!("prefill ladder (PLOW_PF_LADDER=wave, n_cu={n_cu}): {l:?}  [was {shipped:?}]");
        l
    } else {
        shipped
    };
    let buckets: Vec<u32> = {
        let mut b = buckets;
        for a in append {
            if !b.contains(&a) {
                b.push(a);
            }
        }
        b.sort_unstable();
        with_always_rung(b, ctx)
    };
    // The invariant that ties MAX_CHUNK to KV_RING (see dev_isa.h). Break it and a chunk's own
    // rows wrap onto their history: a silent wrong answer, not a crash.
    //
    // RING DECOUPLED FROM THE LAUNCH (PLOW_MAX_REQUEST_CHUNK below the widest rung): the ring only
    // has to hold `window + rows_one_request_writes_per_launch - 1`. With the packed contract the
    // runtime caps every request at `max_request_rows` per launch (`plan_with_limit`,
    // `pf_request_max_rows`) and the packet's LIVE-KV manifest re-checks the ring against that cap
    // at load, so a 4096-row launch may pack four 1024-row slices onto 2048-row rings. Without the
    // cap a request may fill the widest rung alone, and the ring must hold it. Staged
    // (`stage_rows`), a request writes at most one stage per ring pass.
    let chunk = request_chunk(c.window);
    let ring = kv_ring_rows_for(&c, c.window, write_chunk(&c, ctx));
    let widest = buckets.iter().copied().max().unwrap_or(chunk);
    let capped = emit_config::active().max_request_chunk.is_some();
    let held = if sliding_prefill_scratch(&c) {
        1
    } else {
        match stage_rows(&c) {
            Some(stage) => stage,
            None if capped => chunk,
            None => widest,
        }
    };
    assert!(
        ring >= c.window + held - 1,
        "KV ring {ring} too small for window {} + widest rung {widest}",
        c.window
    );
    assert!(
        !capped || buckets.contains(&chunk),
        "PLOW_MAX_REQUEST_CHUNK {chunk} must be a prefill rung of {buckets:?}"
    );
    let arows = chunk_rows(&c, ctx);
    // opart/mlpart (the flash_prefill partials) are sized in declare() as arows*heads_sharded*ns_pre.
    // The flash writes t*heads_sharded*ns(t) row-splits for a bucket t, where emit_phase derives
    // ns(t) from the SHARDED head count (heads/tp) — so ns_pre must be the worst-case over buckets
    // using that same sharded count, or a high-tp small-bucket program overflows opart (at tp=8 the
    // real ns is 32x the unsharded estimate → a GPU write fault). tp==1: hs==heads, ns_pre==1 (the
    // old value, byte-identical). See the design notes.
    let hs = (c.heads / c.tp).max(1);
    let max_splits = buckets
        .iter()
        .map(|&t| t * hs * dense_pf_splits(n_cu, hs, t))
        .max()
        .unwrap_or(n_cu * Q_TILE_ROWS);
    let ns_pre = max_splits.div_ceil((arows * hs).max(1)).max(1);

    // BATCH>1 DECODE (serving pending #4, "max users supported"): PLOW_DECODE_BATCH=B emits a
    // WORKING batch-B decode program — KV cache, activations, GEMV M, flash n_batch, per-sequence
    // argmax all sized/set for B. B=1 (default) is byte-identical to the pre-batch blob (the serving
    // engine depends on it). B is capped at 32 — serving up to 32 concurrent users. The GEMV
    // ladder instantiates MM in {1,2,4,8} and every dispatcher (d_gemv, d_gemv_qkv, d_gemv_glu
    // and the fp8 twins) walks M in blocks of 8 above that, so the cap is a policy/KV-footprint
    // choice, not a kernel limit: the KV cache is sized dbatch* (7 GiB/seq at ctx=132k on 12B),
    // so B=32 only fits at a reduced ctx. Raising it further needs no kernel work.
    // The rung ladder, ASCENDING. `[decode_batch]` when PLOW_DECODE_BATCH_LADDER is unset,
    // so `dbatch` below is the value it always was and the emit is byte-identical.
    let mut rungs: Vec<u32> = ecfg.decode_rungs();
    // Every per-slot resource is sized at the WIDEST rung, and that is the whole design:
    // slot `s`'s offset into the KV cache is `s * (kv_head*ring*hd)` — INVARIANT in B — so a
    // sequence keeps its slot while the program under it changes rung to rung.
    let mut dbatch: u32 = *rungs.last().expect("decode_rungs is non-empty");
    // 26B-A4B MoE decode is BATCHED (B in 1..=128): the router family, the flat expert GLU/down
    // and the combine all carry a batch row count and index [B][k] routing slots. See the
    // work-item ordering note in runtime/nvidia/op_moe.cuh for the weight-reuse design.
    // (The fp8 batch refusal is gone: the fp8 GEMV arms are batched as of the B=32 work.)
    // PLOW_MOE_MAXB follows PLOW_PACKET_DECODE_BATCH above 32 rows.
    assert!(
        !(c.moe && dbatch > 128),
        "MoE decode batch is capped at 128 (per-CTA inv[] scratch, PLOW_MOE_MAXB)"
    );

    // Grouped-MoE PREFILL: token-sorted grouped expert GEMM buckets.
    // Enabled by default for the 26B-A4B MoE bf16 path; PLOW_MOE_PREFILL=0 restores the decode-only
    // blob (byte-identical to the pre-prefill build — the buffer sizing and new tensors are gated on
    // this flag). beat26b: fp8 grouped MoE prefill is now implemented for the w8a8 path (ops 81/82),
    // so it is enabled under PLOW_W8A8; plain fp8 (w8a16 dequant) grouped prefill is still not
    // implemented and stays decode-only.
    let moe_pf = c.moe && (!fp8 || w8a8) && ecfg.moe_prefill.as_deref() != Some("0");

    // Phase 1: the DenseGqaEmitter owns the dense
    // tensor declaration (declare) and the emit_phase call sites. Byte-identical —
    // `new` forwards to the same `declare`, `emit_*` to the same `emit_phase`.
    let declare = |dbatch| {
        DenseGqaEmitter::new(
            &c,
            &ls,
            n_cu,
            ctx,
            fp8,
            w8a8,
            fp8_kv,
            fp8_kv_full,
            block.clone(),
            block_mode,
            ns_pre,
            dbatch,
            moe_pf,
            amd,
        )
    };
    let (mut emitter, mut tensors, mut gen) = declare(dbatch);
    if ecfg.decode_ladder_default {
        if let Some(target) = hwspec::registry::lookup(&gpu) {
            let budget = target.mem.capacity.0.saturating_sub(2 << 30);
            loop {
                let resident: u64 = tensors.iter().map(|t| t.bytes).sum();
                if resident <= budget || rungs.len() == 1 {
                    break;
                }
                rungs.pop();
                dbatch = *rungs.last().unwrap();
                (emitter, tensors, gen) = declare(dbatch);
            }
            eprintln!("  default decode ladder after full-context memory sizing: {rungs:?}");
        }
    }

    // Dense-GQA AMD prefill placement remains explicit until that path is separately qualified.
    // GLM has its own placed builder and default below in `mla.rs`.
    let l2_place_prefill =
        ecfg.l2_place_prefill && (!amd || std::env::var_os("PLOW_L2_PLACE_PREFILL").is_some());
    let mut progs = Vec::new();
    let mut tlist = Vec::new();
    let mut shared_tail_marks: Vec<Option<u32>> = Vec::new();
    let mut hetero_progs: Vec<hetero::ProgPlan> = Vec::new();
    let mut channel_progs = Vec::new();
    let packed_prefill =
        amd && matches!(c.arch, Arch::Gemma3 | Arch::Gemma4) && ecfg.packed_prefill_on();
    let prefill_plan: Vec<(u32, bool)> = buckets
        .iter()
        .copied()
        .map(|t| (t, false))
        .chain(
            packed_prefill
                .then_some(&buckets)
                .into_iter()
                .flatten()
                .copied()
                .map(|t| (t, true)),
        )
        .collect();
    for (t, packed) in prefill_plan {
        if c.moe && !moe_pf {
            break;
        } // MoE without prefill: decode-only blob
        let mut b = Builder::new(n_cu);
        b.set_packed_prefill_segments(packed);
        b.set_fuse_materialized_residual_inputs(ecfg.fuse_residual_input);
        b.adopt_tensors(tensors.clone());
        b.set_l2_placement(l2_layout.filter(|_| l2_place_prefill));
        b.set_native_gemma4_glu_segments(amd && amd_target::active().1 == hwspec::IsaLevel::Gfx942);
        b.set_lean_moe_stage2_segments(amd && emit_config::active().moe_stage2_lean);
        b.set_lean_moe_stage1_segments(amd && emit_config::active().moe_stage1_lean);
        b.set_lean_moe_combine_segments(amd && emit_config::active().moe_combine_lean);
        b.set_moe_prefill_ep_degree((amd && emit_config::active().moe_prefill_ep).then_some(c.tp));
        b.set_kda_intra_wave_items_segments(
            amd && amd_target::active().1 == hwspec::IsaLevel::Gfx950
                && emit_config::active().kda_intra_wave_items,
        );
        b.set_attn_res_f32mix_segments(
            amd && amd_target::active().1 == hwspec::IsaLevel::Gfx950
                && emit_config::active().attnres_f32mix,
        );
        b.set_lean_kda_key_factor_segments(
            amd && amd_target::active().1 == hwspec::IsaLevel::Gfx950
                && emit_config::active().kda_key_factor,
        );
        b.set_kda_carry_regstate_segments(
            amd && amd_target::active().1 == hwspec::IsaLevel::Gfx950
                && emit_config::active().kda_chunk_qpre
                && emit_config::active().kda_carry_regstate,
        );
        b.set_kda_wu_lean_segments(
            amd && amd_target::active().1 == hwspec::IsaLevel::Gfx950
                && emit_config::active().kda_chunk_qpre
                && (emit_config::active().kda_wu_lean || emit_config::active().kda_carry_keyfeed),
        );
        b.set_kda_carry_keyfeed_segments(emit_config::active().kda_carry_keyfeed);
        if amd || emit_config::active().packed_prefill_on() {
            b.deny_uniseg(); // PLOW_UNISEG collapses the wave-class split — see `warn_uniseg_amd`
        }
        // T18 (PLOW_UNISEG_MAX_T=<t>): small buckets emit ONE segment so the serve side takes
        // the single-launch fat path — a ~50-token tail chunk pays ~480 segment launches
        // (~40 ms) for ~5 ms of work otherwise. Big buckets keep the segmented classes.
        if let Some(mx) = emit_config::active().uniseg_max_t {
            if t <= mx {
                b.force_uniseg();
            }
        }
        let split = hetero::RowSplit::from_env();
        emitter.hetero_on.set(split.is_some());
        emit_config::rung::with_rung(emit_config::rung::Rung::prefill(t), || {
            emitter.emit_prefill(&mut b, t)
        });
        emitter.hetero_on.set(false);
        let spans = std::mem::take(&mut *emitter.channel.borrow_mut());
        if !spans.is_empty() {
            channel_progs.push(hetero_channel::program(
                progs.len() as u32,
                t,
                c.hidden,
                spans,
            ));
        }
        let coll = std::mem::take(&mut *emitter.hetero.borrow_mut());
        if !coll.segments.is_empty() {
            let (rows_gpu, rows_ane, rows_cpu) = split.unwrap().rows(t);
            hetero_progs.push(hetero::ProgPlan {
                prog: progs.len() as u32,
                t,
                rows_gpu,
                rows_ane,
                rows_cpu,
                segments: coll.segments,
            });
        }
        shared_tail_marks.push(b.shared_tail_mark());
        progs.push(b.finish());
        tlist.push(if packed {
            packet::devbuild::packed_prefill_program_t(t)
        } else {
            t
        });
    }
    if ecfg.row_decode_object.is_some() {
        assert!(
            !amd && !fp8 && !w8a8 && !fp8_kv && !c.moe && c.tp == 1,
            "row-decode bodies require single-GPU dense BF16"
        );
        for &rows in &rungs {
            let mut body = Builder::new(n_cu);
            body.adopt_tensors(tensors.clone());
            body.force_uniseg();
            let mut unused = Vec::new();
            emit_config::rung::with_rung(emit_config::rung::Rung::decode(rows), || {
                emitter.emit_decode(&mut body, rows, Mode::RowDecode, &mut unused)
            });
            shared_tail_marks.push(body.shared_tail_mark());
            progs.push(body.finish());
            tlist.push(packet::devbuild::row_decode_program_t(rows));
        }
    }
    let mut kv_rows = Vec::new();
    // `dbatch` is the SAME clamped(1,32) value used by declare() above — emission and
    // allocation must agree, so we reuse it here rather than re-reading the env (an unclamped
    // re-read would emit B>32 ops against buffers declare() sized for 32 → OOB writes).
    // DECODE-TILED (PLOW_DECODE_TILED=1): emit the decode bucket from
    // PREFILL kernels — tiled GEMM + FlashPrefill at one query row — instead of the GEMV family.
    // Targets long context, where GEMV does not scale with batch and FlashDecode caps at n_cu.
    // Unset emits a byte-identical program. **The sm_120 interpreter traps on every prefill
    // opcode** (interp_sm120.cu default arm), so this is AMD-only until those kernels exist; it
    // is a loud trap, not silent garbage. Correctness bar is a token stream IDENTICAL to the
    // Mode::Decode bucket at the same prompt — not "it ran".
    let dmode = if ecfg.decode_tiled {
        Mode::DecodeTiled
    } else {
        Mode::Decode
    };
    // THE DECODE BATCH LADDER (PLOW_DECODE_BATCH_LADDER=1,2,4,8,16). One decode program per
    // rung, ASCENDING, all sharing the tensor table `declare()` sized at the WIDEST rung. The
    // list is `[dbatch]` when the knob is unset, so this loop runs once and emits exactly the
    // program it always emitted — byte-identical, which `dense_blob_is_byte_identical` pins.
    //
    // WHY ASCENDING, i.e. why the WIDEST rung is last. `prog_t.last()` is the decode program by
    // convention (`Model::prog_t`, `manifest.rs`, `AmdEngine::load`'s `in.kvlen` cross-check),
    // and `in.kvlen` is sized at the widest rung because that is the slot count the KV cache
    // holds. Putting the narrowest rung last would make the blob refuse itself at load.
    //
    // Widths may overlap if the trailing decode run still has an unambiguous boundary.
    let program_widths: Vec<u32> = tlist.iter().chain(&rungs).copied().collect();
    assert_eq!(
        packet::devbuild::decode_rung_lo(&program_widths),
        tlist.len(),
        "decode rungs {rungs:?} are ambiguous after prefill buckets {tlist:?}: \
         packet::devbuild::decode_rung_lo must preserve the emitted phase boundary"
    );
    let mut rung_progs = Vec::new();
    for (ri, &rb) in rungs.iter().enumerate() {
        let mut bd = Builder::new(n_cu);
        bd.set_fuse_materialized_residual_inputs(ecfg.fuse_residual_input);
        bd.adopt_tensors(tensors.clone());
        bd.set_l2_placement(l2_layout); // PLOW_L2_PLACE: None ⇒ byte-identical
        if amd {
            bd.deny_uniseg();
        }
        bd.set_gemv_split(gemv_split()); // PLOW_GEMV_SPLIT: 1 (default) ⇒ byte-identical
                                         // `kv_row_insts` indexes the LAST program (the one `AmdEngine::decode_prog` returns and
                                         // `patch_kvrow` writes into), so only the widest rung contributes. Under a ladder the
                                         // list is dead anyway: every rung carries `i[6] = n_batch_kv` and takes its KV write row
                                         // from `pos[]`, which is exactly why the one-row rung is correct without a host patch.
        let mut scratch = Vec::new();
        let sink = if ri + 1 == rungs.len() {
            &mut kv_rows
        } else {
            &mut scratch
        };
        emit_config::rung::with_rung(emit_config::rung::Rung::decode(rb), || {
            emitter.emit_decode(&mut bd, rb, dmode, sink)
        });
        shared_tail_marks.push(bd.shared_tail_mark());
        rung_progs.push((rb, progs.len()));
        progs.push(bd.finish());
        tlist.push(rb);
    }

    // Fold the GEN_TMAP_BF16 mint registry into the Model tables (see TmapMint: the
    // per-program Builders adopt clones, so the registry is the only durable record).
    // Empty (and byte-identical) unless PLOW_TMA_GEMM=1.
    let (mut tensors, mut gen) = (tensors, gen);
    {
        let (td, tg) = emitter.take_tmaps();
        assert!(
            td.is_empty() || tg[0].tensor == tensors.len() as u32,
            "tmap registry base drifted from the declared tensor count"
        );
        tensors.extend(td);
        gen.extend(tg);
    }

    let mut m = Model {
        n_cu,
        target: target_fp, // GPU fingerprint -> BlobHeader.target (runtime GPU-mismatch warn)
        tensors,
        progs,
        kv_row_insts: kv_rows,
        prog_t: tlist,
        gen,
    };

    if c.arch == Arch::Gemma3 {
        for inst in m.progs.iter_mut().flat_map(|p| &mut p.insts) {
            if matches!(
                DevOp::from_u16(inst.op),
                Some(
                    DevOp::RmsNorm
                        | DevOp::HeadNormRope
                        | DevOp::HeadNormRopeFp8
                        | DevOp::NormResidual
                        | DevOp::NormResidualNorm
                )
            ) {
                inst.i[7] = 1;
            }
        }
    }

    residual_precision::apply(&mut m, ecfg.residual_f32, &arch)
        .unwrap_or_else(|error| panic!("residual precision: {error}"));
    tp_precision::apply(
        &mut m,
        ecfg.tp_partial_f32,
        &arch,
        [
            (emitter.tn.og_tp, emitter.tn.og),
            (emitter.tn.dg_tp, emitter.tn.dg),
        ],
    )
    .unwrap_or_else(|error| panic!("TP partial precision: {error}"));
    let projection_bindings =
        projection_rewrite::apply(&mut m, &ecfg, &gpu, &arch, std::path::Path::new(&out))
            .unwrap_or_else(|error| panic!("decode projection tuning: {error}"));
    // Emit v6 with sections when --embed-cubin/--embed-hsaco given, else v5.
    let mut sections = Vec::new();
    if ecfg.decode_cublaslt || ecfg.decode_native_tc {
        assert!(
            !amd && (!c.moe || c.arch == Arch::Gemma4)
                && (!fp8
                    || ((!c.moe || c.arch == Arch::Gemma4) && ecfg.w8a8 && !ecfg.decode_native_tc)),
            "cuBLASLt decode requires dense BF16 or W8A8 CUDA (MoE: Gemma 4 only)"
        );
        sections.push(
            if ecfg.decode_native_tc {
                dense_cublaslt::apply_native(&mut m, std::path::Path::new(&out))
            } else {
                dense_cublaslt::apply(&mut m)
            }
            .expect("dense decode projection segments"),
        );
    }
    if c.speech_pos_rows > 0 && !block_mode {
        m.tensors.extend(
            tts::t3_host_tables(&dir, c.hidden).unwrap_or_else(|e| panic!("T3 host tables: {e}")),
        );
        sections.push(
            tts::t3_pipeline_section(
                &m,
                pipeline::CausalPipelineSpec {
                    name: "speech",
                    max_context: ctx,
                    hidden: c.hidden,
                    decode_capacity: dbatch,
                    overlay_rows: c.encoder_overlay_rows,
                    ordered_dispatch: false,
                    tensors: pipeline::CausalPipelineTensors {
                        tokens: emitter.tn.ids,
                        positions: emitter.tn.pos,
                        kv_lengths: emitter.tn.kvlen,
                        overlay: Some(emitter.tn.encoder_overlay),
                        overlay_index: Some(emitter.tn.encoder_overlay_index),
                    },
                },
                emitter.tn.pos_base,
                &c.speech_params,
                &dir,
                ecfg.tts_vocoder
                    .as_deref()
                    .is_some_and(|v| v.join("voice").join("config.json").is_file()),
            )
            .unwrap_or_else(|error| panic!("T3 speech packet pipeline: {error}")),
        );
        sections.extend(
            tts::t3_text_tables_section(&dir).unwrap_or_else(|e| panic!("T3 text tables: {e}")),
        );
    } else if c.encoder_overlay_rows > 0 && c.frame.is_none() && !block_mode {
        sections.push(
            pipeline::causal_pipeline_section(
                &m,
                pipeline::CausalPipelineSpec {
                    name: "decode",
                    max_context: ctx,
                    hidden: c.hidden,
                    decode_capacity: dbatch,
                    overlay_rows: c.encoder_overlay_rows,
                    ordered_dispatch: true,
                    tensors: pipeline::CausalPipelineTensors {
                        tokens: emitter.tn.ids,
                        positions: emitter.tn.pos,
                        kv_lengths: emitter.tn.kvlen,
                        overlay: Some(emitter.tn.encoder_overlay),
                        overlay_index: Some(emitter.tn.encoder_overlay_index),
                    },
                },
            )
            .and_then(|mut section| {
                let (parameters, strings) = asr::qwen::audio_lm_contract(&dir)?;
                asr::qwen::extend_pipeline_section(&mut section, &parameters, &strings)?;
                Ok(section)
            })
            .unwrap_or_else(|error| panic!("causal packet pipeline: {error}")),
        );
    } else if let Some(name) = ecfg.tts_profile.as_deref().filter(|_| !block_mode) {
        let profile = tts::profile(name).unwrap_or_else(|e| panic!("{e}"));
        assert!(
            profile.depth == c.frame.as_ref().is_some_and(|f| f.depth.is_some()),
            "tts profile {name}: a depth-stage profile needs a frame-embedding checkpoint, and back"
        );
        sections.push(
            tts::speech_pipeline_section(
                &mut m,
                pipeline::CausalPipelineSpec {
                    name: "speech",
                    max_context: ctx,
                    hidden: c.hidden,
                    decode_capacity: dbatch,
                    // A text encoder's prompt rows, or Maya 2's speaker anchors.
                    overlay_rows: c.encoder_overlay_rows,
                    ordered_dispatch: false,
                    tensors: pipeline::CausalPipelineTensors {
                        tokens: emitter.tn.ids,
                        positions: emitter.tn.pos,
                        kv_lengths: emitter.tn.kvlen,
                        overlay: (c.encoder_overlay_rows > 0).then_some(emitter.tn.encoder_overlay),
                        overlay_index: (c.encoder_overlay_rows > 0)
                            .then_some(emitter.tn.encoder_overlay_index),
                    },
                },
                profile,
                c.vocab,
                &dir,
            )
            .unwrap_or_else(|error| panic!("speech packet pipeline: {error}")),
        );
    }
    if ecfg.gemv_decode_role {
        assert!(
            !amd && arch == "sm_90a" && !fp8 && !c.moe && rungs == [1],
            "GEMV decode role requires plain BF16 SM90 with one M1 decode program"
        );
        sections.push(gemv_decode_role::apply(&mut m));
    }
    if ecfg.prefill_cublaslt {
        let selected = dense_cublaslt::apply_prefill(&mut m, &mut sections, &arch)
            .expect("dense prefill projection segments");
        if emit_config::explicitly_set("prefill_cublaslt") {
            assert!(selected > 0, "no eligible dense prefill projections");
        }
        if selected > 0 {
            eprintln!("  cuBLASLt prefill: {selected} projection segments");
        }
    }
    if ecfg.moe_pf_lt {
        let selected = dense_cublaslt::apply_moe_prefill(&mut m, &mut sections, &arch)
            .expect("MoE prefill library segments");
        assert!(
            selected > 0,
            "no grouped MoE prefill GLU/DOWN pair to isolate"
        );
        eprintln!("  cuBLASLt MoE prefill: {selected} grouped expert segments");
    }
    if ecfg.moe_dec_lt {
        let min_rows = ecfg
            .gemma_moe_dec_group
            .expect("PLOW_EMIT_MOE_DEC_LT needs the grouped decode arm (PLOW_GEMMA_MOE_DEC_GROUP)");
        let selected = dense_cublaslt::apply_moe_decode(&mut m, &mut sections, &arch, min_rows)
            .expect("MoE decode library segments");
        assert!(
            selected > 0,
            "no grouped MoE decode GLU/DOWN pair to isolate"
        );
        eprintln!("  cuBLASLt MoE decode: {selected} grouped expert segments");
    }
    // BLOCK MODE: embed the block.json descriptor
    // as SECT_METADATA — this also forces the to_blob_v6 path — and drop a
    // sibling block.json next to the blob for the record / the harness loader.
    if block_mode {
        use plow_asset::*;
        let l0 = block.start;
        let full = c.is_full[l0];
        let head_dim = if full { c.hd_full } else { c.hd_slide };
        let kv_heads = if full { c.kvh_full } else { c.kvh_slide };
        let mut sources: Vec<usize> = block.clone().map(|l| c.kv_source(l)).collect();
        sources.sort_unstable();
        sources.dedup();
        let kv_tensors: Vec<String> = sources
            .iter()
            .flat_map(|l| [format!("kv.{l}.k"), format!("kv.{l}.v")])
            .collect();
        let kind: Vec<String> = block
            .clone()
            .flat_map(|l| {
                let attn = if c.is_full[l] {
                    "full_attn"
                } else {
                    "sliding_attn"
                };
                let attn = if c.kv_is_shared(l) {
                    format!("{attn}_kv_shared")
                } else {
                    attn.into()
                };
                [
                    attn,
                    if c.moe {
                        "moe_ffn".into()
                    } else {
                        "dense_ffn".into()
                    },
                ]
            })
            .collect();
        let hidden = c.hidden as i64;
        let ckpt = dir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| dir.to_string_lossy().into_owned());
        // Top-level dtype reflects the actual compile (fp8 weight twins vs
        // bf16); the act.x tensors stay bf16 (fp8 is weight-only w8a16).
        let desc = BlockDescriptor {
            model: ckpt.clone(),
            arch: "gemma_dense".into(),
            layer: l0 as u32,
            kind,
            hidden,
            dtype: if fp8 { "fp8".into() } else { "bf16".into() },
            dims: BlockDims {
                heads: Some(c.heads as i64),
                head_dim: Some(head_dim as i64),
                kv_heads: Some(kv_heads as i64),
                ..Default::default()
            },
            dsa_role: None,
            inputs: vec![BlockTensor {
                name: "act.x".into(),
                shape: vec![Dim::Symbolic("T".into()), Dim::Fixed(hidden)],
                dtype: "bf16".into(),
            }],
            outputs: vec![BlockTensor {
                name: "act.x".into(),
                shape: vec![Dim::Symbolic("T".into()), Dim::Fixed(hidden)],
                dtype: "bf16".into(),
            }],
            carried_state: vec![CarriedState {
                role: "kv".into(),
                tensors: kv_tensors,
                layout: "head_major".into(),
            }],
            weights: BlockWeights {
                mode: "symlink".into(),
                ckpt,
                prefix: format!("{}layers.{}.", c.prefix, l0),
            },
            programs: BlockPrograms {
                prefill_buckets: buckets.iter().map(|&t| t as i64).collect(),
                decode_t: dbatch as i64,
            },
        };
        sections.push(write_block_descriptor(&out, &desc));
        eprintln!("  block mode: layers {block:?}");
    }
    if block_mode || ecfg.block_packets || ecfg.pf_modular {
        let is_sandwich = c.arch.is_gemma();
        let mut modular_progs = Vec::new();
        let ffn_kind = if c.moe {
            plow_asset::ModularBlockKind::Moe
        } else {
            plow_asset::ModularBlockKind::DenseFfn
        };
        for (i, &t) in buckets.iter().enumerate() {
            modular_progs.push(modular::create_modular_block_prog(
                plow_asset::ModularBlockKind::DenseAttention,
                plow_asset::ModularPhase::Prefill,
                i as u32,
                t,
                None,
                c.has_qk_norm,
                is_sandwich,
                false,
            ));
            modular_progs.push(modular::create_modular_block_prog(
                ffn_kind,
                plow_asset::ModularPhase::Prefill,
                i as u32,
                t,
                None,
                false,
                is_sandwich,
                c.moe,
            ));
        }
        modular_progs.push(modular::create_modular_block_prog(
            plow_asset::ModularBlockKind::DenseAttention,
            plow_asset::ModularPhase::Decode,
            buckets.len() as u32,
            dbatch,
            None,
            c.has_qk_norm,
            is_sandwich,
            false,
        ));
        modular_progs.push(modular::create_modular_block_prog(
            ffn_kind,
            plow_asset::ModularPhase::Decode,
            buckets.len() as u32,
            dbatch,
            None,
            false,
            is_sandwich,
            c.moe,
        ));
        let manifest =
            modular::build_modular_manifest(c.layers, modular_progs, &buckets, &[dbatch]);
        sections.push(modular::modular_pipeline_section(&manifest));
    }
    if let Some(t) = &emitter.tn.fish {
        sections.extend(fish_depth::sections(&c, &emitter.tn, t, &m, &rungs));
    }
    // Speech ops of auxiliary programs (not in `m.progs`), for the speech object's arm mask.
    let mut aux_speech = manifest::SpeechMasks::default();
    if !block_mode
        && c.frame
            .as_ref()
            .and_then(|f| f.depth.as_ref())
            .is_some_and(|d| d.maya2.is_some())
    {
        let n = &emitter.tn;
        let (depth, speech) = maya2_depth::lm_sections(
            &mut m,
            &c,
            n.hn,
            n.frame_dcodes,
            n.frame_codes,
            &rungs,
            arch == "sm_90a" || arch == "sm_89",
            if arch == "sm_89" { 4 } else { 16 },
        );
        sections.extend(depth);
        aux_speech.add(speech);
    }
    if let Some(t) = &emitter.tn.mtp {
        sections.extend(mtp::sections(&dir, &c, &emitter.tn, t, &m, &rung_progs));
    }
    if let Some(t) = &emitter.tn.dspark {
        sections.extend(dspark::sections(&dir, &c, &emitter.tn, t, &m, &rung_progs));
    }
    if let Some(ref path) = embed_cubin {
        sections.push(packet::devbuild::SectionData {
            kind: packet::devbuild::SECT_CUBIN,
            name: "interp_sm120".into(),
            data: std::fs::read(path).expect("--embed-cubin: cannot read file"),
        });
    }
    if let Some(ref path) = embed_hsaco {
        sections.push(packet::devbuild::SectionData {
            kind: packet::devbuild::SECT_HSACO,
            name: "interp_gfx950".into(),
            data: std::fs::read(path).expect("--embed-hsaco: cannot read file"),
        });
    }
    if !rope_gen {
        m.bake_gen();
    }
    // Read-only verification gate (EmitArgs::verify): runs against the exact
    // programs about to be serialized; a rejection aborts before any bytes
    // are written. `None` (the default) is a no-op — emitted bytes identical.
    //
    // THE PANIC IS FOR A REJECTION ONLY. The hook takes `&Model`, so it cannot
    // change what gets serialized; and it is the hook's job — not this call
    // site's — to downgrade "no usable verifier here" into an `Ok` carrying a
    // skip reason. Anything that reaches this `Err` is the verifier saying the
    // program is wrong, i.e. a real bug caught, and must be loud.
    let mut packed_prefill_emitted = false;
    if !emit_is_amd() && ecfg.packed_prefill_metadata_on() {
        let packed_tensor_base = m.tensors.len();
        let max_rows = m.prog_t[..packet::devbuild::decode_rung_lo(&m.prog_t)]
            .iter()
            .copied()
            .filter(|&rows| !packet::devbuild::is_row_decode_program(rows))
            .max()
            .expect("prefill buckets");
        let batch = *m.prog_t.last().unwrap();
        let mut declare = |name: String, bytes: u64| {
            assert!(m.tensors.len() < packet::dev::TENSOR_NONE16 as usize);
            let h = m.tensors.len() as u16;
            m.tensors.push(packet::devbuild::TensorDecl {
                name,
                bytes,
                init: None,
            });
            h
        };
        let slot = declare("pf.request.slot".into(), u64::from(max_rows) * 4);
        let request = declare("pf.request.table".into(), (1 + 4 * u64::from(batch)) * 4);
        let stage_rows = stage_rows(&c);
        let stages: Vec<_> = (0..stage_rows.map_or(0, |s| request_chunk(c.window).div_ceil(s)))
            .map(|i| plow_asset::packed_prefill::Stage {
                slot: declare(format!("pf.request.slot.{i}"), u64::from(max_rows) * 4),
                request: declare(
                    format!("pf.request.table.{i}"),
                    (1 + 4 * u64::from(batch)) * 4,
                ),
            })
            .collect();
        let originals: Vec<_> = m
            .gen
            .iter()
            .filter(|g| g.kind == packet::rope::GEN_TMAP_KV_PAIR)
            .map(|g| g.tensor as u16)
            .collect();
        let mut maps = Vec::new();
        for original in originals {
            assert!(m.tensors.len() < packet::dev::TENSOR_NONE16 as usize);
            let slots = m.tensors.len() as u16;
            m.tensors.push(packet::devbuild::TensorDecl {
                name: format!("pf.request.maps.{original}"),
                bytes: 8 * u64::from(batch),
                init: None,
            });
            maps.push(plow_asset::packed_prefill::Map { original, slots });
        }
        let manifest = plow_asset::program::with_model(&m, |p| -> Result<_, String> {
            let live = plow_asset::live_kv::emit(p)?;
            if !ecfg.packed_prefill_small_hd && live.caches.iter().any(|c| c.hd <= 128) {
                return Err(
                    "hd64/hd128 attention packs only with PLOW_EMIT_PACKED_PREFILL_SMALL_HD".into(),
                );
            }
            let request = plow_asset::packed_prefill::Manifest {
                version: live.version,
                max_request_rows: ecfg.max_request_chunk,
                stage_rows,
                stages: stages.clone(),
                kv_scratch: live.kv_scratch,
                slot,
                request,
                maps,
                programs: p.programs[..p.prefill_count]
                    .iter()
                    .map(plow_asset::live_kv::program_digest)
                    .collect(),
            };
            request.validate(p, &live)?;
            Ok(request)
        });
        match manifest {
            Ok(manifest) => {
                sections.push(packet::devbuild::SectionData {
                    kind: packet::devbuild::SECT_METADATA,
                    name: plow_asset::packed_prefill::SECTION.into(),
                    data: serde_json::to_vec(&manifest).unwrap(),
                });
                packed_prefill_emitted = true;
            }
            Err(error)
                if (ecfg.emit_packed_prefill.is_none() || ecfg.packed_prefill_fp8kv_default)
                    && ecfg.max_request_chunk.is_none()
                    && ecfg.row_decode_object.is_none() =>
            {
                m.tensors.truncate(packed_tensor_base);
                eprintln!("  packed prefill not selected: {error}");
            }
            Err(error) => panic!("packed request contract: {error}"),
        }
    }
    if packed_prefill_emitted {
        let first_shared = (0..c.layers as usize)
            .rev()
            .take_while(|&l| c.kv_is_shared(l))
            .last();
        if let Some(section) =
            first_shared.and_then(|l| kv_shared_tail_section(&m, &shared_tail_marks, l as u32))
        {
            sections.push(section);
        }
    }
    if projection_bindings.is_some() || packed_prefill_emitted {
        let manifest = plow_asset::program::with_model(&m, plow_asset::live_kv::emit)
            .unwrap_or_else(|error| panic!("compiled LIVE KV geometry: {error}"));
        sections.push(packet::devbuild::SectionData {
            kind: packet::devbuild::SECT_METADATA,
            name: plow_asset::live_kv::SECTION.into(),
            data: serde_json::to_vec(&manifest).expect("serialize LIVE KV manifest"),
        });
    }
    if let Some(bindings) = projection_bindings.as_ref() {
        decode_objects::append_metadata(
            &m,
            &mut sections,
            bindings,
            &arch,
            std::path::Path::new(&out),
        )
    } else {
        decode_objects::append(
            &m,
            &mut sections,
            ecfg.decode_objects.as_deref(),
            &arch,
            std::path::Path::new(&out),
        )
    }
    .unwrap_or_else(|error| panic!("decode objects: {error}"));
    row_decode::append(
        &m,
        &mut sections,
        ecfg.row_decode_object.as_deref(),
        &arch,
        std::path::Path::new(&out),
    )
    .unwrap_or_else(|error| panic!("row-decode objects: {error}"));
    if fp8 && !ecfg.w8a8 && c.arch == Arch::Gemma4 {
        w8a16_prefill_role::apply_output_object(
            &m,
            &mut sections,
            &arch,
            std::path::Path::new(&out),
        )
        .unwrap_or_else(|error| panic!("native W8A16 M1 object: {error}"));
    }
    let tunedb_root = ecfg.tunedb_root();
    if let Some(list) = ecfg.gen_kernels.as_deref() {
        gen_kernels::apply_output_objects(
            &mut m,
            &mut sections,
            &arch,
            std::path::Path::new(&out),
            &gpu,
            packed_prefill_emitted,
            list,
            ecfg.gemma4_sm90_hd512_px4_bq64_role,
        )
        .unwrap_or_else(|error| panic!("generated kernels: {error}"));
    }
    attention_prefill_role::apply_output_object(
        &mut m,
        &mut sections,
        &arch,
        std::path::Path::new(&out),
        &gpu,
        ctx,
        packed_prefill_emitted,
        tunedb_root.as_deref(),
        ecfg.gemma4_sm90_hd256_gqa2_role,
        ecfg.gemma4_sm90_hd512_px4_bq64_role,
    )
    .unwrap_or_else(|error| panic!("prefill attention object: {error}"));
    if ecfg.gemma4_sm90_gemm_glu_role {
        let selected = gemma4_gemm_glu_role::apply_output_object(
            &mut m,
            &mut sections,
            &arch,
            std::path::Path::new(&out),
        )
        .unwrap_or_else(|error| panic!("Gemma-4 BF16 GemmGlu object: {error}"));
        eprintln!("  Gemma-4 BF16 GemmGlu: {selected} lean segments");
    }
    if ecfg.gemma4_sm90_w8a8_gemm_glu_role {
        let selected = gemma4_w8a8_gemm_glu_role::apply_output_object(
            &mut m,
            &mut sections,
            &arch,
            std::path::Path::new(&out),
        )
        .unwrap_or_else(|error| panic!("Gemma-4 W8A8 GemmGlu object: {error}"));
        eprintln!("  Gemma-4 W8A8 GemmGlu: {selected} lean segments");
    }
    // Last: the declared library segments keep whatever native role the passes above chose.
    let selected =
        library_attention::apply_output_object(&m, &mut sections, std::path::Path::new(&out))
            .unwrap_or_else(|error| panic!("library attention: {error}"));
    if selected > 0 {
        eprintln!("  library prefill attention: {selected} segments");
    }
    if let Some(live_position) = sections
        .iter()
        .position(|section| section.name == plow_asset::live_kv::SECTION)
    {
        let packed_position = sections
            .iter()
            .position(|section| section.name == plow_asset::packed_prefill::SECTION);
        let packed = packed_position.map(|index| {
            serde_json::from_slice::<plow_asset::packed_prefill::Manifest>(&sections[index].data)
                .expect("parse packed prefill manifest")
        });
        let (live, packed) = plow_asset::program::with_model(&m, |packet| {
            let live = plow_asset::live_kv::emit(packet)?;
            let packed = packed
                .map(|mut packed| {
                    packed.programs = packet.programs[..packet.prefill_count]
                        .iter()
                        .map(plow_asset::live_kv::program_digest)
                        .collect();
                    packed.validate(packet, &live)?;
                    Ok::<_, String>(packed)
                })
                .transpose()?;
            Ok::<_, String>((live, packed))
        })
        .unwrap_or_else(|error| panic!("final program manifests: {error}"));
        sections[live_position].data =
            serde_json::to_vec(&live).expect("serialize LIVE KV manifest");
        if let (Some(index), Some(packed)) = (packed_position, packed) {
            sections[index].data =
                serde_json::to_vec(&packed).expect("serialize packed prefill manifest");
        }
    }
    if !block_mode {
        sections.push(
            serve_section::section(
                &dir,
                ecfg.serve_defaults.as_deref(),
                &emitter
                    .tn
                    .dspark
                    .as_ref()
                    .map_or_else(Vec::new, |d| d.kv_layers(&c)),
            )
            .unwrap_or_else(|error| panic!("serve manifest: {error}")),
        );
    }
    if let Some((_, contract)) = &mm_towers {
        sections.push(
            mm::contract_section(contract).unwrap_or_else(|e| panic!("multimodal contract: {e}")),
        );
    }
    let lean = apply_verify_gate(&m, verify.as_ref());
    modular::update_section_with_lean(&mut sections, &lean);
    object_requirements::append(&m, &mut sections)
        .unwrap_or_else(|error| panic!("object requirements: {error}"));
    abi_section::append(&m, &mut sections, &arch, &gpu);
    if checkpoint::header_only_dir(&dir) || checkpoint::header_only_used() {
        eprintln!("  structure-only packet: compiled from header-only checkpoints (zero weights)");
        sections.push(plow_asset::structure_only::section());
    }
    let blob = m.to_blob_v6(&sections);
    // Coverage gate BEFORE the blob lands on disk: a wrong .pkt that exists will be
    // benchmarked by someone. PLOW_SKIP_COVERAGE=1 is the deliberate escape hatch for
    // partial/renamed checkpoints; it is loud because it re-arms the silent-wrong-model
    // failure mode this gate exists to prevent.
    let kv_dead: Vec<String> = (0..c.layers as usize)
        .filter(|&l| c.kv_is_shared(l))
        .flat_map(|l| {
            ["k_proj", "v_proj", "k_norm"]
                .map(|w| format!("{}layers.{l}.self_attn.{w}.weight", c.prefix))
        })
        .collect();
    match validate_coverage(
        &dir,
        &c.prefix,
        &m.tensors.iter().map(|t| t.name.clone()).collect::<Vec<_>>(),
        block_mode.then(|| block.clone()),
        // The dense path declares every weight it reads; nothing reaches the device by a
        // name-pattern bind, a load-time fold or a host-side absorption, and nothing it
        // declares is synthesized before the bind, and no weight is conditionally covered.
        // The one exception is ARCHITECTURAL: a KV-shared layer (Gemma-4 E-series) ships k/v
        // projections and a k norm that no forward pass reads — HF lists them in
        // `_keys_to_ignore_on_load_unexpected` — so those exact names are waived here.
        &kv_dead.iter().map(String::as_str).collect::<Vec<_>>(),
        &[],
        &[],
    ) {
        Ok(()) => {}
        Err(e) if ecfg.skip_coverage => {
            eprintln!("*** PLOW_SKIP_COVERAGE=1 — EMITTING A MODEL KNOWN TO BE WRONG ***\n{e}");
        }
        Err(e) => {
            eprintln!("gemma4: {e}");
            std::process::exit(1);
        }
    }
    // GATE: an fp8 GEMM whose a_scale operand is unbound is a NULL DEREFERENCE on gfx950. Checked
    // against the emitted stream and BEFORE the blob is written, so the bad packet never exists.
    check_fp8_a_scale_bound(&m, &arch, &gpu);
    check_amd_opcode_coverage(&m, amd, arch == "gfx1201");
    check_nvidia_opcode_coverage(&m, amd);
    check_cpu_or_metal_opcode_coverage(
        &m,
        arch == "metal3" || target_is_cpu(&arch, &gpu) || (arch.is_empty() && gpu.is_empty()),
        arch.starts_with("sm_"),
        amd && arch == "gfx1201",
    );
    check_group_routing_supported(&m, amd, &arch);
    warn_arch_gpu_vendor_mismatch(&arch, &gpu);

    let channel_plan = ecfg.ane_mlp_channels.map(|channels| {
        let weights = emitter.hetero_plan(Vec::new(), &m.tensors, fp8);
        hetero_channel::plan(&m, channels, weights, channel_progs).unwrap_or_else(|e| panic!("{e}"))
    });
    let audio_blob =
        (c.encoder_overlay_rows > 0 && c.speech_pos_rows == 0 && c.frame.is_none() && !block_mode)
            .then(|| {
                // Single-utterance buckets (forward.v1); on CUDA also packed buckets (chunks of several
                // utterances, each attending in its own windows and splitting K as its single bucket
                // would), the largest sizing every shared tensor.
                let packed: &[u32] = if arch.starts_with("sm_") || target_is_cpu(&arch, &gpu) {
                    &[192, 160, 128, 96, 80, 64, 48, 40, 32, 24, 16, 12, 8, 4]
                } else {
                    &[]
                };
                let single: &[u32] = &[3000, 400, 800, 1200, 1600, 2000];
                let buckets = asr::qwen::audio_buckets(
                    packed,
                    single,
                    emit_config::active().asr_packed_max_chunks,
                );
                let audio_dims = asr::qwen::AudioDims::from_checkpoint(&dir)
                    .unwrap_or_else(|error| panic!("Qwen audio encoder dims: {error}"));
                let lower = |bucket: &asr::qwen::AudioBucket| {
                    bucket
                        .lower_with(
                            n_cu,
                            audio_dims,
                            asr::qwen::AudioLowering {
                                continuous_dense: emit_config::active().asr_dense_continuous,
                                conv_bf16: emit_config::active().asr_conv_bf16,
                                ada_fp8: emit_config::active().asr_audio_ada_fp8,
                            },
                        )
                        .unwrap_or_else(|error| panic!("Qwen audio packet lowering: {error}"))
                };
                let (base, rest) = buckets.split_first().expect("single-utterance capacities");
                let mut encoder = lower(base);
                for bucket in rest {
                    encoder
                        .merge_capacity(lower(bucket))
                        .unwrap_or_else(|error| panic!("Qwen audio packet capacity: {error}"));
                }
                encoder.prefix.model.target = m.target;
                let pw_section = encoder
                    .bind_checkpoint(&dir)
                    .unwrap_or_else(|error| panic!("Qwen audio packet weights: {error}"));
                encoder.embed_frontend(
                    asr::qwen::whisper_frontend(&dir)
                        .unwrap_or_else(|error| panic!("Qwen audio frontend: {error}")),
                );
                let section = encoder
                    .pipeline_section(base.feature_frames())
                    .unwrap_or_else(|error| panic!("Qwen audio packet metadata: {error}"));
                (encoder.prefix.model, vec![section, pw_section])
            });
    std::fs::write(&out, blob).unwrap();
    let mut speech = aux_speech;
    if let Some(dir) = ecfg.tts_codec.as_deref().filter(|_| !block_mode) {
        assert!(
            !ecfg.codec_ring_kv || arch == "sm_90a" || arch == "sm_89",
            "codec ring KV needs sm_90a or sm_89"
        );
        let sites = whole_graph_audio_sites().0;
        let fish = std::fs::read(dir.join("config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .is_some_and(|v| {
                matches!(
                    v["model_type"].as_str(),
                    Some("fish_dac" | "qwen3_tts_12hz" | "mimi_dac")
                )
            });
        let (model, section) = if fish {
            fish_codec::lower_fish_dac(
                dir,
                n_cu,
                m.target,
                ecfg.snac_split_bf16,
                ecfg.fish_codec_max_rows,
            )
        } else {
            codec::lower_snac(dir, n_cu, m.target, sites, ecfg.snac_split_bf16)
        }
        .unwrap_or_else(|error| panic!("codec packet: {error}"));
        let path = std::path::Path::new(&out).with_file_name(tts::CODEC_PACKET);
        speech.add(manifest::SpeechMasks::of(&model));
        write_sidecar_packet(&path, &model, &[section]);
        eprintln!("  codec packet -> {}", path.display());
        let enc = dir.join("encoder");
        if enc.join("config.json").is_file() {
            let fish = std::fs::read(enc.join("config.json"))
                .ok()
                .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
                .is_some_and(|v| v["model_type"] == "fish_dac_encoder");
            let (model, section) = if fish {
                fish_encoder::lower_fish_encoder(&enc, n_cu, m.target)
            } else {
                mimi_encoder::lower_mimi_encoder(&enc, n_cu, m.target)
            }
            .unwrap_or_else(|error| panic!("reference encoder packet: {error}"));
            let path = std::path::Path::new(&out).with_file_name(mimi_encoder::PACKET);
            speech.add(manifest::SpeechMasks::of(&model));
            write_sidecar_packet(&path, &model, &[section]);
            eprintln!("  reference encoder packet -> {}", path.display());
        }
        let speaker = dir.join("speaker_encoder");
        if speaker.join("config.json").is_file() {
            let (model, section) = speaker_encoder::lower_speaker_encoder(&speaker, n_cu, m.target)
                .unwrap_or_else(|error| panic!("speaker encoder packet: {error}"));
            let path = std::path::Path::new(&out).with_file_name(speaker_encoder::PACKET);
            speech.add(manifest::SpeechMasks::of(&model));
            write_sidecar_packet(&path, &model, &[section]);
            eprintln!("  speaker encoder packet -> {}", path.display());
        }
    }
    if let Some(dir) = ecfg.tts_vocoder.as_deref().filter(|_| !block_mode) {
        let sites = whole_graph_audio_sites().1;
        // The split-image GEMM arm exists only in the sm_90a speech object (PLOW_NV_HOPPER).
        assert!(
            !ecfg.s3gen_split_a || arch == "sm_90a",
            "s3gen packet: PLOW_EMIT_S3GEN_SPLIT_A needs the sm_90a speech object, not {arch}"
        );
        let (model, section) = s3gen::lower_s3gen(
            dir,
            n_cu,
            m.target,
            sites,
            ecfg.s3gen_attn_h16,
            ecfg.s3gen_split_a,
        )
        .unwrap_or_else(|error| panic!("s3gen packet: {error}"));
        let path = std::path::Path::new(&out).with_file_name(s3gen::PACKET);
        speech.add(manifest::SpeechMasks::of(&model));
        write_sidecar_packet(&path, &model, &[section]);
        eprintln!("  s3gen packet -> {}", path.display());
        let voice = dir.join("voice");
        if voice.join("config.json").is_file() {
            let (model, section) = voice_cond::lower_voice_cond(&voice, n_cu, m.target)
                .unwrap_or_else(|error| panic!("voice conditioning packet: {error}"));
            let path = std::path::Path::new(&out).with_file_name(voice_cond::PACKET);
            speech.add(manifest::SpeechMasks::of(&model));
            write_sidecar_packet(&path, &model, &[section]);
            eprintln!("  voice conditioning packet -> {}", path.display());
        }
    }
    if let Some((towers, _)) = &mm_towers {
        let (images, frames) = mm::ladders();
        let lowered = [
            towers.vision.is_some().then(|| {
                (
                    mm::VISION_PACKET,
                    towers.lower_vision(&dir, n_cu, m.target, &images),
                )
            }),
            towers.audio.is_some().then(|| {
                (
                    mm::AUDIO_PACKET,
                    towers.lower_audio(&dir, n_cu, m.target, &frames),
                )
            }),
        ];
        for (file, sidecar) in lowered.into_iter().flatten() {
            let sidecar = sidecar.unwrap_or_else(|e| panic!("multimodal {file}: {e}"));
            let path = std::path::Path::new(&out).with_file_name(file);
            speech.add(manifest::SpeechMasks::of(&sidecar.model));
            write_sidecar_packet(&path, &sidecar.model, &[sidecar.section]);
            eprintln!("  multimodal encoder packet -> {}", path.display());
        }
    }
    if let Some((model, sections)) = audio_blob {
        let path = std::path::Path::new(&out).with_file_name(asr::qwen::ENCODER_PACKET);
        speech.add(manifest::SpeechMasks::of(&model));
        write_sidecar_packet(&path, &model, &sections);
        eprintln!("  audio encoder packet -> {}", path.display());
    }
    if let Some(plan) = channel_plan {
        let path = std::path::Path::new(&out).with_file_name(plow_asset::hetero::FILE);
        std::fs::write(&path, serde_json::to_vec_pretty(&plan).unwrap()).unwrap();
        eprintln!(
            "  experimental channel MLP plan -> {}; runtime opt-in required (PLOW_ANE_MLP=1)",
            path.display()
        );
    }

    // BUILD MANIFEST (`build.json`, beside the .pkt). Derived from `m` — the exact
    // programs just serialized — so it cannot describe a packet other than the one
    // on disk. That is the whole point: the packet and the interpreter object were
    // two independent sources of truth, and every failure in the rtx-2x campaign
    // came out of the gap between them. See crates/devgen/src/manifest.rs.
    // Skipped when `arch` is empty (the legacy `gemma4` CLI), so that path's output
    // is unchanged.
    if !arch.is_empty() {
        write_lean_receipts(std::path::Path::new(&out), &lean);
        let mut man = manifest::build_for_packet(&m, &arch, &lean, &sections);
        // A depth stage's projection bias rides a plain Gemv's t7 in auxiliary programs, which
        // `m` (the manifest's source) does not hold.
        if c.frame
            .as_ref()
            .and_then(|f| f.depth.as_ref())
            .is_some_and(|d| d.proj_bias)
        {
            man["features"]["linear_bias"] = true.into();
        }
        if speech.ops != 0 {
            man["speech_ops"] = speech.ops.into();
            man["speech_conv_posts"] = speech.conv_posts.into();
            man["speech_split_a"] = speech.split_a.into();
            man["speech_conv_wide_padded"] = speech.conv_wide_padded.into();
            if speech.ring_kv {
                man["speech_ring_kv"] = true.into();
            }
            if speech.conv_bf16 {
                man["speech_conv_bf16"] = true.into();
            }
            man["speech_conv_arms"] = speech.conv_arms.into();
            if speech.conv_bf16 {
                man["speech_conv_bf16_variants"] = speech.conv_bf16_variants.into();
            }
            if speech.has_any && speech.pure_speech {
                man["speech_pure"] = true.into();
            }
            if (arch == "sm_89" || arch == "sm_90a") && speech.has_any {
                man["speech_ada_families"] = speech.ada_families.into();
            }
            if speech.conv_object {
                man["objects"]["speech_conv"] = serde_json::json!({ "required": true });
            }
            // The speech fields above feed the pairing hash (split-image, ring KV, bf16 arms).
            man["pairing"]["hash"] =
                serde_json::json!(format!("0x{:016x}", manifest::pairing_hash(&man)));
        }
        // Every cuBLASLt projection shape of the final packet (prefill and decode rungs), and the
        // tune store's exact-shape algorithm rows for them; `campaign.py build` probes the shapes
        // no row serves, and the runtime re-validates every entry with AlgoCheck before use.
        let lt_shapes = dense_cublaslt::lt_shapes(&m, &sections);
        if !lt_shapes.is_empty() {
            let packetized = match ecfg.tunedb_root() {
                Some(root) => dense_cublaslt::packetize_algo_table(
                    &lt_shapes,
                    &arch,
                    std::path::Path::new(&root),
                    std::path::Path::new(&out),
                )
                .unwrap_or_else(|error| {
                    eprintln!("  cuBLASLt algorithms: not packetized: {error}");
                    0
                }),
                None => 0,
            };
            eprintln!(
                "  cuBLASLt algorithms: {packetized} tune-store row(s) packetized for {} projection shape(s)",
                lt_shapes.len()
            );
            man["cublaslt"] = serde_json::json!({
                "shapes": lt_shapes.iter().map(dense_cublaslt::LtShape::json).collect::<Vec<_>>(),
                "packetized": packetized,
            });
        }
        report_dispatch_audit(&man);
        report_segment_resource(&man);
        if !hetero_progs.is_empty() {
            let plan = emitter.hetero_plan(std::mem::take(&mut hetero_progs), &m.tensors, fp8);
            let hpath = std::path::Path::new(&out).with_file_name("hetero.json");
            std::fs::write(&hpath, serde_json::to_vec_pretty(&plan).unwrap())
                .unwrap_or_else(|e| panic!("{}: hetero plan not written: {e}", hpath.display()));
            eprintln!(
                "  heterogeneous prefill plan -> {} (ane {}%, cpu {}%, {} programs)",
                hpath.display(),
                plan.ane_pct,
                plan.cpu_pct,
                plan.programs.len()
            );
        }
        let mpath = std::path::Path::new(&out).with_file_name("build.json");
        let cpath = std::path::Path::new(&out).with_file_name("plow_config.h");
        manifest::write_config_header(&cpath, &man)
            .unwrap_or_else(|e| panic!("{}: compile config not written: {e}", cpath.display()));
        eprintln!("  compile config -> {}", cpath.display());
        match serde_json::to_vec_pretty(&man).map(|b| std::fs::write(&mpath, b)) {
            Ok(Ok(())) => eprintln!("  build manifest -> {}", mpath.display()),
            Ok(Err(e)) => eprintln!("  WARN: build.json not written: {e}"),
            Err(e) => eprintln!("  WARN: build.json not serialized: {e}"),
        }
    }

    let wb: u64 = m
        .tensors
        .iter()
        // Same predicate the loaders bind on (`packet::names`), so the emitter's reported
        // "weights N GiB" is exactly the byte count the runtime will demand of the checkpoint.
        // Under the old prefix allowlist an untied `lm_head.weight` was reported as
        // activations here AND zeroed by the CUDA loader — the report agreed with the bug.
        .filter(|x| packet::names::is_checkpoint_weight(&x.name))
        .map(|x| x.bytes)
        .sum();
    let kb: u64 = m
        .tensors
        .iter()
        .filter(|x| x.name.starts_with("kv."))
        .map(|x| x.bytes)
        .sum();
    let ab: u64 = m
        .tensors
        .iter()
        .filter(|x| x.name.starts_with("act."))
        .map(|x| x.bytes)
        .sum();
    eprintln!(
        "gemma4: {} layers ({} full)  hidden={} inter={}  heads={}  hd={}/{}  kvh={}/{}  vocab={}",
        c.layers,
        c.is_full.iter().filter(|x| **x).count(),
        c.hidden,
        c.inter,
        c.heads,
        c.hd_slide,
        c.hd_full,
        c.kvh_slide,
        c.kvh_full,
        c.vocab
    );
    eprintln!("  max_ctx={}  prefill buckets {:?} + decode", ctx, buckets);
    eprintln!("  layer_scalar[0..4] = {:?}", &ls[..4.min(ls.len())]);
    for (i, p) in m.progs.iter().enumerate() {
        eprintln!(
            "    prog {} (T={:>4}): {:>5} packets, {:>7} workgroup-packets",
            i,
            m.prog_t[i],
            p.insts.len(),
            p.stream.len()
        );
    }
    eprintln!(
        "  weights {:.1} GiB   KV cache {:.2} GiB   activations {:.2} GiB   -> {}",
        wb as f64 / (1u64 << 30) as f64,
        kb as f64 / (1u64 << 30) as f64,
        ab as f64 / (1u64 << 30) as f64,
        out
    );
}

pub(super) fn split2(n: u32, a: u32, b: u32) -> (Vec<u32>, Vec<u32>) {
    let s = (((n as u64 * a as u64) / (a + b).max(1) as u64).max(1) as u32).min(n - 1);
    ((0..s).collect(), (s..n).collect())
}
/// `PLOW_GEMV_WG` — cap the dispatch width of the dense-path DECODE GEMVs (rows-per-wave
/// probe; the GLM twin `PLOW_GLM_GEMV_WG` measured −1.4 ms at cap 152 on gfx942). Unset ⇒
/// byte-identical. Applied at the decode call sites only — prefill GEMM splitting is
/// tile-based and must not see it.
/// Gemma-4 E-series per-layer input block as generic ops (NVIDIA: no op-155 arm).
pub(super) fn ple_split_on(c: &Cfg) -> bool {
    c.ple > 0 && !emit_is_amd() && !emit_is_apple()
}

pub(super) fn gemv_wg_env() -> Option<u32> {
    emit_config::active().gemv_wg.filter(|&c| c > 0)
}
pub(super) fn gemv_wg_n(n: u32) -> u32 {
    gemv_wg_env().map_or(n, |c| n.min(c))
}
pub(super) fn gemv_wg_cap(cus: Vec<u32>) -> Vec<u32> {
    match gemv_wg_env() {
        Some(c) if (c as usize) < cus.len() => cus[..c as usize].to_vec(),
        _ => cus,
    }
}

pub(super) fn split3(n: u32, a: u32, b: u32, c: u32) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    if c == 0 {
        let (x, y) = split2(n, a, b);
        return (x, y, Vec::new());
    }
    let tot = (a + b + c).max(1) as u64;
    let sa = (((n as u64 * a as u64) / tot).max(1) as u32).min(n - 2);
    let sb = (((n as u64 * b as u64) / tot).max(1) as u32).min(n - sa - 1);
    (
        (0..sa).collect(),
        (sa..sa + sb).collect(),
        (sa + sb..n).collect(),
    )
}

/// Refuse operations outside each backend's implemented subset.
pub(super) fn check_cpu_or_metal_opcode_coverage(
    m: &Model,
    supported: bool,
    cuda: bool,
    gfx12: bool,
) {
    if supported {
        return;
    }
    // The CUDA interpreter carries the embedding-overlay handoff (op 179) too.
    // The gfx12 AMD interpreter carries PerLayerInput and EmbedOverlayBf16.
    let target_ok = |op: DevOp| {
        (cuda && matches!(op, DevOp::EmbedOverlayBf16 | DevOp::GluStrided))
            || (gfx12 && matches!(op, DevOp::PerLayerInput | DevOp::EmbedOverlayBf16))
    };
    const CPU_OR_METAL_ONLY: [DevOp; 5] = [
        DevOp::PerLayerInput,
        DevOp::GluStrided,
        DevOp::GemvAffineQ4,
        DevOp::GemmAffineQ4,
        DevOp::EmbedOverlayBf16,
    ];
    let bad: Vec<&'static str> = CPU_OR_METAL_ONLY
        .iter()
        .filter(|op| !target_ok(**op))
        .filter(|op| {
            m.progs
                .iter()
                .any(|p| p.insts.iter().any(|i| i.op == **op as u16))
        })
        .map(|op| op.c_name())
        .collect();
    assert!(
        bad.is_empty(),
        "this packet carries opcode(s) only the CPU and Apple (metal3) interpreters currently \
         implement: {bad:?}; emit with --gpu <apple part> or a CPU target"
    );
}

/// The `kv_shared_tail` section for a packed-prefill packet whose every prefill program marked
/// its KV-shared tail and carries the same per-row activations across the boundary. `None`
/// (with a note) otherwise: the runtime then runs whole programs.
pub(super) fn kv_shared_tail_section(
    m: &packet::devbuild::Model,
    marks: &[Option<u32>],
    first_layer: u32,
) -> Option<packet::devbuild::SectionData> {
    let prefill = packet::devbuild::decode_rung_lo(&m.prog_t);
    if prefill == 0 || marks.len() != m.progs.len() || marks[..prefill].iter().any(Option::is_none)
    {
        return None;
    }
    // Decode rungs that carry the same boundary let the runtime run the tail as a decode step.
    let decode_boundaries: Vec<u32> = marks[prefill..]
        .iter()
        .map(|&mark| mark.unwrap_or(0))
        .collect();
    let max_rows = m.prog_t[..prefill]
        .iter()
        .map(|&t| packet::devbuild::program_rows(t))
        .max()?;
    let activation = |h: u16| {
        m.tensors
            .get(h as usize)
            .is_some_and(|t| t.name.starts_with("act.") && t.init.is_none())
    };
    let mut carried: Option<Vec<u16>> = None;
    let mut boundaries = Vec::with_capacity(prefill);
    for (program, mark) in m.progs[..prefill].iter().zip(marks) {
        let boundary = mark.unwrap() as usize;
        if boundary == 0 || boundary >= program.insts.len() {
            return None;
        }
        let insts: Vec<_> = program.insts.iter().map(|d| d.pack()).collect();
        let set = plow_asset::kv_shared_tail::carried_reads(&insts, boundary, activation);
        if carried.as_ref().is_some_and(|c| *c != set) {
            eprintln!("  kv-shared tail not emitted: carried activations differ across buckets");
            return None;
        }
        carried = Some(set);
        boundaries.push(boundary as u32);
    }
    let carried = carried?
        .into_iter()
        .map(|h| {
            let bytes = m.tensors[h as usize].bytes;
            (bytes % u64::from(max_rows) == 0).then(|| plow_asset::kv_shared_tail::Carried {
                tensor: h,
                row_bytes: (bytes / u64::from(max_rows)) as u32,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let manifest = plow_asset::kv_shared_tail::Manifest {
        version: plow_asset::kv_shared_tail::VERSION,
        first_layer,
        boundaries,
        decode_boundaries,
        carried,
    };
    if let Err(error) = manifest.validate(prefill) {
        eprintln!("  kv-shared tail not emitted: {error}");
        return None;
    }
    eprintln!(
        "  kv-shared tail from layer {}: carried {:?}",
        manifest.first_layer,
        manifest
            .carried
            .iter()
            .map(|c| (m.tensors[c.tensor as usize].name.as_str(), c.row_bytes))
            .collect::<Vec<_>>()
    );
    Some(packet::devbuild::SectionData {
        kind: packet::devbuild::SECT_METADATA,
        name: plow_asset::kv_shared_tail::SECTION.into(),
        data: serde_json::to_vec(&manifest).unwrap(),
    })
}
