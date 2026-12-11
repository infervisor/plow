//! Model config parsing: the arch tag + `Cfg` (dense-GQA switches) and the
//! `config.json` → `Cfg` parsers for Gemma / Llama / Qwen. Split out of `lib.rs`
//! (module breakdown). GLM/Nemotron carry their own cfg in `mla.rs`.
use std::path::Path;

use packet::rope::RopeScale;
use serde_json::Value;

/// Which checkpoint architecture we are compiling (tensor naming, norm topology,
/// activation, attention geometry, RoPE differ per arch).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Arch {
    Gemma3,
    Gemma4,
    Llama,
    Qwen3,
    /// GPT-OSS (`model_type: "gpt_oss"`): alternating sliding(128)/full GQA attention with
    /// biases, sinks and YaRN RoPE over a top-4-of-32 MXFP4 MoE. Its own [`GptOssCfg`] and
    /// emitter (`gptoss.rs`); never reaches the dense-GQA `Cfg` path.
    #[allow(dead_code)]
    GptOss,
    Bert,
    ModernBert,
}

impl Arch {
    pub(crate) fn is_gemma(self) -> bool {
        matches!(self, Self::Gemma3 | Self::Gemma4)
    }
    #[allow(dead_code)]
    pub(crate) fn is_bert(self) -> bool {
        matches!(self, Self::Bert | Self::ModernBert)
    }
}

/// GPT-OSS geometry, parsed from `config.json` with every field verified present. Weight names
/// are the checkpoint's verbatim (`self_attn.{q,k,v,o}_proj.{weight,bias}`, `self_attn.sinks`,
/// `mlp.router.{weight,bias}`, `mlp.experts.{gate_up,down}_proj_{blocks,scales,bias}`).
pub(crate) struct GptOssCfg {
    pub(crate) hidden: u32,
    /// Per-expert intermediate width (`intermediate_size` IS the expert width; no dense MLP).
    pub(crate) inter: u32,
    pub(crate) layers: u32,
    pub(crate) heads: u32,
    pub(crate) kvh: u32,
    pub(crate) hd: u32,
    pub(crate) window: u32,
    pub(crate) eps: f32,
    pub(crate) vocab: u32,
    /// `layer_types[l] == "full_attention"`.
    pub(crate) is_full: Vec<bool>,
    pub(crate) theta: f64,
    pub(crate) rope_scale: RopeScale,
    pub(crate) attn_scale: f32,
    pub(crate) n_exp: u32,
    pub(crate) top_k: u32,
    /// swiglu_oai immediates: `alpha` is the reference's hard-coded 1.702, `limit` is
    /// `swiglu_limit` (7.0).
    pub(crate) swiglu_alpha: f32,
    pub(crate) swiglu_limit: f32,
    pub(crate) prefix: String,
    /// `tie_word_embeddings`; false ships a separate `lm_head.weight`.
    pub(crate) tied: bool,
}

/// GPT-OSS `config.json` -> [`GptOssCfg`]. Refuses (panics with the field named) anything the
/// emitter does not implement rather than defaulting it: a dequantized (bf16) checkpoint, an
/// explicit YaRN `attention_factor`, a non-yarn rope, a non-silu activation.
pub(crate) fn cfg_gpt_oss(v: &Value) -> GptOssCfg {
    let g = |k: &str| -> u32 {
        v[k].as_u64()
            .unwrap_or_else(|| panic!("gpt_oss config.json missing {k:?}")) as u32
    };
    let layers = g("num_hidden_layers");
    let is_full: Vec<bool> = v["layer_types"]
        .as_array()
        .expect("gpt_oss: layer_types")
        .iter()
        .map(|x| match x.as_str() {
            Some("full_attention") => true,
            Some("sliding_attention") => false,
            other => panic!("gpt_oss: unsupported layer type {other:?}"),
        })
        .collect();
    assert_eq!(
        is_full.len(),
        layers as usize,
        "gpt_oss: layer_types vs num_hidden_layers"
    );
    // The emitter binds the MXFP4 expert tensors (`*_blocks`/`*_scales`) by name. A checkpoint
    // that ships dequantized bf16 experts (`experts.gate_up_proj` [E,2I,H]) has different names
    // and needs a different op, so it is refused here rather than at the coverage gate.
    let qm = v["quantization_config"]["quant_method"].as_str();
    assert_eq!(
        qm,
        Some("mxfp4"),
        "gpt_oss: quantization_config.quant_method must be \"mxfp4\" (got {qm:?}); the emitter \
         binds the checkpoint's MXFP4 expert blocks/scales verbatim and has no bf16-expert arm"
    );
    assert_eq!(
        v["attention_bias"], true,
        "gpt_oss: attention_bias=false is not implemented"
    );
    assert_eq!(
        v["hidden_act"], "silu",
        "gpt_oss: swiglu_oai is built on silu"
    );
    let rs = &v["rope_scaling"];
    assert_eq!(
        rs["rope_type"].as_str(),
        Some("yarn"),
        "gpt_oss: rope_scaling.rope_type must be \"yarn\" (got {:?})",
        rs["rope_type"]
    );
    // `RopeScale::Yarn` derives the attention factor from `factor`; an explicit override in the
    // config would be silently ignored, so refuse it.
    for k in ["attention_factor", "mscale", "mscale_all_dim"] {
        assert!(
            rs.get(k).is_none(),
            "gpt_oss: rope_scaling.{k} is not representable in the RoPE table recipe (GenTensor \
             is ABI-locked); remove it or add a field"
        );
    }
    let f = |k: &str| {
        rs[k]
            .as_f64()
            .unwrap_or_else(|| panic!("gpt_oss: rope_scaling.{k}"))
    };
    let rope_scale = RopeScale::Yarn {
        factor: f("factor"),
        beta_fast: rs["beta_fast"].as_f64().unwrap_or(32.0),
        beta_slow: rs["beta_slow"].as_f64().unwrap_or(1.0),
        orig: f("original_max_position_embeddings"),
        // HF's default is true; GPT-OSS ships `truncate: false`.
        truncate: rs["truncate"].as_bool().unwrap_or(true),
    };
    let hd = g("head_dim");
    let top_k = v["num_experts_per_tok"]
        .as_u64()
        .or_else(|| v["experts_per_token"].as_u64())
        .expect("gpt_oss: num_experts_per_tok") as u32;
    let c = GptOssCfg {
        hidden: g("hidden_size"),
        inter: g("intermediate_size"),
        layers,
        heads: g("num_attention_heads"),
        kvh: g("num_key_value_heads"),
        hd,
        window: g("sliding_window"),
        eps: v["rms_norm_eps"].as_f64().expect("gpt_oss: rms_norm_eps") as f32,
        vocab: g("vocab_size"),
        is_full,
        theta: v["rope_theta"].as_f64().expect("gpt_oss: rope_theta"),
        rope_scale,
        attn_scale: 1.0 / (hd as f32).sqrt(),
        n_exp: g("num_local_experts"),
        top_k,
        swiglu_alpha: 1.702,
        swiglu_limit: v["swiglu_limit"].as_f64().unwrap_or(7.0) as f32,
        prefix: "model.".to_string(),
        tied: v["tie_word_embeddings"].as_bool().unwrap_or(false),
    };
    assert!(
        c.heads % c.kvh == 0,
        "gpt_oss: heads {} not a multiple of kv heads {}",
        c.heads,
        c.kvh
    );
    assert!(
        c.hidden % 32 == 0 && c.inter % 32 == 0,
        "gpt_oss: MXFP4 needs K % 32 == 0"
    );
    assert!(
        c.window > 0 && !c.is_full.iter().all(|&x| x),
        "gpt_oss: expected sliding layers"
    );
    crate::require_moe_topk(c.top_k, "gpt_oss");
    c
}

/// A codec-frame input embedding (`EmbedFrameBf16`): a token in `lo..lo + rows` adds the
/// `codebooks` rows `cb_table[k * cb_size + code_k]` from `in.frame_codes`, then divides by `div`.
#[derive(Clone, Debug)]
pub(crate) struct FrameEmbed {
    pub(crate) table: String,
    pub(crate) codebooks: u32,
    pub(crate) cb_size: u32,
    pub(crate) lo: u32,
    pub(crate) rows: u32,
    /// Classes of the depth stage's per-codebook heads (Breeze: `rows`; Qwen3-TTS, whose every
    /// token row is a frame row, the 2048 codes).
    pub(crate) classes: u32,
    pub(crate) div: f32,
    pub(crate) depth: Option<FishDepth>,
    /// Maya 2: every decode row is a frame row with no token row (`EmbedFrameBf16` mode bit 0), as
    /// is a prefill row whose token is in `lo..lo + rows` (a cloning reference's frames); `norm` =
    /// (fp32 weight, eps) RMS-normalises it (mode bit 1).
    pub(crate) decode_only: bool,
    pub(crate) norm: Option<(String, f32)>,
}

/// Maya 2 Native's DepthV2 (`maya2.depth.*`): `levels` codebooks after cb0, each level re-running its
/// weight group's 4 LayerNorm/GELU blocks over the prefix (no RoPE; `level_emb` folded into the
/// inputs), one fp16 head per level; `group_of_level[L - 1]` names level L's group.
#[derive(Clone, Debug)]
pub(crate) struct Maya2Depth {
    pub(crate) levels: u32,
    pub(crate) groups: u32,
    pub(crate) group_of_level: Vec<u32>,
    /// The depth sampler's engine-wide temperature and top-k (`maya2.sampling`).
    pub(crate) temperature: f32,
    pub(crate) top_k: u32,
}

/// Fish S2's per-frame depth transformer (`fish.depth.*`): `positions` steps over a fresh KV,
/// position 0 the backbone's final hidden, then one sampled codebook per later position.
#[derive(Clone, Debug)]
pub(crate) struct FishDepth {
    pub(crate) layers: u32,
    pub(crate) hidden: u32,
    pub(crate) heads: u32,
    pub(crate) kv_heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) inter: u32,
    pub(crate) eps: f32,
    pub(crate) theta: f32,
    pub(crate) positions: u32,
    /// Breeze's depth decoder: inputs (backbone hidden, frame-table rows) projected from the
    /// backbone width, its own RoPE tables, one fp32 head per position, fp32 backbone head and
    /// `SampleSmallF32` sampling (weights `breeze.depth.*`).
    pub(crate) breeze: bool,
    pub(crate) rope_scale: RopeScale,
    pub(crate) maya2: Option<Maya2Depth>,
    /// Projected-input depth (Breeze path) weight prefix (`breeze.depth`).
    pub(crate) prefix: String,
    /// Per-head q/k RMS norms with weights (`layers.N.self_attn.{q,k}_norm.weight`).
    pub(crate) qk_norm: bool,
    /// The input projection carries a bias (`proj.bias`).
    pub(crate) proj_bias: bool,
    /// Frames before which the backbone's stop class is masked (HF `min_new_tokens`).
    pub(crate) min_frames: u32,
    /// fp32 heads' logits rounded to bf16 (a reference whose head linear outputs bf16).
    pub(crate) bf16_logits: bool,
}

pub(crate) struct Cfg {
    pub(crate) arch: Arch,
    pub(crate) hidden: u32,
    pub(crate) inter: u32,
    pub(crate) layers: u32,
    pub(crate) heads: u32,
    pub(crate) hd_slide: u32,
    pub(crate) hd_full: u32,
    pub(crate) kvh_slide: u32,
    pub(crate) kvh_full: u32,
    pub(crate) window: u32,
    pub(crate) eps: f32,
    pub(crate) vocab: u32,
    pub(crate) softcap: f32,
    pub(crate) is_full: Vec<bool>,
    pub(crate) theta_slide: f64,
    pub(crate) theta_full: f64,
    pub(crate) rope_frac_full: f64,
    pub(crate) rope_scale: RopeScale,
    // Arch switches (Gemma values preserve the old behaviour exactly).
    pub(crate) attn_scale: f32, // Gemma 1.0 (q_norm absorbs it); Llama/Qwen 1/sqrt(head_dim)
    pub(crate) emb_scale: f32,  // Gemma bf16_round(sqrt(hidden)); Llama/Qwen 1.0
    pub(crate) mlp_act: u32,    // 0 = gelu_tanh (Gemma), 1 = silu (Llama/Qwen)
    pub(crate) has_qk_norm: bool, // Gemma & Qwen true; Llama false
    pub(crate) has_v_norm: bool, // Gemma weightless v_norm; Llama/Qwen false
    pub(crate) k_eq_v: bool,    // Gemma full layers share k_proj as V; Llama/Qwen false
    pub(crate) tied: bool, // reuse embed_tokens as lm_head (Gemma, Qwen); Llama has lm_head.weight
    pub(crate) prefix: String, // weight-name prefix: "model.language_model." or "model."
    // Maximum FP32 encoder rows that may replace token embeddings during prefill. Zero means a
    // text-only model. The replacement map and operation remain generic packet data.
    pub(crate) encoder_overlay_rows: u32,
    // Multimodal soft-token rows (`PLOW_EMIT_MULTIMODAL`): rows of `in.mm_slab` and the pad token
    // their ids embed as. Zero rows: no soft tokens, the text packet is unchanged.
    pub(crate) mm_slab_rows: u32,
    pub(crate) gguf: std::collections::BTreeMap<String, plow_asset::gguf::PackedMatrix>,
    pub(crate) mm_pad: u32,
    /// The contract has a bidirectional-span modality: prefill emits `MmSpanExtent` and marks the
    /// sliding attention sites.
    pub(crate) mm_spans: bool,
    // Learned speech-position rows added to the DECODE token embedding (Chatterbox T3:
    // speech_emb[tok] + speech_pos_emb[pos - in.pos_base]). Zero means a plain Embed.
    pub(crate) speech_pos_rows: u32,
    // `chatterbox_t3` contract scalars for the speech pipeline (floats as `<key>_f32` bit patterns).
    pub(crate) speech_params: Vec<(String, u64)>,
    // Tensor-parallel degree (Megatron sharding). 1 = single-GPU (current path, byte-identical).
    // >1 emits a DECODE-ONLY sharded blob: column-parallel q/k/v/gate/up/
    // lm_head, row-parallel o_proj/down with an XReduce all-reduce after each, attention split by
    // heads. All ranks run the ONE blob; tp-host binds each rank's 1/N weight slice and sets
    // PlowProgram.rank/n_gpu/peer_scratch/xctr. Set from --tp in main() after cfg_from.
    pub(crate) tp: u32,
    // Gemma-4 26B-A4B sparse-MoE (`enable_moe_block`). Every layer is a HYBRID dense+MoE block:
    // the dense MLP (inter) AND the top-`top_k`-of-`n_exp` softmax-routed experts (moe_inter),
    // summed via the h1+h2 sandwich. Decode-only for now.
    pub(crate) moe: bool,
    pub(crate) n_exp: u32,     // 128 routed experts
    pub(crate) top_k: u32,     // 8 experts/token
    pub(crate) moe_inter: u32, // 704 per-expert intermediate
    // Gemma-4 E-series (E2B/E4B): per-layer input embeddings (`hidden_size_per_layer_input`, 0 =
    // none) and KV sharing (`num_kv_shared_layers` trailing layers reuse the KV of the last
    // non-shared layer of their type; 0 = none). See `dev_isa.h` op 155.
    pub(crate) ple: u32,
    pub(crate) kv_shared: u32,
    // Gemma-4 E2B doubles the dense MLP width on the trailing KV-shared layers (`use_double_wide_mlp`).
    pub(crate) double_wide_mlp: bool,
    /// Rows of an untied `lm_head` when it emits fewer classes than the embedding table holds
    /// (`plow_head_rows`: a speech LM whose prompt text embeds from the full vocabulary but whose
    /// head covers only its audio tokens); 0: `vocab`.
    pub(crate) head_rows: u32,
    /// `plow_encoder`: a bidirectional text encoder (Breeze's T5Gemma2): prefill attention sees
    /// every key of its segment within the window on both sides, and the head projects every row
    /// into `act.enc_out` (`[rows][head_rows]`) instead of the last row's logits.
    pub(crate) encoder: bool,
    pub(crate) frame: Option<FrameEmbed>,
}

impl Cfg {
    /// Classes the head emits: `head_rows` when set, else `vocab`.
    pub(crate) fn out_vocab(&self) -> u32 {
        if self.head_rows == 0 {
            self.vocab
        } else {
            self.head_rows
        }
    }

    /// The layer whose KV cache layer `l` reads: itself, or (KV sharing) the last non-shared
    /// layer of the same attention type.
    pub(crate) fn kv_source(&self, l: usize) -> usize {
        let first_shared = (self.layers - self.kv_shared) as usize;
        if self.kv_shared == 0 || l < first_shared {
            return l;
        }
        (0..first_shared)
            .rev()
            .find(|&s| self.is_full[s] == self.is_full[l])
            .expect("a KV-shared layer needs an earlier layer of its type")
    }
    pub(crate) fn kv_is_shared(&self, l: usize) -> bool {
        self.kv_source(l) != l
    }
    /// Per-layer dense-MLP intermediate width. E2B doubles it on the trailing KV-shared layers.
    pub(crate) fn inter_for_layer(&self, l: usize) -> u32 {
        if self.double_wide_mlp && self.kv_is_shared(l) {
            self.inter * 2
        } else {
            self.inter
        }
    }
    /// Widest dense-MLP intermediate across all layers (scratch/activation sizing).
    pub(crate) fn max_inter(&self) -> u32 {
        if self.double_wide_mlp {
            self.inter * 2
        } else {
            self.inter
        }
    }
}

pub(crate) fn cfg_from(dir: &Path) -> Cfg {
    let v: Value =
        serde_json::from_slice(&std::fs::read(dir.join("config.json")).expect("config.json"))
            .unwrap();
    let mt = v["model_type"].as_str().unwrap_or("");
    if matches!(mt, "gemma3" | "gemma3_text") {
        return cfg_gemma3(&v);
    }
    if matches!(mt, "inkling2_loop" | "inkling2_loop_text") {
        panic!("inkling2_loop has custom emitter; use inkling::run");
    }
    // Gemma-4 multimodal nests everything under `text_config` (prefix
    // "model.language_model."); the text-only "-it-text" re-export is FLAT with
    // model_type "gemma4_text" (prefix "model."). Same weights, two namings.
    if v.get("text_config").is_some() {
        return cfg_gemma(&v, false);
    }
    let mt = v["model_type"].as_str().unwrap_or("");
    if mt == "qwen3_asr" {
        return cfg_qwen3_asr(&v);
    }
    if mt == "gemma4_text" {
        return cfg_gemma(&v, true);
    }
    let arch = match mt {
        "qwen3" => Arch::Qwen3,
        "llama" => Arch::Llama,
        "bert" => Arch::Bert,
        "modernbert" => Arch::ModernBert,
        other => panic!("unsupported model_type {other:?}"),
    };
    if arch == Arch::Bert {
        return cfg_bert(&v);
    }
    if arch == Arch::ModernBert {
        return cfg_modernbert(&v);
    }
    let mut c = cfg_llama_qwen(&v, arch);
    if let Some(packed) = v.get("plow_gguf_matrices") {
        c.gguf = serde_json::from_value(packed.clone()).expect("invalid plow_gguf_matrices");
    }
    // Breeze-style speech LM: prompt rows arrive as host overlay rows, generated frames embed as the
    // sum of their codebook rows (`EmbedFrameBf16` over a zero token table).
    if let Some(f) = v.get("plow_frame_embed") {
        let g = |k: &str| {
            f[k].as_u64()
                .unwrap_or_else(|| panic!("plow_frame_embed.{k}")) as u32
        };
        assert!(
            c.frame.is_none(),
            "plow_frame_embed and fish_s2 are exclusive"
        );
        c.frame = Some(FrameEmbed {
            table: f["table"].as_str().expect("plow_frame_embed.table").into(),
            codebooks: g("codebooks"),
            cb_size: g("codebook_size"),
            lo: g("lo"),
            rows: g("rows"),
            classes: f["classes"].as_u64().map_or(g("rows"), |c| c as u32),
            div: f["div"].as_f64().map_or(1.0, |d| d as f32),
            depth: f.get("depth").map(|d| {
                let u = |k: &str| {
                    d[k].as_u64()
                        .unwrap_or_else(|| panic!("plow_frame_embed.depth.{k}"))
                        as u32
                };
                let x = |k: &str| {
                    d[k].as_f64()
                        .unwrap_or_else(|| panic!("plow_frame_embed.depth.{k}"))
                };
                let s = &d["rope_scaling"];
                let sx = |k: &str| {
                    s[k].as_f64()
                        .unwrap_or_else(|| panic!("depth.rope_scaling.{k}"))
                };
                let flag = |k: &str| d[k].as_bool().unwrap_or(false);
                let rope_scale = if s.is_null() {
                    RopeScale::None
                } else {
                    assert_eq!(
                        s["rope_type"], "llama3",
                        "plow_frame_embed.depth.rope_scaling"
                    );
                    RopeScale::Llama3 {
                        factor: sx("factor"),
                        low: sx("low_freq_factor"),
                        high: sx("high_freq_factor"),
                        orig: sx("original_max_position_embeddings"),
                    }
                };
                FishDepth {
                    layers: u("layers"),
                    hidden: u("hidden"),
                    heads: u("heads"),
                    kv_heads: u("kv_heads"),
                    head_dim: u("head_dim"),
                    inter: u("intermediate"),
                    eps: x("eps") as f32,
                    theta: x("rope_theta") as f32,
                    positions: u("positions"),
                    breeze: true,
                    rope_scale,
                    maya2: None,
                    prefix: f["prefix"].as_str().unwrap_or("breeze.depth").into(),
                    qk_norm: flag("qk_norm"),
                    proj_bias: flag("proj_bias"),
                    min_frames: d["min_frames"].as_u64().unwrap_or(0) as u32,
                    bf16_logits: flag("bf16_logits"),
                }
            }),
            decode_only: false,
            norm: None,
        });
        // Breeze's prompt rows are encoder overlay rows; Qwen3-TTS's embed from their codes (none).
        c.encoder_overlay_rows = f["overlay_rows"].as_u64().unwrap_or(0) as u32;
    }
    if let Some(t3) = v.get("chatterbox_t3") {
        c.encoder_overlay_rows = t3["overlay_rows"]
            .as_u64()
            .expect("chatterbox_t3.overlay_rows") as u32;
        c.speech_pos_rows = t3["speech_pos_rows"]
            .as_u64()
            .expect("chatterbox_t3.speech_pos_rows") as u32;
        assert!(c.encoder_overlay_rows > 0 && c.speech_pos_rows > 0);
        for (k, v) in t3.as_object().expect("chatterbox_t3 object") {
            if let Some(n) = v.as_u64() {
                c.speech_params.push((k.clone(), n));
            } else if let Some(f) = v.as_f64() {
                c.speech_params
                    .push((format!("{k}_f32"), u64::from((f as f32).to_bits())));
            }
        }
    }
    c
}

fn cfg_qwen3_asr(v: &Value) -> Cfg {
    let mut text = v["thinker_config"]["text_config"].clone();
    assert_eq!(
        text["model_type"], "qwen3",
        "ASR requires a Qwen3 text decoder"
    );
    assert_eq!(text["rope_scaling"]["rope_type"], "default");
    assert_eq!(
        text["rope_scaling"]["mrope_section"],
        serde_json::json!([24, 20, 20])
    );
    assert_eq!(text["head_dim"], 128);
    assert_eq!(text["hidden_act"], "silu");
    assert_eq!(text["attention_bias"], false);
    // ASR positions are identical on all three MRoPE axes.
    text["rope_scaling"] = Value::Null;
    let mut cfg = cfg_llama_qwen(&text, Arch::Qwen3);
    cfg.prefix = "thinker.model.".into();
    let audio = &v["thinker_config"]["audio_config"];
    assert_eq!(
        audio["output_dim"].as_u64(),
        Some(u64::from(cfg.hidden)),
        "ASR encoder output must match decoder hidden size"
    );
    cfg.encoder_overlay_rows = audio["max_source_positions"]
        .as_u64()
        .expect("ASR audio max_source_positions missing") as u32;
    assert!(cfg.encoder_overlay_rows > 0);
    cfg
}

/// The original Gemma-4 config parse, verbatim — do not regress it. `flat` selects
/// the text-only re-export (fields at the root, "model." prefix) vs the multimodal
/// checkpoint (fields under `text_config`, "model.language_model." prefix).
fn cfg_gemma(v: &Value, flat: bool) -> Cfg {
    let t = if flat { v } else { &v["text_config"] };
    let g = |k: &str| t[k].as_u64().unwrap() as u32;
    let lt: Vec<bool> = t["layer_types"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap() == "full_attention")
        .collect();
    let rp = &t["rope_parameters"];
    let c = Cfg {
        arch: Arch::Gemma4,
        hidden: g("hidden_size"),
        inter: g("intermediate_size"),
        layers: g("num_hidden_layers"),
        heads: g("num_attention_heads"),
        hd_slide: g("head_dim"),
        hd_full: g("global_head_dim"),
        kvh_slide: g("num_key_value_heads"),
        // Nullable: the E-series ships `num_global_key_value_heads: null` and reuses the
        // sliding count. `g()` would panic on the None; fall back the way
        // hf_config::synth_gemma already does, so an unsupported checkpoint reaches the
        // coverage gate and gets a diagnosis instead of an `Option::unwrap` backtrace.
        kvh_full: t["num_global_key_value_heads"]
            .as_u64()
            .map(|x| x as u32)
            .unwrap_or_else(|| g("num_key_value_heads")),
        window: g("sliding_window"),
        eps: t["rms_norm_eps"].as_f64().unwrap() as f32,
        vocab: g("vocab_size"),
        softcap: t["final_logit_softcapping"].as_f64().unwrap() as f32,
        theta_slide: rp["sliding_attention"]["rope_theta"].as_f64().unwrap(),
        theta_full: rp["full_attention"]["rope_theta"].as_f64().unwrap(),
        rope_frac_full: rp["full_attention"]["partial_rotary_factor"]
            .as_f64()
            .unwrap(),
        is_full: lt,
        rope_scale: RopeScale::None,
        attn_scale: 1.0,
        emb_scale: bf16_round((g("hidden_size") as f32).sqrt()),
        mlp_act: 0,
        has_qk_norm: true,
        has_v_norm: true,
        // 12B/31B share k_proj as V on full layers; the E-series ships `attention_k_eq_v: false`.
        k_eq_v: t["attention_k_eq_v"].as_bool().unwrap_or(true),
        tied: true,
        prefix: if flat {
            "model."
        } else {
            "model.language_model."
        }
        .to_string(),
        encoder_overlay_rows: 0,
        mm_slab_rows: 0,
        gguf: Default::default(),
        mm_pad: 0,
        mm_spans: false,
        speech_pos_rows: 0,
        speech_params: Vec::new(),
        tp: 1,
        // 26B-A4B: enable_moe_block=true, num_experts=128, top_k_experts=8, moe_inter=704.
        // 12B/31B: field absent -> dense-only (moe=false).
        moe: t["enable_moe_block"].as_bool().unwrap_or(false),
        n_exp: t["num_experts"].as_u64().unwrap_or(0) as u32,
        top_k: t["top_k_experts"].as_u64().unwrap_or(0) as u32,
        moe_inter: t["moe_intermediate_size"].as_u64().unwrap_or(0) as u32,
        ple: t["hidden_size_per_layer_input"].as_u64().unwrap_or(0) as u32,
        kv_shared: t["num_kv_shared_layers"].as_u64().unwrap_or(0) as u32,
        double_wide_mlp: t["use_double_wide_mlp"].as_bool().unwrap_or(false),
        head_rows: 0,
        encoder: false,
        frame: None,
    };
    if c.moe {
        crate::require_moe_topk(c.top_k, "gemma4 (enable_moe_block)");
    }
    assert!(
        c.kv_shared < c.layers,
        "gemma4: num_kv_shared_layers {} must be below num_hidden_layers {}",
        c.kv_shared,
        c.layers
    );
    for l in 0..c.layers as usize {
        let _ = c.kv_source(l); // every shared layer must have an earlier layer of its type
    }
    c
}

fn cfg_gemma3(v: &Value) -> Cfg {
    let nested = v.get("text_config").is_some();
    let t = if nested { &v["text_config"] } else { v };
    let g = |k: &str| {
        t[k].as_u64()
            .unwrap_or_else(|| panic!("gemma3: missing {k}")) as u32
    };
    let layers = g("num_hidden_layers");
    let pattern = g("sliding_window_pattern");
    assert!(
        pattern > 0,
        "gemma3: sliding_window_pattern must be positive"
    );
    assert!(
        !t["attention_bias"].as_bool().unwrap_or(false),
        "gemma3: attention bias unsupported"
    );
    assert_eq!(t["hidden_activation"].as_str(), Some("gelu_pytorch_tanh"));
    assert!(
        t["attn_logit_softcapping"].is_null(),
        "gemma3: attention softcap unsupported"
    );
    let rs = &t["rope_scaling"];
    let rope_scale = if rs.is_null() {
        RopeScale::None
    } else {
        assert_eq!(
            rs["rope_type"].as_str(),
            Some("linear"),
            "gemma3: unsupported RoPE scaling"
        );
        let factor = rs["factor"].as_f64().expect("gemma3: rope_scaling.factor");
        assert!(
            factor.is_finite() && factor > 0.0,
            "gemma3: invalid RoPE factor"
        );
        RopeScale::Linear { factor }
    };
    Cfg {
        arch: Arch::Gemma3,
        hidden: g("hidden_size"),
        inter: g("intermediate_size"),
        layers,
        heads: g("num_attention_heads"),
        hd_slide: g("head_dim"),
        hd_full: g("head_dim"),
        kvh_slide: g("num_key_value_heads"),
        kvh_full: g("num_key_value_heads"),
        window: g("sliding_window"),
        eps: t["rms_norm_eps"].as_f64().expect("gemma3: rms_norm_eps") as f32,
        vocab: g("vocab_size"),
        softcap: t["final_logit_softcapping"].as_f64().unwrap_or(0.0) as f32,
        is_full: (0..layers).map(|l| (l + 1) % pattern == 0).collect(),
        theta_slide: t["rope_local_base_freq"]
            .as_f64()
            .expect("gemma3: rope_local_base_freq"),
        theta_full: t["rope_theta"].as_f64().expect("gemma3: rope_theta"),
        rope_frac_full: 1.0,
        rope_scale,
        encoder_overlay_rows: 0,
        mm_slab_rows: 0,
        gguf: Default::default(),
        mm_pad: 0,
        mm_spans: false,
        speech_pos_rows: 0,
        speech_params: Vec::new(),
        attn_scale: (t["query_pre_attn_scalar"]
            .as_f64()
            .expect("gemma3: query_pre_attn_scalar") as f32)
            .sqrt()
            .recip(),
        emb_scale: bf16_round((g("hidden_size") as f32).sqrt()),
        mlp_act: 0,
        has_qk_norm: true,
        has_v_norm: false,
        k_eq_v: false,
        tied: t["tie_word_embeddings"]
            .as_bool()
            .or_else(|| v["tie_word_embeddings"].as_bool())
            .unwrap_or(true),
        prefix: if nested {
            "language_model.model."
        } else {
            "model."
        }
        .into(),
        tp: 1,
        moe: false,
        n_exp: 0,
        top_k: 0,
        moe_inter: 0,
        ple: 0,
        kv_shared: 0,
        double_wide_mlp: false,
        head_rows: v["plow_head_rows"].as_u64().map_or(0, |r| r as u32),
        encoder: v["plow_encoder"].as_bool().unwrap_or(false),
        frame: None,
    }
}

/// Llama-3.1 / Qwen3: flat config, all-global attention, simple pre-norm, SwiGLU.
fn cfg_llama_qwen(v: &Value, arch: Arch) -> Cfg {
    let g = |k: &str| v[k].as_u64().unwrap() as u32;
    let hidden = g("hidden_size");
    let heads = g("num_attention_heads");
    // Qwen carries head_dim explicitly (and it is NOT hidden/heads: 2560/32 != 128); Llama omits
    // it, so it is hidden/heads = 128.
    let hd = v["head_dim"]
        .as_u64()
        .map(|x| x as u32)
        .unwrap_or(hidden / heads);
    let layers = g("num_hidden_layers");
    let theta = v["rope_theta"].as_f64().unwrap();
    // llama3 rope scaling (Llama-3.1); Qwen has rope_scaling: null.
    let rope_scale = match v.get("rope_scaling").and_then(|r| r.as_object()) {
        Some(r) if r.get("rope_type").and_then(|x| x.as_str()) == Some("llama3") => {
            RopeScale::Llama3 {
                factor: r["factor"].as_f64().unwrap(),
                low: r["low_freq_factor"].as_f64().unwrap(),
                high: r["high_freq_factor"].as_f64().unwrap(),
                orig: r["original_max_position_embeddings"].as_f64().unwrap(),
            }
        }
        // A rope_type we do not implement must be a HARD FAILURE. Falling through
        // to RopeScale::None here compiles silently-wrong rope tables, which
        // produce fluent-but-wrong text with no crash and no numeric gate that
        // catches it. Both gemma-4-12B and gemma-4-31B hit this arm.
        Some(r) => {
            let ty = r
                .get("rope_type")
                .and_then(|x| x.as_str())
                .unwrap_or("<missing>");
            panic!(
                "unsupported rope_type {ty:?} in rope_scaling: this compiler implements \
                 only \"llama3\". Compiling it as unscaled would emit wrong rope tables \
                 and produce fluent-but-wrong output. Add a RopeScale arm for {ty:?}."
            );
        }
        None => RopeScale::None,
    };
    Cfg {
        arch,
        hidden,
        inter: g("intermediate_size"),
        layers,
        heads,
        hd_slide: hd,
        hd_full: hd,
        kvh_slide: g("num_key_value_heads"),
        kvh_full: g("num_key_value_heads"),
        window: 0, // all-global: no sliding window
        eps: v["rms_norm_eps"].as_f64().unwrap() as f32,
        vocab: g("vocab_size"),
        softcap: 0.0, // no final-logit softcapping
        is_full: vec![true; layers as usize],
        theta_slide: theta,
        theta_full: theta,
        rope_frac_full: 1.0, // full rotary
        rope_scale,
        attn_scale: 1.0 / (hd as f32).sqrt(),
        emb_scale: 1.0, // no embedding scaling
        mlp_act: 1,     // SwiGLU (silu)
        has_qk_norm: arch == Arch::Qwen3,
        has_v_norm: false,
        k_eq_v: false,
        tied: v["tie_word_embeddings"].as_bool().unwrap_or(false),
        prefix: "model.".to_string(),
        // Maya 2: host rows at its `<|audio|>` sentinels (a cloned speaker's anchor).
        encoder_overlay_rows: v["maya2"]["overlay_rows"].as_u64().unwrap_or(0) as u32,
        mm_slab_rows: 0,
        gguf: Default::default(),
        mm_pad: 0,
        mm_spans: false,
        speech_pos_rows: 0,
        speech_params: Vec::new(),
        tp: 1,
        moe: false, // Llama/Qwen3 dense here
        n_exp: 0,
        top_k: 0,
        moe_inter: 0,
        ple: 0,
        kv_shared: 0,
        double_wide_mlp: false,
        head_rows: v["plow_head_rows"].as_u64().map_or(0, |r| r as u32),
        encoder: false,
        frame: v
            .get("fish_s2")
            .map(|f| {
                let g = |k: &str| f[k].as_u64().unwrap_or_else(|| panic!("fish_s2.{k}")) as u32;
                FrameEmbed {
                    table: "fish.codebook_embed.weight".into(),
                    codebooks: g("codebooks"),
                    cb_size: g("codebook_size"),
                    lo: g("semantic_base"),
                    rows: g("semantic_tokens"),
                    classes: g("semantic_tokens"),
                    div: (1.0 / f["frame_scale"].as_f64().expect("fish_s2.frame_scale")) as f32,
                    depth: Some({
                        let d = &f["depth"];
                        let u = |k: &str| {
                            d[k].as_u64().unwrap_or_else(|| panic!("fish_s2.depth.{k}")) as u32
                        };
                        let x = |k: &str| {
                            d[k].as_f64().unwrap_or_else(|| panic!("fish_s2.depth.{k}")) as f32
                        };
                        assert!(d["qk_norm"] != true, "fish_s2.depth.qk_norm is unsupported");
                        FishDepth {
                            layers: u("layers"),
                            hidden: u("hidden"),
                            heads: u("heads"),
                            kv_heads: u("kv_heads"),
                            head_dim: u("head_dim"),
                            inter: u("intermediate"),
                            eps: x("eps"),
                            theta: x("rope_theta"),
                            positions: u("positions"),
                            breeze: false,
                            rope_scale: RopeScale::None,
                            maya2: None,
                            prefix: "fish.depth".into(),
                            qk_norm: false,
                            proj_bias: false,
                            min_frames: 0,
                            bf16_logits: false,
                        }
                    }),
                    decode_only: false,
                    norm: None,
                }
            })
            .or_else(|| v.get("maya2").map(maya2_frame)),
    }
}

/// Maya 2 Native (`scripts/tts/maya2_prep.py`): decode rows embed the previous frame's 32 codes, RMS-
/// normalised; the depth stage is DepthV2.
fn maya2_frame(f: &Value) -> FrameEmbed {
    let g = |k: &str| f[k].as_u64().unwrap_or_else(|| panic!("maya2.{k}")) as u32;
    let d = &f["depth"];
    let u = |k: &str| d[k].as_u64().unwrap_or_else(|| panic!("maya2.depth.{k}")) as u32;
    let levels = u("levels");
    let group_of_level: Vec<u32> = d["group_of_level"]
        .as_array()
        .expect("maya2.depth.group_of_level")
        .iter()
        .map(|x| x.as_u64().expect("maya2.depth.group_of_level") as u32)
        .collect();
    assert_eq!(
        group_of_level.len() as u32,
        levels,
        "maya2.depth.group_of_level"
    );
    assert_eq!(
        levels + 1,
        g("codebooks"),
        "maya2: one depth level per codebook after cb0"
    );
    FrameEmbed {
        table: "maya2.codebook_embed.weight".into(),
        codebooks: g("codebooks"),
        cb_size: g("codebook_size"),
        lo: g("frame_token_lo"),
        rows: g("codebook_size"),
        classes: g("codebook_size"),
        div: (1.0 / f["frame_scale"].as_f64().expect("maya2.frame_scale")) as f32,
        depth: Some(FishDepth {
            layers: u("layers"),
            hidden: u("hidden"),
            heads: u("heads"),
            kv_heads: u("heads"),
            head_dim: u("head_dim"),
            inter: u("intermediate"),
            eps: d["eps"].as_f64().expect("maya2.depth.eps") as f32,
            theta: 0.0,
            positions: levels + 1,
            breeze: false,
            rope_scale: RopeScale::None,
            prefix: "maya2.depth".into(),
            qk_norm: false,
            proj_bias: false,
            min_frames: 0,
            bf16_logits: false,
            maya2: Some(Maya2Depth {
                levels,
                groups: u("groups"),
                group_of_level,
                temperature: f["sampling"]["depth_temperature"]
                    .as_f64()
                    .expect("maya2.sampling.depth_temperature") as f32,
                top_k: f["sampling"]["depth_top_k"]
                    .as_u64()
                    .expect("maya2.sampling.depth_top_k") as u32,
            }),
        }),
        decode_only: true,
        norm: Some((
            "maya2.frame_norm.weight".into(),
            f["frame_norm_eps"].as_f64().expect("maya2.frame_norm_eps") as f32,
        )),
    }
}

fn cfg_bert(v: &Value) -> Cfg {
    let g = |k: &str| v[k].as_u64().unwrap() as u32;
    let hidden = g("hidden_size");
    let heads = g("num_attention_heads");
    let hd = v["head_dim"]
        .as_u64()
        .map(|x| x as u32)
        .unwrap_or(hidden / heads);
    let layers = g("num_hidden_layers");
    let eps = v["layer_norm_eps"].as_f64().unwrap_or(1e-12) as f32;
    let vocab = g("vocab_size");
    let inter = g("intermediate_size");
    Cfg {
        arch: Arch::Bert,
        hidden,
        inter,
        layers,
        heads,
        hd_slide: hd,
        hd_full: hd,
        kvh_slide: heads,
        kvh_full: heads,
        window: 0,
        eps,
        vocab,
        softcap: 0.0,
        is_full: vec![true; layers as usize],
        theta_slide: 10000.0,
        theta_full: 10000.0,
        rope_frac_full: 0.0,
        rope_scale: RopeScale::None,
        attn_scale: 1.0 / (hd as f32).sqrt(),
        emb_scale: 1.0,
        mlp_act: 0,
        has_qk_norm: false,
        has_v_norm: false,
        k_eq_v: false,
        tied: v["tie_word_embeddings"].as_bool().unwrap_or(true),
        prefix: if v.get("bert").is_some() {
            "bert.".into()
        } else {
            "model.".into()
        },
        encoder_overlay_rows: 0,
        mm_slab_rows: 0,
        gguf: Default::default(),
        mm_pad: 0,
        mm_spans: false,
        speech_pos_rows: 0,
        speech_params: Vec::new(),
        tp: 1,
        moe: false,
        n_exp: 0,
        top_k: 0,
        moe_inter: 0,
        ple: 0,
        kv_shared: 0,
        double_wide_mlp: false,
        head_rows: 0,
        encoder: false,
        frame: None,
    }
}

fn cfg_modernbert(v: &Value) -> Cfg {
    let g = |k: &str| v[k].as_u64().unwrap() as u32;
    let hidden = g("hidden_size");
    let heads = g("num_attention_heads");
    let hd = v["head_dim"]
        .as_u64()
        .map(|x| x as u32)
        .unwrap_or(hidden / heads);
    let layers = g("num_hidden_layers");
    let kvh = v["num_key_value_heads"]
        .as_u64()
        .map(|x| x as u32)
        .unwrap_or(heads);
    let eps = v["norm_eps"]
        .as_f64()
        .or_else(|| v["layer_norm_eps"].as_f64())
        .unwrap_or(1e-5) as f32;
    let vocab = g("vocab_size");
    let inter = g("intermediate_size");
    let window = v["sliding_window"]
        .as_u64()
        .map(|x| x as u32)
        .unwrap_or(128);
    let theta = v["global_rope_theta"]
        .as_f64()
        .or_else(|| v["rope_theta"].as_f64())
        .unwrap_or(160000.0);
    let is_full: Vec<bool> = (0..layers).map(|l| (l + 1) % 3 == 0).collect();
    Cfg {
        arch: Arch::ModernBert,
        hidden,
        inter,
        layers,
        heads,
        hd_slide: hd,
        hd_full: hd,
        kvh_slide: kvh,
        kvh_full: kvh,
        window,
        eps,
        vocab,
        softcap: 0.0,
        is_full,
        theta_slide: theta,
        theta_full: theta,
        rope_frac_full: 1.0,
        rope_scale: RopeScale::None,
        attn_scale: 1.0 / (hd as f32).sqrt(),
        emb_scale: 1.0,
        mlp_act: 0,
        has_qk_norm: false,
        has_v_norm: false,
        k_eq_v: false,
        tied: v["tie_word_embeddings"].as_bool().unwrap_or(true),
        prefix: "model.".to_string(),
        encoder_overlay_rows: 0,
        mm_slab_rows: 0,
        gguf: Default::default(),
        mm_pad: 0,
        mm_spans: false,
        speech_pos_rows: 0,
        speech_params: Vec::new(),
        tp: 1,
        moe: false,
        n_exp: 0,
        top_k: 0,
        moe_inter: 0,
        ple: 0,
        kv_shared: 0,
        double_wide_mlp: false,
        head_rows: 0,
        encoder: false,
        frame: None,
    }
}

pub(crate) fn bf16_round(f: f32) -> f32 {
    let u = f.to_bits();
    let r = u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1);
    f32::from_bits(r & 0xffff_0000)
}

#[cfg(test)]
mod gemma3_tests {
    use super::*;
    use serde_json::json;

    fn text_config() -> Value {
        json!({
            "model_type": "gemma3_text", "hidden_size": 3840,
            "intermediate_size": 15360, "num_hidden_layers": 48,
            "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 256,
            "sliding_window": 1024, "sliding_window_pattern": 6,
            "rms_norm_eps": 1e-6, "vocab_size": 262208,
            "hidden_activation": "gelu_pytorch_tanh", "query_pre_attn_scalar": 256,
            "rope_local_base_freq": 10000.0, "rope_theta": 1000000.0,
            "rope_scaling": {"rope_type": "linear", "factor": 8.0}
        })
    }

    #[test]
    fn gemma3_preserves_attention_geometry_and_norm_topology() {
        let c = cfg_gemma3(&json!({"model_type": "gemma3", "text_config": text_config()}));
        assert_eq!(c.arch, Arch::Gemma3);
        assert!(c.arch.is_gemma() && c.has_qk_norm && c.tied);
        assert!(!c.has_v_norm && !c.k_eq_v && !c.moe);
        assert_eq!(
            (c.hd_slide, c.hd_full, c.kvh_slide, c.kvh_full),
            (256, 256, 8, 8)
        );
        assert_eq!(c.is_full.iter().filter(|&&x| x).count(), 8);
        assert_eq!(&c.is_full[..6], &[false, false, false, false, false, true]);
        assert_eq!(c.attn_scale, 1.0 / 16.0);
        assert_eq!(c.softcap, 0.0);
        assert_eq!(c.rope_scale, RopeScale::Linear { factor: 8.0 });
        assert_eq!((c.theta_slide, c.theta_full), (10000.0, 1000000.0));
        assert_eq!(c.prefix, "language_model.model.");
        assert_eq!(cfg_gemma3(&text_config()).prefix, "model.");
    }

    #[test]
    #[should_panic(expected = "unsupported RoPE scaling")]
    fn gemma3_refuses_unknown_rope_scaling() {
        let mut t = text_config();
        t["rope_scaling"]["rope_type"] = json!("dynamic");
        cfg_gemma3(&t);
    }
}

#[cfg(test)]
mod asr_tests {
    use super::*;

    fn config() -> Value {
        serde_json::json!({"thinker_config":{
          "audio_config":{"output_dim":2048,"max_source_positions":1500},
          "text_config":{
            "model_type":"qwen3","hidden_size":2048,"intermediate_size":6144,
            "num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,
            "head_dim":128,"vocab_size":151936,"rms_norm_eps":0.000001,
            "rope_theta":1000000,"tie_word_embeddings":true,"hidden_act":"silu",
            "attention_bias":false,"rope_scaling":{"rope_type":"default","mrope_section":[24,20,20]}
        }}})
    }

    #[test]
    fn qwen3_asr_uses_nested_decoder_and_tied_head() {
        let c = cfg_qwen3_asr(&config());
        assert_eq!(
            (c.hidden, c.layers, c.hd_full, c.kvh_full),
            (2048, 28, 128, 8)
        );
        assert_eq!(c.prefix, "thinker.model.");
        assert_eq!(c.encoder_overlay_rows, 1500);
        assert!(c.tied);
        assert!(matches!(c.rope_scale, RopeScale::None));
    }

    #[test]
    #[should_panic]
    fn qwen3_asr_rejects_unimplemented_rope() {
        let mut v = config();
        v["thinker_config"]["text_config"]["rope_scaling"]["rope_type"] = "yarn".into();
        cfg_qwen3_asr(&v);
    }
}

#[cfg(test)]
mod bert_tests {
    use super::*;

    #[test]
    fn test_cfg_bert_structure() {
        let v = serde_json::json!({
            "model_type": "bert",
            "hidden_size": 768,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "intermediate_size": 3072,
            "layer_norm_eps": 1e-12,
            "vocab_size": 30522,
            "tie_word_embeddings": true
        });
        let c = cfg_bert(&v);
        assert_eq!(c.arch, Arch::Bert);
        assert_eq!(c.hidden, 768);
        assert_eq!(c.layers, 12);
        assert_eq!(c.heads, 12);
        assert_eq!(c.hd_full, 64);
        assert_eq!(c.kvh_full, 12);
        assert_eq!(c.mlp_act, 0);
        assert!(c.is_full.iter().all(|&f| f));
    }

    #[test]
    fn test_cfg_modernbert_structure() {
        let v = serde_json::json!({
            "model_type": "modernbert",
            "hidden_size": 768,
            "num_hidden_layers": 22,
            "num_attention_heads": 12,
            "intermediate_size": 1152,
            "norm_eps": 1e-5,
            "vocab_size": 50368,
            "sliding_window": 128,
            "global_rope_theta": 160000.0,
            "tie_word_embeddings": true
        });
        let c = cfg_modernbert(&v);
        assert_eq!(c.arch, Arch::ModernBert);
        assert_eq!(c.hidden, 768);
        assert_eq!(c.layers, 22);
        assert_eq!(c.heads, 12);
        assert_eq!(c.hd_full, 64);
        assert_eq!(c.window, 128);
        assert_eq!(c.theta_full, 160000.0);
    }
}
