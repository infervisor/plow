//! HuggingFace `config.json` parsing and architecture detection.
//!
//! Configs are parsed leniently: we read into `serde_json::Value`, detect the
//! architecture from `model_type` / `architectures`, descend into the relevant
//! sub-config (`text_config` / `vision_config`) for multimodal checkpoints, and
//! then deserialize into a typed per-architecture struct. Unknown fields are
//! ignored and missing fields fall back to architecture defaults.

mod canary;
mod conformer_asr;
mod deepseek;
mod deepseek_v4;
mod deepseek_v41;
mod fish_dac;
mod flux;
mod gemma;
mod gemma4_multimodal;
mod glm;
mod glm5_next;
mod kimi;
mod kimi_k3;
mod llama;
mod muse_spark;
mod qwen3;
mod qwen3_5;
mod qwen3_asr;
mod qwen4;
mod qwen_image_dit;
mod qwen_image_vae;
mod qwen_vl;
mod s3gen;
mod siglip;
mod silero_vad;
mod snac;
mod voxcpm2;
mod voxcpm_audiovae;

pub use canary::{CanaryConfig, CanaryDecoderConfig, CanaryEncoderConfig};
pub use conformer_asr::{ConformerAsrConfig, ConformerEncoderConfig};
pub use deepseek::DeepSeekConfig;
pub use deepseek_v4::{
    DeepSeekV4Config, DeepSeekV4QuantizationConfig, DeepSeekV4RopeScaling, V4Attn, MXFP4_GROUP,
};
pub use deepseek_v41::{
    DeepSeekV41Config, DeepSeekV41QuantizationConfig, DeepSeekV41RopeScaling, V41Attn,
    V41_MXFP4_GROUP,
};
pub use fish_dac::{FishDacBlock, FishDacConfig, FishDacDecoder};
pub use flux::FluxConfig;
pub use gemma::{GemmaConfig, RopeParameters, RopeSpec};
pub use gemma4_multimodal::{Gemma4MultimodalConfig, MmProjectorConfig};
pub use glm::GlmConfig;
pub use glm5_next::{
    Glm5NextConfig, Glm5NextLayer, Glm5NextLinearAttnConfig, Glm5NextQuantizationConfig,
    Glm5NextTextConfig,
};
pub use kimi::KimiConfig;
pub use kimi_k3::{K3Layer, KimiK3Config, KimiK3TextConfig, LinearAttnConfig};
pub use llama::LlamaConfig;
pub use muse_spark::{
    MuseSparkConfig, MuseSparkQuantizationConfig, MuseSparkRopeParameters, MUSE_SPARK_MXFP4_GROUP,
    MUSE_SPARK_RESIDUAL_GATE_EPS,
};
pub use qwen3::Qwen3Config;
pub use qwen3_5::Qwen35Config;
pub use qwen3_asr::{Qwen3AsrConfig, Qwen3AudioConfig};
pub use qwen4::Qwen4Config;
pub use qwen_image_dit::QwenImageDitConfig;
pub use qwen_image_vae::QwenImageVaeConfig;
pub use qwen_vl::QwenVlVisionConfig;
pub use s3gen::S3GenConfig;
pub use siglip::SiglipConfig;
pub use silero_vad::SileroVadConfig;
pub use snac::{SnacBlock, SnacConfig};
pub use voxcpm2::{VoxCpm2Config, VoxCpmTransformerConfig};
pub use voxcpm_audiovae::{VoxCpmAudioVaeConfig, VoxCpmVaeBlock};

use crate::DType;

#[derive(thiserror::Error, Debug)]
pub enum ConfigError {
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("could not determine architecture (no recognized model_type/architectures)")]
    UnknownArch,
    #[error("unsupported architecture: {0}")]
    Unsupported(String),
}

/// Parsed, typed model configuration, tagged by family.
#[derive(Debug, Clone)]
pub enum ModelConfig {
    Gemma(GemmaConfig),
    /// Gemma 4 multimodal: SigLIP vision encoder + projector + text decoder.
    Gemma4Multimodal(Gemma4MultimodalConfig),
    /// GLM-5 MoE-DSA: MLA + MoE + Dense-Sparse Attention.
    Glm(GlmConfig),
    /// Kimi K2 (Moonshot): MLA + MoE.
    Kimi(KimiConfig),
    /// Kimi K3 (Moonshot): hybrid MLA/KDA + AttnRes block residual + latent MoE.
    KimiK3(KimiK3Config),
    Llama(LlamaConfig),
    /// Muse Spark (Meta): sliding/NoPE-full GQA with output gating, gated
    /// residuals, pooled 256-expert MoE. TEXT tower only (vLLM
    /// `--language-model-only`); vision/audio towers are not modeled.
    MuseSpark(MuseSparkConfig),
    /// Qwen3 / Qwen2.5: GQA + SwiGLU (dense).
    Qwen3(Qwen3Config),
    /// Qwen3-ASR: Audio encoder (2D conv + transformer) + Qwen3 thinker text decoder.
    Qwen3Asr(Qwen3AsrConfig),
    /// Qwen3.5/Qwen3.8 hybrid full-attention + gated-delta text decoder.
    Qwen35(Qwen35Config),
    Qwen4(Qwen4Config),
    DeepSeek(DeepSeekConfig),
    /// DeepSeek-V4-Flash: CSA/indexed hybrid attention, mHC residuals, MQA at a
    /// 512-wide latent, a grouped output LoRA, MXFP4 routed experts beside
    /// block-FP8 projections, and an attached DSpark speculative module.
    DeepSeekV4(DeepSeekV4Config),
    /// DeepSeek-V4.1-Flash: V4's block under a CED/CSA2 schedule (cross-layer
    /// KV/index sharing, ratio 1/2 compressors), block-32 fp8, engram tables.
    DeepSeekV41(DeepSeekV41Config),
    /// GLM-5.3-Flash: hybrid KDA / NoPE sparse-MLA, mHC residuals, pooled
    /// indexer, clamped-SwiGLU MoE. Served by the devblob emitter, not nn-graph.
    Glm5Next(Glm5NextConfig),
    Siglip(SiglipConfig),
    QwenVl(QwenVlVisionConfig),
    QwenImageDit(QwenImageDitConfig),
    /// FLUX.1 DiT (`FluxTransformer2DModel`).
    Flux(FluxConfig),
    QwenImageVae(QwenImageVaeConfig),
    /// SNAC audio-codec decoder (`scripts/tts/snac_export.py`).
    Snac(SnacConfig),
    /// Chatterbox S3Gen: token encoder, CFM estimator and HiFT vocoder
    /// (`scripts/tts/s3gen_export.py`).
    S3Gen(S3GenConfig),
    /// Fish DAC / Qwen3-TTS 12Hz / Breeze 12Hz / Mimi audio codec decoders.
    FishDac(FishDacConfig),
    /// VoxCPM2 AudioVAE V2 48 kHz decoder.
    VoxCpmAudioVae(VoxCpmAudioVaeConfig),
    /// VoxCPM2 native speech LM (base_lm + residual_lm + LocEnc + LocDiT).
    VoxCpm2(VoxCpm2Config),
    /// FastConformer / Nemotron 3.5 streaming ASR encoder.
    ConformerAsr(ConformerAsrConfig),
    /// Canary / Indic-Transcribe-Flex FastConformer encoder + Transformer decoder.
    Canary(CanaryConfig),
    /// Silero VAD v5 16 kHz voice activity detector.
    SileroVad(SileroVadConfig),
}

impl ModelConfig {
    pub fn from_json(s: &str) -> Result<ModelConfig, ConfigError> {
        let v: serde_json::Value = serde_json::from_str(s)?;

        // Diffusers component configs identify by `_class_name`, not model_type.
        if let Some(cls) = v.get("_class_name").and_then(|c| c.as_str()) {
            match cls {
                "QwenImageTransformer2DModel" => {
                    return Ok(ModelConfig::QwenImageDit(serde_json::from_value(v)?))
                }
                "FluxTransformer2DModel" => {
                    return Ok(ModelConfig::Flux(serde_json::from_value(v)?))
                }
                "AutoencoderKLQwenImage" => {
                    return Ok(ModelConfig::QwenImageVae(serde_json::from_value(v)?))
                }
                _ => {}
            }
        }

        // Qwen3-ASR / Audio-LM nested under thinker_config.
        if let Some(thinker) = v.get("thinker_config") {
            let acfg = thinker.get("audio_config").cloned().unwrap_or_default();
            let tcfg = thinker.get("text_config").cloned().unwrap_or_default();
            let asr_cfg = Qwen3AsrConfig {
                audio_config: serde_json::from_value(acfg)?,
                text_config: serde_json::from_value(tcfg)?,
            };
            return Ok(ModelConfig::Qwen3Asr(asr_cfg));
        }

        // Speech LM with frame embeddings (Fish / Breeze / Maya2).
        if v.get("plow_frame_embed").is_some()
            || v.get("fish_s2").is_some()
            || v.get("maya2").is_some()
        {
            let arch = model_type(&v).unwrap_or_default();
            if arch == "llama" {
                return Ok(ModelConfig::Llama(serde_json::from_value(v)?));
            } else {
                return Ok(ModelConfig::Qwen3(serde_json::from_value(v)?));
            }
        }

        // FastConformer / Nemotron 3.5 / Cohere Transcribe ASR checkpoints may declare
        // `architectures` without a recognized `model_type`.
        if v.get("architectures")
            .and_then(|a| a.as_array())
            .is_some_and(|arr| {
                arr.iter().any(|s| {
                    s.as_str().is_some_and(|name| {
                        (name.contains("Nemotron") && name.contains("Asr"))
                            || name.contains("CohereAsr")
                    })
                })
            })
        {
            return if v.get("encoder_config").is_some() {
                Ok(ModelConfig::ConformerAsr(serde_json::from_value(v)?))
            } else {
                Ok(ModelConfig::ConformerAsr(ConformerAsrConfig {
                    encoder_config: serde_json::from_value(v)?,
                }))
            };
        }

        let mt = model_type(&v).ok_or(ConfigError::UnknownArch)?;
        match mt.as_str() {
            // Only Gemma 3/4 are supported (the 4-norm residual block layout).
            // Gemma 1/2 have a different 2-norm layout and are not modeled.
            "gemma" | "gemma2" => Err(ConfigError::Unsupported(format!(
                "{} (only Gemma 3/4 are supported)",
                mt
            ))),
            "gemma3" | "gemma3_text" => {
                // Gemma3 multimodal nests the decoder under `text_config`.
                let sub = sub_config(&v, "text_config");
                reject_unimplemented_gemma_moe(&sub)?;
                Ok(ModelConfig::Gemma(serde_json::from_value(sub)?))
            }
            "gemma4" | "gemma4_text" | "gemma4_unified_text" => {
                if v.get("vision_config").is_some() {
                    return Err(ConfigError::Unsupported(
                        "Gemma 4 vision graph is not implemented; use the text-generation frontend to compile only its language model"
                            .to_string(),
                    ));
                }
                // Text-only Gemma 4 (or already inside a text_config).
                let sub = sub_config(&v, "text_config");
                reject_unimplemented_gemma_moe(&sub)?;
                Ok(ModelConfig::Gemma(serde_json::from_value(sub)?))
            }
            "gemma4_unified" => {
                // Gemma4 multimodal top-level: if vision_config is present,
                // build the full multimodal composite; else text-only.
                reject_unimplemented_gemma_moe(&sub_config(&v, "text_config"))?;
                if v.get("vision_config").is_some() {
                    Err(ConfigError::Unsupported(
                        "Gemma 4 vision graph is not implemented; use the text-generation frontend to compile only its language model"
                            .to_string(),
                    ))
                } else {
                    let sub = sub_config(&v, "text_config");
                    Ok(ModelConfig::Gemma(serde_json::from_value(sub)?))
                }
            }
            "llama" | "mistral" | "codellama" => Ok(ModelConfig::Llama(serde_json::from_value(v)?)),
            "kimi" | "kimi_k2" | "moonshot" => parse_kimi(v),
            // Kimi-K3. Claimed BY NAME rather than falling through to the
            // generic `other` arm — the `architectures` fallback below maps any
            // `KimiLinear*`/`KimiK3*` prefix here, and before this arm existed
            // it landed on `"kimi"`, i.e. K3 silently built as a 61-layer K2.
            "kimi_k3" => Ok(ModelConfig::KimiK3(serde_json::from_value(v)?)),
            // The INNER text tower on its own. Wrapped rather than parsed
            // directly so there is exactly one `KimiK3Config` shape to reason
            // about, and so `vision_config` is unambiguously absent (a bare
            // `kimi_linear` document is the text tower by definition).
            "kimi_linear" => Ok(ModelConfig::KimiK3(KimiK3Config {
                text_config: serde_json::from_value(v)?,
                vision_config: None,
            })),
            "qwen3" | "qwen2_5" => Ok(ModelConfig::Qwen3(serde_json::from_value(v)?)),
            "qwen3_asr" => {
                let thinker = v.get("thinker_config").unwrap_or(&v);
                let acfg = thinker.get("audio_config").cloned().unwrap_or_default();
                let tcfg = thinker.get("text_config").cloned().unwrap_or_default();
                let asr_cfg = Qwen3AsrConfig {
                    audio_config: serde_json::from_value(acfg)?,
                    text_config: serde_json::from_value(tcfg)?,
                };
                Ok(ModelConfig::Qwen3Asr(asr_cfg))
            }
            "qwen2" => {
                if v.get("use_sliding_window")
                    .and_then(serde_json::Value::as_bool)
                    == Some(true)
                {
                    return Err(ConfigError::Unsupported(
                        "qwen2 sliding-window attention is not implemented".to_string(),
                    ));
                }
                let mut qwen2 = v;
                if let serde_json::Value::Object(fields) = &mut qwen2 {
                    fields.insert("qkv_bias".into(), true.into());
                    fields.insert("use_qk_norm".into(), false.into());
                }
                Ok(ModelConfig::Qwen3(serde_json::from_value(qwen2)?))
            }
            "qwen3_5" => {
                if v.get("vision_config").is_some() {
                    return Err(ConfigError::Unsupported(
                        "qwen3_5 multimodal graph (use the text-generation graph for its language_model)"
                            .to_string(),
                    ));
                }
                let mut sub = sub_config(&v, "text_config");
                if let serde_json::Value::Object(fields) = &mut sub {
                    fields.insert(
                        "_plow_weight_prefix".to_string(),
                        serde_json::Value::String("model.language_model".to_string()),
                    );
                }
                parse_qwen35(sub)
            }
            "qwen3_5_text" => parse_qwen35(v),
            "qwen4_moe" if v.get("vision_config").is_some() => Err(ConfigError::Unsupported(
                "qwen4_moe multimodal graph (use the text-generation graph for its language_model)"
                    .into(),
            )),
            "qwen4_moe" | "qwen4_moe_text" => Ok(ModelConfig::Qwen4(Qwen4Config::parse(&v)?)),
            "deepseek" | "deepseek_v2" | "deepseek_v3" => parse_deepseek(v),
            "deepseek_v4" => parse_deepseek_v4(v),
            "deepseek_v41" => parse_deepseek_v41(sub_config(&v, "text_config")),
            "deepseek_v41_text" => parse_deepseek_v41(v),
            "muse_spark" => {
                let omitted = ["vision_config", "audio_config"]
                    .into_iter()
                    .filter(|k| v.get(*k).is_some_and(|c| !c.is_null()))
                    .map(String::from)
                    .collect();
                parse_muse_spark(sub_config(&v, "text_config"), omitted)
            }
            "muse_spark_text" => parse_muse_spark(v, Vec::new()),
            "muse_glimmer" | "muse_glimmer_text" | "muse_glimmer_vision" => {
                Err(ConfigError::Unsupported(
                    "muse_glimmer (Muse Glimmer text uses alternating sliding/NoPE attention, \
                     qk/output scaling, and post-norms; its ViT-G/14 vision tower and projector \
                     are also not implemented; refusing a generic decoder fallback)"
                        .to_string(),
                ))
            }
            // Claimed BY NAME: the `Glm*` architecture prefix would otherwise
            // hand GLM-5.3-Flash to the glm_moe_dsa MLA builder.
            "glm5_next" => parse_glm5_next(v),
            "glm5_next_text" => parse_glm5_next(wrap_text_config(v)),
            "glm_moe_dsa" | "glm" | "glm4" => {
                let cfg: GlmConfig = serde_json::from_value(v)?;
                cfg.validate()?;
                Ok(ModelConfig::Glm(cfg))
            }
            "minimax_m2" => Err(ConfigError::Unsupported(
                "minimax_m2 (MiniMax-M2 hybrid linear-attention MoE is not implemented; \
                 refusing generic attention/MoE lowering)"
                    .to_string(),
            )),
            "nemotron_h" | "nemotron3" | "nemotron" => Err(ConfigError::Unsupported(format!(
                "{mt} (Nemotron Mamba-2 hybrid is not implemented in the nn-graph packet path; \
                 the devblob backend currently supports only explicit single-block emission)"
            ))),
            "snac" => Ok(ModelConfig::Snac(serde_json::from_value(v)?)),
            "chatterbox_s3gen" | "s3gen" => Ok(ModelConfig::S3Gen(serde_json::from_value(v)?)),
            "fish_dac" | "qwen3_tts_12hz" | "mimi_dac" => {
                Ok(ModelConfig::FishDac(serde_json::from_value(v)?))
            }
            "voxcpm_audiovae_v2" => Ok(ModelConfig::VoxCpmAudioVae(serde_json::from_value(v)?)),
            "voxcpm2" => Ok(ModelConfig::VoxCpm2(serde_json::from_value(v)?)),
            "canary" | "indic_canary" => Ok(ModelConfig::Canary(serde_json::from_value(v)?)),
            "nemotron3_5_asr"
            | "nemotron_asr_streaming"
            | "nemotron_asr_streaming_encoder"
            | "cohere_asr"
            | "cohere_asr_v2"
            | "cohere_transcribe"
            | "parakeet_tdt" => {
                if v.get("encoder_config").is_some() {
                    Ok(ModelConfig::ConformerAsr(serde_json::from_value(v)?))
                } else {
                    Ok(ModelConfig::ConformerAsr(ConformerAsrConfig {
                        encoder_config: serde_json::from_value(v)?,
                    }))
                }
            }
            "silero_vad_v5" => Ok(ModelConfig::SileroVad(serde_json::from_value(v)?)),
            "siglip" | "siglip_vision_model" => {
                let sub = sub_config(&v, "vision_config");
                Ok(ModelConfig::Siglip(serde_json::from_value(sub)?))
            }
            // Only Qwen2.5-VL is supported (gated SiLU MLP). Qwen2-VL uses a
            // different non-gated MLP architecture (fc1→QuickGELU→fc2).
            "qwen2_vl" | "qwen2vl" => Err(ConfigError::Unsupported(format!(
                "{} (only Qwen2.5-VL is supported)",
                mt
            ))),
            "qwen2_5_vl" => {
                let sub = sub_config(&v, "vision_config");
                Ok(ModelConfig::QwenVl(serde_json::from_value(sub)?))
            }
            other => Err(ConfigError::Unsupported(other.to_string())),
        }
    }
}

fn reject_unimplemented_gemma_moe(v: &serde_json::Value) -> Result<(), ConfigError> {
    let enabled = v
        .get("enable_moe_block")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let experts = ["num_experts", "num_local_experts"]
        .iter()
        .filter_map(|key| v.get(*key).and_then(serde_json::Value::as_u64))
        .max()
        .unwrap_or(0);
    if enabled || experts > 0 {
        return Err(ConfigError::Unsupported(
            "Gemma 4 MoE routing and exhaustive expert checkpoint binding are not implemented; \
             refusing dense or representative-expert fallback"
                .to_string(),
        ));
    }
    Ok(())
}

fn parse_qwen35(v: serde_json::Value) -> Result<ModelConfig, ConfigError> {
    let cfg: Qwen35Config = serde_json::from_value(v)?;
    cfg.validate().map_err(ConfigError::Unsupported)?;
    Ok(ModelConfig::Qwen35(cfg))
}

/// DeepSeek-V4 parses and validates; the refusal moved to the emit path
/// ([`crate::models::build_graph`]), where [`DeepSeekV4Config::unimplemented`]
/// lists exactly which pieces are missing. Parsing here is what makes that list
/// derivable from the checkpoint's own numbers instead of a fixed sentence.
fn parse_deepseek_v4(v: serde_json::Value) -> Result<ModelConfig, ConfigError> {
    let cfg: DeepSeekV4Config = serde_json::from_value(v)?;
    cfg.validate()?;
    Ok(ModelConfig::DeepSeekV4(cfg))
}

fn parse_deepseek_v41(v: serde_json::Value) -> Result<ModelConfig, ConfigError> {
    let cfg: DeepSeekV41Config = serde_json::from_value(v)?;
    cfg.validate()?;
    Ok(ModelConfig::DeepSeekV41(cfg))
}

fn parse_muse_spark(
    v: serde_json::Value,
    omitted_towers: Vec<String>,
) -> Result<ModelConfig, ConfigError> {
    if let Some(q) = v.get("quantization_config").filter(|q| !q.is_null()) {
        let method = q.get("quant_method").and_then(serde_json::Value::as_str);
        if method != Some("quark") {
            return Err(ConfigError::Unsupported(format!(
                "muse_spark (text tower only; vision/audio not modeled): quantization                  method {method:?} is not modeled; only AMD Quark MXFP4"
            )));
        }
    }
    let mut cfg: MuseSparkConfig = serde_json::from_value(v)?;
    cfg.validate()?;
    cfg.omitted_towers = omitted_towers;
    Ok(ModelConfig::MuseSpark(cfg))
}

fn parse_glm5_next(v: serde_json::Value) -> Result<ModelConfig, ConfigError> {
    let cfg: Glm5NextConfig = serde_json::from_value(v)?;
    cfg.validate()?;
    Ok(ModelConfig::Glm5Next(cfg))
}

/// A bare text tower (what `build_text_generation_from_config_json_at` hands
/// over, with the root `dtype` / `quantization_config` already lifted into
/// it): re-wrap so there is one wrapper shape to validate, with those root
/// fields hoisted back and `vision_config` unambiguously absent.
fn wrap_text_config(text: serde_json::Value) -> serde_json::Value {
    let mut root = serde_json::Map::new();
    for key in [
        "quantization_config",
        "dtype",
        "torch_dtype",
        "image_token_id",
    ] {
        if let Some(value) = text.get(key) {
            root.insert(key.into(), value.clone());
        }
    }
    root.insert("text_config".into(), text);
    serde_json::Value::Object(root)
}

fn parse_deepseek(v: serde_json::Value) -> Result<ModelConfig, ConfigError> {
    let cfg: DeepSeekConfig = serde_json::from_value(v)?;
    cfg.validate().map_err(ConfigError::Unsupported)?;
    Ok(ModelConfig::DeepSeek(cfg))
}

fn parse_kimi(v: serde_json::Value) -> Result<ModelConfig, ConfigError> {
    let cfg: KimiConfig = serde_json::from_value(v)?;
    cfg.validate().map_err(ConfigError::Unsupported)?;
    Ok(ModelConfig::Kimi(cfg))
}

/// Determine the model_type, falling back to mapping known `architectures`.
fn model_type(v: &serde_json::Value) -> Option<String> {
    if let Some(mt) = v.get("model_type").and_then(|m| m.as_str()) {
        return Some(mt.to_string());
    }
    let arch = v
        .get("architectures")
        .and_then(|a| a.as_array())
        .and_then(|a| a.first())
        .and_then(|a| a.as_str())?;
    let mapped = match arch {
        a if a.starts_with("Gemma") => "gemma3",
        a if a.starts_with("DeepseekV41") => "deepseek_v41",
        a if a.starts_with("DeepseekV4") => "deepseek_v4",
        a if a.starts_with("DeepseekV3") || a.starts_with("DeepseekV2") => "deepseek_v3",
        a if a.starts_with("Glm5Next") => "glm5_next",
        a if a.starts_with("GlmMoeDsa") || a.starts_with("Glm") => "glm_moe_dsa",
        // `KimiLinear*` is Kimi-K3, NOT K2, and the two share almost no
        // geometry: K3 runs KDA (linear attention) on 69 of its 93 layers, a
        // latent MoE, and the AttnRes block residual. Mapping it to "kimi"
        // would hand a K3 checkpoint to the K2 MLA+MoE builder, and because
        // `KimiConfig` used to be `#[serde(default)]` end to end that build
        // SUCCEEDED — emitting a plausible 61-layer K2 graph for a 93-layer K3
        // model. Claim the prefix by name and reject it; K3 is emitted by
        // `devgen`, which does not go through this crate at all.
        a if a.starts_with("KimiLinear") || a.starts_with("KimiK3") => "kimi_k3",
        a if a.starts_with("Kimi") || a.starts_with("Moonshot") => "kimi",
        "Qwen4MoeForConditionalGeneration" => "qwen4_moe",
        "Qwen4MoeForCausalLM" => "qwen4_moe_text",
        a if a.starts_with("Qwen3_5") => "qwen3_5",
        a if a.starts_with("Qwen3") => "qwen3",
        a if a.starts_with("Qwen2.5") => "qwen2_5",
        a if a.starts_with("MuseSpark") => "muse_spark",
        a if a.starts_with("Siglip") => "siglip",
        a if a.starts_with("Qwen2_5_VL") => "qwen2_5_vl",
        a if a.starts_with("Qwen2VL") => "qwen2_vl",
        _ => return None,
    };
    Some(mapped.to_string())
}

/// Return `v[key]` if present (a nested sub-config), else `v` itself. Newer
/// multimodal configs put `dtype` at the top level, so inherit it into the
/// sub-config when the sub-config doesn't carry its own.
pub fn sub_config(v: &serde_json::Value, key: &str) -> serde_json::Value {
    let mut sub = v.get(key).cloned().unwrap_or_else(|| v.clone());
    if let serde_json::Value::Object(map) = &mut sub {
        if !map.contains_key("dtype") && !map.contains_key("torch_dtype") {
            for k in ["dtype", "torch_dtype"] {
                if let Some(dt) = v.get(k) {
                    map.insert("torch_dtype".to_string(), dt.clone());
                    break;
                }
            }
        }
        if !map.contains_key("quantization_config") {
            if let Some(quant) = v.get("quantization_config") {
                map.insert("quantization_config".to_string(), quant.clone());
            }
        }
    }
    sub
}

/// Parse a torch dtype string into our [`DType`]; defaults to bf16.
pub fn parse_dtype(s: Option<&str>) -> DType {
    match s {
        Some("float16") | Some("fp16") | Some("half") => DType::F16,
        Some("float32") | Some("fp32") => DType::F32,
        Some("float8_e4m3fn") => DType::F8E4M3,
        _ => DType::BF16,
    }
}

#[cfg(test)]
mod tests {
    use super::ModelConfig;

    #[test]
    fn official_gemma4_moe_fields_fail_closed() {
        let err = ModelConfig::from_json(
            r#"{
                "model_type":"gemma4_unified_text",
                "enable_moe_block":true,
                "num_experts":64,
                "top_k_experts":4,
                "moe_intermediate_size":4096
            }"#,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("Gemma 4 MoE"), "{err}");
        assert!(err.contains("refusing"), "{err}");
    }
}
