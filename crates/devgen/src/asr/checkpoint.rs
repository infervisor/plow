use serde_json::Value;
use std::{collections::BTreeMap, path::Path};

pub(crate) enum EncoderKind {
    Window { frames: i64, rows: i64, chunk: i64 },
    Conformer { kernel: i64, theta: f64 },
}

pub(crate) struct Encoder {
    pub kind: EncoderKind,
    pub width: i64,
    pub heads: i64,
    pub inner: i64,
    pub layers: i64,
    pub eps: f64,
    pub mel_bins: i64,
    pub channels: i64,
    pub output: i64,
}

pub(crate) struct Decoder {
    pub cross_attention: bool,
    pub width: i64,
    pub heads: i64,
    pub kv_heads: i64,
    pub head_dim: i64,
    pub inner: i64,
    pub layers: i64,
    pub vocab: i64,
    pub eps: f64,
    pub theta: f64,
}

pub(crate) struct SpeechCheckpoint {
    pub encoder: Encoder,
    pub decoder: Decoder,
    pub weights: BTreeMap<String, (String, String, Vec<i64>)>,
}

fn dim(cfg: &Value, k: &str) -> Result<i64, String> {
    cfg[k]
        .as_i64()
        .filter(|n| *n > 0 && *n <= i64::from(i32::MAX))
        .ok_or_else(|| format!("invalid {k}"))
}

fn positive(cfg: &Value, k: &str) -> Result<f64, String> {
    cfg[k]
        .as_f64()
        .filter(|n| n.is_finite() && *n > 0.)
        .ok_or_else(|| format!("invalid {k}"))
}

fn qwen_window(audio: &Value) -> Result<(i64, i64), String> {
    let chunk = audio["n_window"].as_i64().and_then(|n| n.checked_mul(2));
    let frames = audio["n_window_infer"].as_i64().unwrap_or(0);
    let chunk = chunk
        .filter(|&n| n > 0 && frames > 0 && frames <= i64::from(i32::MAX) && frames % n == 0)
        .ok_or("invalid Qwen acoustic attention window")?;
    Ok((frames, frames / chunk * ((chunk + 7) / 8)))
}

impl SpeechCheckpoint {
    pub fn open(dir: &Path) -> Result<Self, String> {
        let config: Value = serde_json::from_slice(
            &std::fs::read(dir.join("config.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let cross = match config["model_type"].as_str() {
            Some("cohere_asr_v2") => true,
            Some("qwen3_asr") => false,
            ty => return Err(format!("unsupported ASR checkpoint {ty:?}")),
        };
        let (enc, dec) = if cross {
            (&config["encoder_config"], &config["decoder_config"])
        } else {
            (
                &config["thinker_config"]["audio_config"],
                &config["thinker_config"]["text_config"],
            )
        };
        let decoder = Decoder {
            cross_attention: cross,
            width: dim(dec, "hidden_size")?,
            heads: dim(dec, "num_attention_heads")?,
            kv_heads: dim(dec, "num_key_value_heads")?,
            head_dim: dim(dec, "head_dim")?,
            inner: dim(dec, "intermediate_size")?,
            layers: dim(dec, "num_hidden_layers")?,
            vocab: dim(dec, "vocab_size")?,
            eps: positive(dec, "rms_norm_eps")?,
            theta: positive(dec, "rope_theta")
                .or_else(|_| positive(&dec["rope_parameters"], "rope_theta"))?,
        };
        if dec["hidden_act"] != "silu"
            || decoder.heads % decoder.kv_heads != 0
            || decoder.head_dim % 2 != 0
        {
            return Err("unsupported ASR decoder geometry".into());
        }
        let encoder = if cross {
            if enc["hidden_act"] != "silu"
                || enc["qk_norm"] != true
                || enc["feed_forward_residual_scale"] != 0.5
                || enc["rope_parameters"]["rope_type"] != "default"
                || enc["subsampling_factor"] != 8
                || enc["subsampling_conv_stride"] != 2
                || enc["subsampling_conv_kernel_size"] != 3
            {
                return Err("unsupported Conformer configuration".into());
            }
            let kernel = dim(enc, "conv_kernel_size")?;
            if kernel % 2 != 1 {
                return Err("Conformer needs an odd depthwise kernel".into());
            }
            Encoder {
                kind: EncoderKind::Conformer {
                    kernel,
                    theta: positive(&enc["rope_parameters"], "rope_theta")?,
                },
                width: dim(enc, "hidden_size")?,
                heads: dim(enc, "num_attention_heads")?,
                layers: dim(enc, "num_hidden_layers")?,
                inner: dim(enc, "intermediate_size")?,
                mel_bins: dim(enc, "num_mel_bins")?,
                channels: dim(enc, "subsampling_conv_channels")?,
                eps: positive(enc, "rms_norm_eps")?,
                output: decoder.width,
            }
        } else {
            let (frames, rows) = qwen_window(enc)?;
            if enc["activation_function"] != "gelu" {
                return Err("windowed encoder needs GELU".into());
            }
            Encoder {
                kind: EncoderKind::Window {
                    frames,
                    rows,
                    chunk: 2 * dim(enc, "n_window")?,
                },
                width: dim(enc, "d_model")?,
                heads: dim(enc, "encoder_attention_heads")?,
                layers: dim(enc, "encoder_layers")?,
                inner: dim(enc, "encoder_ffn_dim")?,
                mel_bins: dim(enc, "num_mel_bins")?,
                channels: dim(enc, "downsample_hidden_size")?,
                eps: 1e-5,
                output: dim(enc, "output_dim")?,
            }
        };
        if encoder.width % encoder.heads != 0
            || encoder.width / encoder.heads % 2 != 0
            || encoder.output != decoder.width
        {
            return Err("incompatible ASR encoder/decoder dimensions".into());
        }
        let mut weights = BTreeMap::new();
        for (name, (dtype, dims)) in crate::checkpoint::TensorReader::open(dir)?.tensors() {
            for role in tensor_roles(&name, cross) {
                if weights
                    .insert(role.clone(), (name.clone(), dtype.clone(), dims.clone()))
                    .is_some()
                {
                    return Err(format!("two checkpoint weights bind to {role}"));
                }
            }
        }
        Ok(Self {
            encoder,
            decoder,
            weights,
        })
    }
}

/// Resolve checkpoint spelling and tied parameters once, before target lowering.
fn tensor_roles(name: &str, cross: bool) -> Vec<String> {
    if name.starts_with("fp8b11/") || name.starts_with("fp8b11_scale/") {
        return vec![name.to_owned()];
    }
    if cross && name == "transf_decoder._decoder.embedding.token_embedding.weight" {
        return vec![
            "decoder.embedding.weight".into(),
            "decoder.head.weight".into(),
        ];
    }
    let prefixes: &[(&str, &str)] = if cross {
        &[
            ("encoder.pre_encode.", "front."),
            ("encoder.layers.", "encoder.layers."),
            ("encoder.final_norm.", "post.norm."),
            ("transf_decoder._decoder.encoder_bridge.", "post.bridge."),
            ("transf_decoder._decoder.layers.", "decoder.layers."),
            ("transf_decoder._decoder.final_norm.", "decoder.norm."),
        ]
    } else {
        &[
            ("thinker.audio_tower.layers.", "encoder.layers."),
            ("thinker.audio_tower.ln_post.", "post.norm."),
            ("thinker.audio_tower.proj1.", "post.proj1."),
            ("thinker.audio_tower.proj2.", "post.proj2."),
            ("thinker.audio_tower.", "front."),
            ("thinker.model.embed_tokens.", "decoder.embedding."),
            ("thinker.model.layers.", "decoder.layers."),
            ("thinker.model.norm.", "decoder.norm."),
            ("thinker.lm_head.", "decoder.head."),
        ]
    };
    let Some((to, suffix)) = prefixes
        .iter()
        .find_map(|(from, to)| name.strip_prefix(from).map(|s| (*to, s)))
    else {
        return Vec::new();
    };
    let mut role = format!("{to}{suffix}");
    if to == "encoder.layers." {
        for (from, to) in [
            (".self_attn.linear_q.", ".self_attn.q_proj."),
            (".self_attn.linear_k.", ".self_attn.k_proj."),
            (".self_attn.linear_v.", ".self_attn.v_proj."),
            (".self_attn.linear_out.", ".self_attn.out_proj."),
            (".norm_self_att.", ".self_attn_layer_norm."),
        ] {
            role = role.replace(from, to);
        }
    } else if to == "decoder.layers." {
        for (from, to) in [
            (".input_layernorm.", ".self_norm."),
            (".self_attn.", ".self_attention."),
            (".post_attention_layernorm.", ".ffn_norm."),
            (".mlp.", ".ffn."),
        ] {
            role = role.replace(from, to);
        }
    }
    vec![role]
}

pub(crate) fn pipeline(
    dir: &Path,
    frames: u32,
    encoder: String,
) -> Result<plow_asset::tpu_object::TpuAsrPipeline, String> {
    use plow_asset::{
        packet_pipeline::PacketPipeline,
        tpu_object::{AsrConditioning, TpuAsrPipeline},
    };
    let json = |file: &str| -> Result<Value, String> {
        serde_json::from_slice(&std::fs::read(dir.join(file)).map_err(|e| format!("{file}: {e}"))?)
            .map_err(|e| e.to_string())
    };
    let cfg = json("config.json")?;
    let (frontend, filterbank, prompt) = if cfg["model_type"] == "qwen3_asr" {
        let front = crate::asr::qwen::whisper_frontend(dir)?;
        let (mut parameters, strings) = crate::asr::qwen::audio_lm_contract(dir)?;
        parameters.insert(
            "hidden".into(),
            cfg["thinker_config"]["text_config"]["hidden_size"]
                .as_u64()
                .ok_or("invalid hidden size")?,
        );
        let prompt = AsrConditioning::AudioTokens {
            pipeline: PacketPipeline {
                name: "audio.transcribe".into(),
                driver: "causal.v1".into(),
                parameters,
                strings,
                programs: Default::default(),
                tensors: Default::default(),
            },
        };
        (front.parameters, front.filterbank, prompt)
    } else if cfg["model_type"] == "cohere_asr_v2" {
        let proc = json("processor_config.json")?;
        let f = &proc["feature_extractor"];
        let num = |k: &str| {
            f[k].as_u64()
                .ok_or_else(|| format!("missing feature_extractor.{k}"))
        };
        let rate = num("sampling_rate")?;
        let max_samples = num("max_audio_clip_s")?
            .checked_mul(rate)
            .ok_or("audio limit overflow")?;
        let capacity = u64::from(frames)
            .checked_mul(num("hop_length")?)
            .ok_or("frame capacity overflow")?;
        if capacity < rate / 2 || capacity > max_samples {
            return Err("encoder capacity outside the checkpoint clip duration".into());
        }
        let bits = |x: f32| u64::from(x.to_bits());
        let frontend = [
            ("audio.frontend.kind", 1),
            ("audio.sample_rate", rate),
            ("audio.frontend.fft", num("n_fft")?),
            ("audio.frontend.window", num("win_length")?),
            ("audio.frontend.hop", num("hop_length")?),
            ("audio.frontend.bins", num("feature_size")?),
            (
                "audio.frontend.preemphasis_f32",
                bits(f["preemphasis"].as_f64().ok_or("missing preemphasis")? as f32),
            ),
            ("audio.frontend.center_window", 1),
            ("audio.frontend.periodic_hann", 0),
            ("audio.frontend.normalize_per_feature", 1),
            ("audio.frontend.mask_invalid_frames", 1),
            ("audio.frontend.drop_last_frame", 1),
            ("audio.frontend.log_guard_f32", bits(2f32.powi(-24))),
            ("audio.min_samples", rate / 2),
            ("audio.max_samples", capacity),
            ("input.chunk_frames", u64::from(frames)),
            ("encoder.frame_stride", 8),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        let reader = crate::checkpoint::TensorReader::open(dir)?;
        let (dt, bytes) = reader.read("preprocessor.featurizer.fb")?;
        let filters = match dt {
            "F32" => bytes
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect(),
            "BF16" => bytes
                .chunks_exact(2)
                .map(|v| f32::from_bits(u32::from(u16::from_le_bytes([v[0], v[1]])) << 16))
                .collect(),
            _ => return Err("unsupported log-mel filterbank type".into()),
        };
        let tokenizer = json("tokenizer.json")?;
        let token = |s: &str| {
            tokenizer["model"]["vocab"][s]
                .as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| format!("missing prompt token {s}"))
        };
        let lang = &proc["prompt_slots"]["language"];
        let langs = lang["values"].as_array().ok_or("missing language list")?;
        let mut languages = BTreeMap::new();
        for name in langs {
            let name = name.as_str().ok_or("expected language string")?;
            languages.insert(name.into(), token(&format!("<|{name}|>"))?);
        }
        let auto = lang["auto"].as_str().ok_or("missing auto language")?;
        let mode = proc["prompt_slots"]["transcript_mode"]["default"]
            .as_str()
            .ok_or("missing default transcript mode")?;
        let tmpl = proc["prompt_template"]
            .as_array()
            .ok_or("missing prompt template")?;
        if tmpl.last().and_then(Value::as_str) != Some("<|{language}|>") {
            return Err("expected language last in prompt".into());
        }
        let prefix = tmpl[..tmpl.len() - 1]
            .iter()
            .map(|s| {
                token(
                    &s.as_str()
                        .ok_or("invalid prompt")?
                        .replace("{transcript_mode}", mode),
                )
            })
            .collect::<Result<_, _>>()?;
        let gen = json("generation_config.json")?;
        let prompt = AsrConditioning::CrossAttention {
            projection: String::new(),
            prefix,
            languages,
            automatic: token(&format!("<|{auto}|>"))?,
            eos: gen["eos_token_id"].as_u64().ok_or("missing EOS")? as u32,
            max_tokens: gen["max_length"].as_u64().ok_or("missing max_length")? as usize,
        };
        (frontend, filters, prompt)
    } else {
        return Err("unsupported ASR pipeline".into());
    };
    Ok(TpuAsrPipeline {
        encoder,
        encoder_rungs: BTreeMap::new(),
        decoder: BTreeMap::new(),
        prefill_kv: BTreeMap::new(),
        initial: None,
        parallel_decode: None,
        scalar_greedy: None,
        parallel_rungs: Default::default(),
        frames: frames as usize,
        frontend,
        filterbank,
        prompt,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_windows_include_each_convolution_chunks_tail() {
        let audio = serde_json::json!({"n_window":50,"n_window_infer":800});
        assert_eq!(qwen_window(&audio).unwrap(), (800, 104));
        assert!(qwen_window(&serde_json::json!({"n_window":50,"n_window_infer":850})).is_err());
    }

    #[test]
    fn checkpoint_bindings_preserve_tied_head_and_encoder_attention() {
        assert_eq!(
            tensor_roles(
                "transf_decoder._decoder.embedding.token_embedding.weight",
                true
            ),
            ["decoder.embedding.weight", "decoder.head.weight"]
        );
        assert_eq!(
            tensor_roles("thinker.lm_head.weight", false),
            ["decoder.head.weight"]
        );
        for (name, cross) in [
            (
                "thinker.audio_tower.layers.1.self_attn.k_proj.weight",
                false,
            ),
            ("encoder.layers.1.self_attn.linear_k.weight", true),
        ] {
            assert_eq!(
                tensor_roles(name, cross),
                ["encoder.layers.1.self_attn.k_proj.weight"]
            );
        }
        assert!(tensor_roles("alignment_head.word_boundary_head.weight", true).is_empty());
    }
}
