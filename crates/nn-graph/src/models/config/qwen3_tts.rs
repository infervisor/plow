//! Qwen3-TTS (`qwen3_tts`): talker LM, multi-codebook code predictor and ECAPA speaker encoder.

use super::{ConfigError, Qwen3Config};

#[derive(Debug, Clone)]
pub struct Qwen3TtsConfig {
    /// Codec-token LM over summed text and codec embeddings; `vocab_size` is the codec vocabulary.
    pub talker: Qwen3Config,
    pub text_vocab_size: i64,
    pub text_hidden_size: i64,
    /// Codebooks per frame: the talker emits the first, the code predictor the rest.
    pub num_code_groups: u32,
    pub code_predictor: Qwen3Config,
    /// Speaker-embedding width when the checkpoint carries a speaker encoder (Base models).
    pub speaker_dim: Option<i64>,
    pub torch_dtype: Option<String>,
}

impl Qwen3TtsConfig {
    pub fn from_value(v: &serde_json::Value) -> Result<Self, ConfigError> {
        let talker_v = v
            .get("talker_config")
            .ok_or_else(|| ConfigError::Unsupported("qwen3_tts without talker_config".into()))?;
        let predictor_v = talker_v.get("code_predictor_config").ok_or_else(|| {
            ConfigError::Unsupported("qwen3_tts without code_predictor_config".into())
        })?;
        let int = |key: &str| talker_v.get(key).and_then(serde_json::Value::as_i64);
        let mut talker: Qwen3Config = serde_json::from_value(talker_v.clone())?;
        let mut code_predictor: Qwen3Config = serde_json::from_value(predictor_v.clone())?;
        talker.tie_word_embeddings = false;
        code_predictor.tie_word_embeddings = false;
        Ok(Qwen3TtsConfig {
            text_vocab_size: int("text_vocab_size").unwrap_or(talker.vocab_size),
            text_hidden_size: int("text_hidden_size").unwrap_or(talker.hidden_size),
            num_code_groups: int("num_code_groups").unwrap_or(1).max(1) as u32,
            talker,
            code_predictor,
            speaker_dim: v
                .pointer("/speaker_encoder_config/enc_dim")
                .and_then(serde_json::Value::as_i64),
            torch_dtype: v
                .get("torch_dtype")
                .or_else(|| v.get("dtype"))
                .and_then(serde_json::Value::as_str)
                .map(String::from),
        })
    }
}
