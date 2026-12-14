//! Whisper encoder-decoder configuration (HuggingFace `config.json`).

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct WhisperConfig {
    pub d_model: i64,
    pub encoder_layers: u32,
    pub decoder_layers: u32,
    pub encoder_attention_heads: u32,
    pub decoder_attention_heads: u32,
    pub encoder_ffn_dim: i64,
    pub decoder_ffn_dim: i64,
    pub num_mel_bins: i64,
    /// Encoder positions after the stride-2 conv; the mel input is twice as long.
    pub max_source_positions: i64,
    pub max_target_positions: i64,
    pub vocab_size: i64,
    #[serde(default, alias = "dtype")]
    pub torch_dtype: Option<String>,
}
