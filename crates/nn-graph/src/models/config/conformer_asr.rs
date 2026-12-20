//! FastConformer / Nemotron 3.5 Streaming ASR (`Nemotron3_5AsrForRNNT` /
//! `model_type: "nemotron_asr_streaming_encoder"`).

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct ConformerEncoderConfig {
    pub hidden_size: i64,
    pub intermediate_size: i64,
    pub num_hidden_layers: u32,
    pub num_attention_heads: u32,
    #[serde(default = "default_conv_kernel")]
    pub conv_kernel_size: u32,
    #[serde(default = "default_mel_bins")]
    pub num_mel_bins: i64,
    #[serde(default = "default_eps")]
    pub layer_norm_eps: f64,
    #[serde(default = "default_true")]
    pub attention_bias: bool,
    #[serde(default)]
    pub convolution_bias: bool,
}

fn default_conv_kernel() -> u32 {
    9
}
fn default_mel_bins() -> i64 {
    128
}
fn default_eps() -> f64 {
    1e-5
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct ConformerAsrConfig {
    pub encoder_config: ConformerEncoderConfig,
}
