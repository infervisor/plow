//! FastConformer / Nemotron 3.5 Streaming ASR (`Nemotron3_5AsrForRNNT` /
//! `model_type: "nemotron_asr_streaming_encoder"`).

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct ConformerEncoderConfig {
    #[serde(alias = "d_model", default = "default_hidden")]
    pub hidden_size: i64,
    #[serde(alias = "d_ff", default = "default_intermediate")]
    pub intermediate_size: i64,
    #[serde(alias = "n_layers", default = "default_layers")]
    pub num_hidden_layers: u32,
    #[serde(alias = "n_heads", default = "default_heads")]
    pub num_attention_heads: u32,
    #[serde(default = "default_conv_kernel")]
    pub conv_kernel_size: u32,
    #[serde(alias = "feat_in", default = "default_mel_bins")]
    pub num_mel_bins: i64,
    #[serde(default = "default_eps")]
    pub layer_norm_eps: f64,
    #[serde(default = "default_true")]
    pub attention_bias: bool,
    #[serde(default)]
    pub convolution_bias: bool,
}

fn default_hidden() -> i64 {
    1280
}
fn default_intermediate() -> i64 {
    3840
}
fn default_layers() -> u32 {
    48
}
fn default_heads() -> u32 {
    8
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
