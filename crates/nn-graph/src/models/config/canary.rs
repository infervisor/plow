//! NVIDIA Canary / Bodhan-AI Indic-Transcribe-Flex (`CanaryForConditionalGeneration`,
//! `IndicCanaryForConditionalGeneration`) config (`model_type: "canary" | "indic_canary"`).

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct CanaryEncoderConfig {
    #[serde(alias = "d_model", default = "default_hidden")]
    pub hidden_size: i64,
    #[serde(alias = "d_ff", default = "default_intermediate")]
    pub intermediate_size: i64,
    #[serde(alias = "n_layers", default = "default_enc_layers")]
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
    #[serde(default = "default_true")]
    pub convolution_bias: bool,
    #[serde(default = "default_subsampling_factor")]
    pub subsampling_factor: u32,
    #[serde(default = "default_subsampling_channels")]
    pub subsampling_conv_channels: u32,
    #[serde(default)]
    pub scale_input: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CanaryDecoderConfig {
    #[serde(alias = "d_model", default = "default_hidden")]
    pub hidden_size: i64,
    #[serde(alias = "d_ff", default = "default_intermediate")]
    pub intermediate_size: i64,
    #[serde(alias = "n_layers", default = "default_dec_layers")]
    pub num_hidden_layers: u32,
    #[serde(alias = "n_heads", default = "default_heads")]
    pub num_attention_heads: u32,
    #[serde(default = "default_heads")]
    pub num_key_value_heads: u32,
    #[serde(default = "default_head_dim")]
    pub head_dim: i64,
    #[serde(default = "default_vocab")]
    pub vocab_size: i64,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: i64,
    #[serde(default = "default_eps")]
    pub layer_norm_eps: f64,
    #[serde(default = "default_true")]
    pub attention_bias: bool,
}

impl Default for CanaryEncoderConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_hidden(),
            intermediate_size: default_intermediate(),
            num_hidden_layers: default_enc_layers(),
            num_attention_heads: default_heads(),
            conv_kernel_size: default_conv_kernel(),
            num_mel_bins: default_mel_bins(),
            layer_norm_eps: default_eps(),
            attention_bias: true,
            convolution_bias: true,
            subsampling_factor: default_subsampling_factor(),
            subsampling_conv_channels: default_subsampling_channels(),
            scale_input: false,
        }
    }
}

impl Default for CanaryDecoderConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_hidden(),
            intermediate_size: default_intermediate(),
            num_hidden_layers: default_dec_layers(),
            num_attention_heads: default_heads(),
            num_key_value_heads: default_heads(),
            head_dim: default_head_dim(),
            vocab_size: default_vocab(),
            max_position_embeddings: default_max_pos(),
            layer_norm_eps: default_eps(),
            attention_bias: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct CanaryConfig {
    #[serde(default)]
    pub encoder_config: CanaryEncoderConfig,
    #[serde(default)]
    pub decoder_config: CanaryDecoderConfig,
    #[serde(default = "default_vocab")]
    pub vocab_size: i64,
    #[serde(default = "default_eos")]
    pub eos_token_id: u32,
    #[serde(default = "default_pad")]
    pub pad_token_id: u32,
    #[serde(default = "default_bos")]
    pub bos_token_id: u32,
    #[serde(default = "default_decoder_start")]
    pub decoder_start_token_id: u32,
}

fn default_hidden() -> i64 {
    1024
}
fn default_intermediate() -> i64 {
    4096
}
fn default_enc_layers() -> u32 {
    32
}
fn default_dec_layers() -> u32 {
    8
}
fn default_heads() -> u32 {
    8
}
fn default_head_dim() -> i64 {
    128
}
fn default_conv_kernel() -> u32 {
    9
}
fn default_mel_bins() -> i64 {
    128
}
fn default_subsampling_factor() -> u32 {
    8
}
fn default_subsampling_channels() -> u32 {
    256
}
fn default_vocab() -> i64 {
    16384
}
fn default_max_pos() -> i64 {
    1024
}
fn default_eps() -> f64 {
    1e-5
}
fn default_true() -> bool {
    true
}
fn default_eos() -> u32 {
    3
}
fn default_pad() -> u32 {
    2
}
fn default_bos() -> u32 {
    4
}
fn default_decoder_start() -> u32 {
    7
}
