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
    pub model_type: String,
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
    // Flat fields used by `bodhan-ai/indic-transcribe-flex` (`model_type: "indic_canary"`).
    #[serde(default)]
    pub d_model: Option<i64>,
    #[serde(default)]
    pub encoder_layers: Option<u32>,
    #[serde(default)]
    pub encoder_attention_heads: Option<u32>,
    #[serde(default)]
    pub encoder_ffn_dim: Option<i64>,
    #[serde(default)]
    pub decoder_layers: Option<u32>,
    #[serde(default)]
    pub decoder_attention_heads: Option<u32>,
    #[serde(default)]
    pub decoder_ffn_dim: Option<i64>,
    #[serde(default)]
    pub conv_kernel_size: Option<u32>,
    #[serde(default)]
    pub num_mel_bins: Option<i64>,
    #[serde(default)]
    pub subsampling_conv_channels: Option<u32>,
    #[serde(default)]
    pub subsampling_factor: Option<u32>,
    #[serde(default)]
    pub max_target_positions: Option<i64>,
}

impl CanaryConfig {
    pub fn is_indic(&self) -> bool {
        self.model_type == "indic_canary"
    }

    pub fn resolved(&self) -> (CanaryEncoderConfig, CanaryDecoderConfig) {
        let mut e = self.encoder_config.clone();
        let mut d = self.decoder_config.clone();
        if let Some(dm) = self.d_model {
            e.hidden_size = dm;
            d.hidden_size = dm;
        }
        if let Some(n) = self.encoder_layers {
            e.num_hidden_layers = n;
        }
        if let Some(h) = self.encoder_attention_heads {
            e.num_attention_heads = h;
        }
        if let Some(ff) = self.encoder_ffn_dim {
            e.intermediate_size = ff;
        }
        if let Some(k) = self.conv_kernel_size {
            e.conv_kernel_size = k;
        }
        if let Some(m) = self.num_mel_bins {
            e.num_mel_bins = m;
        }
        if let Some(ch) = self.subsampling_conv_channels {
            e.subsampling_conv_channels = ch;
        }
        if let Some(f) = self.subsampling_factor {
            e.subsampling_factor = f;
        }
        if let Some(n) = self.decoder_layers {
            d.num_hidden_layers = n;
        }
        if let Some(h) = self.decoder_attention_heads {
            d.num_attention_heads = h;
            d.num_key_value_heads = h;
            d.head_dim = d.hidden_size / i64::from(h);
        }
        if let Some(ff) = self.decoder_ffn_dim {
            d.intermediate_size = ff;
        }
        if let Some(mp) = self.max_target_positions {
            d.max_position_embeddings = mp;
        }
        if self.is_indic() {
            d.vocab_size = self.vocab_size;
        }
        (e, d)
    }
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
