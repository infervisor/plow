//! VoxCPM2 native speech LM (`model_type: "voxcpm2"`, exported by `scripts/tts/voxcpm2_prep.py`).

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct VoxCpmTransformerConfig {
    pub hidden_size: i64,
    pub intermediate_size: i64,
    pub num_hidden_layers: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: i64,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub no_rope: bool,
}

fn default_eps() -> f64 {
    1e-5
}

#[derive(Debug, Clone, Deserialize)]
pub struct VoxCpm2Config {
    pub vocab_size: i64,
    pub base_lm: VoxCpmTransformerConfig,
    pub residual_lm: VoxCpmTransformerConfig,
    pub feat_encoder: VoxCpmTransformerConfig,
    pub feat_decoder: VoxCpmTransformerConfig,
}
