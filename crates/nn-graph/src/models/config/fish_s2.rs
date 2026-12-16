//! Fish Audio S2 (`fish_qwen3_omni`): a slow text/semantic AR decoder and a fast AR decoder
//! that expands each semantic step into the residual codebooks.

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct FishS2Config {
    pub text_config: FishDecoderConfig,
    pub audio_decoder_config: FishDecoderConfig,
    #[serde(default, alias = "dtype")]
    pub torch_dtype: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FishDecoderConfig {
    pub dim: i64,
    pub n_layer: u32,
    pub n_head: u32,
    pub n_local_heads: u32,
    pub head_dim: i64,
    pub intermediate_size: i64,
    pub vocab_size: i64,
    #[serde(default = "default_eps")]
    pub norm_eps: f32,
    #[serde(default = "default_rope")]
    pub rope_base: f32,
    #[serde(default)]
    pub attention_qk_norm: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Residual codebooks the fast decoder emits per semantic step.
    #[serde(default)]
    pub num_codebooks: i64,
    #[serde(default)]
    pub use_moe: bool,
}

fn default_eps() -> f32 {
    1e-6
}

fn default_rope() -> f32 {
    1_000_000.0
}
