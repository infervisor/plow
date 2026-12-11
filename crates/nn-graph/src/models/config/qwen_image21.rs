use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct QwenImage21Config {
    pub num_layers: u32,
    pub num_attention_heads: u32,
    pub attention_head_dim: i64,
    pub axes_dims_rope: [u32; 3],
    pub in_channels: i64,
    pub out_channels: i64,
    pub context_in_dim: i64,
    pub mlp_ratio: i64,
    pub eps: f32,
    pub patch_size: i64,
    pub causal_condition: bool,
    #[serde(alias = "dtype")]
    pub torch_dtype: Option<String>,
}
