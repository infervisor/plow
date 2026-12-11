use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Flux3Config {
    pub num_layers: u32,
    pub num_single_layers: u32,
    pub num_attention_heads: u32,
    pub attention_head_dim: i64,
    pub axes_dims_rope: [u32; 4],
    pub rope_theta: f64,
    pub in_channels: i64,
    pub cond_in_channels: i64,
    pub joint_attention_dim: i64,
    pub mlp_ratio: f64,
    pub timestep_channels: i64,
    pub eps: f32,
    pub flow_map: bool,
    #[serde(alias = "dtype")]
    pub torch_dtype: Option<String>,
}
