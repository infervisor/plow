//! VoxCPM2 AudioVAE V2 48 kHz decoder (`model_type: "voxcpm_audiovae_v2"`,
//! exported by `scripts/tts/voxcpm2_prep.py`).

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct VoxCpmVaeBlock {
    pub cin: i64,
    pub cout: i64,
    pub stride: u32,
    pub kernel: u32,
    pub dilations: Vec<u32>,
    #[serde(default = "default_groups")]
    pub groups: u32,
}

fn default_groups() -> u32 {
    1
}

#[derive(Debug, Clone, Deserialize)]
pub struct VoxCpmAudioVaeConfig {
    pub latent_dim: i64,
    pub channels: i64,
    #[serde(default = "default_true")]
    pub depthwise: bool,
    pub blocks: Vec<VoxCpmVaeBlock>,
}

fn default_true() -> bool {
    true
}
