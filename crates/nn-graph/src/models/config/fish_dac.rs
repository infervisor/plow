//! Fish DAC (`fish_dac`), Qwen3-TTS / Breeze 12Hz (`qwen3_tts_12hz`), and Mimi (`mimi_dac`)
//! audio codec decoders (`scripts/tts/{fish_codec,breeze_codec,mimi_decoder}_export.py`).

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct FishDacBlock {
    pub cin: i64,
    pub cout: i64,
    pub kernel: u32,
    pub stride: u32,
    #[serde(default)]
    pub dilations: Vec<u32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FishDacDecoder {
    #[serde(default = "default_in_kernel")]
    pub in_kernel: u32,
    #[serde(default)]
    pub in_channels: i64,
    pub channels: i64,
    #[serde(default = "default_res_kernel", alias = "residual_kernel")]
    pub res_kernel: u32,
    #[serde(default = "default_out_kernel")]
    pub out_kernel: u32,
    pub blocks: Vec<FishDacBlock>,
}

fn default_in_kernel() -> u32 {
    7
}
fn default_res_kernel() -> u32 {
    3
}
fn default_out_kernel() -> u32 {
    7
}

#[derive(Debug, Clone, Deserialize)]
pub struct FishDacConfig {
    pub model_type: String,
    #[serde(default)]
    pub latent_dim: i64,
    pub decoder: FishDacDecoder,
}

impl FishDacConfig {
    pub fn is_mimi(&self) -> bool {
        self.model_type == "mimi_dac"
    }

    pub fn is_breeze(&self) -> bool {
        self.model_type == "qwen3_tts_12hz"
    }
}
