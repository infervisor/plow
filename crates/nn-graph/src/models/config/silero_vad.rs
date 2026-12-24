//! Silero VAD v5 configuration (`model_type: "silero_vad_v5"`, exported by
//! `scripts/asr/silero_export.py`).

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct SileroVadConfig {
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default = "default_frame")]
    pub frame: u32,
    #[serde(default = "default_context")]
    pub context: u32,
}

fn default_sample_rate() -> u32 {
    16_000
}
fn default_frame() -> u32 {
    512
}
fn default_context() -> u32 {
    64
}
