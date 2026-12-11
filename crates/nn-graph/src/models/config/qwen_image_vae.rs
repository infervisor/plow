//! Qwen-Image VAE (AutoencoderKLQwenImage) — 3D causal autoencoder configuration.

use super::ConfigError;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct QwenImageVaeConfig {
    pub base_dim: i64,
    pub decoder_base_dim: Option<i64>,
    pub in_channels: i64,
    pub out_channels: i64,
    pub is_residual: bool,
    pub patch_size: Option<i64>,
    #[serde(skip)]
    pub image_only: bool,
    pub dim_mult: Vec<i64>,
    pub num_res_blocks: u32,
    pub attn_scales: Vec<f64>,
    /// Latent channel count (encoder outputs `2 * z_dim`: mean + logvar).
    pub z_dim: i64,
    /// Per-downsample-stage temporal downsampling flags.
    pub temperal_downsample: Vec<bool>,
    #[serde(alias = "dtype")]
    pub torch_dtype: Option<String>,
}

impl Default for QwenImageVaeConfig {
    fn default() -> Self {
        QwenImageVaeConfig {
            base_dim: 96,
            decoder_base_dim: None,
            in_channels: 3,
            out_channels: 3,
            is_residual: false,
            patch_size: None,
            image_only: false,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            attn_scales: Vec::new(),
            z_dim: 16,
            temperal_downsample: vec![false, true, true],
            torch_dtype: None,
        }
    }
}

impl QwenImageVaeConfig {
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.dim_mult.is_empty()
            || self.dim_mult.len() >= 32
            || self.base_dim <= 0
            || self.z_dim <= 0
            || self.z_dim.checked_mul(2).is_none()
            || self.num_res_blocks == 0
            || !self.attn_scales.is_empty()
            || self.dim_mult.iter().any(|&m| {
                m <= 0
                    || self
                        .base_dim
                        .checked_mul(m)
                        .is_none_or(|n| n < 2 || n > i64::from(u32::MAX) / 3)
            })
        {
            return Err(ConfigError::Unsupported(
                "unsupported Qwen image VAE channel geometry or attention scales".into(),
            ));
        }
        if self.image_only {
            let decoder = self.decoder_base_dim.unwrap_or(self.base_dim);
            if !self.is_residual
                || self.patch_size.is_some()
                || decoder <= 0
                || self.in_channels <= 0
                || self.out_channels <= 0
                || self.temperal_downsample.len() + 1 != self.dim_mult.len()
                || self.dim_mult[0] != 1
                || self
                    .dim_mult
                    .windows(2)
                    .any(|pair| pair[1] != pair[0] && pair[1] != 2 * pair[0])
                || self.dim_mult.iter().any(|x| {
                    decoder
                        .checked_mul(*x)
                        .is_none_or(|c| c > i64::from(u32::MAX) / 3)
                })
            {
                return Err(ConfigError::Unsupported(
                    "unsupported spatial Qwen image VAE geometry".into(),
                ));
            }
        }
        Ok(())
    }

    /// Channel width at each stage: `base_dim * dim_mult[i]`.
    pub fn stage_dims(&self) -> Vec<i64> {
        self.dim_mult.iter().map(|m| self.base_dim * m).collect()
    }

    /// Total spatial downsample factor (one halving per stage transition).
    pub fn spatial_downsample(&self) -> i64 {
        1 << (self.dim_mult.len() as u32 - 1)
    }
}
