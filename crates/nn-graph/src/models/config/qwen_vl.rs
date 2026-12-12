//! Qwen2-VL / Qwen2.5-VL vision encoder configuration.

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct QwenVlVisionConfig {
    /// Number of transformer blocks in the vision tower.
    pub depth: u32,
    pub num_position_embeddings: Option<u32>,
    pub deepstack_visual_indexes: Vec<u32>,
    pub hidden_size: i64,
    pub intermediate_size: i64,
    pub num_heads: u32,
    pub fullatt_block_indexes: Vec<u32>,
    pub window_size: i64,
    pub in_channels: i64,
    pub patch_size: i64,
    /// Spatial merge factor for the patch merger (e.g. 2 ⇒ 2x2 patches merged).
    pub spatial_merge_size: i64,
    pub temporal_patch_size: i64,
    /// Output hidden size after the patch merger (projection into the LLM).
    pub out_hidden_size: i64,
    #[serde(alias = "dtype")]
    pub torch_dtype: Option<String>,
}

impl Default for QwenVlVisionConfig {
    fn default() -> Self {
        // Qwen2.5-VL-7B vision config defaults.
        QwenVlVisionConfig {
            depth: 32,
            num_position_embeddings: None,
            deepstack_visual_indexes: Vec::new(),
            hidden_size: 1280,
            intermediate_size: 3420,
            num_heads: 16,
            fullatt_block_indexes: vec![7, 15, 23, 31],
            window_size: 112,
            in_channels: 3,
            patch_size: 14,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            out_hidden_size: 3584,
            torch_dtype: None,
        }
    }
}

impl QwenVlVisionConfig {
    pub fn validate(&self) -> Result<(), super::ConfigError> {
        let head = self.hidden_size.checked_div(i64::from(self.num_heads));
        let patch = self.patch_size.checked_mul(self.spatial_merge_size);
        if self.depth == 0
            || self.hidden_size <= 0
            || self.intermediate_size <= 0
            || self.out_hidden_size <= 0
            || head.is_none_or(|h| h <= 0 || h % 4 != 0 || h > i64::from(u32::MAX))
            || self.hidden_size % i64::from(self.num_heads) != 0
            || self.in_channels <= 0
            || self.temporal_patch_size <= 0
            || self.patch_size <= 0
            || self.spatial_merge_size <= 0
            || patch.is_none_or(|p| p <= 0)
            || (self.num_position_embeddings.is_none()
                && (self.window_size <= 0 || self.window_size % patch.unwrap_or(1) != 0))
            || self.num_position_embeddings.is_some_and(|n| n == 0 || n.isqrt().pow(2) != n)
            || self.deepstack_visual_indexes.iter().any(|&i| i >= self.depth)
            || self.deepstack_visual_indexes.windows(2).any(|w| w[0] >= w[1])
            || [
                self.in_channels,
                self.temporal_patch_size,
                self.patch_size,
                self.patch_size,
            ]
            .into_iter()
            .try_fold(1i64, i64::checked_mul)
            .is_none()
            || self
                .hidden_size
                .checked_mul(self.spatial_merge_size)
                .and_then(|n| n.checked_mul(self.spatial_merge_size))
                .is_none()
            || self.hidden_size.checked_mul(3).is_none()
        {
            return Err(super::ConfigError::Unsupported(
                "invalid Qwen VL vision geometry".into(),
            ));
        }
        Ok(())
    }

    pub fn head_dim(&self) -> u32 {
        (self.hidden_size / self.num_heads as i64) as u32
    }

    /// Patch-embed conv flattens `in_c * temporal * patch * patch` channels.
    pub fn patch_input_dim(&self) -> i64 {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    pub fn merged_dim(&self) -> i64 {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }

    /// Vision RoPE base; not present in the sub-config, Qwen uses 10000.
    pub fn rope_theta(&self) -> f32 {
        10_000.0
    }
}
