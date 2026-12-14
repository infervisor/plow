//! SNAC decoder, as exported by `scripts/tts/snac_export.py` (`model_type: "snac"`).

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct SnacBlock {
    pub stride: u32,
    pub kernel: u32,
    pub padding: u32,
    pub output_padding: u32,
    pub cin: i64,
    pub cout: i64,
    pub dilations: Vec<u32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SnacConfig {
    pub codebook_size: i64,
    /// Latent rows per code at each level, finest first.
    pub vq_strides: Vec<i64>,
    pub latent_dim: i64,
    pub blocks: Vec<SnacBlock>,
}

impl Default for SnacConfig {
    fn default() -> Self {
        SnacConfig {
            codebook_size: 4096,
            vq_strides: vec![8, 4, 2, 1],
            latent_dim: 1024,
            blocks: vec![
                SnacBlock {
                    stride: 2,
                    kernel: 4,
                    padding: 1,
                    output_padding: 0,
                    cin: 1024,
                    cout: 512,
                    dilations: vec![1, 3, 9],
                },
                SnacBlock {
                    stride: 4,
                    kernel: 8,
                    padding: 2,
                    output_padding: 0,
                    cin: 512,
                    cout: 256,
                    dilations: vec![1, 3, 9],
                },
                SnacBlock {
                    stride: 8,
                    kernel: 16,
                    padding: 4,
                    output_padding: 0,
                    cin: 256,
                    cout: 128,
                    dilations: vec![1, 3, 9],
                },
            ],
        }
    }
}

impl SnacConfig {
    /// The upstream `hubertsiuzdak/snac_*` `config.json`: decoder block `i` maps
    /// `decoder_dim / 2^i` channels to half as many with a transposed conv of kernel `2·stride`,
    /// padding `ceil(stride/2)` and output padding `stride % 2`, then residual units at
    /// dilations 1, 3, 9.
    pub fn from_upstream(v: &serde_json::Value) -> Result<SnacConfig, super::ConfigError> {
        let missing = |k: &str| super::ConfigError::Unsupported(format!("SNAC config without {k}"));
        let int = |k: &str| {
            v.get(k)
                .and_then(serde_json::Value::as_i64)
                .ok_or_else(|| missing(k))
        };
        let list = |k: &str| -> Result<Vec<i64>, super::ConfigError> {
            v.get(k)
                .and_then(serde_json::Value::as_array)
                .and_then(|a| a.iter().map(serde_json::Value::as_i64).collect())
                .ok_or_else(|| missing(k))
        };
        let rates = list("encoder_rates")?;
        let latent_dim = match v.get("latent_dim").and_then(serde_json::Value::as_i64) {
            Some(d) => d,
            None => int("encoder_dim")? << rates.len(),
        };
        let decoder_dim = int("decoder_dim")?;
        let blocks = list("decoder_rates")?
            .into_iter()
            .enumerate()
            .map(|(i, stride)| SnacBlock {
                stride: stride as u32,
                kernel: 2 * stride as u32,
                padding: ((stride + 1) / 2) as u32,
                output_padding: (stride % 2) as u32,
                cin: decoder_dim >> i,
                cout: decoder_dim >> (i + 1),
                dilations: vec![1, 3, 9],
            })
            .collect();
        Ok(SnacConfig {
            codebook_size: int("codebook_size")?,
            vq_strides: list("vq_strides")?,
            latent_dim,
            blocks,
        })
    }
}
