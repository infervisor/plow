use super::ConfigError;
use serde_json::Value;

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub hidden: u32,
    pub vocab: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub hd: u32,
    pub hk: u32,
    pub hv: u32,
    pub dk: u32,
    pub dv: u32,
    pub conv: u32,
    pub rotary: u32,
    pub theta: f64,
    pub eps: f32,
    pub hc_count: u32,
    pub hc_lowrank: u32,
    pub n_exp: u32,
    pub top_k: u32,
    pub moe_inter: u32,
    pub shared_inter: u32,
    pub ple_layer: Option<usize>,
    pub ple_embed_dim: u32,
    pub ple_conv_k: u32,
    pub ple_dilation: u32,
    pub idx_heads: u32,
    pub idx_kv_heads: u32,
    pub idx_hd: u32,
    pub idx_budget: u32,
    pub idx_compress: u32,
    pub layers: Vec<bool>,
    pub prefix: String,
    pub tied: bool,
    pub fp8_moe: bool,
}

impl Qwen4Config {
    pub fn parse(root: &Value) -> Result<Self, ConfigError> {
        let v = root.get("text_config").unwrap_or(root);
        let invalid = |name: &str| ConfigError::Unsupported(format!("qwen4_moe invalid {name}"));
        let number = |name: &str, default: Option<u32>| match v.get(name) {
            None => default.ok_or_else(|| invalid(name)),
            Some(n) => n
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|n| *n > 0)
                .ok_or_else(|| invalid(name)),
        };
        let u = |name: &str| number(name, None);
        if v["attention_bias"].as_bool().unwrap_or(false)
            || v["hidden_act"] != "silu"
            || v["mamba_ssm_dtype"] != "float32"
            || v["output_gate_type"] != "sigmoid"
        {
            return Err(invalid("attention, activation or state dtype"));
        }
        let layers = v["layer_types"]
            .as_array()
            .ok_or_else(|| invalid("layer_types"))?
            .iter()
            .map(|ty| match ty.as_str() {
                Some("full_attention") => Ok(true),
                Some("linear_attention") => Ok(false),
                _ => Err(invalid("layer type")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if layers.len() != u("num_hidden_layers")? as usize {
            return Err(invalid("layer count"));
        }
        let hd = u("head_dim")?;
        let rope = &v["rope_parameters"];
        let rotary = f64::from(hd)
            * rope["partial_rotary_factor"]
                .as_f64()
                .ok_or_else(|| invalid("partial_rotary_factor"))?;
        if hd != 256 || (rotary - 64.0).abs() > 1e-9 {
            return Err(invalid("head_dim or rotary_dim"));
        }
        let ple_layer = match v
            .get("ple_layer_ids")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
        {
            None | Some([]) => None,
            Some([id]) => Some(
                id.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|n| (1..=layers.len()).contains(n))
                    .ok_or_else(|| invalid("ple_layer_ids"))?
                    - 1,
            ),
            _ => return Err(invalid("ple_layer_ids")),
        };
        let prefix = if root.get("text_config").is_some() {
            "model.language_model"
        } else {
            v["_plow_weight_prefix"].as_str().unwrap_or("model")
        };
        let fp8_moe = root
            .get("quantization_config")
            .or_else(|| v.get("quantization_config"))
            .is_some_and(|qc| {
                qc["quant_method"] == "fp8"
                    && qc["weight_block_size"] == serde_json::json!([128, 128])
            });
        let c = Self {
            hidden: u("hidden_size")?,
            vocab: u("vocab_size")?,
            heads: u("num_attention_heads")?,
            kv_heads: u("num_key_value_heads")?,
            hd,
            hk: u("linear_num_key_heads")?,
            hv: u("linear_num_value_heads")?,
            dk: u("linear_key_head_dim")?,
            dv: u("linear_value_head_dim")?,
            conv: u("linear_conv_kernel_dim")?,
            rotary: rotary.round() as u32,
            theta: rope["rope_theta"]
                .as_f64()
                .ok_or_else(|| invalid("rope_theta"))?,
            eps: v["rms_norm_eps"]
                .as_f64()
                .ok_or_else(|| invalid("rms_norm_eps"))? as f32,
            hc_count: u("hc_count")?,
            hc_lowrank: u("hc_lowrank")?,
            n_exp: u("num_experts")?,
            top_k: u("num_experts_per_tok")?,
            moe_inter: u("moe_intermediate_size")?,
            shared_inter: u("shared_expert_intermediate_size")?,
            ple_layer,
            ple_embed_dim: number("ple_embed_dim", Some(2048))?,
            ple_conv_k: number("ple_conv_kernel_size", Some(4))?,
            ple_dilation: number("ngram_size", Some(3))?,
            idx_heads: number("indexer_n_heads", Some(4))?,
            idx_kv_heads: number("indexer_kv_heads", Some(1))?,
            idx_hd: number("indexer_head_dim", Some(128))?,
            idx_budget: number("indexer_budget", Some(2048))?,
            idx_compress: number("indexer_compress_ratio", Some(4))?,
            layers,
            prefix: format!("{prefix}."),
            tied: v["tie_word_embeddings"]
                .as_bool()
                .or_else(|| root["tie_word_embeddings"].as_bool())
                .unwrap_or(false),
            fp8_moe,
        };
        if c.hc_count != 4
            || c.dk != 128
            || c.dv != 128
            || c.hv % c.hk != 0
            || c.heads % c.kv_heads != 0
            || c.heads / c.kv_heads % 2 != 0
            || c.top_k > c.n_exp
            || c.idx_budget % c.idx_compress != 0
        {
            return Err(invalid("stream, head, expert or indexer geometry"));
        }
        Ok(c)
    }

    pub fn hc_hidden(&self) -> u32 {
        self.hc_count * self.hidden
    }
}
