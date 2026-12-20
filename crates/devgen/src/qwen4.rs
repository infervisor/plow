//! Qwen4-35B-A3B (`qwen4_moe` / `qwen4_moe_text`) AOT emitter for NVIDIA CUDA (`sm_90a`).
//!
//! Architecture:
//!   - 40 layers = 10 x (3 x Gated DeltaNet [hk=16, hv=32, d=128, sigmoid gate] + 1 x QSA [16Q/2KV, hd=256, rope=64, sigmoid output gate])
//!   - 4-stream GatedResidual Hyper-Connections (`hc_count=4, hc_lowrank=256`) around every attention & MoE block + final `hyper_connection_mixer` (no trailing RMSNorm)
//!   - Layer-1 PLE (`ple_layer_ids=[2]`, 1-indexed): host-resident 128-shard N-gram embedding (`in.ple_emb`) + key/value projections + grouped RMSNorm + gate + dilated causal conv1d (k=4, dilation=3)
//!   - 256-expert top-8 SiLU MoE (`moe_inter=512`) + 1 sigmoid-gated shared expert (`shared_inter=512`)

use super::*;
use std::path::Path;

const HC_COUNT: u32 = 4;

thread_local! {
    static DERIVED: std::cell::RefCell<
        std::collections::BTreeMap<String, plow_asset::derived_weights::DerivedTensor>,
    > = Default::default();
}

fn derive<S: AsRef<str>>(sources: &[S]) -> String {
    let sources: Vec<String> = sources.iter().map(|s| s.as_ref().to_string()).collect();
    let name = packet::names::concat_label(&sources[0]);
    DERIVED.with(|d| {
        let spec = plow_asset::derived_weights::DerivedTensor {
            name: name.clone(),
            sources,
            widen_f32: false,
        };
        let prev = d.borrow_mut().insert(name.clone(), spec.clone());
        assert!(prev.is_none_or(|p| p == spec), "{name}: two derivations");
    });
    name
}

fn derived_section(m: &Model) -> Option<packet::devbuild::SectionData> {
    use plow_asset::derived_weights::{DerivedWeights, SECTION, VERSION};
    let tensors: Vec<_> = DERIVED.with(|d| {
        let d = d.borrow();
        m.tensors
            .iter()
            .filter(|t| t.name.starts_with(packet::names::CONCAT_PREFIX))
            .map(|t| d.get(&t.name).cloned().expect("undeclared cat/ tensor"))
            .collect()
    });
    (!tensors.is_empty()).then(|| packet::devbuild::SectionData {
        kind: packet::devbuild::SECT_METADATA,
        name: SECTION.into(),
        data: serde_json::to_vec(&DerivedWeights {
            version: VERSION,
            tensors,
        })
        .expect("derived weights json"),
    })
}

struct Config {
    hidden: u32,
    vocab: u32,
    heads: u32,
    kv_heads: u32,
    hd: u32,
    hk: u32,
    hv: u32,
    dk: u32,
    dv: u32,
    conv: u32,
    rotary: u32,
    theta: f64,
    eps: f32,
    hc_count: u32,
    hc_lowrank: u32,
    n_exp: u32,
    top_k: u32,
    moe_inter: u32,
    shared_inter: u32,
    ple_layer: Option<usize>,
    ple_embed_dim: u32,
    ple_conv_k: u32,
    ple_dilation: u32,
    idx_heads: u32,
    idx_kv_heads: u32,
    idx_hd: u32,
    idx_budget: u32,
    idx_compress: u32,
    layers: Vec<bool>,
    prefix: String,
    tied: bool,
    fp8_moe: bool,
    block: Option<std::ops::Range<usize>>,
}

impl Config {
    fn parse(root: &Value) -> Self {
        let v = root.get("text_config").unwrap_or(root);
        let u = |name: &str| -> u32 {
            let n = v[name]
                .as_u64()
                .unwrap_or_else(|| panic!("qwen4_moe missing {name}"));
            u32::try_from(n).expect("qwen4_moe dimension exceeds u32")
        };
        assert_eq!(
            v["attention_bias"].as_bool().unwrap_or(false),
            false,
            "qwen4_moe biased attention unsupported"
        );
        assert_eq!(v["hidden_act"], "silu", "qwen4_moe expects silu");
        assert_eq!(
            v["mamba_ssm_dtype"], "float32",
            "qwen4_moe expects float32 mamba_ssm_dtype"
        );
        assert_eq!(
            v["output_gate_type"], "sigmoid",
            "qwen4_moe expects sigmoid output_gate_type"
        );
        let layers: Vec<bool> = v["layer_types"]
            .as_array()
            .expect("qwen4_moe layer_types")
            .iter()
            .map(|x| match x.as_str() {
                Some("full_attention") => true,
                Some("linear_attention") => false,
                other => panic!("qwen4_moe unsupported layer type {other:?}"),
            })
            .collect();
        assert_eq!(layers.len(), u("num_hidden_layers") as usize);
        let hd = u("head_dim");
        let rotary_f = hd as f64
            * v["rope_parameters"]["partial_rotary_factor"]
                .as_f64()
                .expect("partial_rotary_factor");
        assert!(
            (rotary_f - rotary_f.round()).abs() < 1e-9,
            "partial_rotary_factor must yield integer rotary dim"
        );
        let rotary = rotary_f.round() as u32;
        assert_eq!(hd, 256, "qwen4_moe expects head_dim=256");
        assert_eq!(rotary, 64, "qwen4_moe expects rotary_dim=64");
        let hc_count = u("hc_count");
        assert_eq!(hc_count, HC_COUNT, "qwen4_moe expects hc_count=4");
        let ple_layer = v
            .get("ple_layer_ids")
            .and_then(Value::as_array)
            .and_then(|a| {
                assert!(a.len() <= 1, "qwen4_moe supports at most 1 ple_layer_id");
                a.first().and_then(Value::as_u64).map(|id| {
                    assert!(id >= 1, "ple_layer_ids are 1-indexed");
                    (id - 1) as usize
                })
            });
        let prefix = if root.get("text_config").is_some() {
            "model.language_model.".into()
        } else {
            "model.".into()
        };
        let fp8_moe = root
            .get("quantization_config")
            .is_some_and(|qc| {
                qc["quant_method"] == "fp8"
                    && qc["weight_block_size"]
                        .as_array()
                        .is_some_and(|a| a.len() == 2 && a[0] == 128 && a[1] == 128)
            });
        let c = Self {
            hidden: u("hidden_size"),
            vocab: u("vocab_size"),
            heads: u("num_attention_heads"),
            kv_heads: u("num_key_value_heads"),
            hd,
            hk: u("linear_num_key_heads"),
            hv: u("linear_num_value_heads"),
            dk: u("linear_key_head_dim"),
            dv: u("linear_value_head_dim"),
            conv: u("linear_conv_kernel_dim"),
            rotary,
            theta: v["rope_parameters"]["rope_theta"]
                .as_f64()
                .expect("rope_theta"),
            eps: v["rms_norm_eps"].as_f64().expect("rms_norm_eps") as f32,
            hc_count,
            hc_lowrank: u("hc_lowrank"),
            n_exp: u("num_experts"),
            top_k: u("num_experts_per_tok"),
            moe_inter: u("moe_intermediate_size"),
            shared_inter: u("shared_expert_intermediate_size"),
            ple_layer,
            ple_embed_dim: v["ple_embed_dim"].as_u64().unwrap_or(2048) as u32,
            ple_conv_k: v["ple_conv_kernel_size"].as_u64().unwrap_or(4) as u32,
            ple_dilation: v["ngram_size"].as_u64().unwrap_or(3) as u32,
            idx_heads: v["indexer_n_heads"].as_u64().unwrap_or(4) as u32,
            idx_kv_heads: v["indexer_kv_heads"].as_u64().unwrap_or(1) as u32,
            idx_hd: v["indexer_head_dim"].as_u64().unwrap_or(128) as u32,
            idx_budget: v["indexer_budget"].as_u64().unwrap_or(2048) as u32,
            idx_compress: v["indexer_compress_ratio"].as_u64().unwrap_or(4) as u32,
            layers,
            prefix,
            tied: v["tie_word_embeddings"]
                .as_bool()
                .or_else(|| root["tie_word_embeddings"].as_bool())
                .unwrap_or(false),
            fp8_moe,
            block: None,
        };
        assert_eq!(c.dk, 128, "qwen4_moe expects linear_key_head_dim=128");
        assert_eq!(c.dv, 128, "qwen4_moe expects linear_value_head_dim=128");
        assert!(c.hv % c.hk == 0, "hv must be divisible by hk");
        assert!(c.heads % (c.kv_heads * 2) == 0, "GQA group must be even");
        c
    }

    fn range(&self) -> std::ops::Range<usize> {
        self.block.clone().unwrap_or(0..self.layers.len())
    }

    fn hc_hidden(&self) -> u32 {
        self.hc_count * self.hidden
    }
}

fn nsplit_for(ctx: u32, heads: u32, kv_heads: u32, batch: u32, n_cu: u32, prefill: bool) -> u32 {
    if prefill {
        let q_tiles = batch.div_ceil(16);
        let base = q_tiles * heads;
        let max_s = (ctx / 64).clamp(1, 32);
        let want = n_cu.div_ceil(base.max(1)).min(max_s);
        want.max(1)
    } else {
        let groups = batch * (heads / 2).max(kv_heads);
        let max_s = (ctx / 64).clamp(1, 32);
        n_cu.div_ceil(groups.max(1)).clamp(1, max_s)
    }
}

struct Emit<'a> {
    c: &'a Config,
    b: &'a mut Builder,
    batch: u32,
    decode_slots: u32,
    ctx: u32,
    prefill: bool,
    ids: u32,
    pos: u32,
    kvlen: u32,
    active: u32,
    cos: u32,
    sin: u32,
    ple_emb: u32,
    decode_cublaslt: bool,
    kv_interleave: bool,
    use_qsa: bool,
    gen_attention: bool,
}

impl<'a> Emit<'a> {
    fn weight(&mut self, name: &str, elems: u64) -> u32 {
        // Shorten `model.language_model.` -> `lm.` when a weight name reaches devblob's 80-byte
        // NAME_LEN cap (e.g. `...attn_hyper_connection.input_mix_weight_down.weight`).
        if name.len() >= packet::devbuild::NAME_LEN {
            if let Some(rest) = name.strip_prefix("model.language_model.") {
                let short = format!("lm.{rest}");
                return self.b.tensor(&short, elems * 2);
            }
        }
        self.b.tensor(name, elems * 2)
    }

    fn act(&mut self, name: &str, cols: u32) -> u32 {
        self.b
            .tensor(&format!("act.{name}"), self.batch as u64 * cols as u64 * 2)
    }

    fn act_f32(&mut self, name: &str, cols: u32) -> u32 {
        self.b
            .tensor(&format!("act.{name}"), self.batch as u64 * cols as u64 * 4)
    }

    fn proj(&mut self, out: u32, src: u32, wname: &str, n: u32, k: u32, dep: u32) -> u32 {
        let w = self.weight(wname, n as u64 * k as u64);
        let op = if self.prefill {
            pick_tile(
                self.batch,
                n,
                k,
                self.b.n_cu(),
                kernelcaps::QuantScheme::None,
            )
        } else {
            DevOp::Gemv
        };
        self.b.emit(op, self.b.all(), &[dep], |d| {
            d.t[..3].copy_from_slice(&[out, src, w]);
            d.i[..3].copy_from_slice(&[self.batch, n, k]);
        })
    }

    fn hc_group_norm(
        &mut self,
        out: u32,
        src: u32,
        gamma_name: &str,
        width: u32,
        group: u32,
        dep: u32,
    ) -> u32 {
        let gamma = self.weight(gamma_name, width as u64);
        self.b.emit(DevOp::Qwen4Hc, self.b.all(), &[dep], |d| {
            d.t[..4].copy_from_slice(&[out, src, gamma, self.active]);
            d.i[..5].copy_from_slice(&[self.batch, width, 1, self.c.hc_count, group]);
            d.f[0] = self.c.eps;
            d.f[1] = 1.0;
        })
    }

    /// Qwen4MoeTextGatedResidual forward:
    ///   H_norm = grouped_rmsnorm(H, G=2048, +1)
    ///   u      = silu((H_norm @ W_down^T) / hc_count)
    ///   m      = H_norm_mix(H_norm, u @ W_up^T) -> mixed [T, 2048]
    ///   inj    = H_norm @ W_inject^T            -> [T, 4] (when use_combine)
    fn hc_pre(
        &mut self,
        h: u32,
        prefix: &str,
        mixed_out: u32,
        use_combine: bool,
        norm_ready: bool,
        dep: u32,
    ) -> (u32, u32) {
        let c = self.c;
        let hc_h = c.hc_hidden();
        let h_norm = self.act("hc.norm", hc_h);
        let u_act = self.act("hc.down_act", c.hc_lowrank);

        let d_norm = if norm_ready {
            dep
        } else {
            self.hc_group_norm(
                h_norm,
                h,
                &format!("{prefix}.hc_norm.weight"),
                hc_h,
                c.hidden,
                dep,
            )
        };
        let w_down = self.weight(
            &format!("{prefix}.input_mix_weight_down.weight"),
            c.hc_lowrank as u64 * hc_h as u64,
        );
        let w_up = self.weight(
            &format!("{prefix}.input_mix_weight_up.weight"),
            hc_h as u64 * c.hc_lowrank as u64,
        );
        let (inj, w_inj) = if use_combine {
            (
                self.act("hc.inj", c.hc_count),
                self.weight(
                    &format!("{prefix}.block_inject_weight.weight"),
                    c.hc_count as u64 * hc_h as u64,
                ),
            )
        } else {
            (TENSOR_NONE, TENSOR_NONE)
        };

        // Narrow non-cuBLASLt decode: fuse down+SiLU+inj (mode=6) and up+sigmoid+mix (mode=7).
        // Under cuBLASLt decode, hc_down + hc_up run on bf16_gemv1 (~3 us at B=1) and WGMMA
        // cuBLASLt (~13 us at B=4..32), beating scalar mode=6/7 by 2-5x at B=4..32!
        if !self.prefill && !self.decode_cublaslt {
            let d_down = self.b.emit(DevOp::Qwen4Hc, self.b.all(), &[d_norm], |d| {
                d.t[..6].copy_from_slice(&[u_act, h_norm, w_down, self.active, inj, w_inj]);
                d.i[..5].copy_from_slice(&[self.batch, c.hc_lowrank, 6, c.hc_count, hc_h]);
                d.f[0] = 1.0 / (c.hc_count as f32);
            });
            let d_mix = self.b.emit(DevOp::Qwen4Hc, self.b.all(), &[d_down], |d| {
                d.t[..5].copy_from_slice(&[mixed_out, h_norm, u_act, self.active, w_up]);
                d.i[..5].copy_from_slice(&[self.batch, c.hidden, 7, c.hc_count, c.hc_lowrank]);
            });
            return (d_mix, inj);
        }

        // Prefill / wide cuBLASLt decode: down & up on cuBLASLt; fuse mix + N=4 inj (mode=9).
        let u_raw = self.act("hc.down", c.hc_lowrank);
        let m_raw = self.act("hc.up", hc_h);
        let d_down = self.proj(
            u_raw,
            h_norm,
            &format!("{prefix}.input_mix_weight_down.weight"),
            c.hc_lowrank,
            hc_h,
            d_norm,
        );
        let d_silu = self.b.emit(DevOp::Qwen4Hc, self.b.all(), &[d_down], |d| {
            d.t[..4].copy_from_slice(&[u_act, u_raw, TENSOR_NONE, self.active]);
            d.i[..4].copy_from_slice(&[self.batch, c.hc_lowrank, 2, c.hc_count]);
            d.f[0] = 1.0 / (c.hc_count as f32);
        });
        let d_up = self.proj(
            m_raw,
            u_act,
            &format!("{prefix}.input_mix_weight_up.weight"),
            hc_h,
            c.hc_lowrank,
            d_silu,
        );
        if !use_combine {
            let d_mix = self.b.emit(DevOp::Qwen4Hc, self.b.all(), &[d_up], |d| {
                d.t[..4].copy_from_slice(&[mixed_out, h_norm, m_raw, self.active]);
                d.i[..4].copy_from_slice(&[self.batch, c.hidden, 3, c.hc_count]);
            });
            return (d_mix, TENSOR_NONE);
        }
        let d_mix_inj = self.b.emit(DevOp::Qwen4Hc, self.b.all(), &[d_up], |d| {
            d.t[..6].copy_from_slice(&[mixed_out, h_norm, m_raw, self.active, inj, w_inj]);
            d.i[..5].copy_from_slice(&[self.batch, c.hidden, 9, c.hc_count, 0]);
        });
        (d_mix_inj, inj)
    }

    fn hc_inject(&mut self, h: u32, y: u32, inj: u32, dep: u32) -> u32 {
        let c = self.c;
        self.b.emit(DevOp::Qwen4Hc, self.b.all(), &[dep], |d| {
            d.t[..4].copy_from_slice(&[h, y, inj, self.active]);
            d.i[..4].copy_from_slice(&[self.batch, c.hidden, 4, c.hc_count]);
            d.f[0] = 1.0 / (c.hc_count as f32);
        })
    }

    fn hc_inject_norm(
        &mut self,
        h: u32,
        y: u32,
        inj: u32,
        next_gamma_name: &str,
        dep: u32,
    ) -> u32 {
        let c = self.c;
        let hc_h = c.hc_hidden();
        let h_norm = self.act("hc.norm", hc_h);
        let gamma = self.weight(next_gamma_name, hc_h as u64);
        self.b.emit(DevOp::Qwen4Hc, self.b.all(), &[dep], |d| {
            d.t[..6].copy_from_slice(&[h, y, inj, self.active, h_norm, gamma]);
            d.i[..5].copy_from_slice(&[self.batch, c.hidden, 10, c.hc_count, c.hidden]);
            d.f[0] = 1.0 / (c.hc_count as f32);
            d.f[1] = c.eps;
        })
    }

    fn ple_layer(&mut self, layer: usize, h: u32, dep: u32) -> u32 {
        let c = self.c;
        let p = format!("{}layers.{layer}.ple", c.prefix);
        let hc_h = c.hc_hidden();
        let k_raw = self.act("ple.k_raw", hc_h);
        let k_norm = self.act("ple.k_norm", hc_h);
        let q_norm = self.act("ple.q_norm", hc_h);
        let v = self.act("ple.v", c.hidden);
        let gv = self.act("ple.gv", hc_h);
        let gv_norm = self.act("ple.gv_norm", hc_h);

        let hist_len = (c.ple_conv_k - 1) * c.ple_dilation;
        let history = self.b.tensor(
            &format!("state.qwen.{layer}.ple_conv"),
            u64::from(self.decode_slots) * hc_h as u64 * hist_len as u64 * 2,
        );
        let cw = self.weight(
            &format!("{p}.conv1d.weight"),
            hc_h as u64 * c.ple_conv_k as u64,
        );

        let dk = self.proj(
            k_raw,
            self.ple_emb,
            &format!("{p}.key_proj.weight"),
            hc_h,
            c.ple_embed_dim,
            dep,
        );
        let dv = self.proj(
            v,
            self.ple_emb,
            &format!("{p}.value_proj.weight"),
            c.hidden,
            c.ple_embed_dim,
            dk,
        );
        let dkn = self.hc_group_norm(
            k_norm,
            k_raw,
            &format!("{p}.norm_key.weight"),
            hc_h,
            c.hidden,
            dv,
        );
        let dqn = self.hc_group_norm(
            q_norm,
            h,
            &format!("{p}.norm_query.weight"),
            hc_h,
            c.hidden,
            dkn,
        );
        let dgate = self.b.emit(DevOp::Qwen4Ple, self.b.all(), &[dqn], |d| {
            d.t[..5].copy_from_slice(&[gv, k_norm, q_norm, v, self.active]);
            d.i[..6].copy_from_slice(&[self.batch, c.hidden, 0, c.hc_count, 0, 0]);
            d.f[0] = 1.0 / (c.hidden as f32).sqrt();
            d.f[1] = 1e-6;
        });
        let dgvn = self.hc_group_norm(
            gv_norm,
            gv,
            &format!("{p}.norm_conv.weight"),
            hc_h,
            c.hidden,
            dgate,
        );
        let mode = if self.prefill { 2u32 } else { 1u32 };
        let t5 = if self.prefill {
            TENSOR_NONE
        } else {
            self.active
        };
        self.b.emit(DevOp::Qwen4Ple, self.b.all(), &[dgvn], |d| {
            d.t[..6].copy_from_slice(&[h, gv_norm, cw, history, gv, t5]);
            d.i[..6].copy_from_slice(&[
                hc_h,
                c.ple_conv_k,
                self.batch,
                self.batch,
                c.ple_dilation,
                mode,
            ]);
        })
    }

    fn linear_attn(&mut self, layer: usize, hn: u32, mixed: u32, dep: u32) -> u32 {
        let c = self.c;
        let p = format!("{}layers.{layer}.linear_attn", c.prefix);
        let channels = 2 * c.hk * c.dk + c.hv * c.dv;
        let value = c.hv * c.dv;
        let raw = self.act("gdn.raw", channels);
        let conv = self.act("gdn.conv", channels);
        let z = self.act("gdn.z", value);
        let a = self.act("gdn.a", c.hv);
        let beta = self.act("gdn.b", c.hv);
        let core = self.act("gdn.core", value);
        let gated = self.act("gdn.gated", value);
        let history = self.b.tensor(
            &format!("state.qwen.{layer}.conv"),
            u64::from(self.decode_slots) * channels as u64 * (c.conv - 1) as u64 * 2,
        );
        let state = self.b.tensor(
            &format!("state.qwen.{layer}.gdn"),
            u64::from(self.decode_slots) * c.hv as u64 * c.dv as u64 * c.dk as u64 * 4,
        );
        let cw = self.weight(
            &format!("{p}.conv1d.weight"),
            channels as u64 * c.conv as u64,
        );
        let alog = self.weight(&format!("{p}.A_log"), c.hv as u64);
        let dt = self.weight(&format!("{p}.dt_bias"), c.hv as u64);
        let gamma = self.weight(&format!("{p}.norm.weight"), c.dv as u64);

        let (dc, db, z_t, z_src, a_t, b_t, ab_src) = if !self.prefill && !self.decode_cublaslt {
            let w_qkv = self.weight(
                &format!("{p}.in_proj_qkv.weight"),
                channels as u64 * c.hidden as u64,
            );
            let w_z = self.weight(
                &format!("{p}.in_proj_z.weight"),
                value as u64 * c.hidden as u64,
            );
            let d_qkvz = self.b.emit(DevOp::GemvQkv, self.b.all(), &[dep], |d| {
                d.t[..7].copy_from_slice(&[raw, hn, w_qkv, z, w_z, z, w_z]);
                d.i[..5].copy_from_slice(&[self.batch, channels, c.hidden, value, 0]);
            });
            let dc = self.b.emit(DevOp::QwenGdnConv, self.b.all(), &[d_qkvz], |d| {
                d.t[..5].copy_from_slice(&[conv, raw, cw, history, self.active]);
                d.i[..3].copy_from_slice(&[channels, c.conv, self.batch]);
            });
            let wa = self.weight(&format!("{p}.in_proj_a.weight"), c.hv as u64 * c.hidden as u64);
            let wb = self.weight(&format!("{p}.in_proj_b.weight"), c.hv as u64 * c.hidden as u64);
            let db = self.b.emit(DevOp::Qwen4Hc, self.b.all(), &[dc], |d| {
                d.t[..6].copy_from_slice(&[a, hn, wa, self.active, beta, wb]);
                d.i[..5].copy_from_slice(&[self.batch, c.hv, 11, c.hv, c.hidden]);
            });
            (dc, db, z, 0u32, a, beta, 0u32)
        } else {
            // Stack [in_proj_qkv | in_proj_z | in_proj_a | in_proj_b] into ONE N-concatenated
            // projection (12352 x 2048): eliminates 60 decode / 90 prefill launches across 30L!
            let total_w = channels + value + 2 * c.hv;
            let qkvzab = self.act("gdn.qkvzab", total_w);
            let w_cat = derive(&[
                format!("{p}.in_proj_qkv.weight"),
                format!("{p}.in_proj_z.weight"),
                format!("{p}.in_proj_a.weight"),
                format!("{p}.in_proj_b.weight"),
            ]);
            let d_proj = self.proj(qkvzab, hn, &w_cat, total_w, c.hidden, dep);
            let conv_op = if self.prefill {
                DevOp::QwenGdnConvPrefill
            } else {
                DevOp::QwenGdnConv
            };
            let d_conv = self.b.emit(conv_op, self.b.all(), &[d_proj], |d| {
                d.t[..5].copy_from_slice(&[conv, qkvzab, cw, history, self.active]);
                d.i[..3].copy_from_slice(&[channels, c.conv, self.batch]);
                d.j[1] = total_w;
            });
            let z_src = total_w | (channels << 16);
            let ab_src = total_w | ((channels + value) << 16);
            (d_conv, d_conv, qkvzab, z_src, qkvzab, qkvzab, ab_src)
        };
        let _ = dc;

        let ds = if self.prefill {
            let q = self.act("gdn.q", c.hk * c.dk);
            let k = self.act("gdn.k", c.hk * c.dk);
            let v = self.act("gdn.v", value);
            let alpha = self.act_f32("gdn.alpha", c.hv);
            let prep_beta = self.act_f32("gdn.beta", c.hv);
            let state_slots =
                u64::from(self.decode_slots) * c.hv as u64 * c.dv as u64 * c.dk as u64 * 4;
            let outstate = self.b.tensor("act.gdn.outstate", state_slots);
            let _initstate = self.b.tensor("act.gdn.initstate", state_slots);
            let dqp = self
                .b
                .emit(DevOp::QwenGdnQkvPrep, self.b.all(), &[db], |d| {
                    d.t[..4].copy_from_slice(&[q, k, v, conv]);
                    d.i[..5].copy_from_slice(&[c.hk, c.hv, c.dk, c.dv, self.batch]);
                    d.f[0] = 1e-6;
                });
            let dgp = self
                .b
                .emit(DevOp::QwenGdnGatePrep, self.b.all(), &[dqp], |d| {
                    d.t[..6].copy_from_slice(&[alpha, prep_beta, a_t, b_t, alog, dt]);
                    d.i[..2].copy_from_slice(&[c.hv, self.batch]);
                    d.j[1] = ab_src;
                });
            let gdn = self.b.emit(DevOp::QwenGdnPrefill, vec![0], &[dgp], |d| {
                d.t.copy_from_slice(&[core, q, k, v, alpha, prep_beta, state, outstate]);
                d.i[..5].copy_from_slice(&[self.batch, c.hk, c.hv, c.dk, c.dv]);
                d.f[0] = 1.0 / (c.dk as f32).sqrt();
            });
            self.b.isolate(gdn);
            gdn
        } else {
            let step = self.b.emit(DevOp::QwenGdnStep, self.b.all(), &[db], |d| {
                d.t.copy_from_slice(&[core, conv, a_t, b_t, alog, dt, state, self.active]);
                d.i[..5].copy_from_slice(&[c.hk, c.hv, c.dk, c.dv, self.batch]);
                d.f[0] = 1.0 / (c.dk as f32).sqrt();
                d.f[1] = 1e-6;
                d.j[1] = ab_src;
            });
            if emit_config::active()
                .qwen_gdn_isolate
                .is_some_and(|rows| self.batch >= rows)
            {
                self.b.isolate(step);
            }
            step
        };
        // Qwen4 uses sigmoid output gate (`i[3] = 1`), NOT SiLU!
        let dn = self.b.emit(DevOp::QwenGatedNorm, self.b.all(), &[ds], |d| {
            d.t[..5].copy_from_slice(&[gated, core, z_t, gamma, self.active]);
            d.i[..4].copy_from_slice(&[c.hv, c.dv, self.batch, 1]);
            d.f[0] = c.eps;
            d.j[1] = z_src;
        });
        self.proj(
            mixed,
            gated,
            &format!("{p}.out_proj.weight"),
            c.hidden,
            value,
            dn,
        )
    }

    fn headnorm_pitched(
        &mut self,
        out: u32,
        src: u32,
        gamma: u32,
        heads: u32,
        cache: bool,
        normalize: bool,
        source: u32,
        dep: u32,
    ) -> u32 {
        self.b
            .emit(DevOp::QwenHeadNormRope, self.b.all(), &[dep], |d| {
                d.t[..7].copy_from_slice(&[
                    out,
                    src,
                    gamma,
                    if normalize { self.cos } else { TENSOR_NONE },
                    if normalize { self.sin } else { TENSOR_NONE },
                    self.pos,
                    self.active,
                ]);
                d.i[..6].copy_from_slice(&[
                    heads,
                    self.c.hd,
                    if normalize { self.c.rotary } else { 0 },
                    self.batch,
                    if cache { self.ctx } else { 0 },
                    normalize as u32,
                ]);
                d.i[6] = self.prefill as u32;
                d.i[7] = if cache && self.kv_interleave {
                    plow_asset::live_kv::LAYOUT_ROW_INTERLEAVED
                } else {
                    plow_asset::live_kv::LAYOUT_HEAD_MAJOR
                };
                d.f[0] = self.c.eps;
                d.f[1] = if normalize { 1.0 } else { 0.0 };
                d.j[1] = source;
            })
    }

    fn headnorm(
        &mut self,
        out: u32,
        src: u32,
        gamma: u32,
        heads: u32,
        cache: bool,
        normalize: bool,
        dep: u32,
    ) -> u32 {
        self.headnorm_pitched(out, src, gamma, heads, cache, normalize, 0, dep)
    }

    fn full_attn(&mut self, layer: usize, hn: u32, mixed: u32, dep: u32) -> u32 {
        let c = self.c;
        let p = format!("{}layers.{layer}.self_attn", c.prefix);
        let qd = c.heads * c.hd;
        let kd = c.kv_heads * c.hd;
        let packed = self.act("qgate", 2 * qd);
        let qg = self.act("qg", qd);
        let gate = self.act("qgate.gate", qd);
        let q = self.act("q", qd);
        let kg = self.act("kg", kd);
        let vg = self.act("vg", kd);
        let at = self.act("at", qd);
        let kc = self.b.tensor(
            &format!("kv.{layer}.k"),
            u64::from(self.decode_slots) * kd as u64 * self.ctx as u64 * 2,
        );
        let vc = self.b.tensor(
            &format!("kv.{layer}.v"),
            u64::from(self.decode_slots) * kd as u64 * self.ctx as u64 * 2,
        );
        let qn = self.weight(&format!("{p}.q_norm.weight"), c.hd as u64);
        let kn = self.weight(&format!("{p}.k_norm.weight"), c.hd as u64);

        let stacked_qkv = self.prefill || self.decode_cublaslt;
        let idx_dim = (c.idx_heads + c.idx_kv_heads) * c.idx_hd;
        let qkvi_width = 2 * qd + 2 * kd + if self.use_qsa { idx_dim } else { 0 };
        let (dq, dk, dv, qkvi_buf) = if !stacked_qkv {
            let wq = self.weight(
                &format!("{p}.q_proj.weight"),
                (2 * qd) as u64 * c.hidden as u64,
            );
            let wk = self.weight(&format!("{p}.k_proj.weight"), kd as u64 * c.hidden as u64);
            let wv = self.weight(&format!("{p}.v_proj.weight"), kd as u64 * c.hidden as u64);
            let d_qkv = self.b.emit(DevOp::GemvQkv, self.b.all(), &[dep], |d| {
                d.t[..7].copy_from_slice(&[packed, hn, wq, kg, wk, vg, wv]);
                d.i[..5].copy_from_slice(&[self.batch, 2 * qd, c.hidden, kd, kd]);
            });
            let ds = self
                .b
                .emit(DevOp::QwenQGateSplit, self.b.all(), &[d_qkv], |d| {
                    d.t[..4].copy_from_slice(&[qg, gate, packed, self.active]);
                    d.i[..3].copy_from_slice(&[c.heads, c.hd, self.batch]);
                });
            let dq = self.headnorm(q, qg, qn, c.heads, false, true, ds);
            let dk = self.headnorm(kc, kg, kn, c.kv_heads, true, true, dq);
            let dv = self.headnorm(vc, vg, TENSOR_NONE, c.kv_heads, true, false, dk);
            (dq, dk, dv, TENSOR_NONE)
        } else {
            // Stack [q_proj | k_proj | v_proj (| index_qk_proj)] into ONE N-concatenated
            // projection (9856 x 2048): eliminates 30 decode + 30 prefill launches across 10 QSA layers!
            let qkvi = self.act("qsa.qkvi", qkvi_width);
            let w_cat = if self.use_qsa {
                derive(&[
                    format!("{p}.q_proj.weight"),
                    format!("{p}.k_proj.weight"),
                    format!("{p}.v_proj.weight"),
                    format!("{p}.indexer.index_qk_proj.weight"),
                ])
            } else {
                derive(&[
                    format!("{p}.q_proj.weight"),
                    format!("{p}.k_proj.weight"),
                    format!("{p}.v_proj.weight"),
                ])
            };
            let d_proj = self.proj(qkvi, hn, &w_cat, qkvi_width, c.hidden, dep);
            (d_proj, d_proj, d_proj, qkvi)
        };

        // QSA sparse-attention indexer (active when ctx > indexer_budget).
        let (d_idx_ready, idx_top, budget_blks, dq, dk, dv) = if self.use_qsa {
            let max_blks = self.ctx / c.idx_compress;
            let budget_blks = c.idx_budget / c.idx_compress;
            let idx_q = self.act("qsa.q", c.idx_heads * c.idx_hd);
            let idx_scores = self.act_f32("qsa.scores", max_blks);
            let idx_top = self
                .b
                .tensor("act.qsa.top", self.batch as u64 * budget_blks as u64 * 4);
            let idx_k = self.b.tensor(
                &format!("state.qwen.{layer}.idx_k"),
                u64::from(self.decode_slots) * max_blks as u64 * c.idx_hd as u64 * 2,
            );
            let idx_tail = self.b.tensor(
                &format!("state.qwen.{layer}.idx_tail"),
                u64::from(self.decode_slots)
                    * (c.idx_compress - 1) as u64
                    * c.idx_hd as u64
                    * 2,
            );
            let w_qn = self.weight(&format!("{p}.indexer.q_layernorm.weight"), c.idx_hd as u64);
            let w_kn = self.weight(&format!("{p}.indexer.k_layernorm.weight"), c.idx_hd as u64);
            let (idx_src, idx_stride, idx_q_col, idx_k_col, dq_f, dk_f, dv_f) = if !stacked_qkv {
                let idx_qk = self.act("qsa.qk", idx_dim);
                let d_iqk = self.proj(
                    idx_qk,
                    hn,
                    &format!("{p}.indexer.index_qk_proj.weight"),
                    idx_dim,
                    c.hidden,
                    dv,
                );
                (idx_qk, idx_dim, 0u32, 0u32, dq, dk, d_iqk)
            } else {
                let ds = self
                    .b
                    .emit(DevOp::QwenQGateSplit, self.b.all(), &[dv], |d| {
                        d.t[..4].copy_from_slice(&[qg, gate, qkvi_buf, self.active]);
                        d.i[..4].copy_from_slice(&[c.heads, c.hd, self.batch, qkvi_width]);
                    });
                let dq_n = self.headnorm(q, qg, qn, c.heads, false, true, ds);
                let dk_n = self.headnorm_pitched(
                    kc,
                    qkvi_buf,
                    kn,
                    c.kv_heads,
                    true,
                    true,
                    qkvi_width | ((2 * qd) << 16),
                    dq_n,
                );
                let dv_n = self.headnorm_pitched(
                    vc,
                    qkvi_buf,
                    TENSOR_NONE,
                    c.kv_heads,
                    true,
                    false,
                    qkvi_width | ((2 * qd + kd) << 16),
                    dk_n,
                );
                let idx_col = 2 * qd + 2 * kd;
                (
                    qkvi_buf,
                    qkvi_width,
                    idx_col,
                    idx_col + c.idx_heads * c.idx_hd,
                    dq_n,
                    dk_n,
                    dv_n,
                )
            };
            let d_iq = self.b.emit(DevOp::Qwen4Qsa, self.b.all(), &[dv_f], |d| {
                d.t[..7].copy_from_slice(&[
                    idx_q,
                    idx_src,
                    w_qn,
                    self.cos,
                    self.sin,
                    self.pos,
                    self.active,
                ]);
                d.i[..6].copy_from_slice(&[
                    self.batch,
                    c.idx_heads,
                    c.idx_hd,
                    c.rotary,
                    idx_stride,
                    0,
                ]);
                d.f[0] = c.eps;
                d.f[1] = 1.0;
                d.j[1] = idx_q_col;
            });
            let d_ik = self.b.emit(DevOp::Qwen4Qsa, self.b.all(), &[d_iq], |d| {
                d.t.copy_from_slice(&[
                    idx_k,
                    idx_tail,
                    idx_src,
                    w_kn,
                    self.cos,
                    self.sin,
                    self.pos,
                    if self.prefill { TENSOR_NONE } else { self.active },
                ]);
                d.i.copy_from_slice(&[
                    max_blks,
                    c.idx_hd,
                    self.batch,
                    c.rotary,
                    u32::from(self.prefill),
                    1,
                    0,
                    idx_stride,
                ]);
                d.f[0] = c.eps;
                d.f[1] = 1.0;
                d.j[1] = idx_k_col;
            });
            let lp = if self.prefill { self.pos } else { self.kvlen };
            let aux = if self.prefill { TENSOR_NONE } else { self.active };
            let d_sc = self.b.emit(DevOp::Qwen4Qsa, self.b.all(), &[d_ik], |d| {
                d.t[..5].copy_from_slice(&[idx_scores, idx_q, idx_k, lp, aux]);
                d.i[..6].copy_from_slice(&[
                    self.batch,
                    max_blks,
                    budget_blks,
                    c.idx_heads,
                    u32::from(self.prefill),
                    2,
                ]);
                d.f[0] = 1.0 / (c.idx_hd as f32).sqrt();
            });
            let d_top = self.b.emit(DevOp::Qwen4Qsa, self.b.all(), &[d_sc], |d| {
                d.t[..4].copy_from_slice(&[idx_top, idx_scores, lp, aux]);
                d.i[..6].copy_from_slice(&[
                    self.batch,
                    max_blks,
                    budget_blks,
                    0,
                    u32::from(self.prefill),
                    3,
                ]);
            });
            (d_top, idx_top, budget_blks, dq_f, dk_f, dv_f)
        } else {
            let (dq_f, dk_f, dv_f) = if !stacked_qkv {
                (dq, dk, dv)
            } else {
                let ds = self
                    .b
                    .emit(DevOp::QwenQGateSplit, self.b.all(), &[dv], |d| {
                        d.t[..4].copy_from_slice(&[qg, gate, qkvi_buf, self.active]);
                        d.i[..4].copy_from_slice(&[c.heads, c.hd, self.batch, qkvi_width]);
                    });
                let dq_n = self.headnorm(q, qg, qn, c.heads, false, true, ds);
                let dk_n = self.headnorm_pitched(
                    kc,
                    qkvi_buf,
                    kn,
                    c.kv_heads,
                    true,
                    true,
                    qkvi_width | ((2 * qd) << 16),
                    dq_n,
                );
                let dv_n = self.headnorm_pitched(
                    vc,
                    qkvi_buf,
                    TENSOR_NONE,
                    c.kv_heads,
                    true,
                    false,
                    qkvi_width | ((2 * qd + kd) << 16),
                    dk_n,
                );
                (dq_n, dk_n, dv_n)
            };
            (dv_f, TENSOR_NONE, 0, dq_f, dk_f, dv_f)
        };

        let ns = if self.prefill && self.gen_attention {
            1
        } else if !self.prefill && self.use_qsa {
            let q_grp = if self.batch <= 2 { 1 } else { 4 };
            let warps_per_split = self.batch * (c.heads / q_grp);
            let target_warps = self.b.n_cu() * 8;
            target_warps.div_ceil(warps_per_split.max(1)).clamp(2, 32)
        } else {
            nsplit_for(
                self.ctx,
                c.heads,
                c.kv_heads,
                self.batch,
                self.b.n_cu(),
                self.prefill,
            )
        };
        let opart = self.b.tensor(
            "act.opart",
            self.batch as u64 * c.heads as u64 * ns as u64 * c.hd as u64 * 4,
        );
        let ml = self.b.tensor(
            "act.ml",
            self.batch as u64 * c.heads as u64 * ns as u64 * 8,
        );
        let scale = 1.0 / (c.hd as f32).sqrt();
        let dm = if self.prefill {
            let da = self
                .b
                .emit(DevOp::FlashPrefill, self.b.all(), &[dq, dk, dv], |d| {
                    d.t[..5].copy_from_slice(&[opart, ml, q, kc, vc]);
                    if ns == 1 {
                        d.t[5] = at;
                    }
                    d.i[..8].copy_from_slice(&[
                        self.batch,
                        self.batch,
                        c.heads,
                        c.kv_heads,
                        0,
                        0,
                        c.hd,
                        ns,
                    ]);
                    d.f[0] = scale;
                    d.j[0] = self.ctx;
                    d.j[1] = u32::MAX;
                });
            if self.gen_attention {
                self.b.isolate(da);
            }
            let d_dense = if ns == 1 {
                da
            } else {
                self.b.emit(DevOp::FlashMerge, self.b.all(), &[da], |d| {
                    d.t[..3].copy_from_slice(&[at, opart, ml]);
                    d.i[..4].copy_from_slice(&[self.batch, c.heads, ns, c.hd]);
                })
            };
            if self.use_qsa {
                self.b
                    .emit(DevOp::Qwen4Qsa, self.b.all(), &[d_dense, d_idx_ready], |d| {
                        d.t[..7].copy_from_slice(&[
                            at,
                            q,
                            kc,
                            vc,
                            idx_top,
                            self.pos,
                            TENSOR_NONE,
                        ]);
                        d.i.copy_from_slice(&[
                            self.batch,
                            c.heads,
                            c.kv_heads,
                            self.ctx,
                            1,
                            4,
                            0,
                            budget_blks,
                        ]);
                        d.f[0] = scale;
                        d.j[0] = 1;
                    })
            } else {
                d_dense
            }
        } else if self.use_qsa {
            let da = self
                .b
                .emit(DevOp::Qwen4Qsa, self.b.all(), &[d_idx_ready], |d| {
                    d.t.copy_from_slice(&[
                        opart,
                        q,
                        kc,
                        vc,
                        idx_top,
                        self.kvlen,
                        self.active,
                        ml,
                    ]);
                    d.i.copy_from_slice(&[
                        self.batch,
                        c.heads,
                        c.kv_heads,
                        self.ctx,
                        0,
                        4,
                        0,
                        budget_blks,
                    ]);
                    d.f[0] = scale;
                    d.j[0] = ns;
                });
            self.b.emit(DevOp::Qwen4Qsa, self.b.all(), &[da], |d| {
                d.t[..5].copy_from_slice(&[at, opart, ml, gate, self.active]);
                d.i[..6].copy_from_slice(&[self.batch, c.heads, ns, c.hd, 0, 6]);
            })
        } else {
            let da = self
                .b
                .emit(DevOp::FlashDecode, self.b.all(), &[dq, dk, dv], |d| {
                    d.t[..6].copy_from_slice(&[opart, ml, q, kc, vc, self.kvlen]);
                    d.i.copy_from_slice(&[
                        self.batch,
                        c.heads,
                        c.kv_heads,
                        self.ctx,
                        0,
                        ns,
                        c.hd,
                        u32::MAX,
                    ]);
                    d.f[0] = scale;
                });
            self.b.emit(DevOp::FlashMerge, self.b.all(), &[da], |d| {
                d.t[..3].copy_from_slice(&[at, opart, ml]);
                d.i[..4].copy_from_slice(&[self.batch, c.heads, ns, c.hd]);
            })
        };
        let dg = if !self.prefill && self.use_qsa {
            dm
        } else {
            self.b
                .emit(DevOp::QwenSigmoidGate, self.b.all(), &[dm], |d| {
                    d.t[..4].copy_from_slice(&[at, at, gate, self.active]);
                    d.i[..2].copy_from_slice(&[qd, self.batch]);
                })
        };
        self.proj(mixed, at, &format!("{p}.o_proj.weight"), c.hidden, qd, dg)
    }

    fn moe_ffn(
        &mut self,
        layer: usize,
        x: u32,
        out: u32,
        h: u32,
        inj_mlp: u32,
        next_gamma_name: Option<&str>,
        dep: u32,
    ) -> (u32, bool) {
        let c = self.c;
        let p = format!("{}layers.{layer}.mlp", c.prefix);

        // Bind checkpoint expert tensors (BF16 fused or block-128 FP8 packed) + shared expert
        // weights so plowrt uploads them and fills moe.ewt.{layer} (+ moe.est.{layer} for FP8).
        let can_fuse_shared = c.shared_inter == c.moe_inter;
        let ewt_entries = if can_fuse_shared { c.n_exp + 1 } else { c.n_exp };
        let est = if c.fp8_moe {
            assert!(
                c.moe_inter % 128 == 0 && c.hidden % 128 == 0,
                "qwen4_moe block-128 FP8 requires moe_inter and hidden divisible by 128"
            );
            let _w_gu = self.b.tensor(
                &format!("fp8/qwen4.layers.{layer}.mlp.experts.gate_up_proj"),
                c.n_exp as u64 * (2 * c.moe_inter) as u64 * c.hidden as u64,
            );
            let _s_gu = self.b.tensor(
                &format!("fp8/qwen4.layers.{layer}.mlp.experts.gate_up_proj_scale_inv"),
                c.n_exp as u64 * ((2 * c.moe_inter) / 128) as u64 * (c.hidden / 128) as u64 * 4,
            );
            let _w_dn = self.b.tensor(
                &format!("fp8/qwen4.layers.{layer}.mlp.experts.down_proj"),
                c.n_exp as u64 * c.hidden as u64 * c.moe_inter as u64,
            );
            let _s_dn = self.b.tensor(
                &format!("fp8/qwen4.layers.{layer}.mlp.experts.down_proj_scale_inv"),
                c.n_exp as u64 * (c.hidden / 128) as u64 * (c.moe_inter / 128) as u64 * 4,
            );
            self.b
                .tensor(&format!("moe.est.{layer}"), ewt_entries as u64 * 16)
        } else {
            let _w_gu = self.weight(
                &format!("{p}.experts.gate_up_proj"),
                c.n_exp as u64 * (2 * c.moe_inter) as u64 * c.hidden as u64,
            );
            let _w_dn = self.weight(
                &format!("{p}.experts.down_proj"),
                c.n_exp as u64 * c.hidden as u64 * c.moe_inter as u64,
            );
            TENSOR_NONE
        };
        let _w_sg_proj = self.weight(
            &format!("{p}.shared_expert.gate_proj.weight"),
            c.shared_inter as u64 * c.hidden as u64,
        );
        let _w_su_proj = self.weight(
            &format!("{p}.shared_expert.up_proj.weight"),
            c.shared_inter as u64 * c.hidden as u64,
        );
        let _w_sd_proj = self.weight(
            &format!("{p}.shared_expert.down_proj.weight"),
            c.hidden as u64 * c.shared_inter as u64,
        );
        let w_sg = self.weight(&format!("{p}.shared_expert_gate.weight"), c.hidden as u64);
        let ewt = self
            .b
            .tensor(&format!("moe.ewt.{layer}"), ewt_entries as u64 * 16);
        if can_fuse_shared {
            let _sgu = self.b.tensor(
                &format!("moe.sgu.{layer}"),
                (2 * c.shared_inter) as u64 * c.hidden as u64 * 2,
            );
        }

        let grp = emit_config::active().gemma_moe_dec_group.filter(|&m| m > 0);
        let grouped_active = !self.prefill && grp.is_some_and(|min| self.batch >= min);
        // Fuse shared_expert as slot #256 on ALL decode rungs (both narrow & grouped compact MoE),
        // eliminating 3 shared-expert cuBLASLt launches + Glu + combine + inject_norm per layer!
        let fuse_shared = !self.prefill && can_fuse_shared;
        let tab_k = if can_fuse_shared { c.top_k + 1 } else { c.top_k };

        // 1. Router logits -> softmax top-k (normalized; + fused shared slot on narrow decode).
        let rlogit = self.act("moe.rlogit", c.n_exp);
        let tab = self
            .b
            .tensor("act.moe.tab", self.batch as u64 * tab_k as u64 * 8);
        let drl = self.proj(rlogit, x, &format!("{p}.gate.weight"), c.n_exp, c.hidden, dep);
        let droute = if fuse_shared {
            self.b
                .emit(DevOp::MoeRouterTopkPf, self.b.all(), &[drl], |d| {
                    d.t[..4].copy_from_slice(&[tab, rlogit, x, w_sg]);
                    // flags = 2|16: softmax + norm_topk_prob + append shared slot (eid=n_exp, gate=sigmoid(x·w_sg)).
                    d.i[..6].copy_from_slice(&[0, c.n_exp, c.top_k, 2 | 16, self.batch, c.hidden]);
                    d.f[0] = 1.0;
                })
        } else {
            self.b
                .emit(DevOp::MoeRouterTopkPf, self.b.all(), &[drl], |d| {
                    d.t[..4].copy_from_slice(&[tab, rlogit, TENSOR_NONE, TENSOR_NONE]);
                    // flags = 2: softmax (bit 0 = 0) + norm_topk_prob (bit 1 = 1), bf16 logits (bit 3 = 0).
                    d.i[..5].copy_from_slice(&[0, c.n_exp, c.top_k, 2, self.batch]);
                    d.f[0] = 1.0;
                })
        };

        // 2. Routed experts (+ shared expert #256 on narrow decode) -> f32 part [T * k, hidden].
        let part = self.b.tensor(
            "act.moe.part",
            self.batch as u64 * tab_k as u64 * c.hidden as u64 * 4,
        );
        if fuse_shared {
            let eff_k = c.top_k + 1;
            let eff_e = c.n_exp + 1;
            let nb = if self.batch > 1 { self.batch } else { 0 };
            let d_dn = if let Some(min) = grp {
                let total_pad = self.decode_slots as u64 * eff_k as u64 + eff_e as u64 * 128;
                let meta = self
                    .b
                    .tensor("act.moe.meta", (3 * eff_e + 2) as u64 * 4);
                let rowtok = self.b.tensor("act.moe.rowtok", total_pad * 4);
                let rowpart = self.b.tensor("act.moe.rowpart", total_pad * 4);
                let rowgate = self.b.tensor("act.moe.rowgate", total_pad * 4);
                let fug = self
                    .b
                    .tensor("act.moe.fug", total_pad * c.moe_inter as u64 * 2);
                let d_align = self
                    .b
                    .emit(DevOp::MoeAlignGemmaPf, vec![0], &[droute], |d| {
                        d.t[..5].copy_from_slice(&[meta, tab, rowtok, rowpart, rowgate]);
                        d.i[..4].copy_from_slice(&[self.batch, eff_e, eff_k, min]);
                    });
                let d_tab = if grouped_active { d_align } else { droute };
                let d_glu = self
                    .b
                    .emit(DevOp::MoeExpertGluGemma, self.b.all(), &[d_tab], |d| {
                        d.t[..4].copy_from_slice(&[fug, x, tab, ewt]);
                        d.t[4] = est;
                        d.t[6] = meta;
                        d.t[7] = rowtok;
                        d.i[..7].copy_from_slice(&[
                            eff_k,
                            c.moe_inter,
                            c.hidden,
                            eff_e,
                            1, // PLOW_ACT_SILU_
                            nb,
                            min,
                        ]);
                    });
                self.b
                    .emit(DevOp::MoeExpertDownGemma, self.b.all(), &[d_glu], |d| {
                        d.t[..4].copy_from_slice(&[part, fug, tab, ewt]);
                        d.t[4] = est;
                        d.t[5] = meta;
                        d.t[6] = rowpart;
                        d.t[7] = rowgate;
                        d.i[..7].copy_from_slice(&[
                            eff_k,
                            c.hidden,
                            c.moe_inter,
                            eff_e,
                            0,
                            nb,
                            min,
                        ]);
                    })
            } else {
                let mfu = self.b.tensor(
                    "act.moe.mfu",
                    self.batch as u64 * eff_k as u64 * c.moe_inter as u64 * 2,
                );
                let d_glu = self
                    .b
                    .emit(DevOp::MoeExpertGluGemma, self.b.all(), &[droute], |d| {
                        d.t[..4].copy_from_slice(&[mfu, x, tab, ewt]);
                        d.i[..7].copy_from_slice(&[
                            eff_k,
                            c.moe_inter,
                            c.hidden,
                            eff_e,
                            0,
                            nb,
                            1, // PLOW_ACT_SILU_
                        ]);
                    });
                self.b
                    .emit(DevOp::MoeExpertDownGemma, self.b.all(), &[d_glu], |d| {
                        d.t[..4].copy_from_slice(&[part, mfu, tab, ewt]);
                        d.i[..6].copy_from_slice(&[eff_k, c.hidden, c.moe_inter, eff_e, 0, nb]);
                    })
            };
            // Fused MoeSumInjectNorm (mode=12): sums part[0..9] directly into H + next H_norm.
            let hc_h = c.hc_hidden();
            let (h_norm, gamma) = if let Some(gname) = next_gamma_name {
                (self.act("hc.norm", hc_h), self.weight(gname, hc_h as u64))
            } else {
                (TENSOR_NONE, TENSOR_NONE)
            };
            let d_fin = self.b.emit(DevOp::Qwen4Hc, self.b.all(), &[d_dn], |d| {
                d.t[..6].copy_from_slice(&[h, part, inj_mlp, self.active, h_norm, gamma]);
                d.i[..5].copy_from_slice(&[self.batch, c.hidden, 12, c.hc_count, eff_k]);
                d.f[0] = 1.0 / (c.hc_count as f32);
                d.f[1] = c.eps;
            });
            return (d_fin, true);
        }

        let d_routed = if self.prefill {
            let total_pad = self.batch as u64 * c.top_k as u64 + c.n_exp as u64 * 128;
            let meta = self
                .b
                .tensor("act.moe.meta", (3 * c.n_exp + 2) as u64 * 4);
            let rowtok = self.b.tensor("act.moe.rowtok", total_pad * 4);
            let rowpart = self.b.tensor("act.moe.rowpart", total_pad * 4);
            let rowgate = self.b.tensor("act.moe.rowgate", total_pad * 4);
            let fug = self
                .b
                .tensor("act.moe.fug", total_pad * c.moe_inter as u64 * 2);
            let d_align = self
                .b
                .emit(DevOp::MoeAlignGemmaPf, vec![0], &[droute], |d| {
                    d.t[..5].copy_from_slice(&[meta, tab, rowtok, rowpart, rowgate]);
                    d.i[..3].copy_from_slice(&[self.batch, c.n_exp, c.top_k]);
                });
            let d_glu = self.b.emit(
                DevOp::MoeGroupGluGemmaPf,
                self.b.all(),
                &[d_align],
                |d| {
                    d.t[..5].copy_from_slice(&[fug, x, ewt, meta, rowtok]);
                    d.t[6] = est;
                    d.i[..3].copy_from_slice(&[c.moe_inter, c.hidden, c.n_exp]);
                    d.i[5] = 1; // PLOW_ACT_SILU_
                },
            );
            self.b
                .emit(DevOp::MoeGroupDownGemmaPf, self.b.all(), &[d_glu], |d| {
                    d.t[..6].copy_from_slice(&[part, fug, ewt, meta, rowpart, rowgate]);
                    d.t[6] = est;
                    d.i[..3].copy_from_slice(&[c.hidden, c.moe_inter, c.n_exp]);
                })
        } else {
            let nb = if self.batch > 1 { self.batch } else { 0 };
            if let Some(min) = grp {
                let total_pad = self.decode_slots as u64 * c.top_k as u64 + c.n_exp as u64 * 128;
                let meta = self
                    .b
                    .tensor("act.moe.meta", (3 * c.n_exp + 2) as u64 * 4);
                let rowtok = self.b.tensor("act.moe.rowtok", total_pad * 4);
                let rowpart = self.b.tensor("act.moe.rowpart", total_pad * 4);
                let rowgate = self.b.tensor("act.moe.rowgate", total_pad * 4);
                let fug = self
                    .b
                    .tensor("act.moe.fug", total_pad * c.moe_inter as u64 * 2);
                let d_align = self
                    .b
                    .emit(DevOp::MoeAlignGemmaPf, vec![0], &[droute], |d| {
                        d.t[..5].copy_from_slice(&[meta, tab, rowtok, rowpart, rowgate]);
                        d.i[..4].copy_from_slice(&[self.batch, c.n_exp, c.top_k, min]);
                    });
                let d_tab = if self.batch >= min { d_align } else { droute };
                let d_glu = self
                    .b
                    .emit(DevOp::MoeExpertGluGemma, self.b.all(), &[d_tab], |d| {
                        d.t[..4].copy_from_slice(&[fug, x, tab, ewt]);
                        d.t[6] = meta;
                        d.t[7] = rowtok;
                        d.i[..7].copy_from_slice(&[
                            c.top_k,
                            c.moe_inter,
                            c.hidden,
                            c.n_exp,
                            1, // PLOW_ACT_SILU_
                            nb,
                            min,
                        ]);
                    });
                self.b
                    .emit(DevOp::MoeExpertDownGemma, self.b.all(), &[d_glu], |d| {
                        d.t[..4].copy_from_slice(&[part, fug, tab, ewt]);
                        d.t[5] = meta;
                        d.t[6] = rowpart;
                        d.t[7] = rowgate;
                        d.i[..7].copy_from_slice(&[
                            c.top_k,
                            c.hidden,
                            c.moe_inter,
                            c.n_exp,
                            0,
                            nb,
                            min,
                        ]);
                    })
            } else {
                let mfu = self.b.tensor(
                    "act.moe.mfu",
                    self.batch as u64 * c.top_k as u64 * c.moe_inter as u64 * 2,
                );
                let d_glu = self
                    .b
                    .emit(DevOp::MoeExpertGluGemma, self.b.all(), &[droute], |d| {
                        d.t[..4].copy_from_slice(&[mfu, x, tab, ewt]);
                        d.i[..7].copy_from_slice(&[
                            c.top_k,
                            c.moe_inter,
                            c.hidden,
                            c.n_exp,
                            0,
                            nb,
                            1, // PLOW_ACT_SILU_
                        ]);
                    });
                self.b
                    .emit(DevOp::MoeExpertDownGemma, self.b.all(), &[d_glu], |d| {
                        d.t[..4].copy_from_slice(&[part, mfu, tab, ewt]);
                        d.i[..6].copy_from_slice(&[
                            c.top_k,
                            c.hidden,
                            c.moe_inter,
                            c.n_exp,
                            0,
                            nb,
                        ]);
                    })
            }
        };

        // 3. Shared expert + fused scalar sigmoid gate & MoE combine (Qwen4Hc mode=8).
        let s_fu = self.act("moe.s_fu", c.shared_inter);
        let s_out = self.act("moe.s_out", c.hidden);
        let d_sfu = if self.prefill || self.decode_cublaslt {
            let sg = self.act("moe.sg", c.shared_inter);
            let su = self.act("moe.su", c.shared_inter);
            let dg = self.proj(
                sg,
                x,
                &format!("{p}.shared_expert.gate_proj.weight"),
                c.shared_inter,
                c.hidden,
                d_routed,
            );
            let du = self.proj(
                su,
                x,
                &format!("{p}.shared_expert.up_proj.weight"),
                c.shared_inter,
                c.hidden,
                dg,
            );
            self.b.emit(DevOp::Glu, self.b.all(), &[du], |d| {
                d.t[..3].copy_from_slice(&[s_fu, sg, su]);
                d.i[..2].copy_from_slice(&[self.batch * c.shared_inter, 1]); // act=1 SiLU
            })
        } else {
            let wg = self.weight(
                &format!("{p}.shared_expert.gate_proj.weight"),
                c.shared_inter as u64 * c.hidden as u64,
            );
            let wu = self.weight(
                &format!("{p}.shared_expert.up_proj.weight"),
                c.shared_inter as u64 * c.hidden as u64,
            );
            self.b.emit(DevOp::GemvGlu, self.b.all(), &[d_routed], |d| {
                d.t[..3].copy_from_slice(&[s_fu, x, wg]);
                d.t[5] = wu;
                d.i[..3].copy_from_slice(&[self.batch, c.shared_inter, c.hidden]);
                d.i[5] = 1; // act=1 SiLU
            })
        };
        let d_sout = self.proj(
            s_out,
            s_fu,
            &format!("{p}.shared_expert.down_proj.weight"),
            c.hidden,
            c.shared_inter,
            d_sfu,
        );
        let d_comb = self.b.emit(DevOp::Qwen4Hc, self.b.all(), &[d_sout], |d| {
            d.t[..6].copy_from_slice(&[out, x, w_sg, self.active, s_out, part]);
            d.i[..4].copy_from_slice(&[self.batch, c.hidden, 8, c.top_k]);
        });
        (d_comb, false)
    }

    fn build(&mut self) {
        let c = self.c;
        let hc_h = c.hc_hidden();
        let x_embed = self.act("embed", c.hidden);
        let h = self.act("x", hc_h);
        let sub_in = self.act("sub_in", c.hidden);
        let sub_out = self.act("sub_out", c.hidden);

        let range = c.range();
        let mut dep = if c.block.is_some() {
            // Single-block harness drives `act.h` (or `act.x` expanded to `act.h`) directly.
            self.b.emit(DevOp::Nop, vec![0], &[], |_| {})
        } else {
            let embed = self.weight(
                &format!("{}embed_tokens.weight", c.prefix),
                c.vocab as u64 * c.hidden as u64,
            );
            let d_emb = self.b.emit(DevOp::Embed, self.b.all(), &[], |d| {
                d.t[..3].copy_from_slice(&[x_embed, embed, self.ids]);
                d.i[..2].copy_from_slice(&[self.batch, c.hidden]);
                d.f[0] = 1.0;
            });
            self.b.emit(DevOp::Qwen4Hc, self.b.all(), &[d_emb], |d| {
                d.t[..4].copy_from_slice(&[h, x_embed, TENSOR_NONE, self.active]);
                d.i[..4].copy_from_slice(&[self.batch, c.hidden, 0, c.hc_count]);
            })
        };

        let mut norm_ready = false;
        let end_layer = range.end;
        for layer in range {
            if c.ple_layer == Some(layer) {
                dep = self.ple_layer(layer, h, dep);
                norm_ready = false;
            }
            let attn_hc = format!("{}layers.{layer}.attn_hyper_connection", c.prefix);
            let (d_pre, inj_attn) = self.hc_pre(h, &attn_hc, sub_in, true, norm_ready, dep);
            let d_attn = if c.layers[layer] {
                self.full_attn(layer, sub_in, sub_out, d_pre)
            } else {
                self.linear_attn(layer, sub_in, sub_out, d_pre)
            };
            let mlp_hc = format!("{}layers.{layer}.mlp_hyper_connection", c.prefix);
            let d_inj1 = self.hc_inject_norm(
                h,
                sub_out,
                inj_attn,
                &format!("{mlp_hc}.hc_norm.weight"),
                d_attn,
            );
            let (d_mpre, inj_mlp) = self.hc_pre(h, &mlp_hc, sub_in, true, true, d_inj1);
            let next_layer = layer + 1;
            let next_gamma = if next_layer < end_layer && c.ple_layer != Some(next_layer) {
                Some(format!(
                    "{}layers.{next_layer}.attn_hyper_connection.hc_norm.weight",
                    c.prefix
                ))
            } else if next_layer == end_layer && c.block.is_none() {
                Some(format!("{}hyper_connection_mixer.hc_norm.weight", c.prefix))
            } else {
                None
            };
            let (d_moe, injected) =
                self.moe_ffn(layer, sub_in, sub_out, h, inj_mlp, next_gamma.as_deref(), d_mpre);
            if injected {
                dep = d_moe;
                norm_ready = next_gamma.is_some();
            } else if let Some(gname) = next_gamma {
                dep = self.hc_inject_norm(h, sub_out, inj_mlp, &gname, d_moe);
                norm_ready = true;
            } else {
                dep = self.hc_inject(h, sub_out, inj_mlp, d_moe);
                norm_ready = false;
            }
        }

        let logit_rows = if self.prefill { 1 } else { self.decode_slots };
        let logits = self
            .b
            .tensor("act.logits", logit_rows as u64 * c.vocab as u64 * 2);

        if c.block.is_some() {
            return;
        }

        // Final stream reduction (no trailing RMSNorm!).
        let final_hc = format!("{}hyper_connection_mixer", c.prefix);
        let (d_fin, _) = self.hc_pre(h, &final_hc, sub_in, false, norm_ready, dep);

        // LM head + argmax.
        let head_name = if c.tied {
            format!("{}embed_tokens.weight", c.prefix)
        } else {
            "lm_head.weight".into()
        };
        let w_head = self.weight(&head_name, c.vocab as u64 * c.hidden as u64);
        let amax_part = self.b.tensor(
            "act.amax",
            logit_rows as u64 * AMAX_BLOCKS as u64 * 8,
        );
        let dl = if self.prefill {
            self.b.emit(DevOp::Gemv, self.b.all(), &[d_fin], |d| {
                d.t[..3].copy_from_slice(&[logits, sub_in, w_head]);
                d.i[..5].copy_from_slice(&[1, c.vocab, c.hidden, 0, self.batch - 1]);
            })
        } else {
            self.b.emit(DevOp::Gemv, self.b.all(), &[d_fin], |d| {
                d.t[..3].copy_from_slice(&[logits, sub_in, w_head]);
                d.i[..3].copy_from_slice(&[self.batch, c.vocab, c.hidden]);
            })
        };
        let arg_rows = if self.prefill { 1 } else { self.batch };
        let da = self
            .b
            .emit(DevOp::Argmax, (0..AMAX_BLOCKS).collect(), &[dl], |d| {
                d.t[..2].copy_from_slice(&[amax_part, logits]);
                d.i[..2].copy_from_slice(&[c.vocab, arg_rows]);
            });
        self.b.emit(DevOp::ArgmaxFin, vec![0], &[da], |d| {
            d.t[..2].copy_from_slice(&[self.ids, amax_part]);
            d.i[..2].copy_from_slice(&[AMAX_BLOCKS, arg_rows]);
        });
    }
}

fn phase(
    c: &Config,
    ctx: u32,
    n_cu: u32,
    target: u32,
    batch: u32,
    decode_slots: u32,
    prefill: bool,
    tensors: Option<Vec<packet::devbuild::TensorDecl>>,
) -> Model {
    let mut b = Builder::new(n_cu);
    if let Some(tensors) = tensors {
        b.adopt_tensors(tensors);
    }
    b.set_tensor_dedup(true);
    b.force_uniseg();
    let has_ple = c.ple_layer.is_some_and(|l| c.range().contains(&l));
    let ids = b.tensor("in.ids", ctx as u64 * 4);
    // The loader derives max_ctx from in.pos's byte extent.
    let pos = b.tensor("in.pos", ctx as u64 * 4);
    let kvlen = b.tensor("in.kvlen", u64::from(decode_slots) * 4);
    let active = b.tensor("in.active", u64::from(decode_slots) * 4);
    let active = if prefill { TENSOR_NONE } else { active };
    let [gc, gs] = GenTensor::rope_pair(ctx, c.rotary, c.theta, 1.0, RopeScale::None);
    let cos = b.tensor_gen("in.cos_full", gc.byte_len(), gc);
    let sin = b.tensor_gen("in.sin_full", gs.byte_len(), gs);
    let ple_emb = if has_ple {
        b.tensor(
            "in.ple_emb",
            u64::from(batch.max(decode_slots)) * c.ple_embed_dim as u64 * 2,
        )
    } else {
        TENSOR_NONE
    };
    let cfg = emit_config::active();
    let decode_cublaslt = !prefill
        && cfg.decode_cublaslt
        && batch >= cfg.decode_cublaslt_min_rows.unwrap_or(1);
    let kv_interleave = cfg.qwen_kv_interleave;
    let use_qsa = ctx > c.idx_budget;
    let gen_attention = prefill
        && emit_config::rung::at(emit_config::rung::Rung::prefill(batch)).attn_library;
    Emit {
        c,
        b: &mut b,
        batch,
        decode_slots,
        ctx,
        prefill,
        ids,
        pos,
        kvlen,
        active,
        cos,
        sin,
        ple_emb,
        decode_cublaslt,
        kv_interleave,
        use_qsa,
        gen_attention,
    }
    .build();
    let tensors = b.tensors();
    let gen = b.gen_tensors();
    Model {
        n_cu,
        target,
        tensors,
        progs: vec![b.finish()],
        kv_row_insts: vec![],
        prog_t: vec![batch],
        gen,
    }
}

fn ladder(c: &Config, ctx: u32, n_cu: u32, target: u32, buckets: &[u32], rungs: &[u32]) -> Model {
    let decode_slots = *rungs.last().expect("decode rungs");
    let mut tensors = None;
    let mut progs = Vec::new();
    let mut gen: Vec<GenTensor> = Vec::new();
    let mut last = None;
    for (rows, prefill) in buckets
        .iter()
        .map(|&t| (t, true))
        .chain(rungs.iter().map(|&r| (r, false)))
    {
        let mut m = phase(c, ctx, n_cu, target, rows, decode_slots, prefill, tensors);
        tensors = Some(std::mem::take(&mut m.tensors));
        progs.push(m.progs.remove(0));
        for recipe in std::mem::take(&mut m.gen) {
            if !gen.iter().any(|g| g.tensor == recipe.tensor) {
                gen.push(recipe);
            }
        }
        last = Some(m);
    }
    let mut m = last.unwrap();
    m.tensors = tensors.unwrap();
    m.progs = progs;
    m.gen = gen;
    m.prog_t = buckets.iter().chain(rungs).copied().collect();
    m
}

pub(super) fn run(
    dir: &Path,
    ctx: u32,
    out: &str,
    n_cu: u32,
    tp: u32,
    block: Option<&str>,
    rope_gen: bool,
    arch: &str,
    gpu: &str,
    verify: Option<&VerifyHook>,
) {
    assert_eq!(
        arch, "sm_90a",
        "qwen4_moe native CUDA path currently requires sm_90a"
    );
    assert_eq!(tp, 1, "qwen4_moe tensor parallelism is not implemented");
    let rungs = emit_config::active().decode_rungs();
    let batch = *rungs.last().expect("decode rungs");
    assert!(ctx >= batch && n_cu >= AMAX_BLOCKS);

    let root: Value =
        serde_json::from_slice(&std::fs::read(dir.join("config.json")).expect("config.json"))
            .expect("Qwen4 config JSON");
    let mut c = Config::parse(&root);
    if let Some(spec) = block {
        c.block = Some(crate::block::parse_block(spec, c.layers.len()));
    }
    let target = packet::devbuild::gpu_fingerprint(gpu);
    let _target = EmitAmdGuard::set(false);

    let buckets: Vec<u32> = match emit_config::active().qwen_prefill.as_deref() {
        None | Some("0") => vec![],
        Some("1") => crate::with_always_rung(vec![128], ctx),
        Some(value) => {
            let mut b: Vec<u32> = value
                .split(',')
                .map(|v| {
                    v.parse()
                        .expect("PLOW_QWEN_PREFILL expects comma-separated rows")
                })
                .collect();
            b.sort_unstable();
            b.dedup();
            crate::with_always_rung(b, ctx)
        }
    };

    let mut m = ladder(&c, ctx, n_cu, target, &buckets, &rungs);

    let mut ignored = vec!["model.visual.", "mtp.", "ple.ple_embedding."];
    if ctx <= c.idx_budget {
        ignored.push("self_attn.indexer.");
    }
    validate_coverage(
        dir,
        &c.prefix,
        &m.tensors
            .iter()
            .flat_map(|t| {
                if t.name.starts_with(packet::names::CONCAT_PREFIX) {
                    DERIVED.with(|d| d.borrow()[&t.name].sources.clone())
                } else if let Some(rest) = t.name.strip_prefix("fp8/qwen4.") {
                    if let Some(base) = rest.strip_suffix(".gate_up_proj") {
                        (0..c.n_exp)
                            .flat_map(|e| {
                                [
                                    format!("{}{base}.{e}.gate_proj.weight", c.prefix),
                                    format!("{}{base}.{e}.up_proj.weight", c.prefix),
                                ]
                            })
                            .collect()
                    } else if let Some(base) = rest.strip_suffix(".gate_up_proj_scale_inv") {
                        (0..c.n_exp)
                            .flat_map(|e| {
                                [
                                    format!("{}{base}.{e}.gate_proj.weight_scale_inv", c.prefix),
                                    format!("{}{base}.{e}.up_proj.weight_scale_inv", c.prefix),
                                ]
                            })
                            .collect()
                    } else if let Some(base) = rest.strip_suffix(".down_proj") {
                        (0..c.n_exp)
                            .map(|e| format!("{}{base}.{e}.down_proj.weight", c.prefix))
                            .collect()
                    } else if let Some(base) = rest.strip_suffix(".down_proj_scale_inv") {
                        (0..c.n_exp)
                            .map(|e| format!("{}{base}.{e}.down_proj.weight_scale_inv", c.prefix))
                            .collect()
                    } else {
                        vec![t.name.clone()]
                    }
                } else {
                    vec![t
                        .name
                        .strip_prefix("lm.")
                        .map(|rest| format!("model.language_model.{rest}"))
                        .unwrap_or_else(|| t.name.clone())]
                }
            })
            .collect::<Vec<_>>(),
        c.block.clone(),
        &ignored,
        &[],
        &[],
    )
    .unwrap_or_else(|err| panic!("{err}"));

    if !rope_gen {
        m.bake_gen();
    }

    let mut sections = Vec::new();
    if let Some(derived) = derived_section(&m) {
        sections.push(derived);
    }
    let cfg = emit_config::active();
    if cfg.decode_cublaslt {
        sections.push(
            crate::dense_cublaslt::apply(&mut m).expect("Qwen4 cuBLASLt decode projections"),
        );
    }
    if cfg.prefill_cublaslt {
        let selected = crate::dense_cublaslt::apply_prefill(&mut m, &mut sections, arch)
            .expect("Qwen4 prefill projection segments");
        eprintln!("  cuBLASLt prefill: {selected} projection segments");
    }
    if cfg.moe_pf_lt {
        let selected = crate::dense_cublaslt::apply_moe_prefill(&mut m, &mut sections, arch)
            .expect("Qwen4 cuBLASLt MoE prefill");
        eprintln!("  cuBLASLt MoE prefill: {selected} segments");
    }
    if let Some(min) = cfg.gemma_moe_dec_group.filter(|&v| v > 0 && cfg.moe_dec_lt) {
        let selected = crate::dense_cublaslt::apply_moe_decode(&mut m, &mut sections, arch, min)
            .expect("Qwen4 cuBLASLt MoE decode");
        eprintln!("  cuBLASLt MoE decode: {selected} segments (from B={min})");
    }
    let out_path = Path::new(out);
    if !sections
        .iter()
        .any(|s| s.name == plow_asset::segment_roles::SECTION)
        && (0..packet::devbuild::decode_rung_lo(&m.prog_t)).any(|i| {
            emit_config::rung::at(emit_config::rung::Rung::prefill(m.prog_t[i])).attn_library
        })
    {
        sections.push(packet::devbuild::SectionData {
            kind: packet::devbuild::SECT_METADATA,
            name: plow_asset::segment_roles::SECTION.into(),
            data: serde_json::to_vec(
                &serde_json::json!({"version":1,"objects":{},"programs":[]}),
            )
            .unwrap(),
        });
    }
    let attn_lib = crate::library_attention::apply_output_object(&m, &mut sections, out_path)
        .unwrap_or_else(|error| panic!("library attention: {error}"));
    if attn_lib > 0 {
        eprintln!("  library prefill attention: {attn_lib} segments");
    }

    let lean = apply_verify_gate(&m, verify);
    let man = manifest::build_without_depth(&m, arch, &lean);
    crate::report_dispatch_audit(&man);
    let out = out_path;

    if cfg.emit_packed_prefill == Some(true) {
        let prefill_count = packet::devbuild::decode_rung_lo(&m.prog_t);
        let max_rows = m.prog_t[..prefill_count]
            .iter()
            .copied()
            .max()
            .expect("prefill buckets");
        let originals: Vec<u16> = m
            .gen
            .iter()
            .filter(|g| g.kind == packet::rope::GEN_TMAP_KV_PAIR)
            .map(|g| g.tensor as u16)
            .collect();
        let mut declare = |name: String, bytes: u64| {
            assert!(m.tensors.len() < packet::dev::TENSOR_NONE16 as usize);
            let h = m.tensors.len() as u16;
            m.tensors.push(packet::devbuild::TensorDecl {
                name,
                bytes,
                init: None,
            });
            h
        };
        let slot = declare("pf.request.slot".into(), u64::from(max_rows) * 4);
        let request = declare("pf.request.table".into(), (1 + 4 * u64::from(batch)) * 4);
        let maps: Vec<_> = originals
            .into_iter()
            .map(|original| plow_asset::packed_prefill::Map {
                original,
                slots: declare(format!("pf.request.maps.{original}"), 8 * u64::from(batch)),
            })
            .collect();
        let manifest = plow_asset::program::with_model(&m, |p| -> Result<_, String> {
            let live = plow_asset::live_kv::emit(p)?;
            let req = plow_asset::packed_prefill::Manifest {
                version: live.version,
                max_request_rows: Some(cfg.max_request_chunk.unwrap_or(max_rows)),
                stage_rows: None,
                stages: Vec::new(),
                slot,
                request,
                maps: maps.clone(),
                programs: p.programs[..p.prefill_count]
                    .iter()
                    .map(plow_asset::live_kv::program_digest)
                    .collect(),
            };
            req.validate(p, &live)?;
            Ok(req)
        })
        .unwrap_or_else(|error| panic!("packed request contract: {error}"));
        sections.push(packet::devbuild::SectionData {
            kind: packet::devbuild::SECT_METADATA,
            name: plow_asset::packed_prefill::SECTION.into(),
            data: serde_json::to_vec(&manifest).unwrap(),
        });
        let live = plow_asset::program::with_model(&m, plow_asset::live_kv::emit)
            .unwrap_or_else(|error| panic!("compiled LIVE KV geometry: {error}"));
        sections.push(packet::devbuild::SectionData {
            kind: packet::devbuild::SECT_METADATA,
            name: plow_asset::live_kv::SECTION.into(),
            data: serde_json::to_vec(&live).expect("serialize LIVE KV manifest"),
        });
    }

    crate::object_requirements::append(&m, &mut sections)
        .unwrap_or_else(|error| panic!("object requirements: {error}"));
    sections.push(crate::qwen35::recurrent_state_section(&m, batch));
    if c.block.is_none() {
        sections.push(crate::serve_section::section_for(dir));
        crate::abi_section::append(&m, &mut sections, arch, gpu);
    }

    let bytes = if let Some(range) = c.block.clone() {
        use plow_asset::*;
        let mixer = |layer: usize| if c.layers[layer] { "qsa" } else { "gdn" };
        let first = range.clone().find(|&l| c.layers[l]).unwrap_or(range.start);
        let full = c.layers[first];
        let desc = BlockDescriptor {
            model: dir.to_string_lossy().into_owned(),
            arch: "qwen4_moe".into(),
            layer: range.start as u32,
            kind: range
                .clone()
                .flat_map(|l| [mixer(l).to_string(), "moe_ffn".to_string()])
                .collect(),
            hidden: c.hc_hidden() as i64,
            dtype: "bf16".into(),
            dims: BlockDims {
                heads: Some(if full { c.heads } else { c.hv } as i64),
                head_dim: Some(if full { c.hd } else { c.dv } as i64),
                kv_heads: Some(if full { c.kv_heads } else { c.hk } as i64),
                ..Default::default()
            },
            dsa_role: None,
            inputs: vec![BlockTensor {
                name: "act.x".into(),
                shape: vec![Dim::Symbolic("T".into()), Dim::Fixed(c.hc_hidden() as i64)],
                dtype: "bf16".into(),
            }],
            outputs: vec![BlockTensor {
                name: "act.x".into(),
                shape: vec![Dim::Symbolic("T".into()), Dim::Fixed(c.hc_hidden() as i64)],
                dtype: "bf16".into(),
            }],
            carried_state: range
                .clone()
                .map(|layer| {
                    let full = c.layers[layer];
                    CarriedState {
                        role: if full { "kv" } else { "recurrent" }.into(),
                        tensors: if full {
                            vec![format!("kv.{layer}.k"), format!("kv.{layer}.v")]
                        } else {
                            vec![
                                format!("state.qwen.{layer}.conv"),
                                format!("state.qwen.{layer}.gdn"),
                            ]
                        },
                        layout: if full { "head_major" } else { "slot_major" }.into(),
                    }
                })
                .collect(),
            weights: BlockWeights {
                mode: "symlink".into(),
                ckpt: dir.to_string_lossy().into_owned(),
                prefix: format!("{}layers.{}.", c.prefix, range.start),
            },
            programs: BlockPrograms {
                prefill_buckets: m.prog_t[..m.prog_t.len() - rungs.len()]
                    .iter()
                    .map(|&x| x as i64)
                    .collect(),
                decode_t: batch as i64,
            },
        };
        let section =
            crate::block::write_block_descriptor(out.to_str().expect("output path"), &desc);
        sections.push(section);
        m.to_blob_v6(&sections)
    } else if !sections.is_empty() {
        m.to_blob_v6(&sections)
    } else {
        m.to_blob()
    };
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).expect("create output dir");
    }
    std::fs::write(out, &bytes).expect("write qwen4 packet");
    if !arch.is_empty() {
        crate::write_lean_receipts(out, &lean);
    }
    let mut man = man;
    man["runtime_requires"] = crate::dense_cublaslt::runtime_requires(&m, &sections);
    manifest::write_config_header(&out.with_file_name("plow_config.h"), &man)
        .expect("Qwen4 config header");
    std::fs::write(
        out.with_file_name("build.json"),
        serde_json::to_vec_pretty(&man).unwrap(),
    )
    .expect("Qwen4 build manifest");
    eprintln!(
        "qwen4_moe: {} layers ({} full, {} gdn), ple={:?}, prefill={buckets:?}, decode={rungs:?}, {:.1} KiB -> {}",
        c.range().len(),
        c.range().filter(|&l| c.layers[l]).count(),
        c.range().filter(|&l| !c.layers[l]).count(),
        c.ple_layer,
        bytes.len() as f64 / 1024.0,
        out.display()
    );
}
