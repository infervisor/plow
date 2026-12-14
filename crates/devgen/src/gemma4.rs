//! Bind the routed Gemma-4 checkpoint to the decoder's tensor roles.

use crate::tpu::{
    hlo::{Elem, Ty},
    plan::KvLayer,
    programs::{self, Planned},
    routed::{Layer, Model, Projection},
    weights::Weight,
};
use plow_asset::tpu_object::WeightPart;
use std::{collections::BTreeMap, path::Path};

/// Plan a checkpoint's set at `ctx` rows per slot with prefill chunks of at most
/// `widest_prefill` rows for TPU v6e. `slots` `None` takes as many as the device holds.
pub fn plan_tpu_checkpoint(
    hf_dir: &Path,
    slots: Option<u32>,
    ctx: u32,
    widest_prefill: u32,
) -> Result<Planned, String> {
    plan_tpu_checkpoint_for(
        hf_dir,
        &hwspec::google::tpu::TPU_V6E,
        slots,
        ctx,
        widest_prefill,
    )
}

/// Plan a checkpoint's set for the given Google TPU `spec`.
pub fn plan_tpu_checkpoint_for(
    hf_dir: &Path,
    spec: &hwspec::GpuSpec,
    slots: Option<u32>,
    ctx: u32,
    widest_prefill: u32,
) -> Result<Planned, String> {
    let model = routed_checkpoint(hf_dir)?;
    programs::plan_routed(model, spec, slots, ctx, widest_prefill)
}

fn routed_checkpoint(hf_dir: &Path) -> Result<Model, String> {
    let cfg_path = hf_dir.join("config.json");
    let bytes = std::fs::read(&cfg_path).map_err(|e| format!("{}: {e}", cfg_path.display()))?;
    let config =
        serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", cfg_path.display()))?;
    let cfg = routed_config(&config).map_err(|e| format!("{}: {e}", cfg_path.display()))?;
    if cfg.kv_shared != 0 || cfg.ple != 0 || !cfg.tied {
        return Err(format!(
            "{}: unsupported Gemma-4 features (kv_shared={}, ple={}, tied={})",
            hf_dir.display(),
            cfg.kv_shared,
            cfg.ple,
            cfg.tied
        ));
    }
    if cfg.rope_scale != packet::rope::RopeScale::None || (cfg.attn_scale - 1.0).abs() > 1e-6 {
        return Err(format!(
            "{}: unsupported rope_scale or non-unit attn_scale ({})",
            hf_dir.display(),
            cfg.attn_scale
        ));
    }
    let reader = crate::checkpoint::TensorReader::open_with_sidecars(hf_dir)?;
    let weights = inventory(&reader.tensors(), &cfg.prefix)?;
    let bindings = Bindings::new(&weights);
    let mut layers = Vec::with_capacity(cfg.layers as usize);
    for (l, &full) in cfg.is_full.iter().enumerate() {
        let prefix = format!("{}layers.{l}.", cfg.prefix);
        layers.push(bindings.layer(
            &prefix,
            KvLayer {
                full,
                kv_heads: if full { cfg.kvh_full } else { cfg.kvh_slide },
                head_dim: if full { cfg.hd_full } else { cfg.hd_slide },
            },
            if full {
                cfg.theta_full
            } else {
                cfg.theta_slide
            },
            if full { cfg.rope_frac_full } else { 1.0 },
            full && cfg.k_eq_v,
        )?);
    }
    let embedding = bindings.projection(&format!("{}embed_tokens", cfg.prefix))?;
    let output_norm = bindings.index(&format!("{}norm.weight", cfg.prefix))?;
    Ok(Model {
        weights,
        embedding,
        output_norm,
        hidden: i64::from(cfg.hidden),
        layers,
        eps: f64::from(cfg.eps),
        softcap: f64::from(cfg.softcap),
        top_k: i64::from(cfg.top_k),
        window: i64::from(cfg.window),
    })
}

fn routed_config(config: &serde_json::Value) -> Result<crate::config::Cfg, String> {
    let flat = match config["model_type"].as_str() {
        Some("gemma4") => false,
        Some("gemma4_text") => true,
        // Early exports carried the decoder fields in text_config without a family tag.
        None if config["text_config"]["layer_types"].is_array()
            && config["text_config"]["rope_parameters"].is_object()
            && config["text_config"]["model_type"]
                .as_str()
                .is_none_or(|mt| mt == "gemma4_text") =>
        {
            false
        }
        other => return Err(format!("unsupported routed decoder model_type {other:?}")),
    };
    let cfg = crate::config::cfg_gemma(config, flat);
    if !cfg.moe || cfg.top_k == 0 {
        return Err("routed Gemma-4 needs a nonempty expert selection".into());
    }
    Ok(cfg)
}

struct Bindings<'a>(BTreeMap<&'a str, usize>);

impl<'a> Bindings<'a> {
    fn new(weights: &'a [Weight]) -> Self {
        Self(
            weights
                .iter()
                .enumerate()
                .map(|(i, w)| (w.name.as_str(), i))
                .collect(),
        )
    }

    fn index(&self, name: &str) -> Result<usize, String> {
        self.0
            .get(name)
            .copied()
            .ok_or_else(|| format!("the checkpoint has no weight {name}"))
    }

    fn projection(&self, name: &str) -> Result<Projection, String> {
        let transposed = self.0.get(format!("cat/int8/{name}").as_str()).copied();
        Ok(Projection {
            weight: match transposed {
                Some(index) => index,
                None => self.index(&format!("int8/{name}.weight"))?,
            },
            transposed: transposed.is_some(),
            scale: self.index(&format!("int8/{name}.weight_scale"))?,
        })
    }

    fn layer(
        &self,
        prefix: &str,
        cache: KvLayer,
        theta: f64,
        rotating: f64,
        keys_as_values: bool,
    ) -> Result<Layer, String> {
        let weight = |suffix| self.index(&format!("{prefix}{suffix}"));
        let linear = |suffix| self.projection(&format!("{prefix}{suffix}"));
        Ok(Layer {
            cache,
            theta,
            rotating,
            input_norm: weight("input_layernorm.weight")?,
            q: linear("self_attn.q_proj")?,
            k: linear("self_attn.k_proj")?,
            v: if keys_as_values {
                None
            } else {
                Some(linear("self_attn.v_proj")?)
            },
            o: linear("self_attn.o_proj")?,
            q_norm: weight("self_attn.q_norm.weight")?,
            k_norm: weight("self_attn.k_norm.weight")?,
            attention_output_norm: weight("post_attention_layernorm.weight")?,
            dense_input_norm: weight("pre_feedforward_layernorm.weight")?,
            gate: linear("mlp.gate_proj")?,
            up: linear("mlp.up_proj")?,
            down: linear("mlp.down_proj")?,
            dense_output_norm: weight("post_feedforward_layernorm_1.weight")?,
            router_scale: weight("router.scale")?,
            router: weight("router.proj.weight")?,
            expert_scale: weight("router.per_expert_scale")?,
            expert_input_norm: weight("pre_feedforward_layernorm_2.weight")?,
            experts: self.index(&format!("cat/int8/{prefix}experts"))?,
            gate_up_scale: self.index(&format!("int8/{prefix}experts.gate_up_proj_scale"))?,
            down_scale: self.index(&format!("int8/{prefix}experts.down_proj_scale"))?,
            expert_output_norm: weight("post_feedforward_layernorm_2.weight")?,
            ff_output_norm: weight("post_feedforward_layernorm.weight")?,
            residual_scale: weight("layer_scalar")?,
        })
    }
}

const TWIN: &str = "int8/";

fn elem(safetensors: &str) -> Result<Elem, String> {
    match safetensors {
        "BF16" => Ok(Elem::Bf16),
        "F32" => Ok(Elem::F32),
        "I8" => Ok(Elem::I8),
        "F8_E4M3" => Ok(Elem::F8E4M3Fn),
        other => Err(format!("checkpoint element type {other} has no TPU form")),
    }
}

/// The weights of the model under `prefix`, sorted by name. `tensors` is every checkpoint tensor:
/// name to (safetensors dtype, shape).
fn inventory(
    tensors: &BTreeMap<String, (String, Vec<i64>)>,
    prefix: &str,
) -> Result<Vec<Weight>, String> {
    let twin_prefix = format!("{TWIN}{prefix}");
    let meta: BTreeMap<&str, (Elem, &[i64])> = tensors
        .iter()
        .filter(|(name, _)| name.starts_with(prefix) || name.starts_with(&twin_prefix))
        .map(|(name, (dtype, shape))| Ok((name.as_str(), (elem(dtype)?, shape.as_slice()))))
        .collect::<Result<_, String>>()?;
    let loaded: Vec<&str> = meta
        .keys()
        .copied()
        .filter(|name| !meta.contains_key(format!("{TWIN}{name}").as_str()))
        .collect();

    let part = |name: &str, transposed: bool| WeightPart {
        name: name.to_string(),
        transposed,
    };
    let mut cats: Vec<Weight> = Vec::new();
    for &gate_up in loaded
        .iter()
        .filter(|n| n.ends_with("experts.gate_up_proj"))
    {
        let base = gate_up.strip_suffix(".gate_up_proj").expect("filtered");
        let down = format!("{base}.down_proj");
        let (dtype, gu) = meta[gate_up];
        let Some(&(dn_dtype, dn)) = meta.get(down.as_str()) else {
            return Err(format!("{gate_up} has no {down}"));
        };
        if dn_dtype != dtype {
            return Err(format!(
                "{gate_up} ({dtype:?}) and {down} ({dn_dtype:?}) have different dtypes"
            ));
        }
        let (&[experts, rows, hidden], &[dn_experts, dn_hidden, inter]) = (gu, dn) else {
            return Err(format!("{gate_up}: expert weights are not rank 3"));
        };
        if dn_experts != experts || dn_hidden != hidden || rows != 2 * inter {
            return Err(format!(
                "{gate_up} {gu:?} and {down} {dn:?} have incompatible expert dimensions"
            ));
        }
        cats.push(Weight {
            name: format!("cat/{base}"),
            ty: Ty::new(dtype, &[experts, rows + inter, hidden]),
            parts: vec![part(gate_up, false), part(&down, true)],
        });
    }
    for &down in loaded
        .iter()
        .filter(|n| n.starts_with(TWIN) && n.ends_with(".mlp.down_proj.weight"))
    {
        let (dtype, &[out, inp]) = meta[down] else {
            return Err(format!("{down}: not a matrix"));
        };
        if inp % 128 != 0 {
            cats.push(Weight {
                name: format!("cat/{}", down.strip_suffix(".weight").expect("filtered")),
                ty: Ty::new(dtype, &[inp, out]),
                parts: vec![part(down, true)],
            });
        }
    }

    let in_a_cat = |name: &str| cats.iter().any(|c| c.parts.iter().any(|p| p.name == name));
    let mut out: Vec<Weight> = loaded
        .iter()
        .filter(|name| !in_a_cat(name))
        .map(|&name| Weight {
            name: name.to_string(),
            ty: Ty::new(meta[name].0, meta[name].1),
            parts: Vec::new(),
        })
        .collect();
    out.extend(cats);
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const H: i64 = 256;

    fn cache(full: bool) -> KvLayer {
        KvLayer {
            full,
            kv_heads: if full { 1 } else { 2 },
            head_dim: if full { 256 } else { 128 },
        }
    }

    pub(crate) fn model() -> Model {
        let weights = weights();
        let bindings = Bindings::new(&weights);
        Model {
            embedding: bindings.projection("m.embed_tokens").unwrap(),
            output_norm: bindings.index("m.norm.weight").unwrap(),
            hidden: H,
            layers: [(false, 1e4, 1.0), (true, 1e6, 0.25)]
                .into_iter()
                .enumerate()
                .map(|(i, (full, theta, rotating))| {
                    bindings
                        .layer(
                            &format!("m.layers.{i}."),
                            cache(full),
                            theta,
                            rotating,
                            full,
                        )
                        .unwrap()
                })
                .collect(),
            weights,
            eps: 1e-6,
            softcap: 30.0,
            top_k: 2,
            window: 16,
        }
    }

    fn weights() -> Vec<Weight> {
        let mut out = Vec::new();
        let mut add = |name: String, elem, shape: &[i64]| {
            out.push(Weight {
                name,
                ty: Ty::new(elem, shape),
                parts: Vec::new(),
            })
        };
        add("int8/m.embed_tokens.weight".into(), Elem::I8, &[512, H]);
        add("int8/m.embed_tokens.weight_scale".into(), Elem::F32, &[512]);
        add("m.norm.weight".into(), Elem::Bf16, &[H]);
        for (l, hd, kh) in [(0, 128, 2), (1, 256, 1)] {
            let p = format!("m.layers.{l}.");
            let mut twin = |name: &str, o: i64, i: i64| {
                add(format!("int8/{p}{name}.weight"), Elem::I8, &[o, i]);
                add(format!("int8/{p}{name}.weight_scale"), Elem::F32, &[o]);
            };
            twin("self_attn.q_proj", 4 * hd, H);
            twin("self_attn.k_proj", kh * hd, H);
            if l == 0 {
                twin("self_attn.v_proj", kh * hd, H);
            }
            twin("self_attn.o_proj", H, 4 * hd);
            twin("mlp.gate_proj", 96, H);
            twin("mlp.up_proj", 96, H);
            add(format!("cat/int8/{p}mlp.down_proj"), Elem::I8, &[96, H]);
            add(
                format!("int8/{p}mlp.down_proj.weight_scale"),
                Elem::F32,
                &[H],
            );
            add(format!("cat/int8/{p}experts"), Elem::I8, &[8, 48, H]);
            add(
                format!("int8/{p}experts.gate_up_proj_scale"),
                Elem::F32,
                &[8, 32],
            );
            add(
                format!("int8/{p}experts.down_proj_scale"),
                Elem::F32,
                &[8, H],
            );
            for name in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm_1",
                "pre_feedforward_layernorm_2",
                "post_feedforward_layernorm_2",
                "post_feedforward_layernorm",
            ] {
                add(format!("{p}{name}.weight"), Elem::Bf16, &[H]);
            }
            add(format!("{p}self_attn.q_norm.weight"), Elem::Bf16, &[hd]);
            add(format!("{p}self_attn.k_norm.weight"), Elem::Bf16, &[hd]);
            add(format!("{p}router.scale"), Elem::Bf16, &[H]);
            add(format!("{p}router.proj.weight"), Elem::Bf16, &[8, H]);
            add(format!("{p}router.per_expert_scale"), Elem::Bf16, &[8]);
            add(format!("{p}layer_scalar"), Elem::Bf16, &[1]);
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    #[test]
    fn unrelated_text_config_is_refused_before_weight_binding() {
        let config = serde_json::json!({"model_type":"other","text_config":{}});
        assert!(matches!(routed_config(&config), Err(e) if e.contains("other")));
    }

    #[test]
    fn only_a_declared_shared_value_can_omit_its_projection() {
        let weights = weights();
        let bindings = Bindings::new(&weights);
        let layer = |shared| bindings.layer("m.layers.1.", cache(true), 1e6, 0.25, shared);
        assert!(layer(true).unwrap().v.is_none());
        assert!(layer(false)
            .unwrap_err()
            .contains("self_attn.v_proj.weight"));
    }

    fn tensors(list: &[(&str, &str, &[i64])]) -> BTreeMap<String, (String, Vec<i64>)> {
        list.iter()
            .map(|(n, d, s)| (n.to_string(), (d.to_string(), s.to_vec())))
            .collect()
    }

    #[test]
    fn twins_replace_originals_and_kernel_blocks_are_assembled() {
        let t = tensors(&[
            ("m.norm.weight", "BF16", &[2816]),
            ("m.layers.0.self_attn.q_proj.weight", "BF16", &[4096, 2816]),
            (
                "int8/m.layers.0.self_attn.q_proj.weight",
                "I8",
                &[4096, 2816],
            ),
            (
                "int8/m.layers.0.self_attn.q_proj.weight_scale",
                "F32",
                &[4096],
            ),
            ("m.layers.0.mlp.down_proj.weight", "BF16", &[2816, 2112]),
            ("int8/m.layers.0.mlp.down_proj.weight", "I8", &[2816, 2112]),
            ("int8/m.layers.0.mlp.down_proj.weight_scale", "F32", &[2816]),
            ("m.layers.0.mlp.up_proj.weight", "BF16", &[2112, 2816]),
            ("int8/m.layers.0.mlp.up_proj.weight", "I8", &[2112, 2816]),
            (
                "int8/m.layers.0.experts.gate_up_proj",
                "I8",
                &[128, 1408, 2816],
            ),
            ("int8/m.layers.0.experts.down_proj", "I8", &[128, 2816, 704]),
            (
                "m.layers.0.experts.gate_up_proj",
                "BF16",
                &[128, 1408, 2816],
            ),
            ("m.layers.0.experts.down_proj", "BF16", &[128, 2816, 704]),
            ("other.model.weight", "BF16", &[4]),
        ]);
        let w = inventory(&t, "m.").unwrap();
        let names: Vec<&str> = w.iter().map(|w| w.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "cat/int8/m.layers.0.experts",
                "cat/int8/m.layers.0.mlp.down_proj",
                "int8/m.layers.0.mlp.down_proj.weight_scale",
                "int8/m.layers.0.mlp.up_proj.weight",
                "int8/m.layers.0.self_attn.q_proj.weight",
                "int8/m.layers.0.self_attn.q_proj.weight_scale",
                "m.norm.weight",
            ]
        );
        assert_eq!(w[0].ty, Ty::new(Elem::I8, &[128, 2112, 2816]));
        assert_eq!(w[0].parts[1].name, "int8/m.layers.0.experts.down_proj");
        assert!(w[0].parts[1].transposed && !w[0].parts[0].transposed);
        assert_eq!(w[1].ty, Ty::new(Elem::I8, &[2112, 2816]));
        assert_eq!(w[0].bytes(), 128 * 2112 * 2816);
        assert_eq!(w[6].bytes(), 2816 * 2);
        assert_eq!(w[1].arg().parts.len(), 1);
    }

    #[test]
    fn an_element_type_without_a_form_is_refused() {
        let t = tensors(&[("m.x", "F64", &[4])]);
        assert!(inventory(&t, "m.").unwrap_err().contains("F64"));
    }
}
