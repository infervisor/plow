//! Which checkpoint tensors a set's programs take, and in what form.
//!
//! - An `int8/<name>` twin (codes, with `int8/<name>_scale` per output row) stands in for
//!   `<name>`, which is then not loaded.
//! - Each routed layer's expert weights load as one block per expert, `[E, 3 I, H]`: the gate-up
//!   rows, then the down projection transposed. A kernel fetches an expert as one block.
//! - A dense int8 down projection whose input width is not a multiple of 128 loads transposed:
//!   a kernel block with such a last dimension is relaid out on every fetch.

use std::collections::BTreeMap;

use plow_asset::tpu_object::{ArgKind, ArgSig, WeightPart};

use super::hlo::{Elem, Ty};

const TWIN: &str = "int8/";

#[derive(Clone, Debug, PartialEq)]
pub struct Weight {
    /// The checkpoint tensor, or `cat/<..>` for one assembled from `parts` at load.
    pub name: String,
    pub ty: Ty,
    pub parts: Vec<WeightPart>,
}

impl Weight {
    pub fn bytes(&self) -> u64 {
        let elem = match self.ty.elem {
            Elem::F32 | Elem::I32 | Elem::U32 => 4,
            Elem::Bf16 => 2,
            _ => 1,
        };
        self.ty.shape.iter().product::<i64>() as u64 * elem
    }

    pub fn arg(&self) -> ArgSig {
        ArgSig {
            name: self.name.clone(),
            kind: ArgKind::Weight,
            dtype: self.ty.elem.sig().into(),
            shape: self.ty.shape.clone(),
            result: None,
            parts: self.parts.clone(),
        }
    }
}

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
pub fn inventory(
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
mod tests {
    use super::*;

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
