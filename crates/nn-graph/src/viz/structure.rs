//! A module graph inferred from safetensors headers alone: one op per stored module, chained in
//! checkpoint order and grouped by the block index in its name. It shows what is stored and how
//! it is shaped, not the dataflow between modules.

use super::inventory::{StorageLayout, WeightInventory};
use super::{count_block_weights, generic_stages, graph_to_viz_graph, VizNetwork};
use crate::dim::Dim;
use crate::dtype::DType;
use crate::graph::GraphBuilder;
use crate::op::{EwKind, Op, PadMode};
use crate::shape::Shape;

const SUFFIXES: [&str; 6] = [
    "weight",
    "bias",
    "weight_scale",
    "weight_scale_inv",
    "input_scale",
    "scales",
];

fn natural_key(name: &str) -> Vec<(u64, &str)> {
    name.split('.')
        .map(|p| p.parse().map_or((u64::MAX, p), |n| (n, "")))
        .collect()
}

fn op_for(module: &str, weight: &StorageLayout, bias: bool) -> Op {
    let leaf = module
        .rsplit('.')
        .next()
        .unwrap_or(module)
        .to_ascii_lowercase();
    let lower = module.to_ascii_lowercase();
    let dims = &weight.shape;
    match dims.len() {
        2 if ["embed", "wte", "wpe", "tok_embeddings", "codebook"]
            .iter()
            .any(|k| lower.contains(k)) =>
        {
            Op::Embedding
        }
        2 => Op::Linear {
            out_features: dims[0] as i64,
            bias,
        },
        3 if lower.contains("expert") => Op::MoeExperts {
            num_experts: dims[0] as u32,
            top_k: 0,
            intermediate_size: dims[1].min(dims[2]) as u32,
            block_fp8: false,
            post_expert_norm: None,
        },
        3 => Op::Conv1d {
            stride: 1,
            dilation: 1,
            groups: 1,
            padding: (0, 0),
            pad_mode: PadMode::Zero,
        },
        n if n >= 4 => Op::Conv2d {
            stride: (1, 1),
            padding: (0, 0),
        },
        _ if ["norm", "ln", "layernorm", "layer_norm"]
            .iter()
            .any(|k| leaf.starts_with(k) || leaf.ends_with(k)) =>
        {
            if bias {
                Op::LayerNorm { eps: 0.0 }
            } else {
                Op::RmsNorm { eps: 0.0 }
            }
        }
        _ => Op::Elementwise(EwKind::Mul),
    }
}

/// The module graph of `inventory`, or `None` when it carries no header shapes.
pub fn structure_network(id: &str, title: &str, inventory: &WeightInventory) -> Option<VizNetwork> {
    if !inventory.headers {
        return None;
    }
    let mut groups: Vec<_> = inventory
        .groups
        .iter()
        .filter_map(|g| Some((g, g.layout.as_ref()?)))
        .collect();
    if groups.is_empty() {
        return None;
    }
    groups.sort_by(|a, b| natural_key(&a.0.name).cmp(&natural_key(&b.0.name)));

    // (module, block, copies, [(suffix, layout)]) in checkpoint order.
    type Module<'a> = (
        String,
        Option<String>,
        usize,
        Vec<(&'a str, &'a StorageLayout)>,
    );
    let mut modules: Vec<Module> = Vec::new();
    for (g, layout) in groups {
        let (module, suffix) = match g.name.rsplit_once('.') {
            Some((m, s)) if SUFFIXES.contains(&s) => (m, s),
            _ => (g.name.as_str(), ""),
        };
        match modules.last_mut() {
            Some(last) if last.0 == module => last.3.push((suffix, layout)),
            _ => modules.push((
                module.into(),
                g.block.clone(),
                g.copies,
                vec![(suffix, layout)],
            )),
        }
    }

    let mut b = GraphBuilder::new();
    let n = b.symbol("N");
    let mut x = b.input("x", Shape::new([Dim::sym(n)]), DType::BF16);
    let mut block: Option<String> = None;
    let mut copies = Vec::new();
    for (module, module_block, n, tensors) in &modules {
        if *module_block != block {
            match module_block {
                Some(label) => b.begin_block(label),
                None => b.end_block(),
            }
            block = module_block.clone();
        }
        let main = tensors
            .iter()
            .find(|(s, _)| matches!(*s, "weight" | ""))
            .unwrap_or(&tensors[0]);
        let bias = tensors.iter().any(|(s, _)| *s == "bias");
        let op = op_for(module, main.1, bias);
        let mut inputs = vec![x];
        for (suffix, layout) in tensors {
            let name = if suffix.is_empty() {
                module.clone()
            } else {
                format!("{module}.{suffix}")
            };
            let shape = Shape::new(layout.shape.iter().map(|&d| Dim::stat(d as i64)));
            let dtype = DType::from_safetensors_name(&layout.dtype).unwrap_or(DType::BF16);
            inputs.push(b.weight(&name, shape, dtype));
            copies.push((name, *n));
        }
        x = b.op(op, inputs, DType::BF16);
    }
    b.output(x);
    let mut graph = graph_to_viz_graph(&b.finish());
    // Per-expert checkpoint tensors fold into one group (`experts.*`); count every copy.
    for (name, n) in copies.into_iter().filter(|(_, n)| *n > 1) {
        if let Some(t) = graph.tensors.iter_mut().find(|t| t.name == name) {
            let extra = (n as u64 - 1, t.elements.unwrap_or(0), t.bytes.unwrap_or(0));
            graph.summary.total_params += extra.0 * extra.1;
            graph.summary.total_weight_bytes += extra.0 * extra.2;
            t.elements = t.elements.map(|e| e * n as u64);
            t.bytes = t.bytes.map(|e| e * n as u64);
            t.copies = n as u32;
        }
    }
    for node in &mut graph.nodes {
        let weights = node.inputs.iter().map(|t| &graph.tensors[t.0 as usize]);
        let weights = weights.filter(|t| matches!(t.origin, crate::graph::Origin::Weight));
        (node.param_count, node.weight_bytes) = weights.fold((0, 0), |(p, w), t| {
            (p + t.elements.unwrap_or(0), w + t.bytes.unwrap_or(0))
        });
    }
    count_block_weights(&mut graph.blocks, &graph.nodes, &graph.tensors);
    let stages = generic_stages(&mut graph);
    Some(VizNetwork {
        kind: "architecture",
        id: id.into(),
        title: title.into(),
        description: "Module structure inferred from checkpoint headers".into(),
        stages,
        graph,
        checkpoint: None,
        metadata: None,
    })
}
