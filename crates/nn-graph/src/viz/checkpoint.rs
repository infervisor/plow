use super::{CheckpointTensor, VizCheckpoint, VizNetwork};
use crate::Origin;
use std::collections::{BTreeMap, BTreeSet};

impl VizNetwork {
    /// Reconcile graph weights with checkpoint headers, without reading weight payloads.
    pub fn validate_checkpoint(
        &mut self,
        tensors: &BTreeMap<String, CheckpointTensor>,
    ) -> Result<(), String> {
        let mut matched = BTreeSet::new();
        let mut updates = Vec::new();
        for t in self
            .graph
            .tensors
            .iter()
            .filter(|t| matches!(t.origin, Origin::Weight))
        {
            let expected: Vec<i64> = serde_json::from_str(&t.shape).map_err(|_| {
                format!(
                    "{}: weight {} has a non-static shape {}",
                    self.id, t.name, t.shape
                )
            })?;
            let mut dtype = None;
            let mut bytes = 0;
            for i in 0..t.copies {
                let name = if t.copies == 1 {
                    t.name.clone()
                } else {
                    let (prefix, tail) = t
                        .name
                        .split_once(".experts.")
                        .ok_or_else(|| format!("invalid expert group {}", t.name))?;
                    let (_, suffix) = tail
                        .split_once('.')
                        .ok_or_else(|| format!("invalid expert weight {}", t.name))?;
                    format!("{prefix}.experts.{i}.{suffix}")
                };
                let actual = tensors
                    .get(&name)
                    .ok_or_else(|| format!("{}: checkpoint weight {name} is missing", self.id))?;
                if expected != actual.shape {
                    return Err(format!(
                        "{}: weight {name} has checkpoint shape {:?}, graph expects {}",
                        self.id, actual.shape, t.shape
                    ));
                }
                if dtype
                    .replace(actual.dtype)
                    .is_some_and(|d| d != actual.dtype)
                {
                    return Err(format!(
                        "{}: expert group {} mixes storage dtypes",
                        self.id, t.name
                    ));
                }
                bytes += actual.bytes;
                matched.insert(name);
            }
            if let Some(dtype) = dtype {
                updates.push((t.id, dtype, bytes));
            }
        }
        for (id, dtype, bytes) in updates {
            let t = &mut self.graph.tensors[id.0 as usize];
            t.dtype = dtype;
            t.bytes = Some(bytes);
        }
        self.graph.summary.total_weight_bytes =
            matched.iter().map(|name| tensors[name].bytes).sum();
        for node in &mut self.graph.nodes {
            node.weight_bytes = node
                .inputs
                .iter()
                .map(|id| &self.graph.tensors[id.0 as usize])
                .filter(|t| matches!(t.origin, Origin::Weight))
                .map(|t| t.bytes.unwrap_or(0))
                .sum();
        }
        super::count_block_weights(
            &mut self.graph.blocks,
            &self.graph.nodes,
            &self.graph.tensors,
        );
        self.checkpoint = Some(VizCheckpoint {
            tensor_count: tensors.len(),
            stored_bytes: tensors.values().map(|t| t.bytes).sum(),
            matched_tensors: matched.len(),
            unrepresented_tensors: tensors
                .keys()
                .filter(|name| !matched.contains(*name))
                .cloned()
                .collect(),
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, Dim, Nn};

    fn network() -> VizNetwork {
        let mut nn = Nn::new(DType::BF16, DType::BF16);
        let x = nn.input("x", nn.shape([Dim::stat(1), Dim::stat(4)]), DType::BF16);
        nn.begin_block("layer");
        let y = nn.linear("layer.proj", x, 4, 8, false);
        nn.end_block();
        nn.mark_output(y);
        let mut g = nn.finish();
        crate::infer_shapes(&mut g).unwrap();
        super::super::bundle_from_graph(&g, "t", "t", super::super::ModelModality::Llm)
            .networks
            .remove(0)
    }

    #[test]
    fn uses_checkpoint_dtype_and_storage_bytes() {
        let mut net = network();
        let tensors = BTreeMap::from([
            (
                "layer.proj.weight".into(),
                CheckpointTensor {
                    dtype: DType::F8E4M3,
                    shape: vec![8, 4],
                    bytes: 32,
                },
            ),
            (
                "layer.proj.weight_scale".into(),
                CheckpointTensor {
                    dtype: DType::F32,
                    shape: vec![8, 1],
                    bytes: 32,
                },
            ),
        ]);
        net.validate_checkpoint(&tensors).unwrap();
        assert_eq!(net.graph.summary.total_weight_bytes, 32);
        assert_eq!(net.graph.nodes[0].weight_bytes, 32);
        assert_eq!(net.graph.blocks[0].weight_bytes, 32);
        assert_eq!(net.checkpoint.as_ref().unwrap().stored_bytes, 64);
        assert_eq!(
            net.checkpoint.as_ref().unwrap().unrepresented_tensors,
            ["layer.proj.weight_scale"]
        );
    }

    #[test]
    fn missing_or_mismatched_weights_fail_without_mutating_graph() {
        let mut net = network();
        assert!(net
            .validate_checkpoint(&BTreeMap::new())
            .unwrap_err()
            .contains("missing"));
        let tensors = BTreeMap::from([(
            "layer.proj.weight".into(),
            CheckpointTensor {
                dtype: DType::F32,
                shape: vec![4, 8],
                bytes: 128,
            },
        )]);
        assert!(net
            .validate_checkpoint(&tensors)
            .unwrap_err()
            .contains("shape"));
        assert_eq!(net.graph.summary.total_weight_bytes, 64);
        assert!(net.checkpoint.is_none());
    }
}
