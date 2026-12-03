//! A shard index identifies stored tensors. Only a header gives their storage geometry.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize)]
pub struct WeightInventory {
    pub source_file: String,
    pub stored_bytes: Option<u64>,
    pub reported_parameters: Option<u64>,
    pub tensors: usize,
    pub shards: usize,
    pub headers: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    pub groups: Vec<StoredGroup>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StoredGroup {
    pub name: String,
    pub block: Option<String>,
    pub copies: usize,
    #[serde(flatten)]
    pub layout: Option<StorageLayout>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct StorageLayout {
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Bytes for one stored tensor in this group.
    pub bytes: u64,
}

#[derive(Deserialize)]
struct Index {
    #[serde(default)]
    metadata: serde_json::Value,
    weight_map: BTreeMap<String, String>,
}

fn count(value: &serde_json::Value) -> Option<u64> {
    // Some indexes write integral byte counts as JSON floats.
    value.as_u64().or_else(|| {
        let n = value.as_f64()?;
        (n >= 0.0 && n < (1u64 << 53) as f64 && n.fract() == 0.0).then_some(n as u64)
    })
}

fn group_name(name: &str) -> (Option<String>, String) {
    let mut block = None;
    let mut parts = Vec::new();
    let mut parent = "";
    for part in name.split('.') {
        let numeric = part.parse::<usize>().is_ok();
        if numeric && block.is_some() && matches!(parent, "experts" | "routed_experts") {
            parts.push("*");
        } else {
            parts.push(part);
            if numeric
                && (block.is_none()
                    || matches!(
                        parent,
                        "blocks" | "layers" | "transformer_blocks" | "resnets"
                    ))
            {
                block = Some(parts.join("."));
            }
        }
        parent = part;
    }
    (block, parts.join("."))
}

impl WeightInventory {
    pub fn from_index(
        json: &str,
        file: &str,
        read_shards: bool,
        mut read: impl FnMut(&str) -> Result<String, String>,
    ) -> Result<Self, String> {
        let mut index: Index = serde_json::from_str(json).map_err(|e| format!("{file}: {e}"))?;
        let mut tensors = index.weight_map.len();
        if tensors == 0 {
            return Err(format!("{file}: empty weight map"));
        }
        let shards: BTreeSet<_> = index.weight_map.values().cloned().collect();
        let mut groups = BTreeMap::new();
        let mut header_bytes = 0u64;
        let mut add = |name: &str, layout: Option<StorageLayout>| {
            let (block, pattern) = group_name(name);
            if let Some(t) = &layout {
                header_bytes += t.bytes;
            }
            *groups.entry((block, pattern, layout)).or_insert(0) += 1;
        };
        let single_file = file.ends_with(".safetensors");
        let headers = read_shards || single_file;
        let mut notes = Vec::new();
        let reported_bytes = count(&index.metadata["total_size"]);
        if headers {
            #[derive(Deserialize)]
            struct Header {
                plow_tensor_metadata: BTreeMap<String, StorageLayout>,
            }
            let mut seen = std::collections::HashSet::new();
            let (mut extra, mut moved) = (0, 0);
            for shard in &shards {
                let shard_json;
                let header = if single_file {
                    json
                } else {
                    shard_json = read(shard)?;
                    &shard_json
                };
                let meta = serde_json::from_str::<Header>(header).map_err(|e| e.to_string())?;
                for (name, layout) in meta.plow_tensor_metadata {
                    match index.weight_map.remove(&name) {
                        None => extra += 1,
                        Some(expected) if expected != *shard => moved += 1,
                        _ => {}
                    }
                    add(&name, Some(layout));
                    if !seen.insert(name) {
                        return Err(format!("{file}: duplicate tensor across shard headers"));
                    }
                }
            }
            tensors = seen.len();
            let missing = index.weight_map.len();
            if (extra, moved, missing) != (0, 0, 0) {
                notes.push(format!("Shard headers differ from the index. {extra} tensors appear only in headers, {missing} only in the index, and {moved} in a different shard. Storage totals use the headers of all listed shards."));
            }
            if reported_bytes.is_some_and(|bytes| bytes != header_bytes) {
                notes.push(format!("The index reports {} bytes. Shard headers contain {header_bytes} tensor bytes.", reported_bytes.unwrap()));
            }
        } else {
            for (name, shard) in &index.weight_map {
                if name.is_empty() || shard.is_empty() {
                    return Err(format!("{file}: empty tensor or shard name"));
                }
                add(name, None);
            }
        }
        Ok(Self {
            source_file: file.into(),
            tensors,
            shards: shards.len(),
            headers,
            notes,
            stored_bytes: if headers {
                Some(header_bytes)
            } else {
                reported_bytes
            },
            reported_parameters: count(&index.metadata["total_parameters"]),
            groups: groups
                .into_iter()
                .map(|((block, name, layout), copies)| StoredGroup {
                    name,
                    block,
                    layout,
                    copies,
                })
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_modules_keep_their_tensor_names() {
        let name = "decoder.up_blocks.0.resnets.1.proj.2.weight";
        assert_eq!(
            group_name(name),
            (Some("decoder.up_blocks.0.resnets.1".into()), name.into())
        );
    }

    #[test]
    fn index_groups_experts_per_block_without_guessing_storage_layout() {
        let json = r#"{"metadata":{"total_size":48.0},"weight_map":{"l.0.experts.0.w":"a","l.0.experts.2.w":"b","l.1.experts.0.w":"a"}}"#;
        let index = WeightInventory::from_index(json, "index", false, |_| unreachable!()).unwrap();
        assert_eq!(
            (index.tensors, index.shards, index.stored_bytes),
            (3, 2, Some(48))
        );
        assert_eq!(index.groups[0].name, "l.0.experts.*.w");
        assert_eq!(index.groups[0].copies, 2);
        assert!(index.groups[0].layout.is_none());
    }

    #[test]
    fn sharded_header_groups_keep_different_shapes_and_check_membership() {
        let json = r#"{"weight_map":{"l.0.experts.0.w":"a","l.0.experts.1.w":"b"}}"#;
        let header = |shard: &str| {
            Ok(if shard=="a" {r#"{"plow_tensor_metadata":{"l.0.experts.0.w":{"shape":[2,4],"dtype":"I32","bytes":32}}}"#} else {r#"{"plow_tensor_metadata":{"l.0.experts.1.w":{"shape":[2,8],"dtype":"I32","bytes":64}}}"#}.to_string())
        };
        let i = WeightInventory::from_index(json, "index", true, header).unwrap();
        assert_eq!(i.groups.len(), 2);
        assert_eq!(i.stored_bytes, Some(96));
        assert!(WeightInventory::from_index(json, "index", true, |_| header("b")).is_err());
        let stale = json.replace("experts.1.w", "experts.1.old");
        let i = WeightInventory::from_index(&stale, "index", true, header).unwrap();
        assert_eq!(i.stored_bytes, Some(96));
        assert!(i.notes[0].contains("1 tensors appear only in headers, 1 only in the index"));
    }
}
