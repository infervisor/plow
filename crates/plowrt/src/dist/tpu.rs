use super::store::sha256_file;
use crate::{Result, RuntimeError};
use plow_asset::dist::ObjSetObject;
use std::{collections::BTreeMap, path::Path};

/// Verify the exact files needed to load a serialized TPU program set without opening a device.
pub fn tpu_objects(dir: &Path) -> Result<Vec<ObjSetObject>> {
    use plow_asset::tpu_object::{
        AsrConditioning, ObjectSet, ObjectSig, TpuAsrPipeline, OBJECT_SET,
    };
    let parse = |name: &str| -> Result<serde_json::Value> {
        let path = dir.join(name);
        let bytes = std::fs::read(&path)
            .map_err(|e| RuntimeError::Dist(format!("{}: {e}", path.display())))?;
        serde_json::from_slice(&bytes)
            .map_err(|e| RuntimeError::Dist(format!("{}: {e}", path.display())))
    };
    let set: ObjectSet = serde_json::from_value(parse(OBJECT_SET)?)
        .map_err(|e| RuntimeError::Dist(e.to_string()))?;
    set.validate_entries().map_err(RuntimeError::Dist)?;
    let mut files = Vec::new();
    let mut add = |name: String, digest: Option<&str>| -> Result<()> {
        let path = dir.join(&name);
        let sha256 = sha256_file(&path)?;
        if digest.is_some_and(|expected| expected != sha256) {
            return Err(RuntimeError::Dist(format!(
                "{} differs from {OBJECT_SET}",
                path.display()
            )));
        }
        files.push(ObjSetObject {
            name,
            sha256,
            bytes: std::fs::metadata(&path)
                .map_err(|e| RuntimeError::Dist(e.to_string()))?
                .len(),
            arms: vec![],
            packet_hash: None,
        });
        Ok(())
    };
    add(OBJECT_SET.into(), None)?;
    let mut programs = BTreeMap::new();
    for e in &set.objects {
        let signature = format!("{}.json", e.program);
        add(signature.clone(), e.signature_sha256.as_deref())?;
        let sig: ObjectSig = serde_json::from_value(parse(&signature)?)
            .map_err(|e| RuntimeError::Dist(e.to_string()))?;
        sig.validate().map_err(RuntimeError::Dist)?;
        if sig.program != e.program {
            return Err(RuntimeError::Dist(format!(
                "invalid or duplicate signature for {}",
                e.program
            )));
        }
        programs.insert(e.program.as_str(), sig.rows);
        add(format!("{}.tpx", e.program), Some(&e.tpx_sha256))?;
    }
    if let Some(hash) = set.asr_sha256 {
        add("asr.json".into(), Some(&hash))?;
        let pipeline: TpuAsrPipeline = serde_json::from_value(parse("asr.json")?)
            .map_err(|e| RuntimeError::Dist(e.to_string()))?;
        pipeline
            .validate_decoder_programs(|name| programs.get(name).copied())
            .map_err(RuntimeError::Dist)?;
        if !programs.contains_key(pipeline.encoder.as_str())
            || pipeline.encoder_rungs.iter().any(|(&cap, name)| {
                cap == 0
                    || cap >= pipeline.frames
                    || programs.get(name.as_str()) != programs.get(pipeline.encoder.as_str())
            })
            || !pipeline.decoder.contains_key(&1)
            || pipeline
                .decoder
                .iter()
                .any(|(rows, name)| programs.get(name.as_str()) != Some(rows))
            || matches!(pipeline.prompt, AsrConditioning::CrossAttention { projection, .. } if !programs.contains_key(projection.as_str()))
        {
            return Err(RuntimeError::Dist(
                "ASR pipeline refers to missing or incompatible TPU programs".into(),
            ));
        }
    } else if dir.join("asr.json").exists() {
        return Err(RuntimeError::Dist(
            "ASR pipeline missing from objects.json".into(),
        ));
    }
    files.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plow_asset::tpu_object::{ObjectEntry, ObjectSet, ObjectSig, OBJECT_SET};
    use std::fs;

    #[test]
    fn only_signed_files_travel_and_corruption_is_rejected() {
        let dir = std::env::temp_dir().join(format!("plow-tpu-objects-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.as_path();
        fs::write(path.join("unrelated.json"), b"{}").unwrap();
        fs::write(path.join("old.tpx"), b"old").unwrap();
        fs::write(path.join("block.tpx"), b"executable").unwrap();
        let sig = ObjectSig {
            program: "block".into(),
            ..Default::default()
        };
        fs::write(path.join("block.json"), serde_json::to_vec(&sig).unwrap()).unwrap();
        let entry = ObjectEntry {
            program: sig.program,
            module_sha256: String::new(),
            signature_sha256: Some(sha256_file(&path.join("block.json")).unwrap()),
            tpx_sha256: sha256_file(&path.join("block.tpx")).unwrap(),
        };
        let set = ObjectSet {
            objects: vec![entry],
            ..Default::default()
        };
        fs::write(path.join(OBJECT_SET), serde_json::to_vec(&set).unwrap()).unwrap();
        let names: Vec<_> = tpu_objects(path)
            .unwrap()
            .into_iter()
            .map(|o| o.name)
            .collect();
        assert_eq!(names, ["block.json", "block.tpx", OBJECT_SET]);
        fs::write(path.join("block.json"), b"{}").unwrap();
        assert!(tpu_objects(path)
            .unwrap_err()
            .to_string()
            .contains("differs"));
        fs::remove_dir_all(path).unwrap();
    }
}
