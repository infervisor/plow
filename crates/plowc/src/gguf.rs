//! `--gguf`: resolve a GGUF model and hand the compiler the Hugging Face checkpoint directory it
//! materializes as (`plowrt::asset::gguf::hf`), which is then compiled exactly like `--hf-dir`.

use std::path::{Path, PathBuf};

pub enum Layout {
    Bf16,
    Packed,
    DenseGpuOnly,
}

/// `spec` is a `.gguf` file, a directory holding one model GGUF, or a Hugging Face repository
/// `org/name[:file-or-quantization]` whose GGUF is downloaded into the hub cache.
pub fn checkpoint(spec: &str, layout: Layout) -> Result<PathBuf, String> {
    let path = Path::new(spec);
    let file = if path.is_dir() {
        only_gguf_in(path)?
    } else if path.is_file() {
        path.to_path_buf()
    } else {
        let (repo, selector) = match spec.split_once(':') {
            Some((repo, selector)) => (repo, Some(selector)),
            None => (spec, None),
        };
        if repo.split('/').count() != 2 || repo.contains("..") {
            return Err(format!(
                "{spec:?} is neither a GGUF file, a directory, nor an <org>/<repo>[:<file or \
                 quantization>] Hugging Face reference"
            ));
        }
        nn_graph::hub::fetch_gguf(repo, selector).map_err(|e| e.to_string())?
    };
    if matches!(layout, Layout::DenseGpuOnly) {
        let gguf = plowrt::asset::gguf::GgufFile::open(&file).map_err(|e| e.to_string())?;
        if gguf
            .tensors()
            .any(|t| plow_asset::gguf::block(t.dtype as u32).is_some())
        {
            return Err("native GGUF block weights require a single NVIDIA GPU. An explicit --weight-dtype bf16 uses the dense checkpoint path".into());
        }
    }
    plowrt::asset::gguf::hf::materialize_weights(&file, matches!(layout, Layout::Packed))
        .map_err(|e| e.to_string())
}

fn only_gguf_in(dir: &Path) -> Result<PathBuf, String> {
    let mut models: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .is_some_and(|name| nn_graph::hub::is_model_gguf(&name.to_string_lossy()))
                && p.is_file()
        })
        .collect();
    models.sort();
    match models.len() {
        1 => Ok(models.remove(0)),
        n => Err(format!(
            "{} holds {n} model GGUF files; name one of them",
            dir.display()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_directory_stands_for_its_one_model_gguf() {
        let dir = std::env::temp_dir().join(format!("plowc-gguf-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(only_gguf_in(&dir)
            .unwrap_err()
            .contains("holds 0 model GGUF"));
        for name in [
            "m-Q4_K_M.gguf",
            "mmproj-F16.gguf",
            "M-00001-of-00002.gguf",
            "README.md",
        ] {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        assert_eq!(only_gguf_in(&dir).unwrap(), dir.join("m-Q4_K_M.gguf"));
        std::fs::write(dir.join("m-Q8_0.gguf"), b"").unwrap();
        assert!(only_gguf_in(&dir)
            .unwrap_err()
            .contains("holds 2 model GGUF"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_source_that_is_no_path_must_be_a_repository_reference() {
        for spec in ["missing.gguf", "a/b/c:Q4_K_M", "../x/y"] {
            let error = checkpoint(spec, Layout::Packed).unwrap_err();
            assert!(error.contains("Hugging Face reference"), "{spec}: {error}");
        }
    }
}
