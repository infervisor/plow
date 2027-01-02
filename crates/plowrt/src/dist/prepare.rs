//! Build the checkpoint farm a bundle needs, on the target.
//!
//! A bundle carries what plow produced; the checkpoint comes from the
//! operator's HuggingFace snapshot, a local directory, or — for a `dist`
//! checkpoint — the snapshot `pull` linked from the distribution's own blobs.
//! `prepare` joins the two into the flat, sorted directory the loader expects.
//!
//! `Checkpoint::open` globs `*.safetensors` in **one non-recursive sorted
//! directory** and lets the last writer win, which is how a derived sidecar
//! overrides tensors from the base shards — `model-idx-derived-*` sorts after
//! `model-000NN-*` because `'i' > '0'`. That ordering is load-bearing and
//! invisible, so it is asserted here rather than assumed.

use std::path::{Path, PathBuf};

use plow_asset::dist::{Bundle, Provenance};

use crate::{Result, RuntimeError};

/// Files the loader reads from the checkpoint directory rather than the bundle.
/// `tokenizer_config.json` appears in both places for two different purposes:
/// the assets copy backs the chat template, the checkpoint copy backs
/// `chat_stop_ids`.
const SIDECAR_FILES: &[&str] = &[
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "chat_template.jinja",
];

#[derive(Debug)]
pub struct Farm {
    pub dir: PathBuf,
    pub shards: usize,
    pub derived: Option<String>,
}

pub(super) fn link(src: &Path, dst: &Path) -> Result<()> {
    if dst.exists() || dst.symlink_metadata().is_ok() {
        let _ = std::fs::remove_file(dst);
    }
    std::os::unix::fs::symlink(src, dst).map_err(|source| RuntimeError::Io {
        path: dst.to_path_buf(),
        source,
    })
}

fn same_dir(a: &Path, b: &Path) -> bool {
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

fn same_dir_prefix(path: &Path, dir: &Path) -> bool {
    path.parent().is_some_and(|p| same_dir(p, dir))
}

fn is_gguf_weight(name: &str) -> bool {
    name.ends_with(".gguf") && !name.starts_with("tokenizer.")
}

fn is_weight_file(name: &str) -> bool {
    name.ends_with(".safetensors") || is_gguf_weight(name)
}

/// The snapshot an existing farm's base shards link into (one directory for all of them).
fn farm_snapshot(farm: &Path, bundles: &Path) -> Result<PathBuf> {
    let mut snapshot: Option<PathBuf> = None;
    let rd = std::fs::read_dir(farm).map_err(|source| RuntimeError::Io {
        path: farm.to_path_buf(),
        source,
    })?;
    for e in rd.flatten() {
        if !is_weight_file(&e.file_name().to_string_lossy()) {
            continue;
        }
        // The link's own target, not its canonical file: a hub snapshot's shards are links
        // into `blobs/`, which has neither the shard names nor the metadata.
        let Ok(target) = std::fs::read_link(e.path()) else {
            continue;
        };
        let target = farm.join(target);
        if !target.is_file() || target.starts_with(bundles) || same_dir_prefix(&target, farm) {
            continue;
        }
        let parent = target.parent().map(Path::to_path_buf);
        match (&snapshot, parent) {
            (_, None) => continue,
            (None, Some(p)) => snapshot = Some(p),
            (Some(have), Some(p)) if *have == p => {}
            (Some(have), Some(p)) => {
                return Err(RuntimeError::Dist(format!(
                    "{}: its shards link into two snapshots ({} and {}); pass --checkpoint <dir>",
                    farm.display(),
                    have.display(),
                    p.display()
                )))
            }
        }
    }
    snapshot.ok_or_else(|| {
        RuntimeError::Dist(format!(
            "{}: the farm links no snapshot shard to rebuild from; pass --checkpoint <dir>",
            farm.display()
        ))
    })
}

/// Where a checkpoint's farm lives in the store.
pub fn farm_path(store_root: &Path, bundle: &Bundle) -> PathBuf {
    store_root.join("checkpoints").join(format!(
        "{}@{}",
        super::weights::checkpoint_key(bundle),
        super::weights::checkpoint_revision(bundle)
    ))
}

/// Assemble the farm: the snapshot's shards, the bundle's derived sidecar if it
/// has one, and the tokenizer whichever side owns it.
///
/// `bundle_dir` is a materialized bundle; `snapshot` is the operator's
/// checkpoint. Neither is modified — the farm is symlinks.
pub fn build(
    store_root: &Path,
    bundle: &Bundle,
    bundle_dir: &Path,
    snapshot: &Path,
) -> Result<Farm> {
    if !snapshot.is_dir() {
        return Err(RuntimeError::Dist(format!(
            "checkpoint {} is not a directory. {} needs the {} snapshot at revision {}; \
             pass --checkpoint <dir> or fetch it with --fetch-weights.",
            snapshot.display(),
            bundle.name,
            bundle.checkpoint.source,
            bundle.checkpoint.revision
        )));
    }
    if bundle.checkpoint.views.is_empty() {
        let farm = build_farm(store_root, bundle, bundle_dir, snapshot)?;
        link(&farm.dir, &bundle_dir.join("checkpoint"))?;
        super::neuron::prepare(store_root, bundle, bundle_dir, &farm.dir)?;
        return Ok(farm);
    }
    // The packets bound checkpoints the recipe's prep built: each is rebuilt from the snapshot
    // and the bundle's blobs, and replaces the snapshot for its bundle (or sub-bundle).
    let store = super::Store::open(store_root)?;
    let mut root = None;
    for v in &bundle.checkpoint.views {
        let dir = super::view::materialize(&store, bundle, v, snapshot)?;
        let sub = bundle_dir.join(&v.dir);
        let parent = sub.parent().unwrap_or(bundle_dir);
        std::fs::create_dir_all(parent).map_err(|source| RuntimeError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
        if v.dir == "checkpoint" {
            root = Some(dir.clone());
        } else {
            // What plowc copied beside a sub-bundle's packet from the checkpoint it bound.
            let tok = parent.join("tokenizer.json");
            if !tok.exists() && dir.join("tokenizer.json").is_file() {
                link(&dir.join("tokenizer.json"), &tok)?;
            }
        }
        link(&dir, &sub)?;
    }
    let farm = match root {
        Some(dir) => {
            link_tokenizer(bundle, bundle_dir, &dir, None)?;
            let shards = std::fs::read_dir(&dir)
                .map(|rd| {
                    rd.flatten()
                        .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
                        .count()
                })
                .unwrap_or(0);
            Farm {
                dir,
                shards,
                derived: None,
            }
        }
        None => {
            let farm = build_farm(store_root, bundle, bundle_dir, snapshot)?;
            link(&farm.dir, &bundle_dir.join("checkpoint"))?;
            farm
        }
    };
    Ok(farm)
}

/// The snapshot's farm: every snapshot entry linked, the bundle's derived sidecar after the
/// shards, and the tokenizer whichever side owns it. The caller links it in as `checkpoint`.
fn build_farm(
    store_root: &Path,
    bundle: &Bundle,
    bundle_dir: &Path,
    snapshot: &Path,
) -> Result<Farm> {
    let dir = farm_path(store_root, bundle);
    let bundles = store_root.join("bundles");
    // The farm passed as its own snapshot (a second variant of this checkpoint finds the farm
    // first): relinked from itself, every link would point at itself and break every bundle on
    // the checkpoint. Its base shards' snapshot is the source.
    let original;
    let snapshot = if same_dir(snapshot, &dir) {
        original = farm_snapshot(&dir, &bundles)?;
        original.as_path()
    } else {
        snapshot
    };
    std::fs::create_dir_all(&dir).map_err(|source| RuntimeError::Io {
        path: dir.clone(),
        source,
    })?;

    let mut shards = 0usize;
    let mut gguf_weights = 0usize;
    let rd = std::fs::read_dir(snapshot).map_err(|source| RuntimeError::Io {
        path: snapshot.to_path_buf(),
        source,
    })?;
    let mut names: Vec<String> = Vec::new();
    let mut sources = Vec::new();
    let mut st_names: Vec<String> = Vec::new();
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.ends_with(".safetensors") {
            sources.push(e.path());
            st_names.push(name.clone());
            names.push(name);
            shards += 1;
        } else if is_gguf_weight(&name) {
            sources.push(e.path());
            names.push(name);
            gguf_weights += 1;
        }
    }
    if shards == 0 && gguf_weights == 0 {
        return Err(RuntimeError::Dist(format!(
            "{}: no *.safetensors or *.gguf found — this does not look like a checkpoint",
            snapshot.display()
        )));
    }
    if shards < bundle.checkpoint.shards as usize {
        return Err(RuntimeError::Dist(format!(
            "{}: found {shards} shards, the bundle was built against {}. A partial snapshot \
             loads and then produces wrong output, so this is refused.",
            snapshot.display(),
            bundle.checkpoint.shards
        )));
    }

    // Checked first, so a refused snapshot leaves the farm as it was.
    // The farm is not emptied: other bundles on this checkpoint keep their derived
    // sidecars here. But a base shard from another snapshot (an operator's
    // `--checkpoint` that changed) would load beside the new ones, so every
    // shard link that does not point into a bundle goes before relinking.
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let into_bundle = std::fs::read_link(e.path()).is_ok_and(|t| t.starts_with(&bundles));
            if is_weight_file(&name) && !into_bundle {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
    for (src, name) in sources.iter().zip(&names) {
        link(src, &dir.join(name))?;
    }

    // Every other snapshot entry: the gated build served from the whole snapshot, and the serve
    // contract reads more of it than any fixed list names (`chat_template.json`,
    // `preprocessor_config.json`, `vocab.json`, ...).
    let rd = std::fs::read_dir(snapshot).map_err(|source| RuntimeError::Io {
        path: snapshot.to_path_buf(),
        source,
    })?;
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if is_weight_file(&name) || name.starts_with('.') {
            continue;
        }
        link(&e.path(), &dir.join(&name))?;
    }

    // The derived sidecar is a compiled asset and travels in the bundle; it must
    // sort AFTER every base shard, because that ordering is the override.
    let mut derived = None;
    for f in &bundle.files {
        if f.role == "derived_shard" {
            let src = bundle_dir.join(&f.name);
            if !src.is_file() {
                return Err(RuntimeError::Dist(format!(
                    "{}: the bundle declares a derived shard that was not materialized",
                    f.name
                )));
            }
            if st_names.iter().any(|n| n.as_str() >= f.name.as_str()) {
                return Err(RuntimeError::Dist(format!(
                    "{}: the derived sidecar must sort after every base shard, because the \
                     loader's last-writer-wins glob is what makes it an override. Rename it so \
                     it sorts last.",
                    f.name
                )));
            }
            link(&src, &dir.join(&f.name))?;
            derived = Some(f.name.clone());
        }
    }

    link_tokenizer(bundle, bundle_dir, snapshot, Some(&dir))?;

    // The engines resolve weights as `<assets>/checkpoint` unless
    // `--rt-checkpoint` overrides it (`main.rs`, `serve/manager.rs`), so the
    // farm has to be reachable under that name from inside the bundle.
    // Without this link `load` reports success and `serve` then fails with a
    // bare NotFound on a path the operator never chose.
    Ok(Farm {
        dir,
        shards: if shards > 0 { shards } else { gguf_weights },
        derived,
    })
}

/// The tokenizer: a real file either way, because the AMD and CPU engines
/// refuse a byte-fallback tokenizer and that refusal is what stands between a
/// mispackaged bundle and fluent wrong output. `source` is the checkpoint the
/// packets bound (the snapshot, or the bundle's view of it); `farm` the farm to
/// link it into, `None` for a view, which already holds what the packets bound.
fn link_tokenizer(
    bundle: &Bundle,
    bundle_dir: &Path,
    source: &Path,
    farm: Option<&Path>,
) -> Result<()> {
    let snapshot = source;
    let into_farm = |src: &Path, name: &str| match farm {
        Some(dir) => link(src, &dir.join(name)),
        None => Ok(()),
    };
    let tok = &bundle.tokenizer;
    match tok.source {
        Provenance::Derived => {
            let src = bundle_dir.join(&tok.file);
            if !src.is_file() {
                return Err(RuntimeError::Dist(format!(
                    "{}: the bundle declares a derived tokenizer that was not materialized",
                    tok.file
                )));
            }
            into_farm(&src, &tok.file)?;
        }
        Provenance::Checkpoint => {
            let src = snapshot.join(&tok.file);
            // A Qwen2-family checkpoint (Qwen3-ASR among them) ships no
            // `tokenizer.json`, only `vocab.json` + `merges.txt` with the class
            // in `tokenizer_config.json`; the runtime builds the tokenizer from
            // those (`HfTokenizer::from_qwen2_files`), so the farm and the
            // bundle carry the pair instead of refusing the checkpoint.
            let qwen2 = ["vocab.json", "merges.txt", "tokenizer_config.json"];
            if !src.is_file() && qwen2.iter().all(|f| snapshot.join(f).is_file()) {
                for f in &qwen2[..2] {
                    into_farm(&snapshot.join(f), f)?;
                    link(&snapshot.join(f), &bundle_dir.join(f))?;
                }
            } else if !src.is_file() && packet_embeds_vocabulary(bundle, bundle_dir) {
                // RNNT/CTC speech packets (e.g. Nemotron/Parakeet) embed `asr_vocabulary.json`
                // directly in the packet and do not need a checkpoint `tokenizer.json`.
            } else {
                if !src.is_file() {
                    return Err(RuntimeError::Dist(format!(
                    "{}: {} declares its tokenizer comes from the checkpoint, but {} has none. \
                     A checkpoint that ships only `tiktoken.model` needs a generated \
                     tokenizer.json — that is what `scripts/kimi_k3_tokenizer.py` produces, and \
                     a bundle for such a model must declare `source = \"derived\"`.",
                    tok.file,
                    bundle.name,
                    snapshot.display()
                )));
                }
                into_farm(&src, &tok.file)?;
                // The runtime reads the tokenizer from the ASSETS dir, so the
                // bundle needs it too.
                link(&src, &bundle_dir.join(&tok.file))?;
            }
        }
    }
    for f in SIDECAR_FILES {
        let src = snapshot.join(f);
        if src.is_file() && !bundle_dir.join(f).exists() {
            link(&src, &bundle_dir.join(f))?;
        }
    }

    Ok(())
}

fn packet_embeds_vocabulary(bundle: &Bundle, bundle_dir: &Path) -> bool {
    let Some(pkt) = bundle.files.iter().find(|f| f.role == "packet") else {
        return false;
    };
    let path = bundle_dir.join(&pkt.name);
    crate::asset::serve::read_named_section(&path, plow_asset::speech_contract::VOCABULARY_SECTION)
        .ok()
        .flatten()
        .is_some()
}

#[cfg(test)]
#[path = "prepare_tests.rs"]
mod tests;
