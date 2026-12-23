//! `plowrt load --fetch-weights`: the Hugging Face snapshot a bundle was built
//! against, downloaded into the store so the checkpoint farm can be built
//! from it. An `hf:` checkpoint is not in the distribution; this is the
//! consent step that gets it. A `dist` checkpoint is, and `pull` links its
//! blobs into a snapshot of the same shape ([`link_dist`]).
//!
//! Only `hf:<org>/<repo>` sources can be fetched. The whole repository at the
//! bundle's revision is downloaded through `hf-hub` (its cache under
//! `HF_HOME`, its token from `HF_TOKEN`) and linked into
//! `snapshots/<org>--<repo>@<revision>/`, the layout a `huggingface-cli
//! download` leaves and an operator's `--checkpoint` directory has. A
//! snapshot that is already there with enough shards is reused without a
//! request.

use std::path::{Path, PathBuf};

use plow_asset::dist::{Bundle, DIST_SOURCE};

use super::{Digest, Store};
use crate::{Result, RuntimeError};

/// The repo behind an `hf:` source; anything else cannot be fetched.
pub fn hf_repo(source: &str) -> Result<&str> {
    source
        .strip_prefix("hf:")
        .filter(|r| r.split('/').count() == 2 && !r.contains(".."))
        .ok_or_else(|| {
            RuntimeError::Dist(format!(
                "{source} is not an hf:<org>/<repo> source, so --fetch-weights cannot get it; \
                 pass --checkpoint <dir>"
            ))
        })
}

/// Where a fetched snapshot lives in the store. A bundle is joined to one
/// checkpoint, so its revision must be a commit hash: a branch (`main`,
/// `refs/pr/1`) can move after the build and would hand the farm other
/// weights. Being hex, a commit also cannot escape the store as a path.
pub fn snapshot_path(store_root: &Path, repo: &str, revision: &str) -> Result<PathBuf> {
    if !is_commit(revision) {
        return Err(RuntimeError::Dist(format!(
            "{repo}: revision {revision:?} is not a 40-hex commit; --fetch-weights fetches only \
             the exact commit a bundle was built against (pass --checkpoint <dir> otherwise)"
        )));
    }
    Ok(store_root
        .join("snapshots")
        .join(format!("{}@{revision}", repo.replace('/', "--"))))
}

/// The directory name a checkpoint's snapshot and farm go by in the store,
/// before `@<revision>`: `<org>--<repo>` for `hf:`, and
/// `dist+<namespace>--<name>` for a `dist` checkpoint (`+` is not allowed in a
/// Hugging Face name, so no `hf:` key can equal it), whose revision is a
/// free label and so must be scoped to its model.
pub fn checkpoint_key(bundle: &Bundle) -> String {
    let c = &bundle.checkpoint;
    if c.source == DIST_SOURCE {
        return format!("dist+{}--{}", bundle.namespace, bundle.name);
    }
    c.source
        .strip_prefix("hf:")
        .unwrap_or(&c.source)
        .replace('/', "--")
}

/// The revision a checkpoint is stored under. A Hugging Face revision is the
/// publisher's; a `dist` revision is a free label a publisher may reuse for
/// new weights, so it is qualified by a hash of the files' digests. A key
/// then never names two contents: an older pin keeps its weights, and two
/// bundles share a snapshot or farm only when they share the checkpoint.
pub fn checkpoint_revision(bundle: &Bundle) -> String {
    let c = &bundle.checkpoint;
    if c.source != DIST_SOURCE {
        return c.revision.clone();
    }
    let mut files: Vec<String> = c
        .files
        .iter()
        .map(|f| format!("{}:{}", f.name, f.sha256))
        .collect();
    files.sort();
    let digest = Digest::of(files.join("\n").as_bytes());
    format!("{}-{}", c.revision, &digest.as_str()[..12])
}

/// Where a `dist` checkpoint's snapshot lives:
/// `snapshots/dist+<namespace>--<name>@<revision>-<files hash>/`. The revision is
/// validated as one path component with the bundle; the namespace and name
/// are checked here too (also by `Bundle::validate`), because they become
/// path components, and a `--` inside one would make two models' keys equal.
pub fn dist_snapshot_path(store_root: &Path, bundle: &Bundle) -> Result<PathBuf> {
    for part in [&bundle.namespace, &bundle.name] {
        if !safe_repo_path(part) || part.contains('/') || part.contains("--") {
            return Err(RuntimeError::Dist(format!(
                "{}/{}: not a namespace and name a snapshot can be stored under",
                bundle.namespace, bundle.name
            )));
        }
    }
    Ok(store_root.join("snapshots").join(format!(
        "{}@{}",
        checkpoint_key(bundle),
        checkpoint_revision(bundle)
    )))
}

/// Link a `dist` checkpoint's blobs, already in the store, into its snapshot,
/// which `prepare::build` then takes exactly as it takes a Hugging Face one.
///
/// Its path names its content ([`checkpoint_revision`]), so one that exists
/// is complete and is never rewritten under a server reading it. Staged and
/// renamed, like [`fetch`], so a reader never sees a partial snapshot.
pub fn link_dist(store: &Store, bundle: &Bundle) -> Result<PathBuf> {
    let dir = dist_snapshot_path(store.root(), bundle)?;
    if dir.is_dir() {
        return Ok(dir);
    }
    let staging = dir.with_extension(format!("partial-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&staging);
    std::fs::create_dir_all(&staging).map_err(io(&staging))?;
    for f in &bundle.checkpoint.files {
        let digest = Digest::parse(&f.sha256)?;
        if !store.has(&digest) || !safe_repo_path(&f.name) {
            return Err(RuntimeError::Dist(format!(
                "{}: checkpoint blob {digest} is not in the store, or its name escapes the \
                 snapshot",
                f.name
            )));
        }
        let src = store.blob_path(&digest);
        let dst = staging.join(&f.name);
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent).map_err(io(parent))?;
        }
        if std::fs::hard_link(&src, &dst).is_err() {
            std::fs::copy(&src, &dst).map_err(io(&dst))?;
        }
    }
    if let Some(parent) = dir.parent() {
        std::fs::create_dir_all(parent).map_err(io(parent))?;
    }
    if let Err(e) = std::fs::rename(&staging, &dir) {
        let _ = std::fs::remove_dir_all(&staging);
        // Another pull linked the same content first; anything else failed.
        if !dir.is_dir() {
            return Err(io(&dir)(e));
        }
    }
    Ok(dir)
}

/// A repository path that may be written under the snapshot: relative,
/// nothing that escapes it. The rule a `dist` checkpoint's file names are
/// validated by, so both sources write the same set of paths.
pub fn safe_repo_path(name: &str) -> bool {
    plow_asset::dist::is_safe_relative_path(name)
}

/// A full 40-hex git commit id: the only revision whose content cannot move.
pub fn is_commit(revision: &str) -> bool {
    revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit())
}

fn count_shards(dir: &Path) -> usize {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
                .count()
        })
        .unwrap_or(0)
}

fn count_ggufs(dir: &Path) -> usize {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .filter(|e| {
                    let name = e.file_name().to_string_lossy().into_owned();
                    name.ends_with(".gguf") && !name.starts_with("tokenizer.")
                })
                .count()
        })
        .unwrap_or(0)
}

fn snapshot_ready(dir: &Path, shards: u32) -> bool {
    if !dir.is_dir() {
        return false;
    }
    if shards > 0 {
        count_shards(dir) >= shards as usize
    } else {
        count_shards(dir) > 0 || count_ggufs(dir) > 0
    }
}

fn io(path: &Path) -> impl FnOnce(std::io::Error) -> RuntimeError + '_ {
    move |source| RuntimeError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Fetch the snapshot, or reuse the one already in the store. Returns the
/// snapshot directory, ready for `prepare::build`.
#[cfg(feature = "dist")]
pub fn fetch(store_root: &Path, source: &str, revision: &str, shards: u32) -> Result<PathBuf> {
    use hf_hub::api::sync::ApiBuilder;
    use hf_hub::{Repo, RepoType};

    let repo = hf_repo(source)?;
    let dir = snapshot_path(store_root, repo, revision)?;
    if snapshot_ready(&dir, shards) {
        return Ok(dir);
    }

    let api = ApiBuilder::from_env()
        .with_progress(true)
        .build()
        .map_err(|e| RuntimeError::Dist(format!("hugging face client: {e}")))?;
    let api_repo = api.repo(Repo::with_revision(
        repo.to_string(),
        RepoType::Model,
        revision.to_string(),
    ));
    let info = api_repo
        .info()
        .map_err(|e| RuntimeError::Dist(format!("{repo}@{revision}: {e}")))?;
    let mut names: Vec<String> = info.siblings.into_iter().map(|s| s.rfilename).collect();
    names.sort();
    if let Some(bad) = names.iter().find(|n| !safe_repo_path(n)) {
        return Err(RuntimeError::Dist(format!(
            "{repo}@{revision} lists a file path that cannot be written: {bad}"
        )));
    }
    let found = names
        .iter()
        .filter(|n| !n.contains('/') && n.ends_with(".safetensors"))
        .count();
    let found_gguf = names
        .iter()
        .filter(|n| !n.contains('/') && n.ends_with(".gguf") && !n.starts_with("tokenizer."))
        .count();
    if shards > 0 && found < shards as usize {
        return Err(RuntimeError::Dist(format!(
            "{repo}@{revision} lists {found} safetensors shards, the bundle was built against \
             {shards}: not the checkpoint this build is joined to"
        )));
    }
    if shards == 0 && found == 0 && found_gguf == 0 {
        return Err(RuntimeError::Dist(format!(
            "{repo}@{revision} lists no top-level *.safetensors or *.gguf weight files"
        )));
    }

    // Download into the hub cache, then link into a staging directory that
    // becomes the snapshot only once every file is there.
    let staging = dir.with_extension(format!("partial-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&staging);
    std::fs::create_dir_all(&staging).map_err(io(&staging))?;
    for name in &names {
        let cached = api_repo
            .get(name)
            .map_err(|e| RuntimeError::Dist(format!("{repo}@{revision}/{name}: {e}")))?;
        let cached = std::fs::canonicalize(&cached).map_err(io(&cached))?;
        let dst = staging.join(name);
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent).map_err(io(parent))?;
        }
        if std::fs::hard_link(&cached, &dst).is_err() {
            std::fs::copy(&cached, &dst).map_err(io(&dst))?;
        }
    }
    if let Some(parent) = dir.parent() {
        std::fs::create_dir_all(parent).map_err(io(parent))?;
    }
    // An incomplete snapshot is what this download repairs: it goes.
    if dir.is_dir() && !snapshot_ready(&dir, shards) {
        let _ = std::fs::remove_dir_all(&dir);
    }
    if let Err(e) = std::fs::rename(&staging, &dir) {
        let _ = std::fs::remove_dir_all(&staging);
        // Another pull completed the same snapshot first; anything else failed.
        if !(dir.is_dir() && count_shards(&dir) >= shards as usize) {
            return Err(io(&dir)(e));
        }
    }
    Ok(dir)
}

/// Without the `dist` feature there is no Hugging Face client to fetch with.
#[cfg(not(feature = "dist"))]
pub fn fetch(_store_root: &Path, source: &str, _revision: &str, _shards: u32) -> Result<PathBuf> {
    Err(RuntimeError::Dist(format!(
        "{source}: this plowrt was built without the dist feature, so --fetch-weights cannot \
         download it; pass --checkpoint <dir>"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_hf_sources_can_be_fetched() {
        assert_eq!(hf_repo("hf:Qwen/Qwen3-0.6B").unwrap(), "Qwen/Qwen3-0.6B");
        assert!(hf_repo("Qwen/Qwen3-0.6B").is_err());
        assert!(hf_repo("hf:Qwen").is_err());
        assert!(hf_repo("hf:../x/y").is_err());
    }

    #[test]
    fn the_snapshot_sits_beside_the_farm_in_the_store() {
        let rev = "c1899de289a04d12100db370d81485cdf75e47ca";
        let p = snapshot_path(Path::new("/s"), "Qwen/Qwen3-0.6B", rev).unwrap();
        assert_eq!(
            p,
            PathBuf::from(format!("/s/snapshots/Qwen--Qwen3-0.6B@{rev}"))
        );
        for bad in ["", "main", "refs/pr/1", "..", "../x", "a\\b", "abc"] {
            assert!(
                snapshot_path(Path::new("/s"), "Qwen/Qwen3-0.6B", bad).is_err(),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn only_a_commit_hash_pins_a_checkpoint() {
        assert!(is_commit(&"a".repeat(40)));
        assert!(!is_commit("main"));
        assert!(!is_commit(&"a".repeat(7)));
        assert!(!is_commit(&"g".repeat(40)));
    }

    #[test]
    fn every_repository_path_is_written_unless_it_escapes() {
        assert!(safe_repo_path("model-00001-of-00002.safetensors"));
        assert!(safe_repo_path("onnx/model.onnx"));
        assert!(safe_repo_path("README.md"));
        assert!(!safe_repo_path("../x"));
        assert!(!safe_repo_path("a/../b"));
        assert!(!safe_repo_path("/etc/passwd"));
        assert!(!safe_repo_path(""));
        assert!(!safe_repo_path("..\\..\\outside"), "a Windows separator");
    }

    #[test]
    fn snapshot_ready_requires_at_least_one_weight_file_when_shards_is_zero() {
        let dir = std::env::temp_dir().join(format!("plow-snap-ready-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(!snapshot_ready(&dir, 0));

        std::fs::create_dir_all(&dir).unwrap();
        assert!(!snapshot_ready(&dir, 0), "empty dir must not look ready");
        std::fs::write(dir.join("tokenizer.gguf"), b"tok").unwrap();
        assert!(
            !snapshot_ready(&dir, 0),
            "tokenizer.gguf alone is not a weight file"
        );

        std::fs::write(dir.join("model.q8_0.gguf"), b"gguf").unwrap();
        assert!(snapshot_ready(&dir, 0));
        assert!(!snapshot_ready(&dir, 1));

        std::fs::write(dir.join("model.safetensors"), b"st").unwrap();
        assert!(snapshot_ready(&dir, 1));
        assert!(!snapshot_ready(&dir, 2));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Needs the network: `cargo test --features dist -- --ignored fetches_a_tiny`.
    /// A few-megabyte test repository, so the whole of it is cheap to pull.
    #[test]
    #[ignore]
    #[cfg(feature = "dist")]
    fn fetches_a_tiny_repository_whole_once_and_reuses_it() {
        let repo = "hf:hf-internal-testing/tiny-random-LlamaForCausalLM";
        const REV: &str = "9fb191250dd56d0ba7ec9785a025ed29c03d5998";
        assert!(
            fetch(&std::env::temp_dir(), repo, "main", 1).is_err(),
            "a branch is not a pin"
        );
        let root = std::env::temp_dir().join(format!("plow-weights-{}", std::process::id()));
        let dir = fetch(&root, repo, REV, 1).unwrap();
        assert!(dir.join("model.safetensors").is_file());
        assert!(dir.join("config.json").is_file());
        assert!(dir.join("tokenizer.json").is_file());
        let n = std::fs::read_dir(&dir).unwrap().count();
        assert!(n >= 6, "the whole repository, not a selection: {n} entries");
        let again = fetch(&root, repo, REV, 1).unwrap();
        assert_eq!(again, dir);
        let _ = std::fs::remove_dir_all(root);
    }
}
