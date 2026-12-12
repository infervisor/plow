//! Resolve a reference against this machine, fetch what is missing, and
//! materialize a directory `serve --assets` already knows how to load.
//!
//! Everything is verified against a digest before it is stored, and the digest
//! always names the UNCOMPRESSED bytes, so how a blob travelled is invisible
//! here. Nothing is written into the bundle directory until every blob it needs
//! is present and verified.

use plow_asset::dist::{Bundle, Constraints, LiveTarget, ModelIndex, ObjSet, Variant};

use super::{fetch, Digest, Fetch, Reference, Store};
use crate::{Result, RuntimeError};

/// What a pull would move, or did.
///
/// `fetched` counts only blobs that were actually absent, which is what makes an
/// objset-only upgrade honest: the number reported is the number transferred,
/// derived from digests rather than from what kind of change it was.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Transfer {
    pub fetched_blobs: usize,
    pub fetched_bytes: u64,
    pub reused_blobs: usize,
    pub reused_bytes: u64,
}

impl Transfer {
    pub fn total_bytes(&self) -> u64 {
        self.fetched_bytes + self.reused_bytes
    }
}

impl std::fmt::Display for Transfer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} blob(s), {} to fetch, {} already local",
            self.fetched_blobs + self.reused_blobs,
            human(self.fetched_bytes),
            human(self.reused_bytes)
        )
    }
}

pub fn human(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = bytes as f64;
    let mut u = 0;
    while v >= 1024.0 && u < UNITS.len() - 1 {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{bytes} B")
    } else {
        format!("{v:.1} {}", UNITS[u])
    }
}

/// A resolved variant and everything needed to place it on disk.
#[derive(Debug)]
pub struct Resolved {
    pub variant: Variant,
    pub bundle: Bundle,
    pub objsets: Vec<(Option<u32>, ObjSet)>,
}

impl Resolved {
    /// Every blob this variant needs, as `(path within the bundle, digest, bytes)`.
    ///
    /// Objects land where serving reads them (`plow_asset::dist::objset_root`): on NVIDIA
    /// beside the packet, segment objects under `objects/`, the asset directory the build
    /// served from; elsewhere under `hsaco/`, and a low-rung tier under
    /// `hsaco/lowrung<max>/` — the layout `scripts/glm53_serve_inner.sh` already
    /// wires `PLOW_HSACO_LOWRUNG` to, so the runtime finds them without an
    /// absolute path leaving the build host.
    pub fn files(&self) -> Result<Vec<(String, Digest, u64)>> {
        let mut out = Vec::new();
        for f in &self.bundle.files {
            out.push((f.name.clone(), Digest::parse(&f.sha256)?, f.bytes));
        }
        let root = plow_asset::dist::objset_root(&self.bundle.target.vendor);
        for (rung, set) in &self.objsets {
            let dir = match rung {
                None => root.to_string(),
                Some(max) if root.is_empty() => format!("lowrung{max}"),
                Some(max) => format!("{root}/lowrung{max}"),
            };
            for o in &set.objects {
                let name = if dir.is_empty() {
                    o.name.clone()
                } else {
                    format!("{dir}/{}", o.name)
                };
                if out.iter().any(|(n, _, _)| *n == name) {
                    return Err(RuntimeError::Dist(format!(
                        "{name}: an objset object and a bundle file share one path"
                    )));
                }
                out.push((name, Digest::parse(&o.sha256)?, o.bytes));
            }
        }
        Ok(out)
    }

    /// A `dist` checkpoint's files, as `(path within the snapshot, digest,
    /// bytes)`. Empty for an `hf:` checkpoint, which the distribution does not
    /// carry. These are fetched with the bundle but linked into the snapshot,
    /// not the bundle directory.
    /// The checkpoint's blobs: a `dist` checkpoint's files, and every view's derived bytes.
    pub fn checkpoint_files(&self) -> Result<Vec<(String, Digest, u64)>> {
        let c = &self.bundle.checkpoint;
        let mut out: Vec<(String, Digest, u64)> = c
            .files
            .iter()
            .map(|f| Ok((f.name.clone(), Digest::parse(&f.sha256)?, f.bytes)))
            .collect::<Result<_>>()?;
        for v in &c.views {
            for (d, bytes) in super::view::blobs(v) {
                out.push((format!("{}/{d}", v.dir), Digest::parse(&d)?, bytes));
            }
        }
        Ok(out)
    }

    /// Split the file list by what the store already has. No network.
    pub fn plan(&self, store: &Store) -> Result<Transfer> {
        let mut t = Transfer::default();
        // A blob both the build and the checkpoint name moves once, as in `pull`.
        let mut seen = std::collections::BTreeSet::new();
        for (_, d, bytes) in self.files()?.into_iter().chain(self.checkpoint_files()?) {
            if store.has(&d) || !seen.insert(d.as_str().to_string()) {
                t.reused_blobs += 1;
                t.reused_bytes += bytes;
            } else {
                t.fetched_blobs += 1;
                t.fetched_bytes += bytes;
            }
        }
        Ok(t)
    }
}

fn parse_json<T: serde::de::DeserializeOwned>(what: &str, bytes: &[u8]) -> Result<T> {
    serde_json::from_slice(bytes)
        .map_err(|e| RuntimeError::Dist(format!("{what}: not valid JSON for this schema: {e}")))
}

fn require(f: &dyn Fetch, path: &str) -> Result<Vec<u8>> {
    f.get(path)?
        .ok_or_else(|| RuntimeError::Dist(format!("{}: {path} is not published", f.describe())))
}

/// Fetch a model's variant index, verifying nothing: a `file://` mirror, or
/// a test. See [`index_trusted`].
pub fn index(f: &dyn Fetch, r: &Reference) -> Result<ModelIndex> {
    index_trusted(f, r, &super::sign::Trust::none())
}

/// Fetch a model's variant index and, when any key is trusted, require its
/// published signature to verify. The index names every manifest by digest
/// and each manifest its blobs, so this one check covers the whole pull.
pub fn index_trusted(
    f: &dyn Fetch,
    r: &Reference,
    trust: &super::sign::Trust,
) -> Result<ModelIndex> {
    let raw = require(f, &r.index_path())?;
    if !trust.is_empty() {
        let sig = f.get(&r.signature_path(super::Digest::of(&raw).as_str()))?;
        let sig = sig.as_deref().map(String::from_utf8_lossy);
        super::sign::verify(&raw, sig.as_deref().map(str::trim), trust)
            .map_err(|e| RuntimeError::Dist(format!("{}: {e}", r.index_path())))?;
    }
    let idx: ModelIndex = parse_json("index.json", &raw)?;
    idx.validate().map_err(RuntimeError::Dist)?;
    Ok(idx)
}

/// Resolve a reference to a variant and fetch its manifests — but no blobs.
///
/// This is what `show`, `ls --upgradable` and `--dry-run` use: enough to report
/// exactly what a pull would move, without moving it.
pub fn resolve(
    f: &dyn Fetch,
    r: &Reference,
    live: &LiveTarget,
    extra: Constraints,
) -> Result<Resolved> {
    resolve_trusted(f, r, live, extra, &super::sign::Trust::none())
}

/// [`resolve`] with the index verified against `trust` ([`index_trusted`]).
pub fn resolve_trusted(
    f: &dyn Fetch,
    r: &Reference,
    live: &LiveTarget,
    extra: Constraints,
    trust: &super::sign::Trust,
) -> Result<Resolved> {
    let idx = index_trusted(f, r, trust)?;
    let variant = super::select_variant(&idx, r, live, extra)
        .map_err(RuntimeError::Dist)?
        .clone();

    let raw = require(
        f,
        &format!("v1/{}/{}/{}", r.namespace, r.name, variant.manifest),
    )?;
    // The index states the manifest's digest, so a manifest that does not match
    // it is a mismatched or tampered publication, not merely a stale cache.
    let got = Digest::of(&raw);
    if got.as_str() != variant.sha256 {
        return Err(RuntimeError::Dist(format!(
            "{}@g{}: the index says its manifest hashes to {}, but the published manifest hashes \
             to {got}",
            variant.label, variant.generation, variant.sha256
        )));
    }
    let bundle: Bundle = parse_json("bundle.json", &raw)?;
    bundle.validate().map_err(RuntimeError::Dist)?;

    // A runtime-compiled target (Apple) ships no objset: the files are the
    // whole build, and there is nothing to pair.
    let mut objsets = Vec::new();
    let mut want: Vec<(Option<u32>, String, String)> = Vec::new();
    if let Some(os) = &bundle.objset {
        want.push((None, os.manifest.clone(), os.sha256.clone()));
        for l in &os.lowrung {
            want.push((
                Some(l.max),
                format!("v1/objsets/{}.json", l.objset_id),
                l.sha256.clone(),
            ));
        }
    }
    // Every objset manifest is verified, rung overrides included. Skipping the
    // rungs would leave a hole in the chain of custody exactly where the decode
    // objects live: their contents are checked against digests the manifest
    // itself names, so an unverified manifest can name anything.
    for (rung, path, sha) in want {
        let raw = require(f, &path)?;
        let got = Digest::of(&raw);
        if got.as_str() != sha {
            return Err(RuntimeError::Dist(format!(
                "{path}: objset manifest hashes to {got}, the bundle records {sha}"
            )));
        }
        let set: ObjSet = parse_json(&path, &raw)?;
        set.validate().map_err(RuntimeError::Dist)?;
        // A specialised object pairs only with the packet that produced it.
        // Checking here means a mismatched publication is refused before a
        // single object byte moves, rather than twenty frames into the loader.
        set.pairs_with(bundle.pairing_hash.as_deref())
            .map_err(RuntimeError::Dist)?;
        if rung.is_none()
            && bundle.target.vendor == "google"
            && !bundle.files.iter().any(|f| f.role == "packet")
            && !set.objects.iter().any(|o| o.name == "objects.json")
        {
            return Err(RuntimeError::Dist("TPU bundle lacks objects.json".into()));
        }
        objsets.push((rung, set));
    }

    Ok(Resolved {
        variant,
        bundle,
        objsets,
    })
}

/// Fetch every missing blob, verify it, and materialize the bundle directory —
/// and, for a `dist` checkpoint, its snapshot (see [`super::weights::link_dist`]).
pub fn pull(
    store: &Store,
    f: &dyn Fetch,
    resolved: &Resolved,
) -> Result<(std::path::PathBuf, Transfer)> {
    let files = resolved.files()?;
    let checkpoint = resolved.checkpoint_files()?;
    let mut t = Transfer::default();
    for (name, digest, bytes) in files.iter().chain(&checkpoint) {
        if store.has(digest) {
            t.reused_blobs += 1;
            t.reused_bytes += bytes;
            continue;
        }
        // Streamed: a checkpoint shard may not fit in memory. The store hashes
        // as it writes and refuses a mismatch, so a corrupted transfer never
        // reaches it under a name that promises its content.
        fetch::blob_into(f, digest, store)
            .map_err(|e| RuntimeError::Dist(format!("{name}: {e}")))?;
        t.fetched_blobs += 1;
        t.fetched_bytes += bytes;
    }
    let flat: Vec<(String, Digest)> = files.into_iter().map(|(n, d, _)| (n, d)).collect();
    let dir = store.materialize(&resolved.variant.variant_id, &flat)?;
    store.record_bundle(&dir, &resolved.bundle)?;
    if !checkpoint.is_empty() {
        let digests: Vec<Digest> = checkpoint.into_iter().map(|(_, d, _)| d).collect();
        store.keep(&dir, &digests)?;
        if resolved.bundle.checkpoint.source == plow_asset::dist::DIST_SOURCE {
            super::weights::link_dist(store, &resolved.bundle)?;
        }
    }
    Ok((dir, t))
}

#[cfg(test)]
#[path = "pull_tests.rs"]
mod tests;
