//! A model's serve manifest (`plow_asset::serve_manifest`): the packet's `serve.json`, or — for a
//! packet emitted before the section existed — the same values read from the checkpoint's HF
//! files, which is what the runtime used to do at each use site.

use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use plow_asset::serve_manifest::{self, ServeManifest};

use crate::{Result, RuntimeError};

#[derive(Debug)]
pub struct ServeInfo {
    pub manifest: ServeManifest,
    /// The packet's `plow.multimodal.v1` contract: which media parts it serves and how.
    pub multimodal: Option<plow_asset::multimodal::MmContract>,
    /// The packet carried `serve.json`. A legacy packet keeps every legacy fallback (built-in
    /// chat builders, `<think>` splitting); a packet that carries the section is taken at its word.
    pub from_packet: bool,
}

/// Canonical served model name for a standalone packet bundle (ASR or TTS):
/// `bundle.json["name"]` -> `pipeline.strings["served_name" | "model_name"]` ->
/// non-generic `pipeline.name` -> packet file stem -> bundle dir name -> `fallback`.
pub fn resolve_packet_served_name(
    dir: &Path,
    packet: &Path,
    pipeline: &plow_asset::packet_pipeline::PacketPipeline,
    fallback: &str,
) -> String {
    let bundle_name = std::fs::read(dir.join("bundle.json"))
        .ok()
        .and_then(|raw| serde_json::from_slice::<serde_json::Value>(&raw).ok())
        .and_then(|v| v.get("name")?.as_str().map(str::trim).map(str::to_string))
        .filter(|s| !s.is_empty());
    let pipe_string_name = ["served_name", "model_name"]
        .into_iter()
        .find_map(|k| pipeline.strings.get(k))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let pipe_name = (!pipeline.name.trim().is_empty()
        && !matches!(pipeline.name.trim(), "transcribe" | "speech"))
    .then(|| pipeline.name.trim().to_string());
    let stem_name = packet
        .file_stem()
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let dir_name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    bundle_name
        .or(pipe_string_name)
        .or(pipe_name)
        .or(stem_name)
        .or(dir_name)
        .unwrap_or_else(|| fallback.to_string())
}

/// The packet's `serve.json` bytes, read from the section directory without loading the packet.
pub fn read_section(pkt: &Path) -> Result<Option<Vec<u8>>> {
    read_named_section(pkt, serve_manifest::SECTION)
}

/// The packet's multimodal contract, when it carries one.
pub fn read_multimodal(pkt: &Path) -> Result<Option<plow_asset::multimodal::MmContract>> {
    let Some(bytes) = read_named_section(pkt, plow_asset::multimodal::SECTION)? else {
        return Ok(None);
    };
    plow_asset::multimodal::MmContract::from_json(&bytes)
        .map(Some)
        .map_err(|e| RuntimeError::Device(format!("{}: {e}", pkt.display())))
}

/// A metadata section's bytes, read from the section directory without loading the packet.
pub fn read_named_section(pkt: &Path, section: &str) -> Result<Option<Vec<u8>>> {
    let io = |source| RuntimeError::Io {
        path: pkt.to_path_buf(),
        source,
    };
    let bad = |what: &str| RuntimeError::Device(format!("{}: {what}", pkt.display()));
    let mut f = std::fs::File::open(pkt).map_err(io)?;
    let len = f.metadata().map_err(io)?.len();
    let mut hdr = [0u8; 64];
    f.read_exact(&mut hdr).map_err(io)?;
    let dir = u64::from_le_bytes(hdr[40..48].try_into().expect("8 bytes"));
    if dir == 0 {
        return Ok(None);
    }
    if dir.checked_add(8).is_none_or(|end| end > len) {
        return Err(bad("section directory past the end of the packet"));
    }
    f.seek(SeekFrom::Start(dir)).map_err(io)?;
    let mut head = [0u8; 8];
    f.read_exact(&mut head).map_err(io)?;
    if &head[..4] != packet::devbuild::SECT_MAGIC {
        return Err(bad("bad section directory magic"));
    }
    let n = u32::from_le_bytes(head[4..8].try_into().expect("4 bytes")) as u64;
    if n > 4096 || dir + 8 + n * 48 > len {
        return Err(bad("section directory truncated"));
    }
    let mut entries = vec![0u8; (n * 48) as usize];
    f.read_exact(&mut entries).map_err(io)?;
    let mut found = None;
    for e in entries.chunks_exact(48) {
        let name = &e[24..48];
        let name = &name[..name.iter().position(|&b| b == 0).unwrap_or(24)];
        let kind = u32::from_le_bytes(e[0..4].try_into().expect("4 bytes"));
        if name == section.as_bytes() && kind == packet::devbuild::SECT_METADATA {
            if found.is_some() {
                return Err(bad(&format!("two {section} sections")));
            }
            let off = u64::from_le_bytes(e[8..16].try_into().expect("8 bytes"));
            let size = u64::from_le_bytes(e[16..24].try_into().expect("8 bytes"));
            if size > 16 << 20 || off.checked_add(size).is_none_or(|end| end > len) {
                return Err(bad(&format!("{section} section range outside the packet")));
            }
            found = Some((off, size));
        }
    }
    let Some((off, size)) = found else {
        return Ok(None);
    };
    f.seek(SeekFrom::Start(off)).map_err(io)?;
    let mut data = vec![0u8; size as usize];
    f.read_exact(&mut data).map_err(io)?;
    Ok(Some(data))
}

/// Resolve the serve manifest of the bundle in `asset_dir` served against `checkpoint_dir`, and
/// check the checkpoint against the packet's weight pins. A mismatch is fatal and names the
/// bundle, the checkpoint and each file that differs.
pub fn resolve(asset_dir: &Path, checkpoint_dir: &Path) -> Result<ServeInfo> {
    let pkt = crate::asset::devblob::DevBlob::find_in_dir(asset_dir)?;
    let section = match &pkt {
        Some(p) => read_section(p)?,
        None => None,
    };
    let multimodal = match &pkt {
        Some(p) => read_multimodal(p)?,
        None => None,
    };
    let Some(bytes) = section else {
        return Ok(ServeInfo {
            manifest: ServeManifest::from_checkpoint(asset_dir, checkpoint_dir),
            multimodal,
            from_packet: false,
        });
    };
    let manifest = ServeManifest::parse(&bytes).map_err(RuntimeError::Device)?;
    if !manifest.weights.is_empty() {
        serve_manifest::verify_pins(checkpoint_dir, &manifest.weights).map_err(|e| {
            // A missing tensor says more than a shard header digest: name it when it is the cause.
            if let Some(pkt) = &pkt {
                if let Some(err) = missing_weights_refusal(pkt, checkpoint_dir) {
                    return err;
                }
            }
            RuntimeError::Device(format!(
                "model {}: {e} (checkpoint from {}; pass `--assets {},checkpoint=<dir>` with the \
                 checkpoint the packet was emitted against)",
                asset_dir.display(),
                checkpoint_source(asset_dir).1,
                asset_dir.display()
            ))
        })?;
        tracing::info!(model = %asset_dir.display(), checkpoint = %checkpoint_dir.display(),
            shards = manifest.weights.len(), "checkpoint matches the packet's weight pins");
    } else if checkpoint_dir.is_dir() {
        tracing::warn!(model = %asset_dir.display(), checkpoint = %checkpoint_dir.display(),
            "the packet records no weight pins: checkpoint identity is checked only by tensor byte \
             sizes at bind");
    }
    Ok(ServeInfo {
        manifest,
        multimodal,
        from_packet: true,
    })
}

/// Refuse unless `checkpoint_dir` declares every tensor packet `pkt` binds; with no checkpoint,
/// unless the packet binds none. Reads the packet and the shard headers only, and fails closed:
/// a packet or header it cannot read is a refusal.
#[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
pub fn check_bound_weights(pkt: &Path, checkpoint_dir: Option<&Path>) -> Result<()> {
    let raw = std::fs::read(pkt).map_err(|source| RuntimeError::Io {
        path: pkt.to_path_buf(),
        source,
    })?;
    // Static: whether placement can be dispatched is the serving backend's question.
    let blob = crate::asset::devblob::DevBlob::parse_unguarded(&raw)?;
    let missing = crate::asset::checkpoint::missing_weights_in(&blob, &raw, checkpoint_dir)?;
    if missing.is_empty() {
        return Ok(());
    }
    Err(match checkpoint_dir {
        Some(dir) => crate::asset::checkpoint::missing_weights_error(dir, &missing),
        None => RuntimeError::Rejected(format!(
            "{} binds {} checkpoint tensor(s) (first {}) but its bundle names no checkpoint",
            pkt.display(),
            missing.len(),
            missing[0]
        )),
    })
}

/// Refuse a packet file that does not parse.
#[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
pub fn check_packet(pkt: &Path) -> Result<()> {
    let raw = std::fs::read(pkt).map_err(|source| RuntimeError::Io {
        path: pkt.to_path_buf(),
        source,
    })?;
    crate::asset::devblob::DevBlob::parse_unguarded(&raw)
        .map(|_| ())
        .map_err(|e| RuntimeError::Rejected(format!("{}: {e}", pkt.display())))
}

#[cfg(not(any(feature = "cuda", feature = "hsa", feature = "cpu")))]
pub fn check_packet(pkt: &Path) -> Result<()> {
    check_bound_weights(pkt, None)
}

#[cfg(not(any(feature = "cuda", feature = "hsa", feature = "cpu")))]
pub fn check_bound_weights(pkt: &Path, _checkpoint_dir: Option<&Path>) -> Result<()> {
    Err(RuntimeError::Rejected(format!(
        "{}: this plowrt has no packet reader (built without cuda, hsa or cpu), so it cannot \
         check the weights the packet binds",
        pkt.display()
    )))
}

/// The [`crate::asset::checkpoint::missing_weights_error`] for `pkt` against `checkpoint_dir`, when
/// the checkpoint lacks a tensor the packet binds.
#[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
fn missing_weights_refusal(pkt: &Path, checkpoint_dir: &Path) -> Option<RuntimeError> {
    let raw = std::fs::read(pkt).ok()?;
    let blob = crate::asset::devblob::DevBlob::parse(&raw).ok()?;
    let missing = crate::asset::checkpoint::missing_weights(&blob, &raw, checkpoint_dir).ok()?;
    (!missing.is_empty())
        .then(|| crate::asset::checkpoint::missing_weights_error(checkpoint_dir, &missing))
}

#[cfg(not(any(feature = "cuda", feature = "hsa", feature = "cpu")))]
fn missing_weights_refusal(_pkt: &Path, _checkpoint_dir: &Path) -> Option<RuntimeError> {
    None
}

/// Where a bundle's checkpoint came from (see [`checkpoint_dir`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointSource {
    /// `--assets <dir>,checkpoint=<path>` (or a control-plane load naming one).
    Explicit,
    /// `<assets>/checkpoint`.
    Bundled,
    /// The process-wide `PLOW_CHECKPOINT` / `--rt-checkpoint`.
    Process,
    /// None of the above exists; `<assets>/checkpoint` is reported.
    Missing,
}

impl std::fmt::Display for CheckpointSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Explicit => "--assets ...,checkpoint=",
            Self::Bundled => "<assets>/checkpoint",
            Self::Process => "PLOW_CHECKPOINT",
            Self::Missing => "nowhere: no checkpoint=, no <assets>/checkpoint, no PLOW_CHECKPOINT",
        })
    }
}

type CheckpointMap = parking_lot::RwLock<std::collections::HashMap<PathBuf, PathBuf>>;

fn explicit_checkpoints() -> &'static CheckpointMap {
    static MAP: std::sync::OnceLock<CheckpointMap> = std::sync::OnceLock::new();
    MAP.get_or_init(Default::default)
}

fn map_key(asset_dir: &Path) -> PathBuf {
    std::fs::canonicalize(asset_dir).unwrap_or_else(|_| asset_dir.to_path_buf())
}

/// A `.gguf` file named as a checkpoint is served through the Hugging Face directory it
/// materializes as; every other path is returned unchanged.
fn gguf_checkpoint(checkpoint: &Path) -> Result<PathBuf> {
    if !(checkpoint.extension().is_some_and(|e| e == "gguf") && checkpoint.is_file()) {
        return Ok(checkpoint.to_path_buf());
    }
    #[cfg(feature = "gguf")]
    return crate::asset::gguf::hf::materialize(checkpoint);
    #[cfg(not(feature = "gguf"))]
    Err(RuntimeError::Rejected(format!(
        "{}: a GGUF checkpoint needs a plowrt built with the `gguf` feature",
        checkpoint.display()
    )))
}

/// Pair the bundle in `asset_dir` with an explicit checkpoint for the rest of the process. A
/// second, different pairing for the same bundle is refused. A `.gguf` checkpoint is converted
/// first (see [`crate::asset::gguf::hf`]).
pub fn set_checkpoint(asset_dir: &Path, checkpoint: &Path) -> Result<()> {
    let checkpoint = &gguf_checkpoint(checkpoint)?;
    let mut map = explicit_checkpoints().write();
    let key = map_key(asset_dir);
    match map.get(&key) {
        Some(have) if map_key(have) != map_key(checkpoint) => Err(RuntimeError::Rejected(format!(
            "{}: already paired with checkpoint {}, not {}",
            asset_dir.display(),
            have.display(),
            checkpoint.display()
        ))),
        _ => {
            map.insert(key, checkpoint.to_path_buf());
            Ok(())
        }
    }
}

/// Forget `asset_dir`'s explicit checkpoint pairing (a control-plane registration rolled back).
pub fn clear_checkpoint(asset_dir: &Path) {
    explicit_checkpoints().write().remove(&map_key(asset_dir));
}

/// Split one `--assets` value, `<dir>[,checkpoint=<path>][,slug=<name>]`, and record the
/// pairing. A value that names an existing path is taken literally (a directory name may contain
/// a comma).
pub fn take_asset_arg(arg: &Path) -> Result<PathBuf> {
    take_asset_spec(arg).map(|(dir, _)| dir)
}

/// [`take_asset_arg`] plus the `slug=` the bundle is served under (default: the manifest's
/// name), so one bundle can be served twice under two names.
pub fn take_asset_spec(arg: &Path) -> Result<(PathBuf, Option<String>)> {
    let (dir, checkpoint, slug) = split_asset_arg(arg)?;
    if let Some(checkpoint) = checkpoint {
        set_checkpoint(&dir, &checkpoint)?;
    }
    Ok((dir, slug))
}

type AssetArg = (PathBuf, Option<PathBuf>, Option<String>);

fn split_asset_arg(arg: &Path) -> Result<AssetArg> {
    let Some(text) = arg.to_str().filter(|_| !arg.exists()) else {
        return Ok((arg.to_path_buf(), None, None));
    };
    let mut fields = text.split(',');
    let dir = PathBuf::from(fields.next().unwrap_or_default());
    let (mut checkpoint, mut slug) = (None, None);
    for field in fields {
        match field.split_once('=') {
            Some(("checkpoint", path)) if !path.is_empty() && checkpoint.is_none() => {
                checkpoint = Some(PathBuf::from(path))
            }
            // `#` is the DP rank separator of an instance key (`serve::dp::rank_key`).
            Some(("slug", name)) if !name.is_empty() && !name.contains('#') && slug.is_none() => {
                slug = Some(name.to_string())
            }
            _ => {
                return Err(RuntimeError::Rejected(format!(
                    "--assets {text:?}: expected DIR[,checkpoint=PATH][,slug=NAME]"
                )))
            }
        }
    }
    Ok((dir, checkpoint, slug))
}

/// The checkpoint a bundle serves against: the explicit per-bundle pairing
/// (`--assets <dir>,checkpoint=<path>`), else `<assets>/checkpoint`, else the process-wide
/// `PLOW_CHECKPOINT`. Every consumer of a bundle's HF files (weights, tokenizer, generation and
/// processor configs, chat template) resolves through here.
pub fn checkpoint_dir(asset_dir: &Path) -> PathBuf {
    checkpoint_source(asset_dir).0
}

pub fn checkpoint_source(asset_dir: &Path) -> (PathBuf, CheckpointSource) {
    let explicit = explicit_checkpoints()
        .read()
        .get(&map_key(asset_dir))
        .cloned();
    let process = crate::config::RuntimeConfig::get().checkpoint.clone();
    checkpoint_with(explicit, asset_dir, process.as_deref())
}

fn checkpoint_with(
    explicit: Option<PathBuf>,
    asset_dir: &Path,
    process: Option<&str>,
) -> (PathBuf, CheckpointSource) {
    if let Some(path) = explicit {
        return (path, CheckpointSource::Explicit);
    }
    let bundled = asset_dir.join("checkpoint");
    if bundled.is_dir() {
        return (bundled, CheckpointSource::Bundled);
    }
    match process.filter(|p| !p.is_empty()) {
        Some(path) => (PathBuf::from(path), CheckpointSource::Process),
        None => (bundled, CheckpointSource::Missing),
    }
}

/// Log where each bundle's checkpoint comes from, and warn where the legacy process-wide
/// `PLOW_CHECKPOINT` is ambiguous: applied to several bundles, or shadowed by a bundle's own.
pub fn log_checkpoints(asset_dirs: &[PathBuf]) {
    let process = crate::config::RuntimeConfig::get().checkpoint.clone();
    let mut via_process = Vec::new();
    for dir in asset_dirs {
        let (path, source) = checkpoint_source(dir);
        tracing::info!(model = %dir.display(), checkpoint = %path.display(), %source, "bundle checkpoint");
        match source {
            CheckpointSource::Process => via_process.push(dir.display().to_string()),
            CheckpointSource::Bundled if process.as_deref().is_some_and(|p| !p.is_empty()) => {
                tracing::warn!(
                    model = %dir.display(),
                    "PLOW_CHECKPOINT is ignored for this bundle: its own checkpoint/ wins (pass \
                     `--assets DIR,checkpoint=PATH` to pair it explicitly)"
                )
            }
            _ => {}
        }
    }
    if via_process.len() > 1 {
        tracing::warn!(models = ?via_process,
            "the process-wide PLOW_CHECKPOINT serves more than one bundle; pair each with \
             `--assets DIR,checkpoint=PATH`");
    }
}

/// The object directory of one bundle: an explicit `PLOW_PF_SEG_DIR` / `--pf-seg-dir` (which
/// applies to every bundle of the process), else the bundle's own `objects/`. Never derived
/// from another bundle, so co-served bundles each pair with their own specialised objects.
pub fn objects_dir(assets_dir: &Path) -> Option<PathBuf> {
    objects_dir_with(
        crate::config::RuntimeConfig::get().nv.pf_seg_dir.as_deref(),
        assets_dir,
    )
}

fn objects_dir_with(explicit: Option<&str>, assets_dir: &Path) -> Option<PathBuf> {
    explicit
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            let own = assets_dir.join("objects");
            own.is_dir().then_some(own)
        })
}

/// `serve.json` serve-knob defaults of the bundles in `asset_dirs`, as `(knob, value, source)`:
/// what startup exports into the environment. A bundle's `objects/` and `cublaslt_algos.jsonl`
/// are not exported: each engine resolves its own ([`objects_dir`], `Lt::load`). A knob the
/// environment already sets is left out, so an explicit setting always wins.
///
/// Two bundles may ask different values of an ENGINE-scoped knob (`knob_spec::knob_scope`):
/// each engine resolves its own bundle's ([`crate::config::bundle_config`]), and the first value
/// is what non-engine code sees. A process-scoped knob has one value, so a disagreement there
/// is refused.
pub fn asset_env_defaults(
    asset_dirs: &[PathBuf],
    env: impl Fn(&str) -> Option<String>,
) -> Result<Vec<(String, String, String)>> {
    let mut out: Vec<(String, String, String)> = Vec::new();
    for dir in asset_dirs {
        let Some((pkt, defaults)) = bundle_serve_defaults(dir)? else {
            continue;
        };
        let source = pkt.display().to_string();
        for (key, value) in defaults {
            if env(&key).is_some() {
                continue;
            }
            if let Some((_, have, from)) = out.iter().find(|(k, _, _)| *k == key) {
                if *have != value
                    && crate::knob_spec::knob_scope(&key)
                        != Some(crate::knob_spec::KnobScope::Engine)
                {
                    return Err(RuntimeError::Rejected(format!(
                        "{key}: {from} asks for {have} and {source} for {value}; it is one value \
                         per process, set {key} explicitly to serve both"
                    )));
                }
                continue;
            }
            out.push((key, value, source.clone()));
        }
    }
    Ok(out)
}

/// The packet serve defaults of the bundle in `dir` (`None` without a device packet), every
/// key a registered runtime knob; a renamed knob is carried over to its new name, other removed
/// knobs are dropped with a warning.
pub fn bundle_serve_defaults(dir: &Path) -> Result<Option<(PathBuf, Vec<(String, String)>)>> {
    // A Trainium packet has no section for them. Those of its bundle are in the manifest, and a directory that
    // plowc wrote has none.
    let (pkt, defaults) = if dir.join(plow_asset::neuron_packet::BUNDLE_PATH).is_file() {
        let manifest = dir.join(plow_asset::dist::BUNDLE_MANIFEST);
        let Ok(json) = std::fs::read(&manifest) else {
            return Ok(None);
        };
        let bundle: std::result::Result<plow_asset::dist::Bundle, _> =
            serde_json::from_slice(&json);
        let bundle = bundle.map_err(|source| RuntimeError::Json {
            path: manifest.clone(),
            source,
        })?;
        (manifest, bundle.runtime_env)
    } else {
        let Some(pkt) = crate::asset::devblob::DevBlob::find_in_dir(dir)? else {
            return Ok(None);
        };
        let Some(bytes) = read_section(&pkt)? else {
            return Ok(Some((pkt, Vec::new())));
        };
        let m = ServeManifest::parse(&bytes).map_err(RuntimeError::Device)?;
        (pkt, m.serve_defaults)
    };
    let mut out = Vec::with_capacity(defaults.len());
    for (key, value) in &defaults {
        if let Some(renamed) = crate::knob_spec::renamed_serve_default(key, value) {
            let (key, value) =
                renamed.map_err(|e| RuntimeError::Rejected(format!("{}: {e}", pkt.display())))?;
            // A packet carrying both spellings keeps the new one.
            if !defaults.contains_key(&key) {
                out.push((key, value));
            }
            continue;
        }
        if crate::knob_spec::is_removed_env(key) {
            tracing::warn!(
                knob = key.as_str(),
                packet = %pkt.display(),
                "packet serve default names a removed knob; ignored"
            );
            continue;
        }
        if !crate::knob_spec::is_runtime_env(key) {
            return Err(RuntimeError::Rejected(format!(
                "{}: serve default {key} is not a registered plowrt runtime knob",
                pkt.display()
            )));
        }
        out.push((key.clone(), value.clone()));
    }
    Ok(Some((pkt, out)))
}

/// The runtime contract this plowrt implements. A bundle whose `build.json`
/// `runtime_requires.plowrt_contract` is higher needs a newer plowrt.
pub const RUNTIME_CONTRACT: u32 = plow_asset::RUNTIME_CONTRACT;

/// The cuBLASLt release grouped matmul (`cublasLtGroupedMatrixLayoutCreate`) needs on Hopper.
const GROUPED_LT: usize = 130400;

/// What a bundle needs from the runtime, read from its emit-time `build.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RuntimeRequires {
    /// Minimum `cublasLtGetVersion` (13.4.0 = 130400) and why.
    pub cublaslt: Option<(usize, String)>,
    /// Minimum [`RUNTIME_CONTRACT`].
    pub plowrt_contract: u32,
}

/// `build.json` `runtime_requires` (`{"cublaslt": "13.4", "plowrt_contract": 1}`) when the
/// bundle declares it; otherwise derived from the emit knobs the packet was built with: a grouped
/// cuBLASLt MoE route (`emit.moe_pf_lt` / `emit.moe_dec_lt`) needs cuBLASLt 13.4. A bundle without
/// `build.json` requires nothing; one whose `build.json` cannot be read or parsed is refused.
pub fn runtime_requires(asset_dir: &Path) -> Result<RuntimeRequires> {
    let path = asset_dir.join(crate::asset::packet_image::BUILD_FILE);
    let Some(build) = crate::asset::packet_image::BuildInfo::read(&path)? else {
        return Ok(RuntimeRequires::default());
    };
    let mut doc = serde_json::Map::new();
    for (key, value) in [
        ("runtime_requires", &build.runtime_requires),
        ("knobs", &build.knobs),
    ] {
        if let Some(v) = value {
            doc.insert(key.into(), v.clone());
        }
    }
    runtime_requires_from(&serde_json::Value::Object(doc))
        .map_err(|e| RuntimeError::Rejected(format!("{}: {e}", path.display())))
}

fn runtime_requires_from(
    build: &serde_json::Value,
) -> std::result::Result<RuntimeRequires, String> {
    let mut out = RuntimeRequires::default();
    if let Some(declared) = build.get("runtime_requires") {
        if let Some(v) = declared.get("cublaslt") {
            let text = v
                .as_str()
                .ok_or("runtime_requires.cublaslt must be a version string")?;
            out.cublaslt = Some((parse_version(text)?, "declared in build.json".into()));
        }
        if let Some(v) = declared.get("plowrt_contract") {
            out.plowrt_contract = v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("runtime_requires.plowrt_contract must be an integer")?;
        }
        return Ok(out);
    }
    let knob = |k: &str| {
        build.pointer(&format!("/knobs/values/{}", k.replace('/', "~1"))) == Some(&true.into())
    };
    let grouped: Vec<&str> = ["emit.moe_pf_lt", "emit.moe_dec_lt"]
        .into_iter()
        .filter(|k| knob(k))
        .collect();
    if !grouped.is_empty() {
        out.cublaslt = Some((
            GROUPED_LT,
            format!("grouped cuBLASLt MoE route ({})", grouped.join(", ")),
        ));
    }
    Ok(out)
}

/// `13`, `13.4` or `13.4.2` as `cublasLtGetVersion` encodes it.
fn parse_version(text: &str) -> std::result::Result<usize, String> {
    let parts: Vec<usize> = text
        .trim()
        .split('.')
        .map(|p| {
            p.parse()
                .map_err(|_| format!("bad cuBLASLt version {text:?}"))
        })
        .collect::<std::result::Result<_, _>>()?;
    match parts[..] {
        [major] => Ok(major * 10000),
        [major, minor] if minor < 100 => Ok(major * 10000 + minor * 100),
        [major, minor, patch] if minor < 100 && patch < 100 => {
            Ok(major * 10000 + minor * 100 + patch)
        }
        _ => Err(format!("bad cuBLASLt version {text:?}")),
    }
}

fn show_version(v: usize) -> String {
    format!("{}.{}.{}", v / 10000, v / 100 % 100, v % 100)
}

/// Fail closed when a packet uses a contract-gated feature its `build.json` does not declare
/// (a load-time concatenated weight or `GluPitched`: `RUNTIME_CONTRACT_CONCAT`), so dropping
/// `runtime_requires` cannot route such a packet past an older runtime's refusal.
/// The first contract-4 feature `blob` uses (derived concat weights, a row-pitched source), if any.
pub fn concat_feature(blob: &crate::asset::devblob::DevBlob, raw: &[u8]) -> Result<Option<String>> {
    Ok(blob
        .reserved_metadata(raw, plow_asset::derived_weights::SECTION)?
        .map(|_| plow_asset::derived_weights::SECTION.to_string())
        .or_else(|| {
            blob.tensors
                .iter()
                .find(|t| t.name.starts_with(packet::names::CONCAT_PREFIX))
                .map(|t| t.name.clone())
        })
        .or_else(|| {
            blob.progs
                .iter()
                .flat_map(|p| &p.insts)
                .find_map(pitched_source)
                .map(|(op, _)| format!("a row-pitched {op:?} source"))
        }))
}

/// Refuse a packet with contract-4 features on a backend that does not implement them.
pub fn refuse_concat_features(blob: &crate::asset::devblob::DevBlob, raw: &[u8]) -> Result<()> {
    match concat_feature(blob, raw)? {
        Some(feature) => Err(RuntimeError::Rejected(format!(
            "packet uses derived concat weights / pitched ops (contract {}: {feature}) that this \
             backend does not implement",
            plow_asset::RUNTIME_CONTRACT_CONCAT
        ))),
        None => Ok(()),
    }
}

pub fn check_packet_contract(
    packet: &Path,
    blob: &crate::asset::devblob::DevBlob,
    raw: &[u8],
) -> Result<()> {
    let concat = concat_feature(blob, raw)?;
    for d in blob.progs.iter().flat_map(|p| &p.insts) {
        if let Some((op, footprint)) = pitched_source(d) {
            let slot = if matches!(
                op,
                packet::dev::DevOp::QwenQGateSplit | packet::dev::DevOp::QwenGatedNorm
            ) {
                2
            } else {
                1
            };
            let bytes = |h: u16| blob.tensors.get(usize::from(h)).map(|t| t.bytes);
            let fits = footprint
                .zip(bytes(d.t[slot]))
                .is_some_and(|(elements, have)| elements.checked_mul(2).is_some_and(|b| b <= have));
            if !fits {
                return Err(RuntimeError::Rejected(format!(
                    "{}: {op:?} reads past its row-pitched source",
                    packet.display()
                )));
            }
            // Outputs are written row by row while later rows of the source are still unread.
            let outputs: &[usize] = match op {
                packet::dev::DevOp::QwenQGateSplit => &[0, 1],
                // The conv also rewrites its history from the source rows.
                packet::dev::DevOp::QwenGdnConv | packet::dev::DevOp::QwenGdnConvPrefill => &[0, 3],
                _ => &[0],
            };
            if outputs.iter().any(|&o| d.t[o] == d.t[slot]) {
                return Err(RuntimeError::Rejected(format!(
                    "{}: {op:?} writes the row-pitched source it reads",
                    packet.display()
                )));
            }
            // The pitched split moves 16-byte vectors.
            if op == packet::dev::DevOp::QwenQGateSplit && (d.i[1] % 8 != 0 || d.i[3] % 8 != 0) {
                return Err(RuntimeError::Rejected(format!(
                    "{}: {op:?} pitch or head dim is not a multiple of 8 elements",
                    packet.display()
                )));
            }
            // The conv's and gated norm's vector loads (16 / 8 bytes) need an 8-element pitch and
            // column.
            let gdn = matches!(
                op,
                packet::dev::DevOp::QwenGdnConv
                    | packet::dev::DevOp::QwenGdnConvPrefill
                    | packet::dev::DevOp::QwenGatedNorm
            );
            if gdn && ((d.fj[2] & 0xFFFF) % 8 != 0 || (d.fj[2] >> 16) % 8 != 0) {
                return Err(RuntimeError::Rejected(format!(
                    "{}: {op:?} pitch or column is not a multiple of 8 elements",
                    packet.display()
                )));
            }
        }
    }
    let Some(feature) = concat else {
        return Ok(());
    };
    let declared = match blob.abi(raw)? {
        Some(abi) => abi.contract,
        None => runtime_requires(packet.parent().unwrap_or(Path::new(".")))?.plowrt_contract,
    };
    if declared < plow_asset::RUNTIME_CONTRACT_CONCAT {
        return Err(RuntimeError::Rejected(format!(
            "{}: uses {feature} but declares plowrt contract {declared} (needs {})",
            packet.display(),
            plow_asset::RUNTIME_CONTRACT_CONCAT
        )));
    }
    Ok(())
}

/// An instruction that reads a row-pitched source (an N-concatenated projection's output): the
/// op and the source elements it reads, `None` when its pitch fields are inconsistent.
fn pitched_source(d: &packet::dev::DevInst64) -> Option<(packet::dev::DevOp, Option<u64>)> {
    use packet::dev::DevOp;
    let op = DevOp::from_u16(d.op)?;
    let span = |rows: u64, stride: u64, col: u64, width: u64| {
        (width > 0 && rows > 0 && col + width <= stride)
            .then(|| (rows - 1).checked_mul(stride)?.checked_add(col + width))
            .flatten()
    };
    let (i, w) = (|k: usize| u64::from(d.i[k]), u64::from(d.fj[2]));
    match op {
        DevOp::GluPitched => {
            let (n, width) = (i(0), i(2));
            let rows = (width > 0 && n % width == 0).then(|| n / width);
            Some((op, rows.and_then(|r| span(r, i(3), i(4), width))))
        }
        DevOp::QwenQGateSplit if d.i[3] != 0 => Some((op, span(i(2), i(3), 0, 2 * i(0) * i(1)))),
        DevOp::QwenHeadNormRope if w != 0 => {
            Some((op, span(i(3), w & 0xFFFF, w >> 16, i(0) * i(1))))
        }
        // x[B or T rows][C]; the prefill conv's i2 is the bucket's rows (plowrt lowers it to the
        // real rows per chunk).
        DevOp::QwenGdnConv | DevOp::QwenGdnConvPrefill if w != 0 => {
            Some((op, span(i(2), w & 0xFFFF, w >> 16, i(0))))
        }
        DevOp::QwenGatedNorm if w != 0 => Some((op, span(i(2), w & 0xFFFF, w >> 16, i(0) * i(1)))),
        _ => None,
    }
}

/// Fail closed when this runtime cannot serve the bundle: an older runtime contract than it
/// declares, or a cuBLASLt (`lt`: the library this process binds, or why none loads) older than
/// it needs.
pub fn check_runtime(
    asset_dir: &Path,
    req: &RuntimeRequires,
    lt: &std::result::Result<(PathBuf, usize), String>,
) -> Result<()> {
    if req.plowrt_contract > RUNTIME_CONTRACT {
        return Err(RuntimeError::Rejected(format!(
            "model {} needs plowrt runtime contract {}; this plowrt implements {RUNTIME_CONTRACT}. \
             Deploy the plowrt this bundle was released with (or newer).",
            asset_dir.display(),
            req.plowrt_contract
        )));
    }
    let Some((need, why)) = &req.cublaslt else {
        return Ok(());
    };
    let have = match lt {
        Ok((path, v)) if v >= need => {
            tracing::info!(model = %asset_dir.display(), cublaslt = %path.display(), version = %show_version(*v),
                need = %show_version(*need), "runtime requirement met");
            return Ok(());
        }
        Ok((path, v)) => format!("{} ({})", path.display(), show_version(*v)),
        Err(e) => e.clone(),
    };
    Err(RuntimeError::Rejected(format!(
        "model {} needs cuBLASLt >= {need} ({why}); this runtime loads {have}. Ship a libcublasLt \
         of cuBLAS {need} or newer beside plowrt.",
        asset_dir.display(),
        need = show_version(*need)
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use packet::devbuild::{Model, SectionData};

    #[test]
    fn pitched_sources_must_fit_their_tensor() {
        use packet::dev::DevOp;
        // rows 2; split H 1 x D 8 (q|gate width 16); HNR H 1 x D 2 (KV width 2).
        let blob = |op: DevOp, stride: u32, col: u32, src_bytes: u64, alias: bool| {
            let mut b = packet::devbuild::Builder::new(1);
            let out = b.tensor("act.out", 64);
            let src = if alias {
                out
            } else {
                b.tensor("act.qkv", src_bytes)
            };
            b.emit(op, vec![0], &[], |d| {
                if op == DevOp::QwenQGateSplit {
                    d.t[..3].copy_from_slice(&[out, out, src]);
                    d.i[..4].copy_from_slice(&[1, 8, 2, stride]);
                } else if op == DevOp::QwenGatedNorm {
                    // HV 1 x V 8, 2 rows: z read at column `col` of a `stride`-wide row.
                    d.t[..3].copy_from_slice(&[out, out, src]);
                    d.i[..3].copy_from_slice(&[1, 8, 2]);
                    d.j[1] = stride | (col << 16);
                } else if op == DevOp::QwenGdnConv {
                    // C 8, W 4, 2 rows; history t3.
                    d.t[..4].copy_from_slice(&[out, src, out, out]);
                    d.i[..3].copy_from_slice(&[8, 4, 2]);
                    d.j[1] = stride | (col << 16);
                } else {
                    d.t[..2].copy_from_slice(&[out, src]);
                    d.i[..4].copy_from_slice(&[1, 2, 0, 2]);
                    d.j[1] = stride | (col << 16);
                }
            });
            let p = b.finish();
            let raw = Model {
                n_cu: 1,
                target: 0,
                tensors: p.tensors.clone(),
                progs: vec![p],
                prog_t: vec![1],
                gen: vec![],
                kv_row_insts: vec![],
            }
            .to_blob();
            (crate::asset::devblob::DevBlob::parse(&raw).unwrap(), raw)
        };
        let dir = std::env::temp_dir().join(format!("plowrt-pitched-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("build.json"),
            serde_json::json!({"runtime_requires": {"plowrt_contract": 4}}).to_string(),
        )
        .unwrap();
        let pkt = dir.join("model.pkt");
        let ok = |(b, r): (crate::asset::devblob::DevBlob, Vec<u8>)| {
            check_packet_contract(&pkt, &b, &r).is_ok()
        };
        // Last row ends at 24 + 16 = 40 elements (q|gate) / 12 + 10 + 2 = 24 (v at column 10).
        assert!(ok(blob(DevOp::QwenQGateSplit, 24, 0, 80, false)));
        assert!(!ok(blob(DevOp::QwenQGateSplit, 24, 0, 78, false)));
        assert!(!ok(blob(DevOp::QwenQGateSplit, 12, 0, 400, false)));
        // a pitch off the 16-byte vector, or an output aliasing the source
        assert!(!ok(blob(DevOp::QwenQGateSplit, 20, 0, 400, false)));
        assert!(!ok(blob(DevOp::QwenQGateSplit, 24, 0, 64, true)));
        assert!(ok(blob(DevOp::QwenHeadNormRope, 12, 10, 48, false)));
        assert!(!ok(blob(DevOp::QwenHeadNormRope, 12, 10, 46, false)));
        assert!(!ok(blob(DevOp::QwenHeadNormRope, 12, 11, 400, false)));
        assert!(!ok(blob(DevOp::QwenHeadNormRope, 12, 10, 64, true)));
        // z at column 8 of 16-wide rows: last row ends at 16 + 8 + 8 = 32 elements.
        assert!(ok(blob(DevOp::QwenGatedNorm, 16, 8, 64, false)));
        assert!(!ok(blob(DevOp::QwenGatedNorm, 16, 8, 62, false)));
        assert!(!ok(blob(DevOp::QwenGatedNorm, 16, 4, 400, false)));
        assert!(!ok(blob(DevOp::QwenGatedNorm, 16, 8, 64, true)));
        assert!(ok(blob(DevOp::QwenGdnConv, 16, 0, 48, false)));
        assert!(!ok(blob(DevOp::QwenGdnConv, 16, 0, 46, false)));
        assert!(!ok(blob(DevOp::QwenGdnConv, 12, 0, 400, false)));
        assert!(!ok(blob(DevOp::QwenGdnConv, 16, 0, 64, true)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn concatenated_weights_and_pitched_glu_require_their_contract() {
        use packet::dev::DevOp;
        let blob = |concat: bool, pitched: bool| {
            let mut b = packet::devbuild::Builder::new(1);
            let out = b.tensor("act.out", 8);
            let w = b.tensor(if concat { "cat/a.weight" } else { "a.weight" }, 8);
            b.emit(
                if pitched {
                    DevOp::GluPitched
                } else {
                    DevOp::Glu
                },
                vec![0],
                &[],
                |d| {
                    d.t[..2].copy_from_slice(&[out, w]);
                    if pitched {
                        d.i[..5].copy_from_slice(&[2, 1, 2, 4, 2]);
                    }
                },
            );
            let p = b.finish();
            let raw = Model {
                n_cu: 1,
                target: 0,
                tensors: p.tensors.clone(),
                progs: vec![p],
                prog_t: vec![1],
                gen: vec![],
                kv_row_insts: vec![],
            }
            .to_blob();
            (crate::asset::devblob::DevBlob::parse(&raw).unwrap(), raw)
        };
        let check = |pkt: &Path, (blob, raw): (crate::asset::devblob::DevBlob, Vec<u8>)| {
            check_packet_contract(pkt, &blob, &raw)
        };
        let dir =
            std::env::temp_dir().join(format!("plowrt-concat-contract-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let pkt = dir.join("model.pkt");
        assert!(check(&pkt, blob(false, false)).is_ok());
        // The HSA loader refuses every contract-4 feature outright.
        let (b, r) = blob(false, false);
        assert!(refuse_concat_features(&b, &r).is_ok());
        for (c, p) in [(true, false), (false, true)] {
            let (b, r) = blob(c, p);
            let err = refuse_concat_features(&b, &r).unwrap_err().to_string();
            assert!(err.contains("does not implement"), "{err}");
        }
        for (c, p) in [(true, false), (false, true)] {
            std::fs::remove_file(dir.join("build.json")).ok();
            assert!(check(&pkt, blob(c, p)).is_err());
            for (declared, ok) in [(3, false), (4, true)] {
                std::fs::write(
                    dir.join("build.json"),
                    serde_json::json!({"runtime_requires": {"plowrt_contract": declared}})
                        .to_string(),
                )
                .unwrap();
                assert_eq!(check(&pkt, blob(c, p)).is_ok(), ok, "{c} {p} {declared}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn asset_args_pair_a_bundle_with_its_checkpoint() {
        let dir = std::env::temp_dir().join(format!("plowrt-assetarg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let arg = format!("{},checkpoint=/hf/model@abc", dir.display());
        assert_eq!(
            split_asset_arg(Path::new(&arg)).unwrap(),
            (dir.clone(), Some(PathBuf::from("/hf/model@abc")), None)
        );
        assert_eq!(split_asset_arg(&dir).unwrap(), (dir.clone(), None, None));
        assert_eq!(
            split_asset_arg(Path::new(&format!(
                "{},slug=glm-b,checkpoint=/c",
                dir.display()
            )))
            .unwrap(),
            (
                dir.clone(),
                Some(PathBuf::from("/c")),
                Some("glm-b".to_string())
            )
        );
        for bad in [
            ",checkpoint=",
            ",ckpt=/x",
            ",checkpoint=/a,checkpoint=/b",
            ",",
            ",slug=",
            ",slug=a#1",
            ",slug=a,slug=b",
        ] {
            assert!(
                split_asset_arg(Path::new(&format!("{}{bad}", dir.display()))).is_err(),
                "{bad}"
            );
        }
        // An existing path is literal even with a comma in its name.
        let comma = dir.join("a,checkpoint=b");
        std::fs::create_dir_all(&comma).unwrap();
        assert_eq!(
            split_asset_arg(&comma).unwrap(),
            (comma.clone(), None, None)
        );

        assert_eq!(take_asset_arg(Path::new(&arg)).unwrap(), dir);
        assert_eq!(
            checkpoint_source(&dir),
            (PathBuf::from("/hf/model@abc"), CheckpointSource::Explicit)
        );
        assert!(set_checkpoint(&dir, Path::new("/hf/model@abc")).is_ok());
        assert!(set_checkpoint(&dir, Path::new("/hf/other")).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn checkpoint_precedence_is_explicit_then_bundled_then_process() {
        let dir = std::env::temp_dir().join(format!("plowrt-ckptorder-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let explicit = Some(PathBuf::from("/hf/x"));
        assert_eq!(
            checkpoint_with(None, &dir, None),
            (dir.join("checkpoint"), CheckpointSource::Missing)
        );
        assert_eq!(
            checkpoint_with(None, &dir, Some("/p")),
            (PathBuf::from("/p"), CheckpointSource::Process)
        );
        std::fs::create_dir_all(dir.join("checkpoint")).unwrap();
        assert_eq!(
            checkpoint_with(None, &dir, Some("/p")),
            (dir.join("checkpoint"), CheckpointSource::Bundled)
        );
        assert_eq!(
            checkpoint_with(explicit, &dir, Some("/p")),
            (PathBuf::from("/hf/x"), CheckpointSource::Explicit)
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn runtime_requirements_come_from_build_json() {
        let none = runtime_requires_from(
            &serde_json::json!({"knobs": {"values": {"emit.moe_pf_lt": false}}}),
        )
        .unwrap();
        assert_eq!(none, RuntimeRequires::default());
        let moe = runtime_requires_from(
            &serde_json::json!({"knobs": {"values": {"emit.moe_pf_lt": true}}}),
        )
        .unwrap();
        assert_eq!(moe.cublaslt.as_ref().map(|c| c.0), Some(130400));
        let declared = serde_json::json!({"runtime_requires": {"cublaslt": "13.4.2", "plowrt_contract": 1},
            "knobs": {"values": {"emit.moe_pf_lt": true}}});
        let declared = runtime_requires_from(&declared).unwrap();
        assert_eq!(
            (declared.cublaslt.map(|c| c.0), declared.plowrt_contract),
            (Some(130402), 1)
        );
        assert!(
            runtime_requires_from(&serde_json::json!({"runtime_requires": {"cublaslt": 13}}))
                .is_err()
        );
        assert!(runtime_requires_from(
            &serde_json::json!({"runtime_requires": {"cublaslt": "13.x"}})
        )
        .is_err());
        assert_eq!(parse_version("12").unwrap(), 120000);
    }

    #[test]
    fn runtime_check_fails_closed() {
        let dir = Path::new("/m/gemma-26b");
        let req = RuntimeRequires {
            cublaslt: Some((130400, "grouped".into())),
            plowrt_contract: 1,
        };
        assert!(check_runtime(
            dir,
            &req,
            &Ok((PathBuf::from("/rt/libcublasLt.so.13"), 130402))
        )
        .is_ok());
        let old = check_runtime(
            dir,
            &req,
            &Ok((PathBuf::from("/rt/libcublasLt.so.12"), 120901)),
        )
        .unwrap_err()
        .to_string();
        assert!(
            old.contains("/m/gemma-26b") && old.contains("13.4.0") && old.contains("12.9.1"),
            "{old}"
        );
        assert!(check_runtime(dir, &req, &Err("no loadable cuBLASLt".into())).is_err());
        assert!(check_runtime(dir, &RuntimeRequires::default(), &Err("none".into())).is_ok());
        let newer = RuntimeRequires {
            plowrt_contract: RUNTIME_CONTRACT + 1,
            ..Default::default()
        };
        assert!(check_runtime(dir, &newer, &Ok((PathBuf::new(), 130402))).is_err());
    }

    fn bundle(name: &str, serve: Option<&ServeManifest>) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("plowrt-serve-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut sections = vec![SectionData {
            kind: packet::devbuild::SECT_METADATA,
            name: "other".into(),
            data: b"{}".to_vec(),
        }];
        if let Some(m) = serve {
            sections.push(SectionData {
                kind: packet::devbuild::SECT_METADATA,
                name: serve_manifest::SECTION.into(),
                data: m.to_json(),
            });
        }
        let model = Model {
            n_cu: 1,
            target: 0,
            tensors: Vec::new(),
            progs: Vec::new(),
            kv_row_insts: Vec::new(),
            prog_t: Vec::new(),
            gen: Vec::new(),
        };
        std::fs::write(dir.join("model.pkt"), model.to_blob_v6(&sections)).unwrap();
        dir
    }

    #[test]
    fn packet_section_wins_and_a_legacy_packet_reads_the_checkpoint() {
        let m = ServeManifest {
            version: 1,
            stop_token_ids: vec![7],
            ..Default::default()
        };
        let dir = bundle("section", Some(&m));
        let info = resolve(&dir, &dir.join("checkpoint")).unwrap();
        assert!(info.from_packet);
        assert_eq!(info.manifest.stop_token_ids, [7]);

        let legacy = bundle("legacy", None);
        std::fs::create_dir_all(legacy.join("checkpoint")).unwrap();
        std::fs::write(
            legacy.join("checkpoint/generation_config.json"),
            r#"{"eos_token_id":[3,2]}"#,
        )
        .unwrap();
        let info = resolve(&legacy, &legacy.join("checkpoint")).unwrap();
        assert!(!info.from_packet);
        assert_eq!(info.manifest.stop_token_ids, [2, 3]);
        std::fs::remove_dir_all(dir).unwrap();
        std::fs::remove_dir_all(legacy).unwrap();
    }

    #[test]
    fn weight_pins_are_checked_at_resolve() {
        let pin = plow_asset::serve_manifest::WeightPin {
            file: "w.safetensors".into(),
            bytes: 1,
            header_sha256: "x".into(),
        };
        let m = ServeManifest {
            version: 1,
            weights: vec![pin],
            ..Default::default()
        };
        let dir = bundle("pins", Some(&m));
        let err = resolve(&dir, &dir).unwrap_err().to_string();
        assert!(err.contains("does not match the packet"), "{err}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn each_bundle_resolves_its_own_objects_dir() {
        let with = bundle("objects-with", None);
        std::fs::create_dir_all(with.join("objects")).unwrap();
        let without = bundle("objects-without", None);
        assert_eq!(objects_dir_with(None, &with), Some(with.join("objects")));
        assert_eq!(objects_dir_with(None, &without), None);
        assert_eq!(objects_dir_with(Some(""), &without), None);
        // An explicit directory overrides every bundle's own.
        assert_eq!(
            objects_dir_with(Some("/explicit"), &with),
            Some(PathBuf::from("/explicit"))
        );
        assert_eq!(
            objects_dir_with(Some("/explicit"), &without),
            Some(PathBuf::from("/explicit"))
        );
        // Co-serving does not leak one bundle's objects/ into the process environment.
        let got = asset_env_defaults(&[with.clone(), without.clone()], |_| None).unwrap();
        assert!(!got.iter().any(|(k, _, _)| k == "PLOW_PF_SEG_DIR"));
        std::fs::remove_dir_all(with).unwrap();
        std::fs::remove_dir_all(without).unwrap();
    }

    /// Two bundles may ask different values of an engine knob (each engine resolves its own);
    /// a process-wide knob has one value, so disagreeing there is refused.
    #[test]
    fn co_served_defaults_conflict_only_on_process_knobs() {
        let with = |name: &str, pairs: &[(&str, &str)]| {
            let mut m = ServeManifest {
                version: 1,
                ..Default::default()
            };
            for (k, v) in pairs {
                m.serve_defaults.insert(k.to_string(), v.to_string());
            }
            bundle(name, Some(&m))
        };
        let a = with(
            "scope-a",
            &[
                ("PLOW_DECODE_MAX_RUNG", "128"),
                ("PLOW_MAX_QUEUED_REQUESTS", "64"),
            ],
        );
        let b = with("scope-b", &[("PLOW_DECODE_MAX_RUNG", "64")]);
        let c = with("scope-c", &[("PLOW_MAX_QUEUED_REQUESTS", "8")]);
        let got = asset_env_defaults(&[a.clone(), b.clone()], |_| None).unwrap();
        assert!(got
            .iter()
            .any(|(k, v, _)| k == "PLOW_DECODE_MAX_RUNG" && v == "128"));
        let e = asset_env_defaults(&[a.clone(), c.clone()], |_| None).unwrap_err();
        assert!(e.to_string().contains("PLOW_MAX_QUEUED_REQUESTS"), "{e}");
        assert_eq!(
            bundle_serve_defaults(&b).unwrap().unwrap().1,
            vec![("PLOW_DECODE_MAX_RUNG".to_string(), "64".to_string())]
        );
        for d in [a, b, c] {
            std::fs::remove_dir_all(d).unwrap();
        }
    }

    /// Each co-served bundle's cuBLASLt table stays with its engine: exported process-wide, two
    /// production bundles refused to start side by side.
    #[test]
    fn co_served_lt_tables_do_not_collide() {
        let a = bundle("lt-a", None);
        let b = bundle("lt-b", None);
        std::fs::write(a.join("cublaslt_algos.jsonl"), "").unwrap();
        std::fs::write(b.join("cublaslt_algos.jsonl"), "").unwrap();
        let got = asset_env_defaults(&[a.clone(), b.clone()], |_| None).unwrap();
        assert!(!got.iter().any(|(k, _, _)| k == "PLOW_LT_ALGOS"), "{got:?}");
        std::fs::remove_dir_all(a).unwrap();
        std::fs::remove_dir_all(b).unwrap();
    }

    #[test]
    fn serve_defaults_yield_to_the_environment_and_must_be_runtime_knobs() {
        let mut m = ServeManifest {
            version: 1,
            ..Default::default()
        };
        m.serve_defaults
            .insert("PLOW_PF_INTERLEAVE".into(), "2048".into());
        m.serve_defaults.insert("PLOW_MULTISTEP".into(), "0".into());
        let dir = bundle("defaults", Some(&m));
        std::fs::create_dir_all(dir.join("objects")).unwrap();
        let got = asset_env_defaults(&[dir.clone()], |k| {
            (k == "PLOW_MULTISTEP").then(|| "4".into())
        })
        .unwrap();
        let keys: Vec<_> = got
            .iter()
            .map(|(k, v, _)| (k.as_str(), v.clone()))
            .collect();
        assert!(keys.contains(&("PLOW_PF_INTERLEAVE", "2048".into())));
        assert!(!keys.iter().any(|(k, _)| *k == "PLOW_PF_SEG_DIR"));
        assert!(!keys.iter().any(|(k, _)| *k == "PLOW_MULTISTEP"));

        m.serve_defaults
            .insert("PLOW_VMM_SNAP_PITCHED".into(), "1".into());
        let retired = bundle("defaults-retired", Some(&m));
        let got = asset_env_defaults(&[retired.clone()], |_| None).unwrap();
        assert!(got.iter().any(|(k, _, _)| k == "PLOW_PF_INTERLEAVE"));
        assert!(!got.iter().any(|(k, _, _)| k == "PLOW_VMM_SNAP_PITCHED"));

        m.serve_defaults
            .insert("PLOW_NOT_A_KNOB".into(), "1".into());
        let bad = bundle("defaults-bad", Some(&m));
        assert!(asset_env_defaults(&[bad.clone()], |_| None).is_err());
        std::fs::remove_dir_all(dir).unwrap();
        std::fs::remove_dir_all(retired).unwrap();
        std::fs::remove_dir_all(bad).unwrap();
    }

    #[test]
    fn resolve_packet_served_name_follows_precedence() {
        let dir = std::env::temp_dir().join(format!("plow-served-name-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let pkt = dir.join("model_stem.pkt");
        let mut p = plow_asset::packet_pipeline::PacketPipeline {
            name: "transcribe".into(),
            driver: "encdec.greedy.v1".into(),
            programs: Default::default(),
            tensors: Default::default(),
            parameters: Default::default(),
            strings: Default::default(),
        };
        assert_eq!(
            resolve_packet_served_name(&dir, &pkt, &p, "asr"),
            "model_stem"
        );
        p.name = "voxcpm2".into();
        assert_eq!(
            resolve_packet_served_name(&dir, &pkt, &p, "speech"),
            "voxcpm2"
        );
        p.strings
            .insert("served_name".into(), "cohere-transcribe-2".into());
        assert_eq!(
            resolve_packet_served_name(&dir, &pkt, &p, "asr"),
            "cohere-transcribe-2"
        );
        std::fs::write(dir.join("bundle.json"), r#"{"name":"override-slug"}"#).unwrap();
        assert_eq!(
            resolve_packet_served_name(&dir, &pkt, &p, "asr"),
            "override-slug"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
