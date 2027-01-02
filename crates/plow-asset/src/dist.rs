//! Distribution schemas: the model index, the bundle manifest, and the objset
//! manifest — plus the rule that picks a variant for a live machine.
//!
//! The rule lives here rather than in `plowrt` because both sides need it: the
//! packer refuses to publish a variant the rule could never select, and the
//! runtime uses it to choose one. A second implementation could disagree, which
//! is the hazard `exec/gpu.rs`'s pairing check already refuses on principle.
//!
//! `LiveTarget` is a plain description of a probed machine so this crate needs
//! no `hwspec` dependency; `plowrt` fills it from a `HardwareFingerprint`.
//!
//! The wire structs are LENIENT readers: a field this build does not know is
//! ignored, never refused. A registry is read by every `plowrt` ever
//! released, and a field added for a newer client must not make an older
//! client refuse the whole index — which is what `deny_unknown_fields` did
//! until 0.1.3. Strictness belongs to the `validate()` methods below and to
//! the publisher, which writes only what this schema names.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const INDEX_SCHEMA: &str = "plow.dist.model.v1";
pub const BUNDLE_SCHEMA: &str = "plow.dist.bundle.v1";
/// An NVIDIA bundle whose objset lays out as the asset tree it was served from
/// ([`objset_root`]). A v1 reader would lay those objects under `hsaco/`, where NVIDIA serving
/// never reads them, and serve without them; the schema makes it refuse instead.
pub const BUNDLE_SCHEMA_NVIDIA_TREE: &str = "plow.dist.bundle.v2";
/// A bundle that carries what a v2 reader would drop or misplace: checkpoint views
/// ([`CheckpointView`]), sub-bundle files (`<sub>/<file>`), or a packet-layout checkpoint
/// ([`PACKET_LAYOUT`]). A v2 reader refuses it instead of building a farm that cannot serve.
pub const BUNDLE_SCHEMA_VIEWS: &str = "plow.dist.bundle.v3";
/// `checkpoint.layout` of a bundle whose packets carry every weight they bind: the checkpoint
/// is provenance only, and `load` builds no farm for it.
pub const PACKET_LAYOUT: &str = "packet";

/// A recipe's `[target] executor` for a packet plowrt runs on the host CPU of the target: its
/// bundle is [`PACKET_LAYOUT`] and ships no objset.
pub const HOST_EXECUTOR: &str = "host";

/// The schema a bundle for `vendor` is written with.
pub fn bundle_schema(vendor: &str) -> &'static str {
    if vendor == "nvidia" {
        BUNDLE_SCHEMA_NVIDIA_TREE
    } else {
        BUNDLE_SCHEMA
    }
}
pub const OBJSET_SCHEMA: &str = "plow.dist.objset.v1";

/// The name a bundle's manifest goes by beside its files: in a `plowc` assets
/// directory and in a bundle `plowrt pull` materialized. Reserved, so no
/// shipped file may take it.
pub const BUNDLE_MANIFEST: &str = "bundle.json";

/// How far a variant has been taken. Ranked, so an unmeasured build can be
/// published without being presented as equivalent to a measured one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    /// `plowc` refuses this point; the recipe records why. Never selectable.
    Refused,
    /// Emits and loads, but carries no measurement.
    Emits,
    /// Emits, gated, and measured.
    Validated,
}

/// What changed relative to `supersedes`, and therefore what a client must
/// fetch to upgrade.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Delta {
    /// Same packet, new code objects. Cheap: only the objset blobs move.
    Objset,
    /// New packet, and therefore a new pairing hash and a new objset.
    Packet,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Target {
    pub vendor: String,
    pub isa: String,
    pub sku: String,
    pub units: u32,
    pub mem_bytes: u64,
}

/// Whether a vendor's kernels are compiled on the serving machine from the
/// packet rather than shipped as device objects. Apple's Metal shaders are:
/// a bundle for it carries no objset, and `plowrt serve` compiles on load.
pub fn runtime_compiled(vendor: &str) -> bool {
    vendor == "apple"
}

/// Whether a vendor's device code is among the bundle's own files: the NEFFs of a Trainium packet are
/// compiled from that packet and run with no other. Such a bundle carries no objset.
pub fn executables_in_bundle(vendor: &str) -> bool {
    vendor == "aws"
}

/// The role of such a file.
pub const EXECUTABLE: &str = "executable";

/// The subdirectory of an NVIDIA asset directory that serving resolves its segment objects from
/// (`plowrt::asset::serve::objects_dir`): an objset object there is named `objects/<file>`.
pub const SEGMENT_OBJECTS_DIR: &str = "objects";

/// Where a pulled bundle puts its objset objects, relative to the bundle directory. NVIDIA
/// serving reads them from the asset directory itself, exactly as the build left them; AMD reads
/// `hsaco/`.
pub fn objset_root(vendor: &str) -> &'static str {
    if vendor == "nvidia" {
        ""
    } else {
        "hsaco"
    }
}

/// How work is spread across GPUs. An object, not a string, so a composite
/// (`tp4pp2`) is expressible the day `plowc` stops refusing `--parallel pp`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Parallel {
    pub mode: String,
    pub n: u32,
}

impl Parallel {
    pub fn label(&self) -> String {
        format!("{}{}", self.mode, self.n)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Build {
    pub plow_git: String,
    pub plowc: String,
    /// Empty for a target whose kernels compile at run time (see
    /// [`runtime_compiled`]): such a variant has no objset.
    #[serde(default)]
    pub objset_id: String,
    /// `build.json`'s `pairing.hash`, or `None` for a GENERAL objset (every arm
    /// compiled, no `plow_packet_hash_{lo,hi}` stamp) which pairs with any packet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairing_hash: Option<String>,
    /// [`HOST_EXECUTOR`] for a packet the serving host's CPU runs: no objset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executor: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Measured {
    pub tok_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p50_tpot_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Variant {
    pub variant_id: String,
    pub label: String,
    pub generation: u32,
    pub status: Status,
    pub target: Target,
    pub parallel: Parallel,
    pub max_ctx: u32,
    /// `build.json`'s feature flags. A map rather than a struct so a new flag
    /// does not invalidate every published index.
    #[serde(default)]
    pub features: BTreeMap<String, bool>,
    pub build: Build,
    pub manifest: String,
    pub sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub released: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supersedes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<Delta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured: Option<Measured>,
    /// Why `plowc` refuses this point. Required when `status` is `Refused`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,
}

/// `v1/<namespace>/<name>/index.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelIndex {
    pub schema: String,
    pub namespace: String,
    pub name: String,
    /// `<org>/<repo>` on HuggingFace. The model's identity root.
    pub hf: String,
    pub revision: String,
    /// The API slug the runtime registers under (`weights.json`'s `network`).
    pub network: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub checkpoint: CheckpointRef,
    pub variants: Vec<Variant>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointRef {
    pub shards: u32,
    pub layout: String,
    pub bytes: u64,
}

/// Where a bundle file came from. The distribution ships only what plow
/// produced; anything the HF snapshot already carries is linked at prepare time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Provenance {
    /// Present in the HF snapshot. NOT distributed; `prepare` links it and
    /// refuses when the snapshot has none.
    Checkpoint,
    /// Generated by plow (e.g. `scripts/kimi_k3_tokenizer.py` reconstructing a
    /// `tokenizer.json` for a checkpoint that ships only `tiktoken.model`).
    /// Distributed.
    Derived,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRef {
    pub role: String,
    pub name: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerRef {
    pub source: Provenance,
    pub file: String,
    /// Set only when `source` is `Derived` — a checkpoint-sourced file is
    /// whatever the snapshot holds and is not pinned by the bundle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generator: Option<String>,
    #[serde(default)]
    pub verified: bool,
}

/// `v1/<ns>/<name>/manifests/<label>@g<n>` — one variant's manifest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bundle {
    pub schema: String,
    pub namespace: String,
    pub name: String,
    pub label: String,
    pub generation: u32,
    pub variant_id: String,
    pub plow_git: String,
    pub network: String,
    pub target: Target,
    pub parallel: Parallel,
    pub max_ctx: u32,
    pub files: Vec<FileRef>,
    pub tokenizer: TokenizerRef,
    pub checkpoint: BundleCheckpoint,
    /// The device objects. `None` for a target whose kernels compile at run
    /// time from the packet (see [`runtime_compiled`]): the bundle's files
    /// are the whole build.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objset: Option<BundleObjset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairing_hash: Option<String>,
    /// The `PLOW_*` settings this bundle was validated with. `serve` applies
    /// them as defaults and logs every operator override.
    #[serde(default)]
    pub runtime_env: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    /// [`HOST_EXECUTOR`]: the packet runs on the host CPU and the bundle ships no objset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executor: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleCheckpoint {
    /// `hf:<org>/<repo>`, fetched from Hugging Face; or [`DIST_SOURCE`], carried
    /// by the distribution itself as `files`.
    pub source: String,
    /// A commit for `hf:`; for `dist`, a version label naming the snapshot.
    pub revision: String,
    pub shards: u32,
    pub layout: String,
    pub bytes: u64,
    /// The checkpoint's files as blobs, for a `dist` source only: a private or
    /// air-gapped checkpoint that has no Hugging Face repository to fetch from.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<CheckpointFile>,
    /// The checkpoints the packets were emitted against, when the recipe's prep built them from
    /// the snapshot: every file either an HF file, a derived blob, or a safetensors file
    /// assembled from HF tensors and derived bytes. Empty: the packets bound the snapshot itself.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub views: Vec<CheckpointView>,
}

/// One bound checkpoint directory, rebuilt at load from the snapshot and the bundle's blobs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointView {
    /// Where the bundle links it: `checkpoint`, or `<sub>/checkpoint` for a sub-bundle.
    pub dir: String,
    pub files: Vec<ViewFile>,
}

/// One file of a [`CheckpointView`], pinned by the digest of its bytes as the packets bound them.
/// Neither `hf` nor `assembled`: the file is derived and ships as blob `sha256`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewFile {
    pub name: String,
    pub sha256: String,
    pub bytes: u64,
    /// The snapshot file (path in the repository) whose bytes these are.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hf: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assembled: Option<Assembled>,
}

/// A safetensors file rebuilt from its header, snapshot tensors and derived bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Assembled {
    /// The header JSON exactly as the file holds it (padding included).
    pub header: String,
    /// One part per tensor, in data-offset order.
    pub parts: Vec<Part>,
    /// The derived parts' bytes, concatenated in order. Absent when every part is a snapshot tensor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derived: Option<CheckpointFile>,
}

/// A tensor's bytes: snapshot tensor `tensor` of shard `hf`, or the next `derived` bytes of the
/// derived blob.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Part {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hf: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derived: Option<u64>,
}

impl CheckpointView {
    pub fn validate(&self) -> Result<(), String> {
        let ok_dir = match self.dir.split('/').collect::<Vec<_>>().as_slice() {
            ["checkpoint"] => true,
            [sub, "checkpoint"] => is_plain_name(sub) && *sub != SEGMENT_OBJECTS_DIR,
            _ => false,
        };
        if !ok_dir {
            return Err(format!("bundle: bad checkpoint view dir {:?}", self.dir));
        }
        if self.files.is_empty() {
            return Err(format!(
                "bundle: checkpoint view {} lists no files",
                self.dir
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for f in &self.files {
            let bad = |why: &str| format!("bundle: view {}: file {}: {why}", self.dir, f.name);
            if !is_safe_relative_path(&f.name) || !is_sha256(&f.sha256) || f.name.starts_with('.') {
                return Err(bad("bad entry"));
            }
            if !seen.insert(f.name.as_str()) {
                return Err(bad("duplicate"));
            }
            if f.hf.as_deref().is_some_and(|h| !is_safe_relative_path(h)) {
                return Err(bad("bad snapshot path"));
            }
            let Some(a) = &f.assembled else {
                continue;
            };
            if f.hf.is_some() || !f.name.ends_with(".safetensors") {
                return Err(bad(
                    "an assembled file is a safetensors file with no `hf` source",
                ));
            }
            let mut derived = 0u64;
            for p in &a.parts {
                match (&p.hf, &p.tensor, p.derived) {
                    (Some(h), Some(_), None) if is_safe_relative_path(h) => {}
                    (None, None, Some(n)) => derived += n,
                    _ => return Err(bad("a part is a snapshot tensor or derived bytes")),
                }
            }
            match &a.derived {
                Some(d) if !is_sha256(&d.sha256) || d.bytes != derived => {
                    return Err(bad("derived blob does not cover the derived parts"))
                }
                None if derived != 0 => return Err(bad("derived parts without a derived blob")),
                _ => {}
            }
        }
        for f in &self.files {
            if let Some(p) = f
                .name
                .match_indices('/')
                .map(|(i, _)| &f.name[..i])
                .find(|p| seen.contains(p))
            {
                return Err(format!(
                    "bundle: view {}: file {} sits under {p}, which is also a file",
                    self.dir, f.name
                ));
            }
        }
        Ok(())
    }
}

/// The checkpoint source whose files travel in the distribution.
pub const DIST_SOURCE: &str = "dist";

/// One checkpoint file, published under `v1/blobs/sha256/<hex>` like a bundle
/// file. `name` is its path in the snapshot, so it may nest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointFile {
    pub name: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleObjset {
    pub objset_id: String,
    pub manifest: String,
    pub sha256: String,
    /// Narrow-rung decode overrides, replacing `PLOW_HSACO_LOWRUNG`'s absolute
    /// paths, which cannot survive leaving the build host.
    #[serde(default)]
    pub lowrung: Vec<LowRung>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LowRung {
    pub max: u32,
    pub objset_id: String,
    /// Digest of this rung's objset MANIFEST.
    ///
    /// Required, not optional. Without it a rung override is fetched
    /// unverified, and since its objects are checked against the digests that
    /// manifest itself names, a tampered one can serve arbitrary code objects —
    /// on the decode hot path, which is where the rung overrides live.
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjSetObject {
    pub name: String,
    pub sha256: String,
    pub bytes: u64,
    /// Marker symbols read out of `.symtab` at pack time, so the arm check can
    /// run BEFORE any object is opened and name the missing symbol.
    #[serde(default)]
    pub arms: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packet_hash: Option<String>,
}

/// `v1/objsets/<vendor>/<isa>/<sku>/<objset-id>.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjSet {
    pub schema: String,
    pub objset_id: String,
    pub target: Target,
    pub toolchain: String,
    pub plow_git: String,
    pub script: String,
    /// The env the build script was driven with — the recipe's `[objects].env`.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Verbatim `build_defines.json`: stem → the exact `-D` string compiled.
    #[serde(default)]
    pub defines: BTreeMap<String, String>,
    pub objects: Vec<ObjSetObject>,
}

// --- selection ---------------------------------------------------------------

/// A probed machine. Filled by `plowrt` from a live `HardwareFingerprint`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveTarget {
    pub vendor: String,
    pub isa: String,
    pub sku: Option<String>,
    pub units: u32,
    pub mem_bytes: u64,
    pub gpus: u32,
    pub toolchain: Option<String>,
}

/// Caller-supplied narrowing. `modes` is what this build actually implements —
/// `plowc` parses `dp`/`pp`/`ep` and then refuses them, so shipping an index
/// that names one must not produce a selection.
#[derive(Clone, Debug, Default)]
pub struct Constraints {
    pub label: Option<String>,
    pub generation: Option<u32>,
    pub parallel_n: Option<u32>,
    pub max_ctx: Option<u32>,
    pub features: Vec<String>,
    /// `PLOW_OVERSUB`: permit a variant whose `units` is an exact multiple of
    /// the live count, mirroring `exec/amd.rs`'s own oversubscription rule.
    pub oversub: bool,
}

/// Why a variant cannot serve this machine. Every arm names both sides so a
/// refusal is actionable without a second command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reject {
    Status,
    Vendor { want: String, live: String },
    Isa { want: String, live: String },
    Units { want: u32, live: u32 },
    ParallelMode { mode: String },
    ParallelN { want: u32, live: u32 },
    Mem { want: u64, live: u64 },
    MaxCtx { want: u32, has: u32 },
    Feature { name: String },
    Label { want: String },
    Generation { want: u32 },
}

impl std::fmt::Display for Reject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Reject::Status => write!(f, "status is `refused` — plowc cannot emit this point"),
            Reject::Vendor { want, live } => write!(f, "built for vendor {want}, this is {live}"),
            Reject::Isa { want, live } => write!(f, "built for {want}, this is {live}"),
            Reject::Units { want, live } => write!(
                f,
                "built for {want} CUs/SMs, this has {live} (tile and grid choices are baked in; \
                 set PLOW_OVERSUB=1 only for an exact multiple)"
            ),
            Reject::ParallelMode { mode } => {
                write!(f, "parallel mode `{mode}` is not implemented by this build")
            }
            Reject::ParallelN { want, live } => {
                write!(f, "needs {want} GPUs, {live} visible")
            }
            Reject::Mem { want, live } => {
                write!(f, "needs {want} bytes of device memory, this has {live}")
            }
            Reject::MaxCtx { want, has } => write!(f, "max_ctx {has} < requested {want}"),
            Reject::Feature { name } => write!(f, "does not carry requested feature `{name}`"),
            Reject::Label { want } => write!(f, "label is not `{want}`"),
            Reject::Generation { want } => write!(f, "generation is not {want}"),
        }
    }
}

/// One variant judged against a machine. `warns` are recorded, never fatal.
#[derive(Clone, Debug)]
pub struct Assessment<'a> {
    pub variant: &'a Variant,
    pub reject: Option<Reject>,
    pub warns: Vec<String>,
}

impl Assessment<'_> {
    pub fn ok(&self) -> bool {
        self.reject.is_none()
    }
}

/// Modes `plowc` actually wires today. `Dp`/`Pp`/`Ep` are declared and then
/// refused, so a variant naming one can be published but never selected.
pub const IMPLEMENTED_MODES: &[&str] = &["tp"];

fn assess_one<'a>(v: &'a Variant, live: &LiveTarget, c: &Constraints) -> Assessment<'a> {
    let mut warns = Vec::new();
    let reject = (|| {
        if let Some(want) = &c.label {
            if &v.label != want {
                return Some(Reject::Label { want: want.clone() });
            }
        }
        if let Some(want) = c.generation {
            if v.generation != want {
                return Some(Reject::Generation { want });
            }
        }
        if v.status == Status::Refused {
            return Some(Reject::Status);
        }
        if v.target.vendor != live.vendor {
            return Some(Reject::Vendor {
                want: v.target.vendor.clone(),
                live: live.vendor.clone(),
            });
        }
        if v.target.isa != live.isa {
            return Some(Reject::Isa {
                want: v.target.isa.clone(),
                live: live.isa.clone(),
            });
        }
        // Mirrors the late check at `exec/amd.rs`: equal, or an exact multiple
        // under oversubscription. `stream_ofs`/`stream_len` are `[n_cu]` tables
        // indexed by workgroup, so anything else silently drops streams. A
        // runtime-compiled target (Apple) is the exception: its shaders are
        // built on the machine, and when the core count is not the packet's
        // the Metal engine dispatches the packet serially instead of as
        // `n_cu` streams (`exec/apple`), which is correct on any chip of the
        // family at some cost in throughput. So a build for one M-series part
        // runs on every other (an M4 Pro build on an M4 Max, or on an M5);
        // the SKU and the core gap only rank it below a closer build.
        let runtime = runtime_compiled(&v.target.vendor);
        let units_ok = runtime
            || v.target.units == live.units
            || (c.oversub
                && live.units != 0
                && v.target.units > live.units
                && v.target.units % live.units == 0);
        if !units_ok {
            return Some(Reject::Units {
                want: v.target.units,
                live: live.units,
            });
        }
        if runtime && live.units != v.target.units {
            warns.push(format!(
                "built for {} GPU cores, this has {}: serial dispatch, slower than a build for this chip",
                v.target.units, live.units
            ));
        }
        if !IMPLEMENTED_MODES.contains(&v.parallel.mode.as_str()) {
            return Some(Reject::ParallelMode {
                mode: v.parallel.mode.clone(),
            });
        }
        if v.parallel.n > live.gpus {
            return Some(Reject::ParallelN {
                want: v.parallel.n,
                live: live.gpus,
            });
        }
        if let Some(want) = c.parallel_n {
            if v.parallel.n != want {
                return Some(Reject::ParallelN {
                    want,
                    live: v.parallel.n,
                });
            }
        }
        // A variant records the datasheet capacity of the part it was built
        // for; a probe reports the USABLE pool, which is always somewhat under
        // it. On a live MI300X that gap is 206,141,652,992 vs 206,158,430,208 —
        // 16 MiB, 0.008% — so a strict `>=` rejects a part for being itself.
        //
        // Two quantities, so two rules. The same SKU is by construction the same
        // part and needs no byte comparison; a different SKU is compared with a
        // tolerance far below the ~25% that separates real capacity classes
        // (MI300X 192 GiB vs MI325X 256 GiB).
        let same_part = live.sku.as_deref() == Some(v.target.sku.as_str());
        if !same_part && v.target.mem_bytes.saturating_sub(v.target.mem_bytes / 64) > live.mem_bytes
        {
            return Some(Reject::Mem {
                want: v.target.mem_bytes,
                live: live.mem_bytes,
            });
        }
        if let Some(want) = c.max_ctx {
            if v.max_ctx < want {
                return Some(Reject::MaxCtx {
                    want,
                    has: v.max_ctx,
                });
            }
        }
        for name in &c.features {
            if !v.features.get(name).copied().unwrap_or(false) {
                return Some(Reject::Feature { name: name.clone() });
            }
        }
        None
    })();

    if reject.is_none() {
        match (&live.sku, &v.target.sku) {
            (Some(l), w) if l != w => warns.push(format!(
                "built for SKU {w}, this is {l} — same ISA and unit count, so it loads, \
                 but the tuning was measured elsewhere"
            )),
            _ => {}
        }
        if v.status == Status::Emits {
            warns.push("emits and loads, but carries no measurement".into());
        }
    }
    Assessment {
        variant: v,
        reject,
        warns,
    }
}

/// Judge every variant. Order is preserved, so a caller can print the whole
/// table — which is what `plowrt show` does and what a failed `load` reports.
pub fn assess<'a>(
    variants: &'a [Variant],
    live: &LiveTarget,
    c: &Constraints,
) -> Vec<Assessment<'a>> {
    variants.iter().map(|v| assess_one(v, live, c)).collect()
}

/// Rank key across labels, best first. Hardware fit leads: on a
/// runtime-compiled target a build for another core count runs serially, so
/// the build for the nearest core count (this exact SKU on a tie) beats any
/// status or speed. Generations are not compared here: they count builds of
/// one label, and [`select`] keeps only each label's newest.
fn rank(v: &Variant, live: &LiveTarget) -> (i64, bool, Status, u32, i64) {
    let exact_sku = live.sku.as_deref() == Some(v.target.sku.as_str());
    let units_gap = -(i64::from(live.units) - i64::from(v.target.units)).abs();
    let tok_s = v
        .measured
        .as_ref()
        .map(|m| (m.tok_s * 1000.0) as i64)
        .unwrap_or(0);
    (units_gap, exact_sku, v.status, v.parallel.n, tok_s)
}

/// Pick the best variant for this machine, or explain why none fits.
///
/// A tie between two survivors is an error, not a coin flip: two builds that
/// rank identically differ in something the ranking does not model, and picking
/// one silently would make the choice unreproducible.
pub fn select<'a>(
    variants: &'a [Variant],
    live: &LiveTarget,
    c: &Constraints,
) -> Result<&'a Variant, String> {
    let table = assess(variants, live, c);
    let mut ok: Vec<&Assessment> = table.iter().filter(|a| a.ok()).collect();
    if ok.is_empty() {
        return Err(explain(&table, live));
    }
    // Within a label the newest servable generation is the same build, only
    // built better; older ones are out of the running.
    let mut newest: BTreeMap<&str, u32> = BTreeMap::new();
    for a in &ok {
        let g = newest.entry(a.variant.label.as_str()).or_default();
        *g = (*g).max(a.variant.generation);
    }
    ok.retain(|a| newest[a.variant.label.as_str()] == a.variant.generation);
    ok.sort_by_key(|a| std::cmp::Reverse(rank(a.variant, live)));
    if ok.len() > 1 && rank(ok[0].variant, live) == rank(ok[1].variant, live) {
        return Err(format!(
            "ambiguous: {}@g{} and {}@g{} rank identically (status {:?}, {} GPUs). \
             Name one explicitly with `:<label>@g<n>`.",
            ok[0].variant.label,
            ok[0].variant.generation,
            ok[1].variant.label,
            ok[1].variant.generation,
            ok[0].variant.status,
            ok[0].variant.parallel.n
        ));
    }
    Ok(ok[0].variant)
}

/// The refusal table: every candidate and the rule that rejected it.
pub fn explain(table: &[Assessment], live: &LiveTarget) -> String {
    use std::fmt::Write;
    let mut s = format!(
        "no published variant fits this machine ({} {}, {} units, {} GPUs, {} bytes",
        live.vendor, live.isa, live.units, live.gpus, live.mem_bytes
    );
    match &live.sku {
        Some(sku) => {
            let _ = write!(s, ", {sku})");
        }
        None => s.push(')'),
    }
    if table.is_empty() {
        s.push_str("\n  (this model publishes no variants)");
        return s;
    }
    for a in table {
        let _ = write!(
            s,
            "\n  {}@g{}  {}",
            a.variant.label,
            a.variant.generation,
            match &a.reject {
                Some(r) => r.to_string(),
                None => "ok".into(),
            }
        );
    }
    s
}

// --- validation --------------------------------------------------------------

fn is_sha256(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// One path component, no separators, no `..`. Same hardening as
/// [`crate::decode_objects::DecodeObject::validate`].
fn is_plain_name(s: &str) -> bool {
    let mut c = std::path::Path::new(s).components();
    matches!(c.next(), Some(std::path::Component::Normal(_))) && c.next().is_none()
}

/// A sub-bundle directory name: one plain component that no other part of the layout uses.
fn is_sub_bundle(s: &str) -> bool {
    is_plain_name(s) && ![SEGMENT_OBJECTS_DIR, "hsaco", "checkpoint"].contains(&s)
}

/// Whether a bundle file or object name lies in a sub-bundle's tree (`text_encoder/...`).
pub fn in_sub_bundle(name: &str) -> bool {
    name.split_once('/')
        .is_some_and(|(sub, _)| is_sub_bundle(sub))
}

/// A bundle file name: one plain component, or one inside a sub-bundle (`text_encoder/model.pkt`).
fn is_bundle_file_name(s: &str) -> bool {
    match s.split('/').collect::<Vec<_>>().as_slice() {
        [name] => is_plain_name(name),
        [sub, name] => is_sub_bundle(sub) && is_plain_name(name),
        _ => false,
    }
}

impl Bundle {
    /// Whether this bundle carries anything a v2 reader would drop or misplace.
    pub fn needs_views_schema(&self) -> bool {
        !self.checkpoint.views.is_empty()
            || self.checkpoint.layout == PACKET_LAYOUT
            || self.files.iter().any(|f| f.name.contains('/'))
    }

    /// The `build.objset_id` of this bundle's variant. Executables in the bundle get an id too: a reader
    /// that does not know them refuses a whole index over one variant without an id.
    pub fn objset_id(&self) -> String {
        use sha2::Digest;
        if let Some(objset) = &self.objset {
            return objset.objset_id.clone();
        }
        let files = self.files.iter().filter(|f| f.role == EXECUTABLE);
        let mut lines: Vec<_> = files
            .map(|f| format!("{} {}\n", f.name, f.sha256))
            .collect();
        if lines.is_empty() {
            return String::new();
        }
        lines.sort();
        let digest = format!("{:x}", sha2::Sha256::digest(lines.concat()));
        format!("neff-{}", &digest[..12])
    }

    /// plowrt runs this bundle's packet on the host CPU ([`HOST_EXECUTOR`]): no objset.
    pub fn host_executed(&self) -> bool {
        self.executor.as_deref() == Some(HOST_EXECUTOR)
    }
}

/// An objset object name: one plain component, or one under [`SEGMENT_OBJECTS_DIR`]. Checked
/// segment by segment as written: `Path` would drop a trailing `/` or `/.` and pass a name
/// that materializes as a directory.
fn is_object_name(s: &str) -> bool {
    let plain = |seg: &str| !seg.is_empty() && seg != "." && seg != ".." && !seg.contains('\\');
    let segment = |name: &[&str]| match name {
        [name] => plain(name) && *name != SEGMENT_OBJECTS_DIR,
        [dir, name] => *dir == SEGMENT_OBJECTS_DIR && plain(name),
        _ => false,
    };
    match s.split('/').collect::<Vec<_>>().as_slice() {
        [sub, rest @ ..] if !rest.is_empty() && *sub != SEGMENT_OBJECTS_DIR => {
            is_sub_bundle(sub) && segment(rest)
        }
        all => segment(all),
    }
}

/// A path that stays under the directory it is joined to: relative, `/`
/// separated, no empty, `.` or `..` segment, no Windows separator. A
/// checkpoint file nests (`onnx/model.onnx`); a bundle file may not.
pub fn is_safe_relative_path(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('/')
        && !name.contains('\\')
        && name
            .split('/')
            .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

impl Variant {
    pub fn validate(&self) -> Result<(), String> {
        if self.label.is_empty() || self.variant_id.is_empty() || !is_sha256(&self.sha256) {
            return Err(format!("variant {}: bad identity", self.label));
        }
        if self.parallel.n == 0 || self.target.units == 0 || self.max_ctx == 0 {
            return Err(format!("variant {}: zero-valued key axis", self.label));
        }
        if (self.status == Status::Refused) != self.refusal.is_some() {
            return Err(format!(
                "variant {}: `refusal` must be present exactly when status is `refused`",
                self.label
            ));
        }
        if self.status == Status::Validated && self.measured.is_none() {
            return Err(format!(
                "variant {}: status `validated` requires a `measured` record",
                self.label
            ));
        }
        if self.supersedes.is_some() != self.delta.is_some() {
            return Err(format!(
                "variant {}: `supersedes` and `delta` travel together",
                self.label
            ));
        }
        if self.build.objset_id.is_empty()
            && !runtime_compiled(&self.target.vendor)
            && self.build.executor.as_deref() != Some(HOST_EXECUTOR)
        {
            return Err(format!(
                "variant {}: no objset, and {} kernels do not compile at run time",
                self.label, self.target.vendor
            ));
        }
        Ok(())
    }
}

impl ModelIndex {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != INDEX_SCHEMA {
            return Err(format!("index: unsupported schema {}", self.schema));
        }
        if self.namespace.is_empty() || self.name.is_empty() || self.network.is_empty() {
            return Err("index: empty namespace, name or network".into());
        }
        if self.hf.split('/').count() != 2 {
            return Err(format!("index: `hf` must be <org>/<repo>, got {}", self.hf));
        }
        let mut seen = std::collections::BTreeSet::new();
        for v in &self.variants {
            v.validate()?;
            if !seen.insert((v.label.as_str(), v.generation)) {
                return Err(format!(
                    "index: duplicate variant {}@g{}",
                    v.label, v.generation
                ));
            }
        }
        Ok(())
    }
}

impl ObjSet {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != OBJSET_SCHEMA {
            return Err(format!("objset: unsupported schema {}", self.schema));
        }
        if self.objset_id.is_empty() || self.objects.is_empty() {
            return Err("objset: empty identity or object list".into());
        }
        let mut seen = std::collections::BTreeSet::new();
        for o in &self.objects {
            if !is_object_name(&o.name) || !is_sha256(&o.sha256) || o.bytes == 0 {
                return Err(format!("objset: bad object entry {}", o.name));
            }
            if !seen.insert(o.name.as_str()) {
                return Err(format!("objset: duplicate object {}", o.name));
            }
        }
        Ok(())
    }

    /// A GENERAL objset stamps no packet hash and pairs with any packet; a
    /// specialised one carries `plow_packet_hash_{lo,hi}` and pairs only with
    /// the packet that produced it. Publishing a mismatch would turn into a
    /// confusing refusal deep in the loader, so the packer checks it here.
    ///
    /// A sub-bundle's objects pair with its own packet, checked against that packet's build when
    /// published and by the loader's stamp check when served.
    pub fn pairs_with(&self, packet_pairing_hash: Option<&str>) -> Result<(), String> {
        for o in self.objects.iter().filter(|o| !in_sub_bundle(&o.name)) {
            match (&o.packet_hash, packet_pairing_hash) {
                (None, _) => {}
                (Some(stamp), Some(want)) if stamp == want => {}
                (Some(stamp), want) => {
                    return Err(format!(
                        "objset {}: object {} is stamped for packet {stamp} but the bundle's \
                         packet is {}",
                        self.objset_id,
                        o.name,
                        want.unwrap_or("<unstamped>")
                    ))
                }
            }
        }
        Ok(())
    }
}

impl Bundle {
    pub fn validate(&self) -> Result<(), String> {
        // A v1 NVIDIA bundle predates the tree layout; it is read, and laid out, as one.
        if self.schema != BUNDLE_SCHEMA
            && self.schema != bundle_schema(&self.target.vendor)
            && self.schema != BUNDLE_SCHEMA_VIEWS
        {
            return Err(format!("bundle: unsupported schema {}", self.schema));
        }
        if self.needs_views_schema() && self.schema != BUNDLE_SCHEMA_VIEWS {
            return Err(format!(
                "bundle: checkpoint views, sub-bundle files or a packet layout need schema \
                 {BUNDLE_SCHEMA_VIEWS}, not {}",
                self.schema
            ));
        }
        if self.files.is_empty() {
            return Err("bundle: no files".into());
        }
        let mut seen = std::collections::BTreeSet::new();
        for f in &self.files {
            if !is_bundle_file_name(&f.name) || !is_sha256(&f.sha256) {
                return Err(format!("bundle: bad file entry {}", f.name));
            }
            if !seen.insert(f.name.as_str()) {
                return Err(format!("bundle: duplicate file {}", f.name));
            }
            if f.name == BUNDLE_MANIFEST {
                return Err(format!(
                    "bundle: `{BUNDLE_MANIFEST}` is the manifest, not a file it ships"
                ));
            }
        }
        if !self.files.iter().any(|f| f.role == "packet") {
            return Err("bundle: no file with role `packet`".into());
        }
        if let Some(e) = &self.executor {
            if !self.host_executed()
                || self.checkpoint.layout != PACKET_LAYOUT
                || self.objset.is_some()
            {
                return Err(format!(
                    "bundle: executor {e:?}: only a `{PACKET_LAYOUT}` bundle without an objset \
                     runs on `{HOST_EXECUTOR}`"
                ));
            }
        }
        let executables = executables_in_bundle(&self.target.vendor);
        if executables
            && (self.objset.is_some() || !self.files.iter().any(|f| f.role == EXECUTABLE))
        {
            return Err(format!(
                "bundle: {} executables are files of the bundle, not an objset",
                self.target.vendor
            ));
        }
        if self.objset.is_none() {
            if !runtime_compiled(&self.target.vendor) && !self.host_executed() && !executables {
                return Err(format!(
                    "bundle: no objset, and {} kernels do not compile at run time",
                    self.target.vendor
                ));
            }
            if self.pairing_hash.is_some() {
                return Err("bundle: a pairing hash with no objset to pair".into());
            }
        }
        // A derived tokenizer is a shipped artifact and must be pinned; a
        // checkpoint-sourced one is whatever the snapshot holds.
        match self.tokenizer.source {
            Provenance::Derived => {
                if !self.tokenizer.sha256.as_deref().is_some_and(is_sha256)
                    || self.tokenizer.generator.is_none()
                {
                    return Err(
                        "bundle: a derived tokenizer needs both `sha256` and `generator`".into(),
                    );
                }
                if !self.files.iter().any(|f| f.name == self.tokenizer.file) {
                    return Err(format!(
                        "bundle: derived tokenizer {} is not in `files`",
                        self.tokenizer.file
                    ));
                }
            }
            Provenance::Checkpoint => {
                if self.tokenizer.sha256.is_some() || self.tokenizer.generator.is_some() {
                    return Err("bundle: a checkpoint tokenizer is not pinned by the bundle".into());
                }
                if self.files.iter().any(|f| f.name == self.tokenizer.file) {
                    return Err(format!(
                        "bundle: {} is sourced from the checkpoint and must not be shipped",
                        self.tokenizer.file
                    ));
                }
            }
        }
        self.checkpoint.validate()?;
        let mut dirs = std::collections::BTreeSet::new();
        for v in &self.checkpoint.views {
            v.validate()?;
            if !dirs.insert(v.dir.as_str()) {
                return Err(format!("bundle: two checkpoint views at {}", v.dir));
            }
            if !self.checkpoint.source.starts_with("hf:") {
                return Err("bundle: a checkpoint view is built from an `hf:` snapshot".into());
            }
        }
        // A `dist` checkpoint is stored as `dist+<namespace>--<name>@<rev>-<hash>`:
        // each part one path component, and no `--` inside one, or two models
        // (`a--b/c`, `a/b--c`) would share a snapshot.
        if self.checkpoint.source == DIST_SOURCE {
            for part in [&self.namespace, &self.name] {
                if !is_plain_name(part) || part.contains("--") {
                    return Err(format!(
                        "bundle: a `{DIST_SOURCE}` checkpoint is stored under its namespace and \
                         name, which must be plain names without `--`; got {}/{}",
                        self.namespace, self.name
                    ));
                }
            }
        }
        let mut rungs = std::collections::BTreeSet::new();
        for l in self.objset.iter().flat_map(|o| &o.lowrung) {
            if l.max == 0 || !rungs.insert(l.max) {
                return Err(format!("bundle: bad or duplicate lowrung max {}", l.max));
            }
            if !is_sha256(&l.sha256) {
                return Err(format!(
                    "bundle: lowrung {} has no manifest digest — a rung override fetched \
                     unverified can serve arbitrary decode objects",
                    l.max
                ));
            }
        }
        Ok(())
    }
}

impl BundleCheckpoint {
    /// An `hf:` checkpoint is fetched whole from its repository and lists no
    /// files; a `dist` one lists every file it carries, and its shard count
    /// is the one `prepare` will hold the snapshot to.
    pub fn validate(&self) -> Result<(), String> {
        // Provenance only: the packets carry the weights, so any source names where they came from.
        if self.layout == PACKET_LAYOUT {
            if self.source.is_empty() || !self.files.is_empty() || !self.views.is_empty() {
                return Err(format!(
                    "bundle: a `{PACKET_LAYOUT}` checkpoint names its source and carries no files"
                ));
            }
            return Ok(());
        }
        if self.source.starts_with("hf:") {
            if !self.files.is_empty() {
                return Err(
                    "bundle: an `hf:` checkpoint is fetched from its repository and lists no \
                     `files`"
                        .into(),
                );
            }
            return Ok(());
        }
        if self.source != DIST_SOURCE {
            return Err(format!(
                "bundle: checkpoint source must be `hf:<org>/<repo>` or `{DIST_SOURCE}`, got {}",
                self.source
            ));
        }
        // The revision names the snapshot directory in the store.
        if !is_plain_name(&self.revision) {
            return Err(format!(
                "bundle: a `{DIST_SOURCE}` checkpoint needs a revision usable as a directory \
                 name, got {:?}",
                self.revision
            ));
        }
        if self.files.is_empty() {
            return Err(format!(
                "bundle: a `{DIST_SOURCE}` checkpoint lists the files it carries"
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for f in &self.files {
            if !is_safe_relative_path(&f.name) || !is_sha256(&f.sha256) {
                return Err(format!("bundle: bad checkpoint file entry {}", f.name));
            }
            if !seen.insert(f.name.as_str()) {
                return Err(format!("bundle: duplicate checkpoint file {}", f.name));
            }
        }
        // `a` and `a/b` cannot both be written: one is a file, the other needs
        // it to be a directory.
        for f in &self.files {
            let mut parents = f.name.match_indices('/').map(|(i, _)| &f.name[..i]);
            if let Some(p) = parents.find(|p| seen.contains(p)) {
                return Err(format!(
                    "bundle: checkpoint file {} sits under {p}, which is also a file",
                    f.name
                ));
            }
        }
        // `prepare` globs `*.safetensors` in the snapshot's top level only.
        let shards = self
            .files
            .iter()
            .filter(|f| !f.name.contains('/') && f.name.ends_with(".safetensors"))
            .count();
        if shards != self.shards as usize {
            return Err(format!(
                "bundle: the checkpoint lists {shards} top-level safetensors shards but declares \
                 {}",
                self.shards
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "dist_tests.rs"]
mod tests;
