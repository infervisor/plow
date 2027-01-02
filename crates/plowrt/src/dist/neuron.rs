//! A Trainium bundle: the files of its packet that travel, and the weights that do not. Those are packed
//! again from the checkpoint where the bundle is loaded, and must come out as plowc wrote them.

use std::collections::BTreeMap;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};

use plow_asset::dist::{executables_in_bundle, Bundle};
use plow_asset::neuron_bundle::{TraceCheck, PACKED_WEIGHTS, TRACE_CHECK};
use plow_asset::neuron_packet::{NeuronPacket, BUNDLE_PATH};
use plow_asset::neuron_weights::{PackedWeights, Tensors};

use super::view::{Header, Tensor};
use crate::{Result, RuntimeError};

fn bad(msg: impl Into<String>) -> RuntimeError {
    RuntimeError::Dist(msg.into())
}

fn io(path: &Path) -> impl FnOnce(std::io::Error) -> RuntimeError + '_ {
    move |source| RuntimeError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// The directory of a bundle's, or an asset directory's, Trainium packet.
fn packet_dir(root: &Path) -> PathBuf {
    let packet = root.join(BUNDLE_PATH);
    packet.parent().unwrap_or(root).to_path_buf()
}

fn read_plan(dir: &Path) -> Result<PackedWeights> {
    let path = dir.join(PACKED_WEIGHTS);
    let json = std::fs::read(&path).map_err(io(&path))?;
    PackedWeights::parse(&json).map_err(|e| bad(format!("{}: {e}", path.display())))
}

fn read_packet(json: &[u8], path: &Path) -> Result<NeuronPacket> {
    let refuse = |e: String| bad(format!("{}: {e}", path.display()));
    let packet: NeuronPacket = serde_json::from_slice(json).map_err(|e| refuse(e.to_string()))?;
    let isa = hwspec::IsaLevel::from_arch_flag(&packet.target).and_then(|l| l.neuron());
    let isa = isa.ok_or_else(|| refuse(format!("{}: not a NeuronCore", packet.target)))?;
    packet.check(isa).map_err(refuse)?;
    Ok(packet)
}

/// The files that the bundle of a Trainium asset directory carries of its packet: the packet, its executables,
/// its tables, and the records of both checks. Refuses a packet whose executables did not all pass a trace
/// check, one that names its build host, and one whose packed weights no host could pack again.
#[cfg(feature = "dist")]
pub fn files(assets: &Path) -> Result<Vec<plow_asset::dist::FileRef>> {
    use plow_asset::dist::{FileRef, EXECUTABLE};
    use plow_asset::neuron_packet::Kind;

    let dir = packet_dir(assets);
    let sub = dir.strip_prefix(assets).unwrap_or(&dir);
    let file = |role: &str, name: &str| -> Result<FileRef> {
        let path = dir.join(name);
        Ok(FileRef {
            role: role.into(),
            name: sub.join(name).to_string_lossy().into_owned(),
            sha256: super::manifest::sha256_file(&path)?,
            bytes: std::fs::metadata(&path).map_err(io(&path))?.len(),
        })
    };
    let path = assets.join(BUNDLE_PATH);
    let packet = read_packet(&std::fs::read(&path).map_err(io(&path))?, &path)?;
    let plan = read_plan(&dir)?;

    let mut out = vec![file("packet", "packet.json")?];
    let mut neffs = BTreeMap::new();
    for neff in packet.neffs() {
        let path = dir.join(neff);
        names_no_host(&std::fs::read(&path).map_err(io(&path))?, &path)?;
        let f = file(EXECUTABLE, neff)?;
        neffs.insert(neff.to_string(), f.sha256.clone());
        out.push(f);
    }
    let check = dir.join(TRACE_CHECK);
    let found: TraceCheck = match std::fs::read(&check) {
        Ok(json) => {
            serde_json::from_slice(&json).map_err(|e| bad(format!("{}: {e}", check.display())))?
        }
        Err(e) => {
            return Err(bad(format!(
                "{}: {e}. Run scripts/bench/neuron_check.sh --packet {} first",
                check.display(),
                dir.display()
            )))
        }
    };
    found
        .covers(&out[0].sha256, &neffs)
        .map_err(|e| bad(format!("{}: {e}", dir.display())))?;
    out.push(file("trace_check", TRACE_CHECK)?);
    out.push(file("packed_weights", PACKED_WEIGHTS)?);

    let data: BTreeMap<_, _> = packet
        .tensors
        .iter()
        .filter_map(|t| Some((t.kind.file()?, matches!(t.kind, Kind::Weight { .. }))))
        .collect();
    for (name, weight) in data {
        match plan.files.get(name) {
            Some(packed) => {
                let here = file("", name)?;
                if (here.bytes, &here.sha256) != (packed.bytes, &packed.sha256) {
                    return Err(bad(format!(
                        "{}: not the file that {PACKED_WEIGHTS} describes",
                        dir.join(name).display()
                    )));
                }
            }
            None if weight && !plan.made.contains(name) => {
                return Err(bad(format!(
                    "{}: a weight that {PACKED_WEIGHTS} does not know. A bundle carries no weights \
                     of a checkpoint",
                    dir.join(name).display()
                )))
            }
            None => out.push(file("table", name)?),
        }
    }
    Ok(out)
}

/// neuronx-cc writes the path that it compiled at into the NEFF.
#[cfg(feature = "dist")]
fn names_no_host(neff: &[u8], path: &Path) -> Result<()> {
    const OUTPUT: &[u8] = b"/kernel.neff";
    let hits = neff.windows(OUTPUT.len()).enumerate();
    for (at, _) in hits.filter(|(_, w)| *w == OUTPUT) {
        let program = neff[..at].iter().rposition(|b| *b == b'/');
        let work = &neff[..program.map_or(0, |i| i + 1)];
        if !work.ends_with(plow_asset::neuron_bundle::WORK.as_bytes()) {
            return Err(bad(format!(
                "{}: it was compiled outside {} and names a path of its build host. Compile it with \
                 the plowc of this source",
                path.display(),
                plow_asset::neuron_bundle::WORK
            )));
        }
    }
    Ok(())
}

/// The safetensors files of a directory, by tensor.
struct Shards {
    files: Vec<std::fs::File>,
    tensors: BTreeMap<String, (usize, u64, Tensor)>,
}

impl Shards {
    fn open(dir: &Path) -> Result<Self> {
        let mut shards = Shards {
            files: vec![],
            tensors: BTreeMap::new(),
        };
        let entries = std::fs::read_dir(dir).map_err(io(dir))?;
        let paths = entries.map(|e| e.map(|e| e.path()));
        let mut paths = paths
            .collect::<std::io::Result<Vec<_>>>()
            .map_err(io(dir))?;
        paths.retain(|p| p.extension().is_some_and(|e| e == "safetensors"));
        paths.sort();
        for path in paths {
            let header = Header::read(&path)?;
            let (file, data) = (shards.files.len(), header.data_start());
            shards
                .files
                .push(std::fs::File::open(&path).map_err(io(&path))?);
            let tensors = header.tensors.into_iter();
            let tensors = tensors.map(|t| (t.name.clone(), (file, data + t.start, t)));
            shards.tensors.extend(tensors);
        }
        Ok(shards)
    }

    fn get(&self, name: &str) -> std::result::Result<&(usize, u64, Tensor), String> {
        let found = self.tensors.get(name);
        found.ok_or_else(|| format!("the checkpoint has no {name}"))
    }
}

impl Tensors for Shards {
    fn shape(&self, name: &str) -> std::result::Result<&[u64], String> {
        Ok(&self.get(name)?.2.shape)
    }

    fn read(
        &self,
        name: &str,
        range: Option<std::ops::Range<usize>>,
    ) -> std::result::Result<(&str, Vec<u8>), String> {
        let (file, at, tensor) = self.get(name)?;
        let all = (tensor.end - tensor.start) as usize;
        let range = range.unwrap_or(0..all);
        if range.end > all {
            return Err(format!("{name}: {all} bytes, {range:?} wanted"));
        }
        let mut bytes = vec![0; range.len()];
        self.files[*file]
            .read_exact_at(&mut bytes, at + range.start as u64)
            .map_err(|e| format!("{name}: {e}"))?;
        Ok((&tensor.dtype, bytes))
    }
}

/// Pack the weights that a Trainium bundle leaves out from `checkpoint`, unless the store has them, and link
/// them in beside the packet. Nothing for the bundle of another vendor.
pub fn prepare(
    store_root: &Path,
    bundle: &Bundle,
    bundle_dir: &Path,
    checkpoint: &Path,
) -> Result<()> {
    if !executables_in_bundle(&bundle.target.vendor) {
        return Ok(());
    }
    let dir = packet_dir(bundle_dir);
    let plan = read_plan(&dir)?;
    let packed = packed_path(store_root, bundle, &plan)?;
    if let Err(why) = unchanged(&packed, &plan) {
        if packed.exists() {
            tracing::warn!("{why}: packing the weights again");
        }
        let started = std::time::Instant::now();
        let bytes: u64 = plan.files.values().map(|f| f.bytes).sum();
        tracing::info!(
            files = plan.files.len(),
            bytes,
            "packing the weights of the checkpoint"
        );
        let _ = std::fs::remove_dir_all(&packed);
        // One name for all: the caller holds the store's lock, and this clears what a killed run left.
        let staging = PathBuf::from(format!("{}.partial", packed.display()));
        let _ = std::fs::remove_dir_all(&staging);
        std::fs::create_dir_all(&staging).map_err(io(&staging))?;
        let build = || -> Result<()> {
            let shards = Shards::open(checkpoint)?;
            let refuse = |e| bad(format!("{}: {e}", checkpoint.display()));
            plan.rebuild(&shards, &staging).map_err(refuse)?;
            let file = staging.join(STAMP);
            std::fs::write(&file, stamp(&staging, &plan)?).map_err(io(&file))?;
            std::fs::rename(&staging, &packed).map_err(io(&packed))
        };
        if let Err(e) = build() {
            let _ = std::fs::remove_dir_all(&staging);
            return Err(e);
        }
        tracing::info!(seconds = started.elapsed().as_secs_f32(), "packed");
    }
    for name in plan.files.keys() {
        super::prepare::link(&packed.join(name), &dir.join(name))?;
    }
    check(&bundle_dir.join(BUNDLE_PATH))
}

/// Beside the packed weights: the length and the date that each had when its sha256 was right. 28 GB are not hashed
/// at every start, so this is what tells of a file that changed since.
const STAMP: &str = "packed.stamp";

fn stamp(packed: &Path, plan: &PackedWeights) -> Result<String> {
    let mut lines = String::new();
    for name in plan.files.keys() {
        let path = packed.join(name);
        let found = std::fs::metadata(&path).map_err(io(&path))?;
        let (bytes, s, ns) = (found.len(), found.mtime(), found.mtime_nsec());
        lines.push_str(&format!("{name} {bytes} {s}.{ns:09}\n"));
    }
    Ok(lines)
}

/// Refuse packed weights of which one is not as it was when it was packed.
fn unchanged(packed: &Path, plan: &PackedWeights) -> Result<()> {
    let path = packed.join(STAMP);
    let then = std::fs::read_to_string(&path).map_err(io(&path))?;
    let now = stamp(packed, plan)?;
    match now
        .lines()
        .find(|now| !then.lines().any(|then| then == *now))
    {
        Some(line) => Err(bad(format!(
            "{}: changed after it was packed",
            packed
                .join(line.split(' ').next().unwrap_or_default())
                .display()
        ))),
        None => Ok(()),
    }
}

/// The same for the weights that a loaded packet is linked to. Those of a directory that plowc wrote have no stamp.
pub fn check_packed(packet: &Path) -> Result<()> {
    let plan = packet.with_file_name(PACKED_WEIGHTS);
    if !plan.is_file() {
        return Ok(());
    }
    let plan = read_plan(&packet.with_file_name(""))?;
    let first = plan.files.keys().next().map(|f| packet.with_file_name(f));
    let first = first.and_then(|f| std::fs::canonicalize(f).ok());
    match first.as_deref().and_then(Path::parent) {
        Some(packed) if packed.join(STAMP).is_file() => unchanged(packed, &plan)
            .map_err(|e| bad(format!("{e}. `plowrt load` packs the weights again"))),
        _ => Ok(()),
    }
}

/// Beside the checkpoint's farm, and named by their content: bundles with the same weights share them.
fn packed_path(store_root: &Path, bundle: &Bundle, plan: &PackedWeights) -> Result<PathBuf> {
    let files = serde_json::to_vec(&plan.files).map_err(|e| bad(e.to_string()))?;
    Ok(store_root.join("checkpoints").join(format!(
        "{}@{}+{}",
        super::weights::checkpoint_key(bundle),
        super::weights::checkpoint_revision(bundle),
        &super::Digest::of(&files).as_str()[..12]
    )))
}

/// Refuse a packet that is not valid, or that names a file which is not beside it.
pub fn check(path: &Path) -> Result<()> {
    let packet = read_packet(&std::fs::read(path).map_err(io(path))?, path)?;
    let data = packet.tensors.iter().filter_map(|t| t.kind.file());
    for name in packet.neffs().into_iter().chain(data) {
        let file = path.with_file_name(name);
        std::fs::metadata(&file).map_err(io(&file))?;
    }
    Ok(())
}

/// Say so if the executables beside `packet` were trace-checked on another libnrt than the host's: the check
/// saw how that one runs them.
pub fn warn_of_libnrt(packet: &Path, host: &str) {
    let json = std::fs::read(packet.with_file_name(TRACE_CHECK));
    let found = json.ok().and_then(|j| serde_json::from_slice(&j).ok());
    let checked = found.and_then(|c: TraceCheck| {
        let versions = c.programs.into_values().filter_map(|p| p.libnrt);
        versions.into_iter().find(|v| v != host)
    });
    if let Some(checked) = checked {
        tracing::warn!(
            checked,
            host,
            "the packet's executables were checked on another libnrt: run \
             scripts/bench/neuron_check.sh --packet on them"
        );
    }
}

#[cfg(all(test, feature = "dist"))]
#[path = "neuron_tests.rs"]
mod tests;
