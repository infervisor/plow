//! `plowc --gpu trn2 --arch trn2 --emit devblob[+cubin]`: the decode steps of a Trainium2 chip.

use std::path::{Path, PathBuf};

use devgen::neuron_step::{lower, NeuronStep, PrefillSpec, StepSpec, WholeSpec};
use hwspec::{IsaLevel, Vendor};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// What the emit takes from plowc's command line.
pub struct Request<'a> {
    pub checkpoint: &'a Path,
    pub out: PathBuf,
    pub batch: &'a [i64],
    pub context: u32,
    pub keep_hidden: bool,
    pub entries: u32,
    /// Blocks of 128 positions per run of each prefill, and the positions that their faster forms read.
    pub prefill: Option<(&'a [u32], &'a [u32])>,
    /// Whole experts for the widest: the file of their stacks.
    pub whole: Option<&'a Path>,
    /// `PLOW_EMIT_REWRITE`.
    pub rewrite: bool,
    /// The Neuron SDK's Python for `devblob+cubin`.
    pub neuron_python: Option<&'a Path>,
}

/// `Some` for a target this emitter covers, `None` for one that is not Trainium, and an error for any
/// other Trainium request: devgen would otherwise take the NVIDIA opcode arm for it.
pub fn target(gpu: &str, arch: &str) -> std::result::Result<Option<IsaLevel>, String> {
    let level = IsaLevel::from_arch_flag(arch).filter(|l| l.vendor() == Vendor::Aws);
    let chip = hwspec::registry::lookup(gpu).filter(|s| s.vendor == Vendor::Aws);
    match (level, chip) {
        (None, None) => Ok(None),
        (Some(IsaLevel::Trn2), Some(chip)) if chip.name == "Trainium2" => Ok(Some(IsaLevel::Trn2)),
        _ => Err(format!(
            "no Trainium code generator for --gpu {gpu} --arch {arch}: only --gpu trn2 --arch trn2 \
             exists, for the decode steps of Gemma 4 26B-A4B in FP8"
        )),
    }
}

/// The stacks of the experts, for the checkpoint in `dir`.
fn whole_experts(file: &Path, dir: &Path) -> Result<WholeSpec> {
    let of = |e: &dyn std::fmt::Display| format!("{}: {e}", file.display());
    let text = std::fs::read(file).map_err(|e| of(&e))?;
    let whole: WholeSpec = serde_json::from_slice(&text).map_err(|e| of(&e))?;
    if !same_checkpoint(&whole.checkpoint, dir).map_err(|e| of(&e))? {
        tracing::warn!(
            experts = whole.checkpoint,
            checkpoint = %dir.display(),
            "nothing tells whether the experts' stacks are for this checkpoint"
        );
    }
    Ok(whole)
}

/// Is `source`, `hf:<org>/<repo>@<revision>`, what `dir` holds? Only a snapshot of the hub's cache tells; for
/// another one than `source` an error.
fn same_checkpoint(source: &str, dir: &Path) -> std::result::Result<bool, String> {
    let revision = dir.file_name().and_then(|n| n.to_str());
    let Some((repo, revision)) = plowc::hf_config::hub_repo_id(dir).zip(revision) else {
        return Ok(false);
    };
    let found = format!("hf:{repo}@{revision}");
    if found != source {
        return Err(format!("for {source}, not {found}"));
    }
    Ok(true)
}

/// Write the plans, the packed weights and `packet.json` to `out`, and with `neuron_python` the
/// executables too.
pub fn run(level: IsaLevel, r: &Request) -> Result<PathBuf> {
    if !r.rewrite {
        return Err("PLOW_EMIT_REWRITE=0: the Trainium emitter has no hand fusions".into());
    }
    let text = std::fs::read_to_string(r.checkpoint.join("config.json"))?;
    let sites = rewrite::fused_sites_for_config(&text)?;
    let whole = |file: &Path| whole_experts(file, r.checkpoint);
    let whole = r.whole.map(whole).transpose()?;
    let spec = StepSpec {
        rows: r
            .batch
            .iter()
            .map(|n| u32::try_from(*n))
            .collect::<std::result::Result<_, _>>()?,
        context: r.context,
        keep_hidden: r.keep_hidden,
        entries: r.entries,
        prefill: r.prefill.map(|(tiles, reach)| PrefillSpec {
            tiles: tiles.into(),
            reach: reach.into(),
            whole,
        }),
    };
    let step = lower(level, &serde_json::from_str(&text)?, &sites, &spec)?;
    for (node, n) in count_sites(&step) {
        tracing::info!(node, sites = n, "fused sites lowered");
    }
    for p in &step.packet.programs {
        tracing::info!(role = ?p.role, rows = p.rows, slots = p.slots, executables = p.stages.len());
    }
    tracing::info!(bytes = ?step.stack_bytes(), "HBM per stack");
    for r in step.reaches.iter().filter(|r| r.bytes > 1 << 31) {
        tracing::info!(
            tensor = r.tensor,
            bytes = r.bytes,
            skipped = r.skipped,
            "address above 2 of 4 GiB"
        );
    }
    std::fs::create_dir_all(&r.out)?;
    let out = r.out.canonicalize()?;
    step.write(r.checkpoint, &out)?;
    if let Some(python) = r.neuron_python {
        let plans = step.plans.iter().map(NeuronStep::plan_file);
        let plans: Vec<_> = plans.map(|p| out.join(p)).collect();
        crate::neuron_op::build_neffs(&plans, &std::path::absolute(python)?)?;
    }
    Ok(out)
}

fn count_sites(step: &NeuronStep) -> std::collections::BTreeMap<&str, usize> {
    let mut count = std::collections::BTreeMap::new();
    for (node, _) in step.fused_sites() {
        *count.entry(node).or_insert(0) += 1;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_trainium2_named_on_both_flags_has_an_emitter() {
        for (gpu, arch) in [
            ("trn2", "sm_120a"),
            ("h100", "trn2"),
            ("Trainium3", "trn3"),
            ("Trainium3", "trn2"),
            ("Trainium3", "sm_120a"),
        ] {
            let e = target(gpu, arch).unwrap_err();
            assert!(e.contains("only --gpu trn2 --arch trn2"), "{e}");
        }
        assert_eq!(target("trn2", "trn2"), Ok(Some(IsaLevel::Trn2)));
        for (gpu, arch) in [("h100", "sm_90a"), ("mi350x", "gfx950"), ("xeon6", "amx")] {
            assert_eq!(target(gpu, arch), Ok(None), "{gpu} {arch}");
        }
    }

    #[test]
    fn stacks_of_the_experts_of_another_checkpoint_are_refused() {
        let of = |dir| same_checkpoint("hf:a/b@c", Path::new(dir));
        assert_eq!(of("/hub/models--a--b/snapshots/c"), Ok(true));
        assert_eq!(of("/models/b"), Ok(false));
        for (dir, found) in [
            ("/hub/models--a--b/snapshots/d", "hf:a/b@d"),
            ("/hub/models--x--b/snapshots/c", "hf:x/b@c"),
        ] {
            assert_eq!(of(dir), Err(format!("for hf:a/b@c, not {found}")));
        }
    }

    #[test]
    fn hand_fusions_are_refused() {
        let r = Request {
            checkpoint: Path::new("/nonexistent"),
            out: PathBuf::from("/nonexistent"),
            batch: &[1],
            context: 2048,
            keep_hidden: false,
            entries: 0,
            prefill: None,
            whole: None,
            rewrite: false,
            neuron_python: None,
        };
        let e = run(IsaLevel::Trn2, &r).unwrap_err().to_string();
        assert!(e.contains("no hand fusions"), "{e}");
    }
}
