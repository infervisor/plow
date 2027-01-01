//! `plowc --gpu trn2 --arch trn2 --emit devblob[+cubin]`: a decode step for a Trainium2 chip.

use std::path::{Path, PathBuf};

use devgen::neuron_step::{lower, NeuronStep, StepSpec};
use hwspec::{IsaLevel, Vendor};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// What the emit takes from plowc's command line.
pub struct Request<'a> {
    pub checkpoint: &'a Path,
    pub out: PathBuf,
    pub batch: &'a [i64],
    pub context: u32,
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
             exists, for the one-row decode step of Gemma 4 26B-A4B in FP8"
        )),
    }
}

/// Write the plans, the packed weights and `packet.json` to `out`, and with `neuron_python` the
/// executables too.
pub fn run(level: IsaLevel, r: &Request) -> Result<PathBuf> {
    let &[rows] = r.batch else {
        return Err(format!("one row count per emit: pass --batch 1, not {:?}", r.batch).into());
    };
    if !r.rewrite {
        return Err("PLOW_EMIT_REWRITE=0: the Trainium emitter has no hand fusions".into());
    }
    let text = std::fs::read_to_string(r.checkpoint.join("config.json"))?;
    let sites = rewrite::fused_sites_for_config(&text)?;
    let spec = StepSpec {
        rows: rows.try_into()?,
        context: r.context,
    };
    let step = lower(level, &serde_json::from_str(&text)?, &sites, &spec)?;
    for (node, n) in count_sites(&step) {
        tracing::info!(node, sites = n, "fused sites lowered");
    }
    std::fs::create_dir_all(&r.out)?;
    let out = r.out.canonicalize()?;
    step.write(r.checkpoint, &out)?;
    if let Some(python) = r.neuron_python {
        let plans = [&step.decode, &step.seal].map(|p| out.join(NeuronStep::plan_file(p)));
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
    fn a_batch_ladder_and_hand_fusions_are_refused() {
        let request = |batch, rewrite| {
            let r = Request {
                checkpoint: Path::new("/nonexistent"),
                out: PathBuf::from("/nonexistent"),
                batch,
                context: 2048,
                rewrite,
                neuron_python: None,
            };
            run(IsaLevel::Trn2, &r).unwrap_err().to_string()
        };
        assert!(request(&[1, 4, 8], true).contains("--batch 1"));
        assert!(request(&[1], false).contains("no hand fusions"));
    }
}
