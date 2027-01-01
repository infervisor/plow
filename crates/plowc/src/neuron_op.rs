//! `plowc neuron-op`: one projection lowered for a NeuronCore.

use std::path::{Path, PathBuf};

use clap::{Args, ValueEnum};
use devgen::neuron_gemm::{lower, GemmSpec};
use hwspec::aws::isa::Dtype;
use hwspec::IsaLevel;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Precision {
    Bf16,
    /// `float8_e4m3`, largest value 240.
    Fp8,
}

impl From<Precision> for Dtype {
    fn from(p: Precision) -> Dtype {
        match p {
            Precision::Bf16 => Dtype::Bf16,
            Precision::Fp8 => Dtype::Fp8E4m3,
        }
    }
}

#[derive(Args, Debug)]
pub struct NeuronOpCli {
    #[arg(long)]
    in_features: u32,
    #[arg(long)]
    out_features: u32,
    /// Tokens per run.
    #[arg(long)]
    rows: u32,
    #[arg(long, value_enum)]
    weight: Precision,
    #[arg(long, value_enum)]
    act: Precision,
    #[arg(long, default_value = "trn2")]
    target: String,
    /// Directory for `<name>.json` and `<name>.neff`.
    #[arg(long)]
    out: PathBuf,
    /// Python with the Neuron SDK's `nki` and `neuronx-cc`; without it no `.neff` is built.
    #[arg(long)]
    neuron_python: Option<PathBuf>,
}

pub fn run(cli: &NeuronOpCli) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let level = IsaLevel::from_arch_flag(&cli.target)
        .ok_or_else(|| format!("unknown target {}", cli.target))?;
    let program = lower(
        level,
        &GemmSpec {
            in_features: cli.in_features,
            out_features: cli.out_features,
            rows: cli.rows,
            weight: cli.weight.into(),
            act: cli.act.into(),
        },
    )?;
    std::fs::create_dir_all(&cli.out)?;
    let out = cli.out.canonicalize()?;
    let path = out.join(format!("{}.json", program.name));
    std::fs::write(&path, serde_json::to_vec(&program)?)?;
    if let Some(python) = &cli.neuron_python {
        build_neff(&path, &std::path::absolute(python)?)?;
    }
    Ok(path)
}

fn build_neff(program: &Path, python: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let build = program.with_extension("neff-build");
    let cmake = |args: &mut std::process::Command| -> Result<(), Box<dyn std::error::Error>> {
        let status = args.status()?;
        status
            .success()
            .then_some(())
            .ok_or_else(|| format!("cmake failed for {} ({status})", program.display()).into())
    };
    cmake(
        std::process::Command::new("cmake")
            .arg("-S")
            .arg(crate::repo_runtime_dir()?)
            .arg("-B")
            .arg(&build)
            .arg(format!("-DPLOW_NEFF_PROGRAMS={}", program.display()))
            .arg(format!("-DPLOW_NEURON_PYTHON={}", python.display())),
    )?;
    cmake(
        std::process::Command::new("cmake")
            .arg("--build")
            .arg(&build)
            .args(["--target", "neuron_neffs"]),
    )?;
    std::fs::remove_dir_all(&build)?;
    Ok(())
}
