//! The stored entities and the state a record may be in.

use serde::{Deserialize, Serialize};

use crate::sample::Stats;

/// Everything that, if it changes, invalidates a measurement without saying
/// anything about unrelated ones.
///
/// Staleness is per-digest and not global: recompiling one kernel must not
/// throw away the campaign for every other. Each field is the identity of one
/// input to the number that was measured.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Digests {
    /// Absent in legacy screening records; present records bind the complete execution contract.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<plow_asset::certificates::ExecutionIdentity>,
    /// Identity of the kernel body. Changes when the code changes.
    pub implementation: String,
    /// Identity of the built interpreter object the kernel ran inside. Two
    /// kernels can be byte-identical and still perform differently in objects
    /// with different register pressure, so this is separate.
    pub interpreter: String,
    /// Compiler/toolkit identity. The sm90a interpreter's register count moved
    /// by 58 between the documented figure and CUDA 13.0, so this is load
    /// bearing rather than provenance decoration.
    pub toolchain: String,
    /// Identity of the correctness oracle the result was checked against. A
    /// weaker oracle does not certify what a stronger one did.
    pub oracle: String,
}

impl Digests {
    /// Which parts of `self` disagree with `want`. Empty means the record is
    /// still current.
    pub fn stale_against(&self, want: &Digests) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.execution != want.execution {
            out.push("execution");
        }
        if self
            .execution
            .as_ref()
            .is_some_and(|identity| identity.validate().is_err())
            || want
                .execution
                .as_ref()
                .is_some_and(|identity| identity.validate().is_err())
        {
            out.push("invalid_execution");
        }
        if self.implementation != want.implementation {
            out.push("implementation");
        }
        if self.interpreter != want.interpreter {
            out.push("interpreter");
        }
        if self.toolchain != want.toolchain {
            out.push("toolchain");
        }
        if self.oracle != want.oracle {
            out.push("oracle");
        }
        out
    }
}

/// Where a record sits in its lifecycle.
///
/// A microbenchmark result enters as [`Provisional`](RecordState::Provisional)
/// and becomes selectable only after the oracle, resource, and block gates pass.
/// Rejections are kept, with the reason, so a campaign does not rediscover the
/// same dead end every time it runs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "lowercase")]
pub enum RecordState {
    /// Measured, not yet qualified. Never selectable.
    Provisional,
    /// Passed every gate. The only selectable state.
    Qualified,
    /// Measured and refused. Retained so the negative result is not relearned.
    Rejected { reason: String },
    /// Was qualified; an input digest has since moved.
    Stale { changed: Vec<String> },
}

impl RecordState {
    pub fn is_selectable(&self) -> bool {
        matches!(self, RecordState::Qualified)
    }
}

/// Outcome of checking a measured kernel against its correctness oracle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Correctness {
    /// Matched the oracle within tolerance.
    Pass,
    /// Did not match. A fast wrong kernel is not a candidate.
    Fail { detail: String },
    /// Not yet checked. Blocks qualification.
    Unchecked,
}

/// One timed kernel on one hardware/toolchain/profile combination.
///
/// This is the `kernel_measurement` entity: the finest-grained thing the
/// database stores.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KernelMeasurement {
    /// Op case this served, by content hash — see [`OpCase`].
    pub op_case: String,
    /// Device opcode, as the live ABI numbers it.
    pub kernel_id: u16,
    /// `dev_isa.h` spelling, so a C-side reader can match without a table.
    pub kernel_name: String,
    /// Interpreter profile the kernel ran in.
    pub profile: String,
    /// Hardware key, as `HardwareFingerprint::tuning_path` renders it.
    pub hardware: String,
    /// Exact SKU, for reports.
    pub sku: String,
    pub digests: Digests,
    pub stats: Stats,
    pub correctness: Correctness,
    /// Registers of the enclosing interpreter object, when probed. Recorded on
    /// the measurement because an isolated kernel win that raises the object's
    /// register pressure is not a win.
    pub registers: Option<u32>,
    pub state: RecordState,
    /// Campaign label, for provenance.
    pub campaign: String,
}

impl KernelMeasurement {
    /// Whether every precondition for promotion holds.
    ///
    /// Kept separate from the act of promoting so the reasons can be reported.
    pub fn qualification_blockers(&self) -> Vec<String> {
        let mut blockers = blockers_for(&self.correctness, self.stats.samples);
        if [
            self.stats.min_ns,
            self.stats.p10_ns,
            self.stats.median_ns,
            self.stats.p90_ns,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.0)
            || self.stats.min_ns > self.stats.p10_ns
            || self.stats.p10_ns > self.stats.median_ns
            || self.stats.median_ns > self.stats.p90_ns
        {
            blockers.push("invalid kernel timing distribution".into());
        }
        if let Some(identity) = &self.digests.execution {
            if let Err(reason) = identity.validate() {
                blockers.push(reason);
            }
            if identity.hardware != self.hardware {
                blockers.push("execution hardware differs".into());
            }
        }
        blockers
    }

    /// Check whether this measurement satisfies the empirical roofline certification threshold:
    /// >= 80% for memory-bound ops, >= 75% for compute-bound ops.
    pub fn contract_blockers(
        &self,
        contract: &kernelcaps::BlockContract,
        gpu: &hwspec::GpuSpec,
    ) -> Vec<String> {
        let mut blockers = Vec::new();
        let latency_secs = self.stats.median_ns * 1e-9;
        let verdict = contract.satisfies_certification(gpu, latency_secs);
        let (certified, efficiency) = match verdict
            .and_then(|ok| Ok((ok, contract.empirical_efficiency(gpu, latency_secs)?)))
        {
            Ok(result) => result,
            Err(error) => return vec![error.to_string()],
        };
        if !certified {
            let threshold = match contract.bound_category {
                kernelcaps::BoundCategory::MemoryBoundHbm
                | kernelcaps::BoundCategory::MemoryBoundL2 => 0.80,
                kernelcaps::BoundCategory::ComputeBoundTensorCore
                | kernelcaps::BoundCategory::ComputeBoundVectorAlu => 0.75,
            };
            blockers.push(format!(
                "attained roofline efficiency {:.2}% is below the required {:.2}% certification threshold",
                efficiency * 100.0,
                threshold * 100.0
            ));
        }
        blockers
    }
}

/// The two gates every record kind shares: correct before fast, and never on a
/// sample too small to carry dispersion.
///
/// Shared so a second record type cannot quietly qualify on a weaker rule than
/// the first — which is the only way this invariant ever erodes.
pub fn blockers_for(correctness: &Correctness, samples: usize) -> Vec<String> {
    let mut out = Vec::new();
    match correctness {
        Correctness::Pass => {}
        Correctness::Fail { detail } => out.push(format!("correctness failed: {detail}")),
        Correctness::Unchecked => out.push("correctness not checked".into()),
    }
    if samples < Stats::MIN_SAMPLES {
        out.push(format!(
            "{} samples is below the {} minimum",
            samples,
            Stats::MIN_SAMPLES
        ));
    }
    out
}

/// A deduplicated op instance the tuner was asked to serve. Identified by
/// content hash so two structurally identical layers are measured once.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpCase {
    pub hash: String,
    pub semantic: String,
    pub phase: String,
    pub m: i64,
    pub n: i64,
    pub k: i64,
    pub quant: String,
}

/// A canonicalized network block, and how much it matters.
///
/// `occurrences` is why this exists: a block repeated 60 times and a block that
/// runs once are not equally worth optimizing, and the extraction objective
/// multiplies by it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlockDefinition {
    pub hash: String,
    pub model_family: String,
    pub block_kind: String,
    /// Structurally equivalent layer indices folded into this definition.
    pub layer_ids: Vec<u32>,
    /// Execution weight — normally `layer_ids.len()`.
    pub occurrences: u32,
    /// Op-case hashes this block contains.
    pub op_cases: Vec<String>,
}

/// End-to-end timing of a whole block with a chosen kernel set.
///
/// Required because op-level wins are not additive: fusion, the shared-memory
/// union, register pressure, packet gates, and state traffic all interact. A
/// kernel that wins in isolation and loses here loses.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlockMeasurement {
    pub block: String,
    pub hardware: String,
    pub profile: String,
    pub digests: Digests,
    pub stats: Stats,
    /// Kernel ids selected for this run.
    pub kernels: Vec<u16>,
    pub peak_bytes: Option<u64>,
    pub state: RecordState,
    pub campaign: String,
}

/// The decision a compile may consume, with the provenance to reproduce it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Selection {
    pub op_case: String,
    pub hardware: String,
    pub profile: String,
    pub objective: String,
    pub kernel_id: u16,
    pub kernel_name: String,
    /// Ordered fallbacks, best first.
    pub fallbacks: Vec<u16>,
    /// Calibration tier this decision actually rests on.
    pub tier: String,
    pub digests: Digests,
    pub campaign: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digests() -> Digests {
        Digests {
            execution: None,
            implementation: "impl-a".into(),
            interpreter: "interp-a".into(),
            toolchain: "cuda-13.0".into(),
            oracle: "oracle-v1".into(),
        }
    }

    fn measurement(correctness: Correctness) -> KernelMeasurement {
        KernelMeasurement {
            op_case: "case-1".into(),
            kernel_id: 8,
            kernel_name: "PLOW_DOP_GEMM".into(),
            profile: "prefill_dense".into(),
            hardware: "nvidia/sm_90a/h100-nvl".into(),
            sku: "H100 NVL".into(),
            digests: digests(),
            stats: Stats::from_samples(vec![10.0, 11.0, 12.0, 13.0, 14.0]).unwrap(),
            correctness,
            registers: Some(208),
            state: RecordState::Provisional,
            campaign: "c1".into(),
        }
    }

    #[test]
    fn only_qualified_records_are_selectable() {
        assert!(RecordState::Qualified.is_selectable());
        assert!(!RecordState::Provisional.is_selectable());
        assert!(!RecordState::Rejected {
            reason: "slow".into()
        }
        .is_selectable());
        assert!(!RecordState::Stale {
            changed: vec!["toolchain".into()]
        }
        .is_selectable());
    }

    /// A fast kernel that fails its oracle must never qualify. This is the
    /// check that keeps "fastest" from quietly meaning "wrong".
    #[test]
    fn an_incorrect_kernel_cannot_qualify() {
        let m = measurement(Correctness::Fail {
            detail: "max abs err 0.3".into(),
        });
        let blockers = m.qualification_blockers();
        assert_eq!(blockers.len(), 1);
        assert!(blockers[0].contains("correctness failed"));
    }

    #[test]
    fn an_unchecked_kernel_cannot_qualify() {
        assert_eq!(
            measurement(Correctness::Unchecked)
                .qualification_blockers()
                .len(),
            1
        );
    }

    #[test]
    fn a_correct_well_sampled_kernel_has_no_blockers() {
        assert!(measurement(Correctness::Pass)
            .qualification_blockers()
            .is_empty());
    }

    /// Staleness names what moved, so an unrelated campaign is not discarded.
    #[test]
    fn staleness_is_per_digest_and_specific() {
        let have = digests();
        let mut want = digests();
        assert!(have.stale_against(&want).is_empty());

        want.toolchain = "cuda-12.4".into();
        assert_eq!(have.stale_against(&want), vec!["toolchain"]);

        want.implementation = "impl-b".into();
        let changed = have.stale_against(&want);
        assert!(changed.contains(&"toolchain") && changed.contains(&"implementation"));
        assert_eq!(changed.len(), 2, "unrelated digests stay current");
    }

    #[test]
    fn records_round_trip_through_json() {
        let m = measurement(Correctness::Pass);
        let text = serde_json::to_string(&m).unwrap();
        assert_eq!(serde_json::from_str::<KernelMeasurement>(&text).unwrap(), m);

        let rejected = RecordState::Rejected {
            reason: "alias of PLOW_DOP_GEMM".into(),
        };
        let text = serde_json::to_string(&rejected).unwrap();
        assert_eq!(
            serde_json::from_str::<RecordState>(&text).unwrap(),
            rejected
        );
    }

    #[test]
    fn a_qualified_state_does_not_hide_invalid_timing_statistics() {
        for mutation in 0..5 {
            let mut record = measurement(Correctness::Pass);
            record.state = RecordState::Qualified;
            match mutation {
                0 => record.stats.median_ns = f64::NAN,
                1 => record.stats.p90_ns = f64::INFINITY,
                2 => record.stats.min_ns = 0.0,
                3 => record.stats.p10_ns = record.stats.median_ns + 1.0,
                _ => record.stats.min_ns = record.stats.p10_ns + 1.0,
            }
            assert!(
                !record.qualification_blockers().is_empty(),
                "mutation {mutation}"
            );
        }
    }

    #[test]
    fn contract_certification_gate_evaluates_efficiency() {
        let mut record = measurement(Correctness::Pass);
        let gpu = hwspec::registry::lookup("H100 SXM5").unwrap();
        let contract = kernelcaps::BlockContract::new(
            "gemv_test",
            kernelcaps::BoundCategory::MemoryBoundHbm,
            hwspec::MmaDtype::Bf16,
            2 * 4096 * 4096,
            4096 * 4096 * 2,
        );

        let t_min = contract.theoretical_min_latency_secs(gpu).unwrap();
        // Fast enough: 1.1x t_min -> ~91% efficiency >= 80%
        record.stats.median_ns = t_min * 1.1 * 1e9;
        assert!(record.contract_blockers(&contract, gpu).is_empty());

        // Too slow: 1.5x t_min -> ~67% efficiency < 80%
        record.stats.median_ns = t_min * 1.5 * 1e9;
        let blockers = record.contract_blockers(&contract, gpu);
        assert_eq!(blockers.len(), 1);
        assert!(blockers[0].contains("certification threshold"));
    }

    /// A prefill GEMM is judged against the peak of the part it ran on, not an H100's.
    #[test]
    fn compute_certification_uses_the_measured_part() {
        let flops = 2 * 4096 * 4096 * 4096_u64;
        let contract = kernelcaps::BlockContract::new(
            "gemm_test",
            kernelcaps::BoundCategory::ComputeBoundTensorCore,
            hwspec::MmaDtype::Bf16,
            flops,
            0,
        );
        // (part, TFLOP/s attained, certified)
        for (gpu, attained, certified) in [
            ("H100 SXM5", 800.0, true),
            ("H100 PCIe", 600.0, true),
            ("MI350X", 1200.0, false),
            ("MI350X", 1800.0, true),
            ("RTX 5090", 200.0, true),
        ] {
            let mut record = measurement(Correctness::Pass);
            record.stats.median_ns = flops as f64 / (attained * 1e12) * 1e9;
            let gpu = hwspec::registry::lookup(gpu).unwrap();
            let blockers = record.contract_blockers(&contract, gpu);
            assert_eq!(blockers.is_empty(), certified, "{}: {blockers:?}", gpu.name);
        }
        // No published or measured peak: refused, not certified.
        let b200 = hwspec::registry::lookup("B200").unwrap();
        let blockers = measurement(Correctness::Pass).contract_blockers(&contract, b200);
        assert!(blockers[0].contains("estimate"), "{blockers:?}");
    }
}
