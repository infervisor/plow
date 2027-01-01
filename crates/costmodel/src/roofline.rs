//! Roofline model for prefill and decode across hardware targets.
//!
//! Provides theoretical bounds (memory bandwidth ceiling vs matrix compute ceiling),
//! arithmetic intensity, ridge points, and attained efficiency calculations.
//!
//! # References
//! - Design §6.3: Shared Hardware Cost Model
//! - `docs/bringup/07-perf-campaign.md`: Roofline sanity and efficiency metrics.

use hwspec::{GpuSpec, MmaDtype};

/// The primary performance bound governing execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundKind {
    /// Performance is bounded by memory subsystem throughput (HBM/GDDR).
    Memory,
    /// Performance is bounded by matrix compute units (Tensor Cores / MFMA).
    Compute,
}

impl BoundKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            BoundKind::Memory => "Memory",
            BoundKind::Compute => "Compute",
        }
    }
}

/// Where a compute peak comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeakSource {
    /// A published or measured figure for this part and precision.
    Reported,
    /// Derived from width x clock: nobody published or measured it.
    Estimated,
}

/// Dense matrix compute ceiling of one part at one precision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComputePeak {
    pub tflops: f64,
    pub source: PeakSource,
}

/// Why a compute ceiling cannot be used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CeilingError {
    /// The matrix engine does not multiply this precision.
    Unsupported { gpu: &'static str, dtype: MmaDtype },
    /// The only ceiling is an estimate, which cannot certify a kernel.
    Estimated { gpu: &'static str, dtype: MmaDtype },
}

impl std::fmt::Display for CeilingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CeilingError::Unsupported { gpu, dtype } => {
                write!(f, "{gpu} has no {dtype:?} matrix multiply")
            }
            CeilingError::Estimated { gpu, dtype } => {
                write!(
                    f,
                    "{gpu} {dtype:?} compute peak is an estimate; measure it first"
                )
            }
        }
    }
}

impl std::error::Error for CeilingError {}

/// Specifications of a transformer model architecture for roofline analysis.
#[derive(Clone, Debug)]
pub struct ModelSpec {
    pub name: String,
    pub active_params: u64,
    pub layers: u32,
    pub hidden_size: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub weight_dtype: MmaDtype,
    pub kv_dtype: MmaDtype,
}

impl ModelSpec {
    pub fn new(
        name: impl Into<String>,
        active_params: u64,
        layers: u32,
        hidden_size: u32,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        weight_dtype: MmaDtype,
        kv_dtype: MmaDtype,
    ) -> Self {
        Self {
            name: name.into(),
            active_params,
            layers,
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            weight_dtype,
            kv_dtype,
        }
    }

    /// Preconfigured Gemma-4-12B dense model.
    pub fn gemma4_12b(weight_dtype: MmaDtype) -> Self {
        Self::new(
            "Gemma-4-12B",
            12_000_000_000,
            40,
            3840,
            30,
            10,
            256,
            weight_dtype,
            weight_dtype,
        )
    }

    /// Preconfigured Gemma-4-26B model.
    pub fn gemma4_26b(weight_dtype: MmaDtype) -> Self {
        Self::new(
            "Gemma-4-26B",
            26_000_000_000,
            46,
            5120,
            40,
            16,
            256,
            weight_dtype,
            weight_dtype,
        )
    }

    /// Preconfigured Llama-3-70B model.
    pub fn llama3_70b(weight_dtype: MmaDtype) -> Self {
        Self::new(
            "Llama-3-70B",
            70_000_000_000,
            80,
            8192,
            64,
            8,
            128,
            weight_dtype,
            weight_dtype,
        )
    }

    /// Bytes per element for a given dtype.
    pub fn dtype_bytes(d: MmaDtype) -> f64 {
        match d {
            MmaDtype::Fp16 | MmaDtype::Bf16 => 2.0,
            MmaDtype::Fp8 | MmaDtype::Int8 => 1.0,
            MmaDtype::Fp4 => 0.5,
        }
    }

    /// Total weight memory bytes for the active parameters.
    pub fn weight_bytes(&self) -> u64 {
        (self.active_params as f64 * Self::dtype_bytes(self.weight_dtype)).round() as u64
    }

    /// KV cache bytes per token position across all layers.
    pub fn kv_bytes_per_token(&self) -> u64 {
        let elem = Self::dtype_bytes(self.kv_dtype);
        // 2 for K and V
        (2.0 * self.layers as f64 * self.num_kv_heads as f64 * self.head_dim as f64 * elem).round()
            as u64
    }
}

/// Roofline analysis output for a decode step (TPOT).
#[derive(Clone, Debug)]
pub struct DecodeRoofline {
    pub batch_size: u32,
    pub ctx_len: u32,
    pub weight_bytes: u64,
    pub kv_bytes: u64,
    pub total_bytes: u64,
    pub flops: u64,
    pub arithmetic_intensity: f64,
    pub memory_roof_ms: f64,
    pub compute_roof_ms: f64,
    /// `compute_roof_ms` rests on an estimate when this is [`PeakSource::Estimated`].
    pub compute_source: PeakSource,
    pub roofline_ms: f64,
    pub bound: BoundKind,
}

impl DecodeRoofline {
    /// Calculate achieved memory bandwidth and percent of memory roofline.
    /// Returns `(achieved_gbps, pct_roofline)`.
    pub fn attained_bandwidth(&self, measured_tpot_ms: f64, gpu_bw_gbps: f64) -> (f64, f64) {
        if measured_tpot_ms <= 0.0 {
            return (0.0, 0.0);
        }
        let secs = measured_tpot_ms * 1e-3;
        let achieved_gbps = (self.total_bytes as f64 / secs) / 1e9;
        let pct = if gpu_bw_gbps > 0.0 {
            (achieved_gbps / gpu_bw_gbps) * 100.0
        } else {
            0.0
        };
        (achieved_gbps, pct)
    }

    /// Ratio of measured time to theoretical roofline time.
    pub fn headroom(&self, measured_tpot_ms: f64) -> f64 {
        if self.roofline_ms > 0.0 {
            measured_tpot_ms / self.roofline_ms
        } else {
            0.0
        }
    }
}

/// Roofline analysis output for prefill (TTFT).
#[derive(Clone, Debug)]
pub struct PrefillRoofline {
    pub prompt_tokens: u32,
    pub gemm_flops: u64,
    pub attn_flops: u64,
    pub total_flops: u64,
    pub weight_bytes: u64,
    pub act_bytes: u64,
    pub total_bytes: u64,
    pub arithmetic_intensity: f64,
    pub ridge_point: f64,
    pub memory_roof_ms: f64,
    pub compute_roof_ms: f64,
    /// `compute_roof_ms` rests on an estimate when this is [`PeakSource::Estimated`].
    pub compute_source: PeakSource,
    pub roofline_ms: f64,
    pub bound: BoundKind,
}

impl PrefillRoofline {
    /// Calculate achieved compute throughput (TFLOP/s) and percent of compute roofline.
    /// Returns `(achieved_tflops, pct_roofline)`.
    pub fn attained_compute(&self, measured_ttft_ms: f64, gpu_tflops: f64) -> (f64, f64) {
        if measured_ttft_ms <= 0.0 {
            return (0.0, 0.0);
        }
        let secs = measured_ttft_ms * 1e-3;
        let achieved_tflops = (self.total_flops as f64 / secs) / 1e12;
        let pct = if gpu_tflops > 0.0 {
            (achieved_tflops / gpu_tflops) * 100.0
        } else {
            0.0
        };
        (achieved_tflops, pct)
    }

    /// Ratio of measured time to theoretical roofline time.
    pub fn headroom(&self, measured_ttft_ms: f64) -> f64 {
        if self.roofline_ms > 0.0 {
            measured_ttft_ms / self.roofline_ms
        } else {
            0.0
        }
    }
}

/// Evaluates roofline performance for a specific GPU and model.
pub struct RooflineModel<'a> {
    pub gpu: &'a GpuSpec,
    pub model: ModelSpec,
}

impl<'a> RooflineModel<'a> {
    pub fn new(gpu: &'a GpuSpec, model: ModelSpec) -> Self {
        Self { gpu, model }
    }

    /// Peak theoretical matrix compute in TFLOP/s (dense).
    pub fn compute_peak(&self, dtype: MmaDtype) -> Result<ComputePeak, CeilingError> {
        compute_peak(self.gpu, dtype)
    }

    /// Sustained / bound memory bandwidth in GB/s.
    pub fn memory_bandwidth_gbps(&self) -> f64 {
        self.gpu.mem.bandwidth_for_bound().0
    }

    /// Arithmetic intensity ridge point (FLOP/byte) where compute bound meets memory bound.
    pub fn ridge_point(&self, dtype: MmaDtype) -> Result<f64, CeilingError> {
        let compute = self.compute_peak(dtype)?.tflops * 1e12;
        let bw = self.memory_bandwidth_gbps() * 1e9;
        Ok(if bw > 0.0 { compute / bw } else { 0.0 })
    }

    /// Compute roofline metrics for a decode step.
    pub fn decode(&self, batch_size: u32, ctx_len: u32) -> Result<DecodeRoofline, CeilingError> {
        let peak = self.compute_peak(self.model.weight_dtype)?;
        let weight_bytes = self.model.weight_bytes();
        let kv_bytes = self.model.kv_bytes_per_token() * batch_size as u64 * ctx_len as u64;
        let total_bytes = weight_bytes + kv_bytes;

        // 2 FLOPs per param per token
        let flops = 2 * self.model.active_params * batch_size as u64;
        let arithmetic_intensity = if total_bytes > 0 {
            flops as f64 / total_bytes as f64
        } else {
            0.0
        };

        let bw_bytes_s = self.memory_bandwidth_gbps() * 1e9;
        let memory_roof_ms = if bw_bytes_s > 0.0 {
            (total_bytes as f64 / bw_bytes_s) * 1e3
        } else {
            0.0
        };

        let compute_roof_ms = (flops as f64 / (peak.tflops * 1e12)) * 1e3;

        let roofline_ms = memory_roof_ms.max(compute_roof_ms);
        let bound = if memory_roof_ms >= compute_roof_ms {
            BoundKind::Memory
        } else {
            BoundKind::Compute
        };

        Ok(DecodeRoofline {
            batch_size,
            ctx_len,
            weight_bytes,
            kv_bytes,
            total_bytes,
            flops,
            arithmetic_intensity,
            memory_roof_ms,
            compute_roof_ms,
            compute_source: peak.source,
            roofline_ms,
            bound,
        })
    }

    /// Compute roofline metrics for prefill.
    pub fn prefill(&self, prompt_tokens: u32) -> Result<PrefillRoofline, CeilingError> {
        let peak = self.compute_peak(self.model.weight_dtype)?;
        let gemm_flops = 2 * self.model.active_params * prompt_tokens as u64;
        // Causal attention FLOPs: 4 * layers * heads * head_dim * tokens^2 / 2 = 2 * layers * heads * head_dim * tokens^2
        let attn_flops = 2
            * self.model.layers as u64
            * self.model.num_heads as u64
            * self.model.head_dim as u64
            * (prompt_tokens as u64 * prompt_tokens as u64);
        let total_flops = gemm_flops + attn_flops;

        let weight_bytes = self.model.weight_bytes();
        // Activation movement: ~2 read/write passes through hidden activations
        let act_bytes = (2.0
            * self.model.layers as f64
            * self.model.hidden_size as f64
            * prompt_tokens as f64
            * ModelSpec::dtype_bytes(self.model.weight_dtype))
        .round() as u64;
        let total_bytes = weight_bytes + act_bytes;

        let arithmetic_intensity = if total_bytes > 0 {
            total_flops as f64 / total_bytes as f64
        } else {
            0.0
        };
        let ridge_point = self.ridge_point(self.model.weight_dtype)?;

        let bw_bytes_s = self.memory_bandwidth_gbps() * 1e9;
        let memory_roof_ms = if bw_bytes_s > 0.0 {
            (total_bytes as f64 / bw_bytes_s) * 1e3
        } else {
            0.0
        };

        let compute_roof_ms = (total_flops as f64 / (peak.tflops * 1e12)) * 1e3;

        let roofline_ms = memory_roof_ms.max(compute_roof_ms);
        let bound = if arithmetic_intensity < ridge_point {
            BoundKind::Memory
        } else {
            BoundKind::Compute
        };

        Ok(PrefillRoofline {
            prompt_tokens,
            gemm_flops,
            attn_flops,
            total_flops,
            weight_bytes,
            act_bytes,
            total_bytes,
            arithmetic_intensity,
            ridge_point,
            memory_roof_ms,
            compute_roof_ms,
            compute_source: peak.source,
            roofline_ms,
            bound,
        })
    }
}

/// Dense figures per part, in TFLOP/s: (bf16 and fp16, fp8, int8, fp4). NVIDIA and AMD fp4 on a part
/// without an fp4 multiply is the fp8 rate it decodes to.
fn reported(name: &str) -> Option<(f64, f64, f64, f64)> {
    Some(match name {
        "H100 SXM5" | "H200 SXM" => (989.0, 1979.0, 1979.0, 1979.0),
        // NVIDIA's H100 and H100 NVL datasheets state the sparse figures; these are half.
        "H100 PCIe" => (756.0, 1513.0, 1513.0, 1513.0),
        "H100 NVL" => (835.0, 1670.0, 1670.0, 1670.0),
        "L4" => (121.0, 242.0, 242.0, 242.0),
        "L40S" => (362.0, 733.0, 733.0, 733.0),
        "RTX 4090" => (330.0, 660.0, 660.0, 660.0),
        // bf16 measured, fp32 accumulate (GeForce runs it at half the fp16-accumulate rate).
        "RTX 5090" => (235.0, 1670.0, 1670.0, 3340.0),
        "MI300X" | "MI325X" => (1307.0, 2614.0, 2614.0, 2614.0),
        "MI350X" => (2300.0, 4600.0, 4600.0, 9200.0),
        "MI355X" => (2500.0, 5000.0, 5000.0, 10000.0),
        "R9700" => (191.0, 383.0, 383.0, 383.0),
        _ => return None,
    })
}

/// Peak dense matrix compute of `gpu` at `dtype`, or an error where a Trainium cannot multiply it: a
/// zero would read as free compute.
pub fn compute_peak(gpu: &GpuSpec, dtype: MmaDtype) -> Result<ComputePeak, CeilingError> {
    let unsupported = CeilingError::Unsupported {
        gpu: gpu.name,
        dtype,
    };
    let mut source = PeakSource::Reported;
    let tflops = match (gpu.name, dtype) {
        ("Trainium2", MmaDtype::Fp16 | MmaDtype::Bf16) => 667.0,
        ("Trainium2", MmaDtype::Fp8) => 1299.0,
        ("Trainium3", MmaDtype::Fp16 | MmaDtype::Bf16) => 671.0,
        // Plain FP8. AWS states neither its width nor its rate: this assumes Trainium2's width.
        ("Trainium3", MmaDtype::Fp8) => {
            source = PeakSource::Estimated;
            1258.0
        }
        // MXFP4, and MXFP8 at the same rate.
        ("Trainium3", MmaDtype::Fp4) => 2517.0,
        ("Trainium2" | "Trainium3", _) => return Err(unsupported),
        (name, _) => match reported(name) {
            Some((bf16, fp8, int8, fp4)) => match dtype {
                MmaDtype::Fp16 | MmaDtype::Bf16 => bf16,
                MmaDtype::Fp8 => fp8,
                MmaDtype::Int8 => int8,
                MmaDtype::Fp4 => fp4,
            },
            None => {
                source = PeakSource::Estimated;
                let cores = gpu.sm_count as f64 * gpu.sm.tensor_cores as f64;
                let macs_core = gpu.sm.mma.of(dtype).unwrap_or(256) as f64;
                // 2 FLOPs per MAC
                (cores * macs_core * 2.0 * gpu.clock_boost.0 as f64) / 1e12
            }
        },
    };
    Ok(ComputePeak { tflops, source })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h100() -> &'static GpuSpec {
        hwspec::registry::lookup("H100 SXM5").unwrap()
    }

    fn mi300x() -> &'static GpuSpec {
        hwspec::registry::lookup("MI300X").unwrap()
    }

    #[test]
    fn h100_roofline_sanity() {
        let gpu = h100();
        let model = ModelSpec::gemma4_12b(MmaDtype::Bf16);
        let rf = RooflineModel::new(gpu, model);

        assert_eq!(rf.memory_bandwidth_gbps(), 3352.0);
        assert_eq!(rf.compute_peak(MmaDtype::Bf16).unwrap().tflops, 989.0);
        assert!((rf.ridge_point(MmaDtype::Bf16).unwrap() - (989.0e12 / 3352.0e9)).abs() < 1.0);

        // Single-token decode (B=1, ctx=1024)
        let dec = rf.decode(1, 1024).unwrap();
        assert_eq!(dec.bound, BoundKind::Memory);
        // Weight is 24 GB, 24 GB / 3352 GB/s ≈ 7.16 ms
        assert!((dec.memory_roof_ms - 7.16).abs() < 0.2);
        assert!(dec.roofline_ms > 7.0 && dec.roofline_ms < 7.5);

        // Prefill at 4096 tokens
        let pf = rf.prefill(4096).unwrap();
        assert_eq!(pf.bound, BoundKind::Compute);
        assert!(pf.arithmetic_intensity > rf.ridge_point(MmaDtype::Bf16).unwrap());
        assert!(pf.roofline_ms > 50.0);
    }

    fn trn(name: &str) -> &'static GpuSpec {
        hwspec::registry::lookup(name).unwrap()
    }

    /// AWS's published peaks and hwspec's width x clock describe one array; the page is up to 6% higher.
    #[test]
    fn published_trainium_peaks_agree_with_width_times_clock() {
        for (name, dtype) in [
            ("trn2", MmaDtype::Bf16),
            ("trn2", MmaDtype::Fp8),
            ("trn3", MmaDtype::Bf16),
            ("trn3", MmaDtype::Fp4),
        ] {
            let gpu = trn(name);
            let macs = f64::from(gpu.sm.mma.of(dtype).unwrap() * gpu.sm_count);
            let peak = compute_peak(gpu, dtype).unwrap();
            assert_eq!(peak.source, PeakSource::Reported, "{name} {dtype:?}");
            let ratio = peak.tflops / (2.0 * macs * gpu.clock_boost.0 as f64 / 1e12);
            assert!(
                (0.99..1.07).contains(&ratio),
                "{name} {dtype:?}: {ratio:.3}"
            );
        }
    }

    /// Plain FP8 on Trainium3 has no published rate, and every result built on it says so.
    #[test]
    fn trainium3_fp8_is_labelled_an_estimate() {
        let rf = RooflineModel::new(trn("trn3"), ModelSpec::gemma4_26b(MmaDtype::Fp8));
        assert_eq!(
            rf.prefill(4096).unwrap().compute_source,
            PeakSource::Estimated
        );
        assert_eq!(
            rf.decode(1, 1024).unwrap().compute_source,
            PeakSource::Estimated
        );
        let trn2 = RooflineModel::new(trn("trn2"), ModelSpec::gemma4_26b(MmaDtype::Fp8));
        assert_eq!(
            trn2.prefill(4096).unwrap().compute_source,
            PeakSource::Reported
        );
    }

    #[test]
    fn unsupported_trainium_precisions_are_rejected_not_free() {
        for (name, dtype) in [
            ("trn2", MmaDtype::Int8),
            ("trn2", MmaDtype::Fp4),
            ("trn3", MmaDtype::Int8),
        ] {
            let gpu = trn(name);
            let error = CeilingError::Unsupported {
                gpu: gpu.name,
                dtype,
            };
            assert!(gpu.sm.mma.of(dtype).is_none());
            let rf = RooflineModel::new(gpu, ModelSpec::gemma4_26b(dtype));
            assert_eq!(rf.ridge_point(dtype).unwrap_err(), error);
            assert_eq!(rf.decode(1, 1024).unwrap_err(), error);
            assert_eq!(rf.prefill(4096).unwrap_err(), error);
        }
    }

    #[test]
    fn mi300x_roofline_uses_measured_bandwidth() {
        let gpu = mi300x();
        let model = ModelSpec::gemma4_12b(MmaDtype::Bf16);
        let rf = RooflineModel::new(gpu, model);

        // MI300X measured read bandwidth is ~4091.9 GB/s, not datasheet 5325.0
        assert_eq!(rf.memory_bandwidth_gbps(), 4091.9);
        assert_eq!(rf.compute_peak(MmaDtype::Bf16).unwrap().tflops, 1307.0);

        let dec = rf.decode(1, 1024).unwrap();
        assert_eq!(dec.bound, BoundKind::Memory);
        // 24 GB / 4091.9 GB/s ≈ 5.86 ms
        assert!((dec.roofline_ms - 5.86).abs() < 0.2);
    }

    #[test]
    fn attained_metrics_calculation() {
        let gpu = h100();
        let model = ModelSpec::gemma4_12b(MmaDtype::Bf16);
        let rf = RooflineModel::new(gpu, model);

        let dec = rf.decode(1, 1024).unwrap();
        // Suppose measured TPOT is 10.0 ms
        let (achieved_bw, pct_bw) = dec.attained_bandwidth(10.0, rf.memory_bandwidth_gbps());
        assert!(achieved_bw > 2300.0 && achieved_bw < 2500.0);
        assert!(pct_bw > 70.0 && pct_bw < 75.0);
        assert!((dec.headroom(10.0) - (10.0 / dec.roofline_ms)).abs() < 1e-4);

        let pf = rf.prefill(4096).unwrap();
        // Suppose measured TTFT is 150.0 ms
        let (achieved_tf, pct_tf) =
            pf.attained_compute(150.0, rf.compute_peak(MmaDtype::Bf16).unwrap().tflops);
        assert!(achieved_tf > 600.0 && achieved_tf < 800.0);
        assert!(pct_tf > 60.0 && pct_tf < 80.0);
    }

    fn bf16(name: &str) -> f64 {
        compute_peak(hwspec::registry::lookup(name).unwrap(), MmaDtype::Bf16)
            .unwrap()
            .tflops
    }

    /// Each part has its own peak: an H100 PCIe or NVL is not an SXM5.
    #[test]
    fn peaks_follow_the_part() {
        for (name, tflops) in [
            ("H100 SXM5", 989.0),
            ("H100 PCIe", 756.0),
            ("H100 NVL", 835.0),
            ("RTX 5090", 235.0),
            ("MI325X", 1307.0),
            ("MI350X", 2300.0),
            ("MI355X", 2500.0),
        ] {
            assert_eq!(bf16(name), tflops, "{name}");
        }
    }

    /// A renamed registry entry would silently drop to the estimate.
    #[test]
    fn every_table_row_names_a_registered_part() {
        let names: Vec<_> = hwspec::registry::ALL
            .iter()
            .filter(|g| reported(g.name).is_some())
            .map(|g| g.name)
            .collect();
        assert_eq!(names.len(), 13, "{names:?}");
    }
}
