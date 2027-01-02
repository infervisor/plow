//! NeuronCore instruction set, in the vocabulary of the Neuron SDK's `nki.isa`: which engine runs
//! each instruction, which operand types the Tensor Engine multiplies and at what rate, and the
//! tile limits. Written from the public documentation (`docs/bringup/isa/trn2.md`, `trn3.md`).

use crate::units::{Bytes, GBps};

/// SBUF and PSUM partitions, and Tensor Engine rows and columns.
pub const PARTITIONS: u32 = 128;
/// Bytes at the start of every SBUF partition that no kernel may allocate (`nl.tile_size`
/// subtracts them from `sbuf_fmax_bytes`).
pub const SBUF_RESERVED_PER_PARTITION: u64 = 16 * 1024 + 8;
/// 32-bit scalar registers private to one engine sequencer.
pub const REGISTERS_PER_SEQUENCER: u32 = 64;
/// Tensor, Vector, Scalar, GpSimd and Sync each fetch and issue their own instruction stream.
pub const SEQUENCERS: u32 = 5;

/// `nki.isa.engine`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    Tensor,
    Vector,
    Scalar,
    GpSimd,
    Dma,
    Sync,
}

/// `nki.language` operand type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    /// `float8_e4m3`: IEEE-style exponent, largest finite value 240.
    Fp8E4m3,
    /// `float8_e4m3fn`: OCP FP8, largest finite value 448.
    Fp8E4m3fn,
    /// `float8_e5m2`.
    Fp8E5m2,
    Bf16,
    Fp16,
    /// `tfloat32`: FP32 exponent, 10-bit mantissa.
    Tf32,
    Fp32,
    /// `float8_e4m3fn_x4`: MXFP8.
    MxFp8E4m3fn,
    /// `float8_e5m2_x4`: MXFP8.
    MxFp8E5m2,
    /// `float4_e2m1fn_x4`: MXFP4.
    MxFp4E2m1fn,
    Int8,
    Int16,
    Int32,
    Uint32,
}

impl Dtype {
    pub fn is_mx(self) -> bool {
        matches!(
            self,
            Dtype::MxFp8E4m3fn | Dtype::MxFp8E5m2 | Dtype::MxFp4E2m1fn
        )
    }

    fn is_fp8(self) -> bool {
        matches!(self, Dtype::Fp8E4m3 | Dtype::Fp8E4m3fn | Dtype::Fp8E5m2)
    }

    fn is_fp32(self) -> bool {
        matches!(self, Dtype::Tf32 | Dtype::Fp32)
    }
}

/// How the Tensor Engine runs one matmul. The mode sets the contraction depth of an instruction
/// and with it the rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatmulMode {
    /// An FP32 operand: a quarter of [`Self::Standard`].
    Fp32,
    /// K = 128.
    Standard,
    /// `perf_mode=double_row`: K = 256, both operands FP8.
    DoubleFp8,
    /// `nc_matmul_mx`: K = 512, one scale per 32 elements along K.
    QuadMx,
}

impl MatmulMode {
    pub const fn max_k(self) -> u32 {
        match self {
            MatmulMode::Fp32 | MatmulMode::Standard => 128,
            MatmulMode::DoubleFp8 => 256,
            MatmulMode::QuadMx => 512,
        }
    }

    /// Peak multiply-accumulates per Tensor Engine clock.
    pub const fn macs_per_clock(self) -> u32 {
        match self {
            MatmulMode::Fp32 => PARTITIONS * PARTITIONS / 4,
            _ => PARTITIONS * self.max_k(),
        }
    }
}

/// Clock and data-path width (elements per clock) of a vector-style engine. `None` where the
/// documentation gives no figure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineSpec {
    pub mhz: u32,
    pub fp8: Option<u32>,
    /// BF16 and FP16.
    pub fp16: Option<u32>,
    /// Every other type.
    pub other: Option<u32>,
}

/// One `nki.isa` instruction and the engines that run it. An empty list means the core does not
/// have the instruction.
#[derive(Clone, Copy, Debug)]
pub struct Instruction {
    pub name: &'static str,
    pub v3: &'static [Engine],
    pub v4: &'static [Engine],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generation {
    V3,
    V4,
}

/// One NeuronCore generation.
#[derive(Clone, Copy, Debug)]
pub struct NeuronIsa {
    pub generation: Generation,
    /// State buffer: operand memory of every engine, [`PARTITIONS`] equal partitions. Kernels get
    /// [`NeuronIsa::sbuf_usable`] of it.
    pub sbuf: Bytes,
    /// Partial-sum buffer: the only Tensor Engine destination. GpSimd cannot reach it.
    pub psum: Bytes,
    pub psum_banks: u32,
    pub tensor_mhz: u32,
    pub vector: EngineSpec,
    pub scalar: EngineSpec,
    pub gpsimd: EngineSpec,
    /// `nc_matmul` and `nc_matmul_mx` operand types.
    pub matmul_operands: &'static [Dtype],
    /// PSUM types a matmul can write. The multiply always accumulates in FP32.
    pub matmul_results: &'static [Dtype],
    /// Largest free dimension of the moving operand with an FP32 result.
    pub moving_fmax: u32,
    /// Compute instructions gather and scatter through an index tile.
    pub tensor_indirection: bool,
    /// `None` where no chip was measured.
    pub hbm: Option<HbmMap>,
}

/// Where HBM sits relative to the cores. Memory belongs to the stack of the core it was allocated
/// for, and a core addresses only the stacks of its own half of the chip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HbmMap {
    pub cores_per_stack: u32,
    pub cores_per_half: u32,
    /// What one stack lets a process allocate.
    pub stack_usable: Bytes,
    /// Per core with every core streaming, from its own stack and from the other stack of its half.
    /// The cores of a stack share the link to the other one, so a core alone gets twice `near`.
    pub own: GBps,
    pub near: GBps,
}

impl HbmMap {
    /// Read bandwidth of `core` from memory allocated for core `home`; `None` if it cannot address it.
    pub fn bandwidth(&self, core: u32, home: u32) -> Option<GBps> {
        if core / self.cores_per_stack == home / self.cores_per_stack {
            Some(self.own)
        } else {
            (core / self.cores_per_half == home / self.cores_per_half).then_some(self.near)
        }
    }
}

impl NeuronIsa {
    /// Largest free dimension of the stationary operand.
    pub const STATIONARY_FMAX: u32 = 128;

    /// SBUF a kernel can allocate: the capacity less every partition's reserved bytes.
    pub const fn sbuf_usable(&self) -> Bytes {
        Bytes(self.sbuf.0 - SBUF_RESERVED_PER_PARTITION * PARTITIONS as u64)
    }

    /// The fastest mode that multiplies `a` by `b`, or `None` where the Tensor Engine rejects the
    /// pair. FP8 beside a 16-bit type is legal and runs at the 16-bit rate.
    pub fn matmul(&self, a: Dtype, b: Dtype) -> Option<MatmulMode> {
        if !self.matmul_operands.contains(&a) || !self.matmul_operands.contains(&b) {
            return None;
        }
        if a.is_mx() || b.is_mx() {
            return (a.is_mx() && b.is_mx()).then_some(MatmulMode::QuadMx);
        }
        if a.is_fp32() || b.is_fp32() {
            return match (a, b) {
                (Dtype::Tf32, Dtype::Tf32) => Some(MatmulMode::Standard),
                _ if a.is_fp32() && b.is_fp32() => Some(MatmulMode::Fp32),
                _ => None,
            };
        }
        // Same bias, but the top exponent is finite in one encoding and inf/NaN in the other.
        if matches!(
            (a, b),
            (Dtype::Fp8E4m3, Dtype::Fp8E4m3fn) | (Dtype::Fp8E4m3fn, Dtype::Fp8E4m3)
        ) {
            return None;
        }
        Some(if a.is_fp8() && b.is_fp8() {
            MatmulMode::DoubleFp8
        } else {
            MatmulMode::Standard
        })
    }

    /// Engines that run the `nki.isa` instruction `name`; empty if this core lacks it.
    pub fn engines(&self, name: &str) -> &'static [Engine] {
        INSTRUCTIONS
            .iter()
            .find(|i| i.name == name)
            .map_or(&[], |i| match self.generation {
                Generation::V3 => i.v3,
                Generation::V4 => i.v4,
            })
    }
}

/// Trainium2.
pub const NEURONCORE_V3: NeuronIsa = NeuronIsa {
    generation: Generation::V3,
    sbuf: Bytes::mib(28),
    psum: Bytes::mib(2),
    psum_banks: 8,
    tensor_mhz: 2400,
    vector: EngineSpec {
        mhz: 960,
        fp8: Some(256),
        fp16: Some(512),
        other: Some(256),
    },
    scalar: EngineSpec {
        mhz: 1200,
        fp8: Some(128),
        fp16: Some(128),
        other: Some(128),
    },
    gpsimd: EngineSpec {
        mhz: 1200,
        fp8: None,
        fp16: None,
        other: None,
    },
    matmul_operands: &[
        Dtype::Fp8E4m3,
        Dtype::Fp8E5m2,
        Dtype::Bf16,
        Dtype::Fp16,
        Dtype::Tf32,
        Dtype::Fp32,
    ],
    matmul_results: &[Dtype::Fp32],
    moving_fmax: 512,
    tensor_indirection: false,
    // All 64 reader and owner pairs on one chip, then all 8 cores at once (docs/bringup/isa/trn2.md §1).
    hbm: Some(HbmMap {
        cores_per_stack: 2,
        cores_per_half: 4,
        stack_usable: Bytes::mib(23 * 1024 + 512),
        own: GBps(352.0),
        near: GBps(108.0),
    }),
};

/// Trainium3.
pub const NEURONCORE_V4: NeuronIsa = NeuronIsa {
    generation: Generation::V4,
    sbuf: Bytes::mib(32),
    psum: Bytes::mib(2),
    psum_banks: 8,
    tensor_mhz: 2400,
    vector: EngineSpec {
        mhz: 1200,
        fp8: Some(512),
        fp16: Some(512),
        other: Some(256),
    },
    scalar: EngineSpec {
        mhz: 1200,
        fp8: Some(256),
        fp16: Some(256),
        other: Some(128),
    },
    gpsimd: EngineSpec {
        mhz: 1200,
        fp8: Some(128),
        fp16: Some(128),
        other: Some(128),
    },
    matmul_operands: &[
        Dtype::Fp8E4m3,
        Dtype::Fp8E4m3fn,
        Dtype::Fp8E5m2,
        Dtype::Bf16,
        Dtype::Fp16,
        Dtype::Tf32,
        Dtype::Fp32,
        Dtype::MxFp8E4m3fn,
        Dtype::MxFp8E5m2,
        Dtype::MxFp4E2m1fn,
    ],
    matmul_results: &[Dtype::Fp32, Dtype::Bf16],
    moving_fmax: 4096,
    tensor_indirection: true,
    hbm: None,
};

const TENSOR: &[Engine] = &[Engine::Tensor];
const VECTOR: &[Engine] = &[Engine::Vector];
const SCALAR: &[Engine] = &[Engine::Scalar];
const GPSIMD: &[Engine] = &[Engine::GpSimd];
const DMA: &[Engine] = &[Engine::Dma];
const SCALAR_GPSIMD: &[Engine] = &[Engine::Scalar, Engine::GpSimd];
const VECTOR_GPSIMD: &[Engine] = &[Engine::Vector, Engine::GpSimd];
const VECTOR_SCALAR_GPSIMD: &[Engine] = &[Engine::Vector, Engine::Scalar, Engine::GpSimd];
const ANY_SEQUENCER: &[Engine] = &[
    Engine::Tensor,
    Engine::Vector,
    Engine::Scalar,
    Engine::GpSimd,
    Engine::Sync,
];

const fn both(name: &'static str, engines: &'static [Engine]) -> Instruction {
    Instruction {
        name,
        v3: engines,
        v4: engines,
    }
}

const fn v4(name: &'static str, engines: &'static [Engine]) -> Instruction {
    Instruction {
        name,
        v3: &[],
        v4: engines,
    }
}

/// The compute, data-movement and synchronization instructions of `nki.isa`. Its scalar-register
/// helpers (`register_*`, `scalar_*`) run on whichever sequencer uses the value and are not listed.
pub const INSTRUCTIONS: &[Instruction] = &[
    both("nc_matmul", TENSOR),
    v4("nc_matmul_mx", TENSOR),
    both("nc_transpose", &[Engine::Tensor, Engine::Vector]),
    both("activation", SCALAR_GPSIMD),
    both("activation_reduce", SCALAR),
    v4("activate2", SCALAR_GPSIMD),
    both("tensor_copy", VECTOR_SCALAR_GPSIMD),
    both("tensor_scalar", VECTOR_SCALAR_GPSIMD),
    both("tensor_tensor", VECTOR_GPSIMD),
    both("tensor_reduce", VECTOR_GPSIMD),
    both("memset", VECTOR_GPSIMD),
    both("rng", VECTOR_GPSIMD),
    both("tensor_scalar_reduce", VECTOR),
    both("tensor_scalar_cumulative", VECTOR),
    both("tensor_tensor_scan", VECTOR),
    both("scalar_tensor_tensor", VECTOR),
    both("tensor_copy_predicated", VECTOR),
    both("range_select", VECTOR),
    both("select_reduce", VECTOR),
    both("reciprocal", VECTOR),
    both("max8", VECTOR),
    both("nc_find_index8", VECTOR),
    both("nc_match_replace8", VECTOR),
    both("nc_stream_shuffle", VECTOR),
    both("bn_stats", VECTOR),
    both("bn_aggr", VECTOR),
    both("dropout", VECTOR),
    both("set_rng_seed", VECTOR),
    // Compiler target `trn3` only: `trn3pre` silicon lacks it.
    v4("exponential", VECTOR),
    v4("quantize_mx", VECTOR),
    v4("rand2", VECTOR),
    both("tensor_partition_reduce", GPSIMD),
    both("iota", GPSIMD),
    both("affine_select", GPSIMD),
    both("local_gather", GPSIMD),
    both("nc_n_gather", GPSIMD),
    both("sequence_bounds", GPSIMD),
    both("nonzero_with_count", GPSIMD),
    both("topk", GPSIMD),
    Instruction {
        name: "rand_set_state",
        v3: GPSIMD,
        v4: VECTOR_GPSIMD,
    },
    Instruction {
        name: "rand_get_state",
        v3: GPSIMD,
        v4: VECTOR_GPSIMD,
    },
    both("dma_copy", DMA),
    both("dma_transpose", DMA),
    both("dma_compute", DMA),
    both("sendrecv", DMA),
    both("sendrecv_compute", DMA),
    both("core_barrier", ANY_SEQUENCER),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{registry, IsaLevel};

    fn tflops(isa: &NeuronIsa, mode: MatmulMode) -> f64 {
        2.0 * f64::from(mode.macs_per_clock()) * f64::from(isa.tensor_mhz) * 1e6 / 1e12
    }

    #[test]
    fn a_core_addresses_only_its_half_of_the_hbm() {
        let map = NEURONCORE_V3.hbm.unwrap();
        for core in 0..8 {
            let rates: Vec<_> = (0..8).map(|home| map.bandwidth(core, home)).collect();
            assert_eq!(rates.iter().filter(|r| **r == Some(map.own)).count(), 2);
            assert_eq!(rates.iter().filter(|r| **r == Some(map.near)).count(), 2);
            assert_eq!(rates.iter().filter(|r| r.is_none()).count(), 4);
            assert_eq!(rates[core as usize], Some(map.own));
        }
    }

    /// Width and clock must give the per-core TFLOPS the same documentation states.
    #[test]
    fn matmul_rates_reproduce_the_documented_tflops() {
        for isa in [&NEURONCORE_V3, &NEURONCORE_V4] {
            for (mode, want) in [
                (MatmulMode::Fp32, 20.0),
                (MatmulMode::Standard, 79.0),
                (MatmulMode::DoubleFp8, 158.0),
                (MatmulMode::QuadMx, 315.0),
            ] {
                let got = tflops(isa, mode);
                assert!(
                    (got / want - 1.0).abs() < 0.02,
                    "{mode:?}: {got:.1} vs {want}"
                );
            }
        }
    }

    #[test]
    fn only_trainium3_multiplies_ocp_fp8_and_mx() {
        use Dtype::*;
        let (v3, v4) = (&NEURONCORE_V3, &NEURONCORE_V4);
        assert_eq!(v3.matmul(Fp8E4m3, Fp8E4m3), Some(MatmulMode::DoubleFp8));
        assert_eq!(v3.matmul(Fp8E4m3, Fp8E5m2), Some(MatmulMode::DoubleFp8));
        assert_eq!(v3.matmul(Fp8E4m3fn, Fp8E4m3fn), None);
        assert_eq!(v4.matmul(Fp8E4m3fn, Fp8E4m3fn), Some(MatmulMode::DoubleFp8));
        assert_eq!(v4.matmul(Fp8E4m3, Fp8E4m3fn), None);
        assert_eq!(v3.matmul(MxFp8E4m3fn, MxFp8E4m3fn), None);
        assert_eq!(
            v4.matmul(MxFp8E4m3fn, MxFp4E2m1fn),
            Some(MatmulMode::QuadMx)
        );
        assert_eq!(v4.matmul(MxFp8E4m3fn, Bf16), None);
    }

    #[test]
    fn mixed_precision_matmuls_follow_the_slower_operand() {
        use Dtype::*;
        for isa in [&NEURONCORE_V3, &NEURONCORE_V4] {
            assert_eq!(isa.matmul(Fp8E4m3, Bf16), Some(MatmulMode::Standard));
            assert_eq!(isa.matmul(Tf32, Tf32), Some(MatmulMode::Standard));
            assert_eq!(isa.matmul(Tf32, Fp32), Some(MatmulMode::Fp32));
            assert_eq!(isa.matmul(Bf16, Fp32), None);
            assert_eq!(isa.matmul(Int8, Int8), None);
        }
    }

    #[test]
    fn instructions_added_in_v4_are_absent_from_v3() {
        for name in [
            "nc_matmul_mx",
            "activate2",
            "exponential",
            "quantize_mx",
            "rand2",
        ] {
            assert!(NEURONCORE_V3.engines(name).is_empty(), "{name}");
            assert!(!NEURONCORE_V4.engines(name).is_empty(), "{name}");
        }
        assert_eq!(NEURONCORE_V3.engines("nc_matmul"), TENSOR);
        assert!(NEURONCORE_V4.engines("wgmma").is_empty());
        for (n, i) in INSTRUCTIONS.iter().enumerate() {
            assert!(!i.v4.is_empty(), "{}", i.name);
            assert!(!INSTRUCTIONS[..n].iter().any(|j| j.name == i.name));
        }
    }

    /// `nl.tile_size.sbuf_fmax_bytes` of NKI 0.8.1, per partition.
    #[test]
    fn usable_sbuf_matches_the_sdk_tile_limit() {
        for (isa, per_partition) in [(&NEURONCORE_V3, 212_984), (&NEURONCORE_V4, 245_752)] {
            assert_eq!(isa.sbuf_usable().0, per_partition * u64::from(PARTITIONS));
        }
    }

    /// One PSUM bank holds `moving_fmax` FP32 results per partition on v3; v4 spans all of them.
    #[test]
    fn moving_fmax_is_the_psum_geometry() {
        for (isa, banks) in [(&NEURONCORE_V3, 1), (&NEURONCORE_V4, 8)] {
            let per_bank = isa.psum.0 / u64::from(PARTITIONS * isa.psum_banks) / 4;
            assert_eq!(u64::from(isa.moving_fmax), per_bank * banks);
        }
    }

    #[test]
    fn only_trainium_levels_have_a_neuron_isa() {
        for spec in registry::ALL {
            let isa = IsaLevel::from_spec(spec).unwrap();
            assert_eq!(
                isa.neuron().is_some(),
                spec.vendor == crate::Vendor::Aws,
                "{}",
                spec.name
            );
        }
    }
}
