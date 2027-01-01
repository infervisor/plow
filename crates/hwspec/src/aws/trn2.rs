//! AWS Trainium2: eight NeuronCore-v3 and 96 GiB of HBM (trn2.3xlarge, trn2.48xlarge).

use super::isa;
use crate::spec::{
    Arch, GpuSpec, Interconnect, InterconnectKind, MatrixThroughput, MemKind, MemorySpec, SmSpec,
    Vendor,
};
use crate::units::{Bytes, GBps, Hertz};

const NEURONCORE_V3: SmSpec = SmSpec {
    warp_lanes: isa::PARTITIONS,
    shared_mem: isa::NEURONCORE_V3.sbuf_usable(),
    l1_shared_total: isa::NEURONCORE_V3.sbuf,
    regs_32bit: isa::SEQUENCERS * isa::REGISTERS_PER_SEQUENCER,
    max_threads: 1,
    max_warps: 1,
    max_blocks: 1,
    tensor_cores: 1,
    mma: MatrixThroughput {
        fp16: isa::MatmulMode::Standard.macs_per_clock(),
        bf16: isa::MatmulMode::Standard.macs_per_clock(),
        fp8: Some(isa::MatmulMode::DoubleFp8.macs_per_clock()),
        fp4: None,
        int8: None,
    },
    // PSUM is banked per partition, not a column-allocated `tcgen05` TMEM.
    tmem: Bytes(0),
};

pub const TRAINIUM2: GpuSpec = GpuSpec {
    name: "Trainium2",
    vendor: Vendor::Aws,
    arch: Arch::NeuronCoreV3,
    compute_cap: (3, 0),
    sm_count: 8,
    sm: NEURONCORE_V3,
    dsm: None,
    l2: Bytes(0),
    mem: MemorySpec {
        kind: MemKind::Hbm,
        capacity: Bytes::gib(96),
        // Chip page and instance table (46.4 TB/s over 16 chips). The NKI guide rounds to 3 TB/s.
        bandwidth: GBps(2900.0),
        // `calibrate_neuron.py --chip`, 32 KiB per partition, 8 cores reading at once: 2500 to 2523
        // over 13 chips of a trn2.48xlarge. One core alone reads 433.
        bandwidth_measured: Some(GBps(2510.0)),
        // Four stacks at the 1024-bit HBM stack width; the documentation states no bus width.
        bus_width_bits: 4096,
    },
    copy_engines: 128,
    // The 16-chip torus of one instance. The chip's 1280 GB/s total includes 256 GB/s that only
    // an UltraServer (64 chips) connects.
    interconnect: Some(Interconnect {
        kind: InterconnectKind::NeuronLink,
        per_gpu_bandwidth: GBps(1024.0),
        domain_size: 16,
    }),
    chiplet: None,
    l2_partitioning: None,
    // Tensor Engine clock; the other engines run slower (`isa::EngineSpec::mhz`).
    clock_boost: Hertz::from_mhz(2400),
    soc: None,
};
