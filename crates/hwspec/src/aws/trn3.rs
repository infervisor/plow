//! AWS Trainium3: eight NeuronCore-v4 and 144 GiB of HBM (Trn3 UltraServers).

use super::isa;
use crate::spec::{
    Arch, GpuSpec, Interconnect, InterconnectKind, MatrixThroughput, MemKind, MemorySpec, SmSpec,
    Vendor,
};
use crate::units::{Bytes, GBps, Hertz};

const NEURONCORE_V4: SmSpec = SmSpec {
    warp_lanes: isa::PARTITIONS,
    shared_mem: isa::NEURONCORE_V4.sbuf_usable(),
    l1_shared_total: isa::NEURONCORE_V4.sbuf,
    regs_32bit: isa::SEQUENCERS * isa::REGISTERS_PER_SEQUENCER,
    max_threads: 1,
    max_warps: 1,
    max_blocks: 1,
    tensor_cores: 1,
    mma: MatrixThroughput {
        fp16: isa::MatmulMode::Standard.macs_per_clock(),
        bf16: isa::MatmulMode::Standard.macs_per_clock(),
        // Plain FP8. MXFP8 is twice this (`isa::MatmulMode::QuadMx`).
        fp8: Some(isa::MatmulMode::DoubleFp8.macs_per_clock()),
        // FP4 exists only as MXFP4.
        fp4: Some(isa::MatmulMode::QuadMx.macs_per_clock()),
        int8: None,
    },
    tmem: Bytes(0),
};

pub const TRAINIUM3: GpuSpec = GpuSpec {
    name: "Trainium3",
    vendor: Vendor::Aws,
    arch: Arch::NeuronCoreV4,
    compute_cap: (4, 0),
    sm_count: 8,
    sm: NEURONCORE_V4,
    dsm: None,
    l2: Bytes(0),
    mem: MemorySpec {
        kind: MemKind::Hbm,
        capacity: Bytes::gib(144),
        // Chip page and UltraServer table (313.6 TB/s over 64 chips). The NKI guide says 4.7 TB/s.
        bandwidth: GBps(4900.0),
        bandwidth_measured: None,
        // Four stacks at the 1024-bit HBM stack width; the documentation states no bus width.
        bus_width_bits: 4096,
    },
    copy_engines: 128,
    // Gen1 UltraServer, both directions, summed over three tiers: 1024 to the paired chip, 1024
    // through the 32-chip rack switch, 512 to the peer rack. Gen2 connects 144 chips at the same
    // total (1024 + 1280 + 256).
    interconnect: Some(Interconnect {
        kind: InterconnectKind::NeuronLink,
        per_gpu_bandwidth: GBps(2560.0),
        domain_size: 64,
    }),
    chiplet: None,
    l2_partitioning: None,
    clock_boost: Hertz::from_mhz(2400),
    soc: None,
};
