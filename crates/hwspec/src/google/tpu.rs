//! TPU v6e (Trillium), one chip. Capacity and bandwidth are the published per-chip figures; the
//! usable capacity the runtime reports is lower (`docs/bringup/isa/tpu-v6e.md`).

use crate::spec::{Arch, GpuSpec, MatrixThroughput, MemKind, MemorySpec, SmSpec, Vendor};
use crate::units::{Bytes, GBps, Hertz};

/// Per-cycle matrix-unit rates are not published: these are the model's bf16 anchor, and compute
/// ceilings for this part are measured. 8-bit float operands are converted in-program.
const V6E_MXU: MatrixThroughput = MatrixThroughput {
    fp16: 256,
    bf16: 256,
    fp8: None,
    fp4: None,
    int8: Some(256),
};

const V6E_CORE: SmSpec = SmSpec {
    warp_lanes: 1,
    shared_mem: Bytes(0),
    l1_shared_total: Bytes(0),
    regs_32bit: 0,
    max_threads: 1,
    max_warps: 1,
    max_blocks: 1,
    tensor_cores: 1,
    mma: V6E_MXU,
    tmem: Bytes(0),
};

pub const TPU_V6E: GpuSpec = GpuSpec {
    name: "TPU v6e",
    vendor: Vendor::Google,
    arch: Arch::TpuV6e,
    compute_cap: (6, 0),
    sm_count: 1,
    sm: V6E_CORE,
    dsm: None,
    l2: Bytes(0),
    mem: MemorySpec {
        kind: MemKind::Hbm3,
        capacity: Bytes::gib(32),
        bandwidth: GBps(1638.0),
        bandwidth_measured: None,
        bus_width_bits: 0,
    },
    copy_engines: 1,
    interconnect: None,
    chiplet: None,
    l2_partitioning: None,
    clock_boost: Hertz::from_mhz(0),
    soc: None,
};
