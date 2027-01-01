//! Matrix-engine instruction shapes per architecture.
//!
//! These are the hardware MMA tiles the tensor cores / MFMA units accept; the
//! tile-shape candidates ([`crate::tile`]) are built up from them.

use hwspec::aws::isa::{NEURONCORE_V3, NEURONCORE_V4};
use hwspec::Arch;

/// One matrix-multiply-accumulate instruction shape `C[m,n] += A[m,k]·B[k,n]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MmaShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

/// Ada Lovelace `mma.sync` family (bf16/f16): m16n8k16 (like Ampere).
/// The hardware issues these in pairs to fill a warp, so tile candidates scale
/// by multiples of 16×8.
const ADA: [MmaShape; 3] = [
    MmaShape { m: 16, n: 8, k: 16 },
    MmaShape {
        m: 16,
        n: 16,
        k: 16,
    },
    MmaShape {
        m: 16,
        n: 32,
        k: 16,
    },
];

/// Hopper `wgmma.m64.nN.k16` family (bf16/f16 operands).
const HOPPER: [MmaShape; 5] = [
    MmaShape {
        m: 64,
        n: 16,
        k: 16,
    },
    MmaShape {
        m: 64,
        n: 32,
        k: 16,
    },
    MmaShape {
        m: 64,
        n: 64,
        k: 16,
    },
    MmaShape {
        m: 64,
        n: 128,
        k: 16,
    },
    MmaShape {
        m: 64,
        n: 256,
        k: 16,
    },
];

/// Blackwell `wgmma` family (same shapes as Hopper; 5th-gen tensor cores with
/// higher throughput but identical instruction interface for bf16/f16).
const BLACKWELL: [MmaShape; 5] = [
    MmaShape {
        m: 64,
        n: 16,
        k: 16,
    },
    MmaShape {
        m: 64,
        n: 32,
        k: 16,
    },
    MmaShape {
        m: 64,
        n: 64,
        k: 16,
    },
    MmaShape {
        m: 64,
        n: 128,
        k: 16,
    },
    MmaShape {
        m: 64,
        n: 256,
        k: 16,
    },
];

/// CDNA3 (MI300) MFMA shapes (bf16).
const CDNA3: [MmaShape; 2] = [
    MmaShape {
        m: 16,
        n: 16,
        k: 16,
    },
    MmaShape { m: 32, n: 32, k: 8 },
];

/// CDNA4 (MI350, gfx950) MFMA shapes (bf16): `v_mfma_f32_16x16x32_bf16` and
/// `v_mfma_f32_32x32x16_bf16`. Both double the contraction depth of their CDNA3
/// counterparts, which is where the generation's bf16 rate increase comes from.
///
/// NOTE (known modelling gap): unlike
/// Hopper/Blackwell `wgmma` — where a *single instruction* spans n up to 256 —
/// an MFMA is wave-scoped and tops out at n=32. A CDNA workgroup reaches a wide
/// macro-tile by *repeating* MFMAs across N, not by issuing a wider one. So
/// `max_n`/`bn_opts` in [`crate::tile`] must not be read as "the widest legal
/// BN" on CDNA — doing so pins BN to {16, 32} and yields tiles ~8× too skinny.
/// The hand-written gfx950 kernels choose their own macro-tiles (BN=128/256);
/// this list exists for `mma_k` (contraction granularity = 32) and cost lookup.
const CDNA4: [MmaShape; 2] = [
    MmaShape {
        m: 16,
        n: 16,
        k: 32,
    },
    MmaShape {
        m: 32,
        n: 32,
        k: 16,
    },
];

/// RDNA4 (gfx1201) WMMA shape (bf16): `v_wmma_f32_16x16x16_bf16`.
const RDNA4: [MmaShape; 1] = [MmaShape {
    m: 16,
    n: 16,
    k: 16,
}];

/// Apple `simdgroup_matrix`: one cooperative 8x8x8 fp16/bf16 tile per simdgroup; the only
/// matrix shape the ISA offers, so every tile is a multiple of 8 on each axis.
const APPLE: &[MmaShape] = &[MmaShape { m: 8, n: 8, k: 8 }];

/// AMX `TDPBF16PS`: a 16x16 fp32 accumulator tile from 16x32 / 32x16 bf16 operand tiles.
const AMX: &[MmaShape] = &[MmaShape {
    m: 16,
    n: 16,
    k: 32,
}];

/// NeuronCore `nc_matmul` (bf16/f16): a stationary tile of 128 columns against a moving tile.
const fn nc_matmul(n: u32) -> MmaShape {
    MmaShape { m: 128, n, k: 128 }
}

/// Trainium2: results stay in one PSUM bank.
const NEURONCORE3: &[MmaShape] = &[nc_matmul(NEURONCORE_V3.moving_fmax)];

/// Trainium3: fp32 results may span all eight banks (bf16 ones reach 8192, which this model does not
/// price). Any N up to the limit is legal; these are whole numbers of banks.
const NEURONCORE4: &[MmaShape] = &[
    nc_matmul(512),
    nc_matmul(1024),
    nc_matmul(2048),
    nc_matmul(NEURONCORE_V4.moving_fmax),
];

pub fn shapes_for(arch: Arch) -> &'static [MmaShape] {
    match arch {
        Arch::AppleM3 | Arch::AppleM4 => APPLE,
        Arch::GraniteRapids => AMX,
        Arch::NeuronCoreV3 => NEURONCORE3,
        Arch::NeuronCoreV4 => NEURONCORE4,
        Arch::AdaLovelace => &ADA,
        Arch::Hopper => &HOPPER,
        Arch::Blackwell => &BLACKWELL,
        Arch::CdnaV3 => &CDNA3,
        Arch::CdnaV4 => &CDNA4,
        Arch::RdnaV4 => &RDNA4,
    }
}

/// Smallest MMA `m` (the minimum useful tile-row granularity).
pub fn mma_m(arch: Arch) -> i64 {
    shapes_for(arch).iter().map(|s| s.m).min().unwrap_or(16) as i64
}

/// MMA `k` (contraction granularity); the family shares one `k`.
pub fn mma_k(arch: Arch) -> i64 {
    shapes_for(arch).iter().map(|s| s.k).max().unwrap_or(16) as i64
}

/// Largest MMA `n`.
pub fn max_n(arch: Arch) -> i64 {
    shapes_for(arch).iter().map(|s| s.n).max().unwrap_or(64) as i64
}

/// Tile widths worth enumerating: the wide half of the MMA-n family. Trainium3 keeps every width,
/// since a matmul's time and PSUM footprint both grow with N.
pub fn n_options(arch: Arch) -> Vec<i64> {
    let floor = match arch {
        Arch::NeuronCoreV4 => 0,
        _ => max_n(arch) / 2,
    };
    shapes_for(arch)
        .iter()
        .map(|s| s.n as i64)
        .filter(|&n| n >= floor)
        .collect()
}

/// Unit in which N is split across devices: the widest MMA, except on Trainium3, where that is a
/// limit and one PSUM bank is the natural step.
pub fn n_granularity(arch: Arch) -> i64 {
    match arch {
        Arch::NeuronCoreV4 => i64::from(NEURONCORE_V3.moving_fmax),
        _ => max_n(arch),
    }
}

/// Whether `rows` x `cols` fp32 results fit the NeuronCore's PSUM, the only matmul destination.
/// Always true elsewhere: registers and TMEM are checked where they are modelled.
pub fn accumulator_fits(arch: Arch, rows: i64, cols: i64) -> bool {
    let psum = match arch {
        Arch::NeuronCoreV3 => NEURONCORE_V3.psum.0,
        Arch::NeuronCoreV4 => NEURONCORE_V4.psum.0,
        _ => return true,
    };
    (rows * cols) as u64 * 4 <= psum
}
