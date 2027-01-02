//! GEMM for a NeuronCore: weights stationary, activations moving.
//!
//! Features stay on the partition axis from `x` to `y`, so chained projections need no transpose
//! and a per-output-channel weight scale is one multiply while the result leaves PSUM.

use hwspec::aws::isa::{Dtype, MatmulMode, NeuronIsa, PARTITIONS};
use hwspec::IsaLevel;
use plow_asset::tile_program::{bytes_of, Inst, Io, Op, Space, Tensor, Tile, TileProgram, VERSION};

/// Weight tiles per DMA and DMAs in flight. A load has a fixed cost near 0.7 us, so single tiles do not
/// keep up with the Tensor Engine (docs/bringup/isa/trn2.md §4).
const LOAD_TILES: u32 = 4;
const LOADS: u32 = 3;
/// PSUM banks in turn, so a result drains while the next accumulates.
const RESULTS: u32 = 4;

#[derive(Clone, Copy, Debug)]
pub struct GemmSpec {
    pub in_features: u32,
    pub out_features: u32,
    /// Tokens, at most one full moving tile.
    pub rows: u32,
    pub weight: Dtype,
    pub act: Dtype,
}

/// Inputs `x [128, I, rows]` and `w [J, 128, I, 128]` (`I`, `J` = features / 128, rounded up), plus
/// `s [128, J]` for an FP8 weight; output `y [128, J, rows]` BF16, laid out like `x`. Padding features
/// are zero.
pub fn lower(level: IsaLevel, spec: &GemmSpec) -> Result<TileProgram, String> {
    let isa = level
        .neuron()
        .ok_or_else(|| format!("{} is not a NeuronCore", level.arch_flag()))?;
    let mode = isa
        .matmul(spec.weight, spec.act)
        .ok_or_else(|| format!("{:?} x {:?} has no matmul", spec.weight, spec.act))?;
    if spec.rows == 0 || spec.rows > isa.moving_fmax {
        return Err(format!("rows {} not in 1..={}", spec.rows, isa.moving_fmax));
    }
    if spec.in_features == 0 || spec.out_features == 0 {
        return Err("empty projection".into());
    }
    let double_row = mode == MatmulMode::DoubleFp8;
    let k_step = mode.max_k() / PARTITIONS;
    let k_blocks = spec
        .in_features
        .div_ceil(PARTITIONS)
        .next_multiple_of(k_step);
    let out_blocks = spec.out_features.div_ceil(PARTITIONS);
    let scaled = bytes_of(spec.weight) == 1;

    let mut tensors = vec![
        tensor("x", spec.act, &[PARTITIONS, k_blocks, spec.rows], Io::In),
        tensor(
            "w",
            spec.weight,
            &[out_blocks, PARTITIONS, k_blocks, PARTITIONS],
            Io::In,
        ),
    ];
    if scaled {
        tensors.push(tensor("s", Dtype::Fp32, &[PARTITIONS, out_blocks], Io::In));
    }
    let y = tensors.len() as u16;
    tensors.push(tensor(
        "y",
        Dtype::Bf16,
        &[PARTITIONS, out_blocks, spec.rows],
        Io::Out,
    ));

    let mut tiles = Placer::new(isa);
    let x = tiles.sbuf("x", spec.act, &[PARTITIONS, k_blocks, spec.rows]);
    let s = scaled.then(|| tiles.sbuf("s", Dtype::Fp32, &[PARTITIONS, out_blocks]));
    let load_tiles = LOAD_TILES.min(out_blocks);
    let chunks = out_blocks.div_ceil(load_tiles);
    let w: Vec<u16> = (0..LOADS.min(chunks))
        .map(|b| {
            let shape = [PARTITIONS, load_tiles, k_blocks, PARTITIONS];
            tiles.sbuf(&format!("w{b}"), spec.weight, &shape)
        })
        .collect();
    let out = tiles.sbuf("y", Dtype::Bf16, &[PARTITIONS, out_blocks, spec.rows]);
    let psum: Vec<u16> = (0..RESULTS.min(out_blocks))
        .map(|b| tiles.psum_bank(b, &[PARTITIONS, spec.rows]))
        .collect();

    let load_w = |c: u32| Inst::LoadBlocks {
        tile: w[c as usize % w.len()],
        tensor: 1,
        first: c * load_tiles,
        blocks: load_tiles.min(out_blocks - c * load_tiles),
    };
    let mut insts = vec![Inst::Load {
        tile: x,
        tensor: 0,
        at: vec![],
    }];
    if let Some(s) = s {
        insts.push(Inst::Load {
            tile: s,
            tensor: 2,
            at: vec![],
        });
    }
    insts.extend((0..w.len() as u32).map(load_w));
    for j in 0..out_blocks {
        let (c, block) = (j / load_tiles, j % load_tiles);
        let p = psum[j as usize % psum.len()];
        for k in (0..k_blocks).step_by(k_step as usize) {
            insts.push(Inst::Matmul {
                psum: p,
                stationary: w[c as usize % w.len()],
                block,
                moving: x,
                k,
                double_row,
                accumulate: k > 0,
            });
        }
        insts.push(Inst::Evict {
            tile: out,
            block: j,
            psum: p,
            scale: s.map(|s| (s, j)),
        });
        let next = c + w.len() as u32;
        if block + 1 == load_tiles && next < chunks {
            insts.push(load_w(next));
        }
    }
    insts.push(Inst::Store {
        tensor: y,
        at: vec![],
        tile: out,
    });
    let program = TileProgram {
        version: VERSION,
        name: format!(
            "gemm_{}x{}_r{}_{:?}_{:?}",
            spec.in_features, spec.out_features, spec.rows, spec.weight, spec.act
        )
        .to_lowercase(),
        target: level.arch_flag().into(),
        core: 0,
        op: Op::Gemm,
        tensors,
        tiles: tiles.tiles,
        insts,
    };
    program.check(isa)?;
    Ok(program)
}

fn tensor(name: &str, dtype: Dtype, shape: &[u32], io: Io) -> Tensor {
    Tensor {
        name: name.into(),
        dtype,
        shape: shape.to_vec(),
        io,
        home: 0,
    }
}

/// Bump placement. [`TileProgram::check`] rejects an overflow.
struct Placer {
    tiles: Vec<Tile>,
    sbuf_next: u32,
    psum_bank: u32,
}

impl Placer {
    /// A DMA start and a Tensor Engine operand both want the widest access the ports have.
    const ALIGN: u32 = 64;

    fn new(isa: &NeuronIsa) -> Self {
        Self {
            tiles: Vec::new(),
            sbuf_next: 0,
            psum_bank: (isa.psum.0 / u64::from(PARTITIONS * isa.psum_banks)) as u32,
        }
    }

    fn push(&mut self, name: &str, space: Space, dtype: Dtype, shape: &[u32], addr: u32) -> u16 {
        self.tiles.push(Tile {
            name: name.into(),
            space,
            dtype,
            shape: shape.to_vec(),
            addr,
        });
        (self.tiles.len() - 1) as u16
    }

    fn sbuf(&mut self, name: &str, dtype: Dtype, shape: &[u32]) -> u16 {
        let id = self.push(name, Space::Sbuf, dtype, shape, self.sbuf_next);
        let bytes = self.tiles[usize::from(id)].bytes_per_partition() as u32;
        self.sbuf_next += bytes.next_multiple_of(Self::ALIGN);
        id
    }

    fn psum_bank(&mut self, bank: u32, shape: &[u32]) -> u16 {
        let name = format!("p{bank}");
        self.push(
            &name,
            Space::Psum,
            Dtype::Fp32,
            shape,
            bank * self.psum_bank,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gemma_mlp(weight: Dtype, act: Dtype) -> GemmSpec {
        GemmSpec {
            in_features: 2816,
            out_features: 2112,
            rows: 512,
            weight,
            act,
        }
    }

    fn matmuls(p: &TileProgram) -> usize {
        p.insts
            .iter()
            .filter(|i| matches!(i, Inst::Matmul { .. }))
            .count()
    }

    #[test]
    fn a_full_tile_gemm_issues_only_the_matmuls_its_shape_needs() {
        let bf16 = lower(IsaLevel::Trn2, &gemma_mlp(Dtype::Bf16, Dtype::Bf16)).unwrap();
        assert_eq!(matmuls(&bf16), 22 * 17);
        let isa = IsaLevel::Trn2.neuron().unwrap();
        assert_eq!(bf16.floor(isa).unwrap().tensor_clocks, 22 * 17 * 512);
        let fp8 = lower(IsaLevel::Trn2, &gemma_mlp(Dtype::Fp8E4m3, Dtype::Fp8E4m3)).unwrap();
        assert_eq!(matmuls(&fp8), 11 * 17);
    }

    #[test]
    fn an_odd_contraction_is_padded_to_the_double_row_pair() {
        let spec = GemmSpec {
            in_features: 2112,
            ..gemma_mlp(Dtype::Fp8E4m3, Dtype::Fp8E4m3)
        };
        let p = lower(IsaLevel::Trn2, &spec).unwrap();
        assert_eq!(p.tensors[1].shape, [17, 128, 18, 128]);
    }

    #[test]
    fn only_fp8_weights_carry_a_scale() {
        let inputs = |w, a| {
            let p = lower(IsaLevel::Trn2, &gemma_mlp(w, a)).unwrap();
            p.tensors.iter().filter(|t| t.io == Io::In).count()
        };
        assert_eq!(inputs(Dtype::Bf16, Dtype::Bf16), 2);
        assert_eq!(inputs(Dtype::Fp8E4m3, Dtype::Bf16), 3);
    }

    #[test]
    fn the_checkpoint_fp8_encoding_is_refused_on_trn2() {
        let spec = gemma_mlp(Dtype::Fp8E4m3fn, Dtype::Bf16);
        assert!(lower(IsaLevel::Trn2, &spec).is_err());
        assert!(lower(IsaLevel::Sm90a, &gemma_mlp(Dtype::Bf16, Dtype::Bf16)).is_err());
    }

    #[test]
    fn a_program_that_does_not_fit_on_chip_is_an_error() {
        let spec = GemmSpec {
            in_features: 65536,
            ..gemma_mlp(Dtype::Bf16, Dtype::Bf16)
        };
        assert!(lower(IsaLevel::Trn2, &spec).is_err());
    }

    /// 212,984 bytes: neuronx-cc 2.29 accepts a pinned tile up to here and rejects one past it.
    #[test]
    fn tiles_may_fill_only_the_usable_sbuf() {
        let isa = IsaLevel::Trn2.neuron().unwrap();
        let mut p = lower(IsaLevel::Trn2, &gemma_mlp(Dtype::Bf16, Dtype::Bf16)).unwrap();
        let last = p
            .tiles
            .iter()
            .rposition(|t| t.space == Space::Sbuf)
            .unwrap();
        let bytes = p.tiles[last].bytes_per_partition() as u32;
        p.tiles[last].addr = (212_984 - bytes) / 64 * 64;
        p.check(isa).unwrap();
        p.tiles[last].addr += 64;
        assert!(p.check(isa).is_err());
    }

    #[test]
    fn check_rejects_overlap_and_reads_before_writes() {
        let isa = IsaLevel::Trn2.neuron().unwrap();
        let good = lower(IsaLevel::Trn2, &gemma_mlp(Dtype::Fp8E4m3, Dtype::Bf16)).unwrap();
        let mut overlap = good.clone();
        overlap.tiles[2].addr = overlap.tiles[0].addr;
        assert!(overlap.check(isa).unwrap_err().contains("overlaps"));
        let mut early = good.clone();
        early.insts.remove(0);
        assert!(early.check(isa).unwrap_err().contains("before a write"));
        let mut stale = good;
        if let Some(Inst::Matmul { accumulate, .. }) = stale
            .insts
            .iter_mut()
            .find(|i| matches!(i, Inst::Matmul { .. }))
        {
            *accumulate = true;
        }
        assert!(stale.check(isa).unwrap_err().contains("before a write"));
    }

    /// 17 blocks: four loads of four, then one of one, whose buffer still holds older weights.
    #[test]
    fn check_rejects_a_block_the_last_load_did_not_bring() {
        let isa = IsaLevel::Trn2.neuron().unwrap();
        let mut p = lower(IsaLevel::Trn2, &gemma_mlp(Dtype::Fp8E4m3, Dtype::Bf16)).unwrap();
        let loads: Vec<(u32, u32)> = p
            .insts
            .iter()
            .filter_map(|i| match i {
                Inst::LoadBlocks { first, blocks, .. } => Some((*first, *blocks)),
                _ => None,
            })
            .collect();
        assert_eq!(loads, [(0, 4), (4, 4), (8, 4), (12, 4), (16, 1)]);
        let last = p.insts.iter_mut().rev().find_map(|i| match i {
            Inst::Matmul { block, .. } => Some(block),
            _ => None,
        });
        *last.unwrap() = 1;
        assert!(p.check(isa).unwrap_err().contains("before a write"));
    }

    #[test]
    fn a_tensor_counts_against_the_stack_that_holds_it_and_must_be_addressable() {
        let isa = IsaLevel::Trn2.neuron().unwrap();
        let mut p = lower(IsaLevel::Trn2, &gemma_mlp(Dtype::Fp8E4m3, Dtype::Bf16)).unwrap();
        p.core = 3;
        for t in &mut p.tensors {
            t.home = 3;
        }
        let weights = p.tensors[1].bytes();
        let local = p.floor(isa).unwrap();
        assert_eq!(local.near_bytes, 0);
        p.tensors[1].home = 2;
        assert_eq!(p.floor(isa).unwrap(), local);
        p.tensors[1].home = 0;
        p.check(isa).unwrap();
        let near = p.floor(isa).unwrap();
        assert_eq!(near.near_bytes, weights);
        assert_eq!(near.own_bytes + weights, local.own_bytes);
        p.tensors[1].home = 4;
        assert!(p.check(isa).unwrap_err().contains("cannot address w"));
    }

    #[test]
    fn a_program_survives_its_json() {
        let p = lower(IsaLevel::Trn2, &gemma_mlp(Dtype::Fp8E4m3, Dtype::Bf16)).unwrap();
        let text = serde_json::to_string(&p).unwrap();
        assert_eq!(serde_json::from_str::<TileProgram>(&text).unwrap(), p);
    }
}
