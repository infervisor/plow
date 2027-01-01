//! Trainium tile program: one op lowered to placed tiles and ordered NeuronCore instructions.
//! `devgen` writes it, `runtime/aws/tile_program.py` compiles it to a NEFF, and plowrt reads it
//! to size and name the NEFF's tensors.

use hwspec::aws::isa::{Dtype, MatmulMode, NeuronIsa, PARTITIONS};
use serde::{Deserialize, Serialize};

pub const VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TileProgram {
    pub version: u32,
    pub name: String,
    /// `IsaLevel::arch_flag()`.
    pub target: String,
    pub op: Op,
    pub tensors: Vec<Tensor>,
    pub tiles: Vec<Tile>,
    pub insts: Vec<Inst>,
}

/// Top of every SBUF partition, kept by the compiler (docs/bringup/isa/trn2.md §1).
const SBUF_RESERVED: u64 = 16 * 1024 + 8;

/// What the program computes, for a checker that must not trust `insts`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Op {
    /// `y[j][m][n] = s[m][j] * sum_(p, i) w[j][p][i][m] * x[p][i][n]`, `s` absent for 16-bit weights.
    Gemm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Io {
    In,
    Out,
}

/// A device-memory tensor bound when the program runs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tensor {
    pub name: String,
    #[serde(with = "dtype_name")]
    pub dtype: Dtype,
    pub shape: Vec<u32>,
    pub io: Io,
}

impl Tensor {
    pub fn bytes(&self) -> u64 {
        elements(&self.shape) * bytes_of(self.dtype)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Space {
    Sbuf,
    Psum,
}

/// An on-chip buffer. `shape[0]` is the partition axis and starts at partition 0.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tile {
    pub name: String,
    pub space: Space,
    #[serde(with = "dtype_name")]
    pub dtype: Dtype,
    pub shape: Vec<u32>,
    /// Byte offset inside every partition.
    pub addr: u32,
}

impl Tile {
    pub fn bytes_per_partition(&self) -> u64 {
        elements(&self.shape[1..]) * bytes_of(self.dtype)
    }
}

/// `tensor`, `tile` and `scale` operands index [`TileProgram::tensors`] / [`TileProgram::tiles`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "inst", rename_all = "snake_case")]
pub enum Inst {
    /// `tile = tensor[at]`; `at` indexes the tensor's leading axes.
    Load {
        tile: u16,
        tensor: u16,
        at: Vec<u32>,
    },
    /// `tensor[at] = tile`.
    Store {
        tensor: u16,
        at: Vec<u32>,
        tile: u16,
    },
    /// `psum (+)= stationary[:, k].T @ moving[:, k]`. Operand tiles are `[128, K / 128, free]`;
    /// `double_row` contracts rows `k` and `k + 1` in one instruction.
    Matmul {
        psum: u16,
        stationary: u16,
        moving: u16,
        k: u32,
        double_row: bool,
        accumulate: bool,
    },
    /// `tile = psum * scale`. `scale` is a `[128, n]` tile and the column in it.
    Evict {
        tile: u16,
        psum: u16,
        scale: Option<(u16, u32)>,
    },
}

/// Lower bounds on a run from the instruction count alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Floor {
    pub tensor_clocks: u64,
    pub hbm_bytes: u64,
}

pub fn bytes_of(dtype: Dtype) -> u64 {
    match dtype {
        Dtype::Fp8E4m3 | Dtype::Fp8E4m3fn | Dtype::Fp8E5m2 | Dtype::Int8 => 1,
        Dtype::Bf16 | Dtype::Fp16 | Dtype::Int16 => 2,
        Dtype::Tf32 | Dtype::Fp32 | Dtype::Int32 => 4,
        Dtype::MxFp8E4m3fn | Dtype::MxFp8E5m2 => 4,
        Dtype::MxFp4E2m1fn => 2,
    }
}

fn elements(shape: &[u32]) -> u64 {
    shape.iter().map(|&d| u64::from(d)).product()
}

impl TileProgram {
    /// Reject a program the NeuronCore cannot run as written: illegal operand pairs, operands
    /// outside their tile, overlapping buffers, or reads of a tile nothing wrote.
    pub fn check(&self, isa: &NeuronIsa) -> Result<(), String> {
        let err = |at: usize, why: String| Err(format!("{} inst {at}: {why}", self.name));
        if self.version != VERSION {
            return Err(format!("{}: version {}", self.name, self.version));
        }
        self.check_placement(isa)?;
        let mut written = vec![false; self.tiles.len()];
        for (at, inst) in self.insts.iter().enumerate() {
            let tile = |id: u16| {
                self.tiles
                    .get(usize::from(id))
                    .ok_or_else(|| format!("{} inst {at}: no tile {id}", self.name))
            };
            let mut reads = Vec::new();
            let writes = match inst {
                Inst::Load {
                    tile: t,
                    tensor,
                    at: index,
                }
                | Inst::Store {
                    tile: t,
                    tensor,
                    at: index,
                } => {
                    let Some(mem) = self.tensors.get(usize::from(*tensor)) else {
                        return err(at, format!("no tensor {tensor}"));
                    };
                    let store = matches!(inst, Inst::Store { .. });
                    if store != (mem.io == Io::Out) {
                        return err(at, format!("wrong direction for {}", mem.name));
                    }
                    let buf = tile(*t)?;
                    if buf.space != Space::Sbuf
                        || index.len() > mem.shape.len()
                        || index.iter().zip(&mem.shape).any(|(i, d)| i >= d)
                        || mem.shape[index.len()..] != buf.shape[..]
                        || mem.dtype != buf.dtype
                    {
                        return err(at, format!("{}{index:?} is not {}", mem.name, buf.name));
                    }
                    if store {
                        reads.push(*t);
                        None
                    } else {
                        Some(*t)
                    }
                }
                Inst::Matmul {
                    psum,
                    stationary,
                    moving,
                    k,
                    double_row,
                    accumulate,
                } => {
                    let (p, s, m) = (tile(*psum)?, tile(*stationary)?, tile(*moving)?);
                    let rows = if *double_row { 2 } else { 1 };
                    let mode = isa.matmul(s.dtype, m.dtype);
                    if mode.is_none() || (*double_row && mode != Some(MatmulMode::DoubleFp8)) {
                        return err(at, format!("{:?} x {:?}", s.dtype, m.dtype));
                    }
                    let fits = |t: &Tile, free: u32| {
                        t.space == Space::Sbuf
                            && t.shape.len() == 3
                            && t.shape[0] == PARTITIONS
                            && k + rows <= t.shape[1]
                            && t.shape[2] <= free
                    };
                    if !fits(s, NeuronIsa::STATIONARY_FMAX) || !fits(m, isa.moving_fmax) {
                        return err(at, format!("operand tile of {} x {}", s.name, m.name));
                    }
                    if p.space != Space::Psum || p.shape != [s.shape[2], m.shape[2]] {
                        return err(at, format!("{} does not hold the product", p.name));
                    }
                    reads.extend([*stationary, *moving]);
                    if *accumulate {
                        reads.push(*psum);
                    }
                    Some(*psum)
                }
                Inst::Evict {
                    tile: t,
                    psum,
                    scale,
                } => {
                    let (out, p) = (tile(*t)?, tile(*psum)?);
                    if out.space != Space::Sbuf || p.space != Space::Psum || out.shape != p.shape {
                        return err(at, format!("evict {} to {}", p.name, out.name));
                    }
                    reads.push(*psum);
                    if let Some((s, column)) = scale {
                        let s_tile = tile(*s)?;
                        if s_tile.space != Space::Sbuf
                            || s_tile.shape.len() != 2
                            || s_tile.shape[0] != p.shape[0]
                            || *column >= s_tile.shape[1]
                        {
                            return err(at, format!("scale {}", s_tile.name));
                        }
                        reads.push(*s);
                    }
                    Some(*t)
                }
            };
            if let Some(&r) = reads.iter().find(|&&r| !written[usize::from(r)]) {
                return err(at, format!("reads {} before a write", tile(r)?.name));
            }
            if let Some(w) = writes {
                written[usize::from(w)] = true;
            }
        }
        Ok(())
    }

    fn check_placement(&self, isa: &NeuronIsa) -> Result<(), String> {
        let bank = isa.psum.0 / u64::from(PARTITIONS * isa.psum_banks);
        for (n, t) in self.tiles.iter().enumerate() {
            if t.shape.first().is_none_or(|&p| p == 0 || p > PARTITIONS) {
                return Err(format!("{}: tile {} partitions", self.name, t.name));
            }
            let (start, end) = (
                u64::from(t.addr),
                u64::from(t.addr) + t.bytes_per_partition(),
            );
            let limit = match t.space {
                Space::Sbuf => isa.sbuf.0 / u64::from(PARTITIONS) - SBUF_RESERVED,
                // A result may not cross a bank.
                Space::Psum => ((start / bank + 1) * bank).min(isa.psum.0 / u64::from(PARTITIONS)),
            };
            if end > limit {
                return Err(format!("{}: tile {} ends at {end}", self.name, t.name));
            }
            if let Some(o) = self.tiles[..n].iter().find(|o| {
                o.space == t.space
                    && u64::from(o.addr) < end
                    && start < u64::from(o.addr) + o.bytes_per_partition()
            }) {
                return Err(format!("{}: {} overlaps {}", self.name, t.name, o.name));
            }
        }
        Ok(())
    }

    /// `MultiplyMoving` takes `max(N, 64)` Tensor Engine clocks (docs/bringup/isa/trn2.md §2).
    pub fn floor(&self) -> Floor {
        let mut floor = Floor {
            tensor_clocks: 0,
            hbm_bytes: 0,
        };
        for inst in &self.insts {
            match inst {
                Inst::Matmul { moving, .. } => {
                    let n = self.tiles[usize::from(*moving)].shape[2];
                    floor.tensor_clocks += u64::from(n.max(64));
                }
                Inst::Load { tile, .. } | Inst::Store { tile, .. } => {
                    let t = &self.tiles[usize::from(*tile)];
                    floor.hbm_bytes += t.bytes_per_partition() * u64::from(t.shape[0]);
                }
                Inst::Evict { .. } => {}
            }
        }
        floor
    }
}

/// `nki.language` spelling.
mod dtype_name {
    use super::Dtype;
    use serde::{de::Error, Deserialize, Deserializer, Serializer};

    const NAMES: [(Dtype, &str); 6] = [
        (Dtype::Fp8E4m3, "float8_e4m3"),
        (Dtype::Fp8E5m2, "float8_e5m2"),
        (Dtype::Bf16, "bfloat16"),
        (Dtype::Fp16, "float16"),
        (Dtype::Fp32, "float32"),
        (Dtype::Int32, "int32"),
    ];

    pub fn serialize<S: Serializer>(d: &Dtype, s: S) -> Result<S::Ok, S::Error> {
        let name = NAMES.iter().find(|(k, _)| k == d).map(|(_, n)| *n);
        s.serialize_str(name.ok_or_else(|| serde::ser::Error::custom(format!("{d:?}")))?)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Dtype, D::Error> {
        let name = String::deserialize(d)?;
        NAMES
            .iter()
            .find(|(_, n)| *n == name)
            .map(|(k, _)| *k)
            .ok_or_else(|| D::Error::custom(format!("dtype {name}")))
    }
}
