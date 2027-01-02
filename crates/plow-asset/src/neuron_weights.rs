//! Packed weights: every checkpoint tensor in the SBUF layout its kernel reads, so a load is one
//! contiguous copy per partition.

use std::collections::HashMap;
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::Path;

use hwspec::aws::isa::PARTITIONS;

use crate::step_plan::{Columns, LayerExperts, ModelShape, Tiles};

/// Ids of a vocabulary chunk: one PSUM bank.
pub const CHUNK: u32 = 512;

/// Layers in one tensor of experts: a DMA offset into it stays below 2^31 elements.
pub const EXPERT_LAYERS: u32 = 10;

pub fn experts_of(shape: &ModelShape, layer: u32) -> LayerExperts {
    LayerExperts {
        tensor: layer / EXPERT_LAYERS,
        at: layer % EXPERT_LAYERS * shape.experts,
        of_model: layer * shape.experts,
    }
}

/// The checkpoint, by tensor name.
pub trait Tensors: Sync {
    fn shape(&self, name: &str) -> Packed<&[u64]>;
    /// The dtype, as safetensors spells it, and the bytes in `range`, or all.
    fn read(&self, name: &str, range: Option<Range<usize>>) -> Packed<(&str, Vec<u8>)>;
}

/// The chip and the model that the files are cut for.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    /// Of the language model's tensor names.
    pub prefix: String,
    pub layers: u32,
    pub cores: u32,
    pub stacks: u32,
    pub shape: ModelShape,
}

/// Per core, the `(first, count)` runs of features it holds. Each run fills whole tiles of 128.
pub type Split = Vec<Vec<(u32, u32)>>;

enum Fill {
    /// One value per partition and feature of `split`, times `times`.
    Features { split: Split, times: f32 },
    /// Value `j` in every partition of column `j`.
    Repeated,
    /// The one value that every feature has.
    Uniform,
    /// This over the square of the one value.
    OverSquare(f64),
}

struct Constant {
    tensor: String,
    at: Columns,
    fill: Fill,
}

struct Block {
    weight: String,
    at: Tiles,
    outputs: Split,
    inputs: Split,
}

/// The `constants` and `dense` tensors under construction.
#[derive(Default)]
pub struct Packing {
    constants: Vec<Constant>,
    blocks: Vec<Block>,
    pub columns: u32,
    pub tiles: u32,
}

/// Features of the whole matrix.
fn extent(split: &Split) -> u32 {
    let ends = split.iter().flatten().map(|(at, n)| at + n);
    ends.max().unwrap_or(0)
}

fn tiles_of(runs: &[(u32, u32)]) -> u32 {
    runs.iter().map(|(_, n)| n.div_ceil(PARTITIONS)).sum()
}

/// `[feature] -> (tile, partition)` of a core's runs.
fn places(runs: &[(u32, u32)]) -> Vec<(u32, u32, u32)> {
    let mut first = 0;
    let mut out = vec![];
    for &(at, n) in runs {
        out.extend((0..n).map(|i| (at + i, first + i / PARTITIONS, i % PARTITIONS)));
        first += n.div_ceil(PARTITIONS);
    }
    out
}

impl Packing {
    fn constant(&mut self, tensor: String, n: u32, fill: Fill) -> Columns {
        let at = Columns {
            at: self.columns,
            n,
        };
        self.columns += n;
        self.constants.push(Constant { tensor, at, fill });
        at
    }

    pub fn features(&mut self, tensor: &str, split: &Split, times: f32) -> Columns {
        let fill = Fill::Features {
            split: split.clone(),
            times,
        };
        self.constant(tensor.into(), tiles_of(&split[0]), fill)
    }

    pub fn repeated(&mut self, tensor: &str, values: u32) -> Columns {
        self.constant(tensor.into(), values, Fill::Repeated)
    }

    pub fn uniform(&mut self, tensor: &str) -> Columns {
        self.constant(tensor.into(), 1, Fill::Uniform)
    }

    pub fn over_square(&mut self, tensor: &str, times: f64) -> Columns {
        self.constant(tensor.into(), 1, Fill::OverSquare(times))
    }

    /// The output scales of FP8 matrices, in order. Halving the codes doubles them (see [`halved`]).
    pub fn scales(&mut self, modules: &[(String, Split)]) -> Columns {
        let at = self.columns;
        for (module, outputs) in modules {
            self.features(&format!("{module}.weight_scale"), outputs, 2.0);
        }
        Columns {
            at,
            n: self.columns - at,
        }
    }

    /// The FP8 tiles of matrices that read the same inputs, in order.
    pub fn tiles(&mut self, modules: &[(String, Split)], inputs: &Split) -> Tiles {
        let first = self.tiles;
        let n = tiles_of(&inputs[0]);
        for (module, outputs) in modules {
            let at = Tiles {
                at: self.tiles,
                outputs: tiles_of(&outputs[0]),
                inputs: n,
            };
            self.tiles += at.outputs * n;
            self.blocks.push(Block {
                weight: format!("{module}.weight"),
                at,
                outputs: outputs.clone(),
                inputs: inputs.clone(),
            });
        }
        Tiles {
            at: first,
            outputs: (self.tiles - first) / n,
            inputs: n,
        }
    }
}

/// trn2's `float8_e4m3` code of half a checkpoint `float8_e4m3fn` value. The two share their exponent
/// bias, but e4m3 keeps the top exponent for infinities, so values above 240 exist only after halving.
pub fn halved() -> [u8; 256] {
    let mut map = [0; 256];
    for code in 0..=255u8 {
        let (sign, exponent, mantissa) = (code & 0x80, code >> 3 & 15, code & 7);
        map[code as usize] = match exponent {
            15 if mantissa == 7 => 0x7f | sign,
            0 => {
                // Halving a subnormal rounds to even.
                let half = (mantissa >> 1) + u8::from(mantissa & 3 == 3);
                sign | half
            }
            1 => {
                let full = 8 + mantissa;
                sign | ((full >> 1) + u8::from(full & 3 == 3))
            }
            _ => sign | (exponent - 1) << 3 | mantissa,
        };
    }
    map
}

pub struct Packer<'a> {
    pub checkpoint: &'a dyn Tensors,
    pub layout: &'a Layout,
    pub halved: [u8; 256],
}

type Packed<T> = Result<T, String>;

impl Packer<'_> {
    /// Every file of `pack` and of the layout that `files` expects.
    pub fn write(&self, pack: &Packing, files: &Files) -> Packed<()> {
        let raw = |name: String, bytes: &[u8]| files.put(&name, |out| write(out, bytes));
        for (c, t) in self.constants(pack)?.iter().enumerate() {
            raw(format!("constants.c{c}.bin"), &le_bytes(t))?;
        }
        for (c, t) in self.dense(pack)?.iter().enumerate() {
            raw(format!("dense.c{c}.bin"), t)?;
        }
        files.put("router.bin", |out| self.router(out))?;
        files.put("embedding.bin", |out| self.embedding(out))?;
        let layers = self.layout.layers;
        std::thread::scope(|s| {
            let mut jobs = vec![];
            for c in 0..self.layout.cores {
                jobs.push(
                    s.spawn(move || files.put(&format!("head.c{c}.bin"), |out| self.head(c, out))),
                );
            }
            for q in 0..self.layout.stacks {
                for (name, by_expert) in [("expert_scale", false), ("scale_by_expert", true)] {
                    let name = format!("{name}.s{q}.bin");
                    if files.expect.contains_key(&name) {
                        jobs.push(s.spawn(move || {
                            files.put(&name, |out| self.expert_scale(q, by_expert, out))
                        }));
                    }
                }
                if files.expect.contains_key(&format!("expert_table.s{q}.bin")) {
                    jobs.push(s.spawn(move || {
                        let name = format!("expert_table.s{q}.bin");
                        files.put(&name, |out| self.expert_table(q, out))
                    }));
                }
                for g in 0..layers.div_ceil(EXPERT_LAYERS) {
                    jobs.push(s.spawn(move || {
                        let first = g * EXPERT_LAYERS;
                        let of = first..layers.min(first + EXPERT_LAYERS);
                        let names = ["in", "out"].map(|d| format!("experts_{d}_{g}.s{q}.bin"));
                        files.put_all(&[&names[0], &names[1]], |out| {
                            let (into, back) = out.split_at_mut(1);
                            self.experts(q, of, &mut into[0], &mut back[0])
                        })
                    }));
                }
            }
            jobs.into_iter()
                .try_for_each(|j| j.join().map_err(|_| "a packing thread panicked")?)
        })
    }

    fn float(&self, name: &str) -> Packed<Vec<f32>> {
        let (dtype, bytes) = self.checkpoint.read(name, None)?;
        match dtype {
            "F32" => Ok(bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()),
            "BF16" => Ok(bytes
                .chunks_exact(2)
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
                .collect()),
            other => Err(format!("{name}: {other} is not a float weight")),
        }
    }

    fn bytes(&self, name: &str, dtype: &str, shape: &[usize]) -> Packed<Vec<u8>> {
        self.of_shape(name, shape)?;
        let (got, data) = self.checkpoint.read(name, None)?;
        if got != dtype {
            return Err(format!("{name}: {got}, not {dtype}"));
        }
        Ok(data)
    }

    /// A transposed matrix has as many bytes.
    fn of_shape(&self, name: &str, shape: &[usize]) -> Packed<()> {
        let (got, want) = (self.checkpoint.shape(name)?, shape.iter());
        if got != want.map(|n| *n as u64).collect::<Vec<_>>() {
            return Err(format!("{name}: {got:?}, not {shape:?}"));
        }
        Ok(())
    }

    /// `constants [128, columns]` of every core.
    pub fn constants(&self, pack: &Packing) -> Packed<Vec<Vec<f32>>> {
        let wide = pack.columns as usize;
        let mut out = vec![vec![0f32; PARTITIONS as usize * wide]; self.layout.cores as usize];
        for c in &pack.constants {
            let values = self.float(&c.tensor)?;
            let value = |i: u32| {
                let missing = || format!("{} has {} values", c.tensor, values.len());
                values.get(i as usize).copied().ok_or_else(missing)
            };
            let one = value(0)?;
            let features = match &c.fill {
                Fill::Features { split, .. } => extent(split),
                Fill::Repeated => c.at.n,
                Fill::Uniform | Fill::OverSquare(_) if values.iter().any(|v| *v != one) => {
                    return Err(format!("{} differs between features", c.tensor));
                }
                Fill::OverSquare(_) if one.is_nan() || one <= 0.0 => {
                    return Err(format!("{}: {one} is not a scale", c.tensor));
                }
                _ => values.len() as u32,
            };
            if values.len() != features as usize {
                let n = values.len();
                return Err(format!("{}: {n} values, not {features}", c.tensor));
            }
            for (core, tensor) in out.iter_mut().enumerate() {
                let at = |p: u32, column: u32| (p as usize) * wide + (c.at.at + column) as usize;
                let mut everywhere = |v: f32| (0..PARTITIONS).for_each(|p| tensor[at(p, 0)] = v);
                match &c.fill {
                    Fill::Features { split, times } => {
                        for (feature, tile, p) in places(&split[core]) {
                            tensor[at(p, tile)] = value(feature)? * times;
                        }
                    }
                    Fill::Uniform => everywhere(one),
                    Fill::OverSquare(times) => everywhere((times / f64::from(one).powi(2)) as f32),
                    Fill::Repeated => {
                        for column in 0..c.at.n {
                            let v = value(column)?;
                            (0..PARTITIONS).for_each(|p| tensor[at(p, column)] = v);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// `dense [128, tiles x 128]` of every core.
    pub fn dense(&self, pack: &Packing) -> Packed<Vec<Vec<u8>>> {
        let tile = PARTITIONS as usize;
        let wide = pack.tiles as usize * tile;
        let mut out = vec![vec![0u8; tile * wide]; self.layout.cores as usize];
        for b in &pack.blocks {
            let (rows, cols) = (extent(&b.outputs), extent(&b.inputs));
            let codes = self.bytes(&b.weight, "F8_E4M3", &[rows as usize, cols as usize])?;
            std::thread::scope(|s| {
                for (core, tensor) in out.iter_mut().enumerate() {
                    let (codes, halved) = (&codes, &self.halved);
                    s.spawn(move || {
                        let inputs = places(&b.inputs[core]);
                        for (row, j, m) in places(&b.outputs[core]) {
                            let row = &codes[(row * cols) as usize..][..cols as usize];
                            for &(col, i, p) in &inputs {
                                let t = (b.at.at + j * b.at.inputs + i) as usize;
                                tensor[p as usize * wide + t * tile + m as usize] =
                                    halved[row[col as usize] as usize];
                            }
                        }
                    });
                }
            });
        }
        Ok(out)
    }

    fn layer(&self, l: u32, name: &str) -> String {
        format!("{}layers.{l}.{name}", self.layout.prefix)
    }

    /// `[layers, 128, hidden tiles, experts]` BF16: the router matrix, hidden features on partitions.
    pub fn router(&self, out: &mut dyn Write) -> Packed<()> {
        let s = &self.layout.shape;
        let (e, k, p) = (s.experts as usize, s.hidden as usize, PARTITIONS as usize);
        for l in 0..self.layout.layers {
            let name = self.layer(l, "router.proj.weight");
            let w = self.bytes(&name, "BF16", &[e, k * p])?;
            let mut packed = Vec::with_capacity(w.len());
            for part in 0..p {
                for tile in 0..k {
                    for expert in 0..e {
                        let at = ((expert * k + tile) * p + part) * 2;
                        packed.extend_from_slice(&w[at..at + 2]);
                    }
                }
            }
            write(out, &packed)?;
        }
        Ok(())
    }

    /// `[chunks, 128, hidden tiles, 512]` BF16: a core's share of the tied head.
    pub fn head(&self, core: u32, out: &mut dyn Write) -> Packed<()> {
        let s = &self.layout.shape;
        let (k, p, ids) = (s.hidden as usize, PARTITIONS as usize, CHUNK as usize);
        let row = k * p * 2;
        let name = format!("{}embed_tokens.weight", self.layout.prefix);
        self.of_shape(&name, &self.vocabulary())?;
        for c in 0..s.vocab_chunks {
            let first = ((core * s.vocab_chunks + c) as usize) * ids * row;
            let (dtype, w) = self
                .checkpoint
                .read(&name, Some(first..first + ids * row))?;
            if dtype != "BF16" {
                return Err(format!("{name}: {dtype}"));
            }
            let mut packed = Vec::with_capacity(w.len());
            for part in 0..p {
                for tile in 0..k {
                    for id in 0..ids {
                        let at = id * row + (tile * p + part) * 2;
                        packed.extend_from_slice(&w[at..at + 2]);
                    }
                }
            }
            write(out, &packed)?;
        }
        Ok(())
    }

    /// Share `stack` of the experts of `layers`: `experts_in [layers x experts, 128, 2 x tiles x w]`
    /// holds gate then up, input features on partitions and output features packed `w` wide;
    /// `experts_out [layers x experts, w, tiles x 128]` holds down, hidden features on partitions.
    pub fn experts(
        &self,
        stack: u32,
        layers: Range<u32>,
        into: &mut dyn Write,
        back: &mut dyn Write,
    ) -> Packed<()> {
        let s = &self.layout.shape;
        let (e, k, p) = (s.experts as usize, s.hidden as usize, PARTITIONS as usize);
        let (w, h) = (s.expert_hidden as usize, k * p);
        let inner = w * self.layout.stacks as usize;
        let first = stack as usize * w;
        for l in layers {
            let gate_up = self.layer(l, "experts.gate_up_proj");
            let gate_up = self.bytes(&gate_up, "F8_E4M3", &[e, 2 * inner, h])?;
            let down = self.layer(l, "experts.down_proj");
            let down = self.bytes(&down, "F8_E4M3", &[e, h, inner])?;
            let mut packed = vec![0u8; 2 * w * h];
            for x in 0..e {
                let of = &gate_up[x * 2 * inner * h..][..2 * inner * h];
                for (half, row) in (0..2 * w).map(|i| (i / w, i % w)) {
                    let from = &of[(half * inner + first + row) * h..][..h];
                    for (col, code) in from.iter().enumerate() {
                        let (tile, part) = (col / p, col % p);
                        packed[part * 2 * k * w + (half * k + tile) * w + row] =
                            self.halved[*code as usize];
                    }
                }
                write(into, &packed)?;
                let of = &down[x * h * inner..][..h * inner];
                let codes = (0..w * h).map(|i| of[(i % h) * inner + first + i / h]);
                let codes: Vec<u8> = codes.map(|c| self.halved[c as usize]).collect();
                write(back, &codes)?;
            }
        }
        Ok(())
    }

    /// `expert_scale [layers, 128, experts x (4 + tiles)]`: gate, up (two tiles each), then down.
    /// `by_expert`, for the listed experts: `[layers, experts, (4 + tiles) x 128]`. There the second tile of
    /// gate and up repeats from the middle of the partitions on, where every second slot has it.
    pub fn expert_scale(&self, stack: u32, by_expert: bool, out: &mut dyn Write) -> Packed<()> {
        let s = &self.layout.shape;
        let (e, k, p) = (s.experts as usize, s.hidden as usize, PARTITIONS as usize);
        let (w, columns) = (s.expert_hidden as usize, 4 + k);
        let (inner, first) = (w * self.layout.stacks as usize, stack as usize * w);
        for l in 0..self.layout.layers {
            let gate_up = self.float(&self.layer(l, "experts.gate_up_proj.weight_scale"))?;
            let down = self.float(&self.layer(l, "experts.down_proj.weight_scale"))?;
            if gate_up.len() != e * 2 * inner || down.len() != e * k * p {
                return Err(format!("layer {l}: expert scales of another shape"));
            }
            if by_expert {
                let scale = self.layer(l, "router.per_expert_scale");
                if !self.float(&scale)?.iter().all(|v| *v > 0.0) {
                    return Err(format!(
                        "{scale}: a chosen expert is one with a positive weight"
                    ));
                }
            }
            let mut packed = vec![0f32; p * e * columns];
            for x in 0..e {
                let mut put = |column: usize, part: usize, v: f32| {
                    let at = match by_expert {
                        true => (x * columns + column) * p + part,
                        false => (part * e + x) * columns + column,
                    };
                    packed[at] = 2.0 * v;
                };
                for (half, i) in (0..2 * w).map(|i| (i / w, i % w)) {
                    let v = gate_up[(x * 2 + half) * inner + first + i];
                    put(half * 2 + i / p, i % p, v);
                    if by_expert && i >= p {
                        put(half * 2 + 1, p / 2 + i % p, v);
                    }
                }
                (0..k * p).for_each(|i| put(4 + i / p, i % p, down[x * k * p + i]));
            }
            write(out, &le_bytes(&packed))?;
        }
        Ok(())
    }

    /// `expert_table [layers x experts, piece_columns]` BF16, for the prefill: the scales of gate and up, then from
    /// the next whole tile on those of down, times what brings the expert's largest possible output to 230 in FP8,
    /// and before them one over that. Its hidden values come as FP8 of norm 16 per root of their number, so an output
    /// is at most that times the longest row of weights.
    pub fn expert_table(&self, stack: u32, out: &mut dyn Write) -> Packed<()> {
        let s = &self.layout.shape;
        let (e, h, w) = (
            s.experts as usize,
            (s.hidden * PARTITIONS) as usize,
            s.expert_hidden as usize,
        );
        let (inner, first) = (w * self.layout.stacks as usize, stack as usize * w);
        let (wide, outputs) = (piece_columns(s) as usize, down_column(s) as usize);
        let value = self.halved.map(fp8);
        let norm = (16.0 * (w as f64).sqrt()) as f32;
        for l in 0..self.layout.layers {
            let gate_up = self.float(&self.layer(l, "experts.gate_up_proj.weight_scale"))?;
            let scale = self.float(&self.layer(l, "experts.down_proj.weight_scale"))?;
            if gate_up.len() != e * 2 * inner || scale.len() != e * h {
                return Err(format!("layer {l}: expert scales of another shape"));
            }
            let down = self.layer(l, "experts.down_proj");
            let down = self.bytes(&down, "F8_E4M3", &[e, h, inner])?;
            let mut packed = vec![0f32; e * wide];
            for (x, row) in packed.chunks_exact_mut(wide).enumerate() {
                for (half, to) in [0, w].into_iter().enumerate() {
                    let of = &gate_up[(x * 2 + half) * inner + first..][..w];
                    row[to..to + w]
                        .iter_mut()
                        .zip(of)
                        .for_each(|(r, v)| *r = 2.0 * v);
                }
                let (row, to) = row.split_at_mut(outputs);
                let mut largest = 0f32;
                for (i, to) in to.iter_mut().enumerate() {
                    let codes = &down[(x * h + i) * inner + first..][..w];
                    let square: f32 = codes.iter().map(|c| value[*c as usize].powi(2)).sum();
                    *to = 2.0 * scale[x * h + i];
                    largest = largest.max(square.sqrt() * *to);
                }
                let fit = 230.0 / (norm * largest);
                if !fit.is_finite() {
                    return Err(format!("layer {l}, expert {x}: no output at all"));
                }
                to.iter_mut().for_each(|v| *v *= fit);
                row[2 * w] = 1.0 / fit;
            }
            write(out, &bf16_bytes(&packed))?;
        }
        Ok(())
    }

    pub fn embedding(&self, out: &mut dyn Write) -> Packed<()> {
        let name = format!("{}embed_tokens.weight", self.layout.prefix);
        write(out, &self.bytes(&name, "BF16", &self.vocabulary())?)
    }

    /// Shape of the embedding, which is the head too.
    fn vocabulary(&self) -> [usize; 2] {
        let s = &self.layout.shape;
        let ids = s.vocab_chunks * CHUNK * self.layout.cores;
        [ids as usize, (s.hidden * PARTITIONS) as usize]
    }
}

fn write(out: &mut dyn Write, bytes: &[u8]) -> Packed<()> {
    out.write_all(bytes).map_err(|e| e.to_string())
}

/// The first column of `expert_table` for outputs.
fn down_column(s: &ModelShape) -> u32 {
    (2 * s.expert_hidden + 1).next_multiple_of(PARTITIONS)
}

pub fn piece_columns(s: &ModelShape) -> u32 {
    down_column(s) + s.hidden * PARTITIONS
}

/// The value of a trn2 `float8_e4m3` code.
fn fp8(code: u8) -> f32 {
    let (exponent, mantissa) = (i32::from(code >> 3 & 15), f32::from(code & 7));
    let size = match exponent {
        0 => mantissa / 8.0 * 2f32.powi(-6),
        _ => (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7),
    };
    if code & 0x80 == 0 {
        size
    } else {
        -size
    }
}

/// Nearest BF16, ties to even.
pub fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    let nearest = |v: &f32| {
        let bits = v.to_bits();
        let up = bits & 0x8000 != 0 && bits & 0x17fff != 0;
        ((bits >> 16) as u16 + u16::from(up)).to_le_bytes()
    };
    values.iter().flat_map(nearest).collect()
}

pub fn le_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Files written whole: another process never sees a partial one.
pub struct Files<'a> {
    pub dir: &'a Path,
    pub expect: HashMap<String, u64>,
}

impl Files<'_> {
    pub fn put(&self, name: &str, fill: impl FnOnce(&mut dyn Write) -> Packed<()>) -> Packed<()> {
        self.put_all(&[name], |out| fill(&mut out[0]))
    }

    pub fn put_all(
        &self,
        names: &[&str],
        fill: impl FnOnce(&mut [BufWriter<std::fs::File>]) -> Packed<()>,
    ) -> Packed<()> {
        let io = |name: &str| {
            let path = self.dir.join(name).display().to_string();
            move |e: std::io::Error| format!("{path}: {e}")
        };
        let want = |name: &str| self.expect.get(name).copied();
        let part = |name: &str| self.dir.join(format!("{name}.part"));
        let mut out = names
            .iter()
            .map(|n| std::fs::File::create(part(n)).map_err(io(n)))
            .map(|f| f.map(|f| BufWriter::with_capacity(1 << 22, f)))
            .collect::<Packed<Vec<_>>>()?;
        fill(&mut out)?;
        for (name, file) in names.iter().zip(out) {
            let file = file.into_inner().map_err(|e| io(name)(e.into_error()))?;
            let bytes = file.metadata().map_err(io(name))?.len();
            if Some(bytes) != want(name) {
                return Err(format!("{name}: wrote {bytes} bytes, not {:?}", want(name)));
            }
            std::fs::rename(part(name), self.dir.join(name)).map_err(io(name))?;
        }
        Ok(())
    }
}
