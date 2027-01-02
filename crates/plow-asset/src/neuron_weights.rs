//! Packed weights: every checkpoint tensor in the SBUF layout its kernel reads, so a load is one
//! contiguous copy per partition.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::Mutex;

use hwspec::aws::isa::PARTITIONS;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::neuron_packet::plain_name;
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

/// Files of a packing by row.
pub const DENSE_BY_ROW: &str = "dense_by_row.bin";
pub const SCALES_BY_ROW: &str = "scales_by_row.bin";

/// The checkpoint, by tensor name.
pub trait Tensors: Sync {
    fn shape(&self, name: &str) -> Packed<&[u64]>;
    /// The dtype, as safetensors spells it, and the bytes in `range`, or all.
    fn read(&self, name: &str, range: Option<Range<usize>>) -> Packed<(&str, Vec<u8>)>;
}

/// What a bundle holds in place of the weights that plowc packed from a checkpoint: how to pack them again.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackedWeights {
    pub version: u32,
    pub layout: Layout,
    pub packing: Packing,
    /// The dense matrices again, for the programs that split their rows over the cores.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by_row: Option<Packing>,
    /// The files that come from the checkpoint. No bundle holds one.
    pub files: BTreeMap<String, PackedFile>,
    /// The packet's other weights: plow made them from the config alone.
    pub made: BTreeSet<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackedFile {
    pub bytes: u64,
    pub sha256: String,
}

impl PackedWeights {
    pub const VERSION: u32 = 1;

    pub fn parse(json: &[u8]) -> Packed<Self> {
        let plan: Self = serde_json::from_slice(json).map_err(|e| e.to_string())?;
        if plan.version != Self::VERSION {
            let (v, own) = (plan.version, Self::VERSION);
            return Err(format!("version {v}, this plowrt reads {own}"));
        }
        let mut names = plan.files.keys().chain(&plan.made);
        match names.find(|n| !plain_name(n)) {
            Some(name) => Err(format!("{name:?} is not in the packet")),
            None => Ok(plan),
        }
    }

    /// Pack `checkpoint` into `dir`. An error unless every file is the one that plowc wrote.
    pub fn rebuild(&self, checkpoint: &dyn Tensors, dir: &Path) -> Packed<()> {
        let bytes = self.files.iter().map(|(name, f)| (name.clone(), f.bytes));
        let files = Files::new(dir, bytes.collect());
        let packer = Packer {
            checkpoint,
            layout: &self.layout,
            halved: halved(),
        };
        packer.write(&self.packing, self.by_row.as_ref(), &files)?;
        let written = files.written();
        if written == self.files {
            return Ok(());
        }
        let names = self
            .files
            .iter()
            .filter(|(n, f)| written.get(*n) != Some(f));
        let names: Vec<_> = names.map(|(name, _)| name.as_str()).collect();
        Err(format!(
            "{} of {} packed files differ from those of the build ({}): the checkpoint is another one",
            names.len(),
            self.files.len(),
            names.join(", ")
        ))
    }
}

/// The chip and the model that the files are cut for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Constant {
    tensor: String,
    at: Columns,
    fill: Fill,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Block {
    weight: String,
    at: Tiles,
    outputs: Split,
    inputs: Split,
}

/// The `constants` and `dense` tensors under construction.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Packing {
    constants: Vec<Constant>,
    blocks: Vec<Block>,
    pub columns: u32,
    pub tiles: u32,
    /// Tiles of a load. Of a packing that every core reads whole, in the order of use: its splits have one entry,
    /// and a matrix comes in parts. `dense` is then `[loads, 128, load x 128]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    load: Option<u32>,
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
    pub fn by_row(load: u32) -> Packing {
        Packing {
            load: Some(load),
            ..Default::default()
        }
    }

    /// What follows starts a load.
    pub fn end_load(&mut self) {
        self.tiles = self.tiles.next_multiple_of(self.load.unwrap_or(1));
    }

    fn load_tiles(&self) -> u32 {
        self.load.unwrap_or(self.tiles).max(1)
    }

    pub fn loads(&self) -> u32 {
        self.tiles.div_ceil(self.load_tiles())
    }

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
    /// Every file of both packings and of the layout that `files` expects.
    pub fn write(&self, pack: &Packing, by_row: Option<&Packing>, files: &Files) -> Packed<()> {
        let raw = |name: String, bytes: &[u8]| files.put(&name, |out| write(out, bytes));
        for (c, t) in self.constants(pack)?.iter().enumerate() {
            raw(format!("constants.c{c}.bin"), &le_bytes(t))?;
        }
        for (c, t) in self.dense(pack)?.iter().enumerate() {
            raw(format!("dense.c{c}.bin"), t)?;
        }
        if let Some(pack) = by_row {
            raw(
                SCALES_BY_ROW.into(),
                &le_bytes(&self.constants(pack)?.concat()),
            )?;
            raw(DENSE_BY_ROW.into(), &self.dense(pack)?.concat())?;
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
                    if files.expects(&name) {
                        jobs.push(s.spawn(move || {
                            files.put(&name, |out| self.expert_scale(q, by_expert, out))
                        }));
                    }
                }
                if files.expects(&format!("expert_table.s{q}.bin")) {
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

    /// Cores with tensors of their own.
    fn holders(&self, pack: &Packing) -> usize {
        match pack.load {
            Some(_) => 1,
            None => self.layout.cores as usize,
        }
    }

    /// `constants [128, columns]` of every core.
    pub fn constants(&self, pack: &Packing) -> Packed<Vec<Vec<f32>>> {
        let wide = pack.columns as usize;
        let mut out = vec![vec![0f32; PARTITIONS as usize * wide]; self.holders(pack)];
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
            // The packing by core has checked what comes in parts.
            if values.len() != features as usize && pack.load.is_none() {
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

    /// `dense [loads, 128, load x 128]` of every core. Without a size of loads all tiles are one.
    pub fn dense(&self, pack: &Packing) -> Packed<Vec<Vec<u8>>> {
        let tile = PARTITIONS as usize;
        let wide = pack.load_tiles() as usize * tile;
        let bytes = pack.loads() as usize * tile * wide;
        let mut out = vec![vec![0u8; bytes]; self.holders(pack)];
        for b in &pack.blocks {
            let (rows, cols) = (extent(&b.outputs) as usize, extent(&b.inputs) as usize);
            let first = b.outputs.iter().flatten().map(|(at, _)| *at as usize);
            let first = first.min().unwrap_or(0);
            let whole = match pack.load {
                Some(_) => {
                    let all = self.checkpoint.shape(&b.weight)?.first();
                    rows.max(all.map_or(0, |n| *n as usize))
                }
                None => rows,
            };
            self.of_shape(&b.weight, &[whole, cols])?;
            let (dtype, codes) = self
                .checkpoint
                .read(&b.weight, Some(first * cols..rows * cols))?;
            if dtype != "F8_E4M3" {
                return Err(format!("{}: {dtype}, not F8_E4M3", b.weight));
            }
            std::thread::scope(|s| {
                for (core, tensor) in out.iter_mut().enumerate() {
                    let (codes, halved) = (&codes, &self.halved);
                    s.spawn(move || {
                        let inputs = places(&b.inputs[core]);
                        for (row, j, m) in places(&b.outputs[core]) {
                            let row = &codes[(row as usize - first) * cols..][..cols];
                            for &(col, i, p) in &inputs {
                                let t = (b.at.at + j * b.at.inputs + i) as usize * tile;
                                let load = t / wide * tile + p as usize;
                                tensor[load * wide + t % wide + m as usize] =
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

    /// No value of `name` is larger than `most`, in any layer.
    pub fn at_most(&self, name: &str, most: f32) -> Packed<()> {
        for tensor in (0..self.layout.layers).map(|l| self.layer(l, name)) {
            let values = self.float(&tensor)?;
            if let Some(v) = values.iter().find(|v| v.is_nan() || v.abs() > most) {
                return Err(format!("{tensor}: {v}, and {most} is the most"));
            }
        }
        Ok(())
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
    dir: &'a Path,
    expect: HashMap<String, u64>,
    written: Mutex<BTreeMap<String, PackedFile>>,
}

/// A file, and the hash of what went into it.
pub struct Hashed {
    file: BufWriter<std::fs::File>,
    hash: Sha256,
}

impl Write for Hashed {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let n = self.file.write(bytes)?;
        self.hash.update(&bytes[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

impl<'a> Files<'a> {
    /// Files of `dir`, and the bytes each must have.
    pub fn new(dir: &'a Path, expect: HashMap<String, u64>) -> Self {
        Files {
            dir,
            expect,
            written: Mutex::default(),
        }
    }

    pub fn expects(&self, name: &str) -> bool {
        self.expect.contains_key(name)
    }

    pub fn written(self) -> BTreeMap<String, PackedFile> {
        self.written.into_inner().unwrap_or_else(|e| e.into_inner())
    }

    pub fn put(&self, name: &str, fill: impl FnOnce(&mut dyn Write) -> Packed<()>) -> Packed<()> {
        self.put_all(&[name], |out| fill(&mut out[0]))
    }

    pub fn put_all(
        &self,
        names: &[&str],
        fill: impl FnOnce(&mut [Hashed]) -> Packed<()>,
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
            .map(|f| {
                f.map(|f| Hashed {
                    file: BufWriter::with_capacity(1 << 22, f),
                    hash: Sha256::new(),
                })
            })
            .collect::<Packed<Vec<_>>>()?;
        fill(&mut out)?;
        for (name, Hashed { file, hash }) in names.iter().zip(out) {
            let file = file.into_inner().map_err(|e| io(name)(e.into_error()))?;
            let bytes = file.metadata().map_err(io(name))?.len();
            if Some(bytes) != want(name) {
                return Err(format!("{name}: wrote {bytes} bytes, not {:?}", want(name)));
            }
            std::fs::rename(part(name), self.dir.join(name)).map_err(io(name))?;
            let sha256 = format!("{:x}", hash.finalize());
            let mut written = self.written.lock().unwrap_or_else(|e| e.into_inner());
            written.insert(name.to_string(), PackedFile { bytes, sha256 });
        }
        Ok(())
    }
}

/// A model small enough for tests, its checkpoint and its plan.
#[cfg(any(test, feature = "test-util"))]
pub mod tiny {
    use hwspec::aws::isa::Dtype::{Fp8E4m3, Int32};

    use super::*;
    use crate::neuron_packet::{
        At, Binding, Kind, NeuronPacket, Part, PlacedTensor, Program, Role, Stage, Table, VERSION,
    };
    use crate::tile_program::Io;

    pub struct Checkpoint(pub BTreeMap<String, (&'static str, Vec<u64>, Vec<u8>)>);

    impl Tensors for Checkpoint {
        fn shape(&self, name: &str) -> Packed<&[u64]> {
            let found = self.0.get(name).ok_or_else(|| format!("no {name}"))?;
            Ok(&found.1)
        }

        fn read(&self, name: &str, range: Option<Range<usize>>) -> Packed<(&str, Vec<u8>)> {
            let (dtype, _, bytes) = self.0.get(name).ok_or_else(|| format!("no {name}"))?;
            Ok((dtype, bytes[range.unwrap_or(0..bytes.len())].to_vec()))
        }
    }

    impl Checkpoint {
        pub fn new() -> Self {
            let tensors: [(_, _, &[u64]); 9] = [
                ("embed_tokens.weight", "BF16", &[4096, 128]),
                ("norm.weight", "BF16", &[128]),
                ("layers.0.q.weight", "F8_E4M3", &[1024, 128]),
                ("layers.0.q.weight_scale", "F32", &[1024]),
                ("layers.0.router.proj.weight", "BF16", &[2, 128]),
                ("layers.0.experts.gate_up_proj", "F8_E4M3", &[2, 8, 128]),
                ("layers.0.experts.gate_up_proj.weight_scale", "F32", &[16]),
                ("layers.0.experts.down_proj", "F8_E4M3", &[2, 128, 4]),
                ("layers.0.experts.down_proj.weight_scale", "F32", &[256]),
            ];
            let mut seed = 1u32;
            let filled = tensors.map(|(name, dtype, shape)| {
                let wide = match dtype {
                    "F32" => 4,
                    "BF16" => 2,
                    _ => 1,
                };
                let n = shape.iter().product::<u64>() * wide;
                let next = || {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    // No exponent of all ones, so that every value is a number.
                    (seed >> 24) as u8 & 0xbf
                };
                let bytes = std::iter::repeat_with(next).take(n as usize).collect();
                (name.to_string(), (dtype, shape.to_vec(), bytes))
            });
            Checkpoint(filled.into())
        }

        /// As a safetensors file.
        pub fn file(&self) -> Vec<u8> {
            let (mut header, mut data) = (serde_json::json!({}), vec![]);
            for (name, (dtype, shape, bytes)) in &self.0 {
                let end = data.len() + bytes.len();
                header[name] = serde_json::json!({
                    "dtype": dtype, "shape": shape, "data_offsets": [data.len(), end]
                });
                data.extend_from_slice(bytes);
            }
            let header = header.to_string().into_bytes();
            [&(header.len() as u64).to_le_bytes()[..], &header, &data].concat()
        }
    }

    /// Pack it into `dir` as an emission does.
    pub fn emit(checkpoint: &Checkpoint, dir: &Path) -> PackedWeights {
        let layout = Layout {
            prefix: String::new(),
            layers: 1,
            cores: 8,
            stacks: 4,
            shape: ModelShape {
                hidden: 1,
                experts: 2,
                expert_hidden: 1,
                vocab_chunks: 1,
                ..Default::default()
            },
        };
        let mut packing = Packing::default();
        let whole: Split = vec![vec![(0, 128)]; 8];
        let share: Split = (0..8).map(|c| vec![(c * 128, 128)]).collect();
        packing.features("norm.weight", &whole, 1.0);
        let q = [("layers.0.q".to_string(), share)];
        packing.scales(&q);
        packing.tiles(&q, &whole);
        // The last head first, with what reads it in turns.
        let mut by_row = Packing::by_row(3);
        for part in [(512, 512), (0, 128), (128, 384)] {
            let q = [("layers.0.q".to_string(), vec![vec![part]])];
            by_row.scales(&q);
            by_row.tiles(&q, &vec![vec![(0, 128)]]);
        }
        by_row.end_load();
        let mut expect = vec![
            (DENSE_BY_ROW.into(), (3 * 3) << 14),
            (SCALES_BY_ROW.into(), 8 * 128 * 4),
            ("router.bin".into(), 512),
            ("embedding.bin".into(), 1 << 20),
        ];
        for c in 0..8 {
            expect.push((format!("constants.c{c}.bin"), 128 * 2 * 4));
            expect.push((format!("dense.c{c}.bin"), 128 * 128));
            expect.push((format!("head.c{c}.bin"), 1 << 17));
        }
        for s in 0..4 {
            expect.push((format!("experts_in_0.s{s}.bin"), 512));
            expect.push((format!("experts_out_0.s{s}.bin"), 256));
            expect.push((format!("expert_scale.s{s}.bin"), 128 * 2 * 5 * 4));
        }
        let files = Files::new(dir, expect.into_iter().collect());
        let packer = Packer {
            checkpoint,
            layout: &layout,
            halved: halved(),
        };
        packer.write(&packing, Some(&by_row), &files).unwrap();
        PackedWeights {
            version: PackedWeights::VERSION,
            layout,
            packing,
            by_row: Some(by_row),
            files: files.written(),
            made: ["ranks.bin".to_string()].into(),
        }
    }

    /// A decode on `decode.neff` that reads the files of `plan` and the table `places.bin`.
    pub fn packet(plan: &PackedWeights) -> NeuronPacket {
        let bytes = |name: &str| plan.files.get(name).map_or(64, |f| f.bytes);
        let weights = plan.files.keys().chain(&plan.made);
        let weights = weights.map(|f| (f.clone(), bytes(f), Kind::Weight { file: f.clone() }));
        let row = Part {
            bytes: 64,
            pieces: 1,
            from: 0,
            from_step: 0,
            from_slot: 0,
            from_state: 0,
            to: 0,
            to_step: 0,
            to_row: 64,
            first_row: 0,
            rows: 1,
        };
        let places = Kind::ByPosition(Table {
            file: "places.bin".into(),
            every: 1,
            entry: 64,
            at: At::First,
            parts: vec![row],
        });
        let inputs = weights.chain([("places".into(), 64, places)]);
        let inputs: Vec<_> = inputs.collect();
        let first = inputs.len() as u32;
        let mut tensors: Vec<_> = inputs
            .into_iter()
            .map(|(name, bytes, kind)| PlacedTensor {
                name,
                dtype: Fp8E4m3,
                shape: vec![bytes],
                home: 0,
                kind,
            })
            .collect();
        tensors.extend((0..8).map(|home| PlacedTensor {
            name: format!("ids{home}"),
            dtype: Int32,
            shape: vec![1],
            home,
            kind: Kind::Sampled,
        }));
        let bind = |arg: String, io, tensor, bytes| Binding {
            arg,
            io,
            tensor,
            offset: 0,
            bytes,
        };
        let cores = (0..8).map(|core| {
            // The other half of the chip cannot address them.
            let all = if core < 4 { first as usize } else { 0 };
            let all = tensors[..all].iter().zip(0..);
            let read = all.map(|(t, i)| bind(format!("in{i}"), Io::In, i, t.shape[0]));
            let ids = bind("output_0".into(), Io::Out, first + core, 4);
            read.chain([ids]).collect()
        });
        let decode = Program {
            role: Role::Decode,
            rows: 1,
            slots: 1,
            context: 1,
            limit: None,
            never_drops: false,
            stages: vec![Stage {
                neff: "decode.neff".into(),
                short: vec![],
                collective: true,
                cores: cores.collect(),
            }],
        };
        NeuronPacket {
            version: VERSION,
            target: "trn2".into(),
            cores: 8,
            programs: vec![decode],
            tensors,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plan_packs_the_same_files_again_or_refuses() {
        let root = std::env::temp_dir().join(format!("plow-packed-{}", std::process::id()));
        let at = |name: &str| {
            let dir = root.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            dir
        };
        let mut checkpoint = tiny::Checkpoint::new();
        let plan = tiny::emit(&checkpoint, &at("build"));
        assert_eq!(plan.files.len(), 40);
        let of = |name: &str| std::fs::read(root.join("build").join(name)).unwrap();
        let (by_core, by_row) = (
            (0..8).map(|c| of(&format!("dense.c{c}.bin"))),
            of(DENSE_BY_ROW),
        );
        // Core c has output tile c. By row the last four come first.
        for (core, tile) in by_core.zip([4usize, 5, 6, 7, 0, 1, 2, 3]) {
            let (load, at) = (tile / 3, tile % 3);
            for p in 0..128 {
                let row = &by_row[((load * 128 + p) * 3 + at) * 128..][..128];
                assert!(row == &core[p * 128..][..128], "tile {tile}");
            }
        }
        let packet = tiny::packet(&plan);
        packet.check(&hwspec::aws::isa::NEURONCORE_V3).unwrap();
        assert_eq!(packet.neffs(), ["decode.neff"].into());
        let json = serde_json::to_vec(&plan).unwrap();
        let read = PackedWeights::parse(&json).unwrap();
        assert_eq!(read, plan);
        read.rebuild(&checkpoint, &at("load")).unwrap();
        for name in plan.files.keys() {
            let of = |dir: &str| std::fs::read(root.join(dir).join(name)).unwrap();
            assert!(of("build") == of("load"), "{name}");
        }

        let down = checkpoint.0.get_mut("layers.0.experts.down_proj").unwrap();
        down.2[5] ^= 0x10;
        let e = read.rebuild(&checkpoint, &at("other")).unwrap_err();
        assert!(e.starts_with("1 of 40 packed files differ"), "{e}");
        assert!(e.contains("experts_out_0.s1.bin"), "{e}");
        let mut newer: serde_json::Value = serde_json::from_slice(&json).unwrap();
        newer["version"] = 2.into();
        let e = PackedWeights::parse(newer.to_string().as_bytes()).unwrap_err();
        assert!(e.contains("version 2"), "{e}");
        for name in ["../w.bin", "/w.bin", "a/w.bin", ".."] {
            let (mut packed, mut made) = (plan.clone(), plan.clone());
            let file = packed.files.pop_first().unwrap().1;
            packed.files.insert(name.into(), file);
            made.made.insert(name.into());
            for plan in [packed, made] {
                let e = PackedWeights::parse(&serde_json::to_vec(&plan).unwrap()).unwrap_err();
                assert!(e.contains(&format!("{name:?} is not in the packet")), "{e}");
            }
        }
        std::fs::remove_dir_all(&root).unwrap();
    }
}
