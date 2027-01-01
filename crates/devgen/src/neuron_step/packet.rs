//! The packet of a decode step: which HBM stack holds each tensor and what every core binds.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use hwspec::aws::isa::Dtype::{self, Bf16, Fp32, Fp8E4m3, Int32, Uint32};
use hwspec::aws::isa::PARTITIONS;
use hwspec::IsaLevel;
use plow_asset::neuron_packet::{
    Binding, Kind, NeuronPacket, PlacedTensor, Program, Role, Stage, Table, IN_PLACE, VERSION,
};
use plow_asset::step_plan::{Arg, StepOp, StepPlan};
use plow_asset::tile_program::{bytes_of, Io};

use super::weights::{halved, le_bytes, Files, Packer, Packing, EXPERT_LAYERS};
use super::{step_plan, tables, Chip, StepSpec, BLOCK, CHUNK};
use crate::checkpoint::TensorReader;
use crate::config::Cfg;

/// The name neuronx-cc gives the first tensor a program allocates and returns.
const SAMPLED: &str = "output_0";

/// A lowered decode step: two plans to compile, and the packet that binds them.
pub struct NeuronStep {
    pub decode: StepPlan,
    pub seal: StepPlan,
    pub packet: NeuronPacket,
    cfg: Cfg,
    chip: Chip,
    pack: Packing,
}

/// How the cores share a tensor.
#[derive(Clone, Copy)]
enum Share {
    Core,
    /// One per HBM stack: both of its cores read it at the full rate.
    Stack,
}

struct Use {
    arg: Arg,
    share: Share,
    /// Given the holder's number: a core or a stack.
    kind: Box<dyn Fn(u32) -> Kind>,
}

fn arg(name: &str, dtype: Dtype, shape: &[u32]) -> Arg {
    Arg {
        name: name.into(),
        dtype,
        shape: shape.into(),
        in_place: false,
    }
}

fn experts_args(chip: &Chip, layers: u32) -> Vec<(Arg, String)> {
    let s = &chip.shape;
    let (w, k) = (s.expert_hidden, s.hidden);
    let groups = layers.div_ceil(EXPERT_LAYERS);
    let both = |g: u32| {
        let n = EXPERT_LAYERS.min(layers - g * EXPERT_LAYERS) * s.experts;
        [
            (
                arg(
                    &format!("experts_in_{g}"),
                    Fp8E4m3,
                    &[n, PARTITIONS, 2 * k * w],
                ),
                format!("experts_in.g{g}"),
            ),
            (
                arg(
                    &format!("experts_out_{g}"),
                    Fp8E4m3,
                    &[n, w, k * PARTITIONS],
                ),
                format!("experts_out.g{g}"),
            ),
        ]
    };
    (0..groups).flat_map(both).collect()
}

/// Every tensor of the step, in the order of the executable's parameters.
fn uses(cfg: &Cfg, chip: &Chip, pack: &Packing) -> Vec<Use> {
    let (s, p) = (&chip.shape, PARTITIONS);
    let (k, layers) = (s.hidden, cfg.layers);
    let kind = |k: Kind| move |_: u32| k.clone();
    let weight = |arg: Arg, share: Share, file: Box<dyn Fn(u32) -> String>| Use {
        arg,
        share,
        kind: Box::new(move |i| Kind::Weight { file: file(i) }),
    };
    let per = |name: &'static str, by: &'static str| -> Box<dyn Fn(u32) -> String> {
        Box::new(move |i| format!("{name}.{by}{i}.bin"))
    };
    let same = |name: &'static str| -> Box<dyn Fn(u32) -> String> {
        Box::new(move |_| format!("{name}.bin"))
    };
    let state = |arg: Arg, k: Kind| Use {
        arg,
        share: Share::Core,
        kind: Box::new(kind(k)),
    };
    let scale_columns = s.experts * (4 + k);
    let mut out = vec![
        weight(
            arg("dense", Fp8E4m3, &[p, pack.tiles * p]),
            Share::Core,
            per("dense", "c"),
        ),
        weight(
            arg("constants", Fp32, &[p, pack.columns]),
            Share::Core,
            per("constants", "c"),
        ),
        weight(
            arg("router", Bf16, &[layers, p, k, s.experts]),
            Share::Stack,
            same("router"),
        ),
        weight(
            arg("expert_scale", Fp32, &[layers, p, scale_columns]),
            Share::Stack,
            per("expert_scale", "s"),
        ),
        weight(
            arg("embedding", Bf16, &[cfg.vocab, cfg.hidden]),
            Share::Stack,
            same("embedding"),
        ),
        weight(
            arg("head", Bf16, &[s.vocab_chunks, p, k, CHUNK]),
            Share::Core,
            per("head", "c"),
        ),
        weight(
            arg("rank", Int32, &[1, 2 + s.routed]),
            Share::Core,
            per("rank", "c"),
        ),
        weight(
            arg("core", Fp32, &[p, chip.cores + s.vocab_chunks]),
            Share::Core,
            per("core", "c"),
        ),
    ];
    for (a, file) in experts_args(chip, layers) {
        out.push(weight(
            a,
            Share::Stack,
            Box::new(move |i| format!("{file}.s{i}.bin")),
        ));
    }
    let (ring, blocks) = (s.ring_blocks, s.global_blocks);
    let (sliding, global) = (s.sliding_layers * p, s.global_layers * p);
    let (key, pair) = (s.sliding_head * p, 2 * s.global_head * p);
    let empty = Kind::StateFrom {
        file: "global_scale.bin".into(),
    };
    for (a, k) in [
        (
            arg("sliding_kv", Fp8E4m3, &[sliding * 2 * ring, key]),
            Kind::State,
        ),
        (arg("sliding_open", Bf16, &[sliding, key]), Kind::State),
        (
            arg("sliding_k_scale", Fp32, &[sliding * ring, 1]),
            Kind::State,
        ),
        (
            arg("sliding_v_scale", Fp32, &[sliding * ring, 1]),
            Kind::State,
        ),
        (
            arg("global_kv", Fp8E4m3, &[global * blocks, pair]),
            Kind::State,
        ),
        (arg("global_open", Bf16, &[global, pair]), Kind::State),
        (arg("global_scale", Fp32, &[global * 3 * blocks, 1]), empty),
        (arg("token", Uint32, &[1, 1]), Kind::NextToken),
    ] {
        out.push(state(a, k));
    }
    let table = |name: &'static str, dtype, shape: &[u32], every: u32| {
        let arg = arg(name, dtype, shape);
        let entry = bytes(&arg);
        Use {
            arg,
            share: Share::Core,
            kind: Box::new(move |c| {
                Kind::ByPosition(Table::whole(format!("{name}.c{c}.bin"), every, entry))
            }),
        }
    };
    out.push(table(
        "position",
        Fp32,
        &[p, tables::position_columns(s)],
        1,
    ));
    out.push(table("cache_row", Uint32, &[1, 4], 1));
    out.push(table("seal_row", Int32, &[1, 4], BLOCK));
    out
}

const DECODE_WRITES: [&str; 5] = [
    "sliding_kv",
    "sliding_open",
    "sliding_v_scale",
    "global_open",
    "token",
];
const SEAL_WRITES: [&str; 4] = ["sliding_kv", "sliding_k_scale", "global_kv", "global_scale"];
const SEAL_READS: [&str; 3] = ["sliding_open", "global_open", "seal_row"];

fn bytes(a: &Arg) -> u64 {
    a.shape.iter().map(|d| u64::from(*d)).product::<u64>() * bytes_of(a.dtype)
}

impl NeuronStep {
    pub(super) fn new(
        level: IsaLevel,
        cfg: Cfg,
        chip: Chip,
        spec: &StepSpec,
        decode: Vec<StepOp>,
        seal: Vec<StepOp>,
        pack: Packing,
    ) -> Result<NeuronStep, String> {
        let isa = level.neuron().ok_or("not a NeuronCore")?;
        let uses = uses(&cfg, &chip, &pack);
        let mut tensors = vec![];
        // (argument, core) -> tensor
        let mut held = HashMap::new();
        for u in &uses {
            let holders = match u.share {
                Share::Core => chip.cores,
                Share::Stack => chip.stacks(),
            };
            let first = tensors.len() as u32;
            for i in 0..holders {
                let (name, home) = match u.share {
                    Share::Core => (format!("{}.c{i}", u.arg.name), i),
                    Share::Stack => (format!("{}.s{i}", u.arg.name), i * chip.cores_per_stack),
                };
                tensors.push(PlacedTensor {
                    name,
                    dtype: u.arg.dtype,
                    shape: u.arg.shape.iter().map(|d| u64::from(*d)).collect(),
                    home,
                    kind: (u.kind)(i),
                });
            }
            for core in 0..chip.cores {
                let holder = match u.share {
                    Share::Core => core,
                    Share::Stack => chip.stack(core),
                };
                held.insert((u.arg.name.clone(), core), first + holder);
            }
        }
        let sampled = tensors.len() as u32;
        tensors.extend((0..chip.cores).map(|c| PlacedTensor {
            name: format!("sampled.c{c}"),
            dtype: Uint32,
            shape: vec![1, 1],
            home: c,
            kind: Kind::Sampled,
        }));

        let args = |writes: &[&str], reads: &dyn Fn(&str) -> bool| -> Vec<Arg> {
            let all = uses.iter().map(|u| Arg {
                in_place: writes.contains(&u.arg.name.as_str()),
                ..u.arg.clone()
            });
            all.filter(|a| a.in_place || reads(&a.name)).collect()
        };
        let of_decode = args(&DECODE_WRITES, &|name| name != "seal_row");
        let decode = step_plan(level, &chip, spec, "decode", of_decode, decode);
        let of_seal = args(&SEAL_WRITES, &|name| SEAL_READS.contains(&name));
        let seal = step_plan(level, &chip, spec, "seal", of_seal, seal);

        let program = |role: Role, plan: &StepPlan, collective: bool| {
            let bind = |core: u32| {
                let mut out = vec![];
                for a in &plan.args {
                    let bind = |arg: String, io: Io| Binding {
                        arg,
                        io,
                        tensor: held[&(a.name.clone(), core)],
                        offset: 0,
                        bytes: bytes(a),
                    };
                    if a.in_place {
                        out.push(bind(format!("{}{IN_PLACE}", a.name), Io::In));
                        out.push(bind(a.name.clone(), Io::Out));
                    } else {
                        out.push(bind(a.name.clone(), Io::In));
                    }
                }
                if role == Role::Decode {
                    out.push(Binding {
                        arg: SAMPLED.into(),
                        io: Io::Out,
                        tensor: sampled + core,
                        offset: 0,
                        bytes: u64::from(spec.rows) * 4,
                    });
                }
                out
            };
            Program {
                role,
                rows: spec.rows,
                slots: spec.rows,
                context: spec.context,
                stages: vec![Stage {
                    neff: format!("{}.neff", plan.name),
                    collective,
                    cores: (0..chip.cores).map(bind).collect(),
                }],
            }
        };
        let packet = NeuronPacket {
            version: VERSION,
            target: level.arch_flag().into(),
            cores: chip.cores,
            programs: vec![
                program(Role::Decode, &decode, true),
                program(Role::Seal { block: BLOCK }, &seal, false),
            ],
            tensors,
        };
        packet.check(isa)?;
        let step = NeuronStep {
            decode,
            seal,
            packet,
            cfg,
            chip,
            pack,
        };
        step.check_placement(isa)?;
        Ok(step)
    }

    /// No core reads a weight outside its own stack.
    fn check_placement(&self, isa: &hwspec::aws::isa::NeuronIsa) -> Result<(), String> {
        for s in self.packet.programs.iter().flat_map(|p| &p.stages) {
            for core in 0..self.packet.cores {
                match self.packet.near_bytes(isa, s, core) {
                    Some(0) => {}
                    near => return Err(format!("{} core {core}: {near:?} near bytes", s.neff)),
                }
            }
        }
        Ok(())
    }

    /// `<executable>.plan.json`.
    pub fn plan_file(plan: &StepPlan) -> String {
        format!("{}.plan.json", plan.name)
    }

    /// Write both plans, `packet.json` and every file it names except the executables.
    pub fn write(&self, checkpoint: &Path, dir: &Path) -> Result<(), String> {
        let json = |name: String, value: serde_json::Result<Vec<u8>>| {
            let path = dir.join(name);
            let value = value.map_err(|e| format!("{}: {e}", path.display()))?;
            std::fs::write(&path, value).map_err(|e| format!("{}: {e}", path.display()))
        };
        for plan in [&self.decode, &self.seal] {
            json(Self::plan_file(plan), serde_json::to_vec_pretty(plan))?;
        }
        let files = Files {
            dir,
            expect: self.file_bytes(),
        };
        self.write_tables(&files)?;
        self.write_weights(checkpoint, &files)?;
        json(
            "packet.json".into(),
            serde_json::to_vec_pretty(&self.packet),
        )
    }

    fn file_bytes(&self) -> HashMap<String, u64> {
        let context = self.packet.programs[0].context;
        let size = |t: &PlacedTensor| {
            let bytes = match &t.kind {
                Kind::ByPosition(table) => table.file_bytes(context),
                _ => t.bytes()?,
            };
            Some((t.kind.file()?.to_string(), bytes))
        };
        self.packet.tensors.iter().filter_map(size).collect()
    }

    fn write_tables(&self, files: &Files) -> Result<(), String> {
        let (chip, context) = (&self.chip, self.packet.programs[0].context);
        let ints = |v: &[i32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let put = |name: String, bytes: Vec<u8>| {
            files.put(&name, |out| {
                out.write_all(&bytes).map_err(|e| e.to_string())
            })
        };
        for c in 0..chip.cores {
            let position = |p| le_bytes(&tables::position(&self.cfg, chip, c, p));
            put(
                format!("position.c{c}.bin"),
                (0..context).flat_map(position).collect(),
            )?;
            let row = |p| tables::cache_row(&chip.shape, p).map(|v| v as i32);
            put(
                format!("cache_row.c{c}.bin"),
                ints(&(0..context).flat_map(row).collect::<Vec<_>>()),
            )?;
            let row = |b| tables::seal_row(chip, c, b);
            put(
                format!("seal_row.c{c}.bin"),
                ints(&(0..context / BLOCK).flat_map(row).collect::<Vec<_>>()),
            )?;
            put(format!("rank.c{c}.bin"), ints(&tables::rank(chip, c)))?;
            put(format!("core.c{c}.bin"), le_bytes(&tables::core(chip, c)))?;
        }
        // Key scale, ln(value scale) and 1 / value scale of each block, per layer and partition.
        let blocks = chip.shape.global_blocks as usize;
        let rows = (chip.shape.global_layers * PARTITIONS) as usize;
        let empty = [0.0, tables::EMPTY_BLOCK, 0.0];
        let row: Vec<f32> = empty.iter().flat_map(|v| vec![*v; blocks]).collect();
        put("global_scale.bin".into(), le_bytes(&row.repeat(rows)))
    }

    fn write_weights(&self, checkpoint: &Path, files: &Files) -> Result<(), String> {
        let checkpoint = TensorReader::open(checkpoint)?;
        let packer = Packer {
            checkpoint: &checkpoint,
            chip: &self.chip,
            prefix: &self.cfg.prefix,
            layers: self.cfg.layers,
            halved: halved(),
        };
        let raw = |name: String, bytes: &[u8]| {
            files.put(&name, |out| out.write_all(bytes).map_err(|e| e.to_string()))
        };
        for (c, t) in packer.constants(&self.pack)?.iter().enumerate() {
            raw(format!("constants.c{c}.bin"), &le_bytes(t))?;
        }
        for (c, t) in packer.dense(&self.pack)?.iter().enumerate() {
            raw(format!("dense.c{c}.bin"), t)?;
        }
        files.put("router.bin", |out| packer.router(out))?;
        files.put("embedding.bin", |out| packer.embedding(out))?;
        let (packer, layers) = (&packer, self.cfg.layers);
        std::thread::scope(|s| {
            let mut jobs = vec![];
            for c in 0..self.chip.cores {
                jobs.push(s.spawn(move || {
                    files.put(&format!("head.c{c}.bin"), |out| packer.head(c, out))
                }));
            }
            for q in 0..self.chip.stacks() {
                jobs.push(s.spawn(move || {
                    let name = format!("expert_scale.s{q}.bin");
                    files.put(&name, |out| packer.expert_scale(q, out))
                }));
                for g in 0..layers.div_ceil(EXPERT_LAYERS) {
                    jobs.push(s.spawn(move || {
                        let first = g * EXPERT_LAYERS;
                        let of = first..layers.min(first + EXPERT_LAYERS);
                        let names = ["in", "out"].map(|d| format!("experts_{d}.g{g}.s{q}.bin"));
                        files.put_all(&[&names[0], &names[1]], |out| {
                            let (into, back) = out.split_at_mut(1);
                            packer.experts(q, of, &mut into[0], &mut back[0])
                        })
                    }));
                }
            }
            jobs.into_iter()
                .try_for_each(|j| j.join().map_err(|_| "a packing thread panicked")?)
        })
    }

    /// Checkpoint weights behind the fused ops, by rewrite node.
    pub fn fused_sites(&self) -> BTreeSet<(&str, &str)> {
        let sites = self.decode.ops.iter().flat_map(|o| &o.fused);
        sites
            .map(|s| (s.node.as_str(), s.weight.as_str()))
            .collect()
    }
}
