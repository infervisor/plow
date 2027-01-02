//! The packet of the decode steps: which HBM stack holds each tensor and what every core binds.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use hwspec::aws::isa::Dtype::{self, Bf16, Fp32, Fp8E4m3, Int32, Uint32};
use hwspec::aws::isa::{NeuronIsa, PARTITIONS};
use hwspec::IsaLevel;
use plow_asset::neuron_packet::{
    Binding, Kind, Limit, NeuronPacket, PlacedTensor, Program, Role, Stage, Table, IN_PLACE,
    VERSION,
};
use plow_asset::step_plan::{Arg, Cache, Op, Span, StepOp, StepPlan, RANK_COLUMNS};
use plow_asset::tile_program::{bytes_of, Io};

use super::tables::{self, StoreColumn, CACHE_COLUMNS, SEAL_COLUMNS, SLOT_COLUMNS, STORE_COLUMNS};
use super::weights::{halved, le_bytes, Files, Packer, Packing, EXPERT_LAYERS};
use super::{step_plan, Chip, ExpertSlots, Experts, Step, StepSpec, BLOCK, CHUNK, TOP_K};
use crate::checkpoint::TensorReader;
use crate::config::Cfg;

/// The name neuronx-cc gives the first tensor a program allocates and returns.
const SAMPLED: &str = "output_0";
/// Before a cache's name: its copies.
const KEPT: &str = "kept_";

/// The lowered decode steps: the plans to compile, and the packet that binds them.
pub struct NeuronStep {
    pub plans: Vec<StepPlan>,
    pub packet: NeuronPacket,
    cfg: Cfg,
    rungs: Vec<Chip>,
    context: u32,
    entries: u32,
    pack: Packing,
}

/// How the cores share a tensor.
#[derive(Clone, Copy)]
enum Share {
    Core,
    /// One per HBM stack: both of its cores read it at the full rate.
    Stack,
}

/// What a program sees under an argument's name.
struct Use {
    /// The tensor's name in the packet, before its holder's.
    tensor: String,
    dtype: Dtype,
    shape: Vec<u32>,
    share: Share,
    /// Given the holder's number: a core or a stack.
    kind: Box<dyn Fn(u32) -> Kind>,
}

fn used(
    name: &str,
    dtype: Dtype,
    shape: &[u32],
    share: Share,
    kind: Box<dyn Fn(u32) -> Kind>,
) -> Use {
    Use {
        tensor: name.into(),
        dtype,
        shape: shape.into(),
        share,
        kind,
    }
}

fn elements(shape: &[u32]) -> u64 {
    shape.iter().map(|d| u64::from(*d)).product()
}

/// The arguments an op reads and those it updates in place.
fn touches(op: &Op) -> (Vec<String>, Vec<String>) {
    let (reads, writes): (Vec<&str>, Vec<&str>) = match op {
        Op::StepInputs { by_slot } => {
            let mut reads = vec!["position", "cache_row", "rank"];
            reads.extend(by_slot.then_some("load_row"));
            (reads, vec![])
        }
        Op::Receive { values } => (values.iter().map(String::as_str).collect(), vec![]),
        Op::Send { values } => (vec![], values.iter().map(String::as_str).collect()),
        Op::Embedding { .. } => (vec!["embedding", "token"], vec![]),
        Op::LayerInputs {
            cache,
            open,
            expert_scales,
            ..
        } => {
            let (scales, block) = match cache {
                Cache::Sliding(_) => (&["sliding_k_scale", "sliding_v_scale"][..], "sliding_open"),
                Cache::Global(_) => (&["global_scale"][..], "global_open"),
            };
            let mut reads = [&["constants", "router"], scales].concat();
            reads.extend(open.then_some(block));
            reads.extend(expert_scales.then_some("scale_by_expert"));
            (reads, vec![])
        }
        Op::NormInputs { .. } => (vec!["constants"], vec![]),
        Op::HeadInputs { .. } => (vec!["constants", "core", "head"], vec![]),
        Op::Linear { .. } | Op::GatedLinear { .. } => (vec!["dense"], vec![]),
        Op::AttentionSliding { .. } => (vec!["sliding_kv", "sliding_open"], vec![]),
        Op::AttentionGlobal { .. } => (vec!["global_kv", "global_open"], vec![]),
        Op::AppendSliding { .. } => (
            vec![],
            vec!["sliding_kv", "sliding_open", "sliding_v_scale"],
        ),
        Op::AppendGlobal { .. } => (vec![], vec!["global_open"]),
        Op::FetchExperts { experts } | Op::ListExperts { experts, .. } => {
            let with: &[&str] = match op {
                Op::FetchExperts { .. } => &["expert_scale"],
                _ => &["expert_numbers", "expert_places", "slot_select"],
            };
            let weights = ["in", "out"].map(|d| format!("experts_{d}_{}", experts.tensor));
            let with = with.iter().map(|name| name.to_string());
            return (weights.into_iter().chain(with).collect(), vec![]);
        }
        Op::NextToken { .. } => (vec!["draw"], vec!["token"]),
        Op::KeepHidden { .. } => (vec![], vec!["final"]),
        Op::SealSliding { .. } => (
            vec!["sliding_open", "seal_row"],
            vec!["sliding_kv", "sliding_k_scale"],
        ),
        Op::SealGlobal { .. } => (
            vec!["global_open", "seal_row"],
            vec!["global_kv", "global_scale"],
        ),
        Op::Truncate { .. } => (vec!["keep", "slot_row"], vec!["global_scale"]),
        Op::CopySlot { from, to, .. } => (vec![&from.tensor, "store_row"], vec![&to.tensor]),
        Op::Norm { .. }
        | Op::NormRopeSliding { .. }
        | Op::NormRopeGlobal { .. }
        | Op::Exchange { .. }
        | Op::NormResidualNorm { .. }
        | Op::Router { .. }
        | Op::RoutedExperts { .. }
        | Op::ListedExperts { .. }
        | Op::NormPairAdd { .. }
        | Op::NormResidualScaleNorm { .. }
        | Op::Head { .. } => (vec![], vec![]),
    };
    let own = |names: Vec<&str>| names.into_iter().map(String::from).collect();
    (own(reads), own(writes))
}

/// The packet under construction.
struct Builder<'a> {
    level: IsaLevel,
    cfg: &'a Cfg,
    pack: &'a Packing,
    context: u32,
    tensors: Vec<PlacedTensor>,
    index: HashMap<String, u32>,
    plans: Vec<StepPlan>,
    programs: Vec<Program>,
}

/// A program to add: its caches are `chip`'s.
struct Spec<'a> {
    role: Role,
    name: String,
    chip: &'a Chip,
    /// Rows of a run.
    rows: u32,
    slots: Option<ExpertSlots>,
    stages: Vec<Vec<StepOp>>,
}

impl Spec<'_> {
    fn entries(&self) -> Option<u32> {
        match self.role {
            Role::Save { entries } | Role::Load { entries } => Some(entries),
            _ => None,
        }
    }
}

impl Builder<'_> {
    /// The cache `name` of `chip`, as `NeuronPacket` and the executable both shape it.
    fn cache(&self, name: &str, chip: &Chip) -> Option<Use> {
        let (s, p, n) = (&chip.shape, PARTITIONS, chip.slots);
        let (sliding, global) = (s.sliding_layers * p * n, s.global_layers * p * n);
        let (key, pair) = (s.sliding_head * p, 2 * s.global_head * p);
        let (ring, blocks) = (s.ring_blocks, s.global_blocks);
        let (dtype, shape) = match name {
            "sliding_kv" => (Fp8E4m3, [sliding * 2 * ring, key]),
            "sliding_open" => (Bf16, [sliding, key]),
            "sliding_k_scale" | "sliding_v_scale" => (Fp32, [sliding * ring, 1]),
            "global_kv" => (Fp8E4m3, [global * blocks, pair]),
            "global_open" => (Bf16, [global, pair]),
            "global_scale" => (Fp32, [global * 3 * blocks, 1]),
            "token" => (Uint32, [n, 1]),
            _ => return None,
        };
        let file = format!("global_scale.r{n}.bin");
        let kind = match name {
            "global_scale" => Kind::StateFrom { file },
            "token" => Kind::NextToken,
            _ => Kind::State,
        };
        let holder = Box::new(move |_| kind.clone());
        Some(used(
            &format!("{name}.r{n}"),
            dtype,
            &shape,
            Share::Core,
            holder,
        ))
    }

    /// The copies `name` of a cache, one behind the other, each shaped as the cache of a single slot.
    fn copies(&self, name: &str, spec: &Spec) -> Option<Use> {
        let one = Chip {
            slots: 1,
            ..*spec.chip
        };
        let (entries, one) = (spec.entries()?, self.cache(name.strip_prefix(KEPT)?, &one)?);
        Some(used(
            &format!("{name}.n{entries}"),
            one.dtype,
            &[entries * one.shape[0], one.shape[1]],
            Share::Core,
            Box::new(|_| Kind::Copies),
        ))
    }

    fn weight(&self, name: &str, spec: &Spec) -> Option<Use> {
        let chip = spec.chip;
        let (s, p) = (&chip.shape, PARTITIONS);
        let (k, layers, n) = (s.hidden, self.cfg.layers, chip.rows);
        let own = name.to_string();
        let per = |by: &'static str| -> Box<dyn Fn(u32) -> Kind> {
            Box::new(move |i| Kind::Weight {
                file: format!("{own}.{by}{i}.bin"),
            })
        };
        let file = format!("{name}.bin");
        let same: Box<dyn Fn(u32) -> Kind> = Box::new(move |_| Kind::Weight { file: file.clone() });
        let (core, stack) = (Share::Core, Share::Stack);
        Some(match name {
            "dense" => used(name, Fp8E4m3, &[p, self.pack.tiles * p], core, per("c")),
            "constants" => used(name, Fp32, &[p, self.pack.columns], core, per("c")),
            "router" => used(name, Bf16, &[layers, p, k, s.experts], stack, same),
            "embedding" => used(name, Bf16, &[self.cfg.vocab, self.cfg.hidden], stack, same),
            "head" => used(name, Bf16, &[s.vocab_chunks, p, k, CHUNK], core, per("c")),
            "core" => used(
                name,
                Fp32,
                &[p, chip.cores + s.vocab_chunks],
                core,
                per("c"),
            ),
            "rank" => {
                let file = move |c| Kind::Weight {
                    file: format!("rank.r{n}.c{c}.bin"),
                };
                let shape = [1, RANK_COLUMNS + s.routed];
                used(&format!("rank.r{n}"), Int32, &shape, core, Box::new(file))
            }
            "slot_select" => used(
                name,
                Fp8E4m3,
                &[p, s.experts / chip.cores_per_stack * p],
                stack,
                same,
            ),
            "expert_numbers" => used(name, Bf16, &[p, tables::NUMBER_TILES * p], stack, same),
            "expert_places" => {
                let (slots, half) = (spec.slots?.all, chip.cores_per_stack);
                let file = move |c| Kind::Weight {
                    file: format!("expert_places.r{n}.n{slots}.h{}.bin", c % half),
                };
                let shape = [p, tables::PLACE_COLUMNS * slots];
                used(
                    &format!("{name}.r{n}.n{slots}"),
                    Fp32,
                    &shape,
                    core,
                    Box::new(file),
                )
            }
            "scale_by_expert" => used(
                name,
                Fp32,
                &[layers * s.experts, (4 + k) * p],
                stack,
                per("s"),
            ),
            "expert_scale" => {
                let shape = [layers * p * s.experts, 4 + k];
                used(name, Fp32, &shape, stack, per("s"))
            }
            _ => {
                let (into, group) = match name.strip_prefix("experts_in_") {
                    Some(g) => (true, g),
                    None => (false, name.strip_prefix("experts_out_")?),
                };
                let group: u32 = group.parse().ok()?;
                let n = EXPERT_LAYERS.min(layers - group * EXPERT_LAYERS) * s.experts;
                let shape = match into {
                    true => [n, p, 2 * k * s.expert_hidden],
                    false => [n, s.expert_hidden, k * p],
                };
                used(name, Fp8E4m3, &shape, stack, per("s"))
            }
        })
    }

    /// What the host writes for a run of `spec`. Every program has its own.
    fn host(&self, name: &str, spec: &Spec) -> Option<Use> {
        let (chip, context) = (*spec.chip, self.context);
        let (rows, n) = (chip.rows, chip.slots);
        let group = move |c| chip.group_rank(c);
        let blocks = chip.shape.global_blocks;
        type PerCore = Box<dyn Fn(u32) -> Table>;
        let (dtype, shape, table): (_, _, PerCore) = match name {
            "position" => (
                Fp32,
                [PARTITIONS, tables::position_columns(&chip)],
                Box::new(move |c| tables::position_table(&chip, group(c))),
            ),
            "cache_row" => (
                Uint32,
                [rows, CACHE_COLUMNS],
                Box::new(move |c| {
                    let file = format!("cache_row.r{n}.g{}.bin", group(c));
                    tables::by_slot(file, n, rows, CACHE_COLUMNS, 1)
                }),
            ),
            "load_row" => (
                Int32,
                [1, tables::load_columns(&chip)],
                Box::new(move |c| {
                    let file = format!("slot_row.r{n}.g{}.bin", group(c));
                    tables::load_row(&chip, group(c), file, context)
                }),
            ),
            "seal_row" => (
                Int32,
                [1, SEAL_COLUMNS],
                Box::new(move |c| {
                    let file = format!("seal_row.r{n}.g{}.bin", group(c));
                    tables::by_slot(file, n, 1, SEAL_COLUMNS, BLOCK)
                }),
            ),
            "slot_row" => (
                Int32,
                [1, SLOT_COLUMNS],
                Box::new(move |c| {
                    let file = format!("slot_row.r{n}.g{}.bin", group(c));
                    tables::by_slot(file, n, 1, SLOT_COLUMNS, context)
                }),
            ),
            "store_row" => {
                let file = format!("store_row.r{n}.n{}.bin", spec.entries()?);
                let table = move |_| tables::by_slot(file.clone(), n, 1, STORE_COLUMNS, 1);
                (Int32, [1, STORE_COLUMNS], Box::new(table))
            }
            "keep" => (
                Fp32,
                [PARTITIONS, 2 * blocks],
                Box::new(move |c| tables::keep_table(&chip, group(c))),
            ),
            _ => return None,
        };
        let holder = Box::new(move |c| Kind::ByPosition(table(c)));
        let tensor = format!("{name}.{}", spec.name);
        Some(used(&tensor, dtype, &shape, Share::Core, holder))
    }

    fn find(&self, name: &str, spec: &Spec) -> Result<Use, String> {
        let (chip, n) = (spec.chip, spec.chip.rows);
        let scratch = |dtype, shape: &[u32]| {
            let kind = Box::new(|_| Kind::Scratch);
            used(&format!("{name}.r{n}"), dtype, shape, Share::Core, kind)
        };
        let found = match name {
            "draw" => {
                let kind = Box::new(|_| Kind::Draw { top_k: TOP_K });
                let tensor = format!("draw.{}", spec.name);
                Some(used(&tensor, Fp32, &[n, 4], Share::Core, kind))
            }
            "hidden" => Some(scratch(Fp32, &[PARTITIONS, chip.shape.hidden, n])),
            "normed" | "final" => Some(scratch(Bf16, &[PARTITIONS, chip.shape.hidden, n])),
            "needed" => Some(scratch(Fp32, &[PARTITIONS, 1])),
            _ => self
                .cache(name, chip)
                .or_else(|| self.copies(name, spec))
                .or_else(|| self.host(name, spec))
                .or_else(|| self.weight(name, spec)),
        };
        found.ok_or_else(|| format!("{}: no tensor for {name}", spec.name))
    }

    /// The tensor `holder` keeps of `u`, placed on its first use.
    fn place(&mut self, u: &Use, holder: u32, chip: &Chip) -> u32 {
        let (name, home) = match u.share {
            Share::Core => (format!("{}.c{holder}", u.tensor), holder),
            Share::Stack => (
                format!("{}.s{holder}", u.tensor),
                holder * chip.cores_per_stack,
            ),
        };
        let next = self.tensors.len() as u32;
        let at = *self.index.entry(name.clone()).or_insert(next);
        if at == next {
            self.tensors.push(PlacedTensor {
                name,
                dtype: u.dtype,
                shape: u.shape.iter().map(|d| u64::from(*d)).collect(),
                home,
                kind: (u.kind)(holder),
            });
        }
        at
    }

    fn program(&mut self, spec: Spec) -> Result<(), String> {
        let (chip, count) = (spec.chip, spec.stages.len());
        // The step that is right for any batch follows one that is not.
        let limit = spec.slots.and_then(|s| s.limit(chip)).map(|most| Limit {
            most,
            exact: self.programs.len() as u32 + 1,
        });
        let mut stages = vec![];
        for (i, ops) in spec.stages.iter().enumerate() {
            let (mut args, mut writes) = (vec![], BTreeSet::new());
            for op in ops {
                let (read, written) = touches(&op.op);
                writes.extend(written.iter().cloned());
                for name in read.into_iter().chain(written) {
                    if !args.contains(&name) {
                        args.push(name);
                    }
                }
            }
            let part = if count > 1 {
                format!("_{i}")
            } else {
                String::new()
            };
            let name = format!("{}_c{}{part}", spec.name, self.context);
            let mut cores = vec![vec![]; chip.cores as usize];
            let mut listed = vec![];
            for arg in args {
                let u = self.find(&arg, &spec)?;
                let in_place = writes.contains(&arg);
                for (core, bindings) in (0..).zip(&mut cores) {
                    let holder = match u.share {
                        Share::Core => core,
                        Share::Stack => chip.stack(core),
                    };
                    let size = bytes_of(u.dtype);
                    let bind = |arg: String, io: Io, tensor: u32| Binding {
                        arg,
                        io,
                        tensor,
                        offset: 0,
                        bytes: elements(&u.shape) * size,
                    };
                    let tensor = self.place(&u, holder, chip);
                    if in_place {
                        bindings.push(bind(format!("{arg}{IN_PLACE}"), Io::In, tensor));
                        bindings.push(bind(arg.clone(), Io::Out, tensor));
                    } else {
                        bindings.push(bind(arg.clone(), Io::In, tensor));
                    }
                }
                listed.push(Arg {
                    name: arg,
                    dtype: u.dtype,
                    shape: u.shape,
                    in_place,
                });
            }
            let samples = |o: &StepOp| matches!(o.op, Op::NextToken { .. });
            if ops.iter().any(samples) {
                let kind = Box::new(|_| Kind::Sampled);
                let values = chip.rows + u32::from(limit.is_some());
                let out = format!("sampled.{}", spec.name);
                let u = used(&out, Uint32, &[values, 1], Share::Core, kind);
                for (core, bindings) in (0..).zip(&mut cores) {
                    bindings.push(Binding {
                        arg: SAMPLED.into(),
                        io: Io::Out,
                        tensor: self.place(&u, core, chip),
                        offset: 0,
                        bytes: u64::from(values) * 4,
                    });
                }
            }
            let exchanges = |o: &StepOp| matches!(o.op, Op::Exchange { .. }) || samples(o);
            stages.push(Stage {
                neff: format!("{name}.neff"),
                short: Vec::new(),
                collective: ops.iter().any(exchanges),
                cores,
            });
            let ops = ops.clone();
            let plan = step_plan(self.level, chip, self.context, name, listed, ops);
            self.plans.push(plan);
        }
        self.programs.push(Program {
            role: spec.role,
            limit,
            rows: spec.rows,
            slots: chip.slots,
            context: self.context,
            stages,
        });
        Ok(())
    }
}

fn unfused(ops: impl IntoIterator<Item = Op>) -> Vec<Vec<StepOp>> {
    let op = |op| StepOp {
        layer: None,
        fused: vec![],
        op,
    };
    vec![ops.into_iter().map(op).collect()]
}

/// The whole blocks of a sequence, from its caches to a copy of them or back.
fn copied(chip: &Chip, save: bool) -> Vec<Op> {
    use StoreColumn::*;
    let (s, n) = (&chip.shape, chip.slots);
    let (sliding, global) = (s.sliding_layers, s.global_layers);
    let (ring, blocks) = (s.ring_blocks, s.global_blocks);
    let kv = 2 * ring * s.sliding_head * BLOCK;
    let pair = 2 * blocks * s.global_head * BLOCK;
    let scale = [Scale, KeptScale];
    // Layers, planes of each, elements per partition and plane, slots that share a partition, columns.
    let parts = [
        ("sliding_kv", sliding, 1, kv, s.slot_group, [Kv, KeptKv]),
        ("sliding_k_scale", sliding, 1, ring, n, scale),
        ("sliding_v_scale", sliding, 1, ring, n, scale),
        ("global_kv", global, 1, pair, n, [Global, KeptGlobal]),
        (
            "global_scale",
            global,
            3,
            blocks,
            n,
            [Global, KeptGlobalScale],
        ),
    ];
    let mut out = vec![];
    for (name, layers, planes, width, together, [slot, entry]) in parts {
        for i in 0..layers * planes {
            let span = |tensor: String, together: u32, groups: u32, row: StoreColumn| {
                // Planes of a layer interleave within a partition.
                let plane = together * width;
                let step = plane * planes;
                Span {
                    tensor,
                    at: i / planes * groups * BLOCK * step + i % planes * plane,
                    step,
                    row: row as u32,
                }
            };
            let cache = span(name.into(), together, n / together, slot);
            let copy = span(format!("{KEPT}{name}"), 1, 1, entry);
            let (from, to) = if save { (cache, copy) } else { (copy, cache) };
            out.push(Op::CopySlot {
                from,
                to,
                count: BLOCK,
                width,
            });
        }
    }
    out
}

fn slots(layers: u32, op: impl Fn(u32) -> Op) -> impl Iterator<Item = Op> {
    (0..layers).map(op)
}

impl NeuronStep {
    pub(super) fn new(
        level: IsaLevel,
        cfg: Cfg,
        rungs: Vec<Chip>,
        spec: &StepSpec,
        steps: Vec<Vec<Step>>,
        pack: Packing,
    ) -> Result<NeuronStep, String> {
        let (context, entries) = (spec.context, spec.entries);
        let isa = level.neuron().ok_or("not a NeuronCore")?;
        let mut b = Builder {
            level,
            cfg: &cfg,
            pack: &pack,
            context,
            tensors: vec![],
            index: HashMap::new(),
            plans: vec![],
            programs: vec![],
        };
        for (chip, steps) in rungs.iter().zip(steps) {
            let (s, n) = (&chip.shape, chip.rows);
            let program = |role, name: &str, rows, stages| Spec {
                role,
                name: format!("{name}_r{n}"),
                chip,
                rows,
                slots: None,
                stages,
            };
            for Step { experts, stages } in steps {
                let slots = match experts {
                    Experts::Listed(slots) => Some(slots),
                    Experts::Routed => None,
                };
                let limited = slots.is_some_and(|s| s.limit(chip).is_some());
                let name = if limited { "decode_listed" } else { "decode" };
                b.program(Spec {
                    slots,
                    ..program(Role::Decode, name, n, stages)
                })?;
            }
            if chip.slots != n {
                continue;
            }
            let seal = slots(s.sliding_layers, |slot| Op::SealSliding { slot })
                .chain(slots(s.global_layers, |slot| Op::SealGlobal { slot }));
            b.program(program(
                Role::Seal { block: BLOCK },
                "seal",
                1,
                unfused(seal),
            ))?;
            let cut = slots(s.global_layers, |slot| Op::Truncate { slot });
            let role = Role::Truncate { block: BLOCK };
            b.program(program(role, "truncate", 1, unfused(cut)))?;
            if entries > 0 {
                let (save, load) = (Role::Save { entries }, Role::Load { entries });
                for (role, name) in [(save, "save"), (load, "load")] {
                    let ops = unfused(copied(chip, role == save));
                    b.program(program(role, &format!("{name}_n{entries}"), 1, ops))?;
                }
            }
        }
        let Builder {
            tensors,
            plans,
            programs,
            ..
        } = b;
        let packet = NeuronPacket {
            version: VERSION,
            target: level.arch_flag().into(),
            cores: rungs[0].cores,
            programs,
            tensors,
        };
        packet.check(isa)?;
        let step = NeuronStep {
            plans,
            packet,
            cfg,
            rungs,
            context,
            entries,
            pack,
        };
        step.check_placement(isa)?;
        Ok(step)
    }

    /// No core reads a weight outside its own stack.
    fn check_placement(&self, isa: &NeuronIsa) -> Result<(), String> {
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

    /// Bytes each HBM stack holds.
    pub fn stack_bytes(&self) -> Vec<u64> {
        let chip = &self.rungs[0];
        let mut out = vec![0; chip.stacks() as usize];
        for t in &self.packet.tensors {
            out[chip.stack(t.home) as usize] += t.bytes().unwrap_or(0);
        }
        out
    }

    /// `<executable>.plan.json`.
    pub fn plan_file(plan: &StepPlan) -> String {
        format!("{}.plan.json", plan.name)
    }

    /// Write the plans, `packet.json` and every file it names except the executables. Those and the packet of an
    /// earlier emission go first: beside new weights of the same size they would load.
    pub fn write(&self, checkpoint: &Path, dir: &Path) -> Result<(), String> {
        let weights = TensorReader::open(checkpoint)?;
        if let Some(head) = ["lm_head.weight", "model.lm_head.weight"]
            .into_iter()
            .find(|name| weights.has_tensor(name))
        {
            return Err(format!("{head}: the decode step covers a tied head only"));
        }
        if crate::checkpoint::header_only_dir(checkpoint) {
            return Err(format!("{}: no tensor data", checkpoint.display()));
        }
        let stages = self.packet.programs.iter().flat_map(|p| &p.stages);
        for stale in ["packet.json"]
            .into_iter()
            .chain(stages.flat_map(|s| s.neffs()))
        {
            match std::fs::remove_file(dir.join(stale)) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                    return Err(format!("{stale}: {e}"));
                }
                _ => {}
            }
        }
        let json = |name: String, value: serde_json::Result<Vec<u8>>| {
            let path = dir.join(name);
            let value = value.map_err(|e| format!("{}: {e}", path.display()))?;
            std::fs::write(&path, value).map_err(|e| format!("{}: {e}", path.display()))
        };
        for plan in &self.plans {
            json(Self::plan_file(plan), serde_json::to_vec_pretty(plan))?;
        }
        let files = Files {
            dir,
            expect: self.file_bytes(),
        };
        self.write_tables(&files)?;
        self.write_weights(&weights, &files)?;
        json(
            "packet.json".into(),
            serde_json::to_vec_pretty(&self.packet),
        )
    }

    pub(super) fn file_bytes(&self) -> HashMap<String, u64> {
        let mut out = HashMap::new();
        for p in &self.packet.programs {
            for b in p.stages.iter().flat_map(|s| s.cores.iter().flatten()) {
                let t = &self.packet.tensors[b.tensor as usize];
                let bytes = match &t.kind {
                    Kind::ByPosition(table) => Some(table.file_bytes(p.last())),
                    _ => t.bytes(),
                };
                out.extend(t.kind.file().map(String::from).zip(bytes));
            }
        }
        out
    }

    /// Files of the packet that no checkpoint tensor is behind.
    pub(super) fn tables(&self) -> BTreeMap<String, Vec<u8>> {
        let (chip, context) = (&self.rungs[0], self.context);
        fn ints<const N: usize>(rows: impl Iterator<Item = [u32; N]>) -> Vec<u8> {
            rows.flatten().flat_map(|v| v.to_le_bytes()).collect()
        }
        let mut out = BTreeMap::new();
        let position = |p| tables::position(&self.cfg, &chip.shape, p);
        let positions = (0..context).map(position);
        let positions = positions.chain([tables::no_position(&chip.shape)]);
        out.insert(
            "position.bin".into(),
            positions.flat_map(|p| le_bytes(&p)).collect(),
        );
        for c in 0..chip.cores {
            out.insert(format!("core.c{c}.bin"), le_bytes(&tables::core(chip, c)));
        }
        out.insert("slot_select.bin".into(), tables::slot_select(chip));
        for g in 0..chip.cores_per_half {
            let keep = |cut| le_bytes(&tables::keep(chip, g, cut));
            let all = (0..=context / BLOCK).flat_map(keep).collect();
            out.insert(format!("keep.g{g}.bin"), all);
        }
        let numbers = tables::expert_numbers(chip);
        let bf16 = |v: &f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
        out.insert(
            "expert_numbers.bin".into(),
            numbers.iter().flat_map(bf16).collect(),
        );
        for chip in &self.rungs {
            let n = chip.rows;
            for slots in ExpertSlots::of(chip) {
                for h in 0..chip.cores_per_stack {
                    let places = tables::expert_places(chip, h, slots);
                    let name = format!("expert_places.r{n}.n{}.h{h}.bin", slots.all);
                    out.insert(name, le_bytes(&places));
                }
            }
            for c in 0..chip.cores {
                let rank = tables::rank(chip, c);
                let bytes = rank.iter().flat_map(|v| v.to_le_bytes()).collect();
                out.insert(format!("rank.r{n}.c{c}.bin"), bytes);
            }
            if chip.slots != n {
                continue;
            }
            for g in 0..chip.cores_per_half {
                let rows = |p| (0..n).map(move |slot| tables::cache_row(chip, g, slot, p));
                out.insert(
                    format!("cache_row.r{n}.g{g}.bin"),
                    ints((0..context).map(Some).chain([None]).flat_map(rows)),
                );
                let rows = |b| (0..n).map(move |slot| tables::seal_row(chip, g, slot, b));
                out.insert(
                    format!("seal_row.r{n}.g{g}.bin"),
                    ints((0..=context / BLOCK).flat_map(rows)),
                );
                // One entry for every position below the context, and the last.
                let rows = (0..2 * n).map(|i| tables::slot_row(chip, g, i % n));
                out.insert(format!("slot_row.r{n}.g{g}.bin"), ints(rows));
            }
            if self.entries > 0 {
                let rows = |e| (0..n).map(move |slot| tables::store_row(chip, slot, e));
                out.insert(
                    format!("store_row.r{n}.n{}.bin", self.entries),
                    ints((0..self.entries).flat_map(rows)),
                );
            }
            // Key scale, ln(value scale) and 1 / value scale of each block, per layer, partition and row.
            let blocks = (n * chip.shape.global_blocks) as usize;
            let rows = (chip.shape.global_layers * PARTITIONS) as usize;
            let empty = [0.0, tables::MASKED_BLOCK, 0.0];
            let row: Vec<f32> = empty.iter().flat_map(|v| vec![*v; blocks]).collect();
            out.insert(
                format!("global_scale.r{n}.bin"),
                le_bytes(&row.repeat(rows)),
            );
        }
        out
    }

    fn write_tables(&self, files: &Files) -> Result<(), String> {
        for (name, bytes) in self.tables() {
            if files.expect.contains_key(&name) {
                files.put(&name, |out| {
                    out.write_all(&bytes).map_err(|e| e.to_string())
                })?;
            }
        }
        Ok(())
    }

    fn write_weights(&self, checkpoint: &TensorReader, files: &Files) -> Result<(), String> {
        let packer = Packer {
            checkpoint,
            chip: &self.rungs[0],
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
            for c in 0..self.rungs[0].cores {
                jobs.push(s.spawn(move || {
                    files.put(&format!("head.c{c}.bin"), |out| packer.head(c, out))
                }));
            }
            for q in 0..self.rungs[0].stacks() {
                for (name, by_expert) in [("expert_scale", false), ("scale_by_expert", true)] {
                    let name = format!("{name}.s{q}.bin");
                    if files.expect.contains_key(&name) {
                        jobs.push(s.spawn(move || {
                            files.put(&name, |out| packer.expert_scale(q, by_expert, out))
                        }));
                    }
                }
                for g in 0..layers.div_ceil(EXPERT_LAYERS) {
                    jobs.push(s.spawn(move || {
                        let first = g * EXPERT_LAYERS;
                        let of = first..layers.min(first + EXPERT_LAYERS);
                        let names = ["in", "out"].map(|d| format!("experts_{d}_{g}.s{q}.bin"));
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
        let sites = self.plans.iter().flat_map(|p| &p.ops);
        sites
            .flat_map(|o| &o.fused)
            .map(|s| (s.node.as_str(), s.weight.as_str()))
            .collect()
    }
}
