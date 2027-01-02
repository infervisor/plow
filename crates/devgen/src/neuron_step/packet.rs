//! The packet of the decode steps: which HBM stack holds each tensor and what every core binds.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use hwspec::aws::isa::Dtype::{self, Bf16, Fp32, Fp8E4m3, Int32, Uint32};
use hwspec::aws::isa::{NeuronIsa, PARTITIONS};
use hwspec::IsaLevel;
use plow_asset::neuron_bundle::PACKED_WEIGHTS;
use plow_asset::neuron_packet::{
    Binding, Kind, Limit, NeuronPacket, PlacedTensor, Program, Role, Short, Stage, Table,
    TileState, IN_PLACE, VERSION,
};
use plow_asset::neuron_weights::{
    bf16_bytes, halved, le_bytes, piece_columns, whole_columns, Files, Layout, PackedWeights,
    Packer, Packing, WholeExperts, DENSE_BY_ROW, EXPERT_LAYERS, SCALES_BY_ROW,
};
use plow_asset::step_plan::{Arg, Cache, Op, Span, StepOp, StepPlan, RANK_COLUMNS};
use plow_asset::tile_program::{bytes_of, Io};

use super::tables::{self, StoreColumn, CACHE_COLUMNS, SEAL_COLUMNS, SLOT_COLUMNS, STORE_COLUMNS};
use super::tiles::{self, Form, Run, INDEX_COLUMNS};
use super::whole;
use super::{step_plan, Chip, ExpertSlots, Experts, Step, StepSpec, BLOCK, CHUNK, TOP_K};
use crate::checkpoint::TensorReader;
use crate::config::Cfg;

/// A prefill to add: the stages of its longest form, and of those that read fewer positions.
pub(super) struct Prefill {
    pub(super) run: Run,
    pub(super) stages: Vec<Vec<StepOp>>,
    pub(super) short: Vec<(u32, Vec<Vec<StepOp>>)>,
}

/// The name neuronx-cc gives the first tensor a program allocates and returns.
const SAMPLED: &str = "output_0";
/// Before a cache's name: its copies.
const KEPT: &str = "kept_";

/// The lowered decode steps: the plans to compile, and the packet that binds them.
pub struct NeuronStep {
    pub plans: Vec<StepPlan>,
    pub packet: NeuronPacket,
    pub reaches: Vec<Reach>,
    cfg: Cfg,
    rungs: Vec<Chip>,
    context: u32,
    entries: u32,
    runs: Vec<Run>,
    pack: Packing,
    by_row: Option<Packing>,
    whole: Option<WholeExperts>,
}

/// How the cores share a tensor.
#[derive(Clone, Copy)]
enum Share {
    Core,
    /// One per HBM stack: both of its cores read it at the full rate.
    Stack,
    /// That of the other stack of the half.
    OtherStack,
    /// One per half of the chip, for what the host writes: fewer writes, and the far stack reads it slower.
    Half,
}

/// What a program sees under an argument's name.
struct Use {
    /// The tensor's name in the packet, before its holder's.
    tensor: String,
    dtype: Dtype,
    shape: Vec<u32>,
    share: Share,
    /// Given the holder's number: a core, a stack or a half.
    kind: Box<dyn Fn(u32) -> Kind>,
    slice: Option<Slice>,
}

/// The part of a tensor that a core's program takes.
struct Slice {
    shape: Vec<u32>,
    /// In bytes, by core.
    at: Box<dyn Fn(u32) -> u64>,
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
        slice: None,
    }
}

impl Use {
    /// Its shape in the program.
    fn taken(&self) -> &[u32] {
        self.slice.as_ref().map_or(&self.shape, |s| &s.shape)
    }
}

fn elements(shape: &[u32]) -> u64 {
    shape.iter().map(|d| u64::from(*d)).product()
}

/// The arguments an op reads and those it updates in place.
fn touches(op: &Op, run: Option<&Run>) -> (Vec<String>, Vec<String>) {
    let by_row = run.is_some_and(Run::by_row);
    let whole = run.and_then(Run::whole).is_some();
    let (reads, writes): (Vec<&str>, Vec<&str>) = match op {
        Op::KeysValues { .. } | Op::Queries { .. } | Op::Linear { .. } | Op::GatedLinear { .. }
            if by_row =>
        {
            (vec!["dense_by_row", "scales_by_row"], vec![])
        }
        Op::KeysValues { .. } | Op::Queries { .. } => unreachable!("only by row"),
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
        Op::HeadInputs { columns: Some(_) } => (vec!["constants", "core", "head"], vec![]),
        Op::HeadInputs { columns: None } => (vec!["core", "head"], vec![]),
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
        Op::TileInputs {} => {
            let mut reads = vec![
                "tile_index",
                "own_index",
                "tile_mask",
                "tile_pairs",
                "tile_full",
                "tile_rope",
                "tile_rows",
                "triangle",
                "piece_numbers",
                "piece_masks",
            ];
            reads.retain(|name| !by_row || *name != "own_index");
            reads.retain(|name| !whole || !name.starts_with("piece_"));
            (reads, vec![])
        }
        Op::EmbedTiles { .. } => (vec!["embedding", "tokens"], vec![]),
        Op::AttendTilesSliding { .. } => (vec!["sliding_kv"], vec![]),
        Op::AttendTilesGlobal { .. } if by_row => (vec!["global_kv", "query_at"], vec![]),
        Op::AttendTilesGlobal { .. } => (vec!["global_kv"], vec![]),
        Op::KeepTilesSliding { .. } => (
            vec![],
            vec![
                "sliding_kv",
                "sliding_open",
                "sliding_k_scale",
                "sliding_v_scale",
            ],
        ),
        Op::KeepTilesGlobal { .. } => (vec![], vec!["global_kv", "global_open", "global_scale"]),
        Op::PlanTurns {
            passes: Some(_), ..
        } => (
            vec!["whole_numbers", "whole_masks", "whole_sides", "whole_edges"],
            vec![],
        ),
        Op::ExpertTurns { experts, .. } if whole => {
            let weights = ["in", "out"].map(|d| format!("whole_{d}_{}", experts.tensor));
            let reads = weights.into_iter().chain(["whole_table".into()]);
            return (
                reads.collect(),
                ["store_own", "store_other"].map(String::from).into(),
            );
        }
        Op::ExpertPieces { experts, .. } | Op::ExpertTurns { experts, .. } => {
            let weights = ["in", "out"].map(|d| format!("experts_{d}_{}", experts.tensor));
            let reads = weights.into_iter().chain(["expert_table".into()]);
            let store = by_row.then(|| "store".to_string());
            return (reads.collect(), store.into_iter().collect());
        }
        Op::LastRows { .. } => (vec!["tile_index", "last_row", "last_here"], vec![]),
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
        | Op::Gather { .. }
        | Op::SendParts { .. }
        | Op::Scatter { .. }
        | Op::ScaleRows { .. }
        | Op::RouteTiles { .. }
        | Op::Regain { .. }
        | Op::PlanPieces { .. }
        | Op::PlanTurns { .. }
        | Op::AddPieces { .. }
        | Op::CountRefused {}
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
    by_row: Option<&'a Packing>,
    whole: Option<&'a WholeExperts>,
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
    /// Of a prefill.
    run: Option<Run>,
    stages: Vec<Vec<StepOp>>,
    /// Other code for the same tensors: the positions it reads, and its stages.
    short: Vec<(u32, Vec<Vec<StepOp>>)>,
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

    /// What a prefill has under `name`, if that is its own.
    fn tiles(&self, name: &str, spec: &Spec) -> Option<Use> {
        let run = spec.run?;
        let (chip, tiles, rows, own) = (run.chip, run.tiles, run.rows(), run.own_rows());
        let (s, p, context) = (chip.shape, PARTITIONS, self.context);
        let by_position = |dtype, shape: &[u32], share, table: Box<dyn Fn(u32) -> Table>| {
            let kind = Box::new(move |holder| Kind::ByPosition(table(holder)));
            used(&format!("{name}.{}", spec.name), dtype, shape, share, kind)
        };
        let host = |dtype, shape: &[u32], kind: Kind| {
            let kind = Box::new(move |_| kind.clone());
            let tensor = format!("{name}.{}", spec.name);
            used(&tensor, dtype, shape, Share::Half, kind)
        };
        let scratch = |dtype, shape: &[u32]| {
            let kind = Box::new(|_| Kind::Scratch);
            let tensor = format!("{name}.{}", spec.name);
            used(&tensor, dtype, shape, Share::Core, kind)
        };
        let weight =
            |tensor: &str, dtype, shape: &[u32], share, file: Box<dyn Fn(u32) -> String>| {
                let kind = Box::new(move |holder| Kind::Weight { file: file(holder) });
                used(tensor, dtype, shape, share, kind)
            };
        let same = || -> Box<dyn Fn(u32) -> String> {
            let file = format!("{name}.bin");
            Box::new(move |_| file.clone())
        };
        let by_stack = || -> Box<dyn Fn(u32) -> String> {
            let name = name.to_string();
            Box::new(move |stack| format!("{name}.s{stack}.bin"))
        };
        Some(match name {
            "tile_rope" => {
                let (rows, share) = match run.by_row() {
                    true => (own, Share::Core),
                    false => (rows, Share::Half),
                };
                let table = Box::new(move |core| run.rope(core));
                by_position(Fp32, &[p, 4, rows], share, table)
            }
            "tile_mask" => {
                let shape = [p, tiles, run.group() * s.ring_blocks];
                let table = Box::new(move |_| run.mask());
                by_position(Fp32, &shape, Share::Half, table)
            }
            "tile_full" => {
                let table = Box::new(move |_| run.full(context));
                by_position(Fp32, &[p, tiles], Share::Half, table)
            }
            "tile_pairs" => {
                let (seen, hidden) = (0.0, tables::MASKED);
                let group = (run.group() < tiles).then(|| run.group());
                let pairs = Kind::TilePairs {
                    seen,
                    hidden,
                    group,
                };
                host(Fp32, &[p, tiles * run.group()], pairs)
            }
            "tile_index" | "own_index" => {
                let table = Box::new(move |c| run.index(chip.group_rank(c)));
                let shape = [tiles, INDEX_COLUMNS];
                let mut u = by_position(Int32, &shape, Share::Core, table);
                u.tensor = format!("tile_index.{}", spec.name);
                u.slice = (name == "own_index").then(|| Slice {
                    shape: vec![1, INDEX_COLUMNS],
                    at: Box::new(move |c| u64::from(run.own_tile(c) * INDEX_COLUMNS * 4)),
                });
                u
            }
            "tile_rows" => {
                let table = Box::new(move |c| run.valid(c));
                let shape = match run.by_row() {
                    true => [p, own / BLOCK],
                    false => [own, 1],
                };
                by_position(Fp32, &shape, Share::Core, table)
            }
            "last_row" | "last_here" => {
                let dtype = if name == "last_row" { Int32 } else { Fp32 };
                let file = name.to_string();
                let table = Box::new(move |c| run.last(&file, c));
                by_position(dtype, &[1, tiles], Share::Core, table)
            }
            "draw" => host(Fp32, &[tiles, 4], Kind::Draw { top_k: TOP_K }),
            "tokens" => {
                let mut u = host(Int32, &[rows, 1], Kind::Tokens);
                // By row, from the core's first block to its last.
                let (step, taken) = match run.by_row() {
                    true => (BLOCK, rows - (chip.cores - 1) * BLOCK),
                    false => (own, own),
                };
                u.slice = Some(Slice {
                    shape: vec![taken, 1],
                    at: Box::new(move |c| u64::from(c * step * 4)),
                });
                u
            }
            "hidden" => scratch(Fp32, &[p, s.hidden, own]),
            "normed" => scratch(Bf16, &[p, s.hidden, own]),
            "refused" => scratch(Fp32, &[p, tiles]),
            "triangle" => weight(name, Bf16, &[p, 2, 2 * p], Share::Stack, same()),
            "piece_masks" => {
                let shape = [p, tiles::MASK_TILES * p];
                weight(name, Bf16, &shape, Share::Stack, same())
            }
            "piece_numbers" => {
                let file = Box::new(move |c| {
                    format!("piece_numbers.r{tiles}.h{}.bin", c % chip.cores_per_stack)
                });
                let shape = [p, run.number_columns()];
                let tensor = format!("{name}.r{tiles}");
                weight(&tensor, Fp32, &shape, Share::Core, file)
            }
            "query_at" => {
                let file = Box::new(move |c| format!("query_at.g{}.bin", chip.group_rank(c)));
                weight(name, Int32, &[1, 1], Share::Core, file)
            }
            // What the experts give, by row and choice, and the scale of each. A core adds what another one has
            // run with the weight zero, so it has to hold numbers from the load on.
            "store" => {
                let shape = [rows * chip.cores_per_stack * s.routed, s.hidden * p + p / 2];
                scratch(Fp8E4m3, &shape)
            }
            "dense_by_row" => {
                let pack = self.by_row?;
                let tiles = tiles::ROW_LOAD_TILES * p;
                let file = Box::new(|_| DENSE_BY_ROW.to_string());
                weight(name, Fp8E4m3, &[pack.loads(), p, tiles], Share::Stack, file)
            }
            "scales_by_row" => {
                let file = Box::new(|_| SCALES_BY_ROW.to_string());
                let shape = [p, self.by_row?.columns];
                weight(name, Fp32, &shape, Share::Stack, file)
            }
            // What the experts give, by row and choice, and the scale of each, for the rows of a stack's two cores. A
            // core of the other stack writes them too, and what no core of its half has run is added with weight zero.
            "store_own" | "store_other" => {
                let share = match name {
                    "store_own" => Share::Stack,
                    _ => Share::OtherStack,
                };
                let shape = [
                    2 * own * chip.cores_per_stack * whole::choices_of(&chip),
                    s.hidden * p + p / 2,
                ];
                let tensor = format!("store.{}", spec.name);
                used(&tensor, Fp8E4m3, &shape, share, Box::new(|_| Kind::Shared))
            }
            "whole_numbers" => {
                let passes = run.whole()?;
                let file = move |c| format!("whole_numbers.p{passes}.g{}.bin", chip.group_rank(c));
                let shape = [p, whole::number_columns(&chip, run.rows(), passes)];
                weight(name, Fp32, &shape, Share::Core, Box::new(file))
            }
            "whole_masks" => {
                let shape = [p, whole::MASK_TILES * p];
                weight(name, Bf16, &shape, Share::Stack, same())
            }
            "whole_sides" | "whole_edges" | "whole_table" => {
                let (layers, held) = (self.cfg.layers, self.whole?.held);
                let (dtype, shape) = match name {
                    "whole_sides" => (Fp32, [p, layers * whole::SIDES]),
                    "whole_edges" => (Bf16, [p, layers * whole::EDGE_TILES * p]),
                    _ => (Bf16, [layers * held, whole_columns(&s, chip.stacks())]),
                };
                weight(name, dtype, &shape, Share::Stack, by_stack())
            }
            _ if name.starts_with("whole_in_") || name.starts_with("whole_out_") => {
                let (held, hidden) = (self.whole?.held, chip.stacks() * s.expert_hidden);
                let shape = match name.starts_with("whole_in_") {
                    true => [held * p, 2 * s.hidden * hidden],
                    false => [held * hidden, s.hidden * p],
                };
                weight(name, Fp8E4m3, &shape, Share::Stack, by_stack())
            }
            "expert_table" => {
                let shape = [self.cfg.layers * s.experts, piece_columns(&s)];
                let file = Box::new(|stack| format!("expert_table.s{stack}.bin"));
                weight(name, Bf16, &shape, Share::Stack, file)
            }
            _ => return None,
        })
    }

    fn find(&self, name: &str, spec: &Spec) -> Result<Use, String> {
        if let Some(own) = self.tiles(name, spec) {
            return Ok(own);
        }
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
            Share::Stack | Share::OtherStack => (
                format!("{}.s{holder}", u.tensor),
                holder * chip.cores_per_stack,
            ),
            Share::Half => (
                format!("{}.h{holder}", u.tensor),
                holder * chip.cores_per_half,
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
        let by_row = spec.run.is_some_and(|r| r.by_row());
        // The step that is right for any batch follows one that is not.
        let limit = spec.slots.and_then(|s| s.limit(chip)).map(|most| Limit {
            most,
            exact: self.programs.len() as u32 + 1,
        });
        let mut stages = vec![];
        for (i, ops) in spec.stages.iter().enumerate() {
            let (mut args, mut writes) = (vec![], BTreeSet::new());
            for op in ops {
                let (read, written) = touches(&op.op, spec.run.as_ref());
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
                        Share::OtherStack => chip.stack(core) ^ 1,
                        Share::Half => core / chip.cores_per_half,
                    };
                    let size = bytes_of(u.dtype);
                    let bind = |arg: String, io: Io, tensor: u32| Binding {
                        arg,
                        io,
                        tensor,
                        offset: u.slice.as_ref().map_or(0, |s| (s.at)(core)),
                        bytes: elements(u.taken()) * size,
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
                    shape: u.taken().into(),
                    in_place,
                });
            }
            let samples = |o: &StepOp| matches!(o.op, Op::NextToken { .. });
            let counts = |o: &StepOp| matches!(o.op, Op::CountRefused {});
            let returned = match (ops.iter().any(samples), ops.iter().any(counts)) {
                (false, false) => None,
                (true, _) => Some(("sampled", Kind::Sampled)),
                (_, true) => Some(("refused_rows", Kind::Dropped)),
            };
            if let Some((out, kind)) = returned {
                let values = spec.rows + u32::from(limit.is_some());
                let out = format!("{out}.{}", spec.name);
                let kind = Box::new(move |_| kind.clone());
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
            let exchanges = |o: &StepOp| matches!(o.op, Op::Exchange { .. } | Op::Gather { .. });
            let mut add = |name: &str, ops: &[StepOp]| {
                let (args, ops) = (listed.clone(), ops.to_vec());
                let step = step_plan(self.level, chip, self.context, name.into(), args, ops);
                self.plans.push(match spec.run {
                    None => step,
                    Some(run) => {
                        let (loads, load_tiles) = match by_row {
                            true => (tiles::ROW_LOADS, tiles::ROW_LOAD_TILES),
                            false => (tiles::LOADS, tiles::LOAD_TILES),
                        };
                        StepPlan {
                            rows: run.tiles,
                            block: BLOCK,
                            by_row,
                            loads,
                            load_tiles,
                            ..step
                        }
                    }
                });
                format!("{name}.neff")
            };
            let whole = add(&name, ops);
            // A stage that reads no global cache has one form.
            let other = spec.short.iter().filter(|(_, stages)| stages[i] != *ops);
            let short = other.map(|(reach, stages)| Short {
                reach: *reach,
                neff: add(&format!("{name}_reach{reach}"), &stages[i]),
            });
            stages.push(Stage {
                neff: whole,
                short: short.collect(),
                collective: by_row || ops.iter().any(|o| exchanges(o) || samples(o)),
                cores,
            });
        }
        self.programs.push(Program {
            role: spec.role,
            limit,
            rows: spec.rows,
            slots: chip.slots,
            context: self.context,
            never_drops: matches!(spec.run.map(|r| r.form), Some(Form::ByRow { .. })),
            stages,
        });
        Ok(())
    }
}

/// How far from its start a tensor is addressed where a table or a register moves the address.
#[derive(Clone, Debug)]
pub struct Reach {
    pub tensor: String,
    pub bytes: u64,
    /// For a row that is not copied: it lies past the end of the tensor.
    pub skipped: bool,
}

/// An address counts up to here, then it wraps (docs/bringup/isa/trn2.md, section 8).
const ADDRESSES: u64 = 1 << 32;

pub(super) fn check_expert_norms(packer: &Packer) -> Result<(), String> {
    let norm = "pre_feedforward_layernorm_2.weight";
    packer.at_most(norm, tables::LARGEST_EXPERT_GAIN)
}

/// The rows that tell a copy of a tensor to do nothing, as the tables hold them.
fn skipped(chip: &Chip, run: Option<&Run>) -> Vec<(&'static str, u64)> {
    let idle = tables::cache_row(chip, 0, 0, None);
    let other_core = tables::seal_row(chip, chip.cores_per_half - 1, 0, 0);
    let mut rows = vec![
        ("sliding_open", idle[0]),
        ("sliding_kv", idle[1]),
        ("sliding_v_scale", idle[2]),
        ("global_open", idle[3]),
        ("token", idle[5]),
        ("global_kv", other_core[5]),
        ("global_scale", other_core[6]),
        // A slot without an expert. To its row of down adds the place of one that the expert does not have.
        ("experts_in", tables::PAST),
        ("experts_out", tables::PAST),
        ("experts_out", 2 * tables::PAST),
        ("store", tables::PAST),
        ("store", whole::PAST),
        ("whole_in", whole::PAST),
        ("whole_out", whole::PAST),
        ("whole_table", whole::PAST),
    ];
    if let Some(run) = run {
        let unused = run.index_entry(0, 0);
        rows.extend([
            ("sliding_kv", unused[1]),
            ("sliding_open", unused[2]),
            ("sliding_k_scale", unused[4].min(unused[5])),
            ("global_open", unused[7]),
            ("global_kv", unused[8]),
            ("global_scale", unused[8]),
            ("token", unused[10]),
        ]);
    }
    rows.into_iter().map(|(n, row)| (n, row.into())).collect()
}

/// A copy that is done stays inside its tensor. To a row that is to be skipped the program adds where the layer and
/// the partition start, which is less than the tensor. An error if an address could wrap, or if such a row were one
/// of the tensor's.
pub(super) fn reaches(
    tensors: &[PlacedTensor],
    skipped: &[(&str, u64)],
) -> Result<Vec<Reach>, String> {
    let mut seen = BTreeSet::new();
    let mut out = vec![];
    for t in tensors {
        // `token.r32.c0`, `experts_in_0.s0`.
        let name = t.name.split('.').next().unwrap_or_default();
        let bytes = t.bytes().ok_or("a tensor without a size")?;
        if !seen.insert((name, bytes)) {
            continue;
        }
        let reach = |bytes, skipped| Reach {
            tensor: name.into(),
            bytes,
            skipped,
        };
        out.push(reach(bytes, false));
        let of_all = name.trim_end_matches(|c: char| c == '_' || c.is_ascii_digit());
        let row = bytes_of(t.dtype) * t.shape.last().copied().unwrap_or(1);
        for (_, at) in skipped.iter().filter(|(n, _)| *n == of_all) {
            if at * row < bytes {
                return Err(format!("{name}: row {at} is to be skipped but exists"));
            }
            out.push(reach(at * row + bytes, true));
        }
    }
    match out.iter().find(|r| r.bytes > ADDRESSES) {
        Some(r) => Err(format!(
            "{}: an address {} bytes past its start would wrap at 4 GiB",
            r.tensor, r.bytes
        )),
        None => Ok(out),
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
        prefills: Vec<Prefill>,
        pack: Packing,
        by_row: Option<Packing>,
        whole: Option<WholeExperts>,
    ) -> Result<NeuronStep, String> {
        let (context, entries) = (spec.context, spec.entries);
        let isa = level.neuron().ok_or("not a NeuronCore")?;
        let mut b = Builder {
            level,
            cfg: &cfg,
            pack: &pack,
            by_row: by_row.as_ref(),
            whole: whole.as_ref(),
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
                run: None,
                stages,
                short: vec![],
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
        let runs: Vec<Run> = prefills.iter().map(|p| p.run).collect();
        for Prefill { run, stages, short } in prefills {
            b.program(Spec {
                role: Role::Prefill { block: BLOCK },
                name: format!("prefill_r{}", run.tiles),
                chip: &run.chip,
                rows: run.tiles,
                slots: None,
                run: Some(run),
                stages,
                short,
            })?;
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
        let reaches = reaches(&packet.tensors, &skipped(&rungs[0], runs.first()))?;
        let step = NeuronStep {
            plans,
            packet,
            reaches,
            cfg,
            rungs,
            context,
            entries,
            runs,
            pack,
            by_row,
            whole,
        };
        step.check_placement()?;
        Ok(step)
    }

    /// No core reads outside its own stack, except what the host writes for a run and what the cores of a half write
    /// for one another.
    fn check_placement(&self) -> Result<(), String> {
        let chip = &self.rungs[0];
        for s in self.packet.programs.iter().flat_map(|p| &p.stages) {
            for (core, bindings) in (0..).zip(&s.cores) {
                let of = |b: &Binding| &self.packet.tensors[b.tensor as usize];
                let other = |t: &PlacedTensor| chip.stack(t.home) != chip.stack(core);
                let mut far = bindings.iter().map(of).filter(|t| other(t));
                let may_be = |t: &PlacedTensor| t.kind.is_host_written() || t.kind == Kind::Shared;
                if let Some(t) = far.find(|t| !may_be(t)) {
                    return Err(format!("{} core {core}: {} is not near", s.neff, t.name));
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
        for stale in ["packet.json", PACKED_WEIGHTS]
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
        let tables = Files::new(dir, self.file_bytes());
        self.write_tables(&tables)?;
        let tables = tables.written();
        let files = Files::new(dir, self.file_bytes());
        let layout = self.layout();
        let packer = Packer {
            checkpoint: &weights,
            layout: &layout,
            halved: halved(),
        };
        check_expert_norms(&packer)?;
        packer.write(
            &self.pack,
            self.by_row.as_ref(),
            self.whole.as_ref(),
            &files,
        )?;
        let plan = PackedWeights {
            version: PackedWeights::VERSION,
            layout,
            packing: self.pack.clone(),
            by_row: self.by_row.clone(),
            whole: self.whole.clone(),
            files: files.written(),
            made: self.weights().filter(|f| tables.contains_key(f)).collect(),
        };
        json(PACKED_WEIGHTS.into(), serde_json::to_vec(&plan))?;
        json(
            "packet.json".into(),
            serde_json::to_vec_pretty(&self.packet),
        )
    }

    fn layout(&self) -> Layout {
        let chip = &self.rungs[0];
        Layout {
            prefix: self.cfg.prefix.clone(),
            layers: self.cfg.layers,
            cores: chip.cores,
            stacks: chip.stacks(),
            shape: chip.shape,
        }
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
        for run in &self.runs {
            self.tile_tables(run, &mut out);
        }
        let numbers = tables::expert_numbers(chip);
        out.insert("expert_numbers.bin".into(), bf16_bytes(&numbers));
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

    /// The tables of a prefill. Each has one more entry, for a block that runs for no prompt.
    fn tile_tables(&self, run: &Run, out: &mut BTreeMap<String, Vec<u8>>) {
        let (chip, blocks) = (&run.chip, self.context / BLOCK);
        let tiles = run.tiles;
        let ints = |v: Vec<u32>| v.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        let by_block = |entry: &dyn Fn(u32) -> Vec<u8>| {
            (0..blocks).chain([0]).flat_map(entry).collect::<Vec<_>>()
        };
        let rope = |b| le_bytes(&tiles::rope_entry(&self.cfg, b * BLOCK));
        out.insert("tile_rope.bin".into(), by_block(&rope));
        let mask = |b| le_bytes(&run.mask_entry(b));
        out.insert(format!("tile_mask.r{}.bin", run.group()), by_block(&mask));
        let mut full = le_bytes(&tiles::full_entry());
        full.resize(2 * full.len(), 0);
        out.insert("tile_full.bin".into(), full);
        for g in 0..chip.cores_per_half {
            let mut index: Vec<u32> = (0..blocks).flat_map(|b| run.index_entry(g, b)).collect();
            let unused = (chip.slots * INDEX_COLUMNS) as usize;
            index.extend(index[..unused].to_vec().repeat(TileState::COUNT as usize));
            out.insert(format!("tile_index.r{}.g{g}.bin", chip.slots), ints(index));
        }
        // By a block's last position, the same in every block.
        let by_last = |entry: Vec<u8>, one: usize| {
            let mut all = entry.repeat(blocks as usize);
            all.resize(all.len() + one, 0);
            all
        };
        for first in run.own_firsts() {
            let rows = (0..BLOCK).flat_map(|p| le_bytes(&run.valid_entry(first, p)));
            let file = format!("tile_rows.r{tiles}.p{first}.bin");
            out.insert(file, by_last(rows.collect(), 4 * run.block_rows() as usize));
        }
        for c in 0..chip.cores {
            let (rows, here): (Vec<_>, Vec<_>) = (0..BLOCK).map(|p| run.last_entry(c, p)).unzip();
            let one = 4 * tiles as usize;
            let of = |name: &str| format!("{name}.r{tiles}.c{c}.bin");
            out.insert(of("last_row"), by_last(ints(rows.concat()), one));
            out.insert(of("last_here"), by_last(le_bytes(&here.concat()), one));
        }
        if run.by_row() {
            for g in 0..chip.cores_per_half {
                out.insert(format!("query_at.g{g}.bin"), ints(vec![run.query_at(g)]));
            }
        }
        if let Some((passes, whole)) = run.whole().zip(self.whole.as_ref()) {
            // By the place in its half: nothing else of a core is in them.
            for g in 0..chip.cores_per_half {
                let numbers = whole::numbers(chip, g, run.rows(), passes);
                out.insert(
                    format!("whole_numbers.p{passes}.g{g}.bin"),
                    le_bytes(&numbers),
                );
            }
            out.insert(
                "whole_masks.bin".into(),
                bf16_bytes(&whole::masks(chip.stacks())),
            );
            for s in 0..chip.stacks() {
                out.insert(
                    format!("whole_sides.s{s}.bin"),
                    le_bytes(&whole::sides(whole, s)),
                );
                let edges = whole::edge_tiles(whole, chip.stacks());
                out.insert(format!("whole_edges.s{s}.bin"), bf16_bytes(&edges));
            }
        } else {
            for h in 0..chip.cores_per_stack {
                let file = format!("piece_numbers.r{tiles}.h{h}.bin");
                out.insert(file, le_bytes(&run.piece_numbers(h)));
            }
            out.insert("piece_masks.bin".into(), bf16_bytes(&tiles::piece_masks()));
        }
        out.insert("triangle.bin".into(), bf16_bytes(&tiles::triangle()));
    }

    fn weights(&self) -> impl Iterator<Item = String> + '_ {
        self.packet.tensors.iter().filter_map(|t| match &t.kind {
            Kind::Weight { file } => Some(file.clone()),
            _ => None,
        })
    }

    fn write_tables(&self, files: &Files) -> Result<(), String> {
        for (name, bytes) in self.tables() {
            if files.expects(&name) {
                files.put(&name, |out| {
                    out.write_all(&bytes).map_err(|e| e.to_string())
                })?;
            }
        }
        Ok(())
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
