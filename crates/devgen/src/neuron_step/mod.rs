//! Trainium decode steps of Gemma 4 26B-A4B: the checkpoint's config and the rewrite's fused sites lowered
//! to [`StepPlan`]s, one rung per row count, over one copy of the packed weights, and the packet that
//! places them.
//!
//! The split follows the measured placement rules (docs/bringup/isa/trn2.md §1, §4): every core reads
//! weights from its own HBM stack only, and an expert is cut across the four stacks. For one row each
//! stack's two cores run half of the routed experts. For more, half of the distinct experts the batch
//! chose, as far as the program has slots for them.

mod packet;
mod prefill;
mod tables;
mod tiles;
mod whole;

use hwspec::aws::isa::PARTITIONS;
use hwspec::IsaLevel;
use plow_asset::neuron_packet::NAN_ID;
use plow_asset::neuron_weights::{self as weights, Packing, Split, CHUNK};
use plow_asset::step_plan::{
    Cache, Columns, ModelShape, Op, Reader, Site, StepOp, StepPlan, Tiles, VERSION,
};
use serde_json::Value;

use crate::config::{self, Arch, Cfg};
use crate::rewrite_lower::{require_site, Lowering};
use crate::RewriteSites;

pub use packet::NeuronStep;
use packet::Prefill;
use tiles::{Form, Run};
pub use whole::{Stacks, WholeSpec};

/// Four buffers of 144 tiles keep the Tensor Engine fed (docs/bringup/isa/trn2.md §4).
const LOADS: u32 = 4;
const LOAD_TILES: u32 = 144;
/// Positions of a KV block.
const BLOCK: u32 = PARTITIONS;
/// The most ids a sampled row keeps.
const TOP_K: u32 = 64;
const ACT: &str = "gelu_tanh";
/// Two programs of about 300,000 gave NaN from their 11th layer on with neuronx-cc 2.29; parts were right.
const MAX_INSTRUCTIONS: u32 = 250_000;
/// Rows whose sliding caches fill one load.
const GROUP: u32 = 4;
/// Pairs of listed experts that load ahead (docs/bringup/isa/trn2.md §4).
const PAIRS_AHEAD: u32 = 3;
/// The most rows and positions a step was compiled and run for.
const MAX_ROWS: u32 = 32;
const MAX_CONTEXT: u32 = 16384;

#[derive(Clone, Debug)]
pub struct StepSpec {
    /// One rung per entry, ascending. They share the weights, and the caches of the widest.
    pub rows: Vec<u32>,
    /// Positions a global layer holds per row.
    pub context: u32,
    /// A decode also stores every row's final hidden state, normed, in the scratch tensors `final.*`.
    pub keep_hidden: bool,
    /// How many copies of a slot's whole blocks there is room for beside the caches.
    pub entries: u32,
    pub prefill: Option<PrefillSpec>,
}

/// The programs that fill the caches with blocks of prompts.
#[derive(Clone, Debug)]
pub struct PrefillSpec {
    /// Blocks of 128 positions a run, ascending: a program for each. plowrt takes the first that holds a run.
    pub tiles: Vec<u32>,
    /// Positions that faster forms of them read, ascending, each below the context. plowrt takes the first that
    /// covers a run.
    pub reach: Vec<u32>,
    /// Whole experts for the widest of them, if that has 2,048 rows.
    pub whole: Option<WholeSpec>,
}

/// The slots a core has for listed experts, in three groups: those a batch usually fills, then up to those
/// of the rung's limited program, then up to its own. Each later group lies spread between the ones before,
/// so that a slot which loads nothing gives the next loads time. A rung's programs so add up the experts of
/// a batch that fits them all in one order, and agree to the last bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpertSlots {
    pub(crate) usual: u32,
    pub(crate) limited: u32,
    pub(crate) all: u32,
}

impl ExpertSlots {
    /// The program that is right for any batch, and before it a faster one that is not. Measured on
    /// prompts of many languages and topics (docs/bringup/isa/trn2.md §6): one step in 1,400 needs more
    /// than its slots, and with two fewer one in 25 to 80 does.
    fn of(chip: &Chip) -> Vec<ExpertSlots> {
        let most = chip.most_listed();
        let (usual, limited) = match chip.rows {
            4 => (8, most),
            8 => (28, most),
            16 => (40, 46),
            32 => (54, 58),
            _ => (most, most),
        };
        let slots = |all| ExpertSlots {
            usual,
            limited,
            all,
        };
        let mut out = vec![slots(limited), slots(most)];
        out.dedup();
        out
    }

    /// The most distinct experts a stack has slots for, if a batch can choose more.
    pub(crate) fn limit(self, chip: &Chip) -> Option<u32> {
        (self.all < chip.most_listed()).then_some(chip.cores_per_stack * self.all)
    }
}

/// Which experts a decode step runs.
#[derive(Clone, Copy, Debug)]
enum Experts {
    /// Those of its one row.
    Routed,
    /// The distinct ones of all rows.
    Listed(ExpertSlots),
}

/// A program that steps a rung.
pub(crate) struct Step {
    experts: Experts,
    stages: Vec<Vec<StepOp>>,
}

/// The checks every later index relies on, and the sizes they justify.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Chip {
    pub(crate) rows: u32,
    /// Sequences its caches hold: as many, or more.
    pub(crate) slots: u32,
    pub(crate) cores: u32,
    pub(crate) cores_per_stack: u32,
    pub(crate) cores_per_half: u32,
    pub(crate) shape: ModelShape,
}

impl Chip {
    fn new(
        level: IsaLevel,
        cfg: &Cfg,
        rows: u32,
        slots: u32,
        context: u32,
    ) -> Result<Chip, String> {
        let target = level.arch_flag();
        let map = level.neuron().and_then(|isa| isa.hbm);
        let map = map.ok_or_else(|| format!("{target} has no measured HBM map to place by"))?;
        let cores = 2 * map.cores_per_half;
        let need = |ok: bool, what: &str| {
            let refused = || format!("the {target} decode step does not cover {what}");
            ok.then_some(()).ok_or_else(refused)
        };
        need(
            cfg.arch == Arch::Gemma4 && cfg.moe,
            "models other than Gemma 4 with experts",
        )?;
        need(cfg.tied && cfg.k_eq_v, "an untied head or a global v_proj")?;
        need(
            cfg.ple == 0 && cfg.kv_shared == 0 && cfg.mlp_act == 0,
            "per-layer inputs, shared caches or another activation",
        )?;
        // A core loads the open global blocks of its rows, a fourth of all, at once or in fours.
        need(
            [1, 4, 8, 12, 16, MAX_ROWS].contains(&rows),
            "a row count other than 1, 4, 8, 12, 16 or 32",
        )?;
        need(
            (1..=MAX_CONTEXT).contains(&context) && context % (BLOCK * map.cores_per_half) == 0,
            "a context that is not a multiple of 512 up to 16384",
        )?;
        let tiles = |features: u32| features / PARTITIONS;
        need(
            cfg.hidden % PARTITIONS == 0 && cfg.hd_slide % PARTITIONS == 0,
            "widths that are not whole tiles",
        )?;
        // A sliding layer gives each core one key-value head; a global one gives each half of the chip
        // one, a key tile per core.
        need(
            cfg.kvh_slide == cores
                && cfg.kvh_full == cores / map.cores_per_half
                && cfg.hd_full == map.cores_per_half * PARTITIONS
                && cfg.heads == 2 * cores,
            "this head split",
        )?;
        need(
            cfg.window % BLOCK == 0 && cfg.inter % cores == 0,
            "this window or MLP width",
        )?;
        let stacks = cores / map.cores_per_stack;
        let expert_hidden = cfg.moe_inter / stacks;
        need(
            cfg.moe_inter % stacks == 0 && (129..=256).contains(&expert_hidden),
            "this expert width",
        )?;
        need(
            cfg.n_exp == PARTITIONS && cfg.top_k == 8,
            "this expert count or top k",
        )?;
        need(cfg.vocab % (cores * CHUNK) == 0, "this vocabulary")?;
        let global_layers = cfg.is_full.iter().filter(|g| **g).count() as u32;
        Ok(Chip {
            rows,
            slots,
            cores,
            cores_per_stack: map.cores_per_stack,
            cores_per_half: map.cores_per_half,
            shape: ModelShape {
                hidden: tiles(cfg.hidden),
                heads: cfg.heads / cores,
                sliding_head: tiles(cfg.hd_slide),
                global_head: tiles(cfg.hd_full),
                ring_blocks: cfg.window / BLOCK + 1,
                global_blocks: context / BLOCK / map.cores_per_half,
                group: rows.min(GROUP),
                slots,
                slot_group: slots.min(GROUP),
                open_rows: rows.div_ceil(map.cores_per_half),
                mlp: (cfg.inter / cores).div_ceil(PARTITIONS),
                experts: cfg.n_exp,
                routed: cfg.top_k / map.cores_per_stack,
                expert_hidden,
                vocab_chunks: cfg.vocab / cores / CHUNK,
                sliding_layers: cfg.layers - global_layers,
                global_layers,
                eps: cfg.eps,
            },
        })
    }

    pub(crate) fn stacks(&self) -> u32 {
        self.cores / self.cores_per_stack
    }

    pub(crate) fn stack(&self, core: u32) -> u32 {
        core / self.cores_per_stack
    }

    /// Distinct experts a core runs at most.
    pub(crate) fn most_listed(&self) -> u32 {
        let chosen = self.rows * self.shape.routed;
        chosen.min(self.shape.experts / self.cores_per_stack)
    }

    /// The core's place in its half.
    pub(crate) fn group_rank(&self, core: u32) -> u32 {
        core % self.cores_per_half
    }

    fn split(&self, span: impl Fn(u32) -> Vec<(u32, u32)>) -> Split {
        (0..self.cores).map(span).collect()
    }

    /// Core `c` takes `len` features from `c * len`.
    fn even(&self, len: u32) -> Split {
        self.split(|c| vec![(c * len, len)])
    }

    fn whole(&self, len: u32) -> Split {
        self.split(|_| vec![(0, len)])
    }
}

/// Where the norms and scales of a layer start.
struct LayerColumns {
    all: Columns,
    input: Columns,
    post_attention: Columns,
    pre_mlp: Columns,
    pre_experts: Columns,
    router: Columns,
    post_mlp: Columns,
    post_experts: Columns,
    post_both: Columns,
    q: Columns,
    k: Columns,
    layer_scalar: Columns,
    /// One over the hidden features, and `eps`, over the square of the layer scalar.
    rms_scale: Columns,
    rms_bias: Columns,
    expert_scale: Columns,
    qkv_scale: Columns,
    o_scale: Columns,
    mlp_scale: Columns,
    down_scale: Columns,
}

struct Layer {
    index: u32,
    prefix: String,
    cache: Cache,
    columns: LayerColumns,
    qkv: Tiles,
    o: Tiles,
    gate_up: Tiles,
    down: Tiles,
}

impl Layer {
    fn weight(&self, name: &str) -> String {
        format!("{}{name}.weight", self.prefix)
    }

    fn gate_up(&self) -> Matrix {
        Matrix {
            weight: self.gate_up,
            scale: self.columns.mlp_scale,
        }
    }
}

/// A matrix, or two that one op reads, in the packing by row.
#[derive(Clone, Copy)]
struct Matrix {
    weight: Tiles,
    scale: Columns,
}

/// The dense matrices of a layer in the order of use of `StepPlan::by_row`.
struct RowLayer {
    keys_values: Matrix,
    queries: Matrix,
    o: Matrix,
    gate_up: Matrix,
    down: Matrix,
}

fn row_layer(pack: &mut Packing, chip: &Chip, cfg: &Cfg, l: &Layer) -> RowLayer {
    type Runs = Vec<(u32, u32)>;
    let (s, tile) = (&chip.shape, PARTITIONS);
    let mut matrix = |parts: Vec<(&str, Runs)>, inputs: Runs| {
        let name = |p: &str| format!("{}{p}", l.prefix);
        let parts = parts.into_iter().map(|(p, runs)| (name(p), vec![runs]));
        let parts: Vec<(String, Split)> = parts.collect();
        Matrix {
            scale: pack.scales(&parts),
            weight: pack.tiles(&parts, &vec![inputs]),
        }
    };
    let (q, k, v) = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj");
    let (gate, up) = ("mlp.gate_proj", "mlp.up_proj");
    let hidden = || vec![(0, cfg.hidden)];
    let head = |width: u32, c: u32, a: u32| ((c * s.heads + a) * width, width);
    let (keys_values, queries, heads): (_, Runs, Runs) = match l.cache {
        Cache::Sliding(_) => {
            let width = cfg.hd_slide;
            let of_head = |h| [k, v].map(|m| (m, vec![(h * width, width)]));
            let round = |a| (0..chip.cores).map(move |c| head(width, c, a));
            (
                (0..cfg.kvh_slide).flat_map(of_head).collect(),
                (0..s.heads).flat_map(round).collect(),
                vec![(0, cfg.heads * width)],
            )
        }
        Cache::Global(_) => {
            // A round has the same head of two cores in each half.
            let (width, half) = (cfg.hd_full, chip.cores_per_half);
            let pair = |f: u32| (0..2).flat_map(move |k| (0..2).map(move |i| k * half + 2 * f + i));
            let round =
                |a| (0..half / 2).flat_map(move |f| pair(f).map(move |c| head(width, c, a)));
            // What a core attends to has tile `t` of both of its heads before tile `t + 1`.
            let tiles = |c: u32| {
                let tile_of = move |t, a| (head(width, c, a).0 + t * tile, tile);
                (0..s.global_head).flat_map(move |t| (0..s.heads).map(move |a| tile_of(t, a)))
            };
            (
                vec![(k, vec![(0, cfg.kvh_full * width)])],
                (0..s.heads).flat_map(round).collect(),
                (0..chip.cores).flat_map(tiles).collect(),
            )
        }
    };
    let keys_values = matrix(keys_values, hidden());
    let queries = matrix(vec![(q, queries)], hidden());
    let o = matrix(vec![("self_attn.o_proj", hidden())], heads);
    let turns = (0..cfg.inter).step_by(tile as usize).flat_map(|at| {
        let run = (at, tile.min(cfg.inter - at));
        [gate, up].map(|m| (m, vec![run]))
    });
    let gate_up = matrix(turns.collect(), hidden());
    let down = matrix(vec![("mlp.down_proj", hidden())], vec![(0, cfg.inter)]);
    pack.end_load();
    RowLayer {
        keys_values,
        queries,
        o,
        gate_up,
        down,
    }
}

struct Plan<'a> {
    sites: &'a RewriteSites,
    chip: &'a Chip,
    experts: Experts,
    /// The ops of each NEFF.
    stages: Vec<Vec<StepOp>>,
}

impl Plan<'_> {
    /// Emit `op`, which relies on the rewrite having approved every `(lowering, weight)`.
    fn push(
        &mut self,
        layer: Option<u32>,
        op: Op,
        fusions: &[(Lowering, &str)],
    ) -> Result<(), String> {
        let site = |&(lowering, weight): &(Lowering, &str)| {
            Ok(Site {
                node: require_site(self.sites, lowering, weight)?.into(),
                weight: weight.into(),
            })
        };
        let fused = fusions.iter().map(site).collect::<Result<_, String>>()?;
        let stage = self.stages.last_mut().ok_or("no stage")?;
        stage.push(StepOp { layer, fused, op });
        Ok(())
    }
}

fn reader(gain: Columns, out: &str) -> Reader {
    Reader {
        gain,
        out: out.into(),
        split: vec![],
    }
}

/// Assign a layer's tiles and constants.
fn layer(pack: &mut Packing, chip: &Chip, cfg: &Cfg, index: u32, slot: u32) -> Layer {
    let prefix = format!("{}layers.{index}.", cfg.prefix);
    let global = cfg.is_full[index as usize];
    let attn = |p: &str| format!("{prefix}self_attn.{p}");
    let (cores, tile) = (chip.cores, PARTITIONS);
    let hidden = chip.whole(cfg.hidden);
    // `qkv` is query tiles, then key tiles, then (sliding) value tiles.
    let (qkv, heads): (Vec<(String, Split)>, Split) = if global {
        // Tile `t` of both query heads before tile `t + 1`.
        let heads = chip.split(|c| {
            let head = |t: u32, a: u32| (c * chip.shape.heads + a) * chip.shape.global_head + t;
            (0..chip.shape.global_head)
                .flat_map(|t| (0..chip.shape.heads).map(move |a| (head(t, a) * tile, tile)))
                .collect()
        });
        let key = chip.split(|c| vec![(c * tile, tile)]);
        (
            vec![(attn("q_proj"), heads.clone()), (attn("k_proj"), key)],
            heads,
        )
    } else {
        let heads = chip.even(chip.shape.heads * cfg.hd_slide);
        let kv = || chip.even(cfg.hd_slide);
        (
            vec![
                (attn("q_proj"), heads.clone()),
                (attn("k_proj"), kv()),
                (attn("v_proj"), kv()),
            ],
            heads,
        )
    };
    let mlp = |p: &str| format!("{prefix}mlp.{p}");
    let share = chip.even(cfg.inter / cores);
    let gate_up = [
        (mlp("gate_proj"), share.clone()),
        (mlp("up_proj"), share.clone()),
    ];
    let norm = |pack: &mut Packing, name: &str| {
        pack.features(&format!("{prefix}{name}.weight"), &hidden, 1.0)
    };
    let scalar = format!("{prefix}layer_scalar");
    let first = pack.columns;
    let mut columns = LayerColumns {
        all: Columns { at: first, n: 0 },
        input: norm(pack, "input_layernorm"),
        post_attention: norm(pack, "post_attention_layernorm"),
        pre_mlp: norm(pack, "pre_feedforward_layernorm"),
        pre_experts: norm(pack, "pre_feedforward_layernorm_2"),
        router: pack.features(
            &format!("{prefix}router.scale"),
            &hidden,
            1.0 / (cfg.hidden as f32).sqrt(),
        ),
        post_mlp: norm(pack, "post_feedforward_layernorm_1"),
        post_experts: norm(pack, "post_feedforward_layernorm_2"),
        post_both: norm(pack, "post_feedforward_layernorm"),
        q: pack.uniform(&(attn("q_norm") + ".weight")),
        k: pack.uniform(&(attn("k_norm") + ".weight")),
        layer_scalar: pack.uniform(&scalar),
        rms_scale: pack.over_square(&scalar, 1.0 / f64::from(cfg.hidden)),
        rms_bias: pack.over_square(&scalar, f64::from(cfg.eps)),
        expert_scale: pack.repeated(&format!("{prefix}router.per_expert_scale"), cfg.n_exp),
        qkv_scale: pack.scales(&qkv),
        o_scale: pack.scales(&[(attn("o_proj"), hidden.clone())]),
        mlp_scale: pack.scales(&gate_up),
        down_scale: pack.scales(&[(mlp("down_proj"), hidden.clone())]),
    };
    columns.all.n = pack.columns - first;
    Layer {
        index,
        cache: match global {
            true => Cache::Global(slot),
            false => Cache::Sliding(slot),
        },
        qkv: pack.tiles(&qkv, &hidden),
        o: pack.tiles(&[(attn("o_proj"), hidden.clone())], &heads),
        gate_up: pack.tiles(&gate_up, &hidden),
        down: pack.tiles(&[(mlp("down_proj"), hidden.clone())], &share),
        columns,
        prefix,
    }
}

impl Plan<'_> {
    fn layer(&mut self, l: &Layer, next: &NextLayer) -> Result<(), String> {
        let (at, c) = (Some(l.index), &l.columns);
        let w = |name: &str| l.weight(name);
        let linear = |x: &str, weight: Tiles, scale: Columns, out: &str| Op::Linear {
            x: x.into(),
            weight,
            scale,
            out: out.into(),
        };

        self.push(at, linear("normed", l.qkv, c.qkv_scale, "qkv"), &[])?;
        self.norm_rope(l)?;
        let out = "attended".to_string();
        let (attention, append) = match l.cache {
            Cache::Sliding(slot) => (
                Op::AttentionSliding { slot, out },
                Op::AppendSliding { slot },
            ),
            Cache::Global(slot) => (Op::AttentionGlobal { slot, out }, Op::AppendGlobal { slot }),
        };
        self.push(at, attention, &[])?;
        self.push(at, linear("attended", l.o, c.o_scale, "attention"), &[])?;
        self.push(at, append, &[])?;

        let exchange = |x: &str, out: &str| Op::Exchange {
            x: x.into(),
            out: out.into(),
        };
        self.push(at, exchange("attention", "attention_sum"), &[])?;
        let seam = Op::NormResidualNorm {
            x: "attention_sum".into(),
            post_gain: c.post_attention,
            readers: vec![
                reader(c.pre_mlp, "mlp_in"),
                reader(c.pre_experts, "experts_in"),
                reader(c.router, "router_in"),
            ],
        };
        let (post, pre, pre2, router) = (
            w("post_attention_layernorm"),
            w("pre_feedforward_layernorm"),
            w("pre_feedforward_layernorm_2"),
            format!("{}router.scale", l.prefix),
        );
        let seam_sites =
            [&post, &pre, &pre2, &router].map(|w| (Lowering::NormResidualNorm, w.as_str()));
        self.push(at, seam, &seam_sites)?;
        let route = Op::Router {
            x: "router_in".into(),
            expert_scale: c.expert_scale,
        };
        self.push(at, route, &[])?;
        let experts = weights::experts_of(&self.chip.shape, l.index);
        let (x, act, out) = (
            "experts_in".into(),
            ACT.into(),
            "branches.experts".to_string(),
        );
        // They start to load ahead of the dense MLP.
        let (fetch, run) = match self.experts {
            Experts::Routed => (
                Op::FetchExperts { experts },
                Op::RoutedExperts { x, act, out },
            ),
            Experts::Listed(slots) => (
                Op::ListExperts {
                    experts,
                    slots: slots.all,
                    ahead: PAIRS_AHEAD,
                },
                Op::ListedExperts { x, act, out },
            ),
        };
        self.push(at, fetch, &[])?;

        // Both branches land in one value, so one exchange sums them.
        self.gated_linear(l, l.gate_up())?;
        let down = linear("mlp_hidden", l.down, c.down_scale, "branches.mlp");
        // The next layer's inputs load while the last long op of this one runs.
        self.push(next.index, next.inputs.clone(), &[])?;
        self.push(at, down, &[])?;
        self.push(at, run, &[])?;
        self.push(at, exchange("branches", "branch_sums"), &[])?;
        self.layer_end(l, next, "branch_sums")
    }

    fn norm_rope(&mut self, l: &Layer) -> Result<(), String> {
        let (q_gain, k_gain) = (l.columns.q, l.columns.k);
        let op = match l.cache {
            Cache::Sliding(_) => Op::NormRopeSliding { q_gain, k_gain },
            Cache::Global(_) => Op::NormRopeGlobal { q_gain, k_gain },
        };
        let (q, k) = (l.weight("self_attn.q_norm"), l.weight("self_attn.k_norm"));
        let fusions = [&q, &k].map(|w| (Lowering::NormRope, w.as_str()));
        self.push(Some(l.index), op, &fusions)
    }

    fn gated_linear(&mut self, l: &Layer, gate_up: Matrix) -> Result<(), String> {
        let op = Op::GatedLinear {
            x: "mlp_in".into(),
            weight: gate_up.weight,
            scale: gate_up.scale,
            act: ACT.into(),
            out: "mlp_hidden".into(),
        };
        let (gate, up) = (l.weight("mlp.gate_proj"), l.weight("mlp.up_proj"));
        let fusions = [&gate, &up].map(|w| (Lowering::GatedMlp, w.as_str()));
        self.push(Some(l.index), op, &fusions)
    }

    /// From the two branches' sums to the next layer's input.
    fn layer_end(&mut self, l: &Layer, next: &NextLayer, sums: &str) -> Result<(), String> {
        let (at, c) = (Some(l.index), &l.columns);
        let w = |name: &str| l.weight(name);
        let (post_mlp, post_experts) = (
            w("post_feedforward_layernorm_1"),
            w("post_feedforward_layernorm_2"),
        );
        let join = Op::NormPairAdd {
            x: sums.into(),
            a_gain: c.post_mlp,
            b_gain: c.post_experts,
            out: "feed_forward".into(),
        };
        let pair = [&post_mlp, &post_experts].map(|w| (Lowering::NormPairAdd, w.as_str()));
        self.push(at, join, &pair)?;
        let end = Op::NormResidualScaleNorm {
            x: "feed_forward".into(),
            post_gain: c.post_both,
            rms_scale: c.rms_scale,
            rms_bias: c.rms_bias,
            scale: c.layer_scalar,
            reader: Reader {
                split: next.split.clone(),
                ..reader(next.gain, "normed")
            },
        };
        let (post_both, scalar) = (
            w("post_feedforward_layernorm"),
            format!("{}layer_scalar", l.prefix),
        );
        let end_sites =
            [&post_both, &scalar, &next.norm].map(|w| (Lowering::NormResidualNorm, w.as_str()));
        self.push(at, end, &end_sites)
    }
}

impl Plan<'_> {
    fn embedding(&mut self, cfg: &Cfg, op: impl Fn(f32) -> Op) -> Result<(), String> {
        let table = format!("{}embed_tokens.weight", cfg.prefix);
        let site = (Lowering::EmbeddingScale, table.as_str());
        self.push(None, op(cfg.emb_scale), &[site])
    }

    fn first_norm(&mut self, cfg: &Cfg, first: &Layer, start: &NextLayer) -> Result<(), String> {
        self.push(start.index, start.inputs.clone(), &[])?;
        let norm = Op::Norm {
            reader: reader(start.gain, "normed"),
        };
        let first_reads = ["q_proj", "k_proj", "v_proj"]
            .iter()
            .take(if cfg.is_full[0] { 2 } else { 3 })
            .map(|p| first.weight(&format!("self_attn.{p}")))
            .chain([start.norm.clone()])
            .collect::<Vec<_>>();
        let first_sites = first_reads
            .iter()
            .map(|w| (Lowering::NormLinear, w.as_str()))
            .collect::<Vec<_>>();
        self.push(start.index, norm, &first_sites)
    }
}

/// What a layer's last op feeds: the next layer, the next stage, or the head.
#[derive(Clone)]
struct NextLayer {
    index: Option<u32>,
    norm: String,
    gain: Columns,
    /// `Reader::split` of its norm.
    split: Vec<u32>,
    inputs: Op,
}

impl NextLayer {
    fn of(l: &Layer, chip: &Chip, experts: Experts) -> NextLayer {
        NextLayer {
            index: Some(l.index),
            norm: l.weight("input_layernorm"),
            gain: l.columns.input,
            split: vec![],
            inputs: Op::LayerInputs {
                columns: l.columns.all,
                router: l.index,
                cache: l.cache,
                open: chip.rows == 1,
                expert_scales: matches!(experts, Experts::Listed(_)),
            },
        }
    }

    /// The same layer seen from the stage before it, which only runs its first norm.
    fn in_next_stage(l: &Layer, chip: &Chip, experts: Experts) -> NextLayer {
        NextLayer {
            inputs: Op::NormInputs {
                columns: l.columns.input,
            },
            ..NextLayer::of(l, chip, experts)
        }
    }
}

/// Products of an op, about nine tenths of its instructions.
fn products(chip: &Chip, op: &Op) -> u32 {
    let (s, rows) = (&chip.shape, chip.rows);
    let expert = 6 * s.hidden + 1;
    match op {
        Op::Linear { weight, .. } | Op::GatedLinear { weight, .. } => {
            weight.outputs * weight.inputs
        }
        Op::AttentionSliding { .. } => rows * s.sliding_head * (2 * s.ring_blocks + 1),
        Op::AttentionGlobal { .. } => {
            (rows * s.global_blocks + s.open_rows) * (2 * s.global_head + 1)
        }
        Op::RoutedExperts { .. } => s.routed * expert,
        // Each slot is two products and a share of the scales more, which the op that lists them counts.
        Op::ListExperts { slots, .. } => slots * expert,
        Op::Head { .. } => s.vocab_chunks * s.hidden,
        _ => 0,
    }
}

/// The first layer of every stage but the first: the fewest stages below `MAX_INSTRUCTIONS`, with the
/// longest as short as it can be.
fn cuts(chip: &Chip, step: &[StepOp]) -> Vec<u32> {
    let mut layers: Vec<u32> = vec![];
    for o in step {
        let l = o.layer.unwrap_or(layers.len().saturating_sub(1) as u32) as usize;
        layers.resize(layers.len().max(l + 1), 0);
        layers[l] += products(chip, &o.op) * 10 / 9;
    }
    // First layers of stages no longer than `most`, filled in order.
    let fill = |most: u32| {
        let (mut first, mut used) = (vec![], 0);
        for (l, n) in (0..).zip(&layers) {
            if used + n > most && used > 0 {
                first.push(l);
                used = 0;
            }
            used += n;
        }
        first
    };
    let stages = fill(MAX_INSTRUCTIONS).len();
    let (mut low, mut high) = (layers.iter().copied().max().unwrap_or(0), MAX_INSTRUCTIONS);
    while low < high {
        let most = low + (high - low) / 2;
        match fill(most).len() > stages {
            true => low = most + 1,
            false => high = most,
        }
    }
    fill(low)
}

/// The ops of a rung's decode step, by stage. `cuts` are the first layers of the later stages.
fn decode(
    sites: &RewriteSites,
    cfg: &Cfg,
    chip: &Chip,
    experts: Experts,
    layers: &[Layer],
    head: &NextLayer,
    cuts: &[u32],
) -> Result<Vec<Vec<StepOp>>, String> {
    let mut plan = Plan {
        sites,
        chip,
        experts,
        stages: vec![vec![]],
    };
    let counted = matches!(experts, Experts::Listed(slots) if slots.limit(chip).is_some());
    let first = layers.first().ok_or("no layers")?;
    let by_slot = chip.rows < chip.slots;
    plan.push(None, Op::StepInputs { by_slot }, &[])?;
    plan.embedding(cfg, |scale| Op::Embedding { scale })?;
    plan.first_norm(cfg, first, &NextLayer::of(first, chip, experts))?;
    for (i, l) in layers.iter().enumerate() {
        let next = layers.get(i + 1);
        let cut = next.filter(|n| cuts.contains(&n.index));
        let feeds = match (next, cut) {
            (None, _) => None,
            (Some(next), None) => Some(NextLayer::of(next, chip, experts)),
            (Some(next), Some(_)) => Some(NextLayer::in_next_stage(next, chip, experts)),
        };
        plan.layer(l, feeds.as_ref().unwrap_or(head))?;
        if let Some(next) = cut {
            let mut values: Vec<String> = ["hidden", "normed"].map(String::from).into();
            values.extend(counted.then(|| "needed".into()));
            let inputs = NextLayer::of(next, chip, experts).inputs;
            plan.push(
                None,
                Op::Send {
                    values: values.clone(),
                },
                &[],
            )?;
            plan.stages.push(vec![]);
            plan.push(None, Op::StepInputs { by_slot }, &[])?;
            plan.push(Some(next.index), inputs, &[])?;
            plan.push(Some(next.index), Op::Receive { values }, &[])?;
        }
    }
    plan.push(None, Op::Head { x: "normed".into() }, &[])?;
    if cfg.softcap <= 0.0 {
        return Err("a head without a final softcap".into());
    }
    let token = Op::NextToken {
        softcap: cfg.softcap,
        top_k: TOP_K,
        counted,
        nan: NAN_ID,
        ordered: false,
    };
    plan.push(None, token, &[])?;
    Ok(plan.stages)
}

/// Lower one decode step per entry of `spec.rows`, and the programs that keep their caches. `sites` are
/// `rewrite::fused_sites_for_config` of the same config: an op without its site is an error.
pub fn lower(
    level: IsaLevel,
    config: &Value,
    sites: &RewriteSites,
    spec: &StepSpec,
) -> Result<NeuronStep, String> {
    let cfg = config::gemma4(config)?;
    let rope = |kind: &str, key: &str| {
        let text = config.get("text_config").unwrap_or(config);
        text["rope_parameters"][kind][key].clone()
    };
    // The tables divide the exponent by the width of a head, also where only a part of it rotates.
    let whole = |kind| rope(kind, "partial_rotary_factor").as_f64().unwrap_or(1.0) == 1.0;
    let (sliding, full) = ("sliding_attention", "full_attention");
    if !whole(sliding) || !whole(full) && rope(full, "rope_type") != "proportional" {
        return Err("the decode step does not cover this rotary embedding".into());
    }
    let ascending = spec.rows.windows(2).all(|w| w[0] < w[1]);
    let Some(&widest) = spec.rows.last().filter(|_| ascending) else {
        return Err(format!("not ascending rungs: {:?}", spec.rows));
    };
    let rung = |rows: &u32| Chip::new(level, &cfg, *rows, widest, spec.context);
    let rungs = spec.rows.iter().map(rung).collect::<Result<Vec<_>, _>>()?;
    let chip = rungs[0];
    let mut pack = Packing::default();
    let (mut sliding, mut global) = (0, 0);
    let layers: Vec<Layer> = (0..cfg.layers)
        .map(|l| {
            let count = match cfg.is_full[l as usize] {
                true => &mut global,
                false => &mut sliding,
            };
            *count += 1;
            layer(&mut pack, &chip, &cfg, l, *count - 1)
        })
        .collect();
    let final_norm = format!("{}norm.weight", cfg.prefix);
    let final_gain = pack.features(&final_norm, &chip.whole(cfg.hidden), 1.0);
    let head = NextLayer {
        index: None,
        norm: final_norm,
        gain: final_gain,
        split: vec![],
        inputs: Op::HeadInputs {
            columns: Some(final_gain),
        },
    };
    let mut steps = vec![];
    for chip in &rungs {
        let step = |experts: Experts| -> Result<Step, String> {
            let stages = |cuts: &[u32]| decode(sites, &cfg, chip, experts, &layers, &head, cuts);
            let whole = stages(&[])?.concat();
            let mut stages = stages(&cuts(chip, &whole))?;
            if let Some(last) = stages.last_mut().filter(|_| spec.keep_hidden) {
                let x = "normed".into();
                last.push(StepOp {
                    layer: None,
                    fused: vec![],
                    op: Op::KeepHidden { x },
                });
            }
            Ok(Step { experts, stages })
        };
        let experts = match chip.rows {
            1 => vec![Experts::Routed],
            _ => (ExpertSlots::of(chip).into_iter().map(Experts::Listed)).collect(),
        };
        steps.push(
            experts
                .into_iter()
                .map(step)
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    let mut by_row = Packing::by_row(tiles::ROW_LOAD_TILES);
    let row_layers: Vec<RowLayer> = layers
        .iter()
        .map(|l| row_layer(&mut by_row, &chip, &cfg, l))
        .collect();
    let of_whole = |w: &WholeSpec| w.assign(&chip, cfg.layers);
    let experts = spec.prefill.as_ref().and_then(|p| p.whole.as_ref());
    let experts = experts.map(of_whole).transpose()?;
    let prefill = |p: &PrefillSpec, tiles: u32| {
        let widest = rungs.last().ok_or("no rung")?;
        let mut run = Run::new(*widest, tiles)?;
        if let Some(w) = p.whole.as_ref().filter(|_| tiles == whole::TILES) {
            run.form = Form::Whole { passes: w.passes };
        }
        let whole = |reach: &u32| reach % (BLOCK * widest.cores_per_half) == 0;
        let ends = p
            .reach
            .iter()
            .copied()
            .chain([spec.context])
            .collect::<Vec<_>>();
        if !p.reach.iter().all(whole) || ends[0] == 0 || ends.windows(2).any(|w| w[0] >= w[1]) {
            return Err(format!(
                "not ascending multiples of 512 below the context: {:?}",
                p.reach
            ));
        }
        let stages = |reach| {
            let experts = experts.as_ref();
            prefill::prefill(
                sites,
                &cfg,
                &run,
                reach,
                &layers,
                &row_layers,
                experts,
                &head,
            )
        };
        let short = p.reach.iter().map(|r| Ok((*r, stages(*r)?)));
        Ok(Prefill {
            run,
            stages: stages(spec.context)?,
            short: short.collect::<Result<_, String>>()?,
        })
    };
    let mut prefills = vec![];
    if let Some(p) = &spec.prefill {
        if p.tiles.is_empty() || p.tiles.windows(2).any(|w| w[0] >= w[1]) {
            return Err(format!("not ascending blocks a run: {:?}", p.tiles));
        }
        if p.whole.is_some() && p.tiles.last() != Some(&whole::TILES) {
            return Err(format!(
                "whole experts are for runs of {} blocks",
                whole::TILES
            ));
        }
        for tiles in &p.tiles {
            prefills.push(prefill(p, *tiles)?);
        }
        // There a prompt with refused rows starts over, with one block a run.
        if prefills.last().is_some_and(|p| !p.run.holds_any_block()) {
            return Err(format!(
                "one block can need more passes than the widest of {:?} has",
                p.tiles
            ));
        }
    }
    let by_row = prefills.iter().any(|p| p.run.by_row()).then_some(by_row);
    NeuronStep::new(
        level, cfg, rungs, spec, steps, prefills, pack, by_row, experts,
    )
}

fn step_plan(
    level: IsaLevel,
    chip: &Chip,
    context: u32,
    name: String,
    args: Vec<plow_asset::step_plan::Arg>,
    ops: Vec<StepOp>,
) -> StepPlan {
    StepPlan {
        version: VERSION,
        name,
        target: level.arch_flag().into(),
        cores: chip.cores,
        rows: chip.rows,
        block: 1,
        by_row: false,
        context,
        max_instructions: MAX_INSTRUCTIONS,
        loads: LOADS,
        load_tiles: LOAD_TILES,
        shape: chip.shape,
        args,
        ops,
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
