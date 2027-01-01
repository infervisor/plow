//! Trainium decode step of Gemma 4 26B-A4B: the checkpoint's config and the rewrite's fused sites lowered
//! to one [`StepPlan`], the packed tensors its cores bind, and the packet that places them.
//!
//! The split follows the measured placement rules (docs/bringup/isa/trn2.md §1, §4): every core reads
//! weights from its own HBM stack only, and an expert is cut across the four stacks, so each stack's two
//! cores run half of the routed experts on a quarter of the hidden features.

mod packet;
mod tables;
mod weights;

use hwspec::aws::isa::PARTITIONS;
use hwspec::IsaLevel;
use plow_asset::step_plan::{
    Cache, Columns, ModelShape, Op, Reader, Site, StepOp, StepPlan, Tiles, VERSION,
};
use serde_json::Value;

use crate::config::{self, Arch, Cfg};
use crate::rewrite_lower::{require_site, Lowering};
use crate::RewriteSites;

pub use packet::NeuronStep;
use weights::{Packing, Split};

/// Four buffers of 144 tiles keep the Tensor Engine fed (docs/bringup/isa/trn2.md §4).
const LOADS: u32 = 4;
const LOAD_TILES: u32 = 144;
/// Positions of a KV block.
const BLOCK: u32 = PARTITIONS;
/// Ids of a vocabulary chunk: one PSUM bank.
const CHUNK: u32 = 512;
const ACT: &str = "gelu_tanh";

#[derive(Clone, Copy, Debug)]
pub struct StepSpec {
    pub rows: u32,
    pub context: u32,
}

/// The checks every later index relies on, and the sizes they justify.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Chip {
    pub(crate) cores: u32,
    pub(crate) cores_per_stack: u32,
    pub(crate) cores_per_half: u32,
    pub(crate) shape: ModelShape,
}

impl Chip {
    fn new(level: IsaLevel, cfg: &Cfg, spec: &StepSpec) -> Result<Chip, String> {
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
        need(spec.rows == 1, "more than one row yet")?;
        need(
            spec.context > 0 && spec.context % (BLOCK * map.cores_per_half) == 0,
            "a context that is not a multiple of 512",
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
            cfg.n_exp <= PARTITIONS && cfg.top_k == 8,
            "this expert count or top k",
        )?;
        need(cfg.vocab % (cores * CHUNK) == 0, "this vocabulary")?;
        let global_layers = cfg.is_full.iter().filter(|g| **g).count() as u32;
        Ok(Chip {
            cores,
            cores_per_stack: map.cores_per_stack,
            cores_per_half: map.cores_per_half,
            shape: ModelShape {
                hidden: tiles(cfg.hidden),
                heads: cfg.heads / cores,
                sliding_head: tiles(cfg.hd_slide),
                global_head: tiles(cfg.hd_full),
                ring_blocks: cfg.window / BLOCK + 1,
                global_blocks: spec.context / BLOCK / map.cores_per_half,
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
}

struct Plan<'a> {
    sites: &'a RewriteSites,
    ops: Vec<StepOp>,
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
        self.ops.push(StepOp { layer, fused, op });
        Ok(())
    }
}

fn reader(gain: Columns, out: &str) -> Reader {
    Reader {
        gain,
        out: out.into(),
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
    let head = chip.whole(if global { cfg.hd_full } else { cfg.hd_slide });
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
        q: pack.features(&(attn("q_norm") + ".weight"), &head, 1.0),
        k: pack.features(&(attn("k_norm") + ".weight"), &head, 1.0),
        layer_scalar: pack.repeated(&format!("{prefix}layer_scalar"), 1),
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
        let (gate, up) = (w("mlp.gate_proj"), w("mlp.up_proj"));
        let linear = |x: &str, weight: Tiles, scale: Columns, out: &str| Op::Linear {
            x: x.into(),
            weight,
            scale,
            out: out.into(),
        };

        self.push(at, linear("normed", l.qkv, c.qkv_scale, "qkv"), &[])?;
        let (q_gain, k_gain) = (c.q, c.k);
        let out = || "attended".to_string();
        let (rope, attention, append) = match l.cache {
            Cache::Sliding(slot) => (
                Op::NormRopeSliding { q_gain, k_gain },
                Op::AttentionSliding { slot, out: out() },
                Op::AppendSliding { slot },
            ),
            Cache::Global(slot) => (
                Op::NormRopeGlobal { q_gain, k_gain },
                Op::AttentionGlobal { slot, out: out() },
                Op::AppendGlobal { slot },
            ),
        };
        let (q_norm, k_norm) = (w("self_attn.q_norm"), w("self_attn.k_norm"));
        let rotated = [
            (Lowering::NormRope, q_norm.as_str()),
            (Lowering::NormRope, k_norm.as_str()),
        ];
        self.push(at, rope, &rotated)?;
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
            layer: l.index,
            expert_scale: c.expert_scale,
        };
        self.push(at, route, &[])?;

        // Both branches land in one value, so one exchange sums them.
        let glu = Op::GatedLinear {
            x: "mlp_in".into(),
            weight: l.gate_up,
            scale: c.mlp_scale,
            act: ACT.into(),
            out: "mlp_hidden".into(),
        };
        let gated = [&gate, &up].map(|w| (Lowering::GatedMlp, w.as_str()));
        self.push(at, glu, &gated)?;
        self.push(next.index, next.inputs.clone(), &[])?;
        let down = linear("mlp_hidden", l.down, c.down_scale, "branches.mlp");
        self.push(at, down, &[])?;
        let experts = Op::Experts {
            x: "experts_in".into(),
            act: ACT.into(),
            out: "branches.experts".into(),
        };
        self.push(at, experts, &[])?;
        self.push(at, exchange("branches", "branch_sums"), &[])?;

        let (post_mlp, post_experts) = (
            w("post_feedforward_layernorm_1"),
            w("post_feedforward_layernorm_2"),
        );
        let join = Op::NormPairAdd {
            a: "branch_sums.mlp".into(),
            a_gain: c.post_mlp,
            b: "branch_sums.experts".into(),
            b_gain: c.post_experts,
            out: "feed_forward".into(),
        };
        let pair = [&post_mlp, &post_experts].map(|w| (Lowering::NormPairAdd, w.as_str()));
        self.push(at, join, &pair)?;
        let end = Op::NormResidualScaleNorm {
            x: "feed_forward".into(),
            post_gain: c.post_both,
            scale: c.layer_scalar,
            reader: reader(next.gain, "normed"),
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

/// What a layer's last op feeds: the next layer, or the head.
struct NextLayer {
    index: Option<u32>,
    norm: String,
    gain: Columns,
    inputs: Op,
}

impl NextLayer {
    fn of(l: &Layer) -> NextLayer {
        NextLayer {
            index: Some(l.index),
            norm: l.weight("input_layernorm"),
            gain: l.columns.input,
            inputs: Op::LayerInputs {
                columns: l.columns.all,
                router: l.index,
                cache: l.cache,
            },
        }
    }
}

/// Lower the decode step and the program that seals its caches. `sites` are
/// `rewrite::fused_sites_for_config` of the same config: an op without its site is an error.
pub fn lower(
    level: IsaLevel,
    config: &Value,
    sites: &RewriteSites,
    spec: &StepSpec,
) -> Result<NeuronStep, String> {
    let cfg = config::gemma4(config)?;
    let chip = Chip::new(level, &cfg, spec)?;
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
        inputs: Op::HeadInputs {
            columns: final_gain,
        },
    };
    let first = layers.first().ok_or("no layers")?;

    let mut plan = Plan { sites, ops: vec![] };
    plan.push(None, Op::StepInputs, &[])?;
    let table = format!("{}embed_tokens.weight", cfg.prefix);
    let embedding = Op::Embedding {
        scale: cfg.emb_scale,
    };
    plan.push(
        None,
        embedding,
        &[(Lowering::EmbeddingScale, table.as_str())],
    )?;
    let start = NextLayer::of(first);
    plan.push(start.index, start.inputs.clone(), &[])?;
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
    plan.push(start.index, norm, &first_sites)?;
    for (i, l) in layers.iter().enumerate() {
        let next = layers.get(i + 1).map(NextLayer::of);
        plan.layer(l, next.as_ref().unwrap_or(&head))?;
    }
    plan.push(None, Op::Head { x: "normed".into() }, &[])?;
    plan.push(None, Op::NextToken, &[])?;

    let seal = (0..sliding)
        .map(|slot| Op::SealSliding { slot })
        .chain((0..global).map(|slot| Op::SealGlobal { slot }))
        .map(|op| StepOp {
            layer: None,
            fused: vec![],
            op,
        })
        .collect();
    NeuronStep::new(level, cfg, chip, spec, plan.ops, seal, pack)
}

fn step_plan(
    level: IsaLevel,
    chip: &Chip,
    spec: &StepSpec,
    name: &str,
    args: Vec<plow_asset::step_plan::Arg>,
    ops: Vec<StepOp>,
) -> StepPlan {
    StepPlan {
        version: VERSION,
        name: format!("{name}_r{}_c{}", spec.rows, spec.context),
        target: level.arch_flag().into(),
        cores: chip.cores,
        rows: spec.rows,
        context: spec.context,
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
