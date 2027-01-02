//! The ops of a prefill run: blocks of 128 positions of any prompts through all layers, into the caches that the
//! decode steps read. Weights, norms and fused sites are the decode's.

use plow_asset::neuron_packet::NAN_ID;
use plow_asset::neuron_weights::experts_of;
use plow_asset::step_plan::{Cache, Columns, Op, Reader, StepOp, Tiles};

use super::tiles::{Run, LANES};
use super::{reader, Experts, Layer, NextLayer, Plan, ACT, BLOCK, TOP_K};
use crate::config::Cfg;
use crate::rewrite_lower::Lowering;
use crate::RewriteSites;

/// The ops of a prefill by stage: `run.layers` layers each, then the head alone, which a run that ends no
/// prompt leaves out. `reach`: positions of a prompt that the global layers read.
pub(super) fn prefill(
    sites: &RewriteSites,
    cfg: &Cfg,
    run: &Run,
    reach: u32,
    layers: &[Layer],
    head: &NextLayer,
) -> Result<Vec<Vec<StepOp>>, String> {
    let chip = &run.chip;
    let mut plan = Plan {
        sites,
        chip,
        experts: Experts::Routed,
        stages: vec![vec![]],
    };
    let first = layers.first().ok_or("no layers")?;
    plan.push(None, Op::TileInputs {}, &[])?;
    plan.embedding(cfg, |scale| Op::EmbedTiles { scale })?;
    let hidden = chip.shape.hidden;
    plan.first_norm(cfg, first, &NextLayer::of_tiles(first, hidden))?;
    let last = NextLayer {
        inputs: Op::NormInputs { columns: head.gain },
        ..head.clone()
    };
    for (i, l) in layers.iter().enumerate() {
        let next = layers.get(i + 1);
        let cut = next.filter(|n| n.index % run.layers == 0);
        let feeds = match (next, cut) {
            (None, _) => None,
            (Some(next), None) => Some(NextLayer::of_tiles(next, hidden)),
            (Some(next), Some(_)) => Some(NextLayer::in_next_stage(next, chip, Experts::Routed)),
        };
        plan.tiles_layer(run, reach, l, feeds.as_ref().unwrap_or(&last))?;
        if let Some(next) = cut {
            let values: Vec<String> = ["hidden", "normed", "refused"].map(String::from).into();
            plan.push(
                None,
                Op::Send {
                    values: values.clone(),
                },
                &[],
            )?;
            plan.stages.push(vec![]);
            plan.push(None, Op::TileInputs {}, &[])?;
            let inputs = NextLayer::of_tiles(next, hidden).inputs;
            plan.push(Some(next.index), inputs, &[])?;
            plan.push(Some(next.index), Op::Receive { values }, &[])?;
        }
    }
    let values = vec!["normed".to_string()];
    plan.push(None, Op::CountRefused {}, &[])?;
    plan.push(
        None,
        Op::Send {
            values: values.clone(),
        },
        &[],
    )?;
    plan.stages.push(vec![]);
    plan.push(None, Op::HeadInputs { columns: None }, &[])?;
    plan.push(None, Op::Receive { values }, &[])?;
    let (x, out) = ("normed".into(), "last".to_string());
    plan.push(
        None,
        Op::LastRows {
            x,
            out: out.clone(),
        },
        &[],
    )?;
    plan.push(None, Op::Head { x: out }, &[])?;
    let token = Op::NextToken {
        softcap: cfg.softcap,
        top_k: TOP_K,
        counted: false,
        nan: NAN_ID,
        ordered: true,
    };
    plan.push(None, token, &[])?;
    Ok(plan.stages)
}

/// `Reader::split` ahead of q, k and v: their products start on a first small group while the others follow.
fn split(hidden: u32) -> Vec<u32> {
    let first = hidden.min(2);
    let rest = (first..hidden).step_by(5).map(|at| (hidden - at).min(5));
    [first].into_iter().chain(rest).collect()
}

impl NextLayer {
    /// Each block reads its own slot's caches, and none its open ones: the prefill writes whole blocks.
    fn of_tiles(l: &Layer, hidden: u32) -> NextLayer {
        NextLayer {
            index: Some(l.index),
            norm: l.weight("input_layernorm"),
            gain: l.columns.input,
            split: split(hidden),
            inputs: Op::LayerInputs {
                columns: l.columns.all,
                router: l.index,
                cache: l.cache,
                open: false,
                expert_scales: false,
            },
        }
    }
}

impl Plan<'_> {
    fn tiles_layer(
        &mut self,
        run: &Run,
        reach: u32,
        l: &Layer,
        next: &NextLayer,
    ) -> Result<(), String> {
        let (at, c) = (Some(l.index), &l.columns);
        let w = |name: &str| l.weight(name);
        let linear = |x: &str, weight: Tiles, scale: Columns, out: &str| Op::Linear {
            x: x.into(),
            weight,
            scale,
            out: out.into(),
        };
        let gather = |values: &[&str]| Op::Gather {
            values: values.iter().map(|v| v.to_string()).collect(),
            parts: 1,
            split: match values {
                [_] => split(run.chip.shape.hidden),
                _ => vec![],
            },
        };
        let send = |x: &str| Op::SendParts { x: x.into() };
        let scatter = |x: &str, out: &str| Op::Scatter {
            x: x.into(),
            out: out.into(),
            groups: 1,
        };
        self.push(at, gather(&["normed"]), &[])?;
        self.push(at, linear("normed", l.qkv, c.qkv_scale, "qkv"), &[])?;
        self.norm_rope(l)?;
        let out = "attended".to_string();
        let (attend, keep) = match l.cache {
            Cache::Sliding(slot) => (
                Op::AttendTilesSliding { slot, out },
                Op::KeepTilesSliding { slot },
            ),
            Cache::Global(slot) => {
                let blocks = reach / BLOCK / run.chip.cores_per_half;
                let attend = Op::AttendTilesGlobal { slot, blocks, out };
                (attend, Op::KeepTilesGlobal { slot })
            }
        };
        self.push(at, attend, &[])?;
        self.push(at, linear("attended", l.o, c.o_scale, "attention"), &[])?;
        self.push(at, keep, &[])?;
        self.push(at, send("attention"), &[])?;
        self.push(at, scatter("attention", "attention_sum"), &[])?;

        // The MLP's input is the experts' with another gain, so that one of them is exchanged.
        let readers: Vec<Reader> = vec![
            reader(c.pre_experts, "experts_in"),
            reader(c.router, "router_in"),
        ];
        let seam = Op::NormResidualNorm {
            x: "attention_sum".into(),
            post_gain: c.post_attention,
            readers,
        };
        let (post, pre, pre2, router) = (
            w("post_attention_layernorm"),
            w("pre_feedforward_layernorm"),
            w("pre_feedforward_layernorm_2"),
            format!("{}router.scale", l.prefix),
        );
        let norm = |w| (Lowering::NormResidualNorm, w);
        self.push(at, seam, &[&post, &pre2, &router].map(|w| norm(w.as_str())))?;
        let (x, out) = ("experts_in".to_string(), "row_scale".into());
        self.push(at, Op::ScaleRows { x: x.clone(), out }, &[])?;
        let route = Op::RouteTiles {
            x: "router_in".into(),
            expert_scale: c.expert_scale,
            out: "routing".into(),
        };
        self.push(at, route, &[])?;
        self.push(at, gather(&["experts_in", "routing", "row_scale"]), &[])?;
        let regain = Op::Regain {
            x: x.clone(),
            from: c.pre_experts,
            to: c.pre_mlp,
            out: "mlp_in".into(),
        };
        self.push(at, regain, &[norm(pre.as_str())])?;
        let (passes, lanes) = (run.passes, LANES);
        let pieces = Op::PlanPieces {
            x,
            routing: "routing".into(),
            row_scale: "row_scale".into(),
            passes,
            lanes,
        };
        self.push(at, pieces, &[])?;
        self.gated_linear(l)?;
        let down = linear("mlp_hidden", l.down, c.down_scale, "branches.mlp");
        self.push(at, down, &[])?;
        // It leaves SBUF here, for the experts' tiles, and is exchanged behind their passes.
        self.push(at, send("branches.mlp"), &[])?;
        let pieces = Op::ExpertPieces {
            experts: experts_of(&self.chip.shape, l.index),
            passes,
            lanes,
            skip_empty: false,
            act: ACT.into(),
        };
        self.push(at, pieces, &[])?;
        self.push(at, scatter("branches.mlp", "branch_sums.mlp"), &[])?;
        let out = "branches.experts".into();
        self.push(at, Op::AddPieces { out }, &[])?;
        self.push(next.index, next.inputs.clone(), &[])?;
        self.push(at, scatter("branches.experts", "branch_sums.experts"), &[])?;
        self.layer_end(l, next)
    }
}
