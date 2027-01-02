//! The ops of a prefill run: blocks of 128 positions of any prompts through all layers, into the caches that the
//! decode steps read. Weights, norms and fused sites are the decode's.

use plow_asset::neuron_packet::NAN_ID;
use plow_asset::neuron_weights::{experts_of, WholeExperts};
use plow_asset::step_plan::{Cache, Columns, Op, Reader, StepOp, Tiles};

use super::tiles::{Form, Run, LANES};
use super::{reader, whole, Experts, Layer, Matrix, NextLayer, Plan, RowLayer, ACT, BLOCK, TOP_K};
use crate::config::Cfg;
use crate::rewrite_lower::Lowering;
use crate::RewriteSites;

/// The ops of a prefill by stage: `run.layers` layers each, then the head alone, which a run that ends no
/// prompt leaves out. `reach`: positions of a prompt that the global layers read. `by_row`: the matrices of a run
/// of that form. `whole`: where the experts of a run of `Form::Whole` lie.
pub(super) fn prefill(
    sites: &RewriteSites,
    cfg: &Cfg,
    run: &Run,
    reach: u32,
    layers: &[Layer],
    by_row: &[RowLayer],
    whole: Option<&WholeExperts>,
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
    let split = match run.form {
        Form::ByOutput { .. } => split(chip.shape.hidden),
        Form::ByRow { .. } | Form::Whole { .. } => vec![],
    };
    let of_tiles = |l| NextLayer::of_tiles(l, split.clone());
    plan.first_norm(cfg, first, &of_tiles(first))?;
    let last = NextLayer {
        inputs: Op::NormInputs { columns: head.gain },
        ..head.clone()
    };
    for (i, l) in layers.iter().enumerate() {
        let next = layers.get(i + 1);
        let cut = next.filter(|n| n.index % run.layers == 0);
        let feeds = match (next, cut) {
            (None, _) => None,
            (Some(next), None) => Some(of_tiles(next)),
            (Some(next), Some(_)) => Some(NextLayer::in_next_stage(next, chip, Experts::Routed)),
        };
        let feeds = feeds.as_ref().unwrap_or(&last);
        match run.form {
            Form::ByOutput { passes } => plan.tiles_layer(run, passes, reach, l, feeds)?,
            Form::ByRow { .. } | Form::Whole { .. } => {
                let matrices = by_row.get(i).ok_or("no matrices by row")?;
                plan.row_tiles_layer(run.form, whole, reach, l, matrices, feeds)?;
            }
        }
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
            let inputs = of_tiles(next).inputs;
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
    fn of_tiles(l: &Layer, split: Vec<u32>) -> NextLayer {
        NextLayer {
            index: Some(l.index),
            norm: l.weight("input_layernorm"),
            gain: l.columns.input,
            split,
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
        passes: u32,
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
        let (attend, keep) = self.attend_tiles(l, reach);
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
        let lanes = LANES;
        let pieces = Op::PlanPieces {
            x,
            routing: "routing".into(),
            row_scale: "row_scale".into(),
            passes,
            lanes,
        };
        self.push(at, pieces, &[])?;
        self.gated_linear(l, l.gate_up())?;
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
        self.layer_end(l, next, "branch_sums")
    }

    fn attend_tiles(&self, l: &Layer, reach: u32) -> (Op, Op) {
        let out = "attended".to_string();
        match l.cache {
            Cache::Sliding(slot) => (
                Op::AttendTilesSliding { slot, out },
                Op::KeepTilesSliding { slot },
            ),
            Cache::Global(slot) => {
                let blocks = reach / BLOCK / self.chip.cores_per_half;
                let attend = Op::AttendTilesGlobal { slot, blocks, out };
                (attend, Op::KeepTilesGlobal { slot })
            }
        }
    }

    /// A layer of `StepPlan::by_row`.
    fn row_tiles_layer(
        &mut self,
        form: Form,
        experts: Option<&WholeExperts>,
        reach: u32,
        l: &Layer,
        m: &RowLayer,
        next: &NextLayer,
    ) -> Result<(), String> {
        let (at, c) = (Some(l.index), &l.columns);
        let w = |name: &str| l.weight(name);
        let linear = |x: &str, m: &Matrix, out: &str| Op::Linear {
            x: x.into(),
            weight: m.weight,
            scale: m.scale,
            out: out.into(),
        };
        let keys_values = Op::KeysValues {
            x: "normed".into(),
            weight: m.keys_values.weight,
            scale: m.keys_values.scale,
            k_gain: c.k,
        };
        let queries = Op::Queries {
            x: "normed".into(),
            weight: m.queries.weight,
            scale: m.queries.scale,
            q_gain: c.q,
        };
        let (q, k) = (w("self_attn.q_norm"), w("self_attn.k_norm"));
        self.push(at, keys_values, &[(Lowering::NormRope, &k)])?;
        self.push(at, queries, &[(Lowering::NormRope, &q)])?;
        let (attend, keep) = self.attend_tiles(l, reach);
        self.push(at, attend, &[])?;
        self.push(at, keep, &[])?;
        self.push(at, linear("attended", &m.o, "attention"), &[])?;

        let seam = Op::NormResidualNorm {
            x: "attention".into(),
            post_gain: c.post_attention,
            readers: vec![
                reader(c.pre_experts, "experts_in"),
                reader(c.router, "router_in"),
                reader(c.pre_mlp, "mlp_in"),
            ],
        };
        let sites = [
            w("post_attention_layernorm"),
            w("pre_feedforward_layernorm_2"),
            format!("{}router.scale", l.prefix),
            w("pre_feedforward_layernorm"),
        ];
        let sites = sites
            .each_ref()
            .map(|w| (Lowering::NormResidualNorm, w.as_str()));
        self.push(at, seam, &sites)?;
        let (x, routing, row_scale) = ("experts_in", "routing", "row_scale");
        let scale = Op::ScaleRows {
            x: x.into(),
            out: row_scale.into(),
        };
        self.push(at, scale, &[])?;
        let route = Op::RouteTiles {
            x: "router_in".into(),
            expert_scale: c.expert_scale,
            out: routing.into(),
        };
        self.push(at, route, &[])?;
        let (singles, pairs, passes, lanes) = match form {
            Form::ByRow { singles, pairs } => (singles, pairs, None, LANES),
            Form::Whole { passes } => (0, 0, Some(passes), whole::LANES),
            Form::ByOutput { .. } => return Err("not a layer by row".into()),
        };
        let turns = Op::PlanTurns {
            x: x.into(),
            routing: routing.into(),
            row_scale: row_scale.into(),
            singles,
            pairs,
            passes,
            lanes,
        };
        self.push(at, turns, &[])?;
        self.gated_linear(l, m.gate_up)?;
        self.push(at, linear("mlp_hidden", &m.down, "branches.mlp"), &[])?;
        let experts = Op::ExpertTurns {
            experts: match experts {
                Some(whole) if passes.is_some() => whole.of_layer(l.index),
                _ => experts_of(&self.chip.shape, l.index),
            },
            act: ACT.into(),
        };
        self.push(at, experts, &[])?;
        self.push(next.index, next.inputs.clone(), &[])?;
        let out = "branches.experts".into();
        self.push(at, Op::AddPieces { out }, &[])?;
        self.layer_end(l, next, "branches")
    }
}
