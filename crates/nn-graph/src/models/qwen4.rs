use super::{config::Qwen4Config, qwen3_5::GatedDelta};
use crate::op::{ActKind, Op, PadMode, ReduceKind};
use crate::{
    DType, Dim, ExpertLayerBinding, ExpertProjectionBinding, Graph, Nn, RoutedExpertBinding,
    TensorId,
};

fn d(n: u32) -> Dim {
    Dim::stat(n.into())
}

struct Decoder<'a> {
    c: &'a Qwen4Config,
    nn: Nn,
    b: Dim,
    s: Dim,
}

impl Decoder<'_> {
    fn project(&mut self, name: &str, x: TensorId, k: u32, n: u32) -> TensorId {
        self.nn.linear(name, x, k.into(), n.into(), false)
    }

    fn heads(&mut self, x: TensorId, heads: u32, width: u32) -> TensorId {
        self.nn
            .reshape(x, [self.b.clone(), self.s.clone(), d(heads), d(width)])
    }

    fn flat(&mut self, x: TensorId, width: u32) -> TensorId {
        self.nn
            .reshape(x, [self.b.clone(), self.s.clone(), d(width)])
    }

    fn norm(&mut self, p: &str, x: TensorId) -> TensorId {
        let c = self.c;
        let gamma = self.nn.param(&format!("{p}.weight"), [d(c.hc_hidden())]);
        let gamma = self.nn.reshape(gamma, [d(c.hc_count), d(c.hidden)]);
        self.nn
            .emit(Op::RmsNormZeroCentered { eps: c.eps }, vec![x, gamma])
    }

    fn mix(&mut self, p: &str, h: TensorId) -> (TensorId, TensorId) {
        let c = self.c;
        let n = self.norm(&format!("{p}.hc_norm"), h);
        let x = self.flat(n, c.hc_hidden());
        let u = self.project(
            &format!("{p}.input_mix_weight_down"),
            x,
            c.hc_hidden(),
            c.hc_lowrank,
        );
        let u = self.nn.scale(u, 1.0 / c.hc_count as f32);
        let u = self.nn.act(ActKind::Silu, u);
        let g = self.project(
            &format!("{p}.input_mix_weight_up"),
            u,
            c.hc_lowrank,
            c.hc_hidden(),
        );
        let g = self.nn.act(ActKind::Sigmoid, g);
        let g = self.heads(g, c.hc_count, c.hidden);
        let mixed = self.nn.mul(n, g);
        (self.nn.reduce(mixed, ReduceKind::Mean, 2, false), x)
    }

    fn inject(&mut self, p: &str, h: TensorId, n: TensorId, y: TensorId) -> TensorId {
        let c = self.c;
        let g = self.project(
            &format!("{p}.block_inject_weight"),
            n,
            c.hc_hidden(),
            c.hc_count,
        );
        let g = self.nn.scale(g, 1.0 / c.hc_count as f32);
        let g = self.nn.act(ActKind::Sigmoid, g);
        let g = self.nn.scale(g, 2.0);
        let g = self.heads(g, c.hc_count, 1);
        let y = self.heads(y, 1, c.hidden);
        let add = self.nn.mul(y, g);
        self.nn.add(h, add)
    }

    fn ple(&mut self, p: &str, h: TensorId) -> TensorId {
        let c = self.c;
        let w = c.hc_hidden();
        // The host supplies the sharded n-gram lookup at the packet input boundary.
        let embedding = self.nn.input(
            "in.ple_emb",
            self.nn
                .shape([self.b.clone(), self.s.clone(), d(c.ple_embed_dim)]),
            DType::BF16,
        );
        let k = self.project(&format!("{p}.key_proj"), embedding, c.ple_embed_dim, w);
        let v = self.project(
            &format!("{p}.value_proj"),
            embedding,
            c.ple_embed_dim,
            c.hidden,
        );
        let k = self.heads(k, c.hc_count, c.hidden);
        let k = self.norm(&format!("{p}.norm_key"), k);
        let q = self.norm(&format!("{p}.norm_query"), h);
        let gated = self.nn.emit(Op::PleGate { eps: 1e-6 }, vec![k, q, v]);
        let z = self.norm(&format!("{p}.norm_conv"), gated);
        let z = self.flat(z, w);
        let conv = self.nn.conv1d(
            &format!("{p}.conv1d.weight"),
            None,
            z,
            w.into(),
            w.into(),
            c.ple_conv_k.into(),
            Op::Conv1d {
                stride: 1,
                dilation: c.ple_dilation,
                groups: w,
                padding: ((c.ple_conv_k - 1) * c.ple_dilation, 0),
                pad_mode: PadMode::Zero,
            },
        );
        let y = self.nn.act(ActKind::Silu, conv);
        let y = self.heads(y, c.hc_count, c.hidden);
        let y = self.nn.add(gated, y);
        self.nn.add(h, y)
    }

    fn attention(&mut self, p: &str, x: TensorId) -> TensorId {
        let c = self.c;
        let qd = c.heads * c.hd;
        let kd = c.kv_heads * c.hd;
        let packed = self.project(&format!("{p}.q_proj"), x, c.hidden, 2 * qd);
        let packed = self.heads(packed, c.heads, 2 * c.hd);
        let q = self.nn.slice(packed, 3, 0, c.hd.into());
        let g = self.nn.slice(packed, 3, c.hd.into(), c.hd.into());
        let k = self.project(&format!("{p}.k_proj"), x, c.hidden, kd);
        let v = self.project(&format!("{p}.v_proj"), x, c.hidden, kd);
        let k = self.heads(k, c.kv_heads, c.hd);
        let v = self.heads(v, c.kv_heads, c.hd);
        let q = self
            .nn
            .rmsnorm_zero_centered(&format!("{p}.q_norm"), q, c.hd.into(), c.eps);
        let k = self
            .nn
            .rmsnorm_zero_centered(&format!("{p}.k_norm"), k, c.hd.into(), c.eps);
        let q = self.nn.rope(q, c.rotary, c.theta as f32);
        let k = self.nn.rope(k, c.rotary, c.theta as f32);
        let idx = self.project(
            &format!("{p}.indexer.index_qk_proj"),
            x,
            c.hidden,
            (c.idx_heads + c.idx_kv_heads) * c.idx_hd,
        );
        let wq = self
            .nn
            .param(&format!("{p}.indexer.q_layernorm.weight"), [d(c.idx_hd)]);
        let wk = self
            .nn
            .param(&format!("{p}.indexer.k_layernorm.weight"), [d(c.idx_hd)]);
        let a = self.nn.emit(
            Op::BlockSparseAttention {
                index_heads: c.idx_heads,
                index_kv_heads: c.idx_kv_heads,
                block_size: c.idx_compress,
                budget: c.idx_budget,
                rotary: c.rotary,
                theta: c.theta as f32,
                eps: c.eps,
            },
            vec![q, k, v, idx, wq, wk],
        );
        let g = self.nn.act(ActKind::Sigmoid, g);
        let y = self.nn.mul(a, g);
        let y = self.flat(y, qd);
        self.project(&format!("{p}.o_proj"), y, qd, c.hidden)
    }

    fn expert_weight(&mut self, weight: String, n: u32, k: u32) -> ExpertProjectionBinding {
        let fp8 = self.c.fp8_moe;
        self.nn.param_dtype(
            &weight,
            [d(n), d(k)],
            if fp8 { DType::F8E4M3 } else { DType::BF16 },
        );
        let scale = fp8.then(|| {
            let name = format!("{weight}_scale_inv");
            self.nn.fp8_scale_binding(
                &weight,
                &name,
                [d(n.div_ceil(128)), d(k.div_ceil(128))],
                [128, 128],
            );
            name
        });
        ExpertProjectionBinding { weight, scale }
    }

    fn experts(&mut self, p: &str, layer: usize, x: TensorId) -> TensorId {
        let c = self.c;
        let h = c.hidden;
        let routes =
            self.nn
                .moe_router_softmax(&format!("{p}.gate"), x, h.into(), c.n_exp, c.top_k, true);
        let routed_experts = (0..c.n_exp)
            .map(|i| {
                let e = format!("{p}.experts.{i}");
                RoutedExpertBinding {
                    gate: self.expert_weight(format!("{e}.gate_proj.weight"), c.moe_inter, h),
                    up: self.expert_weight(format!("{e}.up_proj.weight"), c.moe_inter, h),
                    down: self.expert_weight(format!("{e}.down_proj.weight"), h, c.moe_inter),
                }
            })
            .collect();
        self.nn.expert_binding(ExpertLayerBinding {
            block: layer as u32,
            layer_label: p.into(),
            num_experts: c.n_exp,
            top_k: c.top_k,
            scoring_func: "softmax".into(),
            norm_topk: true,
            route_scale: 1.0,
            n_group: 1,
            topk_group: 1,
            correction_bias: None,
            routed_experts,
        });
        let routed = self
            .nn
            .moe_experts(x, routes, c.n_exp, c.top_k, c.moe_inter, c.fp8_moe);
        let gate = self.project(
            &format!("{p}.shared_expert.gate_proj"),
            x,
            h,
            c.shared_inter,
        );
        let up = self.project(&format!("{p}.shared_expert.up_proj"), x, h, c.shared_inter);
        let gate = self.nn.act(ActKind::Silu, gate);
        let y = self.nn.mul(gate, up);
        let down = self.project(
            &format!("{p}.shared_expert.down_proj"),
            y,
            c.shared_inter,
            h,
        );
        let sg = self.project(&format!("{p}.shared_expert_gate"), x, h, 1);
        let sg = self.nn.act(ActKind::Sigmoid, sg);
        let shared = self.nn.mul(sg, down);
        self.nn.add(routed, shared)
    }
}

pub fn build(c: &Qwen4Config) -> Graph {
    let mut nn = Nn::new(DType::BF16, DType::BF16);
    let b = nn.sym("B");
    let s = nn.sym("S");
    let ids = nn.input("input_ids", nn.shape([b.clone(), s.clone()]), DType::I32);
    let embed = format!("{}embed_tokens", c.prefix);
    let x = nn.embedding(&embed, ids, c.vocab.into(), c.hidden.into());
    let x = nn.reshape(x, [b.clone(), s.clone(), d(1), d(c.hidden)]);
    let mut h = nn.broadcast(x, [b.clone(), s.clone(), d(c.hc_count), d(c.hidden)]);
    let mut m = Decoder { c, nn, b, s };
    for (layer, &full) in c.layers.iter().enumerate() {
        let p = format!("{}layers.{layer}", c.prefix);
        m.nn.begin_block(&p);
        if c.ple_layer == Some(layer) {
            h = m.ple(&format!("{p}.ple"), h);
        }
        let attn = format!("{p}.attn_hyper_connection");
        let (x, n) = m.mix(&attn, h);
        let y = if full {
            m.attention(&format!("{p}.self_attn"), x)
        } else {
            GatedDelta {
                hidden: c.hidden.into(),
                keys: (c.hk, c.dk.into()),
                values: (c.hv, c.dv.into()),
                kernel: c.conv,
                dtype: DType::BF16,
                eps: c.eps,
                gate: ActKind::Sigmoid,
            }
            .build(&mut m.nn, &p, x, &m.b, &m.s, |nn, name, x, k, n| {
                nn.linear(name, x, k, n, false)
            })
        };
        h = m.inject(&attn, h, n, y);
        let mlp = format!("{p}.mlp_hyper_connection");
        let (x, n) = m.mix(&mlp, h);
        let y = m.experts(&format!("{p}.mlp"), layer, x);
        h = m.inject(&mlp, h, n, y);
    }
    m.nn.end_block();
    let (x, _) = m.mix(&format!("{}hyper_connection_mixer", c.prefix), h);
    let out = m.project(
        if c.tied { &embed } else { "lm_head" },
        x,
        c.hidden,
        c.vocab,
    );
    m.nn.mark_output(out);
    m.nn.finish()
}
