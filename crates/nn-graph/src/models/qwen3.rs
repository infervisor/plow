//! Qwen3 / Qwen2.5 text decoder → symbolic operator graph.
//!
//! Standard pre-norm decoder: RMSNorm, GQA with RoPE, SwiGLU MLP. Differs
//! from the LLaMA family in two ways: per-head qk-norm before RoPE, and an
//! explicit `head_dim` decoupled from hidden/heads (Qwen3-4B: 2560/32 but
//! head_dim 128).

use super::config::{parse_dtype, Qwen3Config};
use crate::op::ActKind;
use crate::Nn;
use crate::{DType, Dim, Graph, TensorId};

pub fn build(cfg: &Qwen3Config) -> Graph {
    build_inner(cfg, None, false, 0)
}

/// Build as a text ENCODER: no lm_head; the final RMSNorm'd hidden states
/// `[B, S, H]` are the last output. `taps` lists layer indices whose
/// residual-stream output is additionally marked as an output (in the given
/// order, before the final hidden states). Pass `&[]` for last-hidden-state
/// only — the Z-Image text-encoder configuration.
pub fn build_encoder(cfg: &Qwen3Config, taps: &[u32]) -> Graph {
    build_inner(cfg, Some(taps), false, 0)
}

pub(super) fn build_vl_conditioner(
    cfg: &Qwen3Config,
    layers: &[u32],
    deepstack_layers: u32,
) -> Graph {
    build_inner(cfg, Some(layers), true, deepstack_layers)
}

fn build_inner(
    cfg: &Qwen3Config,
    encoder_taps: Option<&[u32]>,
    multimodal: bool,
    deepstack_layers: u32,
) -> Graph {
    let dt = parse_dtype(cfg.torch_dtype.as_deref());
    let mut nn = Nn::new(dt, dt);

    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;

    let b = nn.sym("B");
    let s = nn.sym("S");

    let ids = nn.input("input_ids", nn.shape([b.clone(), s.clone()]), DType::I32);
    let mut x = nn.embedding("model.embed_tokens", ids, cfg.vocab_size, h);
    let phases = if multimodal {
        nn.name_activation(x, "inputs_embeds");
        let phases = nn.input(
            "language_phases",
            nn.shape([
                b.clone(),
                s.clone(),
                Dim::stat(cfg.head_dim() / 2),
                Dim::stat(2),
            ]),
            DType::F32,
        );
        Some(phases)
    } else {
        None
    };
    let norm = |nn: &mut Nn, name: &str, x| {
        if multimodal {
            super::image_attention::rmsnorm_before_gain(nn, name, x, h, eps)
        } else {
            nn.rmsnorm(name, x, h, eps)
        }
    };

    let mask = (multimodal && cfg.use_qk_norm).then(|| {
        nn.input(
            "attention_bias",
            nn.shape([b.clone(), Dim::stat(1), s.clone(), s.clone()]),
            DType::F32,
        )
    });
    let mut selected = Vec::new();
    let layers = encoder_taps.unwrap_or(&[]);
    let depth = if multimodal {
        layers.last().copied().unwrap_or(cfg.num_hidden_layers)
    } else {
        cfg.num_hidden_layers
    };
    for layer in 0..depth {
        let p = format!("model.layers.{layer}");
        nn.begin_block(&p);

        // --- attention block (pre-norm residual) ---
        let residual = x;
        let normed = norm(&mut nn, &format!("{p}.input_layernorm"), x);
        let attn = attention(&mut nn, cfg, &p, normed, &b, &s, phases, mask);
        x = nn.add(residual, attn);

        // --- MLP block (pre-norm residual, SwiGLU) ---
        let residual = x;
        let normed = norm(&mut nn, &format!("{p}.post_attention_layernorm"), x);
        let mlp = swiglu_mlp(&mut nn, &p, normed, h, cfg.intermediate_size);
        x = nn.add(residual, mlp);

        if layer < deepstack_layers {
            let visual = nn.input(
                &format!("deepstack.{layer}"),
                nn.shape([b.clone(), s.clone(), Dim::stat(h)]),
                DType::F32,
            );
            x = nn.add(x, visual);
        }
        if multimodal {
            nn.name_activation(x, format!("{p}.output"));
        }
        if multimodal && layers.contains(&(layer + 1)) {
            selected.push(x);
        } else if let Some(taps) = encoder_taps {
            if !multimodal && taps.contains(&layer) {
                nn.mark_output(x);
            }
        }
    }
    nn.end_block();

    if !selected.is_empty() {
        // The singleton reshape also materializes an output role outside the final block.
        let out = if selected.len() == 1 {
            nn.reshape(selected[0], [b.clone(), s.clone(), Dim::stat(h)])
        } else {
            nn.concat(-1, selected)
        };
        nn.name_activation(out, "last_hidden_state");
        nn.mark_output(out);
        return nn.finish();
    }
    x = norm(&mut nn, "model.norm", x);
    if multimodal {
        nn.name_activation(x, "last_hidden_state");
    }
    if encoder_taps.is_some() {
        nn.mark_output(x);
        return nn.finish();
    }
    let logits = if cfg.tie_word_embeddings {
        nn.linear("model.embed_tokens", x, h, cfg.vocab_size, false)
    } else {
        nn.linear("lm_head", x, h, cfg.vocab_size, false)
    };
    nn.mark_output(logits);
    nn.finish()
}

fn attention(
    nn: &mut Nn,
    cfg: &Qwen3Config,
    prefix: &str,
    x: TensorId,
    b: &Dim,
    s: &Dim,
    phases: Option<TensorId>,
    mask: Option<TensorId>,
) -> TensorId {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let nkv = cfg.kv_heads();
    let hd = cfg.head_dim();
    let q_dim = nh as i64 * hd;
    let kv_dim = nkv as i64 * hd;

    let q = nn.linear(
        &format!("{prefix}.self_attn.q_proj"),
        x,
        h,
        q_dim,
        cfg.qkv_bias,
    );
    let k = nn.linear(
        &format!("{prefix}.self_attn.k_proj"),
        x,
        h,
        kv_dim,
        cfg.qkv_bias,
    );
    let v = nn.linear(
        &format!("{prefix}.self_attn.v_proj"),
        x,
        h,
        kv_dim,
        cfg.qkv_bias,
    );

    // Split heads: [B, S, n*hd] -> [B, S, n, hd].
    let q = nn.reshape(
        q,
        [b.clone(), s.clone(), Dim::stat(nh as i64), Dim::stat(hd)],
    );
    let k = nn.reshape(
        k,
        [b.clone(), s.clone(), Dim::stat(nkv as i64), Dim::stat(hd)],
    );
    let v = nn.reshape(
        v,
        [b.clone(), s.clone(), Dim::stat(nkv as i64), Dim::stat(hd)],
    );

    // Qwen3 adds per-head Q/K RMSNorm. Qwen2/Qwen2.5 goes directly to RoPE.
    let (q, k) = if cfg.use_qk_norm {
        (
            nn.rmsnorm(
                &format!("{prefix}.self_attn.q_norm"),
                q,
                hd,
                cfg.rms_norm_eps,
            ),
            nn.rmsnorm(
                &format!("{prefix}.self_attn.k_norm"),
                k,
                hd,
                cfg.rms_norm_eps,
            ),
        )
    } else {
        (q, k)
    };
    let attn = if let Some(phases) = phases {
        let shape = |heads| {
            [
                b.clone(),
                s.clone(),
                Dim::stat(i64::from(heads)),
                Dim::stat(hd),
            ]
        };
        let q = super::qwen_vl::rotate_half(nn, q, shape(nh), phases);
        let k = super::qwen_vl::rotate_half(nn, k, shape(nkv), phases);
        let mut repeat_kv = |x| {
            let dims = |groups| {
                [
                    b.clone(),
                    s.clone(),
                    Dim::stat(i64::from(nkv)),
                    Dim::stat(groups),
                    Dim::stat(hd),
                ]
            };
            let x = nn.reshape(x, dims(1));
            let x = nn.broadcast(x, dims(i64::from(nh / nkv)));
            nn.reshape(x, shape(nh))
        };
        let k = repeat_kv(k);
        let v = repeat_kv(v);
        match mask {
            Some(m) => nn.masked_attention(q, k, v, m, nh, hd as u32),
            None => nn.attention(q, k, v, nh, nh, hd as u32, true, None, None),
        }
    } else {
        let q = nn.rope(q, hd as u32, cfg.rope_theta);
        let k = nn.rope(k, hd as u32, cfg.rope_theta);
        nn.attention(q, k, v, nh, nkv, hd as u32, true, None, None)
    };

    let merged = nn.reshape(attn, [b.clone(), s.clone(), Dim::stat(q_dim)]);
    nn.linear(
        &format!("{prefix}.self_attn.o_proj"),
        merged,
        q_dim,
        h,
        false,
    )
}

/// SwiGLU MLP: `down(silu(gate(x)) * up(x))`.
fn swiglu_mlp(nn: &mut Nn, prefix: &str, x: TensorId, h: i64, inter: i64) -> TensorId {
    let gate = nn.linear(&format!("{prefix}.mlp.gate_proj"), x, h, inter, false);
    let up = nn.linear(&format!("{prefix}.mlp.up_proj"), x, h, inter, false);
    let gate = nn.act(ActKind::Silu, gate);
    let hidden = nn.mul(gate, up);
    nn.linear(&format!("{prefix}.mlp.down_proj"), hidden, inter, h, false)
}
