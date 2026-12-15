use super::*;

// ===== Nemotron-3 Mamba-2 hybrid (M4). =========
// Nemotron-3 Nano 30B-A3B is a HYBRID: 52 layers = 23 Mamba-2 mixers + 23 MoE FFNs + 6 GQA
// attentions, interleaved by a `hybrid_override_pattern` string. The Mamba-2 mixer is the
// genuinely NEW piece (the first state-space op in the tree — DevOp::Mamba2Scan, op_mamba.cuh,
// and the `mamba_ref` golden below). The GQA-attention and MoE layers REUSE existing DevOps
// (the same attn/MoE ops gemma/kimi emit), so only the mamba mixer is new work.

/// One Nemotron layer's role. The `hybrid_override_pattern` chars map: 'M' => Mamba-2 mixer,
/// '*' => GQA attention, '-' => MoE FFN (Nemotron-3 is the MoE variant, so the MLP slot is MoE).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum NemoKind {
    Mamba,
    Attn,
    Moe,
}

impl NemoKind {
    /// Descriptor `kind` tag for this layer.
    pub(super) fn tag(self) -> &'static str {
        match self {
            NemoKind::Mamba => "mamba2",
            NemoKind::Attn => "gqa_attn",
            NemoKind::Moe => "moe_ffn",
        }
    }
}

/// Nemotron-3 hybrid config. Small synthetic values in tests; `cfg_nemotron` fills real dims from
/// `config.json`. Reference geometry (Nemotron-H / Nemotron-3 Nano 30B-A3B, assumption where a key
/// is absent): hidden 4096, mamba d_inner 8192 (expand 2), n_head 128, head_dim 64, d_state 128,
/// d_conv 4, n_groups 8; attn 32 heads / 8 kv-heads / head_dim 128; MoE 128 routed + 1 shared,
/// top_k 6, moe_inter 768.
pub(crate) struct NemoCfg {
    pub(super) layers: usize,
    pub(super) hidden: u32,
    // Mamba-2 mixer.
    pub(super) d_inner: u32,
    pub(super) n_head: u32,   // mamba_n_heads
    pub(super) head_dim: u32, // d_inner / n_head
    pub(super) d_state: u32,
    pub(super) d_conv: u32,
    pub(super) n_groups: u32,
    // GQA attention.
    pub(super) attn_heads: u32,
    pub(super) attn_kv_heads: u32,
    pub(super) attn_head_dim: u32,
    // MoE.
    pub(super) n_exp: u32,
    pub(super) top_k: u32,
    pub(super) shared_exp: u32,
    pub(super) moe_inter: u32,
    pub(super) eps: f32,
    pub(super) kinds: Vec<NemoKind>,
}

impl NemoCfg {
    /// conv_dim = d_inner + 2*n_groups*d_state — the width the depthwise conv1d runs over (x,B,C).
    pub(super) fn conv_dim(&self) -> u32 {
        self.d_inner + 2 * self.n_groups * self.d_state
    }
}

/// Parse a Nemotron-3 `config.json`. Where a key is absent (this box has no checkpoint), falls back
/// to the reference geometry above and NOTES it via the returned defaults. The per-layer pattern
/// comes from `hybrid_override_pattern` (M/*/- chars); absent, it synthesizes the documented
/// 23-mamba / 6-attn / 23-moe interleave.
pub(super) fn cfg_nemotron(dir: &Path) -> NemoCfg {
    let v: Value =
        serde_json::from_slice(&std::fs::read(dir.join("config.json")).expect("config.json"))
            .unwrap();
    let gu = |k: &str, d: u32| v[k].as_u64().map(|x| x as u32).unwrap_or(d);
    let hidden = gu("hidden_size", 4096);
    let expand = gu("mamba_expand", 2);
    let d_inner = v["mamba_d_inner"]
        .as_u64()
        .map(|x| x as u32)
        .unwrap_or(expand * hidden);
    let n_head = gu("mamba_n_heads", 128);
    let head_dim = v["mamba_head_dim"]
        .as_u64()
        .map(|x| x as u32)
        .unwrap_or(d_inner / n_head.max(1));
    let layers = gu("num_hidden_layers", 52) as usize;
    // Per-layer kind pattern.
    let kinds: Vec<NemoKind> = match v["hybrid_override_pattern"].as_str() {
        Some(p) => p
            .chars()
            .filter(|c| matches!(c, 'M' | '*' | '-'))
            .map(|c| match c {
                'M' => NemoKind::Mamba,
                '*' => NemoKind::Attn,
                _ => NemoKind::Moe,
            })
            .collect(),
        // Assumption: no pattern in config -> the documented interleave. Attention every ~9th
        // layer (6 of 52), Mamba/MoE alternating otherwise.
        None => (0..layers)
            .map(|l| {
                if l % 9 == 4 {
                    NemoKind::Attn
                } else if l % 2 == 0 {
                    NemoKind::Mamba
                } else {
                    NemoKind::Moe
                }
            })
            .collect(),
    };
    let c = NemoCfg {
        layers: kinds.len().max(layers),
        hidden,
        d_inner,
        n_head,
        head_dim,
        d_state: gu("mamba_d_state", 128),
        d_conv: gu("mamba_d_conv", 4),
        n_groups: gu("mamba_n_groups", 8),
        attn_heads: gu("num_attention_heads", 32),
        attn_kv_heads: gu("num_key_value_heads", 8),
        attn_head_dim: gu("attention_head_dim", 128),
        n_exp: gu("n_routed_experts", 128),
        top_k: gu("num_experts_per_tok", 6),
        shared_exp: gu("n_shared_experts", 1),
        moe_inter: gu("moe_intermediate_size", 768),
        eps: v["rms_norm_eps"].as_f64().map(|x| x as f32).unwrap_or(1e-5),
        kinds,
    };
    crate::require_moe_topk(c.top_k, "nemotron");
    // `attention_head_dim` REACHES A BARE if-CHAIN WITH NO `else`. `exec_flash_decode`
    // (interp.hip), the FLASH_MERGE arms and HEADNORM_ROPE all dispatch on hd with
    // `if (hd == 128) ... else if (hd == 256) ... else if (hd == 512) ...` and NOTHING after it.
    // Unlike the NVIDIA interpreter this one has no `default: __trap()` anywhere, so hd=64 or 192
    // selects no arm at all: Q is never RoPE'd, Opart is never written, O is never written, and
    // the model emits whatever was already in those buffers. The only existing shape gate is
    // `hd % 8 == 0` (the vectorised load width), which 64 and 192 both pass.
    //
    // Checked HERE, at the config.json boundary, and deliberately not at emit time: the synthetic
    // `nemo_ref_cfg` fixture uses `attn_head_dim: 16` for op-sequence tests that never build a
    // runnable object, and breaking those would be collateral damage in another model's tests.
    // This is the edge a real checkpoint crosses.
    assert!(
        matches!(c.attn_head_dim, 128 | 256 | 512),
        "nemotron: attention_head_dim={} — the AMD interpreter instantiates the flash decode / \
         merge / head-norm-rope arms at 128, 256 and 512 ONLY, and its dispatch has no `else` and \
         no trap, so this would emit a program that silently writes no attention output at all. \
         Add the instantiation in runtime/amd/interp.hip before emitting this checkpoint.",
        c.attn_head_dim
    );
    c
}

/// Emit ONE Mamba-2 mixer layer (decode, M=1). RmsNorm -> 3 projection GEMVs (z / xBC / dt; these
/// are the column slices of the single in_proj) -> the new DevOp::Mamba2Scan mixer core (conv1d +
/// SSD scan + gated RMSNorm, reading/writing conv_state + ssm_state) -> out_proj GEMV -> residual.
/// Returns the residual counter (the block chain dep). `mamba.{l}.conv_state`/`ssm_state` are the
/// carried tensors the descriptor advertises.
pub(super) fn emit_nemotron_mamba(
    b: &mut Builder,
    c: &NemoCfg,
    l: u32,
    cur: u32,
    nxt: u32,
    deps: &[u32],
) -> u32 {
    let bf = |b: &mut Builder, name: String, elems: u64| b.tensor(&name, elems * 2);
    let f32t = |b: &mut Builder, name: String, elems: u64| b.tensor(&name, elems * 4);
    let (h, di, nh, hd, ds, dc) = (
        c.hidden as u64,
        c.d_inner as u64,
        c.n_head as u64,
        c.head_dim as u64,
        c.d_state as u64,
        c.d_conv as u64,
    );
    let cd = c.conv_dim() as u64;
    let pfx = format!("mamba.{l}.");
    let cus = b.all();
    let one = vec![0u32];
    // input RMSNorm
    let xn = bf(b, format!("{pfx}xn"), di.max(h));
    let g_in = bf(b, format!("{pfx}norm_in.w"), h);
    let d_norm = b.emit(DevOp::RmsNorm, cus.clone(), deps, |i| {
        i.t[0] = xn;
        i.t[1] = cur;
        i.t[2] = g_in;
        i.i[0] = 1;
        i.i[1] = c.hidden;
        i.f[0] = c.eps;
    });
    // z / xBC / dt projections (in_proj column slices)
    let z = bf(b, format!("{pfx}z"), di);
    let wz = bf(b, format!("{pfx}z_proj.w"), di * h);
    let d_z = b.emit(DevOp::Gemv, cus.clone(), &[d_norm], |i| {
        i.t[0] = z;
        i.t[1] = xn;
        i.t[2] = wz;
        i.i[0] = 1;
        i.i[1] = c.d_inner;
        i.i[2] = c.hidden;
    });
    let xbc = bf(b, format!("{pfx}xbc"), cd);
    let wxbc = bf(b, format!("{pfx}xbc_proj.w"), cd * h);
    let d_xbc = b.emit(DevOp::Gemv, cus.clone(), &[d_norm], |i| {
        i.t[0] = xbc;
        i.t[1] = xn;
        i.t[2] = wxbc;
        i.i[0] = 1;
        i.i[1] = c.conv_dim();
        i.i[2] = c.hidden;
    });
    let dt = bf(b, format!("{pfx}dt"), nh);
    let wdt = bf(b, format!("{pfx}dt_proj.w"), nh * h);
    let d_dt = b.emit(DevOp::Gemv, cus.clone(), &[d_norm], |i| {
        i.t[0] = dt;
        i.t[1] = xn;
        i.t[2] = wdt;
        i.i[0] = 1;
        i.i[1] = c.n_head;
        i.i[2] = c.hidden;
    });
    // Mixer core (single-CU, correctness-first). Packed params: A_log|D|dt_bias|conv_b|norm_w.
    let mixed = bf(b, format!("{pfx}y"), di);
    let conv_w = bf(b, format!("{pfx}conv1d.w"), cd * dc);
    let params = f32t(b, format!("{pfx}ssm_params"), 3 * nh + cd + di);
    let conv_state = f32t(b, format!("{pfx}conv_state"), (dc - 1) * cd);
    let ssm_state = f32t(b, format!("{pfx}ssm_state"), nh * hd * ds);
    let d_scan = b.emit(DevOp::Mamba2Scan, one, &[d_z, d_xbc, d_dt], |i| {
        i.t[0] = mixed;
        i.t[1] = xbc;
        i.t[2] = dt;
        i.t[3] = z;
        i.t[4] = conv_w;
        i.t[5] = params;
        i.t[6] = conv_state;
        i.t[7] = ssm_state;
        i.i[0] = 1; // T (decode)
        i.i[1] = c.d_inner;
        i.i[2] = c.n_head;
        i.i[3] = c.head_dim;
        i.i[4] = c.d_state;
        i.i[5] = c.n_groups;
        i.i[6] = c.d_conv;
        i.i[7] = c.conv_dim();
        i.f[0] = c.eps;
    });
    // out_proj + residual.
    let op = bf(b, format!("{pfx}out"), h);
    let wout = bf(b, format!("{pfx}out_proj.w"), h * di);
    let d_out = b.emit(DevOp::Gemv, cus.clone(), &[d_scan], |i| {
        i.t[0] = op;
        i.t[1] = mixed;
        i.t[2] = wout;
        i.i[0] = 1;
        i.i[1] = c.hidden;
        i.i[2] = c.d_inner;
    });
    b.emit(DevOp::Residual, cus, &[d_out], |i| {
        i.t[0] = nxt;
        i.t[1] = cur;
        i.t[2] = op;
        i.i[0] = c.hidden;
        i.f[0] = 1.0;
    })
}

/// Emit ONE GQA attention layer (decode, M=1) reusing the existing attention DevOps
/// (the gemma/kimi decode path): RmsNorm -> fused GemvQkv -> HeadNormRope (q RoPE) ->
/// FlashDecode -> FlashMerge -> o_proj GEMV -> residual. KV cache (`kv.{l}.k/v`) is the
/// carried state.
pub(super) fn emit_nemotron_attn(
    b: &mut Builder,
    c: &NemoCfg,
    l: u32,
    ctx: u32,
    cur: u32,
    nxt: u32,
    deps: &[u32],
) -> u32 {
    let bf = |b: &mut Builder, name: String, elems: u64| b.tensor(&name, elems * 2);
    let f32t = |b: &mut Builder, name: String, elems: u64| b.tensor(&name, elems * 4);
    let (h, nh, kvh, hd) = (
        c.hidden as u64,
        c.attn_heads as u64,
        c.attn_kv_heads as u64,
        c.attn_head_dim as u64,
    );
    let nq = nh * hd;
    let nkv = kvh * hd;
    let pfx = format!("attn.{l}.");
    let cus = b.all();
    let nsplit = 1u32;
    let xn = bf(b, format!("{pfx}xn"), h);
    let g_in = bf(b, format!("{pfx}norm_in.w"), h);
    let d_norm = b.emit(DevOp::RmsNorm, cus.clone(), deps, |i| {
        i.t[0] = xn;
        i.t[1] = cur;
        i.t[2] = g_in;
        i.i[0] = 1;
        i.i[1] = c.hidden;
        i.f[0] = c.eps;
    });
    let q = bf(b, format!("{pfx}q"), nq);
    let k = bf(b, format!("{pfx}kv.{l}.k"), (ctx as u64) * nkv);
    let vv = bf(b, format!("{pfx}kv.{l}.v"), (ctx as u64) * nkv);
    let wq = bf(b, format!("{pfx}q_proj.w"), nq * h);
    let wk = bf(b, format!("{pfx}k_proj.w"), nkv * h);
    let wv = bf(b, format!("{pfx}v_proj.w"), nkv * h);
    let d_qkv = b.emit(DevOp::GemvQkv, cus.clone(), &[d_norm], |i| {
        i.t[0] = q;
        i.t[1] = xn;
        i.t[2] = wq;
        i.t[3] = k;
        i.t[4] = wk;
        i.t[5] = vv;
        i.t[6] = wv;
        i.i[0] = 1;
        i.i[1] = nq as u32;
        i.i[2] = c.hidden;
        i.i[3] = nkv as u32;
        i.i[4] = nkv as u32;
    });
    let cos = bf(b, format!("{pfx}rope.cos"), (ctx as u64) * hd);
    let sin = bf(b, format!("{pfx}rope.sin"), (ctx as u64) * hd);
    let pos = b.tensor(&format!("{pfx}pos"), 4);
    let d_rope = b.emit(DevOp::HeadNormRope, cus.clone(), &[d_qkv], |i| {
        i.t[0] = q;
        i.t[1] = q;
        i.t[3] = cos;
        i.t[4] = sin;
        i.t[5] = pos;
        i.i[0] = 1;
        i.i[1] = c.attn_heads;
        i.i[2] = c.attn_head_dim;
    });
    let opart = f32t(b, format!("{pfx}opart"), nq * (nsplit as u64));
    let mlpart = f32t(b, format!("{pfx}mlpart"), nh * (nsplit as u64) * 2);
    let kvlen = b.tensor(&format!("{pfx}kvlen"), 4);
    let d_fd = b.emit(DevOp::FlashDecode, cus.clone(), &[d_rope], |i| {
        i.t[0] = opart;
        i.t[1] = mlpart;
        i.t[2] = q;
        i.t[3] = k;
        i.t[4] = vv;
        i.t[5] = kvlen;
        i.i[0] = 1;
        i.i[1] = c.attn_heads;
        i.i[2] = c.attn_kv_heads;
        i.i[3] = nkv as u32;
        i.i[5] = nsplit;
        i.i[6] = c.attn_head_dim;
        i.f[0] = (c.attn_head_dim as f32).powf(-0.5);
    });
    let ao = bf(b, format!("{pfx}ao"), nq);
    let d_merge = b.emit(DevOp::FlashMerge, cus.clone(), &[d_fd], |i| {
        i.t[0] = ao;
        i.t[1] = opart;
        i.t[2] = mlpart;
        i.i[0] = 1;
        i.i[1] = c.attn_heads;
        i.i[2] = nsplit;
        i.i[3] = c.attn_head_dim;
    });
    let op = bf(b, format!("{pfx}o"), h);
    let wo = bf(b, format!("{pfx}o_proj.w"), h * nq);
    let d_o = b.emit(DevOp::Gemv, cus.clone(), &[d_merge], |i| {
        i.t[0] = op;
        i.t[1] = ao;
        i.t[2] = wo;
        i.i[0] = 1;
        i.i[1] = c.hidden;
        i.i[2] = nq as u32;
    });
    b.emit(DevOp::Residual, cus, &[d_o], |i| {
        i.t[0] = nxt;
        i.t[1] = cur;
        i.t[2] = op;
        i.i[0] = c.hidden;
        i.f[0] = 1.0;
    })
}

/// Emit ONE MoE FFN layer (decode, M=1) reusing the existing MoE DevOps (the kimi/GLM MoE path):
/// RmsNorm -> router score GEMV -> MoeRouterTopk -> shared expert (GemvGlu + down GEMV) ->
/// top_k × (MoeExpertGlu, MoeExpertDown) -> MoeCombine. No carried state.
pub(super) fn emit_nemotron_moe(
    b: &mut Builder,
    c: &NemoCfg,
    l: u32,
    cur: u32,
    nxt: u32,
    deps: &[u32],
) -> u32 {
    let bf = |b: &mut Builder, name: String, elems: u64| b.tensor(&name, elems * 2);
    let f32t = |b: &mut Builder, name: String, elems: u64| b.tensor(&name, elems * 4);
    let (h, ne, kk, im) = (
        c.hidden as u64,
        c.n_exp as u64,
        c.top_k as u64,
        c.moe_inter as u64,
    );
    let pfx = format!("moe.{l}.");
    let cus = b.all();
    let xn = bf(b, format!("{pfx}xn"), h);
    let g_in = bf(b, format!("{pfx}norm_in.w"), h);
    let d_norm = b.emit(DevOp::RmsNorm, cus.clone(), deps, |i| {
        i.t[0] = xn;
        i.t[1] = cur;
        i.t[2] = g_in;
        i.i[0] = 1;
        i.i[1] = c.hidden;
        i.f[0] = c.eps;
    });
    let logit = bf(b, format!("{pfx}logit"), ne);
    let wr = bf(b, format!("{pfx}router.w"), ne * h);
    let d_score = b.emit(DevOp::Gemv, cus.clone(), &[d_norm], |i| {
        i.t[0] = logit;
        i.t[1] = xn;
        i.t[2] = wr;
        i.i[0] = 1;
        i.i[1] = c.n_exp;
        i.i[2] = c.hidden;
    });
    let table = f32t(b, format!("{pfx}routing_table"), kk * 2);
    let d_topk = b.emit(DevOp::MoeRouterTopk, vec![0u32], &[d_score], |i| {
        i.t[0] = table;
        i.t[1] = logit;
        i.i[1] = c.n_exp;
        i.i[2] = c.top_k;
        i.f[0] = 1.0;
    });
    // Shared expert (always on).
    let sh_fu = bf(b, format!("{pfx}shared.fu"), im);
    let sh_gu = bf(b, format!("{pfx}shared.gate_up.w"), 2 * im * h);
    let d_sgu = b.emit(DevOp::GemvGlu, cus.clone(), &[d_norm], |i| {
        i.t[0] = sh_fu;
        i.t[1] = xn;
        i.t[2] = sh_gu;
        i.t[5] = sh_gu;
        i.i[0] = 1;
        i.i[1] = c.moe_inter;
        i.i[2] = c.hidden;
        i.i[5] = 1; // silu
    });
    let shared = bf(b, format!("{pfx}shared.out"), h);
    let sh_dn = bf(b, format!("{pfx}shared.down.w"), h * im);
    let d_sdn = b.emit(DevOp::Gemv, cus.clone(), &[d_sgu], |i| {
        i.t[0] = shared;
        i.t[1] = sh_fu;
        i.t[2] = sh_dn;
        i.i[0] = 1;
        i.i[1] = c.hidden;
        i.i[2] = c.moe_inter;
    });
    // Routed experts (per-slot, one glu+down each).
    let ewt = b.tensor(&format!("{pfx}expert_weight_table"), ne * 3 * 8);
    let fu = bf(b, format!("{pfx}fu"), kk * im);
    let part = f32t(b, format!("{pfx}part"), kk * h);
    let mut d_parts = Vec::new();
    for slot in 0..c.top_k {
        let d_glu = b.emit(DevOp::MoeExpertGlu, cus.clone(), &[d_topk], |i| {
            i.t[0] = fu;
            i.t[1] = xn;
            i.t[2] = table;
            i.t[3] = ewt;
            i.i[0] = slot;
            i.i[1] = c.moe_inter;
            i.i[2] = c.hidden;
            i.i[3] = c.n_exp;
            i.i[5] = 1;
        });
        let d_dn = b.emit(DevOp::MoeExpertDown, cus.clone(), &[d_glu], |i| {
            i.t[0] = part;
            i.t[1] = fu;
            i.t[2] = table;
            i.t[3] = ewt;
            i.i[0] = slot;
            i.i[1] = c.hidden;
            i.i[2] = c.moe_inter;
            i.i[3] = c.n_exp;
        });
        d_parts.push(d_dn);
    }
    let mut combine_deps = vec![d_sdn];
    combine_deps.extend(&d_parts);
    b.emit(DevOp::MoeCombine, cus, &combine_deps, |i| {
        i.t[0] = nxt;
        i.t[1] = cur;
        i.t[2] = shared;
        i.t[3] = part;
        i.i[0] = c.hidden;
        i.i[1] = c.top_k;
    })
}

/// Build a single-block (layers `block`) Nemotron-3 program + its descriptor, no file IO — the
/// testable core of `--block` on the nemotron_h path (§5.3, §7). Per the extracted layer's kind it
/// emits the NEW Mamba-2 mixer op, or reuses the GQA-attention emit, or reuses the MoE emit. No
/// embed / no final-norm+lm_head+argmax tail: `act.x` in, the last layer's residual out. Decode-only
/// (M=1), like the GLM/Kimi block path.
pub(crate) fn nemotron_build_block(
    c: &NemoCfg,
    ctx: u32,
    n_cu: u32,
    block: std::ops::Range<usize>,
    model: &str,
) -> (Model, plow_asset::BlockDescriptor) {
    use plow_asset::*;
    let mut b = Builder::new(n_cu);
    let x = b.tensor("act.x", (c.hidden as u64) * 2);
    let xnext = b.tensor("act.xnext", (c.hidden as u64) * 2);
    // Mandatory GpuEngine handles, zero-stubbed (mirrors declare_glm / the gemma
    // block path). The block emits no Embed / lm_head, so in.ids and act.logits
    // are inert; in.pos / in.kvlen are patched per decode step by the runtime.
    // Without these, GpuEngine::load rejects the blob ("missing in.ids/in.pos/
    // in.kvlen/act.logits") before any kernel launches.
    b.tensor("in.ids", ctx as u64 * 4);
    b.tensor("in.pos", ctx as u64 * 4);
    b.tensor("in.kvlen", 4); // batch = kvlen_bytes/4 = 1
    b.tensor("act.logits", 1024 * 2); // vocab stub (bf16); unused (no head)
    let mut cur = x;
    let mut dep: Vec<u32> = Vec::new();
    for &l in block.clone().collect::<Vec<_>>().iter() {
        let nxt = if cur == x { xnext } else { x };
        let kind = c.kinds[l];
        let d = match kind {
            NemoKind::Mamba => emit_nemotron_mamba(&mut b, c, l as u32, cur, nxt, &dep),
            NemoKind::Attn => emit_nemotron_attn(&mut b, c, l as u32, ctx, cur, nxt, &dep),
            NemoKind::Moe => emit_nemotron_moe(&mut b, c, l as u32, cur, nxt, &dep),
        };
        dep = vec![d];
        cur = nxt;
    }
    let out_name = if cur == x { "act.x" } else { "act.xnext" };
    let tensors = b.tensors();
    let gen = b.gen_tensors();
    let prog = b.finish();
    let m = Model {
        n_cu,
        target: 0, // GLM/Kimi/DeepSeek/Nemotron: GPU fingerprint not threaded here yet
        tensors,
        progs: vec![prog],
        kv_row_insts: Vec::new(),
        prog_t: vec![1],
        gen,
    };

    // Descriptor. kind = per-layer tags; carried_state = union (conv+ssm per mamba, kv per attn,
    // none for moe); dims populated for whichever layer kinds appear in the block.
    let l0 = block.start as u32;
    let kinds: Vec<NemoKind> = block.clone().map(|l| c.kinds[l]).collect();
    let has_mamba = kinds.contains(&NemoKind::Mamba);
    let has_attn = kinds.contains(&NemoKind::Attn);
    let has_moe = kinds.contains(&NemoKind::Moe);
    let mut carried_state = Vec::new();
    for l in block.clone() {
        match c.kinds[l] {
            NemoKind::Mamba => {
                carried_state.push(CarriedState {
                    role: "conv".into(),
                    tensors: vec![format!("mamba.{l}.conv_state")],
                    layout: "conv".into(),
                });
                carried_state.push(CarriedState {
                    role: "ssm".into(),
                    tensors: vec![format!("mamba.{l}.ssm_state")],
                    layout: "ssm_head_major".into(),
                });
            }
            NemoKind::Attn => carried_state.push(CarriedState {
                role: "kv".into(),
                tensors: vec![format!("kv.{l}.k"), format!("kv.{l}.v")],
                layout: "head_major".into(),
            }),
            NemoKind::Moe => {}
        }
    }
    let hidden = c.hidden as i64;
    let desc = BlockDescriptor {
        model: model.to_string(),
        arch: "nemotron_h".into(),
        layer: l0,
        kind: kinds.iter().map(|k| k.tag().to_string()).collect(),
        hidden,
        dtype: "bf16".into(),
        dims: BlockDims {
            // Mamba-2.
            d_inner: has_mamba.then_some(c.d_inner as i64),
            n_head: has_mamba.then_some(c.n_head as i64),
            d_state: has_mamba.then_some(c.d_state as i64),
            d_conv: has_mamba.then_some(c.d_conv as i64),
            n_groups: has_mamba.then_some(c.n_groups as i64),
            // head_dim: mamba head width if a mamba layer, else attn head width.
            head_dim: if has_mamba {
                Some(c.head_dim as i64)
            } else if has_attn {
                Some(c.attn_head_dim as i64)
            } else {
                None
            },
            // GQA attention.
            heads: has_attn.then_some(c.attn_heads as i64),
            kv_heads: has_attn.then_some(c.attn_kv_heads as i64),
            // MoE.
            n_exp: has_moe.then_some(c.n_exp as i64),
            top_k: has_moe.then_some(c.top_k as i64),
            shared_exp: has_moe.then_some(c.shared_exp as i64),
            moe_inter: has_moe.then_some(c.moe_inter as i64),
            ..Default::default()
        },
        dsa_role: None,
        inputs: vec![BlockTensor {
            name: "act.x".into(),
            shape: vec![Dim::Symbolic("T".into()), Dim::Fixed(hidden)],
            dtype: "bf16".into(),
        }],
        outputs: vec![BlockTensor {
            name: out_name.into(),
            shape: vec![Dim::Symbolic("T".into()), Dim::Fixed(hidden)],
            dtype: "bf16".into(),
        }],
        carried_state,
        weights: BlockWeights {
            mode: "symlink".into(),
            ckpt: model.to_string(),
            prefix: format!("backbone.layers.{l0}."),
        },
        programs: BlockPrograms {
            prefill_buckets: Vec::new(), // decode-only (M=1) block emit
            decode_t: 1,
        },
    };
    (m, desc)
}

/// `--block` on the Nemotron-3 (nemotron_h) hybrid path (M4). Emits ONE block (layers `spec`) as a
/// GPU-loadable PLOWDEV blob with a `SECT_METADATA` `block.json` descriptor + sibling file. Per-layer
/// dispatch: the NEW Mamba-2 mixer op (mamba layers) or the reused GQA-attn / MoE emit.
pub(crate) fn nemotron_emit_block(
    dir: &Path,
    ctx: u32,
    out: &str,
    n_cu: u32,
    tp: u32,
    spec: &str,
    rope_gen: bool,
) {
    assert_eq!(
        tp, 1,
        "Nemotron TP sharding is a later milestone; use --tp 1 for --block"
    );
    let c = cfg_nemotron(dir);
    let block = parse_block(spec, c.layers);
    let model = dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| dir.to_string_lossy().into_owned());
    let (mut m, desc) = nemotron_build_block(&c, ctx, n_cu, block.clone(), &model);
    let section = write_block_descriptor(out, &desc);
    if !rope_gen {
        m.bake_gen();
    }
    std::fs::write(out, m.to_blob_v6(&[section])).unwrap();
    eprintln!(
        "nemotron_h --block {block:?}: {} layer(s), {} ops, kinds={:?}, ctx={ctx} -> {out}",
        block.len(),
        m.progs[0].insts.len(),
        desc.kind,
    );
    eprintln!("  block.json sibling written next to {out}");
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dsv41_emit_block(
    dir: &Path,
    layers: &[u32],
    ctx: u32,
    t: u32,
    out: &str,
    n_cu: u32,
    tp: u32,
    rope_gen: bool,
    target: &str,
    verify: Option<&crate::VerifyHook>,
) {
    let l = layers[0];
    let c = dsv41::cfg_dsv41(dir).unwrap_or_else(|e| panic!("deepseek_v41 --block {l}: {e}"));
    let (mut m, desc) = dsv41::emit_dsv41_block(&c, layers, tp, n_cu, ctx, t);
    let section = write_block_descriptor(out, &desc);
    if !rope_gen {
        m.bake_gen();
    }
    let lean = crate::apply_verify_gate(&m, verify);
    std::fs::write(out, m.to_blob_v6(&[section])).unwrap();
    eprintln!(
        "deepseek_v41 --block {}: {} layers, {} prefill ops at T={t}, tp={tp}, window={} -> {out}",
        if layers.len() == 1 {
            format!("{l}")
        } else {
            format!("{}..{}", l, layers[layers.len() - 1])
        },
        layers.len(),
        m.progs.first().map(|p| p.insts.len()).unwrap_or(0),
        c.sliding_window
    );
    write_mla_manifest(&m, out, target, MoeEnc::Mxfp4, false, &lean);
    eprintln!("  block.json sibling written next to {out}");
}
