#!/usr/bin/env python3
"""Prepare an openbmb/VoxCPM2 HuggingFace checkpoint for native Plow packet lowering.

Outputs:
  <out>/lm/
    config.json          Normalized geometry + special tokens + CFM defaults
    model.safetensors    BF16 weights with fused [Q|K|V] and [gate|up], FP32 biases,
                         baked LongRoPE cos/sin tables, and baked LocDiT t_emb/dt tables
    tokenizer.json, tokenizer_config.json, special_tokens_map.json
  <out>/audiovae/
    config.json          AudioVAE V2 causal decoder geometry (48 kHz)
    model.safetensors    FP32 weights with weight_norm folded and sr_cond (48 kHz) exported
"""
import argparse
import json
import math
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def resolve_snapshot(source: str, revision: str | None) -> Path:
    p = Path(source)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(source, revision=revision))


def fold_weight_norm(g: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    g32 = g.to(torch.float32)
    v32 = v.to(torch.float32)
    norm = torch.linalg.vector_norm(v32, dim=(1, 2), keepdim=True)
    return (g32 * (v32 / norm.clamp(min=1e-12))).contiguous()


def build_longrope_tables(lm_cfg: dict, max_pos: int) -> tuple[torch.Tensor, torch.Tensor]:
    dim = int(lm_cfg.get("kv_channels") or (lm_cfg["hidden_size"] // lm_cfg["num_attention_heads"]))
    base = float(lm_cfg.get("rope_theta", 10000.0))
    rs = lm_cfg["rope_scaling"]
    orig_max = int(rs["original_max_position_embeddings"])
    max_pos_emb = int(lm_cfg.get("max_position_embeddings", orig_max))
    scale = max_pos_emb / orig_max
    scaling_factor = math.sqrt(1.0 + math.log(scale) / math.log(orig_max)) if scale > 1.0 else 1.0
    ext_factors = torch.tensor(
        rs["long_factor"] if max_pos > orig_max else rs["short_factor"],
        dtype=torch.float32,
    )
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    t = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.outer(t, 1.0 / ext_factors) * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = (emb.cos() * scaling_factor).contiguous()
    sin = (emb.sin() * scaling_factor).contiguous()
    return cos, sin


def sinusoidal_pos_emb(x: torch.Tensor, dim: int, scale: float = 1000.0) -> torch.Tensor:
    half = dim // 2
    step = math.log(10000.0) / (half - 1)
    freqs = torch.exp(torch.arange(half, dtype=torch.float32) * -step)
    ang = scale * x.to(torch.float32).unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat((ang.sin(), ang.cos()), dim=-1)


def precompute_dit_schedule(
    sd: dict[str, torch.Tensor],
    dim: int,
    n_timesteps: int = 10,
    sway_coef: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t_span = torch.linspace(1.0, 0.0, n_timesteps + 1, dtype=torch.float32)
    t_span = t_span + sway_coef * (torch.cos(math.pi / 2.0 * t_span) - 1.0 + t_span)
    # Exact Euler loop matching UnifiedCFM.solve_euler (step=1..n_timesteps)
    t_vals = []
    dt_vals = []
    t = float(t_span[0].item())
    dt = float((t_span[0] - t_span[1]).item())
    for step in range(1, len(t_span)):
        t_vals.append(t)
        dt_vals.append(dt)
        t = t - dt
        if step < len(t_span) - 1:
            dt = t - float(t_span[step + 1].item())
    t_tensor = torch.tensor(t_vals, dtype=torch.float32)
    dt_tensor = torch.tensor(dt_vals, dtype=torch.float32)

    def run_mlp(prefix: str, inp: torch.Tensor) -> torch.Tensor:
        w1 = sd[f"{prefix}.linear_1.weight"].to(torch.bfloat16)
        b1 = sd[f"{prefix}.linear_1.bias"].to(torch.bfloat16)
        w2 = sd[f"{prefix}.linear_2.weight"].to(torch.bfloat16)
        b2 = sd[f"{prefix}.linear_2.bias"].to(torch.bfloat16)
        h = torch.nn.functional.linear(inp.to(torch.bfloat16), w1, b1)
        h = torch.nn.functional.silu(h)
        return torch.nn.functional.linear(h, w2, b2)

    t_emb = run_mlp("feat_decoder.estimator.time_mlp", sinusoidal_pos_emb(t_tensor, dim))
    dt_emb = run_mlp("feat_decoder.estimator.delta_time_mlp", sinusoidal_pos_emb(torch.zeros_like(t_tensor), dim))
    combined = (t_emb + dt_emb).to(torch.bfloat16).contiguous()
    return combined, dt_tensor.contiguous(), t_span.contiguous()


def export_lm(snap: Path, out_lm: Path, max_ctx: int) -> dict:
    out_lm.mkdir(parents=True, exist_ok=True)
    with open(snap / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    sd = load_file(str(snap / "model.safetensors"))

    out_sd: dict[str, torch.Tensor] = {}

    def pack_transformer(src_prefix: str, dst_prefix: str, n_layers: int):
        for i in range(n_layers):
            sp = f"{src_prefix}.layers.{i}"
            dp = f"{dst_prefix}.layers.{i}"
            out_sd[f"{dp}.input_layernorm.weight"] = sd[f"{sp}.input_layernorm.weight"].to(torch.float32).contiguous()
            out_sd[f"{dp}.post_attention_layernorm.weight"] = (
                sd[f"{sp}.post_attention_layernorm.weight"].to(torch.float32).contiguous()
            )
            q = sd[f"{sp}.self_attn.q_proj.weight"].to(torch.bfloat16)
            k = sd[f"{sp}.self_attn.k_proj.weight"].to(torch.bfloat16)
            v = sd[f"{sp}.self_attn.v_proj.weight"].to(torch.bfloat16)
            out_sd[f"{dp}.self_attn.qkv_proj.weight"] = torch.cat([q, k, v], dim=0).contiguous()
            out_sd[f"{dp}.self_attn.o_proj.weight"] = sd[f"{sp}.self_attn.o_proj.weight"].to(torch.bfloat16).contiguous()
            gate = sd[f"{sp}.mlp.gate_proj.weight"].to(torch.bfloat16)
            up = sd[f"{sp}.mlp.up_proj.weight"].to(torch.bfloat16)
            out_sd[f"{dp}.mlp.gate_up_proj.weight"] = torch.cat([gate, up], dim=0).contiguous()
            out_sd[f"{dp}.mlp.down_proj.weight"] = sd[f"{sp}.mlp.down_proj.weight"].to(torch.bfloat16).contiguous()
        out_sd[f"{dst_prefix}.norm.weight"] = sd[f"{src_prefix}.norm.weight"].to(torch.float32).contiguous()

    lm_cfg = cfg["lm_config"]
    enc_cfg = cfg["encoder_config"]
    dit_cfg = cfg["dit_config"]

    out_sd["base_lm.embed_tokens.weight"] = sd["base_lm.embed_tokens.weight"].to(torch.bfloat16).contiguous()
    pack_transformer("base_lm", "base_lm", int(lm_cfg["num_hidden_layers"]))
    pack_transformer("residual_lm", "residual_lm", int(cfg["residual_lm_num_layers"]))
    pack_transformer("feat_encoder.encoder", "feat_encoder", int(enc_cfg["num_layers"]))
    pack_transformer("feat_decoder.estimator.decoder", "feat_decoder", int(dit_cfg["num_layers"]))

    # Projections (BF16 weights, FP32 biases)
    proj_names = [
        ("feat_encoder.in_proj", "feat_encoder.in_proj", True),
        ("enc_to_lm_proj", "enc_to_lm_proj", True),
        ("fsq_layer.in_proj", "fsq_layer.in_proj", True),
        ("fsq_layer.out_proj", "fsq_layer.out_proj", True),
        ("fusion_concat_proj", "fusion_concat_proj", True),
        ("lm_to_dit_proj", "lm_to_dit_proj", True),
        ("res_to_dit_proj", "res_to_dit_proj", True),
        ("stop_proj", "stop_proj", True),
        ("stop_head", "stop_head", False),
        ("feat_decoder.estimator.in_proj", "feat_decoder.in_proj", True),
        ("feat_decoder.estimator.cond_proj", "feat_decoder.cond_proj", True),
        ("feat_decoder.estimator.out_proj", "feat_decoder.out_proj", True),
    ]
    for src, dst, has_bias in proj_names:
        out_sd[f"{dst}.weight"] = sd[f"{src}.weight"].to(torch.bfloat16).contiguous()
        if has_bias:
            out_sd[f"{dst}.bias"] = sd[f"{src}.bias"].to(torch.float32).contiguous()

    out_sd["feat_encoder.special_token"] = sd["feat_encoder.special_token"].reshape(-1).to(torch.bfloat16).contiguous()

    # Baked LongRoPE cos/sin tables (shared across base_lm, feat_encoder, feat_decoder)
    cos, sin = build_longrope_tables(lm_cfg, max_ctx)
    out_sd["longrope.cos"] = cos
    out_sd["longrope.sin"] = sin

    # Baked LocDiT 10-step schedule (sway_sampling_coef=1.0, mean_mode=False)
    t_emb, dt_vals, t_span = precompute_dit_schedule(sd, int(dit_cfg["hidden_dim"]), 10, 1.0)
    out_sd["feat_decoder.t_emb"] = t_emb
    out_sd["feat_decoder.dt"] = dt_vals
    out_sd["feat_decoder.t_span"] = t_span

    save_file(out_sd, str(out_lm / "model.safetensors"))

    # Export tiny FP32 time_mlp / delta_time_mlp weights for arbitrary runtime inference_timesteps (1..50).
    time_sd: dict[str, torch.Tensor] = {}
    for mlp in ("time_mlp", "delta_time_mlp"):
        for lin in ("linear_1", "linear_2"):
            for param in ("weight", "bias"):
                key = f"feat_decoder.estimator.{mlp}.{lin}.{param}"
                if key in sd:
                    time_sd[f"{mlp}.{lin}.{param}"] = sd[key].to(torch.float32).contiguous()
    if time_sd:
        save_file(time_sd, str(out_lm / "time_mlp.safetensors"))

    out_cfg = {
        "model_type": "voxcpm2",
        "max_ctx": max_ctx,
        "patch_size": int(cfg["patch_size"]),
        "feat_dim": int(cfg["feat_dim"]),
        "scalar_quantization_latent_dim": int(cfg["scalar_quantization_latent_dim"]),
        "scalar_quantization_scale": int(cfg["scalar_quantization_scale"]),
        "audio_start_token": 101,
        "audio_end_token": 102,
        "ref_audio_start_token": 103,
        "ref_audio_end_token": 104,
        "vocab_size": int(lm_cfg["vocab_size"]),
        "base_lm": {
            "hidden_size": int(lm_cfg["hidden_size"]),
            "intermediate_size": int(lm_cfg["intermediate_size"]),
            "num_hidden_layers": int(lm_cfg["num_hidden_layers"]),
            "num_attention_heads": int(lm_cfg["num_attention_heads"]),
            "num_key_value_heads": int(lm_cfg["num_key_value_heads"]),
            "head_dim": int(lm_cfg["kv_channels"]),
            "rms_norm_eps": float(lm_cfg["rms_norm_eps"]),
            "no_rope": False,
        },
        "residual_lm": {
            "hidden_size": int(lm_cfg["hidden_size"]),
            "intermediate_size": int(lm_cfg["intermediate_size"]),
            "num_hidden_layers": int(cfg["residual_lm_num_layers"]),
            "num_attention_heads": int(lm_cfg["num_attention_heads"]),
            "num_key_value_heads": int(lm_cfg["num_key_value_heads"]),
            "head_dim": int(lm_cfg["kv_channels"]),
            "rms_norm_eps": float(lm_cfg["rms_norm_eps"]),
            "no_rope": bool(cfg.get("residual_lm_no_rope", True)),
        },
        "feat_encoder": {
            "hidden_size": int(enc_cfg["hidden_dim"]),
            "intermediate_size": int(enc_cfg["ffn_dim"]),
            "num_hidden_layers": int(enc_cfg["num_layers"]),
            "num_attention_heads": int(enc_cfg["num_heads"]),
            "num_key_value_heads": int(lm_cfg["num_key_value_heads"]),
            "head_dim": int(enc_cfg["kv_channels"]),
            "rms_norm_eps": float(lm_cfg["rms_norm_eps"]),
        },
        "feat_decoder": {
            "hidden_size": int(dit_cfg["hidden_dim"]),
            "intermediate_size": int(dit_cfg["ffn_dim"]),
            "num_hidden_layers": int(dit_cfg["num_layers"]),
            "num_attention_heads": int(dit_cfg["num_heads"]),
            "num_key_value_heads": int(lm_cfg["num_key_value_heads"]),
            "head_dim": int(dit_cfg["kv_channels"]),
            "rms_norm_eps": float(lm_cfg["rms_norm_eps"]),
            "inference_timesteps": 10,
            "zero_init_steps": 1,
            "cfg_value": 2.0,
            "sway_sampling_coef": 1.0,
            "use_cfg_zero_star": True,
        },
        "sample_rate": int(cfg.get("audio_vae_config", {}).get("out_sample_rate", 48000)),
        "frame_samples": math.prod(cfg.get("audio_vae_config", {}).get("decoder_rates", [8, 6, 5, 2, 2, 2])),
    }
    with open(out_lm / "config.json", "w", encoding="utf-8") as f:
        json.dump(out_cfg, f, indent=2)

    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = snap / fname
        if src.exists():
            shutil.copy2(src, out_lm / fname)
    return out_cfg


def export_audiovae(snap: Path, out_vae: Path, out_sample_rate: int = 48000) -> dict:
    out_vae.mkdir(parents=True, exist_ok=True)
    with open(snap / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    vae_cfg = cfg.get("audio_vae_config") or {}
    rates = list(vae_cfg.get("decoder_rates", [8, 6, 5, 2, 2, 2]))
    latent_dim = int(vae_cfg.get("latent_dim", 64))
    decoder_dim = int(vae_cfg.get("decoder_dim", 2048))
    depthwise = bool(vae_cfg.get("depthwise", True))

    ck = torch.load(str(snap / "audiovae.pth"), map_location="cpu", weights_only=True)
    sd = ck.get("state_dict", ck)

    boundaries = sd.get("decoder.sr_bin_boundaries")
    sr_idx = int(torch.bucketize(torch.tensor(out_sample_rate, dtype=torch.int32), boundaries).item()) if boundaries is not None else 0

    out_sd: dict[str, torch.Tensor] = {}

    def fold_conv(src: str, dst: str):
        w = fold_weight_norm(sd[f"{src}.weight_g"], sd[f"{src}.weight_v"])
        out_sd[f"{dst}.weight"] = w
        out_sd[f"{dst}.bias"] = sd[f"{src}.bias"].to(torch.float32).contiguous()

    # Input convs (model.0 DW k=7, model.1 PW k=1)
    fold_conv("decoder.model.0", "in_dw")
    fold_conv("decoder.model.1", "in_pw")

    # 6 CausalDecoderBlocks (model.2 .. model.7)
    blocks_meta = []
    for bi, stride in enumerate(rates):
        mi = bi + 2
        cin = decoder_dim // (2**bi)
        cout = decoder_dim // (2 ** (bi + 1))
        # sr_cond_model.{mi}
        out_sd[f"b{bi}.sr_scale"] = sd[f"decoder.sr_cond_model.{mi}.scale_embed.weight"][sr_idx].to(torch.float32).contiguous()
        out_sd[f"b{bi}.sr_bias"] = sd[f"decoder.sr_cond_model.{mi}.bias_embed.weight"][sr_idx].to(torch.float32).contiguous()
        # Snake1d + CausalTransposeConv1d
        out_sd[f"b{bi}.snake"] = sd[f"decoder.model.{mi}.block.0.alpha"].reshape(-1).to(torch.float32).contiguous()
        fold_conv(f"decoder.model.{mi}.block.1", f"b{bi}.up")
        # 3 CausalResidualUnits (d = 1, 3, 9)
        for ri in range(3):
            rm = f"decoder.model.{mi}.block.{2 + ri}.block"
            out_sd[f"b{bi}.r{ri}.a0"] = sd[f"{rm}.0.alpha"].reshape(-1).to(torch.float32).contiguous()
            fold_conv(f"{rm}.1", f"b{bi}.r{ri}.c0")
            out_sd[f"b{bi}.r{ri}.a1"] = sd[f"{rm}.2.alpha"].reshape(-1).to(torch.float32).contiguous()
            fold_conv(f"{rm}.3", f"b{bi}.r{ri}.c1")
        blocks_meta.append({
            "cin": cin,
            "cout": cout,
            "stride": int(stride),
            "kernel": 2 * int(stride),
            "dilations": [1, 3, 9],
            "groups": cout if depthwise else 1,
        })

    # Final Snake1d + CausalConv1d k=7 -> Tanh
    out_sd["out.snake"] = sd["decoder.model.8.alpha"].reshape(-1).to(torch.float32).contiguous()
    fold_conv("decoder.model.9", "out.conv")

    # 16 kHz CausalEncoder for zero-shot Voice Cloning (ref_audio -> 64-dim latent patches)
    enc_meta = None
    if "encoder.block.0.weight_v" in sd and "encoder.fc_mu.weight_v" in sd:
        enc_rates = list(vae_cfg.get("encoder_rates", [2, 5, 8, 8]))
        enc_dim = int(vae_cfg.get("encoder_dim", 128))
        enc_sr = int(vae_cfg.get("sample_rate", 16000))
        fold_conv("encoder.block.0", "enc.in")
        enc_blocks_meta = []
        d_model = enc_dim
        for bi, stride in enumerate(enc_rates):
            cin = d_model
            cout = d_model * 2
            d_model = cout
            eb = f"encoder.block.{bi + 1}.block"
            for ri in range(3):
                rm = f"{eb}.{ri}.block"
                out_sd[f"enc.b{bi}.r{ri}.a0"] = sd[f"{rm}.0.alpha"].reshape(-1).to(torch.float32).contiguous()
                fold_conv(f"{rm}.1", f"enc.b{bi}.r{ri}.c0")
                out_sd[f"enc.b{bi}.r{ri}.a1"] = sd[f"{rm}.2.alpha"].reshape(-1).to(torch.float32).contiguous()
                fold_conv(f"{rm}.3", f"enc.b{bi}.r{ri}.c1")
            out_sd[f"enc.b{bi}.snake"] = sd[f"{eb}.3.alpha"].reshape(-1).to(torch.float32).contiguous()
            fold_conv(f"{eb}.4", f"enc.b{bi}.down")
            enc_blocks_meta.append({
                "cin": cin,
                "cout": cout,
                "stride": int(stride),
                "kernel": 2 * int(stride),
                "dilations": [1, 3, 9],
                "groups": cin if depthwise else 1,
            })
        fold_conv("encoder.fc_mu", "enc.fc_mu")
        enc_meta = {
            "sampling_rate": enc_sr,
            "frame_samples": math.prod(enc_rates),
            "channels": enc_dim,
            "out_channels": d_model,
            "blocks": enc_blocks_meta,
        }

    save_file(out_sd, str(out_vae / "model.safetensors"))
    meta = {
        "model_type": "voxcpm_audiovae_v2",
        "sampling_rate": out_sample_rate,
        "frame_samples": math.prod(rates),
        "patch_size": int(cfg.get("patch_size", 4)),
        "latent_dim": latent_dim,
        "channels": decoder_dim,
        "depthwise": depthwise,
        "sr_idx": sr_idx,
        "blocks": blocks_meta,
        "encoder": enc_meta,
    }
    with open(out_vae / "config.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def main():
    ap = argparse.ArgumentParser(description="Prepare openbmb/VoxCPM2 checkpoint for Plow")
    ap.add_argument("out", help="Output directory (creates lm/ and audiovae/)")
    ap.add_argument("--source", default="openbmb/VoxCPM2", help="HF repo id or local snapshot path")
    ap.add_argument("--revision", default="7936080b41163874f38610f46f438e2c0757f9fd")
    ap.add_argument("--max-ctx", type=int, default=2048)
    args = ap.parse_args()

    snap = resolve_snapshot(args.source, args.revision)
    out = Path(args.out)
    lm_cfg = export_lm(snap, out / "lm", args.max_ctx)
    vae_cfg = export_audiovae(snap, out / "audiovae", lm_cfg["sample_rate"])
    print(
        f"voxcpm2_prep: wrote {out}/lm (base={lm_cfg['base_lm']['num_hidden_layers']}L, "
        f"res={lm_cfg['residual_lm']['num_hidden_layers']}L, enc={lm_cfg['feat_encoder']['num_hidden_layers']}L, "
        f"dit={lm_cfg['feat_decoder']['num_hidden_layers']}L) and {out}/audiovae "
        f"(rates={[b['stride'] for b in vae_cfg['blocks']]}, sr={vae_cfg['sampling_rate']})"
    )


if __name__ == "__main__":
    main()
