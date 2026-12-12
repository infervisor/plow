"""The H100 row-scaled E4M3 projection policy for the compiled Qwen image-edit reference."""

import torch
import triton
import triton.language as tl
from diffusers.models.transformers.transformer_qwenimage import (
    QwenDoubleStreamAttnProcessor2_0,
    apply_rotary_emb_qwen,
    dispatch_attention_fn,
)
from triton.language.extra.cuda import libdevice


@triton.jit
def _cast_rows(x, bias, out, scales, width: tl.constexpr, tile: tl.constexpr, gelu: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, tile)
    value = tl.load(x + row * width + col, mask=col < width, other=0.).to(tl.float32)
    if gelu:
        b = tl.load(bias + col, mask=col < width, other=0.).to(tl.float32)
        value = (value + b).to(tl.bfloat16).to(tl.float32)
        value = (0.5 * value * (1. + libdevice.tanh(
            0.7978845608 * (value + 0.044715 * value * value * value)
        ))).to(tl.bfloat16).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(value), axis=0), 1.e-12) / 448.
    tl.store(out + row * width + col, (value / scale).to(tl.float8e4nv), mask=col < width)
    tl.store(scales + row, scale)


def _quantize(x, gelu_bias=None):
    x = x.reshape(-1, x.shape[-1])
    rows, width = x.shape
    out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    _cast_rows[(rows,)](x, gelu_bias, out, scales, width, triton.next_power_of_2(width),
                        gelu_bias is not None, num_warps=8)
    return out, scales


class _Projection(torch.nn.Module):
    def __init__(self, weight, bias):
        super().__init__()
        packed, scale = _quantize(weight)
        self.register_buffer("weight", packed)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)

    def project(self, packed, scale):
        return torch._scaled_mm(packed, self.weight.T, scale_a=scale, scale_b=self.scale.T,
                                out_dtype=torch.bfloat16, use_fast_accum=False)

    def forward(self, x):
        result = self.project(*_quantize(x)) + self.bias
        return result.reshape(*x.shape[:-1], self.weight.shape[0])


class _ImageMLP(torch.nn.Module):
    def __init__(self, up, down):
        super().__init__()
        self.up = _Projection(up.weight, up.bias)
        self.down = _Projection(down.weight, down.bias)

    def forward(self, x):
        expanded = self.up.project(*_quantize(x))
        result = self.down.project(*_quantize(expanded, self.up.bias))
        return (result + self.down.bias).reshape(x.shape)


class _JoinedImageProcessor(QwenDoubleStreamAttnProcessor2_0):
    def __call__(self, attn, hidden_states, encoder_hidden_states=None, encoder_hidden_states_mask=None,
                 attention_mask=None, image_rotary_emb=None):
        if encoder_hidden_states is None or attention_mask is not None:
            raise ValueError("joined Qwen attention requires text conditioning and a publisher-generated mask")
        if encoder_hidden_states_mask is not None:
            image_mask = torch.ones(hidden_states.shape[:2], device=hidden_states.device, dtype=torch.bool)
            attention_mask = torch.cat([encoder_hidden_states_mask, image_mask], dim=1)[:, None, None, :]

        dim = attn.inner_dim // attn.heads
        q, k, v = (part.unflatten(-1, (-1, dim)) for part in attn.merged(hidden_states).chunk(3, dim=-1))
        tq = attn.add_q_proj(encoder_hidden_states).unflatten(-1, (-1, dim))
        tk = attn.add_k_proj(encoder_hidden_states).unflatten(-1, (-1, dim))
        tv = attn.add_v_proj(encoder_hidden_states).unflatten(-1, (-1, dim))
        q, k = attn.norm_q(q), attn.norm_k(k)
        tq, tk = attn.norm_added_q(tq), attn.norm_added_k(tk)
        if image_rotary_emb is not None:
            image, text = image_rotary_emb
            q = apply_rotary_emb_qwen(q, image, use_real=False)
            k = apply_rotary_emb_qwen(k, image, use_real=False)
            tq = apply_rotary_emb_qwen(tq, text, use_real=False)
            tk = apply_rotary_emb_qwen(tk, text, use_real=False)

        q, k, v = torch.cat([tq, q], 1), torch.cat([tk, k], 1), torch.cat([tv, v], 1)
        context = dispatch_attention_fn(q, k, v, attn_mask=attention_mask, dropout_p=0.0,
                                        is_causal=False, backend=self._attention_backend,
                                        parallel_config=self._parallel_config).flatten(2, 3).to(q.dtype)
        n = encoder_hidden_states.shape[1]
        image_out = attn.to_out[0](context[:, n:].contiguous())
        if len(attn.to_out) > 1:
            image_out = attn.to_out[1](image_out)
        return image_out, attn.to_add_out(context[:, :n].contiguous())


def _pack_block(block):
    a = block.attn
    up, down = block.img_mlp.net[0].proj, block.img_mlp.net[2]
    qkv = (a.to_q, a.to_k, a.to_v)
    layers = (*qkv, a.to_out[0], up, down)
    if (type(a.processor) is not QwenDoubleStreamAttnProcessor2_0
            or any(norm is None for norm in (a.norm_q, a.norm_k, a.norm_added_q, a.norm_added_k))
            or [tuple(layer.weight.shape) for layer in layers] != [(3072, 3072)] * 4 + [(12288, 3072), (3072, 12288)]
            or any(layer.weight.dtype != torch.bfloat16 or layer.bias is None
                   or layer.bias.dtype != torch.bfloat16 for layer in layers)):
        raise ValueError("incompatible Qwen Edit processor, projection dimensions, or bias/weight precision")
    merged = _Projection(torch.cat([layer.weight for layer in qkv]), torch.cat([layer.bias for layer in qkv]))
    a.merged = merged
    a.to_q = a.to_k = a.to_v = None
    a.set_processor(_JoinedImageProcessor())
    a.to_out[0] = _Projection(layers[3].weight, layers[3].bias)
    block.img_mlp = _ImageMLP(up, down)


@torch.inference_mode()
def pack_image_projections(model):
    cfg = model.config
    if (type(model).__name__ != "QwenImageTransformer2DModel" or not cfg.zero_cond_t
            or (len(model.transformer_blocks), cfg.num_attention_heads, cfg.attention_head_dim) != (60, 24, 128)):
        raise ValueError("row-scaled E4M3 requires the 60-block Qwen Edit transformer with 24 × 128 heads")
    if torch.cuda.get_device_capability() != (9, 0):
        raise ValueError("the row-scaled E4M3 Edit reference requires Hopper SM90")
    for block in model.transformer_blocks:
        _pack_block(block)
    return dict(
        blocks=len(model.transformer_blocks),
        image_projections=["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
                           "img_mlp.net.0.proj", "img_mlp.net.2"],
        qkv="one concatenated GEMM", activation_dtype="float8_e4m3fn", weight_dtype="float8_e4m3fn",
        scale_dtype="float32", activation_scale="per input row", weight_scale="per output channel",
        scale_formula="max(absmax, 1e-12) / 448", use_fast_accum=False,
        gemm_accumulation="float32", gemm_output="bfloat16",
        mlp_expansion_bias_rounding="bfloat16", gelu_output="bfloat16",
        other_projection_bias_rounding="compiler-dependent",
        attention_qkv="bfloat16", attention_backend="Diffusers default dispatch",
    )
