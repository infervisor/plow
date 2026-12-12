#!/usr/bin/env python3
"""scripts/block_layer_bench.py — FRAMEWORK single-block baseline via vLLM's OWN decoder layers.

Where `block_baseline.py` hand-writes a block per architecture family, this
drives **vLLM's real decoder layer classes** directly — no engine, no server, no
HTTP, no checkpoint. Adding a model is adding a JSON config, not code.

    HF config .json  ->  architectures[0]  ->  vLLM model module  ->  *DecoderLayer

Verified resolution (vLLM 0.25.1):

| architecture                | module        | layer class              | runs here |
|-----------------------------|---------------|--------------------------|-----------|
| Gemma4ForCausalLM           | gemma4        | Gemma4DecoderLayer       | YES       |
| Glm4MoeForCausalLM          | glm4_moe      | Glm4MoeDecoderLayer      | not yet   |
| GlmMoeDsaForCausalLM (5.2)  | deepseek_v2   | DeepseekV2DecoderLayer   | not yet   |
| DeepseekV3/V32ForCausalLM   | deepseek_v2   | DeepseekV2DecoderLayer   | not yet   |
| KimiLinearForCausalLM       | kimi_linear   | KimiDecoderLayer         | not yet   |

GLM-5.2, DeepSeek-V3/V3.2 and **Kimi-K2** collapse onto vLLM's shared MLA+MoE
`DeepseekV2DecoderLayer` (K2 ships `DeepseekV3ForCausalLM` in its config -- there
is no KimiK2 class in the registry; `kimi_linear` is the separate Kimi *Linear*
model, NOT K2).

SCOPE TODAY: the Gemma family runs end to end. The MLA family resolves correctly
but does NOT yet run through this harness, because it needs three things this
script does not do yet:
  * a DIFFERENT constructor signature -- DeepseekV2DecoderLayer is
    (vllm_config, prefix, config=None, topk_indices_buffer=None), not the
    Gemma-style (config=, cache_config=, quant_config=, prefix=)
  * a REAL ModelConfig -- it does `model_config.use_mla` unconditionally, so the
    omit-model_config trick used here raises AttributeError on None. Needs a
    synthesized config.json on disk fed to ModelConfig(...)
  * MLA attention plumbing -- the module is at self_attn.mla_attn.mla_attn (not
    self_attn.attn), the backend is FLASH_ATTN_MLA with head_size 576 and
    num_kv_heads 1, the KV cache is 3-D (blocks, block_size, 576), and metadata
    comes from FlashAttnMLAMetadataBuilder fed a CommonAttentionMetadata -- the
    hand-built FlashAttentionMetadata below does not apply.
Also note kv_lora_rank + qk_rope_head_dim must be 320 or 576 (the only MLA head
sizes vLLM supports), so those dims cannot be shrunk arbitrarily.

WHY THIS IS THE RIGHT BASELINE
------------------------------
It is vLLM's actual kernel path for that architecture — its attention backend,
its fused MoE, its norms — on exactly one block. No reimplementation to be wrong
about, and no full-model serving overhead to subtract out.

MEASURES BOTH PHASES over a B x T grid, same as `block_baseline.py`:
  prefill — B sequences of T tokens, causal, one full-block pass
  decode  — B sequences of 1 token against the T-token paged KV cache
Both timed with CUDA events; median / p95; emits `block_run`'s sweep.json schema.

Weights are random: per-step kernel time is data-independent (see block_run.rs),
so no checkpoint or HF download is needed — which also sidesteps gated repos.

Usage:
  python3 scripts/block_layer_bench.py perf-data/block-configs/gemma4-12b.json \
      --batch 1,4 --ctx 128,1024 --out /dev/shm/bb/12b-layer.json

Needs a vLLM venv: PLOW_PY=/workspace/venvs/vllm-blk/bin/python
Prefer scripts/block_layer_bench.sh (wraps in gpulease for multi-agent GPU safety).
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")

import torch

BLOCK_SIZE = 16  # FLASH_ATTN requires a multiple of 16
PREFIX_TMPL = "model.layers.{i}"


# --------------------------------------------------------------------------- #
# Architecture -> vLLM decoder layer class (generic; no per-model code)
# --------------------------------------------------------------------------- #
def resolve_layer_class(arch: str, override: str | None = None):
    """architectures[0] -> vLLM's decoder layer class for that model."""
    from vllm.model_executor.models.registry import (
        _MULTIMODAL_MODELS,
        _TEXT_GENERATION_MODELS,
    )

    table = {}
    for d in (_TEXT_GENERATION_MODELS, _MULTIMODAL_MODELS):
        table.update(d)
    entry = table.get(arch)
    if entry is None:
        raise SystemExit(f"architecture {arch!r} not in vLLM's registry")
    mod_name = entry[0] if isinstance(entry, (tuple, list)) else entry
    mod = importlib.import_module(f"vllm.model_executor.models.{mod_name}")

    if override:
        return getattr(mod, override)
    cands = [
        n
        for n, c in inspect.getmembers(mod, inspect.isclass)
        if n.endswith("DecoderLayer") and c.__module__ == mod.__name__
    ]
    if not cands:
        raise SystemExit(
            f"{arch} -> module {mod_name} exposes no *DecoderLayer; "
            f"set \"layer_class\" in the config to name one explicitly"
        )
    # Prefer the plainest name when a module ships several variants.
    cands.sort(key=len)
    return getattr(mod, cands[0])


class DuckConfig:
    """Duck-typed HF config: every key in the JSON becomes an attribute.

    vLLM layers read plain attributes, so a real PretrainedConfig is unnecessary
    (and would drag in a gated HF download).
    """

    def __init__(self, d: dict):
        for k, v in d.items():
            setattr(self, k, v)

    def __getattr__(self, name):  # unknown attrs -> None, like a sparse config
        # Dunder lookups must MISS: vLLM 0.28's gemma4_layer_config() does copy(text_config), and
        # copy probes __setstate__/__reduce_ex__ — a None there is "'NoneType' is not callable".
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return None


# --------------------------------------------------------------------------- #
# Paged KV cache + attention metadata (hand-built: the vLLM metadata BUILDER
# needs a real ModelConfig, which we deliberately do not have)
# --------------------------------------------------------------------------- #
def make_metadata(query_lens, seq_lens, block_table, device):
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

    qsl = torch.tensor(
        [0] + list(torch.tensor(query_lens).cumsum(0)), dtype=torch.int32, device=device
    )
    slots = []
    for req, (q, s) in enumerate(zip(query_lens, seq_lens)):
        for pos in range(s - q, s):
            blk = int(block_table[req, pos // BLOCK_SIZE])
            slots.append(blk * BLOCK_SIZE + pos % BLOCK_SIZE)
    slot_mapping = torch.tensor(slots, dtype=torch.int64, device=device)
    # Field set drifts across vLLM versions (0.28 dropped `sliding_window`): pass only what the
    # installed dataclass declares.
    import dataclasses

    fields = {f.name for f in dataclasses.fields(FlashAttentionMetadata)}
    kw = dict(
        num_actual_tokens=sum(query_lens),
        max_query_len=max(query_lens),
        query_start_loc=qsl,
        max_seq_len=max(seq_lens),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        block_table=block_table.to(device),
        slot_mapping=slot_mapping,
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
        scheduler_metadata=None,
        max_num_splits=0,
        causal=True,
        # None => the impl uses its OWN per-layer window; a tuple would override
        # and silently break sliding-attention layers.
        sliding_window=None,
    )
    md = FlashAttentionMetadata(**{k: v for k, v in kw.items() if k in fields})
    return md, slot_mapping


def time_gpu(fn, iters):
    us = []
    for _ in range(iters):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        us.append(e0.elapsed_time(e1) * 1e3)
    us.sort()
    return us[len(us) // 2], us[min(int(len(us) * 0.95), len(us) - 1)]


def profile_time_gpu(fn, iters):
    torch.cuda.synchronize()
    with torch.cuda.profiler.profile():
        return time_gpu(fn, iters)


def main() -> int:
    ap = argparse.ArgumentParser(description="vLLM-native single decoder-layer baseline")
    ap.add_argument("config", help="block config json, or local Diffusers transformer directory for --image-tokens")
    images = ap.add_mutually_exclusive_group()
    images.add_argument("--image-language-reference", type=Path, help="reference image for the Edit-2511 language conditioner")
    images.add_argument("--image-language-text", action="store_true", help="measure a text-only Qwen3-VL diffusion conditioner")
    images.add_argument("--image-prompt-upsampler", action="store_true", help="run the publisher's greedy prompt upsampler from its checkpoint")
    ap.add_argument("--image-layout-boxes", type=Path, help="publisher JSON box list for the prompt upsampler")
    ap.add_argument("--image-edit-prompt", default="Change the background to blue.")
    ap.add_argument("--image-language-layer", type=int, help="measure one language transformer layer by its zero-based index")
    ap.add_argument("--image-whole-language", action="store_true", help="measure all language layers with --image-language-reference")
    images.add_argument("--image-vision-size", metavar="WIDTHxHEIGHT", help="measure Qwen2.5-VL reference-image conditioner blocks")
    images.add_argument("--image-vae-size", metavar="WIDTHxHEIGHT", help="measure real BF16 image VAE encoder and decoder blocks")
    ap.add_argument("--image-vae-stage", help="measure only the named VAE block")
    ap.add_argument("--image-vae-flow-latents", type=Path, help="capture the Qwen 2.1 decoder block input from final packed FP32 flow latents")
    images.add_argument("--image-tokens", metavar="TEXT,TARGET,REFERENCE",
                    help="measure the real BF16 denoiser blocks at these token counts")
    noise = ap.add_mutually_exclusive_group()
    noise.add_argument("--image-noise", type=Path, help="raw little-endian float32 initial noise in packed token-major order")
    noise.add_argument("--image-seed", type=int, help="initial noise seed for a whole-image trajectory")
    ap.add_argument("--image-target-size", metavar="WIDTHxHEIGHT", help="target pixel dimensions for a whole-image sampling trajectory")
    ap.add_argument("--image-edit-reference", type=Path, action="append", help="raw reference image for a complete edit trajectory, repeat in input order")
    ap.add_argument("--image-edit-stages", type=Path, nargs=3, metavar=("POSITIVE", "NEGATIVE", "MOMENTS"),
                    help="use real prompt rows and VAE posterior moments from the edit stage fixtures")
    ap.add_argument("--image-bundle", type=Path, help="read trajectory step defaults and limits from the installed image bundle")
    ap.add_argument("--image-sampling-steps", type=int, help="export a complete Euler trajectory alongside the denoiser fixture")
    ap.add_argument("--image-negative-prompt", help="negative prompt for a Turbo CFG trajectory")
    ap.add_argument("--image-guidance-scale", type=float, help="true CFG scale for a Turbo trajectory")
    ap.add_argument("--image-active-prefix", type=int, help="number of live cached KV rows in a Turbo single-block fixture")
    ap.add_argument("--image-cached", action="store_true", help="measure a second Turbo transformer step reusing its 32-layer prefix")
    ap.add_argument("--image-whole-denoiser", action="store_true",
                    help="check one complete Qwen Image denoiser step at --image-tokens")
    ap.add_argument("--image-edit-row-e4m3", action="store_true",
                    help="compile Qwen Edit trajectories with six row-scaled E4M3 image projections per block")
    ap.add_argument("--image-block-precision", choices=["bf16", "publisher"],
                    help="benchmark isolated transformer blocks with uniform BF16 parameters (default) or the full model's BF16 load policy")
    ap.add_argument("--image-compile-blocks", action="store_true", help="compile repeated publisher transformer blocks before timing")
    ap.add_argument("--image-fixture", type=Path,
                    help="write raw block inputs and Diffusers outputs for packet_run parity")
    ap.add_argument("--batch", default="1,4")
    ap.add_argument("--ctx", default="128,1024")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--prefill-iters", type=int, default=10)
    ap.add_argument("--no-cudagraph", action="store_true",
                    help="eager decode (exposes kernel-launch overhead)")
    ap.add_argument("--out", default="/dev/shm/block-baseline/layer_sweep.json")
    ap.add_argument("--profile-timed", action="store_true", help="emit a CUDA profiler capture range around each timed sweep after warmup")
    args = ap.parse_args()
    measure_gpu = profile_time_gpu if args.profile_timed else time_gpu

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available", file=sys.stderr)
        return 2

    if args.image_edit_row_e4m3 and not (args.image_whole_denoiser and args.image_edit_reference and args.image_compile_blocks):
        ap.error("--image-edit-row-e4m3 requires a compiled whole Edit trajectory with raw references")
    if args.image_block_precision is not None and (not args.image_tokens or args.image_whole_denoiser):
        ap.error("--image-block-precision requires isolated --image-tokens blocks")
    if args.image_bundle:
        try:
            bundle = json.loads(args.image_bundle.read_text())
            if bundle["schema"] != 1:
                raise ValueError("unsupported image bundle schema")
            low, high = bundle.get("step_range", [1, 150])
            default = bundle["default_steps"]
            if any(type(i) is not int for i in (low, high, default)) or not 1 <= low <= default <= high:
                raise ValueError("invalid bundle step range or default")
            if args.image_sampling_steps is None:
                args.image_sampling_steps = default
            if not low <= args.image_sampling_steps <= high:
                raise ValueError(f"step count must be between {low} and {high}")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            ap.error(f"--image-bundle: {exc}")
    if (args.image_negative_prompt is not None or args.image_guidance_scale is not None) and not args.image_sampling_steps:
        ap.error("Turbo guidance requires an image sampling trajectory")
    if args.image_edit_reference and not args.image_prompt_upsampler and (not args.image_sampling_steps or args.image_edit_stages):
        ap.error("--image-edit-reference requires a whole sampling trajectory with a raw reference")
    if args.image_edit_stages and not args.image_whole_denoiser:
        ap.error("--image-edit-stages requires --image-whole-denoiser")
    if args.image_layout_boxes and not args.image_prompt_upsampler:
        ap.error("--image-layout-boxes requires --image-prompt-upsampler")
    if args.image_vae_flow_latents and not (args.image_vae_size and args.image_vae_stage):
        ap.error("--image-vae-flow-latents requires a VAE size and decoder stage")
    if args.image_noise and (not args.image_sampling_steps or args.image_edit_stages):
        ap.error("--image-noise requires a complete sampling trajectory")
    if args.image_seed is not None and (not args.image_sampling_steps or not 0 <= args.image_seed < 2**63):
        ap.error("--image-seed requires a whole sampling trajectory and an integer in [0, 2^63)")
    if args.image_compile_blocks and (
        args.warmup < 1 or not args.image_tokens or (args.image_whole_denoiser and not args.image_sampling_steps)
    ):
        ap.error("--image-compile-blocks requires a transformer block or sampling trajectory and at least one warmup")
    if args.image_sampling_steps is not None and (args.image_sampling_steps < 1 or not args.image_whole_denoiser or not args.image_fixture):
        ap.error("--image-sampling-steps requires a positive count, --image-whole-denoiser and --image-fixture")
    if args.image_cached and not args.image_whole_denoiser:
        ap.error("--image-cached requires --image-whole-denoiser")
    if args.image_whole_denoiser and not args.image_tokens:
        ap.error("--image-whole-denoiser requires --image-tokens")
    if args.image_language_layer is not None and (args.image_language_layer < 0 or args.image_whole_language or not (args.image_language_reference or args.image_language_text)):
        ap.error("--image-language-layer requires a single language block and nonnegative layer index")
    if args.image_whole_language and not (args.image_language_reference or args.image_language_text):
        ap.error("--image-whole-language requires a language frontend")
    if args.image_tokens or args.image_vae_size or args.image_vision_size or args.image_language_reference or args.image_language_text or args.image_prompt_upsampler:
        from bench.image_layer import profile, profile_denoiser, profile_language, profile_prompt_upsampler, profile_vae, profile_vision
        try:
            batch = int(args.batch)
            if args.image_prompt_upsampler:
                geometry = (args.image_edit_prompt,)
            elif args.image_language_reference or args.image_language_text:
                geometry = (args.image_language_reference, args.image_edit_prompt, args.image_whole_language)
            else:
                geometry = tuple(map(int, args.image_tokens.split(",") if args.image_tokens else (args.image_vae_size or args.image_vision_size).split("x")))
        except ValueError:
            ap.error("image block geometry and batch must be integers")
        if min(batch, args.iters, args.warmup) <= 0:
            ap.error("batch and timing iterations must be positive")
        if args.image_prompt_upsampler:
            measure = profile_prompt_upsampler
        elif args.image_language_reference or args.image_language_text:
            measure = profile_language
        elif args.image_tokens:
            if len(geometry) != 3 or min(geometry[:2]) <= 0 or geometry[2] < 0:
                ap.error("--image-tokens requires TEXT,TARGET,REFERENCE")
            measure = profile_denoiser if args.image_whole_denoiser else profile
        else:
            if len(geometry) != 2 or min(geometry) <= 0:
                ap.error("image size requires WIDTHxHEIGHT")
            measure = profile_vae if args.image_vae_size else profile_vision
        with torch.inference_mode():
            extra = {"sampling_steps": args.image_sampling_steps, "prompt": args.image_edit_prompt} if args.image_sampling_steps else {}
            if args.image_language_layer is not None:
                extra["layer_index"] = args.image_language_layer
            if args.image_noise:
                extra["initial_noise"] = args.image_noise
            if args.image_seed is not None:
                extra["seed"] = args.image_seed
            if args.image_target_size:
                if not args.image_sampling_steps or not args.image_whole_denoiser:
                    ap.error("--image-target-size requires a whole sampling trajectory")
                try:
                    width, height = map(int, args.image_target_size.lower().split("x"))
                except ValueError:
                    ap.error("--image-target-size must be WIDTHxHEIGHT")
                if min(width, height) <= 0 or width % 16 or height % 16 or width * height // 256 != geometry[1]:
                    ap.error("--image-target-size must match the target token count at 16 pixels per grid axis")
                extra["target_size"] = (width, height)
            if args.image_negative_prompt is not None or args.image_guidance_scale is not None:
                extra.update(negative_prompt=args.image_negative_prompt, guidance_scale=args.image_guidance_scale)
            if args.image_edit_row_e4m3:
                extra["row_e4m3"] = True
            if args.image_block_precision is not None:
                extra["block_precision"] = args.image_block_precision
            if args.image_active_prefix is not None:
                if measure != profile or not 0 <= args.image_active_prefix <= geometry[0] + geometry[2]:
                    ap.error("--image-active-prefix requires an image block and a count within its prefix capacity")
                extra["active_prefix"] = args.image_active_prefix
            if args.image_layout_boxes:
                extra["boxes"] = json.loads(args.image_layout_boxes.read_text())
            if args.image_edit_reference:
                extra["reference_image"] = args.image_edit_reference
            if args.image_cached:
                extra["cached"] = True
            if args.image_vae_stage:
                if not args.image_vae_size:
                    ap.error("--image-vae-stage requires --image-vae-size")
                extra["selected_stage"] = args.image_vae_stage
            if args.image_vae_flow_latents:
                extra["flow_latents"] = args.image_vae_flow_latents
            if args.image_edit_stages:
                extra["edit_stages"] = args.image_edit_stages
            if args.image_compile_blocks:
                extra["compile_blocks"] = True
            report = measure(Path(args.config), *geometry, batch, args.warmup, args.iters, measure_gpu, args.image_fixture, **extra)
        if args.image_sampling_steps and args.image_noise is None:
            report["seed"] = args.image_seed or 0
        if args.image_compile_blocks:
            from torch._inductor import config as inductor_config

            report["compiled_repeated_blocks"] = True
            report["inductor_config"] = {
                "emulate_precision_casts": getattr(inductor_config, "emulate_precision_casts", None),
                "use_fast_math": getattr(inductor_config, "use_fast_math", None),
            }
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {out}")
        return 0

    spec = json.loads(Path(args.config).read_text())
    cfg_d = spec["config"]
    arch = spec.get("arch") or cfg_d.get("architectures", [None])[0]
    layer_idx = int(spec.get("layer_index", 0))
    name = spec.get("name", Path(args.config).stem)

    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    torch.cuda.set_device(device)
    torch.manual_seed(0)

    from vllm.config import CacheConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )
    from vllm.forward_context import set_forward_context

    LayerCls = resolve_layer_class(arch, spec.get("layer_class"))
    cache_config = CacheConfig(
        block_size=BLOCK_SIZE, gpu_memory_utilization=0.1, cache_dtype="auto"
    )
    # model_config intentionally omitted (pydantic rejects an explicit None).
    vllm_config = VllmConfig(cache_config=cache_config)

    rows = []
    with set_current_vllm_config(vllm_config):
        # initialize_model_parallel() itself calls get_current_vllm_config(),
        # so distributed init must happen INSIDE this context.
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{spec.get('port', 29597)}",
            local_rank=0,
            backend="nccl",
        )
        ensure_model_parallel_initialized(1, 1)

        # GPUModelRunner.__init__ does this; fused-MoE kernels allocate their
        # scratch from it, so without it MoE layers die with
        # "WorkspaceManager not initialized".
        try:
            from vllm.v1.worker.workspace import (
                init_workspace_manager,
                is_workspace_manager_initialized,
            )

            if not is_workspace_manager_initialized():
                init_workspace_manager(device)
        except ImportError:
            pass  # older vLLM without a workspace manager

        prefix = PREFIX_TMPL.format(i=layer_idx)
        cfg = DuckConfig(cfg_d)
        # Default dtype at construction drives vLLM's attention-backend choice.
        with torch.device(device):
            old = torch.get_default_dtype()
            torch.set_default_dtype(dtype)
            try:
                layer = LayerCls(
                    config=cfg, cache_config=cache_config, quant_config=None, prefix=prefix
                )
            finally:
                torch.set_default_dtype(old)
        # Move device only — do NOT blanket-cast dtype. Construction already ran
        # under bf16 as the default dtype, and some layers deliberately keep a
        # component in fp32: Glm4MoE.gate is nn.Linear(..., dtype=torch.float32)
        # and calls it with hidden_states.to(float32); casting it to bf16 gives
        # "expected mat1 and mat2 to have the same dtype: float != BFloat16".
        layer = layer.to(device).eval()

        with torch.no_grad():  # random weights; no checkpoint exists
            for p in layer.parameters():
                p.normal_(0.0, 0.02) if p.dim() >= 2 else p.fill_(1.0)

        # The real model runner runs this pass after weight loading; skipping it
        # leaves FusedMoE without its selected kernel and MoE layers die with
        # "assert self.moe_kernel is not None". Mirror what vLLM does.
        from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

        for mod in layer.modules():
            qm = getattr(mod, "quant_method", None)
            if isinstance(qm, QuantizeMethodBase):
                qm.process_weights_after_loading(mod)

        attn = layer.self_attn.attn
        attn_name = attn.layer_name
        hidden = int(cfg_d["hidden_size"])
        n_kv = int(cfg_d.get("num_key_value_heads") or cfg_d["num_attention_heads"])
        head_dim = int(cfg_d.get("head_dim") or hidden // int(cfg_d["num_attention_heads"]))
        # The constructed layer is the truth: hybrid models give full-attention layers their own
        # geometry (Gemma-4: 2 KV heads x 512, vs 8 x 256 on sliding layers), and a cache shaped
        # from the top-level config fails the backend's K/V split.
        n_kv = int(getattr(attn.impl, "num_kv_heads", n_kv))
        head_dim = int(getattr(attn.impl, "head_size", head_dim))

        print(f"block: {name}  arch={arch}  layer={LayerCls.__name__}  idx={layer_idx}")
        print(
            f"  backend={attn.attn_backend.get_name()} impl={type(attn.impl).__name__} "
            f"hidden={hidden} kv_heads={n_kv} head_dim={head_dim} dtype=bf16 "
            f"device={torch.cuda.get_device_name(0)}"
        )

        for t in [int(x) for x in args.ctx.split(",") if x.strip()]:
            for b in [int(x) for x in args.batch.split(",") if x.strip()]:
                # Paged KV cache sized for this (B, T) point (+1 decode token).
                per_req = (t + 1 + BLOCK_SIZE - 1) // BLOCK_SIZE
                nblocks = b * per_req
                if hasattr(attn.attn_backend, "get_kv_cache_shape"):
                    kv_shape = attn.attn_backend.get_kv_cache_shape(
                        nblocks, BLOCK_SIZE, n_kv, head_dim
                    )
                else:
                    kv_shape = (nblocks, n_kv, BLOCK_SIZE, 2 * head_dim)
                kv_cache = torch.zeros(kv_shape, dtype=dtype, device=device)
                attn.kv_cache = kv_cache  # what vllm.v1.worker.utils.bind_kv_cache does
                block_table = (
                    torch.arange(nblocks, dtype=torch.int32).view(b, per_req).contiguous()
                )

                # ---- prefill: B sequences of T tokens, causal ----
                q_lens, s_lens = [t] * b, [t] * b
                md, slots = make_metadata(q_lens, s_lens, block_table, device)
                pos = torch.cat([torch.arange(t, device=device) for _ in range(b)]).long()
                hs = (torch.randn(b * t, hidden, dtype=dtype, device=device) * 0.1)

                # NOTE: set_forward_context is entered ONCE, OUTSIDE the timed
                # region. In real vLLM it is entered once per model forward and
                # amortized over all N layers; timing it per layer call charges
                # the whole Python context-manager cost to a single block and
                # overstates decode ~5x. Only the layer call itself is timed.
                with set_forward_context(
                    md, vllm_config, num_tokens=b * t, slot_mapping={attn_name: slots}
                ), torch.inference_mode():
                    def prefill():
                        layer(positions=pos, hidden_states=hs, residual=None)

                    for _ in range(min(args.warmup, 3)):
                        prefill()
                    pf_med_us, pf_p95_us = measure_gpu(prefill, max(args.prefill_iters, 1))

                # ---- decode: B sequences of 1 token against the T-token cache ----
                dq, ds = [1] * b, [t + 1] * b
                dmd, dslots = make_metadata(dq, ds, block_table, device)
                dpos = torch.full((b,), t, dtype=torch.long, device=device)
                dhs = (torch.randn(b, hidden, dtype=dtype, device=device) * 0.1)

                with set_forward_context(
                    dmd, vllm_config, num_tokens=b, slot_mapping={attn_name: dslots}
                ), torch.inference_mode():
                    def decode():
                        layer(positions=dpos, hidden_states=dhs, residual=None)

                    for _ in range(args.warmup):
                        decode()
                    graphed = False
                    if not args.no_cudagraph:
                        try:
                            s = torch.cuda.Stream()
                            s.wait_stream(torch.cuda.current_stream())
                            with torch.cuda.stream(s):
                                for _ in range(3):
                                    decode()
                            torch.cuda.current_stream().wait_stream(s)
                            gr = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(gr):
                                decode()
                            for _ in range(args.warmup):
                                gr.replay()
                            d_med, d_p95 = measure_gpu(gr.replay, args.iters)
                            graphed = True
                        except Exception as e:
                            print(f"    (cudagraph capture failed B={b} T={t}: {type(e).__name__}; eager)")
                    if not graphed:
                        d_med, d_p95 = measure_gpu(decode, args.iters)

                pf_med, pf_p95 = pf_med_us / 1e3, pf_p95_us / 1e3
                tok_s = 1e6 / d_med * b
                pf_tok_s = b * t / (pf_med / 1e3)
                print(
                    f"  B={b:>2} T={t:>5}  decode median={d_med:>9.2f} us p95={d_p95:>9.2f} us "
                    f"tok/s={tok_s:>8.1f} | prefill median={pf_med:>8.2f} ms tok/s={pf_tok_s:>9.1f}"
                )
                rows.append(
                    {
                        "batch": b,
                        "ctx": t,
                        "latency_us_median": round(d_med, 2),
                        "latency_us_p95": round(d_p95, 2),
                        "tok_s": round(tok_s, 1),
                        "prefill_ms_median": round(pf_med, 3),
                        "prefill_ms_p95": round(pf_p95, 3),
                        "prefill_tok_s": round(pf_tok_s, 1),
                    }
                )
                del kv_cache
                torch.cuda.empty_cache()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "baseline": "vllm-layer",
                "cudagraph": not args.no_cudagraph,
                "block": name,
                "arch": arch,
                "layer_class": LayerCls.__name__,
                "dtype": "bf16",
                "device": torch.cuda.get_device_name(0),
                "sweep": rows,
            },
            indent=2,
        )
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
