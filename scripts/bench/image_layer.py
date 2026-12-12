"""Image denoiser, conditioner and VAE blocks for block_layer_bench.py, with real checkpoint weights."""

import json
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open


def component_precision(**components):
    parameter_dtypes = {}
    parameter_layouts = {}
    buffer_dtypes = {}
    for name, module in components.items():
        counts = Counter()
        by_name = {}
        for path, param in module.named_parameters():
            dtype = str(param.dtype).removeprefix("torch.")
            counts[dtype] += param.numel()
            by_name[path] = dtype
        buffer_dtypes[name] = {path: str(buf.dtype).removeprefix("torch.") for path, buf in module.named_buffers()}
        default = max(counts, key=counts.get) if counts else None
        parameter_dtypes[name] = sorted(counts)
        parameter_layouts[name] = dict(
            default=default,
            overrides={path: dtype for path, dtype in by_name.items() if dtype != default},
        )
    return dict(
        parameter_dtypes=parameter_dtypes,
        parameter_layouts=parameter_layouts,
        buffer_dtypes=buffer_dtypes,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        bf16_allow_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    )


def trajectory_precision(text_encoder, transformer, vae, noise):
    return dict(
        initial_noise_dtype=str(noise.dtype).removeprefix("torch."),
        **component_precision(text_encoder=text_encoder, transformer=transformer, vae=vae),
    )


def save_fixture(fixture, stage, inputs, outputs):
    if fixture is None:
        return
    root = fixture / stage
    root.mkdir(parents=True, exist_ok=True)
    for direction, tensors in [("input", inputs), ("gold", outputs)]:
        for role, tensor in tensors.items():
            tensor.float().contiguous().cpu().numpy().tofile(
                root / f"{direction}.{role}.f32"
            )


def load_block(directory, prefix, cls, *, index="diffusion_pytorch_model.safetensors.index.json", compile_block=False, publisher_model=None, **kwargs):
    if publisher_model is not None:
        block = publisher_model.get_submodule(prefix)
        publisher_model.set_submodule(prefix, torch.nn.Identity())
        block = block.to(device="cuda").eval()
    else:
        index_path = directory / index
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text())["weight_map"]
        else:
            single = directory / index.removesuffix(".index.json")
            with safe_open(single, framework="pt") as file:
                weight_map = {key: single.name for key in file.keys()}
        by_shard = {}
        for key, shard in weight_map.items():
            if key.startswith(prefix + "."):
                by_shard.setdefault(shard, []).append(key)
        with torch.device("meta"):
            block = cls(**kwargs)
        weights = {}
        for shard, keys in by_shard.items():
            with safe_open(directory / shard, framework="pt") as f:
                for key in keys:
                    weights[key[len(prefix) + 1 :]] = f.get_tensor(key)
        block.load_state_dict(weights, strict=True, assign=True)
        block = block.to(device="cuda", dtype=torch.bfloat16).eval()
    if compile_block:
        block.compile(dynamic=False)
    return block


def profile_text_language(directory, prompt, whole, batch, warmup, iters, time_gpu, fixture, layer_index=0):
    from diffusers.modular_pipelines.flux3.encoders import Flux3TextEncoderStep
    from diffusers.modular_pipelines.qwenimage21.encoders import QWENIMAGE21_SYSTEM_PROMPT, get_qwenimage21_prompt_embeds
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    if batch != 1:
        raise ValueError("the text conditioner fixture takes one prompt")
    root = directory.parent
    family = json.loads((root/"transformer/config.json").read_text())["_class_name"]
    klein = family == "Flux3Transformer2DModel"
    if not klein and family != "QwenImage21Transformer2DModel":
        raise ValueError("unsupported text-only image conditioner")
    processor = Qwen3VLProcessor.from_pretrained(directory if klein else root/"processor", local_files_only=True)
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(directory, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).eval().cuda()
    lang = encoder.model.language_model
    if not 0 <= layer_index < len(lang.layers):
        raise ValueError("image language layer exceeds the checkpoint depth")
    layer = lang.layers[layer_index]
    calls = {}
    def record(name):
        def hook(module,args,kwargs):
            calls[name] = (args, kwargs.copy())
        return hook
    handles = [m.register_forward_pre_hook(record(k), with_kwargs=True) for k,m in (("lookup",lang.embed_tokens),("rotary",lang.rotary_emb),("layer",layer))]
    try:
        if klein:
            gold = Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds(encoder, processor, prompt)
            template = processor.apply_chat_template([{"role":"user","content":"{}"}],tokenize=False,add_generation_prompt=True)
            prefix=0
        else:
            gold = get_qwenimage21_prompt_embeds(encoder,processor,prompt,device=torch.device("cuda"))[0]
            template=f"<|im_start|>system\n{QWENIMAGE21_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{{}}<|im_end|>\n<|im_start|>assistant\n"
            prefix=calls["lookup"][0][0].shape[1] - gold.shape[1]
    finally:
        for hook in handles:
            hook.remove()
    args,kwargs=calls["layer"]
    hidden=args[0] if args else kwargs["hidden_states"]
    ids=calls["lookup"][0][0]
    rows=ids.shape[1]
    cos,sin=kwargs["position_embeddings"]
    phases=torch.stack((cos[...,:cos.shape[-1]//2],sin[...,:sin.shape[-1]//2]),dim=-1)
    valid=int((ids!=processor.tokenizer.pad_token_id).sum()) if klein else rows
    bias=torch.zeros(rows,rows,device=hidden.device)
    bias.masked_fill_(torch.ones_like(bias,dtype=torch.bool).triu(1),-torch.inf)
    bias[:,valid:]=-torch.inf
    if whole:
        def run():
            if klein:
                return Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds(encoder,processor,prompt)
            return get_qwenimage21_prompt_embeds(encoder,processor,prompt,device=torch.device("cuda"))[0]
    else:
        def run():
            return layer(*args,**kwargs)
    for _ in range(warmup):
        run()
    median,p95=time_gpu(run,iters)
    stage="prompt" if whole else f"model.layers.{layer_index}"
    if whole:
        spec=dict(template=template,reference_template="",image_token_id=encoder.config.image_token_id,
                  prefix_rows=prefix,rope_theta=lang.config.rope_parameters["rope_theta"],mrope_section=lang.rotary_emb.mrope_section,
                  spatial_positions=False,interleaved_rotary=True)
        if klein:
            spec["padding"]=dict(multiple=80,token_id=processor.tokenizer.pad_token_id,position=1)
        if fixture:
            save_fixture(fixture,stage,{},{"prompt_embeds":gold})
            (fixture/stage/"prompt.json").write_text(json.dumps(dict(spec=spec,prompt=prompt)))
    else:
        input_role = "inputs_embeds" if layer_index == 0 else f"model.layers.{layer_index-1}.output"
        save_fixture(fixture,stage,{input_role:hidden,"attention_bias":bias,"language_phases":phases},{stage+".output":run()})
    return dict(baseline="transformers-qwen3-vl",rows=rows,prompt_rows=gold.shape[1],batch=batch,dtype="bf16",warmup=warmup,iters=iters,
                sweep=[dict(stage=stage,median_us=median,p95_us=p95)])


def profile_language(directory, image_path, prompt, whole, batch, warmup, iters, time_gpu, fixture=None, layer_index=0):
    if image_path is None:
        return profile_text_language(directory,prompt,whole,batch,warmup,iters,time_gpu,fixture,layer_index)
    from diffusers import QwenImageEditPlusPipeline
    from PIL import Image, ImageOps
    from transformers import Qwen2VLProcessor, Qwen2_5_VLForConditionalGeneration

    if batch != 1:
        raise ValueError("the edit conditioner fixture takes one unpadded prompt")
    encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        directory, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
    ).eval().cuda()
    encoder.config.text_config.use_cache = False
    processor = Qwen2VLProcessor.from_pretrained(directory.parent / "processor", local_files_only=True)
    pipe = QwenImageEditPlusPipeline(None, None, encoder, processor.tokenizer, processor, None)
    with Image.open(image_path) as source:
        image = ImageOps.pad(source.convert("RGB"), (384, 384), method=Image.Resampling.BICUBIC, color=(128, 128, 128))
    language = encoder.model.language_model
    if not 0 <= layer_index < len(language.layers):
        raise ValueError("image language layer exceeds the checkpoint depth")
    layer = language.layers[layer_index]
    calls = {}
    def capture(name):
        def hook(module, args, kwargs):
            calls[name] = (args, kwargs.copy())
        return hook
    hooks = [module.register_forward_pre_hook(capture(name), with_kwargs=True)
             for name, module in [("layer", layer), ("language", language), ("lookup", language.embed_tokens),
                                  ("rotary", language.rotary_emb), ("image", encoder.model.visual)]]
    try:
        prompt_embeds, _ = pipe._get_qwen_prompt_embeds(prompt, image, torch.device("cuda"))
    finally:
        for hook in hooks:
            hook.remove()
    args, kwargs = calls["layer"]
    hidden = args[0] if args else kwargs["hidden_states"]
    cos, sin = kwargs["position_embeddings"]
    half = cos.shape[-1] // 2
    phases = torch.stack((cos[..., :half], sin[..., :half]), dim=-1)
    input_role = "inputs_embeds" if layer_index == 0 else f"model.layers.{layer_index-1}.output"
    inputs = {input_role: hidden, "language_phases": phases}
    stage = "language" if whole else f"model.layers.{layer_index}"
    role = "last_hidden_state" if whole else stage + ".output"
    if whole:
        args, kwargs = calls["language"]
    kwargs["use_cache"] = False
    kwargs["past_key_values"] = None
    def run():
        if whole:
            return language(*args, **kwargs).last_hidden_state
        return layer(*args, **kwargs)
    for _ in range(warmup):
        run()
    median, p95 = time_gpu(run, iters)
    if fixture:
        result = run()
        if whole:
            torch.testing.assert_close(result[:, pipe.prompt_template_encode_start_idx:], prompt_embeds)
            token_ids = calls["lookup"][0][0]
            save_fixture(fixture, "embed", {}, {"inputs_embeds": language.embed_tokens(token_ids)})
            token_ids.cpu().numpy().astype("<u4").tofile(fixture / "embed" / "input.input_ids.u32")
            positions = calls["rotary"][0][1]
            positions.cpu().numpy().astype("<i4").tofile(fixture / "embed" / "position_ids.i32")
            image_grid = calls["image"][1].get("grid_thw")
            if image_grid is None:
                image_grid = calls["image"][0][1]
            _, h, w = image_grid[0].tolist()
            merge = encoder.config.vision_config.spatial_merge_size
            theta = language.config.rope_parameters["rope_theta"]
            spec = dict(template=pipe.prompt_template_encode,
                        reference_template="Picture {}: <|vision_start|><|image_pad|><|vision_end|>",
                        image_token_id=encoder.config.image_token_id,
                        prefix_rows=pipe.prompt_template_encode_start_idx, rope_theta=theta,
                        mrope_section=language.rotary_emb.mrope_section,
                        spatial_positions=not torch.equal(positions[0], positions[1]))
            save_fixture(fixture, "prompt", {}, {"prompt_embeds": prompt_embeds})
            (fixture / "prompt" / "prompt.json").write_text(json.dumps(dict(spec=spec, prompt=prompt, grid=[h//merge,w//merge])))
        save_fixture(fixture, stage, inputs, {role: result})
    return dict(baseline="transformers-language-sdpa", rows=hidden.shape[1],
                prompt_rows=prompt_embeds.shape[1], batch=batch, dtype="bf16", warmup=warmup, iters=iters,
                sweep=[dict(stage=stage, median_us=median, p95_us=p95)])


def profile_vision(directory, width, height, batch, warmup, iters, time_gpu, fixture=None):
    import transformers
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        Qwen2_5_VisionPatchEmbed, Qwen2_5_VLPatchMerger, Qwen2_5_VLVisionBlock,
        Qwen2_5_VLVisionRotaryEmbedding,
    )
    from transformers.vision_utils import (
        get_vision_attention_seqlens, get_vision_position_ids, get_vision_window_index,
    )

    config = transformers.AutoConfig.from_pretrained(directory, local_files_only=True)
    c = config.vision_config
    c._attn_implementation = "sdpa"
    merge = c.spatial_merge_size
    if batch != 1 or width % (merge * c.patch_size) or height % (merge * c.patch_size):
        raise ValueError("vision geometry requires a single image aligned to the merged patch size")
    grid = torch.tensor([[1, height // c.patch_size, width // c.patch_size]], device="cuda")
    tokens = width * height // c.patch_size**2
    torch.manual_seed(0)
    def rand(n):
        return torch.randn(tokens, n, device="cuda", dtype=torch.bfloat16)

    def load(name, cls, **kwargs):
        return load_block(directory, name, cls, index="model.safetensors.index.json", **kwargs)

    sweep = []
    def measure(stage, role, x, run, output=None, restore=None):
        for _ in range(warmup):
            run()
        median, p95 = time_gpu(run, iters)
        sweep.append(dict(stage=stage, median_us=median, p95_us=p95))
        if fixture:
            y = run()
            save_fixture(fixture, stage, {role: x}, {output or stage + ".output": restore(y) if restore else y})

    patches = rand(c.in_channels * c.temporal_patch_size * c.patch_size**2)
    x = rand(c.hidden_size)
    if config.model_type == "qwen3_vl":
        from math import isqrt
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            Qwen3VLVisionBlock, Qwen3VLVisionPatchEmbed, Qwen3VLVisionPatchMerger,
            Qwen3VLVisionRotaryEmbedding,
        )
        from transformers.vision_utils import get_vision_interpolation_indices_and_weights

        patch = load("model.visual.patch_embed", Qwen3VLVisionPatchEmbed, config=c)
        positions = load("model.visual.pos_embed", torch.nn.Embedding,
                         num_embeddings=c.num_position_embeddings, embedding_dim=c.hidden_size)
        indices, weights = get_vision_interpolation_indices_and_weights(
            grid, num_grid_per_side=isqrt(c.num_position_embeddings), mode="bilinear",
            align_corners=True, spatial_merge_size=merge,
        )
        pos = (positions(indices) * weights[:, :, None]).sum(1).to(torch.bfloat16)
        measure("visual.patch_embed", "pixel_values", patches, lambda: patch(patches) + pos)
        lengths, maxlen = get_vision_attention_seqlens(grid, c)
        rope = Qwen3VLVisionRotaryEmbedding(c).cuda()(x, get_vision_position_ids(grid, merge))
        block = load("model.visual.blocks.0", Qwen3VLVisionBlock, config=c)
        measure("visual.blocks.0", "visual.patch_embed.output", x, lambda: block(
            x, cu_seqlens=lengths, position_embeddings=rope, max_seqlen=maxlen))
        merger = load("model.visual.merger", Qwen3VLVisionPatchMerger, config=c)
        measure("visual.merger", f"visual.blocks.{c.depth-1}.output", x, lambda: merger(x),
                output="image_embeds")
    else:
        patch = load("visual.patch_embed", Qwen2_5_VisionPatchEmbed, in_channels=c.in_channels,
                     temporal_patch_size=c.temporal_patch_size, patch_size=c.patch_size, embed_dim=c.hidden_size)
        measure("visual.patch_embed", "pixel_values", patches, lambda: patch(patches))

        order, local_lengths = get_vision_window_index(grid, spatial_merge_size=merge,
                                                      window_size=c.window_size, patch_size=c.patch_size)
        undo = order.argsort()
        def reorder(x, indices):
            return x.reshape(len(indices), merge**2, -1)[indices].reshape(x.shape)

        full_lengths, _ = get_vision_attention_seqlens(grid, c)
        positions = get_vision_position_ids(grid, merge)
        rotary = Qwen2_5_VLVisionRotaryEmbedding(c).cuda()
        phases = tuple(reorder(f, order) for f in rotary(x, positions))
        permuted = reorder(x, order)
        kinds = {}
        for layer in range(c.depth):
            kinds.setdefault(layer in c.fullatt_block_indexes, layer)
        for full, layer in kinds.items():
            stage = f"visual.blocks.{layer}"
            prev = f"visual.blocks.{layer-1}.output" if layer else "visual.patch_embed.output"
            block = load(stage, Qwen2_5_VLVisionBlock, config=c)
            lengths = full_lengths if full else local_lengths
            measure(stage, prev, x, lambda: block(permuted, cu_seqlens=lengths, position_embeddings=phases),
                    restore=lambda y: reorder(y, undo))

        merger = load("visual.merger", Qwen2_5_VLPatchMerger, dim=c.out_hidden_size,
                      context_dim=c.hidden_size, spatial_merge_size=merge)
        measure("visual.merger", f"visual.blocks.{c.depth-1}.output", x, lambda: merger(permuted),
                output="image_embeds", restore=lambda y: y[undo])
    return dict(baseline="transformers-layer", transformers=transformers.__version__,
                torch=torch.__version__, arch=config.model_type, dtype="bf16", attention="sdpa",
                device=torch.cuda.get_device_name(), batch=batch, width=width, height=height,
                warmup=warmup, iters=iters, sweep=sweep)


def profile_vae(directory, width, height, batch, warmup, iters, time_gpu, fixture=None, selected_stage=None, flow_latents=None):
    import diffusers
    from diffusers import AutoencoderKLFlux2, AutoencoderKLQwenImage, AutoencoderKLQwenImage21

    cfg = json.loads((directory / "config.json").read_text())
    if flow_latents is not None and not (cfg["_class_name"] == "AutoencoderKLQwenImage21"
                                          and selected_stage and selected_stage.startswith("decoder.")):
        raise ValueError("flow latents require a named Qwen 2.1 decoder block")
    if cfg["_class_name"] in ("AutoencoderKLFlux2", "AutoencoderKLQwenImage21"):
        flux = cfg["_class_name"] == "AutoencoderKLFlux2"
        cls = AutoencoderKLFlux2 if flux else AutoencoderKLQwenImage21
        model = cls.from_pretrained(directory, local_files_only=True, torch_dtype=torch.bfloat16).eval().cuda()
        factor = 2 ** (len(cfg["block_out_channels"]) - 1) if flux else cfg["scale_factor_spatial"]
        if width % factor or height % factor:
            raise ValueError(f"image dimensions must be multiples of {factor}")
        torch.manual_seed(0)
        def noise(channels, height, width):
            shape = (height, width) if flux else (1, height, width)
            return torch.randn(batch, channels, *shape, device="cuda", dtype=torch.bfloat16)
        pixels = noise(cfg["in_channels"], height, width)
        latents = noise(cfg["latent_channels"] if flux else cfg["z_dim"], height // factor, width // factor)
        names = ("encoder.input", "decoder.input") if flux else ("encoder.conv_in", "decoder.conv_in")
        cases = [
            (names[0], "pixel_values", pixels, "encoder.conv_in.output", model.encoder.conv_in),
            (names[1], "latents", latents, "decoder.conv_in.output",
             lambda z: model.decoder.conv_in(model.post_quant_conv(z) if model.post_quant_conv else z)),
            ("encoder", "pixel_values", pixels, "moments", lambda x: model.encode(x).latent_dist.parameters),
            ("decoder", "latents", latents, "sample", lambda z: model.decode(z).sample),
        ]
        if flux and selected_stage == "decoder.mid_block.attentions.0":
            block = model.decoder.mid_block.attentions[0]
            x = noise(block.to_q.in_features, height // factor, width // factor)
            cases.append((selected_stage, "decoder.mid_block.resnets.0.output", x,
                          selected_stage + ".output", block))
        if flux and selected_stage:
            previous = "decoder.mid_block.resnets.1.output"
            for level, block in enumerate(model.decoder.up_blocks):
                for index, resnet in enumerate(block.resnets):
                    stage = f"decoder.up_blocks.{level}.resnets.{index}"
                    if stage == selected_stage:
                        x = noise(resnet.in_channels, (height // factor) << level,
                                  (width // factor) << level)
                        cases.append((stage, previous, x, f"{stage}.output",
                                      lambda x, layer=resnet: layer(x, None)))
                    previous = f"{stage}.output"
                if block.upsamplers:
                    stage = f"decoder.up_blocks.{level}.upsamplers.0"
                    if stage == selected_stage:
                        upsample = block.upsamplers[0]
                        x = noise(upsample.channels, (height // factor) << level,
                                  (width // factor) << level)
                        cases.append((stage, previous, x, f"{stage}.output", upsample))
                    previous = f"{stage}.output"
            if selected_stage == "decoder.output":
                layer = model.decoder
                x = noise(layer.conv_out.in_channels, height, width)
                cases.append((selected_stage, previous, x, "sample",
                              lambda x: layer.conv_out(layer.conv_act(layer.conv_norm_out(x)))))
        if not flux:
            previous = "decoder.mid_block.resnets.1.output"
            rows, cols = height // factor, width // factor
            for i, block in enumerate(model.decoder.up_blocks):
                block_input = previous
                for j, layer in enumerate(block.resnets):
                    stage = f"decoder.up_blocks.{i}.resnets.{j}"
                    if selected_stage == stage:
                        cases.append((stage, previous, noise(layer.in_dim, rows, cols),
                                      stage + ".output", layer))
                    for name, channels in (("conv1", layer.in_dim), ("conv2", layer.out_dim)):
                        op = f"{stage}.{name}"
                        if selected_stage == op:
                            cases.append((op, op + ".input", noise(channels, rows, cols),
                                          op + ".output", getattr(layer, name)))
                    previous = stage + ".output"
                upsample = getattr(block, "upsampler", None)
                if upsample is not None:
                    stage = f"decoder.up_blocks.{i}.upsampler"
                    if selected_stage == stage or (selected_stage is None and i == 1):
                        cases.append((stage, previous, noise(upsample.dim, rows, cols),
                                      stage + ".output", upsample))
                    shortcut = f"decoder.up_blocks.{i}.shortcut"
                    if selected_stage == shortcut:
                        skip = noise(block.resnets[0].in_dim, rows, cols)
                        residual = noise(upsample.dim, rows * 2, cols * 2)
                        cases.append((shortcut, (block_input, stage + ".output"), (skip, residual),
                                      f"decoder.up_blocks.{i}.output",
                                      lambda pair, op=block.avg_shortcut: pair[1] + op(pair[0], first_chunk=True)))
                    rows, cols = rows * 2, cols * 2
                    previous = f"decoder.up_blocks.{i}.output"
        sweep = []
        if selected_stage and not any(case[0] == selected_stage for case in cases):
            raise ValueError(f"unknown VAE stage {selected_stage}")
        for stage, role, x, output, forward in cases:
            if selected_stage and stage != selected_stage:
                continue
            if flow_latents is not None:
                from diffusers import QwenImage21Pipeline

                if flow_latents.stat().st_size != latents.numel() * 4:
                    raise ValueError("flow latent extent differs from the requested VAE resolution")
                rows = (height // factor) * (width // factor)
                packed = torch.from_file(str(flow_latents), size=latents.numel(), dtype=torch.float32)
                packed = packed.reshape(batch, rows, cfg["z_dim"]).to(latents)
                raw = QwenImage21Pipeline._unpack_latents(packed, height, width, factor)
                mean = torch.tensor(cfg["latents_mean"]).reshape(1, -1, 1, 1, 1).to(raw)
                std = torch.tensor(cfg["latents_std"]).reshape_as(mean).to(raw)
                observed = []
                paired = isinstance(role, tuple)
                module = model.get_submodule(stage.rsplit(".", 1)[0] if paired else stage)
                hooks = [module.register_forward_pre_hook(
                    lambda module, args: observed.append(args[0].detach().clone()))]
                if paired:
                    hooks.append(module.upsampler.register_forward_hook(
                        lambda module, args, output: observed.append(output.detach().clone())))
                try:
                    model.decode(raw * std + mean)
                finally:
                    for hook in hooks:
                        hook.remove()
                expected = x if paired else (x,)
                if [v.shape for v in observed] != [v.shape for v in expected]:
                    raise ValueError("decoder block did not receive its complete activations")
                x = tuple(observed) if paired else observed[0]
            def run():
                return forward(x)

            for _ in range(warmup):
                run()
            median, p95 = time_gpu(run, iters)
            sweep.append(dict(stage=stage, median_us=median, p95_us=p95))
            inputs = dict(zip(role, x)) if isinstance(role, tuple) else {role: x}
            save_fixture(fixture, stage, inputs, {output: run()})
        return dict(baseline="diffusers", diffusers=diffusers.__version__, torch=torch.__version__,
                    arch=cfg["_class_name"], dtype="bf16", device=torch.cuda.get_device_name(), batch=batch,
                    width=width, height=height, warmup=warmup, iters=iters, sweep=sweep)
    if cfg["_class_name"] != "AutoencoderKLQwenImage":
        raise ValueError("VAE block reference requires AutoencoderKLQwenImage")
    model = AutoencoderKLQwenImage.from_pretrained(
        directory, local_files_only=True, torch_dtype=torch.bfloat16
    ).eval()
    factor = model.spatial_compression_ratio
    if width % factor or height % factor:
        raise ValueError(f"image dimensions must be multiples of {factor}")
    latent_h, latent_w = height // factor, width // factor
    channels = cfg["base_dim"]
    hidden = channels * cfg["dim_mult"][-1]
    torch.manual_seed(0)
    sweep = []
    for stage, role, geo, layers in [
        (
            "encoder.conv_in",
            "pixel_values",
            (3, height, width),
            [model.encoder.conv_in],
        ),
        (
            "encoder.down_blocks.0",
            "encoder.conv_in.output",
            (channels, height, width),
            [model.encoder.down_blocks[0]],
        ),
        (
            "decoder.conv_in",
            "latents",
            (cfg["z_dim"], latent_h, latent_w),
            [model.post_quant_conv, model.decoder.conv_in],
        ),
        (
            "decoder.mid_block.resnets.0",
            "decoder.conv_in.output",
            (hidden, latent_h, latent_w),
            [model.decoder.mid_block.resnets[0]],
        ),
        (
            "encoder.down_blocks." + str(cfg["num_res_blocks"]),
            f"encoder.down_blocks.{cfg['num_res_blocks'] - 1}.output",
            (channels, height, width),
            [model.encoder.down_blocks[cfg["num_res_blocks"]]],
        ),
        (
            "decoder.up_blocks.0.upsamplers.0",
            f"decoder.up_blocks.0.resnets.{cfg['num_res_blocks']}.output",
            (hidden, latent_h, latent_w),
            [model.decoder.up_blocks[0].upsamplers[0]],
        ),
        (
            "decoder.mid_block.attentions.0",
            "decoder.mid_block.resnets.0.output",
            (hidden, latent_h, latent_w),
            [model.decoder.mid_block.attentions[0]],
        ),
        (
            "decoder.output",
            f"decoder.up_blocks.{len(cfg['dim_mult']) - 1}.resnets.{cfg['num_res_blocks']}.output",
            (channels * cfg["dim_mult"][0], height, width),
            [
                model.decoder.norm_out,
                model.decoder.nonlinearity,
                model.decoder.conv_out,
            ],
        ),
        (
            "encoder.output",
            "encoder.mid_block.resnets.1.output",
            (hidden, latent_h, latent_w),
            [
                model.encoder.norm_out,
                model.encoder.nonlinearity,
                model.encoder.conv_out,
                model.quant_conv,
            ],
        ),
    ]:
        if selected_stage and stage != selected_stage:
            continue
        c, h, w = geo
        for layer in layers:
            layer.cuda()
        x = torch.randn(batch, c, 1, h, w, device="cuda", dtype=torch.bfloat16)

        def forward():
            y = x
            for layer in layers:
                y = layer(y)
            return y.clamp(-1, 1) if stage == "decoder.output" else y

        for _ in range(warmup):
            forward()
        median, p95 = time_gpu(forward, iters)
        sweep.append(dict(stage=stage, median_us=median, p95_us=p95))
        if fixture is not None:
            output_role = {"decoder.output": "sample", "encoder.output": "moments"}.get(
                stage, stage + ".output"
            )
            save_fixture(fixture, stage, {role: x}, {output_role: forward()})
    if selected_stage and not sweep:
        raise ValueError(f"unknown VAE stage {selected_stage}")
    return dict(
        baseline="diffusers-layer",
        diffusers=diffusers.__version__,
        torch=torch.__version__,
        arch=cfg["_class_name"],
        dtype="bf16",
        device=torch.cuda.get_device_name(),
        batch=batch,
        width=width,
        height=height,
        warmup=warmup,
        iters=iters,
        sweep=sweep,
    )


def profile_prompt_upsampler(directory, prompt, batch, warmup, iters, time_gpu, fixture=None,
                           reference_image=None, boxes=None):
    from PIL import Image
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from diffusers.modular_pipelines.flux3.prompt_upsampler import prepare_reference, upsample_prompt

    if batch != 1:
        raise ValueError("publisher prompt upsampling accepts one request")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        directory, dtype=torch.bfloat16, local_files_only=True
    ).eval().cuda()
    processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
    refs = []
    for path in reference_image or ():
        with Image.open(path) as image:
            refs.append(prepare_reference(image, len(reference_image)))

    def run(upsampler):
        return upsample_prompt(upsampler, processor, prompt, images=refs, boxes=boxes)

    for _ in range(warmup):
        run(model)
    median, p95 = time_gpu(lambda: run(model), iters)
    report = {"baseline": "publisher-prompt-upsampler", "dtype": "bf16", "references": len(refs),
              "warmup": warmup, "iters": iters,
              "sweep": [{"stage": "prompt_upsampler", "median_us": median, "p95_us": p95}]}
    if fixture:
        class Capture:
            device = model.device

            def generate(self, **inputs):
                pixels = inputs.get("pixel_values")
                if pixels is None:
                    ids = model.generate(**inputs)
                else:
                    visual = model.model.visual
                    merged = []
                    hook = visual.merger.register_forward_hook(
                        lambda _module, _args, output: merged.append(output.detach())
                    )
                    try:
                        ids = model.generate(**inputs)
                    finally:
                        hook.remove()
                    if len(merged) != 1:
                        raise ValueError(f"expected one batched vision merger, got {len(merged)}")
                    pixels = pixels.to(visual.dtype)
                    save_fixture(fixture, "prompt_upsampler", {"pixel_values": pixels},
                                 {"image_embeds": merged[0]})
                    (fixture / "prompt_upsampler" / "vision.json").write_text(json.dumps({
                        "image_grid_thw": inputs["image_grid_thw"].tolist(),
                        "pixel_values_shape": list(pixels.shape),
                        "image_embeds_shape": list(merged[0].shape),
                    }, indent=2))
                n = inputs["input_ids"].shape[1]
                self.input_ids = ids[0, :n].tolist()
                self.output_ids = ids[0, n:].tolist()
                return ids

        capture = Capture()
        caption = run(capture)
        stage = fixture / "prompt_upsampler"
        stage.mkdir(parents=True, exist_ok=True)
        (stage / "reference.json").write_text(json.dumps(
            dict(request=prompt, caption=caption, input_ids=capture.input_ids, output_ids=capture.output_ids),
            ensure_ascii=False, indent=2))
        report.update(prompt_tokens=len(capture.input_ids), generated_tokens=len(capture.output_ids))
    return report


def trajectory_noise(shape, seed, path):
    if path is None:
        noise = torch.randn(shape, dtype=torch.float32, generator=torch.Generator(device="cpu").manual_seed(seed))
    else:
        import math
        if path.stat().st_size != 4 * math.prod(shape):
            raise ValueError("packed initial noise does not match the requested geometry")
        noise = torch.from_file(str(path), size=math.prod(shape), dtype=torch.float32)
        if len(shape) == 4:
            n, c, h, w = shape
            noise = noise.reshape(n, h, w, c).permute(0, 3, 1, 2).contiguous()
        else:
            noise = noise.reshape(shape)
    return noise.to(device="cuda", dtype=torch.bfloat16)


def profile_flow_map(directory, prompt, text_rows, image_rows, ref_rows, batch, warmup,
                     iters, time_gpu, fixture, steps, target_size=None, reference_images=None, compile_blocks=False, seed=0, initial_noise=None):
    from math import isqrt
    import diffusers
    from diffusers import AutoencoderKLFlux2, Flux3Transformer2DModel
    from diffusers.modular_pipelines.flux3.modular_blocks_flux3_distilled import Flux3DistilledAutoBlocks
    from diffusers.modular_pipelines.flux3.modular_pipeline import Flux3DistilledModularPipeline
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    grid = isqrt(image_rows)
    width, height = target_size or (grid * 16, grid * 16)
    if batch != 1 or min(width, height) <= 0 or width % 16 or height % 16 or width * height // 256 != image_rows:
        raise ValueError("flow-map target dimensions must match the target token count, with one sample")
    root = directory.parent
    blocks = Flux3DistilledAutoBlocks()
    blocks.sub_blocks.pop("prompt_upsampler")
    pipe = Flux3DistilledModularPipeline(blocks=blocks)
    dtype = torch.bfloat16
    vae = AutoencoderKLFlux2.from_pretrained(root / "vae", torch_dtype=dtype, local_files_only=True)
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        root / "text_encoder", dtype=dtype, attn_implementation="sdpa", local_files_only=True
    )
    transformer = Flux3Transformer2DModel.from_pretrained(directory, torch_dtype=dtype, local_files_only=True)
    processor = Qwen3VLProcessor.from_pretrained(root / "text_encoder", local_files_only=True)
    pipe.update_components(text_encoder=encoder.eval().cuda(), tokenizer=processor,
                           transformer=transformer.eval().cuda(), vae=vae.eval().cuda())
    if compile_blocks:
        transformer.compile_repeated_blocks(dynamic=False)
    pipe.set_progress_bar_config(disable=True)
    noise = trajectory_noise((1, transformer.config.in_channels, height // 16, width // 16), seed, initial_noise)

    conditions = {}
    references = []
    if reference_images:
        from PIL import Image
        for path in reference_images:
            with Image.open(path) as source:
                references.append(source.convert("RGB"))
        conditions["image"] = references
        mode = "fill" if len(references) == 1 else "crop"
        shapes = [pipe.image_processor.preprocess(img, resize_mode=mode)[0].shape for img in references]
        if sum(shape[-2] * shape[-1] // 256 for shape in shapes) != ref_rows:
            raise ValueError("publisher reference preprocessing does not match the requested token count")
    if bool(ref_rows) != bool(references):
        raise ValueError("flow-map reference rows require reference image inputs")

    def run():
        return pipe(prompt=prompt, **conditions, latents=noise.clone(), height=height, width=width,
                    num_inference_steps=steps, output_type="pil", output=["images", "latents", "prompt_embeds"])

    for _ in range(warmup):
        run()
    median, p95 = time_gpu(run, iters)
    final = run()
    if final["prompt_embeds"].shape[1] != text_rows:
        raise ValueError(f"expected {text_rows} prompt rows, got {final['prompt_embeds'].shape[1]}")
    save_fixture(fixture, "flow_map", {"noise": noise.flatten(2).transpose(1, 2)},
                 {"latents": final["latents"].flatten(2).transpose(1, 2), "prompt_embeds": final["prompt_embeds"]})
    sweep = [dict(stage="flow_map", vae_dtype="bfloat16", median_us=median, p95_us=p95,
                  precision=trajectory_precision(encoder, transformer, vae, noise))]
    if fixture:
        stage = fixture / "flow_map"
        final["images"][0].save(stage / "diffusers.png")
        for index, reference in enumerate(references, 1):
            reference.save(stage / ("reference.png" if index == 1 else f"reference-{index}.png"))
        publisher_dtype = json.loads((root / "config.json").read_text())["vae"]["dtype"]
        if publisher_dtype == "float32":
            publisher_vae = AutoencoderKLFlux2.from_pretrained(
                root / "vae", torch_dtype=torch.float32, local_files_only=True
            ).eval().cuda()
            pipe.update_components(vae=publisher_vae)
            if compile_blocks and references:
                for _ in range(warmup):
                    run()
                median, p95 = time_gpu(run, iters)
                sweep.append(dict(stage="flow_map_publisher_vae", vae_dtype=publisher_dtype,
                                  precision=trajectory_precision(encoder, transformer, publisher_vae, noise),
                                  median_us=median, p95_us=p95))
            publisher = run()
            publisher["images"][0].save(stage / "diffusers-publisher-vae.png")
            save_fixture(fixture, "flow_map", {}, {
                "publisher_vae.latents": publisher["latents"].flatten(2).transpose(1, 2)
            })
        (stage / "prompt.json").write_text(json.dumps(dict(prompt=prompt, steps=steps)))
    return dict(baseline="diffusers-flow-map", diffusers=diffusers.__version__,
                torch=torch.__version__, dtype="bf16", warmup=warmup, iters=iters,
                sampling_steps=steps, prompt_rows=text_rows, height=height, width=width,
                sweep=sweep)


def profile_cached_flow(directory, prompt, text_rows, image_rows, ref_rows, batch, warmup,
                        iters, time_gpu, fixture, steps, negative_prompt=None, guidance_scale=1.0, target_size=None, reference_images=None, compile_blocks=False, seed=0, initial_noise=None):
    from math import isqrt
    import diffusers
    import numpy as np
    from diffusers import QwenImage21Pipeline

    grid = isqrt(image_rows)
    width, height = target_size or (grid * 16, grid * 16)
    if width <= 0 or height <= 0 or width % 32 or height % 32 or (width // 16) * (height // 16) != image_rows:
        raise ValueError("Turbo target size must match the image token count and both dimensions must be multiples of 32")
    if bool(ref_rows) != bool(reference_images) or batch != 1:
        raise ValueError("Turbo pixel comparison requires one request and reference rows matching its images")
    options = {}
    if reference_images:
        from PIL import Image
        options["image"] = [Image.open(path).convert("RGBA") for path in reference_images]
        options["output_resolution"] = round((width * height) ** 0.5)
    pipe = QwenImage21Pipeline.from_pretrained(
        directory.parent, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    if compile_blocks:
        pipe.transformer.compile_repeated_blocks(dynamic=False)
    pipe.set_progress_bar_config(disable=True)
    publisher_sigmas = pipe.config.sample_sigmas
    sigmas = (publisher_sigmas if publisher_sigmas and len(publisher_sigmas) == steps
              else np.linspace(1, 1 / steps, steps).tolist())
    noise = trajectory_noise((1, image_rows, pipe.transformer.config.in_channels), seed, initial_noise)

    def run(**extra):
        return pipe(prompt=prompt, negative_prompt=negative_prompt, true_cfg_scale=guidance_scale,
                    latents=noise.clone(), height=height, width=width, sigmas=sigmas, use_kv_cache=True, output_type="pil", **options, **extra).images[0]

    for _ in range(warmup):
        run()
    median, p95 = time_gpu(run, iters)
    captured = {}

    def collect(_pipe, step, _t, tensors):
        if step + 1 == steps:
            captured.update(tensors)
        return {}

    hooks = []
    conditions = []
    if reference_images and fixture:
        def capture_vision(_module, args, kwargs, result):
            pixels = args[0] if args else kwargs["hidden_states"]
            outputs = {"image_embeds": result.pooler_output}
            outputs.update({f"deepstack.{i}": x for i, x in enumerate(result.deepstack_features)})
            save_fixture(fixture, "vision", {"pixel_values": pixels}, outputs)

        def capture_condition(_module, _args, kwargs):
            if kwargs.get("kv_cache_mode") != "extract":
                return
            lexical = ~kwargs["img_mask"][0, :kwargs["encoder_hidden_states"].shape[1]]
            actual_refs = kwargs["hidden_states"].shape[1] - image_rows
            if actual_refs != ref_rows:
                raise ValueError(f"expected {ref_rows} reference tokens, got {actual_refs}")
            name = "positive" if not conditions else "negative"
            conditions.append((lexical, kwargs["encoder_hidden_states"][:, lexical]))
            save_fixture(fixture, f"conditioning/{name}", {}, {
                "all_hidden_states": kwargs["encoder_hidden_states"],
                "text_hidden_states": conditions[-1][1],
                "image_mask": kwargs["img_mask"],
                "reference_latents": kwargs["hidden_states"][:, :ref_rows],
            })

        hooks.append(pipe.text_encoder.model.visual.register_forward_hook(capture_vision, with_kwargs=True))
        hooks.append(pipe.transformer.register_forward_pre_hook(capture_condition, with_kwargs=True))
    try:
        pixels = run(callback_on_step_end=collect, callback_on_step_end_tensor_inputs=["latents", "prompt_embeds"])
    finally:
        for hook in hooks:
            hook.remove()
    embeddings = conditions[0][1] if conditions else captured["prompt_embeds"]
    if (not reference_images or conditions) and embeddings.shape[1] != text_rows:
        raise ValueError(f"expected {text_rows} prompt rows, got {embeddings.shape[1]}")
    save_fixture(fixture, "cached_flow", {"noise": noise},
                 {"latents": captured["latents"], "prompt_embeds": embeddings})
    if fixture:
        stage = fixture / "cached_flow"
        for index, image in enumerate(options.get("image", []), start=1):
            image.save(stage / ("reference.png" if index == 1 else f"reference-{index}.png"))
        pixels.save(stage / "diffusers.png")
        (stage / "prompt.json").write_text(json.dumps(dict(prompt=prompt, steps=steps, sigmas=sigmas,
            negative_prompt=negative_prompt, true_cfg_scale=guidance_scale)))
    return dict(baseline="diffusers-cached-flow", diffusers=diffusers.__version__, torch=torch.__version__,
                dtype="bf16", warmup=warmup, iters=iters, sampling_steps=steps, prompt_rows=text_rows,
                height=height, width=width,
                sweep=[dict(stage="cached_flow", median_us=median, p95_us=p95,
                            precision=trajectory_precision(pipe.text_encoder, pipe.transformer, pipe.vae, noise))])


def profile_single_stream_denoiser(directory, cfg, text_rows, image_rows, ref_rows, batch, warmup, iters, time_gpu, fixture, cached):
    from math import isqrt
    import diffusers

    if cached and cfg["_class_name"] != "QwenImage21Transformer2DModel":
        raise ValueError("prefix reuse requires a Qwen Image 2.1 transformer")
    if batch != 1:
        raise ValueError("the whole-transformer fixture requires a shared batch-one layout")
    name = cfg["_class_name"]
    model = getattr(diffusers, name).from_pretrained(directory, local_files_only=True, torch_dtype=torch.bfloat16).to("cuda").eval()
    torch.manual_seed(0)
    def rand(rows, width):
        return torch.randn(1, rows, width, device="cuda", dtype=torch.bfloat16)
    def grid(rows):
        height = isqrt(rows)
        while rows % height:
            height -= 1
        return (1, height, rows // height)

    t = torch.full((1,), .5, device="cuda", dtype=torch.bfloat16)
    x = rand(image_rows, cfg["in_channels"])
    inputs = {}
    if name == "Flux3Transformer2DModel":
        def ids(rows, frame):
            _, h, w = grid(rows)
            positions = torch.zeros(rows, 4, device="cuda", dtype=torch.float32)
            positions[:, 0] = frame
            positions[:, 1] = torch.arange(h,device="cuda").repeat_interleave(w)
            positions[:, 2] = torch.arange(w,device="cuda").repeat(h)
            return positions

        text = rand(text_rows, cfg["joint_attention_dim"])
        ref = rand(ref_rows, cfg["cond_in_channels"]) if ref_rows else None
        txt_ids = torch.zeros(text_rows,4,device="cuda")
        txt_ids[:,3] = torch.arange(text_rows,device="cuda")
        img_ids = ids(image_rows, 0)
        ref_ids = ids(ref_rows, 1) if ref_rows else None
        target_t = t / 2
        def run():
            return model(x, text, t, img_ids, txt_ids, ref, ref_ids, target_timestep=target_t, return_dict=False)[0]
        if fixture is not None:
            inputs.update(hidden_states=x,encoder_hidden_states=text,
                timestep_proj=model.time_proj(torch.cat([t*1000, torch.zeros_like(t)])).to(x.dtype),
                target_timestep_proj=model.time_proj(target_t*1000).to(x.dtype))
            for mode, coords in (("image",img_ids),("txt",txt_ids),("image_cond",ref_ids)):
                if coords is not None:
                    cos, sin = model.pos_embed(coords)
                    inputs[mode+"_rotary_emb"] = torch.stack([cos[...,::2],sin[...,::2]],-1)
            if ref is not None:
                inputs["image_cond_hidden_states"] = ref
    else:
        if image_rows % 4 or ref_rows % 4:
            raise ValueError("Turbo image rows must cover complete 2x2 slots")
        shapes = ([grid(ref_rows)] if ref_rows else []) + [grid(image_rows)]
        x = torch.cat([rand(ref_rows, cfg["in_channels"]),x],1)
        text = rand(text_rows+ref_rows//4,cfg["context_in_dim"])
        img_mask = torch.arange(text_rows+(ref_rows+image_rows)//4,device="cuda")[None,:] >= text_rows
        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache
        cache = QwenImage21KVCache(len(model.transformer_blocks))
        if cached:
            model(x, text, t, [shapes], img_mask, kv_cache=cache, kv_cache_mode="extract", return_dict=False)
            x = torch.cat([x[:, :ref_rows], rand(image_rows, cfg["in_channels"])], dim=1)
            t = t / 2

        def run():
            output = model(x, text, t, [shapes], img_mask, kv_cache=cache,
                           kv_cache_mode="cached" if cached else "extract", return_dict=False)[0]
            return output[:, -image_rows:]
        if fixture is not None:
            total=text_rows+ref_rows+image_rows
            prefix=text_rows+ref_rows
            bias=torch.zeros(total,total,device="cuda")
            bias[:text_rows,text_rows:]=-torch.inf
            bias[:text_rows,:text_rows]=torch.full((text_rows,text_rows),-torch.inf,device="cuda").triu(1)
            bias[text_rows:prefix,prefix:]=-torch.inf
            expanded=torch.arange(total,device="cuda")>=text_rows
            inputs.update(hidden_states=x,encoder_hidden_states=text[:,:text_rows],block_attention_bias=bias,
                rotary_emb=torch.view_as_real(model.pos_embed(shapes, expanded,device=x.device)))
            def time_input(_m,args):
                inputs["timestep_proj"]=args[0]
            hook=model.time_text_embed.timestep_embedder.register_forward_pre_hook(time_input)
            try:
                run()
            finally:
                hook.remove()
            if cached:
                inputs["hidden_states"] = x[:, -image_rows:]
                inputs["rotary_emb"] = inputs["rotary_emb"][-image_rows:]
                del inputs["encoder_hidden_states"], inputs["block_attention_bias"]
                for layer in range(len(model.transformer_blocks)):
                    inputs[f"prefix_kv.{layer}"] = torch.stack(cache.get_layer(layer).get(), dim=2)
            root = fixture / ("cached" if cached else "denoiser")
            root.mkdir(parents=True, exist_ok=True)
            torch.arange(image_rows if cached else total, dtype=torch.int32).numpy().tofile(
                root / "input.joint_row_indices.u32"
            )
    for _ in range(warmup):
        run()
    median,p95=time_gpu(run,iters)
    if fixture is not None:
        save_fixture(fixture, "cached" if cached else "denoiser", inputs, {"sample":run()})
    return dict(baseline="diffusers-denoiser",diffusers=diffusers.__version__,torch=torch.__version__,arch=name,
        dtype="bf16",device=torch.cuda.get_device_name(),batch=batch,text_rows=text_rows,image_rows=image_rows,ref_rows=ref_rows,
        warmup=warmup,iters=iters,sweep=[dict(stage="cached" if cached else "denoiser",median_us=median,p95_us=p95,
                                             precision=component_precision(transformer=model))])


def profile_edit_pixels(directory, reference_image, prompt, negative, guidance, image_rows, ref_rows,
                        batch, warmup, iters, time_gpu, fixture, steps, target_size=None, compile_blocks=False, seed=0, initial_noise=None, row_e4m3=False):
    import diffusers
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions
    from diffusers import QwenImageEditPlusPipeline
    from PIL import Image

    raw_paths = [reference_image] if isinstance(reference_image, (str, Path)) else reference_image
    references = []
    for path in raw_paths:
        with Image.open(path) as source:
            references.append(source.convert("RGB"))
    if not references or batch != 1:
        raise ValueError("edit inference needs ordered references and batch one")
    sizes = [calculate_dimensions(1024**2, image.width / image.height) for image in references]
    width, height = target_size or sizes[-1]
    if min(width, height) <= 0 or width % 16 or height % 16 or width * height // 256 != image_rows:
        raise ValueError("edit target size disagrees with the packed target rows")
    if sum(w * h // 256 for w, h in sizes) != ref_rows:
        raise ValueError("reference rows disagree with the publisher-sized reference images")
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        directory.parent, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    if steps == 1:
        pipe.scheduler.register_to_config(shift_terminal=None)
    mixed_policy = None
    if row_e4m3:
        if not compile_blocks or (image_rows + ref_rows) % 16:
            raise ValueError("row-scaled E4M3 requires compiled Edit blocks and 16-aligned total image rows")
        from .image_edit_fp8 import pack_image_projections
        mixed_policy = pack_image_projections(pipe.transformer)
    if compile_blocks:
        pipe.transformer.compile_repeated_blocks(dynamic=False)
    pipe.set_progress_bar_config(disable=True)
    noise = trajectory_noise((1, image_rows, pipe.transformer.config.in_channels), seed, initial_noise)
    negative = " " if negative is None else negative
    guidance = 4.0 if guidance is None else guidance

    def run(**extra):
        return pipe(image=references, prompt=prompt, negative_prompt=negative, true_cfg_scale=guidance,
                    height=height, width=width, num_inference_steps=steps,
                    latents=noise.clone(), output_type="pil", **extra).images[0]

    for _ in range(warmup):
        run()
    median, p95 = time_gpu(run, iters)
    captured = {}

    def collect(_pipe, step, _time, tensors):
        if step + 1 == steps:
            captured["latents"] = tensors["latents"]
        return {}

    conditioning = []
    def observe_conditioning(_module, _args, kwargs):
        if len(conditioning) >= (2 if guidance > 1 else 1):
            return
        mask = kwargs.get("encoder_hidden_states_mask")
        rows = kwargs["encoder_hidden_states"].shape[1]
        name = "negative_encoder_hidden_states" if conditioning else "encoder_hidden_states"
        inputs = {name: kwargs["encoder_hidden_states"]}
        if not conditioning:
            inputs["hidden_states"] = kwargs["hidden_states"]
        save_fixture(fixture, "edit_conditioning", inputs, {})
        conditioning.append(dict(text_rows=rows, valid_rows=int(mask.sum()) if mask is not None else rows,
                                 image_shapes=kwargs["img_shapes"][0]))

    hook = pipe.transformer.register_forward_pre_hook(observe_conditioning, with_kwargs=True) if fixture else None
    try:
        pixels = run(callback_on_step_end=collect)
    finally:
        if hook is not None:
            hook.remove()
    save_fixture(fixture, "edit_pixels", {"noise": noise}, captured)
    if fixture:
        stage = fixture / "edit_pixels"
        pixels.save(stage / "diffusers.png")
        (stage / "conditioning.json").write_text(json.dumps(conditioning))
        for index, image in enumerate(references, 1):
            image.save(stage / ("reference.png" if index == 1 else f"reference-{index}.png"))
        (stage / "prompt.json").write_text(json.dumps(dict(prompt=prompt, negative_prompt=negative,
                                                            true_cfg_scale=guidance, steps=steps)))
    precision = trajectory_precision(pipe.text_encoder, pipe.transformer, pipe.vae, noise)
    if mixed_policy:
        precision["transformer_projection_policy"] = mixed_policy
    return dict(baseline="diffusers-edit-plus", diffusers=diffusers.__version__, torch=torch.__version__,
                dtype="mixed-e4m3-bf16" if mixed_policy else "bf16", warmup=warmup, iters=iters, sampling_steps=steps,
                height=height, width=width, sweep=[dict(stage="edit_pixels", median_us=median, p95_us=p95,
                                                       precision=precision)])


def profile_denoiser(directory, text_rows, image_rows, ref_rows, batch, warmup, iters, time_gpu, fixture=None, sampling_steps=None, edit_stages=None, cached=False, prompt=None, negative_prompt=None, guidance_scale=None, reference_image=None, target_size=None, compile_blocks=False, seed=0, initial_noise=None, row_e4m3=False):
    from math import isqrt
    import diffusers
    from diffusers import QwenImageTransformer2DModel

    trajectory = {}
    cfg = json.loads((directory / "config.json").read_text())
    if row_e4m3 and (cfg.get("_class_name") != "QwenImageTransformer2DModel"
                      or reference_image is None or not sampling_steps or not compile_blocks):
        raise ValueError("row-scaled E4M3 requires a compiled Qwen Edit trajectory with raw reference images")
    if target_size is not None and reference_image is None and cfg.get("_class_name") not in ("Flux3Transformer2DModel", "QwenImage21Transformer2DModel"):
        raise ValueError("explicit target dimensions require an image sampling trajectory")
    if cfg.get("_class_name") == "Flux3Transformer2DModel" and sampling_steps and not edit_stages:
        if negative_prompt is not None or guidance_scale is not None:
            raise ValueError("Klein flow-map does not use negative prompts or a CFG scale")
        return profile_flow_map(directory, prompt, text_rows, image_rows, ref_rows, batch,
                                warmup, iters, time_gpu, fixture, sampling_steps, target_size=target_size, reference_images=reference_image, compile_blocks=compile_blocks, seed=seed, initial_noise=initial_noise)
    if cfg.get("_class_name") == "QwenImage21Transformer2DModel" and sampling_steps and not edit_stages:
        return profile_cached_flow(directory, prompt, text_rows, image_rows, ref_rows, batch,
                                   warmup, iters, time_gpu, fixture, sampling_steps, negative_prompt,
                                   1.0 if guidance_scale is None else guidance_scale, target_size=target_size, reference_images=reference_image, compile_blocks=compile_blocks, seed=seed, initial_noise=initial_noise)
    if reference_image is not None:
        if cfg["_class_name"] != "QwenImageTransformer2DModel" or not sampling_steps:
            raise ValueError("a raw edit reference requires a Qwen Edit sampling trajectory")
        return profile_edit_pixels(directory, reference_image, prompt, negative_prompt, guidance_scale,
                                   image_rows, ref_rows, batch, warmup, iters, time_gpu, fixture, sampling_steps, target_size, compile_blocks=compile_blocks, seed=seed, initial_noise=initial_noise, row_e4m3=row_e4m3)
    if initial_noise is not None:
        raise ValueError("supplied initial noise requires a complete sampling pipeline")
    if compile_blocks:
        raise ValueError("compiled blocks require a supported full sampling pipeline")
    if (negative_prompt is not None or guidance_scale is not None) and (
        cfg.get("_class_name") != "QwenImage21Transformer2DModel" or not sampling_steps or edit_stages
    ):
        raise ValueError("negative prompt and guidance scale require a Turbo trajectory")
    if cfg.get("_class_name") in ("Flux3Transformer2DModel","QwenImage21Transformer2DModel"):
        if sampling_steps is not None or edit_stages:
            raise ValueError("the Edit-2511 trajectory driver requires an Edit-2511 checkpoint")
        return profile_single_stream_denoiser(directory,cfg,text_rows,image_rows,ref_rows,batch,warmup,iters,time_gpu,fixture,cached)
    if cached:
        raise ValueError("prefix reuse requires a Qwen Image 2.1 transformer")
    if cfg.get("_class_name") != "QwenImageTransformer2DModel":
        raise ValueError("unsupported image transformer")

    def frame(rows):
        height = isqrt(rows)
        while rows % height:
            height -= 1
        return (1, height, rows // height)

    model = QwenImageTransformer2DModel.from_pretrained(
        directory, local_files_only=True, torch_dtype=torch.bfloat16
    ).to("cuda").eval()
    torch.manual_seed(seed)
    shapes = [frame(image_rows)] + ([frame(ref_rows)] if ref_rows else [])
    image = torch.randn(batch, image_rows + ref_rows, cfg["in_channels"], device="cuda", dtype=torch.bfloat16)
    text = torch.randn(batch, text_rows, cfg["joint_attention_dim"], device="cuda", dtype=torch.bfloat16)
    negative = None
    if edit_stages:
        import numpy as np
        from diffusers import QwenImageEditPlusPipeline
        if batch != 1 or ref_rows == 0 or len(shapes) != 2:
            raise ValueError("the edit stage fixture requires a single reference and target")
        def tensor(path, shape):
            return torch.from_numpy(np.fromfile(path, dtype="<f4").reshape(shape)).to(device="cuda", dtype=torch.bfloat16)
        text = tensor(edit_stages[0], text.shape)
        negative = tensor(edit_stages[1], text.shape)
        _, ph, pw = shapes[1]
        vae = json.loads((directory.parent / "vae" / "config.json").read_text())
        channels = vae["z_dim"]
        moments = tensor(edit_stages[2], (1, 2*channels, 1, 2*ph, 2*pw))
        mean = torch.tensor(vae["latents_mean"], device=image.device, dtype=image.dtype).view(1,-1,1,1,1)
        std = torch.tensor(vae["latents_std"], device=image.device, dtype=image.dtype).view_as(mean)
        ref = (moments[:, :channels] - mean) / std
        image[:,image_rows:] = QwenImageEditPlusPipeline._pack_latents(ref, 1, channels, 2*ph, 2*pw)
    timestep = torch.full((batch,), 0.5, device="cuda", dtype=torch.bfloat16)

    def run():
        return model(
            hidden_states=image, encoder_hidden_states=text, timestep=timestep,
            img_shapes=[shapes] * batch, return_dict=False,
        )[0]

    for _ in range(warmup):
        run()
    median, p95 = time_gpu(run, iters)
    if fixture is not None:
        inputs = {"hidden_states": image, "encoder_hidden_states": text}

        def projection(_module, args):
            inputs["timestep_proj"] = args[0]

        def phases(_module, _args, result):
            for name, phase in zip(("image_rotary_emb", "text_rotary_emb"), result, strict=True):
                inputs[name] = torch.view_as_real(phase).reshape(1, -1, phase.size(-1), 2).expand(batch, -1, -1, -1)

        with (
            model.time_text_embed.timestep_embedder.register_forward_pre_hook(projection),
            model.pos_embed.register_forward_hook(phases),
        ):
            output = run()
        save_fixture(fixture, "denoiser", inputs, {"sample": output})
        if sampling_steps:
            import numpy as np
            from diffusers import FlowMatchEulerDiscreteScheduler
            from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_shift
            if batch != 1 or not cfg.get("zero_cond_t"):
                raise ValueError("the edit trajectory fixture needs one zero-reference-timestep sample")
            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(directory.parent / "scheduler", local_files_only=True)
            # Diffusers divides by zero when stretching a singleton schedule to a terminal shift.
            if sampling_steps == 1 and scheduler.config.shift_terminal is not None:
                scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler.config, shift_terminal=None)
            params = scheduler.config
            mu = calculate_shift(image_rows, params.base_image_seq_len, params.max_image_seq_len, params.base_shift, params.max_shift)
            scheduler.set_timesteps(sigmas=np.linspace(1, 1/sampling_steps, sampling_steps), mu=mu, device="cuda")
            latents = image[:, :image_rows].clone()
            if negative is None:
                negative = torch.randn_like(text)
            scale = 4.0
            import time
            torch.cuda.synchronize()
            start = time.perf_counter()
            for step in scheduler.timesteps:
                work = torch.cat([latents, image[:, image_rows:]], dim=1)
                def predict(condition):
                    return model(hidden_states=work, encoder_hidden_states=condition, timestep=step.expand(batch).to(work.dtype) / 1000,
                                 img_shapes=[shapes], return_dict=False)[0][:, :image_rows]
                pos, neg = predict(text), predict(negative)
                guided = neg + scale * (pos - neg)
                guided = guided * (pos.norm(dim=-1, keepdim=True) / guided.norm(dim=-1, keepdim=True))
                latents = scheduler.step(guided, step, latents, return_dict=False)[0]
            torch.cuda.synchronize()
            trajectory = {"sampling_steps": sampling_steps, "flow_sampling_ms": (time.perf_counter()-start)*1000}
            flow_inputs = {k: v for k, v in inputs.items() if k != "timestep_proj"}
            flow_inputs["negative_encoder_hidden_states"] = negative
            from diffusers import AutoencoderKLQwenImage, QwenImageEditPlusPipeline
            vae = json.loads((directory.parent / "vae" / "config.json").read_text())
            _, ph, pw = shapes[0]
            raw = QwenImageEditPlusPipeline._unpack_latents(latents, ph*16, pw*16, 8)
            mean = torch.tensor(vae["latents_mean"], device=raw.device, dtype=raw.dtype).view(1,-1,1,1,1)
            inv_std = 1.0 / torch.tensor(vae["latents_std"], device=raw.device, dtype=raw.dtype).view_as(mean)
            raw = raw / inv_std + mean
            decoder = AutoencoderKLQwenImage.from_pretrained(directory.parent / "vae", torch_dtype=raw.dtype, local_files_only=True).to(raw.device).eval()
            pixels = decoder.decode(raw, return_dict=False)[0]
            save_fixture(fixture, "trajectory", flow_inputs, {"latents": latents, "vae_input": raw, "decoded": pixels})
            (fixture / "trajectory" / "trajectory.json").write_text(json.dumps(dict(
                steps=sampling_steps, target_rows=image_rows, text_rows=text_rows, grids=[list(shape[1:]) for shape in shapes],
                axes=cfg["axes_dims_rope"], theta=model.pos_embed.theta, guidance=scale, scheduler=dict(params),
                latents_mean=vae["latents_mean"], latents_std=vae["latents_std"])))
    return dict(
        **trajectory, baseline="diffusers-denoiser", diffusers=diffusers.__version__, torch=torch.__version__,
        arch=cfg["_class_name"], dtype="bf16", device=torch.cuda.get_device_name(), batch=batch,
        text_rows=text_rows, image_rows=image_rows, ref_rows=ref_rows, warmup=warmup, iters=iters,
        sweep=[dict(stage="denoiser", median_us=median, p95_us=p95, precision=component_precision(transformer=model))],
    )


def profile(
    directory,
    text_rows,
    image_rows,
    ref_rows,
    batch,
    warmup,
    iters,
    time_gpu,
    fixture=None,
    active_prefix=None,
    compile_blocks=False,
    block_precision="bf16",
):
    import diffusers
    from diffusers.models.transformers.transformer_flux3 import (
        Flux3ModeTransformerBlock,
        Flux3SingleTransformerBlock,
    )
    from diffusers.models.transformers.transformer_qwenimage import (
        QwenImageTransformerBlock,
    )
    from diffusers.models.transformers.transformer_qwenimage21 import (
        QwenImage21TransformerBlock,
        QwenImage21KVLayerCache,
    )

    cfg = json.loads((directory / "config.json").read_text())
    name = cfg["_class_name"]
    heads, d = cfg["num_attention_heads"], cfg["attention_head_dim"]
    h = heads * d
    geometry = dict(dim=h, num_attention_heads=heads, attention_head_dim=d)
    torch.manual_seed(0)
    if block_precision not in ("bf16", "publisher"):
        raise ValueError(f"unsupported block precision {block_precision}")
    publisher_model = None
    if block_precision == "publisher":
        publisher_model = getattr(diffusers, name).from_pretrained(
            directory, torch_dtype=torch.bfloat16, local_files_only=True,
        )

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    def phases(rows):
        angle = torch.rand(rows, d // 2, device="cuda") * 6.283185307
        return torch.polar(torch.ones_like(angle), angle)

    results = []

    def bench(stage, block, fn):
        for _ in range(warmup):
            fn()
        median, p95 = time_gpu(fn, iters)
        results.append(dict(stage=stage, median_us=median, p95_us=p95,
                            precision=component_precision(transformer_block=block)))

    def save(stage, inputs, outputs):
        save_fixture(fixture, stage, inputs, outputs)

    content = image_rows + ref_rows
    total = content + text_rows
    if active_prefix is not None and name != "QwenImage21Transformer2DModel":
        raise ValueError("active prefix rows require a Turbo cached block")
    if name == "QwenImageTransformer2DModel":
        if cfg.get("zero_cond_t") is not True or not ref_rows:
            raise ValueError(
                "edit checkpoint needs zero_cond_t and positive reference token count"
            )
        block = load_block(
            directory,
            "transformer_blocks.0",
            QwenImageTransformerBlock,
            zero_cond_t=True,
            compile_block=compile_blocks, publisher_model=publisher_model,
            **geometry,
        )
        image, text, time = (
            rand(batch, content, h),
            rand(batch, text_rows, h),
            rand(batch * 2, h),
        )
        select = (
            (torch.arange(content, device="cuda") >= image_rows).int().expand(batch, -1)
        )
        rope = (phases(content), phases(text_rows))

        def forward():
            return block(image, text, None, time, rope, modulate_index=select)

        bench("transformer_blocks.0", block, forward)
        if fixture is not None:
            text_out, image_out = forward()
            temb = torch.nn.functional.silu(time)
            save(
                "transformer_blocks.0",
                {
                    "image_stream.0": image,
                    "text_stream.0": text,
                    "image_time": temb,
                    "text_time": temb[:batch],
                    "image_rotary_emb": torch.view_as_real(rope[0]).expand(
                        batch, -1, -1, -1
                    ),
                    "text_rotary_emb": torch.view_as_real(rope[1]).expand(
                        batch, -1, -1, -1
                    ),
                },
                {"image_stream.1": image_out, "text_stream.1": text_out},
            )
    elif name == "QwenImage21Transformer2DModel":
        block = load_block(
            directory,
            "transformer_blocks.0",
            QwenImage21TransformerBlock,
            mlp_ratio=cfg["mlp_ratio"],
            compile_block=compile_blocks, publisher_model=publisher_model,
            **geometry,
        )
        prefix = text_rows + ref_rows
        x, m, rope = rand(batch, total, h), rand(batch + 1, 4 * h), phases(total)
        target_mask = torch.arange(total, device="cuda") >= prefix
        segments = [(0, text_rows, True)]
        if ref_rows:
            segments.append((text_rows, prefix, False))
        cache = QwenImage21KVLayerCache()

        def prefill():
            return block(
                x,
                m,
                rope,
                target_token_mask=target_mask,
                layer_cache=cache,
                kv_cache_mode="extract",
                cache_write_slice=slice(0, prefix),
                segments=segments,
            )

        bench("transformer_blocks.0/extract", block, prefill)
        if fixture is not None:
            selected = torch.where(
                target_mask[None, :, None], m[:-1, None], m[-1:, None]
            )
            scale1, gate1, scale2, gate2 = selected.chunk(4, dim=-1)
            bias = torch.zeros(total, total, device=x.device)
            for start, end, is_text in segments:
                bias[start:end, end:] = -torch.inf
                if is_text:
                    bias[start:end, start:end] = torch.full(
                        (end - start, end - start), -torch.inf, device=x.device
                    ).triu(1)
            full_out = prefill()
            prefix_kv = torch.stack(cache.get(), dim=2)
            save(
                "transformer_blocks.0",
                {
                    "joint.stream.0": x,
                    "attention.scale": 1 + scale1,
                    "attention.gate": gate1.tanh(),
                    "mlp.scale": 1 + scale2,
                    "mlp.gate": gate2.tanh(),
                    "block_attention_bias": bias.expand(batch, -1, -1),
                    "rotary_emb": torch.view_as_real(rope).expand(batch, -1, -1, -1),
                },
                {"joint.stream.1": full_out, "prefix_kv": prefix_kv},
            )
        next_x = rand(batch, image_rows, h)
        next_m = torch.cat([rand(batch, h * 4), m[-1:]])

        if active_prefix is not None:
            keys, values = cache.get()
            cache.store(keys[:, :active_prefix], values[:, :active_prefix])

        def cached():
            return block(
                next_x,
                next_m,
                rope[prefix:],
                target_token_mask=target_mask[prefix:],
                layer_cache=cache,
                kv_cache_mode="cached",
            )

        bench("transformer_blocks.0/cached", block, cached)
        if fixture is not None:
            s1, g1, s2, g2 = (
                next_m[:-1, None].expand(-1, image_rows, -1).chunk(4, dim=-1)
            )
            save(
                "transformer_blocks.0/cached",
                {
                    "joint.stream.0": next_x,
                    "attention.scale": 1 + s1,
                    "attention.gate": g1.tanh(),
                    "mlp.scale": 1 + s2,
                    "mlp.gate": g2.tanh(),
                    "prefix_kv": prefix_kv,
                    "rotary_emb": torch.view_as_real(rope[prefix:]).expand(
                        batch, -1, -1, -1
                    ),
                },
                {"joint.stream.1": cached()},
            )
            if active_prefix is not None:
                (fixture / "transformer_blocks.0/cached/input.prefix_rows.u32").write_bytes(
                    active_prefix.to_bytes(4, "little") * batch)
    elif name == "Flux3Transformer2DModel":
        geometry.update(mlp_ratio=cfg["mlp_ratio"], eps=cfg["eps"])
        for mode, rows in [
            ("txt_mode_blocks.0", text_rows),
            ("mode_blocks.image.0", image_rows),
            ("mode_blocks.image_cond.0", ref_rows),
            ("single_transformer_blocks.0", total),
        ]:
            if not rows:
                continue
            joint = mode.startswith("single_transformer")
            block = load_block(
                directory,
                mode,
                Flux3SingleTransformerBlock if joint else Flux3ModeTransformerBlock,
                compile_block=compile_blocks, publisher_model=publisher_model,
                **geometry,
            )
            angle = phases(rows)
            rope = (
                angle.real.repeat_interleave(2, dim=-1),
                angle.imag.repeat_interleave(2, dim=-1),
            )
            x = rand(batch, content if joint else rows, h)
            m = rand(batch, content if joint else 1, h * 3)
            if joint:
                text, tm = rand(batch, text_rows, h), rand(batch, text_rows, h * 3)
                bench(mode, block, lambda: block(x, text, m, tm, rope))
                if fixture is not None:
                    text_out, image_out = block(x, text, m, tm, rope)
                    save(
                        mode,
                        {
                            "joint.stream.0": torch.cat([text, x], 1),
                            "joint.modulation": torch.cat([tm, m], 1),
                            "joint.rotary_emb": torch.view_as_real(angle).expand(
                                batch, -1, -1, -1
                            ),
                        },
                        {"joint.stream.1": torch.cat([text_out, image_out], 1)},
                    )
            else:
                bench(mode, block, lambda: block(x, m, rope))
                if fixture is not None:
                    stream = "txt" if mode.startswith("txt_") else mode.split(".")[1]
                    save(
                        mode,
                        {
                            f"{stream}.stream.0": x,
                            f"{stream}.modulation": m,
                            f"{stream}_rotary_emb": torch.view_as_real(angle).expand(
                                batch, -1, -1, -1
                            ),
                        },
                        {f"{stream}.stream.1": block(x, m, rope)},
                    )
    else:
        raise ValueError(f"unsupported denoiser {name}")
    measured_dtypes = sorted({dtype for row in results for dtype in row["precision"]["parameter_dtypes"]["transformer_block"]})
    return dict(
        baseline="diffusers-layer",
        diffusers=diffusers.__version__,
        torch=torch.__version__,
        arch=name,
        dtype="bf16" if measured_dtypes == ["bfloat16"] else "+".join(measured_dtypes),
        block_precision=block_precision,
        device=torch.cuda.get_device_name(),
        batch=batch,
        text_tokens=text_rows,
        target_tokens=image_rows,
        reference_tokens=ref_rows,
        warmup=warmup,
        iters=iters,
        sweep=results,
    )
