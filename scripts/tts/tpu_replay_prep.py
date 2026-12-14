"""Prepare fixed-shape TTS StableHLO programs and their checkpoint weights."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import shutil
import sys
import tarfile
import tomllib
from tempfile import NamedTemporaryFile


def model_leaves(source, qwen, packed):
    import torch

    if packed:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perf-data/tools"))
        from quantize_fp8 import fp8b11_codes, fp8b11_scale

    keys = set(source.keys())

    def get(name):
        return source.get_tensor(name).to(torch.bfloat16).view(torch.int16).numpy()

    for name in sorted(keys):
        if ".layers." not in name:
            yield lambda name=name: get(name)
    stacks = (["talker.model", "talker.code_predictor.model"] if qwen else
              ["base_lm", "residual_lm", "feat_decoder.estimator.decoder", "feat_encoder.encoder"])
    groups = [["input_layernorm"], ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
              ["self_attn.o_proj"], ["post_attention_layernorm"], ["mlp.gate_proj", "mlp.up_proj"],
              ["mlp.down_proj"], ["self_attn.q_norm"], ["self_attn.k_norm"]]
    def stack(prefix, group, count, field=None):
        result = []
        for i in range(count):
            names = [f"{prefix}.layers.{i}.{name}.weight" for name in group]
            if names[0] not in keys and group[0] in ["self_attn.q_norm", "self_attn.k_norm"]:
                result.append(np.full(128, 0x3f80, dtype=np.int16))
            else:
                parts = [get(k) for k in names]
                layer = parts[0] if len(parts) == 1 else np.concatenate(parts)
                if field:
                    tensor = torch.from_numpy(layer).view(torch.bfloat16)
                    scale = fp8b11_scale(float(tensor.abs().max()))
                    layer = (fp8b11_codes(tensor, scale).view(torch.uint8).numpy() if field == "codes"
                             else np.array([[scale]], dtype=np.float32))
                result.append(layer)
        return np.stack(result)
    for name in stacks:
        count = sum(k.startswith(name + ".layers.") and k.endswith(".input_layernorm.weight")
                    for k in keys)
        for group in groups:
            matrix = group[0] in ("self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj")
            for field in (("codes", "scale") if packed and matrix else (None,)):
                yield lambda name=name, group=group, count=count, field=field: stack(name, group, count, field)
    if qwen:
        for group in ["model.codec_embedding", "lm_head"]:
            yield lambda group=group: np.stack([get(f"talker.code_predictor.{group}.{i}.weight")
                                                 for i in range(15)])


def codec_leaves(checkpoint, qwen):
    import torch
    from safetensors.torch import load_file

    if qwen:
        directory = checkpoint / "speech_tokenizer"
        state = load_file(directory / "model.safetensors")
        cfg = json.loads((directory / "config.json").read_text())["decoder_config"]
        dim = cfg["head_dim"]
        freq = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        # Both nonpersistent buffers occupy leaves in the exported parameter tree.
        for name in ("inv_freq", "original_inv_freq"):
            state["decoder.pre_transformer.rotary_emb." + name] = freq
    else:
        state = torch.load(checkpoint / "audiovae.pth", map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)

    weights = {k: v for k, v in state.items() if k.startswith("decoder.")}
    for key in list(weights):
        if key.endswith(".weight_g"):
            name = key.removesuffix("_g")
            weights[name] = torch._weight_norm(weights.pop(name + "_v"), weights.pop(key), 0)
    return [lambda tensor=weights[k]: tensor.float().numpy() if tensor.is_floating_point()
            else tensor.to(torch.int32).numpy() for k in sorted(weights)]


def prepare_weights(assets, group, checkpoint, expected):
    from safetensors import safe_open

    signature = json.loads((assets / group / f"{group}.json").read_text())
    weights = [a for a in signature["args"] if a["kind"] == "weight"]
    qwen = group.startswith("qwen")
    if "codec" in group:
        leaves = codec_leaves(checkpoint, qwen)
    else:
        source = safe_open(checkpoint / "model.safetensors", framework="pt", device="cpu")
        packed = any(a["dtype"] == "f8e4m3b11fnuz" for a in weights)
        leaves = list(model_leaves(source, qwen, packed))
    header = {}
    size = 0
    for a in weights:
        dtype, elements = {"bf16": ("BF16", 2), "f8e4m3b11fnuz": ("U8", 1), "f32": ("F32", 4), "s32": ("I32", 4)}[a["dtype"]]
        length = int(np.prod(a["shape"], dtype=np.int64)) * elements
        header[a["name"]] = dict(dtype=dtype, shape=a["shape"], data_offsets=[size, size + length])
        size += length
    raw = json.dumps(header, separators=(",",":")).encode()
    raw += b" " * (-len(raw) % 8)
    destination = assets / "weights" / group
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "model.safetensors"
    staged = NamedTemporaryFile(dir=destination, suffix=".part", delete=False)
    temporary = Path(staged.name)
    try:
        with staged as file:
            file.write(len(raw).to_bytes(8, "little"))
            file.write(raw)
            for arg in weights:
                index = int(arg["name"].removeprefix("weight."))
                value = np.ascontiguousarray(leaves[index]())
                if list(value.shape) != arg["shape"]:
                    raise ValueError(f"{arg['name']} has shape {value.shape}")
                _, expected_bytes = DTYPES[arg["dtype"]]
                expected_nbytes = int(np.prod(arg["shape"], dtype=np.int64)) * expected_bytes
                if value.nbytes != expected_nbytes:
                    raise ValueError(
                        f"{arg['name']} has {value.nbytes} bytes, expected {expected_nbytes} ({arg['dtype']})"
                    )
                value.tofile(file)
        with temporary.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"{group} weight digest differs from recipe")
        temporary.replace(target)
        (destination / "config.json").write_text("{}")
    finally:
        temporary.unlink(missing_ok=True)


def prepare(archive, out, checkpoint):
    with (out / "recipe.toml").open("rb") as file:
        recipe = tomllib.load(file)
    source = recipe["replay"]
    programs = recipe["emit"]["programs"]
    assets = out / "assets"
    with archive.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != source["sha256"]:
            raise ValueError("TTS replay archive SHA-256 differs from recipe")
        file.seek(0)
        with tarfile.open(fileobj=file, mode="r:gz") as tar:
            def copy(name):
                member = tar.getmember(name)
                if not member.isfile():
                    raise ValueError(f"expected a regular replay source file: {name}")
                path = assets / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst)

            for name in programs:
                for suffix in ("mlir", "json"):
                    copy(f"{name}/{name}.{suffix}")

    for group in dict.fromkeys(programs.values()):
        expected = recipe["artifacts"][f"weights/{group}/model.safetensors"]
        prepare_weights(assets, group, checkpoint, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "out", "checkpoint"):
        parser.add_argument(arg, type=Path)
    prepare(**vars(parser.parse_args()))
