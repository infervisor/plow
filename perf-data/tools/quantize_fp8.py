#!/usr/bin/env python3
"""Quantize a Gemma-4 or Qwen3.5-family bf16 checkpoint to the per-output-channel e4m3 fp8 weight
twins the sm_120 decode path (crates/plowc/src/bin/gemma4.rs, GemvFp8 / GemvGluFp8)
expects.

METHOD (settled — matches the AMD campaign, runtime/amd/op_gemm.h:1440 and
amd_common.h:364): weight-only w8a16, PER-OUTPUT-CHANNEL (per-row) scale.
  W is [N, K] row-major (HF nn.Linear, row n = output channel n).
  scale[n] = amax(|W[n,:]|) / 448          (448 = e4m3fn max finite, PLOW_FP8_E4M3_MAX)
  W8[n,k] = round_e4m3(W[n,k] / scale[n])   (torch.float8_e4m3fn, RTN + saturate)
  dequant  W[n,k] ~= float(W8[n,k]) * scale[n]   (device: scale ONCE in the epilogue)

Output: <out-dir>/model.safetensors, one file, keyed EXACTLY as the emitter declares
the twins — `fp8/<name>` for the uint8 weight, `fp8/<name>_scale` for the f32 scale.
The runtime loader (runtime/common/safetensors.h st_find) ignores the dtype string and
returns the raw byte range by name, so F8_E4M3 / F32 here are documentation only.

The 7 dense projections per layer (q/k/v/o/gate/up/down) are quantized. For Gemma-4
26B-A4B the fused `experts.gate_up_proj [E,2I,H]` and `experts.down_proj [E,H,I]`
are also quantized, with one scale per output row (`[E,2I]` and `[E,H]`). Gemma full
layers (k_eq_v) have no v_proj, so those are skipped — exactly the set the pkt declares.
Qwen linear-attention QKV/Z/A/B/output projections are also quantized.
Convolution, A_log, dt_bias, router/norm/embedding/lm_head tensors stay bf16. No numpy dependency (torch only).

Both single-file checkpoints (`model.safetensors`) and sharded checkpoints
(`model.safetensors.index.json`) are accepted.

Usage: quantize_fp8.py <src-model-dir> <out-dir> [prefix]
  prefix default "model.language_model." (Gemma-4 multimodal re-export).
  --rekey writes a complete checkpoint instead: every shard of the source with each projection
  (any prefix, MTP included) replaced in place by its twins, a new index, configs symlinked.
  --scale-mode packed-tensor uses one scalar per vLLM packed dense matrix, broadcast
  into the existing scale vectors. Output tensors remain separate row-major matrices.
  --scale-mode vllm-channel uses the vLLM 0.28 per-channel weight scale floor.
  This exports weights only; it does not enable FP8 activations or claim W8A8 parity.
  --codes int8 writes symmetric int8 twins instead (`int8/<name>` I8, `int8/<name>_scale` F32):
  scale[n] = amax(|W[n,:]|) / 127, W8[n,k] = round(W[n,k] / scale[n]) in [-127, 127]. For targets
  whose matrix unit runs int8 natively. Per-channel scales, twin file only.
  --extra <name> (repeatable) also twins `<prefix><name>`, e.g. the tied embedding / output head
  `embed_tokens.weight` (one scale per vocabulary row).
"""
import sys, os, struct, json, mmap, ctypes, argparse, hashlib
import torch
import math
import re
import shutil
import tempfile
from pathlib import Path


def raw_bytes(t):
    """Raw little-endian bytes of a contiguous tensor via a single memcpy.
    (bytes(untyped_storage()) is O(n) in Python and ~2700x slower; numpy is absent.)"""
    t = t.contiguous()
    return ctypes.string_at(t.data_ptr(), t.numel() * t.element_size())

E4M3_MAX = 448.0
PROJS = ["self_attn.q_proj.weight", "self_attn.k_proj.weight",
         "self_attn.v_proj.weight", "self_attn.o_proj.weight",
         "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]
GDN_PROJS = ["linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
             "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight",
             "linear_attn.out_proj.weight"]
EXPERT_PROJS = ["experts.gate_up_proj", "experts.down_proj"]
ROW_CHUNK = 1024


def read_src_header(path):
    with open(path, "rb") as f:
        hn = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hn))
    return hdr, 8 + hn


def open_sources(src_dir):
    """Return (weight_map, shard state) for single-file or indexed checkpoints."""
    index_path = os.path.join(src_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
    else:
        single = "model.safetensors"
        single_path = os.path.join(src_dir, single)
        hdr, _ = read_src_header(single_path)
        weight_map = {name: single for name in hdr if name != "__metadata__"}

    shards = {}
    for filename in sorted(set(weight_map.values())):
        path = os.path.join(src_dir, filename)
        hdr, data0 = read_src_header(path)
        backing = open(path, "rb")
        mapped = mmap.mmap(backing.fileno(), 0, prot=mmap.PROT_READ)
        shards[filename] = (hdr, data0, mapped, backing)
    return weight_map, shards


INT8_MAX = 127.0


def plan_entries(names, weight_map, shards, family="fp8"):
    """Return quantized twins as (out_w, out_s, source, weight_shape, scale_shape, N, K).

    Safetensors preserves the fused experts' 3-D shape for documentation, while the device
    consumes them as N contiguous rows of K elements. The row-scale shape is every leading
    dimension (`shape[:-1]`), which is byte-equivalent to the packet's flat declaration.
    """
    plan = []
    for name in names:
        hdr, _, _, _ = shards[weight_map[name]]
        shape = list(hdr[name]["shape"])
        if len(shape) < 2:
            raise ValueError(f"{name}: expected matrix-like weight, got shape {shape}")
        K = shape[-1]
        N = 1
        for d in shape[:-1]:
            N *= d
        plan.append((f"{family}/{name}", f"{family}/{name}_scale", name,
                     shape, shape[:-1], N, K))
    return plan


def build_plan(weight_map, shards, prefix, layers, family="fp8", extra=()):
    names = [f"{prefix}layers.{l}.{proj}" for l in range(layers)
             for proj in PROJS + GDN_PROJS + EXPERT_PROJS]
    missing = [x for x in extra if prefix + x not in weight_map]
    if missing:
        raise ValueError(f"--extra tensors not in the checkpoint: {missing}")
    names += [prefix + x for x in extra]
    dedup = list(dict.fromkeys(n for n in names if n in weight_map))
    return plan_entries(dedup, weight_map, shards, family)


def rekey_plan(weight_map, shards):
    suffixes = tuple("." + p for p in PROJS + GDN_PROJS + EXPERT_PROJS)
    return plan_entries(sorted(n for n in weight_map if n.endswith(suffixes)), weight_map, shards)


PACKED_SUFFIXES = {
    "self_attn.q_proj.weight": ("self_attn.qkv_proj.weight", 0),
    "self_attn.k_proj.weight": ("self_attn.qkv_proj.weight", 1),
    "self_attn.v_proj.weight": ("self_attn.qkv_proj.weight", 2),
    "mlp.gate_proj.weight": ("mlp.gate_up_proj.weight", 0),
    "mlp.up_proj.weight": ("mlp.gate_up_proj.weight", 1),
    "linear_attn.in_proj_qkv.weight": ("linear_attn.in_proj_qkvz.weight", 0),
    "linear_attn.in_proj_z.weight": ("linear_attn.in_proj_qkvz.weight", 1),
    "linear_attn.in_proj_b.weight": ("linear_attn.in_proj_ba.weight", 0),
    "linear_attn.in_proj_a.weight": ("linear_attn.in_proj_ba.weight", 1),
}


def packed_group(name):
    for suffix, (packed, order) in PACKED_SUFFIXES.items():
        if name.endswith(suffix):
            return name[:-len(suffix)] + packed, order
    return name, 0


def source_chunks(name, N, K, weight_map, shards):
    hdr, data0, mm, _ = shards[weight_map[name]]
    a, e = hdr[name]["data_offsets"]
    if hdr[name]["dtype"] != "BF16" or e - a != N * K * 2:
        raise ValueError(f"{name}: expected {N*K*2} BF16 bytes")
    for row0 in range(0, N, ROW_CHUNK):
        nr = min(ROW_CHUNK, N - row0)
        b0 = data0 + a + row0 * K * 2
        raw = bytearray(mm[b0:b0 + nr * K * 2])
        yield torch.frombuffer(raw, dtype=torch.bfloat16).view(nr, K).float(), raw


def packed_scales(plan, weight_map, shards):
    groups = {}
    for _wn, _sn, name, shape, _ss, N, K in plan:
        if len(shape) != 2:
            raise ValueError("packed-tensor mode currently supports dense 2-D weights only")
        group, order = packed_group(name)
        item = groups.setdefault(group, {"members": [], "amax": 0.0, "input_width": K})
        if item["input_width"] != K:
            raise ValueError(f"{group}: packed members have different input widths")
        digest = hashlib.sha256()
        amax = 0.0
        for w, raw in source_chunks(name, N, K, weight_map, shards):
            lo, hi = w.aminmax()
            value = torch.maximum(lo.abs(), hi.abs()).item()
            if not torch.isfinite(torch.tensor(value)):
                raise ValueError(f"{name}: nonfinite source weight")
            amax = max(amax, value)
            digest.update(raw)
        item["amax"] = max(item["amax"], amax)
        item["members"].append({"source": name, "shape": shape, "order": order,
                                "source_sha256": digest.hexdigest()})
    scales = {}
    for group, item in groups.items():
        if item["amax"] == 0:
            raise ValueError(f"{group}: zero packed amax is not supported by this matching profile")
        scale = (torch.tensor(item["amax"], dtype=torch.float32) / E4M3_MAX).item()
        item["scale_f32"] = scale
        item["scale_f32_bits"] = struct.unpack("<I", struct.pack("<f", scale))[0]
        row = 0
        item["members"].sort(key=lambda m: m["order"])
        for member in item["members"]:
            member["packed_row_offset"] = row
            row += member["shape"][0]
            scales[member["source"]] = scale
        item["packed_shape"] = [row, item["input_width"]]
    return scales, groups


def quantize(src_name, shape, N, K, mode, scales, weight_map, shards, sources, codes="e4m3"):
    """Yield the code row chunks of one twin, then its f32 scale bytes as the final item."""
    scale_parts = []
    digest = hashlib.sha256() if mode == "vllm-channel" else None
    for w, raw in source_chunks(src_name, N, K, weight_map, shards):
        if digest is not None:
            digest.update(raw)
            if not torch.isfinite(w).all():
                raise ValueError(f"{src_name}: nonfinite source weight")
        if codes == "int8":
            amax = w.abs().amax(dim=1)
            raw_scale = amax / INT8_MAX
            scale = torch.where(raw_scale > 0, raw_scale, torch.ones_like(amax))
            q = (w / scale.unsqueeze(1)).round().clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
        elif mode == "packed-tensor":
            scale = torch.full((w.shape[0],), scales[src_name], dtype=torch.float32)
            q = (w * scale.unsqueeze(1).reciprocal()).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        elif mode == "vllm-channel":
            scale = (w.abs().amax(dim=1) / E4M3_MAX).clamp_min(1 / (E4M3_MAX * 512))
            q = (w / scale.unsqueeze(1)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        else:
            amax = w.abs().amax(dim=1)
            scale = torch.where(amax > 0, amax / E4M3_MAX, torch.ones_like(amax))
            q = (w / scale.unsqueeze(1)).to(torch.float8_e4m3fn)
        yield raw_bytes(q.view(torch.uint8))
        scale_parts.append(raw_bytes(scale.to(torch.float32)))
    if digest is not None:
        sources[src_name] = {"shape": shape, "sha256": digest.hexdigest()}
    yield b"".join(scale_parts)


def write_header(o, meta):
    hdr_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    hdr_bytes += b" " * ((-len(hdr_bytes)) % 8)
    o.write(struct.pack("<Q", len(hdr_bytes)))
    o.write(hdr_bytes)


def rekey(plan, mode, scales, weight_map, shards, src_dir, out_dir, sources):
    """Write every source shard with each planned projection replaced by its twins."""
    twins = {p[2]: p for p in plan}
    out_map = {}
    total = 0
    for filename, (hdr, data0, mm, _) in shards.items():
        names = sorted((n for n in hdr if n != "__metadata__"), key=lambda n: hdr[n]["data_offsets"][0])
        meta, off = {}, 0
        for name in names:
            if name in twins:
                wname, sname, _src, wshape, sshape, N, K = twins[name]
                meta[wname] = {"dtype": "F8_E4M3", "shape": wshape, "data_offsets": [off, off + N * K]}
                off += N * K
                meta[sname] = {"dtype": "F32", "shape": sshape, "data_offsets": [off, off + N * 4]}
                off += N * 4
                out_map[wname] = out_map[sname] = filename
            else:
                a, e = hdr[name]["data_offsets"]
                meta[name] = {**hdr[name], "data_offsets": [off, off + e - a]}
                off += e - a
                out_map[name] = filename
        with open(os.path.join(out_dir, filename), "xb") as o:
            write_header(o, meta)
            for name in names:
                if name in twins:
                    _w, _s, _src, wshape, _ss, N, K = twins[name]
                    for part in quantize(name, wshape, N, K, mode, scales, weight_map, shards, sources):
                        o.write(part)
                else:
                    a, e = hdr[name]["data_offsets"]
                    o.write(mm[data0 + a:data0 + e])
        total += off
        print(f"  {filename}: {sum(n in twins for n in names)} projections", flush=True)
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": out_map}, f, indent=2)
    for fname in os.listdir(src_dir):
        # Subdirectories are side tables the runtime reads beside the checkpoint (Maya 2's speaker/, ecapa/).
        side = os.path.isdir(os.path.join(src_dir, fname))
        if side or fname.endswith((".json", ".jinja", ".txt", ".model")) and not fname.endswith(".safetensors.index.json"):
            dst = os.path.join(out_dir, fname)
            if not os.path.lexists(dst):
                os.symlink(os.path.join(os.path.realpath(src_dir), fname), dst)
    return total


def fp8b11_scale(peak):
    if not math.isfinite(peak):
        raise ValueError("nonfinite FP8 weight")
    return 2.0 ** math.ceil(math.log2(peak / 30.0)) if peak else 1.0


def fp8b11_codes(weights, scale):
    # FNUZ and B11FNUZ share the encoding with exponent biases eight and eleven.
    return ((weights.float() / scale) * 8).to(torch.float8_e4m3fnuz)


def tpu_checkpoint(src_dir, out_dir, matrix_pattern):
    """Keep original tensors and add FP8 weight-only twins with power-of-two BF16 scales."""
    src, dst = Path(src_dir).resolve(), Path(out_dir).resolve()
    if dst.exists():
        raise FileExistsError(f"expected a fresh checkpoint directory: {dst}")
    pattern = re.compile(matrix_pattern)
    weight_map, shards = open_sources(src)
    try:
        names = sorted(name for name in weight_map if pattern.fullmatch(name))
        if not names:
            raise ValueError("no checkpoint tensor matched --tpu-matrices")
        count = len(shards) + 1
        def shard_name(i):
            return f"model-{i:05}-of-{count:05}.safetensors"
        twins = shard_name(count)
        header = {}
        offset = 0
        for name in names:
            shape = shards[weight_map[name]][0][name]["shape"]
            if len(shape) != 2 or min(shape) <= 0:
                raise ValueError(f"{name}: expected a nonempty matrix")
            for key, dtype, dims, size in [(f"fp8b11/{name}", "U8", shape, math.prod(shape)),
                                           (f"fp8b11_scale/{name}", "BF16", [], 2)]:
                if key in weight_map:
                    raise ValueError(f"checkpoint already contains {key}")
                header[key] = dict(dtype=dtype, shape=dims, data_offsets=[offset, offset + size])
                offset += size

        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            stage = Path(tmp) / "checkpoint"
            stage.mkdir()
            remap = {old: shard_name(i) for i, old in enumerate(sorted(shards), 1)}
            for old, new in remap.items():
                try:
                    os.link(src / old, stage / new)
                except OSError:
                    shutil.copyfile(src / old, stage / new)
            for path in src.iterdir():
                if path.is_file() and path.name != "model.safetensors.index.json" and path.suffix in {
                        ".json", ".txt", ".model", ".tiktoken"}:
                    shutil.copyfile(path, stage / path.name)
            with (stage / twins).open("wb") as file:
                write_header(file, header)
                for name in names:
                    rows, cols = header[f"fp8b11/{name}"]["shape"]
                    def chunks():
                        return source_chunks(name, rows, cols, weight_map, shards)
                    peak = 0.0
                    for w, _ in chunks():
                        chunk_peak = float(w.abs().max())
                        if not math.isfinite(chunk_peak):
                            raise ValueError(f"{name}: nonfinite weight")
                        peak = max(peak, chunk_peak)
                    scale = fp8b11_scale(peak)
                    scale_bf16 = torch.tensor([scale], dtype=torch.bfloat16)
                    if float(scale_bf16.item()) != scale:
                        raise ValueError(f"{name}: power-of-two scale exceeds BF16 range")
                    for w, _ in chunks():
                        file.write(raw_bytes(fp8b11_codes(w, scale)))
                    file.write(raw_bytes(scale_bf16))
            index = {name: remap[shard] for name, shard in weight_map.items()}
            index.update(dict.fromkeys(header, twins))
            (stage / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
            stage.rename(dst)
    finally:
        for _, _, mapping, backing in shards.values():
            mapping.close()
            backing.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src_dir")
    parser.add_argument("out_dir")
    parser.add_argument("prefix", nargs="?", default="model.language_model.")
    parser.add_argument("--scale-mode", choices=["per-channel", "packed-tensor", "vllm-channel"], default="per-channel")
    parser.add_argument("--rekey", action="store_true")
    parser.add_argument("--codes", choices=["e4m3", "int8"], default="e4m3")
    parser.add_argument("--extra", action="append", default=[])
    parser.add_argument("--tpu-matrices", metavar="REGEX",
                        help="write a complete checkpoint with E4M3B11FNUZ twins for matching matrices")
    args = parser.parse_args()
    if args.tpu_matrices is not None:
        if args.rekey or args.extra or args.scale_mode != "per-channel" or args.codes != "e4m3":
            parser.error("--tpu-matrices selects the TPU checkpoint format and its scaling")
        return tpu_checkpoint(args.src_dir, args.out_dir, args.tpu_matrices)
    if args.extra and (args.rekey or args.scale_mode != "per-channel"):
        parser.error("--extra applies to per-channel twins only")
    if args.codes == "int8" and (args.rekey or args.scale_mode != "per-channel"):
        parser.error("--codes int8 writes per-channel twins only")
    family, code_dtype = ("int8", "I8") if args.codes == "int8" else ("fp8", "F8_E4M3")
    src_dir, out_dir, prefix = args.src_dir, args.out_dir, args.prefix
    matching = args.scale_mode != "per-channel"
    if matching and os.path.exists(os.path.join(out_dir, "model.safetensors")):
        raise FileExistsError("matching export requires a new output file")
    if args.rekey and os.path.exists(os.path.join(out_dir, "model.safetensors.index.json")):
        raise FileExistsError("rekey requires a new output directory")
    weight_map, shards = open_sources(src_dir)
    layers = 1 + max(int(k.split("layers.")[1].split(".")[0])
                     for k in weight_map if "layers." in k)
    print(f"src {src_dir}: {len(weight_map)} tensors, {layers} layers, "
          f"{len(shards)} shard(s)")

    # Dense matrices are 2-D; fused experts are 3-D but flatten to contiguous [N,K] rows.
    plan = rekey_plan(weight_map, shards) if args.rekey else build_plan(weight_map, shards, prefix, layers, family, args.extra)
    if not plan:
        raise ValueError("no supported projection weights found")
    scales, groups = ({}, {})
    if args.scale_mode == "packed-tensor":
        scales, groups = packed_scales(plan, weight_map, shards)
        print(f"packed groups: {len(groups)}", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    sources = {}
    if args.rekey:
        written = rekey(plan, args.scale_mode, scales, weight_map, shards, src_dir, out_dir, sources)
        out = out_dir
    else:
        meta, off = {}, 0
        for wname, sname, _src, wshape, sshape, N, K in plan:
            meta[wname] = {"dtype": code_dtype, "shape": wshape, "data_offsets": [off, off + N * K]}
            off += N * K
            meta[sname] = {"dtype": "F32", "shape": sshape, "data_offsets": [off, off + N * 4]}
            off += N * 4
        out = os.path.join(out_dir, "model.safetensors")
        written = 0
        with open(out, "xb" if matching else "wb") as o:
            write_header(o, meta)
            for i, (wname, sname, src_name, wshape, _sshape, N, K) in enumerate(plan):
                for part in quantize(src_name, wshape, N, K, args.scale_mode, scales, weight_map, shards, sources,
                                     args.codes):
                    o.write(part)
                written += N * K + N * 4
                if i % 40 == 0:
                    print(f"  [{i+1}/{len(plan)}] {src_name}  N={N} K={K}  "
                          f"rows/chunk<={ROW_CHUNK}", flush=True)
    for _, _, mm, backing in shards.values():
        mm.close()
        backing.close()
    if matching:
        with open(os.path.join(src_dir, "config.json"), "rb") as f:
            config_sha256 = hashlib.sha256(f.read()).hexdigest()
        with open(__file__, "rb") as f:
            exporter_sha256 = hashlib.sha256(f.read()).hexdigest()
        metadata = {
            "schema": 1, "complete": True, "scale_mode": args.scale_mode,
            "source": os.path.realpath(src_dir), "config_sha256": config_sha256,
            "exporter_sha256": exporter_sha256,
            "torch_version": torch.__version__, "tensor_parallel_size": 1,
            "weight_dtype": "float8_e4m3fn", "scale_dtype": "float32",
            "layout": "original row-major [N,K] tensors; packed rows are not physically concatenated",
            "scale_storage": "packed scalar broadcast to each member's per-output-channel scale vector",
            "weight_rule": "FP32 packed amax/448; FP32 reciprocal multiply, saturate [-448,448], E4M3FN round-to-nearest",
            "reference": "vLLM0.28 Fp8PerTensorOnlineLinearMethod",
            "activation_status": "not implemented by this weight exporter; no W8A8 equivalence claim",
            "reference_activation": "H100 CUTLASS: dynamic per-token; other backends may select per-tensor",
            "activation_gap": "Plow QuantFp8 floor1e-12 differs from vLLM native fallback1/(448*512); CUDA parity unverified",
            "groups": groups,
        }
        if args.scale_mode == "vllm-channel":
            metadata.update(
                scale_storage="one FP32 scale per output channel",
                weight_rule="max(FP32 row amax/448,1/(448*512)); FP32 division, finite clamp, E4M3FN round-to-nearest",
                reference="vLLM0.28 Fp8PtpcOnlineLinearMethod; FN bytes with half the gfx942 FNUZ scale",
                reference_activation="dynamic per-token in prefill and decode; stock and AITER differ",
                activation_gap="Plow decode retains BF16 activations; no end-to-end W8A8 equivalence",
                sources=sources,
            )
        with open(os.path.join(out_dir, "quantization.json"), "w") as f:
            json.dump(metadata, f, indent=2)
    print(f"done: {out}  ({written/1e9:.2f} GB over {len(plan)} projections)")


if __name__ == "__main__":
    main()
