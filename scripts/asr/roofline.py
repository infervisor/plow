#!/usr/bin/env python3
"""Report ideal tensor traffic and achieved rates from ASR GPU profiles."""
import hashlib
import argparse
import json
import math
from pathlib import Path
import re


def metrics(name, flops, tensor_bytes, gpu_us, bandwidth, compute):
    if not math.isfinite(gpu_us) or gpu_us <= 0 or tensor_bytes <= 0:
        raise ValueError("invalid profile dimensions or duration")
    row = {"name": name, "nominal_flops": flops, "ideal_tensor_bytes": tensor_bytes,
           "ideal_flops_per_byte": flops/tensor_bytes, "gpu_us": gpu_us,
           "achieved_gflops": flops/gpu_us/1000,
           "ideal_bytes_per_second_gb": tensor_bytes/gpu_us/1000}
    if bandwidth:
        row["bandwidth_floor_us"] = tensor_bytes/(bandwidth*1000)
    if compute:
        row["compute_floor_us"] = flops/(compute*1e6)
    if bandwidth and compute:
        row["roofline_floor_us"] = max(row["bandwidth_floor_us"], row["compute_floor_us"])
        row["measured_over_ideal_floor"] = gpu_us/row["roofline_floor_us"]
    return row


def tpu_weight_bytes(weights):
    total = 0
    for arg in weights:
        width = {"bf16": 2, "f8e4m3b11fnuz": 1}.get(arg["dtype"])
        if width is None:
            raise ValueError(f"unsupported TPU weight dtype {arg['dtype']}")
        total += width * math.prod(arg["shape"])
    return total


def tpu_encoder_metrics(profile, signature, bandwidth, compute):
    if (profile["program"] != signature["program"] or profile["iters"] < 1
            or signature["results"] != ["out.hidden"]):
        raise ValueError("expected timings for the same encoder block signature")
    inputs = [a for a in signature["args"] if a["kind"] == "step"]
    weights = [a for a in signature["args"] if a["kind"] == "weight"]
    if (len(inputs) != 1 or inputs[0]["name"] != "in.hidden" or not weights
            or len(weights) + 1 != len(signature["args"])
            or inputs[0]["dtype"] != "bf16"):
        raise ValueError("expected a stateless bf16 encoder block")
    rows, width = inputs[0]["shape"]
    # Each projection or convolution weight contributes one multiply-add per row.
    # Both attention products use every query/key pair within this unpadded window.
    mac_weights = sum(math.prod(a["shape"]) for a in weights if len(a["shape"]) >= 2)
    attention = any(".self_attn." in a["name"] for a in weights)
    flops = 2 * rows * mac_weights + (4 * rows**2 * width if attention else 0)
    byte_floor = tpu_weight_bytes(weights) + 4 * rows * width
    return tpu_metrics(profile, flops, byte_floor, bandwidth, compute)


def tpu_decoder_metrics(profile, signature, bandwidth, compute):
    args = signature["args"]
    if (profile["program"] != signature["program"] or profile["iters"] < 1
            or signature["results"][-1:] != ["out.hidden"] or signature["ctx"] < signature["rows"]):
        raise ValueError("expected timings for the same decoder block signature")
    hidden, = [a for a in args if a["name"] == "in.hidden" and a["dtype"] == "bf16"]
    rows, width = hidden["shape"]
    weights = [a for a in args if a["kind"] == "weight"]
    states = [a for a in args if a["kind"] == "state"]
    per_slot = signature["rows"]
    slots = signature.get("slots") or 1
    if (rows != per_slot * slots or not states or not weights
            or any(a["dtype"] != "bf16" for a in states)):
        raise ValueError("expected a bf16 decoder with resident KV")
    weight_bytes = tpu_weight_bytes(weights)
    byte_floor = weight_bytes + 2 * (2 * rows * width + sum(math.prod(a["shape"]) for a in states))
    flops = 2 * rows * sum(math.prod(a["shape"]) for a in weights if len(a["shape"]) == 2)
    for cache in states:
        length, kv_heads, head_dim = cache["shape"]
        cross = "cross" in cache["name"].split(".")
        if not cross:
            byte_floor += 2 * per_slot * kv_heads * head_dim
        if ".k." in cache["name"]:
            projections = [a for a in weights if a["name"].endswith(".q_proj.weight")
                           and len(a["shape"]) == 2 and ("cross_attention" in a["name"]) == cross]
            query, = projections
            flops += 4 * per_slot * length * query["shape"][0]
    row = tpu_metrics(profile, flops, byte_floor, bandwidth, compute)
    row.update(slots=slots, weight_bytes=weight_bytes)
    return row


def tpu_decoder_stage(profile, signature, module, bandwidth, compute):
    """One pass over resident model weights and the dot operations in an emitted ASR stage."""
    args = signature["args"]
    if (profile["program"] != signature["program"] or profile["iters"] < 1
            or not any(a["kind"] == "step" and a["name"] == "in.tokens" for a in args)):
        raise ValueError("expected timings for the same ASR token program")
    weights = [a for a in args if a["kind"] == "weight"]
    if len(weights) < 2 or weights[0]["dtype"] != "bf16":
        raise ValueError("expected BF16 embedding followed by decoder weights")
    # The first weight is a row gather. A tied classifier appears again as a dense read.
    weight_bytes = tpu_weight_bytes(weights[1:])
    flops = 0
    for line in module.splitlines():
        if " = stablehlo.dot_general " not in line:
            continue
        dims = re.search(r"contracting_dims = \[([0-9, ]+)\] x", line)
        types = re.findall(r"tensor<((?:[0-9]+x)+)(?:bf16|f32)>", line)
        if not dims or len(types) != 3:
            raise ValueError("unsupported dot_general in ASR decoder")
        lhs, _, result = [list(map(int, t[:-1].split("x"))) for t in types]
        channels = math.prod(lhs[int(i)] for i in dims[1].split(","))
        flops += 2 * channels * math.prod(result)
    if not flops:
        raise ValueError("missing decoder matrix operations")
    row = tpu_metrics(profile, flops, weight_bytes, bandwidth, compute)
    row["byte_model"] = "one dense weight pass, excluding gathered embeddings, state and activations"
    return row


def tpu_metrics(profile, flops, byte_floor, bandwidth, compute):
    row = metrics(profile["program"], flops, byte_floor, profile["us"], bandwidth, compute)
    row["floor_efficiency_pct"] = 100 * row["roofline_floor_us"] / profile["us"]
    if "chained_us" in profile:
        chained = profile["chained_us"]
        if not math.isfinite(chained) or chained <= 0:
            raise ValueError("invalid chained launch duration")
        row["chained_us"] = chained
        row["chained_floor_efficiency_pct"] = 100 * row["roofline_floor_us"] / chained
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--kind", choices=["encoder", "decoder", "tpu-encoder-block", "tpu-decoder-block", "tpu-decoder-stage"], required=True)
    parser.add_argument("--signature", type=Path, help="TPU block object signature")
    parser.add_argument("--bandwidth-gbps", type=float, help="Explicit sustained calibration, not a chip-name lookup")
    parser.add_argument("--compute-tflops", type=float, help="Explicit compute ceiling; record its provenance")
    parser.add_argument("--ceiling-source", default="none supplied")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ceilings", type=Path, help="calibrate_ceilings.py record")
    args = parser.parse_args()
    digest = None
    if args.ceilings:
        if args.bandwidth_gbps is not None or args.compute_tflops is not None:
            parser.error("supply one calibration source")
        raw = args.ceilings.read_bytes()
        cal = json.loads(raw)
        digest = hashlib.sha256(raw).hexdigest()
        args.bandwidth_gbps, args.compute_tflops = cal["bw_gbps"], cal["bf16_tflops"]
        args.ceiling_source = cal.get("method", args.ceilings.name)
        if args.kind.startswith("tpu-"):
            if cal.get("backend") != "tpu" or not args.signature:
                parser.error("TPU ceilings and signature required")
            key = json.loads((args.signature.parent / "objects.json").read_text())["key"]
            if not cal.get("libtpu_sha256") or key["libtpu_sha256"] != cal["libtpu_sha256"]:
                parser.error("calibration used another libtpu")
    for value in [args.bandwidth_gbps, args.compute_tflops]:
        if value is not None and (not 0 < value < float("inf")):
            parser.error("ceilings must be finite and positive")
    rows = []
    if args.kind.startswith("tpu-"):
        if not (args.signature and args.bandwidth_gbps and args.compute_tflops):
            parser.error("TPU block reporting requires its signature and both calibrated ceilings")
        sig = json.loads(args.signature.read_text())
        profile = json.loads(args.profile.read_text())
        if args.kind == "tpu-decoder-stage":
            module = args.signature.with_suffix(".mlir").read_text()
            rows.append(tpu_decoder_stage(profile, sig, module, args.bandwidth_gbps, args.compute_tflops))
        else:
            block_metrics = tpu_encoder_metrics if args.kind == "tpu-encoder-block" else tpu_decoder_metrics
            rows.append(block_metrics(profile, sig, args.bandwidth_gbps, args.compute_tflops))
        row = rows[-1]
        row.update(point=sig["program"], rows=sig["rows"], ctx=sig.get("ctx", 0),
                   phase="encoder" if args.kind == "tpu-encoder-block" else
                         "decode" if sig["rows"] == 1 else "prefill",
                   bound="memory" if row["bandwidth_floor_us"] >= row["compute_floor_us"] else "compute")
    elif args.kind == "encoder":
        # A run ends at the encoder timing line; use the final complete repetition.
        runs, current = [], []
        for line in args.profile.read_text().splitlines():
            match = re.search(r"asr_kernel=(\w+) params=(\[.*?\]) gpu_us=([0-9.]+)", line)
            if match:
                current.append((match[1], json.loads(match[2]), float(match[3])))
            if line.startswith("encoder ") and current:
                runs.append(current)
                current = []
        if not runs or current:
            raise ValueError("no complete encoder profile or unfinished repetition")
        for name, p, us in runs[-1]:
            if name in ["asr_conv", "asr_conv_tiled"]:
                ci, co, f, t, batch = p
                spatial = ((f+1)//2)*((t+1)//2)
                flops = 2*batch*spatial*co*ci*9
                size = 4*(batch*ci*f*t+co*ci*9+batch*co*spatial+co)
            elif name in ["asr_linear", "asr_linear_tiled"]:
                m, n, k, bias, _ = p
                flops, size = 2*m*n*k, 4*(m*k+n*k+m*n+bias*n)
            else:
                continue
            rows.append(metrics(f"{name} {p}", flops, size, us, args.bandwidth_gbps, args.compute_tflops))
    else:
        runs = json.loads(args.profile.read_text())
        if not runs or not all(r["logits_match"] for r in runs):
            raise ValueError("profile must verify replay logits")
        for inst in runs[-1]["instructions"]:
            name, p = inst["op"], inst["i"]
            m, n, k = p[:3]
            outputs = n
            if name == "GemvQkv":
                n += p[3]+p[4]
                outputs = n
            elif name == "GemvGlu":
                n *= 2
            elif name != "Gemv":
                continue
            rows.append(metrics(f"{inst['index']} {name} {p}", 2*m*n*k,
                2*(m*k+n*k+m*outputs), inst["gpu_us"], args.bandwidth_gbps, args.compute_tflops))
    if not rows:
        raise ValueError("no supported matrix operations")
    args.out.write_text(json.dumps({"profile": str(args.profile), "ceilings_sha256": digest, "ceiling_source": args.ceiling_source,
        "bandwidth_gbps": args.bandwidth_gbps, "compute_tflops": args.compute_tflops,
        "limitations": (["One input/output and one weight pass; intermediate traffic is excluded",
                         "Logical tensor bytes can be served from cache. A calibration workload can sustain less bandwidth than a block",
                         "Synchronous time includes each host wait. Chained time includes one final wait"]
                        if args.kind.startswith("tpu-") else ["Ideal tensor traffic is not measured DRAM traffic; caches/reloads/indexing are not modeled",
                        "Times isolate dispatches and change scheduling; only matrix operations are modeled",
                        "A whole-device roof does not establish single-core utilization"]), "rows": rows}, indent=2)+"\n")
    print(f"wrote {len(rows)} matrix observations to {args.out}")


if __name__ == "__main__":
    main()
