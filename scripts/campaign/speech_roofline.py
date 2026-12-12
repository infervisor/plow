#!/usr/bin/env python3
"""Per-op roofline of a packet program: analytic bytes/FLOPs per instruction (from
`plowrt disasm --format json`) against measured marginal times (instruction-cap sweeps from
`step_bench --sweep` or `packet_bench --sweep`, or per-program times from `packet_bench --each`).

  speech_roofline.py DISASM.json PROGRAM SWEEP.jsonl [--ctx N] [--label L] [--json OUT]

Ceilings are the measured H100 SXM numbers (docs/bringup: measure yours): HBM read 3.15 TB/s,
FP32 FFMA 47.6 TFLOP/s, TF32 tensor 389, BF16 tensor 803. Each op is priced at the ceiling of the
arithmetic it actually runs (a DenseGemmF32 without its tensor-core flag is priced at FP32 FFMA),
and its roofline time is max(bytes / BW, flops / peak).
"""
import argparse, collections, json, math, re
import sqlite3
import statistics
from pathlib import Path

BW = 3.15e12
PEAK = {"fp32": 47.6e12, "tf32": 389e12, "bf16": 803e12}


def load(path):
    # plowrt may interleave timestamped diagnostics with its disassembly.
    diagnostic = re.compile(r"^\d{4}-\d{2}-\d{2}T\S+\s+(?:TRACE|DEBUG|INFO|WARN|ERROR)\s+")
    lines = (line for line in Path(path).read_text().splitlines() if not diagnostic.match(line))
    body = "\n".join(lines)
    start = re.search(r"(?m)^[ \t]*\{", body)
    return json.loads(body[start.start() if start else body.index("{"):])


def ints(inst):
    return {x["name"].rstrip("?"): x["value"] for x in inst.get("ints", []) if "value" in x}


def present(inst, name):
    return any(t.get("name") == name and t.get("present") for t in inst.get("tensors", []))


def rotary_spec(insts):
    complex_ops = (["CopyColsF32"] * 4 + ["BinaryF32"] * 3
                   + ["CopyColsF32", "ScaledAddF32"] * 2 + ["CopyColsF32"] * 2)
    if [i["op_name"] for i in insts] == complex_ops:
        flags = [ints(inst).get("flags", 0) for inst in (insts[4], insts[5], insts[6], insts[8], insts[10])]
        if flags != [0, 0, 1, 3, 3] or ints(insts[4])["width"] != 64:
            raise ValueError("complex rotary precision disagrees with disassembly")
        return dict(insts[4], op_name="RotaryPairsComplexFMA")
    expected = ["CopyColsF32"] * 4 + ["BinaryF32"] * 6 + ["CopyColsF32"] * 2
    if [i["op_name"] for i in insts] != expected or ints(insts[4])["width"] != 64:
        raise ValueError("rotary program disagrees with disassembly")
    flags = {ints(product).get("flags", 0) for product in insts[4:8]}
    if flags not in ({0}, {2}):
        raise ValueError("rotary products have inconsistent precision")
    return dict(insts[4], op_name="RotaryPairsBF16Products" if flags == {2} else "RotaryPairsF32")


def swiglu_spec(insts, private=False, packed=False, packed_only=False, bf16_input=False):
    if [i["op_name"] for i in insts] != ["UnaryF32", "CopyColsF32", "UnaryF32", "UnaryF32", "CopyColsF32", "BinaryF32"]:
        raise ValueError("split SwiGLU program disagrees with disassembly")
    if packed and not (private or packed_only):
        raise ValueError("packed SwiGLU requires unobserved intermediates")
    if packed_only:
        if not packed:
            raise ValueError("packed-only SwiGLU requires its consuming projection")
        return dict(insts[2], op_name="SplitSwigluBF16InputPackedOnly" if bf16_input else "SplitSwigluBF16PackedOnly")
    return dict(insts[2], op_name="SplitSwigluBF16Packed" if packed else "SplitSwigluBF16Private" if private else "SplitSwigluBF16")


def swiglu_f32_gate_spec(insts):
    if [inst["op_name"] for inst in insts] != ["UnaryF32", "CopyColsF32", "UnaryF32", "CopyColsF32", "BinaryF32"]:
        raise ValueError("split SwiGLU with FP32 gate disagrees with disassembly")
    return dict(insts[2], op_name="SplitSwigluF32Gate")


def joint_residual_spec(insts):
    if [d["op_name"] for d in insts] != ["UnaryF32", "BinaryF32", "BinaryF32", "BinaryF32"]:
        raise ValueError("joint residual program disagrees with disassembly")
    rounded, add, mul, out = [d["raw"] for d in insts]
    rows, width = rounded["i"][:2]
    n = rows * width
    add_args = [1, 1, n, 0, 0, 0, 1, 2]
    mul_args = [1, 1, n, 2, 0, 0, 1, 2]
    if (n == 0 or n % 4 or rounded["i"][2:] != [18, 0, 0, 0, 0, 0]
            or rounded["t"][0] != rounded["t"][1] or add["t"][2] != rounded["t"][0]
            or mul["t"][2] != add["t"][0] or out["t"][2] != mul["t"][0]
            or [add["i"], mul["i"], out["i"]] != [add_args, mul_args, add_args]):
        raise ValueError("joint residual bounds or operands disagree with disassembly")
    return dict(insts[1], op_name="JointResidualBF16")


def split_modulation_spec(insts):
    if len(insts) != 37 or insts[0]["op_name"] != "BinaryF32":
        raise ValueError("split modulation program disagrees with disassembly")
    groups = ints(insts[9])["rows"] + ints(insts[10])["rows"]
    return dict(insts[0], op_name="SplitModulationBF16", group_rows=groups)


def gated_skip_specs(insts, private=False):
    if len(insts) not in (3, 5) or any(i["op_name"] != "BinaryF32" for i in insts):
        raise ValueError("gated skip program disagrees with disassembly")
    suffix = "Private" if private else ""
    if len(insts) == 5:
        return [dict(insts[1], op_name="UnbiasedGatedSkip" + suffix), dict(insts[3], op_name="GatedSkip" + suffix)]
    return [dict(insts[1], op_name="GatedSkip" + suffix)]


def spatial_softmax_spec(insts):
    ops = ["UnaryF32", "ReduceRowsF32", "BinaryF32", "UnaryF32", "ReduceRowsF32", "BinaryF32"]
    dims = ints(insts[0])
    if [i["op_name"] for i in insts] != ops or dims["width"] != 16384:
        raise ValueError("spatial softmax disagrees with disassembly")
    return dict(insts[0], op_name="SpatialSoftmaxBF16", traffic_bytes=8 * dims["rows"] * (dims["width"] + 1))


def shortcut_add_spec(insts):
    if [i["op_name"] for i in insts] != ["CopyColsF32"] * 6 + ["BinaryF32"]:
        raise ValueError("shortcut rearrangement and add disagrees with disassembly")
    first, second = (insts[i]["raw"]["i"] for i in (0, 2))
    sampled = first[1] * (first[2] + min(first[2], abs(first[4] - second[4])))
    total = insts[6]["raw"]["i"][2]
    return dict(insts[6], op_name="ShortcutAddBF16", traffic_bytes=4 * (2 * total + sampled))


def channel_norm_spec(insts):
    if [i["op_name"] for i in insts] != ["BinaryF32", "ReduceRowsF32", "UnaryF32", "UnaryF32", "BinaryF32", "BinaryF32", "BinaryF32", "UnaryF32", "UnaryF32"]:
        raise ValueError("channel normalization differs from its disassembly")
    dims = ints(insts[1])
    return dict(insts[0], op_name="ChannelNormSiLU", traffic_bytes=8*dims["rows"]*dims["width"] + 4*(dims["rows"]+1))


def spatial_norm_specs(insts):
    if [i["op_name"] for i in insts] != ["LayerNormF32", "BinaryF32", "BinaryF32", "UnaryF32", "UnaryF32"]:
        raise ValueError("spatial group normalization disagrees with disassembly")
    norm, affine = ints(insts[0]), ints(insts[1])
    groups, width = norm["rows"], norm["feat"]
    n = groups * width
    partials = 8 * groups * ((width + 4095) // 4096)
    sizes = [4*n + partials, partials + 4*groups,
             4*n + partials + 4*groups, partials + 4*groups,
             20*n + 8*groups + 8*affine["rows"]]
    return [dict(insts[0], op_name="SpatialGroupNorm" + phase, traffic_bytes=size)
            for phase, size in zip(("PartialSum", "Mean", "PartialVariance", "InvStd", "AffineSiLU"), sizes)]


def layer_mod_spec(insts, private=False):
    if [i["op_name"] for i in insts] == ["LayerNormF32", "BinaryF32", "BinaryF32"]:
        if ints(insts[1])["rows"] > 1:
            return dict(insts[0], op_name="BroadcastLayerMod3072Private" if private else "BroadcastLayerMod3072")
        return dict(insts[0], op_name="DenseLayerMod3072Private" if private else "DenseLayerMod3072")
    if [i["op_name"] for i in insts] != ["LayerNormF32"] + ["BinaryF32"] * 3:
        raise ValueError("LayerNorm modulation program disagrees with disassembly")
    return dict(insts[2], op_name="LayerMod3072Private" if private else "LayerMod3072")


def row_mod_spec(insts, private=False):
    ops = tuple(i["op_name"] for i in insts)
    residual = ("UnaryF32", "BinaryF32", "BinaryF32")
    norm = ("LayerNormF32", "BinaryF32")
    route = {residual: "GatedResidual4096", norm: "ScaledNorm4096", residual+norm: "GatedScaledNorm4096"}.get(ops)
    if route is None:
        raise ValueError("gated residual or LayerNorm disagrees with disassembly")
    compact = ints(insts[1])["rows"] > 1
    vectors = (2 if ops == residual + norm else 1) if compact else 0
    return dict(insts[0], op_name=route + ("Private" if private else ""), compact_modulators=vectors)


def round_rms_spec(insts, private=False):
    if [i["op_name"] for i in insts] == ["UnaryF32", "RmsNormF32"] and not private:
        return dict(insts[0], op_name="WeightedRoundRms128")
    if [i["op_name"] for i in insts] != ["UnaryF32", "RmsNormF32", "BinaryF32"]:
        raise ValueError("rounded head normalization disagrees with disassembly")
    return dict(insts[0], op_name="RoundRms128Private" if private else "RoundRms128")


def rms_rotary_spec(insts, rotation):
    weighted = len(insts) == 2
    spec = round_rms_spec(insts, private=not weighted)
    rotary_spec(rotation)
    width = ints(insts[0])["width"]
    return dict(spec, op_name="RmsRotary128", heads=width // 128), weighted


def qkv_norm_spec(insts, private=False):
    if [i["op_name"] for i in insts] != ["BinaryF32", "RmsNormF32", "BinaryF32", "RmsNormF32", "BinaryF32"]:
        raise ValueError("QKV normalization program disagrees with disassembly")
    return dict(insts[0], op_name="QkvNorm128Private" if private else "QkvNorm128")


def bias_gelu_spec(insts):
    if ([i["op_name"] for i in insts] != ["BinaryF32", "UnaryF32", "UnaryF32"]
            or ints(insts[0])["flags"] != 2 or ints(insts[0])["op"] != 0
            or [ints(i)["kind"] for i in insts[1:]] != [17, 18]):
        raise ValueError("bias GELU program disagrees with disassembly")
    return dict(insts[0], op_name="BiasGeluBF16")


def sdpa_split_spec(programs, index, padding=None):
    text = ints(programs[index + 2]["insts"][0])["cols"]
    image = ints(programs[index + 3]["insts"][0])["cols"]
    attention = programs[index]["insts"][0]
    dims = ints(attention)
    skipped = padding["skip"] * dims["heads"] * dims["head_width"] if padding else 0
    return dict(idx=attention["idx"], op_name="SplitPackSdpaBF16", skipped=skipped,
                ints=[dict(name="elements", value=text + image), dict(name="image", value=image)])


def upsample_conv_specs(insts):
    if [i["op_name"] for i in insts] != ["CopyColsF32", "CopyColsF32", "Conv2dF32", "UnaryF32"]:
        raise ValueError("upsample convolution differs from its disassembly")
    dims = ints(insts[2])
    geometry = tuple(sorted((dims["in_frames"], dims["in_width"])))
    separate_bias = dims["in_channels"] == 1152 and geometry in ((48, 48), (256, 256), (192, 288))
    if separate_bias:
        conv, output = "Conv2dNHWCBF16", "ConvBiasUnpackBF16"
    else:
        conv, output = "ConvNHWCFusedBias", "ConvCHWUnpackBF16"
    return [dict(insts[2], op_name=op) for op in ("PackFilterBF16", "UpsamplePackBF16", conv, output)]


def rounded_conv_specs(insts):
    if [i["op_name"] for i in insts] != ["Conv2dF32", "UnaryF32"]:
        raise ValueError("rounded convolution differs from its disassembly")
    return [dict(insts[0], op_name=op) for op in
            ("PackFilterBF16", "ConvCHWInputBF16", "ConvNHWCFusedBias", "ConvCHWUnpackBF16")]


def compact_attention(inst, active):
    dims = ints(inst)
    q, kv = dims["q_rows"], dims["kv_rows"]
    if not 0 < active < kv - q:
        raise ValueError("invalid live prefix for rectangular attention")
    dimensions = [dict(i, value=q + active) if i["name"] == "kv_rows" else i for i in inst["ints"]]
    return dict(inst, prefix_capacity=kv - q, ints=dimensions)


def dense_suffix(inst, padding):
    if not padding:
        return inst
    dims = ints(inst)
    rows, skip = padding["rows"], padding["skip"]
    if rows != dims["q_rows"] or rows != dims["kv_rows"] or not 0 <= skip < rows:
        raise ValueError("invalid dense suffix geometry")
    return dict(inst, skipped_rows=skip)


def kv_join_specs(inst):
    base = dict(inst, op_name="JoinKvSdpaBF16")
    if "prefix_capacity" not in inst:
        return [("rectangular KV", base)]
    specs = []
    for name, rows in (("prefix KV", inst["prefix_capacity"]), ("target KV", ints(inst)["q_rows"])):
        dimensions = [dict(i, value=rows) if i["name"] == "kv_rows" else i for i in inst["ints"]]
        specs.append((name, dict(base, ints=dimensions)))
    return specs


def cost(inst, ctx):
    """(bytes, flops, precision) of one instruction."""
    op, i = inst["op_name"], ints(inst)
    g = lambda k, d=0: int(i.get(k, d) or 0)
    if op.startswith("SpatialGroupNorm") or op in ("SpatialSoftmaxBF16", "ChannelNormSiLU", "ShortcutAddBF16"):
        return inst["traffic_bytes"], 0, "fp32"
    if op == "Gemv":
        m, n, k = g("M", 1), g("N"), g("K")
        return n * k * 2 + m * (k + n) * 2, 2 * m * n * k, "bf16"
    if op == "GemvGlu":
        m, n, k = g("M", 1), g("N"), g("K")
        return 2 * n * k * 2 + m * (k + n) * 2, 4 * m * n * k, "bf16"
    if op == "GemvQkv":
        m, k = g("M", 1), g("K")
        n = g("Nq") + g("Nk") + g("Nv")
        return n * k * 2 + m * (k + n) * 2, 2 * m * n * k, "bf16"
    if op == "FlashDecode":
        b, h, kvh, hd = g("n_batch", 1), g("n_head"), g("n_kv_head"), g("hd")
        return max(b, 1) * ctx * kvh * hd * 2 * 2, 4 * max(b, 1) * h * ctx * hd, "fp32"
    if op in ("FlashMerge",):
        return g("n_batch", 1) * g("n_head") * g("nsplit") * g("hd") * 4 * 2, 0, "fp32"
    if op in ("RmsNorm", "AddNorm"):
        return g("rows", 1) * g("feat") * 2 * (4 if op == "AddNorm" else 2), 0, "fp32"
    if op == "HeadNormRope":
        return g("ntok", 1) * g("nhead") * g("hd") * 2 * 2, 0, "fp32"
    if op in ("Embed",):
        return g("ntok", 1) * g("hidden") * 2 * 2, 0, "fp32"
    if op in ("EmbedPosBf16", "EmbedOverlayBf16"):
        return g("rows", 1) * g("width") * 2 * 3, 0, "fp32"
    if op == "Argmax":
        return g("n") * max(g("n_batch"), 1) * 2, 0, "fp32"
    if op == "ArgmaxFin":
        return 1024, 0, "fp32"
    if op == "Gemm":
        m, n, k = g("M"), g("N"), g("K")
        return (n * k + m * k + m * n) * 2, 2 * m * n * k, "bf16"
    if op == "FlashPrefill":
        nq, nkv, h, hd = g("n_q"), g("n_kv"), g("n_head"), g("hd")
        return (nq * h * hd * 2 + nkv * g("n_kv_head") * hd * 2 * 2) * 2, 2 * nq * nkv * h * hd, "bf16"
    if op in ("SplitSwigluBF16PackedOnly", "SplitSwigluBF16InputPackedOnly"):
        elements = g("rows") * g("width")
        return (6 if op == "SplitSwigluBF16InputPackedOnly" else 10) * elements, 5 * elements, "fp32"
    if op == "SplitSwigluF32Gate":
        elements = g("rows") * g("width")
        return 32 * elements, 5 * elements, "fp32"
    if op in ("SplitSwigluBF16", "SplitSwigluBF16Private", "SplitSwigluBF16Packed"):
        elements = g("rows") * g("width")
        return elements * (22 if op.endswith("Packed") else 20 if op.endswith("Private") else 32), elements * 5, "fp32"
    if op in ("JointResidualBF16", "JointResidualOnlyBF16"):
        n = g("items") * g("rows") * g("width")
        return (20 if op == "JointResidualOnlyBF16" else 32) * n, 3 * n, "fp32"
    if op == "RowBiasBF16":
        width, n = g("width"), g("rows") * g("width")
        return 8*n + 4*width, n, "fp32"
    if op == "SplitModulationBF16":
        n = g("width")
        return 4 * (10 + inst.get("group_rows", 2)) * n, n, "fp32"
    if op in ("UnbiasedGatedSkip", "UnbiasedGatedSkipPrivate"):
        groups, rows, width = g("items"), g("rows"), g("width")
        n = groups*rows*width
        return (12 if op.endswith("Private") else 16)*n + 4*width*groups, 2*n, "fp32"
    if op in ("GatedSkip", "GatedSkipPrivate"):
        groups, rows, width = g("items"), g("rows"), g("width")
        n = groups*rows*width
        return (16 if op.endswith("Private") else 20)*n + 4*width*(groups+1), 3*n, "fp32"
    if op in ("BroadcastLayerMod3072", "BroadcastLayerMod3072Private"):
        width = g("feat")
        n = g("rows") * width
        return (8 if op.endswith("Private") else 16) * n + 8 * width, 6 * n, "fp32"
    if op in ("DenseLayerMod3072", "DenseLayerMod3072Private"):
        n = g("rows") * g("feat")
        return (16 if op.endswith("Private") else 24) * n, 6 * n, "fp32"
    if op in ("LayerMod3072", "LayerMod3072Private"):
        groups, rows, width = g("items"), g("rows"), g("width")
        n = groups * rows * width
        return (8 * n + 8 * groups * width if op.endswith("Private") else 16 * n + 12 * groups * width) + 4, 6 * n, "fp32"
    if op.removesuffix("Private") in ("GatedResidual4096", "ScaledNorm4096", "GatedScaledNorm4096"):
        n = g("rows") * 4096
        traffic, work = {"GatedResidual4096": (24, 2), "ScaledNorm4096": (16, 6), "GatedScaledNorm4096": (36, 8)}[op.removesuffix("Private")]
        if op.endswith("Private"):
            traffic -= 8 if op.startswith("GatedScaledNorm") else 4
        repeated_bytes = inst.get("compact_modulators", 0) * 4 * (n - 4096)
        return traffic * n - repeated_bytes, work * n, "fp32"
    if op == "RoundPackBF16":
        return 10 * g("rows") * g("width"), 0, "bf16"
    if op == "RmsRotary128":
        n = g("rows") * g("width")
        # One read, three visible writes, one shared phase table per token, 128 gains.
        traffic = (8 if inst.get("rotary_only") else 16) + 2 * bool(inst.get("pack"))
        return traffic * n + 4 * (n // inst["heads"] + 128), 7 * n, "fp32"
    if op in ("RoundRms128", "RoundRms128Private", "WeightedRoundRms128"):
        n = g("rows") * g("width")
        return (16 if op == "RoundRms128" else 12) * n + 128 * 4, 4 * n, "fp32"
    if op in ("QkvNorm128", "QkvNorm128Private"):
        n = g("rows") * g("width")
        # Read Q/K/V, write V and both normalized and scaled Q/K.
        return (24 if op.endswith("Private") else 32) * n + 4 * (g("width") + 256), 9 * n, "fp32"
    if op in ("BiasGeluBF16", "BiasGeluPackedBF16", "BiasGeluPackedOnly"):
        # Preserve the rounded, biased input and write the rounded GELU output.
        elements = g("rows") * g("width")
        return ({"BiasGeluBF16": 12, "BiasGeluPackedBF16": 14, "BiasGeluPackedOnly": 6}[op]) * elements + 4 * g("width"), 10 * elements, "fp32"
    if op in ("RotaryPairsF32", "RotaryPairsBF16Products", "RotaryPairsComplexFMA"):
        rows, heads, half = g("items"), g("rows"), g("width")
        pairs = rows * heads * half
        return 16 * pairs + 8 * rows * half, 6 * pairs, "fp32"
    if op == "SplitPackSdpaBF16":
        return g("elements") * 10 + g("image") * 2 + 2 * inst.get("skipped", 0), 0, "bf16"
    if op == "PatchConv3dBF16":
        m, n, k = g("M"), g("N"), g("K")
        # cuDNN's selected implicit SGEMM widens BF16 operands for F32 accumulation.
        return 2 * (m * k + n * k + m * n), 2 * m * n * k, "fp32"
    if op == "SplitBiasCast":
        return g("N") * 6, 0, "bf16"
    if op == "SplitOutputCast":
        return g("M") * g("N") * 6, 0, "bf16"
    if op == "SplitBiasBF16":
        m, n, k = g("M"), g("N"), g("K")
        return 2 * ((m + n) * k + m * n + n), 2 * m * n * k, "bf16"
    if op == "PackBF16":
        return g("M") * g("K") * 6, 0, "bf16"
    if op in ("Bf16ProjectionF32", "Bf16ProjectionBF16"):
        m, n, k = g("M"), g("N"), g("K")
        return (m + n) * k * 2 + m * n * (2 if op == "Bf16ProjectionBF16" else 4), 2 * m * n * k, "bf16"
    if op == "DenseGemmF32":
        m, n, k, f = g("M"), g("N"), g("K"), g("flags")
        wbytes = 2 if f & 4 else 4
        prec = "bf16" if f & 8 else ("tf32" if f & 16 else "fp32")
        return n * k * wbytes + m * k * 4 + m * n * 4, 2 * m * n * k, prec
    if op in ("Conv1dF32", "ConvTranspose1dF32"):
        b, tin, cin, cout, kk, s, groups = g("batch", 1), g("in_rows"), g("in_channels"), g("out_channels"), g("kernel"), g("stride", 1), max(g("groups", 1), 1)
        if op == "Conv1dF32":
            pads = g("pads"); pb, pa = pads & 0xFFFF, pads >> 16
            dil = max(g("dilation", 1), 1)
            tout = (tin + pb + pa - dil * (kk - 1) - 1) // max(s, 1) + 1
            flops = 2 * b * tout * cout * (cin // groups) * kk
        else:
            crops = g("crops"); cb, ca = crops & 0xFFFF, crops >> 16
            tout = (tin - 1) * s + kk + g("output_padding") - cb - ca
            flops = 2 * b * tin * cin * (cout // groups) * kk
        by = cout * (cin // groups) * kk * 4 + b * tin * cin * 4 + b * tout * cout * 4 * (2 if present(inst, "residual") else 1)
        return by, flops, ("tf32" if g("flags") & (1 << 13) else "fp32")
    if op in ("PackFilterBF16", "UpsamplePackBF16", "Conv2dNHWCBF16", "ConvBiasUnpackBF16",
              "ConvCHWInputBF16", "ConvNHWCFusedBias", "ConvCHWUnpackBF16"):
        plane = g("in_frames") * g("in_width")
        cin, cout = g("in_channels"), g("out_channels")
        weights = cin * cout * g("kernel")**2
        if op == "PackFilterBF16":
            return 6*weights, 0, "bf16"
        if op == "ConvCHWInputBF16":
            return 6 * plane * cin, 0, "bf16"
        if op == "ConvNHWCFusedBias":
            return 2*(weights + plane*(cin + cout)) + 4*cout, 2*plane*weights + plane*cout, "bf16"
        if op == "ConvCHWUnpackBF16":
            return 6*plane*cout, 0, "fp32"
        if op == "UpsamplePackBF16":
            # Read the unexpanded CHW input, retain both F32 packet destinations and pack NHWC.
            return 9*plane*cin, 0, "bf16"
        if op == "ConvBiasUnpackBF16":
            return 6*plane*cout + 4*cout, plane*cout, "bf16"
        return 2*(weights + plane*(cin+cout)), 2*plane*weights, "bf16"
    if op == "Conv2dF32":
        b, f, w, cin, cout, kk, s = g("batch", 1), g("in_frames"), g("in_width"), g("in_channels"), g("out_channels"), g("kernel"), max(g("stride", 1), 1)
        flags = g("flags")
        width_stride = (flags >> 16) or s
        pad = g("pad_before") + g("pad_after")
        of, ow = (f + pad - kk) // s + 1, (w + pad - kk) // width_stride + 1
        inputs_per_filter = 1 if flags & 1 else cin
        weights = cout * inputs_per_filter * kk * kk
        flops = 2 * max(b, 1) * of * ow * weights
        precision = "bf16" if flags & 256 else ("tf32" if flags & 512 else "fp32")
        return weights * (4 if flags & 64 else 2) + max(b, 1) * (f * w * cin + of * ow * cout) * 4, flops, precision
    if op == "ReduceRowsF32":
        items, rows, width = g("items"), g("rows"), g("width")
        seg_rows = g("seg_rows") or rows
        segs = (rows + seg_rows - 1) // seg_rows
        return items * width * (rows + segs * (2 if g("op") == 4 else 1)) * 4, 0, "fp32"
    if op == "RmsNormF32":
        return g("rows") * g("groups") * g("group_width") * 8, 0, "fp32"
    if op in ("LayerNormF32",):
        return g("rows") * g("feat") * 4 * 2, 0, "fp32"
    if op == "VectorLanguageRMS":
        return inst["traffic_bytes"], 0, "fp32"
    if op in ("PackMaskedGroupedQkv", "MaskedGroupedSdpaBF16"):
        rows, h, hd = g("q_rows"), g("heads"), g("head_width")
        q, kv, mask = rows*h*hd, rows*(h//4)*hd, rows*rows
        if op == "PackMaskedGroupedQkv":
            return 14*q + 12*kv + 6*mask, 0, "fp32"
        return 4*q + 4*kv + 2*mask, 4*h*rows*rows*hd, "bf16"
    if op == "CausalSdpaBF16":
        b, rows, h, hd = g("batch"), g("q_rows"), g("heads"), g("head_width")
        return 8 * b * rows * h * hd, 2 * b * h * rows * (rows + 1) * hd, "bf16"
    if op in ("CastSdpaBF16", "JoinCastSdpaBF16", "JoinKvSdpaBF16", "QueryCastSdpaBF16", "InputCastSdpaBF16", "ProjectedSdpaBF16", "WidenSdpaBF16", "Bf16Sdpa", "EditFa3BF16"):
        b, q, kv, h, hd = g("batch"), g("q_rows"), g("kv_rows"), g("heads"), g("head_width")
        skipped = inst.get("skipped_rows", 0)
        if op == "JoinCastSdpaBF16":
            return b * (10 * (q + 2*kv) - 6 * skipped) * h * hd, 0, "bf16"
        if op == "InputCastSdpaBF16":
            return 6 * b * (q + 2 * kv - 3 * skipped) * h * hd, 0, "bf16"
        q -= skipped
        kv -= skipped
        elements = 2 * b * (q + kv) * h * hd
        if op == "JoinKvSdpaBF16":
            return 20 * b * kv * h * hd, 0, "bf16"
        if op == "QueryCastSdpaBF16":
            return 6 * b * q * h * hd, 0, "bf16"
        if op == "ProjectedSdpaBF16":
            return 8 * b * q * h * hd, 0, "bf16"
        if op == "WidenSdpaBF16":
            return 6 * b * q * h * hd, 0, "bf16"
        if op == "CastSdpaBF16":
            return 6 * elements, 0, "bf16"
        # FA3 also writes one FP32 LSE per live query/head and resets its tile counter.
        extra = 4 * (b * h * q + 1) if op == "EditFa3BF16" else 0
        return 2 * elements + extra, 4 * b * h * q * kv * hd, "bf16"
    if op == "AttentionF32":
        b, q, kv, h, hw = g("batch", 1), g("q_rows"), g("kv_rows"), g("heads"), g("head_width")
        if present(inst, "prefix"):
            kv += g("bias_head_stride")
        return b * (q * 2 + kv * 2) * h * hw * 4, 4 * b * h * q * kv * hw, "fp32"
    if op == "GroupedAttentionF32":
        rows, width, grp = g("rows"), g("width"), g("group_rows")
        return rows * width * 4 * 4, 4 * rows * grp * width, "fp32"
    if op == "UnaryF32":
        return g("rows") * g("width") * 4 * 2, 0, "fp32"
    if op == "BinaryF32":
        return g("items", 1) * g("rows") * g("width") * 4 * 3, 0, "fp32"
    if op == "CopyColsF32":
        return g("items", 1) * g("rows") * g("cols") * 4 * 2, 0, "fp32"
    if op == "GatherRowsF32":
        return g("rows") * g("width") * 4 * (3 if g("flags") & 2 else 2), 0, "fp32"
    if op == "RandF32":
        return g("items", 1) * g("rows") * g("width") * 4, 0, "fp32"
    if op == "CumSumF64":
        return g("items", 1) * g("rows") * g("width") * 4 * 2, 0, "fp32"
    if op in ("ScaledAddF32", "Residual"):
        return g("n") * 4 * 3, 0, "fp32"
    if op == "PackNcfwRowsF32":
        return g("rows") * g("channels") * g("frames") * 4 * 2, 0, "fp32"
    if op == "Glu":
        return g("n") * 2 * 3, 0, "fp32"
    return 0, 0, "fp32"


def roof_us(by, fl, prec):
    return max(by / BW, fl / PEAK[prec]) * 1e6


def language_rms_spec(insts):
    if len(insts) not in (2, 4) or insts[-2]["op_name"] != "RmsNormF32" or insts[-1]["op_name"] != "BinaryF32":
        raise ValueError("language normalization disagrees with disassembly")
    dims = ints(insts[-2])
    rows, width = dims["rows"], dims["group_width"]
    return dict(insts[-2], op_name="VectorLanguageRMS", traffic_bytes=4*(width+(6 if len(insts)==4 else 3)*rows*width))


def traced_sequence(path, graph_count, programs, routes, ceilings, ctx, fa3_only=False):
    """Pair actual graph launches with the instructions or vendor operation they execute."""
    if graph_count < 1:
        raise ValueError("graph count must be positive")
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        graph_api = db.execute(
            "SELECT r.correlationId, r.start, r.end FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
            "JOIN StringIds s ON s.id=r.nameId WHERE s.value='cuGraphLaunch' "
            "ORDER BY r.start DESC LIMIT ?", (graph_count,)
        ).fetchall()
        if len(graph_api) != graph_count:
            raise ValueError("trace has fewer graph launches than requested")
        samples = []
        has_memcpy = db.execute("SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_MEMCPY'").fetchone()
        for correlation, start, end in reversed(graph_api):
            launches = db.execute(
                "SELECT CASE WHEN ? AND n.value LIKE '%FlashAttnFwdSm90%VarlenDynamicPersistentTileScheduler%' "
                "THEN 'FA3 varlen forward' ELSE s.value END, k.start,k.end,k.streamId "
                "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName "
                "LEFT JOIN StringIds n ON n.id=k.demangledName WHERE k.correlationId=? ORDER BY k.start",
                (bool(routes.get("joint_fa3_programs")), correlation)
            ).fetchall()
            if routes.get("joint_fa3_programs"):
                resets = db.execute(
                    "SELECT start,end,streamId FROM CUPTI_ACTIVITY_KIND_MEMSET "
                    "WHERE correlationId=? AND bytes=4 AND value=0", (correlation,)
                ).fetchall()
                launches.extend(("FA3 counter reset", *row) for row in resets)
            if has_memcpy:
                copies = db.execute(
                    "SELECT copyKind,bytes,start,end,streamId FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE correlationId=?",
                    (correlation,)
                ).fetchall()
                for kind, size, begin, finish, stream in copies:
                    if kind != 8:
                        raise ValueError("unexpected host or peer transfer in packet sequence")
                    launches.append((f"DtoD {size} B", begin, finish, stream))
            launches.sort(key=lambda r: r[1])
            # cuBLASLt also clears four-byte counters. Only the clear immediately
            # preceding the selected FA3 kernel belongs to this attention program.
            launches = [row for i, row in enumerate(launches) if row[0] != "FA3 counter reset"
                        or i + 1 < len(launches) and launches[i + 1][0] == "FA3 varlen forward"]
            if not launches or len({r[3] for r in launches}) != 1 or any(r[2] <= r[1] for r in launches):
                raise ValueError("expected one complete, sequential graph launch")
            samples.append((launches, (end-start)/1000))
    finally:
        db.close()

    names = [row[0] for row in samples[0][0]]
    if any([r[0] for r in launches] != names for launches, _ in samples):
        raise ValueError("selected graph launches use different kernels")
    median = statistics.median
    kernels = []
    for i, name in enumerate(names):
        times = [(launch[i][2]-launch[i][1])/1000 for launch, _ in samples]
        kernels.append(dict(name=name, us=median(times)))

    cursor = 0
    def take(prefix, exact=False):
        nonlocal cursor
        if cursor == len(names) or (names[cursor] != prefix if exact else not names[cursor].startswith(prefix)):
            raise ValueError(f"unexpected kernel at index {cursor}, expected {prefix}")
        cursor += 1

    groups = []
    def record(program, label, specs, begin):
        measures = [cost(inst, ctx) for inst in specs]
        if any(not (b or f) for b, f, _ in measures):
            raise ValueError(f"unpriced instructions in program {program}")
        floor = sum(max(b/(ceilings["bw_gbps"]*1e3), f/(ceilings[prec+"_tflops"]*1e6))
                    for b, f, prec in measures)
        measured = median(sum((k[2]-k[1])/1000 for k in launch[begin:cursor]) for launch, _ in samples)
        groups.append(dict(program=program, route=label, kernels=kernels[begin:cursor],
                           us=measured, floor_us=floor, floor_pct=100*floor/measured))

    if fa3_only:
        positions = [i for i, name in enumerate(names) if name == "FA3 varlen forward"]
        declared = routes.get("joint_fa3_programs", [])
        if not declared or len(set(declared)) != len(declared) or len(positions) != len(declared):
            raise ValueError("FA3 trace and declared stage count disagree")
        for program, position in zip(declared, positions):
            if program not in routes.get("bf16_sdpa_programs", []) or not position:
                raise ValueError("FA3 requires signed BF16 SDPA and a captured tile counter reset")
            [inst] = programs[program]["insts"]
            if inst["op_name"] != "AttentionF32":
                raise ValueError("FA3 stage differs from its disassembly")
            cursor = position - 1
            take("FA3 counter reset", exact=True)
            take("FA3 varlen forward", exact=True)
            spec = dense_suffix(inst, routes.get("attention_padding"))
            record(program, "FlashAttention-3 joint BF16", [dict(spec, op_name="EditFa3BF16")], position - 1)
        return dict(scope="joint_fa3", graphs=graph_count, groups=groups)

    private = set(routes.get("elided_intermediate_programs", []))
    private.update(set(routes.get("block_output_only_programs", [])) & set(routes.get("layer_mod_programs", [])))
    joined = set(routes.get("joined_sdpa_programs", []))
    kv_joined = set(routes.get("kv_joined_sdpa_programs", []))
    direct = set(routes.get("direct_qkv_programs", []))
    rms_rotary = set(routes.get("rms_rotary_programs", []))
    joined_copies = {index - offset for index in joined for offset in range(1, 7)}
    joined_copies.update(i-offset for i in kv_joined for offset in range(1, 5))
    joined_copies.update(index + 1 for index in rms_rotary)
    projected = set(routes.get("sdpa_projection_programs", []))
    joined_copies.update(i + 1 for i in projected)
    split_sdpa = set(routes.get("split_sdpa_programs", []))
    joined_copies.update(index+offset for index in split_sdpa for offset in (1, 2, 3))
    for index in routes.get("program_indices", range(len(programs))):
        if index in joined_copies:
            continue
        insts = programs[index]["insts"]
        begin = cursor
        if index in routes.get("vision_patch_conv_programs", []):
            stages = (
                (("region_transform", "plow_narrow_bf16_v1"), "PackBF16", "Patch input cast"),
                ("implicit_convolveNd_sgemm", "PatchConv3dBF16", "cuDNN patch projection"),
                (("region_transform", "plow_widen_bf16_v1"), "SplitOutputCast", "Patch output cast"),
            )
            for symbol, op, label in stages:
                begin = cursor
                take(symbol)
                record(index, label, [dict(insts[0], op_name=op)], begin)
            continue
        if index in routes.get("language_rms_programs", []):
            take("plow_language_rms3584_v1", exact=True)
            record(index, "Plow language RMS and gain", [language_rms_spec(insts)], begin)
            continue
        if index in routes.get("masked_gqa_programs", []):
            stages = (("plow_masked_gqa32x8_pack_v1", "PackMaskedGroupedQkv", "Pack grouped Q/K/V, expand K/V and cast request mask"),
                      (("cudnn_generated_", "flash"), "MaskedGroupedSdpaBF16", "cuDNN masked grouped attention"),
                      ("plow_widen_bf16_v1", "WidenSdpaBF16", "Widen grouped context"))
            for symbol, op, label in stages:
                begin = cursor
                take(symbol)
                record(index, label, [dict(insts[-1], op_name=op)], begin)
            continue
        if index in routes.get("causal_sdpa_programs", []):
            stages = (
                ("plow_causal_qkv128_bf16_v1", "InputCastSdpaBF16", "Reorder and pack causal QKV"),
                (("cudnn_generated_", "flash"), "CausalSdpaBF16", "cuDNN causal attention"),
                ("plow_widen_bf16_v1", "WidenSdpaBF16", "Widen causal context"),
            )
            for symbol, op, label in stages:
                begin = cursor
                take(symbol)
                record(index, label, [dict(insts[0], op_name=op)], begin)
            continue
        if index in routes.get("vector_rms_programs", []):
            take(("plow_norm_vec4_v1", "plow_norm_vec4_128_v1", "plow_norm_vec4_2560_v1"))
            record(index, "Plow vector RMS", insts, begin)
            continue
        if index in routes.get("split_bias_projection_programs", []):
            stages = (
                (("region_transform", "plow_narrow_bf16_v1"), "PackBF16", "Input cast"),
                (("region_transform", "plow_narrow_bf16_v1"), "SplitBiasCast", "Bias cast"),
                ("Kernel2", "SplitBiasBF16", "cuBLASLt BF16 bias projection"),
                (("region_transform", "plow_widen_bf16_v1"), "SplitOutputCast", "Output cast"),
            )
            for symbol, op, label in stages:
                begin = cursor
                take(symbol)
                record(index, label, [dict(insts[0], op_name=op)], begin)
            continue
        if index in routes.get("bf16_projection_programs", []):
            if len(insts) != 1 or insts[0]["op_name"] != "DenseGemmF32":
                raise ValueError("projection program disagrees with disassembly")
            if index not in routes.get("reused_bf16_inputs", []) and index not in routes.get("gelu_packed_inputs", []) and index not in routes.get("swiglu_packed_inputs", []) and index-4 not in split_sdpa and index-2 not in projected:
                native = cursor < len(names) and "plow_narrow_bf16_v1" in names[cursor]
                take(("region_transform_", "plow_narrow_bf16_v1"))
                record(index, "Plow input cast" if native else "cuBLASLt input cast", [dict(insts[0], op_name="PackBF16")], begin)
                begin = cursor
            take(("nvjet_", "ampere_", "sm90_"))
            if cursor < len(names) and names[cursor].startswith("splitKreduce"):
                take("splitKreduce")
            output = "Bf16ProjectionBF16" if index in routes.get("bf16_swiglu_expansions", []) else "Bf16ProjectionF32"
            record(index, "cuBLASLt projection", [dict(insts[0], op_name=output)], begin)
        elif index in routes.get("bf16_sdpa_programs", []):
            if len(insts) != 1 or insts[0]["op_name"] != "AttentionF32":
                raise ValueError("SDPA program disagrees with disassembly")
            insts = [dense_suffix(insts[0], routes.get("attention_padding"))]
            dims = ints(insts[0])
            casts = [("Q", "q_rows"), ("K", "kv_rows"), ("V", "kv_rows")]
            if index in routes.get("compact_sdpa_programs", []):
                active = routes["active_prefix_rows"]
                insts = [compact_attention(insts[0], active)]
                dims["prefix_rows"] = active
                casts = [("Q", "q_rows"), ("K prefix", "prefix_rows"), ("K target", "q_rows"),
                         ("V prefix", "prefix_rows"), ("V target", "q_rows")]
            if index in direct:
                casts = []
            if index in joined:
                narrow = index in routes.get("narrow_join_programs", [])
                take("plow_sdpa_join_narrow_v1" if narrow else "plow_sdpa_join_bf16_v1")
                op = "InputCastSdpaBF16" if narrow else "JoinCastSdpaBF16"
                record(index, "Plow joint QKV cast", [dict(insts[0], op_name=op)], begin)
                casts = []
            if index in kv_joined:
                take("plow_narrow_bf16_v1")
                record(index, "Q cast", [dict(insts[0], op_name="QueryCastSdpaBF16")], begin)
                for name, spec in kv_join_specs(insts[0]):
                    begin = cursor
                    take("plow_sdpa_kv_join_v1")
                    record(index, f"Plow {name} join and cast", [spec], begin)
                casts = []
            for role, rows in casts + [("attention", None), ("output", "q_rows")]:
                begin = cursor
                if role == "output" and index in split_sdpa:
                    take("plow_sdpa_split_bf16_v1")
                    record(index, "Plow joint output split and image pack", [sdpa_split_spec(programs, index, routes.get("attention_padding"))], begin)
                elif role == "output" and index in projected:
                    take("plow_sdpa_projection_output_v1")
                    record(index, "Plow attention output and projection pack", [dict(insts[0], op_name="ProjectedSdpaBF16")], begin)
                elif rows is None:
                    if index in routes.get("joint_fa3_programs", []):
                        take("FA3 counter reset", exact=True)
                        take("FA3 varlen forward", exact=True)
                        op = "EditFa3BF16"
                        backend = "FlashAttention-3 joint BF16"
                    else:
                        take("cudnn")
                        backend = "cuDNN SDPA"
                        op = "Bf16Sdpa"
                    record(index, backend, [dict(insts[0], op_name=op)], begin)
                else:
                    take(("region_transform_", "plow_widen_bf16_v1" if role == "output" else "plow_narrow_bf16_v1"))
                    count = dims["batch"]*(dims[rows] - insts[0].get("skipped_rows", 0))*dims["heads"]*dims["head_width"]
                    spec = dict(op_name="PackBF16", ints=[dict(name="M", value=1), dict(name="K", value=count)])
                    record(index, f"{role} cast", [spec], begin)
        elif index in routes.get("bf16_spatial_softmax_programs", []):
            take("plow_spatial_softmax_bf16_v1")
            record(index, "Plow spatial softmax", [spatial_softmax_spec(insts)], begin)
        elif index in routes.get("shortcut_add_programs", []):
            take("plow_shortcut_add_bf16_v1")
            record(index, "Plow shortcut rearrangement and add", [shortcut_add_spec(insts)], begin)
        elif index in routes.get("channel_norm_programs", []):
            take("plow_channel_norm_" + str(ints(insts[1])["rows"]) + "_v1")
            record(index, "Plow channel normalization and SiLU", [channel_norm_spec(insts)], begin)
        elif index in routes.get("spatial_group_norm_programs", []):
            for symbol, spec in zip(("partial", "finish", "partial", "finish", "apply"), spatial_norm_specs(insts)):
                begin = cursor
                take("plow_spatial_norm_" + symbol + "_v1")
                record(index, spec["op_name"], [spec], begin)
        elif index in routes.get("upsample_conv_programs", []) or index in routes.get("rounded_conv_programs", []):
            if index in routes.get("rounded_conv_programs", []):
                specs = rounded_conv_specs(insts)
                symbols = ("plow_conv_nchw_filter_v1", "plow_conv_nchw_input_v1", None, "plow_conv_chw_output_v1")
                input_label = "Plow CHW input pack"
                conv_label, out_label = "cuDNN BF16 convolution and bias", "Plow CHW unpack"
            else:
                specs = upsample_conv_specs(insts)
                symbols = ("plow_conv_filter_pack_v1", "plow_conv_upsample2_pack_v1", None, "plow_conv_chw_output_v1")
                input_label = "Plow upsample and pack"
                if specs[2]["op_name"] == "ConvNHWCFusedBias":
                    conv_label, out_label = "cuDNN BF16 convolution and bias", "Plow CHW unpack"
                else:
                    conv_label, out_label = "cuDNN BF16 convolution", "Plow bias and unpack"
            for label, prefix, spec in zip(("Plow filter pack", input_label, conv_label, out_label),
                                           symbols, specs):
                begin = cursor
                if prefix is None:
                    while cursor < len(names) and not names[cursor].startswith(symbols[-1]):
                        cursor += 1
                    if begin == cursor:
                        raise ValueError("missing cuDNN convolution kernel")
                else:
                    take(prefix)
                record(index, label, [spec], begin)
        elif index in routes.get("swiglu_f32_gate_programs", []):
            take("plow_swiglu_f32_gate_v1")
            record(index, "Plow split SwiGLU with FP32 gate", [swiglu_f32_gate_spec(insts)], begin)
        elif index in routes.get("swiglu_programs", []):
            packed = index + 1 in routes.get("swiglu_packed_inputs", [])
            only = index in routes.get("packed_only_swiglu_programs", [])
            bf16_input = index - 1 in routes.get("bf16_swiglu_expansions", [])
            take("plow_swiglu_bf16_input_pack_v1" if bf16_input else "plow_swiglu_pack_only_v1" if only else "plow_swiglu_pack_bf16_v1" if packed else "plow_swiglu_bf16_private_v1" if index in private else "plow_swiglu_bf16_v1")
            record(index, "Plow split SwiGLU", [swiglu_spec(insts, index in private, packed, only, bf16_input)], begin)
        elif index in routes.get("row_bias_programs", []):
            take("plow_row_bias_bf16_v1")
            record(index, "Plow row bias", [dict(insts[0],op_name="RowBiasBF16")], begin)
        elif index in routes.get("split_modulation_programs", []):
            spec = split_modulation_spec(insts)
            take("plow_split_modulation_bf16_v1" if spec["group_rows"] == 2 else "plow_grouped_modulation_bf16_v1")
            record(index, "Plow modulation slices", [spec], begin)
        elif index in routes.get("joint_residual_programs", []):
            only = index in routes.get("block_output_only_programs", [])
            take("plow_joint_residual_only_v1" if only else "plow_joint_residual_bf16_v1", exact=True)
            spec = joint_residual_spec(insts)
            record(index, "Plow joint residual", [dict(spec, op_name="JointResidualOnlyBF16") if only else spec], begin)
        elif index in routes.get("gated_skip_programs", []):
            for spec in gated_skip_specs(insts, index in private):
                begin = cursor
                unbiased = spec["op_name"].startswith("Unbiased")
                take("plow_unbiased_gated_skip_bf16_v1" if unbiased else "plow_gated_skip_bf16_v1")
                record(index, "Plow gated residual", [spec], begin)
        elif index in routes.get("layer_mod_programs", []):
            if ints(insts[0]).get("flags", 0) == 1025:
                take("plow_eager_layer_mod3072_private_v1" if index in private else "plow_eager_layer_mod3072_v1")
            elif len(insts) == 3:
                take("plow_dense_layer_mod3072_private_v1" if index in private else "plow_dense_layer_mod3072_v1")
            else:
                take("plow_layer_mod3072_private_v1" if index in private else ("plow_layer_mod3072_v1", "plow_layer_mod3072_v2"))
            record(index, "Plow LayerNorm modulation", [layer_mod_spec(insts, index in private)], begin)
        elif index in routes.get("row_mod_programs", []):
            spec = row_mod_spec(insts, index in private)
            compact = "_compact" if spec["compact_modulators"] else ""
            visibility = "_private" if index in private else ""
            take(f"plow_row_mod4096{compact}{visibility}_v1", exact=True)
            record(index, spec["op_name"] + (" (compact)" if compact else ""), [spec], begin)
        elif index in routes.get("round_bf16_programs", []):
            if len(insts) != 1 or insts[0]["op_name"] != "UnaryF32" or ints(insts[0])["kind"] != 18:
                raise ValueError("BF16 rounding disagrees with disassembly")
            if index + 1 in direct:
                take("plow_round_pack_bf16_v1")
                record(index, "Plow V rounding and attention pack", [dict(insts[0], op_name="RoundPackBF16")], begin)
            else:
                take("plow_round_bf16_v1")
                record(index, "Plow BF16 rounding", insts, begin)
        elif index in rms_rotary:
            spec, weighted = rms_rotary_spec(insts, programs[index + 1]["insts"])
            spec["rotary_only"] = index in routes.get("rotary_only_programs", [])
            spec["pack"] = index + 7 in direct or index + 4 in direct
            if spec["pack"]:
                take("plow_weighted_rotary_only_pack_v1" if spec["rotary_only"] else "plow_weighted_rotary_pack_v1")
            elif spec["rotary_only"]:
                take("plow_weighted_rotary_only_v1")
            else:
                take("plow_weighted_rms_rotary128_v1" if weighted else "plow_rms_rotary128_v1")
            record(index, "Fused RMS normalization and rotary", [spec], begin)
        elif index in routes.get("round_rms_programs", []):
            spec = round_rms_spec(insts, index in private)
            if spec["op_name"] == "WeightedRoundRms128":
                take("plow_weighted_round_rms128_f32_v1")
            else:
                take("plow_round_rms128_private_v1" if index in private else "plow_round_rms128_v1")
            record(index, "Plow rounded head normalization", [spec], begin)
        elif index in routes.get("qkv_norm_programs", []):
            eager = any(i["op_name"] == "RmsNormF32" and ints(i).get("flags", 0) == 1026 for i in insts)
            prefix = "plow_eager_qkv_norm128" if eager else "plow_qkv_norm128"
            take(prefix + ("_private_v1" if index in private else "_v1"))
            record(index, "Plow QKV head normalization", [qkv_norm_spec(insts, index in private)], begin)
        elif index in routes.get("bias_gelu_programs", []):
            spec = bias_gelu_spec(insts)
            if index in routes.get("packed_only_gelu_programs", []):
                take("plow_gelu_pack_only_v1")
                record(index, "Plow bias GELU to BF16", [dict(spec, op_name="BiasGeluPackedOnly")], begin)
            elif index + 1 in routes.get("gelu_packed_inputs", []):
                take("plow_gelu_pack_bf16_v1")
                record(index, "Plow bias GELU and pack", [dict(spec, op_name="BiasGeluPackedBF16")], begin)
            else:
                take("plow_bias_gelu_bf16_v1")
                record(index, "Plow bias GELU", [spec], begin)
        elif index in routes.get("rotary_pairs_programs", []):
            spec = rotary_spec(insts)
            name, label = {
                "RotaryPairsBF16Products": ("plow_rotary_pairs_bf16_v1", "Plow BF16-product rotary"),
                "RotaryPairsF32": ("plow_rotary_pairs_f32_v1", "Plow rotary"),
                "RotaryPairsComplexFMA": ("plow_rotary_complex_fma_v1", "Plow complex-FMA rotary"),
            }[spec["op_name"]]
            take(name)
            record(index, label, [spec], begin)
        elif index in routes.get("d2d_copy_programs", []):
            if len(insts) != 1 or insts[0]["op_name"] != "CopyColsF32":
                raise ValueError("copy program disagrees with disassembly")
            dims = ints(insts[0])
            size = dims["rows"] * dims["cols"] * 4
            if cursor == len(names) or names[cursor] != f"DtoD {size} B":
                raise ValueError("D2D copy byte count disagrees with disassembly")
            cursor += 1
            record(index, "CUDA D2D copy", insts, begin)
        else:
            take("interp_")
            record(index, "Plow interpreter", insts, begin)
    if cursor != len(names):
        raise ValueError("trace has unmatched kernels")
    # Device timestamps can overlap at launch boundaries, even within one stream.
    def timeline(launch):
        first = end = launch[0][1]
        gaps = 0
        for _, start, stop, _ in launch:
            gaps += max(0, start-end)
            end = max(end, stop)
        return (end-first)/1000, (end-first-gaps)/1000

    span, busy = zip(*(timeline(launch) for launch, _ in samples))
    return dict(graphs=graph_count, kernels_per_graph=sum(not n.startswith("DtoD ") and n != "FA3 counter reset" for n in names),
                fa3_counter_resets_per_graph=names.count("FA3 counter reset"),
                copies_per_graph=sum(n.startswith("DtoD ") for n in names),
                host_graph_launch_us=median(t for _, t in samples),
                device_span_us=median(span), device_busy_us=median(busy),
                inter_kernel_gap_us=median(s-b for s, b in zip(span, busy)), groups=groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("disasm")
    ap.add_argument("program", type=int)
    ap.add_argument("measure")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--label", default="")
    ap.add_argument("--json")
    ap.add_argument("--ceilings", help="use measured bw_gbps and precision-specific tflops")
    ap.add_argument("--sequence", action="store_true",
                    help="price all instructions against one whole-packet packet_bench --seq timing")
    ap.add_argument("--nsys", help="Nsight Systems SQLite trace of the same --seq packet")
    ap.add_argument("--graphs", type=int, help="number of final warmed graph replays to measure")
    ap.add_argument("--joint-fa3-only", action="store_true",
                    help="measure signed FA3 stages and their counter resets inside a complete traced sequence")
    a = ap.parse_args()
    if (a.joint_fa3_only or a.nsys or a.graphs is not None) and not (a.nsys and a.graphs and a.sequence and a.ceilings and a.json):
        ap.error("kernel trace requires --nsys, --graphs, --sequence, --ceilings and --json")
    d = load(a.disasm)
    rows = [json.loads(l) for l in open(a.measure) if l.startswith("{")]
    if a.sequence:
        if len(rows) != 1:
            ap.error("--sequence needs one sequence timing")
        indices = rows[0].get("program_indices", list(range(len(d["programs"]))))
        for producer in rows[0].get("bf16_swiglu_expansions", []):
            if indices.count(producer) != 1 or indices.count(producer + 1) != 1:
                ap.error("BF16 expansion requires unambiguous producer and split occurrences")
        if (not isinstance(indices,list) or len(indices) != rows[0].get("programs")
                or any(type(i) is not int or not 0 <= i < len(d["programs"]) for i in indices)):
            ap.error("sequence program indices do not match the disassembly")
        if a.joint_fa3_only:
            with open(a.ceilings) as source:
                ceilings = json.load(source)
            result = traced_sequence(a.nsys, a.graphs, d["programs"], rows[0], ceilings, a.ctx, fa3_only=True)
            with open(a.json, "w") as target:
                json.dump(result, target, indent=2)
            return
        total, skeleton = rows[0]["us"], 0.0
        projections = set(rows[0].get("bf16_projection_programs", []))
        reused = set(rows[0].get("reused_bf16_inputs", []))
        packed_gelu = set(rows[0].get("gelu_packed_inputs", []))
        packed_swiglu = set(rows[0].get("swiglu_packed_inputs", []))
        if reused & packed_gelu or not (reused | packed_gelu).issubset(projections):
            ap.error("shared input needs a measured BF16 projection")
        sdpa = set(rows[0].get("bf16_sdpa_programs", []))
        if not set(rows[0].get("joint_fa3_programs", [])).issubset(sdpa):
            ap.error("FlashAttention-3 needs a measured BF16 SDPA program")
        joined = set(rows[0].get("joined_sdpa_programs", []))
        if not set(rows[0].get("narrow_join_programs", [])).issubset(joined):
            ap.error("narrow-only join requires the measured joint SDPA route")
        kv_joined = set(rows[0].get("kv_joined_sdpa_programs", []))
        if not kv_joined.issubset(sdpa) or kv_joined & joined:
            ap.error("rectangular KV join needs distinct SDPA programs")
        joined_copies = {index - offset for index in joined for offset in range(1, 7)}
        joined_copies.update(i-offset for i in kv_joined for offset in range(1, 5))
        projected = set(rows[0].get("sdpa_projection_programs", []))
        if not projected.issubset(sdpa) or projected & joined or any(i+1 not in indices or i+2 not in projections for i in projected):
            ap.error("projected SDPA requires a consecutive rounding and projection")
        joined_copies.update(i+1 for i in projected)
        split_sdpa = set(rows[0].get("split_sdpa_programs", []))
        joined_copies.update(index+offset for index in split_sdpa for offset in (1, 2, 3))
        if not split_sdpa.issubset(joined) or not joined.issubset(sdpa) or not joined_copies.issubset(indices):
            ap.error("joined SDPA requires six preceding copy programs")
        rotary = set(rows[0].get("rotary_pairs_programs", []))
        swiglu = set(rows[0].get("swiglu_programs", []))
        gelu = set(rows[0].get("bias_gelu_programs", []))
        row_mod = set(rows[0].get("row_mod_programs", []))
        round_rms = set(rows[0].get("round_rms_programs", []))
        qkv = set(rows[0].get("qkv_norm_programs", []))
        layer_mod = set(rows[0].get("layer_mod_programs", []))
        row_bias=set(rows[0].get("row_bias_programs",[]))
        split_modulation=set(rows[0].get("split_modulation_programs",[]))
        joint_residual = set(rows[0].get("joint_residual_programs", []))
        gated_skip = set(rows[0].get("gated_skip_programs", []))
        only = set(rows[0].get("block_output_only_programs", []))
        if not only.issubset(layer_mod | joint_residual):
            ap.error("block output elision requires measured normalization or residual programs")
        private = set(rows[0].get("elided_intermediate_programs", [])) | (only & layer_mod)
        shortcuts = set(rows[0].get("shortcut_add_programs", []))
        channel_norm = set(rows[0].get("channel_norm_programs", []))
        if not private.issubset(gated_skip | qkv | layer_mod | swiglu | row_mod | round_rms | channel_norm | shortcuts):
            ap.error("elided intermediates require a measured native program")
        spatial_softmax = set(rows[0].get("bf16_spatial_softmax_programs", []))
        spatial_norm = set(rows[0].get("spatial_group_norm_programs", []))
        rounded_conv = set(rows[0].get("rounded_conv_programs", []))
        upsample_conv = set(rows[0].get("upsample_conv_programs", []))
        route_sets = [set(rows[0].get("language_rms_programs", [])), set(rows[0].get("causal_sdpa_programs", [])), set(rows[0].get("vision_patch_conv_programs", [])), set(rows[0].get("vector_rms_programs", [])), set(rows[0].get("split_bias_projection_programs", [])), shortcuts, joint_residual, rounded_conv, upsample_conv, spatial_softmax, spatial_norm, channel_norm, projections, sdpa, rotary, gelu, row_bias, split_modulation, gated_skip, qkv, row_mod, round_rms, layer_mod, swiglu, set(rows[0].get("d2d_copy_programs", []))]
        routes = set().union(*route_sets)
        if not routes.issubset(indices) or len(routes) != sum(map(len,route_sets)):
            ap.error("vendor and native route indices must be unique and part of the measured sequence")
        direct = set(rows[0].get("direct_qkv_programs", []))
        rms_rotary = set(rows[0].get("rms_rotary_programs", []))
        joined_copies.update(index + 1 for index in rms_rotary)
        ops = []
        for index in indices:
            insts = d["programs"][index]["insts"]
            if index in joined_copies:
                continue
            if index in rows[0].get("language_rms_programs", []):
                insts = [language_rms_spec(insts)]
            elif index in rows[0].get("masked_gqa_programs", []):
                insts = [dict(insts[-1], op_name=op) for op in ("PackMaskedGroupedQkv", "MaskedGroupedSdpaBF16", "WidenSdpaBF16")]
            elif index in rows[0].get("causal_sdpa_programs", []):
                if len(insts) != 1 or insts[0]["op_name"] != "AttentionF32" or ints(insts[0])["flags"] != 1:
                    ap.error("causal SDPA disagrees with disassembly")
                insts = [dict(insts[0], op_name=op) for op in ("InputCastSdpaBF16", "CausalSdpaBF16", "WidenSdpaBF16")]
            elif index in rows[0].get("vision_patch_conv_programs", []):
                if len(insts) != 1 or insts[0]["op_name"] != "DenseGemmF32":
                    ap.error("patch projection disagrees with disassembly")
                insts = [dict(insts[0], op_name=op) for op in
                         ("PackBF16", "PatchConv3dBF16", "SplitOutputCast")]
            elif index in rows[0].get("split_bias_projection_programs", []):
                if len(insts) != 1 or insts[0]["op_name"] != "DenseGemmF32":
                    ap.error("split bias projection disagrees with disassembly")
                insts = [dict(insts[0], op_name=op) for op in
                         ("PackBF16", "SplitBiasCast", "SplitBiasBF16", "SplitOutputCast")]
            elif index in projections:
                if len(insts) != 1 or insts[0]["op_name"] != "DenseGemmF32":
                    ap.error("measured projection differs from its disassembly")
                output = "Bf16ProjectionBF16" if index in rows[0].get("bf16_swiglu_expansions", []) else "Bf16ProjectionF32"
                stages = (output,) if index in reused or index in packed_gelu or index in packed_swiglu or index-4 in split_sdpa or index-2 in projected else ("PackBF16", output)
                insts = [dict(insts[0], op_name=op) for op in stages]
            elif index in sdpa:
                if len(insts) != 1 or insts[0]["op_name"] != "AttentionF32":
                    ap.error("measured SDPA differs from its disassembly")
                insts = [dense_suffix(insts[0], rows[0].get("attention_padding"))]
                if index in rows[0].get("compact_sdpa_programs", []):
                    insts = [compact_attention(insts[0], rows[0]["active_prefix_rows"])]
                if index in direct:
                    output = "ProjectedSdpaBF16" if index in projected else "WidenSdpaBF16"
                    stages = ("Bf16Sdpa", output)
                elif index in kv_joined:
                    output = "ProjectedSdpaBF16" if index in projected else "WidenSdpaBF16"
                    stages = ("QueryCastSdpaBF16", "JoinKvSdpaBF16", "Bf16Sdpa", output)
                elif index in projected:
                    stages = ("InputCastSdpaBF16", "Bf16Sdpa", "ProjectedSdpaBF16")
                elif index in joined:
                    prep = "InputCastSdpaBF16" if index in rows[0].get("narrow_join_programs", []) else "JoinCastSdpaBF16"
                    stages = (prep, "Bf16Sdpa", "WidenSdpaBF16")
                else:
                    stages = ("CastSdpaBF16", "Bf16Sdpa")
                attention = insts[0]
                insts = []
                for op in stages:
                    if op == "Bf16Sdpa" and index in rows[0].get("joint_fa3_programs", []):
                        op = "EditFa3BF16"
                    if op == "JoinKvSdpaBF16":
                        insts.extend(spec for _, spec in kv_join_specs(attention))
                    else:
                        insts.append(dict(attention, op_name=op))
                if index in split_sdpa:
                    insts[-1] = sdpa_split_spec(d["programs"], index, rows[0].get("attention_padding"))
            elif index in spatial_softmax:
                insts = [spatial_softmax_spec(insts)]
            elif index in shortcuts:
                insts = [shortcut_add_spec(insts)]
            elif index in channel_norm:
                insts = [channel_norm_spec(insts)]
            elif index in spatial_norm:
                insts = spatial_norm_specs(insts)
            elif index in rounded_conv:
                insts = rounded_conv_specs(insts)
            elif index in upsample_conv:
                insts = upsample_conv_specs(insts)
            elif index in rows[0].get("swiglu_f32_gate_programs", []):
                insts = [swiglu_f32_gate_spec(insts)]
            elif index in swiglu:
                insts = [swiglu_spec(insts, index in private, index+1 in packed_swiglu, index in rows[0].get("packed_only_swiglu_programs", []), index-1 in rows[0].get("bf16_swiglu_expansions", []))]
            elif index in row_bias:
                insts = [dict(insts[0],op_name="RowBiasBF16")]
            elif index in split_modulation:
                insts = [split_modulation_spec(insts)]
            elif index in joint_residual:
                spec = joint_residual_spec(insts)
                insts = [dict(spec, op_name="JointResidualOnlyBF16") if index in rows[0].get("block_output_only_programs", []) else spec]
            elif index in gated_skip:
                insts = gated_skip_specs(insts, index in private)
            elif index in layer_mod:
                insts = [layer_mod_spec(insts, index in private)]
            elif index in row_mod:
                insts = [row_mod_spec(insts, index in private)]
            elif index in rms_rotary:
                spec, _ = rms_rotary_spec(insts, d["programs"][index + 1]["insts"])
                spec["rotary_only"] = index in rows[0].get("rotary_only_programs", [])
                spec["pack"] = index + 7 in direct or index + 4 in direct
                insts = [spec]
            elif index + 1 in direct and index in rows[0].get("round_bf16_programs", []):
                insts = [dict(insts[0], op_name="RoundPackBF16")]
            elif index in round_rms:
                insts = [round_rms_spec(insts, index in private)]
            elif index in qkv:
                insts = [qkv_norm_spec(insts, index in private)]
            elif index in gelu:
                spec = bias_gelu_spec(insts)
                if index in rows[0].get("packed_only_gelu_programs", []):
                    spec = dict(spec, op_name="BiasGeluPackedOnly")
                elif index + 1 in packed_gelu:
                    spec = dict(spec, op_name="BiasGeluPackedBF16")
                insts = [spec]
            elif index in rotary:
                insts = [rotary_spec(insts)]
            ops.extend((inst, None) for inst in insts)
    elif rows and "role" in rows[0]:
        # --each: one program per op; programs indexed by the measured program numbers.
        insts = [(d["programs"][r["program"]]["insts"][0], r["us"]) for r in rows]
        skeleton, total = 0.0, sum(u for _, u in insts)
        ops = [(inst, us) for inst, us in insts]
    else:
        prog = d["programs"][a.program]["insts"]
        key = "us" if "us" in rows[0] else "ms"
        scale = 1.0 if key == "us" else 1000.0
        t = {r["cap"]: r[key] * scale for r in rows}
        skeleton = t.get(0, 0.0)
        total = t.get(-1, t.get(len(prog), max(t.values())))
        ops = [(inst, max(t.get(n + 1, 0) - t.get(n, 0), 0.0)) for n, inst in enumerate(prog) if n + 1 in t and n in t]
    per = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])
    out = []
    ceilings = json.load(open(a.ceilings)) if a.ceilings else None
    for inst, us in ops:
        by, fl, prec = cost(inst, a.ctx)
        if ceilings:
            if not by and not fl:
                ap.error(f"no cost model for {inst['op_name']}")
            r = max(by / (ceilings["bw_gbps"] * 1e9),
                    fl / (ceilings[prec + "_tflops"] * 1e12) if fl else 0.0) * 1e6
        else:
            r = roof_us(by, fl, prec)
        kind = inst["op_name"] + ("" if prec == "fp32" or fl == 0 else f"[{prec}]")
        p = per[kind]
        p[0] += 1; p[1] += us or 0.; p[2] += r; p[3] += by; p[4] += fl
        out.append(dict(idx=inst["idx"], op=inst["op_name"], us=us, roof_us=r, bytes=by, flops=fl, prec=prec))
    roof_total = sum(o["roof_us"] for o in out)
    print(f"## {a.label}: measured {total:.0f} us (skeleton {skeleton:.0f} us), roofline {roof_total:.0f} us "
          f"-> {100 * roof_total / max(total, 1e-9):.1f}% of roofline")
    if a.sequence:
        for kind, (count, _, floor, _, _) in sorted(per.items(), key=lambda row: -row[1][2]):
            print(f"{kind:28s} {count:4d} instructions {floor:9.1f} us floor")
        if a.json:
            result = dict(label=a.label, total_us=total, roof_us=roof_total, ops=out)
            if a.nsys:
                result["trace"] = traced_sequence(a.nsys, a.graphs, d["programs"], rows[0], ceilings, a.ctx)
            with open(a.json, "w") as f:
                json.dump(result, f)
        return
    print(f"{'op':28s} {'n':>4s} {'us':>9s} {'roof_us':>9s} {'%roof':>6s} {'GB/s':>7s} {'TFLOP/s':>8s} {'%time':>6s}")
    for k, (n, us, r, by, fl) in sorted(per.items(), key=lambda x: -x[1][1]):
        print(f"{k:28s} {n:4d} {us:9.1f} {r:9.1f} {100 * r / max(us, 1e-9):6.1f} {by / max(us, 1e-9) / 1e3:7.0f} "
              f"{fl / max(us, 1e-9) / 1e6:8.2f} {100 * us / max(total, 1e-9):6.1f}")
    if a.json:
        json.dump(dict(label=a.label, total_us=total, skeleton_us=skeleton, roof_us=roof_total, ops=out), open(a.json, "w"))


if __name__ == "__main__":
    main()
