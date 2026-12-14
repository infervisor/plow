import unittest

from roofline import tpu_decoder_metrics, tpu_decoder_stage, tpu_encoder_metrics


class TpuBlockRoofline(unittest.TestCase):
    def test_stage_skips_gathered_table_and_counts_batched_dots(self):
        args = [dict(name="in.tokens", kind="step", dtype="s32", shape=[4]),
                dict(name="embed", kind="weight", dtype="bf16", shape=[100, 8]),
                dict(name="head", kind="weight", dtype="bf16", shape=[100, 8])]
        sig = dict(program="stage", args=args)
        profile = dict(program="stage", iters=2, us=5)
        mod = ("    %y = stablehlo.dot_general %x, %w, batching_dims = [0] x [0], "
               "contracting_dims = [2] x [1] : (tensor<2x4x8xbf16>, tensor<2x8x5xbf16>) -> tensor<2x4x5xf32>")
        row = tpu_decoder_stage(profile, sig, mod, 10, 5)
        self.assertEqual(row["ideal_tensor_bytes"], 1600)
        self.assertEqual(row["nominal_flops"], 2 * 8 * 2 * 4 * 5)
        with self.assertRaises(ValueError):
            tpu_decoder_stage(profile, sig, "", 10, 5)

    def test_weight_reuse_attention_and_hidden_io(self):
        args = [
            {"name": "in.hidden", "kind": "step", "shape": [3, 8]},
            {"name": "block.self_attn.q_proj.weight", "kind": "weight", "shape": [8, 8]},
            {"name": "depthwise", "kind": "weight", "shape": [8, 1, 3]},
            {"name": "bias", "kind": "weight", "shape": [8]},
        ]
        sig = {"program": "encoder-0-3", "results": ["out.hidden"],
               "args": [dict(a, dtype="bf16") for a in args]}
        measured = {"program": sig["program"], "iters": 10, "us": 1.0}
        row = tpu_encoder_metrics(measured, sig, 10.0, 5.0)
        self.assertEqual(row["nominal_flops"], 2 * 3 * (64 + 24) + 4 * 3 * 3 * 8)
        self.assertEqual(row["ideal_tensor_bytes"], 2 * (64 + 24 + 8 + 2 * 24))
        self.assertAlmostEqual(row["floor_efficiency_pct"], 2.88)
        sig["args"][1]["dtype"] = "f8e4m3b11fnuz"
        sig["args"].append(dict(name="scale", kind="weight", dtype="bf16", shape=[]))
        packed = tpu_encoder_metrics(measured, sig, 10.0, 5.0)
        self.assertEqual(packed["nominal_flops"], row["nominal_flops"])
        self.assertEqual(packed["ideal_tensor_bytes"], row["ideal_tensor_bytes"] - 64 + 2)
        with self.assertRaises(ValueError):
            tpu_encoder_metrics(dict(measured, program="encoder-1-3"), sig, 10.0, 5.0)

    def test_decoder_counts_cache_traffic_and_grouped_attention(self):
        def arg(name, kind, shape):
            return dict(name=name, kind=kind, shape=shape, dtype="bf16")
        args = [arg("in.hidden", "step", [1, 8]), arg("attn.q_proj.weight", "weight", [8, 8]),
                arg("self.k.0", "state", [12, 1, 4]), arg("self.v.0", "state", [12, 1, 4])]
        sig = dict(program="decoder-0-1-12", rows=1, ctx=12, args=args,
                   results=["self.k.0", "self.v.0", "out.hidden"])
        profile = dict(program=sig["program"], iters=2, us=3, chained_us=2)
        row = tpu_decoder_metrics(profile, sig, 10, 5)
        self.assertEqual(row["nominal_flops"], 2 * 64 + 4 * 12 * 8)
        self.assertEqual(row["ideal_tensor_bytes"], 2 * (16 + 64 + 96 + 8))
        self.assertAlmostEqual(row["chained_floor_efficiency_pct"], 100 * row["roofline_floor_us"] / 2)
        slot_args = [dict(args[0], shape=[2, 8]), args[1]]
        slot_args += [dict(a, name=f"slot.{i}.{a['name']}") for i in range(2) for a in args[2:]]
        parallel = tpu_decoder_metrics(profile, dict(sig, args=slot_args, slots=2), 10, 5)
        self.assertEqual(parallel["slots"], 2)
        self.assertEqual(parallel["weight_bytes"], row["weight_bytes"])
        self.assertEqual(parallel["nominal_flops"], 2 * row["nominal_flops"])
        self.assertEqual(parallel["ideal_tensor_bytes"], 2 * row["ideal_tensor_bytes"] - 2 * 64)
