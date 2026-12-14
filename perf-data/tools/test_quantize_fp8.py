#!/usr/bin/env python3
"""Small CPU regression for sharded + fused-3D Gemma expert FP8 quantization."""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

import torch


HERE = os.path.dirname(os.path.abspath(__file__))
QUANTIZER = os.path.join(HERE, "quantize_fp8.py")
PREFIX = "model.language_model.layers.0."


def raw_bytes(t):
    return bytes(t.contiguous().view(torch.uint8).flatten().tolist())


def write_shard(path, tensors):
    meta, payload, off = {}, bytearray(), 0
    for name, tensor in tensors.items():
        data = raw_bytes(tensor)
        meta[name] = {"dtype": "BF16", "shape": list(tensor.shape),
                      "data_offsets": [off, off + len(data)]}
        payload.extend(data)
        off += len(data)
    header = json.dumps(meta, separators=(",", ":")).encode()
    header += b" " * ((-len(header)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        f.write(payload)


def read_st(path):
    with open(path, "rb") as f:
        hn = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(hn))
        data0 = 8 + hn
        f.seek(0)
        raw = f.read()
    return meta, raw, data0


class QuantizeFp8Test(unittest.TestCase):
    def test_tpu_twins_keep_originals_and_encode_power_of_two_scale(self):
        import quantize_fp8 as quant
        from pathlib import Path
        from safetensors.torch import load_file
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp), Path(tmp) / "prepared"
            original = torch.tensor([[60, -60], [2, 0]], dtype=torch.bfloat16)
            write_shard(src / "model.safetensors", {"w": original, "embed": original})
            quant.tpu_checkpoint(src, dst, r"w")
            index = json.loads((dst / "model.safetensors.index.json").read_text())["weight_map"]
            self.assertTrue(torch.equal(load_file(dst / index["embed"])["embed"], original))
            twins = load_file(dst / index["fp8b11/w"])
            self.assertEqual(twins["fp8b11_scale/w"].item(), 2)
            self.assertEqual(twins["fp8b11/w"].tolist(), [[127, 255], [88, 0]])
            self.assertNotIn("fp8b11/embed", index)

    def test_sharded_fused_experts_keep_shapes_and_row_scales(self):
        torch.manual_seed(7)
        q = (torch.randn(3, 8) * 0.3).to(torch.bfloat16)
        gu = (torch.randn(2, 4, 8) * 0.3).to(torch.bfloat16)
        dn = (torch.randn(2, 8, 4) * 0.3).to(torch.bfloat16)
        names = {
            PREFIX + "self_attn.q_proj.weight": q,
            PREFIX + "experts.gate_up_proj": gu,
            PREFIX + "experts.down_proj": dn,
        }
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as out:
            s1, s2 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
            write_shard(os.path.join(src, s1), dict(list(names.items())[:2]))
            write_shard(os.path.join(src, s2), dict(list(names.items())[2:]))
            weight_map = {name: (s1 if i < 2 else s2) for i, name in enumerate(names)}
            with open(os.path.join(src, "model.safetensors.index.json"), "w") as f:
                json.dump({"weight_map": weight_map}, f)
            subprocess.check_call([sys.executable, QUANTIZER, src, out])

            meta, raw, data0 = read_st(os.path.join(out, "model.safetensors"))
            gu_name = "fp8/" + PREFIX + "experts.gate_up_proj"
            dn_name = "fp8/" + PREFIX + "experts.down_proj"
            self.assertEqual(meta[gu_name]["shape"], [2, 4, 8])
            self.assertEqual(meta[gu_name + "_scale"]["shape"], [2, 4])
            self.assertEqual(meta[dn_name]["shape"], [2, 8, 4])
            self.assertEqual(meta[dn_name + "_scale"]["shape"], [2, 8])
            self.assertEqual(len(meta), 6)

            # Decode the emitted expert bytes and bound each row's error by half of the largest
            # e4m3 bin (16 normalized units) times that row's scale.
            for src_tensor, out_name in [(gu, gu_name), (dn, dn_name)]:
                wa, we = meta[out_name]["data_offsets"]
                sa, se = meta[out_name + "_scale"]["data_offsets"]
                q8 = torch.frombuffer(bytearray(raw[data0 + wa:data0 + we]), dtype=torch.uint8)
                q8 = q8.view(torch.float8_e4m3fn).float().view(*src_tensor.shape)
                scale = torch.frombuffer(bytearray(raw[data0 + sa:data0 + se]),
                                         dtype=torch.float32).view(*src_tensor.shape[:-1])
                dequant = q8 * scale.unsqueeze(-1)
                err = (dequant - src_tensor.float()).abs().amax(dim=-1)
                self.assertTrue(torch.all(err <= scale * 16.01 + 1e-7), (err, scale))


    def test_int8_codes_round_to_nearest_with_row_scales(self):
        torch.manual_seed(11)
        gu = (torch.randn(2, 4, 8) * 0.3).to(torch.bfloat16)
        gu[1, 2] = 0
        name = PREFIX + "experts.gate_up_proj"
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as out:
            write_shard(os.path.join(src, "model.safetensors"), {name: gu})
            subprocess.check_call([sys.executable, QUANTIZER, src, out, "--codes", "int8"])
            meta, raw, data0 = read_st(os.path.join(out, "model.safetensors"))
            self.assertEqual(set(meta), {"int8/" + name, "int8/" + name + "_scale"})
            self.assertEqual(meta["int8/" + name]["dtype"], "I8")
            wa, we = meta["int8/" + name]["data_offsets"]
            sa, se = meta["int8/" + name + "_scale"]["data_offsets"]
            q = torch.frombuffer(bytearray(raw[data0 + wa:data0 + we]), dtype=torch.int8).float().view(2, 4, 8)
            scale = torch.frombuffer(bytearray(raw[data0 + sa:data0 + se]), dtype=torch.float32).view(2, 4)
            self.assertEqual(int(q.abs().amax()), 127)
            self.assertTrue(torch.all(q[1, 2] == 0) and scale[1, 2] == 1)
            err = (q * scale.unsqueeze(-1) - gu.float()).abs().amax(dim=-1)
            self.assertTrue(torch.all(err <= scale * 0.5001 + 1e-7), (err, scale))
            with self.assertRaises(subprocess.CalledProcessError):
                subprocess.check_call([sys.executable, QUANTIZER, src, out, "--codes", "int8", "--rekey"],
                                      stderr=subprocess.DEVNULL)

    def test_extra_twins_a_named_tensor_outside_the_layers(self):
        torch.manual_seed(13)
        head = (torch.randn(6, 8) * 0.3).to(torch.bfloat16)
        names = {PREFIX + "self_attn.q_proj.weight": (torch.randn(3, 8) * 0.3).to(torch.bfloat16),
                 "model.language_model.embed_tokens.weight": head}
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as out:
            write_shard(os.path.join(src, "model.safetensors"), names)
            subprocess.check_call([sys.executable, QUANTIZER, src, out, "--codes", "int8",
                                   "--extra", "embed_tokens.weight"])
            meta, _, _ = read_st(os.path.join(out, "model.safetensors"))
            self.assertEqual(meta["int8/model.language_model.embed_tokens.weight"]["shape"], [6, 8])
            self.assertEqual(meta["int8/model.language_model.embed_tokens.weight_scale"]["shape"], [6])
            self.assertEqual(len(meta), 4)
            # Duplicate --extra (or an already-planned layer projection) must not duplicate payload bytes.
            subprocess.check_call([sys.executable, QUANTIZER, src, out, "--codes", "int8",
                                   "--extra", "embed_tokens.weight",
                                   "--extra", "embed_tokens.weight",
                                   "--extra", "layers.0.self_attn.q_proj.weight"])
            meta2, raw2, data0_2 = read_st(os.path.join(out, "model.safetensors"))
            self.assertEqual(len(meta2), 4)
            max_end = max(v["data_offsets"][1] for v in meta2.values())
            self.assertEqual(data0_2 + max_end, len(raw2))
            with self.assertRaises(subprocess.CalledProcessError):
                subprocess.check_call([sys.executable, QUANTIZER, src, out, "--codes", "int8", "--extra", "nope"],
                                      stderr=subprocess.DEVNULL)


import contextlib
import importlib.util
import io
from pathlib import Path
from unittest.mock import patch
from safetensors.torch import load_file, save_file

spec = importlib.util.spec_from_file_location("quantize_fp8", Path(__file__).with_name("quantize_fp8.py"))
quant = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quant)


class PackedQuantizationTests(unittest.TestCase):
    def export(self, mode):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source, out = root / "source", root / "out"
        source.mkdir()
        (source / "config.json").write_text("{}")
        prefix = "model.language_model.layers.0."
        weights = {
            prefix + "linear_attn.in_proj_qkv.weight": torch.tensor([[1., -2.], [0.25, 0.5]], dtype=torch.bfloat16),
            prefix + "linear_attn.in_proj_z.weight": torch.tensor([[7., -8.]], dtype=torch.bfloat16),
            prefix + "linear_attn.in_proj_a.weight": torch.tensor([[2., 0.]], dtype=torch.bfloat16),
            prefix + "linear_attn.in_proj_b.weight": torch.tensor([[0.125, -0.25]], dtype=torch.bfloat16),
        }
        entries = list(weights.items())
        save_file(dict(entries[::2]), source / "part1.safetensors")
        save_file(dict(entries[1::2]), source / "part2.safetensors")
        mapping = {k: "part1.safetensors" if i % 2 == 0 else "part2.safetensors" for i, (k, _) in enumerate(entries)}
        (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
        args = ["quantize_fp8.py", str(source), str(out)]
        if mode is not None:
            args += ["--scale-mode", mode]
        with patch("sys.argv", args), contextlib.redirect_stdout(io.StringIO()):
            quant.main()
        return source, out, weights, load_file(out / "model.safetensors")

    def test_default_preserves_per_channel_quantization(self):
        _, out, weights, actual = self.export(None)
        self.assertFalse((out / "quantization.json").exists())
        for name, weight in weights.items():
            w = weight.float()
            scale = w.abs().amax(dim=1) / 448
            expected = (w / scale[:, None]).to(torch.float8_e4m3fn)
            self.assertTrue(torch.equal(actual["fp8/" + name].view(torch.uint8), expected.view(torch.uint8)))
            self.assertTrue(torch.equal(actual["fp8/" + name + "_scale"], scale))

    def test_packed_scales_match_concatenated_matrix(self):
        source, out, weights, actual = self.export("packed-tensor")
        meta = json.loads((out / "quantization.json").read_text())
        self.assertEqual(len(meta["groups"]), 2)
        for group, info in meta["groups"].items():
            names = [m["source"] for m in info["members"]]
            combined = torch.cat([weights[n].float() for n in names])
            scale = combined.abs().max() / 448
            expected = (combined * scale.reciprocal()).clamp(-448, 448).to(torch.float8_e4m3fn)
            observed = torch.cat([actual["fp8/" + n] for n in names])
            self.assertTrue(torch.equal(observed.view(torch.uint8), expected.view(torch.uint8)))
            for name in names:
                self.assertTrue(torch.all(actual["fp8/" + name + "_scale"] == scale))
            if group.endswith("in_proj_ba.weight"):
                self.assertTrue(names[0].endswith("in_proj_b.weight"))
                self.assertEqual(info["members"][1]["packed_row_offset"], 1)
        prior = (out / "model.safetensors").read_bytes()
        with patch("sys.argv", ["q", str(source), str(out), "--scale-mode", "packed-tensor"]):
            with self.assertRaises(FileExistsError):
                quant.main()
        self.assertEqual((out / "model.safetensors").read_bytes(), prior)

    def test_packed_groups_do_not_cross_layers_or_projection_families(self):
        group, order = quant.packed_group("model.layers.7.self_attn.k_proj.weight")
        self.assertEqual((group, order), ("model.layers.7.self_attn.qkv_proj.weight", 1))
        self.assertNotEqual(group, quant.packed_group("model.layers.8.self_attn.k_proj.weight")[0])
        self.assertEqual(quant.packed_group("model.layers.7.self_attn.o_proj.weight")[0],
                         "model.layers.7.self_attn.o_proj.weight")


class RekeyTests(unittest.TestCase):
    def test_rekey_keeps_shards_and_replaces_every_projection(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source, out = root / "source", root / "out"
        source.mkdir()
        (source / "config.json").write_text("{}")
        part1 = {
            "model.language_model.layers.0.mlp.up_proj.weight": torch.tensor([[1., -2.], [0., 0.]], dtype=torch.bfloat16),
            "model.language_model.layers.0.input_layernorm.weight": torch.tensor([3., 4.], dtype=torch.bfloat16),
        }
        part2 = {
            "mtp.layers.0.self_attn.q_proj.weight": torch.tensor([[0.5, 0.25]], dtype=torch.bfloat16),
            "model.language_model.embed_tokens.weight": torch.tensor([[5., 6.]], dtype=torch.bfloat16),
        }
        save_file(part1, source / "part1.safetensors")
        save_file(part2, source / "part2.safetensors")
        mapping = {k: "part1.safetensors" for k in part1} | {k: "part2.safetensors" for k in part2}
        (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
        with patch("sys.argv", ["q", str(source), str(out), "--rekey"]), contextlib.redirect_stdout(io.StringIO()):
            quant.main()
        index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
        self.assertTrue((out / "config.json").is_symlink())
        for shard, tensors in [("part1.safetensors", part1), ("part2.safetensors", part2)]:
            actual = load_file(out / shard)
            for name, weight in tensors.items():
                if name.endswith("proj.weight"):
                    w = weight.float()
                    amax = w.abs().amax(dim=1)
                    scale = torch.where(amax > 0, amax / 448, torch.ones_like(amax))
                    expected = (w / scale[:, None]).to(torch.float8_e4m3fn)
                    self.assertNotIn(name, actual)
                    self.assertTrue(torch.equal(actual["fp8/" + name].view(torch.uint8), expected.view(torch.uint8)))
                    self.assertTrue(torch.equal(actual["fp8/" + name + "_scale"], scale))
                    self.assertEqual(index["fp8/" + name], shard)
                    self.assertEqual(index["fp8/" + name + "_scale"], shard)
                else:
                    self.assertTrue(torch.equal(actual[name], weight))
                    self.assertEqual(index[name], shard)
        with patch("sys.argv", ["q", str(source), str(out), "--rekey"]):
            with self.assertRaises(FileExistsError):
                quant.main()

if __name__ == "__main__":
    unittest.main()
