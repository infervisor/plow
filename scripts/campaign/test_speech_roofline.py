import unittest

from speech_roofline import cost


def inst(op, **fields):
    return dict(op_name=op, ints=[dict(name=k, value=v) for k, v in fields.items()])


class SpeechRooflineTests(unittest.TestCase):
    def test_vox_swiglu_reads_two_bf16_projections(self):
        op = inst("Q8GemmF32", M=22, N=4096, K=1024, activation=3, path=0x260)
        self.assertEqual(cost(op, 0), (2 * (2 * 4096 * 1024 + 22 * (1024 + 4096)),
                                       4 * 22 * 4096 * 1024, "bf16"))

    def test_vox_projection_counts_residual_and_bias(self):
        op = inst("Q8GemmF32", M=22, N=1024, K=4096, activation=0, path=0x260)
        op["raw"] = dict(t=[81, 68, 407, 0xffff, 81])
        self.assertEqual(cost(op, 0)[0], 2 * (4096 * 1024 + 22 * (4096 + 2 * 1024)))
        op = inst("Q8GemmF32", M=1, N=2, K=2048, activation=0, path=0x220)
        op["tensors"] = [dict(name="bias", present=True)]
        self.assertEqual(cost(op, 0), (2 * (4096 + 2048) + 16, 8192, "bf16"))

    def test_vox_bidir_uses_gqa_layout(self):
        op = inst("AttentionF32", batch=2, q_rows=11, kv_rows=0, heads=16, head_width=2,
                  in_stride=128, flags=0x201, bias_head_stride=0x564F5800)
        self.assertEqual(cost(op, 0), (2 * 22 * 36 * 128, 4 * 2 * 16 * 11 * 11 * 128, "bf16"))

    def test_vox_norm_counts_fp32_gamma_and_bf16_activations(self):
        op = inst("RmsNormF32", rows=22, groups=1, group_width=1024, flags=256)
        self.assertEqual(cost(op, 0)[0], 4 * 23 * 1024)

    def test_swept_block_excludes_setup_and_skeleton(self):
        import contextlib
        import io
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import speech_roofline

        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            ops = [dict(inst("RmsNormF32", rows=22, groups=1, group_width=1024), idx=i) for i in range(3)]
            (path / "program").write_text(json.dumps(dict(programs=[dict(insts=ops)]), indent=2))
            (path / "caps").write_text("".join(json.dumps(dict(cap=i, us=us)) + "\n"
                                               for i, us in enumerate([3, 20, 22, 27])))
            args = ["speech_roofline", str(path / "program"), "0", str(path / "caps"),
                    "--start", "1", "--json", str(path / "result")]
            with patch("sys.argv", args), contextlib.redirect_stdout(io.StringIO()):
                speech_roofline.main()
            data = json.loads((path / "result").read_text())
            self.assertEqual(data["total_us"], 7)
            self.assertEqual([op["idx"] for op in data["ops"]], [1, 2])
