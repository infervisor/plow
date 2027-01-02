"""python3 -m unittest runtime/aws/test_tile_program.py   (skips without the Neuron SDK's nki)"""
import copy
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
import tile_program  # noqa: E402


def gemm(weight, act, double_row):
    """Two 128-column output blocks over K = 256, as `devgen::neuron_gemm::lower` lays them out."""
    def tile(name, space, dtype, shape, addr):
        return {"name": name, "space": space, "dtype": dtype, "shape": shape, "addr": addr}

    def tensor(name, dtype, shape, io="in"):
        return {"name": name, "dtype": dtype, "shape": shape, "io": io, "home": 0}

    ks = [0] if double_row else [0, 1]
    blocks = [inst for j in range(2) for inst in (
        *({"inst": "matmul", "psum": 4, "stationary": 2, "block": j, "moving": 0, "k": k,
           "double_row": double_row, "accumulate": k > 0} for k in ks),
        {"inst": "evict", "tile": 3, "block": j, "psum": 4, "scale": [1, j]})]
    return {
        "version": tile_program.VERSION, "name": "gemm_test", "target": "trn2", "core": 0, "op": "gemm",
        "tensors": [tensor("x", act, [128, 2, 64]), tensor("w", weight, [2, 128, 2, 128]),
                    tensor("s", "float32", [128, 2]), tensor("y", "bfloat16", [128, 2, 64], "out")],
        "tiles": [tile("x", "sbuf", act, [128, 2, 64], 0), tile("s", "sbuf", "float32", [128, 2], 1024),
                  tile("w0", "sbuf", weight, [128, 2, 2, 128], 2048),
                  tile("y", "sbuf", "bfloat16", [128, 2, 64], 4096),
                  tile("p0", "psum", "float32", [128, 64], 0)],
        "insts": [{"inst": "load", "tile": 0, "tensor": 0, "at": []},
                  {"inst": "load", "tile": 1, "tensor": 2, "at": []},
                  {"inst": "load_blocks", "tile": 2, "tensor": 1, "first": 0, "blocks": 2},
                  *blocks, {"inst": "store", "tensor": 3, "at": [], "tile": 3}],
    }


class WorkDirectory(unittest.TestCase):
    def test_one_compile_at_a_time_in_the_same_empty_directory(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.object(tile_program, "WORK", Path(root) / "work"):
            left = tile_program.WORK / "step" / "left.o"
            left.parent.mkdir(parents=True)
            left.touch()
            seen = []

            def compile_it(name):
                with tile_program.work_directory("step") as work:
                    seen.append((name, work, os.listdir(work)))

            with tile_program.work_directory("step") as work:
                other = threading.Thread(target=compile_it, args=("second",))
                other.start()
                other.join(0.2)
                self.assertEqual(seen, [])
                (Path(work) / "kernel.neff").touch()
                with tile_program.work_directory("another"):
                    pass
            other.join()
            self.assertEqual(seen, [("second", work, [])])
            self.assertFalse(Path(work).exists())

    def test_a_directory_of_somebody_else_is_refused(self):
        def refused():
            with self.assertRaisesRegex(PermissionError, "have its owner remove it"):
                with tile_program.work_directory("step"):
                    pass

        with tempfile.TemporaryDirectory() as root, mock.patch.object(tile_program, "WORK", Path(root) / "work"):
            (Path(root) / "elsewhere").mkdir()
            tile_program.WORK.symlink_to(Path(root) / "elsewhere")
            refused()
            self.assertEqual(os.listdir(Path(root) / "elsewhere"), [])
            tile_program.WORK.unlink()
            with tile_program.work_directory("step"):
                self.assertEqual(tile_program.WORK.stat().st_mode & 0o777, 0o700)
            with mock.patch.object(tile_program.os, "getuid", return_value=os.getuid() + 1):
                refused()


@unittest.skipUnless(importlib.util.find_spec("nki"), "needs the Neuron SDK")
class Simulate(unittest.TestCase):
    def setUp(self):
        os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
        os.environ["NEURON_LOGICAL_NC_CONFIG"] = "1"

    def test_matches_the_reference(self):
        for case in [("bfloat16", "bfloat16", False), ("float8_e4m3", "bfloat16", False),
                     ("float8_e4m3", "float8_e4m3", True)]:
            with self.subTest(case):
                tile_program.simulate(gemm(*case))

    def test_a_wrong_schedule_fails(self):
        program = copy.deepcopy(gemm("bfloat16", "bfloat16", False))
        program["insts"][4]["k"] = 0
        with self.assertRaises(SystemExit):
            tile_program.simulate(program)

    def test_a_block_loaded_from_the_wrong_place_fails(self):
        program = copy.deepcopy(gemm("bfloat16", "bfloat16", False))
        first = next(i for i in program["insts"] if i["inst"] == "matmul" and i["block"] == 1)
        first["block"] = 0
        with self.assertRaises(SystemExit):
            tile_program.simulate(program)

    def test_a_neff_does_not_tell_where_it_was_compiled(self):
        with tempfile.TemporaryDirectory() as root:
            neffs = []
            for place in ("a", "b"):
                tools = Path(shutil.copytree(Path(__file__).parent, Path(root) / place / "aws"))
                program = tools.parent / "gemm_test.json"
                program.write_text(json.dumps(gemm("float8_e4m3", "bfloat16", False)))
                neff = program.with_suffix(".neff")
                subprocess.run([sys.executable, tools / "tile_program.py", program, "--neff", neff],
                               cwd=tools.parent, check=True, capture_output=True)
                neffs.append(neff.read_bytes())
            self.assertEqual(*neffs)


if __name__ == "__main__":
    unittest.main()
