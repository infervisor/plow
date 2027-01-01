"""python3 -m unittest runtime/aws/test_tile_program.py   (skips without the Neuron SDK's nki)"""
import copy
import importlib.util
import os
import sys
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
