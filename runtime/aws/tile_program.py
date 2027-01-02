#!/usr/bin/env python3
"""Compile a plow tile program (`plow_asset::tile_program`) to a Neuron executable.

  tile_program.py PROGRAM.json --neff OUT.neff     compile; needs no device
  tile_program.py PROGRAM.json --simulate          run on the CPU simulator against a FP64 reference

Needs the Neuron SDK's `nki` and `neuronx-cc`. Placement and order come from the program; this file
only spells them in `nki.isa`. In the NEFF, inputs keep their program names and output n is `output_n`.
"""
import argparse
import contextlib
import fcntl
import inspect
import json
import math
import os
import shutil
import stat
import sys
from dataclasses import replace
from pathlib import Path

VERSION = 2

# A NEFF holds the path it was compiled at, and the names of the source files of its kernel. Neither may tell
# one machine from another: equal programs give equal files.
WORK = Path("/tmp/plow-neff")


def name_sources_without_path():
    from nki._backends.context import Frame
    capture = Frame.capture

    def named(frame, columns):
        found = capture(frame, columns)
        return found._replace(filename=os.path.basename(found.filename))
    Frame.capture = named


@contextlib.contextmanager
def work_directory(name):
    """The directory to compile `name` in, empty, for one process at a time."""
    WORK.mkdir(mode=0o700, exist_ok=True)
    found = WORK.lstat()
    if not stat.S_ISDIR(found.st_mode) or found.st_uid != os.getuid():
        # Whoever owns it could exchange the NEFF, or have the lock file be a link to a file of ours.
        raise PermissionError(f"{WORK} is not a directory of this user, and programs are compiled nowhere else: "
                              "have its owner remove it")
    work = WORK / name
    with open(WORK / f"{name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        try:
            yield str(work)
        finally:
            shutil.rmtree(work)


def trace(program):
    """The program as a kernel function whose parameters are its input tensors."""
    import nki.isa as nisa
    import nki.language as nl

    tensors = program["tensors"]
    spaces = {"sbuf": nl.sbuf, "psum": nl.psum}

    def kernel(**inputs):
        mem = [
            inputs[t["name"]] if t["io"] == "in"
            else nl.ndarray(tuple(t["shape"]), dtype=getattr(nl, t["dtype"]), buffer=nl.shared_hbm)
            for t in tensors
        ]
        tiles = [
            nl.ndarray(tuple(t["shape"]), dtype=getattr(nl, t["dtype"]), buffer=spaces[t["space"]],
                       name=t["name"], address=(0, t["addr"]))
            for t in program["tiles"]
        ]

        def at(tensor, index):
            return mem[tensor][tuple(index)] if index else mem[tensor]

        for i in program["insts"]:
            if i["inst"] == "load":
                nisa.dma_copy(dst=tiles[i["tile"]], src=at(i["tensor"], i["at"]))
            elif i["inst"] == "load_blocks":
                # The tensor is block-major and the tile partition-major.
                rest = math.prod(tensors[i["tensor"]]["shape"][2:])
                parts, n = program["tiles"][i["tile"]]["shape"][0], i["blocks"]
                src = mem[i["tensor"]].ap([[rest, parts], [parts * rest, n], [1, rest]],
                                          offset=i["first"] * parts * rest)
                nisa.dma_copy(dst=tiles[i["tile"]][:, :n].reshape((parts, n, rest)), src=src)
            elif i["inst"] == "store":
                nisa.dma_copy(dst=at(i["tensor"], i["at"]), src=tiles[i["tile"]])
            elif i["inst"] == "matmul":
                k = slice(i["k"], i["k"] + 2) if i["double_row"] else i["k"]
                mode = nisa.matmul_perf_mode
                nisa.nc_matmul(
                    dst=tiles[i["psum"]], stationary=tiles[i["stationary"]][:, i["block"], k, :],
                    moving=tiles[i["moving"]][:, k, :], accumulate=i["accumulate"],
                    perf_mode=mode.double_row if i["double_row"] else mode.none)
            elif i["inst"] == "evict":
                dst = tiles[i["tile"]][:, i["block"]]
                if i["scale"] is None:
                    nisa.tensor_copy(dst=dst, src=tiles[i["psum"]])
                else:
                    tile, column = i["scale"]
                    nisa.activation(dst=dst, op=nl.copy, data=tiles[i["psum"]],
                                    scale=tiles[tile][:, column:column + 1])
            else:
                raise ValueError(f"instruction {i['inst']}")
        out = tuple(m for m, t in zip(mem, tensors) if t["io"] == "out")
        return out[0] if len(out) == 1 else out

    kernel.__name__ = kernel.__qualname__ = program["name"]
    kernel.__signature__ = inspect.Signature(
        [inspect.Parameter(t["name"], inspect.Parameter.POSITIONAL_OR_KEYWORD)
         for t in tensors if t["io"] == "in"])
    return kernel


def compile_neff(program, out):
    compile_kernel(trace(program), example_inputs(program, 0), out)


def compile_kernel(function, inputs, out):
    """`function` compiled for arguments shaped like `inputs`, written to `out` whole."""
    # NKI publishes execute() but no compile-only call, so this repeats its internal steps.
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    from nki.compiler.driver import _compile_bir_to_neff, _tensor_inputs
    from nki.framework.compiled import compile_kernel_to_nir
    from nki.framework.kernel import _set_active_top_level_kernel
    import nki

    name_sources_without_path()
    kernel, frontend = _resolve_framework_and_get_kernel_frontend(
        nki.jit(function), sys._getframe(0), **inputs)
    bound = kernel._bind_args((), inputs)
    with work_directory(out.stem) as work:
        opts = replace(kernel._compile_opts(), artifacts_dir=work)
        with _set_active_top_level_kernel(kernel):
            nir = compile_kernel_to_nir(
                kernel, inputs=bound, compile_opts=opts, frontend=frontend, enable_cache=False)
            built = _compile_bir_to_neff(nir, opts, _tensor_inputs(bound))
        part = out.with_name(out.name + ".part")
        shutil.copyfile(built.neff_path, part)
        os.replace(part, out)


def numpy_dtype(name):
    import ml_dtypes
    import numpy as np
    return np.dtype(getattr(ml_dtypes, name, None) or name)


def example_inputs(program, seed):
    """Random finite inputs; FP8 values cover the encoding's range."""
    import numpy as np
    rng = np.random.default_rng(seed)
    inputs = {}
    for t in program["tensors"]:
        if t["io"] == "in":
            peak = 240.0 if t["dtype"] == "float8_e4m3" else 1.0
            value = rng.standard_normal(t["shape"], dtype=np.float32).clip(-4, 4) * (peak / 4)
            inputs[t["name"]] = value.astype(numpy_dtype(t["dtype"]))
    return inputs


def reference(program, inputs):
    """`plow_asset::tile_program::Op` in FP64, written from its formula and not from `insts`."""
    import numpy as np
    if program["op"] != "gemm":
        raise ValueError(f"no reference for {program['op']}")
    wide = {k: v.astype(np.float64) for k, v in inputs.items()}
    w, x = wide["w"], wide["x"]
    y = np.einsum("jpim,pin->mjn", w, x, optimize=True)
    size = np.einsum("jpim,pin->mjn", abs(w), abs(x), optimize=True)
    if "s" in wide:
        s = wide["s"][:, :, None]
        y, size = y * s, size * abs(s)
    return y, size


def simulate(program):
    import numpy as np
    import nki
    inputs = example_inputs(program, 1)
    got = np.asarray(nki.simulate(trace(program))(**inputs)).astype(np.float64)
    want, size = reference(program, inputs)
    # One BF16 rounding of the result, plus the FP32 accumulation bound.
    bound = abs(want) * 2.0**-8 + size * 2.0**-18
    worst = float((abs(got - want) / bound).max())
    if got.shape != want.shape or not worst <= 1.0:
        raise SystemExit(f"{program['name']}: error is {worst:.3g} x the rounding bound")
    print(f"{program['name']}: simulated, error {worst:.2f} x the rounding bound")


def set_environment(target):
    os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = target
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = "1"
    os.environ.setdefault("NKI_LNC1_SHARED_HBM", "1")
    # NKI runs `neuronx-cc` by name; it is installed beside this interpreter.
    os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("program", type=Path)
    ap.add_argument("--neff", type=Path)
    ap.add_argument("--simulate", action="store_true")
    args = ap.parse_args()
    program = json.loads(args.program.read_text())
    if program["version"] != VERSION:
        raise SystemExit(f"{args.program}: version {program['version']}, want {VERSION}")
    set_environment(program["target"])
    if args.simulate:
        simulate(program)
    if args.neff:
        compile_neff(program, args.neff)
        print(f"{program['name']}: {args.neff} ({args.neff.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
