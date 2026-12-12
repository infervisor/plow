#!/usr/bin/env python3
"""Build an SM90a PLOWAOT1 Edit attention object without a GPU or framework.

Pass the codeload tar.gz archives of vllm-project/flash-attention and NVIDIA/cutlass
at FLASH and CUTLASS and the pinned vLLM 0.32.0 FA3 shared object. Only a device
cubin and the two kernel-source redistribution notices enter the result.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tarfile
import tempfile

FLASH = "9cd61de38763d712bb6ce56e2a02cc2bf718c89f"
CUTLASS = "62750a2b75c802660e4894434dc55e839f322277"
FLASH_ARCHIVE = "b0dcc13a7e4d5ed4bf69f092d7eb50c1b80de76a4e33315a722c893f9488ab9d"
CUTLASS_ARCHIVE = "78816d6c6d97793b5b59ef2a702174cb85b78dfcefc8fe2489964de2e42f17d2"
PEER_LIBRARY = "bd6e26c0947cc28b805f2e0a35b3a58355ab91dad74c109f69d8b2ad36e97429"
FORWARD_CUBIN = "ff1fa634ef9614551f03f4f38de21579d64a4471b69a6a9a500895b69082b26d"
FORWARD_SYMBOL = "4e69cfd6244e751b3f5b111e97de8fc9d208e73ecb8ad2df37e71ee24acf45ef"
CUDA_SOURCE = Path(__file__).resolve().parents[2] / "runtime/nvidia/edit_joint_fa3_capture.cu"

CAPTURE = """
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
static FILE* params_file;
static CUresult record_tma(CUtensorMap* dest, CUtensorMapDataType, cuuint32_t, void* addr,
                           const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
                           CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion,
                           CUtensorMapFloatOOBfill) {
    for (unsigned i = 0; i < 16; ++i)
        dest->opaque[i] = 0x9000000000000000ull + reinterpret_cast<uintptr_t>(addr) + i;
    return CUDA_SUCCESS;
}
"""
CAPTURE_LAUNCH = """
    std::printf("%u %u %u %u %u %u %u\\n", grid_dims.x, grid_dims.y, grid_dims.z,
                block_dims.x, block_dims.y, block_dims.z, smem_size);
    if (std::fwrite(&kernel_params, 1, sizeof(kernel_params), params_file) != sizeof(kernel_params))
        std::abort();
}
"""


def source_archive(archive, digest, work, name, allowed):
    with archive.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ValueError(f"{name} archive digest mismatch")
    with tarfile.open(archive) as tar:
        for item in tar:
            parts = Path(item.name).parts
            if len(parts) > 1 and parts[0] == name and parts[1] in allowed:
                tar.extract(item, work, filter="data")
    return work / name


def output(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True)


def build(flash_archive, cutlass_archive, library, dest, work):
    flash = source_archive(flash_archive, FLASH_ARCHIVE, work, f"flash-attention-{FLASH}",
                           {"hopper", "LICENSE", "AUTHORS"})
    cutlass = source_archive(cutlass_archive, CUTLASS_ARCHIVE, work, f"cutlass-{CUTLASS}",
                             {"include", "LICENSE.txt"})
    generated = work / "generated"
    generated.mkdir()
    # Prefer the pinned CUDA CCCL headers when the dev shell also exposes ROCm's nv/target.
    cuda = Path(os.environ["CUDA_PATH"]) / "include"
    for name in ["nv", "cuda"]:
        (generated / name).symlink_to(cuda / name)
    header = (flash / "hopper/flash_fwd_launch_template.h").read_text()
    # The outer runtime dispatch includes an unused Torch check. Instantiate only the selected template.
    selected = header.split("template<int Arch, typename T, int kHeadDim,")[0]
    selected = selected.replace('#include "static_switch.h"', "")
    target = generated / "selected_flash_fwd.h"
    with library.open("rb") as shared:
        if hashlib.file_digest(shared, "sha256").hexdigest() != PEER_LIBRARY:
            raise ValueError("wrong vLLM 0.32.0 FA3 shared-object digest")
    output("cuobjdump", "--extract-elf", ".3.sm_90.cubin", library.resolve(), cwd=work)
    [cubin] = work.glob("*.3.sm_90.cubin")
    blob = cubin.read_bytes()
    if hashlib.sha256(blob).hexdigest() != FORWARD_CUBIN:
        raise ValueError("pinned FA3 device cubin did not match")
    syms = output("cuobjdump", "--dump-elf-symbols", cubin)
    candidates = re.findall(r"STO_ENTRY\s+(_ZN7cutlass13device_kernel\S+)", syms)
    [symbol] = [sym for sym in candidates if hashlib.sha256(sym.encode()).hexdigest() == FORWARD_SYMBOL]
    info = output("cuobjdump", "--dump-elf", cubin).split(f"\n.nv.info.{symbol}\n", 1)[1]
    info = info.split("\n.", 1)[0]
    params = re.findall(r"Ordinal\s*:\s*0x(\w+)\s+Offset\s*:\s*0x(\w+)\s+Size\s*:\s*0x(\w+)", info)
    layout = [[int(off, 16), int(size, 16)] for ordinal, off, size in params if int(ordinal, 16) == 0]
    if layout != [[112, 2688]] or len(params) != 1:
        raise ValueError(f"unexpected CUTLASS argument layout {params}")

    (work / CUDA_SOURCE.name).write_bytes(CUDA_SOURCE.read_bytes())
    flags = ["nvcc", "-std=c++17", "-O3", "--use_fast_math", "--expt-relaxed-constexpr",
             "--expt-extended-lambda", f"-I{generated.name}", f"-I{flash.name}/hopper",
             f"-I{cutlass.name}/include"]
    selected = selected.split("    // int smem_size_q")[0]
    begin = selected.index("    if (Varlen && !params.skip_scheduler_metadata_computation)")
    end = selected.index("    typename AttnKernel::Params kernel_params", begin)
    target.write_text(selected[:begin] + "    int device = 0;\n" + selected[end:] + CAPTURE_LAUNCH)
    # The published CUDA 13 cubin uses alignof(CUtensorMap)==128; CUDA 12.9's
    # driver-header declaration uses 64. Capture the upstream device ABI on either SDK.
    abi_header = Path("cute/arch/copy_sm90_desc.hpp")
    patched_abi = generated / abi_header
    patched_abi.parent.mkdir(parents=True)
    patched_abi.write_text((cutlass / "include" / abi_header).read_text().replace(
        "using TmaDescriptor = CUtensorMap;", "struct alignas(128) TmaDescriptor : CUtensorMap {};"))
    (generated / "capture_tma.h").write_text(CAPTURE)
    copy_traits = Path("cute/atom/copy_traits_sm90_tma.hpp")
    patched = generated / copy_traits
    patched.parent.mkdir(parents=True)
    traits = (cutlass / "include" / copy_traits).read_text()
    patched.write_text(traits.replace("CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(", "::record_tma("))
    subprocess.run(
        [*flags, "-gencode=arch=compute_90a,code=sm_90a",
         "-Xcompiler=-ftrivial-auto-var-init=zero", CUDA_SOURCE.name, "-o", "capture", "-lcuda"],
        cwd=work, check=True,
    )
    exemplars = []
    descriptors = hashlib.sha256()
    for rows in range(8192, 8407):
        arg = work / "launch.bin"
        launch = list(map(int, output(work / "capture", str(rows), arg).split()))
        if launch != [132, 1, 1, 384, 1, 1, 199680] or arg.stat().st_size != 2688:
            raise ValueError(f"unexpected launch for {rows} rows")
        descriptor = arg.read_bytes()
        descriptors.update(descriptor)
        if rows not in (8192, 8193, 8406):
            continue
        exemplars.append({
            "args": [rows], "grid": launch[:3], "block": launch[3:6], "smem": launch[6],
            "attrs": [], "kernel_attrs": [[8, launch[6]]], "params": [descriptor.hex()],
        })
    if descriptors.hexdigest() != "bd8a0ec8ec95a5a40f78243d2c738e76d4f841a2433387b8c1ffa8c009334e05":
        raise ValueError("FA3 suffix descriptors differ from the signed launch ABI")
    upstream = {
        "vllm-version": "0.32.0",
        "vllm-fa3-library": PEER_LIBRARY,
        "flash-attention": FLASH,
        "cutlass": CUTLASS,
        "flash-attention-license": (flash / "LICENSE").read_text(),
        "flash-attention-authors": (flash / "AUTHORS").read_text(),
        "cutlass-license": (cutlass / "LICENSE.txt").read_text(),
    }
    entry = {
        "name": "joint", "role": "joint", "kv_heads": 24, "symbol": symbol, "params": layout,
        "sha256": hashlib.sha256(blob).hexdigest(), "offset": 0, "bytes": len(blob), "exemplars": exemplars,
    }
    manifest = json.dumps({
        "format": 1, "host_stub": "edit_joint_fa3_sm90", "host_stub_version": 2,
        "abi": "varlen-bf16-24x128", "upstream": upstream, "entries": [entry],
    }, separators=(",", ":")).encode()
    dest.write_bytes(b"PLOWAOT1" + struct.pack("<I", len(manifest)) + manifest + blob)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flash_archive", type=Path)
    parser.add_argument("cutlass_archive", type=Path)
    parser.add_argument("fa3_library", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        build(args.flash_archive, args.cutlass_archive, args.fa3_library, args.output, Path(tmp))
