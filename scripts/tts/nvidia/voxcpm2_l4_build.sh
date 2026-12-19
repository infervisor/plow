#!/usr/bin/env bash
# Build recipes/infervisor/voxcpm2/sm89-l4-tp1.toml: native BF16 VoxCPM2 (`tts.voxcpm.v1`)
# + FP32 48 kHz causal streaming AudioVAE V2 (`voxcpm.audiovae.v1`) and sm_89 speech object.
# Run inside `nix develop` (or with PLOW_CAMPAIGN_NO_NIX=1 on a hand-built CUDA box).
#
#   scripts/tts/nvidia/voxcpm2_l4_build.sh <openbmb/VoxCPM2 hf dir> <fresh dir> [n_cu]
set -euo pipefail
ckpt=$(realpath "$1")
out=$2
n_cu=${3:-58}
py=${PYREF:-python3}
repo=$(cd "$(dirname "$0")/../../.." && pwd)
[ -e "$out" ] && [ -n "$(ls -A "$out")" ] && { echo "$out exists and is not empty" >&2; exit 2; }
mkdir -p "$out"
out=$(realpath "$out")

cd "$repo"
"$py" scripts/tts/voxcpm2_prep.py "$ckpt" "$out/prep"

cargo build --release -p plowrt --features cuda,hf-tokenizer --example tts_voxcpm2_compile
target=${CARGO_TARGET_DIR:-$repo/target}
"$target/release/examples/tts_voxcpm2_compile" "$out/prep" "$out" sm_89 "$n_cu"

# Speech ops used by VoxCPM2 + AudioVAE V2 (163, 197, 198, 199, 200, 203 -> 0x13C00000001)
# plus RmsNormF32 (206) and StreamTailF32 (always compiled). Ada conv arms only (0x6F).
cmake -S runtime -B "$out/cmake" "-DPLOW_CUBIN_NVCC=$(command -v nvcc)" -DPLOW_SM89_CUBIN=ON \
  -DPLOW_CUBIN_SPEECH=ON -DPLOW_CUBIN_ARCH=sm_89 -DPLOW_CUBIN_GEMMA=OFF \
  "-DPLOW_EXTRA_DEFINES=-DPLOW_SPEECH_OPS=0x13C00000001ull;-DPLOW_SPEECH_CONV_ARMS=0x6Full" > "$out/cmake.log"
make -C "$out/cmake" -f CMakeFiles/nv_cubins.dir/build.make cubin/interp_sm89_speech.cubin >> "$out/cmake.log"
cp "$out/cmake/cubin/interp_sm89_speech.cubin" "$out/"
ln -sf ../interp_sm89_speech.cubin "$out/codec/interp_sm89_speech.cubin"
git rev-parse HEAD > "$out/commit"
sha256sum "$out/voxcpm2.pkt" "$out/codec/audiovae.pkt" "$out/interp_sm89_speech.cubin" > "$out/sha256"
