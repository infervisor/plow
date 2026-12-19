#!/usr/bin/env bash
# Build recipes/infervisor/voxcpm2/sm89-l4-tp1.toml: native BF16 (or --fp8 Per-Row FP8 E4M3)
# VoxCPM2 (`tts.voxcpm.v1`) + FP32 48 kHz causal streaming AudioVAE V2 (`voxcpm.audiovae.v1`)
# and sm_89 speech objects (lean zero-Conv1d LM cubin + conv-enabled AudioVAE cubin).
# Run inside `nix develop` (or with PLOW_CAMPAIGN_NO_NIX=1 on a hand-built CUDA box).
#
#   scripts/tts/nvidia/voxcpm2_l4_build.sh [--fp8] <openbmb/VoxCPM2 hf dir> <fresh dir> [n_cu]
set -euo pipefail
fp8_flag=()
if [ "${1:-}" = "--fp8" ]; then
  fp8_flag=(--fp8)
  shift
fi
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
"$target/release/examples/tts_voxcpm2_compile" "$out/prep" "$out" sm_89 "$n_cu" "${fp8_flag[@]}"

# Lean zero-Conv1d LM cubin (ops 163, 166, 199, 203 -> 0x11000000009, plus RmsNormF32/StreamTailF32)
# keeps local stack lean; codec/audiovae.pkt keeps its own conv-enabled cubin (0x13C00000009, arms 0x6F).
cmake -S runtime -B "$out/cmake-lm" "-DPLOW_CUBIN_NVCC=$(command -v nvcc)" -DPLOW_SM89_CUBIN=ON \
  -DPLOW_CUBIN_SPEECH=ON -DPLOW_CUBIN_ARCH=sm_89 -DPLOW_CUBIN_GEMMA=OFF \
  "-DPLOW_EXTRA_DEFINES=-DPLOW_SPEECH_OPS=0x11000000009ull;-DPLOW_SPEECH_CONV_ARMS=0x0ull" > "$out/cmake-lm.log"
make -C "$out/cmake-lm" -f CMakeFiles/nv_cubins.dir/build.make cubin/interp_sm89_speech.cubin >> "$out/cmake-lm.log"
cp "$out/cmake-lm/cubin/interp_sm89_speech.cubin" "$out/interp_sm89_speech.cubin"

cmake -S runtime -B "$out/cmake-codec" "-DPLOW_CUBIN_NVCC=$(command -v nvcc)" -DPLOW_SM89_CUBIN=ON \
  -DPLOW_CUBIN_SPEECH=ON -DPLOW_CUBIN_ARCH=sm_89 -DPLOW_CUBIN_GEMMA=OFF \
  "-DPLOW_EXTRA_DEFINES=-DPLOW_SPEECH_OPS=0x13C00000009ull;-DPLOW_SPEECH_CONV_ARMS=0x6Full;-DPLOW_SPEECH_CONV_TF32_1X=1" > "$out/cmake-codec.log"
make -C "$out/cmake-codec" -f CMakeFiles/nv_cubins.dir/build.make cubin/interp_sm89_speech.cubin >> "$out/cmake-codec.log"
cp "$out/cmake-codec/cubin/interp_sm89_speech.cubin" "$out/codec/interp_sm89_speech.cubin"

git rev-parse HEAD > "$out/commit"
sha256sum "$out/voxcpm2.pkt" "$out/codec/audiovae.pkt" "$out/interp_sm89_speech.cubin" "$out/codec/interp_sm89_speech.cubin" > "$out/sha256"
