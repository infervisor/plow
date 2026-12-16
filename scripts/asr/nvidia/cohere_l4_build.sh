#!/usr/bin/env bash
# Build recipes/infervisor/cohere-transcribe-2/sm89-l4-tp1.toml: unified 48L Macaron Conformer +
# 8L GQA cross-attention decoder (`cohere_asr_v2.v1`) packet pipeline and sm_89 speech object.
# Run inside `nix develop` (or with PLOW_CAMPAIGN_NO_NIX=1 on a hand-built CUDA box).
#
#   scripts/asr/nvidia/cohere_l4_build.sh <cohere-transcribe-2.0 hf dir> <fresh dir> [n_cu]
set -euo pipefail
ckpt=$(realpath "$1")
out=$2
n_cu=${3:-58}
repo=$(cd "$(dirname "$0")/../../.." && pwd)
[ -e "$out" ] && [ -n "$(ls -A "$out")" ] && { echo "$out exists and is not empty" >&2; exit 2; }
mkdir -p "$out"
out=$(realpath "$out")

cd "$repo"
cargo build --release -p plowrt --features cuda,hf-tokenizer --example asr_cohere_pipeline_compile
target=${CARGO_TARGET_DIR:-$repo/target}
"$target/release/examples/asr_cohere_pipeline_compile" "$ckpt" "$out/cohere.pkt" "$n_cu"

# Speech ops used by Cohere Transcribe 2.0 (163, 166, 167, 169, 171, 173, 176, 178 -> 0xA559)
# plus RmsNormF32 (206 > 204, always compiled).
cmake -S runtime -B "$out/cmake" "-DPLOW_CUBIN_NVCC=$(command -v nvcc)" -DPLOW_SM89_CUBIN=ON \
  -DPLOW_CUBIN_SPEECH=ON -DPLOW_CUBIN_ARCH=sm_89 -DPLOW_CUBIN_GEMMA=OFF \
  "-DPLOW_EXTRA_DEFINES=-DPLOW_SPEECH_OPS=0xA559ull" > "$out/cmake.log"
make -C "$out/cmake" -f CMakeFiles/sm120_cubins.dir/build.make cubin/interp_sm89_speech.cubin >> "$out/cmake.log"
cp "$out/cmake/cubin/interp_sm89_speech.cubin" "$out/"
cp "$ckpt/tokenizer.json" "$out/tokenizer.json"
git rev-parse HEAD > "$out/commit"
sha256sum "$out/cohere.pkt" "$out/interp_sm89_speech.cubin" > "$out/sha256"
