#!/usr/bin/env bash
# Build recipes/infervisor/voxcpm2/sm89-l4-tp1.toml through the canonical `plowc` flow:
# native BF16 (or --fp8 Per-Row FP8 E4M3) VoxCPM2 (`tts.voxcpm.v1`) + FP32 48 kHz causal
# streaming AudioVAE V2 (`voxcpm.audiovae.v1`) with strict egglog whole-graph rewrite
# (`PLOW_EMIT_REWRITE=1`) and sm_89 speech objects (lean zero-Conv1d LM cubin + conv-enabled
# AudioVAE cubin).
# Run inside `nix develop` (or with PLOW_CAMPAIGN_NO_NIX=1 on a hand-built CUDA box).
#
#   scripts/tts/nvidia/voxcpm2_l4_build.sh [--fp8] <openbmb/VoxCPM2 hf dir> <fresh dir> [n_cu]
set -euo pipefail
fp8_env=()
if [ "${1:-}" = "--fp8" ]; then
  fp8_env=(PLOW_FP8=1)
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
"$py" scripts/tts/voxcpm2_prep.py "$out/prep" --source "$ckpt"

cargo build --release -p plowc --bin plowc
target=${CARGO_TARGET_DIR:-$repo/target}
env PLOW_EMIT_REWRITE=1 \
    PLOW_TTS_CODEC_DIR="$out/prep/audiovae" \
    "${fp8_env[@]}" \
    "$target/release/plowc" \
      --hf-dir "$out/prep/lm" \
      --gpu l4 \
      --arch sm_89 \
      --n-cu "$n_cu" \
      --emit devblob+cubin \
      --out "$out"

git rev-parse HEAD > "$out/commit"
sha256sum "$out/voxcpm2.pkt" "$out/codec/audiovae.pkt" "$out/interp_sm89_speech.cubin" "$out/codec/interp_sm89_speech.cubin" > "$out/sha256"
