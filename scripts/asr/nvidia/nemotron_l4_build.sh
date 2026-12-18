#!/usr/bin/env bash
# Build recipes/infervisor/nemotron-3.5-asr/{sm89-l4,sm89-l40s,sm90a-h100}-tp1.toml: the RNNT packet
# pipeline (offline buckets + cache-aware stream programs) and the speech object beside it. Run inside
# `nix develop`. <n_cu>: 58 (L4, default), 142 (L40S), 132 (H100) or 188 (RTX PRO 6000); <arch>: sm_89 (default),
# sm_90a or sm_120a.
#
#   scripts/asr/nvidia/nemotron_l4_build.sh [--precision fp8|q8|bf16] [--hf-dir DIR] <nemotron-3.5-asr-streaming-0.6b.q8_0.gguf> <fresh dir> [n_cu] [arch]
set -euo pipefail
precision=fp8
hf_dir=""
stream_slots=2048
while [ $# -gt 0 ]; do
  case "$1" in
    --precision) precision=${2:?--precision requires fp8|q8|bf16}; shift 2 ;;
    --hf-dir) hf_dir=$(realpath "${2:?--hf-dir requires a directory}"); shift 2 ;;
    --stream-slots) stream_slots=${2:?--stream-slots requires an integer}; shift 2 ;;
    *) break ;;
  esac
done
gguf=$(realpath "$1")
out=$2
n_cu=${3:-58}
arch=${4:-sm_89}
case $arch in
  sm_89) obj=PLOW_SM89_CUBIN stem=interp_sm89 ;;
  sm_90a) obj=PLOW_SM90A_CUBIN stem=interp_sm90a ;;
  sm_120a) obj=PLOW_SM120_CUBIN stem=interp_sm120 ;;
  *) echo "arch $arch: sm_89, sm_90a or sm_120a" >&2; exit 2 ;;
esac
case $precision in
  fp8) ada_flag=--ada-fp8 ;;
  q8) ada_flag=--ada ;;
  bf16) ada_flag=--ada-bf16 ;;
  *) echo "precision $precision: fp8, q8 or bf16" >&2; exit 2 ;;
esac
repo=$(cd "$(dirname "$0")/../../.." && pwd)
[ -e "$out" ] && [ -n "$(ls -A "$out")" ] && { echo "$out exists and is not empty" >&2; exit 2; }
mkdir -p "$out"
out=$(realpath "$out")

cd "$repo"
cargo build --release -p plowrt --features cuda,gguf,dist --example asr_nemotron_pipeline_compile
target=${CARGO_TARGET_DIR:-$repo/target}
if [ "$arch" = "sm_89" ]; then
  # Ada (L4 / L40S) hardware-native Wave 7 lowering across FP8 / lossless Q8_0 / native BF16:
  # full FP16 TC subsampling chain (`Conv0+2 OUT_F16 -> Conv3 128x128 TC -> Conv5 DW -> Conv6 TC`),
  # `OUT_F16` QKV & PW1 intermediates, coalesced SMEM epilogues, swizzled ldmatrix TC GEMMs,
  # Per-Row Q8/FP8 + BF16 activations, fused double LayerNorm, `32x32 WK=2` small-M tiles,
  # packed varlen offline Conformer (`packed.sub.*` + `packed.enc.*` with FP16 TC varlen
  # RelativeAttention & fused GLU+DWConv1d), fused GLU+cached DWConv1d streaming, fused
  # `batch.predict`, device-resident multi-step RNNT greedy decode loops (`batch.decode.loop.{B}.{W}`),
  # 58-SM TC fused RNNT joint+register argmax, model-native trailing_encoder_frames=6,
  # and 384-slot / 256-stream / 64-upload / 64-decode.
  buckets=300,500,700,1000,1400,2000,3000
  hf_args=()
  [ -n "$hf_dir" ] && hf_args=(--hf-dir "$hf_dir")
  "$target/release/examples/asr_nemotron_pipeline_compile" "$ada_flag" "${hf_args[@]}" "$gguf" "$buckets" "$out/nemotron.pkt" 16 "$n_cu" 6 8 64 "$stream_slots" 256 64 64
else
  buckets=200,400,600,800,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3000
  "$target/release/examples/asr_nemotron_pipeline_compile" "$gguf" "$buckets" "$out/nemotron.pkt" 16 "$n_cu"
fi

# Speech ops 163..178 plus 195 (GatherRowsF32: the batched decode's slot and row gathers) and 196
# (CopyColsF32: the stream programs' [cache|new] windows); a packet fails on an object without
# the bits its programs use. StreamTailF32 (222) is past the mask's range, always compiled.
cmake -S runtime -B "$out/cmake" "-DPLOW_CUBIN_NVCC=$(command -v nvcc)" "-D$obj=ON" -DPLOW_CUBIN_SPEECH=ON "-DPLOW_CUBIN_ARCH=$arch" \
  -DPLOW_CUBIN_GEMMA=OFF "-DPLOW_EXTRA_DEFINES=-DPLOW_SPEECH_OPS=0x30000ffffull" > "$out/cmake.log"
cmake --build "$out/cmake" --target nv_cubins >> "$out/cmake.log"
cp "$out/cmake/cubin/${stem}_speech.cubin" "$out/"
cp "$gguf" "$out/tokenizer.q8_0.gguf"
git rev-parse HEAD > "$out/commit"
sha256sum "$out"/nemotron.pkt "$out/${stem}_speech.cubin" > "$out/sha256"
