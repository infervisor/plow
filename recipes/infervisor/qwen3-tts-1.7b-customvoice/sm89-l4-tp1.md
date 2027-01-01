# qwen3-tts-1.7b-customvoice — sm89-l4-tp1

Status: **emits**. Reference: `infervisor/qwen3-tts-1.7b-customvoice:sm89-l4-tp1`.

The command blocks below are generated from the recipe TOML by
`scripts/render_recipe.py`; edit the TOML, not the blocks. Prose outside
the markers is hand-written.

## 1. Prepare the checkpoint

<!-- plow:recipe:prepare -->
```bash
# This model needs no preparation step.
```
<!-- /plow:recipe:prepare -->

## 2. Build the interpreter objects

<!-- plow:recipe:objects -->
```bash
# This target builds no interpreter objects (CPU has no emit target).
```
<!-- /plow:recipe:objects -->

## 3. Emit the packet

<!-- plow:recipe:emit -->
```bash
# Speech tag policy
# {
#   "evidence": [
#     "hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice@0c0e3051f131929182e2c023b9537f8b1c68adfe; L4 Whisper CER 0.000 at c1 (n=16) and c32 (n=64)"
#   ],
#   "version": 1,
#   "waiver": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice controls prosody via the instructions field rather than inline paralinguistic tags"
# }
nix develop --command env \
  NVCC_APPEND_FLAGS=-DPLOW_SPEECH_CONV_TF32_1X=1 \
  PLOW_CODEC_RING_KV=1 \
  PLOW_DECODE_BATCH_LADDER=1,2,4,8,16,24,32,48,64 \
  PLOW_DEPTH_ATTN_FOLD=1 \
  PLOW_EMIT_CODEC_CONV_OBJECT=0 \
  PLOW_EMIT_CODEC_STEP_CAPACITIES=1:2,2:1,2:2,8:2,2:4,8:4,12:4,24:4,2:8,4:8,8:8,16:8,32:8 \
  PLOW_EMIT_DECODE_CUBLASLT=1 \
  PLOW_EMIT_DECODE_CUBLASLT_MIN_ROWS=32 \
  PLOW_EMIT_FISH_CODEC_MAX_ROWS=256 \
  PLOW_EMIT_PACKED_PREFILL=1 \
  PLOW_EMIT_PACKED_PREFILL_SMALL_HD=1 \
  PLOW_EMIT_PREFILL_CUBLASLT=1 \
  PLOW_EMIT_REWRITE=1 \
  PLOW_FUSE_KV_HNR=1 \
  PLOW_MAX_CHUNK=512 \
  PLOW_NO_GLU_FUSE=1 \
  PLOW_NV_DENSE_TUNE=1 \
  PLOW_NV_FA_FOLD=1 \
  PLOW_PF_LADDER_APPEND=16,32,64,256 \
  PLOW_TTS_CODEC_DIR={out}/prep/codec \
  PLOW_TTS_PROFILE=qwen3_tts \
  PLOW_VERIFY_BIN={repo}/lean-plow/.lake/build/bin/plow_verify \
  ./target/release/plowc \
  --hf-dir $CKPT \
  --served-name qwen3-tts-1.7b-customvoice \
  --out $ASSETS
```
<!-- /plow:recipe:emit -->

## 4. Gates

<!-- plow:recipe:gates -->
```bash
# gates.python = {env:PYREF}
# tts_cer
#   arms = ['--conc 1 --stream --wav --n 16 --prompt-set chatterbox --voice ryan', '--conc 32 --stream --wav --n 64 --prompt-set chatterbox --voice ryan']
#   cer_median_max = 0.05
```
<!-- /plow:recipe:gates -->

## 5. Serve

<!-- plow:recipe:serve -->
```bash
# From the distribution — resolves the variant for this machine:
plowrt load infervisor/qwen3-tts-1.7b-customvoice:sm89-l4-tp1
plowrt serve --model infervisor/qwen3-tts-1.7b-customvoice:sm89-l4-tp1 --port 8080

# Equivalently, from a locally built asset directory:
nix develop --command env \
  PLOW_DECODE_PIPELINE=1 \
  PLOW_TTS_CODEC_SCHED=1 \
  PLOW_TTS_REALTIME=0 \
  PLOW_TTS_STREAM_STEP_FRAMES=4 \
  PLOW_VMM_LIVE=1 \
  ./target/release/plowrt serve --assets $ASSETS --port 8080
```
<!-- /plow:recipe:serve -->
