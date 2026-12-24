# veena — sm89-l4-tp1

Status: **emits**. Reference: `infervisor/veena:sm89-l4-tp1`.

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
nix develop --command env \
  NVCC_APPEND_FLAGS=-DPLOW_SPEECH_CONV_TF32_1X=1 \
  PLOW_DECODE_BATCH_LADDER=1,2,4,8,16,24,32,48,64 \
  PLOW_EMIT_DECODE_CUBLASLT=1 \
  PLOW_EMIT_DECODE_CUBLASLT_HEAD=1 \
  PLOW_EMIT_DECODE_CUBLASLT_MIN_ROWS=16 \
  PLOW_EMIT_PACKED_PREFILL=1 \
  PLOW_EMIT_PACKED_PREFILL_SMALL_HD=1 \
  PLOW_EMIT_PREFILL_CUBLASLT=1 \
  PLOW_EMIT_REWRITE=1 \
  PLOW_FP8=1 \
  PLOW_FP8_KV=1 \
  PLOW_MAX_CHUNK=512 \
  PLOW_NO_GLU_FUSE=1 \
  PLOW_NV_FA_FOLD=1 \
  PLOW_PF_LADDER_APPEND=16,32,64,256 \
  PLOW_TTS_CODEC_DIR={out}/prep/snac \
  PLOW_TTS_PROFILE=veena \
  PLOW_VERIFY_BIN={repo}/lean-plow/.lake/build/bin/plow_verify \
  PLOW_W8A8=1 \
  ./target/release/plowc \
  --hf-dir $CKPT \
  --served-name veena \
  --out $ASSETS
```
<!-- /plow:recipe:emit -->

## 4. Gates

<!-- plow:recipe:gates -->
```bash
# gates.python = {env:PYREF}
# tts_cer
#   arms = ['--conc 1 --stream --wav --n 16', '--conc 8 --stream --wav --n 16']
#   cer_median_max = 0.05
```
<!-- /plow:recipe:gates -->

## 5. Serve

<!-- plow:recipe:serve -->
```bash
# From the distribution — resolves the variant for this machine:
plowrt load infervisor/veena:sm89-l4-tp1
plowrt serve --model infervisor/veena:sm89-l4-tp1 --port 8080

# Equivalently, from a locally built asset directory:
nix develop --command env \
  PLOW_DECODE_PIPELINE=1 \
  PLOW_LT_FP8_FAST_ACCUM_MAX_K=8192 \
  PLOW_TTS_CODEC_SCHED=1 \
  PLOW_TTS_REALTIME=0 \
  PLOW_VMM_LIVE=1 \
  ./target/release/plowrt serve --assets $ASSETS --port 8080
```
<!-- /plow:recipe:serve -->
