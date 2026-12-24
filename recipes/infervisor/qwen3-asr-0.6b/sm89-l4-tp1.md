# qwen3-asr-0.6b — sm89-l4-tp1

Status: **emits**. Reference: `infervisor/qwen3-asr-0.6b:sm89-l4-tp1`.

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
  PLOW_ASR_AUDIO_ADA_FP8=1 \
  PLOW_ASR_PACKED_MAX_CHUNKS=128 \
  PLOW_DECODE_BATCH_LADDER=1,2,4,8,16,24,32,48,64,96,128,192,256 \
  PLOW_EMIT_DECODE_CUBLASLT=1 \
  PLOW_EMIT_DECODE_CUBLASLT_HEAD=1 \
  PLOW_EMIT_DECODE_CUBLASLT_MIN_ROWS=24 \
  PLOW_EMIT_PACKED_PREFILL=1 \
  PLOW_EMIT_PACKED_PREFILL_SMALL_HD=1 \
  PLOW_EMIT_PREFILL_CUBLASLT=1 \
  PLOW_EMIT_REWRITE=1 \
  PLOW_FP8=1 \
  PLOW_FP8_HEAD=1 \
  PLOW_FP8_KV=1 \
  PLOW_MAX_CHUNK=1024 \
  PLOW_NO_GLU_FUSE=1 \
  PLOW_NV_FA_FOLD=1 \
  PLOW_PF_LADDER_APPEND=256,384,512,768 \
  PLOW_VERIFY_BIN={repo}/lean-plow/.lake/build/bin/plow_verify \
  PLOW_W8A8=1 \
  ./target/release/plowc \
  --hf-dir $CKPT \
  --served-name qwen3-asr-0.6b \
  --out $ASSETS
```
<!-- /plow:recipe:emit -->

## 4. Gates

<!-- plow:recipe:gates -->
```bash
# gates.python = {env:PYREF}
# asr_wer
#   manifest = {env:ASR_MANIFEST}
#   conc = 1,16,128,256
#   wer_max = 0.045
```
<!-- /plow:recipe:gates -->

## 5. Serve

<!-- plow:recipe:serve -->
```bash
# From the distribution — resolves the variant for this machine:
plowrt load infervisor/qwen3-asr-0.6b:sm89-l4-tp1
plowrt serve --model infervisor/qwen3-asr-0.6b:sm89-l4-tp1 --port 8080

# Equivalently, from a locally built asset directory:
nix develop --command env \
  PLOW_ASR_ENCODE_HOLD_INFLIGHT=4 \
  PLOW_ASR_ENCODE_HOLD_MS=6 \
  PLOW_LIVE_CTX=1024 \
  PLOW_LT_FP8_FAST_ACCUM_MAX_K=2048 \
  PLOW_PF_BACK_TO_BACK=1 \
  PLOW_PF_DEFER_DECODE=1 \
  PLOW_VMM_PREFIX=1 \
  ./target/release/plowrt serve --assets $ASSETS --port 8080
```
<!-- /plow:recipe:serve -->
