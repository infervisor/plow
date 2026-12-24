# nemotron-3.5-asr — sm89-l4-tp1

Status: **emits**. Reference: `infervisor/nemotron-3.5-asr:sm89-l4-tp1`.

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
  PLOW_ASR_ADA_PRECISION=fp8 \
  PLOW_ASR_DECODE_BATCH=64 \
  PLOW_ASR_FEATURE_FRAMES=300,500,700,1000,1400,2000,3000 \
  PLOW_ASR_JOINT_BATCH=16 \
  PLOW_ASR_STREAM_BATCH=256 \
  PLOW_ASR_STREAM_ROWS=8 \
  PLOW_ASR_STREAM_SLOTS=2048 \
  PLOW_ASR_TRAILING_FRAMES=6 \
  PLOW_ASR_UPLOAD_BATCH=64 \
  PLOW_ASR_UPLOAD_ROWS=64 \
  PLOW_EMIT_REWRITE=1 \
  PLOW_VERIFY_BIN={repo}/lean-plow/.lake/build/bin/plow_verify \
  ./target/release/plowc \
  --hf-dir $CKPT \
  --served-name nemotron-3.5-asr \
  --out $ASSETS
```
<!-- /plow:recipe:emit -->

## 4. Gates

<!-- plow:recipe:gates -->
```bash
# asr_wer
#   manifest = {env:ASR_MANIFEST}
#   conc = 1,4,16,32,64,128,256
#   wer_max = 0.065
```
<!-- /plow:recipe:gates -->

## 5. Serve

<!-- plow:recipe:serve -->
```bash
# From the distribution — resolves the variant for this machine:
plowrt load infervisor/nemotron-3.5-asr:sm89-l4-tp1
plowrt serve --model infervisor/nemotron-3.5-asr:sm89-l4-tp1 --port 8080

# Equivalently, from a locally built asset directory:
./target/release/plowrt serve --assets $ASSETS --port 8080
```
<!-- /plow:recipe:serve -->
