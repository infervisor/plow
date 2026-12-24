# cohere-transcribe-2 — sm89-l4-tp1

Status: **emits**. Reference: `infervisor/cohere-transcribe-2:sm89-l4-tp1`.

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
  PLOW_EMIT_REWRITE=1 \
  PLOW_VERIFY_BIN={repo}/lean-plow/.lake/build/bin/plow_verify \
  ./target/release/plowc \
  --hf-dir $CKPT \
  --served-name cohere-transcribe-2 \
  --out $ASSETS
```
<!-- /plow:recipe:emit -->

## 4. Gates

<!-- plow:recipe:gates -->
```bash
# asr_wer
#   manifest = {env:ASR_MANIFEST}
#   conc = 1,4,16,32,64,128,256,384
#   wer_max = 0.036
```
<!-- /plow:recipe:gates -->

## 5. Serve

<!-- plow:recipe:serve -->
```bash
# From the distribution — resolves the variant for this machine:
plowrt load infervisor/cohere-transcribe-2:sm89-l4-tp1
plowrt serve --model infervisor/cohere-transcribe-2:sm89-l4-tp1 --port 8080

# Equivalently, from a locally built asset directory:
./target/release/plowrt serve --assets $ASSETS --port 8080
```
<!-- /plow:recipe:serve -->
