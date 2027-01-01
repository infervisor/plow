# voxcpm2 — sm89-l4-tp1

Status: **emits**. Reference: `infervisor/voxcpm2:sm89-l4-tp1`.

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
#     "hf:openbmb/VoxCPM2@7936080b41163874f38610f46f438e2c0757f9fd tokenizer.json; L4 Whisper CER 0.000 (n=16)"
#   ],
#   "version": 1,
#   "waiver": "openbmb/VoxCPM2 is trained on plain text without inline paralinguistic control tokens"
# }
nix develop --command env \
  PLOW_EMIT_CODEC_CONV_OBJECT=0 \
  PLOW_EMIT_DECODE_CUBLASLT=1 \
  PLOW_EMIT_REWRITE=1 \
  PLOW_TTS_CODEC_DIR={out}/prep/audiovae \
  ./target/release/plowc \
  --hf-dir $CKPT \
  --served-name voxcpm2 \
  --out $ASSETS
```
<!-- /plow:recipe:emit -->

## 4. Gates

<!-- plow:recipe:gates -->
```bash
# tts_cer
#   arms = ['--conc 1 --stream --wav --n 16 --prompt-set chatterbox --voice default']
#   cer_median_max = 0.05
```
<!-- /plow:recipe:gates -->

## 5. Serve

<!-- plow:recipe:serve -->
```bash
# From the distribution — resolves the variant for this machine:
plowrt load infervisor/voxcpm2:sm89-l4-tp1
plowrt serve --model infervisor/voxcpm2:sm89-l4-tp1 --port 8080

# Equivalently, from a locally built asset directory:
./target/release/plowrt serve --assets $ASSETS --port 8080
```
<!-- /plow:recipe:serve -->
