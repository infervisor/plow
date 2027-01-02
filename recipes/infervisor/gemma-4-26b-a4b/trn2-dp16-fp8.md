# gemma-4-26b-a4b — trn2-dp16-fp8

Status: **emits**. Reference: `infervisor/gemma-4-26b-a4b:trn2-dp16-fp8`.

The command blocks below are generated from the recipe TOML by
`scripts/render_recipe.py`; edit the TOML, not the blocks. Prose outside
the markers is hand-written.

**Not validated yet:** the packet of this recipe has passed no gate against FP32 and has no measured speed.

**Not complete yet:** the 2,048-row run is meant to run whole experts, in 28 passes and with a second copy of 48 experts
a layer. plowc does not take their plan yet. Until then the command below builds the slower form of that run.

## 1. Prepare the checkpoint

The published checkpoint has no `tokenizer.json`, here as in the H100 recipe of this model. Make a directory that
links its files and that of `google/gemma-4-26B-A4B-it`, and use it as `$CKPT` and for `load --checkpoint`. A
checkpoint without one is refused.

<!-- plow:recipe:prepare -->
```bash
# This model needs no preparation step.
```
<!-- /plow:recipe:prepare -->

## 2. Build the interpreter objects

<!-- plow:recipe:objects -->
```bash
# The emit compiles the executables too.
```
<!-- /plow:recipe:objects -->

## 3. Emit the packet

<!-- plow:recipe:emit -->
```bash
nix develop --command env \
  PLOW_EMIT_REWRITE=1 \
  ./target/release/plowc \
  --hf-dir $CKPT \
  --gpu trn2 \
  --arch trn2 \
  --emit devblob+cubin \
  --max-ctx 16384 \
  --served-name gemma-4-26b-a4b-it-fp8 \
  --batch 1,4,8,16,32 \
  --neuron-prefix-entries 48 \
  --neuron-prefill-tiles 2,4,16 \
  --neuron-prefill-reach 4096,8192,12288 \
  --neuron-python {env:PLOW_NEURON_PYTHON} \
  --out $ASSETS
```
<!-- /plow:recipe:emit -->

Then check the order of accesses of every executable, on one chip. `pack`, `publish` and `push` refuse a packet
without it:

```bash
scripts/bench/neuron_check.sh --packet $ASSETS/neuron
```

## 4. Gates

<!-- plow:recipe:gates -->
```bash
# This recipe declares no gates.
```
<!-- /plow:recipe:gates -->

## 5. Serve

- A trn2.48xlarge with `libnrt.so.1` of the Neuron runtime. Only version 2.36.47 is tested; `load` refuses one without
  the calls that plowrt needs, and warns about any other than the executables were checked on.
- Build `plowrt` with its default features and `neuron`: `cargo build --release -p plowrt --features neuron`. `load`
  needs `dist` too.
- `load` packs the weights from the checkpoint and needs room for them beside the checkpoint itself: 28.3 GB without
  the 2,048-row run, more with it.
- `PLOW_PF_STAGES=1` puts a decode step behind every stage of a 2,048-row run. Running answers get their tokens at
  shorter intervals and short prompts start sooner, for a later first token of the long prompt
  (`docs/flags-reference.md`).
- The settings below are in the bundle and `serve --model` takes them from there. On a host with fewer chips give
  their number: `--dp 1`.

<!-- plow:recipe:serve -->
```bash
# From the distribution — resolves the variant for this machine:
plowrt load infervisor/gemma-4-26b-a4b:trn2-dp16-fp8
plowrt serve --model infervisor/gemma-4-26b-a4b:trn2-dp16-fp8 --port 8080

# Equivalently, from a locally built asset directory:
nix develop --command env \
  PLOW_DP=16 \
  PLOW_EXIT_ON_ENGINE_DEATH=1 \
  PLOW_PF_STAGES=1 \
  ./target/release/plowrt serve --assets $ASSETS --port 8080
```
<!-- /plow:recipe:serve -->

