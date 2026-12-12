# gemma-4-26b-a4b — tpu-v6e-int8

Status: **emits**. Reference: `infervisor/gemma-4-26b-a4b:tpu-v6e-int8`.

Gemma-4-26B-A4B-it (128 routed experts, top-8) in W8A8 `int8` with FP8 (`f8e4m3b11fnuz`) KV cache
on 1× Google TPU v6e (32 GiB HBM, 20 slots × 12 K context, slot compaction, context attend ladder,
mixed decode+prefill launches, and `--logits` host sampling).

## Build and reproduce

```bash
nix develop -c cargo build --release -p plowc -p plowrt --features tpu
export PYREF=$(nix develop .#tpu -c sh -c 'command -v python3')
GEMMA4_26B_CHECKPOINT=<hf dir> PB_TPU_LIB=<libtpu.so> \
  nix develop -c python3 scripts/campaign/campaign.py build \
    recipes/infervisor/gemma-4-26b-a4b/tpu-v6e-int8.toml --out "$OUT"
nix develop -c python3 scripts/check_recipe.py \
  recipes/infervisor/gemma-4-26b-a4b/tpu-v6e-int8.toml --objects "$OUT/assets" --strict
```

## Serve

```bash
./target/release/plowrt serve \
  --tpu-lib "$PB_TPU_LIB" \
  --assets "$OUT/assets" \
  --checkpoint "$OUT/checkpoint" \
  --port 8080
```

See [docs/arch/32-tpu-backend.md](../../../docs/arch/32-tpu-backend.md) and
[docs/bringup/isa/tpu-v6e.md](../../../docs/bringup/isa/tpu-v6e.md).
