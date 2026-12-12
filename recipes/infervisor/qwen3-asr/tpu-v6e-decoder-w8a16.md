# qwen3-asr — tpu-v6e-decoder-w8a16

Status: **emits**. Reference: `infervisor/qwen3-asr:tpu-v6e-decoder-w8a16`.

Qwen3-ASR-1.7B on 1× Google TPU v6e: FP8 (`f8e4m3b11fnuz`) decoder projections and output head,
BF16 activations and acoustic encoder (800 mel frames / 104 acoustic rows), 32 packed decode slots
at 1,024-token context, and 1-token scalar step for optimal mixed-traffic goodput.

## Build and reproduce

```bash
nix develop -c cargo build --release -p plowc -p plowrt --features tpu
export PYREF=$(nix develop .#quantize -c sh -c 'command -v python3')
PLOW_CKPT=<hf dir> PB_TPU_LIB=<libtpu.so> \
  nix develop .#speech-eval -c asr-eval-python scripts/campaign/campaign.py build \
    recipes/infervisor/qwen3-asr/tpu-v6e-decoder-w8a16.toml --out "$OUT"
nix develop .#speech-eval -c asr-eval-python scripts/check_recipe.py \
  recipes/infervisor/qwen3-asr/tpu-v6e-decoder-w8a16.toml --objects "$OUT/assets" --strict
```

## Serve and gate

```bash
./target/release/plowrt serve \
  --tpu-lib "$PB_TPU_LIB" \
  --port 8080 \
  --asr-packet "qwen3-asr=$OUT/assets,checkpoint=$OUT/checkpoint,backend=tpu"

ASR_MANIFEST=<manifest.json> nix develop .#speech-eval -c asr-eval-python \
  scripts/campaign/campaign.py gate recipes/infervisor/qwen3-asr/tpu-v6e-decoder-w8a16.toml \
    --assets "$OUT/assets" --checkpoint "$OUT/checkpoint" --out "$OUT/gate"
```

See [docs/runtime/asr.md](../../../docs/runtime/asr.md).
