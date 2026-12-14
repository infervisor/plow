# cohere-transcribe-2 — tpu-v6e-bf16

Status: **emits**. Reference: `infervisor/cohere-transcribe-2:tpu-v6e-bf16`.

Cohere Transcribe 2 (BF16) on 1× Google TPU v6e: encoder rungs `800 / 1600 / 3500` frames (438
cross-attention rows), 32 packed decode slots at 1,024-token context, and an 8-step early-stop
scalar greedy decoder with the harvested Pallas 128-row `causal_prefix_attention` card.

## Build and reproduce

```bash
nix develop -c cargo build --release -p plowc -p plowrt --features tpu
export PYREF=$(nix develop .#tpu -c sh -c 'command -v python3')
PLOW_CKPT=<ckpt dir> PB_TPU_LIB=<libtpu.so> \
  nix develop .#speech-eval -c asr-eval-python scripts/campaign/campaign.py build \
    recipes/infervisor/cohere-transcribe-2/tpu-v6e-bf16.toml --out "$OUT"
nix develop .#speech-eval -c asr-eval-python scripts/check_recipe.py \
  recipes/infervisor/cohere-transcribe-2/tpu-v6e-bf16.toml --objects "$OUT/assets" --strict
```

## Serve and gate

```bash
./target/release/plowrt serve \
  --tpu-lib "$PB_TPU_LIB" \
  --port 8080 \
  --asr-packet "cohere-transcribe-2=$OUT/assets,checkpoint=$PLOW_CKPT,backend=tpu"

ASR_MANIFEST=<manifest.json> nix develop .#speech-eval -c asr-eval-python \
  scripts/campaign/campaign.py gate recipes/infervisor/cohere-transcribe-2/tpu-v6e-bf16.toml \
    --assets "$OUT/assets" --checkpoint "$PLOW_CKPT" --out "$OUT/gate"
```

See [docs/runtime/asr.md](../../../docs/runtime/asr.md).
