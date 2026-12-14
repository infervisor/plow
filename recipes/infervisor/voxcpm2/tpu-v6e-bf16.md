# voxcpm2 — tpu-v6e-bf16

Status: **emits**. Reference: `infervisor/voxcpm2:tpu-v6e-bf16`.

VoxCPM2 on 1× Google TPU v6e: BF16 generator executables at widths 1 and 4 (sharing one resident
weight allocation) plus the 48 kHz waveform decoder reproducing reference audio fidelity.

## Build and reproduce

```bash
nix develop -c cargo build --release -p plowc -p plowrt --features tpu
export PYREF=$(nix develop .#quantize -c sh -c 'command -v python3')
PLOW_CKPT=<hf dir> PB_TPU_LIB=<libtpu.so> PB_TPU_TTS_ARCHIVE=<pinned tar.gz> \
  nix develop -c python3 scripts/campaign/campaign.py build \
    recipes/infervisor/voxcpm2/tpu-v6e-bf16.toml --out "$OUT"
nix develop -c python3 scripts/check_recipe.py \
  recipes/infervisor/voxcpm2/tpu-v6e-bf16.toml --objects "$OUT/assets" --strict
```

See [docs/runtime/tts.md](../../../docs/runtime/tts.md).
