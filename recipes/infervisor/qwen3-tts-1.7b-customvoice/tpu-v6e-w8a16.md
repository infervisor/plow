# qwen3-tts-1.7b-customvoice — tpu-v6e-w8a16

Status: **emits**. Reference: `infervisor/qwen3-tts-1.7b-customvoice:tpu-v6e-w8a16`.

Qwen3-TTS-1.7B CustomVoice on 1× Google TPU v6e: W8A16 FP8 generator executables at widths 1, 4,
and 16 (sharing one resident weight allocation via `TpuPrograms::load_variants`, with in-packet
active-lane compaction) plus the waveform decoder.

## Build and reproduce

```bash
nix develop -c cargo build --release -p plowc -p plowrt --features tpu
export PYREF=$(nix develop .#quantize -c sh -c 'command -v python3')
PLOW_CKPT=<hf dir> PB_TPU_LIB=<libtpu.so> PB_TPU_TTS_ARCHIVE=<pinned tar.gz> \
  nix develop -c python3 scripts/campaign/campaign.py build \
    recipes/infervisor/qwen3-tts-1.7b-customvoice/tpu-v6e-w8a16.toml --out "$OUT"
nix develop -c python3 scripts/check_recipe.py \
  recipes/infervisor/qwen3-tts-1.7b-customvoice/tpu-v6e-w8a16.toml --objects "$OUT/assets" --strict
```

See [docs/runtime/tts.md](../../../docs/runtime/tts.md).
