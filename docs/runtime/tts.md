# TTS Runtime Pipeline

Crisp technical specification of Text-to-Speech (TTS) serving and codec streaming in `plowrt`.

---

## 1. Synthesis Pipeline

```
Text Tokens → Acoustic Backbone (Flow Matching / Diffusion) → Neural Vocoder (Mimi / EnCodec) → Audio PCM
```

* **Acoustic Backbone:** Generates multi-codebook latent acoustic frames from input text and prosody conditioning.
* **Neural Vocoder:** Decodes discrete acoustic tokens into 24kHz / 48kHz PCM audio waveform.
* **Codec Ring Buffers:** Slot-indexed circular ring buffers (`PLOW_CODEC_RING_KV=1`) stream audio chunks with sub-50ms Time-to-First-Audio (TTFA).

---

## 2. Real-Time Streaming Controls

* **Device-Side Sampling (`PLOW_TTS_DEVICE_CONTROL=1`):** Eliminates host round-trips for top-$p$ acoustic codebook sampling.
* **Lookahead Framing:** First audio chunk emitted within 2–4 lookahead frames (`PLOW_TTS_FIRST_LOOKAHEAD=2`).
* **Turn Budgets:** Enforces end-to-end voice latency SLA ($T_{\text{TTFA}} \le 120\text{ ms}$).

---

## 3. Verification

* Acoustic parity validated via `scripts/tts/gate.py` against reference PyTorch model.

## Rebuilding the TPU v6e offline programs

The experimental BF16 recipes for Qwen3-TTS-1.7B CustomVoice and VoxCPM2 live in
`scripts/campaign/recipes/`. Each rebuilds a single-request generator, a four-request
generator and a waveform decoder. The two generators share one prepared weight file.
The six StableHLO sources and their Plow signatures are stored in
`perf-data/packets/tpu-v6e-tts-stablehlo.tar.gz`. The recipe verifies the source archive and prepared weight digests.

Set `PLOW_CKPT` to the model snapshot at the recipe's checkpoint revision, `PB_TPU_LIB`
to the target's libtpu and `OUT` to a fresh output directory. The existing `quantize` Nix
shell supplies PyTorch, safetensors and NumPy for CPU weight preparation.

```bash
recipe=scripts/campaign/recipes/qwen3-tts-1.7b-customvoice.tpu-v6e.bf16.toml
nix develop -c cargo build --release -p plowc -p plowrt --features tpu
export PYREF=$(nix develop .#quantize -c sh -c 'command -v python3')
nix develop -c python3 scripts/campaign/campaign.py build "$recipe" --out "$OUT"
nix develop -c python3 scripts/check_recipe.py "$recipe" --objects "$OUT/assets" --strict
```

For VoxCPM2 use `scripts/campaign/recipes/voxcpm2.tpu-v6e.bf16.toml` and its corresponding
checkpoint. Each program directory under
`assets/` contains a PJRT executable, its signature and its object inventory. The recipe's
`emit.programs` table maps each executable to its directory under `assets/weights/`.
These fixed-shape programs run through Plow's TPU packet interpreter for offline synthesis.
The caller forms each batch before launch. Every lane uses the same model and generation
returns the batch together. Live request admission and streaming waveform delivery would
require a TPU TTS serving route.

The experimental `qwen3-tts-1.7b-customvoice.tpu-v6e.w8a16.toml` uses the same build command
and source checkpoint. It emits generators for 1, 4 and 16 prompts with FP8 weight storage,
BF16 activations and a shared waveform decoder. Compare the weight digests, generated frame counts
and code sequences at each width when replaying an experiment. Natural stopping lengths can
change with precision, so use a fixed frame budget to compare kernel throughput.

The experimental `voxcpm2.tpu-v6e.w8a16.toml` replays the ten-step VoxCPM2 sampler with
FP8 generator matrices and grouped query heads. It includes the original waveform decoder
and generator widths 1, 4 and 16. At width 16, 48 short prompts took 455 ms of generator
time in total, down from 1,117 ms. Transcribing the generated waveforms increased word errors
from 17 to 22 with Qwen3-ASR and from 16 to 23 with Cohere Transcribe 2 across 169 words.
Use the BF16 recipe to reproduce the reference audio.

The Qwen width-16 generator checks for finished prompts after frame 24. If one to four
prompts remain, it gathers their decoder states on device and finishes them at width four.
Five to eight active prompts finish at width eight. Larger groups keep width 16. Results
return in their original request order. The width decision
occurs inside the packet and adds no host synchronization or admission delay.
