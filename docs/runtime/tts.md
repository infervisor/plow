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

The TPU v6e recipes for Qwen3-TTS-1.7B CustomVoice (`recipes/infervisor/qwen3-tts-1.7b-customvoice/tpu-v6e-w8a16.toml`)
and VoxCPM2 (`recipes/infervisor/voxcpm2/tpu-v6e-bf16.toml`) rebuild fixed-shape generators
sharing one prepared weight file plus a waveform decoder. Each recipe pins the SHA-256 of the
external StableHLO source archive (`PB_TPU_TTS_ARCHIVE`) and every prepared weight file.

Set `PLOW_CKPT` to the model snapshot at the recipe's checkpoint revision, `PB_TPU_LIB`
to the target's libtpu, `PB_TPU_TTS_ARCHIVE` to the pinned StableHLO `.tar.gz` archive,
and `OUT` to a fresh output directory. The existing `quantize` Nix
shell supplies PyTorch, safetensors and NumPy for CPU weight preparation.

```bash
recipe=recipes/infervisor/qwen3-tts-1.7b-customvoice/tpu-v6e-w8a16.toml
nix develop -c cargo build --release -p plowc -p plowrt --features tpu
export PYREF=$(nix develop .#quantize -c sh -c 'command -v python3')
nix develop -c python3 scripts/campaign/campaign.py build "$recipe" --out "$OUT"
nix develop -c python3 scripts/check_recipe.py "$recipe" --objects "$OUT/assets" --strict
```

For VoxCPM2 use `recipes/infervisor/voxcpm2/tpu-v6e-bf16.toml` and its corresponding
checkpoint. Each program directory under
`assets/` contains a PJRT executable, its signature and its object inventory. The recipe's
`emit.programs` table maps each executable to its directory under `assets/weights/`.
These fixed-shape programs run through Plow's TPU packet interpreter for offline synthesis.
The caller forms each batch before launch. Every lane uses the same model and generation
returns the batch together. Live request admission and streaming waveform delivery would
require a TPU TTS serving route.

The `qwen3-tts-1.7b-customvoice/tpu-v6e-w8a16.toml` recipe emits generators for 1, 4 and 16
prompts with FP8 weight storage, BF16 activations and a shared waveform decoder. Compare the weight
digests, generated frame counts and code sequences at each width when replaying an experiment.
Natural stopping lengths can change with precision, so use a fixed frame budget to compare kernel
throughput. VoxCPM2 uses the BF16 recipe (`voxcpm2/tpu-v6e-bf16.toml`) to preserve reference audio
fidelity.

The Qwen width-16 generator checks for finished prompts after frame 24. If one to four
prompts remain, it gathers their decoder states on device and finishes them at width four.
Five to eight active prompts run at width eight through frame 30. If four or fewer remain,
they finish at width four. Larger groups at frame 24 keep width 16. Results
return in their original request order. The width decision
occurs inside the packet and adds no host synchronization or admission delay.

### TPU speech capabilities

| Model | Upstream interface | Current v6e replay interface |
|---|---|---|
| Qwen3-TTS-1.7B CustomVoice | Nine named voices, ten languages, delivery instructions and streaming | Five text token IDs per lane. English, Ryan and greedy generation are compiled into the generator. Up to 64 frames. The fixed waveform decoder accepts 29 frames and emits 24 kHz PCM. |
| VoxCPM2 | Multilingual synthesis, voice design, reference-audio cloning, continuation and streaming | Seven text token IDs and a noise tensor per lane. The ten-step sampler emits up to 32 latent patches. The fixed waveform decoder accepts 56 latent positions and emits 48 kHz PCM at the tested rate. |

The native interfaces are documented in the [Qwen3-TTS CustomVoice model card](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) and the [VoxCPM2 model card](https://huggingface.co/openbmb/VoxCPM2).

For registered speech bundles, clients discover supported settings under
`GET /v1/models` → `x_plow_speech`. The card includes voices, languages, instructions,
reference-audio and transcript modes, stream support, audio formats and sampling defaults.
`POST /v1/audio/speech` validates the request against the loaded bundle. The two TPU
recipes above expose tensor signatures to offline callers. Neither registers an HTTP speech
model or accepts a stream of text or audio.

For W8 replay, a host can load the 1-, 4- and 16-lane executables together with
`TpuPrograms::load_variants`, passing the three generator inventories and their common
checkpoint. Each executable keeps its own input and output shapes. The host selects the
program by name on each call. Weights stay resident across calls and all three widths
share the allocation. Load the codec separately with its own checkpoint.

To reproduce a grouped load with the existing `packet_bench --tpu` harness, use the
single-lane generator as `OBJECT_DIR`, select the desired width with `PROGRAM`, pass
that width's input and output maps, and append
`--bindings --resident-variant "$OBJECTS/qwen-generate-b4" --resident-variant "$OBJECTS/qwen-generate-b16"`.
Use the corresponding `vox-generate` directories for VoxCPM2. The JSON result reports
program load time, reserved persistent tensor bytes and warmed execution time separately.

Internal fixed-input evaluation can use these packets. Customer streaming requires a
text frontend, generator-to-codec handoff for variable lengths and a TPU speech route.
Release evidence should include waveform intelligibility and speaker fidelity on the
exposed controls, plus first-audio p99, output gaps and per-model goodput under mixed
burst, sustained and random arrivals.
