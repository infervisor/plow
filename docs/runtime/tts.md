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

## 4. Speech API and voice selection

Use `POST /v1/audio/speech` for new clients. Read `x_plow_speech` on
`GET /v1/models/{model}` for voice IDs, sample rate, formats, and model controls.
PlowRT defaults to WAV. Request `pcm` for raw mono signed 16-bit little-endian audio.
Set `sample_rate` explicitly when a PCM consumer expects a particular rate.

```sh
curl -fsS http://localhost:8110/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"voxcpm2","voice":"default","input":"Welcome back.","response_format":"wav"}' \
  -o speech.wav
```

PlowRT also supports `stream: true` for chunked HTTP audio and `/v1/tts/stream`
for binary WebSocket audio. These use the same request fields.

### Packet voices and optional presets

The serving pipeline obtains native voices from the packet's prompt tables,
declared voice names or tokenizer. Both speech frontends use the resulting
`SpeechSpec` and honor `--tts-voice`. A reference-only packet needs a preset
for voice-ID requests. It can also receive inline audio through the OpenAI API.

For packets with a reference encoder, optionally place `voices/catalog.json`
under the asset directory and a matching `voices/{voice_id}.wav` beside it for
each entry. Use approved clips within the encoder's input limit and at most
30 seconds long. The server resamples them at binding time to the encoder's
declared input rate. Add `ref_text` to an entry when the packet requires a
transcript. A packet without transcript support rejects that field.

```json
[
  {"voice_id":"demo","name":"Demo","category":"synthetic","gender":"","languages":["en"],"gain_db":0}
]
```

IDs start with a lowercase ASCII letter or digit and can also contain `-` or `_`.
They have a 64-byte limit. Presets cannot shadow a native voice or use the
reserved ID `default`. Gain is optional and ranges from −12 to +12 dB.
Choose either a preset or inline reference audio for each request.

### Leher-compatible clients

The voice-based HTTP and WebSocket routes use the same speech pipeline as
`/v1/audio/speech`. `GET /v1/voices` lists each voice with its canonical
`model` and display labels. Append `?model=<slug>` to the list or synthesis
URL to select a model. Registry aliases resolve to their canonical model.
If two models share a voice ID, specify the model to avoid an ambiguity error.
An explicit unknown `model` never falls back to another model.

For existing clients, `model_id` also selects a known local model. Other provider
IDs are ignored. `language_code` is forwarded when a packet supports language
selection. The packet validates the language against its advertised list.

| Route under `/v1/text-to-speech/{voice_id}` | Input and response |
| --- | --- |
| POST at the base path or `/stream` | JSON `{"text":"Welcome back."}` returns complete or chunked audio |
| WebSocket `/stream-input` | Send text fragments and then `{"text":""}` to drain audio and close |
| WebSocket `/multi-stream-input` | Use a separate `context_id` for each turn, up to eight per socket |

The `output_format` query parameter defaults to `pcm_16000`. PCM also supports
8000, 22050, 24000, 44100 and 48000 Hz. Use `ulaw_8000` for G.711 μ-law.
WebSocket `auto_mode=true` speaks each nonblank message immediately.
The idle timeout defaults to 20 seconds and accepts `inactivity_timeout` from 5 to 180.

For a multi-context socket, send the following messages in order. Wait for audio
before closing a turn. Closing early interrupts synthesis.

```jsonl
{"context_id":"turn-1","text":" ","voice_settings":{"speed":1.0}}
{"context_id":"turn-1","text":"Welcome back."}
{"context_id":"turn-1","flush":true}
{"context_id":"turn-1","close_context":true}
{"close_socket":true}
```

Audio frames contain base64 `audio`, `alignment` and `normalizedAlignment`.
Character timings are estimates. The first audio frame includes `serverTtfaMs`.
Multi-context responses echo `contextId`. Wait for `isFinal: true` before
reusing an interrupted ID. An empty text message keeps a multi-context socket alive.
Invalid messages close the connection with code 1008.

Set `voice_settings.speed` between 0.7 and 1.2 when opening a context.
The frontend accepts stability, style, similarity and speaker boost for client
compatibility. They have no effect on synthesis.
