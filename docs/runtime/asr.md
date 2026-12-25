# ASR Runtime Pipeline

Crisp technical specification of Automatic Speech Recognition (ASR) serving in `plowrt`.

---

## 1. Pipeline Architecture

```
Raw Audio (PCM 16kHz) → Mel Filterbank → Audio Encoder → CTC / Decoder → Streaming Text
```

* **Audio Front-End:** 80-channel log-mel spectrogram extraction executed on device.
* **Conformer/Transformer Encoder:** Downsamples spectrogram frames (4× temporal subsampling) into acoustic embeddings.
* **Autoregressive / CTC Decoder:** Emits text tokens subject to turn latency budgets ($T_{\text{turn}} \le 200\text{ ms}$).

---

## 2. Streaming & Turn Governance

* **Chunked Streaming:** Audio frames ingested in 100–200 ms windows with lookahead buffering.
* **VAD Integration:** Voice Activity Detection packet marks utterance boundaries (`PLOW_ASR_VAD_PACKET=1`).
* **Partial Results:** Emits speculative partial transcripts, finalized upon endpoint detection.

---

## 3. Verification

* Validate ASR accuracy and greedy continuation:
  ```bash
  python3 scripts/asr/gate.py --candidate <scratch>/res --ref <scratch>/hf_ref
  ```

---

## 4. Streaming audio front end (`/v1/listen`)

A call's audio is decoded, resampled to 16 kHz, and then read two ways:

```
client audio → decode → resample ─┬─ as it arrived ──────────────→ VAD → turn ending
                                  └─ high-pass → gain → limiter ─→ model
```

Turn detection reads the audio as it arrived, so gain can never turn line hiss into speech. The
model reads the conditioned copy. Both hold the same samples at the same positions. Every stage is
off by default, and with every stage off the model's audio is the arriving audio bit for bit.
All of it runs on the CPU in 20 ms frames (`crates/plow-voice/src/audio_frontend.rs`; the whole CPU audio path lives in the `plow-voice` crate).

| Stage | Server default | Per call | Off = |
|---|---|---|---|
| Volume: automatic gain control with a peak limiter | `--asr-listen-input-gain` | `normalize=agc\|off` | audio untouched |
| Gain target, most boost, most cut | `--asr-listen-gain-target-dbfs` (-26), `--asr-listen-gain-max-db` (20), `--asr-listen-gain-min-db` (-10) | | |
| Less boost on a noisy line: the boost never lifts the noise floor above this level | `--asr-listen-gain-noise-ceiling-dbfs` | | no such bound |
| High-pass against DC and rumble | `--asr-listen-highpass-hz` (0) | | no filter |
| Signal measurements in finals, and logged per turn | `--asr-listen-audio-stats` | `audio_stats=true\|false` | finals unchanged |
| Speech probability that opens speech (VAD packet) | `--asr-listen-vad-threshold` | `vad_threshold=0.05..0.95` | the packet's own |
| Least speech before the server may end a turn | `--asr-listen-min-speech-ms` (120) | | |
| Silence that ends a turn | `--asr-listen-endpointing-ms` (0) | `endpointing=<ms>\|false` | only `Finalize` ends turns |
| Share of that window that must be silent | `--asr-listen-endpointing-silent-pct` (100) | | unbroken silence |

Each flag has a `PLOW_ASR_LISTEN_*` environment variable of the same name.

**Gain control.** It only multiplies samples; nothing is filtered or rebuilt. Per frame it tracks
a noise floor (drops at once, rises 0.5 dB/s), calls a frame speech when it is 9 dB over that
floor and above -60 dBFS, smooths the level of speech frames (0.4 s), and turns the gain towards
`target - speech level`: down at 30 dB/s, up at 6 dB/s, and up at 60 dB/s during the call's first
half second of speech so a short first reply is lifted. Silence holds the gain. The limiter keeps
peaks under -1 dBFS and the gain ramps within a frame. State lasts the call, not the turn. With a
stage on, the model's copy trails by under 20 ms until the turn ends; a client that sends 20 ms
packets sees no delay. It cannot repair audio that arrives already clipped.

**Measurements.** With `audio_stats=true` a final carries, for its turn:

```json
"audio": {"speech_ms": 1840, "speech_dbfs": -31.2, "noise_dbfs": -58.4, "snr_db": 27.2,
          "peak_dbfs": -12.1, "clipped_pct": 0.0, "gain_db": 5.2}
```

Levels describe the audio as it arrived; `gain_db` is the gain at the end of the turn (null with
the gain control off). `noise_dbfs` is null on digital silence. Numbers only: no audio, no text.

**Silent share.** With `--asr-listen-endpointing-silent-pct 80` and a 640 ms window, a turn ends
once 80% of the frames in the last 640 ms since its first speech are silent: about half a second
after speech, even when a click or a breath falls in the pause.

**Not included, on purpose.** Noise suppression and voice isolation are not part of the front
end. Models trained on noisy speech tend to lose accuracy when a denoiser runs in front of them
(for example [arXiv:2512.17562](https://arxiv.org/abs/2512.17562), and the advice in
[Google's Speech-to-Text best practices](https://docs.cloud.google.com/speech-to-text/docs/best-practices));
add one only for the conditions the measurements show failing, behind the same kind of switch.
Echo cancellation belongs where the far-end audio is known: in the telephony or client layer.

**Choosing settings.** Do not turn a stage on by default without measuring it on your own calls:

```bash
# one WAV per turn in clips/
python3 scripts/asr/listen_frontend_eval.py run ws://127.0.0.1:8080 clips/ off.json --query "normalize=off"
python3 scripts/asr/listen_frontend_eval.py run ws://127.0.0.1:8080 clips/ agc.json --query "normalize=agc"
python3 scripts/asr/listen_frontend_eval.py sheet off.json sheet.tsv --turns 300   # then transcribe
python3 scripts/asr/listen_frontend_eval.py score sheet.tsv off.json agc.json
```

`sheet` spreads the turns to transcribe over the conditions the measurements find (clipped, noisy,
quiet, loud, short, typical), and `score` reports word error rate overall and for each. A stage is
worth turning on when it lowers the overall rate and leaves no condition clearly worse.
`scripts/asr/agc_reference.py` is the gain control in numpy; the Rust tests are checked against it.
