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
* Pass a compiled Silero packet with `--asr-vad-packet FILE` or `PLOW_ASR_VAD_PACKET=FILE`. For a complete WAV upload the host interpreter counts detected speech. The distributed v5 policy returns empty text below 250 ms of total speech. Accepted audio reaches the encoder intact. Recording appends skip this gate. Continuous WebSocket and Realtime sessions use frame probabilities and energy to decide turn boundaries. The CLI's single-file transcription bypasses the HTTP gate.
* **Partial Results:** Emits speculative partial transcripts, finalized upon endpoint detection.

---

## 3. Verification

* Validate ASR accuracy and greedy continuation:
  ```bash
  python3 scripts/asr/gate.py --candidate <scratch>/res --ref <scratch>/hf_ref
  ```

## TPU speech serving

The bf16 TPU path serves Qwen3-ASR audio-token decoders and Cohere Transcribe 2 cross-attention decoders. The checkpoint adapter resolves weight names, frontend settings, prompt tokens and cache geometry. The object directory holds an acoustic-window program, greedy decoder rungs and, for cross-attention, a projection program. The runtime binds weights once and passes acoustic rows and donated KV buffers between programs on device. Models using the same libtpu share a PJRT client and its device memory budget. Each model keeps its own weights, KV state and request queue. The HTTP `model` field selects the queue. Each model admits requests into its own decoder slots. A full ingress queue returns HTTP 429.

Build inside the development shell. Set `LIBTPU` to the installed vendor library, `QWEN` and `COHERE` to the respective checkpoint directories, and `OUT` to a fresh output directory.

```bash
cargo build --release -p plowc -p plowrt --no-default-features \
  --features plowc/tpu,plowrt/tpu,plowrt/hf-tokenizer --bins
bin="${CARGO_TARGET_DIR:-target}/release"
"$bin/plowc" --hf-dir "$QWEN" tpu-asr-emit --frames 800 --decode-slots 32 --out "$OUT/qwen"
"$bin/plowc" --hf-dir "$COHERE" tpu-asr-emit --frames 3500 --encoder-rungs 800,1600 --decode-slots 32 --out "$OUT/cohere"
for m in qwen cohere; do
  PB_TPU_LIB="$LIBTPU" scripts/bench/plowbench-doctor.sh "$OUT/$m" "$OUT/$m" "$bin/plowrt" tpu_v6e build || test $? = 2
  python3 scripts/bench/gpuq.py --vendor google submit --wait "compile-$m" 1 \
    "$bin/plowc" tpu-build --lib "$LIBTPU" --dir "$OUT/$m"
done
python3 scripts/bench/gpuq.py --vendor google submit --wait serve-asr 1 \
  "$bin/plowrt" serve --tpu-lib "$LIBTPU" --port 8080 \
  --asr-packet "qwen=$OUT/qwen,checkpoint=$QWEN,backend=tpu" \
  --asr-packet "cohere=$OUT/cohere,checkpoint=$COHERE,backend=tpu"
```

Submit a mono 16 kHz WAV through the transcription endpoint.

```bash
curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F model=cohere -F file=@speech.wav -F language=en
```

The default decoder capacities are 1 and 64 input rows at 1024 tokens of context. A Qwen window contains eight 100-frame convolution chunks with 13 output rows each. Prefill consumes successive encoder windows in prompt order. Cohere attends across the entire clip and projects its acoustic keys and values once. A smaller Cohere frame capacity also bounds the accepted clip duration. The common WAV endpoint accepts up to 30 seconds. The Cohere path supports its default verbatim text mode.

Optional `tpu-asr-emit --encoder-rungs F1,F2` emits shorter programs. Each request uses the smallest capacity that fits its mel frames and returns the full decoder input shape. Windowed encoders require whole convolution chunks. The largest program still handles the original input window.

With `decode_slots = 32`, each model can advance up to 32 independent requests per decoder launch. The runtime selects the smallest compiled width covering its live requests. The compiler includes widths 1, 2, 4, 8, 16 and 32. An experimental recipe can add `decode_rungs = [5]` under `[emit]` (CLI `--decode-rungs 5`) to run five active requests without padding to eight. Each request retains its own KV state as the batch changes.

The TPU decoders emit growing text for streamed uploads (SSE), native ASR WebSockets and committed Realtime turns. Native WebSocket clients can request revisable partials while audio arrives. Each partial re-encodes the accumulated audio. Realtime starts decoding a turn at manual commit or VAD endpoint. HTTP `append` and `final` use a recording keyed by model and `X-Session-Id`. The returned sample offset supports retries. A finalization policy that can retry in a different language or without a prompt delays committed deltas until it has selected the transcript.

Run both models through the same endpoint with `nix develop .#speech-eval`. Use `PB_TPU_LIB` to select the compiled library. All stage outputs go in fresh scratch directories.

```bash
asr-eval-python scripts/campaign/campaign.py serve-bench \
  scripts/campaign/recipes/qwen3-asr.tpu-v6e.bf16.toml --server plow \
  --assets "$QWEN_OBJECTS" --checkpoint "$QWEN" --plowrt "$bin/plowrt" \
  --cohost cohere-transcribe-2 "$COHERE_OBJECTS" "$COHERE" \
  --manifest "$MANIFEST" --traffic burst,sustained,random --concs 32,64 \
  --nprompt 128 --repeats 2 --model-weights 1,1 --arrival-rate 40 \
  --slo-ms 2000 --out "$OUT/mixed"
```

The experimental Qwen3-ASR decoder W8A16 recipe prepares FP8 projections and a vocabulary head from the pinned BF16 checkpoint. The encoder and decoder activations use BF16. Set `PLOW_CKPT` to the original checkpoint, `PB_TPU_LIB` to the target libtpu and `OUT` to a fresh directory. Use the prepared checkpoint for evaluation and serving because the emitted signatures refer to its weight and scale tensors.

```bash
export PYREF=$(nix develop .#quantize -c sh -c 'command -v python3')
recipe=scripts/campaign/recipes/qwen3-asr.tpu-v6e.decoder-w8a16.toml
nix develop .#speech-eval -c asr-eval-python scripts/campaign/campaign.py build "$recipe" --out "$OUT"
nix develop .#speech-eval -c asr-eval-python scripts/check_recipe.py "$recipe" --objects "$OUT/assets" --strict
nix develop .#speech-eval -c asr-eval-python scripts/campaign/campaign.py gate "$recipe" \
  --assets "$OUT/assets" --checkpoint "$OUT/checkpoint" --out "$OUT/gate"
```

Set `ASR_MANIFEST` to the held-out WAV manifest before running the gate.

Burst traffic releases a concurrent wave and drains it. Sustained traffic replaces each completed request until the budget is exhausted. Random traffic uses seeded Poisson arrivals and measures latency from the scheduled arrival, including client backlog. Add `--stream-clips 3 --stream-concurrency 32` to exercise the same traffic patterns with paced Realtime sessions on both routes. The probe disconnects during a committed turn on each route, compares assembled deltas with serial transcriptions, and measures elapsed time from the commit acknowledgement to first text and completion. Use `--model-weights 3,1` or `1,3` for asymmetric demand. Every model and clip receives a serial transcription before measurement. The client reports throughput, successful audio seconds per second, WER, SLO goodput, peak outstanding HTTP requests, overload errors and transcript differences per model. Render repeated measurements with `campaign.py report --infervisor RUN --asr-roofline MODEL=FLOOR.json --out REPORT`, supplying a floor for each served model. Add `--asr-run LABEL=RUN` for another load pattern or model mix on the same build and `--asr-gate MODEL=GATES.json` to attach its WER gate.

To test a rate change without draining the server, pass `--traffic step --arrival-rate 24`.
The client offers two uploads per burst, then four at the same interval, then two again.
The 24 → 48 → 24 requests/s phases share one worker pool. The report counts completions
inside each time window and unfinished requests at its end. Phase p99 includes waiting
in the client pool. With `--bucket-metrics`, consecutive phase snapshots expose the
live decode rows and selected program widths on each route.

For multi-minute speech, `realtime_vad_smoke.py --long-session --paced --clips N` sends
the selected recordings in manifest order on one Realtime connection with server VAD.
It scores the combined final text, records the turns, and checks that incremental deltas
reconstruct each completed transcript. Use a separate client for each model to exercise
both routes while the upload client runs. [Measured transitions and continuous speech](../../perf-data/campaign/tpu-v6e-asr-traffic-transitions/comparison.md)


Use `campaign.py build RECIPE --block 0` to compile an acoustic block, or add `--decoder-rows 1` for the token step and `--audio-rows 438` for the Cohere recipe’s cross-attention memory. For a single-block measurement with plowc, emit `tpu-asr-block --layer 0 --rows N --out DIR`. Use `--decoder-ctx N` for decoder measurements and `--audio-rows N` for cross-attention memory. Build the objects, then use `packet_bench --tpu LIB DIR CHECKPOINT PROGRAM INPUT.bf16 OUTPUT.bf16 ITERS`. A comma-separated program sequence passes device output directly to its successor. `scripts/asr/roofline.py` combines the object signature, block timing, and chip-specific sustained compute and bandwidth measurements. Synchronous and chained timings have separate fields.

The TPU emitter can specialize intermediate prompt chunks to write only the KV tensors. Cross-attention packets can also declare an exact-length initial prompt program. The runtime selects these programs using the packet signature, prompt length and position.

Use `campaign.py build RECIPE --block 0 --decoder-rows 1 --decode-slots 4` to measure four independent decoder positions in one launch. For a complete packet, `[emit].decode_slots` sets the widest program and the size of the resident KV pool. The compiler also emits the intermediate powers of two below that width. The runtime immediately starts a single request on the scalar program. At each token step it uses the smallest available program covering the live requests, so three live requests can run at width four and five at width eight. All widths share weights. Completion and cancellation release individual slots by swapping resident KV handles. A pending request can refill a slot while its neighbors continue. The admission controller uses queue age, measured service times and latency targets to budget new prefills. Older packets with only a scalar and a widest program use those two widths.

For an isolated token program, run `packet_bench --tpu LIB DIR CHECKPOINT PROGRAM INPUTS.json OUTPUTS.json ITERS --bindings`. Each JSON file maps signature names to raw tensor file paths. Supply each step input and request the non-state results to verify. An empty output map times a KV-only program. For decoder-block XLA or Pallas comparisons, use `campaign.py block-bench --bindings --inputs INPUTS.json --control-objects CONTROL --reference REFERENCE`. It times both object sets in alternating order under one lease and records the per-pair ratios, input and library digests, and numerical parity. Use `scripts/asr/roofline.py --kind tpu-decoder-stage` with the matching signature and ceilings to report a whole decoder stage's logical weight traffic and matrix operations.

For endpoint evaluation, the `speech-eval` Nix shell supplies `asr-eval-python`. Run each command with and without the Silero packet, setting `ARM` to identify the run. Use the same WAV manifest, language, prompt and endpoint settings. The upload client accepts a JSON array of clips with `id`, `path`, `text` and `dur`. Count insertions on empty-reference uploads separately from speech WER.

```bash
asr-eval-python scripts/asr/nvidia/served_bench.py --url http://127.0.0.1:8080 \
  --manifest "$MANIFEST" --model "$MODEL" --conc 1 --tag "$ARM" --clip-results "$OUT/$ARM.jsonl"
asr-eval-python scripts/asr/realtime_vad_smoke.py --url ws://127.0.0.1:8080 \
  --manifest "$ENGLISH_MANIFEST" --model "$MODEL" --clips 20 --out "$OUT/$ARM-stream.json"
```

The experimental `cohere-transcribe-2.tpu-v6e.greedy4-bf16.toml` recipe uses the original
Cohere checkpoint. Set `PLOW_CKPT` to the unpacked checkpoint and run the same campaign
build and strict object check as above. For its WER gate, pass `--checkpoint "$PLOW_CKPT"`.

The `greedy4-bf16` Cohere recipe and the `greedy4-decoder-w8a16` Qwen recipe set
`emit.greedy_steps = 4` to add a scalar decoder program. The compiler chains
four dependent argmax steps and their KV updates inside one TPU launch. The packet metadata
declares the program and its token count. With one active request, the runtime reads the four
token IDs together and emits valid prefixes in order until EOS or the output limit. Streaming
partials for that launch can therefore arrive together. The runtime selects the ordinary
one-token step near the context or output limit, and the packed decoder when several requests
are ready. Recipes that omit `greedy_steps` use the one-token scalar program.

The experimental Cohere `greedy8-bf16` recipe sets `emit.greedy_early_stop = true`.
Its device loop always executes the first step. Subsequent steps run while there is space
and the last generated ID is outside the checkpoint's stop set. The program pads the result
with EOS and donates the final KV state. The existing runtime consumes the valid prefix.

The `greedy8-pallas-bf16` variant also declares a shape-specific scalar self-attention
card in `[[emit.cards]]`. Set `PYREF` to the Python interpreter from `nix develop .#tpu`
before the campaign build. The harness harvests the card on the host and passes its catalog
to `plowc`. The short branch reads the first 128 cache rows. Positions from 128 onward use
the full cache. Packed requests use the ordinary compiled decoder. For a matched single-layer
measurement, build the same recipe with `--block 0 --decoder-rows 1 --audio-rows 438`.

For equal mixed traffic at concurrency four, the one-token Qwen recipe delivered better
goodput than the four-token variant. The latter improved low-load latency. The measured
tradeoff and per-route p99 values are in the [one-chip comparison](../../perf-data/campaign/tpu-v6e-asr-synchronization/comparison.md).

For a mixed TPU serving grid, `serve-bench --model-weights 3,1` sends three requests
to the primary route for each request to the cohost in the seeded traffic plan.
Use `--env PLOW_TBT_SLO_MS=25` to compare a token-time target on the server.
`--slo-ms` controls the client's goodput deadline. The run record captures both settings.

Pass `--bucket-metrics` to save per-model decoder occupancy after serial warmup and after
each grid cell. For a sustained run at concurrency 32, inspect the live and padded rows
with the existing bucket analysis tool:

```bash
nix develop -c python3 scripts/campaign/bucket_demand.py \
  "$OUT/bucket-metrics/start.prom" "$OUT/bucket-metrics/1-32-sustained.prom" --family decode
```

For a multi-cell grid, use consecutive snapshots to isolate one cell. To compare a cell with
its decoder layer roofline, pass `--model MODEL` and repeat `--decode-roofline BLOCK.json`
once per selected width. Use the same model, precision, layer, context and calibration across
widths. The tool sums modeled floor time and replay time using the observed launch counts,
then divides the totals. A missing active width leaves the estimate unavailable. HTTP goodput
and tail latency are measured separately. [One-chip ASR results](../../perf-data/campaign/tpu-v6e-asr-synchronization/comparison.md)
