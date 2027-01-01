# 24 — TTS packet pipelines

Plow represents text-to-speech the way it represents speech recognition
([20 — ASR pipelines](20-asr-pipelines.md)): the compiled asset declares its
driver, programs, tensors and a numeric contract in `packet_pipeline.json`; the
runtime binds that declaration and never names a checkpoint. Serving is the
OpenAI `POST /v1/audio/speech` route on `plowrt serve`.

## Drivers

Every stage is a plowc-emitted packet on the generic interpreter; plowrt binds drivers by name
and never names a model. Host work (tokenization, text rules, sampling, prompt-row assembly,
stream scheduling) runs on CPU threads from packet metadata.

| Driver | Packet | What the host does |
|---|---|---|
| `tts.codec_lm.v1` | `model.pkt` (causal LM whose vocabulary carries codec codes; Veena) | prompt template + prefix/suffix ids, stop ids, code demux; the LM runs on the text engine's mux |
| `tts.guided_lm.v1` | `model.pkt` (causal LM with classifier-free guidance; Chatterbox T3) | text rules (per request language) + tokenizer, prefill rows from `in.prompt.*` tensors, CFG slot pairs, sampling chain from `lm.*` parameters (host, or the sampler object's `plow_sample_cfg` with `--cfg-device`) |
| `codec.v1` | `codec.pkt` (SNAC), `s3gen.pkt` (S3Gen) | pick the (batch, units) capacity, write codes/tokens, per-item lengths, seeds and voice index, run one program sequence, read PCM |

Emission: `PLOW_TTS_PROFILE=veena` (+ `PLOW_TTS_CODEC_DIR`, the export of
`scripts/tts/snac_export.py`) or a `chatterbox_t3` config block (+ `PLOW_TTS_VOCODER_DIR`, the
export of `scripts/tts/s3gen_export.py`). Both codec packets run on the speech interpreter
object (`interp_sm90a_speech.cubin`), built by `--emit devblob+cubin` when a codec packet is
present.

## Codec packets

- `codec.pkt` (`crates/devgen/src/codec.rs`): SNAC-24k from generic ops — code demux (CopyCols),
  projected codebooks (GatherRows), conv1d / conv-transpose1d with snake, RandF32 noise, tanh.
  One program per `(batch, frames)` capacity; per-item valid lengths and seeds make an item decode
  exactly as it would alone. Parity with the reference decoder: rel-L2 ~4e-6.
- `s3gen.pkt` (`crates/devgen/src/s3gen.rs`): conformer encoder (relative-position attention as
  AttentionF32 + bias), ten CFG Euler steps with baked `t`/`dt`, HiFT vocoder (fp64 SineGen phase
  via CumSumF64, iSTFT as a conv-transpose). One program sequence per `(batch, tokens)` capacity;
  voices are packet tensors selected by index. Mel rel-L2 vs torch fp32 ~1e-6.

The codec driver (`crates/plowrt/src/tts/codec.rs`) batches pending decodes into one launch and
captures every capacity's CUDA graph at load.

## Serving

`/v1/audio/speech` accepts `model`, `input`, `voice`, `response_format`
(`wav` | `pcm`, 24 kHz mono s16), `stream`, `language` (packets with language selection), and
sampling overrides (`temperature`, `top_p`, `repetition_penalty`, `seed`, `max_tokens`).

Text rules are pipeline strings (`text.rules`; `text.rules.lang.<code>` run at the rule
`language`; `text.default_language`) interpreted by `crates/plowrt/src/text/rules.rs`: generic
kinds (replace, case, NFKD, prefix, char maps, longest-match dictionaries, code point drops, CRF
word segmentation) over named tables in the packet's `text_tables.v1` metadata section. A new
language or normalization is a prep change, not a runtime one.

- `tts.codec_lm.v1`: the request is a token-id `Job` on the model's mux. With `stream: true`
  each completed frame decodes a window (`stream.window_frames`) and emits the frames that have
  `stream.lookahead_frames` of right context; the final flush emits the rest.
- `tts.guided_lm.v1`: `serve` hands such assets to a guided speech worker (its own engine; two
  slots per request). Tokens stream to the render thread as they are committed; every
  `stream.chunk_tokens` a stream renders its new tokens plus `stream.context_tokens` of left
  context on the vocoder's cached-prompt capacities (the voice prompt's attention K/V computed once
  at load; without them, the whole prefix) and emits all but `stream.hold_tokens`,
  crossfading `stream.fade_samples`; the LM yields while a first chunk renders.

## Shared pieces for a stepped driver

- `sched/playback.rs` (`StepPacer`): which waiting streams join the batch and when, from measured
  step and prefill rungs and each stream's runway (audio sent beyond what has played).
- `tts/voice_prefix.rs` (`VoicePrefixes`): device cache of the KV rows a reference clip leaves at
  the head of a cloning prompt; a cached voice's text joins the packed prefill at that offset.
- A burst that reaches an idle VoxCPM2 engine starts together: while no stream plays and more
  requests wait than were admitted, another prefill wave runs before the first step
  (`sched::playback::gathers_burst`). New streams decode in the first AudioVAE group, and a finished
  stream's response ends after its last decode, not after the language models.
- LocDiT's last layer projects and gates the latent rows only (`LOCDIT_LATENT_ROWS`): nothing reads
  its other positions.
- The AudioVAE decoder's pointwise and upsampling convs run from their own kernel entries: one TF32
  GEMM a phase (`speech_conv_*`, its tile per shape and stream count in
  `speech_flag_layout::CONV_TILES`), or the interpreter's FP32 body (`speech_fp32_conv_node`)
  where `d_conv1d_f32` computes in FP32: 32 channels, or at most eight rows a phase. The samples are
  the interpreter's bit for bit. A decode on an L4: 1.93 -> 1.61 ms for one stream, 6.92 -> 6.13 ms
  for 16. The `fish_codec` decoders (Qwen3-TTS, Mimi) take the same entries.
- A streamed residual unit (gather and store of its history, SnakeBeta, dilated conv, SnakeBeta,
  pointwise conv and residual) runs as one kernel on Ada, `speech_codec_unit_*`, where a tile of
  `speech_flag_layout::CODEC_UNIT_TILES` fits its channels and history; elsewhere the gather, store
  and first activation share one (`speech_stream_snake_node`). `plowrt` finds the ops in the packet
  (`speech_flag_layout::codec_unit`) and fuses them only when nothing else reads the intermediate
  tensors, so the packet and its proof do not change. Same samples as the separate ops. A decoded
  Qwen3-TTS frame on an L4, with the conv entries: 6.6 -> 3.5 ms for one stream, 11.7 -> 7.3 ms for
  16, 35.4 -> 22.4 ms for 64.
- The decoder shares the GPU with the language model, so many small decodes cost more than they
  save. `PLOW_TTS_STREAM_STEP_FRAMES` bounds the frames a stream decodes at a time once it plays:
  4 on an L4 keeps the streams in step with each other and batched (Qwen3-TTS, 64 callers: 64 to 67
  -> 79 to 80 seconds of audio a second under full load).
- A token-batched tail (`step_tail_ride.b{B}.r{R}`, VoxCPM2) runs joining requests' text as extra
  rows of the live streams' language-model pass; `examples/voxcpm_parity.rs` checks it and the
  voice cache against the plain paths.
- `PLOW_MAX_QUEUED_REQUESTS` bounds the queue (default four per stream of the widest step);
  beyond it a request gets HTTP 429 with `Retry-After`.

## Adding another TTS family

1. Reuse a driver (new profile / parameters / strings) or introduce a versioned driver when the
   host state machine differs; declare roles and the contract in devgen.
2. Lower every compute stage to a packet from generic ops (add a generic op with a CPU golden
   and a CUDA arm when one is missing — never a model-specific op or a native library).
3. Gate the LM on last-prefill logits vs fp32 (rel-L2, top-1), each codec packet vs its PyTorch
   module (rel-L2), and the pipeline on Whisper CER (`scripts/tts/asr_check.py`); measure with
   `scripts/tts/tts_bench.py` against the reference stack using the same client.
