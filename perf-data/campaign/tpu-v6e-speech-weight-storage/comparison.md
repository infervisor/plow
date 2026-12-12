# Speech inference on one TPU v6e with compressed weights

| Block, shape | Time in µs, BF16 → FP8 storage | Floor in µs | Floor efficiency | Change in time |
|---|---:|---:|---:|---:|
| Qwen3-ASR decoder layer 0, 1 slot | 261.1 → 247.3 | 122.7 → 63.8 | 47.0% → 25.8% | -13.9 µs |
| Qwen3-ASR decoder layer 0, 32 slots | 482.0 → 446.2 | 275.3 → 216.4 | 57.1% → 48.5% | -35.9 µs |
| Cohere encoder layer 0, 438 rows | 208.5 → 209.9 | 98.6 → 80.3 | 47.3% → 38.2% | +1.4 µs |

These paired native launches used 1,024-token decoder state, the same input activations in both arms and a v6e calibration of 854.54 GB/s and 459.45 BF16 TFLOP/s. The floor counts each weight at its stored width and includes the scale tensors. A smaller floor can reduce reported efficiency even as elapsed time falls. The Qwen reference was the BF16 block output widened to FP32. The Cohere reference was independently computed in FP32.

## Sustained HTTP serving

| Model | Concurrent requests | Median latency in ms, baseline → candidate | p99 in ms | SLO goodput in requests/s |
|---|---:|---:|---:|---:|
| Qwen3-ASR-1.7B | 1 | 94.77 → 72.04 | 328.03 → 249.96 | 9.36 → 12.30 |
| Qwen3-ASR-1.7B | 32 | 532.76 → 417.04 | 1317.11 → 1032.78 | 48.57 → 61.94 |
| Cohere Transcribe 2 | 1 | 27.37 → 27.72 | 114.16 → 111.98 | 29.80 → 30.32 |
| Cohere Transcribe 2 | 32 | 248.11 → 233.64 | 582.61 → 554.17 | 109.75 → 115.39 |
| Both ASR models, equal traffic | 32 | 364.46 → 283.44 | 929.89 → 705.21 | 72.53 → 93.04 |
| Both ASR models, equal traffic | 64 | 663.02 → 503.00 | 1199.42 → 934.96 | 76.60 → 97.07 |

Qwen used FP8 decoder matrices and vocabulary projection, with BF16 encoder and activations. Cohere used FP8 encoder projections in a separate experiment. The mixed run paired the recipe-built Qwen decoder with the original BF16 Cohere model. Each cell is the mean of two runs per arm. Single-model cells used 64 requests per repeat and mixed cells used 96. SLO goodput counts completions within two seconds. Random traffic was offered at 75 requests/s. The CSV includes all three arrival patterns.

On 100 held-out English LibriSpeech clips at concurrency 1, 16 and 32, Qwen WER moved from 3.022% to 3.075%. Cohere WER remained 2.397%. Across the recipe-built Qwen mixed uploads all 1,152 requests completed and matched each route’s serial transcript. All 96 paced mixed streaming turns also matched their serial transcripts.

[Qwen3-ASR experimental recipe](../../../scripts/campaign/recipes/qwen3-asr.tpu-v6e.decoder-w8a16.toml) · [Rebuild and serve](../../../docs/runtime/asr.md)

## Greedy decode on Cohere Transcribe 2

Returning four consecutive greedy tokens in one single-request launch reduced a full decoder
step from 494 to 359 µs per token. Two sustained HTTP runs of 128 requests per arm using the recipe-built packet gave a
single-request p50 of 30.52 → 21.48 ms and a p99 of 114.15 → 71.65 ms. At concurrency 32,
goodput was 112.04 → 113.12 requests/s. All transcripts matched each arm's serial reference,
and the candidate kept WER at 2.397% on the 100-clip gate. Dispatching four tokens together
at width 32 cost about 2.35 ms/token versus 2.27 ms/token for a single step. The measured
serving variant used four-token launches only when a single request was active.

Pairing two 800-frame acoustic windows in a single encoder executable raised encoder-stage
throughput by 33%. One output matched the scalar reference exactly and the other had a
1.51% relative L2 difference. This stage has no serving or transcription quality result. On decoder layer 0,
restricting cross-attention to 128 known-valid acoustic rows reproduced the BF16 control
output exactly. Average synchronized block time changed from 212 to 205 µs at width one
and from 459 to 491 µs at width 32, so the serving recipe retains the full cross-attention
window.

With both recipe-built ASR candidates on the same v6e, all 1,152 HTTP requests across burst,
sustained and Poisson traffic completed with matching serial transcripts. All 96 paced
streaming turns at concurrency 16 also matched. Holding Qwen at FP8 and switching only
Cohere to scalar greedy raised sustained mixed goodput from 93.04 to 94.64 requests/s at 32
and from 97.07 to 98.34 requests/s at 64.

[Cohere scalar greedy recipe](../../../scripts/campaign/recipes/cohere-transcribe-2.tpu-v6e.greedy4-bf16.toml)

## Offline synthesis

| Model | One-prompt generator latency | Generator throughput at width 16 | Qwen3-ASR word errors | Cohere word errors |
|---|---:|---:|---:|---:|
| Qwen3-TTS-1.7B CustomVoice | 111.24 → 87.43 ms | 27.42 → 38.09 prompts/s | 9 → 11 of 173 words | 13 → 8 of 173 words |
| VoxCPM2, ten diffusion steps | 103.12 → 79.34 ms | 42.97 → 105.52 prompts/s | 17 → 22 of 169 words | 16 → 23 of 169 words |

Each row compares the BF16 reference to an experimental FP8-weight packet on one v6e.
The scalar measurement used one fixed prompt. Width-16 throughput divides 48 distinct
short prompts by the sum of the three native batch durations with natural stopping lengths.
The generators ran through the Plow TPU packet interpreter. The timings exclude tokenization,
waveform decoding, queueing and streaming. Both ASR scorers used the same waveforms from
the reference CPU codec. These checks measure intelligibility on this cohort. Speaker
similarity and perceptual quality remain unverified.

For Qwen, FP8 weights alone delivered 30.54 prompts/s. Compacting the active batch on device
after frame 24 raised this to 38.09 prompts/s and reproduced every original FP8 frame count
and code on the 48 prompts. One batch retained width 16, while the other two finished at
width four. Changing the arithmetic earlier in generation altered the codes and increased
word errors with both scorers, so the replay recipe preserves the initial 24 frames.

For VoxCPM2, folding query heads reduced the BF16 16-prompt diffusion block from 292 to
165 µs and the twelve-layer stack from 2.15 to 0.70 ms. Keeping BF16 weights with that
layout ran the 48 prompts in 563 ms versus 1,117 ms originally, with word errors rising
to 19 and 21. The FP8 recipe retains all ten solver steps and is experimental because both
scorers recorded higher WER. The separate eight-step trial reached 23 and 27 word errors. Hoisting timestep embeddings
out of the per-patch loop preserved all 48 BF16 latent outputs exactly. Batch runtimes
remained within 1% of the original.

[Qwen3-TTS recipe](../../../scripts/campaign/recipes/qwen3-tts-1.7b-customvoice.tpu-v6e.w8a16.toml) · [VoxCPM2 recipe](../../../scripts/campaign/recipes/voxcpm2.tpu-v6e.w8a16.toml) · [Offline replay instructions](../../../docs/runtime/tts.md)

## Multiplexing concurrent speech requests

| Cohere decoder layer 0, 14 live requests | Block time | Calibrated floor | Floor efficiency |
|---|---:|---:|---:|
| Width 16 with two padded rows | 349.67 µs | 107.34 µs | 30.7% |
| Width 14 | 331.25 µs | 98.22 µs | 29.7% |

Two interleaved 1,000-launch runs per arm used identical live inputs. All 14 outputs
matched byte for byte. A separate 384-request sustained run with equal model shares
and concurrency 32 recorded 15.0% padded decode rows on Cohere and 6.7% on Qwen.
The client scraped per-route bucket counters after serial warmup and after the measured cell.

Adding only width 14 to Cohere's existing ladder raised equal-mix sustained goodput from
94.21 to 94.79 req/s (+0.6%) and moved aggregate p99 from 1052 to 1024 ms. Four runs in control, candidate, candidate, control order used 384 requests each at concurrency 32. All 1,536
transcripts matched their route's serial reference. The small goodput change and the
additional resident executable leave width 14 experimental.

| Offered Qwen3-ASR / Cohere mix | Sustained goodput | Bulk burst goodput | Poisson goodput | Sustained aggregate p99 |
|---|---:|---:|---:|---:|
| 75% / 25% | 68.97 req/s | 50.36 req/s | 62.15 req/s | 895 ms |
| 50% / 50% | 89.03 req/s | 65.73 req/s | 75.42 req/s | 704 ms |
| 25% / 75% | 92.26 req/s | 67.90 req/s | 75.51 req/s | 654 ms |

These are mean results from two 128-request HTTP runs per traffic pattern on one TPU v6e
with a two-second goodput SLO. All 2,304 requests matched their route's serial transcript.
Poisson traffic was offered at 75 req/s. At equal shares, setting the scheduler token-time
target to 25 ms changed sustained goodput from 89.03 to 88.9 req/s and p99 from 704 to
722 ms. The production recipe keeps the default.

The Qwen3-TTS offline packet now finishes five to eight active prompts at width eight
after frame 24. Across the same 48 prompts, the previous and new packets took 1,260 and
1,176 ms of generator time, respectively. This raises throughput from 38.09 to 40.83
prompts/s. On rearranged 16-prompt batches, five or eight active lanes took 505 → 420 ms.
Four took 378 → 378 ms and nine took 505 → 508 ms. All frame counts and audio codes
matched. The width-16 executable grew from 28.7 to 35.6 MB. These measurements cover
the generator and exclude online admission, waveform decoding and streaming.

## TTS generator residency and native comparison

| One v6e, W8 generator widths 1, 4 and 16 | Three independent weight reservations | Shared weight reservation | Load all three independently | Load all three together |
|---|---:|---:|---:|---:|
| Qwen3-TTS-1.7B CustomVoice | 7.04 GB | 2.35 GB | 1,407 ms | 745 ms |
| VoxCPM2 | 7.40 GB | 2.47 GB | 1,439 ms | 598 ms |

The runtime ledger counts persistent tensors in decimal GB. Executable storage, codec
weights, activations and compiler scratch are outside this measure. The independent column
sums the three individual reservations. These figures use the recipe-built Qwen generator with both tail checks. Timing starts after PJRT initialization and checkpoint
open, and includes inventory validation, deserialization and weight uploads. Each model ran
two independent and two shared passes, in control, candidate, candidate, control order.
Each pass exercised each width in a fresh process with warmed filesystem caches. The shared
timing is the mean cost of loading the entire set. Every width returned byte-identical
generator outputs and frame counts for its replay inputs.

Direct JAX compiled the same W8 generator on the same chip with the same checkpoint and
on-device inputs. Each of three 16-prompt groups ran four synchronized times after warmup.
Qwen codebooks, Vox latents and both sets of frame counts matched Plow byte for byte across
48 prompts per model. The Qwen generator with one check at frame 24 took 1,173.88 ms in direct JAX and 1,175.61 ms in Plow across all three batches. Vox took 456.08 and 454.97 ms respectively. These runs isolate generator execution from compilation, HTTP,
tokenization, waveform decoding and streaming. They compare two ways of executing the same
generator graph. Full upstream PyTorch text-to-audio latency on matching hardware remains
unmeasured.

| Fixed waveform fixture | Upstream PyTorch, four CPU threads | Plow, one TPU v6e | Samples | PCM relative L2 error |
|---|---:|---:|---:|---:|
| Qwen codec, 29 frames | 806.72 ms | 8.67 ms | 55,680 | 1.10 × 10⁻⁶ |
| Vox codec, 56 latent positions | 450.46 ms | 8.62 ms | 107,520 | 2.87 × 10⁻⁶ |

Both decoders used the upstream checkpoint and identical inputs. CPU timings averaged four
warm calls, TPU timings averaged eight. Qwen used eager attention with adapters for the
installed Transformers API. These fixtures exercise waveform decoding only. Speaker fidelity,
long-form speech, cancellation, time to first audio and mixed-model streaming SLOs remain
unmeasured on TPU.

### Qwen generator tail

Moving the first compaction point from frame 24 to frame 30 slowed the three-batch
total from 1,176 to 1,195 ms. The selected packet keeps the frame-24 check and checks
again at frame 30 only inside the eight-lane branch. It gathers at most four live states
and scatters completed codes and frame counts back in request order.

Across 48 prompts, this reduced generator time from 1,176 to 1,140 ms
(40.83 to 42.09 prompts/s). On batches with five or eight live lanes at the first check
and a short tail at the second, time fell from 420 to 385 ms. A separate batch with eight
long-running lanes stayed at 421 ms. Four or nine live lanes and fully finished or fully
active batches stayed within 0.1%. Every tested output matched the prior packet byte for
byte. Each cohort ran in control, candidate, candidate, control order with three or four
timed launches per arm invocation. Direct JAX running the selected graph took 1,138.82 ms
for the same three batches and returned identical outputs. The serialized executable grew
from 35.59 to 48.97 MB.
