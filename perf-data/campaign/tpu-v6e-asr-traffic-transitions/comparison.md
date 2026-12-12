# ASR traffic transitions on one TPU v6e

| Decoder layer 0, one slot | Synchronized time (µs) | Calibrated floor (µs) | Floor / time |
|---|---:|---:|---:|
| qwen3-asr | 257.0 | 63.8 | 24.8% |
| cohere-transcribe-2 | 219.1 | 38.9 | 17.8% |

The serving runs use the same full decoder object sets previously measured at widths 1 through 32. Qwen uses the four-token scalar decoder and Cohere uses the EOS-aware eight-token scalar decoder with short-prefix Pallas attention. Both models remain resident on one chip. [Layer and full-decoder measurements](../tpu-v6e-asr-synchronization/comparison.md)

## Open-loop rate changes

The mixed fixture has eight 5.6–9.8 s and eight 17.0–29.4 s English LibriSpeech utterances. The client submits two simultaneous uploads per period, then four at the same cadence, then two again. Outstanding requests carry across phase boundaries. Concurrency limits belong to the load generator. Latency starts at the intended arrival and includes client queueing. Each upload has a two-second deadline.

| Offered req/s | Qwen:Cohere | Client concurrency | Completed req/s, baseline → double → recovery | Pending at phase end | Double-phase p99 (ms) | Double-phase within SLO |
|---|---|---:|---|---|---:|---:|
| 24 → 48 → 24 | 1:1 | 16 | 23.6 → 46.7 → 25.4 | 3.0 → 13.5 → 2.0 | 640 | 100.0% |
| 24 → 48 → 24 | 1:1 | 32 | 23.7 → 46.6 → 25.5 | 2.5 → 14.0 → 2.0 | 665 | 100.0% |
| 32 → 64 → 32 | 1:1 | 32 | 31.5 → 58.8 → 36.7 | 4.0 → 46.0 → 8.5 | 1255 | 100.0% |
| 36 → 72 → 36 | 1:1 | 32 | 35.4 → 60.0 → 47.2 | 4.0 → 89.0 → 9.5 | 1831 | 99.9% |
| 48 → 96 → 48 | 1:1 | 32 | 45.9 → 62.1 → 64.4 | 17.0 → 288.0 → 156.5 | 4621 | 36.0% |
| 48 → 96 → 48 | 1:1 | 64 | 45.9 → 69.5 → 72.8 | 17.0 → 229.0 → 31.0 | 3754 | 52.4% |
| 48 → 96 → 48 | 1:1 | 128 | 45.9 → 72.4 → 70.2 | 17.0 → 206.0 → 28.0 | 3760 | 65.0% |
| 24 → 48 → 24 | 1:3 | 32 | 24.0 → 46.8 → 24.8 | 0.0 → 13.0 → 4.0 | 840 | 100.0% |
| 24 → 48 → 24 | 3:1 | 32 | 23.9 → 45.7 → 26.2 | 1.0 → 25.5 → 2.0 | 1566 | 100.0% |

Rates count completions during the wall-clock phase, including work admitted earlier. Pending counts include all scheduled requests still unfinished at each boundary. Percentiles and SLO attainment use requests arriving during each phase, including any later drain.

At 48 offered requests/s, asymmetric traffic exposed each route’s progress and tail latency.

| Qwen:Cohere offered share | Qwen / Cohere completions/s | Qwen / Cohere cohort p99 (ms) | Qwen / Cohere deadline hits |
|---|---:|---:|---:|
| 3:1 | 33.8 / 12.0 | 1578 / 564 | 100.0% / 100.0% |
| 1:1 | 23.4 / 23.2 | 657 / 672 | 100.0% / 100.0% |
| 1:3 | 11.8 / 35.0 | 399 / 893 | 100.0% / 100.0% |

## Decoder token batches

| 32 clients, offered rate | Phase | Qwen / Cohere mean live rows | Qwen / Cohere mean compiled width | Qwen / Cohere occupied rows |
|---|---|---:|---:|---:|
| 24 req/s | baseline | 1.92 / 1.45 | 2.05 / 1.51 | 93.3% / 96.1% |
| 48 req/s | double | 5.21 / 5.88 | 6.69 / 7.37 | 77.8% / 79.8% |
| 24 req/s | recovery | 2.31 / 1.79 | 2.60 / 2.00 | 89.0% / 89.6% |
| 48 req/s | baseline | 5.10 / 5.70 | 6.76 / 7.41 | 75.5% / 76.9% |
| 96 req/s | double | 15.70 / 13.97 | 17.71 / 17.75 | 88.7% / 78.7% |
| 48 req/s | recovery | 16.02 / 13.35 | 17.65 / 16.16 | 90.8% / 82.6% |

Prometheus counters were differenced at each phase boundary. Live rows count ready requests per decoder dispatch. Packed dispatches advance one token per live row. A scalar dispatch can produce up to four Qwen tokens or eight Cohere tokens and contributes one row to these measurements. The CSV includes per-route completion rates, client queueing, the fraction of dispatches packed, and the largest selected width.

## Longer uploads

| Arrival | Concurrent uploads | Within-SLO goodput (req/s) | Pooled p99 (ms) | Requests |
|---|---:|---:|---:|---:|
| burst | 4 | 12.19 | 270 | 128 |
| burst | 16 | 29.06 | 505 | 128 |
| burst | 32 | 38.36 | 829 | 128 |
| sustained | 4 | 16.59 | 585 | 128 |
| sustained | 16 | 37.50 | 656 | 128 |
| sustained | 32 | 41.54 | 1112 | 128 |
| random | 4 | 18.81 | 1071 | 128 |
| random | 16 | 23.99 | 499 | 128 |
| random | 32 | 23.96 | 421 | 128 |

This grid used the eight 17.0–29.4 s recordings. Random arrivals targeted 24 requests/s. Burst waves drain before the next wave. Across the scored ASR traffic grids, 28,544 uploads completed and returned exact serial transcripts for their model and clip.

Reference WER across the eight unique longer recordings was qwen3-asr 5.04%, cohere-transcribe-2 5.28%. The repeated requests measure concurrency and provide the same eight audio references.

## Continuous speech during the rate change

| Silence for endpointing | Model | Audio (s) | Completed turns | Incremental deltas | WER | Text vs idle replay |
|---:|---|---:|---:|---:|---:|---|
| 500 ms | qwen3-asr | 135.85 | 11 | 364 | 4.17% | identical |
| 500 ms | cohere-transcribe-2 | 135.85 | 11 | 448 | 3.85% | identical |
| 2000 ms | qwen3-asr | 135.85 | 6 | 362 | 4.17% | identical |
| 2000 ms | cohere-transcribe-2 | 135.85 | 6 | 442 | 5.77% | identical |

Each connection sent one chapter excerpt at microphone speed while both models also served a 3,456-upload 24 → 48 → 24 req/s run. The excerpt concatenates complete recordings in chapter order with their original silences. Server VAD chooses turn boundaries. The table compares each final joined transcript against an isolated unpaced replay with the same endpoint settings. The two-second endpoint setting produced turns up to approximately 25 seconds. The CSV includes first-text and final latency measured from each server-reported speech end at microphone speed. Whole-file uploads have a 30 s limit. The original load client waited until the end of the upload to consume transcript events and timed out on this passage. The successful paced trials use concurrent WebSocket send and receive.

While the two microphone streams were active, upload phase results were as follows.

| Endpoint silence | Completed req/s, baseline → double → recovery | High-phase p99 (ms) | Uploads inside 2 s |
|---:|---|---:|---:|
| 500 ms | 24.0 → 47.7 → 24.2 | 713 | 3,456 / 3,456 |
| 2000 ms | 23.9 → 47.8 → 24.2 | 728 | 3,456 / 3,456 |

## vLLM regression scope

After releasing the Plow lease, the installed vLLM TPU 0.34.0 served a four-token Qwen text completion (HTTP 200). The same server advertised generation only and returned HTTP 404 for audio transcription. The installed Transformers package rejected the Cohere checkpoint architecture during vLLM startup. The earlier peer run exhibited the same ASR limitations. This checks generation availability and ASR API compatibility. The ASR throughput comparison is unavailable on this peer.

The device handoff test starts a fresh vLLM text server, benchmarks it, releases the chip, runs both Plow ASR models through a 32 → 64 → 32 req/s burst, then restarts vLLM with the same settings. The test uses Qwen BF16, 32 input tokens, 16 output tokens, fixed seeds and 48 prompts per repeat. Both sides receive an unscored warmup at each concurrency.

| vLLM text concurrency | Before → after output tokens/s | Before → after p99 end-to-end (ms) | Successful measured requests |
|---:|---:|---:|---:|
| 1 | 254.5 → 252.0 | 64.8 → 65.4 | 96 + 96 |
| 8 | 1693.1 → 1645.7 | 78.2 → 82.6 | 96 + 96 |

A separate concurrency-8 control restarted vLLM on the same chip with no intervening Plow workload. Output throughput was 980.7 → 1647.8 tokens/s (+68.0%). The ASR handoff measured -2.8% at that concurrency. The two scored runs before the control restart were 228.6 and 1,732.9 tokens/s. The first had a 2.94 s p99 time to first token despite the warmup. After restart the two runs were 1,705.3 and 1,590.3 tokens/s. That variability prevents attributing a few-percent throughput change to Plow.

The before/after test covers sequential chip reuse by two server processes. A simultaneous deployment and fleet-level performance fall outside this measurement.

## Reproduction

Use the [TPU ASR serving harness](../../../docs/runtime/asr.md) with the Qwen four-token and Cohere eight-token Pallas recipes. For each stepped cell use `--traffic step --bucket-metrics --concs 32 --arrival-rate RATE --nprompt N --repeats 2 --slo-ms 2000`. The equal-mix 24, 32, 36 and 48 req/s runs used N = 768, 1,024, 1,024 and 1,536. The 24 req/s asymmetric runs used 1,024 requests. For the continuous test run both long-session clients against the same live server while submitting one 3,456-request cell. Each continuous run is a single overlap trial. The CSV includes all three phase windows and per-route counters.

Long upload IDs in manifest order: 8280-266249-0065, 2033-164914-0008, 1272-128104-0009, 2609-156975-0030, 2033-164916-0003, 3997-180294-0016, 5484-24318-0034, 1272-128104-0004. Short upload IDs: 1688-142285-0060, 1998-15444-0009, 2033-164914-0000, 2414-128292-0015, 2414-159411-0019, 2609-156975-0012, 2609-169640-0015, 3080-5040-0005. The continuous passage uses 13 consecutive recordings starting at 1272-128104-0000.

Server SHA-256 `2a8c6d981bef008d0952ec973c6227ca8940e92c3e25afd343adcc763378199a`. Object set SHA-256 for Qwen `b876656a2aa13e8102173169e9fd53148e8b2c1370cebce7003f96db3df2c4b1` and Cohere `2f3a16896e00bd3bb8b6c6634687624da6cf70662c06f642fefab8ed71707d94`.

Upload client SHA-256 `7d4695f6a3daf169a696bfbfc45f116cb2f8e918d8b5459eb82f6a967e7ae0d3`. Successful long-session client SHA-256 `995d77d5d24cae13c68126c74d7cb3023101c121e894e48e526e73bbd02b8f0b`.
