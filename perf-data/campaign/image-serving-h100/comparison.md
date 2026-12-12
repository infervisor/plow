# H100 image serving under concurrent arrivals

The HTTP traces measure deployment throughput, including queueing and image encoding. A precision-matched speedup additionally requires evidence for both engines’ component and operation precision. For Klein, the four-client compiled worker requested BF16 for the text encoder, transformer and VAE. An instrumented Klein trajectory found both BF16 and FP32 transformer parameters after loading with that setting. Plow used BF16 projections and a denoiser with FP32 pointwise operations. The 28–29% observed throughput margin is a workload result with the strict precision gate unscored.

One H100 SXM5 80 GB served Qwen-Image-2.1-Turbo at eight steps, BF16, with no reference image or negative prompt. Every client requested one PNG of “A small sailboat on a blue lake.” Both workers used the same seed-42 initial BF16 latents and the publisher's eight sigmas. The retired Plow try-lock and the bounded-queue candidate used identical packets. The Diffusers HTTP worker kept its pipeline warm, accepted one active request plus eight extra requests, and combined compatible waiting requests in the B≤2 arm. A singleton started immediately. Diffusers 0.43.0 ran on PyTorch 2.13.0+cu130. [Publisher revision](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/tree/fc13ba1986fcb905854dc8de2f52eee395f49b5b) · [Plow block and kernel results](../image-denoiser-h100/comparison.md)

## Four bursts of three requests

At 1024², bursts began every 4.5 seconds with 15 ms between requests in a burst. At 192² the intervals were 0.9 seconds and 3 ms. Both workers received the same timestamped requests. The load client measured wall time through HTTP, base64 decoding and checksum verification. Throughput includes the idle intervals between bursts. Each row is one replay. P95 and P99 are the slowest successful request for these small samples. [All replay percentiles](comparison.csv)

| Size | Worker | Completed / offered | HTTP 429 | Images/s/GPU | P50 ms | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| 192² | Plow try-lock | 4 / 12 | 8 | 1.386 | 186 | 199 |
| 192² | Plow queued B1 | 12 / 12 | 0 | 3.690 | 366 | 562 |
| 192² | Diffusers eager B1 | 12 / 12 | 0 | 1.714 | 2346 | 4296 |
| 192² | Diffusers eager B≤2 | 12 / 12 | 0 | 2.526 | 1604 | 2371 |
| 192² | Diffusers compiled B≤2 | 12 / 12 | 0 | 3.654 | 580 | 653 |
| 1024² | Plow try-lock | 4 / 12 | 8 | 0.270 | 1325 | 1342 |
| 1024² | Plow queued B1 | 12 / 12 | 0 | 0.690 | 2611 | 3941 |
| 1024² | Diffusers eager B1 | 12 / 12 | 0 | 0.644 | 3749 | 5321 |
| 1024² | Diffusers eager B≤2 | 12 / 12 | 0 | 0.651 | 4848 | 5338 |
| 1024² | Diffusers compiled B≤2 | 12 / 12 | 0 | 0.678 | 4173 | 4723 |

At 1024², all twelve requests completed on the queued candidate. The retired server completed four and immediately rejected eight. The longer successful tail includes time waiting for a worker. Five warm singleton requests had median HTTP latency of 1344.1 ms before admission and 1358.5 ms with admission. These measurements use candidate binary `56eeba1f0c56` and control binary `c84855913e0f`.

## Overload

Twelve requests arrived 4 ms apart at 1024² and 0.8 ms apart at 192². Rejected requests count in offered load. The percentiles cover completed responses.

| Size | Worker | Completed / offered | HTTP 429 | Images/s/GPU | P50 ms | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| 192² | Plow try-lock | 1 / 12 | 11 | 4.769 | 202 | 202 |
| 192² | Plow queued B1 | 9 / 12 | 3 | 5.367 | 940 | 1670 |
| 192² | Diffusers eager B1 | 9 / 12 | 3 | 1.861 | 2701 | 4837 |
| 192² | Diffusers eager B≤2 | 9 / 12 | 3 | 4.075 | 1290 | 2205 |
| 192² | Diffusers compiled B≤2 | 9 / 12 | 3 | 5.783 | 939 | 1550 |
| 1024² | Plow try-lock | 1 / 12 | 11 | 0.744 | 1342 | 1342 |
| 1024² | Plow queued B1 | 9 / 12 | 3 | 0.771 | 6512 | 11637 |
| 1024² | Diffusers eager B1 | 9 / 12 | 3 | 0.648 | 7992 | 13865 |
| 1024² | Diffusers eager B≤2 | 9 / 12 | 3 | 0.683 | 8909 | 13153 |
| 1024² | Diffusers compiled B≤2 | 9 / 12 | 3 | 0.797 | 6877 | 11275 |

With repeated transformer blocks compiled in PyTorch and compilation warmup excluded, Diffusers B≤2 delivered 3.654 images/s at 192² and 0.678 at 1024² in the spaced bursts. The queued Plow worker delivered 3.690 and 0.690. Under overload, compiled Diffusers delivered 5.783 and 0.797 versus 5.367 and 0.771 for Plow. The proposed 25% throughput gate against the strongest peer remains open. Compiled B1 decoded pixels versus Plow had mean RGBA errors of 0.673/255 at 192² and 2.161/255 at 1024².

## Sustained arrivals

The client submitted 40 requests 165 ms apart at 192² and 1,280 ms apart at 1024². Each worker received a separate warmup. Plow used the clean release built from `0ed997cac` with the same packets as the burst replay. Throughput counts completed images through the last response. Rejected jobs remain in the offered count.

| Size | Worker | Completed / offered | HTTP 429 | Images/s/GPU | P50 ms | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| 192² | Plow verified B1 | 40 / 40 | 0 | 5.421 | 564 | 904 |
| 192² | Diffusers eager B≤2 | 30 / 40 | 10 | 3.581 | 1975 | 2469 |
| 192² | Diffusers compiled B≤2 | 40 / 40 | 0 | 5.756 | 455 | 561 |
| 1024² | Plow verified B1 | 40 / 40 | 0 | 0.775 | 1447 | 1646 |
| 1024² | Diffusers eager B≤2 | 40 / 40 | 0 | 0.675 | 6680 | 10353 |
| 1024² | Diffusers compiled B≤2 | 40 / 40 | 0 | 0.774 | 1862 | 1912 |

At 1024² all 40 images completed on both the compiled and Plow workers at approximately 0.775 images/s. P95 was 1.65 seconds for Plow and 1.91 seconds for compiled Diffusers. At 192², compiled Diffusers delivered 5.76 images/s with 0.56-second P95, and Plow delivered 5.42 with 0.90-second P95.

At 1024², the verified Plow release also repeated the four-burst trace with 12 successes, 0.689 images/s and 3.884 s P95. A disconnected 150-step request stopped at a safe boundary, and the following response matched the original PNG. A second request behind a cold load returned HTTP 503 on a 700 ms queue deadline. A 250 ms total deadline produced HTTP 504 after 266 ms. After each test both the queued and active request counts returned to zero.

On a warm 192² Turbo profile, a client disconnected during a 150-step request. With resident packets retained at cancellation, the next eight-step request produced the original PNG in 0.185 s. Before this change the same recovery took 47.03 s and reloaded the profile. The new run recorded one initial load, one cancellation, two completed images and zero requests left active or queued.

## Mixed model arrivals

Six alternating Turbo and Klein requests arrived 8 ms apart at 1024² on a single GPU. Each arm started with one warm Turbo request outside the timed trace. The same packets and binary ran in short–long–long–short order. A profile switch counts a load over 500 ms, as reported by the server.

| Warm preference age | Run order | Profile switches | Completed | Wall time | Turbo P95 | Klein P95 |
|---|---:|---:|---:|---:|---:|---:|
| 2 s | 1 | 3 | 6/6 | 105.26 s | 72.78 s | 105.25 s |
| 15 s | 2 | 1 | 6/6 | 24.34 s | 3.90 s | 24.30 s |
| 15 s | 3 | 1 | 6/6 | 23.93 s | 3.89 s | 23.89 s |
| 2 s | 4 | 5 | 6/6 | 125.11 s | 107.74 s | 125.07 s |

For a single H100 sharing these two large profiles, set `--image-affinity-ms 15000` when the service objective allows that preference window. All six image digests matched in every arm. The window controls when an older waiting request gets priority at dispatch. A request can still wait for the running image and a profile load. On independent GPUs, assign a warm replica of each busy profile and replay the intended arrival mix to size capacity.

## Pixel agreement and memory

Every successful Plow response matched its previously qualified PNG digest. At matched initial noise, Plow versus eager Diffusers B1 measured RGBA mean absolute error of 0.644/255 at 192² and 2.893/255 at 1024². Alpha mean absolute error was 0.093 and 0.083 levels, respectively. Diffusers B2 versus its own singleton measured 0.412 and 0.078 levels. The encoding implementations differ, so cross-engine comparisons use decoded pixels.

The 100 ms device-memory sampler observed peaks of 72,553 MiB for the incumbent Plow worker and 72,567 MiB for the queued candidate across all its profiles and replays. The 1024² Diffusers B1 and B≤2 workers reached 40,071 and 48,149 MiB. Plow ran each request independently. At 1152×768 the native batch-two cached transformer block reproduced both singleton outputs exactly, but took 25.24 ms against 6.42 ms for two optimized singleton calls. The serving path therefore uses one image per GPU worker at a time.

## Next memory experiment

At 1024², the extraction and cached-step packets contain 14,230,274,052 and 14,163,148,812 initializer bytes. A streaming comparison of every named initializer, keyed by byte length and SHA-256 of its contents, identified 263 matching tensors totaling **14,163,148,804 bytes (13.19 GiB)**. Identical contents provide an upper bound on shareable storage. The runtime currently binds the two packets independently.

Evaluate a single device allocation for each common read-only projection weight. Prove that both programs only read the range, keep the allocation alive through both CUDA graphs, and leave request-specific K/V and latents private. Compare cold binding, peak VRAM, warm throughput and checksums for plain and guided requests, then repeat mixed-profile replays. The byte count is measured. The VRAM reduction and inference speedup still require a working implementation and a device measurement.

## Klein long-prompt singleton

At 256×192, the same raw prompt occupied 160 template-inclusive rows. Both engines used one image, the same initial BF16 noise and 16 steps. The native warm median was **304.63 ms**. Diffusers 0.43.0 with repeated transformer blocks compiled on PyTorch 2.13.0+cu130 measured **409.81 ms** over six samples after two warmups. Eager Diffusers measured 731.80 ms. Plow reduced latency by **25.7%** against the compiled peer, equivalent to 34.5% more images per second for back-to-back singleton execution.

The decoded native image versus the compiled publisher run with its FP32 VAE had RGB MAE 1.87/255 and PSNR 33.67 dB. Final latent relative L2 was 0.04692. The timed peer used the BF16 VAE on both its compiled and eager arms. Prompt upsampling was disabled on both engines. This result covers warm prompt-to-pixels generation. The concurrent HTTP comparison above covers a separate Turbo workload.

## Host codecs and response serialization

Single-threaded optimized Rust builds encoded actual 1024² outputs from Klein (RGB) and Turbo (RGBA). The JPEG test used quality 75 and 4:4:4 chroma for all encoders and composited alpha on white before timing. Each codec median covers seven encodes after warmup. The final two rows time the production JSON-and-base64 function on existing PNG files across 55 calls.

| Operation | Klein RGB ms | Turbo RGBA ms |
|---|---:|---:|
| PNG, existing adaptive filter | 7.54 | 8.20 |
| JPEG, previous Rust encoder | 22.12 | 22.12 |
| JPEG, Rust SIMD alternative | 13.25 | 13.43 |
| JPEG, libjpeg-turbo via Rust | 3.93 | 4.05 |
| WebP, existing Rust lossless encoder | 8.14 | 7.62 |
| WebP, native libwebp lossless method 0 with exact transparent RGB | 251.14 | 215.90 |
| Previous JSON with streamed base64 | 2.54 | 2.77 |
| Preallocated JSON with SIMD base64 | 0.18 | 0.20 |

The SIMD base64 responses matched the previous JSON byte for byte. The JPEG files differ. For Klein, decoded PSNR was 37.47 dB for the old encoder and 37.49 dB for libjpeg-turbo. Turbo's result used the same white-background compositing. The libjpeg-turbo output sizes increased from 130,377 to 131,988 bytes and from 143,741 to 146,835 bytes. The JPEG allocation stays owned by the compressor until base64 serialization finishes. The Rust JPEG decoder remains in the upload path. At 192² it took 0.177 ms compared with 0.193 ms for the native decoder. Reference resizing retains the publisher-matched bicubic or Lanczos implementation. [Rust image codecs](https://docs.rs/image/0.25.10/image/codecs/) · [TurboJPEG Rust bindings](https://docs.rs/turbojpeg/1.5.1/turbojpeg/)

## Klein complete HTTP requests at 256×192

The 160-row masked-GQA language encoder with reciprocal rotary frequencies and the compiled-order Plow denoiser passed all four distinct 16-step, fixed-noise image-quality gates. On one H100, four clients replayed the four-prompt trace in two warm 24-request phases. The normal endpoint returned all 48 requests successfully, with a per-prompt PNG matching the direct pipeline in every response. The new language rotary fusion was measured separately on one block.

| 256×192 text-only, four prompts, C4 | Plow images/s | Compiled Diffusers images/s | Observed throughput difference |
|---|---:|---:|---:|
| First 24 requests | 3.0841 | 2.4260 | 27.13% |
| Second 24 requests | 3.0910 | 2.4123 | 28.14% |

On these same four fixed-noise fixtures the complete native pipeline took 321.33 ms median versus 417.60 ms for compiled Diffusers (+29.96% throughput). The per-request HTTP times and exact PNG hashes are in campaign scratch under `serving-production/klein-rectangle-quality/native-masked/http/`.

Each warm worker served the same backlog of 18 raw-prompt, 16-step requests on one H100. Each request used seed 42 and the same 160-row prompt, generated a fresh image, and returned a validated base64 PNG. The peer compiled its repeated transformer blocks. Plow and the publisher both ran one image at a time. The publisher Flux3 modular pipeline rejected a list of prompts when its worker attempted to combine two waiting requests, so its batch-two throughput is unavailable.

| Maximum client requests in flight | Plow images/s | Compiled Diffusers images/s | Observed throughput difference |
|---:|---:|---:|---:|
| 1 | 3.239 | 1.602 | 102.2% |
| 4 | 3.266 | 2.019 | 61.8% |

Both workers returned 18/18 at each concurrency. At four clients Plow cleared the backlog in 5.51 seconds versus 8.92 seconds for compiled Diffusers. The two worker PNGs had RGB MAE 0.96/255 and PSNR 41.69 dB. All responses from each worker reproduced its seed-42 PNG hash. These rates include scheduling, inference, encoding, base64, transport and client-side validation. The square Turbo results above use their own matched traffic and model.

On the same Plow release, normal HTTP requests also exercised PNG, JPEG and lossless WebP for both Turbo RGBA and Klein RGB. All eight responses passed base64, dimensions and media-type checks. The two PNG requests for each profile matched, WebP decoded to the same pixels, and the JPEGs matched the expected white-background composition within the lossy-codec tolerance.

### Four prompts and four seeds at 256×192

At 16 steps and client concurrency four, the backlogged client submitted 24 requests per replay, cycling four distinct prompt/seed pairs six times. One warm native worker served 3.261 and 3.290 images/s. The compiled Diffusers singleton worker served 2.426 and 2.412 images/s. Plow gained 34.4% and 36.4% in throughput. Backlog p95 including time before client dispatch was 7.05 and 6.99 s on Plow versus 9.48 and 9.53 s on Diffusers. All 96 responses succeeded, and each worker consistently reproduced its four image hashes.

| Seed and subject | RGB MAE / 255 | RGB PSNR dB |
|---|---:|---:|
| 42 · wooden sailboat | 0.961 | 41.69 |
| 43 · canoe | 1.245 | 38.77 |
| 44 · fishing boat | 4.867 | 25.59 |
| 45 · rowing boat | 1.165 | 40.91 |

Both workers used identical BF16 starting noise for each seed. The fishing-boat result exceeds the 3.5/255 mean-error limit and falls below 30 dB. The four-pair throughput measurement includes this request.

All four compiled fixture images reproduced the original Diffusers HTTP pixels exactly, and all four native fixtures reproduced their Plow HTTP pixels. The corresponding 16-step packed latents were compared against compiled Diffusers. An isolated second replay substituted the publisher’s full 160-row text embedding into the same native denoiser and decoder.

| Seed | Native latent relative L2 | Publisher text + native denoiser relative L2 | Publisher text + native denoiser RGB MAE / 255 | Publisher text + native denoiser PSNR dB |
|---:|---:|---:|---:|---:|
| 42 | 0.02484 | 0.12514 | 2.410 | 31.61 |
| 43 | 0.03195 | 0.02496 | 1.005 | 39.62 |
| 44 | 0.15073 | 0.07067 | 2.517 | 30.66 |
| 45 | 0.03748 | 0.02952 | 1.275 | 39.97 |

At seed 44, the text encoders first diverged by the layer-4 output tap (relative L2 0.00474 on 109 prompt tokens and 0.00594 on padding). Across eight taps, the largest padding deviation was 0.02322. Exact publisher conditioning improved this seed’s RGB result, but its latent error exceeded the 0.06 limit. The same substitution moved seed 42 above the latent limit. Eager and compiled Diffusers on seed 44 differed by relative L2 0.13590, RGB MAE 3.632/255 and PSNR 27.72 dB. The compiled output remained the target for every row in this table.

In the reverse replay, compiled Diffusers consumed Plow’s native text embeddings. Its final latent relative L2 was 0.05675, 0.01987, 0.14517 and 0.02858 at seeds 42–45. At seed 44 it produced RGB MAE 4.330/255 and PSNR 26.29 dB. The positive control consumed the original publisher embeddings and reproduced all four compiled latents and PNG pixels exactly. For the fishing boat, the starting latents matched bitwise. The first native velocity prediction differed by relative L2 0.01487 under ordinary conditioning and 0.01242 with publisher text. Replaying all 16 native step inputs with the same conditioning in both engines measured prediction error from 0.00834 to 0.02144. Both language conditioning and denoising contribute to this seed’s final error.

## Reproduction

Use `scripts/bench/multi_model_load.py --url http://127.0.0.1:PORT --concurrency 16 --image-trace TRACE.jsonl`. Each JSONL entry contains `at_ms`, the ordinary image `request` body and an optional expected image `sha256`. The client measures requested arrival through verified response, reports per-profile percentiles and retains HTTP status codes and server timing per request.

### Nine-profile release verification

One H100 server loaded the four Klein, four Turbo and one Edit-2511 profiles with a single release executable built from `bebc1e591`. Each profile generated two seed-42 PNGs over the normal HTTP endpoint. All 18 requests returned HTTP 200 and reproduced the same PNG within each pair. Fourteen responses across seven profiles also matched a previously recorded PNG digest. The two square Klein profiles used repeatability checks. The Edit pair used one inference step. Its separate control/candidate replay verified both the default and explicit 40-step PNGs.

That qualification run used the executable with SHA-256 `55c2faf57fcef715dd2268e24cbe2a8e10930cd2815773d6bc6a75a1d162daa4` and the fused 160-row Klein raw-generation packet. This release replay exercised profile selection, generation and response encoding. The throughput figures above use their own warm, matched replays.

The installed H100 release now runs the narrow Edit Q/K/V join, the compact square Turbo modulation vectors and the fused Klein raw-prompt packet together. The executable built from `2c73afedd` has SHA-256 `fc32a699cb3e8a40c701fa5a7e1b168c623e8550a1e2ef111c78f29f36ae18d7`. A single server resolved all nine profiles. All 21 HTTP responses matched previously recorded seed-42 PNG hashes, including the one-step Turbo fallback and Edit at one, default 40 and explicit 40 steps. These comparisons establish release-to-release identity for those requests. Publisher parity on other prompts has its own image-quality gates.

The next combined H100 release uses the direct Klein Q/K/V handoff, the joint normalization and residual overwrite checks, and the rectangular Turbo decoder changes. One server loaded all nine profiles. All 21 HTTP responses returned status 200 and matched the prior PNG hashes, including the one-step and 40-step requests. The qualification host switched all three manifests and the shared executable after this replay. The executable SHA-256 is `5df4af3aff80217968278f6aec85a5d9ac4f2c96dda395b1f6828d336742b761`.

| Warm public request | HTTP ms | Denoise ms | Decode ms | Response encoding ms |
|---|---:|---:|---:|---:|
| Klein 1024², 16 steps | 1,582.85 | 1,426.71 | 99.28 | 7.74 |
| Turbo 1152×768, 8 steps | 1,138.14 | 798.34 | 139.39 | 11.01 |
| Turbo 768×1152, 8 steps | 1,131.07 | 803.56 | 137.17 | 8.01 |

Each row is the second request for that profile in the release replay. The Turbo requests also spent 123–124 ms on prefix extraction. The calibrated single-block tables and five-image generation medians are in the [denoiser campaign](../image-denoiser-h100/comparison.md).


### Ten-profile release with square Edit reference conditioning

The H100 qualification host added the corrected square Edit profile alongside the existing reference-resize fallback. One serving process loaded the ten manifests and returned 23 successful PNG responses. All 17 requests to the eight Klein and Turbo profiles matched their earlier PNG digests. The square Edit one-step PNG matched the standalone corrected packet; the 584×438 source matched the legacy packet. A blue edit with default and explicit 40 steps returned the same PNG. The copper instruction produced a distinct image. A separate H100 run verified both Edit manifest orders. The full matched-noise latent and RGB comparisons for blue and copper are in the [block campaign](../image-denoiser-h100/comparison.md#edit-2511-against-compiled-diffusers-at-10241024).

| Public Edit request | HTTP ms | Conditioning ms | Denoising ms | Decode ms | Encode and serialize ms |
|---|---:|---:|---:|---:|---:|
| Square, blue, warm one step | 3,305 | 1,942 | 689 | 653 | 8.6 |
| Square, blue, default 40 after switching from Turbo | 64,697 | 32,674 | 31,092 | 730 | 8.8 |
| Square, blue, warm explicit 40 | 31,522 | 2,096 | 28,756 | 654 | 9.0 |
| 584×438, blue, one step after square Edit | 37,820 | 33,591 | 3,186 | 726 | 7.7 |
| Square, copper, 40 after fallback Edit | 66,077 | 33,808 | 31,209 | 739 | 7.5 |

Each row is one synchronous measured request and includes dispatch and transport. Conditioning includes lazy loads of Edit packets. The executable SHA-256 is `1309e56316768169ed55a6a1b47f0e4370a15cd6c871fcb5d964d063380444dc` and the added manifest SHA-256 is `6281364cac6bc203db3ea82a494817ae310248fae4c6f9b348a4bc53ef56d360`.


### Reuse of Edit packets across reference-profile switches

On one H100, the square and reference-resize profiles use the same denoiser and language packets. The worker can keep those device allocations across a profile switch. Each request still applies its selected vision preprocessing and packet, source VAE, prompt, guidance, noise and step count. The runtime checks the language and denoiser paths before use and retains its memory-pressure fallback.

| Synchronous HTTP workload | Previous Plow | Packet reuse | Previous / reuse |
|---|---:|---:|---:|
| One-step request after a reference-profile switch, median of five | 37.641 s | 2.515 s | 14.97× |
| Eight-request sequence including cold start, switches and one 40-step image | 262.36 s | 84.62 s | 3.10× |
| Warm 40-step blue edit, one sample per arm | 31.271 s | 30.512 s | 1.02× |

Both arms replayed the same ordered trace in one H100 lease. There were six full denoiser loads in the previous implementation and one with reuse. All eight PNG hashes matched. A third profile pointed to a different denoiser path. Switching to that profile and back triggered both required loads and reproduced both expected PNGs. The 3.10× ratio compares implementations of the Plow server on this mixed trace. The separately timed compiled Diffusers 40-step blue edit took 25.195 s.

The candidate subsequently reproduced all nine expected PNGs in a cross-model replay covering every Klein and Turbo profile and the corrected Edit route. Across the eight mixed requests, two packet-identity checks and nine cross-model requests, it returned 19/19 expected hashes. The H100 qualification host installed the verified binary, SHA-256 `2ed2fea4459abe503209e6628c3db64581fcdb0ba19dbc5618b252a9f1516ac5`, with all ten image profiles.

### Compact guided attention on the ten-profile H100 installation

The installed runtime was built from `f86db02f5ebc4b8976b44264bd2c88e7cbb1345a`, SHA-256 `cce1adc818e99173e536c54a91a28e5555456063f125053504065fe227950ae4`. The 23-request HTTP regression covered all ten Klein, Turbo and Edit profiles. Every request returned HTTP 200 and reproduced the prior release PNG byte-for-byte. An additional ten requests at the two rectangular Turbo sizes returned eight RGBA images and two expected HTTP 400 responses for an over-capacity active negative prompt. At both sizes default and explicit eight steps matched, changing the negative prompt changed the PNG, and disabling CFG changed the PNG.

Five independent raw-prompt comparisons used matched initial noise and eight steps against compiled BF16 Diffusers. All four rectangular final latents and PNGs also matched the compact-extraction candidate byte-for-byte. Square guided generation at 1024² measured 2.335 s on Plow versus 2.128 s on the compiled peer, with latent relative L2 0.03931 and RGBA PSNR 34.38 dB. [Single-block operations and floors](../image-denoiser-h100/comparison.md#turbo-rectangular-extraction-with-live-causal-text)

### Combined H100 qualification installation

The qualification host uses runtime SHA-256 `8b593c4f48f3895eb4fee8b664cd2e311620849e8209f6efae506bd3e4dd5819` with ten catalog profiles. The 256×192 zero-reference Klein manifest uses the 160-row masked-GQA conditioner, reciprocal phases and the FP32 pointwise denoiser. The single-reference Klein route retains its installed manifest. All 23 catalog requests returned HTTP 200 and matched their expected PNG hashes. Two text-only Klein controls use the newly qualified image. The other 21 retained their previous hashes.

| Four distinct Klein prompts, four concurrent clients | Plow images/s | Compiled Diffusers images/s | Observed throughput difference |
|---|---:|---:|---:|
| First 24-request replay | 3.1081 | 2.4260 | 28.12% |
| Second 24-request replay | 3.1082 | 2.4123 | 28.85% |

All 48 warm responses matched their per-prompt PNG. The initial four requests included the profile switch. Plow served 0.487 images/s in that phase versus 0.795 for compiled Diffusers. Explicit steps 1, 16 and 150 passed, and 0 and 151 returned HTTP 400. All five guided Turbo raw trajectories reproduced the saved PNG and every latent exactly. Eight guided API images reproduced their previous hashes and both over-capacity calls returned HTTP 400. The warm complete guided rectangular medians were 2.096–2.100 s and the 1024² median was 2.313 s.

For reproducibility, the Klein language packet is `89645fd79f68536cf6fa8666b97e295dda55769852b974ce8ff8837d31345445` and the denoiser is `594f0bc582a43a713cfa8e879d60ebe5f8f9e938b69a286bb6e6fd73c7e81079`. The language sidecar replay passed all 770 programs. The strict denoiser replay reports 663/673 covered. Its ten uncovered entries, 179–188, have zero instructions and zero counters, like the preceding installed denoiser. The rebuild below resolves these ten gaps.


### Klein 256×192 denoiser with declaration-only programs omitted

The new packet SHA-256 is `6375aeb73b7f8155ad0a7e8124b7953c81011e109ddab25e79a09864d77ec79d`. Strict emission and independent qualification under the deployment filename `model.pkt` passed for all 663 programs. Each executable program submitted the same logical-effect request, in the same order, to the same verifier as before. The unchanged language packet passed 770/770 under the same filename convention.

Four text-only trajectories used the same H100, runtime, GPU binary, checkpoint, precision, prompts, saved noise and 16 steps. Each seed ran in previous / rebuilt / rebuilt / previous order, with five warm requests per arm per visit. Final latent and PNG bytes matched their frozen native controls in all 16 visits.

| Seed | Previous median ms | Rebuilt median ms |
|---:|---:|---:|
| 42 | 320.81 | 321.17 |
| 43 | 320.49 | 321.59 |
| 44 | 321.49 | 320.95 |
| 45 | 320.72 | 321.65 |

The rebuild closes the qualification gap with less than 0.4% difference in warm median latency on every seed.

The H100 serving check used the installed executable and ten profiles with the rebuilt denoiser staged in the text-only Klein route. All 23 catalog responses matched their expected PNGs. Four concurrent clients reproduced the four expected images across a four-request warmup and two 24-request phases. The warm phases delivered 3.1084 and 3.1026 images/s. Step counts 1, 16 and 150 reproduced the expected images. Counts 0 and 151 returned HTTP 400. The qualification host retains the previous active manifest and a verified, reconstructible copy of the rebuilt packet.

### CPU resizing for image conditioning and VAE references

The Edit host resampler used the same signed fixed-point coefficients and the same horizontal-then-vertical byte rounding in both arms. The candidate accumulates RGB together in the horizontal pass. The vertical pass processes 512 contiguous channel bytes at a time with 4 KiB of scratch. A vertical-only resize reads the original RGB instead of copying the full source.

| Input → output | Filter | Prior ms | Candidate ms |
|---|---|---:|---:|
| 1024x1024 → 896x896 | Lanczos | 30.901 | 16.841 |
| 1024x1024 → 384x384 | Lanczos | 19.020 | 9.498 |
| 384x384 → 392x392 | Torchvision bicubic | 3.675 | 2.079 |
| 1024x1024 → 1024x768 | Lanczos | 16.122 | 7.550 |
| 1024x1024 → 896x1024 | Bicubic | 11.876 | 7.839 |
| 1536x1024 → 1184x896 | Lanczos | 44.350 | 22.728 |

Each row reports the median of two visit medians on one pinned host core. The order was control, candidate, candidate, control, with two untimed and seven timed calls per visit. The 1024² rows used the blue Edit source; the other rows used deterministic RGB bytes. Both implementations produced identical bytes at the six timed geometries and on 240 additional shapes per filter, including horizontal-only and vertical-only resizes. These times cover CPU resizing only.

### Edit reference preparation before GPU admission

Four fresh workers ran in control, candidate, candidate, control order on one H100. Each served four priming requests, then three warm groups of four one-step edits at 1024². Mixed groups alternated a square source and a 584×438 source. Both binaries used the same installed packets. The candidate included both the resizer above and the move of vision patch preparation and VAE-source resizing onto the bounded CPU workers.

| Warm HTTP group | Control visits, s | Candidate visits, s |
|---|---:|---:|
| Mixed references, one client | 9.834 / 9.726 | 9.702 / 9.658 |
| Mixed references, four clients | 9.776 / 9.802 | 9.644 / 9.689 |
| Square reference, four clients | 10.008 / 10.031 | 9.962 / 9.929 |

All 64 responses returned HTTP 200 and matched the expected PNG hashes. Four additional two-step edits at 1184×896 matched the expected output for each ordering of two references. The warm visit medians show a 0.7–1.3% throughput difference for the combined host changes on these short traces. The measurements do not isolate the gain from moving preprocessing or establish 40-step multi-reference quality.

### Base64 decoding of Edit uploads

Two reference PNG data URLs from the HTTP replay were decoded on one pinned EPYC 7R13 core. The ordinary padded input goes directly to the Rust SIMD decoder. The fallback retains the existing treatment of whitespace, unpadded inputs and malformed data.

| Base64 input | Prior decode | SIMD decode |
|---|---:|---:|
| 310,052 bytes, square reference | 218.58 µs | 36.79 µs |
| 79,532 bytes, landscape reference | 54.78 µs | 9.41 µs |

Each number is the median of two visit medians in control, candidate, candidate, control order, with 51 timed groups of eight decodes per visit. The two implementations agreed on bytes or the exact error string across 123,922 generated cases, including noncanonical tail bits, padding and whitespace. These CPU times cover base64 decoding and allocation only.


### Consolidated runtime replay across ten installed image profiles

The H100 server loaded all ten installed profiles in one process. All 23 seeded HTTP requests returned status 200 and reproduced the expected PNG SHA-256 from the previous qualification. The replay included 192² and 1024² generation, rectangular generation, single-reference editing, and default and explicit 40-step Edit requests. The server used the consolidated host preprocessing and base64 code. Its release executable SHA-256 was `c165325594c92e175687bc10c7069362dabf638328cd2b404d524eeda8cf0fda`. This regression used the installed packet profiles; the two-source research packets have independent image-quality gates.

The consolidated compiler and runtime at `856c82db1` repeated the installed-catalog check after the grouped modulation, compiled Q/K and Turbo vision precision changes. All ten production profiles passed planning. All 23 real HTTP requests returned status 200 and the expected PNG SHA-256 for the same model, geometry and seed. The release runtime SHA-256 was `8d9ce06c9e21b40d54def721f3ecad0a373f998f1a6bc5c852b2a5f3cafe4c55`. This sequence includes cold profile switches and verifies routing and output compatibility. Throughput qualification uses the separate warm, precision-specific comparisons.

The same release compiler strictly qualified six packets and independently replayed all 225 program checks. The ordinary and eager-arithmetic two-reference Edit layer 30 and the mixed-precision one-reference Edit layer 0 each passed 46/46. For all three, the H100 reproduced the previously qualified full image and text buffers on each guidance branch. All three Turbo vision packets (default, position rounding and split bias) passed 29/29 each and matched their respective prior packet byte-for-byte.
