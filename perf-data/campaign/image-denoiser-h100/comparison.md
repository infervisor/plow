# H100 image denoiser, VAE and vision blocks

For warm end-to-end timings at matching resolution, noise, guidance and step count, see the [compiled Diffusers image comparison](../../../docs/runtime/image-edit.md#complete-image-generation-against-compiled-diffusers). The block measurements below include earlier packet revisions and eager reference runs. The following tables identify the physical operations on the mature paths.

## Installed 1024² transformer blocks

| First block, one H100, BF16 | Plow ms | Modeled floor ms | Floor / Plow | Compiled Diffusers ms | Plow budget for +20% throughput |
|---|---:|---:|---:|---:|---:|
| Qwen Edit, 214 text + 4,096 target + 4,096 reference rows | 5.360 | 5.184 | 96.7% | 5.300 | 4.417 ms |
| Qwen Turbo, 4,096 target + 17 cached text rows | 3.428 | 3.508 | 102.3% | 3.389 | 2.824 ms |
| Klein, 4,096 image + 80 text rows | 2.115 | 2.090 | 98.8% | 1.909 | 1.591 ms |

The Edit measurement sums its physical kernel times. Turbo and Klein use device spans. The model prices compute and memory traffic at calibrated H100 rates. Several Turbo projections exceed the calibrated GEMM rate for their particular shapes. Each row needs a lower arithmetic or memory cost to reach its target at the modeled rates.

| Workload | Kernel timings and calibrated floors |
|---|---|
| Qwen Edit, 1024², one source | [All 48 denoiser launches](#joint-qkv-assembly-into-the-attention-input), [compiled operations](#edit-2511-against-compiled-diffusers-at-10241024) and [all 52 experimental FP8 launches](#edit-2511-first-denoiser-block-with-row-scaled-e4m3-image-projections) |
| Qwen Turbo, 1024², cached denoising | [All 19 installed launches](#turbo-compact-timestep-modulation-at-10241024) and [compiled counterparts](#fused-qk-normalization-and-rotary-embedding) |
| Qwen Turbo, rectangular cached denoising | [Cached operations](#turbo-rectangular-cached-attention-with-a-partial-text-prefix) and [initial extraction](#turbo-rectangular-extraction-with-live-causal-text) |
| Qwen Turbo, rectangular VAE | [Final decoder residual](#rectangular-turbo-decoder-channel-normalization-and-residual-add) and [eight decoder stages](#turbo-rectangular-vae-decoder-pyramid) |
| Klein, 1024², first joint block | [All 17 installed launches](#feeding-cudnn-directly-from-the-q-k-and-v-producers), [13 compiled launches](#physical-first-joint-block-at-1024²) and [FP8 projection experiment](#first-joint-block-with-e4m3-projections) |
| Klein, 256×192, first joint block | [352-row block against compiled Diffusers](#klein-first-joint-transformer-block-at-256192) |

## Bring-up measurements by model and component

| Model and block | Plow ms | Modeled floor ms | Floor / Plow | Reference ms | Plow / reference |
|---|---:|---:|---:|---:|---:|
| Qwen-Image-Edit-2511 · transformer_blocks.0 | 20.428 | 8.805 | 43.1% | 6.586 | 3.10× |
| Qwen-Image-2.1-Turbo · transformer_blocks.0/extract | 86.660 | 33.784 | 39.0% | 9.465 | 9.16× |
| Qwen-Image-2.1-Turbo · transformer_blocks.0/cached | 37.694 | 16.588 | 44.0% | 4.983 | 7.56× |
| Qwen-Image-2.1-Turbo · 1024×1024 text-only cached block 0 with K/V packing | 3.663 | 3.704 | 101.1% | 4.530 | 0.81× |
| FLUX.3 Image Klein · txt_mode_blocks.0 | 0.627 | 0.150 | 24.0% | 0.833 | 0.75× |
| FLUX.3 Image Klein · mode_blocks.image.0 | 8.856 | 3.576 | 40.4% | 3.140 | 2.82× |
| FLUX.3 Image Klein · mode_blocks.image_cond.0 | 8.856 | 3.576 | 40.4% | 3.136 | 2.82× |
| FLUX.3 Image Klein · single_transformer_blocks.0 | 20.165 | 8.127 | 40.3% | 6.937 | 2.91× |
| Edit-2511 · transformer_blocks.0, 96×96 | 1.927 | 0.265 | 13.8% | 1.867 | 1.03× |
| Edit-2511 VAE · encoder.conv_in | 2.509 | 0.395 | 15.7% | 1.860 | 1.35× |
| Edit-2511 VAE · encoder.down_blocks.0 | 34.289 | 5.874 | 17.1% | 10.981 | 3.12× |
| Edit-2511 VAE · decoder.conv_in | 0.208 | 0.026 | 12.6% | 0.228 | 0.91× |
| Edit-2511 VAE · decoder.mid_block.resnets.0 | 3.485 | 0.448 | 12.9% | 0.969 | 3.60× |
| Edit-2511 VAE · encoder.down_blocks.2 | 3.183 | 0.228 | 7.2% | 0.822 | 3.87× |
| Edit-2511 VAE · decoder.up_blocks.0.upsamplers.0 | 3.638 | 0.244 | 6.7% | 0.457 | 7.97× |
| Edit-2511 VAE · decoder.mid_block.attentions.0 | 335.246 | 6.327 | 1.9% | 3.377 | 99.27× |
| Edit-2511 VAE · decoder.output | 15.194 | 2.371 | 15.6% | 3.657 | 4.15× |
| Edit-2511 VAE · encoder.output | 0.990 | 0.151 | 15.3% | 0.346 | 2.86× |
| Edit-2511 VAE · decoder.conv_in, 96×96 | 0.0641 | 0.00030 | 0.5% | 0.1969 | 0.33× |
| Edit-2511 vision · visual.patch_embed | 0.050 | 0.003 | 6.9% | 0.231 | 0.22× |
| Edit-2511 vision · visual.blocks.0 | 1.413 | 0.154 | 10.9% | 1.381 | 1.02× |
| Edit-2511 vision · visual.blocks.7 | 1.199 | 0.147 | 12.3% | 0.902 | 1.33× |
| Edit-2511 vision · visual.merger | 0.428 | 0.045 | 10.6% | 0.209 | 2.05× |
| Edit-2511 language · model.layers.0 | 1.148 | 0.358 | 31.1% | 0.864 | 1.33× |
| Qwen-Image-Edit-2511 · transformer_blocks.0/214-text-grouped-modulation | 18.155 | 8.294 | 45.7% | 6.702 | 2.71× |
| Qwen-Image-Edit-2511 · transformer_blocks.0/214-text-contiguous-copy | 16.119 | 8.294 | 51.5% | 6.702 | 2.41× |
| Qwen-Image-Edit-2511 · transformer_blocks.0/214-text-fused-rotary | 12.307 | 7.556 | 61.4% | 6.702 | 1.84× |
| Qwen-Image-Edit-2511 · transformer_blocks.0/214-text-bias-gelu | 10.708 | 7.021 | 65.6% | 6.702 | 1.60× |
| Qwen-Image-Edit-2511 · transformer_blocks.0/214-text-qkv-norm | 9.565 | 6.854 | 71.7% | 6.702 | 1.43× |
| Qwen-Image-Edit-2511 · transformer_blocks.0/214-text-layer-mod | 8.422 | 6.587 | 78.2% | 6.702 | 1.26× |
| Qwen-Image-Edit-2511 · transformer_blocks.0/214-text-qkv-pack | 8.260 | 6.487 | 78.5% | 6.702 | 1.23× |
| Qwen-Image-Edit-2511 · transformer_blocks.0/214-text-gelu-pack | 8.047 | 6.353 | 79.0% | 6.702 | 1.20× |
| Qwen-Image-Edit-2511 · transformer_blocks.0/214-text-private-norm | 7.847 | 6.153 | 78.4% | 6.702 | 1.17× |
| Qwen-Image-Edit-2511 · transformer_blocks.0/214-text-gated-residual | 7.344 | 5.986 | 81.5% | 6.702 | 1.10× |
| Qwen-Image-Edit-2511 · transformer_blocks.0/214-text-modulation-lt | 7.239 | 5.986 | 82.7% | 6.702 | 1.08× |
| Qwen-Image-Edit-2511 · transformer_blocks.0/214-text-paired-residual | 6.609 | 5.884 | 89.0% | 6.702 | 0.99× |
| Qwen-Image-Edit-2511 · transformer_blocks.0/214-text-split-modulation | 6.362 | 5.884 | 92.5% | 6.702 | 0.95× |
| Qwen-Image-Edit-2511 · transformer_blocks.0/214-text-row-bias | 6.011 | 5.785 | 96.2% | 6.702 | 0.90× |
| Qwen-Image-Edit-2511 · transformer_blocks.0/214-text-joined-sdpa-input | 5.904 | 5.685 | 96.3% | 6.702 | 0.88× |
| Qwen-Image-Edit-2511 · transformer_blocks.0/214-text-joined-sdpa-and-split-projection | 5.764 | 5.552 | 96.3% | 6.702 | 0.86× |
| FLUX.3 Image Klein · language.model.layers.0/80-rows | 0.921 | 0.096 | 10.5% | 1.045 | 0.88× |
| FLUX.3 Image Klein · vae.encoder.input/192x192 | 0.098 | 0.018 | 18.9% | 0.078 | 1.25× |
| FLUX.3 Image Klein · vae.decoder.input/192x192 | 0.083 | 0.001 | 1.8% | 0.136 | 0.61× |
| Qwen-Image-2.1-Turbo · vae.encoder.input/192x192 | 0.103 | 0.014 | 13.5% | 0.146 | 0.71× |
| Qwen-Image-2.1-Turbo · vae.decoder.input/192x192 | 0.115 | 0.002 | 1.4% | 0.220 | 0.52× |
| Qwen-Image-2.1-Turbo · cached 1024×1024, rectangular cuDNN SDPA | 9.587 | 5.499 | 57.4% | 4.983 | 1.92× |
| Qwen-Image-2.1-Turbo · extract 1024×1024, segmented cuDNN SDPA | 17.936 | 10.628 | 59.3% | 9.465 | 1.90× |
| FLUX.3 Image Klein · single_transformer_blocks.0/192x192-text-only | 0.651 | 0.192 | 29.4% | 0.929 | 0.70× |
| FLUX.3 Image Klein · single_transformer_blocks.0/192x192-text-only-swiglu | 0.513 | 0.173 | 33.7% | 0.929 | 0.55× |
| FLUX.3 Image Klein · single_transformer_blocks.0/1024x1024-text-weighted-QK | 4.290 | 2.853 | 66.5% | 3.313 | 1.29× |
| FLUX.3 Image Klein · single_transformer_blocks.0/1024x1024-text-steady-AdaLN | 2.976 | 2.637 | 88.6% | 3.313 | 0.90× |
| Qwen-Image-2.1-Turbo · 1024×1024, extract, vectorized BF16 casts | 9.050 | 8.931 | 98.7% | 9.465 | 0.96× |
| Qwen-Image-2.1-Turbo · 1024×1024, cached, vectorized BF16 casts | 4.661 | 4.664 | 100.1% | 4.983 | 0.94× |
| Qwen-Image-2.1-Turbo · 192×192, extract, vectorized BF16 casts | 0.358 | 0.211 | 58.9% | 1.214 | 0.29× |
| Qwen-Image-2.1-Turbo · 192×192, cached, vectorized BF16 casts | 0.329 | 0.203 | 61.8% | 1.003 | 0.33× |

| Qwen-Image-2.1-Turbo · 1024×1024, reference image, extract, packed SwiGLU | 8.920 | 8.799 | 98.6% | 9.465 | 0.94× |
| Qwen-Image-2.1-Turbo · 1024×1024, reference image, cached, packed SwiGLU | 4.599 | 4.599 | 100.0% | 4.983 | 0.92× |
| Qwen-Image-2.1-Turbo · 192×192, text only, extract, packed SwiGLU | 0.357 | 0.208 | 58.3% | 1.214 | 0.29× |
| Qwen-Image-2.1-Turbo · 192×192, text only, cached, packed SwiGLU | 0.328 | 0.201 | 61.2% | 1.003 | 0.33× |
| Qwen-Image-2.1-Turbo · 1024×1024, text only, extract, packed SwiGLU | 4.226 | 4.088 | 96.7% | 4.619 | 0.91× |
| Qwen-Image-2.1-Turbo · 1024×1024, text only, cached, packed SwiGLU | 4.053 | 4.073 | 100.5% | 4.538 | 0.89× |

| Qwen-Image-2.1-Turbo · 192×192, decoder upsampler 1, BF16 cuDNN | 0.168 | 0.108 | 64.6% | 0.286 | 0.59× |
| Qwen-Image-2.1-Turbo · 1024×1024, decoder upsampler 1, BF16 cuDNN | 2.442 | 2.441 | 100.0% | 3.153 | 0.77× |

| Qwen-Image-2.1-Turbo · 192×192, complete decoder, BF16 cuDNN upsampler | 50.604 | 3.263 | 6.4% | 12.543 | 4.03× |
| Qwen-Image-2.1-Turbo · 1024×1024, complete decoder, BF16 cuDNN upsampler | 976.340 | 89.189 | 9.1% | 124.748 | 7.83× |

| Qwen-Image-2.1-Turbo · 1024×1024, decoder up block 2, residual 0 | 83.028 | 4.617 | 5.6% | 5.417 | 15.33× |

Unless a row specifies a smaller size, denoisers use batch one, a 1024×1024 target, 128 text tokens and one 4096-token reference image. The cached Turbo step consumes the 4224 text and reference rows saved by the same native layer during prefill. The runs use publisher weights and seeded BF16 hidden states. Diffusers 0.43.0 runs on PyTorch 2.13.0+cu130. Timings are GPU-event medians over 24 measurements after warmup. Packet timings use the forward sequence in a CUDA graph with zeroed inputs. Numerical checks use the reference fixture inputs in a separate launch. There is no production packet for these models to use as a control.

On this H100 SXM 80 GB, the harness measured 3092.1 GB/s for HBM reads, 763.0 TFLOP/s for BF16 GEMM and 47.66 TFLOP/s for IEEE FP32 GEMM. The floor sums the per-instruction maximum of compute and memory time for the emitted packet. The Turbo attention instruction uses FP32 arithmetic. The Edit and FLUX packets use BF16 fused attention with FP32 accumulation. Broadcast reads are charged per output element in the elementwise estimate.

Before fusing the conditioning copies on Edit-2511, the instruction-cap sweep attributed 41.07 ms to attention, 24.00 ms to dense projections and 10.78 ms to copies. That attention instruction alone had a 17.85 ms FP32 compute floor on this GPU. The FLUX text block beats Diffusers. The other six denoiser measurements exceed the Diffusers times.

Edit-2511 image and text outputs achieved relative L2 errors of 0.00271 and 0.00217 on this fixture after preserving the BF16 rounding before the learned Q/K gain. The cached Turbo output achieved 0.00316 using the prefix K/V produced by Plow with a different target tensor and timestep modulation.

Each H100 block routes its large BF16 linear projections through cuBLASLt. The packet packs the widened activations to BF16, preserves the FP32 accumulator through bias addition, and rounds the result. The floors include the packing traffic. All seven candidate packets passed the compiler checks. In one H100 lease we measured the previous packet, the candidate twice, then the previous packet again. The two runs of each arm agreed within 0.3%. Median latency decreased by 24.0% on Edit-2511, 30.0% on Turbo extract, 32.9% on Turbo cached, and 26.0–35.8% across the four FLUX blocks. FLUX text latency was 24.2% below Diffusers. Numerical checks on real checkpoint inputs gave maximum relative L2 errors of 0.00272 for Edit, 0.00347 for Turbo, and 0.00050 for FLUX.

We then isolated the unmasked, noncausal attention instruction and ran it through cuDNN on the packet stream. The table includes the BF16 input and output conversions in the measured time and the floor. Five real-weight candidate packets passed verification. Four alternating runs in one lease measured 60.034 / 20.438 / 20.436 / 60.032 ms for the Edit block. Its attention stage alone took 1.52 ms, including conversions. FLUX image and reference-image blocks each fell from 18.49 to 8.86 ms, its joint block from 59.76 to 20.17 ms, and its text block from 0.631 to 0.626 ms. Maximum FLUX block relative L2 error against Diffusers was 0.00021. Turbo uses its masked and cached implementations. Its rows retain the projection-only measurements.

The CSV records each measured packet digest. Earlier Qwen comparisons isolated the cost of the scalar shift. In a four-arm Edit-2511 comparison, the two-instruction version measured 82.818 and 82.808 ms, and the single addition measured 82.535 and 82.522 ms.

Writing repeated timestep conditioning directly to its destination removed 12 copies from Edit-2511. Four alternating measurements in one lease gave 82.457 and 82.451 ms for the prior packet and 79.043 and 79.039 ms for the fused packet. Both output streams retained the reported error against Diffusers.

The Edit-2511 VAE uses a 1024×1024 RGB frame and a 16×128×128 latent at batch one. The encoder binds 82 checkpoint tensors and the decoder binds 104. Diffusers skips the four temporal resampling convolutions and their biases on a single frame. All nine VAE block outputs were finite on the reference inputs. Relative L2 error ranged from 0.00061 for decoder attention to 0.00395 for the decoder input convolutions. The decoder input block measured 0.208 ms against 0.228 ms for Diffusers. The remaining eight blocks were slower. Attention took 335.25 ms against 3.38 ms for Diffusers at 16,384 spatial positions.

Folding the bottom and right zero borders into the encoder downsampling convolution removed four full-resolution copy instructions. In one lease, the two control medians were 9.956 and 9.955 ms. The fused medians were 3.183 and 3.184 ms, a 68% latency reduction. Relative L2 error stayed at 0.00274.

The complete still-image VAE packets passed compiler checks across 16 encoder stages and 20 decoder stages. For a reconstruction check, we resized and padded the repository image `media/plowrt-gemma4-12b-gh200.png` to 1024×1024, normalized RGB to [−1, 1] and used the posterior mean. Compared with Diffusers with identical inputs, Plow’s encoder moments had relative L2 error 0.00395 and its decoder output had relative L2 error 0.01392. Passing Plow’s own posterior mean through its decoder yielded 49.72 dB PSNR and mean absolute RGB error 0.42 on the 0–255 scale against the Diffusers reconstruction. The largest single-channel difference was 0.642 on the [−1, 1] scale. This check covers one image.

For Edit-2511, a square 384×384 conditioning image becomes 784 patches at 392×392 pixels in the Qwen2-VL processor. The vision packet emits 196 vectors of width 3584. The patch projection and 32 transformer layers plus merger bind all 390 vision weights. The text graph binds 338 weights. The remaining LM output head is unused for image editing.

The vision peer uses Transformers 5.19.0, PyTorch BF16 scaled dot-product attention and publisher weights. Both sides use the same patch and hidden-state fixtures in processor order. The reference uses its own window ordering and cumulative sequence lengths. Timings exclude reference window reordering at the tower boundary. The native patch projection measured 0.050 ms versus 0.231 ms. Full attention and the patch merger still trail this reference.

Grouping non-overlapping attention windows by their actual size removed the 784×784 additive mask. Across four alternating runs in the same lease, the masked block took 1.513 and 1.516 ms. The grouped block took 1.414 and 1.415 ms with relative L2 error 0.00147. The Transformers reference measured 1.381 ms.

All 34 stages of the full vision packet passed the compiler checks. We ran it on BF16 patches from the publisher’s processor for the same repository image fitted to 384×384 pixels. Against the complete Transformers SDPA vision tower, the 196×3584 output had cosine similarity 0.99781 and relative L2 error 0.06633. Relative errors were 0.00231 after layer 0, 0.00773 after layer 7, 0.01845 after layer 15 and 0.09973 immediately before the patch merger. Switching Transformers itself from SDPA to eager attention on the same input and weights gave 0.10077 relative output error against SDPA.

For the four full-attention layers in the reference-image tower, the H100 packet can run BF16 fused attention at head width 80. Alternating the original and candidate first full-attention blocks in one lease gave 1.478 / 1.199 / 1.200 / 1.480 ms. Relative L2 error against this Transformers layer was 0.00113. Across the complete tower the new vision vectors had cosine similarity 0.99761 and relative L2 error 0.06934, compared with 0.99781 and 0.06633 for the earlier packet.

At 96×96, the Edit-2511 block used 36 target, 36 reference and 16 text tokens. The full denoiser packet ran the input projections, all 60 transformer layers and the output head in 115.65 ms (12 warm CUDA graph measurements). The complete Diffusers transformer took 108.13 ms (three measurements after one warmup). On the same seeded BF16 latents, conditioning, timestep and rotary tables, all 4,608 noise-prediction values were finite. Cosine similarity was 0.999989, relative L2 error was 0.00491 and the largest absolute error was 0.0625. This measures one timestep with supplied prompt embeddings.

The first language block used 278 token rows, including 196 reference-image rows and the prompt “Change the background to blue.” Its output had cosine similarity 0.999999 and relative L2 error 0.00163 against Transformers SDPA. Plow used 24 warm graph measurements and Transformers used nine CUDA-event measurements after two warmups.

The full language packet passed 422 compiler program checks. Its 278 token lookups matched the checkpoint embedding table exactly. The 28 layers and final normalization took 31.63 ms in a warm CUDA graph versus 20.31 ms in Transformers SDPA. With identical merged input embeddings and rotary phases, the 214 retained prompt rows had cosine similarity 0.99824 and relative L2 error 0.05939. When the 196 image rows also came from Plow’s vision tower, cosine similarity fell to 0.95378 and relative L2 error rose to 0.30376 against the same Diffusers prompt embeddings. Both outputs were finite.

The 96×96 trajectory used a fixed random target, reference latent and 16 positive and negative conditioning rows. With 40 Euler steps and guidance 4, Plow ran 80 complete transformer forwards and decoded the final target through its VAE. All 27,648 decoded channel values were finite. Against Diffusers from the same initial state, the final packed latent had relative L2 error 0.28775. The 8-bit RGB outputs had PSNR 26.20 dB and mean absolute error 8.97/255. This fixture exercises the sampler and decoder with seeded embeddings.

### Installed image profiles on H100

Warm prompt-to-pixels medians use one H100, BF16 Diffusers 0.43.0, the same raw prompt and shared initial noise. Plow timings cover the text encoder, scheduler, denoiser, VAE and conversion to RGB or RGBA. The HTTP medians also include seeded noise generation, PNG encoding, base64 and loopback transport.

- Klein, 192×192, 16 steps — Plow 307.98 ms versus 654.93 ms for Diffusers (2.13× speedup, 53.0% lower latency). The installed HTTP median was 310.96 ms.
- Klein, 1024×1024, 16 steps — Plow 1,646.07 ms versus 1,871.68 ms for Diffusers (1.14× speedup, 12.1% lower latency). The installed HTTP median was 1,694.88 ms.
- Turbo, 192×192, 8 steps — Plow 182.84 ms versus 344.78 ms for Diffusers (1.89× speedup, 47.0% lower latency). The installed HTTP median was 185.23 ms.
- Turbo, 1024×1024, 8 steps — Plow 1,271.40 ms versus 1,413.19 ms for Diffusers (1.11× speedup, 10.0% lower latency). The installed HTTP median was 1,327.04 ms.

The 1024×1024 profile timings use 5 warm Plow images for Klein and 8 for Turbo. The 192×192 profiles use five each. Each size reproduced the previous default and one-step image through the API. The same binary served a one-reference Edit-2511 request at the 40-step default in 32.26 s warm and accepted the explicit step override.

### One-reference edit at 1024×1024

The 214-row prompt bucket used 4,096 target and 4,096 reference rows. On the calibrated H100 the first block took 20.703 ms against an 8.879 ms modeled floor (42.9% of the floor) and 6.702 ms in Diffusers. The whole transformer passed 1,628 compiler checks. Its packet SHA-256 was `bda8b64391a4ca52d2d899eef3a060995fc6c57c6b84d8a2b0b037b61d696223`.

For “Change the background to blue.” with negative prompt “Change the background to red.”, Plow's native tokenizer, vision tower, language encoder and VAE encoder conditioned the 40-step sampler. Both engines started from the identical saved seed-0 target with guidance 4. Plow changed the gray background around the source terminal screenshot to blue. Against the Diffusers result, its RGB mean absolute error was 0.761/255, PSNR was 43.62 dB, and all 3,145,728 decoded channel values were finite. The final packed latent relative L2 error was 0.00684. This is a single edit case.

One warm whole-transformer forward with identical conditioning took 1,242.33 ms in Plow (six measurements) and 403.57 ms in Diffusers (three measurements), with noise-prediction cosine similarity 0.99937. Forty guided sampling steps took 100.83 s and 33.02 s respectively. These timings exclude model load, request preparation and VAE decoding.

On a separate 680 MB checkpoint block, the streamed loader took 589/612 ms against 951/969 ms for the owned loader in one alternating H100 lease. All 679,847,940 initializer bytes read back from the GPU matched.

On the subsequent Edit-2511 1024×1024 run, the complete 60-layer denoiser took 483.50 ms across 2,589 checked programs. The runtime selected 723 cuBLASLt projections, 60 cuDNN attention programs, 241 adaptive LayerNorm groups, 240 rotary pairs and 120 groups each for QKV normalization and bias/GELU. From a raw prompt, PNG reference, and shared initial noise, the full 40-step request took 88.49 s warm with sequential packet loading. Retaining the denoiser across requests reduced that time to 44.71 s, with a cold request of 62.47 s, peak host RSS of 836 MiB and identical native pixels and latents. The original Plow bundle took 146.30 s warm on the same fixture. Its native final latent and PNG matched the retained-denoiser run byte for byte. Keeping the language encoder as well and sharing private VAE temporaries reduced the second request to 42.66 s. This run returned identical packed latents and RGB bytes on both requests, used 851 MiB peak host RSS and took 90.83 s cold. Physical filesystem reads over the cold and warm requests totaled 54.4 GiB, versus 5.1 GiB in the denoiser-only run. The pinned Diffusers pipeline measured 33.47 s. In this comparison the final latent relative L2 was 0.02855, RGB mean absolute error was 1.460/255, and PSNR was 39.18 dB.

Retaining the Edit language packet alongside the denoiser and sharing private decoder storage reduced the 40-step warm time to 42.66 s. The cold run took 90.83 s with 54.4 GiB of physical reads. Peak host RSS was 851 MiB. The warm and cold final PNG and latents matched the original native output byte for byte. On the HTTP endpoint, repeat one-step requests with the same reference, prompt and seed matched byte for byte and took 47.11 s cold and 2.98 s warm. Selecting two steps returned a different image in 3.82 s.

With the row-bias packet, all 2,769 programs passed logical tensor-effect checks. The full denoiser took 361.60 ms versus 403.57 ms for Diffusers. Under the same raw 1024×1024 Edit request, 40 steps and guidance 4, two warm prompt-to-pixels runs took 33.169 and 33.076 s, close to the 33.471 s Diffusers median. The cold request took 70.79 s. The row-bias packet uses a different reduction order for small projections. The resulting final latent had 0.03211 relative L2 error against the peer and the RGB output measured 1.601/255 MAE and 38.69 dB PSNR.

A separate cold HTTP request sent a PNG data URL and the same instruction to `POST /api/v1/images`. It returned a 1024×1024 PNG with a blue background in 181.95 s including model loading. A second request used a shorter instruction, the default negative prompt, two steps and WebP. The service returned a decodable 1024×1024 image. Invalid output count and unknown model requests returned HTTP 400 and 404. For a 211-row reference block in the 214-row packet, excluding the three padding rows in joint attention gave relative L2 differences of 0.00221 in the active text rows and 0.00273 in the image rows against the unpadded Diffusers block.

### Served Edit-2511 block and host submission

Representing the modulation vectors once per target/reference group reduced the two same-lease control medians of 20.674 and 20.688 ms to 18.157 and 18.154 ms. Block 0 had 214 text and 8,192 image rows. Diffusers took 6.702 ms. The candidate produced a relative L2 error of 0.00272 on the image output.

Eight warm CUDA graph replays each contained 44 kernels in 27 packet programs. Median host time inside the traced graph launch was 92.2 µs. The median device span was 18.181 ms, with 0.039 ms between kernels. Host API tracing adds overhead. The modeled floors below charge shared-RHS traffic per logical read. The calibrated GEMM peak depends on matrix shape.

| Program and observed kernel group | Device ms | Modeled floor ms | Floor / device |
|---|---:|---:|---:|
| 6 · Plow image Q/K normalization and rotary, V bias | 5.206 | 1.275 | 24% |
| 12 · Plow text Q/K rotary and joint Q/K/V assembly | 1.951 | 0.234 | 12% |
| 13 · cuDNN joint SDPA, excluding casts | 1.292 | 1.138 | 88% |
| 19 · cuBLASLt image MLP up projection, excluding cast | 0.799 | 0.811 | 101% |
| 20 · Plow image MLP bias, GELU and rounding | 1.969 | 0.912 | 46% |

The 12 cuBLASLt projections and their split-K reduction took 2.39 ms in aggregate. The cuDNN attention kernel took 1.29 ms. Conversion kernels took 1.00 ms and Plow interpreter kernels 13.46 ms. Capture the same `packet_bench --seq` run with `nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --export=sqlite`. Use `scripts/campaign/speech_roofline.py DISASM 0 TIMING --sequence --ceilings CEILINGS --nsys TRACE.sqlite --graphs 8 --json OUT` for every kernel duration and per-route floor. The split-K GEMM and its reduction share one logical GEMM floor.

The copy-only screen replaced eight contiguous Q/K/V assembly and output-split instructions with CUDA device-to-device transfers. The four same-lease ABBA arm medians were 18.152, 16.118, 16.119 and 18.155 ms, a 2.035 ms (11.2%) block reduction. Both real-input outputs were byte-identical to the control. Relative L2 errors against Diffusers were 0.00272 for image and 0.00222 for text. All 35 programs had tensor-effect receipts.

The same 39-program packet took 16.142 and 16.161 ms with portable rotary, and 12.299 and 12.314 ms with four native Q/K rotary kernels. This reduced block latency by 23.8%. Each arm used 24 warm CUDA graph timings. Both output streams matched the portable implementation byte for byte. The image Q/K kernels took 75.73 and 75.98 µs against a calibrated minimum-traffic floor of 66.47 µs. Text Q/K took 2.77 and 2.37 µs against 1.74 µs. Eight traced graphs contained 48 kernels and eight device copies apiece, with a median 40.1 µs of device gaps per block. Unprofiled wall time exceeded CUDA-event time by 12–15 µs.

Fusing broadcast bias, BF16 rounding, tanh GELU and final BF16 rounding reduced the block by another 13.0%. The same tagged packet took 12.314, 10.707, 10.709 and 12.315 ms in portable/native/native/portable order. All four activation tensors and both output streams matched byte for byte. Image GELU took 403.86 µs against a 390.68 µs modeled HBM floor. Text GELU took 7.92 µs against a 10.22 µs HBM model. Its working set fits in H100 L2, and this trace did not measure physical HBM traffic. Eight warmed replays showed 41.5 µs of gaps between device operations. Unprofiled wall time exceeded GPU time by 11 µs in both native arms.

Computing Q/K head normalization and scaling alongside the V bias reduced the block by another 10.7%. Portable/native/native/portable medians were 10.709, 9.572, 9.557 and 10.703 ms. Image normalization took 288.23 µs against a 260.44 µs traffic floor. Text took 7.04 µs against 6.81 µs. All ten visible intermediates and both block outputs matched the control byte for byte. A separate text-head fixture with zero heads and values around the RMS epsilon threshold also matched all five written tensors.

Four adaptive LayerNorm groups used one CUDA thread block per row. The complete block took 8.425 and 8.420 ms against 9.580 and 9.603 ms for the same segmented packet with portable modulation. A version using one warp per row took 9.037 and 9.035 ms in the same lease. The two 8,192-row groups took 141.01 and 141.20 µs against 130.24 µs each (92% of modeled bandwidth). The 214-row groups took 9.33 and 8.77 µs against 3.41 µs each. All 16 visible modulation tensors, both output streams and four outputs on zero and near-constant rows matched byte for byte. The complete block's modeled floor reached 6.587 ms, compared with 6.702 ms measured for Diffusers.

Sharing the BF16 projection input between Q, K and V removed four conversions and reduced the whole block from 8.421 to 8.260 ms. Packing the downstream projection input directly from the rounded GELU removed two more conversions, bringing the paired whole-block medians to 8.046 and 8.048 ms against 8.255 and 8.259 ms. The image GELU and pack took 475.88 µs against a 455.79 µs floor. Both final streams and all requested real K/V and MLP intermediates were byte-identical in the respective gates.

Omitting unobserved intermediate writes in four adaptive LayerNorm and two QKV groups reduced whole-block medians from 8.038 and 8.053 ms to 7.853 and 7.841 ms. Image QKV took 209.47 µs against a 195.33 µs floor. The two large adaptive LayerNorm kernels took 80.21 and 79.95 µs against 65.13 µs each. Both complete CUDA graph outputs were byte-identical on the real fixture. Explicit inspection materialized all 26 requested intermediate values, and those also matched byte for byte.

Fusing the feed-forward output bias, grouped gate and residual add reduced both-stream block latency from 7.821 and 7.858 ms to 7.347 and 7.340 ms. The image kernel took 131.33 µs against 130.23 µs of modeled traffic, and the text kernel took 3.73 µs against 3.41 µs. Full-sequence outputs and six explicitly inspected checkpoint intermediates matched by SHA-256.

Across eight warm traced graphs, each block contained 44 kernels and eight device copies. The eight copies took 0.286 ms in total. Each of the four 100,663,296-byte copies took 67.79–68.48 µs against a 65.11 µs read-plus-write floor, reaching 95.1–96.0% of the calibrated HBM rate. The four 2,629,632-byte copies took 2.67–3.71 µs against a 1.70 µs floor. The two uninstrumented candidate arms had median wall-minus-device time of 13.1 and 10.3 µs.

The 46-program Edit block passed compiler checks for all 46 programs. Its three image-sized row-bias adds took 63.4, 64.2 and 64.1 µs against a 65.1 µs calibrated bandwidth estimate. Alternating the native implementation with the interpreter reduced block latency from 6.363 to 6.011 ms.

A single Plow kernel materializes the F32 text/image Q/K/V joins and packs the live suffix into cuDNN's BF16 input buffers. The initial implementation took 899 µs with a 112-byte thread stack. Grid-constant arguments removed all local-memory load and store instructions. The resulting 257.3 µs kernel reached 97.4% of its 250.5 µs bandwidth floor. The companion output kernel widens and rounds the live suffix, preserves and rounds the skipped prefix, writes both output slices, and packs the image projection input for cuBLASLt. It reached 94.9% of its 99.8 µs floor at 105.2 µs.

The resulting block ran 48 kernels and zero D2D copies. Matched alternating timings against the row-bias control were 6.007, 5.763, 5.765 and 6.008 ms. At 5.764 ms the block took 14.0% less time than the 6.702 ms Diffusers reference. The same real fixture produced bitwise-identical Q/K/V, attention, text/image splits, projection states, and final streams across full, partially padded, image-only, and one-live-row attention. Graph replay preserved those results when switching between suffix lengths.

The complete 2,769-program denoiser used both attention handoffs in all 60 transformer blocks and executed in 347.378 ms, compared with 361.605 ms for the matching row-bias packet. The GPU submitted zero stand-alone D2D copies, down from 480. Median host time beyond GPU execution was 34.7 µs. The 40-step release fixture took 32.096 and 32.044 s warm, averaging 4.2% below the 33.47 s Diffusers reference. Both repeats reproduced the cold native image and latents byte for byte.

The complete candidate matched the same-packet row-bias control for latent bits, RGB bytes, and encoded PNG bytes. Both differ from the earlier native fixture by 0.00743 relative latent L2 and 0.632 pixel MAE on the 0–255 scale. Against the Diffusers image, the final candidate measured 0.03211 relative latent L2, 1.601 pixel MAE, and 38.69 dB PSNR.

### Edit-2511 against compiled Diffusers at 1024×1024

The single-reference fixture used 214 text rows, 4,096 target rows, 4,096 reference rows, shared initial noise, true CFG 4 and 40 steps. Diffusers 0.43.0 / Torch 2.13 compiled the repeated transformer blocks. The publisher block took 5.300 ms (14 timed samples after three warmups). Plow took 5.764 ms against a 5.552 ms modeled floor. At these traffic and compute costs the floor itself exceeds the 4.417 ms block budget for a 20% throughput lead.

The complete compiled run took 25.195 s median after two warmups and three timed images. Plow took 32.096 and 32.044 s. Native throughput was 21.4% lower. Matching a 20% throughput lead requires ≤20.996 s. The final native and compiled outputs had latent relative L2 0.03272, RGB MAE 1.677/255 and PSNR 38.59 dB. Eager Diffusers took 33.47 s on the same fixture.

| Matched operations | Plow kernels µs | Plow floors µs | Compiled Diffusers kernels µs |
|---|---|---|---|
| Modulation projections, biases and slicing | 3.7, 44.4, 1.7, 3.2, 40.4, 1.9 | <0.1, 36.7, 0.1, <0.1, 36.7, 0.3 | 1.5, 49.6, 1.4, 40.5 |
| Image and text adaptive LayerNorm | 80.4, 8.2 | 65.1, 1.7 | 78.2, 4.2 |
| Image Q/K/V projections, packing and biases | 52.0, 195.3, 64.2, 194.6, 64.5, 195.2 | 48.8, 202.6, 65.1, 202.6, 65.1, 202.6 | 204.0, 201.0, 200.4 |
| Image Q/K normalization and rotary, V bias | 209.9, 78.0, 76.1 | 195.3, 66.5, 66.5 | 48.7, 74.7, 48.9, 74.4 |
| Text Q/K/V projections, packing and biases | 3.3, 14.8, 2.2, 12.9, 2.2, 12.3 | 1.3, 7.4, 1.7, 7.4, 1.7, 7.4 | 15.1, 15.9, 15.8 |
| Text Q/K normalization and rotary, V bias | 6.3, 2.6, 2.4 | 5.1, 1.7, 1.7 | 2.7, 3.0, 2.7, 2.7 |
| Joint Q/K/V conversion and layout | 257.3 | 250.5 | 46.9, 52.4, 34.6 |
| Joint attention | 1295.4 | 1138.0 | 1334.2 |
| Attention split, image/text output projections and biases | 105.2, 195.7, 63.7, 3.4, 14.4 | 99.8, 202.6, 65.1, 1.3, 7.4 | 200.0, 15.2 |
| Gated residual and second normalization (both streams) | 98.5, 5.1, 81.6, 8.0 | 97.7, 3.4, 65.1, 1.7 | 70.6, 4.8 |
| Image MLP input pack and expansion | 52.5, 803.6 | 48.8, 810.6 | 790.8 |
| Image MLP bias, GELU and activation packing | 475.7 | 455.8 | 140.6 |
| Image MLP down projection and gated residual | 682.9, 131.0 | 810.6, 130.2 | 746.3, 45.2 |
| Text MLP input pack and expansion | 1.9, 38.4 | 1.3, 28.2 | 36.1 |
| Text MLP bias, GELU and activation packing | 9.4 | 11.9 | 4.6 |
| Text MLP down projection and gated residual | 42.7 + 4.7, 3.7 | 27.0, 3.4 | 39.0, 2.5 |

To reproduce the compiled single-block trace, wrap the block benchmark within its GPU queue lease using `nsys profile --trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite`. Run `scripts/block_layer_bench.py` with the image-reference Python, the publisher transformer directory and `--batch 1 --image-tokens 214,4096,4096 --image-compile-blocks --warmup 4 --iters 8 --profile-timed`. The capture range excludes compilation and warmup.

The trace covers all 48 native and 36 compiled launches. Values within each cell follow the respective schedule, and a plus sign joins two kernels that implement one logical GEMM. The compiled worker fused biases into GEMMs. Its activation took 140.6 µs versus 475.7 µs for Plow, which materialized two FP32 intermediates and a BF16 projection input. The three peer attention layout conversions took 133.9 µs together versus 257.3 µs for the native join. cuDNN attention itself took 1295.4 µs on Plow versus 1334.2 µs for the peer. The compiled trace is the median per launch across eight warmed replays. FLOP and traffic floors use the H100 calibration; they are estimates independent of launch timing.

At this exact capacity each block schedules 1.904 trillion BF16 projection FLOPs and 0.868 trillion BF16 attention FLOPs. At the calibrated 763 TFLOP/s, those operations alone cost 3.634 ms per full-capacity block before activation traffic. Across 60 layers, 40 steps and two full-capacity guidance passes, that projects to 17.44 s. The 20.996 s complete-image budget would leave 3.55 s for activation work, conditioning, the VAE and other stages. This projection assumes both guidance passes use the same row count; actual prefix trimming changes the arithmetic. Materializing fewer intermediates and reducing work outside the transformer both matter at that budget.

A separate CUDA-graph screen changed only the image MLP to per-row activation and per-output-channel weight FP8 E4M3 on the actual first publisher timestep. The input was 8192×3072 and the intermediate width was 12288. Each kernel median used 15 warmed CUDA graph replays with prepacked weights. The GEMM floors use the calibrated 1384.2 FP8 TFLOP/s and the conversion floors use 3092.1 GB/s.

| Edit image MLP operation | Device µs | Modeled floor µs |
|---|---:|---:|
| Scale and cast input rows | 29.7 | 24.4 |
| FP8 up projection | 563.0 | 446.8 |
| GELU, row-scale and cast | 243.1 | 97.7 |
| FP8 down projection | 533.4 | 446.8 |

MLP time fell from 1668.1 to 1368.6 µs and the complete publisher block from 6403.6 to 6083.8 µs. Image-stream relative L2 against the BF16 block was 0.01204; the text stream matched exactly. This is a block-level experiment. Its 5.3% block throughput gain falls short of 20%, and full-image quality for this precision has yet to be established.

A second precision screen captured the actual 214-text-row first timestep of the guided blue edit. It compiled the entire block in each arm and measured 15 warmed CUDA graph replays per arm. It combined the three image Q/K/V weight matrices into one projection and evaluated E4M3 activation-row and weight-channel scales. The text projections, BF16 joint attention and residual paths stayed in their original precision.

| Compiled Edit block on the captured input | µs | Throughput vs BF16 control | Text output rel. L2 | Image output rel. L2 |
|---|---:|---:|---:|---:|
| Separate Q, K and V, BF16 | 4,695.4 | baseline | 0 | 0 |
| One image Q/K/V projection, BF16 | 4,603.5 | +2.0% | 0.000448 | 0.000337 |
| One image Q/K/V projection, E4M3 | 4,394.9 | +6.8% | 0.006275 | 0.007302 |
| E4M3 image Q/K/V, attention output and both MLP projections | 3,986.7 | +17.8% | 0.006276 | 0.015044 |

The 20% block-throughput budget for this control was 3,912.9 µs. The trace identified four outer-vector-scaled Hopper GEMM launches, one each for combined Q/K/V, output, MLP expansion and MLP down. Even the combined BF16 projection changed the output slightly. These experimental timings apply to compiled Diffusers.

The 40-step image test applied the same six image projections in all 60 blocks. It packed 360 weight matrices before timing and combined Q/K/V in each block. Each edit used CFG 4, the same decoded source, prompt and initial noise as its archived compiled BF16 control. The mixed-precision timing used one warmup and two measured complete image passes on the H100. The BF16 controls were recorded in an earlier lease.

| 1024² one-source edit | Compiled BF16 s | Compiled mixed s | Throughput gain | Target s for +20% | Latent relative L2 | RGB MAE / 255 | PSNR dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Blue background | 25.195 | 21.108 | +19.4% | 20.996 | 0.02150 | 1.836 | 36.06 |
| Copper | 25.271 | 21.118 | +19.7% | 21.059 | 0.02986 | 1.959 | 36.40 |

Both edits passed the precision-screen limits of relative L2 ≤0.06, RGB MAE ≤3.5 and PSNR ≥30 dB. Their measured latencies exceeded the target by 112.5 and 58.6 ms respectively. The installed native Plow profile uses BF16. A native block with a fused producer-to-FP8 handoff needs its own latency and quality measurements.

On the same captured block, a producer fusion adds the MLP expansion bias, rounds to BF16, applies approximate GELU, rounds again, computes the activation-row scale and writes E4M3. Four device traces provided the physical kernel medians below. The scale includes all channels in its row. The bandwidth floor charges one BF16 input, one E4M3 output and one FP32 scale per row, with cached bias.

| Image operation, first Edit block | Separate GELU and quantization µs | Fused producer µs | Calibrated floor µs |
|---|---:|---:|---:|
| Q/K/V input row conversion | 25.6 | 25.5 | 24.4 |
| Joined Q/K/V FP8 projection | 385.8 | 389.0 | 335.1 |
| BF16 joint attention | 1,318.3 | 1,310.9 | 1,138.0 |
| Attention-output conversion | 22.6 | 23.5 | 24.4 |
| FP8 output projection | 125.0 | 126.3 | 111.7 |
| MLP input conversion | 27.5 | 27.3 | 24.4 |
| FP8 expansion | 516.9 | 524.1 | 446.8 |
| Bias and GELU, row scale and E4M3 cast | 137.9 + 101.1 | 214.6 | 130.2 + 97.7 / 97.7 fused |
| FP8 down projection | 499.2 | 496.4 | 446.8 |

The 15-replay whole-block medians were 4,664.4 µs for compiled BF16, 4,070.3 µs for mixed precision with separate activation and cast, and 3,987.8 µs for the fused producer. Image-stream relative L2 was 0.0150440 against BF16. GPU work ordering also changed between the compiled schedules. Only 24.4 µs of the 82.5 µs elapsed-time difference came from the two measured activation kernels.

With this fused producer in all 60 blocks, each full-image comparison measured both precision modes in the same H100 lease. Each mode had one warmup and three timed images. The reference, prompt, starting noise, 40 Euler steps, CFG 4, text precision, BF16 attention and VAE were shared. The comparison measured the publisher pipeline from raw inputs through decoded pixels.

| 1024² edit | Compiled BF16 median s | Compiled fused mixed median s | Images/s gain | Latent relative L2 | RGB MAE / 255 | PSNR dB |
|---|---:|---:|---:|---:|---:|---:|
| Blue background | 25.190 | 20.968 | +20.14% | 0.01924 | 1.528 | 36.18 |
| Copper | 25.264 | 20.992 | +20.36% | 0.02978 | 1.893 | 36.48 |

Both medians clear the 20% throughput threshold and both images pass the predeclared quality gates. The margin over the throughput threshold was 0.14–0.36 percentage points on two fixtures. These runs qualify the technique in compiled Diffusers. Native Plow requires separate block and full-image gates.

A separate cuDNN attention test used the real Q/K/V tensors with shape 1×24×8,406×128. Dynamic E4M3 conversion took 195.1 µs versus a 75.2 µs single-pass traffic floor. The library declined an FP8-input, BF16-output plan on this H100. With E4M3 output, a synchronized batch of eight calls took 1,001.5 µs per attention call (median of nine batches) against a 627.3 µs compute floor. The output scale used the BF16 reference amplitude, and the dequantized attention context still had relative L2 0.1819. The installed Edit path uses BF16 attention.

The native GELU can omit both FP32 writes when the selected dispatch includes a later projection and GELU that overwrite those full ranges. Short dispatches use the materializing kernel. The following measurement uses the first full transformer block in a three-block range so the overwrite is observable. Each trace contains four warmed graph replays.

| One-reference Edit operation | Materialized µs | Packed-only µs | Packed-only floor µs | Compiled peer µs |
|---|---:|---:|---:|---:|
| Image bias, GELU and projection handoff | 475.2 | 214.5 | 195.3 | 140.6 |
| Text bias, GELU and projection handoff | 9.4 | 6.2 | 5.1 | 4.6 |
| Full first block, sum of native kernel times | 5754.0 | 5467.3 | 5284.5 | 5300.2 (whole block) |

The three-block ABBA medians were 17.266, 16.996, 16.994 and 17.255 ms. The final two blocks materialized their outputs at the end of that timing window. For the complete 1024², 40-step one-source edit, the two warm Plow controls took 32.510 and 32.018 s; the candidate took 31.087 and 31.030 s. Both emitted the same latent bytes and PNG SHA-256. Relative to the compiled 25.195 s reference, Plow now delivers 81.1% of peer throughput. A further 10.06 seconds per image would be needed for the requested 20% lead.

The normal image endpoint reproduced the previous PNG hashes for one step, the default 40 steps and an explicit 40 steps on both signed Edit bundles. The default and explicit 40-step candidate responses took 30.908 and 31.018 s warm, versus 32.003 and 31.993 s with the materializing kernel. The H100 qualification install uses the packed GELU bundle.

#### Joint Q/K/V assembly into the attention input

The H100 packet can write only the BF16 cuDNN input when the selected sequence reaches a later validated join that overwrites all three FP32 ranges. The runtime checks the intervening tensor accesses, operand order, geometry and sequence bounds. Partial and reordered sequences retain the wide copies. A full forward contains 58 eligible joins in 60 blocks.

| B1 Edit operation | Previous µs | Narrow join µs | New floor µs | Compiled Diffusers µs |
|---|---:|---:|---:|---:|
| Join text/image Q, K and V and cast to BF16 | 257.0 | 150.2 | 150.3 | 133.9 (three launches) |
| First transformer block, sum of 48 native kernels | 5496.0 | 5360.1 | 5184.3 | 5300.2 (whole block) |

The first join saved 309,878,784 bytes per full-capacity execution. Four CUDA graph replays supplied the median times. Each of the three-block ABBA arms used 16 timed calls, with one eligible join inside the range. The medians were 17.007, 16.885, 16.888 and 17.013 ms. The 40-step blue-background edit took 30.848 and 30.857 s warm in the control, then 30.426 and 30.389 s with the narrow join. Both final latent and PNG hashes matched the control. Plow now takes 30.408 s against 25.195 s for compiled Diffusers, leaving 9.41 s to the 20%-higher-throughput target.

The signed narrow-join bundle reproduced the public API PNG digests at one step, default 40 steps and explicit 40 steps. Warm 40-step HTTP responses took 30.374 and 30.456 s. Server timing attributed 28.65–28.78 s to denoising, 1.00–1.05 s to conditioning, 0.65–0.66 s to decoding and 8.7 ms to output encoding. CPU image preparation took 2.9–3.4 ms. The same executable also reproduced the unchanged Turbo 1024² control hash.

The installed denoiser uses the following schedule at block 0 for a square one-source edit. The same denoiser serves both reference-preprocessing profiles. Each entry aligns with an operation in execution order. The text down projection uses two physical kernels. Its single floor covers the complete GEMM.

| Work in execution order | Installed µs | Calibrated floor µs |
|---|---:|---:|
| Image and text modulation | 3.9, 44.7, 1.8, 3.3, 40.5, 2.0 | <0.1, 36.7, 0.1, <0.1, 36.7, 0.3 |
| Image and text adaptive LayerNorm | 78.0, 7.9 | 65.1, 1.7 |
| Image input pack, Q projection, Q bias, K projection, K bias, V projection | 52.0, 194.1, 64.1, 194.1, 64.6, 194.7 | 48.8, 202.6, 65.1, 202.6, 65.1, 202.6 |
| Image head normalization and two rotary operations | 209.8, 77.7, 75.9 | 195.3, 66.5, 66.5 |
| Text input pack, Q projection, Q bias, K projection, K bias, V projection | 3.2, 15.0, 2.2, 12.6, 2.2, 12.5 | 1.3, 7.4, 1.7, 7.4, 1.7, 7.4 |
| Text head normalization and two rotary operations | 6.4, 2.5, 2.3 | 5.1, 1.7, 1.7 |
| Join Q/K/V for attention | 150.2 | 150.3 |
| cuDNN joint attention | 1292.5 | 1138.0 |
| Attention split, image projection and bias, text pack and projection | 105.7, 195.5, 63.7, 3.5, 14.4 | 99.8, 202.6, 65.1, 1.3, 7.4 |
| Image and text gated residuals, image LayerNorm | 98.4, 5.4, 81.1 | 97.7, 3.4, 65.1 |
| Image MLP pack, expansion, bias and GELU, down projection, gated residual | 52.0, 801.6, 214.9, 679.5, 131.2 | 48.8, 810.6, 195.3, 810.6, 130.2 |
| Text LayerNorm, MLP pack, expansion, bias and GELU, down projection, gated residual | 8.0, 2.0, 38.6, 6.1, 39.6 + 4.7, 3.6 | 1.7, 1.3, 28.2, 5.1, 27.0, 3.4 |

The image MLP projections took 801.7 and 679.5 µs. The attention kernel took 1,292.5 µs against a 1,138.0 µs floor. Eliminating the entire modeled attention gap would recover about 155 µs of the 943 µs reduction needed for the 4,417 µs block target. The operator comparison above gives the compiled peer timings at the same shape.

#### Reducing negative guidance evaluations

This compiled Diffusers experiment measures how much transformer work an approximate sampler can remove. All 40 positive evaluations, scheduler updates, BF16 rounding and true CFG 4 stayed active. At a refresh step the worker saved the FP32 positive-minus-negative prediction. At other steps it reconstructed the negative prediction from the current positive and the saved difference, then applied the normal guidance calculation. Each case used identical starting noise for its exact and approximate runs.

| Reference and edit at 1024² | Exact, 40 negatives (s) | 15 negatives (s) | Latent rel. L2 | RGB MAE / 255 | PSNR dB |
|---|---:|---:|---:|---:|---:|
| Screenshot, blue background | 25.23 | 17.39 | 0.01288 | 0.935 | 37.70 |
| Same screenshot, brushed-copper background and different noise | 25.25 | 17.50 | 0.02084 | 1.454 | 40.12 |
| Separate photograph, green background and different noise | 26.71 | 17.89 | 0.01120 | 0.515 | 47.36 |

The 15 zero-indexed refreshes were 0, 1, 2, 3, 4, 6, 8, 11, 14, 18, 23, 29, 34, 38 and 39. A 22-refresh schedule using even steps plus 1 and 39 passed the blue edit but missed the 0.06 latent threshold on the brushed-copper edit (0.07222). The 15-refresh schedule passed the three numerical gates on all three examples at one timed image per arm. The 220-row brushed-copper prompt exceeds the installed native profile's 214-row limit. These numbers describe compiled Diffusers. Comparing native and peer speed with approximate guidance requires running the same refresh schedule in both.

The native screen used the signed 214-row single-reference packet and packed GELU interpreter. Both edits used a 1024² screenshot, 40 Euler steps, true CFG 4, and a single-space negative prompt. The copper instruction was `Change the background to copper.` with the original BF16 noise rolled by 37 target rows. Both instructions fit the packet without truncation. Plow timings below are medians of two warm complete requests per arm. Each warm request reproduced its cold RGB and final latents byte for byte.

| Edit | Exact Plow (s) | 15-negative Plow (s) | Exact compiled (s) | 15-negative compiled (s) |
|---|---:|---:|---:|---:|
| Blue | 30.860 | 21.770 | 25.195 | 17.395 |
| Copper | 30.912 | 21.776 | 25.271 | 17.448 |

| Edit and comparison | Latent rel. L2 | RGB MAE / 255 | PSNR dB |
|---|---:|---:|---:|
| Blue, exact Plow vs exact compiled | 0.03272 | 1.677 | 38.59 |
| Blue, 15-negative Plow vs exact Plow | 0.01240 | 0.928 | 37.88 |
| Blue, 15-negative Plow vs exact compiled | 0.03749 | 2.024 | 35.90 |
| Copper, exact Plow vs exact compiled | 0.18726 | 6.358 | 22.84 |
| Copper, 15-negative Plow vs exact Plow | 0.03635 | 1.992 | 37.73 |
| Copper, 15-negative Plow vs exact compiled | 0.19311 | 6.727 | 22.56 |

The predeclared gates required latent relative L2 ≤0.06, RGB MAE ≤3.5/255 and PSNR ≥30 dB on every case. The shorter copper edit passed within compiled Diffusers (0.03752, 2.184/255, 37.87 dB). Both Plow trajectories missed all three publisher gates on copper. Negative reuse reduced native warm latency by 29.5% on both edits. Compiled Diffusers with the same negative schedule was faster on both. The installed profile retains exact guidance on every step.

The following replays localize the exact copper discrepancy. Each uses the same packed GELU denoiser, 40 full CFG evaluations, starting noise and native VAE decoder. “Publisher text” includes both actual image-conditioned positive and negative embeddings captured at the transformer input.

| Exact path vs compiled Diffusers | Blue latent L2 | Blue MAE / 255 | Blue PSNR dB | Copper latent L2 | Copper MAE / 255 | Copper PSNR dB |
|---|---:|---:|---:|---:|---:|---:|
| Installed settings | 0.03272 | 1.677 | 38.59 | 0.18726 | 6.358 | 22.84 |
| Lanczos reference resize, torchvision patch resize, reciprocal RoPE | 0.01564 | 0.981 | 40.23 | 0.18316 | 6.676 | 22.72 |
| Publisher text and publisher packed reference latent | 0.00862 | 0.744 | 41.89 | 0.02642 | 1.494 | 40.33 |
| Publisher text and native packed reference latent | — | — | — | 0.01840 | 1.247 | 41.08 |

Replaying the captured native text and reference reproduced the exact native copper final latent byte for byte. Substituting publisher text alone brought all three copper metrics within the gates. The native packed reference differed from the publisher reference by relative L2 0.00717. In the native image-conditioned text, the 196 visual rows had relative L2 0.63502 for each polarity. The remaining 18 positive and 13 negative rows had relative L2 0.03253 and 0.04252.

The one-reference language capture matched all 278 expanded token IDs and all three axes of all 278 position IDs. The 14×14 image grid occupied token indices 70 through 265 inclusive. The default host formula differed at 11 of 35,584 BF16 rotary values. The reciprocal formula matched every value. The full exact copper result with reciprocal RoPE and publisher resizing still exceeded the quality limits. These replays isolate the discrepancy to the image-conditioned text encoder output.

### Edit-2511 single-reference visual conditioning

The publisher replay used the same 1024×1024 screenshot, tokenizer, 278-row language sequence and both polarities as the 40-step copper case. Its positive and negative text embeddings reproduced the original Diffusers transformer inputs byte for byte. The native two-stage resize reproduced every byte of the 384×384 and 392×392 RGB images and every one of the 921,984 normalized patch values with Lanczos reference resampling and torchvision bicubic patch resizing.

Substituting only the installed native visual embeddings into the publisher language model reproduced the copper discrepancy: relative L2 was 0.63483 across the 196 positive visual rows and 0.03066 across the 18 lexical rows, versus 0.63502 and 0.03253 for the fully native conditioner. Reversing the substitution, publisher visual embeddings into the existing native language model, gave 0.06877 and 0.01774. With publisher vision and native language, the full copper trajectory reached 0.03644 latent relative L2, 1.697/255 RGB MAE and 39.53 dB PSNR.

| Vision output, identical publisher patch inputs | Installed relative L2 | Corrected relative L2 |
|---|---:|---:|
| Patch projection | 0.00001882 | 0 |
| Block 0 | 0.002024 | 0 |
| Block 7 | 0.007515 | 0 |
| Block 31 | 0.081139 | 0 |
| Pooled visual embeddings | 0.148657 | 0 |

The dense patch projection originally differed at just 61 of 1,003,520 values. With every other vision correction active, those differences grew to relative L2 0.10158 at the merger. The corrected packet uses a ranked BF16 cuDNN Conv3d for patch projection. For the standalone 784-row geometry, the publisher's gate and up GEMMs use one K partition and the down GEMM uses three with in-place BF16 reduction. The 1,488-row paired-image batch uses two partitions for all three projections. Substituting the paired-image choice in the single-image block increased block-0 error to 0.002474. The calibrated single-image packet reproduced all eight measured first-block outputs and all 702,464 pooled values.

With publisher visual embeddings and a 278-row native vector RMS, all first-language-block normalized and Q/K/V-projected values and both rotary outputs matched the publisher. The subsequent native causal attention context differed at 267,290 of 996,352 values (relative L2 0.001183); cuDNN causal SDPA with original half-channel layout matched every value in an isolated replay using either four KV heads or 28 expanded heads. The complete pixel comparisons kept the existing language packet.

The standalone vision packet contains 627 programs with 627/627 logical tensor obligations replayed by the approved Lean verifier. Its SHA-256 is `f87d89e2bea94704b01f3ad854cce2d97489575e22f33eb32a2adc4f77c76380`. The GPU qualification used the installed language, VAE and denoiser objects, a native PNG input, the original initial noise, CFG 4 and all 40 Euler steps, including both prompt evaluations per step. Each arm completed two timed warm repeats after its first request.

| Full 1024×1024 edit | Warm Plow s | Matched compiled Diffusers s | Latent relative L2 | RGB MAE / 255 | PSNR dB |
|---|---:|---:|---:|---:|---:|
| Blue | 30.937 | 25.195 | 0.01211 | 1.011 | 41.06 |
| Copper | 31.138 | 25.271 | 0.05482 | 2.146 | 37.60 |

The complete 784-row windowed block took 973.8 µs over 12 warm replays, versus 2334.5 µs for the checkpoint's eager Transformers BF16 SDPA block at the same geometry. The scheduled floor was 204.66 µs (21.0% attained), using measured H100 ceilings of 3,092.1 GB/s and 763 BF16 TFLOP/s. Four CUDA-graph replays each contained 42 kernels and 1 device-to-device copy. Median traced device span was 976.9 µs, with 26.5 µs in gaps. Program 3 performs 23 column copies, 13 binary operations and three gathers. It is the largest remaining cost.

| 784-row vision program | Physical operations in launch order | Measured / floor µs, same order |
|---:|---|---|
| 0 | Plow vector RMS | 4.16 / 2.60 |
| 1 | Plow interpreter | 10.24 / 3.89 |
| 2 | Plow input cast, cuBLASLt projection | 2.18 / 1.95, 15.70 / 10.10 |
| 3 | Plow interpreter | 393.78 / 64.09 |
| 4 | Cast Q, K, V, cuDNN SDPA, cast output | 4.64 / 0.04, 4.35 / 0.04, 4.58 / 0.04, 5.60 / 0.05, 4.26 / 0.04 |
| 5 | Plow interpreter | 41.97 / 1.96 |
| 6 | Cast Q, K, V, cuDNN SDPA, cast output | 1.36 / 0.48, 1.36 / 0.48, 1.62 / 0.48, 6.10 / 0.64, 1.54 / 0.48 |
| 7 | Plow interpreter | 77.44 / 6.36 |
| 8 | Cast Q, K, V, cuDNN SDPA, cast output | 2.03 / 1.43, 1.98 / 1.43, 2.27 / 1.43, 8.91 / 1.91, 2.08 / 1.43 |
| 9 | CUDA D2D copy | 2.02 / 1.91 |
| 10 | Plow interpreter | 38.96 / 5.19 |
| 11 | Plow input cast, cuBLASLt projection | 2.29 / 1.95, 8.22 / 3.37 |
| 12 | Plow interpreter | 22.86 / 7.79 |
| 13 | Plow vector RMS | 2.88 / 2.60 |
| 14 | Plow interpreter | 10.69 / 3.89 |
| 15 | Cast input, cast bias, cuBLASLt BF16 GEMM, cast output | 2.26 / 1.95, 3.38 / 0.01, 43.76 / 9.00, 4.74 / 5.20 |
| 16 | Cast input, cast bias, cuBLASLt BF16 GEMM, cast output | 2.74 / 1.95, 3.31 / 0.01, 43.42 / 9.00, 4.69 / 5.20 |
| 17 | Plow interpreter | 72.06 / 24.28 |
| 18 | Cast input, cast bias, cuBLASLt BF16 GEMM, cast output | 4.27 / 5.20, 3.58 / 0.00, 57.06 / 9.00, 2.46 / 1.95 |
| 19 | Plow interpreter | 16.43 / 3.89 |

The HTTP route used the same model ID for both manifests. With either manifest order, the square source produced the corrected standalone profile's PNG (`6f24f5e951de11d2435058475f0fccedf9cb54e96c691ad61a935e9aa6753f56`). A 584×438 input produced the installed resize-fallback PNG (`66f9d5a0c73afeb03f20cd1f4b3d872f4ff8d7e3ded01731980bbd9411875ded`) in both orders. The original square control had SHA-256 `52ac5c6336abdd4068ec7d03ffb21af199c4d4289bf353428014600332a87004`. Endpoint discovery identified the single profile accepting a reference-resize fallback in each order.

### Edit-2511 host measurements

Four guided steps through the real 1024×1024 single-block sampler used positive and negative prompts of different lengths. The CUDA trace recorded 16 host-to-device conditioning transfers totaling 25,241,600 bytes in the control and four totaling 6,310,400 bytes after retaining both conditioning buffers on the device. Final latents matched byte for byte for four unequal-length steps, 40 equal-length steps, a single step and unguided sampling. The 40-step ABBA times were 2151.4, 2152.3, 2136.3 and 2150.6 ms. Total latency stayed within the repeat spread. The service caches immutable rotary tables per installed geometry. Building the 1024×1024 tables took 2.89 ms before sharing repeated coordinates and 0.217 ms after it.

The control and candidate loaded the same 680,611,911-byte transformer-block packet in fresh CPU processes. The control read the packet and copied its 679,847,940 initializer bytes during parsing. The candidate ran the serving packet loader and shared that initializer slice with the packet body. The two control loads took 842 and 828 ms at 1,333,896 and 1,334,024 KiB peak RSS. The candidate took 428 ms twice at 670,088 KiB peak RSS. These warm-file measurements exclude GPU allocation and upload.

### FLUX Klein and Qwen Turbo components

At 192×192 with 32 text, 144 target and 144 reference rows, the complete FLUX transformer took 40.24 ms versus 36.96 ms in Diffusers. The target output had relative L2 error 0.02054 and cosine similarity 0.99979. The compiler recorded tensor-effect checks for 584 of 586 programs. Turbo prefix extraction took 40.17 ms versus 38.45 ms for the equivalent uncached Diffusers target output. Relative L2 error was 0.01087 and cosine similarity 0.99994. All 486 Turbo programs had tensor-effect receipts. These timings cover one transformer step.

At the same 192×192 geometry, a subsequent Turbo step reused all 32 native prefix K/V tensors with a different target and timestep. Plow took 27.22 ms versus 32.38 ms for Diffusers with its own prefix cache enabled (15.9% lower latency). The 9,216 output values had relative L2 error 0.01514 and cosine similarity 0.999885. The compiler recorded logical tensor-effect checks for 488 of 489 programs.

The two 3072-to-18432 timestep projections have one and two input rows. At 1024×1024, sending both to cuBLASLt gave 7.243 and 7.234 ms for the first Edit transformer block, versus 7.328 and 7.353 ms in the paired controls. Each projection reproduced its Diffusers output exactly. Final image/text stream relative L2 errors decreased from 0.00272/0.00222 to 0.00077/0.00152. The individual GEMMs took 45.09 and 41.42 µs against 36.68 and 36.65 µs modeled floors.

The independent text and image residuals use two launches. Their 1024×1024 block medians were 6.969 ms with portable residuals and 6.609 ms with the native pair. The image residual took 98.35 µs for a 97.67 µs modeled floor. The text residual took 5.14 µs for a 3.41 µs floor. The following single-block experiment replaced one bias and 36 modulation-slice copies with a single 1.87 µs launch. The corresponding ABBA block medians were 6.615/6.365/6.359/6.618 ms. All named modulation destinations and both final streams matched the control bytes.

The FLUX text conditioner matched eight concatenated checkpoint hidden-state taps at 80 rows with relative L2 error 0.00150. The Turbo text conditioner produced 17 retained rows after 36 layers with relative L2 error 0.05560. With publisher weights and seeded 192×192 inputs the complete FLUX VAE had relative L2 error 0.00477 for encoder moments and 0.01028 for decoded pixels. Plow and Diffusers took 26.33 and 4.31 ms for the encoder, and 49.53 and 5.82 ms for the decoder.

At 192×192, the complete FLUX text-to-image route used 80 padded Qwen3-VL rows, zero reference rows and the publisher’s 16-step flow-map schedule. For the same raw sailboat prompt and initial noise, final-latent relative L2 was 0.01702. RGB mean absolute error was 0.653/255 and PSNR was 44.29 dB against the BF16 Diffusers pipeline. With the publisher’s FP32 VAE the corresponding values were 0.522/255 and 44.54 dB. Both reference pipelines used the supplied prompt directly.

Reloading the three FLUX packets per HTTP request took 14.607 s at 16 steps. Retaining them on the device gave four warm loopback PNG responses at 636.3, 634.4, 634.4 and 634.1 ms, with identical decoded RGB bytes. A one-step request took 155.0 ms warm. Raw-prompt Diffusers BF16 returned a PIL image in 617–655 ms across two warm runs without HTTP transport or PNG serialization. The warm cross-engine results overlap. [Installed bundle, runtime controls and reproduction](../../../docs/runtime/image-flow-map.md)

The Turbo VAE uses four pixel channels and 64 latent channels. At 192×192 the full encoder took 17.91 ms against 9.29 ms for Diffusers, with relative L2 error 0.00476. The full decoder took 54.96 ms against 12.28 ms, with relative L2 error 0.00631 across 147,456 RGBA values.

At the 1024×1024 Turbo transformer block, eight Nsight CUDA-graph replays measured 22 kernels per pass. The attention-containing interpreter program took 67.00 ms for prefix extraction (24.06 ms modeled floor) and 27.80 ms for reuse (11.80 ms floor). Whole graph spans were 86.65 and 37.69 ms, including 36 and 35 µs between kernels.

The 1024×1024 Turbo cached transformer block reads 4,224 prefix rows and 4,096 target rows. Fixed-prefix lowering combines the interleaved prefix keys and values with the current target, then uses rectangular BF16 cuDNN attention. Alternating control/candidate/candidate/control times were 35.221/9.591/9.582/35.219 ms. With a prefix from native extraction, the candidate’s output had relative L2 0.00253 against Diffusers, versus 0.00316 for the control. The compiler recorded tensor-effect checks for all 22 programs. The CUDA trace counted 31 kernels and two device copies per graph. Attention took 770.85 µs against its 731.78 µs calibrated floor (94.9%). The four conversions took 296.85 µs combined. New packets with live prefix counts also advertise a separate exact-capacity sequence. On the 1024×1024 block with 0, 2048 and 4224 live rows, the default sequence matched independently sliced Diffusers caches with relative L2 0.00342, 0.00326 and 0.00316. At full capacity the rectangular path gave 0.00243 and 9.64 ms versus 35.28 ms for the default sequence. At 192×192, the same test with 0, 9 and 17 live rows gave relative L2 ≤0.00435. The rectangular alternative took 0.723 ms versus 0.705 ms native there. The compiler selects native attention for this smaller target.

On the initial resident release build, seven warm 192×192 prompt-to-pixels runs had medians of 590.54 ms for 16-step Klein and 305.59 ms for eight-step Turbo. These wall times include the tokenizer, transformer, VAE and conversion to an image, and exclude HTTP, PNG encoding and weight loading. The respective native cold loads took 14.39 and 32.16 seconds. BF16 Diffusers measured 616.89–655.48 ms for Klein in separate warm runs and 332.92 ms for Turbo. For Turbo the eight-step HTTP median was 345.79 ms on the development binary. Its shared-noise output had RGBA MAE 1.227/255, alpha MAE 0.097/255 and PSNR 41.76 dB. The same server listed Klein, Turbo and Edit-2511. The two 192×192 bundles support text input. The installed Edit bundle accepts a single reference at 1024×1024.

The optimized 192×192 Turbo bundle completed eight steps in 193.21 ms versus 344.78 ms for BF16 Diffusers 0.43.0 (1.78×). Four alternating runs of baseline/optimized/optimized/baseline measured 303.29/192.94/193.45/303.87 ms median, five warm samples each. The baseline and optimized default PNG and final latents matched byte for byte. Against the publisher pipeline the default RGBA output measured 41.76 dB PSNR and the three-step guided output measured 42.42 dB. Five warm HTTP requests to the three-model server took 195.70 ms median, including PNG encoding and local transport. The first request took 49.53 s with model loading. The server returned identical PNG bytes for the default step count and an explicit eight steps.

At 1024×1024 with 17 text rows and eight steps, the separate Turbo stage tensor extents totaled 120.21 GiB (15.29 GiB language, 20.25 GiB extraction, 20.10 GiB reuse, 64.58 GiB decoder). Direct allocation failed on the 80 GB H100. Reusing fully overwritten private decoder tensors across disjoint instruction lifetimes allowed all four stages to stay resident. The full warm median was 2.352 s across five runs, versus 1.413 s for BF16 Diffusers. At the shared initial noise the output RGBA mean absolute error was 1.586/255, PSNR 33.51 dB and final latent relative L2 0.04161.

The installed Turbo release with the cuDNN VAE upsampler completed a 192×192 eight-step image in 187.41 ms warm (five samples, 186.49–187.87 ms). The matched peer median was 344.78 ms. At 1024×1024, five warm full-image requests measured 2.228 s median against 1.413 s for the peer; the previous native result was 2.352 s. The updated VAE preserved both sizes’ final denoiser latent bytes. The 1024 RGBA output measured 1.583/255 MAE and 33.52 dB PSNR against Diffusers.

The same release served all five profiles through `POST /api/v1/images`. With PNG encoding and local HTTP transport included, warm default-request medians were 348.29 ms and 3.101 s for 16-step Klein at 192×192 and 1024×1024 respectively, 191.06 ms and 2.286 s for eight-step Turbo, and 32.009 s for 40-step Edit at 1024×1024. Each explicit default step count reproduced the omitted setting’s PNG byte for byte (five repeats per text-to-image profile and two for Edit). Switching between all five profiles and back to the first also reproduced the first seeded PNG.

At the same 1024×1024 geometry, extract has a causal text span and two image spans with rectangular attention. A separate typed sequence runs this layout when the 128 text, 4096 reference and 4096 target rows are contiguous and all text rows are valid. The default sequence reads the caller’s mask. Alternating default/segmented/segmented/default times were 81.757/17.938/17.934/81.769 ms. Both paths produced identical prefix K/V bytes. Stream relative L2 against Diffusers improved from 0.00347 to 0.00272. The trace measured 36 kernels and five device copies per graph. cuDNN took 398.39 µs for the reference span against a 371.52 µs floor, and 770.91 µs for the target against 731.78 µs. The packet records tensor-effect checks for 27 of 27 programs. The largest remaining kernel gap was the 2.335 ms portable pointwise program after an MLP projection, against a 0.794 ms floor.

Combining the Turbo gate and up checkpoint rows in one cuBLASLt projection activates the native split SwiGLU program. Alternating separate/paired/paired/separate extract runs took 17.936/15.300/15.320/17.923 ms. Cached runs took 9.625/8.156/8.154/9.621 ms. SwiGLU reached 94.4% and 94.5% of the measured HBM ceiling. All four named MLP activations, each stream output and the extracted prefix cache matched the separate projections byte for byte. Stream relative L2 versus Diffusers was 0.002715 extract and 0.002428 cached. Both packets retained 416 MiB of initialized tensors. The joint F32 accumulator added 780 MiB of logical activation storage in extract and 384 MiB in cached reuse. The checker covered 25/25 and 22/22 programs.

The native BF16 rounding, 128-wide RMS normalization and gamma multiplication preserved both heads’ three intermediate outputs byte for byte. At 1024×1024 extract fell from 15.310 to 13.541 ms and cached reuse from 8.146 to 7.277 ms. Extract normalization took 185.9 µs per Q/K program and cached normalization took 91.3–91.6 µs, reaching 94.8–95.1% of the HBM ceiling. At the installed 192×192 text-only geometry (17 text, 144 target, zero reference), separate projections measured 689.5/657.2 µs for extract/cached. Paired projections gave 611.5/583.1 µs and adding the head kernel gave 558.4/527.6 µs, versus 1214.1/1002.8 µs for the BF16 Diffusers block on this geometry. Both native changes preserved the original stream output byte for byte.

At 1024×1024, combining residual gating, skip addition and 4096-wide LayerNorm with its scale reduced extract from 13.546 to 11.031 ms and reuse from 7.268 to 5.997 ms. The single program preserved all ten distinct outputs across the block’s three matching programs. Moving the interleaved prefix K/V reads and writes onto the CUDA pitched-copy path brought the phases to 10.417 and 5.385 ms, with byte-identical packed caches, joined K/V arrays, and streams. Both pitched transfers took 83 µs for a 44.8 µs lower bound. Omitting graph-private SwiGLU, gated-product and normalized intermediates brought extract/reuse to 9.664/5.015 ms. Requesting raw intermediate handles before launch selects the materializing path. In the 192×192 text-only block, gated LayerNorm reduced extract/reuse to 403.8/374.1 µs and skipping the private writes reduced them to 388.0/359.5 µs. Eager raw-handle inspection matched all nine checked intermediates and the output stream byte for byte.




The 192×192 Klein joint block uses 80 text and 144 image rows. The same tagged packet took 650.75/651.87 µs using portable SwiGLU and 507.74/517.47 µs with the native kernel. Diffusers took 929.28 µs. All five raw program outputs and the block output matched byte-for-byte. The SwiGLU program fell from 165.26 to 17.25 µs. Its traffic estimate at the calibrated HBM rate is 21.36 µs. Cached accesses can complete faster than this HBM-only estimate.

At 1024×1024, aligned four-value BF16 conversions reduced single-block extraction from 9.676 to 9.050 ms and cache reuse from 5.014 to 4.661 ms in alternating runs. Diffusers took 9.465 and 4.983 ms for these same geometries. The cached measured time lies within 0.1% of its modeled floor. The first three extraction projection-input conversions took 67–68 µs each versus 66 µs modeled. The 192×192 text-only block improved from 0.389 to 0.358 ms for extraction and from 0.360 to 0.329 ms for reuse. Native narrowing and widening each matched cuBLASLt bit-for-bit on 327,680 values covering every BF16 pattern, round-to-nearest boundaries, signed zeros, infinities and NaNs. In whole-sequence execution the target stream and exposed prefix KV cache matched the previous packet byte for byte at both sizes. Target-stream relative L2 errors versus Diffusers were 0.002715 and 0.002428 for 1024×1024 extraction and reuse, and 0.003751 and 0.004238 for 192×192.

### Turbo 1024×1024 text-only block

The real text-only geometry uses 17 text rows and 4,096 image rows. Diffusers took 4.619 ms to extract the prefix and 4.538 ms to reuse it. In alternating Plow runs, handing packed BF16 SwiGLU output to the down projection reduced these times from 4.289 to 4.226 ms and from 4.121 to 4.053 ms. Both native arms produced identical stream and prefix bytes. Stream relative L2 versus Diffusers was 0.002680 for extraction and 0.002788 for reuse. Retained KV relative L2 was 0.000013. Omitting the 67,667,076-byte input attention mask on the exact-capacity extraction sequence reproduced the populated-mask output and retained KV byte for byte.

At 1024×1024 with a reference image, the same direct handoff reduced extraction from 9.037 to 8.920 ms and reuse from 4.663 to 4.599 ms. At 192×192 without a reference, the improvements were below 1 µs per block. All six routes retained bit-identical streams and exposed prefix caches. The instruction-capped execution check selected the inspectable fallback.

The table gives median physical kernel or copy time and its calibrated floor, in µs, over eight traced CUDA graph replays of the text-only 1024×1024 block. Each graph issued 28 kernels and two device copies. The calibration uses 3,092.1 GB/s and 763 BF16 TFLOP/s. Cache effects and shape-specific GEMM throughput can put individual measurements below their estimated floors.

| Program | Kernel or copy | Extract µs | Floor µs | Cached µs | Floor µs |
|---:|---|---:|---:|---:|---:|
| 0 | ScaledNorm4096Private | 77.3 | 65.4 | 77.1 | 65.1 |
| 1 | Plow input cast | 33.6 | 32.7 | 33.7 | 32.6 |
| 1 | cuBLASLt projection | 177.9 | 180.9 | 162.8 | 180.1 |
| 2 | Plow rounded head normalization | 68.1 | 65.4 | 66.1 | 65.1 |
| 3 | Plow rotary | 53.5 | 44.3 | 53.2 | 44.1 |
| 4 | Plow input cast | 34.3 | 32.7 | 34.4 | 32.6 |
| 4 | cuBLASLt projection | 179.1 | 180.9 | 163.3 | 180.1 |
| 5 | Plow rounded head normalization | 68.6 | 65.4 | 66.3 | 65.1 |
| 6 | Plow rotary | 53.6 | 44.3 | 53.4 | 44.1 |
| 7 | Plow input cast | 34.3 | 32.7 | 34.4 | 32.6 |
| 7 | cuBLASLt projection | 177.4 | 180.9 | 163.2 | 180.1 |
| 8 | Plow interpreter | 131.2 | 43.9 | — | — |
| 8 | Plow BF16 rounding | — | — | 39.8 | 43.4 |
| 10 | Plow interpreter | 33.6 | 0.4 | 15.9 | 0.2 |
| 11 | Plow interpreter | 9.9 | 0.2 | — | — |
| 11 | CUDA D2D copy | — | — | 46.0 | 43.4 |
| 12 | Plow interpreter | — | — | 11.9 | 0.2 |
| 12 | CUDA D2D copy | 45.9 | 43.4 | — | — |
| 13 | CUDA D2D copy | — | — | 45.9 | 43.4 |
| 13 | Q cast | 35.2 | 32.6 | — | — |
| 13 | K cast | 35.3 | 32.7 | — | — |
| 13 | V cast | 34.3 | 32.7 | — | — |
| 13 | cuDNN SDPA | 439.5 | 361.8 | — | — |
| 13 | output cast | 32.0 | 32.6 | — | — |
| 14 | CUDA D2D copy | 45.9 | 43.4 | — | — |
| 14 | Q cast | — | — | 35.0 | 32.6 |
| 14 | K cast | — | — | 34.2 | 32.7 |
| 14 | V cast | — | — | 34.8 | 32.7 |
| 14 | cuDNN SDPA | — | — | 439.3 | 361.8 |
| 14 | output cast | — | — | 32.1 | 32.6 |
| 15 | Plow BF16 rounding | 46.1 | 43.6 | 45.2 | 43.4 |
| 16 | Plow input cast | 35.8 | 32.7 | 35.8 | 32.6 |
| 16 | cuBLASLt projection | 174.6 | 180.9 | 163.5 | 180.1 |
| 17 | GatedScaledNorm4096Private | 158.8 | 152.6 | 157.2 | 151.9 |
| 18 | Plow input cast | 34.8 | 32.7 | 34.8 | 32.6 |
| 18 | cuBLASLt projection | 931.0 | 1085.3 | 984.6 | 1080.8 |
| 19 | Plow split SwiGLU | 374.0 | 359.6 | 371.5 | 358.1 |
| 20 | cuBLASLt projection | 509.0 | 542.6 | 449.8 | 540.4 |
| 21 | GatedResidual4096Private | 110.2 | 109.0 | 111.1 | 108.5 |

### Turbo decoder upsampling with BF16 cuDNN

The second Turbo decoder upsampler expands 1,152-channel features by two in each dimension and applies a 3×3 convolution. The CUDA packet uses a Plow kernel to retain the two F32 expansion outputs and prepare a channels-last BF16 input, cuDNN for the convolution, and a Plow kernel to apply the bias and restore contiguous F32 output. Measurements include converting the live filter on every call. At 192×192, the native block took 0.168 ms versus 4.597 ms with the portable interpreter and 0.286 ms for the publisher. At 1024×1024, it took 2.442 ms versus 126.669 ms portable and 3.153 ms for the publisher. Each candidate/control pair used the same VAE interpreter object. The candidate matched every Diffusers output value at both sizes. Portable relative L2 errors were 0.002857 and 0.002861.

| Kernel | 192×192 µs | Floor µs | 1024×1024 µs | Floor µs |
|---|---:|---:|---:|---:|
| Plow filter pack | 53.7 | 23.2 | 54.9 | 23.2 |
| Plow upsample and pack | 8.0 | 7.7 | 261.0 | 219.7 |
| cuDNN BF16 convolution | 97.7 | 72.1 | 1936.6 | 2051.8 |
| Plow bias and unpack | 6.8 | 5.2 | 199.7 | 146.5 |

The complete 28-program decoder selected cuDNN for program 12. In alternating runs its 192×192 latency decreased from 55.020 to 50.604 ms and full-output relative L2 error changed from 0.006308 to 0.006086. At 1024×1024 latency decreased from 1102.488 to 976.340 ms and relative L2 changed from 0.006083 to 0.006129 across 4,194,304 values. Diffusers took 12.543 and 124.748 ms for the respective complete decoders. A 192×192 eight-step text-to-image bundle with the new decoder produced a 193.40 ms warm median, RGBA mean absolute error of 1.223/255 and 41.76 dB PSNR. An earlier interpreter with portable convolution ran the candidate block in 4.632 ms and selected its fallback.

The combined release served the promoted eight-step configurations on one H100. At 192×192 the native fixture measured 187.41 ms median versus 344.78 ms for Diffusers. The RGBA output measured 41.76 dB PSNR. At 1024×1024 the previous native median was 2352.30 ms and the cuDNN upsampler bundle measured 2228.20 ms, versus 1413.19 ms for Diffusers. At that size the final denoiser latents matched the previous installation byte for byte. RGBA mean absolute error changed from 1.586 to 1.583/255 and PSNR from 33.514 to 33.515 dB. Each native median uses five warm samples. A separate loopback OpenRouter-style HTTP test on the earlier 192×192 candidate binary took 228.50 ms median, including PNG and response serialization.

To reproduce the peer gate, pass `--image-vae-stage decoder.up_blocks.1.upsampler` and the target `--image-vae-size` to the VAE block-reference command. The matching Plow block uses `--image-vae-decoder --block 12`.

### Turbo 1024 residual and upsampler geometry sweep

Each row uses a real checkpoint block on the H100 and a BF16 Diffusers reference with the same feature map. Plow times are averages of two alternating measurements per arm. Each measurement contains eight warm forwards. The native and portable outputs use the same reference input. The occurrence count includes the two midpoint residuals with the same 64×64, 1152-channel residual geometry.

| Decoder block | Occurrences | Previous ms | cuDNN ms | Diffusers ms | Calibrated floor ms | Native relative L2 | Host graph launch µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `up_blocks.0.resnets.0` | 5 | 16.843 | 1.264 | 1.174 | 0.565 | 0.003307 | 24.55 |
| `up_blocks.0.upsampler` | 1 | 31.892 | 0.692 | 0.901 | 0.628 | 0.002861 | 22.18 |
| `up_blocks.1.resnets.0` | 3 | 64.565 | 3.635 | 3.230 | 2.122 | 0.003868 | 48.12 |
| `up_blocks.2.resnets.0` | 1 | 21.764 | 9.213 | 5.483 | 4.895 | 0.005017 | 84.77 |
| `up_blocks.2.resnets.1` | 2 | 25.154 | 6.003 | 3.662 | 3.138 | 0.005107 | 51.36 |
| `up_blocks.2.upsampler` | 1 | 46.869 | 3.832 | 4.471 | 2.790 | 0.002883 | 24.98 |
| `up_blocks.3.resnets.0` | 1 | 57.102 | 16.792 | 10.166 | 8.140 | 0.004461 | 96.03 |
| `up_blocks.3.resnets.1` | 2 | 40.709 | 10.874 | 7.871 | 5.232 | 0.004957 | 63.75 |
| `up_blocks.4.resnets.0` | 1 | 77.704 | 32.504 | 18.156 | 14.739 | 0.003380 | 76.95 |
| `up_blocks.4.resnets.1` | 2 | 49.356 | 21.700 | 12.342 | 9.440 | 0.004224 | 56.27 |

All ten matched blocks passed their output comparison. Multiplying their measured savings by occurrence counts gives 586.3 ms per decode before full-pipeline effects. The two remaining upsamplers use the earlier qualified routes for 256×256 and 1024×1024 feature maps.

The composed 99-program decoder selected 37 cuDNN rounded convolutions and four upsamplers. On the H100 it took 239.052 ms on device with 28.5 µs of additional host time, down from 829.843 ms. Its 4,194,304 decoded float values had relative L2 0.006155 and mean absolute difference 0.002180 from the publisher output. The resident eight-step 1024×1024 pipeline fell from 2072.292 to 1482.444 ms across alternating A/B/B/A runs with the same text and noise. Matched BF16 Diffusers took 1413.19 ms. Native final latents matched the incumbent byte-for-byte. Final RGBA MAE was 1.58320/255 and PSNR was 33.5158 dB. Five warmed loopback requests returned the same PNG in a median 1507.13 ms. The verified decoder packet SHA-256 is `11b48e3c3318068c6e89351756be0fba99d21f4f192d6065e8aca7f8a44a843c`.

The resident decoder shares one convolution packing allocation across its serial programs. Its scoped forward allocator also reuses dead activations across proven complete ordered forward sequences. A real residual block used 603,979,776 shared bytes for 2,717,908,992 logical activation bytes and matched the unscoped output byte-for-byte.

Each cell below gives measured time / calibrated floor in µs for one physical NVIDIA kernel. Values use the median of three CUDA-graph traces. The input-pack column includes nearest-neighbor expansion for upsamplers. The portable column covers an interpreter launch with its tensor operations in execution order.

| Decoder block | Program | Portable | Filter pack | Input pack | cuDNN convolution + bias | Output unpack |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `up_blocks.0.resnets.0` | 0 | 344.1 / 103.8 | — | — | — | — |
| `up_blocks.0.resnets.0` | 1 | — | 56.5 / 23.2 | 12.2 / 9.2 | 184.8 / 128.2 | 10.2 / 9.2 |
| `up_blocks.0.resnets.0` | 2 | 309.5 / 103.8 | — | — | — | — |
| `up_blocks.0.resnets.0` | 3 | — | 56.1 / 23.2 | 12.4 / 9.2 | 170.2 / 128.2 | 10.0 / 9.2 |
| `up_blocks.0.resnets.0` | 4 | 58.8 / 18.3 | — | — | — | — |
| `up_blocks.0.upsampler` | 0 | — | 55.3 / 23.2 | 63.0 / 54.9 | 524.0 / 513.0 | 46.0 / 36.6 |
| `up_blocks.1.resnets.0` | 0 | 1091.5 / 415.2 | — | — | — | — |
| `up_blocks.1.resnets.0` | 1 | — | 57.1 / 23.2 | 43.9 / 36.6 | 523.2 / 513.0 | 46.6 / 36.6 |
| `up_blocks.1.resnets.0` | 2 | 962.9 / 415.2 | — | — | — | — |
| `up_blocks.1.resnets.0` | 3 | — | 57.1 / 23.2 | 44.1 / 36.6 | 555.2 / 513.0 | 47.0 / 36.6 |
| `up_blocks.1.resnets.0` | 4 | 203.7 / 73.2 | — | — | — | — |
| `up_blocks.2.resnets.0` | 0 | 3964.6 / 1660.7 | — | — | — | — |
| `up_blocks.2.resnets.0` | 1 | — | 30.5 / 11.6 | 180.0 / 146.5 | 1435.1 / 1025.9 | 92.8 / 73.2 |
| `up_blocks.2.resnets.0` | 2 | 1773.3 / 830.6 | — | — | — | — |
| `up_blocks.2.resnets.0` | 3 | — | 15.8 / 5.8 | 91.5 / 73.2 | 715.0 / 513.0 | 93.4 / 73.2 |
| `up_blocks.2.resnets.0` | 4 | — | 4.7 / 1.3 | 183.0 / 146.5 | 181.3 / 114.0 | 93.9 / 73.2 |
| `up_blocks.2.resnets.0` | 5 | 391.9 / 146.5 | — | — | — | — |
| `up_blocks.2.resnets.1` | 0 | 2026.5 / 830.6 | — | — | — | — |
| `up_blocks.2.resnets.1` | 1 | — | 15.9 / 5.8 | 91.6 / 73.2 | 687.1 / 513.0 | 93.0 / 73.2 |
| `up_blocks.2.resnets.1` | 2 | 1765.6 / 830.6 | — | — | — | — |
| `up_blocks.2.resnets.1` | 3 | — | 15.6 / 5.8 | 91.6 / 73.2 | 689.8 / 513.0 | 93.2 / 73.2 |
| `up_blocks.2.resnets.1` | 4 | 387.9 / 146.5 | — | — | — | — |
| `up_blocks.2.upsampler` | 0 | — | 15.6 / 5.8 | 592.2 / 439.5 | 2837.0 / 2052.0 | 383.1 / 293.0 |
| `up_blocks.3.resnets.0` | 0 | 7826.7 / 3322.3 | — | — | — | — |
| `up_blocks.3.resnets.0` | 1 | — | 8.7 / 2.9 | 417.2 / 293.0 | 1875.7 / 1026.0 | 178.7 / 146.5 |
| `up_blocks.3.resnets.0` | 2 | 3447.4 / 1662.0 | — | — | — | — |
| `up_blocks.3.resnets.0` | 3 | — | 5.4 / 1.4 | 207.3 / 146.5 | 972.2 / 513.0 | 179.0 / 146.5 |
| `up_blocks.3.resnets.0` | 4 | — | 2.6 / 0.3 | 418.1 / 293.0 | 316.1 / 146.6 | 179.6 / 146.5 |
| `up_blocks.3.resnets.0` | 5 | 759.5 / 293.0 | — | — | — | — |
| `up_blocks.3.resnets.1` | 0 | 3952.5 / 1662.0 | — | — | — | — |
| `up_blocks.3.resnets.1` | 1 | — | 5.5 / 1.4 | 207.3 / 146.5 | 971.0 / 513.0 | 179.2 / 146.5 |
| `up_blocks.3.resnets.1` | 2 | 3445.0 / 1662.0 | — | — | — | — |
| `up_blocks.3.resnets.1` | 3 | — | 5.3 / 1.4 | 207.4 / 146.5 | 954.1 / 513.0 | 179.2 / 146.5 |
| `up_blocks.3.resnets.1` | 4 | 760.1 / 293.0 | — | — | — | — |
| `up_blocks.4.resnets.0` | 0 | 15722.7 / 6648.0 | — | — | — | — |
| `up_blocks.4.resnets.0` | 1 | — | 3.6 / 0.7 | 839.1 / 586.0 | 2716.5 / 1026.1 | 414.3 / 293.0 |
| `up_blocks.4.resnets.0` | 2 | 6942.4 / 3327.4 | — | — | — | — |
| `up_blocks.4.resnets.0` | 3 | — | 2.6 / 0.4 | 467.4 / 293.0 | 1733.0 / 513.1 | 415.9 / 293.0 |
| `up_blocks.4.resnets.0` | 4 | — | 2.0 / 0.1 | 835.0 / 586.0 | 466.4 / 293.0 | 416.4 / 293.0 |
| `up_blocks.4.resnets.0` | 5 | 1515.7 / 586.0 | — | — | — | — |
| `up_blocks.4.resnets.1` | 0 | 7957.8 / 3327.4 | — | — | — | — |
| `up_blocks.4.resnets.1` | 1 | — | 2.6 / 0.4 | 466.9 / 293.0 | 1725.1 / 513.1 | 416.3 / 293.0 |
| `up_blocks.4.resnets.1` | 2 | 6965.2 / 3327.4 | — | — | — | — |
| `up_blocks.4.resnets.1` | 3 | — | 2.6 / 0.4 | 467.5 / 293.0 | 1718.9 / 513.1 | 415.4 / 293.0 |
| `up_blocks.4.resnets.1` | 4 | 1503.3 / 586.0 | — | — | — | — |

### Turbo decoder residual at 256×256 features

A three-replay Nsight trace of the complete 1024×1024 decoder identified program 14, `decoder.up_blocks.2.resnets.0`, as the largest remaining gap. It took 82.585 ms against 4.617 ms modeled. In isolation, the block took 83.028 ms versus 5.417 ms for the publisher. The 37,748,736 output values had relative L2 error 0.005027 and cosine similarity 0.999987. Timing successive instruction caps attributed 62.564 ms to its first 3×3 convolution, which maps 1,152 channels to 576 at 256×256 features. Its 782.76 GFLOP workload has a 1.026 ms calibrated floor. The publisher’s isolated first convolution took 1.977 ms on the same H100. The second convolution took 10.409 ms and the 1×1 shortcut took 3.409 ms. Closing the gap on the first convolution alone could save at most 61.54 ms per eight-step image, reducing the 2228.20 ms native median to 2166.66 ms if all other stages retain their measured times.

Routing this convolution through cuDNN reduced the measured full residual from 83.081 to 21.735 ms in alternating control/candidate/candidate/control runs. Against the same publisher output its relative L2 error was 0.005028 and maximum absolute error was 0.25. The native convolution path, including layout conversions, took 1.734 ms versus 1.977 ms for the isolated Diffusers convolution. The complete residual still took 4.01× the 5.417 ms publisher time.

With only the residual change added to the previously promoted decoder, the whole decoder took 900.52 ms. Across six warm eight-step samples per arm, the 1024×1024 fixture improved from 2233.85 to 2148.02 ms versus 1413.19 ms in Diffusers. The native latents remained byte-identical. RGBA mean absolute error was 1.58312/255 and PSNR was 33.51548 dB. The OpenRouter-style image endpoint took 2178.02 ms median over five warm PNG responses. Default and explicit eight steps produced identical bytes, and three steps with negative-prompt guidance produced a different image.

| Native kernel | Measured µs | Calibrated floor µs | Floor / time |
| --- | ---: | ---: | ---: |
| Filter pack | 30.18 | 11.59 | 38.4% |
| NCHW input pack | 179.81 | 146.50 | 81.5% |
| cuDNN BF16 convolution with FP32 bias | 1430.47 | 1025.94 | 71.7% |
| NCHW output unpack | 93.22 | 73.25 | 78.6% |

The residual trace had six physical kernels with 0.19 µs of inter-kernel gaps. The portable instructions preceding and following the convolution took 3.964 and 16.050 ms against 1.661 and 1.833 ms modeled. The next largest gap in the full decoder is its fourth spatial upsampler, `decoder.up_blocks.3.upsampler`, at 79.306 ms versus 4.005 ms modeled. It upsamples 288 channels to 1024×1024 features. In isolation it took 81.061 ms versus 6.494 ms for the publisher. Instruction deltas attributed 69.799 ms to the 3×3 convolution, 9.473 ms to its two expansion copies and 1.745 ms to rounding. Their calibrated floors were 2.052, 1.172 and 0.781 ms, respectively. The midpoint attention block takes 24.74 ms versus 0.84 ms modeled. Its stable softmax spans 4,096 keys across sixteen 256-query tiles.

At the fourth spatial upsampler, cuDNN with FP32 bias accumulation and a BF16 physical output reduced the isolated block from 77.459 to 5.716 ms in alternating runs. The matched Diffusers block measured 6.431 ms. Relative L2 error was 0.002813 and maximum absolute error was 0.125 across 301,989,888 output elements. Nsight measured 4.96 µs for filter packing, 1212.58 µs for expansion and input packing, 3797.22 µs for cuDNN and 728.26 µs for output unpacking. The calibrated floors were 1.45, 878.98, 2052.19 and 585.99 µs, respectively. CUDA graph launch took 11.92 µs on the host.

With both the residual and final upsampler installed, the 1024×1024 decoder took 829.84 ms. Six warm eight-step samples per arm gave 2148.92 ms with the residual alone and 2076.00 ms with both changes, versus the 1413.19 ms Diffusers reference. The denoiser output stayed byte-identical and RGBA MAE was 1.58314/255, with 33.51545 dB PSNR. The OpenRouter-style endpoint took 2109.13 ms median across five warm PNG responses. The shared runtime reproduced default and one-step PNGs byte for byte on the existing five profiles covering all three models. The installed combined Turbo profile then reproduced its staged PNG.

At 192×192, Turbo’s full decoder took 55.00 ms. Its 28 GPU kernels occupied 54.95 ms, with a combined modeled floor of 3.24 ms. The second spatial upsampler alone took 4.607 ms against an 89.3 µs floor and 0.286 ms for the official BF16 block. The native output had relative L2 error 0.00286. A separate library screen used the same real weights, nearest-neighbor expansion and conversion back to the packet’s contiguous F32 layout. BF16 cuDNN with channels-last convolutions took 0.180 ms and reproduced the peer output exactly. This last timing is a standalone candidate measurement.

At 1024×1024, the complete original 16-step Klein pipeline took 4.96 s warm, versus 1.87 s in Diffusers. Plow’s denoiser took 171.59 ms per forward. Its VAE decoder took 1,876.67 ms versus 92.22 ms in Diffusers. The shared-noise native final latent gave 0.01719 relative L2, and RGB pixels measured 47.22 dB PSNR against the BF16 peer (47.91 dB against the publisher VAE). One decoder residual block, `decoder.up_blocks.3.resnets.0`, took 316.15 ms versus 16.77 ms in the peer. Two group normalizations accounted for 254.51 ms, against a combined 1.04 ms HBM floor. The three convolutions used 48.38 ms against a 1.74 ms floor.

On that same residual block, tiled FP64 statistics and fused channel affine/SiLU reduced the two normalization groups from 176.05 and 88.06 ms to 2.55 and 1.29 ms. The complete block measured 53.05/53.03 ms with those kernels and 316.40/316.37 ms with the portable kernels in one alternating lease. All eight original intermediate tensors and the residual output matched byte for byte on the real decoder input (6.5 GiB total). The residual had relative L2 error 0.00357 and cosine similarity 0.999994 against Diffusers. The remaining two convolution-heavy programs consumed 27.09 and 22.08 ms.

| CUDA kernel | 256-channel group, measured / HBM floor (µs) | 128-channel group, measured / HBM floor (µs) |
|---|---:|---:|
| Tile sum | 342.0 / 347.4 | 179.3 / 173.7 |
| Finalize mean | 5.3 / 0.17 | 3.5 / 0.08 |
| Tile squared deviations | 337.0 / 347.4 | 170.9 / 173.7 |
| Finalize inverse standard deviation | 5.3 / 0.17 | 3.4 / 0.08 |
| Normalize, channel affine and SiLU, including intermediate writes | 1857.2 / 1736.3 | 928.9 / 868.1 |

Each group used 32 rows, 1024×1024 spatial planes and 4,096-element reduction tiles. The HBM floors use the calibrated 3.092 TB/s bandwidth. Small reductions over partial sums are dominated by launch and reduction latency.

The 1024×1024 bundle combining shared transformer modulation with 29 spatial normalization groups completed 16-step generation in 3.056 s warm, compared with 4.242 s with the previous decoder (28.0% lower). The original transformer with the new decoder took 3.555 s. Five warm samples in each case reproduced the corresponding native control pixels and final latents exactly. The combined result retains RGB MAE 0.311/255 and PSNR 47.91 dB against the publisher VAE pixels at shared initial noise.

| 1024×1024 batch-one stage | Plow (ms) | Publisher stack (ms) |
|---|---:|---:|
| 80-row text conditioner | 29.04 | 38.58 |
| One 4,096-row denoiser step | 140.21 | 108.27 |
| VAE decoder | 688.20 | 92.22 |
| Full 16-step prompt to pixels | 3055.67 | 1867.59 |

The single-stage Plow timings use nine warm graph replays. The publisher stack uses Transformers for language and BF16 Diffusers 0.43.0 for the denoiser, decoder, and full pipeline. End-to-end timings use five warm requests and exclude PNG encoding.

On the same 1024×1024 decoder residual, three cuDNN convolutions accumulated the BF16 activations and weights in FP32, added the FP32 channel bias, and rounded the output to BF16. The packet converts between its contiguous F32 tensors and cuDNN’s NHWC buffers. Two alternating measurements per arm on one H100 gave 9.727 ms for the complete block and 52.997 ms for spatial normalization with portable convolutions. The BF16 Diffusers block took 16.770 ms, making Plow 42.0% faster by latency. The candidate reached 79.5% of its 7.729 ms modeled floor. Its relative L2 error against Diffusers was 0.003568, and its three inspectable convolution outputs differed from the portable path by 0.000028–0.000279 in relative L2.

| Convolution stage at 1024×1024 | 256→128, 3×3 measured / floor (µs) | 128→128, 3×3 measured / floor (µs) | 256→128, 1×1 measured / floor (µs) |
|---|---:|---:|---:|
| Repack mutable filter | 3.3 / 0.6 | 2.5 / 0.3 | 2.0 / 0.1 |
| Pack input | 748.3 / 520.9 | 353.8 / 260.4 | 743.0 / 520.9 |
| cuDNN convolution and bias | 919.2 / 810.8 | 520.7 / 405.5 | 331.8 / 260.5 |
| Unpack output | 317.6 / 260.4 | 318.6 / 260.4 | 318.3 / 260.4 |

The block trace covered all 23 GPU kernels. Each of the two spatial normalizations retained its five stages. The final residual program took 1,333.5 µs against a 520.9 µs modeled floor. The separately qualified 192×192 Turbo upsampler still reproduced its publisher BF16 block output byte for byte with the updated backend.

With the same release runtime and shared transformer, seven rounded convolutions reduced the entire 1024 decoder from 688.75 to 591.05 ms. The 16-step pipeline measured 2,952.38 ms against 3,050.13 ms in the control and 1,867.59 ms in Diffusers. Final native latents matched the control exactly. RGB MAE was 0.01656/255 against the native control and 0.31094/255 against the publisher VAE (47.905 dB PSNR). The HTTP endpoint reproduced the completed image for default and explicit 16 steps, produced a different image at one step, and passed the 192→1024→1024→192 routing test.

Klein’s two largest spatial upsamplers retain their two named nearest-neighbor expansion tensors while packing input for the fused-bias cuDNN convolution. Both intermediate tensors matched the portable F32 bytes at each resolution.

| 1024 decoder upsampler | Portable (ms) | Plow native (ms) | Modeled floor (ms) | Floor / native | Diffusers (ms) | Native relative L2 vs peer |
|---|---:|---:|---:|---:|---:|---:|
| 512 channels, 256² → 512² | 32.566 | 2.395 | 2.277 | 95.1% | 2.832 | 0.002857 |
| 256 channels, 512² → 1024² | 39.128 | 3.341 | 2.925 | 87.6% | 4.102 | 0.002868 |

| GPU kernel | 512² measured / floor (µs) | 1024² measured / floor (µs) |
|---|---:|---:|
| Repack mutable filter | 12.7 / 4.6 | 4.1 / 1.1 |
| Nearest expansion and input pack | 525.2 / 390.7 | 1074.6 / 781.3 |
| cuDNN convolution and bias | 1515.1 / 1621.3 | 1623.6 / 1621.5 |
| Unpack output | 341.1 / 260.4 | 642.0 / 520.9 |

The convolution at 512² exceeded the throughput of the BF16 calibration workload by 7%. The full block still includes filter and tensor layout conversion at both sizes.

The combined 1024×1024 decoder selected both upsamplers, seven rounded convolutions, 29 spatial group normalizations and 64 spatial softmax programs. Against the preceding softmax decoder, its nine-replay stage time fell from 289.31 to 220.21 ms. With the same joint transformer, five warm 16-step generations measured 2,181.02 ms versus 2,252.59 ms for the prior decoder and 1,867.59 ms for Diffusers. The two Plow runs produced identical final latent bytes. The new RGB output measured MAE 0.31116/255 and PSNR 47.907 dB against the publisher VAE (MAE 0.05291/255 against the previous native image). The five-profile HTTP server took 2,207.03 ms staged and 2,204.55 ms installed for the median of three explicit 16-step requests. Default and explicit 16-step results were byte-identical. Both the 16-step and distinct one-step PNGs matched across the two environments.

The next 1024 decoder sweep priced all 196 programs in the installed decoder. Nsight measured 339 kernels, 220.848 ms of GPU work and 0.021 ms between kernels. The calibrated aggregate floor was 44.387 ms. Seven real blocks cover every remaining ordinary convolution shape and the smallest decoder upsampler.

| 1024 decoder block | Portable (ms) | Plow native (ms) | Modeled floor (ms) | Floor / native | BF16 Diffusers (ms) | Relative L2 vs peer |
|---|---:|---:|---:|---:|---:|---:|
| `decoder.input` | 0.282 | 0.053 | 0.027 | 50.2% | 0.197 | 0.003981 |
| `decoder.up_blocks.0.resnets.0` | 3.862 | 0.608 | 0.461 | 75.9% | 0.832 | 0.006348 |
| `decoder.up_blocks.0.upsamplers.0` | 8.271 | 0.613 | 0.573 | 93.4% | 0.746 | 0.002895 |
| `decoder.up_blocks.1.resnets.0` | 15.412 | 2.209 | 1.818 | 82.3% | 3.454 | 0.006400 |
| `decoder.up_blocks.2.resnets.0` | 28.113 | 5.450 | 4.476 | 82.1% | 8.900 | 0.006561 |
| `decoder.up_blocks.2.resnets.1` | 17.672 | 3.541 | 2.810 | 79.4% | 6.042 | 0.007437 |
| `decoder.output` | 13.465 | 2.075 | 1.571 | 75.7% | 4.779 | 0.005036 |

Multiplying the measured per-program gains by their actual frequencies gives 39.61 ms per image for six 256² 512→512 convolutions, 35.35 ms for five 512² 256→256 convolutions, and 16.25 ms for ten 128² 512→512 convolutions. The remaining gains were 13.23 ms for the 512² 512→256 convolution, 11.42 ms for the RGB output, 7.65 ms for the 256² upsampler, 2.35 ms for the 512² shortcut projection, and 0.23 ms for the two 128² input projections.

All 33 ordinary convolutions, three upsamplers, 64 spatial softmax and 29 spatial norm groups ran on the 209-program decoder. Its nine-replay time fell from 220.70 to 88.12 ms, against 92.22 ms for the publisher decoder. The same joint transformer completed five warm 16-step generations in 2,020.71 ms versus 2,155.81 ms with the control VAE. Final latent bytes matched, and the new image had publisher RGB MAE 0.31062/255 and PSNR 47.922 dB (MAE 0.08779/255 versus the prior native image).

With the residual-inclusive 1024×1024 denoiser held fixed, eight alternating 16-step runs per decoder measured 2,000.20 ms with the prior VAE and 1,868.79 ms with the grouped convolutions. The final latents matched byte-for-byte and publisher RGB MAE was 0.31062/255 (47.922 dB PSNR). In a separate comparison on the same H100 lease, four warm native samples before and four after the publisher run had a pooled median of 1,865.63 ms. Seven warm samples of BF16 Diffusers 0.43.0 had a median of 1,871.68 ms and p95 of 1,886.92 ms. The observed 0.32% latency difference is within run-to-run variation. The qualifying server SHA-256 was `1ff96c5ef4da3c445bc725c1509b008c5aaa8c5f060feaf255c160e52aa16b07`, with denoiser `6c5a0577` and decoder `8c1a519d`. The installed server measured 1,889.57 ms median across three warm explicit 16-step HTTP requests and 272.61 ms at one step. Both PNGs matched their staged digests, and omitting the step count reproduced the explicit 16-step image. The same server reproduced the incumbent default and one-step PNGs for all five image profiles before the decoder switch.







Klein’s joint blocks consume the same modulation input throughout a denoising forward. Sharing the three slices and the scale increment across layers reduced the 192×192 warm median from 381.50 to 346.59 ms on a matched compiler, runtime and cubin, with twelve samples per path in alternating ABBA order. Against the seven-run 654.93 ms publisher baseline, this is 47.1% lower latency (1.89×). Both the final latent and PNG were identical to the control. At 1024×1024, the shared packet measured 4.242 s warm and also reproduced the original native pixels and latents exactly. In a standalone 1024×1024 joint block, the instruction-prefix measurement attributed 954 µs to the four modulation operations.

At 1,024 × 1,024 with 80 text and 4,096 image tokens, the Q and K projection rounds and weighted RMS normalizations each took 325 µs in the interpreter. Plow's fused kernels took 52.4 and 52.3 µs against a 49.8 µs floor. The complete single block, including the invariant work, fell from 4.827 to 4.290 ms. Both rounded projection inputs and both weighted F32 outputs matched the control bitwise.

The prepared block runs its invariant prefix once before timing the remaining sequence. Alternating the portable and native per-row adaptive LayerNorm gave 3.337, 2.976, 2.975 and 3.334 ms. The fused LayerNorm, scale and shift took 72.0 µs against a 66.4 µs HBM floor. The native 2.976 ms steady block is 10.2% below the warmed 3.313 ms Diffusers block. The invariant prefix costs 0.963 ms once over 28 joint blocks, yielding 3.010 ms per block including its share. The first complete block costs 3.941 ms. Normal execution and explicit intermediate inspection reproduced the reference native output bitwise. A kernel trace also confirmed the materializing CUDA entry point ran with private intermediates disabled. Its normalization, scale, transformed vector and final block output each reproduced the portable tensor byte for byte.

In the 1024×1024 image-stream block, fusing LayerNorm with broadcast scale and shift took 43.38 µs against a 32.56 µs HBM floor. The block fell from 3.129 to 2.836 ms. Reusing the BF16 input for Q, K and V reduced the same block to 2.785 ms and the steady joint block from 2.973 to 2.921 ms. Both blocks reproduced their control outputs byte-for-byte. The matched Diffusers blocks took 3.121 and 3.313 ms, respectively.

In the 1024×1024 denoiser, an adjacent projection can consume the packed BF16 SwiGLU output while the saved program sequence establishes that subsequent operations overwrite all five SwiGLU tensors before the next read. The ordinary SwiGLU took 424.27 µs and its projection input cast took a separate launch. The packed-output kernel took 133.78 µs against its 124.47 µs HBM floor. The 35-program window containing one eligible handoff and the subsequent overwrites measured 6.775 / 6.399 / 6.403 / 6.780 ms with alternating control and candidate. Ending the window one program earlier selected the materializing path. At both return boundaries, all five raw tensors matched the control on the saved 1024×1024 noise input.

The full 1024×1024 Klein denoiser selected 29 packed-only handoffs and took 89.79 ms per step, down from 100.52 ms. With the 220 ms decoder, eight warm 16-step samples per path measured 1998.21 ms for the control and 1846.49 ms for the fused path. Final PNGs and latents matched byte-for-byte.

The image-stream block also fuses the BF16 attention output conversion, software round and projection input pack. Three kernels at 23.47, 34.46 and 27.50 µs became one 32.72 µs kernel against a 32.55 µs HBM floor. The complete block took 2.733 ms against 2.785 ms for the matched control. All 65,536 BF16 encodings produced identical FP32 and packed BF16 outputs, and the checkpoint fixture's final image-stream tensor matched.

With the 88.12 ms grouped decoder and the same weights, six warm 1024×1024 16-step images per arm measured 1,864.95 ms for the incumbent, 1,712.92 ms with packed SwiGLU and 1,691.51 ms with both SwiGLU and attention output packing. Those three denoisers took 100.57, 89.76 and 88.05 ms per step. The combined denoiser executed 29 SwiGLU and 33 attention-to-projection handoffs. All three paths returned identical latents and PNGs. The separate seven-sample Diffusers BF16 reference took 1,871.68 ms, making the combined path 1.11× as fast (9.6% lower latency).

Keeping the 16 Euler updates on the GPU reduced the warm 1024×1024 generation median from 1,664.77 to 1,650.98 ms in eight alternating samples per arm, with one scheduler ABI byte changed. Latents and PNGs matched exactly at one, three and 16 steps. A warmed trace between the first and last GPU graphs showed host-to-device traffic falling from 20 transfers and 44.34 MB to five and 12.89 MB. Device-to-host traffic fell from 17 transfers and 40.11 MB to two and 8.65 MB. Time between the graphs fell from 21.80 to 7.22 ms. The 16 updates averaged 3.56 µs each against a 2.03 µs HBM floor. Each of four test deltas reproduced 65,536 CPU reference updates bit-for-bit.

The four-instruction joint residual tail took 489.0 µs in the interpreter. One CUDA kernel retains the rounded projection, attention sum and gate product in registers while writing each intermediate to its original output. This removes three reads per element. It moved 410.52 MB in 136.56 µs against a 132.76 µs modeled HBM floor (97.2%). Both arms used the same cubin with a single ABI byte toggled for the control. The steady block measured 2.971, 2.619, 2.620 and 2.969 ms in alternating runs, compared with 3.313 ms for Diffusers. The full block trace had 26 kernels and zero copies. The four raw outputs matched bit-for-bit on the saved checkpoint fixture and on inputs chosen at BF16 rounding boundaries.

At 1024×1024, the full denoiser selected all 28 joint residuals, five broadcast image adaptive LayerNorms, 28 dense adaptive LayerNorms and 66 reused Q/K/V casts. With the same cast-reusing runtime on both packets, four alternating denoiser measurements were 111.53, 100.35, 100.39 and 111.55 ms. The candidate is 7.3% below the 108.27 ms Diffusers denoiser step. On the full 16-step prompt-to-pixels fixture, six warm requests per arm gave 1,995.41 ms versus 2,155.27 ms; the Diffusers pipeline took 1,867.59 ms. At 192×192, 28 joint residuals and 66 reused Q/K/V casts were selected. The corresponding full pipeline took 309.91 ms versus 325.00 ms. Both sizes reproduced the incumbent RGB PNGs and final latents byte for byte.

The public image API was checked with one prompt and seed per profile. On the incumbent and candidate servers, all five profiles (Klein and Turbo at both sizes, and Edit-2511 at 1024) returned identical PNG bytes for the default and one-step requests separately. Explicitly setting the default step count also reproduced that profile’s default. After the canonical runtime and both Klein transformers were replaced, three warm HTTP requests including PNG encoding and base64 transfer measured 312.16 ms at 192×192 and 2,050.45 ms at 1024×1024. The corresponding incumbent HTTP medians were 331.68 ms and 2,228.91 ms.

With both transformer changes at 1024×1024, the full denoiser took 113.48 ms, down from 140.30 ms over four alternating eight-replay measurements. The runtime selected 66 weighted Q/K normalizations and 28 dense adaptive LayerNorms. The 16-step prompt-to-pixels pipeline took 2.654 s versus 3.048 s with the previous transformer and the same decoder. At 192×192, the compiler selected 66 weighted normalizations. The dense adaptive LayerNorm stayed on the interpreter because its normalization and elementwise instructions have different block counts. Warm generation took 326.71 ms versus 346.98 ms. Both comparisons used six warm requests per arm and reproduced the installed final latents and PNG bytes exactly. The 1024 bundle combining this transformer with seven rounded decoder convolutions completed in 2.550 s over five warm requests. Its final latents and RGB PNG matched the separately tested rounded decoder exactly. Before the shared server switch, both Klein sizes, both Turbo sizes, and Edit-2511 reproduced their previously measured HTTP image hashes. The installed Klein endpoints then passed requests at one step and at the 16-step default.

The complete 16-step Klein text-to-image packet used native split SwiGLU in 33 transformer programs. On the same H100 and release build, the median of ten warm runs per path was 492.04 ms with portable SwiGLU and 424.00 ms with native SwiGLU. The independent seven-run BF16 Diffusers 0.43.0 pipeline measured 654.93 ms, giving Plow 35.3% lower prompt-to-pixels latency (1.54× speedup). The four warm Plow HTTP requests included PNG encoding and measured 428.10 ms median. The native and portable outputs were byte-identical, with RGB MAE 0.6533/255 and PSNR 44.29 dB against the peer at shared initial noise. The comparison uses 192×192, a single raw prompt, no reference and no prompt upsampler.

### Transformer handoffs and host transfers at 1024×1024

With 37 cuDNN convolutions and four fused decoder upsamplers, the eight-step Turbo pipeline took 1,470.53 ms before transformer handoff fusion. Keeping SwiGLU packed reduced it to 1,430.24 ms. Packing the downstream projection input in the attention output kernel reduced it to 1,415.25 ms. Each median includes six warm images. The cached denoiser selected 30 packed SwiGLUs and 32 attention output handoffs per step. All three variants produced identical final latents and PNGs. The installed loopback route measured 1,470.45 ms for Turbo and 1,723.17 ms for 16-step Klein, including PNG encoding and transport. The five installed profiles reproduced the previous API's default and one-step image bytes in the candidate server check.

Turbo can keep the latent resident through seven cached steps after the initial prefix extraction. On a warmed eight-step request, the GPU trace showed six uploads totaling 3.44 MB and three downloads totaling 2.38 MB between the first and last graph. The CPU Euler path used 12 uploads totaling 9.74 MB and nine downloads totaling 8.67 MB. The seven GPU updates averaged 2.49 µs each against a 1.02 µs HBM floor. Time between the graphs fell from 8.73 to 5.93 ms. Six warm pipeline samples per arm measured 1,417.48 and 1,411.97 ms. The final latent and PNG matched byte-for-byte for eight default steps, a one-step override, and a guided three-step run with a negative prompt.

The 1024² host pixel converter took 9.75 ms for RGB and 12.51 ms for RGBA on saved planar decoder data. Direct interleaved writes with ties-even rounding reduced these measurements to 2.28 and 3.97 ms. The output bytes matched for every pixel. On the corresponding API PNGs, streaming base64 directly into a preallocated JSON response reduced the CPU serialization median from 4.71 to 1.47 ms for Klein and from 5.91 to 1.98 ms for Turbo. These timings exclude PNG compression and network transfer.

### Turbo decoder shortcut at 1024×1024

The decoder expands two source slices across output columns, interleaves the rows and adds the residual. The portable sequence took 19.66 ms in decoder block 81. The fused block took 0.984 ms versus 2.297 ms for BF16 Diffusers. All 301,989,888 output values matched on the publisher activation. A single physical kernel took 978.66 µs against a 976.65 µs bandwidth floor.

| Decoder program | Kernel µs | HBM floor µs | Floor / measured |
|---|---:|---:|---:|
| 28 | 58.30 | 54.94 | 94.2% |
| 45 | 223.58 | 219.75 | 98.3% |
| 63 | 443.84 | 439.49 | 99.0% |
| 81 | 978.40 | 976.65 | 99.8% |

The complete decoder fell from 156.07 to 122.07 ms and preserved all 4,194,304 FP32 output values. The scoped forward allocator reuses private intermediate storage across the four fused programs while the transformer and decoder are resident. With the joined K/V path active, six warm eight-step requests per arm measured 1,304.74 ms before the decoder change and 1,271.39 ms after it. The publisher median was 1,413.19 ms. Native final latents and PNGs were byte-identical. Against Diffusers, RGBA mean absolute error was 1.583/255 and PSNR was 33.52 dB.

### Edit-2511 with two references at 1184×896

At batch one, the transformer block processed 4,144 target, 8,240 reference and 448 text rows. The 4,144 target rows use one timestep modulation and the remaining 8,240 image rows use a second modulation. Storing one vector per 16 rows preserves both boundaries and lets the image LayerNorm and residual gate use the existing native grouped kernels.

| H100 stage | Dense packet, ms | Grouped packet, ms | Grouped floor, ms |
|---|---:|---:|---:|
| Produce and split modulation | 2.853 | 0.382 | 0.037 |
| First image LayerNorm and affine | 1.486 | 0.138 | 0.105 |
| Second image LayerNorm and affine | 1.480 | 0.134 | 0.105 |
| Joint cuDNN attention | 3.110 | 3.106 | 2.652 |
| Complete transformer block | 16.236 | 10.193 | 9.374 |

The grouped block measured 92.0% of its calibrated floor. Diffusers 0.43.0 measured 11.462 ms on the matched shape. Both native output streams were byte-identical between the packets. Against Diffusers, their relative L2 errors were 0.000710 for 38,043,648 image values and 0.001638 for 1,376,256 text values. Expanding the compact modulation to its logical rows also reproduced every original FP32 value.

The initial full dense packet failed the pixel gate with the same noise, 1184×896 target and true CFG 4. Plow's 40-step warm runs took 86.96 and 86.03 s, versus 56.50 s for Diffusers. Final latent relative L2 was 0.840 and RGB MAE was 38.64/255. At two steps, the forward and reversed reference orders had latent relative L2 errors of 0.484 and 0.305 and RGB MAE of 26.55 and 14.55/255. This test used a square terminal screenshot and a landscape crop. Both token sequences, both conditioning RGB resizes and both VAE input tensors matched the publisher exactly. BF16 vision patch input relative L2 was 0.00063 and 0.00033 across the two images. The two-reference profiles remain outside the qualified serving set.

Across all 60 transformer layers, the grouped packet reduced the default 40-step warm median to 57.93 s, down 33.0% from 86.50 s. Diffusers took 56.50 s. The native two-step warm medians were 6.46 s in the original order and 6.49 s in reverse. Diffusers took 3.29 and 3.47 s, respectively. Native final latents and PNG bytes matched the dense packet in all three cases.

Replaying the actual upstream intermediate tensors localized much of the error to image conditioning. With publisher text embeddings and packed reference latents, the two first-step noise predictions had relative L2 errors of 0.00570 and 0.00626. The image and text rotary tables had relative L2 errors of 1.49×10⁻⁸ and 2.28×10⁻⁷ against the publisher. The dense and grouped packets produced identical rotary tables. The final two-step latent error was 0.0698. Substituting only native reference latents raised the error to 0.1222. Substituting only native text embeddings raised it to 0.5954. Substituting both gave 0.4842 and reproduced the native raw-image result byte for byte.

The publisher's torchvision integer bicubic resize and BF16 patch normalization matched all 1,749,888 native patch values after enabling the matching host processor. With the publisher's exact visual embeddings, native language conditioning gave final two-step latent relative L2 of 0.0885 with publisher VAE references and 0.1144 with native VAE references. Vision, language and VAE precision all affect the screenshot case.

The publisher encodes the two reference images jointly at 1,488 unmerged patch rows. Running its vision model separately at 784 and 704 rows changed the pooled feature relative L2 to 0.13852 and 0.03265. Applying the publisher's split-K BF16 reduction to just the gate, up and down projections in all 32 layers reproduced every jointly batched pooled feature for both references. On the first block's exact inputs, cuBLASLt algorithm 23 with two in-place K partitions matched all 12,082,560 publisher projection values. Its physical kernels took 50.7–51.1 µs for the gate and up and 72.1–72.2 µs for the down projection. The calibrated compute floors were 9.0 µs at 784 rows and 8.1 µs at 704.

| Plow vision block 0, H100 | Square 784 rows, ms | Square output relative L2 | Landscape 704 rows, ms | Landscape output relative L2 |
|---|---:|---:|---:|---:|
| Initial packet | 1.416 | 0.002251 | 1.251 | 0.002416 |
| cuDNN window attention | 1.449 | 0.002174 | 1.280 | 0.002371 |
| Add cuBLASLt QKV and output projections | 1.310 | 0.002163 | 1.170 | 0.002362 |
| Add BF16 midpoint rounding with two cuBLASLt products | 1.286 | 0.000387 | 1.143 | 0.000561 |

The two-product block's calibrated floors were 0.268 and 0.241 ms. A fresh, single-reference Transformers 5.19.0 BF16 sweep measured 2.225 ms on the square and 1.863 ms on the landscape (five warmups, 26 timed calls). The earlier square reference measured 1.381 ms, which gives a smaller 6.9% latency gain for the same candidate. On the full two-step image pipeline, changing only the resize and window attention reduced screenshot latent errors to 0.2275 and 0.2917 across the two orders, with RGB MAE of 12.64 and 13.90/255. On a second ordered pair of natural photographs, latent errors were 0.1179 and 0.0839, with RGB MAE of 5.27 and 3.69/255. The initial natural-photo controls measured 0.1062 and 0.0729, with RGB MAE of 5.96 and 3.16/255.

Applying the two-product MLP packet to all 32 vision blocks gave pooled-feature relative L2 of 0.09014 for the square and 0.02154 for the landscape. Positive and negative language-conditioning errors were 0.20897 and 0.21371. The complete tower took 40.14 and 35.86 ms once loaded. The table reports the full two-step request with the same noise and native VAE references.

| Ordered references | Final latent relative L2 | RGB MAE / 255 | PSNR, dB |
|---|---:|---:|---:|
| Screenshot, square first | 0.2980 | 5.85 | 30.28 |
| Screenshot, landscape first | 0.2324 | 7.77 | 25.33 |
| Natural photos, square first | 0.1195 | 6.31 | 29.59 |
| Natural photos, landscape first | 0.0715 | 3.09 | 34.58 |

Only the natural-photo landscape-first case met both experimental checks of latent relative L2 ≤0.10 and RGB MAE ≤10/255. The stricter first-block arithmetic alone did not qualify the two-reference profile.

At the default 40 steps and two CFG passes, reducing the measured 10.193 ms transformer block to its 9.374 ms modeled floor across 60 layers would save about 3.93 seconds. The full warm median would still be about 54.0 seconds. The target for 20% lower latency than the matched Diffusers run is 45.20 seconds.

For the two source VAEs, the publisher's first convolution performed BF16 rounding before adding the channel bias. Repeating that operation independently on the same inputs reproduced all 100,663,296 square and 101,842,944 landscape output values. Emitting the same order for native encoder convolutions reproduced all 131,072 sampled first-convolution values per image. The existing packet differed at 9,467 square and 40,518 landscape samples. Against the actual packed reference inputs captured from Diffusers, the native square relative L2 error fell from 0.007172 to 0.002395 and the landscape error from 0.006436 to 0.003065.



At the output of the vision encoder, the square and landscape references had relative L2 errors of 0.0833 and 0.0304. With publisher vision embeddings as input, the 512-row language packet produced retained positive and negative text embeddings with errors of 0.0639 and 0.0653. With native vision embeddings, these errors rose to 0.2207 and 0.2257. Both the original and revised RMSNorm compilers emitted the same Edit language packet. Its graph already rounds the normalized vector to BF16 before multiplying by the learned gain.

The 470-row positive Edit prompt contained 1,684,480 input embedding values. Embedding lookup and overlays of the publisher's two visual feature tensors matched all values. Computing each rotary frequency as the reciprocal of the positive power of theta matched all 60,160 captured BF16 sine and cosine values. The previous negative-power calculation differed at 30 entries. With publisher-exact inputs and phases, the 512-row native language packet had retained output relative L2 of 0.00138 after block 0, 0.00782 after block 7, 0.01400 after block 15 and 0.04862 after final normalization. Both publisher outputs, `last_hidden_state` and `hidden_states[-1]`, matched the 1,455,104 retained embedding values captured from Diffusers.

Separate H100 replays isolated two sources of error in the 32-layer reference vision tower. With publisher-exact MLP projections, the native RMS sum and reciprocal-square-root order alone changed the square and landscape pooled features by relative L2 of 0.08657 and 0.02507. With publisher RMS, substituting the two-product MLP alone gave 0.09087 and 0.02984. The square-first screenshot's two-step final latent error was 0.08850 with publisher visual features, native language and publisher VAE references, and 0.11505 after substituting native split-bias VAE references. Using the two-product visual features gave 0.23067 with publisher VAE references and 0.22678 with native split-bias VAE references.

A native vector RMS kernel matched all 1,904,640 first-block outputs and all 1,488 row means and reciprocal roots. The square and landscape kernel medians were 11.74 and 11.75 µs against calibrated bandwidth floors of 1.30 and 1.17 µs. Running it with cuBLASLt's two-part bias projection inside the publisher vision model reproduced every jointly batched pooled value for both images. Feeding these features to the native language packet with reciprocal rotary frequencies gave positive and negative embedding relative L2 of 0.04862 and 0.04964. With the native decoder, the two-step square-first final latent error and RGB MAE were 0.08537 and 2.40/255 using publisher VAE references, or 0.11062 and 5.89/255 using native split-bias references. The latter misses the latent threshold.

For the two-product native packets, 88 square and 60 landscape attention programs used four and three distinct cuDNN shapes. Each tower's 258 cuBLASLt projections used six shapes. On repeated packet loads, sharing cuDNN descriptors reduced bind time from 4.313 to 1.116 s for the square and from 3.182 to 0.993 s for the landscape. Sharing equal cuBLASLt plans as well yielded 1.034 s and 0.964 s. The two-reference native two-step warm request measured 5.680 and 5.687 s, compared with a prior warm request at 13.091 s on the same model, prompt, noise and pictures. Both visual outputs, the final latent and the PNG matched byte for byte. On installed 1024² model packets, shared and separate plans also produced identical final latents and PNGs for Klein at 16 steps, Turbo at eight and Edit-2511 at 40.

The native block using vector RMS and the publisher's in-place cuBLASLt projection took 1.034 ms at 784 rows and 0.929 ms at 704. Its output relative L2 was 0.000094 and 0.000162. The square block was 25.1% faster than its earlier 1.381 ms publisher measurement and 53.5% faster than the fresh 2.225 ms measurement. Landscape latency was 50.1% lower than the fresh 1.863 ms measurement. The physical trace contained 42 and 36 kernels, each with a calibrated floor, plus one device-to-device copy per block. The ideal sum was 199.47 and 179.12 µs.

<details>
<summary>H100 Edit vision block 0 physical latency and roofline</summary>

Each pair gives actual/floor in microseconds. The QKV and attention output projections list the input cast followed by GEMM. Windows list Q, K and V casts, attention and the output cast. The three MLP projections list input cast, bias cast, GEMM and output cast. Each other entry is one device operation.

| Stage | Square, 784 rows | Landscape, 704 rows |
|---|---|---|
| Pre-attention RMS | 4.02/2.596 | 3.84/2.331 |
| Pre-attention learned gain | 10.66/3.895 | 10.56/3.497 |
| QKV projection | 6.34/1.947, 15.44/10.101 | 6.19/1.749, 14.10/9.070 |
| QKV split, rotary and first window gather | 350.75/58.901 | 335.52/54.656 |
| 16-row window | 4.69/0.040, 4.27/0.040, 4.56/0.040, 5.60/0.053, 4.21/0.040 | — |
| Gather 32-row windows | 41.73/1.961 | — |
| 32-row windows | 5.95/0.477, 5.82/0.477, 6.13/0.477, 6.10/0.636, 5.82/0.477 | — |
| 48-row windows | — | 6.03/0.477, 5.78/0.477, 5.98/0.477, 5.84/0.636, 5.74/0.477 |
| Gather 64-row windows | 78.61/6.358 | 76.51/5.723 |
| 64-row windows | 6.11/1.431, 6.02/1.431, 6.26/1.431, 8.62/1.908, 5.98/1.431 | 5.97/1.272, 5.95/1.272, 6.22/1.272, 6.74/1.696, 5.98/1.272 |
| Copy window output | 2.27/1.908 | 2.14/1.696 |
| Restore spatial order | 41.97/5.193 | 39.47/4.663 |
| Attention output projection | 6.13/1.947, 8.58/3.367 | 6.18/1.749, 8.43/3.023 |
| Attention residual | 23.66/7.789 | 21.86/6.994 |
| Pre-MLP RMS | 2.85/2.596 | 2.93/2.331 |
| Pre-MLP learned gain | 10.94/3.895 | 10.64/3.497 |
| MLP gate projection | 6.06/1.947, 3.46/0.007, 51.66/8.996, 8.45/5.203 | 6.11/1.749, 3.57/0.007, 51.33/8.078, 8.34/4.672 |
| MLP up projection | 9.12/1.947, 3.38/0.007, 51.63/8.996, 8.21/5.203 | 8.05/1.749, 3.31/0.007, 51.47/8.078, 7.94/4.672 |
| SiLU and product | 71.07/24.280 | 64.50/21.802 |
| MLP down projection | 9.84/5.203, 3.33/0.002, 73.39/8.996, 5.90/1.947 | 9.34/4.672, 3.31/0.002, 73.20/8.078, 5.82/1.749 |
| MLP residual | 17.02/3.895 | 16.69/3.497 |

</details>

### Edit two-reference conditioning and image parity

The 392×392 and 448×308 vision packets ran in 32.19 and 29.09 ms. Their pooled embedding errors fell from 0.08334 and 0.03045 with the original native encoders to 0.04747 and 0.02047 with the vector RMS and split-reduction cuBLASLt projections. On the matched patch-projection inputs, the first normalized activations and all 5,713,920 first-block QKV values matched the publisher. The attention context differed at 17 of 1,003,520 square values and 166 of 901,120 landscape values.

Replaying cuDNN with the captured native rotary inputs reproduced both native contexts exactly. Restoring the publisher's ordering of the head channels reduced those counts to 1 and 49. Restoring the publisher rotary phases as well reproduced every context value. Packing independent windows into the batch or head dimension produced identical values in both shapes.

With publisher visual features, the 512-row native language encoder using the vector RMS produced retained positive and negative embeddings with relative L2 of 0.05691 and 0.05809. The earlier native RMS measured 0.04862 and 0.04964. The final two-step screenshot latent improved from 0.11062 to 0.09268 with the new RMS, using the same native source VAE and denoiser. With the two native vision towers, the corresponding text errors were 0.19354 and 0.19788.

| Two-step native ordered inputs | Warm request s | Final latent relative L2 | RGB MAE / 255 |
|---|---:|---:|---:|
| Screenshots, forward | 5.780 | 0.24358 | 12.296 |
| Screenshots, reverse | 5.789 | 0.28047 | 13.471 |
| Photos, forward | 5.829 | 0.15665 | 7.142 |
| Photos, reverse | 5.810 | 0.06009 | 3.311 |

The reverse photo request passed both thresholds of 0.10 latent relative L2 and 10 RGB MAE. The other three requests exceeded at least one threshold. The two-reference precision candidate remains experimental.

### Edit two-reference patch projection and full vision conditioning

The Edit request supplies two source images. The vision processor produced 784 patch rows at 392×392 and 704 rows at 448×308. The native patch projection converts the raw F32 tensor to BF16, applies the checkpoint's 3×2×14×14 convolution filters through cuDNN, and widens the BF16 patch embeddings into the packet's output layout. Both complete 32-block towers use native rotary phases, publisher channel order and window traversal for global attention. On the two source fixtures, the native patch embeddings matched all 1,904,640 publisher F32 values and the pooled embeddings matched all 1,333,248. Both comparisons start at the real normalized source pixels. The complete square and landscape towers took 32.014 and 28.668 ms.

| Native patch projection | 392×392 | 448×308 |
| --- | ---: | ---: |
| Median graph / modeled floor (µs) | 215.87 / 53.26 | 214.72 / 47.82 |
| Input cast actual / floor (µs) | 1.81 / 1.79 | 1.76 / 1.61 |
| cuDNN patch convolution actual / floor (µs) | 208.03 / 49.52 | 206.21 / 44.47 |
| Output cast actual / floor (µs) | 2.56 / 1.95 | 2.37 / 1.75 |
| Torch checkpoint convolution (µs) | 215.52 | 213.57 |

A two-step raw-image test used matched checkpoint weights, prompt, negative prompt and initial noise, the native language encoder with vector RMS, and the native VAE. Reversing the screenshots still exceeds the joint gate of latent relative L2 ≤0.10 and RGB MAE ≤10. The two-reference profile remains experimental.

| Source types and order | Latent relative L2 | RGB MAE |
| --- | ---: | ---: |
| Screenshots, forward | 0.092683 | 2.430 |
| Screenshots, reversed | 0.159248 | 7.291 |
| Photographs, forward | 0.051806 | 2.257 |
| Photographs, reversed | 0.059598 | 2.367 |

On the failing reversed screenshots, supplying publisher language conditioning to the native denoiser and native source VAE produced 0.097948 latent relative L2. Supplying the publisher source VAE too produced 0.075282. In a separate first-language-block test, the native norm, the Q/K/V projections and both rotary outputs matched all retained publisher coordinates. Portable attention differed on 430,924 of 1,684,480 live context values (relative L2 0.001189). cuDNN causal attention in publisher head-channel order matched every live value. The direct cuDNN graph with 28 repeated heads took 18.67 µs on the padded 512-row input, and four K/V heads took 22.65 µs. Both used heuristic A. The fallback plan differed on 187,045 values.

The experimental native causal graph converts the interleaved query/key channels into publisher order and narrows query, key and value together. Its cuDNN backend applies a triangular causal mask, and its output cast widens the result into the published packet layout. With the vision outputs above and the matching width-3584 vector RMS, the first text block and the final 28-block language encoder both matched all 1,684,480 live publisher values on the two-source screenshot prompt.

| H100 language block, 512 compiled rows | Time (µs) | Calibrated floor (µs) |
| --- | ---: | ---: |
| Native baseline, portable attention | 1,440.54 | 660.87 |
| Native causal attention candidate | 1,289.12 | 601.01 |
| Publisher Torch block, 512 rows | 720.94 | — |
| Native query/key reorder and Q/K/V pack | 12.32 | 10.68 |
| Native cuDNN causal attention | 11.18 | 4.75 |
| Native context widen | 5.50 | 3.56 |
| Portable rotary and head expansion | 346.00 | 51.55 |
| Portable MLP pointwise program | 305.28 | 112.93 |

Twelve warmed replays measured each native block. Four traced replays measured physical kernels. Torch took 723.14 µs at the 470 actual prompt rows. A 20% throughput advantage over the matched padded Torch block requires 600.78 µs or less. The portable rotary and MLP pointwise programs account for 486.81 µs above their combined memory and compute floors.

The following rows list the physical kernels in launch order within each program of the 512-row native language block. Projection rows with two entries include an input cast followed by cuBLASLt. The causal attention entries are the Q/K/V pack, cuDNN attention and output widen. The traffic model charges HBM traffic on each replay. Several short kernels ran below that modeled floor.

| Program | Experimental frontend physical kernels (µs actual / floor) | Integrated Rust release physical kernels (µs actual / floor) |
| --- | --- | --- |
| Input RMS and gain | 27.57 / 7.13 | 19.33 / 7.13 |
| Query projection | 6.54 / 3.56, 20.91 / 17.24 | 3.20 / 3.56, 21.44 / 17.24 |
| Query bias | 16.08 / 7.12 | 3.94 / 4.75 |
| Key projection | 8.70 / 2.71 | 8.62 / 2.71 |
| Key bias | 6.38 / 1.02 | 1.73 / 0.68 |
| Value projection | 8.24 / 2.71 | 8.40 / 2.71 |
| Value bias, rotary and head expansion | 346.00 / 51.55 | 350.43 / 51.55 |
| Causal attention | 12.32 / 10.68, 11.18 / 4.75, 5.50 / 3.56 | 12.43 / 10.68, 11.01 / 4.75, 3.57 / 3.56 |
| Round context | 16.90 / 4.75 | 4.05 / 4.75 |
| Attention output projection | 6.42 / 3.56, 21.82 / 17.24 | 3.17 / 3.56, 22.35 / 17.24 |
| Residual, post-attention RMS and gain | 29.74 / 14.25 | 29.52 / 14.25 |
| MLP gate projection | 7.04 / 3.56, 94.86 / 91.12 | 3.68 / 3.56, 95.47 / 91.12 |
| Gate rounding | 62.40 / 25.09 | 20.67 / 25.09 |
| MLP up projection | 11.39 / 3.56, 94.70 / 91.12 | 6.22 / 3.56, 94.67 / 91.12 |
| MLP rounding, SiLU and product | 305.28 / 112.93 | 305.52 / 112.93 |
| MLP down projection | 31.62 / 18.82, 90.37 / 91.12 | 19.59 / 18.82, 90.40 / 91.12 |
| Round and add residual | 34.75 / 11.87 | 32.26 / 11.87 |

| Raw inputs and order, native causal graph | Steps | Latent relative L2 | RGB MAE |
| --- | ---: | ---: | ---: |
| Screenshots, forward | 2 | 0.082981 | 2.488 |
| Screenshots, reversed | 2 | 0.097948 | 4.858 |
| Photographs, forward | 2 | 0.037854 | 1.575 |
| Photographs, reversed | 2 | 0.026749 | 1.084 |
| Screenshots, forward | 40 | 0.251787 | 7.348 |

All four two-step cases pass the joint image threshold. The default 40-step trajectory took 56.398 s warm and exceeded the 0.10 latent threshold. The experimental two-source profile is excluded from the serving defaults. With the same prompt, noise and official language features, the native 40-step denoiser produced latent relative L2 0.390236 with publisher source latents and 0.251787 with native source latents. The native-source replay differed from the raw native image trajectory in 0 of 265,216 final latent coordinates.

For the 40-step schedule, the H100 publisher and native host deltas match at every BF16 Euler update. The unrounded sigma schedules differ at 21 of 41 values, with maximum error 1.19×10⁻⁷. The BF16 time embeddings differ at 10 of 10,240 coordinates with maximum absolute error 0.001953125. The trajectory experiment did not isolate the image effect of those ten values.

The forward screenshot fixture has 4,144 target rows, followed by 4,096 square-reference rows and 4,144 landscape-reference rows. Against the publisher, the initial target noise matched all 265,216 coordinates and each rotary segment had maximum absolute error 1.19×10⁻⁷. With publisher conditioning and source latents, the first native positive and negative denoiser predictions had relative L2 0.005702 and 0.006260. Swapping the polarities for comparison raised those errors to 0.123919 and 0.119613. Both captured predictions came from the first timestep. This fixture retained the two- and 40-step final latents only.

With the publisher’s first-step guided velocity held constant and reused at every step, all 265,216 native Euler coordinates matched Diffusers after each of the 40 updates. On the same captured positive and negative inputs, native guidance differed at 53 coordinates in a single row, relative L2 0.0000734. Matching PyTorch CUDA’s 32-lane summation of the 64 squared channels made the guided outputs exact for both publisher and grouped-native predictions. The corrected host reduction took 300 µs per 4,144 rows versus 693 µs for the incumbent across 50 warm calls. With the publisher branches fixed, this also made the complete 40-update arithmetic replay exact.

On the actual grouped-native predictions, guidance retained relative L2 0.025861 after the norm correction. The first 40-step Euler update from the common starting noise differed at 38,209 coordinates, relative L2 0.001156. The separate timestep-input comparison traced all ten BF16 differences to the exponential frequency vector: 37 of 128 fixed frequencies differ from the H100 by one FP32 ULP. Using the H100 frequencies with the existing host sine and cosine reproduced every one of the 10,240 BF16 time features. These isolated tests establish first-step denoiser divergence and the corrected arithmetic boundaries. The trajectory splice below measures how these errors accumulate across the 40 updates.

The four two-source image cases above used an experimental native cuDNN frontend implementation. The compiler selects this profile with `--image-language --image-language-causal-sdpa --seq 512`. The integrated Rust implementation constructs the causal graph through cuDNN's backend API, reuses the same scratch and plan for all 28 blocks, and applies BF16 packing and widening in the speech object. Its standalone native attention matched all 1,835,008 padded context values in 36.6 µs. The complete native language packet matched the publisher on all 1,684,480 live coordinates at block 0 and the final output. Twelve warm block replays measured 1182.78 µs against a calibrated 598.30 µs floor. The two-source default 40-step image gate remains open.

### Two-reference Edit denoiser depth at 1184×896

Diffusers supplied the positive and negative language features, both ordered source latents and the true current target. The positive branch was replayed at steps 0 and 20 of the 40-step schedule, with 406 live text rows, 4,144 target rows and 8,240 reference rows. Each intermediate image comparison sampled 32 evenly spaced rows from each of the target, square source and landscape source, retaining all 3,072 channels. The final prediction used all 265,216 target coordinates. Both publisher predictions at step 0 matched the existing image fixture byte for byte.

| Operation | Step 0 relative L2 | Step 20 relative L2 |
|---|---:|---:|
| Image input projection | 0.000000 | 0.000000 |
| Text input RMS | 0.000000 | 0.000000 |
| Text input projection | 0.000000 | 0.000000 |
| First block image modulation | 0.000054 | 0.000039 |
| First block Q normalization | 0.000284 | 0.000283 |
| First block attention context | 0.001044 | 0.000392 |
| Block 0 image residual | 0.001227 | 0.000837 |
| Block 1 image residual | 0.001415 | 0.001307 |
| Block 7 image residual | 0.002565 | 0.002931 |
| Block 15 image residual | 0.003455 | 0.004324 |
| Block 29 image residual | 0.010159 | 0.010086 |
| Block 44 image residual | 0.057592 | 0.081132 |
| Block 59 image residual | 0.007724 | 0.005681 |
| Final target prediction | 0.005702 | 0.004461 |

With the publisher’s actual modulated inputs, the standalone native block reproduced every sampled Q, K and V projection at both steps. K head normalization differed at 4 of 294,912 coordinates at each step. Q head normalization differed at zero and two coordinates. Feeding the true post-rotary Q/K/V to the native cuDNN attention program matched the publisher at every sampled context coordinate at both steps. PyTorch’s cuDNN backend matched all 39,290,880 context coordinates per step. Forcing FlashAttention gave relative L2 0.001332 and 0.000961. Keeping an explicit all-true attention mask changed the first all-row publisher prediction by relative L2 0.03831. The image pipeline elides that mask.

Supplying the publisher’s exact timestep MLP output made the first block’s complete image and text modulation parameter vectors exact at both steps. The complete denoiser’s target error then measured 0.007130 at step 0 and 0.004378 at step 20. With both the source features and the modulation parameters fixed, the native image LayerNorm still differed at six sampled coordinates at step 0 and five at step 20. The native kernel sums in FP64. A 128-thread FP32 Welford implementation, matching the publisher’s four-element traversal and reduction order, reproduced all 38,043,648 normalized image values at each step. Applying the publisher’s scale and shift then reproduced all 38,043,648 modulated values at each step. This standalone normalization took 107.23 and 106.96 µs. Its 304.35 MB of FP32 input and output imply a 98.43 µs floor at 3,092 GB/s.

Running the Welford reduction in the normal fused image-normalization programs reduced the first image block's error from 0.001233 to 0.000622 at step 0 and from 0.000806 to 0.000539 at step 20 on publisher block inputs. Ten physical image-normalization launches averaged 119.83 µs versus 136.68 µs for the control, against a 104.58 µs calibrated floor. The complete block took 10.364 ms versus 10.289 ms over 15 warm replays. Explicit intermediate tensor inspection invokes the original portable reduction in this candidate.

The streamed 40-step test used identical initial noise, native source latents and publisher language features. Its control exactly reproduced the previously measured 265,216 final native latent values. The experimental kernel changed the first target prediction’s relative L2 from 0.005702 to 0.004919 and the teacher-forced middle prediction from 0.004461 to 0.004533. The terminal latent error rose from 0.251787 to 0.437475. Sampling took 56.09 s in the control and 55.61 s with the candidate. The default two-reference image threshold remains unmet and the experimental kernel stays outside the serving release.

A separate 40-step replay fixed the initial noise, publisher language features and both publisher source latents for every arm. The pure publisher and pure native arms each reproduced their respective saved final latents byte for byte. At the midpoint, each engine also resumed from the other engine's exact 265,216 target values. The table gives target-latent relative L2 against the uninterrupted publisher trajectory after the specified number of Euler updates.

| First 20 updates | Last 20 updates | Step 10 | Step 20 | Step 25 | Step 30 | Step 35 | Step 40 |
|---|---|---:|---:|---:|---:|---:|---:|
| Publisher | Publisher | 0 | 0 | 0 | 0 | 0 | 0 |
| Native | Native | 0.00953 | 0.05722 | 0.10790 | 0.19418 | 0.31903 | 0.39024 |
| Native | Publisher | 0.00953 | 0.05722 | 0.10811 | 0.19466 | 0.31983 | 0.39125 |
| Publisher | Native | 0 | 0 | 0.00453 | 0.00749 | 0.01166 | 0.01617 |

The first 20 native updates produced enough drift for the publisher's remaining updates to exceed the 0.10 latent limit at step 25. Both trajectories starting from that native midpoint grew fastest between steps 33 and 34, gaining 0.0261 relative L2 in one update. Starting from the publisher midpoint kept the same native suffix under 0.017 through the final step.

At nine steps, both engines evaluated the positive and negative branches on the identical native state. At steps 0, 10 and 20, the independent positive/negative relative errors were 0.00570/0.00626, 0.00713/0.00763 and 0.00588/0.00531. CFG 4 raised the corresponding guided-prediction errors to 0.02586, 0.03594 and 0.02737. At step 10 the Euler update from the same state had error 0.001685. Substituting the publisher's positive branch alone gave 0.001299 and substituting its negative branch alone gave 0.001448. Both polarities contributed across all nine sampled steps. This isolates early guided denoiser errors and subsequent trajectory amplification on this ordered pair. The two-reference route remains experimental.

To measure host arithmetic separately, each engine replayed all 40 updates with the saved positive and negative predictions held fixed. Each engine's own CFG and Euler arithmetic reproduced every saved latent boundary. Applying publisher arithmetic to the native predictions changed 10 of 265,216 final coordinates, relative L2 0.0000152. Applying the original host arithmetic to the publisher predictions changed 25, relative L2 0.0000509. These are frozen-prediction arithmetic effects.

At steps 0 and 5, the publisher and native denoisers evaluated the identical target, text and two reference latents. The positive and negative publisher predictions had cosine similarity 0.99263 and 0.99949. Their native prediction errors had cosines 0.15430 and 0.09390. In the unnormalized CFG difference, the cross term cancelled only 15.2% and 7.7% of the sum of the two weighted branch error energies.

The following replay replaced rows of the block-29 residual with their actual publisher values before running native blocks 30–59 on the H100. Each intervention used the matching polarity's own activations. All four uninterrupted native branch predictions matched the original sampler byte for byte.

| Publisher values supplied after block 29 | Guided prediction L2, step 0 | Guided prediction L2, step 5 |
|---|---:|---:|
| None | 0.02586 | 0.03161 |
| Text | 0.02659 | 0.03261 |
| Target image rows | 0.02513 | 0.02796 |
| Both reference images' rows | 0.02113 | 0.02308 |
| All image rows | 0.01923 | 0.01710 |
| Text and all image rows | 0.01762 | 0.01557 |

Replacing reference rows had the largest effect of the three individual substitutions at both steps. The native suffix still introduced guided error from exact text and image residuals. Those runs retained the native time embedding and position tables.

The publisher's CPU position-table construction matched all 1,585,152 captured image values and 51,968 active positive-prompt values. The incumbent differed by at most 1.19×10⁻⁷ on image positions and 1.91×10⁻⁶ over the 448-row text capacity. Using the exact publisher tables in the full native denoiser raised guided prediction error from 0.02586 to 0.04101 at step 0 and from 0.03161 to 0.03408 at step 5. Computing the frequencies as reciprocals of positive powers in native code gave 0.03344 and 0.02778. Neither intervention qualified for the 40-step gate.

### Edit native rotary phase and head order

A separate native first-block experiment computed the rotary table from the model’s theta, patch coordinates and H100 `sinf` and `cosf`. The two tables matched all 62,720 and 56,320 publisher F32 values. The fast CUDA intrinsics differed at 49,056 and 43,816 values. The hashes of the native square and landscape tables start with `6336d6f33aca` and `8e2b046ec7f9`.

The native packet retained the interleaved rotary tensors and wrote a separate pair of query and key tensors in publisher head-channel order for cuDNN. With matched patch-projection input and the native-generated table, both the attention context and the final first-block output matched all 1,003,520 square and 901,120 landscape values. With the original host table and corrected channel order, 117 and 701 final block values still differed. This phase and order correction was qualified on the isolated vision block. The four full requests above used the preceding packet.

Twelve warmed graph replays measured 1.076 ms for the square and 0.967 ms for the landscape block. Eager Diffusers measured 2.225 and 1.863 ms, so block latency was 51.6% and 48.1% lower. The previous native blocks took 1.034 and 0.929 ms. Replaying on the actual publisher patch features and native-generated tables measured 1.076 and 0.985 ms. Phase generation is a preparation step outside the graph.

<details>
<summary>Physical kernel latency and calibrated floor for the channel-order correction</summary>

Each pair gives measured microseconds and the modeled floor. Four Nsight graph replays recorded 42 square and 36 landscape kernel launches and one device copy per shape. The floors summed to 204.66 and 183.78 µs, or 19.0% of each measured graph time. The query/key split, rotary, channel copies and first gather took 392.85 and 377.44 µs, with floors of 64.09 and 59.32 µs. Projections and windows use the launch order shown in the preceding block table.

| Stage | 784 rows, 392×392 | 704 rows, 448×308 |
|---|---|---|
| Pre-attention RMS | 4.08/2.596 | 4.00/2.331 |
| Learned gain | 10.83/3.895 | 10.32/3.497 |
| QKV projection | 6.35/1.947, 15.52/10.101 | 6.24/1.749, 14.10/9.070 |
| QKV split, rotary, channel copies and first gather | 392.85/64.094 | 377.44/59.319 |
| 16-row window | 4.70/0.040, 4.37/0.040, 4.54/0.040, 5.63/0.053, 4.32/0.040 | — |
| Gather 32-row windows | 42.82/1.961 | — |
| 32-row windows | 5.87/0.477, 5.76/0.477, 6.05/0.477, 6.03/0.636, 5.87/0.477 | — |
| 48-row windows | — | 6.08/0.477, 5.79/0.477, 6.02/0.477, 5.87/0.636, 5.84/0.477 |
| Gather 64-row windows | 78.16/6.358 | 76.02/5.723 |
| 64-row windows | 6.03/1.431, 5.95/1.431, 6.16/1.431, 8.77/1.908, 5.94/1.431 | 6.19/1.272, 5.87/1.272, 6.21/1.272, 6.83/1.696, 5.89/1.272 |
| Copy window output | 2.21/1.908 | 2.10/1.696 |
| Restore spatial order | 41.49/5.193 | 39.62/4.663 |
| Attention output | 6.18/1.947, 8.42/3.367 | 6.24/1.749, 8.16/3.023 |
| Attention residual | 23.78/7.789 | 21.58/6.994 |
| Pre-MLP RMS | 2.88/2.596 | 2.90/2.331 |
| Learned gain before MLP | 10.98/3.895 | 10.30/3.497 |
| MLP gate projection | 6.38/1.947, 3.36/0.007, 51.76/8.996, 8.56/5.203 | 6.16/1.749, 3.38/0.007, 51.26/8.078, 8.13/4.672 |
| MLP up projection | 8.78/1.947, 3.55/0.007, 51.63/8.996, 8.18/5.203 | 8.21/1.749, 3.36/0.007, 51.12/8.078, 7.95/4.672 |
| SiLU and product | 71.39/24.280 | 64.11/21.802 |
| MLP down projection | 9.31/5.203, 3.38/0.002, 73.50/8.996, 5.90/1.947 | 9.07/4.672, 3.33/0.002, 73.18/8.078, 5.79/1.749 |
| MLP residual | 17.09/3.895 | 16.69/3.497 |

</details>

### Checkpoints and reproduction

- Edit-2511 used all 35 files from [Qwen/Qwen-Image-Edit-2511 at 6f3ccc0](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9).
- Turbo used [Qwen/Qwen-Image-2.1-Turbo at fc13ba1](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/tree/fc13ba1986fcb905854dc8de2f52eee395f49b5b).
- Klein used the [Unsloth redistribution at 6766261](https://huggingface.co/unsloth/flux-3-image-klein/tree/67662613c10c92a1364cb3da8c6f7447977c7ce9). Each of its 24 pipeline files matched the [publisher manifest at 3b767ff](https://huggingface.co/black-forest-labs/flux-3-image-klein/tree/3b767ff9b5261d71645e2ec49d87d298d955238d).

From the Nix development shell, compile the measured Edit-2511 block with the release compiler or an equivalently configured local build. `MODEL_DIR` points to the downloaded checkpoint root.

```sh
plowc --hf-dir "$MODEL_DIR" --image-size 1024x1024 --image-reference-tokens 4096 \
  --batch 1 --seq 128 --block 0 --gpu h100 --arch sm_90a --emit devblob --out model.pkt
```

For the reference measurement, use the image-reference shell with a CUDA PyTorch peer interpreter and run the following through the GPU queue after the block preflight.

```sh
python scripts/block_layer_bench.py "$MODEL_DIR/transformer" --image-tokens 128,4096,4096 \
  --batch 1 --warmup 6 --iters 24 --image-fixture "$SCRATCH/fixture" --out "$SCRATCH/reference.json"
```

For an H100 Turbo block, compile with the Turbo checkpoint, 128 text rows, 4096 reference rows and a 1024×1024 target. Add `--image-cached` for reuse. On newly emitted packets, `packet_bench model.pkt image.block forward 30 --seq` exercises the default; `forward_full_prefix` and `forward_text_ref_target` exercise exact-capacity reuse and ordered extraction, respectively. `--image-active-prefix` on the block reference harness slices the real cache to check other live row counts.

```bash
python scripts/block_layer_bench.py "$MODEL_DIR/transformer" --image-tokens 128,4096,4096 \
    --image-active-prefix 2048 --image-fixture "$SCRATCH/live" --out "$SCRATCH/live.json"
```

Omit `--block` to compile the complete Edit-2511 denoiser. Add `--image-whole-denoiser` to the reference command to capture the corresponding full-transformer inputs and output. For the small equivalence check use `--image-size 96x96 --image-reference-tokens 36 --seq 16` and `--image-tokens 16,36,36`.

Compile an Edit-2511 VAE block from the checkpoint’s VAE directory. Add `--image-vae-decoder` to select the decoder. Omit `--block` to compile the whole encoder or decoder.

```sh
plowc --hf-dir "$MODEL_DIR/vae" --image-size 1024x1024 --batch 1 --block 0 \
  --gpu h100 --arch sm_90a --emit devblob --out model.pkt
```

Run the matching Diffusers VAE measurements through the same GPU queue.

```sh
python scripts/block_layer_bench.py "$MODEL_DIR/vae" --image-vae-size 1024x1024 \
  --batch 1 --warmup 6 --iters 24 --image-fixture "$SCRATCH/vae-fixture" --out "$SCRATCH/vae.json"
```

Compile all reference-image encoder stages with the post-resize processor dimensions. Add `--block 0`, `1`, `8` or `33` to select the measured patch projection, first window block, first full-attention block or merger.

```sh
plowc --hf-dir "$MODEL_DIR/text_encoder" --image-size 392x392 --batch 1 \
  --gpu h100 --arch sm_90a --emit devblob --out vision.pkt
python scripts/block_layer_bench.py "$MODEL_DIR/text_encoder" --image-vision-size 392x392 \
  --batch 1 --warmup 6 --iters 24 --image-fixture "$SCRATCH/vision-fixture" --out "$SCRATCH/vision.json"
```

### Klein joint transformer BF16 expansion at 1024×1024

| H100 block, 4,176 rows | Device span | Modeled floor | Floor / span | Change |
|---|---:|---:|---:|---:|
| FP32 expansion output with packed SwiGLU | 2.772 ms | 2.422 ms | 87.4% | baseline |
| BF16 expansion output with packed SwiGLU | 2.714 ms | 2.372 ms | 87.4% | −58 µs |

The 4,176 × 18,432 projection uses cuBLASLt algorithm 66 with tile 209 and unsplit K on H100 SXM and cuBLASLt 13.1.1. Its kernel took 518.34 µs with BF16 output and 550.15 µs with FP32 output. Both beat the 619.81 µs estimate from the calibrated 8,192³ GEMM, so that calibration understates throughput at the served shape. The native SwiGLU kernel fell from 131.76 to 114.34 µs as its input width halved. Its BF16 HBM floor is 74.68 µs, or 65.3% of measured time. Nsight measured the full block inside the longer sequence that closes its scratch lifetimes.

All 76,972,032 expansion values matched the FP32 result rounded to BF16 on the real checkpoint operands. The 28 tensor comparisons across four execution boundaries also matched exactly. The runtime checks the original FP32 algorithm descriptor at each projection before reusing the qualified BF16 output plan. With the same decoder, resident Euler updates and packed attention outputs, the 16-step warm median fell from 1,678.71 to 1,652.88 ms over eight images per arm. Diffusers measured 1,871.68 ms, giving Plow 11.7% lower latency. The full denoiser used the BF16 expansion in 26 projections per step and fell from 88.00 to 86.74 ms. The final latents and PNG matched byte-for-byte at 1, 3 and 16 steps. The staged HTTP endpoint reproduced the incumbent PNGs at its default and at both explicit step counts tested. Warm HTTP took 1,680.81 ms at 16 steps and 256.59 ms at one step.

With the installed 80-row square bundle, five warm complete Klein images measured 1650.21 ms median against 1327.54 ms for compiled Diffusers after two publisher warmups. Both used BF16, 16 sampling steps, the raw sailboat prompt and identical packed noise. The images had relative latent L2 0.01602, RGB MAE 0.443/255 and PSNR 48.50 dB. The 20%-higher serial throughput target at this resolution is 1106.28 ms. The smaller 256×192 profile has a separate serving result.

#### Physical first joint block at 1024²

The installed 80-text-row, 4,096-image-row packet executes programs 138–154 for the first joint block. The native trace captured six three-block graph replays so subsequent writes closed the first block's temporary lifetimes. The compiled publisher trace captured eight warmed calls to `single_transformer_blocks.0`. Times below are median microseconds per physical launch. Groups include all 22 Plow kernels and all 13 compiled peer kernels. The native packet benchmark times the installed graph; the standalone peer block takes dense modulation as an input.

| Operation | Plow µs | Plow roofline floors µs | Compiled Diffusers µs |
|---|---:|---:|---:|
| Text and image adaptive LayerNorm | 107.8 | 99.6 | 41.9, 3.4 |
| Input cast and Q/K/V projections | 27.8, 103.4, 102.5, 102.8 | 24.9, 103.3, 103.3, 103.3 | 103.9, 101.3, 101.4 |
| Q/K normalization and rotary, V rounding, three Q/K/V casts | 52.6, 41.3, 52.6, 41.4, 32.8, 28.6, 26.8, 27.2 | 49.8, 33.9, 49.8, 33.9, 33.2, 24.9, 24.9, 24.9 | 62.3 |
| Joint cuDNN attention | 332.1 | 280.9 | 347.8 |
| Attention output pack, projection and rounding | 33.6, 102.5, 32.8 | 33.2, 103.3, 33.2 | 99.2 |
| MLP input cast and gate/up projection | 28.3, 520.5 | 24.9, 619.8 | 594.0 |
| SwiGLU and packing | 114.4 | 74.7 | 73.6 |
| MLP down projection | 279.3 | 309.9 | 295.6 |
| Gated residual and output streams | 136.6 | 132.8 | 2.4, 42.2 |

The first-to-last device span was 2.367 ms on Plow and 1.909 ms on compiled Diffusers. Summed native kernel time was 2.328 ms against a 2.322 ms modeled floor. The gate/up GEMM exceeded the single calibration shape's throughput. Plow spent 303.3 µs preparing Q/K/V after projection versus 62.3 µs for the peer. Feeding normalized and rotated BF16 directly to cuDNN is the largest measured opportunity in this block.

#### Weighted Q/K normalization and rotary

| First joint block, 4,176 rows × 24 heads | Block µs | Calibrated floor µs | Floor / elapsed | Change vs control |
|---|---:|---:|---:|---:|
| Installed packet and object | 2,376.8 | 2,322.2 | 97.7% | baseline |
| Fused weighted RMS and rotary | 2,275.4 | 2,222.6 | 97.7% | −101.5 µs |

The fused kernel preserves the unrounded FP32 gain multiplication used by this packet. A complete consecutive dispatch can omit two FP32 writes per head when the later projection and normalization replace both tensors before another read. The first-block query and key kernels took 49.9 and 49.0 µs, each against a 33.9 µs floor. Launches fell from 22 to 20. Six Nsight graph replays supply the device spans. Alternating 24-replay timings of the enclosing three blocks were 7.887 / 7.730 / 7.724 / 7.881 ms.

Five warm, same-noise, 16-step images per arm took 1,659.0 and 1,623.0 ms median. All final latents and PNG bytes matched across arms. The matched compiled Diffusers median was 1,327.5 ms, giving a 1,106.3 ms budget for 20% higher throughput.

#### Feeding cuDNN directly from the Q, K and V producers

| First joint block, 4,176 rows × 24 heads | Block µs | Calibrated floor µs | Floor / elapsed | Change vs control |
|---|---:|---:|---:|---:|
| Installed production object | 2,365.0 | 2,322.2 | 98.2% | baseline |
| Direct BF16 attention inputs | 2,209.8 | 2,172.8 | 98.3% | −155.2 µs |

Q and K write the cuDNN BF16 buffers during rotary. V writes its buffer during rounding. The runtime checks the tensor addresses, sizes, intervening accesses and capture order before selecting this path. Nine observable tensors matched across four early-return boundaries. The full 16-step latents and PNG matched the production packet byte-for-byte. The five warm complete-image medians were 1,653.2 and 1,594.8 ms, versus 1,327.5 ms with compiled Diffusers.

| First joint block in dispatch order | Direct Q/K/V µs | Final installed µs | Final modeled floor µs | Floor / final time |
|---|---:|---:|---:|---:|
| Adaptive LayerNorm | 108.1 | 75.3 | 66.4 | 88.2% |
| Pack projection input | 28.6 | 25.4 | 24.9 | 97.9% |
| Query projection | 103.1 | 102.7 | 103.3 | 100.6% |
| Query RMS, rotary and BF16 pack | 54.2 | 54.7 | 42.2 | 77.1% |
| Key projection | 102.7 | 102.0 | 103.3 | 101.3% |
| Key RMS, rotary and BF16 pack | 54.3 | 54.2 | 42.2 | 77.8% |
| Value projection | 102.3 | 102.1 | 103.3 | 101.1% |
| Value rounding and BF16 pack | 42.6 | 42.6 | 41.5 | 97.3% |
| cuDNN attention | 332.2 | 331.3 | 280.9 | 84.8% |
| Pack attention output | 33.4 | 34.1 | 33.2 | 97.2% |
| Attention output projection | 103.6 | 102.3 | 103.3 | 101.0% |
| Round output | 32.7 | 32.6 | 33.2 | 101.8% |
| Pack MLP input | 28.8 | 28.2 | 24.9 | 88.3% |
| Gate and up projection | 520.4 | 518.9 | 619.8 | 119.4% |
| SwiGLU and pack | 114.3 | 114.2 | 74.7 | 65.4% |
| Down projection | 280.1 | 276.8 | 309.9 | 111.9% |
| Gated residual | 136.2 | 84.8 | 83.0 | 97.9% |

The H100 calibration measured 3,092.1 GB/s HBM and 763 BF16 TFLOP/s. The two large MLP GEMMs exceed the throughput of the calibration GEMM. Q/K/V preparation fell from 303.3 µs in the earlier signed trace to 151.1 µs. Compiled Diffusers took 62.3 µs for that work and 1,909.4 µs for its complete first block.

#### Materializing only the final joint block output

| First joint block, 4,176 rows × 24 heads | Block µs | Calibrated floor µs | Floor / elapsed | Change vs control |
|---|---:|---:|---:|---:|
| Direct BF16 Q/K/V inputs | 2,209.9 | 2,172.8 | 98.3% | baseline |
| Omit overwritten normalization and residual outputs | 2,115.2 | 2,089.8 | 98.8% | −94.7 µs |

| Affected kernel | Control µs | Control floor µs | Candidate µs | Candidate floor µs |
|---|---:|---:|---:|---:|
| Adaptive LayerNorm | 108.5 | 99.6 | 75.3 | 66.4 |
| Gated residual and rounding | 136.6 | 132.8 | 84.8 | 83.0 |

The LayerNorm omits two FP32 writes, and the residual omits three. Each route verifies that the selected program sequence reaches a later complete overwrite before a read. The complete 17-launch table above includes both implementations. In the final trace, the kernels occupied 2,082.4 µs of the 2,115.2 µs span. At four partial return boundaries, all 15 requested tensors were byte-identical to the direct Q/K/V control, including intermediates from both changed kernels.

Five warm 16-step images per arm took 1,598.4 and 1,563.9 ms median. Final FP32 latents and PNG bytes matched. The compiled 1,327.5 ms peer still leads by 17.8% in serial throughput. Plow needs another 457.6 ms per image to reach 20% higher throughput than the peer.

A fresh complete-pipeline comparison ran both implementations in the same H100 lease with the same saved initial noise, 80 text rows and all 16 steps. Five warm runs per worker measured 1,558.76 ms on Plow and 1,328.11 ms on compiled Diffusers. Final relative latent L2 was 0.01602, RGB MAE was 0.443/255 and PSNR was 48.50 dB. This pair puts the 20% throughput target at 1,106.75 ms and the remaining gap at 452.01 ms.

#### First joint block with E4M3 projections

This H100 experiment used the first 4,176-row joint block from the 1024² sailboat trajectory in the publisher implementation. Each weight row had a static scale. Each activation row took a dynamic scale and a BF16-to-E4M3 conversion. The attention and residual paths stayed BF16. Each cell gives the isolated operation's median time / calibrated minimum in µs. The calibration uses 763 BF16 TFLOP/s, 1,384.2 FP8 TFLOP/s and 3,092.1 GB/s. An isolated GEMM can exceed the calibrated sustained throughput.

| Projection | BF16 GEMM | Activation conversion | E4M3 GEMM | Conversion and GEMM together | Projection relative L2 |
|---|---:|---:|---:|---:|---:|
| Query | 103.8 / 103.3 | 14.1 / 12.5 | 73.5 / 56.9 | 88.4 | 0.0176 |
| Key | 104.0 / 103.3 | 14.5 / 12.5 | 74.4 / 56.9 | 87.4 | 0.0188 |
| Value | 104.4 / 103.3 | 14.5 / 12.5 | 74.8 / 56.9 | 89.6 | 0.0239 |
| Attention output | 103.1 / 103.3 | 14.3 / 12.5 | 73.9 / 56.9 | 87.0 | 0.0239 |
| MLP gate and up | 595.2 / 619.8 | 14.4 / 12.5 | 404.6 / 341.7 | 426.6 | 0.0264 |
| MLP down | 290.8 / 309.9 | 43.2 / 37.3 | 201.2 / 170.8 | 237.7 | 0.0242 |

Compiled BF16 took 1,837.3 µs on this input. Converting the two MLP projections gave 1,610.4 µs (+14.1% throughput, block relative L2 0.000904). Converting all six gave 1,539.4 µs (+19.4%, relative L2 0.001647). The six-projection result missed the 1,531.1 µs target for 20% higher block throughput. These timings measure a precision change in compiled Diffusers. The installed Plow profile uses BF16. Plow already binds cuBLASLt outer-vector scaling in its language projection backend via `Lt::fp8_plan`. A native image implementation can reuse this binding with one weight scale per output channel, one activation scale per input row, and a BF16 destination. It would also need to preserve each scale buffer through CUDA graph replay. The six-projection measurements above use PyTorch's scaled matrix multiply. [cuBLASLt FP8 outer-vector scaling](https://docs.nvidia.com/cuda/archive/13.1.2/cublas/index.html#outer-vector-scaling-for-fp8-data-types)

The complete 16-step 1024² test prepacked all 168 projection weights across the 28 joint blocks and kept the other stages in BF16. With the same initial noise and raw sailboat prompt, five warmed compiled runs took 1,133.03 ms versus 1,328.11 ms for compiled BF16 (+17.2% throughput). RGB MAE was 1.852/255 and PSNR was 34.22 dB. Final latent relative L2 was 0.08702 against the 0.06 limit. This candidate missed both the 1,106.75 ms performance budget and the latent gate, so the installed profile retains BF16.

### Klein VAE attention at 1024×1024

The decoder mid-block uses 16,384 spatial positions and one 512-wide attention head. With identical weights and packet instructions on H100, the original row max and row sum each took about 2.4 ms per 256-query tile. Plow now fuses score scaling, max subtraction, exponentiation, summation and BF16 normalization into one kernel per tile. Across 64 tiles the traced median was 13.47 µs per kernel against a 10.85 µs calibrated HBM floor (80.6%). The full block measured 341.19 ms with portable operations and 34.95 ms with fusion in alternating runs. Diffusers BF16 measured 5.42 ms. The remaining matrix multiplications dominate Plow's 34.95 ms.

All 8,388,608 block output values matched the portable path byte-for-byte on the checkpoint fixture. The probability matrices, maxima and sums of the first and last tile also matched exactly. Against Diffusers the block output had relative L2 error 0.001893 and cosine similarity 0.9999982.

With the same fused transformer, seven cuDNN convolutions and 29 spatial normalization programs, the complete Klein VAE fell from 591.34 to 289.32 ms. Six warm 16-step images per arm gave medians of 2557.07 and 2250.57 ms, respectively, with identical PNGs and final latents. The matched Diffusers pipeline took 1867.59 ms.

A warmed Nsight trace of the same 16-step request measured 1,898.0 ms inside the denoiser graphs, 29.2 ms in the language graph and 292.6 ms in the decoder graph. The 15 gaps between denoiser replays totaled 14.88 ms. Between the first and last graph, 22 host-to-device transfers moved 44.41 MB in 3.25 ms and 17 device-to-host transfers moved 40.11 MB in 4.48 ms.

The installed 1024×1024 HTTP endpoint returned matching PNG bytes for default and explicit 16 steps and reproduced the prior one-step PNG. Three warm explicit requests took 2279.49 ms median, including PNG encoding and the loopback response.

The 1024×1024 text-only Turbo packet uses separate ordered program sequences for prefix extraction and cached reuse. Both can keep a SwiGLU output packed when the selected branch reaches the projection and SwiGLU that fully replace its scratch. In the cached block, the kernel fell from 374.62 to 172.64 µs against a 162.77 µs floor. In the extraction block it fell from 376.30 to 173.17 µs against a 163.45 µs floor. Both shorter return boundaries retained their FP32 outputs. The expanded activation and the SwiGLU result matched the control on both branches at both return boundaries.

On an eight-step 1024×1024 Turbo request with the 829.84 ms decoder, a warmed Nsight trace measured 8.51 ms across the ten gaps between GPU graphs. The language graph took 32.61 ms, prefix extraction took 149.35 ms and the seven cached denoiser graphs took 145.23–159.76 ms each. Host-to-device copies took 0.70 ms for 9.74 MB and device-to-host copies took 0.88 ms for 8.67 MB.


### Turbo cached block physical kernels at 1024×1024

With 4,096 image tokens and 17 cached text tokens, block 0 of the production packet took 3.663 ms from its first kernel start to its last kernel end. The trace retained its two successor blocks to activate the same packed-only SwiGLU path as a full denoising step. Inter-kernel gaps within block 0 accounted for 80.78 µs. The matched BF16 Diffusers block took 4.530 ms.

Each timing below is the median of six CUDA graph replays on H100 SXM. Each entry in a row corresponds to one physical kernel, in the indicated order. Each cuBLASLt projection and cuDNN attention call launched one kernel. Floors use the measured 3,092.1 GB/s HBM and 763.0 TFLOP/s BF16 ceilings. The 3.704 ms sum of modeled floors exceeds the 3.663 ms span because the projection shapes sustain more throughput than the 8,192³ calibration GEMM.

| Physical kernel in packet order | Program | Measured µs | Modeled floor µs |
|---|---:|---:|---:|
| Adaptive layer normalization | 4 | 76.50 | 65.11 |
| BF16 input pack, Q projection | 5 | 34.21, 163.06 | 32.55, 180.13 |
| Q head normalization, Q rotary | 6, 7 | 66.30, 53.38 | 65.11, 44.08 |
| K projection, K head normalization, K rotary | 8, 9, 10 | 162.78, 66.29, 53.55 | 180.13, 65.11, 44.08 |
| V projection, BF16 rounding | 11, 12 | 163.22, 39.79 | 180.13, 43.41 |
| Q cast, packed K/V join, cuDNN attention, attention output pack | 18 | 35.10, 113.04, 440.72, 44.34 | 32.55, 108.97, 361.75, 43.41 |
| Output projection, gated normalization | 20, 21 | 163.47, 157.89 | 180.13, 151.92 |
| BF16 input pack, MLP expansion | 22 | 35.55, 982.71 | 32.55, 1,080.78 |
| Packed-only SwiGLU, MLP output projection, gated residual | 23, 24, 25 | 168.61, 450.45, 110.64 | 162.77, 540.39, 108.52 |

The largest positive gap was rectangular cuDNN attention at 78.97 µs. On the standalone cached block, which materializes its terminal SwiGLU output, the current plan took 3.822 ms. Heuristic modes A and B each returned two configurations. Their first configurations took 3.822 and 3.819 ms, and their second configurations took 4.258 and 4.260 ms. All four fallback configurations failed to finalize for this graph. The production route keeps mode A, configuration zero.

With device-resident Euler updates and the 37-convolution, four-upsampler decoder, the eight-step pipeline took 1,412.10 ms with the separate K/V operations and 1,400.33 ms with the fused K/V join (six warm samples per arm). The final latents and PNG matched byte-for-byte. Matched Diffusers took 1,413.19 ms.

#### Fused Q/K normalization and rotary embedding

The production BF16 packet fuses each Q/K normalization and rotary pair while preserving both observable outputs. Block 0 took 3.598 ms across 19 physical launches, including 65.2 µs of launch gaps. Its summed calibrated floor was 3.660 ms (101.7% of measured time). Several GEMMs exceeded the calibrated reference throughput. The matched Diffusers block took 4.530 ms eager and 3.389 ms with `torch.compile` (3.516 ms p95). Plow reduced eager latency by 20.6% and took 6.2% longer than compiled Diffusers. A 20% throughput increase against the compiled control requires 2.824 ms per block.

| Matched work in block 0 | Plow physical kernels (µs) | Plow physical floors (µs) | Compiled Diffusers physical kernels (µs) |
|---|---|---|---|
| Input gated normalization | 77.2 | 65.1 | 33.1 |
| Q input pack and projection | 33.5, 162.6 | 32.6, 180.1 | 176.4 |
| Q normalization and rotary embedding | 99.2 | 87.5 | 30.9, 50.6 |
| K projection, normalization and rotary embedding | 162.5, 98.9 | 180.1, 87.5 | 173.7, 30.9, 51.0 |
| V projection and rounding | 162.6, 39.9 | 180.1, 43.4 | 173.7 |
| Q/K/V layout and attention | 35.1, 112.6, 439.1, 44.4 | 32.6, 109.0, 361.8, 43.4 | 30.4, 34.1, 32.1, 460.6 |
| Output projection and gated normalization | 162.7, 157.1 | 180.1, 151.9 | 168.8, 46.2 |
| MLP input and gate/up projections | 35.6, 980.2 | 32.6, 1,080.8 | 523.4, 528.1 |
| SwiGLU | 168.1 | 162.8 | 93.6 |
| MLP output and gated residual | 448.9, 110.7 | 540.4, 108.5 | 513.6, 30.3 |

Each comma-separated entry represents one physical launch. The compiled trace contains eight 19-launch replays at 4,096 target rows and 17 cached text rows, batch one, BF16 on H100 SXM. cuDNN attention had the largest positive Plow kernel-to-floor gap (77.3 µs). The largest measured difference from compiled Diffusers was the second gated normalization (110.9 µs). Reducing FP32 activation traffic at the normalization, SwiGLU and residual boundaries would address three peer gaps totaling 265.7 µs. The signed eight-step image fixture fell from 1275.93 to 1262.94 ms across ten warm samples per arm. The final latent and RGBA PNG were byte-identical.

The installed 1024×1024 profile then passed 26 standard HTTP requests across the two cubins on the same release executable. Four warm responses per setting took 1296.70 ms at default steps, 1297.75 ms at explicit eight steps and 332.39 ms at one step (medians). The previous cubin took 1321.79, 1320.72 and 346.27 ms respectively. Both arms produced identical PNG bytes per setting. Seed 42 returned SHA-256 `c7127a99425305866358f619539a5204c3ad0c98dd649cd69c3d8a803c1d3c3f` for default and eight steps, and `05ebe89be41c8f2783f38eb7dc784119cd6a9eaa5971c68e35127750e3b1589e` for one step. The endpoint advertised steps 1–150 and batch one. The installed cached cubin SHA-256 is `c1c2b82fe797e4ab5d8b04a25af61e8d4a0bbcc1218ba5579aae78cf39ead25d`. The serving executable SHA-256 is `412164b4a95bd1971a79b3c7008298165b0db72e71813152bfcc136f6fd8fad3`.

For the 4096×24576×4096 gate/up projection, a BF16 cuBLASLt output can feed the packed SwiGLU directly. On the real block-0 activation, tile 248 of algorithm 66 returned the same 100,663,296 BF16 values as rounding its FP32 output. Plow selects the same unsplit reduction, H100 device and cuBLASLt 13.1.1 descriptor, and requires the packed-only consumer and overwrite proof. The plan cache uses the full GEMM shape.

| Cached block-0 MLP operation | FP32 handoff µs | BF16 handoff µs | BF16 path floor µs |
|---|---:|---:|---:|
| Input cast | 35.6 | 35.5 | 32.6 |
| Gate and up projection | 980.9 | 911.0 | 1080.8 |
| SwiGLU to packed input | 168.6 | 148.7 | 97.7 |
| Down projection | 449.5 | 448.9 | 540.4 |

The first block in a three-block trace used 3534.4 versus 3444.2 µs of kernel time across the two paths. The three-block ABBA window retains wide outputs in its last two blocks. The complete eight-step image improved from 1265.81 to 1252.53 ms median across ten warm images per arm. Final latents and RGBA PNG bytes matched exactly. The installed control already used fused RMS/rotary.

The BF16 projection handoff also returned 13 successful HTTP PNGs with the incumbent hashes. Four warm responses per setting had medians of 1279.79 ms at default steps, 1279.44 ms at explicit eight steps and 332.40 ms at one step.

#### Shared projection weights across Turbo denoisers

The 1024×1024 Turbo extract and cached denoisers share 198 private CUDA projection weights (14,163,116,032 bytes). Both packets use the same device and backend. The loader compares the actual initializer bytes while uploading the first packet. Every program in both packets must use the shared handle solely as a dense GEMM weight, and every pipeline binding must exclude it. Each runtime holds an owner until its device views retire.

| H100 SXM, standard 1024×1024 PNG endpoint | Separate weights | Shared weights |
|---|---:|---:|
| Peak device memory (MiB, both starts) | 72,800 | 59,292 |
| Peak process PSS (MiB, two starts) | 758, 760 | 756, 756 |
| Warm default and explicit eight-step response, median (ms, 16 per arm) | 1298.66 | 1304.48 |
| Warm one-step response, median (ms, 8 per arm) | 331.95 | 337.40 |
| First request in fresh servers after pre-reading all four packet files, seconds | 13.42, 14.49 | 13.67, 12.86 |

Device residency fell by 13,508 MiB (18.6%). The warm eight-step difference was +0.45%. All 52 requests in the alternating A/B/B/A comparison produced the same PNG bytes per seed and step setting. Four further fresh-server requests reproduced those bytes with controlled filesystem cache state. A separate device test verified that unequal initializers, declared pipeline tensors and writable buffers retained independent addresses. It checked both destruction orders and the public standalone and streamed packet interfaces.

### Turbo compact timestep modulation at 1024×1024

| Cached transformer block 0, batch one | Dense | Compact | Compact modeled floor | Floor / compact |
|---|---:|---:|---:|---:|
| Full physical block, 19 kernel launches | 3.503 ms | 3.428 ms | 3.508 ms | 102.3% |
| Attention input normalization and scale | 77.38 µs | 58.59 µs | 43.41 µs | 74.1% |
| Gated attention residual, normalization and MLP scale | 156.80 µs | 116.96 µs | 108.53 µs | 92.8% |
| Gated MLP residual | 110.90 µs | 89.70 µs | 86.82 µs | 96.8% |

Across six interior graph replays, the signed production block improved by 2.13%. Calibration on the H100 measured 3,092.1 GB/s HBM bandwidth and 763 BF16 TFLOP/s. The projection kernels here delivered up to 20% more throughput than the calibration GEMM, so the sum of the modeled floors exceeds wall time. The largest positive gap was cuDNN attention at 439.1 µs against a 361.8 µs model. The matched compiled Diffusers cached block measured 3.389 ms.

| Installed compact path, in launch order | Measured µs | Modeled floor µs |
|---|---:|---:|
| Attention input normalization and scale | 58.6 | 43.4 |
| Input BF16 pack | 35.6 | 32.6 |
| Q projection | 162.8 | 180.1 |
| Q RMS and rotary | 99.4 | 87.5 |
| K projection | 162.2 | 180.1 |
| K RMS and rotary | 99.2 | 87.5 |
| V projection | 163.1 | 180.1 |
| V rounding | 39.8 | 43.4 |
| Q cast | 35.1 | 32.6 |
| K/V join and cast | 113.0 | 109.0 |
| Joint attention | 439.1 | 361.8 |
| Output pack for projection | 43.9 | 43.4 |
| Attention output projection | 163.6 | 180.1 |
| Gated residual and MLP normalization | 117.0 | 108.5 |
| MLP input BF16 pack | 36.1 | 32.6 |
| MLP gate/up projection | 910.9 | 1,080.8 |
| Split SwiGLU and BF16 output pack | 148.6 | 97.7 |
| MLP down projection | 449.2 | 540.4 |
| Gated MLP residual | 89.7 | 86.8 |

Each of the four timestep modulation vectors contained 4,096 FP32 features. Every one of the 4,096 cached image rows used the same four vectors in a single request. The compiled reuse packet stores 16 KiB per vector, down from 64 MiB. The two-request fixture had distinct vectors for each request. Prefix extraction also had a separate 17-row conditioning group. Both keep the existing representation. Ten observed activation tensors matched byte-for-byte through the first block. Changing one row in the public standalone block's dense input changed only that output row, identically on the old and new runtimes.

| 1024×1024 eight-step run, one request, 17 retained text rows | Warm median |
|---|---:|
| Installed dense packet | 1,251.25 ms |
| Signed compact packet | 1,219.70 ms |
| Diffusers BF16, repeated transformer blocks compiled with TorchInductor | 1,132.05 ms |
| Diffusers BF16, eager | 1,413.19 ms |

The two native arms ran in ABBA order with five warm images per arm. All final 262,144 FP32 latents and the RGBA PNG matched byte-for-byte, including a replay of the new packet on an older cubin. The compiled peer used the same prompt, eight publisher sigmas and initial FP32 noise, with three warmups and six timed images. Against the compiled output, latent relative L2 was 0.04701, RGB MAE was 2.506/255, alpha MAE was 0.050/255 and RGBA PSNR was 32.56 dB. Compact modulation reduced native latency by 2.52%. Native throughput was 15.86% above eager and 7.19% below compiled. A 20% lead over compiled requires a full-pipeline median of 943.37 ms or less.

The standard image endpoint returned HTTP 200 for all 26 cold and warm requests across the two signed profiles. For the same seed, the PNG hashes matched the previously verified outputs throughout. The four warm default requests per arm took 1,273.99 ms median with dense modulation and 1,247.74 ms with compact modulation. Explicit eight-step requests took 1,273.60 and 1,245.87 ms. Explicit one-step requests used prefix extraction alone and took 330.83 and 330.91 ms. The direct eight-step fixture took 1,439.32 ms in one warm replay of the compact packet with the new runtime and an older cubin, which executes the generic operators. The HTTP response receipts are in campaign scratch under `compact-modulation-1024/http/`.

### Turbo rectangular transformer and reference-image blocks

At 1,152×768 and 64 retained text rows, the cached first transformer block took 3.209 ms with cuDNN attention and 13.093 ms with the original native attention. Its Diffusers BF16 peer took 3.726 ms. Prefix extraction took 3.593 ms with segmented exact-capacity attention, 15.270 ms with the original attention and 3.867 ms in Diffusers. The exact-capacity outputs had relative L2 errors of 0.00272 and 0.00281 against Diffusers. These measurements use 3,456 target rows in both orientations.

The two 64-row profiles passed eight-step latent and RGBA comparisons from identical noise. Warm times include language encoding, prefix extraction, seven cached denoiser steps and VAE decode. Each profile also passed HTTP requests with one step, the eight-step default and explicit eight steps. The default and explicit eight-step PNGs matched exactly at seed 42. A 65-row prompt returned HTTP 400.

| Target | Plow warm ms | Diffusers warm ms | Latent relative L2 | RGBA PSNR | Alpha MAE / 255 |
|---|---:|---:|---:|---:|---:|
| 1,152×768 | 1,117.8 | 1,233.9 | 0.02039 | 40.72 dB | 0.047 |
| 768×1,152 | 1,123.2 | 1,249.7 | 0.03645 | 36.00 dB | 0.063 |

The signed rectangular VAE decoder reduced full generation time from 1,915.6 ms to 1,817.7 ms in landscape and from 1,920.7 ms to 1,811.9 ms in portrait. Routing the rest of the VAE pyramid through the native rectangular path brought the figures to 1,117.8 and 1,123.2 ms. Both installed profiles passed the same HTTP step and prompt-capacity checks. The combined release resolved all nine installed profiles.

A two-image cached block with per-image cuDNN calls took 6.610 ms. Two optimized singleton calls took 6.427 ms. The two outputs matched their individual singleton replays bit-for-bit. Relative L2 against each Diffusers sample was 0.00252 and 0.00246. Per-image dense masked native attention also preserved both lanes, at 25.240 ms. The serving profile keeps batch one.

At the installed 1,024×1,024 target with 17 live text rows, the two-image cached block took 7.857 ms. Two optimized singletons took 7.656 ms. Both batch outputs matched their independent singleton outputs bit-for-bit, with relative L2 errors of 0.00264 and 0.00236 against Diffusers. Diffusers processed the two-image block in 8.732 ms. The per-image cuDNN candidate delivered 0.974× singleton throughput on this block, below the 1.25× gate for full-pipeline qualification.

A separate Torch SDPA timing at 4,096 target rows measured how distinct live prefix lengths affect the attention call. With both prefixes at 17 rows, batched cuDNN took 0.974 ms and the two compacted singleton calls took 1.126 ms. At 17 and 8 rows, masked batched cuDNN took 2.547 ms compared with 1.145 ms for two singletons. Its output had relative L2 0.0030 against independent Flash singleton outputs. Torch Flash SDPA rejected the explicit per-sample mask. These isolated timings exclude transformer projections and packet launches.

With a real 256×256 RGBA conditioning image, the first Qwen3-VL visual block took 0.542 ms using native GEMMs and 0.401 ms with four cuBLASLt projections. Transformers SDPA took 0.762 ms. The two native paths had relative L2 errors of 0.001852 and 0.001845 against the same 256×1,152 publisher activation. The isolated cuBLASLt block reached 12.9% of its scheduled roof. The full native visual tower's three DeepStack mergers and final image merger had cosine similarities of 0.99982, 0.99902, 0.99792 and 0.99572 against the captured publisher outputs. The separate RGBA VAE encoder's normalized reference latents had cosine 0.99966.

At 2,048×2,048 with 17 text rows, cached transformer block 0 completed 25 warmed CUDA graph replays at 19.810 ms. The scheduled operation floors summed to 19.917 ms. Sampled process memory peaked at 15,192 MiB on the 81,559 MiB H100. The measurement covers one block. Full generation and a matched Diffusers comparison remain unmeasured at this geometry.

### Turbo single-reference editing qualification

A 256×256 RGBA sailboat, positive prompt “Paint the sail red.”, negative prompt “blurry”, CFG 2, seed zero and eight publisher steps were used throughout. The gold-input denoiser reproduced the complete Diffusers trajectory exactly in the publisher replay. Native first-step predictions had relative L2 errors of 0.00948 and 0.00690 for the positive and negative passes. With publisher K/V tensors, the first native cache-reuse errors were 0.00508 and 0.00501. The native row permutation and causal visibility matched for every active query. Maximum active rotary error was 1.2×10⁻⁷.

| Language embeddings | Source VAE latents | Final latent relative L2 | Alpha MAE / 255 | RGBA PSNR |
|---|---|---:|---:|---:|
| Native | Native | 0.15577 | 16.94 | 17.64 dB |
| Publisher | Native | 0.10061 | 49.37 | 18.66 dB |
| Native | Publisher | 0.25602 | 23.66 | 13.97 dB |
| Publisher | Publisher | 0.01354 | 2.00 | 42.92 dB |

The native reference-editing profile missed its acceptance gates of latent relative L2 ≤0.06, mean RGBA error ≤3.5/255, alpha error ≤3/255 and PSNR ≥30 dB. It remains outside the installed catalog. The source VAE consumed the same 262,144 BF16 input values as Diffusers. Changing its convolution epilogue to round before adding bias reduced source latent error from 0.02616 to 0.01350. On the complete native image, that candidate produced latent error 0.23981 and alpha error 40.18/255.

### Turbo reference count and quality gates

The table compares native raw packed latents and decoded RGBA pixels against Diffusers using identical input noise, checkpoint, prompt, spatial shape, CFG and steps for each row. Errors in RGBA and alpha use the 0–255 scale. A pass requires finite latents, relative L2 ≤0.06, mean RGBA error ≤3.5, alpha error ≤3 and PSNR ≥30 dB. The CFG 2 rows at 1024² and both rectangular sizes use the installed compact-attention release. The installed catalog HTTP replay completed requests at all four zero-reference shapes.

| Target | Sources | Fixture | Steps | Latent relative L2 | Mean RGBA error | Alpha error | PSNR dB | Result |
|---|---:|---|---:|---:|---:|---:|---:|---|
| 192² | 0 | Sailboat, seed 0, CFG 1 | 8 | 0.05397 | 2.304 | 0.110 | 34.15 | Pass |
| 192² | 0 | Alpine lake, seed 44, CFG 1 | 8 | 0.01828 | 1.006 | 0.083 | 40.73 | Pass |
| 192² | 0 | Sailboat, negative prompt, CFG 2 | 3 | 0.02149 | 1.107 | 0.388 | 42.42 | Pass |
| 1024² | 0 | Sailboat, CFG 1 | 8 | 0.04161 | 1.586 | 0.050 | 33.51 | Pass |
| 1024² | 0 | Sailboat, negative prompt, CFG 2 | 8 | 0.03931 | 3.233 | 0.268 | 34.38 | Pass |
| 1152×768 | 0 | 64-row profile, CFG 1 | 8 | 0.02039 | 0.886 | 0.047 | 40.72 | Pass |
| 1152×768 | 0 | 17 active positive rows, CFG 2 | 8 | 0.02649 | 1.230 | 0.012 | 38.25 | Pass |
| 1152×768 | 0 | 64 active positive rows, CFG 2 | 8 | 0.01923 | 1.554 | 0.047 | 37.85 | Pass |
| 768×1152 | 0 | 64-row profile, CFG 1 | 8 | 0.03645 | 1.584 | 0.063 | 36.00 | Pass |
| 768×1152 | 0 | 17 active positive rows, CFG 2 | 8 | 0.02992 | 1.270 | 0.020 | 34.72 | Pass |
| 768×1152 | 0 | 64 active positive rows, CFG 2 | 8 | 0.02325 | 1.463 | 0.048 | 35.47 | Pass |
| 256² | 1 | Paint the sail red, CFG 2 | 8 | 0.15577 | 15.226 | 16.939 | 17.64 | Fail, staged |
| 256² | 2 | Place both sailboats side by side, forward and reverse order, CFG 2 | 8 | — | — | — | — | Publisher fixtures only |
| — | 3–4 | Fixed counts supported in the bundle format | — | — | — | — | — | Native qualification pending |

The single-source replay used the language packet with RMS normalization and the native reference vision, VAE, extraction and cache-reuse packets. The two-source publisher fixtures each have 512 reference latent rows and 28 positive or 22 negative lexical rows. Reversing the sources with the same noise, prompt and guidance changed the final publisher latent by relative L2 0.86833 (forward norm as denominator) and the mean alpha by an absolute error of 149.23/255. Each source order needs its own native comparison.

#### Compiled reference with one and two ordered RGBA images

The H100 publisher ran its stock regional-compiled BF16 transformer, BF16 text encoder and BF16 VAE at 256², eight steps, CFG 2 with KV caching. The compiled and eager comparators used identical raw references, prompt pair, initial noise and sigmas. The two-source inputs have 512 reference latent rows and 28/22 active lexical rows. Both orders reproduced the eager source latents and positive/negative lexical embeddings byte-for-byte before entering the transformer.

| Compiled Diffusers vs eager Diffusers | Warm compiled ms | Latent relative L2 | Mean RGBA error | Alpha error | PSNR dB |
|---|---:|---:|---:|---:|---:|
| Both references, forward | 573.19 | 0.07167 | 3.592 | 6.941 | 30.73 |
| Both references, reverse | 540.10 | 0.01154 | 0.208 | 0.274 | 46.76 |
| First reference alone | 519.08 | 0.01306 | 1.293 | 2.213 | 42.42 |
| Second reference alone | 488.26 | 0.02130 | 1.931 | 1.692 | 39.49 |

The native single-source route also exercised both reference images independently with the same instruction, noise and sample schedule. Only the 97-row language packet varied. The original first-source control reproduced the earlier native output bytes. Each timing is the median of three warm requests, after the model's first request.

| Single native reference vs compiled | Warm native ms | Latent relative L2 | Mean RGBA error | Alpha error | PSNR dB |
|---|---:|---:|---:|---:|---:|
| First, RMS control | 491.01 | 0.15630 | 15.684 | 18.740 | 17.68 |
| First, pre-normalization language output | 489.78 | 0.26619 | 25.326 | 42.501 | 14.29 |
| Second, RMS control | 491.63 | 0.02446 | 2.925 | 2.628 | 35.73 |
| Second, pre-normalization language output | 490.28 | 0.02202 | 2.614 | 2.418 | 36.64 |

Both native language configurations passed the second fixture against both compiled and eager Diffusers and failed the first fixture against both peers. The single-reference profile still requires a correction that passes both sources. The forward two-reference publisher result itself crosses the strict latent and alpha limits when regional compilation is enabled. Each native two-source result needs its own comparison to both publisher modes. The 170-row language packet for that geometry passed 541/541 strict program checks and independent replay.

The native 170-row language packet also ran both guidance branches with the actual two-source features in each order. Substituting publisher vision supplied both pooled features and all three DeepStack tensors. Each comparison uses every 4,096-channel coordinate from the publisher’s transformer input, split into 128 visual rows and 28 positive or 22 negative lexical rows.

| Source order and vision input to native language | Visual relative L2, both branches | Positive lexical relative L2 | Negative lexical relative L2 |
|---|---:|---:|---:|
| Forward, native vision | 0.34345 | 0.08357 | 0.04550 |
| Forward, publisher vision | 0.04027 | 0.03949 | 0.03957 |
| Reverse, native vision | 0.35444 | 0.07308 | 0.04564 |
| Reverse, publisher vision | 0.12621 | 0.04488 | 0.04251 |

Publisher vision reduced the positive lexical error on both orders. The remaining reverse visual error with identical vision features requires an independent language comparison. Full-image consequences need a trajectory replay because the transformer selects lexical rows for its text stream.

### Turbo reference vision patch precision on H100

On the two real 256² sources, the publisher Qwen3-VL encoder emitted the same per-source pixels, three DeepStack outputs and final pooled features in either order. Its patch layer consumes 256 rows of 1,536 BF16 values and emits 1,152 channels. The two opt-in compiler modes use the publisher’s FP32 calculation `(index * 47) / 15` for each axis before bilinear interpolation. The default pre-divides the scale. The split-bias mode also rounds the projection to BF16 before adding the BF16 bias, then rounds the biased result before adding the learned position.

| Source | Vision patch arithmetic | Unequal positions / 294,912 | Unequal biased patch values / 294,912 | Unequal first transformer inputs / 294,912 | First block output relative L2 | Final pooled vision relative L2 |
|---|---|---:|---:|---:|---:|---:|
| A | Default | 366 | 62,473 | 45,838 | 0.003717 | 0.09250 |
| A | Publisher positions | 0 | 62,473 | 45,713 | 0.003712 | 0.07523 |
| A | Publisher positions and split bias | 0 | 10 | 9 | 0.001871 | 0.16633 |
| B | Default | 366 | 63,977 | 46,667 | 0.003515 | 0.09104 |
| B | Publisher positions | 0 | 63,977 | 46,546 | 0.003512 | 0.12492 |
| B | Publisher positions and split bias | 0 | 7 | 5 | 0.001685 | 0.06400 |

With the exact publisher input to the first transformer block, the native first LayerNorm, QKV projection and complete block had relative L2 errors of 0.0000021, 0.0000558 and 0.001852 on A, and 0.0000011, 0.0000580 and 0.001675 on B. Split bias reduced all six DeepStack feature errors, while the pooled merger response depended on the source. The independent source VAE produced relative L2 errors of 0.02616 and 0.01718 on the 16,384 conditioning latent values of A and B in both orders.

| Patch program operation | Default µs | Split bias µs | HBM/compute floor µs, default / split |
|---|---:|---:|---:|
| BF16 tensor-core projection, FP32 accumulation | 24.48 | 24.10 | 2.036 / 2.035 |
| Broadcast row bias and BF16 rounding | Included above | 3.78 | — / 0.764 |
| Position addition and BF16 rounding | 3.81 | 2.65 | 1.145 / 1.145 |
| Zero-instruction dispatch | 8.86 | 11.10 | — |
| Complete cap sweep | 37.15 | 41.63 | 3.181 / 3.944 |

The 51-replay instruction-cap sweep uses the calibrated 3,092.1 GB/s and 763 BF16 TFLOP/s. The projection has 905,969,664 FLOPs. The HBM estimate charges one read of each input and weight and one write per materialized output. It counts the 4,608-byte bias once. The generic binary-operation estimator counts a full second matrix for the broadcast and reports a 4.324 µs split-program floor. The alternating real-input runs took 37.0–37.2 µs by default and 41.1–41.4 µs with split bias (31 replays per visit). Publisher eager BF16 Conv3D, bias and precomputed positions took 276.4–276.7 µs and matched every publisher first-block input. These timings isolate the patch stage.

| Single-source eight-step result | Final latent relative L2 | Mean RGBA error | Alpha error | PSNR dB |
|---|---:|---:|---:|---:|
| Default | 0.15577 | 15.226 | 16.939 | 17.64 |
| Publisher positions | 0.25393 | 21.088 | 27.458 | 14.71 |
| Publisher positions and split bias | 0.28035 | 22.142 | 29.328 | 14.22 |

All three fixed-noise edits missed all four gates. Both options remain experimental. The normal compiler reproduced the original default vision packet byte-for-byte. All three complete components passed strict logical verification and independent replay for 29 of 29 programs. Both opt-in standalone patch packets passed their single-program check and returned the complete encoder’s first-block input bytes on both sources. The prior CUDA host produced those same bytes on the split-bias packet using its original interpreter.

### Klein prompt upsampler vision parity

For a 256×256 source, the native Qwen3.5 vision encoder emitted 64 merged rows of width 4,096. Against the publisher encoder on the same patches, all 262,144 values gave relative L2 0.03051 and cosine similarity 0.99954. This qualifies the visual encoder component. Image-conditioned caption generation still requires the corresponding language inputs and position handling.

### Klein prompt upsampler language block and recurrent kernel

On one H100, the BF16 prompt upsampler’s first four layers (three gated delta network layers and one full-attention layer) took 1.068 ms per decode step at batch one and context 737. The packet’s 54 instructions have a combined 0.565 ms floor at the calibrated 3,092 GB/s and 763 BF16 TFLOP/s, giving 53% of the floor. The checkpoint revision was `a57899549f8f6f64c6c4d88db30827d496ff76d0`.

| Recurrent prefill rows per sequence | Mean launch µs | Modeled floor µs | Floor / elapsed |
|---|---:|---:|---:|
| 1 | 30.5 | 1.4 | 4.5% |
| 1,000 | 58.2 | 9.3 | 16.0% |
| 8,192 | 370.2 | 66.5 | 18.0% |
| 300, 1, 700, 2,048 | 132.9 | 29.7 | 22.3% |

Plow launched the 32-value-head FlashInfer 0.6.16.post3 Hopper kernel from a precompiled CuTe object, with 20 launches per timing point. The floor charges the state and Q/K/V/output transfers and recurrence operations. Single-sequence elapsed times also include copying the final state into the input state for the next chunk. Every shape reproduced all output and state bytes after restoring the inputs. Across the first 64 rows or the entire shorter sequence, all 32 heads matched an independent FP32 recurrence within 0.00358 relative L2. The final state of both one-row sequences matched within 0.00268 relative L2.

### Rectangular Turbo VAE residual

| Image size | Previous block ms | Rectangular cuDNN block ms | Modeled floor ms | Floor / measured | Diffusers ms | Relative L2 |
|---|---:|---:|---:|---:|---:|---:|
| 1152x768 | 69.868 | 3.867 | 2.279 | 58.9% | 4.421 | 0.004404 |
| 768x1152 | 69.863 | 3.877 | 2.279 | 58.8% | 4.342 | 0.004417 |

The input to `decoder.up_blocks.2.resnets.0` came from the publisher VAE decoding the gold eight-step latent. Control and candidate ran in alternating order, twelve warmed replays per arm. The candidate uses the existing Plow normalization, tensor-layout conversions and three BF16 cuDNN convolutions with FP32 bias. Width and height now determine the NHWC strides and scratch size independently. The comparison covers 192×288 and 288×192 feature planes.

| Program | Physical operation, landscape | Measured µs | Modeled floor µs |
|---:|---|---:|---:|
| 0 | Plow channel normalization and SiLU | 716.9 | 164.8 |
| 1 | Plow filter pack | 30.0 | 11.6 |
| 1 | Plow CHW input pack | 155.4 | 123.6 |
| 1 | cuDNN BF16 convolution and bias | 1186.0 | 865.6 |
| 1 | Plow CHW unpack | 78.4 | 61.8 |
| 2 | Plow channel normalization and SiLU | 217.6 | 82.4 |
| 3 | Plow filter pack | 15.6 | 5.8 |
| 3 | Plow CHW input pack | 79.5 | 61.8 |
| 3 | cuDNN BF16 convolution and bias | 581.2 | 432.8 |
| 3 | Plow CHW unpack | 78.7 | 61.8 |
| 4 | Plow filter pack | 4.7 | 1.3 |
| 4 | Plow CHW input pack | 159.2 | 123.6 |
| 4 | cuDNN BF16 convolution and bias | 154.0 | 96.2 |
| 4 | Plow CHW unpack | 78.7 | 61.8 |
| 5 | Plow interpreter | 326.7 | 123.6 |


The rectangular residual change was also tested in both complete Turbo pipelines. Over five warm images per orientation it reduced the landscape median from 1,915.6 to 1,817.7 ms and portrait from 1,920.7 to 1,811.9 ms. Both retained the earlier latent errors (0.02039 and 0.03645) and decoded RGBA PSNRs (40.72 and 36.00 dB). The matched Diffusers medians were 1,233.9 and 1,249.7 ms.

### Klein rectangular generation, ordered edits and long captions

At batch one and 16 FlowMap steps, Plow took 305 ms for a 256×192 generation and 454 ms with two ordered source images. The comparison used the same initial noise and checkpoint in both engines. Each image error below compares the native PNG against Diffusers with its publisher-configured VAE precision.

| Output size | Text capacity | Source images | Plow ms | Diffusers eager ms | Speedup | Latent relative L2 | RGB MAE / 255 | PSNR dB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 256×192 | 160 | 0 | 304.63 | 731.80 | 2.40× | 0.05536 | 1.692 | 35.63 |
| 256×192 | 160 | 1 | 380.04 | 1,212.83 | 3.19× | 0.03858 | 1.245 | 38.92 |
| 256×192 | 160 | 2 | 454.15 | 1,149.36 | 2.53× | 0.10310 | 2.759 | 30.00 |
| 192×192 | 240 | 0 | 299.02 | 1,153.79 | 3.86× | 0.02875 | 0.819 | 40.21 |

The first three rows use the same long prompt and 192×192 source encodings when present. Reversing the two sources changed the native output latent by 0.3650 relative L2. The publisher’s change was 0.3602, with cosine 0.9329 between the two change vectors. The reversed native output measured 0.0857 relative L2 against the matching publisher output and 0.3342 against the original ordering.

The table’s original latent reference used a BF16 VAE. A separate replay compared both latents and PNGs with the publisher-configured FP32 VAE at seeds 0 and 1. The acceptance limits were relative L2 ≤0.06, RGB MAE ≤3.5/255 and PSNR ≥30 dB. One-reference outputs passed both seeds (relative L2 0.03810/0.01726, MAE 1.245/0.592, PSNR 38.92/47.16 dB). The ordered two-reference output passed seed 1 (0.02007, 0.705, 44.08 dB) and missed at seed 0 (0.09597, 2.759, 29.99949 dB). Its two native packed reference tensors had relative L2 0.01205 and 0.00826 against the publisher encoder.

The 240-row packet received the publisher upsampler’s complete caption, which encoded to 219 image-conditioner tokens. Timings cover text conditioning, denoising and image decoding. Caption generation is timed separately. Plow medians used three warmed repetitions. Diffusers used three for the direct-text and caption runs and two for the ordered-reference runs.

### Turbo cached image MLP precision and activation-cast costs

For 4,096 image rows in block 0, gate and up each map 4,096 channels to 12,288. The down projection returns 4,096 channels. The screen used the checkpoint weights, real cached denoising activations, prepacked weights and 18 CUDA graph replays per kernel. Times are H100 medians in microseconds. GEMM floors use 763 BF16 or 1,384 FP8 TFLOP/s. The pointwise floors count minimum activation traffic at 3,092 GB/s.

| Operation | Measured µs | Modeled floor µs |
|---|---:|---:|
| BF16 gate and up, single GEMM | 1,060.2 | 1,080.8 |
| FP8 gate and up, single GEMM | 581.2 | 595.8 |
| BF16 down GEMM | 513.2 | 540.4 |
| FP8 down GEMM | 302.3 | 297.9 |
| BF16 input to scaled FP8 in one kernel | 25.3 | 16.3 |
| SwiGLU and scaled FP8 output in one kernel | 87.1 | 81.4 |

The ordinary tensor-library cast sequences took 196.4 µs on the input and 572.8 µs on the hidden activation. The complete MLP took 1,950.1 µs with those casts versus 1,875.2 µs for BF16. Fusing each cast into one pass gave **990.4 µs versus 1,831.9 µs** in a second matched replay. This saved 45.9% of the MLP time in the library experiment.

Calibrating one activation scale on the first cached step gave 0.213 relative L2 error on the final cached step. Using separate scales for each step, calibrated on the sailboat trajectory and tested on a fox prompt with different initial noise, gave relative L2 of 0.0098–0.0152 across seven block outputs. The deployed packet uses BF16. A replacement needs a complete trajectory and decoded-image check and an activation scale policy covering runtime step schedules.

The original rectangular reference test required finite, correctly sized output and recorded the numeric errors. It had no predeclared scalar quality thresholds. Applying the campaign’s existing full-image bounds (latent relative L2 ≤0.06, RGB MAE ≤3.5/255, PSNR ≥30 dB), the one-reference run passes. The two-reference run exceeds the latent limit and reaches 29.99949 dB at full precision. Reversing the references gives latent relative L2 0.08573, also above the limit. Production quality acceptance for two references is withheld. At seed zero the latent target in the table uses the BF16 VAE and the RGB target uses the publisher-configured VAE.

On two complete eight-step text-to-image trajectories, the compiler-library experiment applied FP8 to the cached MLP in each of 32 blocks, retaining BF16 for prefix extraction. Per-step activation scaling reduced the fox image median from 1,414 to 1,249 ms and gave latent relative L2 0.0380, RGBA MAE 1.35/255 and PSNR 36.27 dB. On the bicycle image the median fell from 1,415 to 1,234 ms, while latent relative L2 increased to 0.1102 and PSNR fell to 22.78 dB. Dynamic per-row activation and weight-channel scaling improved the bicycle latent error to 0.0502 and RGBA MAE to 2.33, with PSNR 28.90 dB against a 30 dB gate. These measurements keep the production MLP in BF16.

Selecting FP8 only for the last four of eight steps, with per-row activation scaling, passed all three reference-only image comparisons against BF16. Each median used three warm full images. This experiment used the publisher pipeline and a fixed eight-step schedule.

| Prompt | BF16 ms | Last four steps FP8 ms | Latent rel. L2 | RGBA PSNR dB |
|---|---:|---:|---:|---:|
| Red fox | 1424.2 | 1321.9 | 0.01324 | 43.72 |
| Watercolor bicycle | 1421.2 | 1330.1 | 0.02397 | 34.66 |
| Bowls of pears | 1419.5 | 1330.4 | 0.02428 | 39.51 |

The largest speedup was 7.7% in throughput. Applying FP8 early on the pears fixture produced latent error 0.249 and PSNR 22.77 dB. A native mixed-precision route would need independent validation for each supported step schedule.

### Klein first joint transformer block at 256×192

| Block, batch and rows | Plow ms | Calibrated floor ms | Floor / Plow | Diffusers ms | Plow / Diffusers |
|---|---:|---:|---:|---:|---:|
| `single_transformer_blocks.0`, B1, 160 text + 192 image | 0.4241 | 0.2112 | 49.8% | 0.9393 | 0.452 |

The standalone block used the actual publisher weights and identical nonzero BF16 inputs. Output relative L2 was 0.0002995, with cosine 0.99999996 over 1,081,344 values. Plow replayed its 18 programs 32 times. Diffusers measured 26 calls after five warmups. The full denoiser shares modulation setup across layers. Its first joint block (programs 193–209) took 0.3266 ms over 32 replays with synthetic zero inputs. The standalone block includes modulation setup for its external inputs.

The table below maps each physical launch in six identical CUDA graph replays to its packet program. Calibrated H100 ceilings were 3,092 GB/s HBM and 763 BF16 TFLOP/s. The graph contained 25 kernels and zero copies. Unprofiled host dispatch added 8.6 µs per replay. A floor above a measured time can reflect cache reuse against the HBM model.

| Program | Actual operation | Kernel µs | Floor µs | Floor / measured |
|---|---|---:|---:|---:|
| 0 | Extract shift, scale and gate | 97.46 | 12.59 | 12.9% |
| 1 | LayerNorm, multiply and add | 66.10 | 11.19 | 16.9% |
| 2 | Plow input cast | 2.45 | 2.10 | 85.7% |
| 2 | cuBLASLt projection | 16.88 | 8.71 | 51.6% |
| 3 | Plow rounded head normalization | 4.06 | 4.20 | 103.3% |
| 4 | Plow rotary | 3.20 | 2.86 | 89.2% |
| 5 | cuBLASLt projection | 14.85 | 8.71 | 58.6% |
| 6 | Plow rounded head normalization | 4.16 | 4.20 | 100.9% |
| 7 | Plow rotary | 3.23 | 2.86 | 88.4% |
| 8 | cuBLASLt projection | 14.82 | 8.71 | 58.8% |
| 9 | Plow BF16 rounding | 2.67 | 2.80 | 104.7% |
| 10 | Q cast | 3.84 | 2.10 | 54.6% |
| 10 | K cast | 2.83 | 2.10 | 74.1% |
| 10 | V cast | 2.08 | 2.10 | 100.9% |
| 10 | cuDNN SDPA | 9.81 | 2.80 | 28.5% |
| 10 | output cast | 2.59 | 2.10 | 81.0% |
| 11 | Plow BF16 rounding | 2.43 | 2.80 | 115.0% |
| 12 | Plow input cast | 1.89 | 2.10 | 111.1% |
| 12 | cuBLASLt projection | 15.38 | 8.71 | 56.6% |
| 13 | Plow BF16 rounding | 2.69 | 2.80 | 104.1% |
| 14 | Plow input cast | 4.00 | 2.10 | 52.5% |
| 14 | cuBLASLt projection | 66.90 | 52.24 | 78.1% |
| 15 | Plow split SwiGLU | 20.22 | 23.08 | 114.1% |
| 16 | cuBLASLt projection | 42.06 | 26.12 | 62.1% |
| 17 | Plow joint residual | 9.66 | 11.19 | 115.8% |

The existing native dense adaptive LayerNorm also supports independently tiled normalization and pointwise instructions. The row geometry uses 44 normalization slices and 132 multiply/add slices. The packet verifier checks the full ordered chain and every slice. Enabling that route gave 424.74 / 368.67 / 369.28 / 425.86 µs in a control/candidate/candidate/control run, with byte-identical output. The normalization, scale, and shift kernel took 10.34 µs against a 5.60 µs floor. The complete candidate floor was 205.64 µs (55.8% of elapsed). Five warmups and 26 calls to the compiled Diffusers block measured 427.39 µs on the same inputs. Plow used 13.7% less time. Relative L2 to the compiled output was 0.00651 with cosine 0.999979.

The complete 16-step denoiser selected 28 dense and 10 broadcast adaptive LayerNorm kernels. In alternating control/candidate/candidate/control runs on the same combined runtime, eight warm images per arm took 303.011 ms median before and 273.039 ms after fusion. This is 9.89% lower than the incumbent and 33.37% lower than the matched 409.811 ms compiled Diffusers reference. Every arm produced identical latent and PNG bytes. The content-addressed denoiser packet SHA-256 is `4ccda9ad1592f53e3f1a11e778adbd225aad6ea61e5de7f95d011418d660d52f`.

A separate 352-row arithmetic experiment retained FP32 through adaptive LayerNorm modulation, Q/K normalization and rotary, split SwiGLU, and the feed-forward residual before each BF16 output boundary. The full 1,081,344-value block output moved from relative L2 0.006509 to 0.000319 versus the compiled block, with final cosine 0.99999995. A complete native block call took 681.6 µs. Its 18 programs launched 26 kernels, no copies, and the calibrated floor was 253 µs. The native interpreter spent 240.10 µs in the five-instruction SwiGLU (54.56 µs floor), 94.22 µs in modulation extraction (12.59 µs floor), 66.24 µs in normalization and affine modulation (11.19 µs floor), and 46.32 µs in the residual (15.39 µs floor). The installed rounded SwiGLU used a 20.46 µs dedicated kernel. The two SwiGLU programs differ at the precision boundary after the activation. The experiment remained outside production.

The dedicated five-instruction SwiGLU kernel preserved the FP32 activation and all five externally visible tensors. Its physical time was 32.24 µs against a 33.57 µs calibrated HBM floor. The interpreter took 240.10 µs. Toggling only the new cubin ABI and retaining the existing SDPA-to-projection join gave 682.9 / 479.2 / 482.7 / 679.2 µs over four arms of 64 whole-block calls. The 29.4% latency reduction preserved all selected intermediate bytes and all 1,081,344 output values. The matched compiled Diffusers block took 427.39 µs. The candidate had 24 physical launches and zero copies, with a 228.02 µs calibrated block floor. Modulation extraction still took 95.95 µs against a 12.59 µs floor. This packet’s changed arithmetic remains a diagnostic; the standard installed packet has the separate BF16 activation boundary.

The complete 16-step packet was compared against the compiled Diffusers pipeline at fixed noise for four 256×192 prompts. Each row shows latent relative L2 / RGB MAE per 255 / RGB PSNR in dB.

| Seed | Native language, compiled-order Plow denoiser | Pre-gain RMS native language, same denoiser | Publisher language, same denoiser |
|---:|---|---|---|
| 42 | 0.0368 / 1.368 / 37.13 | 0.1110 / 2.513 / 31.42 | 0.0558 / 1.269 / 36.38 |
| 43 | 0.0149 / 0.720 / 44.46 | 0.0269 / 1.129 / 39.60 | 0.0125 / 0.668 / 45.88 |
| 44 | 0.1284 / 3.757 / 27.26 | 0.1250 / 3.806 / 26.83 | 0.0545 / 1.656 / 33.21 |
| 45 | 0.0312 / 1.101 / 41.90 | 0.0307 / 1.245 / 39.52 | 0.0228 / 0.958 / 41.87 |

Publisher language passed all four cases. Both native language configurations missed the fishing-boat image, and pre-gain rounding also missed the seed-42 latent limit. Four warm complete native-text requests with the interpreter arithmetic took 436.65 ms median. Each seed’s warm result reproduced its cold bytes. The separately installed one-reference profile reproduced its existing full PNG and latent bytes for seeds 0 and 1.

For seed 44, the first 160-row language block reproduced every publisher input RMSNorm and Q/K/V projection value. Its original head normalization differed at 203,575 of 819,200 Q/K coordinates. Rounding before the learned gains reduced this to 155 coordinates. After rotary and K-head expansion, three Q coordinates and 408 K coordinates still differed. Each row below compares the registered language packet to Transformers using the same input.

| Layer 0 result | Original live / padded relative L2 | Pre-gain rounding live / padded relative L2 |
|---|---:|---:|
| Attention context | 0.00317 / 0.00429 | 0.000937 / 0.00137 |
| Block output | 0.00355 / 0.00327 | 0.00256 / 0.00214 |

A CUDA head-normalization probe then matched every one of the 819,200 normalized Q/K values and every corresponding rotated value. It accumulated four adjacent FP32 squares per lane, reduced the 32 lanes in descending shuffle order, used CUDA reciprocal square root, and rounded the normalized values to BF16 before multiplying the learned gains. Rotary rounded each BF16 product before adding the pair. The probe used the exact Q/K projections, gains and phase table from this layer. The registered full language packet still uses its original reduction and attention path.

On publisher Q/K/V, cuDNN reproduced all 655,360 attention output values with the full 160×160 right-padded causal mask, both with native grouped-query heads and with repeated K/V. Splitting live and padded queries into separate cuDNN calls changed 87 values. PyTorch efficient attention changed 151 values and math attention changed 138,883. The single-block packet took 698.9 µs with its original normalization and 708.1 µs with pre-gain rounding. The full-image four-prompt gate above determines publication.

Combining exact head normalization and rotary with the full 160×160 mask and 32 query / 8 K/V heads reproduced all 655,360 attention coordinates. The native packet’s output projection, residual, normalization and MLP then reproduced all 409,600 publisher layer-0 output values, including all 130,560 padding coordinates. The installed layer differed on 245,946 values. The combined head and attention subgraph took 27.62 µs over 32 CUDA graph replays, including BF16 conversion from the three FP32 projection outputs and widening back to the packet context. The equivalent reference operators took 82.78 µs on the same graph boundaries. The intact publisher language block took 1,143.87 µs. The candidate used staged native programs for the rest of the block, so its segmented timings do not give a complete block or serving latency.

The deployed backend’s causal cuDNN descriptor takes 512 rows, 28 attention heads and an internally generated causal mask. The 36-layer Klein conditioner needs a signed, request-bound right-padding mask, support for 32:8 grouped heads, and a complete native graph replay. The four-image and one-reference release gates remain open for this combined candidate. Numerical and timing receipts are in campaign scratch under `serving-production/klein-rectangle-quality/language-combined/`.

The signed native masked-GQA profile ran the full 160-row language block in 479.8–485.0 µs for seed 44, against 698.9 µs in the installed profile and 1,143.9 µs in Transformers. The packet took the per-request 160×160 bias, packed compact eight-head K/V for 32 query heads, and preserved the ordinary expanded packet tensors. All 655,360 context coordinates and all 409,600 final block coordinates matched the publisher exactly, including all 51 padded rows. Lean checked all 24 programs. A six-graph H100 trace recorded 34 physical kernels and zero copies, with a 146.95 µs calibrated floor against a 485.92 µs sequence median.

| 160-row language operation | Physical kernel µs | Floor µs |
|---|---:|---:|
| Input RMSNorm | 3.22 | 1.06 |
| Query head RMSNorm | 2.11 | 1.70 |
| Key head RMSNorm | 1.70 | 0.42 |
| K gain and paired Q/K rotary program | 187.15 | 16.64 |
| Pack Q/K/V, preserve repeated K/V and convert request mask | 5.44 | 3.65 |
| cuDNN masked grouped attention | 10.46 | 1.08 |
| Widen context to the packet tensor | 1.95 | 1.27 |
| Post-attention RMSNorm | 2.78 | 1.06 |

The signed full Klein language packet computed the eight publisher taps through layer 32 and passed 770/770 Lean program checks. The 16-step 256×192 replays used native tokenization, request masks, conditioning, denoising and decoding. Each result is latent relative L2 / RGB MAE per 255 / PSNR in dB against compiled Diffusers at the same initial noise. The two phase arms use the same packet.

| Seed | Native denoiser | Native denoiser, reciprocal phases | Compiled-order denoiser | Compiled-order denoiser, reciprocal phases |
|---:|---|---|---|---|
| 42 | 0.10737 / 2.58 / 31.33 | 0.12514 / 2.41 / 31.61 | 0.13754 / 3.52 / 28.77 | 0.05577 / 1.27 / 36.38 |
| 43 | 0.01689 / 0.78 / 44.50 | 0.02496 / 1.01 / 39.62 | 0.01723 / 0.82 / 44.10 | 0.01253 / 0.67 / 45.88 |
| 44 | 0.22404 / 6.40 / 24.13 | 0.07067 / 2.52 / 30.66 | 0.11019 / 3.33 / 28.36 | 0.05449 / 1.66 / 33.21 |
| 45 | 0.03639 / 1.38 / 39.10 | 0.02952 / 1.27 / 39.97 | 0.04065 / 1.63 / 37.00 | 0.02279 / 0.96 / 41.87 |

With default phases, the original one-reference fixtures against Diffusers with its publisher-configured FP32 VAE produced 0.03644 / 1.19 / 39.07 and 0.02243 / 0.74 / 44.21 at seeds 0 and 1. The reference images passed the publisher error limits and changed incumbent bytes.

With reciprocal phases, the original one-reference fixtures against Diffusers with its publisher-configured FP32 VAE produced 0.01756 / 0.70 / 44.25 and 0.01701 / 0.57 / 46.62 at seeds 0 and 1. The reference images passed the publisher error limits and changed incumbent bytes.

For the fishing-boat prompt, all 409,600 input embedding and 25,600 mask coordinates matched the publisher. Reciprocal powers reproduced all 20,480 rotary table values. Negative powers differed at four entries. With reciprocal phases, all eight language taps matched all 3,276,800 publisher coordinates for each of the four prompts. Pairing this conditioner with the compiled-order Plow denoiser passed all four full-image gates. Comparing the initial native phase convention to the compiled Diffusers control, median warm complete latency across four seeds was 268.66 ms for the installed-arithmetic denoiser, 323.26 ms for the compiled-order denoiser and 417.60 ms for the peer. Fixed-noise request receipts and both one-reference VAE comparisons are in campaign scratch under `serving-production/klein-rectangle-quality/native-masked/full/`.

The BF16-product rotary kernel retained the four independently rounded products and the two rounded sums. On the same 109-token seed-44 input, 64 whole-block calls per arm measured 485.92 / 346.66 / 346.82 / 486.18 µs (control / candidate / candidate / control). The publisher transformer block took 1,143.87 µs. The new block preserved every active and padded coordinate of Q and K (819,200), context (655,360), and final output (409,600). Requesting the intermediate real part of Q also reproduced all 327,680 values. The signed block passed 27/27 Lean program checks.

| Split-half conversion and rotary operations | Physical µs | Calibrated floor µs |
|---|---:|---:|
| Prior K gain plus both Q/K conversions and rotations | 187.15 | 16.64 |
| K gain and Q split-half interleave | 25.90 | 2.33 |
| Q rotation with four rounded products | 2.77 | 1.72 |
| K split-half interleave | 16.29 | 0.42 |
| K rotation with four rounded products | 1.55 | 0.45 |

The new H100 trace had 37 kernels, zero copies and a 135.24 µs floor for the 346.66 µs block. The four physical launches in the table took 46.51 µs combined. The two layout conversions accounted for 42.19 µs of that time. Kernel and arithmetic receipts are in campaign scratch under `serving-production/klein-rectangle-quality/native-masked/rotary/`.

The standard HTTP route returned the same four PNG payloads as the incumbent for the mixed-prompt replay. Four warm serial requests measured 275.30 ms median from HTTP send to response and 3.61 images/s.

| Distinct prompt seed | Complete PNG SHA-256 |
|---:|---|
| 42 | `b220c93776887cede2b21ca7a327dcc9199908d88ea446392d1f344a858fb859` |
| 43 | `d9b090ef1e070d3a389e9c592262d373e32b3551baee76c2ba75139db8238b6f` |
| 44 | `8f6f80d49593c0ff4485c6390578df5bf5d1b0be366d1c8fabf5f41b0d49e92a` |
| 45 | `2eb7a4cfb90f09b807dfda49c05a2443d007c742af8ecc928adbad369c9f86ef` |

### Klein image text conditioner, 240 rows

| Qwen3-VL layer 18, 210 live and 30 padding rows | Block µs | Calibrated floor µs | Floor / measured | Relative L2 | Padding relative L2 |
|---|---:|---:|---:|---:|---:|
| Incumbent | 812.51 | 198.90 | 24.5% | 0.000174 | 0.0000991 |
| BF16 rounding before learned Q/K normalization gains | 824.38 | 203.66 | 24.7% | 0.0000937 | 0.0000236 |
| Publisher Transformers SDPA, BF16 | 1,026.02 | — | — | — | — |

The input came from the native sailboat caption at the publisher’s layer-18 boundary. Plow’s running time increased by 11.87 µs to reproduce the publisher’s Q/K normalization order. Across the full incumbent conditioner, the 210 lexical rows had relative L2 0.00214 and the 30 padding rows had 0.07513. FLUX.3 attends to all 240 rows. One padding activation in the layer-20 output was 1,480 in Plow and 1,600 in Transformers.

Each time below covers one physical kernel, with a separate column for the cuBLASLt input conversion at each projection. The corrected block had 22 kernels, 812.83 µs device busy time, 1.87 µs of device gaps and 31.05 µs host graph launch time in a six-graph trace. Floors use the H100’s measured 3,092 GB/s HBM bandwidth and 763 TFLOP/s BF16 throughput.

| Language block operation | Input cast µs / floor | Compute µs / floor |
|---|---:|---:|
| Input RMSNorm and gain | — | 62.24 / 3.97 |
| Query projection | 6.24 / 1.19 | 13.62 / 8.45 |
| Query rounding | — | 11.95 / 2.54 |
| Key projection | 7.66 / 1.19 | 7.82 / 2.41 |
| Key rounding | — | 6.83 / 0.64 |
| Value projection | 5.38 / 1.19 | 7.39 / 2.41 |
| Value rounding, Q/K RMSNorm, RoPE and masked attention | — | 377.01 / 60.02 |
| Attention output projection | 6.24 / 1.91 | 16.00 / 8.21 |
| Residual, post-attention RMSNorm and gain | — | 65.33 / 7.95 |
| Gate projection | 6.18 / 1.19 | 28.56 / 19.53 |
| Gate rounding | — | 17.57 / 6.04 |
| Up projection | 8.80 / 1.19 | 27.65 / 19.53 |
| SwiGLU | — | 71.47 / 27.18 |
| Down projection | 6.78 / 4.53 | 32.22 / 18.41 |
| Output rounding and residual | — | 19.07 / 3.97 |

Whole-image replays rejected the rounding candidate for the 160- and 240-row language packets. The native-caption seed-42 image moved from relative L2 0.10145 to 0.16366 and PSNR 30.80 to 27.72 dB. For the publisher caption it remained within all thresholds (0.01725, 0.523/255 MAE, 44.59 dB). On the original 160-row text-only fixture, latent relative L2 rose from 0.05536 to 0.07146. The fishing-boat seed-44 output had relative L2 0.21057, MAE 5.799/255 and PSNR 24.36 dB against eager Diffusers. Against compiled Diffusers the corrected MAE was 3.875/255 and PSNR 27.01 dB. The other three mixed-prompt seeds stayed inside the RGB thresholds.

For one-reference edits, the candidate passed both seeds (relative L2 0.02587 and 0.01493). With two ordered references it improved the seed-0 image to relative L2 0.06688, MAE 1.996/255 and PSNR 32.66 dB, still outside the 0.06 latent limit. Seed 1 passed at 0.02349 and 42.58 dB. The incumbent precision behavior stays in the released compiler.

### Native Klein prompt upsampling

| PUP language block, batch one | Measured ms | Calibrated floor ms | Floor / elapsed |
|---|---:|---:|---:|
| First four layers, decode context 737 | 1.068 | 0.565 | 53% |
| First four layers, prefill 1,024 rows | 13.669 | 2.656 | 19% |

For the publisher’s exact 737 input tokens for “A small sailboat on a blue lake.”, native BF16 generation reached the end token after 203 tokens. The publisher generated 212. The first 47 tokens matched. Holding the publisher prefix fixed at 17 positions, including the first difference and final end token, native chose the publisher’s generated ID 16 times. At position 47 the publisher model assigned an identical top logit of 21.625 to both choices in a separate full-prefix BF16 forward. All 17 native choices ranked first or tied for first in that forward.

The full 32-layer native packet with segmented prefill recorded 249.56 ms to the first token and 8.49 ms mean per subsequent token in a fixed-length, 384-step run. The same checkpoint with tokenwise prefill took 6,205.55 ms to its first token. The BF16 Transformers publisher invocation took 13.449 s for the complete caption on this H100, using the PyTorch reference gated-delta and causal-convolution implementations available in the pinned peer environment.

For the four-layer 1,024-row prefill, measured segments broke down as 6.910 and 5.624 ms for the two mixed attention/MLP groups, 1.197 ms for the projection/normalization/GDN preparation group, and 0.208 ms for three external recurrent kernels. Their respective calibrated floors were 1.147, 1.313, 0.168 and 0.028 ms. Per-segment measurement drains the stream between groups.

The public text endpoint returned the same 203-token caption with a normal stop at 1,972 ms. It occupied 210 image-conditioner tokens. The publisher caption occupied 219. Both used a 240-row packet. The 192×192, 16-step PNG route with prompt upsampling took 2,253 ms warm at seed 42. Server timing measured 1,950 ms for prompt upsampling, 35 ms for the image conditioner, 217 ms for denoising, 50 ms for decoding and 0.32 ms for output encoding. The first image request took 14,223 ms including 11,832 ms for packet loading. Both requests matched the direct native-caption PNG byte for byte.

| Supplied caption, identical seed-42 noise | Direct Plow HTTP ms | Eager Diffusers ms | Latent relative L2 | RGB MAE / 255 | PSNR dB |
|---|---:|---:|---:|---:|---:|
| Native upsampler | 302.29 | 775.74 | 0.10145 | 2.545 | 30.80 |
| Publisher upsampler | 301.30 | 845.32 | 0.01436 | 0.456 | 46.81 |

The publisher-caption render passed the established latent and RGB thresholds. The native-caption render exceeded the 0.06 latent threshold. The initial release served this test using a public alias for the local language model. With VMM and prefix caching active, on-demand host KV registration brought the language engine up in 3.04 seconds and measured 2.32 GiB process RSS at readiness. Eagerly registering its 62.4 GiB host cache took 43.1 seconds of the 45.8-second engine startup in the control run. The combined release then served the canonical model name directly. Its cold and warm responses took 13.580 and 2.245 seconds and reproduced the same PNG bytes as the alias-bound server.

### Rectangular Turbo decoder channel normalization and residual add

| 1152×768 final decoder residual | Previous | Candidate | Modeled floor | Floor / candidate |
|---|---:|---:|---:|---:|
| Publisher input, complete block | 9.927 ms | 9.091 ms | 5.008 ms | 55.1% |
| Physical span, 15 launches | 10.664 ms | 9.500 ms | 5.008 ms | 52.7% |

The first residual of the final decoder stage normalizes 288 input channels and 144 output channels over 884,736 pixels. Each thread now sums its assigned squared FP32 values in FP64. The kernel uses an interval around the parallel sum. When both ends round to the same FP32 value, it accepts the result. Otherwise it repeats the packet’s channel order. A constructed midpoint sums to 1.0 in wire order and 1.0000001192 in the unguarded parallel order. The guarded implementation matched the old output on that fixture, including nonfinite inputs, and preserved separately observed intermediate values. The contiguous one-row add processes four coalesced vector loads in flight and preserves its final BF16 rounding. The full H100 CUDA primitive suite passed all 427 checks. The contiguous residual matched the golden output in all 540,700 elements, including the vector tail.

The native block fell by 8.43% against the same source before the two changes. It took 9.656 ms with only the normalization change. The eager Diffusers block took 15.314 ms on the publisher’s decoded latent. Each native arm timed twenty warm replays per run in ABBA order. The output matched across all 127,401,984 FP32 values.

| Physical kernel, µs | Previous | Candidate | Floor | Floor / candidate |
|---|---:|---:|---:|---:|
| 288-channel normalization and SiLU | 1990.2 | 1532.7 | 659.2 | 43.0% |
| First convolution, filter pack | 3.6 | 3.6 | 0.7 | 19.9% |
| First convolution, CHW input pack | 706.7 | 706.3 | 494.4 | 70.0% |
| First cuDNN convolution and bias | 2142.4 | 2137.2 | 865.8 | 40.5% |
| First convolution, CHW unpack | 353.1 | 353.1 | 247.2 | 70.0% |
| 144-channel normalization and SiLU | 536.6 | 442.8 | 329.6 | 74.4% |
| Second convolution, filter pack | 2.5 | 2.6 | 0.4 | 13.9% |
| Second convolution, CHW input pack | 392.1 | 392.0 | 247.2 | 63.1% |
| Second cuDNN convolution and bias | 1469.6 | 1452.0 | 433.0 | 29.8% |
| Second convolution, CHW unpack | 354.2 | 354.0 | 247.2 | 69.8% |
| Shortcut filter pack | 2.0 | 2.0 | 0.1 | 4.0% |
| Shortcut CHW input pack | 702.9 | 703.2 | 494.4 | 70.3% |
| Shortcut cuDNN convolution and bias | 375.3 | 376.3 | 247.2 | 65.7% |
| Shortcut CHW unpack | 354.9 | 355.4 | 247.2 | 69.6% |
| Contiguous rounded residual add | 1279.0 | 678.2 | 494.4 | 72.9% |

The kernel trace covers six warm graph replays. The H100 measured 3,092.1 GB/s HBM bandwidth and 763 BF16 TFLOP/s in calibration. A separate six-rank cuDNN plan screen reached 7.995 ms, but the faster alternative changed 129,210 values with relative L2 0.0000512 against the selected path. Both additional byte-identical choices were slower. The release retains the existing cuDNN plans.

| Eight-step image, ms | Previous | Candidate | Compiled Diffusers | Native throughput / compiled | Native/compiled latent L2 | RGBA PSNR |
|---|---:|---:|---:|---:|---:|---:|
| 1152x768 | 1116.86 | 1111.40 | 968.27 | 87.1% | 0.00756 | 45.68 dB |
| 768x1152 | 1118.57 | 1108.97 | 959.87 | 86.6% | 0.01466 | 41.87 dB |

Both native arms started from the same initial FP32 noise as the compiled peer and used the same 64-row prompt and publisher sigmas. Sixteen warm images per arm produced byte-identical latents and PNGs between native implementations. The Diffusers control compiled the repeated transformer blocks. The 20% throughput targets are 806.89 ms for landscape and 799.89 ms for portrait.

| Standard HTTP warm median, ms | Previous/default | Candidate/default | Previous/eight | Candidate/eight |
|---|---:|---:|---:|---:|
| 1152x768 | 1192.42 | 1159.86 | 1159.96 | 1147.43 |
| 768x1152 | 1154.49 | 1146.39 | 1150.32 | 1140.74 |

All 40 cold and warm HTTP responses returned 200. Both candidate profiles reproduced each control PNG for default, eight-step and one-step requests. The unchanged Lean-checked decoder packets use the same compiled CUDA module across the two orientations. The per-kernel traces, numerical checks, content digests and normal HTTP receipts are in the campaign scratch directory `turbo-production/blocks/rect-decoder-norm/`.

### Turbo rectangular VAE decoder pyramid

A single 1152×768 publisher latent supplied the inputs to all eight isolated blocks. Each row compares the original interpreter to the native pack, cuDNN convolution and unpack path on one H100. The two timings per implementation came from alternating control/candidate/candidate/control arms of twelve warm replays. The publisher column uses six eager block calls after two warmups.

| Decoder stage | Control ms | Plow ms | Floor ms | Floor / Plow | Diffusers ms | Output rel. L2 |
|---|---:|---:|---:|---:|---:|---:|
| 0.upsampler | 27.065 | 0.577 | 0.533 | 92.3% | 0.865 | 0.00281 |
| 1.upsampler | 106.468 | 2.095 | 2.063 | 98.5% | 2.763 | 0.00000 |
| 2.upsampler | 39.910 | 3.214 | 2.355 | 73.3% | 3.826 | 0.00284 |
| 3.upsampler | 66.906 | 4.867 | 2.969 | 61.0% | 5.432 | 0.00277 |
| 0.resnets.0 | 14.851 | 0.633 | 0.330 | 52.0% | 0.892 | 0.00228 |
| 1.resnets.0 | 55.081 | 1.677 | 1.180 | 70.4% | 2.730 | 0.00364 |
| 3.resnets.0 | 48.967 | 6.115 | 3.157 | 51.6% | 8.552 | 0.00460 |
| 4.resnets.0 | 67.702 | 10.652 | 5.008 | 47.0% | 15.220 | 0.00312 |

Each cell below gives measured kernel time / calibrated minimum in µs over four CUDA graph replays. The upsampler combines nearest-neighbor expansion and layout conversion. At level 1 the bias runs during unpack, and the other upsamplers use the cuDNN bias epilogue. Residual blocks with changing channel count have a third convolution in the shortcut.

| Operation | 0.upsampler | 1.upsampler | 2.upsampler | 3.upsampler |
|---|---:|---:|---:|---:|
| Pack BF16 filter | 54.6 / 23.2 | 54.9 / 23.2 | 15.4 / 5.8 | 5.1 / 1.4 |
| Upsample and pack input | 53.5 / 46.4 | 219.2 / 185.4 | 499.6 / 370.8 | 1020.1 / 741.6 |
| cuDNN BF16 convolution | 429.4 / 432.8 | 1630.9 / 1731.2 | 2348.2 / 1731.4 | 3193.4 / 1731.5 |
| Unpack CHW output | 38.6 / 30.9 | 169.1 / 123.6 | 322.8 / 247.2 | 619.0 / 494.4 |

| Operation | 0.resnets.0 | 1.resnets.0 | 3.resnets.0 | 4.resnets.0 |
|---|---:|---:|---:|---:|
| Channel normalization and SiLU · 1 | 82.5 / 10.3 | 204.9 / 41.2 | 1129.0 / 329.6 | 1990.8 / 659.2 |
| Pack filter · 1 | 56.2 / 23.2 | 55.9 / 23.2 | 8.5 / 2.9 | 3.6 / 0.7 |
| Pack CHW input · 1 | 10.7 / 7.7 | 37.8 / 30.9 | 352.3 / 247.2 | 706.5 / 494.4 |
| cuDNN convolution and bias · 1 | 144.6 / 108.2 | 428.8 / 432.8 | 1580.9 / 865.7 | 2131.1 / 865.8 |
| Unpack CHW output · 1 | 8.5 / 7.7 | 38.5 / 30.9 | 151.0 / 123.6 | 352.6 / 247.2 |
| Channel normalization and SiLU · 2 | 60.8 / 10.3 | 157.4 / 41.2 | 334.4 / 164.8 | 537.2 / 329.6 |
| Pack filter · 2 | 56.2 / 23.2 | 56.1 / 23.2 | 5.4 / 1.4 | 2.5 / 0.4 |
| Pack CHW input · 2 | 10.7 / 7.7 | 37.6 / 30.9 | 174.6 / 123.6 | 392.1 / 247.2 |
| cuDNN convolution and bias · 2 | 145.0 / 108.2 | 454.0 / 432.8 | 803.7 / 432.9 | 1469.8 / 433.0 |
| Unpack CHW output · 2 | 8.6 / 7.7 | 38.6 / 30.9 | 151.0 / 123.6 | 354.4 / 247.2 |
| Pack filter · shortcut | — | — | 2.6 / 0.3 | 2.0 / 0.1 |
| Pack CHW input · shortcut | — | — | 352.8 / 247.2 | 703.2 / 494.4 |
| cuDNN convolution and bias · shortcut | — | — | 264.3 / 123.7 | 375.3 / 247.2 |
| Unpack CHW output · shortcut | — | — | 150.7 / 123.6 | 354.8 / 247.2 |
| Add residual | 49.2 / 15.5 | 170.8 / 61.8 | 642.8 / 247.2 | 1277.9 / 494.4 |

The complete eight-step landscape fixture fell from 1817.7 to 1117.8 ms and portrait from 1811.9 to 1123.2 ms, across five warm images per orientation. Compiled Diffusers took 968.3 and 959.9 ms, giving 20%-throughput target budgets of 806.9 and 799.9 ms. With identical starting noise the native/compiled comparisons gave latent relative L2 0.00756 and 0.01466 and RGBA PSNR 45.68 and 41.87 dB. Both also passed the established eager-reference thresholds. At the final residual, normalization took 1991 µs versus a 659 µs floor, and the two main cuDNN convolutions took 2131 and 1470 µs versus floors of 866 and 433 µs.

### Edit-2511 first denoiser block with row-scaled E4M3 image projections

The first positive branch of the 40-step blue-background fixture supplied the actual block inputs for 1024×1024, batch one, 214 text rows and 8192 image rows. Six image projections used four scaled cuBLASLt GEMMs. Q, K and V shared a weight matrix and activation quantization. Attention and the text stream stayed BF16. The standalone packet exposed both output streams and the MLP intermediates. The installed multi-block BF16 packet can discard more intermediates and previously took 5.360 ms in first-block kernels.

| Complete warm single-block graph | Median ms | Repeat ms |
|---|---:|---:|
| Plow BF16 | 5.846 | — |
| Plow E4M3, separate bias/GELU and row quantization | 5.787 | 5.795 |
| Plow E4M3, fused bias/GELU and row quantization | 5.361 | 5.359 |
| Compiled Diffusers BF16, same inputs | 4.612 | — |
| Compiled Diffusers E4M3, separate GELU | 4.007 | — |
| Compiled Diffusers E4M3, fused GELU, independent matched run | 3.988 | — |

The native fused producer read the BF16 expansion result, added bias with BF16 rounding, computed tanh-GELU with BF16 rounding and emitted row scales and E4M3 for the contraction. It preserved both visible 8192×12288 tensors and both final streams byte-for-byte against the unfused native graph. The image/text relative L2 values were 0.01003/0.00332 against compiled E4M3 and 0.01534/0.00634 against compiled BF16. Matching the two PTX division instructions used by the peer’s row quantizer reproduced all 25,165,824 activation bytes, 28,311,552 merged weight bytes, 17,408 row scales and 25,165,824 BF16 Q outputs on the isolated same-input check.

| H100 device operation in the fused native trace | Median µs | Calibrated lower bound µs | Fraction of ceiling |
|---|---:|---:|---:|
| Image QKV E4M3 GEMM | 374.8 | 335.1 | 89% |
| Image output E4M3 GEMM | 126.0 | 111.7 | 89% |
| Image MLP expansion E4M3 GEMM | 500.2 | 446.8 | 89% |
| Image MLP contraction E4M3 GEMM | 502.1 | 446.8 | 89% |
| Fused bias/GELU, visible outputs and row quantization | 444.6 | 358.1 | 81% |

The compute bound uses 1384.2 TFLOP/s. The producer bound uses 3092.1 GB/s and 11 bytes per element, comprising one BF16 read, two FP32 writes and one E4M3 write. Five traced replays put the prior widening, bias/GELU and quantization at 199.6 + 477.7 + 218.3 = 895.6 µs. The fusion saved 451 µs there. The fused trace still spent 1309 µs in cuDNN attention, 258 µs joining streams and 105 µs splitting the result. The complete standalone native candidate took 34% longer than compiled fused Diffusers. It remains an explicit benchmark experiment. The production Edit profile uses BF16.

These 52 physical launches are listed in execution order. Each timing is the median of five traced replays. The text down projection has two kernels and one shared GEMM floor. The modeled floors sum to approximately 4.61 ms, compared with 5.45 ms of traced kernel time using round-to-nearest division and 5.34 ms with the publisher-matched FP32 division instruction. The BF16-to-FP8 attention-output conversion took 63.4 µs in the latter arm against 24.4 µs of minimum traffic.

| Work in the native fused block | Round-to-nearest division µs | Publisher-matched division µs | Modeled floor µs |
|---|---:|---:|---:|
| Image and text modulation projections, biases and slicing | 3.7, 44.2, 1.7, 3.2, 41.1, 1.9 | 3.7, 44.7, 1.8, 3.2, 40.4, 1.9 | <0.1, 36.7, 0.1, <0.1, 36.7, 0.3 |
| Image and text adaptive LayerNorm | 78.3, 7.8 | 78.1, 8.1 | 65.1, 1.7 |
| Image row quantization and merged Q/K/V GEMM | 76.4, 377.4 | 71.4, 374.8 | 40.7, 335.1 |
| Widen Q, Q bias, widen K, K bias, widen V | 49.8, 67.2, 53.4, 68.5, 52.1 | 49.0, 67.9, 53.5, 67.2, 53.7 | 48.8, 65.1, 48.8, 65.1, 48.8 |
| Image Q/K normalization with V bias, then Q and K rotary | 213.7, 78.1, 76.2 | 213.3, 78.2, 75.1 | 195.3, 66.5, 66.5 |
| Text input pack, Q GEMM, Q bias, K GEMM, K bias, V GEMM | 3.3, 14.7, 2.3, 12.9, 2.2, 12.2 | 3.4, 14.7, 2.2, 13.0, 2.2, 12.3 | 1.3, 7.4, 1.7, 7.4, 1.7, 7.4 |
| Text Q/K normalization with V bias, then Q and K rotary | 6.4, 2.6, 2.4 | 6.4, 2.6, 2.4 | 5.1, 1.7, 1.7 |
| Joint Q/K/V assembly, cuDNN SDPA, output split | 257.6, 1,308.1, 105.0 | 257.8, 1308.6, 105.0 | 250.5, 1,138.0, 99.8 |
| Image output row quantization, GEMM, widening and bias | 68.7, 123.6, 49.5, 67.1 | 63.4, 126.0, 48.8, 68.4 | 24.4, 111.7, 48.8, 65.1 |
| Text output pack and GEMM | 3.5, 14.4 | 3.4, 14.2 | 1.3, 7.4 |
| Image and text gated residuals, image LayerNorm | 98.6, 5.1, 80.9 | 98.5, 5.1, 81.6 | 97.7, 3.4, 65.1 |
| Image MLP row quantization, expansion, fused bias/GELU/cast, down projection, widening and gated residual | 77.2, 505.1, 544.3, 497.7, 48.1, 134.6 | 71.6, 500.2, 444.6, 502.1, 49.1, 134.4 | 40.7, 446.8, 358.1, 446.8, 48.8, 130.2 |
| Text LayerNorm, pack, expansion and bias/GELU | 8.0, 1.9, 38.5, 9.4 | 8.1, 1.9, 38.8, 9.6 | 1.7, 1.3, 28.2, 11.9 |
| Text MLP down projection with split-K reduction, then gated residual | 42.4 + 4.8, 3.7 | 42.4 + 4.8, 3.7 | 27.0, 3.4 |

On these captured inputs, 20% higher throughput than the 3.988 ms compiled mixed E4M3 block requires 3.323 ms. The visible FP8 schedule’s 4.61 ms modeled floor exceeds that budget by about 1.29 ms. The 4.612 ms compiled BF16 block is a separate precision control. A packet that keeps both large MLP intermediates private could remove 805 MB of FP32 stores per block invocation (about 260 µs at calibrated bandwidth). Additional savings require eliminating Q/K/V widening and assembly traffic or reducing the attention cost. With publisher-matched division, the four FP8 GEMMs together take 1.503 ms against a combined 1.340 ms floor.

The experimental compiler option `--image-row-e4m3 OBJECT` embeds the CMake `edit_row_e4m3_cubin` object digest and six projection program roles. Add `--image-row-e4m3-gelu` to select the fused producer. The H100 fixture used `--image-size 1024x1024 --image-reference-tokens 4096 --seq 214 --block 0 --batch 1`. Both packets passed 46/46 Lean program checks. A different object under the same filename was rejected before launch.

### Edit-2511 private MLP intermediates for a complete block

On the real 1024² blue-background first-block fixture, the compiler proved that the 8192×12288 biased expansion and GELU activation were absent from the public output streams and had no later consumers after contraction. The opt-in `--image-row-e4m3-private` mode emits that proof’s program role. A complete forward can pass the activation to the contraction as E4M3 plus per-row FP32 scales. A prefix or a request for either wide activation selects the visible producer. Ordinary packets retain the existing contract.

| Warm complete graph, H100 | First median ms | Repeat ms |
|---|---:|---:|
| Native E4M3 with visible bias/GELU | 5.355 | 5.355 |
| Native E4M3 with private bias/GELU | 5.172 | 5.167 |
| Compiled Diffusers E4M3 with fused GELU, same fixture | 3.988 | — |

The native comparisons used 25 replays in ABBA order. Both final streams matched the frozen native baseline byte-for-byte. Requesting the two wide tensors reproduced all 100,663,296 FP32 values in each tensor at both the 40-program prefix and the completed 46-program block. Five Nsight graph replays confirmed which producer ran, including the unobserved prefix.

| Operation | Device µs | Roof µs | Fraction of ceiling |
|---|---:|---:|---:|
| Packed image QKV E4M3 GEMM | 377.3 | 335.1 | 89% |
| Image output E4M3 GEMM | 122.6 | 111.7 | 91% |
| Image expansion E4M3 GEMM | 509.0 | 446.8 | 88% |
| Image contraction E4M3 GEMM | 491.0 | 446.8 | 91% |
| Visible bias/GELU + row quantization, prefix | 444.1 | 358.1 | 81% |
| Private bias/GELU + row quantization, complete | 265.5 | 97.7 | 37% |

The complete producer eliminated 805,306,368 bytes of FP32 writes. Its minimum traffic is one BF16 input, one E4M3 output, the bias vector and the row scales, measured against 3092.1 GB/s on this H100. The matrix bounds use 1384.2 TFLOP/s. This saved 179 µs at the producer and about 185 µs across the block. The complete native path remained 30% slower than the compiled peer. The result qualifies the standalone full-forward contract. The 60-block serving packet reuses scratch across blocks and requires its own liveness gate.

Inspection of the installed 2,769-program Edit denoiser found the same six projection geometries and shared QKV input in all 60 blocks. Two alternating pairs of wide MLP buffers serve all the blocks. For 58 blocks, the next access to each buffer is a full overwrite with no intervening read. For the last two blocks neither buffer is used again. A whole-denoiser implementation therefore needs a kill-before-read liveness check across the alternating banks and one shared set of working buffers. The current private-block compiler accepts temporaries with no subsequent use.

At 40 Euler steps, two CFG branches and 60 blocks, applying the measured 185.25 µs graph saving to all 4,800 sites would save 0.889 s against a hypothetical otherwise-identical E4M3 denoiser that materialized both wide tensors at every site. The device producer difference alone projects to 0.857 s and the avoided writes to 3.87 TB per image. The installed BF16 denoiser already elides eligible GELU writes. Its measured latency is a separate baseline, and a native 40-step E4M3 time-to-image has not been established.

### Edit-2511 E4M3 across all 60 denoiser blocks

| H100 first joint block, 8,192 image and 214 text rows | Warm ms | Modeled floor or peer ms |
|---|---:|---:|
| Private E4M3 producer, final complete standalone dispatch | 5.176 | 3.988 compiled mixed E4M3 |
| Image QKV, output, MLP up and down GEMMs, sum | 1.50 | 1.34 calibrated FP8 compute floor |
| Private BF16 bias/GELU and E4M3 contraction input | 0.266 | 0.098 minimum HBM traffic |

The opt-in full compiler assigned the six image projections in each block to 240 row-scaled GEMMs with 360 distinct checkpoint weights. The four GEMMs per block share 302 MB of activation, scale and BF16 result storage across the denoiser. Packing the per-block weights adds 6.79 GB of E4M3 values plus row scales. The compiler and loader checked both alternating pairs of MLP temporaries for a full overwrite before their next read. Prefix and intermediate-observation requests retain the materialized path. All 2,769 logical tensor effects passed Lean checks. The measured packet SHA-256 is `c4fbf0abd38452e9b3e048e69519e96db3db03424865f89ecb6942825fb19691`.

| 1024² edit, 40 Euler steps, CFG 4 | Native E4M3 warm s | Native BF16 warm s | Compiled BF16 warm s | Compiled mixed E4M3 warm s |
|---|---:|---:|---:|---:|
| Blue background | 27.049 | 30.937 | 25.190 | 20.968 |
| Copper background | 27.102 | 31.138 | 25.264 | 20.992 |

Each native E4M3 timing is the median of three warm full image requests. All three repeats returned byte-identical pixels and latents. The compiled arms used the same prompts, source pixels and distinct per-case initial noises. The BF16 native timings are prior two-repeat medians for the same installed one-reference bundle. Native E4M3 reduced latency by 12.6% and 13.0% against native BF16, in the native precision-change experiment. Against the compiled mixed E4M3 peer, native E4M3 delivered 22.5% less serial throughput on both prompts.

| Prompt and comparison | Relative latent L2 | RGB MAE /255 | RGB PSNR dB |
|---|---:|---:|---:|
| Blue vs compiled BF16 | 0.02097 | 1.462 | 36.34 |
| Copper vs compiled BF16 | 0.17588 | 5.899 | 22.68 |
| Blue vs compiled mixed E4M3 | 0.02225 | 1.816 | 35.07 |
| Copper vs compiled mixed E4M3 | 0.17050 | 5.624 | 22.76 |

The acceptance gate required both images to reach relative latent L2 ≤0.06, RGB MAE ≤3.5 and PSNR ≥30 dB against compiled BF16. Copper failed all three limits. The explicit compiler experiment is suitable for diagnostic replay. The user-facing precision option and release defaults retain the qualified BF16 path.

### Turbo rectangular cached attention with a partial text prefix

This H100 SXM block has 3,456 target tokens, room for 64 text tokens and no references. Each baseline uses the signed variable-prefix packet sequence. The candidate casts the live keys and values into contiguous BF16 memory for cuDNN. It retains all target queries. The ABBA comparison reuses the same weights and real activation tensors and times 15 graph replays in each arm.

| Live text rows | Previous Plow ms | Compact Plow ms | Relative L2 vs previous |
|---:|---:|---:|---:|
| 1 | 13.204 | 3.517 | 0.00341 |
| 17 | 13.212 | 3.518 | 0.00341 |
| 63 | 13.224 | 3.517 | 0.00337 |

Against a separately captured compiled Diffusers first block with 17 live rows, Plow took 3.510 ms versus 3.003 ms. Relative L2 across all 14,155,776 output coordinates was 0.00860. The 20% throughput target for this block is 2.503 ms.

For the same packet in the zero-input roofline benchmark, 20 replays gave 3.296 ms against a modeled 3.280 ms floor. Six profiled replays contained 26 kernels and two device copies with a median device span of 3.346 ms. The floor uses the calibrated 763 BF16 TFLOP/s and 3,092.1 GB/s HBM rate. Some projection shapes exceed the calibration GEMM rate. The table gives independent kernel medians, so their sum can differ from the graph median.

| Program | Physical operation | Floor µs | Measured µs | Floor / measured |
|---:|---|---:|---:|---:|
| 0 | Input RMS normalization and modulation | 54.9 | 68.6 | 80% |
| 1 | FP32 to BF16 input cast | 27.5 | 29.3 | 94% |
| 1 | cuBLASLt projection | 152.0 | 140.1 | 108% |
| 2 | Plow rounded head normalization | 54.9 | 59.2 | 93% |
| 3 | Plow rotary | 37.2 | 44.7 | 83% |
| 4 | cuBLASLt projection | 152.0 | 140.1 | 108% |
| 5 | Plow rounded head normalization | 54.9 | 58.0 | 95% |
| 6 | Plow rotary | 37.2 | 45.7 | 81% |
| 7 | cuBLASLt projection | 152.0 | 141.2 | 108% |
| 8 | Plow BF16 rounding | 36.6 | 37.5 | 98% |
| 10 | Interleaved prefix copy | 0.7 | 15.4 | 4% |
| 11 | CUDA D2D copy | 36.6 | 39.5 | 93% |
| 12 | Interleaved prefix copy | 0.7 | 12.0 | 6% |
| 13 | CUDA D2D copy | 36.6 | 38.8 | 94% |
| 14 | Q cast | 27.5 | 30.0 | 91% |
| 14 | K prefix cast | 0.1 | 1.9 | 7% |
| 14 | K target cast | 27.5 | 30.4 | 90% |
| 14 | V prefix cast | 0.1 | 1.8 | 7% |
| 14 | V target cast | 27.5 | 29.2 | 94% |
| 14 | cuDNN SDPA | 257.7 | 329.5 | 78% |
| 14 | Plow attention output and projection pack | 36.6 | 37.6 | 97% |
| 16 | cuBLASLt projection | 152.0 | 140.6 | 108% |
| 17 | Gated residual, RMS normalization and modulation | 128.2 | 138.4 | 93% |
| 18 | FP32 to BF16 input cast | 27.5 | 29.7 | 92% |
| 18 | cuBLASLt projection | 911.9 | 802.9 | 114% |
| 19 | Plow split SwiGLU | 302.2 | 313.6 | 96% |
| 20 | cuBLASLt projection | 456.0 | 399.1 | 114% |
| 21 | Gated residual | 91.6 | 95.4 | 96% |

The two prefix copies took 27.4 µs at a combined 1.4 µs floor. The two target copies took 78.3 µs, and packing the two target tensors added 59.6 µs. Combining these operations could reduce traffic. Even eliminating that entire cost would leave the block above 2.503 ms. The MLP expansion and contraction account for 1.20 ms, and its SwiGLU handoff spends 314 µs against a 302 µs floor.

At eight steps with true CFG 2, the sampler evaluates separate positive and negative conditions. Only cached passes select compact attention. Both workers used the same raw prompt pair and starting noise in each row. Three warm trials per worker include prompt conditioning, denoising and the RGBA decoder.

| Size and positive rows | Prior Plow ms | Compact Plow ms | Compiled Diffusers ms | Latent relative L2 | RGBA PSNR dB |
|---|---:|---:|---:|---:|---:|
| 1152×768, 64 rows | 4625.7 | 2487.2 | 1785.5 | 0.01922 | 37.85 |
| 1152×768, 17 rows | 7171.5 | 2893.3 | 1792.2 | 0.05266 | 33.83 |
| 768×1152, 64 rows | 4642.0 | 2487.7 | 1802.9 | 0.02376 | 35.51 |
| 768×1152, 17 rows | 7170.0 | 2912.3 | 1862.2 | 0.02074 | 37.77 |

### Turbo rectangular extraction with live causal text

The first denoising call extracts text keys and values. At 17 live text rows in a 64-row packet, the text segment stays causal, and each target query attends to the live text and all 3,456 image rows. The previous block used dense masked attention. Its two medians were 15.367 and 15.369 ms. Compact extraction took 3.834 and 3.825 ms, versus 3.018 ms for compiled Diffusers on the exact 17-row input. The packet received the same live activations and rotary phases with padding inserted before the image. Against the publisher, relative L2 was 0.01029 over live text outputs, 0.00952 over all target outputs and 0.00420 over all live prefix K/V coordinates.

The 20-replay zero-input block median was 3.601 ms against a modeled 3.391 ms. Nsight recorded 27 kernels and three device copies on each of six graphs. The median graph span was 3.634 ms. Floors use the same H100 calibration as the cached block.

| Program | Physical operation | Floor µs | Measured µs | Floor / measured |
|---:|---|---:|---:|---:|
| 0 | Input RMS normalization and modulation | 56.0 | 70.2 | 80% |
| 1 | FP32 to BF16 input cast | 28.0 | 29.2 | 96% |
| 1 | cuBLASLt projection | 154.8 | 155.7 | 99% |
| 2 | Plow rounded head normalization | 56.0 | 59.4 | 94% |
| 3 | Plow rotary | 37.9 | 45.5 | 83% |
| 4 | cuBLASLt projection | 154.8 | 155.8 | 99% |
| 5 | Plow rounded head normalization | 56.0 | 59.0 | 95% |
| 6 | Plow rotary | 37.9 | 46.5 | 81% |
| 7 | cuBLASLt projection | 154.8 | 155.1 | 100% |
| 8 | Plow interpreter | 38.7 | 117.2 | 33% |
| 10 | Plow interpreter | 1.4 | 37.6 | 4% |
| 11 | CUDA D2D copy | 0.7 | 1.7 | 39% |
| 12 | CUDA D2D copy | 36.6 | 40.0 | 91% |
| 13 | Q cast | 27.5 | 29.9 | 92% |
| 13 | K prefix cast | 0.1 | 1.9 | 7% |
| 13 | K target cast | 27.5 | 29.2 | 94% |
| 13 | V prefix cast | 0.1 | 1.9 | 7% |
| 13 | V target cast | 27.5 | 29.2 | 94% |
| 13 | cuDNN SDPA | 257.7 | 328.8 | 78% |
| 13 | output cast | 27.5 | 26.8 | 102% |
| 14 | CUDA D2D copy | 36.6 | 39.4 | 93% |
| 15 | Plow BF16 rounding | 37.3 | 39.0 | 96% |
| 16 | FP32 to BF16 input cast | 28.0 | 30.8 | 91% |
| 16 | cuBLASLt projection | 154.8 | 157.0 | 99% |
| 17 | Gated residual, RMS normalization and modulation | 130.6 | 138.9 | 94% |
| 18 | FP32 to BF16 input cast | 28.0 | 30.4 | 92% |
| 18 | cuBLASLt projection | 928.8 | 838.4 | 111% |
| 19 | Plow split SwiGLU | 307.7 | 318.5 | 97% |
| 20 | cuBLASLt projection | 464.4 | 428.3 | 108% |
| 21 | Gated residual | 93.3 | 96.0 | 97% |

With both extraction and reuse compacted, three warm eight-step CFG 2 runs per worker gave the following complete-image medians. Each image had 221,184 finite latent values.

| Size and positive rows | Prior Plow ms | Compact Plow ms | Compiled Diffusers ms | Prior/current Plow speedup | Latent relative L2 | RGBA PSNR dB |
|---|---:|---:|---:|---:|---:|---:|
| 1152×768, 64 rows | 4625.7 | 2134.4 | 1785.5 | 2.17× | 0.01923 | 37.85 |
| 1152×768, 17 rows | 7171.5 | 2183.1 | 1792.2 | 3.29× | 0.02649 | 38.25 |
| 768×1152, 64 rows | 4642.0 | 2134.6 | 1802.9 | 2.17× | 0.02325 | 35.47 |
| 768×1152, 17 rows | 7170.0 | 2169.7 | 1862.2 | 3.30× | 0.02992 | 34.72 |

On the 1152×768, 17-row case, the 20% throughput target is 1.494 s. At the cached block’s 3.280 ms modeled floor, the 448 cached block executions alone cost 1.469 s. This leaves 25 ms for both initial extractions, text encoding, sampling and VAE decoding. Closing that gap requires reducing work or bytes within the repeated block.

The host builds a dense FP32 mask only when the backend needs the variable-prefix fallback. At 3,456 target rows plus 64 text slots, each skipped mask saves a 49,561,600-byte allocation and upload. Two short CFG prompts save 94.5 MiB of host-to-device mask traffic per image. In the combined runtime, every final latent and PNG matched the four compact-extraction trajectories byte-for-byte. Warm medians were 2.117 and 2.133 s at 1152×768 and 2.120 and 2.132 s at 768×1152 (64 then 17 positive text rows).

### Klein one-reference editing against compiled Diffusers

The installed 256×192 Klein profile used 160 text slots, 192 target rows, 144 reference rows and all 16 updates. The H100 workers received the same raw text, reference pixels and initial noise. Each peer run included three warmups and seven measured images. Plow reports the median of seven warm requests after loading and the first image. The peer was Diffusers 0.43.0 on PyTorch 2.13.0, using compiled repeated BF16 transformer blocks and the publisher-configured FP32 VAE for reference encoding and image decoding.

| Initial noise | Plow ms | Compiled peer with FP32 VAE ms | Latent relative L2 | RGB MAE /255 | RGB PSNR dB |
|---|---:|---:|---:|---:|---:|
| Seed 0 | 381.08 | 497.78 | 0.05664 | 1.352 | 37.16 |
| Seed 1 | 379.78 | 479.22 | 0.01779 | 0.621 | 47.09 |

Both images passed the predeclared limits of 0.06 relative latent L2, 3.5/255 mean absolute pixel error and 30 dB PSNR. The separate BF16 VAE comparison gave relative L2 of 0.03359 and 0.02338. These runs used the same reference and prompt, two distinct 24,576-element noise arrays, and one serial worker. They exclude HTTP transport and base64 encoding.

An independent repeat used the installed executable, the same archived noise, five peer warmups and eleven measured images per arm, in reversed seed order. The peer reported BF16 text-encoder parameters, mixed BF16/FP32 transformer parameters, and BF16 initial noise. Inspection of every named parameter after loading the same checkpoint found 86 FP32 Q/K normalization parameters in the transformer. All its other parameters were BF16. The trajectory harness now records those names and the reduced-precision BF16 reduction setting. FP32 matmul precision was highest and cuDNN TF32 was allowed. The VAE parameter dtype is explicit for each peer. The native packet uses operator-specific precision. Its complete arithmetic policy has not been reconciled against either peer. The strict throughput gate is unscored.

| Seed | Native ms | Compiled BF16 VAE ms | Compiled FP32 VAE ms | Latent L2 vs BF16 / FP32 VAE |
|---|---:|---:|---:|---:|
| 0 | 377.56 | 411.60 | 416.91 | 0.05984 / 0.05723 |
| 1 | 377.61 | 416.09 | 414.26 | 0.01885 / 0.01866 |

### Turbo compact cached K/V join at 1152×768

The cached rectangular block can read the interleaved prefix K/V and dense target K/V directly into the wide packet outputs and the BF16 inputs to cuDNN. The full-capacity prefix writes first. The target write replaces padded prefix slots only in the compact cuDNN view. The runtime checks that each narrow buffer can hold the prefix, and uses the existing general route for smaller buffers.

On one H100, incumbents and candidates alternated in ABBA order with 20 warm replays each. At one, 17 and 63 live rows out of 64, all 14,155,776 output elements matched the incumbent byte-for-byte. At 17 rows, incumbent passes took 3.515 and 3.540 ms. Candidate passes took 3.439 and 3.424 ms. Compiled Diffusers took 3.003 ms on the same real-input fixture. A separate zero-input device run took 3.202 ms against a 3.244 ms calibrated floor. Six Nsight graph replays showed 22 kernels and zero device copies, down from 26 and two.

| Program | Physical operation | Measured µs | Floor µs | Floor / measured |
|---:|---|---:|---:|---:|
| 0 | Input RMS normalization and modulation | 68.6 | 54.9 | 80% |
| 1 | Plow input cast | 28.8 | 27.5 | 96% |
| 1 | cuBLASLt projection | 139.1 | 152.0 | 109% |
| 2 | Plow rounded head normalization | 58.7 | 54.9 | 94% |
| 3 | Plow rotary | 45.3 | 37.2 | 82% |
| 4 | cuBLASLt projection | 139.8 | 152.0 | 109% |
| 5 | Plow rounded head normalization | 58.5 | 54.9 | 94% |
| 6 | Plow rotary | 44.9 | 37.2 | 83% |
| 7 | cuBLASLt projection | 138.1 | 152.0 | 110% |
| 8 | Plow BF16 rounding | 37.2 | 36.6 | 98% |
| 14 | Q cast | 30.3 | 27.5 | 91% |
| 14 | Plow prefix KV join and cast | 3.5 | 1.7 | 48% |
| 14 | Plow target KV join and cast | 94.9 | 91.6 | 96% |
| 14 | cuDNN SDPA | 328.5 | 257.7 | 78% |
| 14 | Plow attention output and projection pack | 37.1 | 36.6 | 99% |
| 16 | cuBLASLt projection | 138.8 | 152.0 | 109% |
| 17 | Gated residual, RMS normalization and modulation | 138.8 | 128.2 | 92% |
| 18 | Plow input cast | 29.6 | 27.5 | 93% |
| 18 | cuBLASLt projection | 798.1 | 911.9 | 114% |
| 19 | Plow split SwiGLU | 313.4 | 302.2 | 96% |
| 20 | cuBLASLt projection | 393.2 | 456.0 | 116% |
| 21 | Gated residual | 95.6 | 91.6 | 96% |

The floor uses the original 64-row prefix for the two wide outputs and both BF16 writes. SDPA prices only the 17 live text rows and all 3,456 target rows. Independent operation medians can differ from the graph span.

Five warm end-to-end images per candidate used the same raw positive and negative conditioning, CFG 2 and all eight steps. In each row the new complete latent and PNG matched the preceding compact runtime byte-for-byte.

| Size and positive rows | Prior Plow ms | Fused Plow ms | Compiled Diffusers ms | Plow throughput vs compiled |
|---|---:|---:|---:|---:|
| 1152×768, 64 | 2116.9 | 2100.8 | 1785.5 | -15.0% |
| 1152×768, 17 | 2132.9 | 2102.9 | 1792.2 | -14.8% |
| 768×1152, 64 | 2120.4 | 2098.0 | 1802.9 | -14.1% |
| 768×1152, 17 | 2132.0 | 2101.0 | 1862.2 | -11.4% |

### Edit-2511 projection and QKV costs across all 60 blocks

A one-step Nsight trace of the native E4M3 diagnostic covered both CFG branches. Each projection ran 120 times. The 120 private GELU producers used the row-scaled handoff. No materialized GELU producer ran.

| Operation | Median µs | Calibrated floor µs | Floor / measured |
|---|---:|---:|---:|
| Image QKV projection | 368.1 | 335.1 | 91% |
| Image attention output projection | 121.7 | 111.7 | 92% |
| Image MLP expansion | 500.7 | 446.8 | 89% |
| Image MLP contraction | 485.6 | 446.8 | 92% |
| Private bias, GELU and row-scaled E4M3 conversion | 269.9 | 97.7 | 36% |

Between the QKV and output projections the image-side work included three widening launches at 52.1 µs each, two bias launches at 68.2 µs each, Q/K normalization at 213.9 µs, and two rotary launches at 76.8 µs each. Narrow joint assembly took 150.4 µs at 116 sites, and four sites required the 256.9 µs wide variant. CuDNN attention itself took 1,342.7 µs.

A standalone first-block CUDA experiment reads the merged BF16 QKV projection output and writes the 8,192 image rows directly after the 214 text slots in the three BF16 attention inputs. Each warp handles one 128-channel head. It rounds the biased Q/K before the RMS reduction and preserves the packet’s BF16 gain and rotary rounding points. On captured inputs, all 75,497,472 Q/K/V image values matched the packet. The kernel took 129.9 µs at 64 threads against a roughly 99 µs bandwidth floor. Its production dispatch and full-image quality remain unverified. Even assigning it all the widening, bias, normalization, rotary and narrow assembly above would save about 3.3 s over 4,800 evaluations, before charging for text assembly or the four wide-output sites. That saving would leave the blue image at roughly 23.8 s. A 20% throughput lead against the compiled peer with the same E4M3 projection policy requires 17.47 s (20.968 s / 1.20).

### Edit-2511 two-reference block-30 operand replay

With the positive branch at its real early trajectory boundary, the replay replaced one set of operands at a time with the publisher values. On 32 sampled rows from each of the target and two reference streams, injecting exact joint Q/K/V reproduced all 294,912 sampled context values and all 294,912 sampled attention projection values exactly. Injecting the publisher context independently reproduced the projection. Injecting the publisher MLP input reproduced all sampled GELU and contraction values. With the publisher modulation input alone, the sampled V stream matched exactly but several Q/K values differed. Those differences propagated through attention. The result directs the next precision comparison to the Q/K producers and their incoming residuals. The 40-step two-reference quality gate remains open.

### Klein full-depth rounded rotary parity

The experimental 160-row conditioner with fused BF16-rounded rotary products reproduced all 3,276,800 publisher language-output values for each of four prompts. All four zero-reference latent tensors and PNGs matched the reciprocal-phase, compiled-order native baseline byte-for-byte. Four warm complete trajectory trials per seed gave medians of 317.17, 317.57, 317.13 and 317.76 ms for seeds 42–45. Two one-reference latent tensors and PNGs also matched their reciprocal-phase controls byte-for-byte, at 371.61 and 367.90 ms. These are direct pipeline measurements for the experimental packet. The installed manifest uses the separately qualified conditioner.

### Isolated Klein transformer block precision

On H100, both compiled Diffusers arms used 160 text rows, 192 target rows, zero reference rows, batch one, three warmups and seven timed calls. All nine saved input tensors were identical across arms. Uniform BF16 loaded every block parameter in BF16. Loading the block through the full transformer's BF16 publisher policy retained two FP32 Q/K normalization parameters in each measured block. Each named exception matched the corresponding full-transformer parameter.

| First block of each type | Uniform BF16 parameters, µs | Publisher policy, µs |
|---|---:|---:|
| Text | 426.40 | 385.79 |
| Image | 424.13 | 389.25 |
| Joint | 464.51 | 435.74 |

These timings characterize two Diffusers controls. A Plow comparison must select the control matching its parameter, activation and arithmetic policy. The benchmark records the load mode, parameter dtype exceptions, registered buffer dtypes and math settings alongside each timing.

### Edit-2511 E4M3 projection widening with BF16 bias

| H100 block at 1024², batch one, 214 text and 8192 image rows | Warm block ms | Modeled floor ms | Floor / measured |
|---|---:|---:|---:|
| Private MLP, separate projection widening and bias | 5.173 | ~4.35 | 84% |
| Q, K and attention output with fused widening and bias | 4.969 | ~4.15 | 84% |

Both packets use the same row-scaled E4M3 projections, BF16 projection outputs, FP32 bias addition followed by BF16 rounding, and FP32 storage for downstream programs. They passed strict emission for all 46 programs. In previous / fused / fused / previous order, 31 warmed replays per visit took 5.1733, 4.9702, 4.9683 and 5.1731 ms. The fused block delivered 4.1% higher throughput than the native control. The published mixed-precision Diffusers first block took 3.988 ms on this captured input.

| Physical operation | Separate widening + bias µs | Fused µs | Fused HBM floor µs |
|---|---:|---:|---:|
| Image Q projection output | 49.06 + 68.25 | 49.44 | 48.84 |
| Image K projection output | 52.51 + 68.32 | 52.77 | 48.84 |
| Image attention output projection | 48.93 + 68.48 | 49.09 | 48.84 |

The trace fell from 52 to 49 kernels. Each fused operation reads two bytes and writes four bytes per element plus a 12 KiB bias vector across 8192×3072 values. The minimum time uses 3092.1 GB/s calibrated HBM bandwidth. The block floors use the preceding 4.61 ms visible-producer model, subtracting 0.260 ms for the private MLP and another 0.195 ms for the three eliminated intermediate writes and reads. Both final block streams matched the frozen E4M3 reference byte-for-byte. Prefixes ending immediately before and after the Q bias and the attention output bias also matched.

### Edit-2511 vectorized private GELU and row quantization

| H100 first block, 214 text and 8192 image rows | Control ms | Vectorized ms | Modeled floor ms | Floor / measured |
|---|---:|---:|---:|---:|
| Complete mixed E4M3 denoiser block, 49 kernels | 4.983 | 4.885 | ~4.15 | 85% |

On the captured blue edit, the private image MLP producer reads four BF16 expansion values and four FP32 bias values per thread. It converts two scaled activations per E4M3 instruction and writes them with one 16-bit store. The vector path requires aligned pointers and a width divisible by four. Public bias and GELU outputs use the existing materializing path.

| Standalone producer on the same 8192×12288 expansion | Measured µs | HBM floor µs | Floor / measured |
|---|---:|---:|---:|
| Scalar loads and scalar output stores | 267.42 | 97.69 | 37% |
| Scalar loads and paired output conversion | 257.45 | 97.69 | 38% |
| Vector loads and paired output conversion | 169.75 | 97.69 | 58% |

The HBM floor charges 301,989,888 activation bytes plus the bias and scales at a calibrated 3092.1 GB/s. Each arm had four visits of 40 warmed timings. All 100,663,296 quantized bytes and all 8,192 FP32 row scales matched quantizing the archived visible BF16 activation. The tanh GELU, BF16 rounding, maximum reduction and both FP32 divisions use the original arithmetic.

In control/candidate/candidate/control order, the complete-block medians over 31 warm replays per visit were 4.9787, 4.8940, 4.8767 and 4.9865 ms. The gain was 2.0% in native block throughput. Seven traced replays measured 170.98 µs for the new producer. Both final block streams matched byte-for-byte. Requesting the two wide tensors at 39, 40 and 46 programs reproduced all 100,663,296 FP32 elements of each. Independent qualification replayed all 46 programs. Compiled Diffusers with the same six E4M3 projections measured 3.988 ms on this fixture. The 20% throughput target is 3.323 ms. Whole-image benefit requires a separate timed trajectory.

### Edit-2511 direct image Q/K/V handoff to cuDNN

On H100, the merged image projection fed bias, Q/K RMS normalization, rotary and joint attention input assembly in one kernel. The standalone block also wrote the three visible FP32 joint tensors. The positive blue-background fixture used 1024², batch one, 214 text rows and 8192 image rows. All arms used the same six row-scaled E4M3 image projections, FP32 GEMM accumulation and BF16 projection outputs and attention. The warmed compiled Diffusers block took 3.988 ms on these inputs. Its adaptive normalization keeps scale and shift in FP32 until a final BF16 store. Plow rounds the intervening operations to BF16. The peer time is a latency reference. The strict cross-engine throughput gate is unscored until these arithmetic policies agree.

| Complete standalone block | Warm block ms | Modeled floor ms | Floor / measured | Kernels |
|---|---:|---:|---:|---:|
| Separate Q/K/V preparation, scalar private GELU | 4.979 | ~4.15 | 83% | 49 |
| Direct Q/K/V, scalar private GELU | 4.472 | ~3.63 | 81% | 43 |
| Direct Q/K/V, vectorized private GELU | 4.388 | ~3.63 | 83% | 43 |

Over 31 warmed replays per visit, control/direct/direct/control took 4.9744, 4.4641, 4.4804 and 4.9836 ms. This delivered 11.3% higher block throughput. Direct/combined/combined/direct took 4.4406, 4.4089, 4.3679 and 4.4532 ms. A final release replay measured 4.3885 ms combined, 10.0% longer than compiled Diffusers. A 20% throughput lead requires 3.323 ms.

| Measured work on the standalone block | Median µs over seven replays | Modeled floor µs |
|---|---:|---:|
| Original image widening, bias, Q/K normalization and rotary (six kernels) | 522.69 | 474.78 |
| Original joint assembly, including text | 257.51 | 250.50 |
| Direct image Q/K/V plus text assembly, wide and BF16 outputs | 242.15 | 203.08 |
| Vectorized private GELU in the combined packet | 170.75 | 97.69 |

The direct handoff saved 538.05 µs of traced work. Its wide-output floor charges 627,934,208 bytes at the measured 3092.1 GB/s. This includes the BF16 image projections, FP32 biases, Q/K gains and phases, three text inputs and both output widths. Replacing the original 725.28 µs of modeled work with 203.08 µs gives the ~3.63 ms block floor. Where the multi-block packet can discard the three FP32 joint outputs, the direct kernel's minimum traffic falls to 318,055,424 bytes, or 102.86 µs. This latter figure is a bandwidth bound for an internal layer.

The two new packets each passed all 46 strict program checks. Full image and text outputs matched the frozen E4M3 control byte-for-byte. Comparing visible tensors after programs 7, 13, 28 and 46 also matched, as did both streams with 40 leading text rows trimmed from attention. The existing path handles partial sequences, observed private intermediates and previously emitted objects. The final release trace retained 43 kernels, with 241.67 µs for the direct handoff and 170.85 µs for private GELU.

#### Every launch in the combined Edit block

The final H100 trace below lists all 43 physical launches in execution order. Each time is the median of seven replays. The HBM and matrix-multiply limits use the same hardware calibration and tensor sizes as the earlier trace. The merged Q/K/V handoff includes the observable standalone outputs.

| Launches | Work in launch order | Device time per launch, µs | Modeled floor per launch, µs |
|---|---|---:|---:|
| 1–6 | Image and text timestep projections, biases and slicing | 3.6, 44.2, 1.8, 3.2, 40.6, 1.9 | <0.1, 36.7, 0.1, <0.1, 36.7, 0.3 |
| 7–8 | Image and text adaptive LayerNorm | 77.7, 7.8 | 65.1, 1.7 |
| 9–10 | Image row quantization and merged Q/K/V GEMM | 71.3, 377.4 | 40.7, 335.1 |
| 11–16 | Text input packing, Q GEMM and bias, K GEMM and bias, V GEMM | 2.9, 13.5, 2.2, 12.7, 2.2, 12.3 | 1.3, 7.4, 1.7, 7.4, 1.7, 7.4 |
| 17–19 | Text Q/K normalization and V bias, Q rotary, K rotary | 6.8, 2.7, 2.4 | 5.1, 1.7, 1.7 |
| 20–22 | Direct image Q/K/V and text assembly, cuDNN SDPA, output split | 241.7, 1317.6, 104.7 | 203.1, 1138.0, 99.8 |
| 23–25 | Image output row quantization, GEMM, fused widening and bias | 64.0, 123.4, 49.2 | 24.4, 111.7, 48.8 |
| 26–27 | Text output packing and GEMM | 3.5, 15.5 | 1.3, 7.4 |
| 28–30 | Image and text gated residuals, image adaptive LayerNorm | 97.1, 5.1, 81.7 | 97.7, 3.4, 65.1 |
| 31–33 | Image MLP input quantization, expansion, private bias/GELU/quantization | 70.5, 513.2, 170.8 | 40.7, 446.8, 97.7 |
| 34–36 | Image MLP contraction, widening and gated residual | 495.2, 48.7, 134.3 | 446.8, 48.8, 130.2 |
| 37–40 | Text LayerNorm, packing, MLP expansion and bias/GELU | 7.9, 1.9, 39.2, 9.4 | 1.7, 1.3, 28.2, 11.9 |
| 41–43 | Text MLP contraction and split-K reduction, then gated residual | 42.6, 4.8, 3.7 | 27.0 (shared by 41–42), 3.4 |

The kernel medians sum to 4.333 ms. The unprofiled release block took 4.389 ms. The summed modeled floor is approximately 3.64 ms, or 83% of measured block latency. The two large image adaptive norms and their input quantizers took 149.1 and 152.2 µs. Writing E4M3 and its scales directly would eliminate a 100.7 MB FP32 write and a 100.7 MB read at each site, reducing the modeled traffic floor by about 65.1 µs per site where the wide output is private. This traffic bound assumes the same required outputs. The 3.323 ms target requires about 1.065 ms of measured improvement and at least 0.31 ms of work removed from this schedule’s modeled floor.

### Edit-2511 two-reference Q/K rotary precision at block 30

The positive branch replay used the archived publisher modulation input, 12,384 image rows (target and two references), the original BF16 projections and 24 heads of width 128. At the 96 sampled image rows, the packet's Q/K differed from the publisher in 6/294,912 Q values and 8/294,912 K values. Replaying the packet's head RMS reduction, BF16 gains, phase table and separately rounded FP32 rotary products on the publisher projection reproduced every sampled native Q and K value. V already matched.

Using the publisher normalization and phase table, the full-row test isolated the complex multiply. For `(a + ib)(c + id)`, accumulating `a*c` onto rounded `-(b*d)` and `a*d` onto rounded `b*c` with FP32 fused multiply-add followed by BF16 conversion reproduced all 76,087,296 publisher Q/K outputs. With separate FP32 products followed by addition or subtraction, 366 Q values and 407 K values differed. Reversing which product was fused also produced differences. This identifies an arithmetic difference on a real block. The complete two-reference trajectory still requires an end-to-end quality gate.

### Edit-2511 fused projection bias at 40 steps

| 1024² edit, CFG 4, one reference | Previous Plow s | Fused Plow s | Native throughput gain | Compiled mixed E4M3 s | Fused Plow throughput vs peer |
|---|---:|---:|---:|---:|---:|
| Blue background | 27.057 | 26.109 | +3.63% | 20.968 | −19.69% |
| Copper background | 27.006 | 26.117 | +3.41% | 20.992 | −19.62% |

The H100 replay used one executable, fixed noise per fixture and three warm timings per arm. Blue ran previous then fused; copper ran fused then previous. Cold loading was excluded. The compiled timings are the existing same-input mixed-precision reference measurements. The last column reports the observed timing ratio. The copper block replay below identifies a material adaptive-normalization precision difference, so these ratios do not qualify the strict throughput gate. Across the two complete 40,918,614,019-byte native packets, the only difference was the kernel-object hash in pipeline metadata. All 2769 program effect requests matched in order. The fused packet SHA-256 is `15b091cc2083e6895a6e4906758c95f2fca1af7264d7b71581ef2b7176461943`.

The new and old packets reproduced the frozen native latents and PNGs on both edits. Against the compiled mixed-precision peer, blue had latent relative L2 0.02225 and PSNR 35.07 dB. Copper had relative L2 0.17050 and PSNR 22.76 dB. The E4M3 route remains experimental.

Independent qualification replayed all 2,769 programs with zero gaps and a peak resident set of 40,323,004 KiB. Reusing the parsed packet reduced peak memory on the 681 MB first-block control from 1,342,592 to 678,948 KiB, with byte-identical structural qualification results.

### Edit-2511 direct Q/K/V and vectorized GELU across 60 blocks

The 1024² H100 replay used batch one, one reference, 40 denoising steps and true CFG 4. Both Plow arms used the same executable and checkpoint. The control already fused projection widening with bias. The candidate also passed the merged image Q/K/V projection directly to attention and vectorized the private MLP bias, GELU and quantization. The historical compiled Diffusers reference matches the six row-scaled E4M3 image projections, per-row activation scales, per-channel weight scales, FP32 GEMM accumulation and BF16 GEMM outputs. Its compiled adaptive normalization retains FP32 arithmetic through the scale and shift. Plow rounds the intermediate operations to BF16.

| Fixture | Fused-bias control s | Combined Plow s | Plow throughput gain | Projection-matched compiled reference s | Reference time / 1.2 s |
|---|---:|---:|---:|---:|---:|
| Blue background | 26.087 | 23.439 | +11.3% | 20.968 | 17.473 |
| Copper teapot | 26.130 | 23.438 | +11.5% | 20.992 | 17.493 |

Each native result is the median of three warm end-to-end requests, excluding the cold request and model loading. Blue ran control then candidate, and copper ran candidate then control. The compiled references independently measured three timed requests after one warmup per fixture. The arithmetic difference leaves the strict Plow-versus-Diffusers speedup and 20% gate unscored. Relative to the projection-matched time budgets, the combined path would need another 5.97 s on blue and 5.94 s on copper.

Both 40-step candidate latents and PNGs matched the native control byte-for-byte. The existing copper quality gap to compiled Diffusers persists at relative latent L2 0.1705 and RGB MAE 5.62/255. The separate one-step trace also reproduced its archived latent and PNG. Across both CFG branches it recorded 480 E4M3 GEMMs, 120 direct Q/K/V launches, 120 private vector-producer launches and zero materialized GELU outputs.

| Full denoiser, one step | Calls | Median µs | Modeled floor µs | Floor / median |
|---|---:|---:|---:|---:|
| Merged image Q/K/V GEMM | 120 | 362.5 | 335.1 | 92.4% |
| Image attention output GEMM | 120 | 122.6 | 111.7 | 91.1% |
| Image MLP expansion GEMM | 120 | 498.4 | 446.8 | 89.6% |
| Image MLP contraction GEMM | 120 | 477.9 | 446.8 | 93.5% |
| Private bias, GELU and row quantization | 120 | 182.4 | 97.7 | 53.5% |
| Direct Q/K/V at internal narrow sites | 116 | 154.7 | 97.7 | 63.1% |
| Direct Q/K/V at wide sites | 4 | 244.5 | 195.3 | 79.9% |

The Q/K/V rows use minimum image-stream traffic only. The kernel also reads phases, bias, gain and text and writes the active text prefix. The four wide sites correspond to blocks 58 and 59 on each CFG branch. The other floors use the calibrated H100 rates of 1.3842 PFLOP/s for E4M3 and 3.0921 TB/s for HBM. The emitted packet `3be6382ff3396e2f30fe6453b5b914c8e05f2a7c4b03a58903e5278c225541ff` passed strict checks for all 2,769 programs and independent proof replay with zero gaps.

### Edit-2511 two-reference sensitivity to rotary arithmetic

| Step | Unmodified publisher vs archived latent, relative L2 | Separate FP32 rotary products vs archived latent, relative L2 |
|---|---:|---:|
| 1 | 0 | 0.00108 |
| 5 | 0 | 0.00319 |
| 10 | 0 | 0.01741 |
| 20 | 0 | 0.09388 |
| 30 | 0 | 0.31054 |
| 40 | 0 | 0.60503 |

The 1184×896, 40-step eager Diffusers replay reused the same two ordered reference latents, text conditioning, initial noise, weights, schedule, CFG 4 and BF16 outputs. The intervention changed only the arithmetic inside complex rotary multiplication on Q and K. Each arm exercised 9,600 image rotations at 12,384 rows, 4,800 positive-text rotations at 406 rows and 4,800 negative-text rotations at 392 rows. The ordinary publisher arm reproduced the archived result byte-for-byte. Separately rounding each FP32 product before the final add or subtract changed 263,657 of 265,216 final latent values. This is a quality sensitivity test on the publisher and carries no throughput result.

### Edit-2511 host reference RGB to VAE input

| CPU operation, one 1024² source | Previous ms | Candidate ms |
|---|---:|---:|
| Convert the existing 1024² RGB image to three BF16-valued FP32 planes | 5.941 | 1.545 |
| Lanczos resize to 896² and convert to the same plane format | 53.153 | 49.501 |

The host uses each byte to select one of the 256 exact normalized BF16 values. When the image already has the requested dimensions it reads the original RGB buffer directly, avoiding a 3,145,728-byte copy at 1024². A single AMD EPYC 7R13 core ran the original and updated Rust functions in alternating order. Each reported time is the median of four visits, each with 19 measured conversions after four warmups. Both the Bicubic and Lanczos paths reproduced all output bits at both geometries. The media tests cover all 256 byte inputs across the three planes. These times cover CPU preparation before the VAE encoder.

### Edit-2511 host guidance and Euler update

| 4,144 target rows × 64 channels, single host core | Previous passes | Combined row update |
|---|---:|---:|
| Median host time per guided step | 768.77 µs | 672.01 µs |

On the H100 host’s AMD EPYC 7R13, the sampler kept each guided prediction in one 64-value local buffer, rescaled it and applied the Euler update directly to the target. Both arms used identical BF16 rounding points and FP32 summation order. Timings used the same pinned CPU core, 71 samples per visit and four visits per arm in alternating order, with fixture cloning outside the timed region. The change saved 96.76 µs per 4,144-row update. This measures host arithmetic only.

The two-reference 40-step replay checked all 10,608,640 updated latent values using the archived native positive and negative predictions and actual schedule. Both implementations reproduced every native next-state bit. Using the publisher’s positive and negative predictions also produced identical outputs between host implementations across all 40 steps. Both had 45 mismatches against the publisher's corresponding next states. A separate H100 comparison evaluated 165,760 positive and 165,760 guided row norms. The native left-to-right FP32 sum differed on two rounded norms in each group. Summing the two squared values per lane and then reducing 32 lanes in descending power-of-two strides reproduced all 331,520 publisher BF16 norms and all 40 recorded next states on publisher predictions. The byte-preserving host optimization retains the original sum order.

The host can preserve the arithmetic of existing bundles by accumulating the positive and guided squared norms together while keeping their channel order unchanged. On the same 4144 × 64 native capture, the original two reductions took 682.32 µs per guided Euler update. Joint accumulation took 563.68 µs (17.4% lower host latency). Combining accumulation with the earlier BF16 prediction-generation loop instead took 786.82 µs. Each duration is the median over four pinned-core visits of 71 samples. The selected joint accumulation reproduced every original output on all 40 archived native prediction pairs and all 40 publisher pairs.

A separate trial used the 32-lane pairwise reduction in the actual sampler. It reproduced all 10,608,640 recorded publisher next-state values and agreed with H100 on 8,240 additional rows deliberately near BF16 rounding boundaries. Single-reference BF16 blue and copper passed at 40 steps (latent L2 0.01558 and 0.04881, PSNR 40.56 and 38.20 dB). The mixed-precision copper output still missed the quality gate against the fresh mixed peer (0.15243, 23.49 dB). In the 1184 × 896 two-reference trajectory with frozen source conditioning, final latent error changed from 0.25179 to 0.41158 with native source latents and from 0.39024 to 0.35795 with publisher source latents. The shipping host optimization retains the original reduction order.

### Where Plow can gain against the compiled Edit block

At 1024², one reference, 214 text rows and the same mixed E4M3 projection policy, the bias-fused Plow block took 4.969 ms. Its estimated floor was 4.15 ms with those intermediate writes. The compiled block took 3.988 ms. A 20% throughput lead requires 3.323 ms. Even an implementation reaching the 4.15 ms floor needs to remove another 0.827 ms of work to reach that target.

| Opportunity on H100 | Measured work | What Plow can remove |
|---|---|---|
| Image Q/K/V to cuDNN | Six native handoff kernels total 522.6 µs after bias fusion. The join takes 150.4 µs at typical internal sites and 257.7 µs when it must also materialize wide outputs. | A 129.9 µs standalone producer wrote all 75,497,472 image Q/K/V values exactly. Against a typical site the gross bound is 543.1 µs before text assembly and any observable outputs. |
| Private MLP bias, GELU and E4M3 conversion | 267.4 µs in the standalone control against a 97.7 µs minimum-traffic floor. | Four-element loads and two-element conversion reduced the measured producer to 169.8 µs. The first-block A/B measured a 97.3 µs wall-time saving. |
| Four E4M3 matrix multiplications | 1.476 ms total in the whole-denoiser trace against a 1.340 ms calibrated compute floor. | Perfectly reaching that ceiling would recover 0.136 ms. The merged Q/K/V GEMM and the shared input conversion already run in both engines. |
| Timestep modulation during CFG | The two timestep projections took 44.7 and 40.4 µs per block in a captured trace. Both CFG branches use the same timestep inputs. | Reusing the positive branch's projection outputs for the negative branch would save at most 0.204 s per 40-step image before the cost of retaining and reading them. |

The packet describes the shape, tensor consumers and observable outputs before execution. That makes it possible to write an intermediate directly into its next library input when the wide tensor has no other reader. The same proof is required to combine adaptive LayerNorm with the next row quantizer or send attention output directly to the next projection. These savings share some memory traffic and require a combined block measurement. At image scope the target is 17.47–17.49 s against the 20.97–20.99 s mixed peers. Count a win only after the fixed-noise latent and decoded-image gates pass.

The same arithmetic substitution also ran through the native 40-step two-reference denoiser. Both arms replayed the original prompt embeddings, initial noise, reference tensors and scheduler from the corresponding earlier control. Against the publisher final latents, native-source relative L2 rose from 0.251787 to 0.425645. Publisher-source relative L2 rose from 0.390236 to 0.478487. The ordinary first-block and one-reference improvements therefore cannot qualify the two-reference profile. Both two-reference arms exceeded its 0.10 latent limit.

### Edit-2511 single-reference rotary arithmetic over 40 steps

The same 1024² source, prompt, noise, CFG 4 and 40-step schedule ran through the complete native pipeline. A diagnostic runner changed the Q/K complex multiply in 240 rotary programs to the publisher order, with one FP32 fused multiply-add per component before rounding to BF16. It used the earlier bias-fused E4M3 packet with the separate Q/K/V handoff. No other denoiser or conditioning arithmetic changed. Each row compares the final native latents and RGB image to the same reference.

| Edit and image reference | Separate FP32 products, latent relative L2 | Publisher FMA, latent relative L2 | Publisher FMA, RGB MAE / 255 | Separate products → FMA, PSNR dB |
|---|---:|---:|---:|---:|
| Blue, freshly compiled E4M3 | 0.02479 | 0.02331 | 2.458 | 35.10 → 34.50 |
| Copper, freshly compiled E4M3 | 0.17114 | 0.03832 | 2.362 | 22.80 → 34.88 |
| Blue, archived compiled BF16 | 0.02097 | 0.02401 | 1.719 | 36.34 → 35.85 |
| Copper, archived compiled BF16 | 0.17588 | 0.03720 | 2.166 | 22.68 → 35.95 |

Both diagnostic images passed the predeclared latent L2 ≤0.06, RGB MAE ≤3.5/255 and PSNR ≥30 dB limits against both references. Independent comparisons against the archived E4M3 reference also passed. The BF16 reference is a quality control. The qualified packet encodes separate FP32 products. Shipping the changed math requires an explicit packet contract and verification of both the ordinary rotary and compact Q/K/V routes. These quality measurements and the compact Q/K/V latency measurements came from different binaries.

### Reproducing the compiled row-scaled E4M3 Edit reference

Both the ordinary BF16 benchmark and the tuned E4M3 benchmark load the publisher Edit Plus pipeline. They call `pipe.transformer.compile_repeated_blocks(dynamic=False)` on the denoiser. At 40 steps and true CFG 4, both positive and negative conditioning pass through 60 transformer blocks at every step, for 4,800 block evaluations per image. The repeated block runs compiled CUDA code, including fused pointwise kernels and vendor GEMM and cuDNN attention calls. The E4M3 benchmark explicitly packs six image projections and installs a Triton quantizer before compiling. The warm image timer includes prompt and reference conditioning, Euler updates, VAE decoding and materialization of an RGB image. Weights, compiled graphs and decoded reference pixels are ready before timing. PNG serialization and HTTP serving are outside the timer.

For the blue 1024² fixture, run the following inside the image-reference environment on H100. `MODEL` names the local Edit-2511 checkpoint and `FIXTURE` contains the original reference PNG, prompt JSON and packed initial noise. Weight packing and compilation occur before the warmed image timings. The flag applies to a complete raw-image Edit trajectory. The isolated block CLI retains its BF16 and publisher-precision modes.

```bash
python scripts/block_layer_bench.py "$MODEL/transformer" \
  --image-whole-denoiser --image-compile-blocks --image-edit-row-e4m3 \
  --image-tokens 214,4096,4096 --batch 1 --image-target-size 1024x1024 \
  --image-sampling-steps 40 --image-guidance-scale 4 --image-negative-prompt ' ' \
  --image-edit-prompt "$(jq -r .prompt "$FIXTURE/prompt.json")" \
  --image-edit-reference "$FIXTURE/reference.png" --image-noise "$FIXTURE/input.noise.f32" \
  --warmup 1 --iters 3 --image-fixture "$OUTPUT/fixture" --out "$OUTPUT/peer.json"
```

The report records the six image projections in each of 60 blocks, 240 E4M3 weight buffers, per-input-row and per-output-channel FP32 scales, FP32 accumulation with fast accumulation disabled, BF16 GEMM outputs, BF16 attention inputs, and the original text encoder, text-stream and VAE precision. The custom Triton MLP kernel explicitly rounds the expansion bias result and GELU output to BF16. Rounding at the other bias additions depends on the compiled consumers. The 214- and 209-text-row compiled graphs both selected cuDNN SDPA.

On the first captured positive block, the CLI and original reference agreed bit-for-bit on all 30 comparisons, including packed projection weights and scales, all four quantized inputs and scales, attention Q/K/V and context, and both compiled block outputs. The latter covered 25,165,824 image and 657,408 text coordinates. Each fresh process then generated the full blue edit from identical noise and conditioning. The unchanged reference differed from its archival latent by relative L2 0.02139 and reached 35.18 dB against the archived image. The CLI differed by 0.02316 and reached 35.37 dB. CLI versus the freshly rerun reference measured 0.02325 and 35.09 dB. The single warm timings were 21.028 s for the fresh original and 21.006 s for the CLI. The comparative throughput grid above retains the original three-sample medians.

On the copper fixture with identical source pixels, prompt, initial noise, 40 steps and CFG 4, the portable mixed peer took 20.981, 21.016 and 20.970 s after one warmup (median 20.981 s). Its repeat against the archived mixed peer gave relative latent L2 0.03397, RGB MAE 2.124/255 and PSNR 35.36 dB. Plow E4M3 against the fresh peer gave 0.17114, 5.949/255 and 22.80 dB, beyond the observed repeat difference and outside all three quality limits. Against the archived compiled BF16 image, the fresh mixed peer gave 0.03338, 2.016/255 and 36.30 dB. Plow BF16 against that same BF16 control gave 0.04857, 1.950/255 and 38.16 dB.

### Edit-2511 copper, first block on identical step-zero inputs

The H100 replay used the original 1024² copper edit, one 4096-row target, one 4096-row reference, batch one, timestep 1.0 from the 40-step schedule and CFG 4. The six image projections used row-scaled E4M3 with FP32 scales and accumulation, BF16 projection outputs and BF16 attention inputs. Both branches reproduced the archived compiled transformer's joint image input and text embeddings byte-for-byte. The bias-fused Plow block received the compiled peer's exact image and text streams, SiLU timestep inputs and rotary tables. For the negative branch, Plow left-padded the 209 live text rows to 214 and excluded all five padding rows from joint attention. The table scores live coordinates only.

| Block-zero tensor, Plow vs compiled Diffusers | Positive relative L2 | Negative relative L2 |
|---|---:|---:|
| Final image stream, complete block | 0.010041 | 0.010131 |
| Final text stream, complete block | 0.003211 | 0.003566 |
| Image and text timestep modulation projections | 0 | 0 |
| First image LayerNorm | 0.00001441 | 0.00001441 |
| First text LayerNorm | 0.00001028 | 0.00000607 |
| Image activation after adaptive scale and shift, before E4M3 conversion | 0.003568 | 0.003568 |
| Text activation after adaptive scale and shift | 0.003249 | 0.003247 |
| Image Q after projection and bias | 0.003384 | 0.003384 |

The complete block ran without diagnostic hooks. A separate compiled prefix exposed the internal tensors. The first observed difference was at the BF16 LayerNorm output, with 295 of 25,165,824 image coordinates unequal on each branch. After adaptive scale and shift, 9,250,369 image coordinates differed. The full compiled block's generated kernel uses FP32 Welford statistics and keeps the normalized value, one plus scale, product and shift addition in FP32 until the BF16 output store. The diagnostic prefix also stores a BF16 copy of the normalized value. Replaying the native arithmetic from its captured BF16 norm and modulation parameters, with BF16 rounding after one plus scale, multiplication and addition, reproduced every image and text activation on both branches.

Matching the compiled peer's first adaptive LayerNorm therefore requires carrying FP32 through scale and shift, preserving its reduction order and rounding at the BF16 input to the E4M3 quantizer. A candidate can be gated on these four captured activation tensors and both complete block outputs before rechecking copper pixels. This single-block quality replay does not attribute the 40-step latent error or establish a throughput gain.

The CPU screen replayed the first adaptive LayerNorm on the same 8192 × 3072 image stream for both CFG branches. Each row below compares its final BF16 activation with the compiler diagnostic. The two right columns apply the same CPU E4M3FN encoder to both activations, with one FP32 scale per row, computed as `max(absmax, 1e-12) / 448`. They measure input sensitivity under this encoding.

| Adaptive arithmetic | Unequal BF16 values / 25,165,824 | Relative L2 | Unequal E4M3 bytes / 25,165,824 | Unequal scales / 8192 |
|---|---:|---:|---:|---:|
| Captured Plow output | 9,250,369 | 0.00356834 | 1,091,081 | 401 |
| Captured peer BF16 normalization, FP32 scale and fused multiply-add | 6,866,022 | 0.00311137 | 758,646 | 250 |
| Plow-style two-pass row statistics, FP32 normalization and affine, one BF16 store | 629 | 0.00001001 | 31 | 0 |
| Two-pass FP32 mean and variance, FP32 normalization and affine, one BF16 store | 707 | 0.00001069 | 31 | 0 |

The last variant matched the peer's complete CPU encoding on 8161 image rows. Only 20 of 657,408 positive text values and 23 of 642,048 negative text values differed at the final BF16 boundary. With the captured Plow output those counts were 228,518 and 223,609. The generated GPU kernel uses a Welford reduction and approximate reciprocal square root. The CPU uses two-pass centered variance and a separate square root and reciprocal. Both paths fuse the FP32 scale multiplication and shift addition.

On the 31 image rows with a differing encoded activation, a common CPU Q projection gave relative L2 0.0002544 for the last variant versus the peer and 0.002879 for the captured Plow activation versus the peer. That CPU projection also differed from the captured GPU peer Q by 0.001368 on the peer's own inputs. Actual cuBLASLt Q parity and subsequent block and pixel effects require an H100 replay.

A deployable route needs a distinct packet precision contract for promoted adaptive LayerNorm. The existing `cuda.layer_mod3072.v1.` contract validates the four ordered instructions, 3072-wide grouped broadcasts, epsilon, distinct buffers and complete dependency chain. Its kernel rounds intermediate results to BF16. Give the promoted route a matching interpreter or reject unsupported execution. Preserve the precision declared for visible intermediates and the final BF16 activation. Direct quantization also requires proof that the wide activation has no other consumer and that each target/reference group selects the correct scale and shift. The CPU screen changed no packet and supplies no latency measurement.

### Copper first-block image adaptive LayerNorm and QKV input conversion on H100

| Isolated producer at 8192 × 3072 | Measured µs | Minimum traffic MB | HBM floor µs | Floor / measured |
|---|---:|---:|---:|---:|
| Plow incumbent adaptive LayerNorm | 84.24 | 201.38 | 65.13 | 77.3% |
| Plow incumbent wide activation to row E4M3 | 69.30 | 125.86 | 40.70 | 58.7% |
| Plow incumbent pair, single graph | 151.26 | 327.24 | 105.83 | 70.0% |
| Promoted FP32 adaptive LayerNorm and subsequent native row cast, single graph | 137.70 | 327.24 | 105.83 | 76.9% |
| Same promoted arithmetic with fused row cast | 50.50 | 125.91 | 40.72 | 80.6% |
| Compiled Diffusers adaptive LayerNorm and row cast, single graph | 104.16 | 176.25 | 57.00 | 54.7% |

Both promoted arms read the captured Plow-wide image stream, selected separate scale and shift for the 4096 target and 4096 reference rows, computed centered FP32 row variance and applied FP32 affine modulation with one BF16 round. Fusion saved 87.21 µs (2.73×) at identical output precision by removing the write and reread of 100,663,296 activation bytes. The fused kernel required 44 registers per thread, 112 bytes of static shared memory and no register spills. The traffic floors use the H100 calibration of 3092.1 GB/s and minimum tensor traffic. Diffusers reads and materializes BF16 tensors where the split Plow arms read and materialize BF16 values in four-byte slots. Four visits per arm comprised eight warm and 24 CUDA-event-timed graph launches each. Allocations and transfers preceded timing.

The original Plow adaptive kernel and the compiled Diffusers Welford kernel each reproduced their corresponding captured activation exactly. The replay used the tuned peer's compiled 3072-wide Triton quantizer. The two promoted implementations produced identical E4M3 bytes and FP32 row scales. Against Diffusers the fused candidate differed at 29 of 25,165,824 E4M3 values and matched all 8192 scales. The incumbent differed at 1,091,007 values and 401 scales. This isolated image-stream result covers the producer preceding block-zero QKV. Complete block latency, downstream QKV parity and pixel quality for this arithmetic require separate gates.

### Edit-2511 promoted adaptive LayerNorm and E4M3 input in the complete block

| H100 block 0, copper fixture | Promoted split ms | Promoted fused ms | Native throughput gain | Modeled block floor, split / fused ms | Floor / measured, split / fused |
|---|---:|---:|---:|---:|---:|
| Positive, 214 active text rows | 4.3719 | 4.2653 | +2.50% | 3.637 / 3.572 | 83.2% / 83.7% |
| Negative, 209 active text rows | 4.3553 | 4.2716 | +1.96% | 3.637 / 3.572 | 83.5% / 83.6% |

Both native arms used the same promoted arithmetic on the first image adaptive LayerNorm, the same six E4M3 image projections and identical captured step-zero inputs. The 1024² block had 4,096 target rows and 4,096 reference rows. The negative branch trimmed five leading text rows from the 214-row packet at attention. Each row uses two visits per arm in split, fused, fused, split order, with 31 CUDA graph replays per visit in one lease. A separate pair in the same lease compared the previous BF16-intermediate block to the promoted split block. Those times were 4.3600 versus 4.3568 ms on positive and 4.3704 versus 4.3593 ms on negative.

| Image adaptive LayerNorm feeding Q/K/V | Positive µs | Negative µs | Minimum traffic floor µs |
|---|---:|---:|---:|
| Promoted wide output and separate row quantization | 64.4 + 71.6 | 64.4 + 70.8 | 65.1 + 40.7 |
| Promoted direct E4M3 producer | 45.5 | 45.7 | 40.7 |
| Observed intermediates and separate row quantization | 135.4 + 71.6 | 134.9 + 71.7 | 130.3 + 40.7 |

The seven-replay Nsight trace recorded 43 launches for split, 42 for fused and 43 when the caller requested the wide activation. The direct producer removes a 100,663,296-byte activation write and its reread. Its modeled floor was 89% of observed time on both branches at the calibrated 3.0921 TB/s HBM bandwidth. The approximate block floors sum the per-launch estimates in the preceding 43-launch table, replacing the two producer floors on the fused path. Both paths retained the direct Q/K/V launch and private GELU.

| Relative L2 against compiled Diffusers | Previous native | Promoted split and fused |
|---|---:|---:|
| Positive image stream | 0.010041 | 0.009186 |
| Positive text stream | 0.003211 | 0.003228 |
| Negative image stream | 0.010131 | 0.009241 |
| Negative text stream | 0.003566 | 0.003498 |

Promoted split and fused matched byte-for-byte on both final streams at both CFG branches. The portable interpreter matched the same streams. Its normalized values, scale-plus-one, product and modulated activation matched the independent CPU output hashes, as did both optimized paths at the five-program prefix and at the end of the block. Each branch matched all 25,165,824 E4M3 codes and all 8,192 FP32 scale bit patterns between promoted split and fused. Against the compiled Welford reference, 30 codes differed and all scales matched. The image stream moved closer to the compiled reference on both branches. The positive text stream moved slightly farther away. These results cover block zero.

All three independently emitted promoted packets passed strict qualification and replay for 46 programs with zero gaps. An older runtime rejected the qualified role, and an older interpreter rejected the promoted semantics. The final outputs remained readable after execution. A late read of each private intermediate returned an explicit error, and device-pointer lookup returned no address.

#### Remaining traffic after attention and before the image MLP

The seven-replay copper trace on the promoted fused block retained the following image kernels. The traffic estimates use the 3.0921 TB/s H100 calibration, 8,192 × 3,072 image elements and 214 text rows. They count compulsory activation and row-scale transfers. The proposed routes have no complete-block timings.

| Candidate, in execution order | Traced positive / negative µs | Physically removable bytes per eligible internal layer | Reduction in modeled HBM floor |
|---|---:|---:|---:|
| cuDNN output split and image row quantization | 168.71 / 168.64 | 304,619,520 | 98.52 µs |
| Second image adaptive LayerNorm and MLP-input row quantization | 152.99 / 152.45 | 201,326,592 | 65.11 µs |
| Image output projection widening/bias, gated residual, second LayerNorm and MLP-input quantization together | 298.88 / 298.08 | 503,316,480 | 162.78 µs |
| Final image MLP contraction widening and gated residual | 183.42 / 183.68 | 301,989,888 | 97.67 µs |

The third row includes the second row. On the positive branch, writing E4M3 rows and FP32 scales directly from the cuDNN BF16 result would reduce the first pair from 384,094,208 to 79,474,688 minimum bytes (124.22 to 25.70 µs). The current split reads cuDNN output and writes the full joint-wide tensor, both wide slices, and an image BF16 pack. The next kernel rereads the pack. The direct route would retain the text-wide slice, the existing behavior for skipped negative-branch text rows, and BF16 widening/NaN and row-quantization semantics. If a caller observes the joint or image-wide tensor, it must be materialized. Eliminating only the BF16 pack write and read still removes 100,663,296 bytes.

Inspection of all 2,769 programs in the installed 60-block packet found that the next access to each joint-wide attention output, image-wide split, second image AdaLN output, biased image projection, MLP contraction result and both gated products was a new full write in 58 blocks. The remaining two reached packet end. The image residual after attention was read again by the MLP skip in all 60 blocks. The four-operation route therefore retains that residual. Candidate gates must check the actual typed access graph including the next invocation, public outputs, prefixes and observed scratch. The current second AdaLN rounds the normalized value, scale-plus-one, product and final sum to BF16. A promoted arithmetic comparison requires independent compiled captures at this second site. A same-arithmetic fusion comparison can use the current literal values, both CFG branches, all E4M3 codes, every row-scale bit and both final streams.

### Two-reference Edit-2511 with compiled and eager publisher blocks

The 1184×896 H100 fixture used the same two ordered RGB references, starting noise, 40 steps and true CFG 4 throughout. Independent byte comparisons matched the positive and negative prompt embeddings and the joint starting image tensor. The publisher pipeline loaded BF16 weights in its text encoder, transformer and VAE. Regional compilation specialized the repeated block separately for 406 positive and 392 negative text rows, each with 12,384 image rows. In the generated positive and negative functions, Inductor issued 14 multiply-with-bias calls, four complex rotary multiplies and one cuDNN attention call apiece. The functions issued 18 and 17 generated Triton kernel calls respectively. These are source-level call counts.

| Publisher execution | Warm image time, one request (s) | Final latent relative L2 vs eager | RGB MAE vs eager (/255) | RGB PSNR vs eager (dB) |
|---|---:|---:|---:|---:|
| Original eager | 56.496 | 0 | 0 | Exact |
| Repeated blocks compiled at fixed shape | 44.234 | 0.53755 | 19.656 | 16.99 |
| Compiled with eager-style BF16 intermediate casts | 44.095 | 0.54057 | 20.908 | 17.35 |

Each timing followed one warmup. In a separate process, the eager rerun matched its archive at all six checkpoints, and the compiled rerun matched its own earlier final latent bit-for-bit. A second compiled trajectory in the same process gave the same final latent again. Against eager, the compiled latent relative L2 progressed from 0.00131 at step 1 to 0.00503 at step 5, 0.01786 at step 10, 0.08340 at step 20, 0.27193 at step 30 and 0.53755 at step 40. The cast-policy diagnostic used PyTorch 2.13's `TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1`. Its generated adaptive LayerNorm performed explicit BF16 casts after adding one to scale, multiplying and adding shift. This change alone did not restore eager trajectory parity.

The same frozen Plow native image measured latent relative L2 0.25179 and PSNR 24.19 dB against eager, and 0.55680 and 16.47 dB against default compiled Diffusers. With publisher conditioning injected into Plow, the final latent relative L2 was 0.39024 against eager and 0.55199 against compiled. The two-reference profile still exceeds the 0.10 latent limit against each baseline. Both baselines remain identified in quality reports. These single-request timings establish no precision-matched cross-engine throughput result.

#### Explicit complex-FMA rotary on the one-reference copper block

| Promoted AdaLN with complex-FMA rotary, H100 block zero | Positive CFG | Negative CFG |
|---|---:|---:|
| Direct complete block, one visit of 31 warmed replays | 4.2504 ms | 4.2944 ms |
| Same 42-launch modeled block floor / fraction of measured time | 3.572 ms / 84.0% | 3.572 ms / 83.2% |
| Physical launches, direct / with image rotary output inspected | 42 / 48 | 42 / 48 |
| Compact image Q/K/V including FMA rotary, seven-replay median | 241.31 µs | 241.89 µs |
| Compact launch minimum traffic / calibrated HBM floor | 627.93 MB / 203.08 µs | ~627.93 MB / ~203.08 µs |
| Standalone inspected image Q / K rotary, 66.47 µs HBM floor each | 78.02 / 76.03 µs | 77.98 / 76.00 µs |
| Ordinary text Q / K rotary in direct block, 1.74 µs HBM floor each | 2.66 / 2.37 µs | 2.62 / 2.34 µs |

Both CFG branches used the actual first step of the 1024² copper fixture with one reference, 8,192 image rows and 214 text slots. Negative attention skipped five leading slots. The model used six row-scaled E4M3 image projections, promoted first image AdaLN and BF16 attention. The compact producer retained the wide FP32 and packed BF16 outputs required by this standalone block. Its traffic estimate is the existing calibrated direct-QKV floor. Each standalone rotary floor counts a wide read, a wide write and one read of the phase table shared across 24 heads, using 3.0921 TB/s. The ordinary and compact paths used the same complex multiply, with an explicitly rounded FP32 imaginary partial, FP32 FMA and final BF16 conversion of each component. The timings come from one visit per branch. Paired visits with identical arithmetic are needed to measure a throughput change.

| Relative L2 against the compiled Diffusers stream | Separate FP32 rotary products | Complex-FMA rotary |
|---|---:|---:|
| Positive image | 0.00918650 | 0.00918565 |
| Positive text | 0.00322771 | 0.00324164 |
| Negative image | 0.00924082 | 0.00924270 |
| Negative text (209 live rows) | 0.00349800 | 0.00350989 |

The signed block packet `22acf0f4c02cb95e37156dc7eaa8b6a06228cac5546e0720e0a6b34ad6910e78` replayed all 46 strict program certificates without gaps. The CPU oracle used each branch’s actual normalized Q and K plus its phase tables. All 72 final and intermediate tensor byte comparisons matched across image/text Q/K and both branches. The two ordinary text kernels and one compact image kernel appeared in both production traces. Requesting the rotary output invoked all four ordinary kernels. Ordinary, compact, literal and the earlier ABI2 interpreter lacking the optional FMA kernel produced identical final streams. Eight program-prefix readbacks matched their fully materialized counterparts. Against compiled Diffusers, one stream moved closer and three moved farther away. This gate covers a single block and establishes local arithmetic fidelity.

The consolidated runtime at `fccd79739` reproduced all four stream hashes and both observed image-Q prefixes with the same signed packet and CUDA objects. Its positive seven-replay trace retained 42 kernels, including one compact image Q/K/V FMA, two ordinary text FMA rotations, one direct adaptive quantization and the private GELU. Unprofiled seven-replay checks returned 4.2353 ms positive and 4.2365 ms negative. After a complete block, program 6 alone correctly rejected its elided input. The unrelated text program executed, the producer prefix restored the image input, and a new complete block reproduced both outputs in two successive cycles. The pre-FMA host rejected the new rotary role at load. The gated release SHA256 values were `280894368d1eb8b40bbcdf4bc547870d1d9069ad58bb6a5033fd4f21754abce7` for the block runner and `55d7ad8e36c22fdfaaef6c0844e801cae64110daa2f4fdc0fffe011ddd917807` for the CLI.

### Edit joint attention output and row-scaled image projection on H100

The copper positive and negative prompts use the same 1,024² one-reference packet, 214 text rows, 8,192 image rows, six row-scaled E4M3 image projections, promoted image adaptive LayerNorm and complex-FMA rotary. The original split widens the BF16 cuDNN result and packs the image again for row quantization. The candidate emits the image codes and scales directly, widens the text and materializes each wide image or joint result its consumer can observe. Five skipped negative-prompt text rows retain their rounded prior joint values.

| Handoff | Minimum bytes, positive / negative | HBM floor (µs) | CUDA events (µs) | Measured HBM ceiling attained |
|---|---:|---:|---:|---:|
| Original split and row quantization | 384,094,208 / 384,124,928 | 124.22 / 124.23 | 167.74 / 168.47 | 74.1% / 73.7% |
| Both wide tensors private | 79,474,688 / 79,566,848 | 25.70 / 25.73 | 27.83 / 28.24 | 92.4% / 91.1% |
| Joint-wide result retained | 182,767,616 / 182,798,336 | 59.11 / 59.12 | 64.69 / 65.01 | 91.4% / 90.9% |
| Image-wide result retained | 180,137,984 / 180,230,144 | 58.26 / 58.29 | 63.77 / 64.20 | 91.4% / 90.8% |
| Both wide results retained | 283,430,912 / 283,461,632 | 91.66 / 91.67 | 101.92 / 102.27 | 89.9% / 89.6% |

The floor uses the measured H100 bandwidth of 3,092.1 GB/s. Each CUDA-event sample times 48 handoffs, alternating two device buffers that hold the same captured context for that branch. The table reports medians of 11 interleaved samples per implementation. Each option reproduced all 25,165,824 image codes, 8,192 FP32 scale bit patterns, 657,408 text values and every required wide output on both branches. Separate inputs exercised signed zero, subnormals, NaNs, infinities and non-BF16 values in the skipped prefix.

| Complete first block | Control (ms) | Candidate (ms) | Reduction (µs) | CUDA graph launches |
|---|---:|---:|---:|---:|
| Positive | 4.259 | 4.178 | 80.85 | 42 → 41 |
| Negative | 4.289 | 4.183 | 105.80 | 42 → 41 |

The complete block retains both wide outputs. The matched runner used four 31-replay samples per arm in counterbalanced order. Nsight reported 104.93 + 63.84 → 98.53 µs on the positive handoff and 104.99 + 63.84 → 98.53 µs on the negative handoff. Both strict packets replayed the same 46 logical checks. Final streams and observed tensors matched after programs 29, 30, 31, 32, 33 and 46. Resolving the joint, text and image results after execution also matched on a positive → negative → positive sequence in a single runtime.

A separate handoff replay read the typed program and tensor declarations from a qualified 2,769-program denoiser and launched the selected sidecar kernels on captured context. In each complete traversal, 58 sites had a later complete writer before another use and two terminal sites retained both widths. Across six traversals and three partial dispatches, all checked words matched, including early observation of either width and both buffer banks after mask switches. Applying first-block site medians to this inventory projects 8.25 / 8.27 ms lower handoff time per positive / negative denoiser evaluation. A whole-denoiser timing measurement and a fresh matched compiled Diffusers comparison remain open.

### Edit-2511 promoted image normalization across the 40-step trajectory

Each H100 packet promoted the adaptive LayerNorm feeding image Q/K/V in all 60 transformer blocks. The split implementation materialized the BF16-rounded result in FP32 storage and then row-quantized it to E4M3. The fused implementation kept that result in registers when its consumers allowed it. Both used the same FP32 centered reduction, grouped scale and shift, BF16 rounding and FP32 row scales. Both retained direct image Q/K/V and private vectorized MLP bias, GELU and E4M3 conversion.

| Batch one, 1024², one reference, CFG 4 | Split visit medians s | Fused visit medians s | Fused throughput gain | Compiled E4M3 projection reference s | Reference time / 1.2 s |
|---|---:|---:|---:|---:|---:|
| Blue background | 23.287 / 23.288 | 22.870 / 22.856 | +1.86% | 20.968 | 17.473 |
| Copper teapot | 23.315 / 23.313 | 22.908 / 22.940 | +1.70% | 20.992 | 17.493 |

Each visit loaded the packet, generated one cold image and timed three warm generations using identical input pixels, prompt, starting noise, 40 scheduler steps and output resolution. Blue used split, fused, fused, split order and copper reversed it. The throughput gain divides the split median of visit medians by the fused median. The four copper visits ran after the independent packet compiler exited. A preliminary copper sample failed the timing-isolation check and was discarded. For each visit the runner checked all three warm images and latents against its cold output. Both arms also produced byte-identical final latents and PNGs across visits for both fixtures. The generation timer includes both conditioners, denoising and VAE decode. Fixture loading, final PNG encoding and HTTP transport are outside this timer.

The initial streamed run executed zero specialized promoted kernels on both arms because the loader consulted an empty in-memory initializer arena. The corrected loader verified the scalar from the exact bytes used for upload. Both corrected one-step images and final latents matched both preserved literal-fallback runs byte-for-byte. Each stock emit and independent replay qualified 2,769 programs with zero gaps and bound 60 distinct promoted image sites to its selected CUDA object.

| Two denoiser passes, one CFG step | Split calls / median µs | Fused calls / median µs | Per-call minimum traffic floor µs |
|---|---:|---:|---:|
| First adaptive LayerNorm, wide activation | 120 / 65.17 | 0 / — | 65.11 |
| Separate quantizer feeding the first image projection | 120 / 72.26 | 0 / — | 40.72 |
| Fused adaptive LayerNorm and row quantization | 0 / — | 120 / 46.34 | 40.72 |
| Private MLP bias, GELU and row quantization | 120 / 181.22 | 120 / 184.90 | 97.70 |

The direct producer used 87.9% of the calibrated HBM ceiling under the minimum-traffic model. Across the two passes the measured sum of its replaced kernels fell by 10.94 ms. Each arm retained 480 E4M3 GEMMs, 120 direct image Q/K/V launches and 120 private MLP GELU launches. Fusing removed 120 writes and corresponding rereads of a 100,663,296-byte activation per CFG step.

| Final image against compiled Diffusers | Peer arithmetic | Relative latent L2 | RGB MAE / 255 | RGB PSNR dB |
|---|---|---:|---:|---:|
| Blue background | E4M3 projections | 0.03022 | 1.911 | 35.05 |
| Blue background | Publisher BF16 | 0.03406 | 2.047 | 35.73 |
| Copper teapot | E4M3 projections | 0.05083 | 2.392 | 34.64 |
| Copper teapot | Publisher BF16 | 0.05347 | 2.463 | 35.24 |

Both fixtures passed the previously registered publisher BF16 tolerances of relative latent L2 ≤ 0.06, RGB MAE ≤ 3.5 and PSNR ≥ 30 dB. For copper, the earlier direct Q/K/V and vector-GELU control had relative latent L2 0.1705 and RGB MAE 5.62 against the E4M3 projection reference. The compiled E4M3 projection reference uses Welford reduction and retains FP32 in other adaptive scale-and-shift sites. Those operations still differ in Plow, so the strict speedup versus compiled Diffusers and the 20% target remain unscored.

### Edit-2511 combined normalization, rotary and attention output across 60 blocks

The H100 packet combined promoted normalization before image Q/K/V, publisher-style FP32 complex multiply-add for image and text rotary, compact image Q/K/V, the typed attention-output handoff and private MLP bias, GELU and row conversion. The same checkpoint supplied the six image projections with per-channel E4M3 weights, per-row E4M3 activations, FP32 accumulation and BF16 outputs. The text projections and attention retained BF16 inputs. The conditioner and VAE policies, source image, prompts, starting latents, 1024² size, single reference, CFG 4 and 40-step schedule matched the preceding two native controls.

| Fixture | Previous promoted split / fused s | Combined visit medians s | Combined median s | Compiled E4M3 projection reference s | Reference time / 1.2 s |
|---|---:|---:|---:|---:|---:|
| Blue background | 23.287 / 22.863 | 22.296 / 22.341 | 22.319 | 20.968 | 17.473 |
| Copper teapot | 23.314 / 22.924 | 22.373 / 22.373 | 22.373 | 20.992 | 17.493 |

The sequence was blue, copper, copper, blue. Every visit checked its three timed generations against its cold output. The two visits also reproduced identical pixels and latents per fixture. Times exclude cold generation, PNG encoding and HTTP. The earlier native controls used the original rotary arithmetic, so these differences describe the complete configuration. The compiled reference retains a different normalization reduction order and FP32 adaptive operations at other sites. The strict 20% speedup against compiled Diffusers remains unscored. The combined medians exceed the projection-matched reference times by 1.351 s on blue and 1.382 s on copper. The corresponding reference time divided by 1.2 would require another 4.845 s and 4.880 s, respectively.

| Physical operation across one positive and one negative denoiser pass | Calls | Median µs | Modeled floor µs |
|---|---:|---:|---:|
| Promoted adaptive LayerNorm into row-scaled image Q/K/V | 120 | 46.26 | 40.72 |
| Direct complex-FMA image Q/K/V | 120 | 155.63 | 97.7 internal / 195.3 wide |
| Ordinary complex-FMA text Q and K | 240 | 2.51 | 1.7 |
| Attention output to image row quantization, private | 116 | 26.43 | 25.70–25.73 |
| Attention output to image row quantization with observable wide outputs | 4 | 99.02 | 91.66–91.67 |
| Private MLP bias, GELU and row quantization | 120 | 175.15 | 97.7 |

The calibration used 3.0921 TB/s HBM bandwidth. The private context handoff reached 97.2% of that ceiling at its minimum traffic. The direct Q/K/V floors count compulsory image-stream traffic on the two site types.

| Row-scaled E4M3 GEMM | Calls | Median µs | Compute floor µs |
|---|---:|---:|---:|
| Merged image Q/K/V | 120 | 364.13 | 335.1 |
| Attention output | 120 | 123.79 | 111.7 |
| MLP expansion | 120 | 494.00 | 446.8 |
| MLP contraction | 120 | 489.30 | 446.8 |

The independent replay covered all 2,769 programs with zero gaps. Packet metadata declared 60 promoted image normalization sites and 240 typed rotary sites. The one-step trace recorded 480 E4M3 GEMMs. All 120 image attention-output projections consumed the fused handoff, with zero separate 8,192-row BF16 input quantizers or attention-output splits.

| Final image against compiled Diffusers | Peer arithmetic | Relative latent L2 | RGB MAE / 255 | RGB PSNR dB |
|---|---|---:|---:|---:|
| Blue background | E4M3 projections | 0.02302 | 1.603 | 35.16 |
| Blue background | Publisher BF16 | 0.02534 | 1.662 | 36.10 |
| Copper teapot | E4M3 projections | 0.04009 | 2.226 | 35.13 |
| Copper teapot | Publisher BF16 | 0.03479 | 1.955 | 36.31 |

Both fixtures passed the registered publisher BF16 thresholds of relative latent L2 ≤ 0.06, RGB MAE ≤ 3.5 and PSNR ≥ 30 dB. The production recipe defaults to BF16. The measured packet selects the opt-in E4M3 profile.

### Edit-2511 two ordered references, fixed-input text and adaptive-layer controls

The 1184 × 896 BF16 edit used the saved starting noise, a 1024 × 1024 first source and a 584 × 438 second source. The target and ordered sources occupied 4,144, 4,096 and 4,144 image rows. The active positive and negative embeddings matched the publisher input bytes within the native 448-row tensors. The native path masked 42 and 56 leading rows, respectively. Block 30 in each implementation received the same publisher block-29 residuals at step zero, modulation input and rotary phases. The active text lengths were 406 and 392.

For each CFG branch, the publisher projected all active text rows and repeated the six projections after left-padding to 448 rows. Q, K, V, attention output, MLP expansion and MLP contraction were byte-identical after trimming. Running the whole publisher block with all six padded projections also reproduced its complete image and text streams. Replaying the six native projections on their corresponding publisher operands matched all 22,063,104 active output values across both branches exactly. On naturally propagated inputs, native text MLP contraction differed from eager by relative L2 0.00201 / 0.00204. The identical-operand control places the source of that difference upstream of the contraction.

A second experiment changed LayerNorm and adaptive scale/shift on the existing BF16 block. Each selected site normalized its actual residual in FP32, evaluated FP32 scale-plus-one and multiply-add, then rounded to BF16 at the projection boundary. Attention, projections and residual gates kept their original arithmetic. The image retained separate target and reference modulation. For each native second-site intervention, the corresponding native first-site arm supplied the post-attention residual. The regional-compile and eager baselines used the same fixed block inputs.

| Native block 30 intervention | Image L2 vs eager, + / − | Image L2 vs compiled, + / − | Text L2 vs eager, + / − | Text L2 vs compiled, + / − |
|---|---:|---:|---:|---:|
| Original BF16 packet | 0.000684 / 0.000699 | 0.002698 / 0.002450 | 0.000254 / 0.000272 | 0.001979 / 0.001770 |
| First image adaptive site only | 0.002054 / 0.001927 | 0.002652 / 0.002461 | 0.000413 / 0.000540 | 0.001979 / 0.001788 |
| Second image adaptive site only | 0.001885 / 0.001594 | 0.002349 / 0.002265 | 0.000254 / 0.000272 | 0.001979 / 0.001770 |
| Both image and both text adaptive sites | 0.002533 / 0.002087 | 0.002584 / 0.002196 | 0.000975 / 0.001601 | 0.002029 / 0.002094 |

Native image L2 covers the same 32 rows each from the target, first reference and second reference. Text covers every live row. Before the projections, the first image and text adaptive interventions on native operands reproduced the same publisher-side intervention across all 78,538,752 active values. The second image site improved agreement with compiled Diffusers in every sampled source group but increased error against eager in all six group/branch combinations. The independent full publisher block control showed the same tradeoff. On its positive and negative branches, all four interventions changed full image L2 against compiled from 0.002650 / 0.002652 to 0.002375 / 0.002363, while text L2 rose from 0.001980 / 0.001772 to 0.002029 / 0.002094.

These controls rule out padded text GEMM geometry as the source of the observed block discrepancy. The FP32 adaptive intervention missed the joint accuracy criterion, so the two-reference recipe stays experimental. No new 40-step trajectory was justified. The previously measured native image remains at latent L2 0.25179 against publisher eager and 0.55680 against regional compile; the publisher's two execution modes differ by 0.53755 at 40 steps.

### Edit-2511 first-block MLP contraction output and gated residual

The existing one-step trace recorded 120 image MLP contraction outputs. Widening the BF16 GEMM result took 48.50 µs, and the following bias, gated product and residual took 134.64 µs (median per kernel). The GEMM itself took 489.30 µs and remains a separate operation. The optional Edit sidecar reads its BF16 output directly. It preserves all three BF16 round-to-nearest-even boundaries, after the bias addition, grouped gate multiplication and residual addition.

| H100 output handoff, 8192 × 3072 | Minimum bytes | HBM floor µs | Positive / negative copper µs |
|---|---:|---:|---:|
| Existing widen and gate, biased tensor retained | 553,684,992 | 179.06 | 187.10 / 187.86 |
| Direct, both intermediate tensors private | 251,695,104 | 81.40 | 83.67 / 84.00 |
| Direct, biased tensor retained | 352,358,400 | 113.95 | 118.92 / 119.29 |
| Direct, gated tensor retained | 352,358,400 | 113.95 | 119.02 / 119.37 |
| Direct, both intermediate tensors retained | 453,021,696 | 146.51 | 154.95 / 155.34 |
| Existing widen and gate, both retained | 654,348,288 | 211.62 | 222.80 / 223.52 |

The floor uses 3.0921 TB/s and charges the 12 KiB bias and 24 KiB grouped gate once per handoff. Every direct route reads two bytes per GEMM result and four per skip value, and writes four per residual value. Retaining either intermediate costs an additional four-byte store per element. Each measurement is the median of eleven CUDA-event samples of 48 graph handoffs rotating between two input buffers. On the captured inputs, every requested biased value, gated value and residual bit matched the two-kernel control on both branches. The private route reached 96.9–97.3% of its modeled bandwidth ceiling.

| 46-program copper block, 1024², one reference | Old signed sidecar ms | New signed sidecar ms | Nodes | Traced pair → direct µs |
|---|---:|---:|---:|---:|
| Positive | 4.1970 | 4.1541 | 41 → 40 | 182.59 → 113.86 |
| Negative, five masked text rows | 4.1872 | 4.1391 | 41 → 40 | 183.49 → 113.66 |

Four visits per arm each measured 31 warmed replays in counterbalanced order. Both used the same six row-scaled E4M3 image projections, FP32 accumulations, BF16 attention and BF16 projection outputs. The terminal block retained its biased array. The new sidecar increased native block throughput by 1.03% and 1.16%. Relative L2 against the frozen projection-matched compiled copper block was 0.00919 / 0.00924 for the image and 0.00324 / 0.00351 for live text rows. Both native arms produced identical image and text bytes.

The existing full packet declares 58 internal blocks where a later typed contraction overwrites the entire biased array before another read, and two terminal blocks that preserve the array. Hardware replay exercised the private and terminal decisions for blocks 0, 1, 58 and 59, partial sequences and pre-observed bias across both masks. Prefixes of 38, 39, 40, 41 and 46 programs agreed with the control. With 40 steps and two guidance branches, substituting the measured direct handoffs for the traced pair projects about 0.47 s of kernel work saved. A full generation using this handoff has not been timed.

Ordinary and streamed loaders reproduced the same outputs when switching positive → negative → positive and rejected late reads and writes of the private product. Comparing the negative result on a reused graph with a fresh negative graph, all 209 live text rows and the complete image matched. Only the five masked text rows differed, identically under both sidecars. The streamed trace recorded the direct kernel on all three graph runs. The old signed object on the new host and the new signed object on the previous host both reproduced the control. Independent strict replay verified all 46 programs with identical logical checks and no gaps.

### Edit-2511 private MLP GELU register storage experiment

The existing private kernel keeps a BF16 activation row in shared memory while reducing its E4M3 scale. A standalone kernel retained the row in registers. The fixed-width test took 159.34 µs at 256 threads, 215.74 µs at 128 and 161.34 µs at 512, versus 173.02 µs for the control. These launches reserved the same 24 KiB of dynamic shared memory. A separate table lookup took 221.81 µs versus 172.88 µs for its control.

| Matched copper fixture and signed sidecars | Positive control / register candidate | Negative control / register candidate |
|---|---:|---:|
| Isolated CUDA graph handoff, µs | 170.12 / 171.87 | 170.12 / 171.76 |
| GELU node in the complete 40-node graph, µs | 170.88 / 173.44 | 170.88 / 173.38 |
| Complete transformer block, ms | 4.1867 / 4.1882 | 4.1863 / 4.1818 |

The production-shaped candidate preserved the general symbol, launch geometry, alignment fallback, original tanh, both divisions and all BF16 rounding. Its register count rose from 32 to 67 per thread with zero reported local bytes. The other 17 sidecar kernels had identical disassembled instruction sequences. Both copper branches matched every one of the 100,663,296 E4M3 activation bytes and 8,192 FP32 scales against a separate quantization of the observed BF16 activation. Final streams and all taps at programs 38, 39, 40 and 46 also matched. The candidate passed strict replay of all 46 programs. Four counterbalanced visits per arm measured 101 replays each. The GELU node slowed on both branches and the positive block failed the promotion gate. The deployed row sidecar retains the shared-memory implementation.

### Edit-2511 compiled image Q/K arithmetic on the copper block

The compiled E4M3 peer adds the image Q/K biases in FP32 after the merged BF16 QKV GEMM. Its 128-channel RMS computes four contiguous FP32 squares per lane, sums them across 32 lanes and uses the H100 reciprocal square root. Both normalization and gain retain FP32 through complex rotary. V and the joint attention inputs retain their BF16 boundaries. The optional `--image-row-e4m3-compiled-qk` profile signs these operations and rejects unsupported normalization implementations.

The measured operands were the first copper block at step zero, with one 1024² reference, 8,192 image rows and 214 positive or 209 active negative text rows. Substituting the previous arithmetic into the live compiled block changed 10,502,133 Q and 10,453,213 K values out of 25,165,824 rotated BF16 values per operand. On those same projections the revised CUDA arithmetic matched every FP32 gain result and every BF16 rotated Q/K value. Both final compiled image and text streams then matched exactly on both guidance branches. Substituting correctly rounded FP32 square root and reciprocal changed 229 Q and 175 K rotated BF16 values. These comparisons hold the upstream and all downstream compiled operations fixed.

| Substitution into the compiled block | Positive image relative L2 | Negative image | Positive text | Negative text |
|---|---:|---:|---:|---:|
| Previous BF16 intermediate rounding | 0.008425 | 0.008455 | 0.001653 | 0.001755 |
| FP32 intermediates, rounded square root and division | 0.000888 | 0.000878 | 0.000587 | 0.000700 |
| FP32 intermediates, H100 reciprocal square root | 0 | 0 | 0 | 0 |

| Complete native first block | Positive | Negative |
|---|---:|---:|
| Revised arithmetic, materialized → direct, µs | 5,207.2 → 4,039.1 | 5,201.9 → 4,039.3 |
| Separate previous → revised direct visits, µs | 4,049.2 → 4,123.0 | 4,042.0 → 4,060.1 |
| Q/K/V join, previous → revised, µs | 241.86 → 216.51 | 241.57 → 216.39 |
| Final image stream relative L2 to compiled, previous → revised | 0.008432 → 0.003975 | 0.008481 → 0.003996 |
| Final active text stream relative L2, previous → revised | 0.003242 → 0.003402 | 0.003510 → 0.003663 |

Each block entry is the median of four visits per arm and 31 CUDA graph replays per visit. Materialized and direct execution produced identical complete streams on both branches. Direct execution reduced 45 launches to 39. The join reached 90.2% and 90.3% of the 195.3 µs bandwidth floor for the standalone block, which retains both wide and packed attention inputs. Its kernel used 32 registers per thread, down from 48, with zero local allocation in both cases. The block visits showed no speed gain over the previous direct route. The change reduced image-stream error by about 53% and increased text-stream error on both branches. Full-image performance and quality of this option remain unmeasured.

The incoming BF16 image Q and K projections already differed from the compiled peer at 3,531 and 3,509 of 25,165,824 values per operand. For both branches the captured native projections plus the checkpoint biases exactly reproduced the native FP32 bias results. Prefixes covering 7–10 and 12–14 programs preserved both arms’ captured tensors. Resolving a gained Q tensor before full execution selected the 45-launch materialized path on each branch. Streamed loading reproduced the positive final streams and rejected late reads of the elided post-gain Q/K values. The previous host and previous interpreter each reproduced the previous packet’s two final streams and rejected the new packet. The CPU implementation rejected the H100 arithmetic. All three 46-program packets qualified and replayed independently. The direct packet, materialized packet, runner, interpreter and direct row sidecar had SHA-256 prefixes `8edd51db07`, `5598ecaf84`, `d31fb96978`, `974c5dc17b` and `60718f5cbd`.

### Edit-2511 internal block roofline in the 60-layer projection-mixed packet

| CFG branch, 1024², one source | Median first-to-last kernel span | Modeled floor | Floor / span | Median summed kernel time |
|---|---:|---:|---:|---:|
| Positive | 4.042 ms | 3.361 ms | 83.2% | 3.991 ms |
| Negative | 4.167 ms | 3.360 ms | 80.6% | 4.115 ms |

The profiled blue one-step edit used the 60-block configuration that measured 22.319 s on blue at 40 steps. Each cell below is the median of the 58 internal blocks per branch that directly quantized the attention output and kept its wide tensors private. Each of these blocks had 41 launches. The two terminal blocks per branch retained wide outputs. Timings are device timestamps from one full traversal. They describe variation across layers in that traversal. The standalone copper block A/B above measures repeated calls to one layer.

| Operation in launch order | Positive µs | Negative µs | Modeled floor µs |
|---|---:|---:|---:|
| Image timestep pack | 3.7 | 4.0 | <0.1 |
| Image timestep projection | 45.3 | 44.8 | 36.7 |
| Image timestep bias | 1.6 | 1.7 | <0.1 |
| Text timestep pack | 3.2 | 3.5 | <0.1 |
| Text timestep projection | 41.0 | 40.5 | 36.7 |
| Text modulation split | 1.8 | 1.9 | 0.3 |
| Image adaptive norm and QKV quantization | 45.7 | 47.1 | 40.72 |
| Text adaptive norm | 7.6 | 8.2 | 1.7 |
| Image QKV GEMM | 369.0 | 361.0 | 335.1 |
| Text activation pack | 2.8 | 2.9 | 1.3 |
| Text query GEMM | 13.9 | 14.0 | 7.4 |
| Text query bias | 2.3 | 2.3 | 1.7 |
| Text key GEMM | 13.3 | 13.1 | 7.4 |
| Text key bias | 2.2 | 2.3 | 1.7 |
| Text value GEMM | 12.9 | 12.8 | 7.4 |
| Text Q/K norm and V bias | 6.4 | 6.6 | 5.1 |
| Text Q rotary | 2.6 | 2.7 | 1.7 |
| Text K rotary | 2.3 | 2.4 | 1.7 |
| Image Q/K/V norm/rotary and text join | 154.5 | 161.1 | 97.7 |
| Joint attention | 1333.1 | 1473.0 | 1138.0 / 1136.6 |
| Joint context to output-projection input | 25.9 | 27.4 | 25.7 / 25.73 |
| Image output GEMM | 123.2 | 124.3 | 111.7 |
| Image output bias and widen | 48.7 | 48.8 | 48.8 |
| Text output pack | 3.3 | 3.3 | 1.3 |
| Text output GEMM | 15.9 | 15.9 | 7.4 |
| Image attention gated residual | 97.1 | 97.1 | 97.7 |
| Text attention gated residual | 5.0 | 5.1 | 3.4 |
| Image MLP adaptive norm | 81.9 | 86.6 | 65.1 |
| Image MLP input quantization | 71.3 | 73.5 | 40.7 |
| Image MLP expansion | 500.2 | 487.8 | 446.8 |
| Image bias GELU and row quantization | 172.0 | 192.8 | 97.7 |
| Image MLP contraction | 492.7 | 487.3 | 446.8 |
| Image contraction widening | 48.5 | 48.5 | 48.8 |
| Image contraction bias and gated residual | 134.7 | 134.6 | 130.2 |
| Text MLP adaptive norm | 7.8 | 8.4 | 1.7 |
| Text MLP input packing | 1.9 | 2.0 | 1.3 |
| Text MLP expansion | 39.5 | 39.2 | 28.2 |
| Text bias GELU and packing | 6.2 | 6.6 | 5.1 |
| Text MLP contraction, split-K reduction | 40.5 + 4.7 | 40.2 + 5.1 | 27.0 combined |
| Text MLP gated residual | 3.7 | 3.7 | 3.4 |

The estimates use H100 calibration of 3.0921 TB/s for HBM, 763.0 TFLOP/s for BF16 matrix multiplication and 1,384.2 TFLOP/s for E4M3. The Q/K/V handoff floor counts compulsory image traffic. Reduction, instruction, cache and launch costs affect the attainable times. The two branches selected the same cuDNN kernel symbol. Their 140 µs difference in attention time is an observation from this traversal. A fixed-clock, interleaved replay would be needed to attribute it to the five-row difference in live text.

### Edit-2511 contraction and residual fusion across all 60 blocks

| H100 internal block, 1024², one reference | Candidate span | Calibrated floor | Floor / span | Previous span |
|---|---:|---:|---:|---:|
| Positive, 8,406 live rows | 4.015 ms | 3.264 ms | 81.3% | 4.042 ms |
| Negative, 8,401 live rows | 4.065 ms | 3.262 ms | 80.2% | 4.167 ms |

One complete denoising update produced 120 physical block traces, with 40 kernel launches per block on both CFG branches, down from 41. Of the 120 contraction epilogues, 116 wrote only the final residual and four preserved externally observable intermediates. The signed packet passed all 2,769 strict program checks and independent replay. Timings are medians over the 58 internal blocks per branch. The previous spans come from a separate trace on the same fixture. The isolated block ABBA and complete-image latency measurements use separate repeated calls.

| Operation | Positive µs | Negative µs | Calibrated floor µs, positive / negative |
|---|---:|---:|---:|
| Image timestep pack | 3.94 | 4.06 | 0.01 |
| Image timestep projection | 45.22 | 44.69 | 36.7 |
| Image timestep bias | 1.66 | 1.66 | 0.05 |
| Text timestep pack | 3.42 | 3.49 | 0.01 |
| Text timestep projection | 41.06 | 40.51 | 36.7 |
| Text modulation split | 1.82 | 1.86 | 0.3 |
| Image adaptive norm and QKV quantization | 46.43 | 47.09 | 40.72 |
| Text adaptive norm | 7.95 | 8.16 | 1.7 |
| Image QKV GEMM | 364.22 | 363.65 | 335.1 |
| Text activation pack | 2.88 | 2.91 | 1.3 |
| Text query GEMM | 13.97 | 13.94 | 7.4 |
| Text query bias | 2.32 | 2.34 | 1.7 |
| Text key GEMM | 13.54 | 12.98 | 7.4 |
| Text key bias | 2.27 | 2.3 | 1.7 |
| Text value GEMM | 13.1 | 12.78 | 7.4 |
| Text Q/K norm and V bias | 6.58 | 6.59 | 5.1 |
| Text Q rotary | 2.69 | 2.69 | 1.7 |
| Text K rotary | 2.4 | 2.4 | 1.7 |
| Image Q/K/V norm/rotary and text join | 158.72 | 160.86 | 97.7 |
| Joint attention | 1,419.83 | 1,455.46 | 1,138 / 1,136.6 |
| Joint context to output-projection input | 27.01 | 27.25 | 25.7 / 25.73 |
| Image output GEMM | 124.43 | 124 | 111.7 |
| Image output bias and widen | 48.7 | 48.75 | 48.8 |
| Text output pack | 3.33 | 3.34 | 1.3 |
| Text output GEMM | 16.19 | 15.97 | 7.4 |
| Image attention gated residual | 97.06 | 97.06 | 97.7 |
| Text attention gated residual | 5.06 | 5.07 | 3.4 |
| Image MLP adaptive norm | 84.85 | 86.51 | 65.1 |
| Image MLP input quantization | 72.66 | 73.66 | 40.7 |
| Image MLP expansion | 496.32 | 488.69 | 446.8 |
| Image bias GELU and row quantization | 186.56 | 190.42 | 97.7 |
| Image MLP contraction | 486.48 | 489.74 | 446.8 |
| Image contraction bias and gated residual | 77.65 | 77.57 | 81.4 |
| Text MLP adaptive norm | 8.24 | 8.51 | 1.7 |
| Text MLP input packing | 1.95 | 1.95 | 1.3 |
| Text MLP expansion | 38.59 | 38.13 | 28.2 |
| Text bias GELU and packing | 6.45 | 6.59 | 5.1 |
| Text MLP contraction plus split-K reduction | 41.09 | 40.11 | 27 |
| Text split-K reduction (included with GEMM) | 4.99 | 5.1 | Included above |
| Text MLP gated residual | 3.74 | 3.74 | 3.4 |

The separate positive-branch widening and residual kernels took 48.46 and 134.66 µs. The fused private epilogue took 77.65 µs, near its modeled 81.4 µs traffic floor. The time for all launches in a block depends on the other kernels as well. The calibrated ceilings and the split-K convention are the same as in the preceding table.

The Nsight trace also separates the time spent inside the 60 transformer blocks from the interval between guidance passes. Each window runs from the first kernel of block 0 to the last kernel of block 59. Both branch windows contained 2,400 kernels, 300 memsets and zero CUDA memory copies. The positive window was 242 ms and the negative window was 243 ms. The GPU had recorded work for 98.8% of each window. Image-projection GEMMs accounted for 88 ms in each branch and joint attention accounted for 84 and 86 ms. Improving host dispatch inside these block windows alone could reclaim at most the observed 1.2% idle time.

This one-step recording includes first-use initialization. The interval from the last positive block to the first negative block contained 62 host-to-device transfers (3,103,472 bytes) and one device-to-host transfer (1,048,576 bytes), taking 0.4 ms of copy activity during a 3.459 s interval. Warm timing is needed to attribute steady-state cost. The campaign archive retains the exact trace-clock bounds. `scripts/bench/nsys_busy.py TRACE --window-ns START END --copies` reproduces the device activity and counts complete transfers by direction.

A second trace covered the first image and two warm repetitions with the same one-step input. All final latent and PNG bytes matched the control. The positive-to-negative interval took 2,645.218 ms on first use and 1.634 / 1.639 ms on repeat. First use recorded 60 CUDA library loads, 120 kernel attribute calls, 120 device allocations and one graph instantiation. Both warm intervals had two host-to-device copies (3,103,232 bytes) and one device-to-host copy (1,048,576 bytes) with about 0.3 ms of actual copy activity. Each warm 60-block span was 99.3% GPU busy with zero host transfers. In these spans, the E4M3 projections consumed 36–37% and cuDNN attention consumed 35–37% of device activity. Cold plan reuse and warm GPU block throughput therefore have separate measurements.

The 40-step, 1024² replay used the same initial noise, reference image, native host binary, projection policy and CFG 4 for each control/candidate pair. All eight visits reproduced the archived native latent and PNG hashes. Each visit ran one cold image and three warm images. The per-arm result is the mean of its two visit medians from the ABBA order.

| Complete edit | Control visit medians s | Fused visit medians s | Native throughput change | Fused latent L2 / RGB MAE / PSNR vs compiled cuDNN | Fused latent L2 / RGB MAE / PSNR vs compiled FA3 |
|---|---:|---:|---:|---:|---:|
| Blue background | 22.336 / 22.327 | 21.896 / 21.905 | +1.97% | 0.02284 / 1.788 / 35.12 dB | 0.02168 / 1.791 / 35.23 dB |
| Copper teapot | 23.265 / 22.349 | 22.834 / 22.765 | +0.03% | 0.03772 / 2.268 / 34.96 dB | 0.03375 / 2.126 / 35.20 dB |

All four numerical comparisons used the actual final latents and decoded RGB pixels from the two complete projection-mixed compiled backends. Each met the 0.06, 3.5 and 30 dB quality limits. The copper control varied by 0.916 s between visits, so this sample cannot establish a copper speedup. Native medians of 21.901 and 22.800 s remain above either compiled baseline. Against the faster FA3 peer the 20%-higher-throughput budgets are 16.661 and 16.644 s. Native and compiled normalization and projection rounding still require an independent precision audit.

### Edit-2511 two-reference BF16 eager arithmetic at block 30 and across the schedule

At block 30, the native graph started from the publisher’s held step-zero image and text residuals and timestep input for each CFG branch. Native-produced intermediate operands were replayed with publisher BF16 arithmetic. Each adaptive site used eager centered LayerNorm, rounded scale-plus-one, multiply and add. Q/K head normalization used FP32 squared-mean reduction and reciprocal square root, followed by the BF16 normalization and gain boundaries. Rotary used the publisher phases and complex multiply-add. The native packet performed its own projections, joint attention, residual gates and MLP. The image sample below has 32 rows from the target and each ordered reference. The text metric covers all 406 or 392 active rows.

| Eager operations on native operands | Image L2, positive / negative | Text L2, positive / negative |
|---|---:|---:|
| Original BF16 packet | 0.000684 / 0.000699 | 0.000254 / 0.000272 |
| First adaptive site in both streams | 0.000422 / 0.000357 | 0.000167 / 0.000092 |
| Both adaptive sites in both streams | 0.000422 / 0.000357 | 0.000167 / 0.000092 |
| First adaptive sites and Q/K normalization with rotary | 0 / 0 | 0.00000214 / 0.00001387 |
| All four adaptive sites and Q/K normalization with rotary | 0 / 0 | 0 / 0 |

The last arm also matched every one of the 38,043,648 image values in each branch, including both ordered references, and every live text value. An independent CPU reduction matched all 1,227,168 FP32 head variances. Correctly rounded mathematical reciprocal square root disagreed with the H100 on 274,267 inverse values and 411 BF16 outputs after gain. Substituting the measured H100 inverse reproduced every BF16 normalized value and every gain output on the CPU. This is a numerical replay of one block. It establishes a target for the compiler-selected native kernels.

A separate streamed run isolated the two-row timestep MLP shared by all 60 blocks. With publisher sinusoidal inputs, its first native projection differed on 31 of the 245,760 BF16 outputs over 40 timesteps. Step 14 was an outlier. The native second projection returned 282 where the publisher returned 280 at target-channel 504. Both branches were evaluated on the same native target, with publisher source latents and embeddings preserved. Guided relative L2 fell from 0.03710 to 0.03062 when only that coordinate was corrected and to 0.02886 with the full publisher timestep embedding. In separate branch substitutions, the native next-state error with the eager positive branch fell from 0.001597 to 0.001229, and with the eager negative branch from 0.001802 to 0.001417. Across held states the full correction decreased guided error at steps 5, 10, 14, 15 and 20 and increased it at step zero.

| Source latents, fixed embeddings and noise | Timestep embedding policy | Final L2 vs eager | Final L2 vs compiled | RGB MAE vs eager |
|---|---|---:|---:|---:|
| Native | Native | 0.25179 | 0.55680 | 7.320 |
| Native | Eager at all 40 steps | 0.39467 | 0.57022 | 12.337 |
| Publisher | Native | 0.39024 | 0.55199 | 11.597 |
| Publisher | Eager at step 14 | 0.39012 | 0.55250 | 11.521 |
| Publisher | Eager at all 40 steps | 0.47654 | 0.39084 | 15.614 |

The same publisher VAE decoded all five arms. Fresh decodes of the two comparison latents exactly matched their archived RGB images. Both uninterrupted native controls reproduced their archived final latent bytes. Correcting only timestep arithmetic did not meet the 0.10 terminal latent criterion on either source-latent path.

## Edit-2511 second image normalization and MLP input

On the one-reference 1024² copper block, direct row quantization of the second image adaptive normalization improved complete-block throughput by **1.12% positive and 1.96% negative** against the same-arithmetic split path. The six image projections used row-scaled E4M3 with FP32 accumulation and BF16 outputs. Attention and text arithmetic matched across arms. Measurements used the first real denoising step, H100, four interleaved visits per arm and 31 CUDA graph replays per visit.

| Copper CFG branch | Prior native block, µs | Welford split, µs | Welford direct, µs | Normalization + quant, split → direct, µs | Image relative L2 vs compiled peer, prior → direct |
|---|---:|---:|---:|---:|---:|
| Positive | 4,207.45 | 4,201.70 | 4,155.20 | 70.208 + 71.840 → 53.024 | 0.00918565 → 0.00843215 |
| Negative | 4,173.35 | 4,207.35 | 4,126.35 | 70.176 + 71.552 → 53.120 | 0.00924270 → 0.00848143 |

The signed route computes a raw FP32 gated residual and separately retains its BF16 skip. Welford statistics use the raw residual. Subtraction uses the retained BF16 value, followed by FP32 normalization and a single BF16-rounded affine FMA. The direct producer stores E4M3 codes and FP32 per-row scales for the following MLP projection. It removes one write and one read of 8,192 × 3,072 FP32 values, or 201,326,592 logical bytes. At the measured 3.0921 TB/s HBM bandwidth, those two passes alone cost 65.1 µs. The block still materializes both residual tensors. Positive/negative residual kernels took 131.1/131.1 µs under the direct route.

A separate resident-operand producer screen covered the projection, bias, gate, input skip, retained skip, adaptive output and row quantization. The live compiled Diffusers pair took 105.792/105.504 µs on positive/negative operands. With the H100 reciprocal-square-root instruction and matching Welford order, the scratch direct producer took 103.488/103.584 µs, versus 195.584/195.712 µs for the native split pair. It matched every retained BF16 word, adaptive BF16 word and E4M3 code (25,165,824 of each per branch) and all 8,192 FP32 scales. With an already rounded residual used for statistics, 232,431/233,211 codes changed. The direct screen's lower bound was 276,856,832 bytes (89.54 µs), versus 478,183,424 bytes (154.65 µs) for wide split. The peer restores its mutated input between visits; allocation, restoration and L2 eviction were outside the timed region.

The signed native policy uses sequential FP32 square root and reciprocal for portability. On the same frozen peer inputs it changed 493/441 adaptive BF16 words and 16/14 E4M3 codes relative to the hardware reciprocal-square-root peer, while every skip and scale matched. Native split and direct produced identical final image and text stream bytes on both branches. Text relative L2 against the peer stayed 0.00324164/0.00350989. The earlier, differently rounded native block in the table provides the independent arithmetic comparison. This measurement covers one block and two CFG branches.

All three packet variants strictly qualified and replayed 46/46 programs. The direct graph used 40 launches, compared with 41 for split. Literal normalization fallback, selected and full-prefix inspection of the raw residual, skip and four adaptive temporaries matched both arms byte for byte. Observing the adaptive output restored its materialization in the trace. The streamed loader passed two partial-sequence recovery cycles and refused reads of each elided temporary after full replay. An older host rejected the versioned role, and the new host rejected an interpreter missing its arithmetic ABI. Direct packet SHA256 `a01189328c655f464c496cf0ac7451ccd2b9026f6ce51f09501b551e3e1f9f3b`, row object `d0e25585892b3c86257eb28633441947616343179756d8aea6725485293bcdef`, interpreter `a1e7e3a41e88529ff419d5c719d35bc1d657aa350df68e6dec61375787149e1d`.

### Edit-2511 two ordered references, signed native BF16 block 30

| BF16 block 30, one H100 80GB HBM3 | 31-replay ABBA visits (ms) | Calibrated floor (ms) | Floor ÷ visit mean | Publisher eager (ms) | Regional compiled (ms) |
|---|---:|---:|---:|---:|---:|
| Original arithmetic, positive | 10.474 / 10.567 | 9.356 | 88.9% | 10.982 | 8.645 |
| Signed eager arithmetic, positive | 10.753 / 10.854 | 9.356 | 86.6% | 10.982 | 8.645 |
| Original arithmetic, negative | 10.574 / 10.653 | 9.350 | 88.1% | 11.111 | 8.653 |
| Signed eager arithmetic, negative | 10.902 / 10.780 | 9.350 | 86.2% | 11.111 | 8.653 |

Both signed packets used the same block-30 weights and the published step-zero block-29 residuals, with 4,144 target rows and 8,240 ordered reference rows. Native padded text to 448 physical rows. Joint attention used the dense suffix containing 406 positive or 392 negative text rows. Diffusers used the same live rows and BF16 operands. Its regional compiler changed the block arithmetic, so those timings are a separate latency reference. The eager-matched native route was 1.6% and 2.4% faster by block latency on positive and negative inputs respectively; this block did not meet the 20% target.

Both eager-policy visits reproduced all 78,538,752 publisher BF16 image and active-text values across both CFG branches. The control repeated its previously measured native bytes on both visits. Its image and active-text relative errors were 0.000805 / 0.000254 positive and 0.000824 / 0.000272 negative. The signed role selected four adaptive normalizations, two bundled Q/K head normalizations and four complex rotary stages. The host generated all 1,585,152 image and 57,344 padded text phase components exactly. The CPU diagnostic matched all 1,227,168 head variances. Its correctly rounded inverse left 411 different BF16 post-gain values and 468 adaptive values across 157,679,616 checked outputs. This exact arithmetic is deployed only on the qualified H100 CUDA path.

Seven whole-graph Nsight replays per policy and branch each yielded 47 physical kernels. On the eager path, graph spans were 10.606 ms positive and 10.590 ms negative. The calibrated ceilings were 3.0921 TB/s HBM, 763 BF16 TFLOP/s and 47.66 FP32 TFLOP/s. Individual projection times can beat the calibration at a different GEMM shape. All 188 kernel records, disassembly, role maps, input and binary digests, traces and strict receipts are archived with the signed block evidence.

| Positive branch, eager native | Time (µs) | Floor (µs) |
|---|---:|---:|
| Modulation split and grouped broadcast, program 3 | 379.2 | 37.2 |
| First image AdaLN | 120.9 | 104.6 |
| Image Q / K / V GEMMs | 306.8 / 307.9 / 308.2 | 306.3 each |
| Image Q/K head normalization and V bias | 638.3 | 295.3 |
| Image complex rotary Q / K | 115.1 / 113.4 | 100.5 each |
| Joint QKV packing / cuDNN attention / output split | 393.1 / 3,123.5 / 161.2 | 382.2 / 2,634.5 / 152.2 |
| Image MLP expansion / packed GELU / contraction | 1,200.5 / 719.0 / 1,064.6 | 1,225.4 / 689.0 / 1,225.4 |

The block control and signed opt-in packets each replayed 46/46 strict checks with zero gaps. Their SHA-256 digests were `da12f0186d02782a30c596feaaf7c10c51c4763529396127ed3001c4aa9ffcd6` and `7b3852c7eab84950564bcda5f477c3c6aabdb676e9edfc2e3f5b222cf18cfc79`. The interpreter was `6b2c147dba2364945cec141cba7b3abebc6d8bae81c5636a1f7e7537e621cd3a` and the measured host runner was `02798cfce92207b203cd75c91ee1310b527eb4f4e136088103d12d041a012bcd`.

#### Coalesced eager Q/K normalization on block 30

The signed eager BF16 policy assigns four adjacent channels to each lane for each 128-channel head. Issuing 16-byte loads and stores preserves that reduction order, the H100 reciprocal square root, both BF16 rounding boundaries, and the V bias addition. Both interpreters ran the same 46-program packet on the same H100 80GB HBM3. Each masked CFG branch ran in ABBA then BAAB order, with 31 graph replays per visit.

| Measured quantity | Scalar, positive | Vector, positive | Scalar, negative | Vector, negative |
|---|---:|---:|---:|---:|
| Complete block, mean of four visit medians (ms) | 10.8174 | 10.4215 | 10.8130 | 10.4626 |
| Image Q/K RMS, gains and V bias, private (µs) | 638.273 | 299.136 | 639.712 | 299.360 |
| Text Q/K RMS, gains and V bias, private (µs) | 25.760 | 9.856 | 25.920 | 9.664 |

The kernel times are medians across seven traced graph replays. Each trace contained 47 kernel nodes. Reading and writing the three widened image arrays moves 913,047,552 bytes across 12,384 rows. At the calibrated 3,092.1 GB/s HBM rate, the private image floor is 295.3 µs. The vector kernel achieved 98.7% of this bandwidth. The 448-row text arrays fit in L2 individually, so their physical HBM traffic can fall below the whole-array estimate. When inspection retains the two intermediate normalized image arrays, the traffic estimate grows to 1,217,396,736 bytes and the floor to 393.7 µs. The observed-output leaf took 414.2 / 413.4 µs with vector accesses.

Both complete streams matched publisher eager on every live component for every visit. The ordinary and forced-literal paths matched through prefixes of 5, 6, 12, 14, 20, 22, 37, 42 and 46 programs. A same-operand replay of the second text adaptive norm also matched all 448 physical rows. The previous host rejected the signed eager roles, the previous interpreter rejected eager instructions, and removing the adaptive role caused load-time rejection. The default BF16 packet reproduced both streams under each interpreter.

The complete block gained 3.66% on positive input and 3.24% on negative. Applying the measured branch savings to 60 identical blocks per CFG branch gives a projected 44.8 ms per denoising step, or 1.79 s for 40 steps. The publisher eager block took 10.982 / 11.111 ms. Regional compiled Diffusers took 8.645 / 8.653 ms with its own BF16 arithmetic. Plow's byte-exact eager implementation took 20.5% / 20.9% longer than this compiled reference.

The measured H100-only host SHA-256 was `60d43fcfa90573dbf35f9d50b00feda2ba650bcc70dc335477b38562764f9ac1`. The vector interpreter was `171457187729fff54ad274f64218371a4fd17b03d219c63937693630e8cd1665`. The scalar interpreter and packet are pinned in the preceding block-30 result.

plow dev shell — cargo 1.99.0 (5f94df478 2026-08-27)
lean toolchain: leanprover/lean4:v4.15.0
sccache enabled: sccache 0.15.0
#### All 47 kernel launches in the vectorized two-reference block

The program number identifies the signed packet entry. Times are the per-kernel medians from seven CUDA graph replays on each branch. The two branches share 12,384 image rows and retain 406 or 392 text rows for attention. The model uses calibrated HBM and tensor-core rates. Some GEMMs exceed the general calibration rate for their particular shape.

| Program | Physical operation | Positive µs | Negative µs | Positive floor µs | Negative floor µs |
|---:|---|---:|---:|---:|---:|
| 0 | Image timestep input cast | 3.62 | 3.68 | 0.01 | 0.01 |
| 0 | Image timestep projection | 45.12 | 44.86 | 36.68 | 36.68 |
| 1 | Image timestep bias | 1.73 | 1.76 | 0.12 | 0.12 |
| 2 | Text timestep input cast | 3.17 | 3.30 | 0.01 | 0.01 |
| 2 | Text timestep projection | 40.64 | 41.09 | 36.65 | 36.65 |
| 3 | Modulation split and grouped broadcasts | 377.79 | 377.34 | 37.22 | 37.22 |
| 4 | Image adaptive LayerNorm before attention | 120.86 | 121.06 | 104.58 | 104.58 |
| 5 | Text adaptive LayerNorm before attention | 7.94 | 7.94 | 3.57 | 3.57 |
| 6 | Image projection input cast | 76.35 | 76.26 | 73.82 | 73.82 |
| 6 | Image query GEMM | 308.06 | 309.25 | 306.34 | 306.34 |
| 7 | Image query bias | 94.91 | 94.98 | 98.43 | 98.43 |
| 8 | Image key GEMM | 308.10 | 308.48 | 306.34 | 306.34 |
| 9 | Image key bias | 94.75 | 94.66 | 98.43 | 98.43 |
| 10 | Image value GEMM | 308.67 | 309.86 | 306.34 | 306.34 |
| 11 | Image Q/K normalization, gain and V bias | 299.14 | 299.36 | 295.29 | 295.29 |
| 12 | Image query rotary | 115.36 | 115.14 | 100.48 | 100.48 |
| 13 | Image key rotary | 113.34 | 113.38 | 100.48 | 100.48 |
| 14 | Text projection input cast | 4.67 | 4.67 | 2.67 | 2.67 |
| 14 | Text query GEMM | 18.72 | 18.62 | 11.08 | 11.08 |
| 15 | Text query bias | 3.46 | 3.42 | 3.56 | 3.56 |
| 16 | Text key GEMM | 15.74 | 15.46 | 11.08 | 11.08 |
| 17 | Text key bias | 3.58 | 3.52 | 3.56 | 3.56 |
| 18 | Text value GEMM | 16.13 | 15.90 | 11.08 | 11.08 |
| 19 | Text Q/K normalization, gain and V bias | 9.86 | 9.66 | 10.69 | 10.69 |
| 20 | Text query rotary | 3.94 | 3.81 | 3.63 | 3.63 |
| 21 | Text key rotary | 3.52 | 3.55 | 3.63 | 3.63 |
| 28 | Joint Q/K/V packing | 392.90 | 392.99 | 382.21 | 382.12 |
| 28 | cuDNN joint attention | 3,121.12 | 3,126.85 | 2,634.50 | 2,628.73 |
| 28 | Joint context split and image pack | 160.74 | 161.47 | 152.18 | 152.20 |
| 32 | Image attention output GEMM | 310.50 | 310.21 | 306.34 | 306.34 |
| 33 | Image attention output bias | 94.66 | 94.59 | 98.43 | 98.43 |
| 34 | Text attention output cast | 4.74 | 4.83 | 2.67 | 2.67 |
| 34 | Text attention output GEMM | 20.51 | 20.10 | 11.08 | 11.08 |
| 35 | Image attention gated residual | 148.13 | 149.22 | 150.72 | 150.72 |
| 35 | Text attention gated residual | 8.64 | 8.67 | 7.13 | 7.13 |
| 36 | Image adaptive LayerNorm before MLP | 120.16 | 119.94 | 104.58 | 104.58 |
| 37 | Image MLP input cast | 76.32 | 76.58 | 73.82 | 73.82 |
| 37 | Image MLP expansion GEMM | 1,203.52 | 1,204.45 | 1,225.37 | 1,225.37 |
| 38 | Image bias, GELU and pack | 719.01 | 719.23 | 689.01 | 689.01 |
| 39 | Image MLP contraction GEMM | 1,065.28 | 1,064.51 | 1,225.37 | 1,225.37 |
| 40 | Image MLP gated residual | 202.78 | 203.17 | 199.94 | 199.94 |
| 41 | Text adaptive LayerNorm before MLP | 8.22 | 8.13 | 3.57 | 3.57 |
| 42 | Text MLP input cast | 2.59 | 2.66 | 2.67 | 2.67 |
| 42 | Text MLP expansion GEMM | 61.02 | 59.65 | 44.33 | 44.33 |
| 43 | Text bias, GELU and pack | 23.49 | 23.68 | 24.94 | 24.94 |
| 44 | Text MLP contraction GEMM | 63.07 | 62.91 | 44.33 | 44.33 |
| 45 | Text MLP gated residual | 6.62 | 6.59 | 7.13 | 7.13 |

Summed device kernel medians were 10.213 and 10.221 ms. The corresponding sums of the modeled floors were 9.356 and 9.350 ms. Program 3 accounts for about 0.34 ms above its modeled floor per block. Image Q/K normalization reached 299 µs on each branch after vectorization. It is within 4 µs of its traffic floor.

#### cuDNN engine selection for two-reference joint attention

cuDNN 9.20.0 offered the same two engines in the same order for heuristic A, B and instant on both real block-30 shapes. Fallback returned zero configurations. The screen used the normal packet’s captured Q, K, V and output, with the 42 or 56 padded prefix positions removed. All 24 heads used 128 BF16 channels. Each candidate replayed a captured CUDA graph into an overwritten output buffer and reproduced its own uncaptured result.

| cuDNN engine and tuning choice | Workspace | Positive / negative isolated attention | BF16 output differences vs native positive / negative |
|---|---:|---:|---:|
| 9, knob 24 = 7, current selection | 256 bytes | 3.508 / 3.495 ms | 0 / 0 |
| 8, knob 24 = 3 | 0 bytes | 6.425 / 6.460 ms | 570,996 / 564,574 |

Times are medians across 12 visits per engine and branch, with 31 replays per visit. Engine 9 reproduced all 39,290,880 positive and 39,247,872 negative context values. The full-block trace above gives its timing within the actual graph. The isolated comparison supports retaining the current engine at both shapes.

### Edit-2511 combined MLP handoffs on the single-reference H100 block

| Copper block, 1024² | Both handoffs split | Direct MLP input only | Direct MLP residual only | Both direct | Split → both, throughput |
|---|---:|---:|---:|---:|---:|
| Positive | 4.2292 ms | 4.1425 ms | 4.1681 ms | 4.0493 ms | +4.44% |
| Negative, five masked text rows | 4.2202 ms | 4.1398 ms | 4.1272 ms | 4.1014 ms | +2.90% |

All four arms used the same Welford reduction, BF16 rounding, E4M3 image projections, inputs and prompt mask. Each ran four counterbalanced visits of 31 graph replays. Every visit reproduced the complete image and text outputs. Prefix inspection at programs 36, 37 and 46 also reproduced the expected tensors. With both handoffs direct, the graph used 39 launches, down from 41. Each optimization alone used 40. The direct normalization into the MLP input took 54.18 / 53.92 µs on positive / negative. The direct contraction bias and gated residual took 114.02 / 113.47 µs against a 113.95 µs traffic floor when the biased intermediate is retained. Both newly emitted packets independently replayed all 46 logical programs. These timings cover the first block at the first step. The combined 40-step image latency and quality remain unmeasured.


### Bidirectional attention libraries on captured Edit-2511 blocks

| H100 block and guidance branch | Live rows | Calibrated attention floor µs | cuDNN µs | PyTorch Flash SDPA µs | FlashAttention-3 µs | FA3 floor / time | FA3 relative L2 vs packet |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1024², one reference, block 0, positive | 8,406 | 1,138.0 | 1,352.3 | 2,461.7 | 1,169.4 | 97.3% | 0.001381 |
| 1024², one reference, block 0, negative | 8,401 | 1,136.6 | 1,363.2 | 2,461.6 | 1,166.9 | 97.4% | 0.001386 |
| 1184×896, two references, block 30, positive | 12,790 | 2,634.5 | 3,458.2 | 5,684.5 | 2,932.9 | 89.8% | 0.000964 |
| 1184×896, two references, block 30, negative | 12,776 | 2,628.7 | 3,466.4 | 5,722.3 | 2,949.8 | 89.1% | 0.000972 |

The signed single-reference mixed-projection block and two-reference eager BF16 block both supplied BF16 attention inputs. Each comparison used the actual Q/K/V and attention context captured at step zero on that branch, with 24 heads of width 128. Padding rows were removed before dispatch. All four vendor cuDNN results reproduced every live context element. Each library ran four visits of 31 warmed graph replays with alternating visit order. Every graph had to overwrite its output and reproduce the corresponding uncaptured call. The calibrated floors use 763 BF16 TFLOP/s and 3,092.1 GB/s HBM. The standalone timings exclude packet input assembly and downstream projection.

FlashAttention-3 reduced the attention call by 183–196 µs on the single-reference inputs and 517–525 µs on the two-reference inputs. It changed 5.43–5.44 million and 4.58–4.74 million BF16 context values, respectively. The production packet retains cuDNN. A candidate FA3 packet needs physical block timings and complete fixed-noise image comparisons against an explicitly identified reference backend. These isolated calls provide no end-to-end speedup score.

The `joint` subcommand of `scripts/gen_kernels/bench_lib_attn.py` accepts four widened-BF16 packet dumps (`q.f32`, `k.f32`, `v.f32`, `output.f32`), head geometry, leading padding rows, and the calibrated ceilings JSON. The campaign archive retains the per-visit timings and hashes of all sixteen dumps.


### Klein source encoder precision and two-reference edit quality

The experimental `--image-klein-reference-bf16-weights` profile at 192×192 passes all eight compiled Diffusers comparisons. Eager Diffusers fails the forward-seed-0 latent threshold for both VAE precisions. The two-reference profile stays outside the production catalog.

The H100 test used a 256×192 output, the qualified 160-row masked text encoder, two ordered 192² inputs, identical per-seed noise and 16 steps. Plow, eager Diffusers and regional-compile Diffusers use the same BF16 DiT/text policy. The two Diffusers controls use a BF16 VAE or the publisher-configured FP32 VAE. The following values are final latent relative L2 against the respective BF16/FP32 controls. Acceptance also requires finite values, matching geometry, RGB MAE ≤3.5 and PSNR ≥30 dB.

| Order, seed | Stock vs compiled | BF16 parameters vs compiled | BF16 parameters vs eager | Additional rounding changes vs compiled | Exact BF16 source vs compiled | Exact FP32 source vs compiled |
|---|---:|---:|---:|---:|---:|---:|
| forward-0 | 0.03877/0.02067 | 0.05136/0.01981 | 0.08136/0.06975 | 0.11126/0.14642 | 0.08794/0.12608 | 0.02713/0.07063 |
| reverse-0 | 0.06171/0.07674 | 0.03755/0.05178 | 0.02461/0.02705 | 0.05583/0.06563 | 0.01868/0.02967 | 0.04044/0.04582 |
| forward-1 | 0.01469/0.02003 | 0.01417/0.01623 | 0.01068/0.02245 | 0.01135/0.01656 | 0.01047/0.01758 | 0.01899/0.01291 |
| reverse-1 | 0.01777/0.01291 | 0.02054/0.01577 | 0.01537/0.01425 | 0.01853/0.01199 | 0.01617/0.01398 | 0.01732/0.01167 |

The final parameter-only native packet matched all four screened latents and decoded PNGs byte for byte. Worst compiled RGB MAE was 1.726 and lowest PSNR was 34.78 dB. Eager forward seed 0 exceeds the .06 latent limit despite passing both pixel gates. With the real FP32 source tokens substituted on the same native forward-seed-0 trajectory, the eager FP32 control yields .01106 and the compiled FP32 control .07063. Source precision accounts for part of the final difference.

Pipeline hooks recorded the real RGB input, first convolution, posterior and ordered transformer input. Rust preprocessing matched all 110,592 live BF16 pixels per source. Packing each real BF16 posterior with the manifest statistics reproduced every supplied conditioning token. Applying native BF16 normalization to the real FP32 posterior changed 7,432/7,452 of 18,432 final BF16 values per source. On identical pixel values, channels-last input reproduced every live VAE posterior value for both references and both precisions. Contiguous NCHW reproduced the archived standalone measurements. Input layout alone changed 11,662/11,880 BF16 posterior values per source.

The final option casts the source checkpoint parameters to BF16, including widened runtime initializers, and preserves the native arithmetic. Packet `829611b9ed38` retained all 48 programs. Independent replay found no gaps, the disabled option reproduced packet `b6079c44d4cc` byte for byte, and the compiler rejected decoder and wrong-size profiles. BF16 source-token relative L2 fell from .01082/.00961 to .00997/.00859 for the two references.

A separate arithmetic control split BF16 convolution output from BF16 bias addition at all 28 convolutions and retained FP32 normalization and gain through the offset at 22 GroupNorm sites. The real first convolution improved from 1,807,684/1,787,767 differences to 8/7 out of 4,718,592 values. First GroupNorm, measured on the same input, improved from 2,037,247 differences to 104. Packed BF16 source-token error fell to .00539/.00567. The full edit rejected this control on seed 0.

Resident, median-of-21 source encoder timings were 26.11/26.14 ms stock, 25.91/26.11 ms with BF16 parameters, and 26.45/26.43 ms for the additional rounding changes. Diffusers’ channels-last eager source encoder measured 5.85/5.13 ms in BF16 and 5.36/4.47 ms in FP32. Regional compilation applied to its denoiser blocks. Both reference entries reuse one native encoder by matching packet path. Each image produces a separate posterior before the next source runs. The denoiser consumes a single ordered 288×128 conditioning buffer per request. No cross-request K/V or source-pointer alias is required.

A future production gate also needs a staged catalog replay using `POST /api/v1/images`, the two ordered inputs, target size and requested step count. Supply the exact native noise tensor to the peer for an HTTP quality comparison; the two runtimes use different seeded generators.

#### Same-source denoiser diagnosis and first text block

| H100, batch 1, first Klein text block, 160 × 3,072 | Native median | Calibrated floor | Floor / graph | Compiled Diffusers median | Eager Diffusers median |
|---|---:|---:|---:|---:|---:|
| BF16 projections and attention, publisher FP32 Q/K gains | 252.2 µs | 125.87 µs | 49.5% | 384.54 µs | 870.24 µs |

The signed 18-program packet and Diffusers received the same actual block input, modulation and rotary phases from the 256×192 edit. Diffusers ran five warmups and 31 measured resident replays. Native block latency is 34.4% lower than regional compiled Diffusers. The sequence benchmark measured 254.08 µs. Nsight measured 253.86 µs across 26 launches with zero transfers. The H100 calibration measured 3.092 TB/s and 763 BF16 TFLOP/s. Full-block output relative L2 was 0.000035 against eager and 0.00138 against compiled.

| First text block, summed kernel times | Measured µs | Modeled floor µs |
|---|---:|---:|
| Six cuBLASLt projections | 131.38 | 88.89 |
| Two interpreter groups | 63.70 | 7.03 |
| cuDNN attention | 7.89 | 1.27 |
| Packed SwiGLU | 7.82 | 10.49 |
| Two Q/K normalizations | 6.02 | 3.82 |
| Broadcast adaptive normalization | 5.81 | 1.28 |
| Three BF16 input packs | 5.58 | 2.86 |
| Output rounds | 5.39 | 3.82 |
| Two rotations | 4.19 | 2.60 |
| Attention casts | 7.43 | 3.80 |

The HBM traffic model overprices cached SwiGLU traffic. The interpreter groups have the largest measured gap above the modeled floor (56.67 µs), followed by projections (42.49 µs). On identical post-affine input, Q, K and V matched all BF16 projection values. Q/K RMS differed by 6.60×10⁻⁸ and 5.92×10⁻⁸ relative L2 in FP32. On their respective fixed inputs, BF16 rotated Q/K, cuDNN attention and its output projection matched eager exactly. Selecting PyTorch flash attention changed 5,119 of the 491,520 attention outputs.

At forward seed 0, compiled and eager Diffusers themselves differed by 0.03600 final latent relative L2 with the BF16 VAE and 0.06745 with the publisher FP32 VAE. Reversing the sources at seed 0 gave .05725 / .06967 for the same BF16 / publisher FP32 comparison. Both seed-1 orders fell below .019 for both VAE policies. Each native denoiser diagnostic consumed the corresponding VAE's actual source tokens. All 24,576 initial latent values, 36,864 reference values, 3,276,800 text values and 81,920 phase values matched. Distilled Klein runs one positive prediction per step. All 64 scheduler reconstructions across both peers and both VAE policies matched their respective next states byte-for-byte. The first native velocity already differed from eager by 0.01369 / 0.01710 and from compiled by 0.01654 / 0.01663 for BF16 / FP32 VAE sources. Re-evaluating each peer with native incoming latents at every step gave velocity relative L2 of .00691–.02148 across all four arms.

The first measured unequal value occurred in the current-time sinusoid, one of the 512 current/zero features. All target-time features matched. The current and zero time embedding rows differed at one and six BF16 channels after their second projection. After target-time addition and SiLU, the current row matched and the zero row retained one unequal channel. Supplying the real native terminal hidden states to the eager output head gave 0.00014 velocity relative L2 at step zero.

The following complete 16-step diagnostic substituted publisher static tensors into the native transformer, retaining the parameter-only source packet, prompt, images, ordering, seed, decoder and Euler schedule. The segmented native control reproduced the prior native latent bytes. Each cell is final latent relative L2 in BF16 / publisher FP32 VAE order.

| Order, seed | Unchanged vs compiled | Exact activated time vs compiled | Unchanged vs eager | Exact activated time vs eager |
|---|---:|---:|---:|---:|
| Forward, 0 | .05136 / .01981 | .04637 / .01428 | .08136 / .06975 | .07541 / .06503 |
| Reverse, 0 | .03755 / .05178 | .04425 / .06025 | .02461 / .02705 | .05499 / .04274 |
| Forward, 1 | .01417 / .01623 | .01328 / .01758 | .01068 / .02245 | .01172 / .02212 |
| Reverse, 1 | .02054 / .01577 | .01682 / .01406 | .01537 / .01425 | .01514 / .01303 |

Supplying only the exact sinusoid raised forward-seed-0 eager errors to .08491 / .07376. Supplying exact activated time and all six publisher modulation projections gave .09135 / .08305. Also replacing the terminal scale and shift gave .08967 / .08164. These controls leave the .06 acceptance threshold unchanged and provide no basis for shipping a time-only correction.

### Klein two-source edit with the qualified 160-row text encoder

The 256×192 H100 candidate used the installed text-only profile’s masked-GQA language packet and reciprocal text rotary phases. The two 192² source encoders, joint denoiser, decoder, token template, noise, prompt and 16-step schedule matched the original two-source route. The control reproduced the archived eager-comparison metrics for both forward seeds. Fresh regional-compile Diffusers runs exercised both VAE policies on the same images and noise. The established gates require final latent relative L2 ≤0.06, RGB MAE ≤3.5/255 and PSNR ≥30 dB.

| Two-source fixture | Eager publisher VAE latent L2, control → candidate | Compiled publisher VAE latent L2, control → candidate | Compiled BF16 VAE latent L2, control → candidate | Candidate RGB MAE / PSNR vs compiled publisher VAE |
|---|---:|---:|---:|---:|
| forward seed 0 | 0.09597 → 0.05581 | 0.03554 → 0.02067 | 0.07851 → 0.03877 | 0.780 / 43.12 dB |
| forward seed 1 | 0.02007 → 0.02714 | 0.01931 → 0.02003 | 0.01592 → 0.01469 | 0.745 / 44.30 dB |
| reverse seed 0 | — | 0.03015 → 0.07674 | 0.04538 → 0.06171 | 2.189 / 31.52 dB |

The candidate passed both forward seeds against all three reported references. Against eager BF16 at forward seed 0, its latent L2 was 0.06395. Reversing the two inputs at seed 0 exceeded both compiled latent limits, while RGB MAE and PSNR passed. Keep the two-source profile experimental. Each native sample used one warm request after a cold request; a comparable throughput score requires repeated timings and an operation-precision audit.

Replaying the 160-row native language packet matched all 3,276,800 prompt embedding values in the compiled fixture. Replaying each native VAE encoder on its own RGB input also reproduced the archived source moments. The next comparison intercepted the actual reference tokens at entry to the compiled transformer and substituted the two packed native sources on all 16 updates. Each of the six unmodified compiled controls reproduced its original final latent exactly.

| Final native vs compiled latent relative L2 | Compiled publisher FP32 VAE, original → native sources | Compiled BF16 VAE, original → native sources |
|---|---:|---:|
| Forward, seed 0 | 0.02067 → 0.01401 | 0.03877 → 0.01401 |
| Forward, seed 1 | 0.02003 → 0.01270 | 0.01469 → 0.01270 |
| Reverse, seed 0 | 0.07674 → 0.04012 | 0.06171 → 0.04012 |

The packed native sources differed from the actual transformer inputs by 0.01071 relative L2 with the publisher VAE and 0.01024 with the BF16 VAE. The earlier offline publisher reconstruction differed from the actual transformer inputs in all six cases. The substitution locates part of the reversed-order discrepancy in source conditioning. Qualifying a native correction requires both orders through the original unmodified publisher pipeline.

### Edit-2511 two ordered references across 60 eager-arithmetic blocks

The H100 80 GB test used the same ordered square and landscape images, prompt, blank negative prompt, fixed initial noise, 1184 × 896 target, CFG 4, native VAE and language components as the ordinary BF16 control. The production entry took the two raw PNGs. The opt-in packet selected the publisher phase table and eager BF16 arithmetic for four adaptive normalizations, two Q/K normalizations and four complex rotations per block. GEMMs and attention retained BF16. Strict certification and independent replay each passed all 2,769 programs, covering 1,727 distinct proofs with zero gaps. Comparing opcodes, launch blocks, integer and floating-point immediate bits, and all eight resolved buffer names and sizes found exactly 600 changed programs. A full one-step trace recorded 2,832 kernels per CFG branch, including 240 eager adaptive normalizations, 120 eager Q/K normalizations and 240 complex rotations on each branch.

| Raw generation against the publisher eager output | Steps | Ordinary BF16 latent rel. L2 | Ordinary RGB MAE | Eager-arithmetic latent rel. L2 | Eager-arithmetic RGB MAE |
|---|---:|---:|---:|---:|---:|
| Original reference order | 2 | 0.08298 | 2.488 | 0.14145 | 4.602 |
| Reversed reference order | 2 | 0.09795 | 4.858 | 0.19921 | 8.379 |
| Original reference order | 40 | 0.25179 | 7.348 | 0.37823 | 11.430 |

The 40-step candidate also differed from regional compiled BF16 Diffusers by 0.61247 latent relative L2 and 24.051 RGB MAE. Regional compiled and eager Diffusers differed from each other by 0.53755 and 19.656. Three warm production requests took 53.757, 53.712 and 53.752 s. The prior eager and compiled peers took 56.496 and 44.234 s in separate single-warm runs. The native speedup gate remains unscored because the candidate exceeds the 0.10 latent and 10 RGB acceptance limits. The ordinary two-reference profile also remains outside the production defaults at 40 steps.

Replaying all 60 layers with frozen publisher positive and negative language features, native source latents and the same scheduler reproduced every raw candidate latent byte. Replacing only the source latents with the publisher VAE's output gave 0.44390 against eager and 0.58219 against compiled. Decoding both candidates and both peers with the same publisher VAE reproduced each original peer's RGB bytes and measured native-source versus publisher-source RGB errors of 11.407 versus 15.859 against eager and 24.014 versus 20.835 against compiled. The block-30 byte match on fixed operands therefore did not carry through the 40-step trajectory.


#### Two-reference timestep projection and trajectory

The ordinary BF16 packet on the current production host reproduced all 265,216 previously measured final latents and all 3,182,592 RGB values. The signed candidate's scalar and vectorized head-normalization modules also produced identical one-step target latents and VAE inputs. The following measurements use that signed candidate with the vectorized module, the publisher's BF16 language embeddings, the same noise and both CFG masks.

At step zero the first changed positive-branch buffer was the first timestep linear projection, with two different values among 6,144. The first SiLU retained one difference and the second projection produced six. Sampled image projection, text input normalization, text projection and first image normalization values were exact. Holding the current target fixed at each sampled step and substituting just the publisher's timestep embedding, activated embedding and text slice gave the following relative L2 errors against publisher eager predictions.

| Step | Positive, ordinary → exact time | Negative, ordinary → exact time | Guided, ordinary → exact time |
|---:|---:|---:|---:|
| 0 | 0.004321 → 0.000052 | 0.008464 → 0.000058 | 0.028824 → 0.000280 |
| 14 | 0.008732 → 0.000886 | 0.009569 → 0.000881 | 0.037384 → 0.004568 |
| 20 | 0.005205 → 0.000065 | 0.005242 → 0.000068 | 0.025683 → 0.000354 |

Direct H100 cuBLASLt BF16 input/weight/output with FP32 accumulation and a BF16 bias epilogue reproduced both publisher projections. Each 2-row projection was tested on all 40 real inputs, 245,760 values per layer. The 256→3072 projection used the first heuristic. The 3072→3072 projection needed the first split-K heuristic with sufficient workspace. With a 4 MiB limit, the selected algorithms used zero bytes for the first projection and 49,168 bytes for the second, split in two with reduction scheme 2. A zero-workspace plan shared the same algorithm ID but produced 450 mismatches on the second projection. Direct FP32/FP64 linear operators produced 27/28 mismatches on the first projection and 333/329 on the second. Adding BF16 bias after GEMM produced over 64,000 mismatches per layer. Running the two native vendor calls and both native BF16-rounded CUDA SiLU stages together reproduced all four intermediate arrays over the 40 steps, including the text row slice. The existing CPU sine and cosine with the publisher's 128 frequency constants matched H100 at all 4,161,792 components for every representable nonnegative BF16 input time through 1.

| 40-step denoising, decoded with the publisher VAE | Eager latent rel. L2 | Eager RGB MAE | Compiled latent rel. L2 | Compiled RGB MAE |
|---|---:|---:|---:|---:|
| Native reference latents, ordinary timestep | 0.37823 | 11.407 | 0.61247 | 24.014 |
| Native reference latents, publisher timestep | 0.23558 | 5.887 | 0.51814 | 19.526 |
| Publisher reference latents, ordinary timestep | 0.44390 | 15.859 | 0.58219 | 20.835 |
| Publisher reference latents, publisher timestep | 0.44629 | 13.625 | 0.50744 | 17.678 |

The 40-step diagnostic control reproduced the production output's latent bytes. Replaying the exact timestep variables at every step improved native-source latent error and RGB MAE. On publisher source latents, only 26 of 265,216 coordinates differed after the first Euler update, growing to 111,750 at step 5 and 262,421 at step 40. Both final latent errors exceeded the 0.10 threshold.


#### Two-reference terminal normalization and source VAE layout

With exact timestep features and publisher source latents, sampled image and active-text coordinates matched the publisher's unmasked eager execution at blocks 0, 1, 7, 15, 29, 44 and 59. The first sampled positive-branch divergence at step zero was the terminal normalization, with 2,982 different BF16 values out of 294,912. The terminal projection was then replayed on the complete native normalized input from each of six held states.

| Step / CFG branch | Conditioning linear mismatches / 6,144 | Normalized mismatches on identical old scale and shift / 38,043,648 | Ordinary terminal prediction mismatches / 265,216 | Eager conditioning and normalization mismatches / 265,216 |
|---|---:|---:|---:|---:|
| 0 positive | 86 | 436 | 221 | 0 |
| 0 negative | 86 | 442 | 194 | 0 |
| 14 positive | 277 | 376 | 26,382 | 0 |
| 14 negative | 277 | 393 | 26,428 | 0 |
| 20 positive | 300 | 381 | 240 | 0 |
| 20 negative | 300 | 421 | 269 | 0 |

The ordinary 3072→64 output projection reproduced the publisher on identical normalized inputs in all six cases. On the 1×3072 conditioning row, cuBLASLt 13.1.1 algorithm 66 with a fused BF16 bias, tile 10 and unsplit K matched the 6,144 publisher conditioning outputs at each step. The existing native eager 3072-channel LayerNorm with a single modulation group matched every normalized BF16 value in the six cases.

A separate H100 run started from the original square and landscape PNGs. CPU preprocessing reproduced all 6,328,320 normalized BF16 color values. Preserving the publisher's channel-interleaved strides through the VAE encoder reproduced every packed reference value, 262,144 square and 265,216 landscape. Repacking the identical input as contiguous NCDHW instead changed 19,377 square and 44,336 landscape reference values, with relative L2 errors of 0.001483 and 0.002294. The full-pipeline encoder input layout is part of the publisher reference for subsequent VAE comparisons.

#### Forty-step publisher-arithmetic control on ordered sources

The full native denoiser ran on the original target noise, publisher prompt embeddings, the 406/392-row masks and the fixed forward order of references. Each of the 80 forward passes used the publisher timestep embedding and the publisher terminal head on the native block-59 output. The common publisher VAE decoded every final latent, and both archived peer images reproduced exactly.

| Reference latents | Guidance norm | Latent L2 vs eager | RGB MAE vs eager | Latent L2 vs compiled | RGB MAE vs compiled |
|---|---|---:|---:|---:|---:|
| Publisher VAE | Sequential | 0.40042 | 11.599 | 0.57754 | 20.789 |
| Native VAE | Sequential | 0.47005 | 15.074 | 0.40503 | 14.189 |
| Publisher VAE | Publisher tree | 0.00000 | 0.000 | 0.53085 | 19.656 |
| Native VAE | Publisher tree | 0.47382 | 15.291 | 0.40237 | 14.114 |

The sequential host reduction changed one of 265,216 latent values at the first update, despite exact positive and negative predictions. On the next call, 202,442 positive and 161,297 negative prediction values had changed. Pairing channels 32 apart and halving the number of active lanes at each FP32 reduction stage reproduced all 10,608,640 teacher-forced latent updates. In the uninterrupted run with publisher reference latents, all 120 saved model inputs and positive/negative outputs across 40 steps were byte-identical to publisher eager, as were all 265,216 final latent values and 3,182,592 decoded RGB values. This diagnostic used external timestep and terminal tensors. Its timing does not measure native serving.

The reversed raw BF16 eager control used the same noise, prompt, masks, scheduler, target dimensions and a fresh 40-step Diffusers request. With landscape first and square second, its single timed warm run was 56.033 s.


### One complete compiled Edit block with a changed attention backend

The 1024² copper fixture supplied the actual first block inputs at the first timestep of the 40-step schedule. The repeated compiled block retained the same six E4M3 image projections, FP32 accumulation, BF16 GEMM outputs, pointwise operations and joint BF16 attention inputs. The FA3 arm called the noncausal variable-length kernel over the live rows. Each branch’s conditioning mask was checked before timing. All block outputs had to reproduce their own warmup after a CUDA graph replay. Medians use four visits of 31 replays per arm.

| CUDA graph, complete compiled block | cuDNN µs | FA3 µs | Throughput difference | Text / image stream relative L2 vs cuDNN |
|---|---:|---:|---:|---:|
| Positive, 8,406 live rows | 4,119.8 | 3,897.9 | +5.7% | 0.001327 / 0.004552 |
| Negative, 8,401 live rows | 4,108.8 | 3,922.1 | +4.8% | 0.001446 / 0.004473 |

The measured block difference includes all surrounding projections, normalization, rotary, attention and MLP work. Whole-image correctness and native packet integration are separate gates.


In the complete 1024² one-reference pipeline, both prompts used the same input image, prompt pair, fixed initial noise, six E4M3 image projections, BF16 attention inputs, CFG 4 and 40-step schedule across backends. Each arm reproduced its own final latent and RGB hashes on both warm visits in an ABBA sequence. Timing includes conditioning and VAE decode to a PIL image and excludes PNG compression.

| Full compiled Diffusers request | cuDNN median s | FA3 median s | Throughput gain | Final latent relative L2 | RGB MAE / 255 | PSNR dB |
|---|---:|---:|---:|---:|---:|---:|
| Blue background | 20.956 | 19.993 | +4.82% | 0.02693 | 2.252 | 34.91 |
| Copper teapot | 21.087 | 19.973 | +5.58% | 0.03776 | 2.311 | 35.07 |

Both FA3 outputs passed the cross-backend limits of 0.06 latent relative L2, 3.5 RGB MAE and 30 dB PSNR. These measurements compare two compiled Diffusers backends. A native Plow speedup requires a separate full-packet measurement.

### Edit-2511 grouped modulation broadcasts on the two-reference block

For the real 12,384-image-row, 448-padded-text-row BF16 block, six image modulation parts each broadcast one vector into 259 target groups and another into 515 reference groups. The ordinary interpreter covered the text bias, slices and broadcasts in one kernel. The specialized kernel uses coalesced vector loads and stores, materializes the in-place BF16 text result and all 30 named destinations, and checks the exact instruction pattern, buffer spans and object capability before dispatch.

| Positive / negative CFG at block 30 | Control | Grouped kernel |
|---|---:|---:|
| Program 3, Nsight median (µs) | 377.089 / 377.473 | 18.241 / 18.271 |
| Positive full block, two 31-replay visits (ms) | 10.5053 / 10.4484 | 10.2575 / 10.2596 |
| Negative full block, two 31-replay visits (ms) | 10.4447 / 10.6159 | 10.2068 / 10.1644 |

The program has 57,802,752 compulsory bytes across its input and observable outputs. The calibrated 3.092 TB/s memory roof gives 18.69 µs. The observed kernel is within 3% of this estimate. Both full graphs retained 47 kernels. ABBA improved block throughput 2.13% positive and 3.38% negative. The strict eager-policy block and ordinary BF16 block each independently qualified and replayed 46/46 programs. With and without the optional kernel, all 31 named buffers matched their original values at the full program-3 boundary on both CFG branches; the primary eager-policy block retained all 78,538,752 publisher image and live-text values. The standalone bound/guard screen passed all 14,376,960 observable FP32 elements per branch. These timings cover one transformer block.

The ordinary BF16 packet selected the same grouped route on both CFG branches and returned both full image and padded text streams byte-for-byte against the previously qualified ordinary BF16 block. This checks deployment independently of the two-reference eager-arithmetic quality experiment.

### Edit-2511 source VAE first residual block on publisher-layout inputs

| Source geometry, 96 channels | Native full block µs | Calibrated floor µs | Floor / time | Two convolutions, time / floor µs |
|---|---:|---:|---:|---:|
| 1024 × 1024 | 34,952 | 6,655 | 19.0% | 22,160 / 521 |
| 1184 × 896 | 35,312 | 6,733 | 19.1% | 22,398 / 527 |

The ordinary split-bias packet ran the first residual block on the publisher’s complete convolution-entry activations from each raw reference. The H100 calibration measured 3.092 TB/s HBM and 763 BF16 TFLOP/s. Full-block times use five native sequence runs per geometry. The per-operation sweep measured the two convolutions independently of the uninstrumented sequence.

The publisher input and every intermediate retained their original channel-last strides for the reference operations. Each row compares 131,072 preselected coordinates per source. Replaying the publisher operation on the *same native operand* separates local rounding from errors accumulated earlier in the block.

| Compared output | Square differences, same operand | Landscape differences, same operand | Square / landscape differences from the block entry |
|---|---:|---:|---:|
| First normalization | 0 | 0 | 0 / 0 |
| First SiLU | 0 | 0 | 0 / 0 |
| First convolution | 3 | 10 | 3 / 13 |
| Second normalization | 0 | 0 | 3 / 23 |
| Second SiLU | 0 | 0 | 3 / 23 |
| Second convolution | 2 | 10 | 82 / 251 |
| Residual addition | 0 | 0 | 57 / 139 |

On each geometry, reading all seven intermediate tensors preserved every byte of the ordinary native block output. The two convolutions are the first measured local source of disagreement in this residual block and account for about 62% of its swept duration.

On a single-frame source, causal temporal padding puts zero values in every earlier temporal plane. The true publisher residual convolutions were compared against 2D cuDNN convolution using only the last temporal weight slice, channel-last BF16 inputs, BF16 output, then separate bias addition. Both candidate convolutions reproduced every BF16 output in both geometries, including all 100,663,296 values per square convolution and 101,842,944 per landscape convolution.

| Same-input publisher residual op | Original causal convolution ms | 2D cuDNN with implicit spatial padding ms |
|---|---:|---:|
| Square, first / second convolution | 2.881 / 2.884 | 0.638 / 0.643 |
| Landscape, first / second convolution | 2.922 / 2.933 | 0.643 / 0.659 |

Each median uses seven warmed CUDA-event samples on real first-block activations. The 2D arm includes separate bias addition and reuses the prepared last-frame filter. The original arm includes explicit padding. These measurements establish a transfer-free arithmetic reference for the native packet test; converting native packet layouts adds separate costs.

### Turbo two-reference edits with held conditioning on complete publisher trajectories

Each 256² RGBA request used its original ordered sources, initial noise, two guidance branches and eight-step schedule. On the first step both branches extracted their own prefix. The remaining seven steps reused those caches. Only the indicated inputs were substituted; each engine kept its own publisher denoiser, scheduler and decoder. Both compiled runs used inference mode, two warmups and two identical unmodified controls. With the control hook installed, both engines reproduced their corresponding unmodified final latent and image bytes in both orders.

Each cell gives final latent relative L2 / RGBA MAE / alpha MAE / RGBA PSNR in dB. The limits are ≤0.06 / ≤3.5 / ≤3.0 / ≥30.

| Source order | Substitution into publisher pipeline | Eager | Regionally compiled BF16 |
|---|---|---|---|
| Forward | Native source latent only | 0.1294 / 5.62 / 3.98 / 27.25 | 0.2169 / 9.00 / 10.16 / 23.57 |
| Forward | Native language with publisher vision | 0.2257 / 18.99 / 50.69 / 16.21 | 0.0770 / 3.62 / 6.92 / 30.67 |
| Forward | Native language with native vision | 0.0115 / 0.71 / 0.62 / 44.24 | 0.1620 / 6.73 / 9.26 / 26.02 |
| Forward | Native source and native language | 0.1784 / 6.95 / 4.76 / 25.28 | 0.2401 / 9.24 / 10.41 / 23.35 |
| Reverse | Native source latent only | 0.0196 / 0.27 / 0.34 / 44.36 | 0.0169 / 0.23 / 0.29 / 46.20 |
| Reverse | Native language with publisher vision | 0.0122 / 0.22 / 0.29 / 46.36 | 0.0091 / 0.19 / 0.27 / 47.45 |
| Reverse | Native language with native vision | 0.0085 / 0.21 / 0.26 / 47.24 | 0.0112 / 0.21 / 0.30 / 46.69 |
| Reverse | Native source and native language | 0.0200 / 0.28 / 0.35 / 44.07 | 0.0160 / 0.24 / 0.30 / 45.83 |

Replacing only the source VAE latents failed the forward edit on both engines. The native language with native vision passed forward under eager execution and missed all four limits under compilation. The normalized hidden-state error of an isolated language component does not predict the final image. The live compiled forward control matched the archived peer bytes. The live reverse control differed from its archived run by 0.00688 latent relative L2 and 0.193/255 RGBA MAE; each compiled substitution above uses the contemporaneous control. These measurements cover publisher trajectories with selected native inputs. Native full-pipeline qualification uses separate raw requests.

### Turbo native two-source 256² RGBA requests in both orders

The native runtime accepted two raw images, the exact prompt pair and the same initial noise as the BF16 publisher workers. Each request used eight steps and CFG 2. The dedicated language, prefix extraction and cached denoiser packets passed strict qualification and independent replay for 541/541, 585/585 and 488/488 programs, respectively. Each native generation reproduced its own first latent and RGBA pixels on three warm visits.

| Order | Native median ms | Compiled median ms | Peer for quality | Final latent relative L2 | RGBA MAE / 255 | Alpha MAE / 255 | RGBA PSNR dB |
|---|---:|---:|---|---:|---:|---:|---:|
| Forward | 645.25 | 573.19 | Compiled | 0.24499 | 9.672 | 10.745 | 22.93 |
| Forward | 645.25 | 573.19 | Eager | 0.18198 | 7.012 | 4.164 | 25.16 |
| Reverse | 646.14 | 540.10 | Compiled | 0.00959 | 0.271 | 0.320 | 46.17 |
| Reverse | 646.14 | 540.10 | Eager | 0.01133 | 0.264 | 0.314 | 46.18 |

The forward native edit exceeded all four limits on both peers. In reverse order it passed all four. The two publisher executions themselves differed by 0.07167 latent relative L2 and 6.94/255 alpha MAE forward, versus 0.01154 and 0.27/255 in reverse. The raw two-source bundle remains experimental. These warm single-request timings include preparation, denoising and decode to pixels. Loading the weights and writing the PNG are outside that interval. A precision-matched throughput claim also requires auditing intermediate arithmetic and passing quality in both orders.

### Turbo 256² source vision block with cuBLASLt projections

On the H100, the Qwen3-VL source encoder processed 256 tokens with 16 heads of width 72. The first transformer block received the actual input from each of two source images. Four cuBLASLt projections used BF16 operands and FP32 output, followed by FP32 bias addition and BF16 rounding. Both native arms ran twice in alternating order, with 51 timed block replays per visit.

| Source | Original native block, µs | cuBLASLt block, µs | Original / cuBLASLt output relative L2 against publisher |
|---|---:|---:|---:|
| First | 540.8 / 541.2 | 443.2 / 444.3 | 0.001852 / 0.001845 |
| Second | 542.0 / 541.4 | 443.2 / 445.0 | 0.001675 / 0.001682 |

The original isolated block reproduced the output at the corresponding boundary in the full native encoder on both sources. The cuBLASLt block improved native block throughput by about 22%. The table pairs physical kernel medians from the cuBLASLt graph with the summed modeled operation floors for each program. The H100 calibration was 3,092 GB/s and 763 BF16 TFLOP/s. Where a projection dispatched a conversion and a GEMM, the table lists both physical durations.

| Block work | Physical kernel time, µs | Modeled floor, µs |
|---|---:|---:|
| Input LayerNorm | 29.98 | 0.76 |
| QKV projection | 5.95 + 8.22 | 4.10 |
| QKV bias, layout, rotary and attention | 272.45 | 24.36 |
| Attention output projection | 5.92 + 5.57 | 1.62 |
| Residual and MLP LayerNorm | 37.12 | 3.05 |
| MLP expansion | 5.98 + 8.99 | 5.01 |
| MLP bias and GELU | 29.89 | 9.98 |
| MLP contraction | 6.08 + 11.42 | 5.01 |
| Final bias and residual | 13.95 | 2.29 |

The nine program floors total 56.19 µs. In the longest program a separate instruction sweep attributed 106.5 µs to 19 column copies and 64.9 µs to attention. These incremental measurements identify the next layout optimization. They use a different measurement method from the graph timings.

With both raw references and eight denoising steps, the complete native generation improved from 645.25 to 641.32 ms forward and from 646.14 to 641.93 ms in reverse. The compiled BF16 publisher took 573.19 and 540.10 ms respectively. The candidate reproduced its own latent and pixels on three warm visits per order. In reverse it passed the four quality limits against both eager and compiled Diffusers. Forward latent relative L2 was 0.14229 against eager and 0.20553 against compiled, above the 0.06 limit. The source-vision optimization remains experimental.

### Edit-2511 source VAE convolution through the packed encoder output

The publisher encoded the two raw RGB sources on H100 with BF16 weights and compared every packed latent value to the frozen source from the 40-step edit. The candidate used cuDNN 2D convolution for just the two temporally padded convolutions in the first encoder residual. Each used the final temporal filter slice and added the bias after rounding the convolution to BF16. Both the full residual and the final packed source were bit-exact at both geometries.

| Geometry | Complete residual, original → candidate ms | Encode, normalize and pack, original → candidate ms | Packed BF16 values checked |
|---|---:|---:|---:|
| 1024×1024 | 9.64 → 5.08 | 49.84 → 45.27 | 262,144 |
| 1184×896 | 9.77 → 5.16 | 50.90 → 46.14 | 265,216 |

The residual measurements used two paired visits per arm. The whole-encoder times are medians of three warmed CUDA-event samples with the image already on device. Replacing all 25 eligible convolutions by the same 2D rule changed 21,528 square and 61,090 landscape packed values. A held-input comparison of each layer found that 19 of the 25 reproduced the publisher’s convolution with channel-last 2D inputs on both geometries. The six others required different layouts or temporal convolution. These are publisher-side arithmetic and timing results. Native packet conversion and full request latency require independent measurements.

The original tensor strides also matter at the boundary between convolutions. Using the 19 individually exact replacements with the other six convolutions unchanged produced 14,665 and 25,741 unequal packed values at square and landscape sizes. Restoring the publisher's output strides after each replacement made all 262,144 and 265,216 packed values exact. Twelve outputs per source required a layout change. A second run also specialized the other six convolutions. The input convolution used NCHW 2D, the four residual convolutions in down blocks 3 and 4 used a single-frame channel-last 3D convolution with explicit spatial padding, and the output convolution preserved the original 3D shape with zeros in the earlier temporal weight planes. All packed values and all per-convolution samples matched again. These shape- and layout-specific routes form the arithmetic reference for a native encoder.

### Edit-2511 native FlashAttention-3 in a signed 1024² transformer block

H100 SXM 80 GB, one reference, batch one, copper block 0. Both Plow arms used the same row-scaled E4M3 projections, BF16 attention, accumulation policy, adaptive normalization, Q/K rotary and MLP. The candidate changes only the joint attention provider. Four alternating visits per arm took the median of 31 warmed graph replays on each actual input.

| CFG branch | Live rows | Native cuDNN block µs | Native FA3 block µs | Latency reduction | Compiled Diffusers FA3 block µs¹ |
|---|---:|---:|---:|---:|---:|
| Positive | 8,406 | 4,099.15 | 3,871.35 | 5.56% | 3,897.87 |
| Negative | 8,401 | 4,121.25 | 3,861.75 | 6.30% | 3,922.13 |

¹ The compiled peer ran in a separate timing window with the same operands and attention backend. Native block latency was 0.68% and 1.54% lower respectively. These figures cover one transformer block.

| CFG branch | Calibrated BF16 floor µs | Native FA3 inside block, including reset µs | Native standalone µs | Original vLLM FA3 standalone µs |
|---|---:|---:|---:|---:|
| Positive | 1,137.98 | 1,118.79 | 1,239.33 | 1,239.08 |
| Negative | 1,136.63 | 1,117.32 | 1,238.57 | 1,236.08 |

Seven Nsight graph replays per branch contained 39 kernels, one variable-length FA3 forward and its preceding four-byte tile-counter reset. The reset took 0.77–0.80 µs. FA3 reached 101.7% of the separately calibrated 763 BF16 TFLOP/s ceiling in the block and 91.8% in the standalone event benchmark. The minimum traffic counts BF16 Q/K/V and context, FP32 log-sum-exp and the reset. At the measured 3,092.1 GB/s bandwidth, matrix arithmetic sets the floor.

Both signed block packets passed all 46 strict checks and independent replay with identical logical checks. With both real masks and at the 8,192/8,193-row boundaries, all live context bits matched the original FA3 library. Both final streams matched the ordinary block tail supplied with the independently computed FA3 context. The streamed loader returned the same bytes. In the negative 5→0→5 mask sequence, cuDNN and FA3 each preserved the prior five wide output rows. Both complete outputs matched their own same-history oracles, and all active text and image rows matched fresh execution.

The explicit emitter selector is `--image-row-e4m3-fa3 edit_joint_fa3.aot`. The 1,269,318-byte PLOWAOT1 file pins the upstream Hopper cubin, launch layout and redistribution notices. The Rust runtime builds three tensor maps per suffix and reuses the scheduler metadata and log-sum-exp buffer on the execution stream. Inference loads the device image through the CUDA driver. All 215 host descriptors matched the source oracle, and the build reproduced the same object digest. Missing or substituted objects, unsupported row counts, incorrect buckets even at zero padding and an older host all failed closed. The original static-scheduler implementation was rejected after measuring 5.76 ms per block. The opt-in preserves the existing cuDNN default. [vLLM dependency pin](https://github.com/vllm-project/vllm/blob/v0.32.0/cmake/external_projects/vllm_flash_attn.cmake), [FlashAttention source and license](https://github.com/vllm-project/flash-attention/tree/9cd61de38763d712bb6ce56e2a02cc2bf718c89f), [CUTLASS source and license](https://github.com/NVIDIA/cutlass/tree/62750a2b75c802660e4894434dc55e839f322277).


### Edit-2511 gated residual into second image normalization and row packing

The native FA3 block still wrote a 96 MiB FP32 gated residual and immediately read it for the second image normalization. The signed Edit CUDA object can compute the residual in registers, preserve the BF16-rounded skip, run the existing Welford reduction and pack row-scaled E4M3 codes for the MLP. Both arms take the same already-biased FP32 projection. The preceding BF16-to-FP32 bias kernel took 48–49 µs in both arms.

| Physical work on 8,192 × 3,072 values | Minimum bytes | H100 floor µs | Positive µs | Negative µs |
|---|---:|---:|---:|---:|
| Separate residual and normalization/packing | 528,588,804 | 170.95 | 184.70 | 184.59 |
| Fused with the full FP32 residual written | 427,925,508 | 138.39 | 149.48 | 149.26 |
| Fused with an overwritten FP32 residual omitted | 327,262,212 | 105.84 | 114.64 | 114.50 |

The floors use 3,092.1 GB/s, one read of each gate and normalization parameter, FP32 storage for the BF16-rounded skip, and one byte per E4M3 code plus one FP32 scale per row. Six alternating visits timed 24 graph replays each on the two captured copper inputs. All 25,165,824 codes, retained words and materialized residual words per branch matched the split kernels. All 8,192 scales per branch matched.

| Complete signed FA3 block 0 | Separate µs | Fused with retained raw µs | Latency reduction | Physical graph kernels |
|---|---:|---:|---:|---:|
| Positive, 8,406 live attention rows | 3,853.95 | 3,825.75 | 0.73% | 39 → 38 |
| Negative, 8,401 live attention rows | 3,854.10 | 3,829.90 | 0.63% | 39 → 38 |

Both arms used the same executable, packet instructions, precision and FA3 object. Medians cover four alternating visits of 31 warmed replays per arm. The signed block passed all 46 strict checks and independent replay. Complete text and image streams, prefixes through the residual and normalization, two mask histories and streamed partial-run recovery matched byte for byte. Inspecting a normalization temporary restored the original materializing path. The isolated block retained its final FP32 residual for late readback.

The 60-block bank layout has 58 sites where the next access fully replaces the raw residual, and two final bank values that remain readable. The runtime enables write omission only on complete execution with that proven next writer and a private bank. The 114.50–114.64 µs measurements are isolated kernel timings on real operands. The complete-block timings above exercised the observable 149 µs variant.

### Reuse of cuDNN attention plans across Edit-2511 layers

A padded conditioning branch selects the live text and image rows for joint attention. The H100 runtime can reuse one cuDNN plan for layers with identical descriptors, while keeping each layer’s own input and output addresses. The one-reference Edit bundle ran four alternating visits with the same packet, interpreter, sidecar, reference image and starting noise. Each visit started a fresh process.

| One-step request | First image after loading, s | First warm repeat, s | Second warm repeat, s |
|---|---:|---:|---:|
| Independent plans, visit 1 | 51.263 | 2.910 | 2.277 |
| Shared plans, visit 1 | 46.027 | 2.942 | 2.271 |
| Shared plans, visit 2 | 47.088 | 2.927 | 2.271 |
| Independent plans, visit 2 | 50.599 | 2.927 | 2.271 |

All four visits matched the original native latent and PNG bytes. The two-step two-reference run also matched both complete native latent buffers. At 40 steps both the blue and copper one-reference edits reproduced their archived latents and PNGs. These tests measure time to first image in an ordinary process. Attempts to profile the cold control under Nsight Systems exited before yielding a usable graph trace, so the table reports request timing only.
