# H100 image denoiser, VAE and vision blocks

| Model and block | Plow ms | Modeled floor ms | Floor / Plow | Reference ms | Plow / reference |
|---|---:|---:|---:|---:|---:|
| Qwen-Image-Edit-2511 · transformer_blocks.0 | 20.428 | 8.805 | 43.1% | 6.586 | 3.10× |
| Qwen-Image-2.1-Turbo · transformer_blocks.0/extract | 86.660 | 33.784 | 39.0% | 9.465 | 9.16× |
| Qwen-Image-2.1-Turbo · transformer_blocks.0/cached | 37.694 | 16.588 | 44.0% | 4.983 | 7.56× |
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

Unless a row specifies a smaller size, denoisers use batch one, a 1024×1024 target, 128 text tokens and one 4096-token reference image. The cached Turbo step consumes the 4224 text and reference rows saved by the same native layer during prefill. The runs use publisher weights and seeded BF16 hidden states. Diffusers 0.43.0 runs on PyTorch 2.13.0+cu130. Timings are GPU-event medians over 24 measurements after warmup. Packet timings use the forward sequence in a CUDA graph with zeroed inputs. Numerical checks use the reference fixture inputs in a separate launch. There is no production packet for these models to use as a control.

On this H100 SXM 80 GB, the harness measured 3092.1 GB/s for HBM reads, 763.0 TFLOP/s for BF16 GEMM and 47.66 TFLOP/s for IEEE FP32 GEMM. The floor sums the per-instruction maximum of compute and memory time for the emitted packet. The Turbo attention instruction uses FP32 arithmetic. The Edit and FLUX packets use BF16 fused attention with FP32 accumulation. Broadcast reads are charged per output element in the elementwise estimate.

Before fusing the conditioning copies on Edit-2511, the instruction-cap sweep attributed 41.07 ms to attention, 24.00 ms to dense projections and 10.78 ms to copies. That attention instruction alone had a 17.85 ms FP32 compute floor on this GPU. The FLUX text block beats Diffusers. The other six denoiser measurements exceed the Diffusers times. End-to-end image latency and image quality remain unmeasured.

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

All 34 stages of the full vision packet passed the compiler checks. We ran it on BF16 patches from the publisher’s processor for the same repository image fitted to 384×384 pixels. Against the complete Transformers SDPA vision tower, the 196×3584 output had cosine similarity 0.99781 and relative L2 error 0.06633. Relative errors were 0.00231 after layer 0, 0.00773 after layer 7, 0.01845 after layer 15 and 0.09973 immediately before the patch merger. Switching Transformers itself from SDPA to eager attention on the same input and weights gave 0.10077 relative output error against SDPA. Edited-image quality remains unmeasured.

For the four full-attention layers in the reference-image tower, the H100 packet can run BF16 fused attention at head width 80. Alternating the original and candidate first full-attention blocks in one lease gave 1.478 / 1.199 / 1.200 / 1.480 ms. Relative L2 error against this Transformers layer was 0.00113. Across the complete tower the new vision vectors had cosine similarity 0.99761 and relative L2 error 0.06934, compared with 0.99781 and 0.06633 for the earlier packet.

At 96×96, the Edit-2511 block used 36 target, 36 reference and 16 text tokens. The full denoiser packet ran the input projections, all 60 transformer layers and the output head in 115.65 ms (12 warm CUDA graph measurements). The complete Diffusers transformer took 108.13 ms (three measurements after one warmup). On the same seeded BF16 latents, conditioning, timestep and rotary tables, all 4,608 noise-prediction values were finite. Cosine similarity was 0.999989, relative L2 error was 0.00491 and the largest absolute error was 0.0625. This measures one timestep with supplied prompt embeddings.

The first language block used 278 token rows, including 196 reference-image rows and the prompt “Change the background to blue.” Its output had cosine similarity 0.999999 and relative L2 error 0.00163 against Transformers SDPA. Plow used 24 warm graph measurements and Transformers used nine CUDA-event measurements after two warmups.

The full language packet passed 422 compiler program checks. Its 278 token lookups matched the checkpoint embedding table exactly. The 28 layers and final normalization took 31.63 ms in a warm CUDA graph versus 20.31 ms in Transformers SDPA. With identical merged input embeddings and rotary phases, the 214 retained prompt rows had cosine similarity 0.99824 and relative L2 error 0.05939. When the 196 image rows also came from Plow’s vision tower, cosine similarity fell to 0.95378 and relative L2 error rose to 0.30376 against the same Diffusers prompt embeddings. Both outputs were finite. This difference needs an edited-image quality check.

The 96×96 trajectory used a fixed random target, reference latent and 16 positive and negative conditioning rows. With 40 Euler steps and guidance 4, Plow ran 80 complete transformer forwards and decoded the final target through its VAE. All 27,648 decoded channel values were finite. Against Diffusers from the same initial state, the final packed latent had relative L2 error 0.28775. The 8-bit RGB outputs had PSNR 26.20 dB and mean absolute error 8.97/255. This fixture exercises the sampler and decoder with seeded embeddings.

### One-reference edit at 1024×1024

The 214-row prompt bucket used 4,096 target and 4,096 reference rows. On the calibrated H100 the first block took 20.703 ms against an 8.879 ms modeled floor (42.9% of the floor) and 6.702 ms in Diffusers. The whole transformer passed 1,628 compiler checks. Its packet SHA-256 was `bda8b64391a4ca52d2d899eef3a060995fc6c57c6b84d8a2b0b037b61d696223`.

For “Change the background to blue.” with negative prompt “Change the background to red.”, Plow's native tokenizer, vision tower, language encoder and VAE encoder conditioned the 40-step sampler. Both engines started from the identical saved seed-0 target with guidance 4. Plow changed the gray background around the source terminal screenshot to blue. Against the Diffusers result, its RGB mean absolute error was 0.761/255, PSNR was 43.62 dB, and all 3,145,728 decoded channel values were finite. The final packed latent relative L2 error was 0.00684. This is a single edit case.

One warm whole-transformer forward with identical conditioning took 1,242.33 ms in Plow (six measurements) and 403.57 ms in Diffusers (three measurements), with noise-prediction cosine similarity 0.99937. Forty guided sampling steps took 100.83 s and 33.02 s respectively. These timings exclude model load, request preparation and VAE decoding.

A separate cold HTTP request sent a PNG data URL and the same instruction to `POST /api/v1/images`. It returned a 1024×1024 PNG with a blue background in 181.95 s including model loading. A second request used a shorter instruction, the default negative prompt, two steps and WebP. The service returned a decodable 1024×1024 image. Invalid output count and unknown model requests returned HTTP 400 and 404. For a 211-row reference block in the 214-row packet, excluding the three padding rows in joint attention gave relative L2 differences of 0.00221 in the active text rows and 0.00273 in the image rows against the unpadded Diffusers block.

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
