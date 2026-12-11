# H100 image denoiser blocks

| Model and block | Plow ms | Modeled floor ms | Floor / Plow | Diffusers ms | Plow / Diffusers |
|---|---:|---:|---:|---:|---:|
| Qwen-Image-Edit-2511 · transformer_blocks.0 | 79.050 | 24.002 | 30.4% | 6.586 | 12.00× |
| Qwen-Image-2.1-Turbo · transformer_blocks.0/extract | 123.951 | 32.219 | 26.0% | 9.465 | 13.10× |
| Qwen-Image-2.1-Turbo · transformer_blocks.0/cached | 56.211 | 15.818 | 28.1% | 4.983 | 11.28× |
| FLUX.3 Image Klein · txt_mode_blocks.0 | 0.954 | 0.135 | 14.2% | 0.833 | 1.15× |
| FLUX.3 Image Klein · mode_blocks.image.0 | 28.837 | 6.980 | 24.2% | 3.140 | 9.18× |
| FLUX.3 Image Klein · mode_blocks.image_cond.0 | 28.835 | 6.980 | 24.2% | 3.136 | 9.20× |
| FLUX.3 Image Klein · single_transformer_blocks.0 | 80.766 | 23.570 | 29.2% | 6.937 | 11.64× |

Batch one, 1024×1024 target, 128 text tokens and one 4096-token reference image. The cached Turbo step consumes the 4224 text and reference rows saved by the same native layer during prefill. The runs use publisher weights and seeded BF16 hidden states. Diffusers 0.43.0 runs on PyTorch 2.13.0+cu130. Timings are GPU-event medians over 24 measurements after warmup. Packet timings use the forward sequence in a CUDA graph with zeroed inputs. Numerical checks use the reference fixture inputs in a separate launch. There is no production packet for these models to use as a control.

On this H100 SXM 80 GB, the harness measured 3092.1 GB/s for HBM reads, 763.0 TFLOP/s for BF16 GEMM and 47.66 TFLOP/s for IEEE FP32 GEMM. The floor sums the per-instruction maximum of compute and memory time for the emitted packet. Its 128-wide attention uses FP32 arithmetic. Broadcast reads are charged per output element in the elementwise estimate.

Before fusing the conditioning copies on Edit-2511, the instruction-cap sweep attributed 41.07 ms to attention, 24.00 ms to dense projections and 10.78 ms to copies. The attention operation alone has a 17.85 ms FP32 compute floor on this GPU. The current native blocks miss the Diffusers latency gate. End-to-end image latency and image quality remain unmeasured.

Edit-2511 image and text outputs achieved relative L2 errors of 0.00325 and 0.00228 on this fixture after preserving the BF16 rounding before the learned Q/K gain. The cached Turbo output achieved 0.00319 using the prefix K/V produced by Plow with a different target tensor and timestep modulation.

The CSV records each measured packet digest. FLUX rows use the original two-instruction scalar shift. The Qwen rows use a single BF16-rounded addition. In a four-arm Edit-2511 comparison, the two-instruction version measured 82.818 and 82.808 ms, and the single addition measured 82.535 and 82.522 ms.

Writing repeated timestep conditioning directly to its destination removed 12 copies from Edit-2511. Four alternating measurements in one lease gave 82.457 and 82.451 ms for the prior packet and 79.043 and 79.039 ms for the fused packet. Both output streams retained the reported error against Diffusers.

The Edit-2511 checkpoint uses the Qwen2.5-VL conditioner and the Qwen image VAE. Both still fail full checkpoint binding in the current compiler. Image preprocessing, denoising through the full schedule, VAE decoding and the image API remain outside the verified block results.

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
