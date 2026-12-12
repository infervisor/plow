# Serving Qwen-Image-2.1-Turbo on H100

All image models share the same HTTP admission limits, CUDA worker routing and request deadlines. [Image serving options](image-edit.md#admission-and-concurrency)

The text-to-image bundle runs the Qwen3-VL language encoder, Qwen-Image-2.1 transformer and four-channel VAE decoder. The example produces 192×192 RGBA images and supports up to 17 retained text tokens. PNG and WebP preserve the decoded alpha channel.

## Reference conditioning

A reference-conditioned bundle fixes the number of sources with `reference.count` (1–4, default 1). It declares `reference_size`, `vision_size`, the `vision` and `vae_encoder` packet paths, and the checkpoint's image `processor` settings. Each size is an ordered width and height in pixels. The source RGBA image must match `reference_size`. The vision encoder reads RGB composited over white. The VAE encoder reads the original four channels.

Emit the language packet with `--image-language --image-language-deepstack`. Compile from the publisher checkpoint layout so the compiler can read `model_index.json` and select the last decoder residual before the language model’s final RMSNorm. With a standalone text encoder from this revision, pass `--image-language-layers 36` explicitly. The same output tap applies to text-only requests. Its sequence capacity includes the language template and the expanded visual slots. Set the prompt's `reference_template` to `<image{}><|vision_start|><|image_pad|><|vision_end|>`. The transformer text bucket counts retained lexical tokens. Its reference bucket counts VAE latent rows. For a 256×256 reference, the language receives 64 visual slots and the transformer receives 256 reference rows. To check the path, run the pixel harness with `--image-edit-reference`, then replay its saved RGBA source and starting noise with `packet_run --cached-flow-fixture`.

The four installed Turbo profiles serve text-to-image requests. Reference editing remains experimental. A staged 256² single-reference edit misses the fixed-noise latent and RGBA limits. With two 256² sources, the prompt uses 128 visual slots and the denoiser consumes 512 source rows. The signed native pipeline produced images in both orders. In reverse order, latent relative L2 against compiled BF16 Diffusers was 0.00959 and alpha MAE was 0.32/255. In forward order those errors reached 0.24499 and 10.74/255. Three- and four-source edits still need raw-image qualification. [Two-source latent and RGBA results](../../perf-data/campaign/image-denoiser-h100/comparison.md#turbo-native-two-source-256%C2%B2-rgba-requests-in-both-orders)

For the 256² H100 Qwen3-VL patch block or full vision encoder, `plowc --image-vision-patch-precision positions` reproduces the publisher’s learned position table. The `split-bias` setting also rounds the patch projection to BF16 before bias addition. Both are opt-in measurement modes. On the staged single-reference fixture, both increased the final latent and RGBA errors. [Patch and full-image measurements](../../perf-data/campaign/image-denoiser-h100/comparison.md#turbo-reference-vision-patch-precision-on-h100)

For the same H100 256² source encoder, `--image-vision-lt-projections` selects cuBLASLt for the QKV, attention output, MLP expansion and MLP contraction projections in each of its 27 transformer blocks. It also supports compiling one transformer block at a time. The first block improved from about 541 to 444 µs on both sources. Full eight-step native editing improved by about 4 ms per image. The forward two-reference edit still exceeds the quality limits. [Block roofline and raw-image results](../../perf-data/campaign/image-denoiser-h100/comparison.md#turbo-256%C2%B2-source-vision-block-with-cublaslt-projections)

## Install the packets

The campaign used Qwen's public Hugging Face checkpoint at the pinned revision below. [Publisher checkpoint](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/tree/fc13ba1986fcb905854dc8de2f52eee395f49b5b)

```bash
hf download Qwen/Qwen-Image-2.1-Turbo --revision fc13ba1986fcb905854dc8de2f52eee395f49b5b --local-dir checkpoint
```

From the install directory in the Nix development shell, emit the language, first-step, cached-step and decoder packets.

```bash
mkdir -p language extract cached decoder
target=(--gpu h100 --arch sm_90a --emit devblob --batch 1)
geometry=(--image-size 192x192 --seq 17 --image-reference-tokens 0)
plowc "${target[@]}" --hf-dir checkpoint --image-language --seq 31 --out language/model.pkt
plowc "${target[@]}" --hf-dir checkpoint "${geometry[@]}" --out extract/model.pkt
plowc "${target[@]}" --hf-dir checkpoint "${geometry[@]}" --image-cached --out cached/model.pkt
plowc "${target[@]}" --hf-dir checkpoint/vae --image-size 192x192 --image-vae-decoder --out decoder/model.pkt
```

The 192×192 packets occupy 45.82 GB in total. The language, extract, cached and decoder packets are 16.39, 14.24, 14.17 and 1.01 GB respectively. Install the matching SM90a speech interpreter beside each packet and run `scripts/bench/plowbench-doctor.sh` in block mode for all four. Configure the scheduler from the publisher’s `model_index.json`. The eight-step schedule uses the specified sigma values. Other requested step counts use an explicit linearly spaced sigma sequence, starting at one and ending with a final Euler update to zero. The bundle controls the default and inclusive bounds.

```python
import json
from pathlib import Path

root = Path('checkpoint')
read = lambda name: json.loads((root / name).read_text())
model = read('model_index.json')
transformer = read('transformer/config.json')
encoder = read('text_encoder/config.json')
rope = encoder['text_config']['rope_scaling']
vae = read('vae/config.json')
prompt = {
    'template': '<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n'
                '<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n',
    'reference_template': '', 'image_token_id': encoder['image_token_id'],
    'prefix_rows': 14, 'rope_theta': encoder['text_config']['rope_theta'],
    'mrope_section': rope['mrope_section'], 'interleaved_rotary': rope['mrope_interleaved'],
    'spatial_positions': True,
}
bundle = dict(
    schema=1, pipeline='cached_flow', model='qwen/qwen-image-2.1-turbo', target_size=[192, 192],
    text_rows=17, axes=transformer['axes_dims_rope'], theta=10000,
    default_steps=len(model['sample_sigmas']), step_range=[1, 150], sample_sigmas=model['sample_sigmas'],
    tokenizer='checkpoint/processor/tokenizer.json', prompt=prompt, language='language/model.pkt',
    denoiser='extract/model.pkt', cached_denoiser='cached/model.pkt', vae_decoder='decoder/model.pkt',
    latents_mean=vae['latents_mean'], latents_std=vae['latents_std'],
)
Path('turbo.json').write_text(json.dumps(bundle, indent=2) + '\n')
```

The language packet in this example accepts 31 tokens including the raw publisher template. The encoder retains its final decoder-layer output before RMSNorm. Removing the 14 system-prefix tokens leaves up to 17 conditioning rows. The transformer updates 144 image tokens of 64 channels at this resolution. Its first step extracts and transfers 32 layers of prefix keys and values for reuse on subsequent steps. Each separate generation starts with fresh conditioning.

At 192×192 and 1024×1024, newly emitted H100 decoder packets can run the second upsampler as a channels-last BF16 cuDNN convolution. The matching SM90a VAE interpreter must include the portable `Conv2dF32` opcode. The runtime uses the packet implementation when the cuDNN plan or the native conversion kernels are unavailable.

## Generate an image

Validate `plowrt serve --image-bundle turbo.json --plan-only` and start `plowrt serve --image-bundle turbo.json` through the GPU queue. `GET /api/v1/images/models/qwen/qwen-image-2.1-turbo/endpoints` reports the installed geometry and sampling settings.

```bash
curl --fail-with-body -sS http://localhost:8080/api/v1/images -H 'Content-Type: application/json' \
  -d '{"model":"qwen/qwen-image-2.1-turbo","prompt":"A small sailboat on a blue lake.","seed":42,"size":"192x192","output_format":"png","provider":{"options":{"plow":{"num_inference_steps":8}}}}' \
  | jq -er '.data[0].b64_json' | base64 -d > sailboat.png
```

Add a `negative_prompt` and a `true_cfg_scale` above one to `provider.options.plow` to enable true classifier-free guidance. The default scale is one. Both prompts must fit the installed text capacity. Plow caches each polarity’s own prefix keys and values and masks unused text rows separately. A request with `{"num_inference_steps":3,"negative_prompt":"Lake","true_cfg_scale":2.0}` takes three Euler steps and evaluates both polarities at each step.

For a 1024×1024 install, compile both denoisers and the decoder for that geometry and set `target_size` to `[1024, 1024]`. The full-length 17-row text bucket uses 4,096 target tokens. On the H100, the decoder reuses scratch between instructions after the previous tensor’s final read. This lets the text encoder, both denoisers and the decoder stay loaded across requests. Multiple `--image-bundle` arguments can register different sizes under the same model ID. Request `size: "1024x1024"` or `resolution: "1K"` to select the larger packet.

## Compare with the publisher pipeline

The harness saves the same initial noise, prompt and schedule for the official Diffusers pipeline and the native runner. Set `repo` to the repository path and `scratch` to a campaign directory outside the repository. Use the `image-reference` Nix shell with the peer Python interpreter and submit the GPU commands through the queue after the doctor checks.

```bash
python "$repo/scripts/block_layer_bench.py" checkpoint/transformer --image-tokens 17,144,0 \
    --image-whole-denoiser --image-bundle turbo.json --image-fixture "$scratch" \
    --image-edit-prompt 'A small sailboat on a blue lake.' --out "$scratch/peer.json"
packet_run turbo.json image.denoiser --cached-flow-fixture "$scratch/cached_flow" --iters 4
```

For the H100 192×192 eight-step fixture above, the shared-noise final latent measured 0.01541 relative L2 error against Diffusers. The RGBA output measured 1.227 levels of mean absolute error on the 0–255 scale and 41.76 dB PSNR. Alpha alone measured 0.0971 levels of mean absolute error. The row-fused native prompt-to-pixels median was 193.21 ms across ten samples. The installed release with the cuDNN decoder upsampler measured 187.41 ms across five warm samples, versus 344.78 ms across seven samples in BF16 Diffusers 0.43.0 on the same H100 (45.6% lower latency). With the row-fused packet, five warm requests to the OpenRouter-style HTTP endpoint measured 195.70 ms median including PNG encoding and local transport. Loading weights on the first HTTP request took the total to 49.53 seconds.

On the same H100, the native runner copies the 32 extracted prefix tensors directly to the cached denoiser for unguided requests. Nsight measured 32 device copies and five stream synchronizations between the extract and first cached graph launches. The previous path made 64 copies, 36 synchronizations and 32 temporary device allocations. Two traced warm eight-step requests took 311.13 and 312.05 ms, down from 314.83 and 315.01 ms. Guided requests retain one contiguous device snapshot per prompt. Both paths reproduced the earlier PNG and final latent bytes exactly.

Add `--image-negative-prompt Lake --image-guidance-scale 2 --image-sampling-steps 3` to the peer command to reproduce the guided comparison, using a separate fixture directory. The positive and negative prompts retained 17 and 9 rows respectively. The native final latent measured 0.02149 relative L2 error, with RGBA mean absolute error 1.107/255, alpha mean absolute error 0.388/255 and 42.42 dB PSNR. The four warm native runs measured 297.38–297.77 ms, compared with a 311.92 ms publisher median for this three-step example.

PNG and WebP preserve all four decoded channels. JPEG composites transparency over white.


At a qualified 4096-row target bucket, a CUDA packet can advertise an additional exact-capacity attention sequence. `forward_full_prefix` requires the number of live cached K/V rows to equal `full_prefix_rows`. `forward_text_ref_target` requires all text rows to be valid and a contiguous sequence of text, optional single reference and target rows. Its text/reference counts must match `block_causal_text_rows` and `block_causal_reference_rows`. The text-only server supplies an identity row order, checks those parameters, and uses the default masked or live-prefix sequence for shorter prompts. Older packets continue through their default sequence. The 192×192 installation uses native prefix attention at every supported prompt length.

If the compiler proves every instruction in the exact-capacity extraction sequence omits the dense attention bias, it records `block_causal_implicit_mask=1`. For a full-length prompt the runner can then skip building and uploading this tensor. At 1024×1024 with 17 retained text rows and no reference image, this saves 67,667,076 input bytes per conditioning setup. Shorter prompts use their dense masks.

### Decoder shortcuts

On H100 the compiler can declare a seven-instruction decoder program as
`cuda.shortcut_add.bf16.v1.<program>`. Two source slices supply alternating
output rows. Each source pixel covers two horizontal pixels. The kernel adds
the expanded shortcut to the residual and rounds once to BF16. The runtime
checks the copy strides, offsets, dimensions, tensor extents, instruction
order and intermediate visibility before selecting the kernel. Inspection
and objects without the kernel use the original packet instructions.
`packet_bench --seq` lists the active program indices under
`shortcut_add_programs`.
