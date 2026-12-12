# Serving FLUX.3 Image Klein on H100

All image models share the same HTTP admission limits, CUDA worker routing and request deadlines. [Image serving options](image-edit.md#admission-and-concurrency)

Each request returns one RGB image. The H100 installation serves raw prompts at 192×192 and 1024×1024 with 80 template-inclusive rows, and at 256×192 with 160 rows. At 256×192 it also serves edits with one 192×192 source encoder. The publisher's default sampler uses 16 steps. The endpoint reports minimum and maximum conditioning rows including the chat template. With padding in multiples of 80, a 160-row packet accepts 81–160 tokenized rows. Install an 80-row packet at the same geometry to admit shorter captions.

The same API serves Qwen-Image-2.1-Turbo with its own sigma schedule and RGBA decoder. [Turbo serving and bundle instructions](image-cached-flow.md)

## Install the model

The H100 campaign used the public Unsloth redistribution. Its 24 pipeline files matched the publisher manifest. To reproduce that download, run the following command from the install directory. [Unsloth checkpoint](https://huggingface.co/unsloth/flux-3-image-klein/tree/67662613c10c92a1364cb3da8c6f7447977c7ce9) · [Publisher manifest](https://huggingface.co/black-forest-labs/flux-3-image-klein/tree/3b767ff9b5261d71645e2ec49d87d298d955238d)

```bash
hf download unsloth/flux-3-image-klein --revision 67662613c10c92a1364cb3da8c6f7447977c7ce9 \
  --include config.json modular_model_index.json LICENSE.md NOTICE.md 'text_encoder/*' 'transformer/*' 'vae/*' \
  --local-dir checkpoint
```

Emit the packets from the install directory in the Nix development shell.

```bash
mkdir -p language denoiser decoder
target=(--gpu h100 --arch sm_90a --emit devblob --batch 1)
plowc "${target[@]}" --hf-dir checkpoint/text_encoder --image-language \
    --image-language-layers 4,8,12,16,20,24,28,32 --seq 80 --out language/model.pkt
plowc "${target[@]}" --hf-dir checkpoint/transformer --image-size 192x192 \
    --seq 80 --image-reference-tokens 0 --out denoiser/model.pkt
plowc "${target[@]}" --hf-dir checkpoint/vae --image-vae-decoder \
    --image-size 192x192 --out decoder/model.pkt
```

For a 1024×1024 bundle, use `--image-size 1024x1024` for the denoiser and decoder and set `target_size` to `[1024, 1024]`. Both sizes can share the language packet. Pass both bundles to `plowrt serve` with repeated `--image-bundle` arguments. Requests select a bundle with `size`, `resolution` and `aspect_ratio`. When several installed sizes match, Plow uses the first match in command-line order. Each size has its own entry in the model’s endpoints response.

The three 192×192 packets total 18.10 GB. Install the compatible SM90a speech interpreter next to each packet and run the block-mode `plowbench-doctor.sh` for each component. Create the bundle using the checkpoint and a reference environment with PyTorch and safetensors.

```python
import json
from pathlib import Path
from safetensors import safe_open
from tokenizers import Tokenizer

root = Path("checkpoint")
model = json.loads((root / "config.json").read_text())
text = json.loads((root / "text_encoder/config.json").read_text())
vae = json.loads((root / "vae/config.json").read_text())
tokenizer = Tokenizer.from_file(str(root / "text_encoder/tokenizer.json"))
with safe_open(root / "vae/diffusion_pytorch_model.safetensors", framework="pt") as weights:
    mean = weights.get_tensor("bn.running_mean").bfloat16()
    var = weights.get_tensor("bn.running_var").bfloat16()
bundle = {
    "schema": 1, "pipeline": "flow_map", "model": "black-forest-labs/flux-3-image-klein",
    "target_size": [192, 192], "text_rows": 80,
    "default_steps": model["sampler"]["steps"], "step_range": [1, 150],
    "shift": model["sampler"]["alpha"], "axes": model["dit"]["axes_dim"],
    "theta": model["dit"]["theta"], "image_rope_scale": model["dit"]["image_rope_scale"],
    "tokenizer": "checkpoint/text_encoder/tokenizer.json", "language": "language/model.pkt",
    "denoiser": "denoiser/model.pkt", "vae_decoder": "decoder/model.pkt",
    "latents_mean": mean.float().tolist(),
    "latents_std": (var + vae["batch_norm_eps"]).sqrt().float().tolist(),
    "prompt": {
        "template": "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
        "reference_template": "", "image_token_id": text["image_token_id"], "prefix_rows": 0,
        "rope_theta": text["text_config"]["rope_theta"],
        "mrope_section": text["text_config"]["rope_scaling"]["mrope_section"],
        "spatial_positions": False, "interleaved_rotary": True,
        "padding": {"multiple": model["text_encoder"]["pad_multiple"],
                    "token_id": tokenizer.token_to_id("<|endoftext|>"), "position": 1},
    },
}
Path("klein.json").write_text(json.dumps(bundle, indent=2))
```

To reproduce the 256×192 profiles, emit the language packet at `--seq 160`, the decoder at `--image-size 256x192`, and a denoiser at each required reference count. Both profiles use the same language and decoder packets.

| Request | Denoiser flags | Additional bundle fields |
|---|---|---|
| Raw prompt | `--image-size 256x192 --seq 160 --image-reference-tokens 0` | `"target_size":[256,192],"text_rows":160,"references":[]` |
| One source | `--image-size 256x192 --seq 160 --image-reference-tokens 144` | `"target_size":[256,192],"text_rows":160,"references":[{"size":[192,192],"vae_encoder":"encoder/model.pkt"}]` |

Emit the source encoder with `plowc "${target[@]}" --hf-dir checkpoint/vae --image-size 192x192 --out encoder/model.pkt`. Point each manifest at its corresponding denoiser, then register both with `--image-bundle`. For the editing profile supply one `data:image/png;base64,…` string in the request’s `input_references` array. The normal endpoint selects the profile by size, token bucket and reference count. At 256×192, four concurrent raw-prompt clients completed 18 warm requests at 3.266 images/s, with 2.019 images/s for a matched compiled Diffusers singleton worker. [Serving measurements](../../perf-data/campaign/image-serving-h100/comparison.md#klein-complete-http-requests-at-256192)

For two-source qualification at 256×192, the experimental H100 source encoder accepts `--image-klein-reference-bf16-weights` at 192×192. It rounds encoder parameters to BF16 and retains the existing activation arithmetic. The full 16-step native edits passed eight comparisons against compiled Diffusers across two source orders, two seeds and two peer VAE precision settings. In eager Diffusers comparisons, forward seed 0 exceeded the 0.06 latent-error limit with both the BF16 and FP32 VAE. The installed route supports one reference. [Two-source precision measurements](../../perf-data/campaign/image-denoiser-h100/comparison.md#klein-source-encoder-precision-and-two-reference-edit-quality)

At 192×192, the release runtime generated a 16-step image in 424 ms warm on H100. The BF16 Diffusers baseline took 655 ms with the same raw prompt and initial noise. The native HTTP route returned the PNG in 428 ms warm. The image had 44.29 dB PSNR against the baseline. [Campaign results](../../perf-data/campaign/image-denoiser-h100/comparison.md)

## Optional text prompt upsampling

A text-to-image profile can bind a separately installed prompt upsampler. Its bundle field names the served language model, the publisher policy file relative to the image bundle, and the generation limit.

```json
"prompt_upsampler": {
  "model": "flux-3-image-klein-pup",
  "system_prompts": "pup/system_prompts.json",
  "max_new_tokens": 3584
}
```

Load the matching checkpoint and native language packets under that slug with `--assets`. The endpoint reports `provider_options.prompt_upsampling` when the bound model has a live engine and a checkpoint chat template. Set `provider.options.plow.prompt_upsampling` to `true` to request the publisher's text-to-image policy, greedy decoding and disabled thinking. The server conditions the image on the resulting caption and checks its token length against installed image profiles. Raw prompting remains the default. For text layout expansion the policy file must contain the publisher’s `t2i_bbox` entry. Set `prompt_upsampling` to `true` and supply an array such as `[{"id":"boat","bbox":[0.25,0.15,0.75,0.85],"desc":"sailboat"}]`. Coordinates are normalized and ordered as top, left, bottom, right. The caption reconciler keeps the supplied coordinates and can retain additional elements cited by the model. For a complete raw caption, pass `boxes` with upsampling disabled and cite each element by `<id>` in the prompt. Plow appends the publisher-format table after the caption. A raw editing layout may use `from: "ref_image_0"` with `src_bbox` and `tgt_bbox` for an attached reference. A null target removes the element. Text and layout modes require a compatible image token bucket for the generated caption. The `upsample` field in `Server-Timing` measures the additional captioning latency. A loopback H100 request at 192² produced byte-identical PNGs from a raw layout and its fully rendered publisher-format caption at the same seed.

## Serve and verify

```bash
plowrt serve --image-bundle klein.json --plan-only
plowrt serve --image-bundle klein.json --port 8080
```

The first request loads the language, transformer and decoder packets. Consecutive requests reuse those packets and their captured CUDA graphs. Selecting a different image model releases the previous packets. A failed initialization drops partially loaded packets, and a failed inference invalidates the resident state before another request can use it.

Query `GET /api/v1/images/models/black-forest-labs/flux-3-image-klein/endpoints` for the installed geometry and step range. `provider.options.plow.num_inference_steps` overrides the bundle default for that request. The route accepts text input, a seed and PNG, JPEG or WebP output.

```bash
curl -fsS http://localhost:8080/api/v1/images -H 'Content-Type: application/json' \
  -d '{"model":"black-forest-labs/flux-3-image-klein","prompt":"A small sailboat on a blue lake.","seed":42,"size":"192x192","provider":{"options":{"plow":{"num_inference_steps":16}}}}' \
  | jq -r '.data[0].b64_json' | base64 -d > klein.png
```

For parity, the official Diffusers modular pipeline and Plow consume the same raw prompt and initial BF16 noise. The harness stores the final latent and decoded image from each backend. Run the GPU commands through the queue after the doctor check.

```bash
python scripts/block_layer_bench.py checkpoint/transformer --image-tokens 80,144,0 \
    --image-whole-denoiser --image-bundle klein.json --image-fixture "$scratch" \
    --image-edit-prompt 'A small sailboat on a blue lake.' --out "$scratch/peer.json"
packet_run klein.json image.denoiser --flow-map-fixture "$scratch/flow_map"
```

The 16-step H100 fixture measured 0.01702 final-latent relative L2, RGB mean absolute error 0.653 on the 0–255 scale, and 44.29 dB PSNR. Both paths used BF16 VAE weights. Against an additional Diffusers run with the publisher’s specified FP32 VAE, the same native image measured RGB mean absolute error 0.522 and 44.54 dB PSNR.

With the publisher VAE and the BF16 Euler update, the same fixture measured final-latent relative L2 0.01109, RGB mean absolute error 0.393/255 and PSNR 49.57 dB.
