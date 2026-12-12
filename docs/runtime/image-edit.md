# Serving Qwen-Image-Edit-2511 on H100

The CUDA image route accepts one base64 image data URL and returns one image. The installed packet determines the target resolution and prompt capacity. Plow resizes the input to the bundle's reference and conditioning dimensions. A square input preserves its aspect ratio in the example configuration.

For text-only FLUX.3 Image Klein, the same service accepts a flow-map bundle with its own geometry, token budget and default step count. [FLUX serving and bundle instructions](image-flow-map.md)

The Qwen-Image-2.1-Turbo bundle supports text-to-image generation and its publisher’s cached sampling schedule. [Turbo serving and bundle instructions](image-cached-flow.md)

## Admission and concurrency

Each successful synchronous request returns one image. The server reserves capacity before reading the image body. Two CPU workers can preprocess references and validate tokenized prompts while a GPU is busy. The GPU worker can start the next request while the preceding response is encoded and serialized.

| Serve option | Default | Meaning |
|---|---:|---|
| `--image-devices` | `0` | Comma-separated visible CUDA ordinals. Each device can execute one request and retain its most recent profile. |
| `--image-queue-capacity` | 8 | Additional in-flight requests across the server. When the limit is full, new requests receive HTTP 429. Zero permits one in-flight request per configured device. |
| `--image-queue-timeout-ms` | 120000 | Deadline for reading the upload, preprocessing and waiting for a worker. Expiration returns HTTP 503. |
| `--image-request-timeout-ms` | 300000 | Total server deadline, including inference and response encoding. Expiration returns HTTP 504. |
| `--image-affinity-ms` | 2000 | A free worker prefers a request matching its resident profile. Once the oldest ready request reaches this age, it goes next. Zero gives oldest-first dispatch. |

An incoming request prefers an idle device with the matching profile. On disconnect or timeout, the server releases a waiting request immediately. An active request checks for cancellation between denoising steps. A GPU call already in progress finishes before another request uses its packets.

The model endpoints list the installed sizes, conditioning capacities, supported reference counts and sampling options. The server validates the positive prompt and any active negative prompt against the actual token template. If multiple profiles fit, it prefers the first installed geometry and then the smallest compatible text bucket. A reference with a matching publisher geometry takes precedence over legacy resizing.

Successful responses include `Server-Timing` durations in milliseconds for preparation, queue wait, profile loading, conditioning, denoising, VAE decoding and response encoding. Turbo reports the first prefix extraction separately. Edit loads some packets lazily during conditioning and denoising, so those durations also include its stage-local loads. The `/metrics` endpoint exposes `plowrt_image_*` counts for requests, completions, capacity rejections, expirations, disconnected clients and profile loads, plus gauges for queued and running requests.

## Install the packets

Use the [Edit-2511 checkpoint](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) and the normal Nix development shell. In an install directory with the checkpoint available as `checkpoint/`, emit each packet into its own subdirectory. The text budget includes merged vision rows and template tokens. The 278-row language packet below produces up to 214 retained conditioning rows.

```bash
mkdir -p vision language denoiser encoder decoder
target=(--gpu h100 --arch sm_90a --emit devblob --batch 1)
plowc "${target[@]}" --hf-dir checkpoint/text_encoder --image-size 392x392 --out vision/model.pkt
plowc "${target[@]}" --hf-dir checkpoint --image-language --seq 278 --out language/model.pkt
plowc "${target[@]}" --hf-dir checkpoint --image-size 1024x1024 --seq 214 \
    --image-reference-tokens 4096 --out denoiser/model.pkt
plowc "${target[@]}" --hf-dir checkpoint/vae --image-size 1024x1024 --out encoder/model.pkt
plowc "${target[@]}" --hf-dir checkpoint/vae --image-size 1024x1024 \
    --image-vae-decoder --out decoder/model.pkt
```

Install each packet's compatible SM90a speech interpreter beside it. Check each component with the block-mode `plowbench-doctor.sh` before leasing a GPU. The H100 path uses cuBLASLt and cuDNN 9 for the marked projections and self-attention operations.

Create the bundle beside the component directories using the checkpoint's processor, scheduler and VAE settings.

```sh
jq -n --slurpfile p checkpoint/processor/preprocessor_config.json \
  --slurpfile s checkpoint/scheduler/scheduler_config.json --slurpfile v checkpoint/vae/config.json '
{
  "axes": [
    16,
    56,
    56
  ],
  "theta": 10000,
  "text_rows": 214,
  "schema": 1,
  "model": "qwen/qwen-image-edit-2511",
  "target_size": [
    1024,
    1024
  ],
  "reference_size": [
    1024,
    1024
  ],
  "conditioning_size": [
    384,
    384
  ],
  "vision_size": [
    392,
    392
  ],
  "prompt": {
    "template": "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user\u0027s text instruction should alter or modify the image. Generate a new image that meets the user\u0027s requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
    "reference_template": "Picture {}: <|vision_start|><|image_pad|><|vision_end|>",
    "image_token_id": 151655,
    "prefix_rows": 64,
    "rope_theta": 1000000.0,
    "mrope_section": [
      16,
      24,
      24
    ],
    "spatial_positions": false
  },
  "default_steps": 40,
  "step_range": [1, 150],
  "default_guidance": 4.0,
  "default_negative_prompt": " ",
  "tokenizer": "checkpoint/processor/tokenizer.json",
  "vision": "vision/model.pkt",
  "language": "language/model.pkt",
  "denoiser": "denoiser/model.pkt",
  "vae_encoder": "encoder/model.pkt",
  "vae_decoder": "decoder/model.pkt",
  "processor": $p[0], "scheduler": $s[0],
  "latents_mean": $v[0].latents_mean, "latents_std": $v[0].latents_std
}' > edit-2511.json
```

Validate the local bundle using `plowrt serve --image-bundle edit-2511.json --plan-only`. Start `plowrt serve --image-bundle edit-2511.json` under the GPU queue. Existing server API keys apply to the image endpoints.

On CUDA, the image runtime reads weight initializers into bounded host buffers during binding. Repeated edits can keep the denoiser and language encoder on the device. The vision and VAE stages borrow denoiser scratch while it is idle. Serial VAE programs can share private temporaries when each program overwrites them before reading. Under device memory pressure the runtime releases cached packets and retries the affected stage.

## Request an edit

`GET /api/v1/images/models` lists installed image models. Use `GET /api/v1/images/models/qwen/qwen-image-edit-2511/endpoints` for this bundle's supported size and settings. The POST request follows the [OpenRouter Images API](https://openrouter.ai/collections/image-models/).

```bash
base64 -w0 reference.png | jq -Rs '{
  model:"qwen/qwen-image-edit-2511",
  prompt:"Change the background to blue.",
  input_references:[("data:image/png;base64," + .)],
  size:"1024x1024",seed:0,output_format:"png",
  provider:{options:{plow:{num_inference_steps:20,true_cfg_scale:4.0,
    negative_prompt:"Change the background to red."}}}
}' | curl --fail-with-body -sS -H 'Content-Type: application/json' \
    --data-binary @- http://127.0.0.1:8080/api/v1/images | jq -er '.data[0].b64_json' | base64 -d > edited.png
```

Set `output_format` to `png`, `jpeg` or `webp`. The response includes the MIME type. Guidance above one runs both prompt polarities. The seed selects the initial noise from Plow's generator. Cross-engine comparisons use the same saved initial latent tensor.

The operator sets `default_steps` and the inclusive `step_range` per bundle. The request can override the default with `provider.options.plow.num_inference_steps`. The same compiled block runs at every step count. To benchmark the same default, pass `--image-bundle edit-2511.json` to `scripts/block_layer_bench.py` with `--image-whole-denoiser`, `--image-tokens` and `--image-fixture`. A benchmark override uses `--image-sampling-steps`. A one-step schedule goes directly from sigma 1 to 0. The reference harness disables terminal stretching for that singleton schedule because Diffusers 0.43.0 otherwise divides by zero.
