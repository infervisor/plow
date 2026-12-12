# Serving Qwen-Image-Edit-2511 on H100

The CUDA image route accepts the ordered base64 image data URLs specified by the installed profile and returns one image. The example below uses one reference. The installed packet determines the target resolution and prompt capacity. Plow resizes the input to the bundle's reference and conditioning dimensions. A square input preserves its aspect ratio in the example configuration.

For text-only FLUX.3 Image Klein, the same service accepts a flow-map bundle with its own geometry, token budget and default step count. [FLUX serving and bundle instructions](image-flow-map.md)

The Qwen-Image-2.1-Turbo bundle supports text-to-image generation and its publisher’s cached sampling schedule. [Turbo serving and bundle instructions](image-cached-flow.md)

## Admission and concurrency

Each successful synchronous request returns one image. The server reserves capacity before reading the image body. Two CPU workers can preprocess references and validate tokenized prompts while a GPU is busy. For Edit they resize the source separately for vision conditioning and VAE encoding, and pack the vision patches before GPU admission. The prepared patches and VAE RGB pixels stay with the bounded request until their GPU stages consume them. The GPU worker can start the next request while the preceding response is encoded and serialized.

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

The host uses Rust’s `image` crate for PNG (`png`), lossless WebP (`image-webp`) and JPEG uploads (`zune-jpeg`). JPEG output uses `turbojpeg` bindings to libjpeg-turbo with quality 75 and 4:4:4 chroma. The host uses SIMD base64 for ordinary uploads and writes encoded responses into a preallocated JSON buffer. Wrapped upload payloads are also accepted. At 1024² JPEG encoding took 3.93–4.05 ms, PNG 7.54–8.20 ms and lossless WebP 7.62–8.14 ms on the two benchmark images. [Host codec measurements](../../perf-data/campaign/image-serving-h100/comparison.md#host-codecs-and-response-serialization)

When two Edit profiles use the same denoiser and language packet paths, their GPU worker keeps those packets resident across a switch. In the tested square and 4:3 alternating workload, one-step requests after a switch took 2.51 s median, down from 37.64 s. The server still computes the selected vision and language conditioning for each request. [Profile-switch timings](../../perf-data/campaign/image-serving-h100/comparison.md#reuse-of-edit-packets-across-reference-profile-switches)

## Serving choices and qualification

A Diffusers worker can keep a pipeline resident and execute several compatible prompts as one batch. A serving layer can bound the queue, select warm replicas and form a batch from waiting requests. Diffusion engines can also schedule at denoising-step boundaries when the model supports the required state and attention masks. An asynchronous job API can expose status and cancellation for long edits. [Diffusers batch inference](https://huggingface.co/docs/diffusers/en/using-diffusers/batched_inference) · [Triton dynamic batching](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html) · [vLLM-Omni execution modes](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion/execution_modes/) · [fal queue API](https://fal.ai/docs/documentation/model-apis/inference/queue)

Plow multiplexes waiting requests across configured workers. On each GPU the selected packet runs one image from conditioning through decode. This preserves the measured block kernels, fused operations, persistent weights and Turbo's separate extraction and cached-reuse paths. A second image currently requires another request. For one H100 shared between Turbo and Klein 1024², six interleaved arrivals finished in 24 seconds with `--image-affinity-ms 15000`. The 2-second default took 105 and 125 seconds across the paired runs. Set the age according to the wait that other profiles can tolerate. [Serving measurements](../../perf-data/campaign/image-serving-h100/comparison.md)

Qualify each new shape and guidance mode with the same initial latents, steps and references in the publisher pipeline. Measure one transformer block against the compute and memory floors, check fusion and physical kernel times, then check full-image parity and HTTP latency. For a two-image Turbo 1024² packet, a 25% throughput gain over the measured 1.2714 s singleton requires at most 2.034 s for the pair before queue and HTTP costs. Step scheduling needs a packet that supports independent per-image timesteps, masks and cache ownership. [Block measurements](../../perf-data/campaign/image-denoiser-h100/comparison.md)

## Model coverage on H100

The H100 qualification installation contains ten profiles. Each profile accepts a seed and a runtime step count from 1 to 150. The catalog reflects the bundles present on that server. Adding a compiler path alone does not qualify a new production profile.

| Model | Qualified installed profiles | Remaining publisher coverage |
|---|---|---|
| Qwen-Image-Edit-2511 | One RGB reference, 1024² target, up to 214 retained conditioning rows, 40 steps by default and true CFG. The square profile passes both 40-step image fixtures and the legacy profile accepts nonsquare references | Two ordered sources pass four two-step checks at 1184×896. The 40-step screenshot exceeds the latent error limit. The checkpoint includes the publisher’s integrated LoRA effects. Arbitrary external adapters require separate support. |
| Qwen-Image-2.1-Turbo | Text-to-RGBA at 192² and 1024² with 17 retained rows, and 1152×768 and 768×1152 with 64 rows. Eight steps by default. The square and rectangular profiles support negative-prompt CFG | The staged 256² single-source edit misses the latent and RGBA gates. The native two-source 256² edit passes all four image-quality limits in reverse order and misses them in forward order against both eager and compiled Diffusers. The bundle format supports fixed counts from one to four. Three- and four-source edits, additional text buckets and the seven publisher resolutions around four megapixels require qualification. |
| FLUX.3 Image Klein | Raw RGB generation at 192² and 1024² with 80 template-inclusive rows, plus 256×192 generation and single-source editing with 160 rows. The source encoder accepts 192². Default 16 steps | Two ordered references miss the full-image quality gate. Other source counts up to the publisher's limit of ten, more geometries and image-conditioned prompt upsampling still require qualification. |


The four installed Turbo profiles serve zero-source generation. The campaign records the fixed-noise latent, RGBA, alpha and PSNR results for each shape and the single-source staging profile. [Turbo reference qualification](../../perf-data/campaign/image-denoiser-h100/comparison.md#turbo-reference-count-and-quality-gates)

Two additional Turbo profiles passed the eight-step publisher comparison with 64 retained text rows. At 1152×768 and 768×1152, final latent relative L2 was 0.0204 and 0.0365, and RGBA PSNR was 40.72 and 36.00 dB. With the rectangular cuDNN decoder, warm generation took 1.111 and 1.109 seconds on Plow. Compiled Diffusers took 0.968 and 0.960 seconds, and eager Diffusers took 1.234 and 1.250 seconds. With matched initial noise, the native and compiled images had RGBA PSNRs of 45.68 and 41.87 dB. Both installed rectangular bundles returned identical PNGs for default and explicit eight steps, a different image at one step, and HTTP 400 above capacity. The comparative serving benchmark used the original five square profiles.

With negative-prompt CFG 2 at both rectangles, all four eight-step comparisons passed the latent and RGBA gates. Positive prompts used 17 or 64 retained rows, with a different negative prompt in each case. Compact attention over live text and all image tokens reduced latency from 4.63–7.17 s to 2.12–2.13 s on the installed runtime. The HTTP checks at both sizes returned identical PNGs for default and explicit eight steps, changed the image when the negative prompt changed or CFG was disabled, and rejected an over-capacity active negative prompt. [Block and image results](../../perf-data/campaign/image-denoiser-h100/comparison.md#turbo-rectangular-extraction-with-live-causal-text)

### Complete image generation against compiled Diffusers

These H100 SXM timings use the same initial noise, resolution, guidance and step count. The peer requests BF16 model loading. The Klein trajectory harness observed both BF16 and FP32 transformer parameters. Plow uses BF16 tensor-core paths with kernel-specific accumulation, rounding and pointwise arithmetic. For example, the four-prompt Klein denoiser explicitly requests FP32 pointwise operations. Full component and operation precision parity has not been established across this historical table. The values report warm inference latency. The 20% precision-matched throughput gate requires a verified pair.

| Profile | Steps | Plow | Compiled Diffusers |
|---|---:|---:|---:|
| Turbo, 192², 17 text rows, small sailboat prompt | 8 | 183.2 ms | 225.9 ms |
| Turbo, 192², 17 text rows, alpine lake prompt, seed 44 | 8 | 182.8 ms | 280.9 ms |
| Klein, 256×192, 160 text rows, four-prompt qualified profile (median) | 16 | 321.3 ms | 417.6 ms |
| Klein, 256×192, earlier single text-to-image fixture | 16 | 273.0 ms | 409.8 ms |
| Klein, 1024², 80 text rows, raw text-to-image | 16 | 1558.8 ms | 1328.1 ms |
| Turbo, 1024², 17 text rows | 8 | 1219.7 ms | 1132.1 ms |
| Turbo, 1024², 17 positive rows, true CFG 2 | 8 | 2313.0 ms | 2127.9 ms |
| Turbo, 1152×768, 64 text rows | 8 | 1111.4 ms | 968.3 ms |
| Turbo, 768×1152, 64 text rows | 8 | 1109.0 ms | 959.9 ms |
| Turbo, 1152×768, 64 positive rows, true CFG 2 | 8 | 2095.6 ms | 1785.5 ms |
| Turbo, 1152×768, 17 positive rows, true CFG 2 | 8 | 2097.1 ms | 1792.2 ms |
| Turbo, 768×1152, 64 positive rows, true CFG 2 | 8 | 2097.9 ms | 1802.9 ms |
| Turbo, 768×1152, 17 positive rows, true CFG 2 | 8 | 2100.3 ms | 1862.2 ms |
| Edit-2511, 1024², square reference, true CFG 4, blue edit | 40 | 30.94 s | 25.19 s |
| Edit-2511, 1024², square reference, true CFG 4, copper edit | 40 | 31.14 s | 25.27 s |

Both rectangular Turbo fixtures pass the latent and pixel gates. The corrected one-reference Edit at 1024² reproduced the publisher’s pooled vision features exactly. With all 40 steps, blue reached relative latent L2 0.01211, RGB MAE 1.011/255 and PSNR 41.06 dB. Copper, with a different instruction and starting noise, reached 0.05482, 2.146/255 and 37.60 dB. For comparison, the previous profile took 30.41 s on blue and yielded 22.84 dB on copper. Klein raw generation passes the signed fixture. On a four-prompt HTTP replay, three of four images passed the RGB gates against the compiled publisher with identical starting noise. Seed 44 produced 25.59 dB PSNR against the 30 dB requirement. [Block and kernel measurements](../../perf-data/campaign/image-denoiser-h100/comparison.md) · [HTTP measurements](../../perf-data/campaign/image-serving-h100/comparison.md)

The two 192² Turbo rows use seven warm samples per worker. The small sailboat prompt uses archived initial noise. The alpine lake prompt uses new seed-44 noise. Both pass the latent and RGBA thresholds, with relative L2 of 0.0540 and 0.0183 and PSNR of 34.15 and 40.73 dB. The compiled worker’s latency varied between the two runs, so the table reports each median separately.

Klein’s qualified 256×192 text-to-image bundle uses reciprocal RoPE in the 160-row masked language encoder and FP32 pointwise arithmetic in the denoiser. Compile the H100 denoiser for batch one, zero references and this geometry with `--image-klein-f32-pointwise`. Set `prompt.reciprocal_rope` in the corresponding text-only manifest. All four prompt/seed pairs passed the latent and pixel gates. [Four-client HTTP measurements](../../perf-data/campaign/image-serving-h100/comparison.md)

In an eleven-sample repeat, the two one-reference Klein edits took 377.6 ms each. The compiled peer with a BF16 VAE took 411.6 and 416.1 ms. The earlier 497.8 and 479.2 ms publisher-default peer timings used an FP32 VAE. Both images passed the publisher quality gate. These timings do not establish a precision-matched speedup. The separate BF16 VAE peer and native VAE arithmetic are documented in the [one-reference measurements](../../perf-data/campaign/image-denoiser-h100/comparison.md#klein-one-reference-editing-against-compiled-diffusers).

Klein’s 1024² joint block writes Q, K and V directly into cuDNN’s BF16 inputs. Eliding intermediate normalization and residual writes that were immediately overwritten reduced the native block from 2.210 to 2.115 ms across 17 launches. The complete latent and PNG matched. Six cuBLASLt projections and cuDNN attention accounted for 1.536 ms. The 1024² peer’s per-operation precision still needs verification before scoring a speedup.

The compiled BF16 Edit-2511 reference gives budgets of 21.00 s per image and 4.42 ms for the first block at 20% higher throughput. The BF16 block in that trace spent 5.36 ms in kernels against a modeled 5.18 ms floor. Its joint attention already runs in 1.30 ms versus 1.33 ms on the peer. The next exact optimization to test is keeping projection outputs in the BF16 layout consumed by bias, normalization and rotary kernels. This removes full activation reads and writes. In that BF16 trace, compiled Diffusers folded bias into the image Q/K/V GEMMs and Plow launched separate 64 µs bias kernels for Q and K.

The Edit-2511 latency reference loads the publisher pipeline and compiles its repeated denoiser blocks with `compile_repeated_blocks(dynamic=False)`. The warm timer starts with loaded weights, compiled blocks and decoded reference pixels. It includes prompt and reference conditioning, all denoising steps, VAE decoding and RGB image materialization. PNG serialization and HTTP serving are measured separately. At 40 steps and CFG 4, the 60-layer denoiser executes 4,800 block evaluations. In the BF16 first-block trace, compiled Diffusers issued 36 GPU launches. It folded projection bias into matrix multiplication and spent 134 µs arranging attention inputs. The corresponding Plow trace spent 257 µs on assembly and 1.295 ms on attention. Compiled attention took 1.334 ms. The experimental mixed E4M3 peer additionally merges image Q/K/V into a single projection, uses row-scaled inputs and per-output-channel weight scales for six image projections, and fuses MLP bias, GELU, scaling and conversion. [BF16 launch trace](../../perf-data/campaign/image-denoiser-h100/comparison.md#edit-2511-against-compiled-diffusers-at-10241024) · [Mixed-precision trace](../../perf-data/campaign/image-denoiser-h100/comparison.md#edit-2511-first-denoiser-block-with-row-scaled-e4m3-image-projections)

The 1024² one-reference Edit experiment used 40 steps, true CFG 4, the same initial noise per prompt and six row-scaled E4M3 image projections with FP32 accumulation and BF16 GEMM outputs. The qualified serving recipe uses BF16. The table reports warm seconds per image on one H100.

| Execution path | Blue background | Copper teapot |
|---|---:|---:|
| Plow, fused image MLP contraction and gated residual | 21.901 | 22.800 |
| Compiled Diffusers, cuDNN joint attention | 20.956 | 21.087 |
| Compiled Diffusers, FlashAttention-3 joint attention | 19.993 | 19.973 |
| Budget for 20% higher throughput than compiled FlashAttention-3 | 16.661 | 16.644 |

Both Plow images passed the final latent and RGB quality limits against both compiled attention backends. Relative to its native control, fusion improved throughput by 1.97% on blue. The copper difference of 0.03% fell within the control’s timing variation. The strict cross-engine throughput score remains open because intermediate normalization and projection rounding still differ. [Native fusion measurements](../../perf-data/campaign/image-denoiser-h100/comparison.md#edit-2511-contraction-and-residual-fusion-across-all-60-blocks) · [Compiled attention measurements](../../perf-data/campaign/image-denoiser-h100/comparison.md#one-complete-compiled-edit-block-with-a-changed-attention-backend)

An experimental `--image-row-e4m3-mlp-adaln` emit computes the second image normalization from the unrounded gated residual, separately retains its BF16 skip, and rounds the adaptive output to BF16 before rowwise E4M3 quantization. The direct MLP handoff requires a signed compatible sidecar. Inspecting an intermediate uses the materialized form.

On H100, the experimental 1024² one-reference row-scaled E4M3 profile also accepts `--image-row-e4m3-fa3 edit_joint_fa3.aot`. Install the generated `edit_joint_fa3.aot` alongside the packet. The packet binds the object by digest. The measured positive and negative CFG branches used 8,406 and 8,401 live rows. Switching from cuDNN to FlashAttention-3 cut the complete first block from 4.099 to 3.871 ms positive and from 4.121 to 3.862 ms negative. A compatible row sidecar additionally fuses the gated image residual, second normalization and MLP input packing. Both paths have single-block measurements. The full-image latency budget for this precision remains 16.66 seconds. [Signed FA3 block measurements](../../perf-data/campaign/image-denoiser-h100/comparison.md#edit-2511-native-flashattention-3-in-a-signed-1024%C2%B2-transformer-block) · [Residual and normalization fusion](../../perf-data/campaign/image-denoiser-h100/comparison.md#edit-2511-gated-residual-into-second-image-normalization-and-row-packing)

Two measurements isolate fusion at fixed arithmetic. Directly quantizing the normalized image input improved 40-step throughput by 1.86% on blue and 1.70% on copper, with identical latents and PNGs between native arms. The attention-output handoff reduced the complete copper block from 4.259 to 4.178 ms for positive guidance and from 4.289 to 4.183 ms for negative guidance. Across both passes in the complete denoiser, 116 attention handoffs could skip the wide intermediate tensors and four preserved them. [Normalization trajectory](../../perf-data/campaign/image-denoiser-h100/comparison.md#edit-2511-promoted-image-normalization-across-the-40-step-trajectory) · [Attention handoff](../../perf-data/campaign/image-denoiser-h100/comparison.md#edit-joint-attention-output-and-row-scaled-image-projection-on-h100)

For square Turbo, the budget is 943 ms per image. Applying the remaining modeled bandwidth margin of its three compact modulation kernels over all seven cached passes would save about 6 ms of the 276 ms gap. The rectangular decoder has larger individual gaps. Its final residual's first normalization takes 1.53 ms against a 0.66 ms floor, and its two main convolutions take 2.13 and 1.47 ms against 0.87 and 0.43 ms. Test a persistent channel-last layout through adjacent VAE operations and compare the cuDNN convolution plans at the actual feature sizes. [Physical kernel timings and floors](../../perf-data/campaign/image-denoiser-h100/comparison.md)

The model cards give the publisher contracts. The campaign records the settings, matched initial noise, parity and measurements for the installed profiles. [Edit-2511 model card](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) · [Turbo model card](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) · [Klein model card](https://huggingface.co/black-forest-labs/flux-3-image-klein) · [H100 qualification](../../perf-data/campaign/image-denoiser-h100/comparison.md)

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

For the experimental H100 mixed-precision benchmark, pass `--image-row-e4m3 path/to/edit_row_e4m3.cubin` when emitting the 1024², 214-text-row, 4096-reference-row block or denoiser. The CMake target `edit_row_e4m3_cubin` builds the object. Use `--image-row-e4m3-gelu --image-row-e4m3-private` for the private MLP input. The optional `--image-row-e4m3-promoted-adaln` keeps the first image adaptive LayerNorm and affine in FP32 through the final BF16 boundary. The optional `--image-row-e4m3-complex-rotary` selects publisher-order FP32 complex multiplication for image and text Q/K. Use the matching SM90a interpreter and keep the pinned row-projection cubin beside the emitted packet. Only the BF16 recipe above is qualified for single-reference serving. [Matched-precision compiler and block measurements](../../perf-data/campaign/image-denoiser-h100/comparison.md)

The experimental `--image-row-e4m3-compiled-qk` option retains FP32 image Q/K bias, RMS normalization and gain through complex rotary. It requires the complex rotary option and the qualified H100 reciprocal-square-root implementation. V and the input to attention retain their BF16 boundaries.

For the experimental image MLP, `--image-row-e4m3-mlp-adaln` selects FP32 gated-residual arithmetic and Welford statistics before the expansion projection. Use the matching interpreter and row-projection object. The direct path writes the row-scaled E4M3 input while preserving the retained BF16 skip. The portable square-root and division can round differently from the compiled peer’s H100 reciprocal square root. On the first copper transformer block, direct conversion and the materialized control produced identical final image and text streams on both guidance branches. [Second normalization measurements](../../perf-data/campaign/image-denoiser-h100/comparison.md#edit-2511-second-image-normalization-and-mlp-input)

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

## Serve the single-reference H100 vision profile

For the 392×392 vision input, select the publisher's standalone batch of 784 patches. Install the emitted packet and its Lean checks alongside the matching H100 speech interpreter. The bundle reuses the language, denoiser and VAE packets from the 1024×1024 profile.

```bash
mkdir -p vision-square-784
plowc "${target[@]}" --hf-dir checkpoint/text_encoder --image-size 392x392 \
    --image-vision-joint-rows 784 --out vision-square-784/vision.pkt
python scripts/campaign/campaign.py qualify --assets vision-square-784 --strict
jq '.vision = "vision-square-784/vision.pkt"
    | .reference_resample = "lanczos"
    | .processor.torchvision_resize = true
    | .prompt.reciprocal_rope = true' edit-2511.json > edit-2511-square.json

plowrt serve --image-bundle edit-2511.json --image-bundle edit-2511-square.json
```

Both manifests expose the same model ID. The router chooses the new packet when the publisher's reference and conditioning sizes match its square geometry. Other aspect ratios can use the original single-reference resize fallback. The endpoint discovery response reports this behavior in `input_references.allows_reference_resize_fallback`. Both manifest orders select the same images.

## Build an ordered two-reference profile

The 1184×896 two-reference transformer block passed its numerical gate. The native pipeline passed both source orders on two screenshot and two photograph trials at two steps. The forward screenshot at the default 40 steps had relative latent L2 0.25179 against a 0.10 limit. This profile remains experimental. [H100 qualification results](../../perf-data/campaign/image-denoiser-h100/comparison.md)

The alternate H100 eager-BF16 packet reproduced all live image and text values in the captured block-30 test. Across the full 40-step edit, latent relative L2 was 0.37823 against eager Diffusers and 0.61247 against compiled Diffusers. Three warm generations took 53.71–53.76 seconds. Keep the two-source bundle outside the production catalog. [Full trajectory and fixed-source controls](../../perf-data/campaign/image-denoiser-h100/comparison.md#edit-2511-two-ordered-references-across-60-eager-arithmetic-blocks)

For a square first reference and a 4:3 second reference, the publisher sizes each image independently. It selects 1184×896 for the output when the second reference sets the default aspect ratio. The VAE packs each 16×16 region into one image token.

| Reference | VAE input | Conditioning image | Vision tower input | Packed image tokens |
|---|---|---|---|---:|
| Picture 1, square | 1024×1024 | 384×384 | 392×392 | 4,096 |
| Picture 2, 4:3 | 1184×896 | 448×320 | 448×308 | 4,144 |

Reuse the square reference's vision and encoder packets from the earlier example. Build the additional components with the same H100 target options and install their compatible interpreters.

```bash
mkdir -p vision-wide encoder-wide decoder-wide language-two denoiser-two
plowc "${target[@]}" --hf-dir checkpoint/text_encoder --image-size 448x308 --out vision-wide/model.pkt
plowc "${target[@]}" --hf-dir checkpoint/vae --image-size 1184x896 --out encoder-wide/model.pkt
plowc "${target[@]}" --hf-dir checkpoint/vae --image-size 1184x896 --image-vae-decoder --out decoder-wide/model.pkt
plowc "${target[@]}" --hf-dir checkpoint --image-language --seq 512 --out language-two/model.pkt
plowc "${target[@]}" --hf-dir checkpoint --image-size 1184x896 --seq 448 \
    --image-reference-tokens 8240 --out denoiser-two/model.pkt

jq '. + {
  target_size:[1184,896], text_rows:448, reference_resample:"lanczos",
  processor:(.processor + {torchvision_resize:true}),
  prompt:(.prompt + {reciprocal_rope:true}),
  language:"language-two/model.pkt", denoiser:"denoiser-two/model.pkt",
  vae_decoder:"decoder-wide/model.pkt",
  additional_references:[{
    reference_size:[1184,896], conditioning_size:[448,320], vision_size:[448,308],
    vision:"vision-wide/model.pkt", vae_encoder:"encoder-wide/model.pkt"
  }]
}' edit-2511.json > edit-two.json
```

The experimental `--image-edit-eager-bf16` compiler option applies to this rectangular H100 block and denoiser. Each block declares four eager BF16 adaptive norms, four head norms and four complex rotary operations. The signed `image.rotary.frequencies=qwen.edit.eager.v1` value selects the matching host frequency table. The normalization instructions require H100 reciprocal square root semantics. CPU packet execution rejects them. The scalar diagnostic reference evaluates reciprocal square root in FP64 and rounds to FP32. A resulting difference can cross a BF16 rounding boundary.

The root-level reference fields describe `input_references[0]`. Each `additional_references` entry describes the next input in order. Use `reference_resample: "lanczos"` for the publisher's first resize and `processor.torchvision_resize: true` for the fast vision processor's second bicubic resize. Existing bundles use Pillow bicubic coefficients for both. To serve the reverse order at the same explicit output size, install a second manifest with all five reference fields exchanged between the root and the first additional entry. The two profiles share their denoiser, language encoder and decoder.

The two-reference prompt sets `reciprocal_rope` to reproduce the publisher’s order of operations for rotary frequencies. This matched every BF16 phase in the 470-row positive prompt. The field defaults to false for existing bundles.

Pass the two data URLs in order in the existing request and set `size` to `1184x896`. To capture the corresponding publisher trajectory, run the reference harness under the GPU queue in the image-reference development shell.

```bash
python scripts/block_layer_bench.py checkpoint/transformer \
    --image-whole-denoiser --image-bundle edit-two.json --image-tokens 448,4144,8240 \
    --image-target-size 1184x896 --image-edit-reference square.png \
    --image-edit-reference landscape.png --image-edit-prompt 'Use the subject of Picture 1 in the scene from Picture 2.' \
    --image-guidance-scale 4 --image-negative-prompt ' ' --batch 1 --warmup 1 --iters 2 \
    --image-fixture "$scratch" --out "$scratch/peer.json"
```
