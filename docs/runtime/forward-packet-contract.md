# CUDA linear projections in forward packets

A `forward.v1` pipeline can name an isolated program using the role
`cuda.linear.bf16_f32.v1.<program>`. The decimal suffix and the program index must
match. The pipeline's `forward.<stage>` roles specify execution order.

The program contains one `DenseGemmF32` instruction with
`i = [M, N, K, 0, 0, 0, 0, 12]`. The first three tensor handles select the
FP32 output `[M,N]`, widened BF16 activation `[M,K]`, and BF16 weights
`[N,K]`. They must be distinct. The remaining handles are absent. Both
`K` and `N` are multiples of eight. Each matrix fits within its tensor and
the packet's 32-bit element indexing.

The CUDA runtime packs the activation into BF16 scratch and issues a cuBLASLt
matrix multiply with FP32 accumulation and FP32 output. The following
packet instructions add bias, when present, and round the output to BF16.
Plans and scratch are allocated at load. All stages share the packet stream,
including during CUDA graph replay. A declared route requires a compatible
cuBLASLt library and algorithm.

`packet_bench --seq` reports the program indices it ran through this route in
`bf16_projection_programs`. The sequence roofline accounts for the activation
pack as a separate read and write.

## BF16 self-attention

The role `cuda.sdpa.bf16.v1.<program>` selects cuDNN unified scaled dot-product
attention. The isolated program contains one `AttentionF32` instruction with
dimensions `[1, S, S, H, D, 0, 0, 0]`, head width `D` of 80 or 128 and a finite attention scale. Its
output, query, key and value use contiguous token-major storage. The output
must be disjoint from each input. Masks, lengths, offsets, prefix caches and
causal attention require other programs.

At load, the runtime binds the cuDNN 9 graph API, selects an execution plan,
and allocates scratch for its variant pack. At execution, cuBLASLt packs Q, K
and V into BF16. cuDNN computes noncausal attention with FP32 accumulation
and softmax. cuBLASLt widens the BF16 output into the packet buffer. The
host needs a cuDNN 9 installation with unified SDPA support on its GPU.
The H100 validation used cuDNN 9.20. The sequence benchmark reports executed
programs in `bf16_sdpa_programs`.

## Qwen Image Edit denoiser

For the Edit-2511 transformer, `plowc --image-size WIDTHxHEIGHT` emits one
`image.denoiser` forward pipeline when the whole transformer is selected.
`--seq` binds the text length and `--image-reference-tokens` binds the
number of packed reference rows. `--block N` selects a single transformer
block for the layer harness.

Each forward call computes one noise prediction through the input projections,
all transformer layers and the checkpoint's output head. The packet uses
FP32 buffers for the following named tensors. BF16 inputs are widened before
transfer. Here `B` is batch size, `L` is text length and `N` is the sum of
target and reference image rows.

| Role | Shape | Content |
|---|---|---|
| `hidden_states` | `[B,N,64]` | Packed target latents followed by packed reference latents |
| `encoder_hidden_states` | `[B,L,3584]` | Valid prompt conditioning rows |
| `timestep_proj` | `[2B,256]` | Sinusoidal features at the target timesteps followed by the features at zero for the references |
| `image_rotary_emb` | `[B,N,64,2]` | Real and imaginary parts of image rotary frequencies |
| `text_rotary_emb` | `[B,L,64,2]` | Real and imaginary parts of text rotary frequencies |
| `sample` | `[B,N,64]` | Model prediction, with target rows first |

The Euler scheduler consumes the target rows. To check the denoiser
against Diffusers, the layer harness accepts `--image-whole-denoiser`
with `--image-tokens TEXT,TARGET,REFERENCE` and can write fixtures containing
the transformer's actual timestep and rotary inputs.

### Flow-matching trajectory

The runtime's `flow_match` driver accepts packed target and reference
latents, prompt embeddings, and a strictly decreasing sigma schedule ending
at zero. It runs the complete denoiser for each positive prediction and, when
enabled, each negative prediction. It normalizes classifier-free guidance
per target patch, advances the target with an FP32 Euler step and rounds to
BF16. Reference latents remain fixed across all steps. The current driver
takes one sample, and each prompt must match the compiled text length.

`packed_image_rotary` produces the image and text rotary tables from the
target and reference grids, axis widths and theta. `ExponentialShift` builds
the sigma schedule from the checkpoint's base length, maximum length, shifts
and terminal sigma. `vae_decoder_input` restores the channel-major VAE
tensor using the checkpoint's per-channel latent means and standard deviations.

For a numerical comparison, run the reference harness with
`--image-whole-denoiser --image-sampling-steps 40 --image-fixture DIR`
and the same geometry as the compiled packet. Then run
`packet_run MODEL.pkt image.denoiser --flow-fixture DIR/trajectory`.
The harness compares seeded trajectories with supplied positive and negative
prompt embeddings. The native invocation writes the final target latents and
the input for `image.vae.decode`.

## Multimodal language conditioning

For the Edit-2511 text encoder, `plowc --image-language --seq S` emits
the `image.language` pipeline. The packet contains the checkpoint token
table, all 28 causal decoder layers and the final RMS normalization.
`--block 0` isolates the first decoder layer for the block harness.

| Sequence or tensor | Use |
|---|---|
| `input_ids` | Unsigned 32-bit token IDs, shape `[B,S]` |
| `embed` | Gather `input_ids` into the widened BF16 `inputs_embeds[B,S,3584]` |
| `inputs_embeds` | Replace each image-placeholder span with its merged vision rows before running `forward` |
| `language_phases` | `[B,S,64,2]` pairs of cosine and sine, using the language model's rotary positions, channel order and BF16 phase precision |
| `forward` | Run the causal language layers on the supplied embeddings and phases |
| `last_hidden_state` | Widened BF16 output, shape `[B,S,3584]` |

For one unpadded Edit-2511 prompt, Diffusers retains the normalized
rows from index 64 through the final token. For reference measurements,
`scripts/block_layer_bench.py` accepts `--image-language-reference IMAGE`
and `--image-edit-prompt TEXT`. Add `--image-whole-language` to measure
the full tower and export the publisher token lookup and conditioning inputs.
