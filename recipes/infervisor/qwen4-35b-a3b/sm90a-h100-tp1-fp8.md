# qwen4-35b-a3b — sm90a-h100-tp1-fp8

Status: **validated**. Reference: `infervisor/qwen4-35b-a3b:sm90a-h100-tp1-fp8`.

The command blocks below are generated from the recipe TOML by
`scripts/render_recipe.py`; edit the TOML, not the blocks. Prose outside
the markers is hand-written.

## 1. Prepare the checkpoint

<!-- plow:recipe:prepare -->
```bash
# This model needs no preparation step.
```
<!-- /plow:recipe:prepare -->

## 2. Build the interpreter objects

<!-- plow:recipe:objects -->
```bash
# This target builds no interpreter objects (CPU has no emit target).
```
<!-- /plow:recipe:objects -->

## 3. Emit the packet

<!-- plow:recipe:emit -->
```bash
nix develop --command env \
  PLOW_DECODE_BATCH_LADDER=1,4,8,16,32 \
  PLOW_EMIT_ATTN_LIBRARY=1 \
  PLOW_EMIT_DECODE_CUBLASLT=1 \
  PLOW_EMIT_DECODE_CUBLASLT_HEAD=1 \
  PLOW_EMIT_DECODE_CUBLASLT_MIN_ROWS=1 \
  PLOW_EMIT_MOE_DEC_LT=1 \
  PLOW_EMIT_MOE_PF_LT=1 \
  PLOW_EMIT_PACKED_PREFILL=1 \
  PLOW_EMIT_PREFILL_CUBLASLT=1 \
  PLOW_EMIT_REWRITE=1 \
  PLOW_GEMMA_MOE_DEC_GROUP=1 \
  PLOW_NV_FA_RG_U=8 \
  PLOW_NV_FA_RG_WIDE=1 \
  PLOW_NV_GEMV_K8_B1=1 \
  PLOW_NV_GEMV_REM_SPLIT=1 \
  PLOW_QWEN_KV_INTERLEAVE=1 \
  PLOW_QWEN_PREFILL=128,512,1024,4096 \
  ./target/release/plowc \
  --hf-dir $CKPT \
  --served-name qwen4-35b-a3b-fp8 \
  --out $ASSETS
```
<!-- /plow:recipe:emit -->

## 4. Gates

<!-- plow:recipe:gates -->
```bash
# gates.python = {env:PYREF}
# llm_fp32_ref
#   reference = {env:QWEN4_FP8_FP32_REF}
#   eos = [248046, 248044]
#   concurrency = [1, 8, 32]
#   vllm_capture = {'c1': '{env:QWEN4_FP8_FP32_VLLM}', 'c8': '{env:QWEN4_FP8_FP32_VLLM_C8}', 'c32': '{env:QWEN4_FP8_FP32_VLLM_C32}'}
#   cont_decisive_drop_max = 0.025
#   needle_min = 0.88
#   needle_drop_max = 0.06
```
<!-- /plow:recipe:gates -->

## 5. Serve

<!-- plow:recipe:serve -->
```bash
# From the distribution — resolves the variant for this machine:
plowrt load infervisor/qwen4-35b-a3b:sm90a-h100-tp1-fp8
plowrt serve --model infervisor/qwen4-35b-a3b:sm90a-h100-tp1-fp8 --port 8080

# Equivalently, from a locally built asset directory:
nix develop --command env \
  PLOW_DECODE_PIPELINE=1 \
  PLOW_LT_SPLIT_K_MAX_ROWS=32 \
  PLOW_PF_ADMIT_OVERLAP=1 \
  PLOW_PF_DEFER_DECODE=1 \
  PLOW_PREFIX_CACHE=1 \
  PLOW_VMM_LIVE=1 \
  PLOW_VMM_PREFIX=1 \
  ./target/release/plowrt serve --assets $ASSETS --port 8080
```
<!-- /plow:recipe:serve -->
