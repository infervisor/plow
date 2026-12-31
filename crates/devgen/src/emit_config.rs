//! Unified emit-time configuration for the plow compiler.
//!
//! Every field has a clap `env` attribute so existing shell scripts that set env vars
//! continue to work. CLI args (via `plowc --flatten`) take precedence over env.
//!
//! # Migration
//!
//! Call sites move from:
//! ```ignore
//! let fp8 = std::env::var("PLOW_FP8").ok().as_deref() == Some("1");
//! ```
//! to:
//! ```ignore
//! let fp8 = cfg.fp8;  // cfg: &EmitConfig
//! ```
//!
//! # A field with no reader is worse than no field
//!
//! The migration above is half-done by design, and the half-done state has a trap in it: a knob
//! can be PARSED here and READ nowhere, while the code that actually implements it goes on
//! calling `std::env::var` in another crate. The env var then works and the struct field — and
//! the `--emit-*` CLI flag clap derives from it — silently does nothing.
//!
//! Ten fields were in that state and are deleted rather than wired, because every one of them is
//! genuinely implemented somewhere else off a direct `env::var` read and nothing here ever
//! intended to consume the parsed copy:
//!
//! * `packet::devbuild` reads `PLOW_SEG_PER_OP`, `PLOW_SEG_CLASS_SLICE` and `PLOW_CHAIN_BYPASS`
//!   directly;
//! * `plowc::main` reads `PLOW_BLOCK` (behind its own `--block`), `PLOW_L2_PLACE` and
//!   `PLOW_ROOT` directly;
//! * `plowrt::config` owns `PLOW_CHECKPOINT` as `--rt-checkpoint`; devgen binds weights from
//!   `--hf-dir` and has no use for it.
//!
//! This is the same duplicated-parse shape that produced the `PLOW_XR_CUS` defect (parsed once,
//! applied to decode only, and found by measurement rather than review). The `--emit-block` and
//! `--emit-checkpoint` CLI flags clap derived from two of them were pure decoration.
//!
//! [`tests::every_field_has_a_reader`] scans the source and fails if a field is added back
//! without one.

use clap::Args;

/// Emit-time configuration — controls what `devgen` and `packet::DevBuild` produce.
///
/// Constructed by `plowc` via `#[command(flatten)]` and threaded through the emit
/// pipeline as `&EmitConfig`. The struct is the single source of truth for every
/// compile-time knob; `std::env::var` calls in `devgen` are being migrated here.
///
/// Knob classes (see `docs/k3-mi355x-20260904/emit-knob-audit.md` for the per-field audit):
/// * generic mechanism switches, kept visible and documented by what they do;
/// * rollbacks of promoted defaults (`=0` restores the pre-promotion packet);
/// * opt-in candidates that still need a network gate;
/// * diagnostics, `hide = true` — they never ship a packet anyone serves.
/// The prefill hipBLASLt groups the qualified GLM gfx942 TP8 recipe takes by default. `router` is
/// excluded: it was the only group that moved the final logits past the cross-process floor
/// (review log #65), worth about -6.5 ms of the -35 ms per chunk all four groups would give.
pub const GLM_GEMM_LT_PF_EXT_QUALIFIED: &str = "o_proj,band,shared";

/// The qualified GLM-5.3 gfx942 TP8 prefill bucket set. Shared by `GLM53_RECIPE` and
/// `apply_production_defaults` so the declared recipe and the applied default are one string.
pub const GLM53_MLA_PREFILL: &str = "full:128,512,2048,8192";

#[derive(Args, Debug, Clone)]
#[command(next_help_heading = "Emit knobs")]
pub struct EmitConfig {
    // ──────────────────────────────────────────────────────────────────────────
    // Precision
    // ──────────────────────────────────────────────────────────────────────────
    /// Enable fp8 weight encoding. On dense families this is w8a16 (sm_120) or
    /// triggers a refusal pointing at --w8a8 (gfx950). On MLA+MoE families it
    /// enables block-fp8 expert arms.
    #[arg(long, env = "PLOW_FP8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub fp8: bool,

    /// fp8 weights + fp8 activations (the w8a8 profile). Mutually exclusive
    /// with --w8a16.
    #[arg(long, env = "PLOW_W8A8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub w8a8: bool,

    /// fp8 weights, bf16 activations (w8a16 profile). Mutually exclusive with
    /// --w8a8.
    #[arg(long, env = "PLOW_W8A16", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub w8a16: bool,

    /// MXFP4 weights with E8M0 microscales. Dense projections (ops 91-93) keep bf16 activations
    /// (w4a16); only the grouped MoE A4W4 kernels (gfx950, `moe_glu_a4w4_kw.h`) also take fp4
    /// activations.
    #[arg(long, env = "PLOW_MXFP4", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub mxfp4: bool,

    /// Unsigned affine Q4 weights, BF16 activations, and BF16 group64 scale/bias.
    #[arg(long, env = "PLOW_AFFINE_Q4", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub affine_q4: bool,

    /// e4m3 KV cache (halves KV bytes). Lossy — greedy diverges after ~21
    /// tokens.
    #[arg(long, env = "PLOW_FP8_KV", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub fp8_kv: bool,

    /// Mixed fp8 KV: restrict e4m3 cache to full-attention (hd512) layers only.
    /// Requires --fp8-kv.
    #[arg(long, env = "PLOW_FP8_KV_FULL", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub fp8_kv_full: bool,

    /// Emit an e4m3 tied embed/lm_head (rtx-19). Requires the fp8 twin to
    /// include the embed/lm_head tensor.
    #[arg(long, env = "PLOW_FP8_HEAD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub fp8_head: bool,

    /// MXFP4 tied embed/lm_head, decode only. "1"/"0" to force; DEFAULT ON under --mxfp4,
    /// off otherwise. The tied EMBED lookup keeps the bf16 table (one row per token); only the
    /// head GEMV reads the twin, so 2.01 GB of bf16 becomes 0.53 GB on Gemma-4-12B. Requires
    /// `mxfp4/<embed>` + `_scale` in the weight twin — `quantize_mxfp4.py` writes those for a
    /// tied checkpoint, and a stale twin fails loudly at load with the missing tensor name.
    /// Wins over --fp8-head when both are on.
    ///
    /// "1" on an otherwise-fp8 body (measured: 132 -> 121 ms/token, Gemma-4-12B decode at c=1)
    /// makes `precision.weight_enc` report `mxfp4`: the manifest derives that axis from the
    /// instruction stream, and one GemvMxfp4 arm IS present. That is the capability fact object
    /// selection needs — the arm must be compiled in — so it is left alone rather than
    /// special-cased into a per-opcode judgement.
    #[arg(long, env = "PLOW_MX4_HEAD")]
    pub mx4_head: Option<String>,

    /// MXFP4 dense PREFILL: route the tiled projection GEMMs (and the fused gate|up GLU) at the
    /// fp4 rungs instead of the bf16 ones. "1"/"0" to force; DEFAULT ON under --mxfp4 on gfx950
    /// and the CPU tier, OFF on sm_90a/sm_120a (no fp4 prefill kernel there — see
    /// `mx4_prefill_on`).
    ///
    /// This is what makes an mxfp4 blob actually SMALLER than its bf16 original. With decode on
    /// GEMV_MXFP4 and prefill on the plain bf16 GEMM the blob had to declare BOTH forms of every
    /// projection: Gemma-4-12B's fp4 twin measured 34.7 GiB resident against its own bf16 build's
    /// 28.5 — a 4-bit configuration using MORE memory than 16-bit. With prefill on the fp4 rungs
    /// the bf16 projections are dead and the emitter stops declaring them, exactly as the fp8 axis
    /// already does: 14.3 GiB, and a -26%..-33% CPU TTFT because a dense prefill streams the whole
    /// weight set once per chunk.
    ///
    /// Prefill answers change (it is the quantized weight now), so this is not bit-identical to
    /// a bf16-prefill blob — the model already carries that error at decode.
    #[arg(long, env = "PLOW_MX4_PREFILL")]
    pub mx4_prefill: Option<String>,

    // ──────────────────────────────────────────────────────────────────────────
    // Scheduling / segmentation
    // ──────────────────────────────────────────────────────────────────────────
    /// Single-segment programs. Required for sm_120 prefill interpreter.
    /// WARNING: do NOT set on gfx950 — silently breaks AMD assets.
    #[arg(long, env = "PLOW_UNISEG", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub uniseg: bool,

    /// Isolate tiled GEMMs in lean packet segments. `1` covers every tiled GEMM;
    /// `fp8` and `w8a16` restrict the accepted GEMM contracts. Unset lets plowc
    /// select a qualified target default; `0` keeps GEMMs in mixed segments.
    #[arg(long = "emit-pure-gemm-segments", env = "PLOW_SEG_PURE_GEMM")]
    pub seg_pure_gemm: Option<String>,

    /// Give hd512 FlashPrefill its own segment class, launched on the `*_pffa` object: `1` =
    /// hd512 only, `all` = every head dim. Unset lets plowc select a qualified target default.
    #[arg(long = "emit-seg-fa512", env = "PLOW_SEG_FA512")]
    pub seg_fa512: Option<String>,

    /// Isolate exact HD256/GQA2 sliding FlashPrefill in segments of their own, for the paired
    /// object. Unset lets plowc select a qualified target default.
    #[arg(long = "emit-seg-fa256-gqa2", env = "PLOW_SEG_FA256_GQA2", action = clap::ArgAction::Set, value_parser = clap::builder::BoolishValueParser::new(), num_args = 0..=1, default_missing_value = "true")]
    pub seg_fa256_gqa2: Option<bool>,

    /// Emit the packet ABI for packed cross-request prefill. Unset lets plowc
    /// select it from the target and packet capabilities.
    #[arg(long = "emit-packed-prefill", env = "PLOW_EMIT_PACKED_PREFILL", action = clap::ArgAction::Set, value_parser = clap::builder::BoolishValueParser::new(), num_args = 0..=1, default_missing_value = "true")]
    pub emit_packed_prefill: Option<bool>,

    #[arg(skip)]
    pub packed_prefill_default: bool,

    /// `emit_packed_prefill` was set by the sm_120a FP8-KV production default rather than the
    /// recipe: a packet the contract does not fit declines it instead of failing the emit.
    #[arg(skip)]
    pub packed_prefill_fp8kv_default: bool,

    /// Isolate pure adjacent FlashMlaDecode+MlaMergeFold pairs in their own gfx950 segment.
    /// Default on; `=0` is the rollback to the interpreter-resident pair.
    #[arg(long = "emit-decode-mla-segments", env = "PLOW_SEG_DECODE_MLA", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub decode_mla_segments: bool,

    /// Isolate adjacent grouped MXFP4 GLU+DOWN decode pairs into ordered raw launches.
    /// Unset = decide from qualified per-geometry route measurements
    /// (`moe_decode_measurement.jsonl`, both routes, current digests); missing evidence keeps
    /// the interpreter route. `PLOW_MOE_DECODE_STANDALONE=1` remains the packet-level override.
    #[arg(long = "emit-decode-grouped-moe-segments", env = "PLOW_SEG_DECODE_GROUPED_MOE", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub decode_grouped_moe_segments: Option<bool>,

    /// Batched decode dispatch width (sequences per launch).
    #[arg(
        long = "emit-decode-batch",
        env = "PLOW_DECODE_BATCH",
        default_value_t = 1
    )]
    pub decode_batch: u32,

    /// DECODE BATCH LADDER: a comma list of decode widths emitted as SEPARATE
    /// programs in ONE blob (e.g. `1,2,4,8,16`), so the runtime picks the smallest
    /// rung that covers the live sequences instead of being committed to one
    /// `PLOW_DECODE_BATCH` at emit.
    ///
    /// Supported serving emitters default an unset ladder to `1,2,4,8,16`.
    /// Set it to `1` for a single B1 program. The widest rung sizes every
    /// per-slot tensor because a sequence keeps its slot across rung changes.
    #[arg(long = "emit-decode-batch-ladder", env = "PLOW_DECODE_BATCH_LADDER")]
    pub decode_ladder: Option<String>,

    #[arg(skip)]
    pub decode_ladder_default: bool,

    /// Bind prebuilt CUDA objects in the output directory to complete decode programs.
    #[arg(long = "emit-decode-objects")]
    pub decode_objects: Option<std::path::PathBuf>,

    #[arg(long = "emit-row-decode-object")]
    pub row_decode_object: Option<std::path::PathBuf>,

    #[arg(long = "emit-decode-projection-tuning", default_value_t = false)]
    pub decode_projection_tuning: bool,

    /// Default prefill rows per request (power of two, ≤ 16384). The bucket ladder still
    /// reaches 8192 when ctx does; only an explicit 16384 widens it further.
    #[arg(long = "emit-max-chunk", env = "PLOW_MAX_CHUNK")]
    pub max_chunk: Option<u32>,

    /// Maximum real rows per request in a packed prefill launch.
    #[arg(long = "emit-max-request-chunk", env = "PLOW_MAX_REQUEST_CHUNK")]
    pub max_request_chunk: Option<u32>,

    /// Largest packed Qwen audio-encoder bucket, in 100-frame chunks (default 192). The largest
    /// bucket sizes every shared encoder tensor; a smaller GPU trades encoder passes for memory.
    #[arg(
        long = "emit-asr-packed-max-chunks",
        env = "PLOW_ASR_PACKED_MAX_CHUNKS"
    )]
    pub asr_packed_max_chunks: Option<u32>,

    /// Qwen audio-encoder dense layers sum K in one k16 chain (DenseGemmF32 flag 0x800) in every
    /// program, instead of split-K with a per-row reference in packed launches. Changes the
    /// encoder's f32 sum order (bf16 products either way): re-gate WER.
    #[arg(long = "emit-asr-dense-continuous", env = "PLOW_ASR_DENSE_CONTINUOUS", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub asr_dense_continuous: bool,

    /// Qwen audio-encoder conv2 / conv3 weights stored bf16 in the staged kernel's block order
    /// (Conv2dF32 flag 1024): the same values and sums, copied instead of converted per tile.
    #[arg(long = "emit-asr-conv-bf16", env = "PLOW_ASR_CONV_BF16", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub asr_conv_bf16: bool,

    /// Qwen audio-encoder Ada (`sm_89`) Row-wise FP8 E4M3 + Block-128 FP8 lowering (`Q8GemmF32`
    /// path 0x80 with fused LN->FP8, GELU->FP8 and residual adds; shared layer scratch).
    #[arg(long = "emit-asr-audio-ada-fp8", env = "PLOW_ASR_AUDIO_ADA_FP8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub asr_audio_ada_fp8: bool,

    /// Comma-separated encoder mel-frame bucket capacities for RNNT/TDT ASR (`nemotron`, `parakeet`).
    #[arg(long = "emit-asr-feature-frames", env = "PLOW_ASR_FEATURE_FRAMES")]
    pub asr_feature_frames: Option<String>,

    /// Ada (`sm_89`) Wave-7 RNNT lowering precision (`fp8`, `q8`, `bf16`, `fp32kv`; unset = generic FP32).
    #[arg(long = "emit-asr-ada-precision", env = "PLOW_ASR_ADA_PRECISION")]
    pub asr_ada_precision: Option<String>,

    /// Optional HF safetensors checkpoint directory paired with an ASR GGUF for BF16/FP8 linears.
    #[arg(long = "emit-asr-hf-dir", env = "PLOW_ASR_HF_DIR")]
    pub asr_hf_dir: Option<std::path::PathBuf>,

    /// Nemotron language prompt, a name in the checkpoint's prompt dictionary (default `en-US`).
    /// `auto` leaves the language to the model: the packet then declares none.
    #[arg(long = "emit-asr-prompt", env = "PLOW_ASR_PROMPT")]
    pub asr_prompt: Option<String>,

    /// RNNT/TDT joint network batch size (default 16).
    #[arg(long = "emit-asr-joint-batch", env = "PLOW_ASR_JOINT_BATCH")]
    pub asr_joint_batch: Option<u32>,

    /// Trailing encoder flush frames for chunked RNNT ASR (default `2 * right_context`).
    #[arg(long = "emit-asr-trailing-frames", env = "PLOW_ASR_TRAILING_FRAMES")]
    pub asr_trailing_frames: Option<u32>,

    /// Cache-aware streaming encoder rows per step for RNNT ASR (default `chunk_size`, 0 = off).
    #[arg(long = "emit-asr-stream-rows", env = "PLOW_ASR_STREAM_ROWS")]
    pub asr_stream_rows: Option<u32>,

    /// Batched greedy RNNT decode batch capacity (default 32, 0 = off).
    #[arg(long = "emit-asr-decode-batch", env = "PLOW_ASR_DECODE_BATCH")]
    pub asr_decode_batch: Option<u32>,

    /// Concurrent cache-aware RNNT stream slot capacity (default 256).
    #[arg(long = "emit-asr-stream-slots", env = "PLOW_ASR_STREAM_SLOTS")]
    pub asr_stream_slots: Option<u32>,

    /// Max RNNT streams stepped per chunk launch (default 128).
    #[arg(long = "emit-asr-stream-batch", env = "PLOW_ASR_STREAM_BATCH")]
    pub asr_stream_batch: Option<u32>,

    /// Upload-stream encoder rows per step (default 32, 0 = off).
    #[arg(long = "emit-asr-upload-rows", env = "PLOW_ASR_UPLOAD_ROWS")]
    pub asr_upload_rows: Option<u32>,

    /// Max upload streams stepped per chunk launch (default 32).
    #[arg(long = "emit-asr-upload-batch", env = "PLOW_ASR_UPLOAD_BATCH")]
    pub asr_upload_batch: Option<u32>,

    /// Emit the checkpoint's vision/audio towers as encoder sidecars and give the text packet
    /// soft-token rows (`MmRowsBf16`, `in.mm_slab`, the `plow.multimodal.v1` contract). Off: the
    /// text packet is unchanged.
    #[arg(long = "emit-multimodal", env = "PLOW_EMIT_MULTIMODAL", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub multimodal: bool,

    /// Encoder rows of in-flight prompts the text packet holds (`in.mm_slab`, default 8192).
    #[arg(long = "emit-mm-slab-rows", env = "PLOW_EMIT_MM_SLAB_ROWS")]
    pub mm_slab_rows: Option<u32>,

    /// Vision encoder rungs: images per launch (default `1,2`).
    #[arg(long = "emit-mm-vision-ladder", env = "PLOW_EMIT_MM_VISION_LADDER")]
    pub mm_vision_ladder: Option<String>,

    /// Audio encoder rungs: log-mel frames per clip, multiples of 4 (default `400,1000,2000,3000`).
    #[arg(long = "emit-mm-audio-ladder", env = "PLOW_EMIT_MM_AUDIO_LADDER")]
    pub mm_audio_ladder: Option<String>,

    /// Rows a request may WRITE per launch when the chunk is staged, which is what the sliding
    /// ring is sized against (`window + stage - 1`) instead of the whole chunk.
    ///
    /// `PLOW_MAX_CHUNK` alone drives two things that want opposite values: the prefill launch
    /// count wants a LARGE chunk (15000 tokens is 15 launches at chunk 1024, 4 at 4096) and the
    /// ring stride wants a SMALL one, because every decode step traverses it. Measured on the
    /// 12B (recipe `gemma4-12b.h100.bf16-c32-16k.toml`): chunk 2048 halves long-prompt C32 TTFT
    /// (8192/C32 10314 -> 4695 ms) but costs 128/C16 TPOT 13.05 -> 17.97 ms and 1179 -> 856
    /// tok/s. Staging splits them — chunk 4096 with `stage_rows` 1024 keeps the 2048-row ring.
    ///
    /// Requires `max_request_chunk` (a stage masks the rows outside it to -1, and only a
    /// `plan_with_limit` plan has its padding already masked) and objects built with
    /// `PLOW_NV_MASKED_PADDING=1`. `packed_prefill::Manifest::validate` refuses the pairing
    /// otherwise.
    ///
    /// Unset = automatic: a packed sliding-window packet whose `max_request_chunk` exceeds the
    /// window-derived default chunk stages at that default (window 1024 -> 1024 rows, ring 2048).
    /// `0` = never stage (the ring holds a whole request chunk, the pre-staging layout).
    #[arg(long = "emit-stage-rows", env = "PLOW_STAGE_ROWS")]
    pub stage_rows: Option<u32>,

    /// Align sliding-window KV rings to a non-power-of-two multiple of `align` (must be >= 64
    /// and a multiple of 64, NVIDIA staged or scratch-prefill packets only). Unset keeps
    /// power-of-two rings (or 64 under `PLOW_SLIDING_PREFILL_SCRATCH`).
    #[arg(long = "emit-kv-ring-align", env = "PLOW_KV_RING_ALIGN")]
    pub kv_ring_align: Option<u32>,

    /// Emit sliding-window prefill into a layer-shared transient FP8-KV scratch buffer
    /// (`act.pf.sk/sv`, `act.pf.sks/svs`) instead of the persistent sliding rings, with zero
    /// staging and a post-attention tail commit back into the persistent ring. Shrinks sliding
    /// rings to `(window + 40).next_multiple_of(align)` (1088 for window 1024, align 64).
    #[arg(long = "emit-sliding-prefill-scratch", env = "PLOW_SLIDING_PREFILL_SCRATCH", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub sliding_prefill_scratch: bool,

    /// Emit S·n_cu decode slices for Gemv packets (finer work-stealing).
    #[arg(long, env = "PLOW_GEMV_SPLIT", default_value_t = 1)]
    pub gemv_split: u32,

    /// AMD: emit prefill (tiled) opcodes into the decode bucket.
    #[arg(long, env = "PLOW_DECODE_TILED", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub decode_tiled: bool,

    /// Apply requested L2 placement to prefill as well as decode.
    #[arg(long, env = "PLOW_L2_PLACE_PREFILL", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub l2_place_prefill: bool,

    // ──────────────────────────────────────────────────────────────────────────
    // Fusion (generic, cross-model)
    // ──────────────────────────────────────────────────────────────────────────
    /// Fold greedy argmax into the lm_head GEMV epilogue.
    #[arg(long, env = "PLOW_FUSE_ARGMAX", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub fuse_argmax: bool,

    /// Cap sliding-window decode nsplit to (win / 64) to prevent over-splitting.
    #[arg(long, env = "PLOW_SLIDING_NS_CAP", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub sliding_ns_cap: bool,

    /// Floor the sliding-window decode nsplit of a batched rung to one work item per block.
    #[arg(long, env = "PLOW_SLIDING_NS_GRID", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub sliding_ns_grid: bool,

    /// Revert fused QKV to split-3 path (A/B control).
    #[arg(long, env = "PLOW_NO_FUSE_QKV", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub no_fuse_qkv: bool,

    /// Fused Q|K|V, per-channel fp8.
    #[arg(long, env = "PLOW_FUSE_QKV_FP8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub fuse_qkv_fp8: bool,

    /// Disable norm+residual+norm fusion.
    #[arg(long, env = "PLOW_NO_FUSE_NRN", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub no_fuse_nrn: bool,

    /// Keep residual state in FP32 while projections and KV remain BF16.
    #[arg(long, env = "PLOW_RESIDUAL_F32", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub residual_f32: bool,

    /// Keep prefill O and decode down-projection partials in FP32 until one-shot all-reduce.
    #[arg(long, env = "PLOW_TP_PARTIAL_F32", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub tp_partial_f32: bool,

    /// Fuse head-norm + reduce.
    #[arg(long, env = "PLOW_FUSE_HNR", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub fuse_hnr: bool,

    /// Fuse merge fold.
    #[arg(long, env = "PLOW_FUSE_MERGE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub fuse_merge: bool,

    /// NVIDIA E-series (hd256/512 row-group) flash decode normalizes / merges in its last split
    /// (merge fold): no FlashMerge op.
    #[arg(long, env = "PLOW_NV_FA_FOLD_WIDE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub nv_fa_fold_wide: bool,

    /// NVIDIA hd128 GQA decode on the row-group flash body with its merge fold (no FlashMerge op).
    /// Changes the attention sum order, so a recipe opts in after its gate.
    #[arg(long, env = "PLOW_NV_FA_FOLD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub nv_fa_fold: bool,

    /// NVIDIA MoE combine epilogue fold into AddNorm: AddNorm reads the f32 MoE partials directly,
    /// eliminating MoeCombinePf and its barrier.
    #[arg(long, env = "PLOW_NV_MOE_COMBINE_FOLD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub nv_moe_combine_fold: bool,

    /// NVIDIA MoE router fold: fuses Gemv router projection and MoeRouterTopk into DevOp::MoeRouter.
    #[arg(long, env = "PLOW_NV_MOE_ROUTER_FOLD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub nv_moe_router_fold: bool,

    /// NVIDIA sm_90a dense (no MoE) hd <= 128 decode tuning: the `gemv_k8` walk with its L2
    /// prefetch, tensor-core decode scores (`fa_mmaqk` 4) and the classic B=1 GEMVs below K 3840.
    /// Measured on Veena / Qwen3-ASR / Chatterbox T3; a recipe opts in after its gate.
    #[arg(long, env = "PLOW_NV_DENSE_TUNE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub nv_dense_tune: bool,

    /// The mma row-block GEMV walks split the leftover row blocks of their last wave over K across
    /// the idle warps (op_gemv_mma.cuh). Reorders those sums; a recipe opts in after its gate.
    #[arg(long, env = "PLOW_NV_GEMV_REM_SPLIT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub nv_gemv_rem_split: bool,

    /// S3Gen voice caches pre-formatted for the 3xFP16 cached attention (sm_90 speech object).
    #[arg(long, env = "PLOW_EMIT_S3GEN_ATTN_H16", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub s3gen_attn_h16: bool,

    /// S3Gen CFM transformer-block activations handed between LayerNorm / attention / GEMMs as
    /// split-bf16 images (sm_90a speech object, `PLOW_SPEECH_SPLIT_A`): bit-identical outputs.
    #[arg(long, env = "PLOW_EMIT_S3GEN_SPLIT_A", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub s3gen_split_a: bool,

    /// SNAC pointwise convs on split-bf16 warpgroup MMA with pre-split weights (sm_90 speech object).
    #[arg(long, env = "PLOW_EMIT_SNAC_SPLIT_BF16", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub snac_split_bf16: bool,

    /// Qwen3-TTS 12 Hz codec (Breeze layout): wgmma tiles that span taps / transposed-conv
    /// phases at channel widths % 4 (Conv1dF32 / ConvTranspose1dF32 flag bit 3). Needs
    /// `PLOW_EMIT_SNAC_SPLIT_BF16`.
    #[arg(long, env = "PLOW_EMIT_CODEC_WGMMA_RAGGED", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub codec_wgmma_ragged: bool,

    /// The codec's decoder input conv and the Breeze-layout pre conv leave 3xTF32 for split-bf16
    /// taps wgmma (any layout; needs `PLOW_EMIT_SNAC_SPLIT_BF16`), and the Breeze-layout
    /// kernel = stride upsamplers lower as pointwise wgmma convs. Changes PCM (Qwen3-TTS: about
    /// 3.3e-5 -> 4.0e-5 relative L2 vs the FP32 reference): a recipe sets it once its int16-RMS PCM
    /// gate passes on this route. A class-table split-K pin on either conv needs it.
    #[arg(long, env = "PLOW_EMIT_CODEC_DEC_IN_WGMMA", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub codec_dec_in_wgmma: bool,

    /// Codec split-bf16 taps convs that fit the arm (`conv_bf16_plan`) run one bf16 product on
    /// staged-once input rows (sm_90a speech object, `PLOW_SPEECH_CONV_BF16`) instead of the
    /// three-product split-bf16 tile. Changes PCM: a recipe sets it once its audio gates pass.
    #[arg(long, env = "PLOW_EMIT_CODEC_CONV_BF16", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub codec_conv_bf16: bool,

    /// Codec split-bf16 convs that statically take only the wgmma arm (pointwise, merged-phase
    /// ConvTranspose, codec-transformer projections) run one bf16 product per k16 (speech flag
    /// layout 4), the bf16 conv a bf16 peer runs. Changes PCM: a recipe sets it once its audio
    /// gates pass.
    #[arg(long, env = "PLOW_EMIT_CODEC_BF16_1P", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub codec_bf16_1p: bool,

    /// Wgmma convs (flags bit 17) of at least this many million MACs take their own segment, which
    /// plowrt runs on the conv-only `_speechconv` object (its own registers and ping-pong
    /// warpgroups). Same bits; smaller convs lose to the extra launches. On sm_89 (VoxCPM2's
    /// AudioVAE) any value isolates the tiled depthwise convs for their direct entry instead.
    #[arg(long, env = "PLOW_EMIT_CODEC_CONV_OBJECT")]
    pub codec_conv_object: Option<u32>,

    /// Measured Conv1dF32 arms per codec conv shape (tuning `codec_conv_arms.jsonl`): a shape
    /// listed with arm `rows` or `warp` takes flag bit 16 (sm_90 speech object); every other
    /// conv keeps the GEMM paths.
    #[arg(long, env = "PLOW_EMIT_CODEC_CONV_ARMS")]
    pub codec_conv_arms: Option<std::path::PathBuf>,

    /// Measured arm choices per pinned codec conv shape class (`codec_conv_classes.jsonl`:
    /// `class`, `tc` tf32|ffma, `bn` 64|128, `arm` tile|warp); unlisted classes take the
    /// pipeline's batch-independent defaults.
    #[arg(long, env = "PLOW_EMIT_CODEC_CONV_CLASSES")]
    pub codec_conv_classes: Option<std::path::PathBuf>,

    /// Fish/Breeze codec: skip decode and stream-step capacities over this many rows (batch x
    /// frames); the largest sets the activation arena (PLOW_EMIT_FISH_CODEC_MAX_ROWS).
    #[arg(long, env = "PLOW_EMIT_FISH_CODEC_MAX_ROWS")]
    pub fish_codec_max_rows: Option<u32>,

    /// Extra stateful codec step capacities as comma-separated batch:frames pairs (batch over
    /// the 256 stream slots: Mimi only).
    #[arg(long, env = "PLOW_EMIT_CODEC_STEP_CAPACITIES")]
    pub codec_step_capacities: Option<String>,

    /// Slot-indexed codec KV rings and short-query attention (opt-in).
    #[arg(long, env = "PLOW_CODEC_RING_KV", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub codec_ring_kv: bool,

    /// Packed prefill for hd64/hd128 attention (the live-KV and packed contracts accept them).
    #[arg(long, env = "PLOW_EMIT_PACKED_PREFILL_SMALL_HD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub packed_prefill_small_hd: bool,

    /// NVIDIA hd128 row-group flash decode on the mma.sync staged item (PLOW_NV_FA_RGM).
    #[arg(long, env = "PLOW_NV_FA_MMA_HD128", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub nv_fa_mma_hd128: bool,

    /// NVIDIA hd <= 128 dense packets: the one-row decode rung also takes the `gemv_k8` walk, with
    /// two k32 steps in flight on its one-tile arm (`gemv_k8_min` 1, `gemv_k8_unb1` 2). On the
    /// Qwen3.5 hybrid the walk also runs on the ordinary object (rungs 1..4), not `_gw` only.
    #[arg(long, env = "PLOW_NV_GEMV_K8_B1", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub nv_gemv_k8_b1: bool,

    /// NVIDIA hd256/512 flash decode on the row-group body (`fa_rg_wide`) for packets outside the
    /// measured E-series default (PLOW_NV_FA_RG_WIDE).
    #[arg(long, env = "PLOW_NV_FA_RG_WIDE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub nv_fa_rg_wide: bool,

    /// Rows per warp in flight on the row-group flash decode body (`fa_rg_u`; the kernel's own
    /// default is 4). Candidate for long-context decode (PLOW_NV_FA_RG_U).
    #[arg(long, env = "PLOW_NV_FA_RG_U")]
    pub nv_fa_rg_u: Option<u32>,

    /// The ring-staged row-group flash decode body (`fa_rgt`: cp.async.bulk K/V rings per warp)
    /// on the arms that take the row-group body (PLOW_NV_FA_RGT).
    #[arg(long, env = "PLOW_NV_FA_RGT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub nv_fa_rgt: bool,

    /// sm_90a v3 flash prefill splits the KV of launches with few items across CTAs (riders,
    /// short session suffixes) through the `fa_ws` workspace.
    #[arg(long, env = "PLOW_NV_FA_SPLIT_PREFILL", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub nv_fa_split_prefill: bool,

    /// Emit the k and v head-norms as ONE instruction on a fused-QKV decode program.
    #[arg(long, env = "PLOW_FUSE_KV_HNR", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub fuse_kv_hnr: bool,

    /// Speculative-decode verify on the decode rungs: declare `in.rowslot` (row -> KV slot map),
    /// bind it on the FP8-KV store and flash-decode sites, and make flash wait on every row's K/V
    /// store. Needs objects built with -DPLOW_NV_ROW_SLOT=1.
    #[arg(long, env = "PLOW_EMIT_SPAN_VERIFY", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub span_verify: bool,

    /// Speculative-decode draft programs (Gemma-4 assistant) in the packet; needs
    /// PLOW_SPEC_DRAFT_DIR and the re-keyed `model-mtp.safetensors` beside the target shards.
    #[arg(long, env = "PLOW_EMIT_SPEC", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub emit_spec: bool,

    /// The draft model's HF directory (config.json, tokenizer.json, safetensors) for PLOW_EMIT_SPEC.
    #[arg(long, env = "PLOW_SPEC_DRAFT_DIR")]
    pub spec_draft_dir: Option<String>,

    /// FP8 (w8a16, per-row scale) draft weights from `model-mtp-fp8.safetensors`
    /// (`scripts/gemma4_mtp_fp8.py`): `head` = the tied draft head only, `all` = the head and every
    /// draft GEMV. Unset = bf16 drafter.
    #[arg(long, env = "PLOW_SPEC_DRAFT_FP8", value_parser = clap::builder::PossibleValuesParser::new(["head", "all"]))]
    pub spec_draft_fp8: Option<String>,

    /// Deepest draft program for PLOW_EMIT_SPEC (default 7).
    #[arg(long, env = "PLOW_SPEC_KMAX")]
    pub spec_kmax: Option<u32>,

    /// Draft program row counts for PLOW_EMIT_SPEC, comma list (default 1,2,4,8,16).
    #[arg(long, env = "PLOW_SPEC_ROWS")]
    pub spec_rows: Option<String>,

    /// Pin: the re-keyed draft shard's sha256; the emit refuses any other bytes.
    #[arg(long, env = "PLOW_SPEC_SHARD_SHA256")]
    pub spec_shard_sha256: Option<String>,

    /// Drafter family for PLOW_EMIT_SPEC: `gemma4_assistant` (unset, the MTP draft programs) or
    /// `gemma4_dspark` (the DSpark block drafter's context tail in every target program and its
    /// own KV layers; `model-dspark.safetensors`).
    #[arg(long, env = "PLOW_SPEC_KIND", value_parser = clap::builder::PossibleValuesParser::new(["gemma4_assistant", "gemma4_dspark"]))]
    pub spec_kind: Option<String>,

    /// sm_120a decode: the Qwen / Llama AddNorm packets fold into the GEMVs around them (o_proj /
    /// down add into the residual stream and write x * gamma with row-block sums of squares; the
    /// GemvGlu / GemvQkv after them scale by 1/rms). Changes the rounding point of the normed input.
    #[arg(long, env = "PLOW_DECODE_NORM_FOLD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub decode_norm_fold: bool,
    /// sm_120a decode: the q / k / v HeadNormRope packets fold into FlashDecode (each item norms
    /// and ropes its own query heads, and the split holding the new row writes its k / v) on the
    /// decode rungs of at least this many rows (1 = every rung). Unset / 0 = off.
    #[arg(long, env = "PLOW_DECODE_HNR_FOLD")]
    pub decode_hnr_fold: Option<u32>,
    /// Maya 2 depth stage (DepthV2) op-chain reductions, a bit set: 1 = row views (the prefix
    /// embedding rows persist in `act.depth.xin`, qkv writes the K|V cache in place, the head reads
    /// the last row in place; addressing only, codes bit-identical); 2 = persistent prefix
    /// embeddings packed into contiguous projection rows, without projection views. Unset / 0 = off.
    #[arg(long, env = "PLOW_DEPTH_FUSE")]
    pub depth_fuse: Option<u32>,
    /// Staged depth programs: extra row capacities beside the decode rungs (comma list, each below
    /// the widest rung), so the runtime's per-frame plan has a program near the live row count.
    #[arg(long, env = "PLOW_DEPTH_ROWS")]
    pub depth_rows: Option<String>,
    /// Depth stage (fish / breeze): each layer's q / k / v HeadNormRope and FlashMerge fold into
    /// its FlashDecode (the HeadNormRope fold arm plus the merge fold). Changes the merge's rounding
    /// (acc / l vs acc * (1 / l)).
    #[arg(long, env = "PLOW_DEPTH_ATTN_FOLD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub depth_attn_fold: bool,
    /// Ada sm_89 Per-Row FP8 E4M3 weights for Maya 2 DepthV2 (`GemvF32Out` bit 15).
    #[arg(long, env = "PLOW_DEPTH_FP8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub depth_fp8: bool,
    /// sm_120a decode: the Gemv walk (o_proj / down) splits K over blocks on the rungs of at least
    /// this many rows (64-row units, the group's last block sums the partials in a fixed order).
    /// Changes the f32 summation order. Unset / 0 = off.
    #[arg(long, env = "PLOW_DECODE_GEMV_XK")]
    pub decode_gemv_xk: Option<u32>,
    /// sm_120a decode, with PLOW_DECODE_GEMV_XK: the GemvQkv walk splits K over blocks too.
    #[arg(long, env = "PLOW_DECODE_GEMV_XK_QKV", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub decode_gemv_xk_qkv: bool,
    /// sm_120a decode: the GEMV walks load weights evict-first (dead until the next token), so
    /// L2 keeps the claim-ahead prefetches; the GemvGlu prefetch budget grows to 96 KiB.
    #[arg(long, env = "PLOW_DECODE_GEMV_W_CS", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub decode_gemv_w_cs: bool,

    // ──────────────────────────────────────────────────────────────────────────
    // Attention / flash-decode geometry
    // ──────────────────────────────────────────────────────────────────────────
    /// AMD flash-decode GQA fusion factor on full-attention layers.
    #[arg(long, env = "PLOW_FA_GF_FULL")]
    pub fa_gf_full: Option<u32>,

    /// AMD flash-decode GQA fusion factor on Muse Spark hd64 layers (paired with the object's
    /// `PLOW_FA_GF_64` through the packet header). Unset = 2.
    #[arg(long, env = "PLOW_FA_GF_64")]
    pub fa_gf_64: Option<u32>,

    /// Experimental full-attention decode GF with batch-aware balanced split counts.
    #[arg(long, env = "PLOW_ATTENTION_DECODE_BALANCE_GF")]
    pub attention_decode_balance_gf: Option<u32>,

    /// GF of the light (ordinary-launch) hd512 decode attention on the library-routed rungs
    /// (8 or 16); the interpreter rungs keep their own. Unset = the interpreter's GF.
    #[arg(long, env = "PLOW_FA_GF_LIGHT512")]
    pub fa_gf_light512: Option<u32>,

    /// sm_90a decode attention scores on the tensor cores with K straight from global
    /// (op_attention.cuh PLOW_NV_FA_MMAQK): bit 0 = hd256 layers, bit 1 = hd512 layers.
    #[arg(long, env = "PLOW_FA_MMAQK")]
    pub fa_mmaqk: Option<u32>,

    /// Declare the packet a speech model: emit a `tts.codec_lm.v1` pipeline ("speech") carrying
    /// the codec/prompt contract of the named family (`veena`). Metadata only; programs unchanged.
    #[arg(long, env = "PLOW_TTS_PROFILE")]
    pub tts_profile: Option<String>,

    /// Exported codec decoder (scripts/tts/snac_export.py) to lower into `codec.pkt` beside the
    /// speech packet.
    #[arg(long, env = "PLOW_TTS_CODEC_DIR")]
    pub tts_codec: Option<std::path::PathBuf>,

    /// Exported S3Gen token-to-waveform model (scripts/tts/s3gen_export.py) to lower into
    /// `s3gen.pkt` beside the speech packet.
    #[arg(long, env = "PLOW_TTS_VOCODER_DIR")]
    pub tts_vocoder: Option<std::path::PathBuf>,

    /// Scale the CU-fill target for flash-decode nsplit.
    #[arg(long, env = "PLOW_NS_MUL")]
    pub ns_mul: Option<u32>,

    /// Pin nsplit absolutely.
    #[arg(long, env = "PLOW_NS_ABS")]
    pub ns_abs: Option<u32>,

    /// Pin nsplit for full-attention layers only.
    #[arg(long, env = "PLOW_NS_FULL_ABS")]
    pub ns_full_abs: Option<u32>,

    /// Prefill bucket ladder derivation: "wave" for SM-count-derived rungs.
    /// NVIDIA-only.
    #[arg(long = "pf-ladder", env = "PLOW_PF_LADDER")]
    pub pf_ladder: Option<String>,

    /// Extra prefill ladder rungs, comma-separated (T32: e.g. "640,1152,2176,4224"
    /// swallows the chat template's +14-row overhang in one chunk instead of a
    /// second full-model pass). Rungs above the chunk cap are filtered.
    #[arg(long = "pf-ladder-append", env = "PLOW_PF_LADDER_APPEND")]
    pub pf_ladder_append: Option<String>,

    /// Force prefill lm_head onto M=1 GEMV arm vs tiled. "1"/"0" to force.
    #[arg(long, env = "PLOW_PF_GEMV_HEAD")]
    pub pf_gemv_head: Option<String>,

    /// Emit modular building-block packets (EmbeddingBlock, DenseAttentionBlock, DenseFfnBlock, FinalNormVocabBlock).
    #[arg(long, env = "PLOW_BLOCK_PACKETS", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub block_packets: bool,

    // ──────────────────────────────────────────────────────────────────────────
    // Placement / L2 / counters
    // ──────────────────────────────────────────────────────────────────────────
    /// Opt-in knob for modular block prefill pipeline and fine-grained ladder decomposition.
    #[arg(long, env = "PLOW_PF_MODULAR", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub pf_modular: bool,

    /// Cap XReduce participant CUs.
    #[arg(long, env = "PLOW_XR_CUS")]
    pub xr_cus: Option<u32>,

    /// Cap machine-wide packets of the GLM prefill buckets below 2048 rows: `auto` = max(64, t/4)
    /// workgroups, or an explicit count.
    #[arg(long, env = "PLOW_GLM_PF_SMALL_CUS")]
    pub glm_pf_small_cus: Option<String>,

    /// Cap the DECODE one-shot XReduce at N workgroups (each thread then reduces
    /// `ceil(elems/(512*N))` elements); prefill collectives are untouched. Bit-identical.
    #[arg(long, env = "PLOW_XR_DEC_CUS")]
    pub xr_dec_cus: Option<u32>,

    /// Use reduce-scatter/all-gather for complete folded-gather collectives. The second
    /// partial is added while the reduced slices are gathered. Default on; `=0` is the
    /// rollback to the one-shot collective.
    #[arg(long, env = "PLOW_XR2_GATHER", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub xr2_gather: bool,

    // ──────────────────────────────────────────────────────────────────────────
    // MoE (Gemma MoE family)
    // ──────────────────────────────────────────────────────────────────────────
    /// MoE prefill control. "0" to disable, unset = auto (on for MoE bf16).
    /// "inkling-nvfp4" groups the down projection on Hopper; "inkling-nvfp4-glu" groups both projections.
    #[arg(long, env = "PLOW_MOE_PREFILL")]
    pub moe_prefill: Option<String>,

    /// Disable split router, serialize score GEMV on one CTA.
    #[arg(long, env = "PLOW_GEMMA_MOE_ROUTER_FUSED", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub gemma_moe_router_fused: bool,

    /// CTA count for the split router score GEMV.
    #[arg(long, env = "PLOW_GEMMA_MOE_ROUTER_BLOCKS")]
    pub gemma_moe_router_blocks: Option<u32>,

    /// Decode rungs with at least this many rows run the routed experts through the GROUPED
    /// tensor-core GEMMs (the prefill bodies) instead of the per-slot GEMV walk. Unset = off.
    /// Needs a decode object built with `PLOW_MOE_DEC_GROUP=1`.
    #[arg(long, env = "PLOW_GEMMA_MOE_DEC_GROUP")]
    pub gemma_moe_dec_group: Option<u32>,

    /// Fuse the Gemma-4 MoE layer tail (op70 + NormResidualNorm) into one op72 packet per row.
    #[arg(long, env = "PLOW_GEMMA_MOE_TAIL_FUSE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub gemma_moe_tail_fuse: bool,

    /// Queue the Gemma-4 decode router tail and expert-input norm right behind their producers.
    #[arg(long, env = "PLOW_GEMMA_MOE_GQ_HOIST", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub gemma_moe_gq_hoist: bool,

    // ──────────────────────────────────────────────────────────────────────────
    // MLA / hybrid (K3) model family
    // ──────────────────────────────────────────────────────────────────────────
    /// Diagnostic: `K3_FULL=0` prints the legacy K3 capability report instead of emitting.
    #[arg(long, env = "K3_FULL", default_value_t = true, hide = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub k3_full: bool,

    /// Fuse the MLA q/kv/k_rope/gate A-projection GEMVs into one `GemvQkvg` (decode only,
    /// LDS-bounded). Opt-in; not network-gated.
    #[arg(long, env = "PLOW_K3_FUSE_A", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub k3_fuse_a: bool,

    /// Pin the MLA flash-decode `nsplit` (K3 and GLM). Unset = the measured/ctx-adaptive
    /// default; this is the sweep handle for a re-measurement.
    #[arg(long, env = "PLOW_MLA_NS")]
    pub mla_ns: Option<u32>,
    /// Pin the Muse Spark flash-decode `nsplit`. Unset = the CU-filling default; the sweep handle
    /// for the split-count screen.
    #[arg(long, env = "PLOW_MUSE_DECODE_NS")]
    pub muse_decode_ns: Option<u32>,
    /// Muse Spark TP: `pre_expert_proj` / `post_expert_proj` row-parallel with one all-reduce
    /// each (default) instead of replicated on every rank.
    #[arg(long, env = "PLOW_MUSE_LATENT_TP", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub muse_latent_tp: bool,
    /// Muse Spark one-row decode: q/k/v/gate projections as one `GemvQkvg` (LDS-bounded).
    #[arg(long, env = "PLOW_MUSE_QKVG", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub muse_qkvg: bool,
    /// Muse Spark one-row decode: each norm / residual gate / norm chain as one `MuseNormGateNorm`.
    #[arg(long, env = "PLOW_MUSE_NGN", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub muse_ngn: bool,
    /// Items per gathered query pack in the V4.1 sparse prefill (1 = the un-split arm).
    #[arg(long, env = "PLOW_MLA_GATHER_SPLIT", default_value_t = 2)]
    pub mla_gather_split: u32,

    /// Row bands on the V4.1 attention TP seam (1 = the unbanded emit).
    #[arg(long, env = "PLOW_DSV41_XR_BAND", default_value_t = 1)]
    pub dsv41_xr_band: u32,

    /// CU prefix each band's collective runs on; unset = the whole seam width.
    #[arg(long, env = "PLOW_DSV41_XR_BAND_CUS")]
    pub dsv41_xr_band_cus: Option<u32>,

    /// Sequence-parallel V4.1 seams: the mHC and norms run on this rank's `t/tp` band.
    #[arg(long, env = "PLOW_DSV41_SEQ_PAR", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub dsv41_seq_par: bool,

    /// Layers to emit (K3 and GLM): "all", a number N (first N layers), or "single:L".
    /// A truncation instrument for block sweeps and TP-equivalence checks; never a served packet.
    #[arg(long, env = "PLOW_LAYERS", hide = true)]
    pub layers: Option<String>,

    #[arg(long = "k3-layers", env = "PLOW_K3_LAYERS", hide = true)]
    legacy_k3_layers: Option<String>,

    /// K3 prefill bucket control: unset/`full` = the whole ladder, `0` = decode only,
    /// `512,1024` = those rungs.
    #[arg(long, env = "K3_PREFILL")]
    pub k3_prefill: Option<String>,

    // ──────────────────────────────────────────────────────────────────────────
    // GLM model family
    // ──────────────────────────────────────────────────────────────────────────
    /// GLM sparse-attention arm control. "0" forces dense, unset = auto
    /// (on above ctx crossover).
    #[arg(long, env = "PLOW_GLM_DSA")]
    pub glm_dsa: Option<String>,

    /// Pin the MLA head-fusion factor.
    #[arg(long, env = "PLOW_GLM_GF")]
    pub glm_gf: Option<u32>,

    /// Batched dense MLA decode rungs on gfx950 split the KV only to one work item per CU (rows x
    /// head-groups x nsplit <= n_cu) instead of the max-ctx split count. Not bit-identical (the
    /// online-softmax partials regroup); GLM-5.3-Flash TP8 greedy streams matched at B=8/32/128.
    /// Rung 1 is unchanged. `=0` is the rollback.
    #[arg(long, env = "PLOW_GLM_MLA_NS_ROWS", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_mla_ns_rows: bool,

    /// Vocab-column-parallel lm_head.
    #[arg(long, env = "GLM_SHARD_HEAD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_shard_head: bool,

    /// Co-resident shared expert mode (0/1/2).
    #[arg(long, env = "GLM_MOE_CORESIDENT")]
    pub glm_moe_coresident: Option<u32>,

    /// CUs for shared expert.
    #[arg(long, env = "GLM_SHARED_CUS")]
    pub glm_shared_cus: Option<u32>,

    /// Spine CU allocation (comma-separated or expression).
    #[arg(long, env = "GLM_SPINE_CUS")]
    pub glm_spine_cus: Option<String>,

    /// fp8 shared-expert linear projections.
    #[arg(long, env = "GLM_LINEAR_FP8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_linear_fp8: bool,

    /// Native block-scaled W8A8 output projection; requires GLM_LINEAR_FP8.
    #[arg(long, env = "PLOW_GLM_OPROJ_W8A8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_oproj_w8a8: bool,

    /// Experimental CDNA4 fused QKV-A with original block128 FP8 weights/scales.
    #[arg(long, env = "PLOW_GLM_QKVA_W8A8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_qkva_w8a8: bool,
    /// Experimental TP8 CDNA4 original Q-B and FP8 MLA projections.
    #[arg(long, env = "PLOW_GLM_MLA_W8A8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_mla_w8a8: bool,
    /// GLM-5.3-Flash KDA prefill: q|k|v|g_a|f_a|b as one grouped GEMM segment.
    #[arg(long, env = "PLOW_KDA_PF_GROUP_GEMM", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub kda_pf_group_gemm: bool,
    /// GLM-5.3-Flash MLA prefill: q_a|kv_a as one grouped GEMM segment.
    #[arg(long, env = "PLOW_GLM_PF_QKVA_GROUP", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_pf_qkva_group: bool,
    /// With the grouped prefill GEMMs: also route KDA o_proj/g_b/f_b and MLA q_absorb/o_proj.
    #[arg(long, env = "PLOW_PF_GEMM_ROUTE_ALL", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub pf_gemm_route_all: bool,
    /// MLA W8A8 prefill in the expanded (MHA) form vLLM runs: kv_b GEMM + D=256 flash.
    #[arg(long, env = "PLOW_GLM_MLA_MHA", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_mla_mha: bool,
    /// Batched decode routes the shared expert as the folded tail slot (A4W4 grouped path).
    #[arg(long, env = "PLOW_GLM_DECODE_SHARED_FOLD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_decode_shared_fold: bool,
    /// RmsNorm writes the following block-128 FP8 activation quant itself (decode input norm,
    /// prefill q_a norm), deleting the QuantFp8Block128 packet.
    #[arg(long, env = "PLOW_GLM_NORM_Q128", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_norm_q128: bool,
    /// QuantFp8Block128 at <= 128 rows runs on only the workgroups that own a group.
    #[arg(long, env = "PLOW_GLM_QUANT_NARROW", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_quant_narrow: bool,
    #[arg(long, env = "PLOW_GLM_INDEXER_WQ_W8A8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_indexer_wq_w8a8: bool,
    #[arg(long, env = "PLOW_GLM_INDEXER_FP8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_indexer_fp8: bool,
    #[arg(long, env = "PLOW_GLM_MLA_BF16_PS", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_mla_bf16_ps: bool,
    #[arg(long, env = "PLOW_GLM_ROPE_BF16", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_rope_bf16: bool,
    #[arg(long, env = "PLOW_GLM_MLA_STRIDED_WV", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_mla_strided_wv: bool,

    /// Native block-scaled W8A8 shared expert; requires GLM_LINEAR_FP8.
    #[arg(long, env = "PLOW_GLM_SHARED_W8A8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_shared_w8a8: bool,
    /// Experimental CDNA4 routed block128 FP8 pipeline with BF16 atomic reduction.
    #[arg(long, env = "PLOW_GLM_ROUTED_W8A8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_routed_w8a8: bool,

    /// Split GLU path for fp8 linear.
    #[arg(long, env = "GLM_SHARED_GLU_SPLIT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_shared_glu_split: bool,

    /// MLA prefill ladder (e.g. "full:512,2048,4096,8192").
    #[arg(long, env = "PLOW_MLA_PREFILL")]
    pub mla_prefill: Option<String>,

    /// GLM expert-parallel mode.
    #[arg(long, env = "GLM_EP", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_ep: bool,

    /// GLM grouped MoE dispatch.
    #[arg(long, env = "GLM_GROUP", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_group: bool,

    /// GLM fuse block-1 residual+norm (opt-in, off by default).
    #[arg(long, env = "PLOW_GLM_FUSE_B1", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_fuse_b1: bool,

    /// GLM layer-seam fold: the FFN tail's residual and the next layer's input_layernorm as one
    /// AddNorm packet (opt-in, off by default; TP only).
    #[arg(long, env = "PLOW_GLM_FUSE_SEAM", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_fuse_seam: bool,

    /// GLM decode q-rope fold: apply the interleaved q RoPE inside the MLA flash decode's
    /// query staging and drop the `HeadNormRope` packet (opt-in, off by default).
    #[arg(long, env = "PLOW_GLM_FUSE_ROPE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_fuse_rope: bool,

    /// GLM decode q-norm fold: compute `q_a_layernorm` inside fusion G's `GemvQkv` LDS staging
    /// and drop the one-workgroup `RmsNorm` packet (opt-in, off by default).
    #[arg(long, env = "PLOW_GLM_FUSE_QNORM", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_fuse_qnorm: bool,

    /// GLM prefill q-rope fold: apply the interleaved q RoPE in the q_rope `GemmMed` store and
    /// drop the `HeadNormRope` packet (opt-in, off by default).
    #[arg(long, env = "PLOW_GLM_FUSE_POST", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_fuse_post: bool,

    /// GLM prefill on the AITER MoE route: the native adapter sorts the gathered routing table
    /// before prepare, so the four interpreter `MoeAlignPf` packets are not emitted (opt-in).
    #[arg(long, env = "PLOW_GLM_MOE_NATIVE_ALIGN", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_moe_native_align: bool,

    /// GLM prefill attention seam: the band `Residual` and the post-attention `RmsNorm` as one
    /// `AddNorm` in band mode (opt-in; the prefill objects gain the arm through the requires).
    #[arg(long, env = "PLOW_GLM_FUSE_SEAM_RN", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_fuse_seam_rn: bool,

    /// Lower the egglog rewrite: at every emitter fusion site a rewrite rule covers, the extracted
    /// fused graph decides the fusion instead of the hand knob (plowc supplies the sites). Default
    /// on; without a rewrite for the checkpoint the hand fusions stay, and only an explicit `=1`
    /// refuses. `=0` is the rollback.
    #[arg(long, env = "PLOW_EMIT_REWRITE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub emit_rewrite: bool,

    /// Use dense-GEMM tuner records whose build digests have since moved, for the op cases
    /// that have NO current-digest record. Exact-digest records still win every case they
    /// cover: this only replaces an ANALYTICAL-model fallback with a measured tile, never a
    /// current measurement with an older one.
    ///
    /// The strict rule ("a stale record is more dangerous than none") costs the whole campaign
    /// on any kernel edit, since the digest covers the preprocessed dense family: every tile
    /// then degrades to the analytical model and the build reports tier `portable`. Default on;
    /// `=0` restores strict staleness.
    #[arg(long, env = "PLOW_TUNE_IGNORE_DIGEST", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub tune_ignore_digest: bool,

    // ──────────────────────────────────────────────────────────────────────────
    // Norm/GEMV fusion and KDA prefill chain (K3 hybrid family)
    // ──────────────────────────────────────────────────────────────────────────
    /// Fold the decode B1 `RmsNorm -> GEMV` pairs into the GEMV's LDS staging. Default on
    /// (bit-exact); `0` is the unfused rollback, `lat`/`q` keep one site for bisection.
    #[arg(long, env = "PLOW_K3_FUSE_NGEMV")]
    pub k3_fuse_ngemv: Option<String>,

    /// Emit `KdaConvStateStepG` (Conv3 + StateStepG with ping-pong convolution windows) for B1
    /// decode. Opt-in; the decode object must be built `PLOW_K3_KDA_CONV_STEP_DB=1`.
    #[arg(long, env = "PLOW_K3_KDA_CONV_STEP_DB", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub k3_kda_conv_step_db: bool,

    /// Emit the standalone fused KDA decode boundary when its geometry is supported.
    /// Opt-in (benchmark-only so far); unsupported shapes keep the Conv3 -> StateStepG ->
    /// GatedNorm chain.
    #[arg(long = "emit-kda-decode-fused", env = "PLOW_KDA_DECODE_FUSED", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub kda_decode_fused: bool,

    /// Emit each batched decode rung's KDA Conv3 -> StateStepG -> GatedNorm chain as one
    /// standalone op-125 boundary (descriptor version 3): the interpreter's bodies, one workgroup
    /// per (row, head). Bit-identical. Default on; `=0` rollback.
    #[arg(long = "emit-kda-decode-wide", env = "PLOW_KDA_DECODE_WIDE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub kda_decode_wide: bool,

    /// Materialize MLA Q/K/V and emit the standalone asymmetric gfx950 prefill boundary.
    /// Opt-in candidate: exact for the first chunk, continuation chunks still diverge.
    #[arg(long, env = "PLOW_MLA_MATERIALIZED_PREFILL", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub mla_materialized_prefill: bool,

    /// Emit the BT64 chunk-KDA prefill pipeline. Default on for gfx950; unsupported shapes keep
    /// the serial recurrence. `=0` forces the serial oracle (rollback).
    #[arg(long, env = "PLOW_KDA_CHUNK", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub kda_chunk: Option<bool>,

    /// Precompute the V-independent scaled/gated query in chunk W/U. Default on; `=0` rollback.
    #[arg(long, env = "PLOW_KDA_CHUNK_QPRE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub kda_chunk_qpre: bool,

    /// Isolate exact BT64/D128 chunk-KDA intra packets for the wave-item gfx950 object.
    /// Default on; `=0` is the rollback to the interpreter path.
    #[arg(long, env = "PLOW_KDA_INTRA_WAVE_ITEMS", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub kda_intra_wave_items: bool,

    /// Mark exact qpre BT64/D128 carry segments for the register-resident gfx950 carry object.
    /// Default on; the marked packet requires its paired object at load. `=0` is the rollback
    /// to the interpreter carry.
    #[arg(long, env = "PLOW_KDA_CARRY_REGSTATE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub kda_carry_regstate: bool,

    /// Mark exact qpre BT64/D128 Wu->carry pairs for the spill-free key-factor gfx950 objects.
    /// Default on at emit; the runtime only takes the route when those objects are built
    /// (`PLOW_HSACO_KDA_KEY_FACTOR`, default OFF: the pair displaces the faster regstate carry).
    #[arg(long, env = "PLOW_KDA_KEY_FACTOR", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub kda_key_factor: bool,

    /// Mark exact qpre BT64/D128 chunk-KDA Wu segments for the lean four-wave gfx950 Wu object.
    /// Default on (TP8 gate 2026-09-04 with the key feed: -52 ms TTFT, bit-exact); the marked
    /// packet requires its paired object. `=0` rolls back to the interpreter Wu.
    #[arg(long, env = "PLOW_KDA_WU_LEAN", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub kda_wu_lean: bool,

    /// Feed the lean Wu's scaled-key hi/lo pair into the register-state carry (implies the lean
    /// Wu; needs `PLOW_KDA_CARRY_REGSTATE`). Default on (same gate); `=0` rolls back.
    #[arg(long, env = "PLOW_KDA_CARRY_KEYFEED", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub kda_carry_keyfeed: bool,

    /// Vocab-column-parallel K3 `lm_head` with an `XArgmaxFin` handoff. Rejected for serving
    /// (TTFT +8 ms for TPOT -0.09 ms); kept for `scripts/k3_tp_equivalence.sh`.
    #[arg(long, env = "PLOW_K3_SHARD_HEAD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub k3_shard_head: bool,

    // ──────────────────────────────────────────────────────────────────────────
    // GEMV geometry
    // ──────────────────────────────────────────────────────────────────────────
    /// AMD compile-time decode row-batch bucket.
    #[arg(long, env = "PLOW_GEMV_MM")]
    pub gemv_mm: Option<u32>,

    /// Wide-arm walk loop for AMD GEMV.
    #[arg(long, env = "PLOW_GEMV_WALK", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub gemv_walk: bool,

    /// LDS halves the DECODE object's GEMV staging arena actually has, overriding
    /// [`crate::gm_lds_halves`] for the fused-QKV / fused-GLU eligibility test only.
    ///
    /// `hwspec`'s gfx942 `decode_gemm_tile` is the `PLOW_OCC4` / `PLOW_DEC_SQUEEZE` re-cut
    /// (128x256x32, 15,360 halves). A DEFAULT `scripts/build_gfx942.sh` decode object is built
    /// at 192x256x64 and its arena is 32,256 halves, so at `hidden = 5376` the emitter refuses
    /// the fusions from T=3 up while the object could stage T=6. That is what the fusion audit
    /// recorded as "DecodeB4: fused QKV/GLU emitter eligibility fails the conservative
    /// shared-memory capacity bound" — 220 packets per token that need not exist.
    ///
    /// PAIRED WITH THE OBJECT, and checked rather than asserted: the decode object exports its
    /// arena as `plow_dec_stage_halves`, and `AmdEngine::load` refuses a blob whose fused
    /// staging exceeds it. Unset ⇒ byte-identical emission.
    #[arg(long, env = "PLOW_DEC_STAGE_HALVES")]
    pub dec_stage_halves: Option<u32>,

    /// Fold graph-adjacent materialized Residual inputs into AttnRes. Bit-identical and
    /// model-independent. DEFAULT ON; set `PLOW_FUSE_RESIDUAL_INPUT=0` to roll back.
    #[arg(long, env = "PLOW_FUSE_RESIDUAL_INPUT", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub fuse_residual_input: bool,

    /// Fuse each AttnRes with its sole following RMSNorm (bit-exact). Default on; `=0` is the
    /// rollback, used to materialize the raw residual seam for a boundary capture.
    #[arg(long, env = "PLOW_K3_FUSE_ARNORM", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub k3_fuse_arnorm: bool,

    // ──────────────────────────────────────────────────────────────────────────
    // GLM-5.2 / gfx942 campaign knobs
    //
    // Every one of these shipped as a direct `std::env::var` read in `mla.rs` or
    // `lib.rs` and was migrated here in one pass. They were never double-parsed —
    // the hazard was the opposite one: a knob that no `--help`, no `--emit-*` flag
    // and no build manifest could see, so a blob's provenance did not record what
    // produced it.
    // ──────────────────────────────────────────────────────────────────────────
    /// Fuse the q/k RMSNorm into the QKV GEMV epilogue.
    #[arg(long, env = "PLOW_QNORM_FUSE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub qnorm_fuse: bool,

    /// Fold the GLU producer into its following W8A8 activation quantization without also
    /// folding either RMSNorm quantization site.
    #[arg(long, env = "PLOW_GLU_QUANT_FUSE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glu_quant_fuse: bool,

    /// Fuse activation quantisation into the producing epilogue. DEFAULT ON for AMD
    /// (opt out with `=0`); the `amd &&` guard stays at the call site.
    #[arg(long, env = "PLOW_FUSE_QUANT", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub fuse_quant: bool,

    /// Cap the dispatch width of the fused prefill GEMV.
    #[arg(long, env = "PLOW_GEMV_WG")]
    pub gemv_wg: Option<u32>,

    /// Shape-keyed workgroup caps for blocked decode GEMVs, `NxK=cap[,NxK=cap...]` (for
    /// example `896x7168=224,1536x7168=152`). An A/B override: there is no TuneDB record for
    /// GEMV width, so unset keeps the normal workgroup selection.
    #[arg(long, env = "PLOW_GEMV_WG_TUNING")]
    pub gemv_wg_tuning: Option<String>,

    /// Route GLM's DSA indexer through the prefill chain (requires `has_dsa`).
    #[arg(long, env = "PLOW_GLM_DSA_PF", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_dsa_pf: bool,
    /// Sparse prefill flash on mla_sparse_pf.h (8-query packs, bf16 latent out, no merge).
    #[arg(long, env = "PLOW_GLM_DSA_PF_B8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_dsa_pf_b8: bool,
    /// DSA indexer key prep: k_norm LayerNorm folded into the key rope/cache write (HeadNormRope
    /// pair_mode 3; objects need PLOW_DSA_PREP=1).
    #[arg(long, env = "PLOW_GLM_DSA_KPREP", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_dsa_kprep: bool,
    /// DSA indexer wk + weights_proj as one dual GemmSmall packet (objects need PLOW_DSA_PREP=1).
    #[arg(long, env = "PLOW_GLM_DSA_KW_DUAL", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_dsa_kw_dual: bool,
    /// Pooled DSA decode: stash folds into the pool compress and the expand into the per-row select.
    #[arg(long, env = "PLOW_GLM_DSA_FUSE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_dsa_fuse: bool,
    /// DSA prefill: op 118 also writes op 119's union table (PLOW_DSA_SELECT_V3 objects) and the
    /// op 119 is marked skipped; objects without the arm run both ops as before.
    #[arg(long, env = "PLOW_GLM_DSA_SEL_UNION", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_dsa_sel_union: bool,
    /// Pooled DSA prefill: each TP rank scores and selects its own `T/tp` query band (q index
    /// projection, quant, score, top-k), then one all-gather of the pool ids through peer slot 4.
    #[arg(long, env = "PLOW_GLM_DSA_PF_SHARD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_dsa_pf_shard: bool,
    /// Pooled DSA prefill on a row-split sibling of the 8192 rung: each TP rank selects for its
    /// own `T/tp` query band and attends it at all heads after a q all-to-all; the ordinary rung
    /// stays dense and only writes the indexer pool cache.
    #[arg(long, env = "PLOW_GLM_DSA_PF_A2A", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_dsa_pf_a2a: bool,

    /// Set by [`super::apply_production_defaults`] when this emit is the QUALIFIED GLM target —
    /// gfx942, TP8, 304 CU. The nine knobs whose accessors read it are `Option<bool>` precisely
    /// so that `None` ("nobody said") is distinguishable from `Some(false)` ("do not"): the
    /// qualified recipe is what an unflagged emit gets, and `--glm-…=false` still wins.
    ///
    /// The recipe is the one that serves GLM-5.3 on 8x MI300X (47-50 out tok/s, 18/18 on the
    /// retrieval screen). Its per-knob evidence is in `docs/flags-reference.md`; the rollback
    /// for any one of them is `--glm-<knob>=false`, and for all of them at once it is naming
    /// each `=false` (there is no single kill switch, by design — the knobs were qualified
    /// individually and are rolled back individually).
    #[arg(skip)]
    pub glm_production_defaults: bool,

    /// Store the MLA latent cache as e4m3 + per-row f32 scale. NOT bit-identical.
    /// On by default for GLM on gfx942 TP8; `=false` is the rollback.
    #[arg(long, env = "PLOW_GLM_FP8_KV", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_fp8_kv: Option<bool>,

    /// Use native gfx942 A8 MoE prefill with BF16 routed accumulation.
    /// On by default for GLM on gfx942 TP8; `=false` is the rollback.
    #[arg(long, env = "PLOW_GLM_MOE_AITER", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_moe_aiter: Option<bool>,

    /// Use flat A16 MoE for gfx942 TP8 decode rungs 2, 4 and 8.
    #[arg(long, env = "PLOW_GLM_MOE_FLAT_DECODE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_moe_flat_decode: bool,

    /// Isolate GLM sparse FP8 decode attention for the native gfx942 AITER MLA route.
    #[arg(long, env = "PLOW_GLM_MLA_DEC_AITER", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_mla_dec_aiter: bool,

    /// Also emit a dense-exact GLM DSA decode rung per ladder width: dense FP8 attention plus the
    /// indexer key-cache write, no top-k selection. Served by `PLOW_AMD_DECODE_DENSE_EXACT`.
    #[arg(long, env = "PLOW_GLM_DECODE_DENSE_EXACT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_decode_dense_exact: bool,

    /// Pack GLM expert weights once for native gfx942 TP8 prefill and decode.
    /// On by default for GLM on gfx942 TP8; `=false` is the rollback.
    #[arg(long, env = "PLOW_GLM_MOE_RESIDENT", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_moe_resident: Option<bool>,

    /// Fold GLM's shared expert into the native MoE call as routed expert `n_exp` with a constant
    /// gate of 1.0, so the router's top-k becomes an effective top-(k+1). What AITER's own GLM-5
    /// gfx942 tuning table already assumes (its rows are indexed 257/9, not 256/8). Requires the
    /// native AITER MoE prefill route; the shared expert then runs in block-FP8 out of the packed
    /// expert slab instead of as two bf16 interpreter GEMMs, which is NOT bit-identical.
    #[arg(long, env = "PLOW_GLM_MOE_SHARED_FOLD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_moe_shared_fold: bool,

    /// Emit one token-batch BODY program per prefill bucket wider than the decode band: the
    /// bucket's packed-prefill topology plus the batched decode attention chain and tail over a
    /// slot-indexed band of `decode_rungs().last()` rows (`plans/unified-token-batch.md`, "AMD
    /// TP8 lowering decision"). Requires `PLOW_EMIT_PACKED_PREFILL=1`. Off until GPU-qualified.
    #[arg(long, env = "PLOW_TOKEN_BATCH_TP", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub token_batch_tp: bool,

    /// Let the packed-prefill siblings and token-batch bodies cover the SPARSE (DSA) prefill
    /// buckets too. Their selection chain resolves rows per request span at the runtime (the
    /// native TP indexer takes a `PlowKvSpan` table, the AITER sparse flash runs one chain per
    /// span), so it needs `PLOW_GLM_INDEX_TP=1`, an unpooled indexer and FP8 KV; the
    /// interpreter selectors stay class C and such buckets are skipped without it. Off until
    /// the sparse rung is GPU-qualified; unset ⇒ byte-identical blob.
    #[arg(long, env = "PLOW_PACKED_SPARSE_PF", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub packed_sparse_pf: bool,

    /// Partition large GLM prefill index queries across eight gfx942 ranks.
    /// On by default for GLM on gfx942 TP8; `=false` is the rollback.
    #[arg(long, env = "PLOW_GLM_INDEX_TP", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_index_tp: Option<bool>,

    /// Select GLM decode rows with independent single-workgroup radix selection.
    /// On by default for GLM on gfx942 TP8; `=false` is the rollback.
    #[arg(long, env = "PLOW_GLM_SELECT_LOCAL", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_select_local: Option<bool>,

    /// Give each batched GLM decode row's DSA selection up to this many workgroups (one
    /// cooperative radix per row on its own histogram strip) instead of one. Unset or 0 = off.
    /// Needs `glm_select_local` and decode objects built with `PLOW_DSA_SELECT_SPLIT=1`.
    #[arg(long, env = "PLOW_GLM_SELECT_SPLIT")]
    pub glm_select_split: Option<u32>,

    /// Give each batched GLM RMSNorm and AddNorm row its own workgroup.
    /// On by default for GLM on gfx942 TP8; `=false` is the rollback.
    #[arg(long, env = "PLOW_GLM_DECODE_NORM_ROWS", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_decode_norm_rows: Option<bool>,

    /// Use qualified gfx942 hipBLASLt assembly for large GLM prefill projections.
    /// On by default for GLM on gfx942 TP8; `=false` is the rollback.
    #[arg(long, env = "PLOW_GLM_GEMM_LT", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_gemm_lt: Option<bool>,

    /// Use native gfx942 hipBLASLt BF16 projections at decode rungs 16 and 20.
    /// On by default for GLM on gfx942 TP8; `=false` is the rollback.
    #[arg(long, env = "PLOW_GLM_GEMM_LT_DECODE", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_gemm_lt_decode: Option<bool>,

    /// Extend `--glm-gemm-lt-decode` to rung 8 and to the narrow BF16 decode projections
    /// (k_rope, q_rope, indexer k/weights, lm_head) the MM16 GEMV serves at 14-65 GB/s.
    /// On by default for GLM on gfx942 TP8; `=false` is the rollback.
    #[arg(long, env = "PLOW_GLM_GEMM_LT_DECODE_EXT", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_gemm_lt_decode_ext: Option<bool>,

    /// Decode rungs of at least this many rows route their BF16 projections (KDA/MLA
    /// projections, shared expert, router, lm_head) through the prefill GEMM tile family
    /// (`pick_tile`) instead of the row-bucketed GEMV walk, whose per-row VALU cost made a
    /// 128-row GLM-5.3-Flash step spend 126 of 162 ms in GEMV on gfx950. Unset = off (every
    /// packet byte-identical); the one-row rung is never routed.
    #[arg(long, env = "PLOW_GLM_DECODE_GEMM_ROWS")]
    pub glm_decode_gemm_rows: Option<u32>,

    /// Use native gfx942 FP32 MLA fold GEMMs during prefill.
    /// On by default for GLM on gfx942 TP8; `=false` is the rollback.
    #[arg(long, env = "PLOW_GLM_FOLD_LT", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_fold_lt: Option<bool>,

    /// Native gfx942 W8A8 block-scale FP8 prefill projections (AITER pre-shuffled assembly) at
    /// rows 2048..=8192: `1`/`true` = q_a, kv_a, wq_b and o_proj, or a comma list of those.
    /// Reads the checkpoint FP8 bytes `scripts/glm53_prep_blk.py` publishes as `.weight_fp8`.
    #[arg(long, env = "PLOW_GLM_GEMM_BLK")]
    pub glm_gemm_blk: Option<String>,

    /// Widen `--glm-gemm-lt` to prefill GEMMs it leaves on interpreter tiles: `1` = all, or a
    /// comma list of `o_proj`, `shared` (shared expert gate, up and down; the GLU becomes its own
    /// op), `router` (the band router score) and `band` (the sequence-parallel band's q_a, kv_a,
    /// k_rope and indexer k/weights at `t/8` rows). Same pinned object. Inert without
    /// `--glm-gemm-lt`.
    #[arg(long, env = "PLOW_GLM_GEMM_LT_PF_EXT")]
    pub glm_gemm_lt_pf_ext: Option<String>,
    /// GLM-5.3-Flash gfx950 prefill: comma list of dense BF16 projections that run the pinned
    /// gfx950 hipBLASLt object (`glm_lt_gfx950.elf`) as their own segment: `q_a`, `kv_a`,
    /// `q_absorb`, `mla_o`, `kda_o`, `kda_gb`. Unset => byte-identical.
    #[arg(long, env = "PLOW_GLM53_GEMM_LT")]
    pub glm53_gemm_lt: Option<String>,
    /// Smallest prefill bucket (rows) `PLOW_GLM53_GEMM_LT` routes.
    #[arg(long, env = "PLOW_GLM53_GEMM_LT_MIN_ROWS", default_value_t = 2048)]
    pub glm53_gemm_lt_min_rows: u32,
    /// Largest prefill bucket (rows) `PLOW_GLM53_GEMM_LT` routes.
    #[arg(long, env = "PLOW_GLM53_GEMM_LT_MAX_ROWS", default_value_t = 8192)]
    pub glm53_gemm_lt_max_rows: u32,
    /// GLM-5.3-Flash gfx950 decode: comma list of dense BF16 projections that run the pinned
    /// gfx950 hipBLASLt object as their own segment at the `PLOW_GLM53_GEMM_LT_DEC_RUNGS` rungs:
    /// `q_a`, `kv_a`, `q_absorb`, `mla_o`, `kda_o`, `kda_qkv`, `kda_gfa` (g_a, f_a), `kda_gb`
    /// (g_b, f_b), `kda_b`, `lm_head` (TP8 vocab shard). A routed KDA layer drops the PLOW_GLM_KDA_PROJ_GROUP packets. Unset =>
    /// byte-identical.
    #[arg(long, env = "PLOW_GLM53_GEMM_LT_DEC")]
    pub glm53_gemm_lt_dec: Option<String>,
    /// Decode rungs `PLOW_GLM53_GEMM_LT_DEC` routes (comma list).
    #[arg(long, env = "PLOW_GLM53_GEMM_LT_DEC_RUNGS", default_value = "32,128")]
    pub glm53_gemm_lt_dec_rungs: String,

    /// Cap the dispatch width of every blocked GEMV. Unset ⇒ byte-identical.
    #[arg(long, env = "PLOW_GLM_GEMV_WG")]
    pub glm_gemv_wg: Option<u32>,

    /// Fold W_o into the MLA prefill flash epilogue. Reassociated, logit-gate class.
    #[arg(long, env = "PLOW_GLM_OFOLD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_ofold: bool,

    /// GLM-5.3-Flash decode: fold the RmsNorm after a KDA layer's and every FFN's
    /// HyperConnPre into that packet (one packet less per sublayer). Bit-identical.
    #[arg(long, env = "PLOW_GLM_HC_NORM_FOLD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_hc_norm_fold: bool,

    /// GLM-5.3-Flash decode: fold each HyperConnPost that a HyperConnPre follows into that
    /// pre's mHC mix GemvF32 (rows * 24 <= workgroups). Bit-identical.
    #[arg(long, env = "PLOW_GLM_HC_POST_FOLD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_hc_post_fold: bool,

    /// GLM-5.3-Flash one-row decode: run each HyperConnPre on the last-arriving workgroup of its
    /// mHC mix GemvF32 (one packet and one hop less per sublayer). Bit-identical.
    #[arg(long, env = "PLOW_GLM_HC_PRE_TAIL", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_hc_pre_tail: bool,

    /// GLM-5.3-Flash sequence-parallel prefill (`PLOW_GLM_SEQ_PAR`): score and top-k the router on
    /// this rank's row band and gather the route table out of peer slot 5, as
    /// `PLOW_GLM_SEQ_PAR_PROJ` does, without the projection half. Same kernels per row.
    #[arg(long, env = "PLOW_GLM53_SP_ROUTER", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm53_sp_router: bool,

    /// GLM-5.3-Flash sequence-parallel prefill: a KDA layer's input RMSNorm runs on this rank's
    /// row band and the normed rows are gathered (as the MLA and FFN seams do), instead of
    /// gathering the raw layer input and norming all rows on every rank. Same kernel per row.
    #[arg(long, env = "PLOW_GLM53_SP_KDA_NORM", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm53_sp_kda_norm: bool,

    /// GLM-5.3-Flash packed-prefill siblings keep the lean KDA chunk segment marks (intra
    /// wave-item, lean Wu, register-state/key-fed carry) as singleton segments, so the runtime
    /// can run the single-sequence lean objects once per span (`PLOW_AMD_PACKED_LEAN_KDA`).
    #[arg(long, env = "PLOW_GLM53_PACKED_LEAN_KDA", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm53_packed_lean_kda: bool,

    /// GLM-5.3-Flash: pass plowc's L2 layout to the decode rungs (and, with
    /// `PLOW_L2_PLACE_PREFILL=1`, the prefill buckets) so the object's two-level gate fires.
    #[arg(long, env = "PLOW_GLM53_L2_PLACE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm53_l2_place: bool,

    /// GLM-5.3-Flash decode rungs with at least this many rows isolate each MLA
    /// FlashMlaDecode+MlaMergeFold pair as a decode-MLA segment at GF=8 (all heads of the rank in
    /// one work item), for the lean object built with PLOW_MLA_DEC_HPACK=1. NOT bit-identical.
    #[arg(long, env = "PLOW_GLM53_MLA_HPACK_ROWS")]
    pub glm53_mla_hpack_rows: Option<u32>,

    /// GLM-5.3-Flash prefill band seams: HyperConnPost + mix and HyperConnPre + input RmsNorm as
    /// AITER's fused mHC pair (FFN and SP-normed KDA inputs). NOT bit-identical.
    #[arg(long, env = "PLOW_GLM53_PF_HC_AITER", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm53_pf_hc_aiter: bool,

    /// With `PLOW_GLM53_MLA_HPACK_ROWS`: the latent KV writer (HeadNormRope) that precedes each
    /// pair joins its decode-MLA segment, one interpreter segment less per MLA layer.
    #[arg(long, env = "PLOW_GLM53_MLA_SEG_KVW", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm53_mla_seg_kvw: bool,

    /// GLM-5.3-Flash DSA decode rungs with at least this many rows run the sparse
    /// FlashGatherDecode on the head-packed decode-MLA segment kernel (GF=8) over the index table.
    #[arg(long, env = "PLOW_GLM53_MLA_HPACK_GATHER")]
    pub glm53_mla_hpack_gather: Option<u32>,

    /// GLM-5.3-Flash decode: the HyperConnPost-folded mHC mix GemvF32 runs only on the
    /// workgroups that own an output, and under the one-row pre tail each output's K is split
    /// over this many workgroups (partials reduced in step order by the last). Bit-identical.
    #[arg(long, env = "PLOW_GLM_HC_MIX_SPLIT")]
    pub glm_hc_mix_split: Option<u32>,

    /// GLM-5.3-Flash batched decode (rows > 1): HyperConnPost + mHC mix GemvF32 + HyperConnPre
    /// (+ its folded RmsNorm) in one packet; the pre runs per row group on the mix's
    /// last-arriving workgroup. Two packets less per sublayer. Bit-identical.
    #[arg(long, env = "PLOW_GLM_HC_FUSE_DEC", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_hc_fuse_dec: bool,

    /// GLM-5.3-Flash batched decode: a KDA layer's eight split-K GemmSmall projections as two
    /// grouped packet pairs (q/k/v/g_a/f_a/b from x, then g_b/f_b) instead of eight pairs that
    /// the all-workgroup packets ran back to back. Same split per projection: bit-identical.
    #[arg(long, env = "PLOW_GLM_KDA_PROJ_GROUP", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_kda_proj_group: bool,

    /// GLM-5.3-Flash one-row decode: with PLOW_GLM_HC_FUSE_DEC, the folded mHC mix + pre tail runs
    /// on its 24 output workgroups only (one counter per row) instead of the whole grid. Bit-identical.
    #[arg(long, env = "PLOW_GLM_HC_FUSE_R1", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_hc_fuse_r1: bool,

    /// With PLOW_GLM_HC_FUSE_R1 + variant bit 1: the one-row fused mHC mix packet runs as its own
    /// segment on the standalone hc_mix_decode object (same bodies). Bit-identical.
    #[arg(long, env = "PLOW_GLM_HC_MIX_RAW", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_hc_mix_raw: bool,

    /// Decode MoE router: the score GEMV and its top-k tail as one raw segment on
    /// `router_decode_gfx950.elf` (GemmF32 routers only). Same table bytes.
    #[arg(long, env = "PLOW_GLM_ROUTER_RAW", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_router_raw: bool,

    /// With PLOW_GLM_ROUTER_RAW at one row: the raw router bumps its consumers' counter and the
    /// following MoE segment launches without the queue barrier, so the shared expert overlaps it.
    #[arg(long, env = "PLOW_GLM_ROUTER_SIGNAL", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_router_signal: bool,

    /// One-row clamped shared expert: the pair Glu folds into the down GEMV's staged activation
    /// (Gemv norm = 3 + act, t4 = up, f1 = limit). Same bytes into the down; one hop fewer.
    #[arg(long, env = "PLOW_GLM_SHARED_GLU_DOWN", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_shared_glu_down: bool,

    /// One-row GLM MoE under TP: the combine (shared + routed slots) folds into the tagged
    /// XReduce publish (`PLOW_XR_COMBINE_FOLD` with the shared row in t6). One hop fewer.
    #[arg(long, env = "PLOW_GLM_XR_COMBINE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_xr_combine: bool,

    /// Batched decode KDA: emit g_b after f_a/b so the six x-fed hipBLASLt projections are
    /// adjacent (runtime PLOW_AMD_LT_CONCURRENT then drops their barriers). Same math.
    #[arg(long, env = "PLOW_GLM_KDA_LT_ORDER", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_kda_lt_order: bool,

    /// Decode mHC with post + norm folded: AITER's fused post+mix and pre+Sinkhorn+RmsNorm
    /// kernels (mhc_aiter_gfx950.elf) as one raw segment. NOT bit-identical.
    #[arg(long, env = "PLOW_GLM_HC_AITER", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_hc_aiter: bool,

    /// GLM-5.3-Flash decode: the sparse-MLA layers' input RmsNorm folds into the attention-side
    /// HyperConnPre (the AITER pre+Sinkhorn+RmsNorm kernel under PLOW_GLM_HC_AITER), as on the
    /// KDA and FFN sides; the MLA block then reads the normed rows and emits no norm packet.
    #[arg(long, env = "PLOW_GLM_HC_FOLD_MLA", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_hc_fold_mla: bool,

    /// PLOW_GLM_HC_AITER applies only to rungs with at least this many rows (unset = every rung).
    #[arg(long, env = "PLOW_GLM_HC_AITER_MIN_ROWS")]
    pub glm_hc_aiter_min_rows: Option<u32>,

    /// PLOW_KDA_DECODE_WIDE applies only to rungs with at least this many rows (unset = 2).
    #[arg(long, env = "PLOW_KDA_DECODE_WIDE_MIN_ROWS")]
    pub kda_decode_wide_min_rows: Option<u32>,

    /// PLOW_GLM_KDA_PROJ_GROUP split override: every grouped projection splits K by the largest
    /// power of two <= this (fewer fp32 partials than the per-projection split-K). NOT bit-identical.
    #[arg(long, env = "PLOW_GLM_KDA_PROJ_GROUP_S")]
    pub glm_kda_proj_group_s: Option<u32>,

    /// GLM-5.3-Flash one-row decode: the KDA low-rank gate's g_a projection as GemvQkvg's fourth
    /// stream next to q/k/v (one packet and one hop less per KDA layer).
    #[arg(long, env = "PLOW_GLM_KDA_QKVG_R1", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_kda_qkvg_r1: bool,

    /// PLOW_GLM_HC_FUSE_DEC body variant bits: 1 = register-resident pre + norm tail, 2 = the
    /// rows arm walks W eight steps per load batch, 4 = one row per unit (units loop over the
    /// grid) instead of two rows per tail, 8 = rows arm without the tail (the pre stays its own
    /// packet), 16 = rows * 24 <= CUs rungs above one row keep the unfused pre. Bit-identical.
    #[arg(long, env = "PLOW_GLM_HC_FUSE_VARIANT")]
    pub glm_hc_fuse_variant: Option<u32>,

    /// PLOW_KDA_DECODE_FUSED only on programs with at least this many rows (GLM-5.3-Flash MI350X
    /// TP8: the standalone object wins at B=8, the in-interpreter arm at one row).
    #[arg(long, env = "PLOW_KDA_DECODE_FUSED_MIN_ROWS")]
    pub kda_decode_fused_min_rows: Option<u32>,

    /// GLM-5.3-Flash batched decode (rows > 1): largest split-K factor for the bf16 GemmSmall
    /// projections whose 64x128 tiles leave most workgroups idle (0 = off). NOT bit-identical.
    #[arg(long, env = "PLOW_GLM_DEC_SPLITK")]
    pub glm_dec_splitk: Option<u32>,

    /// PLOW_GLM_DEC_SPLITK applies only to decode rungs of at most this many rows (unset = all).
    /// Measured: B=32 gains, B=128 loses.
    #[arg(long, env = "PLOW_GLM_DEC_SPLITK_MAX_ROWS")]
    pub glm_dec_splitk_max_rows: Option<u32>,

    /// PLOW_GLM_DEC_SPLITK as two packets: partials, then a gated all-workgroup reduce (same
    /// values as the one-packet form, no per-item agent-scope acq_rel). Needs objects with the arm.
    #[arg(long, env = "PLOW_GLM_DEC_SPLITK_2P", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_dec_splitk_2p: bool,

    /// GLM-5.3-Flash batched decode (rungs the HyperConnPost fold does not cover): fold each
    /// HyperConnPost into the one-shot XReduce that produces its block output. Bit-identical.
    #[arg(long, env = "PLOW_GLM_XR_HCPOST", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_xr_hcpost: bool,

    /// GLM batched decode: the shared expert's elementwise Glu spans rows * I / 512 workgroups
    /// instead of one. Bit-identical.
    #[arg(long, env = "PLOW_GLM_DECODE_GLU_ROWS", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_decode_glu_rows: bool,

    /// Causal KV-split factor for the V2 MLA prefill flash (2..=8; unset/1 = unsplit).
    #[arg(long, env = "PLOW_GLM_PF_NS")]
    pub glm_pf_ns: Option<u32>,

    /// GLM TP8 sequence-parallel prefill: the band router reads the post-attention norm's band in
    /// peer slot 3 and runs while the hidden all-gather is in flight (1 = score + top-k, 2 = also
    /// the route-table gather and the align). Unset/0 = byte-identical blob.
    #[arg(long, env = "PLOW_GLM_ROUTER_OVERLAP")]
    pub glm_router_overlap: Option<u32>,

    /// Sparse-prefill selection reuse span: layers after an indexer layer that gather against
    /// its union (0 = indexer layers only, 3 = every GLM-5.3 layer).
    #[arg(long, env = "PLOW_GLM_DSA_PF_SPAN", default_value_t = 1)]
    pub glm_dsa_pf_span: u32,

    /// Reuse only at exactly this distance from an indexer layer (bisect aid; unset = 1..=span).
    #[arg(long, env = "PLOW_GLM_DSA_PF_DEXACT")]
    pub glm_dsa_pf_dexact: Option<u32>,

    /// CAP on the dense-GQA prefill `FlashPrefill` KV split (`dense_flash_split`). Unset = the
    /// CU-fill heuristic, unchanged.
    ///
    /// `=1` is the interesting value and the reason this exists: it is the unified token batch's
    /// precondition. That route is qualified only at `nsplit == 1`, and the heuristic gives
    /// `ceil(n_cu / (ceil(t/256) * heads))` — on gfx942/Gemma-4-31B that is 10, 10, 10, 5, 3, 2,
    /// 1, 1 across buckets 32..8192, so the route can execute exactly the two WIDEST buckets and
    /// every prompt at or under 2048 falls back.
    ///
    /// The split is there to FILL THE MACHINE: at `t=128` one q-tile times 32 heads is 32 work
    /// items against 304 CUs, and `ns=10` takes that to 320. Capping it at 1 gives that fill up
    /// — in an ISOLATED prefill. The falsifiable claim this knob exists to test is that a token
    /// batch does not need it, because the step is filled by the other spans and the decode rows
    /// sharing it rather than by splitting one prompt's attention.
    ///
    /// Emit-time only, and it moves emitted bytes: `ns == 1` also switches the flash to its own
    /// bf16 epilogue and drops the `FlashMerge` entirely (see [`dense_flash_split`]).
    #[arg(long, env = "PLOW_DENSE_PF_NS")]
    pub dense_pf_ns: Option<u32>,
    /// Floor on the dense prefill KV split count (see `dense_pf_splits`); 2 keeps a FLASH_MERGE
    /// in every prefill bucket.
    #[arg(long, env = "PLOW_DENSE_PF_NS_MIN")]
    pub dense_pf_ns_min: Option<u32>,

    /// Widen prefill norm/residual dispatch across CUs. DEFAULT ON (`=0` restores the
    /// single-workgroup emit for A/B). Bit-identical either way.
    #[arg(long, env = "PLOW_GLM_PF_WIDE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_pf_wide: bool,

    /// Per-XCD CU placement for the GLM prefill chain. Default on; pass `=0` for rollback.
    #[arg(long, env = "PLOW_GLM_PLACE_PF", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_place_pf: bool,

    /// Isolate GLM MXFP4 grouped gate/up for the native stage-1 route. Opt-in until model
    /// numerics and serving performance pass the full campaign gate.
    #[arg(long, env = "PLOW_GLM_MOE_STAGE1_NATIVE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_moe_stage1_native: bool,

    /// Band count for a prefill TP seam (2..=8; unset/1 = the unbanded emit).
    #[arg(long, env = "PLOW_GLM_XR_BAND")]
    pub glm_xr_band: Option<u32>,

    /// Restrict the banded seam to the first N of the seam's CU list.
    #[arg(long, env = "PLOW_GLM_XR_BAND_CUS")]
    pub glm_xr_band_cus: Option<u32>,

    /// Decode AttnRes on N column-band workgroups with an in-packet tagged rendezvous
    /// (`d_attn_res_mwg`, C3 f32-mix contract). 0/unset = the single-workgroup arm.
    #[arg(long, env = "PLOW_ATTNRES_DECODE_MWG")]
    pub attnres_decode_mwg: Option<u32>,

    /// Fold the post-collective Residual into the two-shot all-gather. Bit-identical.
    #[arg(long, env = "PLOW_GLM_XR_RES", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_xr_res: bool,

    /// Sequence-parallel TP seams for the GLM prefill buckets >= 2048 rows: every o_proj / FFN
    /// all-reduce becomes a reduce-scatter, the residual and the following RMSNorm run on this
    /// rank's `t/tp` row band, and the normed rows are all-gathered (`XReduceScatter` +
    /// `XAllGather`). On by default for GLM on gfx942 TP8 unless `PLOW_GLM_XR_RES` /
    /// `PLOW_GLM_XR_BAND` is set; `=false` is the rollback.
    #[arg(long, env = "PLOW_GLM_SEQ_PAR", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_seq_par: Option<bool>,

    /// With `PLOW_GLM_SEQ_PAR`: the layer-input seam also runs q_a (+ its norm), kv_a and k_rope
    /// (and the indexer's k / weights projections) on the band, and all-gathers their outputs
    /// instead of the normed hidden. Not bit-identical (band-row GEMMs). On by default for GLM
    /// on gfx942 TP8 wherever `PLOW_GLM_SEQ_PAR` resolves on; `=false` is the rollback.
    #[arg(long, env = "PLOW_GLM_SEQ_PAR_PROJ", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_seq_par_proj: Option<bool>,

    /// Query-row-split sparse attention for the GLM 8192 prefill rung only
    /// (`reports/rowsplit-attention-design.md`): after q_absorb/q_rope/HeadNormRope, an
    /// all-to-all over heads reshapes `[T][nh_l][576]` into `[T/8][64][576]` per rank, attention
    /// runs as four 16-head launches over the row band, and a second all-to-all reshapes the
    /// output back; the selection all-gather is dropped (`IndexTpPf` is already row-split).
    /// Opt-in, OFF by default (unlike the qualified recipe's other `glm_*` knobs): knob off is
    /// byte-identical, knob on is not (a different attention object, different accumulation
    /// order). `=true` to enable.
    #[arg(long, env = "PLOW_GLM_ROWSPLIT_ATTN", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_rowsplit_attn: Option<bool>,

    /// Row-band sparse attention with replicated projections for the GLM 8192 prefill rung
    /// (`PLOW_GLM_ROWBAND_ATTN`), the row-split sibling's other arm: each rank runs its `T/8`
    /// rows with every head, q_absorb/q_rope/o_proj at full width on that band and one native
    /// 64-head fold, with no head all-to-all and no attention reduce-scatter. Opt-in, OFF by
    /// default; the full-width projections cost ~16.9 GiB per rank on GLM-5.3 TP8. Excludes
    /// `PLOW_GLM_ROWSPLIT_ATTN`.
    #[arg(long, env = "PLOW_GLM_ROWBAND_ATTN", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_rowband_attn: Option<bool>,

    /// Decode context parallelism: shard the shared-latent KV cache over this many ranks instead
    /// of replicating it on all of them, so each rank holds `1/DCP` of the KV rows and one
    /// collective folds the per-rank softmax partials back into the head-sharded layout
    /// everything downstream already expects. Must divide `--tp`. Unset or 1 is the replicated
    /// layout and emits a byte-identical packet.
    #[arg(long, env = "PLOW_DCP")]
    pub dcp: Option<u32>,

    /// Rows per DCP page — the granularity ownership cycles at. Must be a power of two, at least
    /// the flash KV tile (32), and must divide the KV pool's block rows. Unset = 64. Larger
    /// pages coalesce better and balance worse for short sequences.
    #[arg(long, env = "PLOW_DCP_PAGE")]
    pub dcp_page: Option<u32>,

    /// Size the batched-decode glue packets to their work items: the FP8 latent KV writer at one
    /// wave per row instead of one workgroup, the router top-k at one workgroup per token, the
    /// MoE combine at one thread per element. Pure width changes, bit-identical.
    #[arg(long, env = "PLOW_GLM_DECODE_GLUE_CUS", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_decode_glue_cus: bool,

    /// Emit the batched-decode native GEMMs that share an input next to each other: the shared
    /// gate/up straight after the router GEMM (so top-k and Glu share one interpreter segment),
    /// and on full-indexer layers the indexer k/weights projections next to q_a/kv_a/k_rope and
    /// its q projection next to q_absorb/q_rope. Same instructions and dependencies, reordered.
    /// Unset on the qualified GLM gfx942 TP8 target means ON (`glm_production_defaults`); read
    /// through [`Self::glm_decode_gemm_group`].
    #[arg(long, env = "PLOW_GLM_DECODE_GEMM_GROUP", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_decode_gemm_group: Option<bool>,

    /// Fuse the seam Residual+Norm into XReduceAddNorm (requires fuse_b1, tp>1).
    #[arg(long, env = "GLM_FUSE_XRN", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_fuse_xrn: bool,

    /// Fold the decode latent `MoeCombine` into the tagged one-shot `XReduce` publish: the
    /// XReduce packet carries `t1 = part`, `i7 = top_k` and no combine packet is emitted.
    /// Needs a `PLOW_XR_COMBINE_FOLD=1` decode object. Default on; `=0` is the rollback.
    #[arg(long, env = "PLOW_XR_COMBINE_FOLD", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub xr_combine_fold: bool,

    /// Fold the K3 decode `f_b` forget-gate GEMV into `KdaStateStepG`'s prologue (L3): the step
    /// packet carries `t4 = f_a`, `j1 = W_fb`, flags bit 2, and the GEMV packet is not emitted.
    /// Needs a `PLOW_KDA_FB_FOLD=1` decode object. Opt-in candidate (default off).
    #[arg(long, env = "PLOW_KDA_FB_FOLD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub kda_fb_fold: bool,

    /// Run the K3 decode KDA chain (Conv3 -> StateStepG -> GatedNorm) as ONE dataflow-gated
    /// `KdaStateStepG` packet (L7): flags bit 3, `t0 = y`, `t1..t3` raw q/k/v, `t7` = operand
    /// descriptor. Needs a `PLOW_KDA_DECODE_FUSED_ARM=1` decode object. Opt-in candidate.
    #[arg(long, env = "PLOW_KDA_DECODE_FUSED_ARM", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub kda_decode_fused_arm: bool,

    /// Decode objects prefetch a claimed `Gemv` slice's weight rows to L2 before polling its
    /// gate (L8). Packet-inert (loads only); recorded in the manifest so the paired
    /// `plow_config.h` defaults `PLOW_GEMV_PREFETCH` for the decode object. Opt-in candidate.
    #[arg(long, env = "PLOW_GEMV_PREFETCH", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub gemv_prefetch: bool,

    /// The NVIDIA pre-gate prefetch's op set (`gemv_pf_ops`, with PLOW_GEMV_PREFETCH): Gemv 1,
    /// GemvGlu 2, GemvQkv 4, AddNorm 8, HeadNormRope 16, hd128 FlashDecode 32, the next hd128
    /// FlashDecode's KV from the GEMV / norm entries before it 64. Unset = 7.
    #[arg(long, env = "PLOW_NV_GEMV_PF_OPS")]
    pub nv_gemv_pf_ops: Option<u32>,

    /// sm_120a decode: the walks that take the K-split GEMV (`gemv_k8_ops`) at rungs 2..16: Gemv
    /// 1, GemvGlu 2, GemvQkv 4. Unset = the mma walks only.
    #[arg(long, env = "PLOW_NV_GEMV_K8_OPS")]
    pub nv_gemv_k8_ops: Option<u32>,

    /// Isolate compatible MXFP4 grouped-MoE Down+Combine prefill boundaries for the standalone
    /// deterministic stage-2 object. Default on; `=0` is the rollback to the interpreter route.
    #[arg(long, env = "PLOW_MOE_STAGE2_LEAN", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_stage2_lean: bool,

    /// Isolate compatible MXFP4 grouped-MoE gate/up prefill packets for the standalone stage-1
    /// object. Default on; `=0` is the rollback to the interpreter route.
    #[arg(long, env = "PLOW_MOE_STAGE1_LEAN", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_stage1_lean: bool,

    /// Isolate compatible fixed-order grouped-MoE prefill combines for the standalone combine
    /// object. Default on; `=0` is the rollback to the interpreter route.
    #[arg(long, env = "PLOW_MOE_COMBINE_LEAN", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_combine_lean: bool,

    /// Isolate block-fp8 W8A16 grouped-MoE prefill GLU / down packets for the
    /// dedicated gfx950 object (`moe_fp8_pf_gfx950.elf`, bit-identical to the interpreter arms).
    #[arg(long, env = "PLOW_MOE_FP8_PF_LEAN", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_fp8_pf_lean: bool,

    /// Smallest prefill bucket (rows) that isolates those segments. Default 0 = every bucket:
    /// end to end the route wins at all of them (TP8 W8A8 pack ms, every bucket vs >= 8192 only:
    /// 128 65.1/69.4, 512 79.6/83.2, 1024 86.6/91.7, 2048 102.4/106.1, 8192 228.0/227.7).
    #[arg(long, env = "PLOW_MOE_FP8_PF_MIN_ROWS", default_value_t = 0)]
    pub moe_fp8_pf_min_rows: u32,

    /// Programs that isolate the dedicated MoE segments quantize the GLU input with a separate
    /// QuantFp8Block128 (GLU i7 = 2) instead of the staging quant (i7 = 6), which the dedicated
    /// object has no arm for. Bit-identical. `=0` keeps the staging quant (interpreter MoE).
    #[arg(long, env = "PLOW_MOE_FP8_PF_XQ", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_fp8_pf_xq: bool,

    /// Fuse the weighted combine into the dedicated W8A8 down (i7 = 3): bf16 pair atomics into
    /// the FFN reduce-scatter source, seeded by the shared-expert down (or zeroed under the
    /// shared fold); no `part` scatter, no MoeCombinePf. NOT bit-identical (bf16 accumulation in
    /// arrival order, run-to-run nondeterministic). Sequence-parallel TP seam only.
    #[arg(long, env = "PLOW_MOE_FP8_PF_ACC", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_fp8_pf_acc: bool,

    /// Also isolate the dedicated MoE segments in the packed-prefill siblings (one launch over
    /// every span's rows: MoE has no cross-row state). Default off.
    #[arg(long, env = "PLOW_MOE_FP8_PF_PACKED", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_fp8_pf_packed: bool,

    /// Emit prefill AttnRes packets with the f32-mix contract (separate output-norm epsilon in
    /// `f[1]`) and isolate them for the gfx950 `attn_res_f32mix` object. Default on; tokens
    /// differ from the BF16-seam contract by design. `=0` is the rollback to the interpreter
    /// BF16-seam packet.
    #[arg(long, env = "PLOW_ATTNRES_F32MIX", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub attnres_f32mix: bool,

    /// Split the grouped-MoE prefill align into expert-parallel count/prefix/scatter packets
    /// (T >= 1024). Default on; `=0` is the rollback to the single align packet.
    #[arg(long, env = "PLOW_MOE_ALIGN_PAR", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_align_par: bool,
    /// `PLOW_DSV41_OPS`: truncate the V4.1 block to its first n ops. Profiling only.
    #[arg(long, env = "PLOW_DSV41_OPS")]
    pub dsv41_ops: Option<u32>,

    /// GLM TP8 prefill on the AITER MoE route: the shared expert's down projection writes the
    /// MoE seam's reduce-scatter source and the fused call accumulates the routed partials onto
    /// it, so no `MoeCombinePf` runs. Needs the keep-out MoE adapter. Opt-in; unset ⇒
    /// byte-identical blob.
    #[arg(long, env = "PLOW_GLM_MOE_SHARED_SEED", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_moe_shared_seed: bool,

    /// Sequence-parallel TP seams for prefill: run AttnRes / router / latent xe / top-k on the
    /// reduce-scatter-owned `t/tp` row band and all-gather the results (`XReduceScatter` +
    /// `XAllGather`) instead of replicating the row work on every rank. Default on; the
    /// manifest requires the paired seams arm. `=0` is the rollback to the replicated-row packet.
    #[arg(long, env = "PLOW_SEQ_PAR_SEAMS", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub seq_par_seams: bool,

    /// Whole-expert (expert-parallel) prefill route for graph-proven replicated MoE boundaries.
    /// Opt-in; the emitted EP asset is experiment input for `runtime/bench/amd/moe_ep_boundary`.
    #[arg(long, env = "PLOW_MOE_PREFILL_EP", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_prefill_ep: bool,

    /// Deterministic fused DOWN->combine for the grouped MoE prefill: op 86 accumulates an
    /// integer-valued f64 per token so the k-way sum is exact and order-independent, op 87
    /// reads one contiguous stream. Requires an object built `-DPLOW_MOE_PF_DET=1`
    /// (`plow_moe_pf_det_arm`). Opt-in: gate-passed on GLM-5.2/gfx942 (paired GSM8K 0.9613 vs
    /// 0.9613, TTFT -1.7..-2.9%) and the gfx942 recipe sets it at emit, but `moe_pf_fuse` serves
    /// every MLA+MoE model and a default-on would make Kimi/DeepSeek blobs require the arm on
    /// evidence measured only on GLM. Flip only alongside a Kimi/DeepSeek accuracy run.
    #[arg(long, env = "PLOW_MOE_PF_DET", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_pf_det: bool,

    /// W8A8 block-FP8 grouped MoE prefill on gfx950 (ops 85/86 i[7]=2): 1x128 FP8 activations
    /// (`QuantFp8Block128` on the routed input, the GLU epilogue quantizes its output for DOWN),
    /// fp8 x fp8 MFMA with the [128,128] weight scales, f32 part scatter. Needs `plow_moe_pf_w8a8_arm`
    /// (the packet's plow_config.h sets `PLOW_MOE_PF_W8A8`). Opt-in: changes numerics.
    #[arg(long, env = "PLOW_MOE_PF_W8A8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_pf_w8a8: bool,

    /// Two-term FP8 activations for `PLOW_MOE_PF_W8A8` (ops 85/86 i[7]=4/5): x ~= s*(hi + lo/16),
    /// split in the GLU's staging from the bf16 rows (no QuantFp8Block128), the GLU output stored as
    /// [hi | lo] rows for DOWN. ~bf16 activation precision at fp8 MFMA rate. Requires PLOW_MOE_PF_W8A8.
    #[arg(long, env = "PLOW_MOE_PF_W8A8_SPLIT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_pf_w8a8_split: bool,

    /// `PLOW_MOE_PF_W8A8` on the grouped DECODE rungs too (rows > 1): routed MoE and dense FFN
    /// ops 85/86 run the W8A8 arm (1x128 activation quant at the rung's pitch). Rung 1 keeps its
    /// per-expert W8A16 GEMVs. Requires PLOW_MOE_PF_W8A8.
    #[arg(long, env = "PLOW_MOE_DEC_W8A8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_dec_w8a8: bool,

    /// With PLOW_MOE_DEC_W8A8 (+ FQ): each decode-rung routed GLU+DOWN pair is marked (i6) and
    /// runs as one segment on the standalone moe_w8a8_dec object (same bodies). Bit-identical.
    #[arg(long, env = "PLOW_MOE_W8A8_DEC", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_w8a8_dec: bool,

    /// `PLOW_MOE_PF_W8A8` single-term GLU quantizes its bf16 input rows in the A staging (GLU
    /// i[7] = 6) instead of a separate QuantFp8Block128: bit-identical, one op and the xq/xs
    /// round trip fewer per MoE/dense layer. Default on; `=0` restores the quant op.
    #[arg(long, env = "PLOW_MOE_PF_W8A8_FQ", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_pf_w8a8_fq: bool,

    /// Build the lean gfx950 MoE stage-1 A4-reuse object with the K256 register-B body
    /// (`-DPLOW_MOE1_BODY=1`, bit-identical output). Opt-in; packets are unchanged, the
    /// manifest config header carries the object request.
    #[arg(long, env = "PLOW_MOE_STAGE1_BODY", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_stage1_body: bool,

    /// Build the lean gfx950 MoE stage-2 object with the 64x128 tile body
    /// (`-DPLOW_MOE2_BODY=1`, bit-identical part tensor). Opt-in; same launch contract.
    #[arg(long, env = "PLOW_MOE_STAGE2_BODY", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_stage2_body: bool,

    // ──────────────────────────────────────────────────────────────────────────
    // Pre-campaign knobs swept in by the same migration
    //
    // These predate the GLM work but were direct `env::var` reads in the same two
    // files. Migrated so `tests::no_raw_env_reads` can be a blanket rule rather
    // than a rule with a growing exception list.
    // ──────────────────────────────────────────────────────────────────────────
    /// Opt OUT of the fused GLU GEMM on non-AMD backends. DEFAULT ON (`=1` disables).
    #[arg(long, env = "PLOW_NO_GLU_FUSE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub no_glu_fuse: bool,

    /// Serve this rung's lone causal global `FlashPrefill(Fp8)` segments with the library route
    /// (`plow_fa4_hd512.aot` or `plow_fa4_hd256.aot` in the out dir; `library_attention.rs`).
    /// Per rung.
    #[arg(long, env = "PLOW_EMIT_ATTN_LIBRARY", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub attn_library: bool,

    /// Emit TMA descriptors for GEMM operands (sm_90a+).
    #[arg(long, env = "PLOW_TMA_GEMM", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub tma_gemm: bool,

    /// Route only Gemma-4 BF16 M4096/M8192 gate+up through the qualified Hopper lean object.
    #[arg(long, env = "PLOW_GEMMA4_SM90_GEMM_GLU_ROLE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub gemma4_sm90_gemm_glu_role: bool,

    /// Route only Gemma-4 W8A8 M4096/M8192 gate+up through the exact Hopper lean object.
    #[arg(long, env = "PLOW_GEMMA4_SM90_W8A8_GEMM_GLU_ROLE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub gemma4_sm90_w8a8_gemm_glu_role: bool,

    /// Route exact Gemma-4 M4096/M8192 sliding attention through the paired-GQA2 Hopper object.
    #[arg(long, env = "PLOW_GEMMA4_SM90_HD256_GQA2_ROLE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub gemma4_sm90_hd256_gqa2_role: bool,

    /// With the paired-GQA2 role, also route the appended prefill rungs above 4096 (4160, 4224).
    /// DEFAULT ON wherever that role is on (`apply_production_defaults`); `=0` rolls back.
    #[arg(long, env = "PLOW_GEMMA4_SM90_HD256_GQA2_WIDE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub gemma4_sm90_hd256_gqa2_wide: bool,

    /// Route Gemma-4 M4096/M8192 global attention through the 512-thread px4 Hopper object.
    #[arg(long, env = "PLOW_GEMMA4_SM90_HD512_PX4_BQ64_ROLE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub gemma4_sm90_hd512_px4_bq64_role: bool,

    /// Generated-kernel catalog entries to emit as role objects, comma-separated (e.g.
    /// "attn_pf_hd512"); each binds the packet ops matching its signature (`gen_kernels.rs`).
    /// `name@rows` overrides the smallest prefill rung the entry binds.
    #[arg(long = "emit-gen-kernels", env = "PLOW_EMIT_GEN_KERNELS")]
    pub gen_kernels: Option<String>,

    /// Serve-knob defaults carried in the packet's `serve.json`, `KEY=VALUE` comma-separated
    /// (a recipe's qualified `[serve.env]`); plowrt applies each unless the environment sets it.
    #[arg(long = "emit-serve-defaults", env = "PLOW_EMIT_SERVE_DEFAULTS")]
    pub serve_defaults: Option<String>,

    /// Per-rung overrides of rung-eligible knobs (`KnobSpec::per_rung`): `phase:rows:ENV=value`
    /// entries joined by `;`, e.g. `prefill:128:PLOW_NO_GLU_FUSE=0`. See [`rung`].
    #[arg(long = "emit-rung-env", env = "PLOW_EMIT_RUNG_ENV")]
    pub rung_env: Option<String>,

    /// Select the packet-declared native FP8 prefill GEMM role.
    #[arg(long, env = "PLOW_FP8_PF_GEMM_ROLE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub fp8_pf_gemm_role: bool,

    /// Isolate FP8 prefill GEMMs while retaining the broad interpreter role.
    #[arg(long, env = "PLOW_QWEN_FP8_PF_ISOLATE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub fp8_pf_isolate: bool,

    /// Select the packet-declared native HD256 prefill attention role.
    #[arg(long, env = "PLOW_ATTENTION_PF_ROLE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub attention_pf_role: bool,

    /// Isolate prefill attention while retaining the broad interpreter role.
    #[arg(long, env = "PLOW_ATTENTION_PF_ISOLATE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub attention_pf_isolate: bool,

    /// Select the isolated BF16 M1 GEMV decode role with 512 threads.
    #[arg(long, env = "PLOW_GEMV_DECODE_ROLE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub gemv_decode_role: bool,

    /// Concatenate same-input block-scaled FP8 projections along N at load (`cat/` weights, one
    /// cuBLASLt GEMM; gate|up feeds `GluPitched`). Packets need runtime contract 4.
    #[arg(long, env = "PLOW_FP8_BLOCK_CONCAT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub fp8_block_concat: bool,

    #[arg(long, env = "PLOW_QWEN_FP8_M1_TMA", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub qwen_fp8_m1_tma: bool,

    #[arg(long, env = "PLOW_QWEN_W8A8_PREFILL", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub qwen_w8a8_prefill: bool,

    /// Emit packet segments eligible for the optional runtime cuBLASLt decode route.
    #[arg(long = "emit-decode-cublaslt", env = "PLOW_EMIT_DECODE_CUBLASLT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub decode_cublaslt: bool,

    /// With `decode_cublaslt`: only decode rungs of at least this many rows take the route; the
    /// narrower rungs keep the fused interpreter program. Unset = every rung.
    #[arg(
        long = "emit-decode-cublaslt-min-rows",
        env = "PLOW_EMIT_DECODE_CUBLASLT_MIN_ROWS"
    )]
    pub decode_cublaslt_min_rows: Option<u32>,

    /// With `decode_cublaslt`: the packet carries the native block-scaled FP8 decode GEMM object,
    /// which serves the routed block-FP8 projections whose shapes it has a measured plan for.
    #[arg(long = "emit-decode-fp8-block", env = "PLOW_EMIT_DECODE_FP8_BLOCK", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub decode_fp8_block: bool,

    /// With `decode_cublaslt`: the routed rungs' lm_head is a library segment too.
    #[arg(long = "emit-decode-cublaslt-head", env = "PLOW_EMIT_DECODE_CUBLASLT_HEAD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub decode_cublaslt_head: bool,

    /// Emit measured SM90 BF16 or Gemma-4 W8A8 prefill projections as cuBLASLt segments.
    #[arg(long = "emit-prefill-cublaslt", env = "PLOW_EMIT_PREFILL_CUBLASLT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub prefill_cublaslt: bool,

    /// Compile the SM90 wide decode object with the 64-row W8A16 tensor-core arm.
    #[arg(long = "fp8-decode-tc64", env = "PLOW_FP8_DECODE_TC64", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub fp8_decode_tc64: bool,

    /// Isolate each layer's grouped MoE prefill GLU + DOWN pair as a packet-declared library
    /// segment, which the CUDA runtime serves with cuBLASLt grouped matmuls under
    /// `PLOW_MOE_PF_LT`. A runtime that leaves that knob unset runs the packet unchanged.
    #[arg(long = "emit-moe-pf-lt", env = "PLOW_EMIT_MOE_PF_LT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_pf_lt: bool,

    /// With `PLOW_EMIT_MOE_PF_LT` on a W8A8 packet: the layer's expert-input norm, router, align
    /// and activation quant join the `MOE_PREFILL_CUBLASLT` segment (they are ordered after the
    /// dense MLP's post-norm), so the CUDA route runs them as light launches instead of the
    /// cooperative interpreter. A runtime without the route runs the segment in the interpreter.
    #[arg(long = "emit-moe-pf-lt-route", env = "PLOW_EMIT_MOE_PF_LT_ROUTE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_pf_lt_route: bool,

    /// Isolate each layer's fused expert GLU + DOWN pair on every decode rung that runs the
    /// grouped-MoE arm (`PLOW_GEMMA_MOE_DEC_GROUP`) as a packet-declared library segment, which
    /// the CUDA runtime serves with cuBLASLt grouped matmuls under `PLOW_MOE_DEC_LT`. A runtime
    /// that leaves that knob unset runs the packet unchanged.
    #[arg(long = "emit-moe-dec-lt", env = "PLOW_EMIT_MOE_DEC_LT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub moe_dec_lt: bool,

    /// Emit qualified Gemma-31B gfx942 BF16 o/down projections as pinned assembly segments.
    #[arg(long = "emit-gemma-gemm-lt", env = "PLOW_GEMMA_GEMM_LT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub gemma_gemm_lt: bool,

    #[arg(
        long = "emit-decode-native-tc",
        env = "PLOW_EMIT_DECODE_NATIVE_TC",
        default_value_t = false
    )]
    pub decode_native_tc: bool,

    #[arg(long, env = "PLOW_QWEN_FUSE_AB", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub qwen_fuse_ab: bool,

    #[arg(long, env = "PLOW_QWEN_FUSE_MLP", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub qwen_fuse_mlp: bool,

    #[arg(long, env = "PLOW_QWEN_FOLD_NORM", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub qwen_fold_norm: bool,

    #[arg(long, env = "PLOW_QWEN_FOLD_MAX")]
    pub qwen_fold_max: Option<u32>,

    #[arg(long, env = "PLOW_QWEN_PROJECTION_DAG", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub qwen_projection_dag: bool,

    #[arg(long, env = "PLOW_QWEN_SHARE_QUANT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub qwen_share_quant: bool,

    #[arg(long, env = "PLOW_QWEN_AB_BLOCKS")]
    pub qwen_ab_blocks: Option<u32>,
    /// Blocks of the frame-depth programs' grid-wide ops (default all).
    #[arg(long, env = "PLOW_EMIT_DEPTH_UNITS")]
    pub depth_units: Option<u32>,

    #[arg(long, env = "PLOW_QWEN_GDN_ISOLATE")]
    pub qwen_gdn_isolate: Option<u32>,

    #[arg(long, env = "PLOW_QWEN_KV_INTERLEAVE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub qwen_kv_interleave: bool,

    #[arg(long, env = "PLOW_QWEN_PREFILL")]
    pub qwen_prefill: Option<String>,

    /// Fuse the prefill norm pair on Gemma-4 even off the gemv family.
    #[arg(long, env = "PLOW_PF_GFUSE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub pf_gfuse: bool,

    /// Force single-segment emit for buckets at or below this T.
    #[arg(long, env = "PLOW_UNISEG_MAX_T")]
    pub uniseg_max_t: Option<u32>,

    /// Heterogeneous prefill row split on a unified-memory SoC: `ane=<pct>[,cpu=<pct>]` of every
    /// prefill bucket's rows go to the Neural Engine / CPU lanes (see `hetero.rs`).
    #[arg(long, env = "PLOW_ROW_SPLIT")]
    pub row_split: Option<String>,

    /// Emit an experimental channel-MLP sidecar for this many ANE channels.
    /// Runtime offload additionally requires PLOW_ANE_MLP=1 and ANE placement verification.
    #[arg(long, env = "PLOW_ANE_MLP_CHANNELS")]
    pub ane_mlp_channels: Option<u32>,

    /// Narrow GLM dispatch to the workgroups that own work. DEFAULT ON (`=0` for the
    /// A/B control arm); the emitted arithmetic is unchanged either way.
    #[arg(long, env = "PLOW_GLM_WGFIT", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub glm_wgfit: bool,

    // ──────────────────────────────────────────────────────────────────────────
    // Tuning / diagnostics
    // ──────────────────────────────────────────────────────────────────────────
    /// Tuning database root directory.
    #[arg(long, env = "PLOW_TUNEDB")]
    pub tunedb: Option<String>,

    /// Allow the gfx950 128x384x64 `GemmWide` body on a dense BF16 GEMM. The shape is derived,
    /// not configured: the tile is taken only at the ladder-cap chunk where the exact MxNxK has
    /// a qualified TuneDB measurement naming it the winner and its grid fills every CU. Default
    /// on; `=0` is the rollback to the 128x256x64 body everywhere.
    #[arg(long, env = "PLOW_GEMM_WIDE_C8", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub gemm_wide_c8: bool,

    /// Occupancy floor for the emit-time dispatch audit, in percent. A matmul that fills
    /// less of its own CU set than this is named at emit. Default
    /// `dispatch_audit::DEFAULT_OCCUPANCY_FLOOR_PCT`.
    #[arg(long, env = "PLOW_AUDIT_OCC_FLOOR")]
    pub audit_occ_floor: Option<u32>,

    /// Ceiling on the fraction of GEMV row work a compiled `GV_MM_MAX` may spend on dead
    /// rows, in percent. Default `dispatch_audit::DEFAULT_GEMV_WASTE_MAX_PCT`.
    #[arg(long, env = "PLOW_AUDIT_GEMV_WASTE_MAX")]
    pub audit_gemv_waste_max: Option<u32>,

    /// Refuse to emit when the dispatch audit finds anything, instead of warning.
    ///
    /// Default off, and deliberately: the audit reports a PERFORMANCE shortfall, never a
    /// wrong answer, so refusing by default would block correct blobs on a threshold that is
    /// a judgement call. `=1` is for the build that has already been tuned and must not
    /// regress — CI, or a campaign re-emitting a configuration it measured.
    #[arg(long, env = "PLOW_AUDIT_STRICT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub audit_strict: bool,

    // ──────────────────────────────────────────────────────────────────────────
    // Diagnostic / never-ship (hidden from --help)
    // ──────────────────────────────────────────────────────────────────────────
    /// Print a TUNEDUMP census line per resolved GEMV shape (tuning-harness diagnostic).
    #[arg(long, env = "PLOW_TUNE_DUMP", hide = true, default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub tune_dump: bool,

    /// Emit a model known to fail coverage checks (diagnostic only).
    #[arg(long, env = "PLOW_SKIP_COVERAGE", hide = true, default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub skip_coverage: bool,

    /// K3 bisection instrument (diagnostic only).
    #[arg(long, env = "PLOW_K3_ABLATE", hide = true)]
    pub k3_ablate: Option<String>,
}

impl EmitConfig {
    /// Return the first valid shape-keyed workgroup cap for `(N,K)`.
    pub fn gemv_wg_for(&self, n: u32, k: u32) -> Option<u32> {
        self.gemv_wg_tuning
            .as_deref()?
            .split(',')
            .find_map(|entry| {
                let (shape, cap) = entry.split_once('=')?;
                let (sn, sk) = shape.split_once('x').or_else(|| shape.split_once('X'))?;
                let sn = sn.trim().parse::<u32>().ok()?;
                let sk = sk.trim().parse::<u32>().ok()?;
                let cap = cap.trim().parse::<u32>().ok()?.max(1);
                (sn == n && sk == k).then_some(cap)
            })
    }

    /// Construct an EmitConfig by reading environment variables (legacy path).
    /// Mirrors what clap's `env` attribute does: each field reads its `PLOW_*` var.
    pub fn from_env() -> EmitConfig {
        let env_bool = |k: &str| std::env::var(k).ok().as_deref() == Some("1");
        let env_bool_opt = |k: &str| std::env::var(k).ok().map(|v| v == "1");
        let env_u32 = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<u32>().ok());
        let env_str = |k: &str| std::env::var(k).ok().filter(|s| !s.is_empty());
        // DEFAULT-ON knobs: the call sites these replaced tested `!= Some("0")`, which is
        // not the negation of `env_bool` — unset enables, and so does any value but "0".
        let env_opt_out = |k: &str| std::env::var(k).ok().as_deref() != Some("0");
        let env_bool_default_true = |k: &str| {
            !matches!(
                std::env::var(k).ok().as_deref(),
                Some("0") | Some("false") | Some("False") | Some("FALSE")
            )
        };
        EmitConfig {
            fp8: env_bool("PLOW_FP8"),
            w8a8: env_bool("PLOW_W8A8"),
            w8a16: env_bool("PLOW_W8A16"),
            mxfp4: env_bool("PLOW_MXFP4"),
            affine_q4: env_bool("PLOW_AFFINE_Q4"),
            fp8_kv: env_bool("PLOW_FP8_KV") || env_bool("PLOW_KV_FP8"),
            fp8_kv_full: env_bool("PLOW_FP8_KV_FULL"),
            fp8_head: env_bool("PLOW_FP8_HEAD"),
            mx4_head: env_str("PLOW_MX4_HEAD"),
            mx4_prefill: env_str("PLOW_MX4_PREFILL"),
            uniseg: env_bool("PLOW_UNISEG"),
            seg_pure_gemm: env_str("PLOW_SEG_PURE_GEMM"),
            seg_fa512: env_str("PLOW_SEG_FA512"),
            seg_fa256_gqa2: env_bool_opt("PLOW_SEG_FA256_GQA2"),
            emit_packed_prefill: env_bool_opt("PLOW_EMIT_PACKED_PREFILL"),
            packed_prefill_default: false,
            packed_prefill_fp8kv_default: false,
            // The legacy no-config entry remains opt-in. `plowc` supplies the clap default-on
            // value; direct legacy callers must name the feature explicitly.
            decode_mla_segments: env_bool("PLOW_SEG_DECODE_MLA"),
            decode_grouped_moe_segments: env_bool_opt("PLOW_SEG_DECODE_GROUPED_MOE"),
            decode_batch: env_u32("PLOW_DECODE_BATCH").unwrap_or(1),
            decode_ladder: env_str("PLOW_DECODE_BATCH_LADDER"),
            decode_ladder_default: false,
            max_chunk: env_u32("PLOW_MAX_CHUNK"),
            max_request_chunk: env_u32("PLOW_MAX_REQUEST_CHUNK"),
            asr_packed_max_chunks: env_u32("PLOW_ASR_PACKED_MAX_CHUNKS"),
            asr_dense_continuous: env_bool("PLOW_ASR_DENSE_CONTINUOUS"),
            asr_conv_bf16: env_bool("PLOW_ASR_CONV_BF16"),
            asr_audio_ada_fp8: env_bool("PLOW_ASR_AUDIO_ADA_FP8"),
            asr_feature_frames: env_str("PLOW_ASR_FEATURE_FRAMES"),
            asr_ada_precision: env_str("PLOW_ASR_ADA_PRECISION"),
            asr_hf_dir: env_str("PLOW_ASR_HF_DIR").map(std::path::PathBuf::from),
            asr_joint_batch: env_u32("PLOW_ASR_JOINT_BATCH"),
            asr_prompt: env_str("PLOW_ASR_PROMPT"),
            asr_trailing_frames: env_u32("PLOW_ASR_TRAILING_FRAMES"),
            asr_stream_rows: env_u32("PLOW_ASR_STREAM_ROWS"),
            asr_decode_batch: env_u32("PLOW_ASR_DECODE_BATCH"),
            asr_stream_slots: env_u32("PLOW_ASR_STREAM_SLOTS"),
            asr_stream_batch: env_u32("PLOW_ASR_STREAM_BATCH"),
            asr_upload_rows: env_u32("PLOW_ASR_UPLOAD_ROWS"),
            asr_upload_batch: env_u32("PLOW_ASR_UPLOAD_BATCH"),
            multimodal: env_bool("PLOW_EMIT_MULTIMODAL"),
            mm_slab_rows: env_u32("PLOW_EMIT_MM_SLAB_ROWS"),
            mm_vision_ladder: env_str("PLOW_EMIT_MM_VISION_LADDER"),
            mm_audio_ladder: env_str("PLOW_EMIT_MM_AUDIO_LADDER"),
            stage_rows: env_u32("PLOW_STAGE_ROWS"),
            kv_ring_align: env_u32("PLOW_KV_RING_ALIGN"),
            sliding_prefill_scratch: env_bool("PLOW_SLIDING_PREFILL_SCRATCH"),
            gemv_split: env_u32("PLOW_GEMV_SPLIT").unwrap_or(1),
            decode_tiled: env_bool("PLOW_DECODE_TILED"),
            l2_place_prefill: env_bool_opt("PLOW_L2_PLACE_PREFILL").unwrap_or(true),
            fuse_argmax: env_bool("PLOW_FUSE_ARGMAX"),
            sliding_ns_cap: env_bool("PLOW_SLIDING_NS_CAP"),
            sliding_ns_grid: env_bool("PLOW_SLIDING_NS_GRID"),
            no_fuse_qkv: env_bool("PLOW_NO_FUSE_QKV"),
            fuse_qkv_fp8: env_bool("PLOW_FUSE_QKV_FP8"),
            no_fuse_nrn: env_bool("PLOW_NO_FUSE_NRN"),
            residual_f32: env_bool("PLOW_RESIDUAL_F32"),
            tp_partial_f32: env_bool("PLOW_TP_PARTIAL_F32"),
            fuse_hnr: env_bool("PLOW_FUSE_HNR"),
            fuse_merge: env_bool("PLOW_FUSE_MERGE"),
            nv_fa_fold_wide: env_bool_default_true("PLOW_NV_FA_FOLD_WIDE"),
            nv_fa_fold: env_bool("PLOW_NV_FA_FOLD"),
            nv_moe_combine_fold: env_bool("PLOW_NV_MOE_COMBINE_FOLD"),
            nv_moe_router_fold: env_bool("PLOW_NV_MOE_ROUTER_FOLD"),
            nv_dense_tune: env_bool("PLOW_NV_DENSE_TUNE"),
            nv_gemv_rem_split: env_bool("PLOW_NV_GEMV_REM_SPLIT"),
            packed_prefill_small_hd: env_bool("PLOW_EMIT_PACKED_PREFILL_SMALL_HD"),
            s3gen_attn_h16: env_bool("PLOW_EMIT_S3GEN_ATTN_H16"),
            s3gen_split_a: env_bool("PLOW_EMIT_S3GEN_SPLIT_A"),
            snac_split_bf16: env_bool("PLOW_EMIT_SNAC_SPLIT_BF16"),
            codec_wgmma_ragged: env_bool("PLOW_EMIT_CODEC_WGMMA_RAGGED"),
            codec_dec_in_wgmma: env_bool("PLOW_EMIT_CODEC_DEC_IN_WGMMA"),
            codec_conv_bf16: env_bool("PLOW_EMIT_CODEC_CONV_BF16"),
            codec_bf16_1p: env_bool("PLOW_EMIT_CODEC_BF16_1P"),
            codec_conv_object: env_u32("PLOW_EMIT_CODEC_CONV_OBJECT"),
            codec_conv_arms: env_str("PLOW_EMIT_CODEC_CONV_ARMS").map(std::path::PathBuf::from),
            codec_conv_classes: env_str("PLOW_EMIT_CODEC_CONV_CLASSES")
                .map(std::path::PathBuf::from),
            fish_codec_max_rows: env_u32("PLOW_EMIT_FISH_CODEC_MAX_ROWS"),
            codec_step_capacities: env_str("PLOW_EMIT_CODEC_STEP_CAPACITIES"),
            codec_ring_kv: env_bool("PLOW_CODEC_RING_KV"),
            nv_fa_mma_hd128: env_bool("PLOW_NV_FA_MMA_HD128"),
            nv_gemv_k8_b1: env_bool("PLOW_NV_GEMV_K8_B1"),
            nv_fa_rg_wide: env_bool("PLOW_NV_FA_RG_WIDE"),
            nv_fa_rg_u: env_u32("PLOW_NV_FA_RG_U"),
            nv_fa_rgt: env_bool("PLOW_NV_FA_RGT"),
            nv_fa_split_prefill: env_bool_default_true("PLOW_NV_FA_SPLIT_PREFILL"),
            fuse_kv_hnr: env_bool("PLOW_FUSE_KV_HNR"),
            span_verify: env_bool("PLOW_EMIT_SPAN_VERIFY"),
            emit_spec: env_bool("PLOW_EMIT_SPEC"),
            spec_draft_dir: env_str("PLOW_SPEC_DRAFT_DIR"),
            spec_draft_fp8: env_str("PLOW_SPEC_DRAFT_FP8"),
            spec_kmax: env_u32("PLOW_SPEC_KMAX"),
            spec_rows: env_str("PLOW_SPEC_ROWS"),
            spec_shard_sha256: env_str("PLOW_SPEC_SHARD_SHA256"),
            spec_kind: env_str("PLOW_SPEC_KIND"),
            decode_norm_fold: env_bool("PLOW_DECODE_NORM_FOLD"),
            decode_hnr_fold: env_u32("PLOW_DECODE_HNR_FOLD"),
            depth_fuse: env_u32("PLOW_DEPTH_FUSE"),
            depth_rows: env_str("PLOW_DEPTH_ROWS"),
            depth_attn_fold: env_bool("PLOW_DEPTH_ATTN_FOLD"),
            depth_fp8: env_bool("PLOW_DEPTH_FP8"),
            decode_gemv_xk: env_u32("PLOW_DECODE_GEMV_XK"),
            decode_gemv_xk_qkv: env_bool("PLOW_DECODE_GEMV_XK_QKV"),
            decode_gemv_w_cs: env_bool("PLOW_DECODE_GEMV_W_CS"),
            fa_gf_full: env_u32("PLOW_FA_GF_FULL"),
            fa_gf_64: env_u32("PLOW_FA_GF_64"),
            attention_decode_balance_gf: env_u32("PLOW_ATTENTION_DECODE_BALANCE_GF"),
            fa_gf_light512: env_u32("PLOW_FA_GF_LIGHT512"),
            fa_mmaqk: env_u32("PLOW_FA_MMAQK"),
            tts_profile: env_str("PLOW_TTS_PROFILE"),
            tts_codec: env_str("PLOW_TTS_CODEC_DIR").map(std::path::PathBuf::from),
            tts_vocoder: env_str("PLOW_TTS_VOCODER_DIR").map(std::path::PathBuf::from),
            ns_mul: env_u32("PLOW_NS_MUL"),
            ns_abs: env_u32("PLOW_NS_ABS"),
            ns_full_abs: env_u32("PLOW_NS_FULL_ABS"),
            pf_ladder: env_str("PLOW_PF_LADDER"),
            pf_ladder_append: env_str("PLOW_PF_LADDER_APPEND"),
            pf_gemv_head: env_str("PLOW_PF_GEMV_HEAD"),
            block_packets: env_bool_default_true("PLOW_BLOCK_PACKETS"),
            pf_modular: env_bool_default_true("PLOW_PF_MODULAR"),
            xr_cus: env_u32("PLOW_XR_CUS"),
            glm_pf_small_cus: env_str("PLOW_GLM_PF_SMALL_CUS"),
            xr_dec_cus: env_u32("PLOW_XR_DEC_CUS"),
            xr2_gather: env_opt_out("PLOW_XR2_GATHER"),
            moe_prefill: env_str("PLOW_MOE_PREFILL"),
            gemma_moe_router_fused: env_bool("PLOW_GEMMA_MOE_ROUTER_FUSED"),
            gemma_moe_router_blocks: env_u32("PLOW_GEMMA_MOE_ROUTER_BLOCKS"),
            gemma_moe_dec_group: env_u32("PLOW_GEMMA_MOE_DEC_GROUP"),
            gemma_moe_tail_fuse: env_bool("PLOW_GEMMA_MOE_TAIL_FUSE"),
            gemma_moe_gq_hoist: env_bool("PLOW_GEMMA_MOE_GQ_HOIST"),
            k3_full: env_bool_default_true("K3_FULL"),
            k3_fuse_a: env_bool("PLOW_K3_FUSE_A"),
            mla_ns: env_u32("PLOW_MLA_NS"),
            muse_decode_ns: env_u32("PLOW_MUSE_DECODE_NS"),
            muse_latent_tp: env_bool_default_true("PLOW_MUSE_LATENT_TP"),
            muse_qkvg: env_bool("PLOW_MUSE_QKVG"),
            muse_ngn: env_bool("PLOW_MUSE_NGN"),
            mla_gather_split: env_u32("PLOW_MLA_GATHER_SPLIT").unwrap_or(2),
            dsv41_xr_band: env_u32("PLOW_DSV41_XR_BAND").unwrap_or(1),
            dsv41_xr_band_cus: env_u32("PLOW_DSV41_XR_BAND_CUS"),
            dsv41_seq_par: env_bool("PLOW_DSV41_SEQ_PAR"),
            k3_prefill: env_str("K3_PREFILL"),
            glm_dsa: env_str("PLOW_GLM_DSA"),
            glm_gf: env_u32("PLOW_GLM_GF"),
            glm_shard_head: env_bool("GLM_SHARD_HEAD"),
            glm_mla_ns_rows: env_bool_default_true("PLOW_GLM_MLA_NS_ROWS"),
            glm_moe_coresident: env_u32("GLM_MOE_CORESIDENT"),
            glm_shared_cus: env_u32("GLM_SHARED_CUS"),
            glm_spine_cus: env_str("GLM_SPINE_CUS"),
            glm_linear_fp8: env_bool("GLM_LINEAR_FP8"),
            glm_oproj_w8a8: env_bool("PLOW_GLM_OPROJ_W8A8"),
            glm_qkva_w8a8: env_bool("PLOW_GLM_QKVA_W8A8"),
            glm_mla_w8a8: env_bool("PLOW_GLM_MLA_W8A8"),
            kda_pf_group_gemm: env_bool("PLOW_KDA_PF_GROUP_GEMM"),
            glm_pf_qkva_group: env_bool("PLOW_GLM_PF_QKVA_GROUP"),
            pf_gemm_route_all: env_bool("PLOW_PF_GEMM_ROUTE_ALL"),
            glm_mla_mha: env_bool("PLOW_GLM_MLA_MHA"),
            glm_decode_shared_fold: env_bool("PLOW_GLM_DECODE_SHARED_FOLD"),
            glm_norm_q128: env_bool("PLOW_GLM_NORM_Q128"),
            glm_quant_narrow: env_bool("PLOW_GLM_QUANT_NARROW"),
            glm_indexer_wq_w8a8: env_bool("PLOW_GLM_INDEXER_WQ_W8A8"),
            glm_indexer_fp8: env_bool("PLOW_GLM_INDEXER_FP8"),
            glm_mla_bf16_ps: env_bool("PLOW_GLM_MLA_BF16_PS"),
            glm_rope_bf16: env_bool("PLOW_GLM_ROPE_BF16"),
            glm_mla_strided_wv: env_bool("PLOW_GLM_MLA_STRIDED_WV"),
            glm_shared_w8a8: env_bool("PLOW_GLM_SHARED_W8A8"),
            glm_routed_w8a8: env_bool("PLOW_GLM_ROUTED_W8A8"),
            glm_shared_glu_split: env_bool("GLM_SHARED_GLU_SPLIT"),
            layers: Some(env_str("PLOW_LAYERS").unwrap_or_else(|| {
                // Legacy synthesis: GLM_FULL=1 → "all" (with GLM_NLAYERS cap),
                // GLM_LAYER=L → "single:L", else "default" (GLM's single-layer validation
                // gate; every other family treats it as "all").
                if std::env::var("GLM_FULL").ok().as_deref() == Some("1") {
                    match std::env::var("GLM_NLAYERS")
                        .ok()
                        .and_then(|s| s.parse::<u32>().ok())
                    {
                        Some(n) => n.to_string(),
                        None => "all".into(),
                    }
                } else if let Some(l) = std::env::var("GLM_LAYER")
                    .ok()
                    .and_then(|s| s.parse::<u32>().ok())
                {
                    format!("single:{l}")
                } else {
                    "default".into()
                }
            })),
            legacy_k3_layers: env_str("PLOW_K3_LAYERS"),
            mla_prefill: env_str("PLOW_MLA_PREFILL"),
            glm_ep: env_bool("GLM_EP"),
            glm_group: env_bool("GLM_GROUP"),
            glm_fuse_b1: env_bool("PLOW_GLM_FUSE_B1"),
            glm_fuse_rope: env_bool("PLOW_GLM_FUSE_ROPE"),
            glm_fuse_seam: env_bool("PLOW_GLM_FUSE_SEAM"),
            glm_fuse_qnorm: env_bool("PLOW_GLM_FUSE_QNORM"),
            glm_fuse_post: env_bool("PLOW_GLM_FUSE_POST"),
            glm_moe_native_align: env_bool("PLOW_GLM_MOE_NATIVE_ALIGN"),
            glm_fuse_seam_rn: env_bool("PLOW_GLM_FUSE_SEAM_RN"),
            emit_rewrite: env_opt_out("PLOW_EMIT_REWRITE"),
            tune_ignore_digest: env_opt_out("PLOW_TUNE_IGNORE_DIGEST"),
            k3_fuse_ngemv: env_str("PLOW_K3_FUSE_NGEMV"),
            k3_kda_conv_step_db: env_bool("PLOW_K3_KDA_CONV_STEP_DB"),
            kda_decode_fused: env_bool("PLOW_KDA_DECODE_FUSED"),
            kda_decode_wide: env_opt_out("PLOW_KDA_DECODE_WIDE"),
            mla_materialized_prefill: env_bool("PLOW_MLA_MATERIALIZED_PREFILL"),
            kda_chunk: env_bool_opt("PLOW_KDA_CHUNK"),
            kda_chunk_qpre: env_opt_out("PLOW_KDA_CHUNK_QPRE"),
            kda_intra_wave_items: env_opt_out("PLOW_KDA_INTRA_WAVE_ITEMS"),
            kda_carry_regstate: env_opt_out("PLOW_KDA_CARRY_REGSTATE"),
            kda_key_factor: env_opt_out("PLOW_KDA_KEY_FACTOR"),
            kda_wu_lean: env_opt_out("PLOW_KDA_WU_LEAN"),
            kda_carry_keyfeed: env_opt_out("PLOW_KDA_CARRY_KEYFEED"),
            k3_shard_head: env_bool("PLOW_K3_SHARD_HEAD"),
            gemv_mm: env_u32("PLOW_GEMV_MM"),
            gemv_walk: env_bool("PLOW_GEMV_WALK"),
            dec_stage_halves: env_u32("PLOW_DEC_STAGE_HALVES"),
            fuse_residual_input: env_opt_out("PLOW_FUSE_RESIDUAL_INPUT"),
            k3_fuse_arnorm: env_opt_out("PLOW_K3_FUSE_ARNORM"),
            // GLM-5.2 / gfx942 campaign knobs. `env_opt_out` is NOT `!env_bool`: the
            // original call sites tested `!= Some("0")`, so any value other than "0"
            // (including an empty string) enables. Preserved verbatim.
            qnorm_fuse: env_bool("PLOW_QNORM_FUSE"),
            glu_quant_fuse: env_bool("PLOW_GLU_QUANT_FUSE"),
            fuse_quant: env_opt_out("PLOW_FUSE_QUANT"),
            gemv_wg: env_u32("PLOW_GEMV_WG"),
            gemv_wg_tuning: env_str("PLOW_GEMV_WG_TUNING"),
            glm_dsa_pf: env_bool_default_true("PLOW_GLM_DSA_PF"),
            glm_dsa_pf_b8: env_bool("PLOW_GLM_DSA_PF_B8"),
            glm_dsa_kprep: env_bool("PLOW_GLM_DSA_KPREP"),
            glm_dsa_kw_dual: env_bool("PLOW_GLM_DSA_KW_DUAL"),
            glm_dsa_fuse: env_bool("PLOW_GLM_DSA_FUSE"),
            glm_dsa_sel_union: env_bool("PLOW_GLM_DSA_SEL_UNION"),
            glm_dsa_pf_shard: env_bool("PLOW_GLM_DSA_PF_SHARD"),
            glm_dsa_pf_a2a: env_bool("PLOW_GLM_DSA_PF_A2A"),
            glm_production_defaults: false,
            glm_fp8_kv: env_bool_opt("PLOW_GLM_FP8_KV"),
            glm_moe_aiter: env_bool_opt("PLOW_GLM_MOE_AITER"),
            glm_moe_flat_decode: env_bool("PLOW_GLM_MOE_FLAT_DECODE"),
            glm_mla_dec_aiter: env_bool("PLOW_GLM_MLA_DEC_AITER"),
            glm_decode_dense_exact: env_bool("PLOW_GLM_DECODE_DENSE_EXACT"),
            glm_moe_resident: env_bool_opt("PLOW_GLM_MOE_RESIDENT"),
            glm_moe_shared_fold: env_bool("PLOW_GLM_MOE_SHARED_FOLD"),
            token_batch_tp: env_bool("PLOW_TOKEN_BATCH_TP"),
            packed_sparse_pf: env_bool("PLOW_PACKED_SPARSE_PF"),
            glm_index_tp: env_bool_opt("PLOW_GLM_INDEX_TP"),
            glm_select_local: env_bool_opt("PLOW_GLM_SELECT_LOCAL"),
            glm_select_split: env_u32("PLOW_GLM_SELECT_SPLIT"),
            glm_decode_norm_rows: env_bool_opt("PLOW_GLM_DECODE_NORM_ROWS"),
            glm_gemm_lt: env_bool_opt("PLOW_GLM_GEMM_LT"),
            glm_gemm_lt_decode: env_bool_opt("PLOW_GLM_GEMM_LT_DECODE"),
            glm_gemm_lt_decode_ext: env_bool_opt("PLOW_GLM_GEMM_LT_DECODE_EXT"),
            glm_decode_gemm_rows: env_u32("PLOW_GLM_DECODE_GEMM_ROWS"),
            glm_fold_lt: env_bool_opt("PLOW_GLM_FOLD_LT"),
            glm_gemm_blk: env_str("PLOW_GLM_GEMM_BLK"),
            glm_gemm_lt_pf_ext: env_str("PLOW_GLM_GEMM_LT_PF_EXT"),
            glm53_gemm_lt: env_str("PLOW_GLM53_GEMM_LT"),
            glm53_gemm_lt_min_rows: env_u32("PLOW_GLM53_GEMM_LT_MIN_ROWS").unwrap_or(2048),
            glm53_gemm_lt_max_rows: env_u32("PLOW_GLM53_GEMM_LT_MAX_ROWS").unwrap_or(8192),
            glm53_gemm_lt_dec: env_str("PLOW_GLM53_GEMM_LT_DEC"),
            glm53_gemm_lt_dec_rungs: env_str("PLOW_GLM53_GEMM_LT_DEC_RUNGS")
                .unwrap_or_else(|| "32,128".into()),
            glm_gemv_wg: env_u32("PLOW_GLM_GEMV_WG"),
            glm_ofold: env_bool("PLOW_GLM_OFOLD"),
            glm_hc_norm_fold: env_bool("PLOW_GLM_HC_NORM_FOLD"),
            glm_hc_post_fold: env_bool("PLOW_GLM_HC_POST_FOLD"),
            glm_hc_pre_tail: env_bool("PLOW_GLM_HC_PRE_TAIL"),
            glm53_sp_router: env_bool("PLOW_GLM53_SP_ROUTER"),
            glm53_sp_kda_norm: env_bool("PLOW_GLM53_SP_KDA_NORM"),
            glm53_packed_lean_kda: env_bool("PLOW_GLM53_PACKED_LEAN_KDA"),
            glm53_l2_place: env_bool("PLOW_GLM53_L2_PLACE"),
            glm53_mla_hpack_rows: env_u32("PLOW_GLM53_MLA_HPACK_ROWS"),
            glm53_pf_hc_aiter: env_bool("PLOW_GLM53_PF_HC_AITER"),
            glm53_mla_seg_kvw: env_bool("PLOW_GLM53_MLA_SEG_KVW"),
            glm53_mla_hpack_gather: env_u32("PLOW_GLM53_MLA_HPACK_GATHER"),
            glm_hc_mix_split: env_u32("PLOW_GLM_HC_MIX_SPLIT"),
            glm_hc_fuse_dec: env_bool("PLOW_GLM_HC_FUSE_DEC"),
            glm_kda_proj_group: env_bool("PLOW_GLM_KDA_PROJ_GROUP"),
            glm_hc_fuse_r1: env_bool("PLOW_GLM_HC_FUSE_R1"),
            glm_hc_mix_raw: env_bool("PLOW_GLM_HC_MIX_RAW"),
            glm_router_raw: env_bool("PLOW_GLM_ROUTER_RAW"),
            glm_router_signal: env_bool("PLOW_GLM_ROUTER_SIGNAL"),
            glm_shared_glu_down: env_bool("PLOW_GLM_SHARED_GLU_DOWN"),
            glm_xr_combine: env_bool("PLOW_GLM_XR_COMBINE"),
            glm_kda_lt_order: env_bool("PLOW_GLM_KDA_LT_ORDER"),
            glm_hc_aiter: env_bool("PLOW_GLM_HC_AITER"),
            glm_hc_fold_mla: env_bool("PLOW_GLM_HC_FOLD_MLA"),
            glm_hc_aiter_min_rows: env_u32("PLOW_GLM_HC_AITER_MIN_ROWS"),
            kda_decode_wide_min_rows: env_u32("PLOW_KDA_DECODE_WIDE_MIN_ROWS"),
            glm_kda_proj_group_s: env_u32("PLOW_GLM_KDA_PROJ_GROUP_S"),
            glm_kda_qkvg_r1: env_bool("PLOW_GLM_KDA_QKVG_R1"),
            glm_hc_fuse_variant: env_u32("PLOW_GLM_HC_FUSE_VARIANT"),
            kda_decode_fused_min_rows: env_u32("PLOW_KDA_DECODE_FUSED_MIN_ROWS"),
            glm_dec_splitk: env_u32("PLOW_GLM_DEC_SPLITK"),
            glm_dec_splitk_max_rows: env_u32("PLOW_GLM_DEC_SPLITK_MAX_ROWS"),
            glm_dec_splitk_2p: env_bool("PLOW_GLM_DEC_SPLITK_2P"),
            glm_xr_hcpost: env_bool("PLOW_GLM_XR_HCPOST"),
            glm_decode_glu_rows: env_bool("PLOW_GLM_DECODE_GLU_ROWS"),
            glm_pf_ns: env_u32("PLOW_GLM_PF_NS"),
            glm_router_overlap: env_u32("PLOW_GLM_ROUTER_OVERLAP"),
            glm_dsa_pf_span: env_u32("PLOW_GLM_DSA_PF_SPAN").unwrap_or(1),
            glm_dsa_pf_dexact: env_u32("PLOW_GLM_DSA_PF_DEXACT"),
            dense_pf_ns: env_u32("PLOW_DENSE_PF_NS"),
            dense_pf_ns_min: env_u32("PLOW_DENSE_PF_NS_MIN"),
            glm_pf_wide: env_opt_out("PLOW_GLM_PF_WIDE"),
            glm_place_pf: env_opt_out("PLOW_GLM_PLACE_PF"),
            glm_moe_stage1_native: env_bool("PLOW_GLM_MOE_STAGE1_NATIVE"),
            glm_xr_band: env_u32("PLOW_GLM_XR_BAND"),
            glm_xr_band_cus: env_u32("PLOW_GLM_XR_BAND_CUS"),
            attnres_decode_mwg: env_u32("PLOW_ATTNRES_DECODE_MWG"),
            glm_xr_res: env_bool("PLOW_GLM_XR_RES"),
            glm_seq_par: env_bool_opt("PLOW_GLM_SEQ_PAR"),
            glm_seq_par_proj: env_bool_opt("PLOW_GLM_SEQ_PAR_PROJ"),
            glm_rowsplit_attn: env_bool_opt("PLOW_GLM_ROWSPLIT_ATTN"),
            dcp: env_u32("PLOW_DCP"),
            dcp_page: env_u32("PLOW_DCP_PAGE"),
            glm_rowband_attn: env_bool_opt("PLOW_GLM_ROWBAND_ATTN"),
            glm_decode_glue_cus: env_bool("PLOW_GLM_DECODE_GLUE_CUS"),
            glm_decode_gemm_group: env_bool_opt("PLOW_GLM_DECODE_GEMM_GROUP"),
            glm_fuse_xrn: env_bool("GLM_FUSE_XRN"),
            xr_combine_fold: env_opt_out("PLOW_XR_COMBINE_FOLD"),
            kda_fb_fold: env_bool("PLOW_KDA_FB_FOLD"),
            kda_decode_fused_arm: env_bool("PLOW_KDA_DECODE_FUSED_ARM"),
            gemv_prefetch: env_bool("PLOW_GEMV_PREFETCH"),
            nv_gemv_pf_ops: env_u32("PLOW_NV_GEMV_PF_OPS"),
            nv_gemv_k8_ops: env_u32("PLOW_NV_GEMV_K8_OPS"),
            moe_stage2_lean: env_opt_out("PLOW_MOE_STAGE2_LEAN"),
            moe_align_par: env_opt_out("PLOW_MOE_ALIGN_PAR"),
            dsv41_ops: std::env::var("PLOW_DSV41_OPS")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok()),
            glm_moe_shared_seed: env_bool("PLOW_GLM_MOE_SHARED_SEED"),
            seq_par_seams: env_opt_out("PLOW_SEQ_PAR_SEAMS"),
            moe_prefill_ep: env_bool("PLOW_MOE_PREFILL_EP"),
            moe_stage1_lean: env_opt_out("PLOW_MOE_STAGE1_LEAN"),
            moe_combine_lean: env_bool_default_true("PLOW_MOE_COMBINE_LEAN"),
            moe_fp8_pf_lean: env_bool("PLOW_MOE_FP8_PF_LEAN"),
            moe_fp8_pf_min_rows: env_u32("PLOW_MOE_FP8_PF_MIN_ROWS").unwrap_or(0),
            moe_fp8_pf_xq: env_bool_default_true("PLOW_MOE_FP8_PF_XQ"),
            moe_fp8_pf_acc: env_bool("PLOW_MOE_FP8_PF_ACC"),
            moe_fp8_pf_packed: env_bool("PLOW_MOE_FP8_PF_PACKED"),
            attnres_f32mix: env_opt_out("PLOW_ATTNRES_F32MIX"),
            moe_pf_det: env_bool("PLOW_MOE_PF_DET"),
            moe_pf_w8a8: env_bool("PLOW_MOE_PF_W8A8"),
            moe_pf_w8a8_split: env_bool("PLOW_MOE_PF_W8A8_SPLIT"),
            moe_dec_w8a8: env_bool("PLOW_MOE_DEC_W8A8"),
            moe_w8a8_dec: env_bool("PLOW_MOE_W8A8_DEC"),
            moe_pf_w8a8_fq: env_bool_default_true("PLOW_MOE_PF_W8A8_FQ"),
            moe_stage1_body: env_bool("PLOW_MOE_STAGE1_BODY"),
            moe_stage2_body: env_bool("PLOW_MOE_STAGE2_BODY"),
            no_glu_fuse: env_bool("PLOW_NO_GLU_FUSE"),
            attn_library: env_bool("PLOW_EMIT_ATTN_LIBRARY"),
            tma_gemm: env_bool("PLOW_TMA_GEMM"),
            gemma4_sm90_gemm_glu_role: env_bool("PLOW_GEMMA4_SM90_GEMM_GLU_ROLE"),
            gemma4_sm90_w8a8_gemm_glu_role: env_bool("PLOW_GEMMA4_SM90_W8A8_GEMM_GLU_ROLE"),
            gemma4_sm90_hd256_gqa2_role: env_bool("PLOW_GEMMA4_SM90_HD256_GQA2_ROLE"),
            gemma4_sm90_hd256_gqa2_wide: env_bool("PLOW_GEMMA4_SM90_HD256_GQA2_WIDE"),
            gemma4_sm90_hd512_px4_bq64_role: env_bool("PLOW_GEMMA4_SM90_HD512_PX4_BQ64_ROLE"),
            gen_kernels: env_str("PLOW_EMIT_GEN_KERNELS"),
            serve_defaults: env_str("PLOW_EMIT_SERVE_DEFAULTS"),
            rung_env: env_str("PLOW_EMIT_RUNG_ENV"),
            fp8_pf_gemm_role: env_bool("PLOW_FP8_PF_GEMM_ROLE"),
            fp8_pf_isolate: env_bool("PLOW_QWEN_FP8_PF_ISOLATE"),
            attention_pf_role: env_bool("PLOW_ATTENTION_PF_ROLE"),
            attention_pf_isolate: env_bool("PLOW_ATTENTION_PF_ISOLATE"),
            gemv_decode_role: env_bool("PLOW_GEMV_DECODE_ROLE"),
            decode_objects: None,
            row_decode_object: None,
            decode_projection_tuning: false,
            fp8_block_concat: env_bool("PLOW_FP8_BLOCK_CONCAT"),
            qwen_fp8_m1_tma: env_bool("PLOW_QWEN_FP8_M1_TMA"),
            qwen_w8a8_prefill: env_bool("PLOW_QWEN_W8A8_PREFILL"),
            decode_cublaslt: env_bool("PLOW_EMIT_DECODE_CUBLASLT"),
            decode_cublaslt_min_rows: env_u32("PLOW_EMIT_DECODE_CUBLASLT_MIN_ROWS"),
            decode_cublaslt_head: env_bool("PLOW_EMIT_DECODE_CUBLASLT_HEAD"),
            decode_fp8_block: env_bool("PLOW_EMIT_DECODE_FP8_BLOCK"),
            prefill_cublaslt: env_bool("PLOW_EMIT_PREFILL_CUBLASLT"),
            fp8_decode_tc64: env_bool("PLOW_FP8_DECODE_TC64"),
            moe_pf_lt: env_bool("PLOW_EMIT_MOE_PF_LT"),
            moe_pf_lt_route: env_bool("PLOW_EMIT_MOE_PF_LT_ROUTE"),
            moe_dec_lt: env_bool("PLOW_EMIT_MOE_DEC_LT"),
            gemma_gemm_lt: env_bool("PLOW_GEMMA_GEMM_LT"),
            decode_native_tc: env_bool("PLOW_EMIT_DECODE_NATIVE_TC"),
            qwen_fuse_ab: env_bool("PLOW_QWEN_FUSE_AB"),
            qwen_fuse_mlp: env_bool("PLOW_QWEN_FUSE_MLP"),
            qwen_fold_norm: env_bool("PLOW_QWEN_FOLD_NORM"),
            qwen_fold_max: std::env::var("PLOW_QWEN_FOLD_MAX")
                .ok()
                .map(|v| v.parse().expect("Qwen fold rung cap")),
            qwen_projection_dag: env_bool("PLOW_QWEN_PROJECTION_DAG"),
            qwen_share_quant: env_bool("PLOW_QWEN_SHARE_QUANT"),
            qwen_ab_blocks: std::env::var("PLOW_QWEN_AB_BLOCKS")
                .ok()
                .map(|v| v.parse().expect("Qwen a/b block count")),
            depth_units: std::env::var("PLOW_EMIT_DEPTH_UNITS")
                .ok()
                .map(|v| v.parse().expect("depth unit count")),
            qwen_gdn_isolate: env_u32("PLOW_QWEN_GDN_ISOLATE"),
            qwen_kv_interleave: env_bool("PLOW_QWEN_KV_INTERLEAVE"),
            qwen_prefill: std::env::var("PLOW_QWEN_PREFILL").ok(),
            pf_gfuse: env_bool("PLOW_PF_GFUSE"),
            uniseg_max_t: env_u32("PLOW_UNISEG_MAX_T"),
            row_split: std::env::var("PLOW_ROW_SPLIT")
                .ok()
                .filter(|s| !s.is_empty()),
            ane_mlp_channels: std::env::var("PLOW_ANE_MLP_CHANNELS")
                .ok()
                .map(|v| v.parse().expect("ANE MLP channel count")),
            glm_wgfit: env_opt_out("PLOW_GLM_WGFIT"),
            tunedb: std::env::var("PLOW_TUNEDB").ok(), // preserves "" for "disable tuning"
            audit_occ_floor: env_u32("PLOW_AUDIT_OCC_FLOOR"),
            audit_gemv_waste_max: env_u32("PLOW_AUDIT_GEMV_WASTE_MAX"),
            audit_strict: env_bool("PLOW_AUDIT_STRICT"),
            tune_dump: env_bool("PLOW_TUNE_DUMP"),
            gemm_wide_c8: env_opt_out("PLOW_GEMM_WIDE_C8"),
            skip_coverage: env_bool("PLOW_SKIP_COVERAGE"),
            k3_ablate: env_str("PLOW_K3_ABLATE"),
        }
    }

    /// Validate cross-field constraints. Panics on incompatible combinations
    /// (same behavior as existing `assert!` calls scattered in devgen).
    fn resolve_deprecated_aliases(&mut self) {
        if let Some(legacy) = self.legacy_k3_layers.clone() {
            if self
                .layers
                .as_deref()
                .is_some_and(|current| current != legacy)
            {
                panic!(
                    "PLOW_LAYERS={} conflicts with deprecated per-model value {legacy}",
                    self.layers.as_deref().unwrap()
                );
            }
            tracing::warn!("PLOW_K3_LAYERS is deprecated — use PLOW_LAYERS");
            self.layers = Some(legacy);
        }
    }

    pub fn validate(&self) {
        assert!(
            !(self.w8a8 && self.w8a16),
            "PLOW_W8A8=1 and PLOW_W8A16=1 name two activation profiles on one weight axis; pick one"
        );
        assert!(
            !(self.mxfp4 && (self.w8a8 || self.w8a16)),
            "PLOW_MXFP4=1 is A4W4; it is incompatible with PLOW_W8A8/PLOW_W8A16"
        );
        if self.fp8_kv_full && !self.fp8_kv {
            tracing::warn!("--fp8-kv-full has no effect without --fp8-kv");
        }

        // Deprecated alias warnings
        if std::env::var("PLOW_KV_FP8").ok().as_deref() == Some("1") {
            tracing::warn!("PLOW_KV_FP8 is deprecated — use --fp8-kv or PLOW_FP8_KV instead");
        }
    }

    /// Parse a layers spec ("all", "default", "5", "single:3") → (full, n_layers_cap, single_layer).
    ///
    /// - `"all"` → full emit, no cap, no single
    /// - `"default"` → NOT full (single-layer validation gate), no cap, no single
    /// - `"5"` → full emit with cap at 5
    /// - `"single:3"` → emit one specific layer (3)
    pub fn parse_layers(spec: &str) -> (bool, Option<u32>, Option<u32>) {
        match spec {
            "all" => (true, None, None),
            "default" => (false, None, None),
            s if s.starts_with("single:") => {
                let l: u32 = s[7..]
                    .parse()
                    .expect("--*-layers single:N requires a number");
                (false, None, Some(l))
            }
            s => {
                let n: u32 = s
                    .parse()
                    .expect("--*-layers expects 'all', 'default', 'single:N', or a number N");
                (true, Some(n), None)
            }
        }
    }

    /// Resolve the layer truncation from --layers.
    pub fn layer_cfg(&self) -> (bool, Option<u32>, Option<u32>) {
        Self::parse_layers(self.layers.as_deref().unwrap_or("all"))
    }

    /// Whether a decode rung of `rows` rows takes the cuBLASLt decode route.
    pub fn decode_cublaslt_at(&self, rows: u32) -> bool {
        self.decode_cublaslt && rows >= self.decode_cublaslt_min_rows.unwrap_or(1)
    }

    /// Whether any fp8 weight encoding is active.
    pub fn any_fp8_weights(&self) -> bool {
        self.fp8 || self.w8a8 || self.w8a16
    }

    pub fn packed_prefill_on(&self) -> bool {
        self.emit_packed_prefill
            .unwrap_or(self.packed_prefill_default)
    }

    pub fn packed_prefill_metadata_on(&self) -> bool {
        // Activation-FP8 packing remains opt-in pending execution qualification.
        self.packed_prefill_on() && (!self.w8a8 || self.emit_packed_prefill == Some(true))
    }

    /// The nine knobs of the qualified GLM gfx942 TP8 recipe, resolved.
    ///
    /// One fallback, written once, rather than `unwrap_or(false)` re-decided at each of the
    /// sixteen read sites — where the next one added would get it wrong silently. `None` means
    /// no flag, no env var and no replayed value reached this knob, and only then does
    /// [`Self::glm_production_defaults`] decide.
    pub fn glm_fp8_kv(&self) -> bool {
        self.glm_fp8_kv.unwrap_or(self.glm_production_defaults)
    }

    pub fn glm_moe_aiter(&self) -> bool {
        self.glm_moe_aiter.unwrap_or(self.glm_production_defaults)
    }

    pub fn glm_moe_resident(&self) -> bool {
        self.glm_moe_resident
            .unwrap_or(self.glm_production_defaults)
    }

    pub fn glm_index_tp(&self) -> bool {
        self.glm_index_tp.unwrap_or(self.glm_production_defaults)
    }

    pub fn glm_select_local(&self) -> bool {
        self.glm_select_local
            .unwrap_or(self.glm_production_defaults)
    }

    pub fn glm_select_split(&self) -> Option<u32> {
        self.glm_select_split.filter(|&g| g > 0)
    }

    pub fn glm_decode_norm_rows(&self) -> bool {
        self.glm_decode_norm_rows
            .unwrap_or(self.glm_production_defaults)
    }

    pub fn glm_gemm_lt(&self) -> bool {
        self.glm_gemm_lt.unwrap_or(self.glm_production_defaults)
    }

    pub fn glm_gemm_lt_decode(&self) -> bool {
        self.glm_gemm_lt_decode
            .unwrap_or(self.glm_production_defaults)
    }

    /// `PLOW_GLM_DECODE_GEMM_ROWS`: does a `rows`-row decode rung take the GEMM tile family?
    /// Never at one row, where the GEMV is the measured floor and the blob stays byte-identical.
    pub fn glm_decode_gemm_rows_on(&self, rows: u32) -> bool {
        rows > 1
            && self
                .glm_decode_gemm_rows
                .is_some_and(|thr| rows >= thr.max(2))
    }

    pub fn glm_decode_gemm_group(&self) -> bool {
        self.glm_decode_gemm_group
            .unwrap_or(self.glm_production_defaults)
    }

    /// Which prefill interpreter GEMM groups take the hipBLASLt route. The qualified GLM target
    /// defaults to `o_proj,band,shared`; `router` is left out because it moved the final logits
    /// beyond the cross-process floor (review log #65). Empty = the interpreter keeps all of them.
    pub fn glm_gemm_lt_pf_ext_spec(&self) -> &str {
        self.glm_gemm_lt_pf_ext
            .as_deref()
            .unwrap_or(if self.glm_production_defaults {
                GLM_GEMM_LT_PF_EXT_QUALIFIED
            } else {
                ""
            })
    }

    /// Only widens [`Self::glm_gemm_lt_decode`]: with that off it changes nothing.
    pub fn glm_gemm_lt_decode_ext(&self) -> bool {
        self.glm_gemm_lt_decode_ext
            .unwrap_or(self.glm_production_defaults)
    }

    pub fn glm_fold_lt(&self) -> bool {
        self.glm_fold_lt.unwrap_or(self.glm_production_defaults)
    }

    /// The default stands aside for the two-shot seam knobs it replaces, so an explicit
    /// `PLOW_GLM_XR_RES` / `PLOW_GLM_XR_BAND` emit keeps working without naming this one.
    pub fn glm_seq_par(&self) -> bool {
        // `!token_batch_tp` mirrors GLM_SEQ_PAR_DEFAULT in knob_spec.rs. Without it the registry
        // record and the emitter disagree, and the production recipe (token_batch_tp = TRUE)
        // emits the pair `token_batch_tp_excludes_seq_par` refuses at load — the combination
        // measured at retrieval 9/18 base, 0/21 tail in review log #63.
        self.glm_seq_par.unwrap_or(
            self.glm_production_defaults
                && !self.token_batch_tp
                && !self.glm_xr_res
                && self.glm_xr_band.unwrap_or(1) <= 1,
        )
    }

    /// Defaults on only where [`Self::glm_seq_par`] resolves on: it extends those seams, so
    /// rolling back `--glm-seq-par=false` alone rolls this back too.
    pub fn glm_seq_par_proj(&self) -> bool {
        self.glm_seq_par_proj
            .unwrap_or(self.glm_production_defaults && self.glm_seq_par())
    }

    /// OFF by default even under [`Self::glm_production_defaults`] — opt-in only, unlike every
    /// other `glm_*` recipe knob. Knob off must stay byte-identical to the packet this emitter
    /// produced before the arm existed.
    pub fn glm_rowsplit_attn(&self) -> bool {
        self.glm_rowsplit_attn.unwrap_or(false)
    }

    /// OFF by default, like [`Self::glm_rowsplit_attn`].
    pub fn glm_rowband_attn(&self) -> bool {
        self.glm_rowband_attn.unwrap_or(false)
    }

    /// The row-split sibling's arm, or `None` when neither knob is on. Checkpoint K refuses
    /// both (`rowband_attn_excludes_rowsplit_attn`); this is the backstop.
    pub fn glm_rowsplit_arm(&self) -> Option<packet::devbuild::RowSplitArm> {
        use packet::devbuild::RowSplitArm;
        match (self.glm_rowsplit_attn(), self.glm_rowband_attn()) {
            (true, true) => panic!(
                "PLOW_GLM_ROWSPLIT_ATTN and PLOW_GLM_ROWBAND_ATTN are two arms of one row-split sibling; set one"
            ),
            (true, false) => Some(RowSplitArm::AllToAll),
            (false, true) => Some(RowSplitArm::Replicated),
            (false, false) => None,
        }
    }

    /// This emit's KV row layout over `tp` ranks. Unset resolves to the replicated layout, whose
    /// every map is the identity — so a caller threads this through unconditionally and the
    /// non-DCP packet does not change by a byte.
    ///
    /// Panics on an inadmissible layout rather than silently rounding: a wrong KV stride is a
    /// silently wrong token with no host-side signal, exactly the failure mode
    /// `crates/plowrt/src/asset/shard.rs` exists to avoid.
    pub fn dcp_layout(&self, tp: u32) -> packet::dcp::DcpLayout {
        use packet::dcp::{DcpLayout, DCP_PAGE_ROWS_DEFAULT};
        let tp = tp.max(1);
        let Some(degree) = self.dcp.filter(|&d| d > 1) else {
            return DcpLayout::new(tp, 1, self.dcp_page.unwrap_or(DCP_PAGE_ROWS_DEFAULT));
        };
        let layout = DcpLayout::new(tp, degree, self.dcp_page.unwrap_or(DCP_PAGE_ROWS_DEFAULT));
        if let Err(e) = layout.validate(None) {
            panic!("--dcp {degree} with --tp {tp}: {e}");
        }
        // The owner gather (op_collective.h) addresses shards with shifts and a group base of
        // `rank & !(degree - 1)`, and the GLM MLA emitter is the only lowering (ops 181-183).
        assert!(
            degree.is_power_of_two(),
            "--dcp {degree}: the DCP owner gather needs a power-of-two degree"
        );
        layout
    }

    /// The `(clap id, still unset, resolved value)` triples [`super::apply_production_defaults`]
    /// walks to record which of the recipe knobs it actually decided, and to what. Kept beside
    /// the accessors so a knob joining the recipe cannot be added to one list and forgotten in
    /// the other.
    pub fn glm_recipe_unset(&self) -> [(&'static str, bool, bool); 13] {
        [
            ("glm_fp8_kv", self.glm_fp8_kv.is_none(), self.glm_fp8_kv()),
            (
                "glm_moe_aiter",
                self.glm_moe_aiter.is_none(),
                self.glm_moe_aiter(),
            ),
            (
                "glm_moe_resident",
                self.glm_moe_resident.is_none(),
                self.glm_moe_resident(),
            ),
            (
                "glm_index_tp",
                self.glm_index_tp.is_none(),
                self.glm_index_tp(),
            ),
            (
                "glm_select_local",
                self.glm_select_local.is_none(),
                self.glm_select_local(),
            ),
            (
                "glm_decode_norm_rows",
                self.glm_decode_norm_rows.is_none(),
                self.glm_decode_norm_rows(),
            ),
            (
                "glm_gemm_lt",
                self.glm_gemm_lt.is_none(),
                self.glm_gemm_lt(),
            ),
            (
                "glm_gemm_lt_decode",
                self.glm_gemm_lt_decode.is_none(),
                self.glm_gemm_lt_decode(),
            ),
            (
                "glm_gemm_lt_decode_ext",
                self.glm_gemm_lt_decode_ext.is_none(),
                self.glm_gemm_lt_decode_ext(),
            ),
            (
                "glm_fold_lt",
                self.glm_fold_lt.is_none(),
                self.glm_fold_lt(),
            ),
            (
                "glm_seq_par",
                self.glm_seq_par.is_none(),
                self.glm_seq_par(),
            ),
            (
                "glm_seq_par_proj",
                self.glm_seq_par_proj.is_none(),
                self.glm_seq_par_proj(),
            ),
            (
                "glm_decode_gemm_group",
                self.glm_decode_gemm_group.is_none(),
                self.glm_decode_gemm_group(),
            ),
        ]
    }

    /// The decode widths this emit builds programs for, ASCENDING.
    ///
    /// Without `PLOW_DECODE_BATCH_LADDER` this is exactly `[decode_batch]`.
    /// [`super::apply_production_defaults`] resolves an unset ladder before
    /// production emission; direct configuration tests retain this fallback.
    ///
    /// With it, the list is parsed, clamped to `1..=`[`packet::devbuild::DECODE_RUNG_MAX`],
    /// sorted and deduped. `decode_batch` is IGNORED when a ladder is given — two records
    /// of the same fact is how a B=4 blob once refused itself at load, so there is only one.
    pub fn decode_rungs(&self) -> Vec<u32> {
        let Some(spec) = self.decode_ladder.as_deref() else {
            return vec![self
                .decode_batch
                .clamp(1, packet::devbuild::DECODE_RUNG_MAX)];
        };
        let mut v: Vec<u32> = spec
            .split(',')
            .filter_map(|s| s.trim().parse::<u32>().ok())
            .map(|b| b.clamp(1, packet::devbuild::DECODE_RUNG_MAX))
            .collect();
        v.sort_unstable();
        v.dedup();
        assert!(
            !v.is_empty(),
            "PLOW_DECODE_BATCH_LADDER={spec:?} parsed to no rungs — expected a comma list \
             of decode widths, e.g. 1,2,4,8,16"
        );
        v
    }

    /// Is a decode ladder in force? Programs then carry the per-sequence KV addressing
    /// at EVERY rung, including the one-row rung — see `PLOW_DECODE_BATCH_LADDER`.
    pub fn decode_ladder_on(&self) -> bool {
        self.decode_ladder.is_some()
    }

    /// Resolve the tunedb root directory.
    ///
    /// Returns `None` when tuning is explicitly disabled (`PLOW_TUNEDB=""`).
    /// Returns `Some(path)` with the user-specified path or the default tree.
    pub fn tunedb_root(&self) -> Option<String> {
        match &self.tunedb {
            Some(s) if s.is_empty() => None,
            Some(s) => Some(s.clone()),
            // Derived from the SAME checkout the build identity is fingerprinted against
            // (`kernelcaps::source_root`), because reading one checkout's store while keying
            // records to another checkout's digest is two bugs that look like one.
            None => Some(
                kernelcaps::source_root()
                    .join("tuning")
                    .to_string_lossy()
                    .into_owned(),
            ),
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Process-global accessor (same pattern as plowrt::config::RuntimeConfig)
// ──────────────────────────────────────────────────────────────────────────────

use std::sync::OnceLock;

pub mod rung;

/// Installed config. In production there is exactly one `install()` call at the top of
/// `run_verified`. In test binaries, multiple tests may call `run_verified` with different
/// env-var setups in the same process — they each get a fresh `from_env()` snapshot.
///
/// We leak a `Box<EmitConfig>` on each `install()` so `active()` can return `&'static`.
/// In production that is one allocation; in tests it is one per `run()` call — bounded
/// by the test count and negligible.
static INSTALLED: std::sync::atomic::AtomicPtr<EmitConfig> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// Lazy fallback for unit tests that call `active()` without going through `run_verified`.
static FALLBACK: OnceLock<EmitConfig> = OnceLock::new();

/// Install the resolved config for this compile run.
/// Called once at the top of `run_verified`.
pub fn install(mut cfg: EmitConfig) {
    cfg.resolve_deprecated_aliases();
    cfg.validate();
    rung::install(&cfg);
    let mut seg_knobs = packet::devbuild::SegKnobs::from_env();
    // Carry the resolved field into the packet builder. This is what makes a
    // production default and a replay behave like the equivalent explicit env
    // setting instead of silently falling back to mixed segments.
    seg_knobs.seg_pure_gemm = cfg.seg_pure_gemm.clone();
    seg_knobs.seg_fa512 = cfg.seg_fa512.clone();
    seg_knobs.seg_fa256_gqa2 = cfg.seg_fa256_gqa2.unwrap_or(false);
    let ptr = Box::into_raw(Box::new(cfg));
    // In production there is only one call; in tests the last call wins (matches env-var
    // semantics where `set_var` before `run()` is the intent). We intentionally leak the
    // old allocation to keep `&'static` references valid.
    INSTALLED.store(ptr, std::sync::atomic::Ordering::Release);
    // The packet builder's knobs are snapshotted at the same moment, from the same
    // environment, so an `EnvScope` in a test moves both together.
    packet::devbuild::install_knobs(seg_knobs);
}

/// The resolved value of one emit knob, and where that value came from.
///
/// ## Why this exists
///
/// Only GEMM tiles were ever measured and persisted
/// (`tuning/amd/gfx942/mi300x/kernel_measurement.jsonl`, keyed by a digest that goes stale on
/// ANY `runtime/amd` edit). The ~140 emit knobs above are env reads recorded NOWHERE:
/// `build.json` records the tuning source and the precision axes, but not the knob values that
/// produced the blob, so the only durable record of a winning configuration was prose in a
/// markdown file. `--preset` sets the bucket grid and nothing here.
///
/// That is what a future auto-tuner has to write into, and what a rebuild has to read back to
/// reproduce a measured configuration. The recording is the load-bearing half.
///
/// ## Provenance is taken from clap, not inferred
///
/// [`clap::parser::ValueSource`] already distinguishes a flag, an env var and a default, and
/// `plowc` is the only thing that resolves all three. Inferring it instead — "the env var is
/// set, so it must be the source" — is wrong the moment a flag overrides an env var, and it is
/// exactly the class of drift the manifest exists to eliminate. So the recorder takes the
/// `ArgMatches` when there is one, and falls back to probing the environment only on the
/// `from_env` path, where by construction there is no command line to lose to.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Knob {
    /// The clap arg id, which is the struct field name.
    pub id: String,
    /// The env var that sets it, absent for the four `#[arg(skip)]` / CLI-only fields.
    pub env: Option<String>,
    /// The resolved value, rendered as the string that would set it again.
    pub value: String,
    /// `"cli"`, `"env"`, `"default"`, or `"production_default"` — the last being
    /// `apply_production_defaults`, which is this tree's only real third source (`--preset`
    /// is the bucket grid and never reaches an emit knob).
    pub source: &'static str,
    /// The env var's own value when set, also where a flag won: checkpoint K resolves precedence
    /// itself.
    pub env_value: Option<String>,
}

/// The recorded configuration: the knobs as parsed, whether that parse was clap's (and so
/// carries real provenance), and the emitter's own later overrides.
///
/// The three are kept apart because they arrive in an order nothing guarantees.
/// `apply_production_defaults` runs BEFORE `install`, `plowc` records BEFORE either, and the
/// manifest reads LAST; folding an override into the knob list as it arrives would lose it to
/// the next re-record. Keeping overrides separate and applying them at read time makes the
/// result independent of that order.
#[derive(Default)]
struct Record {
    knobs: Option<Vec<Knob>>,
    /// True when `knobs` came from an `ArgMatches`. An env-probed record is refreshed on every
    /// read, because a test process emits many blobs under different environments and a stale
    /// snapshot would describe the wrong one; a clap record is never refreshed, because there
    /// is exactly one command line per process and re-probing would downgrade `"cli"` to
    /// `"env"` or `"default"`.
    from_clap: bool,
    /// `id -> value` set by the emitter after parsing.
    overrides: std::collections::BTreeMap<String, String>,
}

#[cfg(not(test))]
static RECORD: std::sync::Mutex<Record> = std::sync::Mutex::new(Record {
    knobs: None,
    from_clap: false,
    overrides: std::collections::BTreeMap::new(),
});
#[cfg(test)]
thread_local! {
    static TEST_RECORD: std::cell::RefCell<Record> =
        std::cell::RefCell::new(Record::default());
}

fn with_record<T>(f: impl FnOnce(&mut Record) -> T) -> T {
    #[cfg(not(test))]
    return f(&mut RECORD.lock().unwrap_or_else(|e| e.into_inner()));
    #[cfg(test)]
    return TEST_RECORD.with_borrow_mut(f);
}

/// Render an arg's declared default, which is what clap resolved to when the source is
/// `DefaultValue` and `get_raw` has nothing to hand back.
fn declared_default(arg: &clap::Arg) -> String {
    arg.get_default_values()
        .iter()
        .map(|v| v.to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(",")
}

/// Every knob `EmitConfig` declares, with the value and provenance of this emit.
///
/// `matches` is `plowc`'s parse. Pass `None` from the `from_env` path: provenance there is
/// exactly "set in the environment or not", because that path has no command line to lose to.
pub fn record_knobs(matches: Option<&clap::ArgMatches>) {
    use clap::Args;
    let cmd = EmitConfig::augment_args(clap::Command::new("plowc"));
    let mut out: Vec<Knob> = Vec::new();
    for arg in cmd.get_arguments() {
        let id = arg.get_id().as_str().to_string();
        let env = arg.get_env().map(|e| e.to_string_lossy().into_owned());
        let (value, source) = match matches {
            Some(m) => {
                let source = match m.value_source(&id) {
                    Some(clap::parser::ValueSource::CommandLine) => "cli",
                    Some(clap::parser::ValueSource::EnvVariable) => "env",
                    _ => "default",
                };
                let raw = m.get_raw(&id).map(|vals| {
                    vals.map(|v| v.to_string_lossy().into_owned())
                        .collect::<Vec<_>>()
                        .join(",")
                });
                (raw.unwrap_or_else(|| declared_default(arg)), source)
            }
            None => match env.as_deref().and_then(|e| std::env::var(e).ok()) {
                Some(v) => (v, "env"),
                None => (declared_default(arg), "default"),
            },
        };
        let env_value = env
            .as_deref()
            .and_then(|e| std::env::var(e).ok())
            .filter(|v| !v.is_empty());
        out.push(Knob {
            id,
            env,
            value,
            source,
            env_value,
        });
    }
    // Sorted by id so the section diffs cleanly wherever a new field lands in the struct, and
    // independently of whether `serde_json` resolved with `preserve_order` in this build (it
    // does for `plowc`, through `egglog`; it does not for a bare `cargo test -p devgen`).
    out.sort();
    with_record(|r| {
        r.knobs = Some(out);
        r.from_clap = matches.is_some();
    });
}

/// Overwrite one knob's recorded value with what the emitter itself decided.
///
/// `apply_production_defaults` runs after parsing and can set knobs the user did not — the
/// decode ladder on sm_90a, the packed-prefill contract; `effective_uniseg` does the same for
/// `PLOW_UNISEG` on sm_120. Recording the parsed value in those cases would describe a
/// configuration that is not the one that emitted the blob, which is the single failure this
/// record exists to prevent.
///
/// These are excluded from `replay`: they are derived from arch and capabilities, so a replay
/// re-derives them, and pinning them would freeze a decision that should follow the target.
pub fn note_production_default(id: &str, value: String) {
    with_record(|r| {
        r.overrides.insert(id.to_string(), value);
    });
}

/// The resolved knobs for this emit, sorted by id.
///
/// The manifest must carry a config section on EVERY path that writes a `build.json`, not only
/// the `plowc` one — a blob emitted through `devgen`'s legacy entry points is exactly as hard to
/// reproduce. The env probe lives here because `no_raw_env_reads` reserves
/// `std::env::var("PLOW_…")` to this file, and rightly.
pub fn knobs_or_env() -> Vec<Knob> {
    if !with_record(|r| r.from_clap) {
        record_knobs(None);
    }
    with_record(|r| {
        let mut knobs = r.knobs.clone().unwrap_or_default();
        for k in &mut knobs {
            if let Some(v) = r.overrides.get(&k.id) {
                k.value = v.clone();
                k.source = "production_default";
            }
        }
        knobs
    })
}

/// Whether knob `id` (the `EmitConfig` field name) was set on the command line or in the
/// environment for this emit, rather than resolved from a default.
pub fn explicitly_set(id: &str) -> bool {
    knobs_or_env()
        .iter()
        .any(|k| k.id == id && matches!(k.source, "cli" | "env"))
}

/// Access the active emit config: inside [`rung::with_rung`] that rung's resolved config.
///
/// Otherwise returns the explicitly [`install`]ed config if one exists. Otherwise, lazily
/// constructs from the process environment — matching the pre-migration semantics
/// where every call site read `std::env::var` directly (needed for unit tests that
/// call emitter helpers without going through `run_verified`).
pub fn active() -> &'static EmitConfig {
    rung::current().unwrap_or_else(packet_wide)
}

/// The packet-wide config, ignoring any rung being lowered.
pub fn packet_wide() -> &'static EmitConfig {
    let ptr = INSTALLED.load(std::sync::atomic::Ordering::Acquire);
    if !ptr.is_null() {
        // SAFETY: `install()` wrote a valid Box::into_raw pointer and we never dealloc.
        unsafe { &*ptr }
    } else {
        FALLBACK.get_or_init(|| EmitConfig::from_env())
    }
}

#[cfg(test)]
mod tests {
    /// [`crate::manifest::UNRECORDED_ENV`] names every emit-affecting env var read outside `EmitConfig`.
    ///
    /// Read out of the SOURCE, not maintained by hand, because the failure mode is silent: a new
    /// `env::var("PLOW_...")` in the packet builder changes emitted bytes and, unlisted, leaves
    /// `build.json` claiming a replay that does not reproduce. Diagnostics-only reads (`*_DUMP`,
    /// `*_REPORT`, `*_QUIET`, `PLOW_ROOT`) are excluded by name — they do not move bytes.
    #[test]
    fn unrecorded_env_list_is_complete() {
        let root = kernelcaps::source_root();
        let mut found: Vec<String> = Vec::new();
        for rel in ["crates/packet/src/devbuild.rs"] {
            let Ok(src) = std::fs::read_to_string(root.join(rel)) else {
                eprintln!("skipped: {rel} not readable from {}", root.display());
                return;
            };
            // The name must follow the call's OPEN PAREN, not merely appear near it. A
            // 200-byte window instead swept up `PLOW_UNISEG` from a doc comment three lines
            // below an unrelated `env::var` and reported a knob that is a declared field.
            for (i, _) in src.match_indices("env::var") {
                let rest = &src[i + "env::var".len()..];
                let rest = rest.strip_prefix("_os").unwrap_or(rest);
                let Some(rest) = rest.strip_prefix('(') else {
                    continue;
                };
                let rest = rest.trim_start();
                let Some(rest) = rest.strip_prefix('"') else {
                    continue;
                };
                let Some(end) = rest.find('"') else { continue };
                let name = &rest[..end];
                if name.starts_with("PLOW_") {
                    found.push(name.to_string());
                }
            }
        }
        found.sort();
        found.dedup();
        let diagnostic = |k: &str| {
            k.ends_with("_DUMP")
                || k.ends_with("_REPORT")
                || k.ends_with("_QUIET")
                || k == "PLOW_ROOT"
        };
        let missing: Vec<&String> = found
            .iter()
            .filter(|k| !diagnostic(k) && !crate::manifest::UNRECORDED_ENV.contains(&k.as_str()))
            .collect();
        assert!(
            missing.is_empty(),
            "these emit-affecting env vars are read outside EmitConfig but not listed in \
             UNRECORDED_ENV, so build.json will not record them: {missing:?}"
        );
    }

    use super::EmitConfig;
    use clap::Parser;

    #[derive(Parser)]
    struct TestArgs {
        #[command(flatten)]
        emit: EmitConfig,
    }

    #[test]
    fn prefill_cublaslt_is_explicit_and_default_off() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_EMIT_PREFILL_CUBLASLT", "0")]);
        assert!(!EmitConfig::from_env().prefill_cublaslt);
        assert!(
            !TestArgs::try_parse_from(["test"])
                .unwrap()
                .emit
                .prefill_cublaslt
        );
        assert!(
            TestArgs::try_parse_from(["test", "--emit-prefill-cublaslt"])
                .unwrap()
                .emit
                .prefill_cublaslt
        );
    }

    #[test]
    fn gemma_gemm_lt_is_explicit_and_default_off() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_GEMMA_GEMM_LT", "0")]);
        assert!(!EmitConfig::from_env().gemma_gemm_lt);
        assert!(
            !TestArgs::try_parse_from(["test"])
                .unwrap()
                .emit
                .gemma_gemm_lt
        );
        assert!(
            TestArgs::try_parse_from(["test", "--emit-gemma-gemm-lt"])
                .unwrap()
                .emit
                .gemma_gemm_lt
        );
    }

    #[test]
    fn gemma4_sm90_gemm_glu_role_is_explicit_and_default_off() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_GEMMA4_SM90_GEMM_GLU_ROLE", "0")]);
        assert!(!EmitConfig::from_env().gemma4_sm90_gemm_glu_role);
        assert!(
            !TestArgs::try_parse_from(["test"])
                .unwrap()
                .emit
                .gemma4_sm90_gemm_glu_role
        );
        assert!(
            TestArgs::try_parse_from(["test", "--gemma4-sm90-gemm-glu-role"])
                .unwrap()
                .emit
                .gemma4_sm90_gemm_glu_role
        );
    }

    #[test]
    fn gemma4_sm90_w8a8_gemm_glu_role_is_explicit_and_default_off() {
        let _guard = crate::test_env::env_guard();
        let _scope =
            crate::test_env::EnvScope::set(&[("PLOW_GEMMA4_SM90_W8A8_GEMM_GLU_ROLE", "0")]);
        assert!(!EmitConfig::from_env().gemma4_sm90_w8a8_gemm_glu_role);
        assert!(
            !TestArgs::try_parse_from(["test"])
                .unwrap()
                .emit
                .gemma4_sm90_w8a8_gemm_glu_role
        );
        assert!(
            TestArgs::try_parse_from(["test", "--gemma4-sm90-w8a8-gemm-glu-role"])
                .unwrap()
                .emit
                .gemma4_sm90_w8a8_gemm_glu_role
        );
    }

    #[test]
    fn gemma4_sm90_hd256_gqa2_role_is_explicit_and_default_off() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_GEMMA4_SM90_HD256_GQA2_ROLE", "0")]);
        assert!(!EmitConfig::from_env().gemma4_sm90_hd256_gqa2_role);
        assert!(
            !TestArgs::try_parse_from(["test"])
                .unwrap()
                .emit
                .gemma4_sm90_hd256_gqa2_role
        );
        assert!(
            TestArgs::try_parse_from(["test", "--gemma4-sm90-hd256-gqa2-role"])
                .unwrap()
                .emit
                .gemma4_sm90_hd256_gqa2_role
        );
    }

    #[test]
    fn gemma4_sm90_hd512_px4_bq64_role_is_explicit_and_default_off() {
        let _guard = crate::test_env::env_guard();
        let _scope =
            crate::test_env::EnvScope::set(&[("PLOW_GEMMA4_SM90_HD512_PX4_BQ64_ROLE", "0")]);
        assert!(!EmitConfig::from_env().gemma4_sm90_hd512_px4_bq64_role);
        assert!(
            TestArgs::try_parse_from(["test", "--gemma4-sm90-hd512-px4-bq64-role"])
                .unwrap()
                .emit
                .gemma4_sm90_hd512_px4_bq64_role
        );
    }

    #[test]
    fn glu_quant_fuse_is_explicit_and_default_off() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_GLU_QUANT_FUSE", "0")]);
        assert!(!EmitConfig::from_env().glu_quant_fuse);
        assert!(
            !TestArgs::try_parse_from(["test"])
                .unwrap()
                .emit
                .glu_quant_fuse
        );
        assert!(
            TestArgs::try_parse_from(["test", "--glu-quant-fuse"])
                .unwrap()
                .emit
                .glu_quant_fuse
        );
    }

    #[test]
    fn k3_hybrid_emit_defaults_on_and_keeps_explicit_report_mode() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("K3_FULL", "1")]);
        std::env::remove_var("K3_FULL");
        assert!(EmitConfig::from_env().k3_full);
        assert!(TestArgs::try_parse_from(["test"]).unwrap().emit.k3_full);

        std::env::set_var("K3_FULL", "0");
        assert!(!EmitConfig::from_env().k3_full);
        assert!(
            !TestArgs::try_parse_from(["test", "--k3-full=false"])
                .unwrap()
                .emit
                .k3_full
        );
    }

    #[test]
    fn lean_moe_stage1_default_allows_env_opt_out() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_MOE_STAGE1_LEAN", "0")]);
        assert!(!super::active().moe_stage1_lean);
    }

    #[test]
    fn lean_moe_stage2_default_allows_env_opt_out() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_MOE_STAGE2_LEAN", "0")]);
        assert!(!super::active().moe_stage2_lean);
    }

    #[test]
    fn lean_moe_combine_defaults_on_and_allows_env_opt_out() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_MOE_COMBINE_LEAN", "1")]);
        std::env::remove_var("PLOW_MOE_COMBINE_LEAN");
        assert!(EmitConfig::from_env().moe_combine_lean);

        std::env::set_var("PLOW_MOE_COMBINE_LEAN", "0");
        assert!(!EmitConfig::from_env().moe_combine_lean);

        std::env::set_var("PLOW_MOE_COMBINE_LEAN", "false");
        assert!(!EmitConfig::from_env().moe_combine_lean);
    }

    #[test]
    fn kda_chunk_qpre_defaults_on_and_allows_env_opt_out() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_KDA_CHUNK_QPRE", "1")]);
        std::env::remove_var("PLOW_KDA_CHUNK_QPRE");
        assert!(EmitConfig::from_env().kda_chunk_qpre);

        std::env::set_var("PLOW_KDA_CHUNK_QPRE", "0");
        assert!(!EmitConfig::from_env().kda_chunk_qpre);
    }

    #[test]
    fn kda_key_factor_defaults_on_and_allows_env_opt_out() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_KDA_KEY_FACTOR", "1")]);
        std::env::remove_var("PLOW_KDA_KEY_FACTOR");
        assert!(EmitConfig::from_env().kda_key_factor);

        std::env::set_var("PLOW_KDA_KEY_FACTOR", "0");
        assert!(!EmitConfig::from_env().kda_key_factor);

        std::env::remove_var("PLOW_KDA_KEY_FACTOR");
        assert!(
            TestArgs::try_parse_from(["test"])
                .unwrap()
                .emit
                .kda_key_factor
        );
        assert!(
            !TestArgs::try_parse_from(["test", "--kda-key-factor=0"])
                .unwrap()
                .emit
                .kda_key_factor
        );
    }

    #[test]
    fn attnres_f32mix_defaults_on_and_env_opts_out() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_ATTNRES_F32MIX", "0")]);
        std::env::remove_var("PLOW_ATTNRES_F32MIX");
        assert!(EmitConfig::from_env().attnres_f32mix);
        assert!(
            TestArgs::try_parse_from(["test"])
                .unwrap()
                .emit
                .attnres_f32mix
        );
        std::env::set_var("PLOW_ATTNRES_F32MIX", "0");
        assert!(!EmitConfig::from_env().attnres_f32mix);
        assert!(
            !TestArgs::try_parse_from(["test", "--attnres-f32mix=false"])
                .unwrap()
                .emit
                .attnres_f32mix
        );
    }

    #[test]
    fn kda_carry_regstate_defaults_on_and_allows_env_opt_out() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_KDA_CARRY_REGSTATE", "1")]);
        std::env::remove_var("PLOW_KDA_CARRY_REGSTATE");
        assert!(EmitConfig::from_env().kda_carry_regstate);
        std::env::set_var("PLOW_KDA_CARRY_REGSTATE", "0");
        assert!(!EmitConfig::from_env().kda_carry_regstate);
    }

    #[test]
    fn kda_intra_wave_items_defaults_on_and_allows_env_opt_out() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_KDA_INTRA_WAVE_ITEMS", "1")]);
        std::env::remove_var("PLOW_KDA_INTRA_WAVE_ITEMS");
        assert!(EmitConfig::from_env().kda_intra_wave_items);
        assert!(
            TestArgs::try_parse_from(["test"])
                .unwrap()
                .emit
                .kda_intra_wave_items
        );

        std::env::set_var("PLOW_KDA_INTRA_WAVE_ITEMS", "0");
        assert!(!EmitConfig::from_env().kda_intra_wave_items);
        assert!(
            !TestArgs::try_parse_from(["test", "--kda-intra-wave-items=0"])
                .unwrap()
                .emit
                .kda_intra_wave_items
        );
    }

    #[test]
    fn decode_grouped_moe_segments_is_unset_by_default_and_explicit_when_given() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_SEG_DECODE_GROUPED_MOE", "0")]);
        std::env::remove_var("PLOW_SEG_DECODE_GROUPED_MOE");
        assert_eq!(EmitConfig::from_env().decode_grouped_moe_segments, None);
        std::env::set_var("PLOW_SEG_DECODE_GROUPED_MOE", "1");
        assert_eq!(
            EmitConfig::from_env().decode_grouped_moe_segments,
            Some(true)
        );
        std::env::remove_var("PLOW_SEG_DECODE_GROUPED_MOE");

        assert_eq!(
            TestArgs::try_parse_from(["test"])
                .unwrap()
                .emit
                .decode_grouped_moe_segments,
            None
        );
        assert_eq!(
            TestArgs::try_parse_from(["test", "--emit-decode-grouped-moe-segments=false"])
                .unwrap()
                .emit
                .decode_grouped_moe_segments,
            Some(false)
        );
        assert_eq!(
            TestArgs::try_parse_from(["test", "--emit-decode-grouped-moe-segments"])
                .unwrap()
                .emit
                .decode_grouped_moe_segments,
            Some(true)
        );
    }

    #[test]
    fn decode_mla_segments_default_on_for_plowc_but_legacy_is_opt_in() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_SEG_DECODE_MLA", "0")]);
        std::env::remove_var("PLOW_SEG_DECODE_MLA");
        assert!(!EmitConfig::from_env().decode_mla_segments);

        std::env::set_var("PLOW_SEG_DECODE_MLA", "1");
        assert!(EmitConfig::from_env().decode_mla_segments);
        std::env::remove_var("PLOW_SEG_DECODE_MLA");

        assert!(
            TestArgs::try_parse_from(["test"])
                .unwrap()
                .emit
                .decode_mla_segments
        );
        assert!(
            !TestArgs::try_parse_from(["test", "--emit-decode-mla-segments=false"])
                .unwrap()
                .emit
                .decode_mla_segments
        );
    }

    #[test]
    fn deprecated_model_specific_pins_match_unified_pins() {
        let mut old = TestArgs::try_parse_from(["test", "--k3-layers", "single:2"])
            .unwrap()
            .emit;
        old.resolve_deprecated_aliases();

        let new = TestArgs::try_parse_from(["test", "--layers", "single:2"])
            .unwrap()
            .emit;
        assert_eq!(old.layers, new.layers);
    }

    #[test]
    fn deprecated_model_specific_pins_reject_conflicts() {
        let mut cfg =
            TestArgs::try_parse_from(["test", "--layers", "3", "--k3-layers", "single:1"])
                .unwrap()
                .emit;
        assert!(std::panic::catch_unwind(move || cfg.resolve_deprecated_aliases()).is_err());

        let mut cfg =
            TestArgs::try_parse_from(["test", "--layers", "all", "--k3-layers", "single:1"])
                .unwrap()
                .emit;
        assert!(std::panic::catch_unwind(move || cfg.resolve_deprecated_aliases()).is_err());
    }

    #[test]
    fn materialized_residual_fusion_defaults_on_and_allows_env_opt_out() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_FUSE_RESIDUAL_INPUT", "1")]);
        std::env::remove_var("PLOW_FUSE_RESIDUAL_INPUT");
        assert!(EmitConfig::from_env().fuse_residual_input);

        std::env::set_var("PLOW_FUSE_RESIDUAL_INPUT", "0");
        assert!(!EmitConfig::from_env().fuse_residual_input);
    }

    /// The default tuning store follows the checkout `plowc` is RUN in, not the one it was
    /// BUILT in.
    ///
    /// The regression this pins is the one 27d596fc fixed everywhere else: with a
    /// `CARGO_TARGET_DIR` shared across worktrees, `env!("CARGO_MANIFEST_DIR")` names whichever
    /// worktree last rebuilt the binary. Tile selection keys records on
    /// `kernelcaps::source_root`, so a `tunedb_root` that disagreed would read a different
    /// checkout's `tuning/` than the digest it looks records up by — every record reads STALE
    /// and no campaign can fix it. `PLOW_SOURCE_ROOT` is `source_root`'s first resolution step,
    /// so pointing it somewhere neither checkout is the only way to tell the two answers apart.
    #[test]
    fn the_default_tunedb_root_follows_the_probed_source_root() {
        let _guard = crate::test_env::env_guard();
        let elsewhere = std::env::temp_dir().join("plow-tunedb-root-guard");
        let _scope = crate::test_env::EnvScope::set(&[(
            "PLOW_SOURCE_ROOT",
            elsewhere.to_str().expect("temp dir is utf-8"),
        )]);
        std::env::remove_var("PLOW_TUNEDB");

        let cfg = EmitConfig::from_env();
        assert_eq!(
            cfg.tunedb_root().map(std::path::PathBuf::from),
            Some(kernelcaps::source_root().join("tuning")),
        );
        assert_eq!(
            cfg.tunedb_root().map(std::path::PathBuf::from),
            Some(elsewhere.join("tuning")),
            "the default store must come from the probed source root, not from \
             CARGO_MANIFEST_DIR"
        );

        // An explicit `--tuning-db` still wins, and `=\"\"` still disables tuning.
        std::env::set_var("PLOW_TUNEDB", "/somewhere/else");
        assert_eq!(
            EmitConfig::from_env().tunedb_root().as_deref(),
            Some("/somewhere/else")
        );
        std::env::set_var("PLOW_TUNEDB", "");
        assert_eq!(EmitConfig::from_env().tunedb_root(), None);
    }

    #[test]
    fn attnres_norm_fusion_defaults_on_and_allows_capture_opt_out() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_K3_FUSE_ARNORM", "1")]);
        std::env::remove_var("PLOW_K3_FUSE_ARNORM");
        assert!(EmitConfig::from_env().k3_fuse_arnorm);
        std::env::set_var("PLOW_K3_FUSE_ARNORM", "0");
        assert!(!EmitConfig::from_env().k3_fuse_arnorm);
    }

    #[test]
    fn gemm_wide_c8_defaults_on_and_allows_env_opt_out() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_GEMM_WIDE_C8", "1")]);
        std::env::remove_var("PLOW_GEMM_WIDE_C8");
        assert!(EmitConfig::from_env().gemm_wide_c8);
        assert!(
            TestArgs::try_parse_from(["test"])
                .unwrap()
                .emit
                .gemm_wide_c8
        );
        std::env::set_var("PLOW_GEMM_WIDE_C8", "0");
        assert!(!EmitConfig::from_env().gemm_wide_c8);
        assert!(
            !TestArgs::try_parse_from(["test", "--gemm-wide-c8=0"])
                .unwrap()
                .emit
                .gemm_wide_c8
        );
    }

    #[test]
    fn layers_is_one_knob_for_every_family() {
        let _guard = crate::test_env::env_guard();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_LAYERS", "2"), ("GLM_FULL", "1")]);
        assert_eq!(EmitConfig::from_env().layer_cfg(), (true, Some(2), None));
        std::env::remove_var("PLOW_LAYERS");
        assert_eq!(EmitConfig::from_env().layer_cfg(), (true, None, None));
        std::env::remove_var("GLM_FULL");
        assert_eq!(EmitConfig::from_env().layer_cfg(), (false, None, None));
        assert_eq!(
            TestArgs::try_parse_from(["test", "--layers", "single:3"])
                .unwrap()
                .emit
                .layer_cfg(),
            (false, None, Some(3))
        );
    }

    #[test]
    fn shape_keyed_gemv_cap_parses_exact_shapes() {
        let mut cfg = EmitConfig::from_env();
        cfg.gemv_wg_tuning = Some("896x7168=224,1536X7168=152".into());
        assert_eq!(cfg.gemv_wg_for(896, 7168), Some(224));
        assert_eq!(cfg.gemv_wg_for(1536, 7168), Some(152));
        assert_eq!(cfg.gemv_wg_for(896, 3584), None);
    }

    #[test]
    fn shape_keyed_gemv_cap_ignores_bad_entries() {
        let mut cfg = EmitConfig::from_env();
        cfg.gemv_wg_tuning = Some("bad,896x=4,896x7168=no,896x7168=0,896x7168=224".into());
        assert_eq!(cfg.gemv_wg_for(896, 7168), Some(1));
    }

    #[test]
    fn unset_shape_keyed_tuning_is_a_noop() {
        let mut cfg = EmitConfig::from_env();
        cfg.gemv_wg_tuning = None;
        assert_eq!(cfg.gemv_wg_for(896, 7168), None);
    }

    /// EVERY `EmitConfig` FIELD MUST BE READ SOMEWHERE, and this is a source grep because the
    /// compiler cannot see the difference.
    ///
    /// A `pub` field on a `pub` struct is never dead code to rustc, so a knob that is parsed
    /// here and consumed nowhere compiles clean, ships, and does nothing — while its env var
    /// keeps working via a direct `env::var` read in another crate, which is what makes the hole
    /// invisible in testing. That is the shape of the `PLOW_XR_CUS` defect (a knob that reached
    /// decode and not prefill, found by measurement, not by review) and of the nine fields
    /// deleted in the same commit as this test.
    ///
    /// The check is deliberately coarse — "does any devgen source outside this file mention
    /// `.field`" — for the reason `every_dispatched_arm_has_an_emit_site` is coarse: a
    /// reachability analysis needs the flag cross-product, and a wrong one fails working builds.
    /// Naming is the cheap 90%, and the failure it catches is exactly "nobody named it at all".
    ///
    /// A field read only through an `impl EmitConfig` method (`tunedb`, `glm_layers`, …) counts:
    /// the method is the reader, and its own callers are what the grep finds for it.
    #[test]
    fn every_field_has_a_reader() {
        let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let me = std::fs::read_to_string(src_dir.join("emit_config.rs")).expect("own source");

        // Field names taken from the struct body rather than a hand-kept list — a hand-kept list
        // is the thing that goes stale when someone adds a field.
        let body = {
            let start = me.find("pub struct EmitConfig {").expect("struct");
            let end = me.find("\nimpl EmitConfig").expect("impl");
            &me[start..end]
        };
        let fields: Vec<&str> = body
            .lines()
            .filter_map(|l| l.trim().strip_prefix("pub "))
            .filter_map(|l| l.split_once(':'))
            .map(|(name, _)| name)
            .collect();
        assert!(
            fields.len() > 50,
            "parsed {} fields; the parser is wrong, not the struct",
            fields.len()
        );

        // Every OTHER devgen source, concatenated. `emit_config.rs` is excluded on purpose:
        // `from_env` names every field, so including it would make the test vacuous.
        fn rust_sources(dir: &std::path::Path, out: &mut String) {
            for entry in std::fs::read_dir(dir).expect("source directory") {
                let path = entry.expect("source entry").path();
                if path.is_dir() {
                    rust_sources(&path, out);
                } else if path.extension().is_some_and(|x| x == "rs")
                    && path.file_name().is_some_and(|n| n != "emit_config.rs")
                {
                    out.push_str(&std::fs::read_to_string(path).expect("Rust source"));
                }
            }
        }
        let mut others = String::new();
        rust_sources(&src_dir, &mut others);
        assert!(!others.is_empty(), "no sibling sources readable");

        // The accessors are the indirect readers: a field is live if either it, or the method
        // that resolves it, is named outside this file.
        let via_method: &[(&str, &str)] = &[
            ("tunedb", "tunedb_root()"),
            ("layers", "layer_cfg()"),
            ("fp8", "any_fp8_weights()"),
            ("w8a8", "any_fp8_weights()"),
            ("w8a16", "any_fp8_weights()"),
            ("gemv_wg_tuning", "gemv_wg_for("),
        ];

        let dead: Vec<&str> = fields
            .iter()
            .copied()
            .filter(|f| !others.contains(&format!(".{f}")))
            .filter(|f| {
                !via_method
                    .iter()
                    .any(|(field, m)| field == f && others.contains(m))
            })
            .collect();
        assert!(
            dead.is_empty(),
            "EmitConfig fields parsed but never read: {dead:?}. A knob that silently does \
             nothing is worse than no knob — either wire it to the code that was supposed to \
             consume it, or delete the field and leave the env var to whoever already reads it \
             (that is what happened to PLOW_BLOCK, PLOW_SEG_PER_OP, PLOW_SEG_CLASS_SLICE, \
             PLOW_L2_PLACE, PLOW_CHAIN_BYPASS, PLOW_ROOT and PLOW_CHECKPOINT). If the reader is \
             a new accessor on EmitConfig, add it to `via_method` above."
        );
    }

    /// THE INVERSE OF [`every_field_has_a_reader`], and the hole it left open.
    ///
    /// That test asks "is every parsed field consumed?". It cannot see the other direction: a
    /// knob implemented as a bare `std::env::var` in `mla.rs` or `lib.rs`, never declared here
    /// at all. Such a knob works — which is exactly why nothing catches it — but it has no
    /// `--emit-*` flag, does not appear in `--help`, and is invisible to anything that records
    /// what produced a blob. The GLM-5.2 / gfx942 campaign added NINETEEN of them before this
    /// test existed.
    ///
    /// Migrating one is mechanical: add the field with its `env =` attribute, add the
    /// `from_env` line, and replace the call site with `emit_config::active().<field>`. Watch
    /// the polarity — several campaign knobs are opt-OUT (`!= Some("0")`), which is NOT the
    /// negation of the `env_bool` helper, since unset must enable.
    #[test]
    fn no_raw_env_reads() {
        // Knobs that legitimately stay raw. Both are deliberate and documented at their site;
        // this list is not a parking spot for new work.
        const ALLOWED: &[(&str, &str)] = &[
            // Owned by `plowc` behind its own `--block`; deliberately NOT an EmitConfig field
            // (see the module header — it was deleted rather than wired).
            ("PLOW_BLOCK", "owned by plowc --block"),
            // Deliberate dual read: env first, `.or(emit_config::active().glm_gf)` second, so an
            // A/B script can repin it mid-process. The config field IS consumed.
            ("PLOW_GLM_GF", "dual read, config field consumed via .or()"),
        ];

        let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let re_start = "std::env::var(\"";
        let mut offenders: Vec<String> = Vec::new();

        for entry in std::fs::read_dir(&src_dir).expect("src dir") {
            let path = entry.expect("entry").path();
            if path.extension().is_none_or(|x| x != "rs") {
                continue;
            }
            if path.file_name().is_some_and(|n| n == "emit_config.rs") {
                continue; // from_env legitimately names every var
            }
            let text = std::fs::read_to_string(&path).expect("source");
            for (lineno, line) in text.lines().enumerate() {
                let Some(pos) = line.find(re_start) else {
                    continue;
                };
                let rest = &line[pos + re_start.len()..];
                let Some(end) = rest.find('"') else { continue };
                let var = &rest[..end];
                if !(var.starts_with("PLOW_") || var.starts_with("GLM_")) {
                    continue;
                }
                if ALLOWED.iter().any(|(a, _)| *a == var) {
                    continue;
                }
                let file = path.file_name().unwrap().to_string_lossy().to_string();
                offenders.push(format!("{file}:{} {var}", lineno + 1));
            }
        }

        assert!(
            offenders.is_empty(),
            "devgen reads these knobs straight from the environment, bypassing EmitConfig: \
             {offenders:?}. A knob that only exists as an env var has no --emit-* flag, is \
             absent from --help, and no build record can show it was set. Declare it in \
             EmitConfig (field + `env =` attribute + a `from_env` line) and read it via \
             `emit_config::active()`. If it genuinely belongs to another crate, add it to \
             ALLOWED with the reason — but prefer migrating."
        );
    }
}
