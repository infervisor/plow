//! `gemma4` — compile the REAL Gemma-4 31B (or 12B) prefill network into a device packet
//! program, straight from the HuggingFace checkpoint.
//!
//! # DEPRECATED
//!
//! Superseded by `plowc --hf-dir <dir>`, which compiles the same checkpoints
//! through the shared driver pipeline. Only built with
//! `--features legacy-gemma-bins`; slated for removal.
//!
//! Reads `config.json` and the safetensors index, and emits packets whose weight tensors
//! are named EXACTLY as the checkpoint names them, so the runtime can bind them by name
//! and hard-fail on anything missing. A silently-absent weight is the worst failure mode
//! in this whole stack: the model still produces fluent text, just wrong text.
//!
//! # The spec, verified against the checkpoint and modeling_gemma4.py — not from memory
//!
//! Every one of these is a silent fluent-but-wrong bug if you get it wrong:
//!
//! * **RMSNorm has NO `+1`.** `x * pow(mean(x^2) + eps, -0.5) * w`, eps INSIDE the power.
//!   Gemma 1/2/3 used `(1 + w)` with zero-init weights; Gemma 4 is ones-init and dropped it.
//! * **Attention scale is 1.0.** There is no `1/sqrt(head_dim)` anywhere — the trained
//!   `q_norm` absorbs it (`self.scaling = 1.0` in the reference).
//! * **`v_norm` is a WEIGHTLESS RMSNorm** over head_dim, applied to V on every layer, and
//!   it has no checkpoint tensor — so it is the easiest thing in the model to omit.
//! * **Full-attention layers have NO `v_proj`** (`attention_k_eq_v: true`). V comes from the
//!   RAW k_proj output: `K = RoPE(k_norm(kv))`, `V = v_norm(kv)`, both from one projection.
//!   Confirmed in the checkpoint: layer 5 ships q/k/o_proj and no v_proj.
//! * **Full layers use `global_head_dim` = 512 and `num_global_key_value_heads` = 4**, not
//!   the sliding layers' 256/16.
//! * **Partial RoPE on full layers**: `rope_angles = int(0.25 * 512 // 2) = 64`, so
//!   `inv_freq[i] = 1e6^(-2i/512)` for i < 64 and **ZERO for i in [64, 256)** — those dims
//!   pass through unrotated (NoPE). Rotated pairs are `(i, i+256)`, not `(i, i+64)`.
//! * **MLP is GeGLU** (gelu_pytorch_tanh), not SwiGLU.
//! * **Sandwich norms**: the residual is added AFTER the post-norm.
//! * **`layer_scalar`** is a learned `[1]` tensor multiplying the whole hidden state at the
//!   end of each layer. We fold it into the second residual's scale — algebraically the
//!   same thing — which means the COMPILER has to read it out of the checkpoint.
//! * **Embedding scale is the BF16-ROUNDED sqrt(hidden)**: 73.5, not 73.3212.
//! * **Tied lm_head**, then `logits = 30 * tanh(logits / 30)`.

use std::path::PathBuf;

use costmodel::hwspec;
use packet::dev::{DevInst, DevOp, TENSOR_NONE};
use packet::devbuild::{Builder, Dep, Model};
use packet::rope::{GenTensor, RopeScale};
use serde_json::Value;

mod checkpoint;
pub mod consolidated;
pub mod cost_inputs;
pub mod gemm_policy;
use checkpoint::{layer_scalars, validate_coverage};
mod attention_prefill_role;
mod block;
mod gemma4_gemm_glu_role;
mod gemma4_w8a8_gemm_glu_role;
mod gen_kernels;
mod library_attention;
mod serve_section;
mod w8a16_prefill_role;
use block::{parse_block, write_block_descriptor};
mod config;
pub mod emit_config;
pub mod hetero;
mod hetero_channel;
pub mod k3;
pub mod kda;
pub mod knob_spec;
use config::*;
mod gptoss;
mod inkling;
mod ladder;
mod mla;
mod muse;
mod qwen35;
mod qwen4;
#[cfg(test)]
mod test_env;
use mla::{glm_emit_block, glm_main, kimi_emit_block, nemotron_emit_block, MlaArch};
mod abi_section;
pub mod asr;
pub mod asr_subsampling;
pub mod codec;
pub mod conformer;
pub mod conv2d;
mod decode_objects;
mod dense_cublaslt;
pub mod dispatch_audit;
mod dspark;
pub mod fish_codec;
mod fish_depth;
pub mod fish_encoder;
mod gemv_decode_role;
pub mod manifest;
pub mod maya2_depth;
pub mod mimi_encoder;
pub mod mm;
pub mod modular;
mod mtp;
mod mxfp4_moe_role;
mod object_requirements;
pub mod pipeline;
mod projection_rewrite;
mod residual_precision;
mod rewrite_lower;
pub mod rnnt;
mod row_decode;
pub mod s3gen;
pub mod segment_resource;
pub mod speaker_encoder;
mod tp_precision;
pub mod tts;
pub mod tune_demand;
pub mod vad;
pub mod voice_cond;
pub mod voxcpm;
pub mod voxcpm_vae;

// # THE `PLOW_*` FLAG AUDIT (target dependence)
//
// Four flags were found that are correct on sm_120 and silently WRONG on gfx950. Each was defined
// when there was one backend; each fails silently rather than loudly on AMD, because AMD's
// dispatch `default:` writes NOTHING while sm_120's is `__trap()`. This is the full sweep, so the
// next person does not repeat it. Flags recorded as neutral are recorded ON PURPOSE.
//
// ## Target-dependent, now gated
//
// | flag | on sm_120 | on gfx950 before the gate | gate |
// |------|-----------|---------------------------|------|
// | `PLOW_FP8` (alone) | emits w8a16, which has a cubin | w8a16 into a w8a8-only arm → null `a_scale` fault | REFUSED (`check_fp8_a_scale_bound`) — ignoring would emit a WRONG packet |
// | `PLOW_L2_PLACE` | per-domain queue windows | formerly overwrote the wave-class tag on a MULTI-SEGMENT program → zero logits | domain now lives independently in flags; ordered kernel-family segments remain intact |
// | `PLOW_UNISEG` | collapses segments, spurious there | destroyed the wave-class split → zero logits, 8.7 ms "prefill" | ignored + warned (`Builder::deny_uniseg`) |
// | `PLOW_PF_LADDER=wave` | rungs from the 128x128 sm_120 tile | AMD tiles differently → mis-tuned rungs (degrades, does not corrupt) | ignored quietly |
//
// REFUSE vs IGNORE is decided by one question: what does the caller get if the flag is dropped? A
// correct packet ⇒ ignore, because that is what they wanted. A wrong packet ⇒ refuse, because
// silently substituting a different computation is the failure mode being eliminated.
//
// ## Not a vendor gate — a PAIRED value, fixed by rendering both spellings
//
// `PLOW_FA_GF_FULL` must equal the kernel's constant of the same name. Setting it moved only the
// packet half because `backend_nvcc` rendered the sm_120 spelling and nothing rendered the AMD
// one; `backend_gfx950` now does. Gating would have been the wrong fix — the flag is meaningful on
// both targets, it was the RENDERING that was one-sided.
//
// ## Covered by construction, not by a per-flag gate
//
// `PLOW_FUSE_ARGMAX` emits `GEMV_ARGMAX`, which has no AMD arm — a decode would have argmaxed an
// untouched buffer and returned token 0 forever. So would the `PLOW_GEMMA_MOE_ROUTER_*` /
// `PLOW_GEMMA_MOE_TAIL_FUSE` family, whose opcodes (61-77) are absent wholesale. Gating each is
// whack-a-mole; `check_gfx950_opcode_coverage` checks the emitted STREAM against what the target
// dispatches, so any flag that reaches for a missing arm is caught whatever its name.
//
// ## Verified vendor-NEUTRAL (do not re-audit)
//
// * opcode-changing, but every op has an AMD arm: `PLOW_NO_FUSE_QKV`, `PLOW_FP8_HEAD`,
//   `PLOW_MX4_HEAD`, `PLOW_FP8_KV`, `PLOW_FP8_KV_FULL`, `PLOW_MXFP4`, `PLOW_MLA_PREFILL`,
//   `PLOW_MOE_PREFILL`, `PLOW_GLM_DSA`, `PLOW_GLM_FUSE_A/_G/_B1`, `GLM_GROUP`;
// * tuning constants carried in an existing instruction field, read identically by both
//   interpreters: `PLOW_NS_MUL`, `PLOW_NS_ABS`, `PLOW_NS_FULL_ABS`, `PLOW_GLM_GF`, `PLOW_MLA_NS`,
//   `PLOW_MAX_CHUNK`, `PLOW_DECODE_BATCH`. (`PLOW_NS_FULL_ABS`'s comment cites an sm_120 part —
//   that records where it was MEASURED, not a target dependence.)
// * structure, but geometry-driven rather than ISA-driven: `GLM_EP`, `GLM_MOE_CORESIDENT`,
//   `PLOW_XR_CUS`, `PLOW_SEG_CLASS_SLICE`;
// * compiler-side only, never in the packet: `PLOW_ROOT`, `PLOW_BLOCK`, `PLOW_SKIP_COVERAGE`,
//   `GLM_FULL`, `GLM_LAYER`, `GLM_NLAYERS`.
//
// ## The inverse case, worth knowing
//
// `PLOW_DECODE_TILED` is AMD-only: it emits prefill opcodes into the decode bucket, and the sm_120
// interpreter traps on every one of them. It is documented as such and needs no gate — a trap is
// the loud failure. `PLOW_PF_GEMV_HEAD` is the other correctly-handled one: default-on where the
// arm exists, opt-in where it does not.

mod dense_declare;
mod dense_gqa;
mod dense_phase;
mod tile_select;

use dense_declare::*;
pub(crate) use dense_declare::{
    arch_geometry, dec_stage_halves, emit_xall_gather, emit_xalltoall_heads, emit_xreduce_scatter,
    gm_lds_halves, with_always_rung, ALWAYS_RUNG, GV_NORM_SCRATCH, PLOW_THREADS, RN_REG,
};
pub use dense_gqa::target_is_cpu;
use dense_gqa::*;
pub(crate) use dense_gqa::{
    report_dispatch_audit, report_segment_resource, require_mla_geometry, require_mla_rope,
    require_moe_groups, require_moe_topk, MLA_DK, MLA_FOLD_VEC, MOE_MAX_TOPK,
};
use dense_phase::*;
use tile_select::*;
pub(crate) use tile_select::{
    attention_decode_ns, emit_is_amd, emit_is_apple, fa_gf_full, fuse_kv_hnr_target_supported,
    gemm_family_ops, gemm_tile_of, nv_decode_merge_fold, odd_group_gf, pick_gemm_emit_plan,
    select_amd_moe_decode_route, with_emit_target_amd,
};
pub use tile_select::{
    gemm_lds_bytes, gemm_lds_bytes_buffered, gfx950_c8_is_measured_winner, gfx950_measured_rungs,
    gfx950_prefill_tile, gfx950_prefill_tile_tier, glu_fusion_wins_mxfp4,
    install_gfx950_gemv_cases, measured_policy_requests, mla_layout_requests, set_amd_target,
    set_amd_target_for, stage_buffers, tile_cost,
};

/// Everything the device-blob emitter needs from the caller. The `PLOW_*`
/// environment knobs (fp8, uniseg, decode-batch, …) are still read inside the
/// emit paths exactly as before; this struct carries only what used to be
/// positional/named CLI arguments so plowc and the legacy `gemma4` bin can both
/// drive the same code.
#[derive(Clone, Debug)]
pub struct EmitArgs {
    /// HuggingFace checkpoint directory (config.json + safetensors).
    pub dir: PathBuf,
    /// Max context tokens the program is compiled for.
    pub ctx: u32,
    /// Output `.pkt` path (a `block.json`/sidecar may be written next to it).
    pub out: String,
    /// Target executor (SM/CU) count.
    pub n_cu: u32,
    /// Tensor-parallel degree (>= 1).
    pub tp: u32,
    /// `--block l` or `l..r` (env `PLOW_BLOCK` fallback): single-block extract.
    pub block_spec: Option<String>,
    /// `--embed-cubin`: interpreter cubin embedded as a blob section.
    pub embed_cubin: Option<String>,
    /// `--embed-hsaco`: interpreter hsaco embedded as a blob section.
    pub embed_hsaco: Option<String>,
    /// Declare the RoPE tables as recipes the runtime materialises (v7 blob)
    /// instead of expanding them into the init section. On by default; the C
    /// harnesses under `runtime/tests/` need it off — see [`Model::bake_gen`].
    pub rope_gen: bool,
    /// `PLOW_L2_PLACE` (née `PLOW_L2_PLACE`): the target's L2 partition geometry from
    /// `hwspec::GpuSpec::l2_partitioning`, plus its workgroup->domain map. `Some` groups the
    /// device blob's global-queue stream by L2 domain (via [`packet::devbuild::Builder`]'s
    /// `seg`-as-domain), so a physical-SM-aware interp pulls its domain's packets. `None` ⇒
    /// byte-identical. Dense-GQA path only. See the design notes.
    pub l2_layout: Option<packet::devbuild::L2Layout>,
    /// Target GPU spec name (e.g. `"H100 SXM5"`), stamped into the blob header as
    /// [`packet::devbuild::gpu_fingerprint`] so the runtime can warn on a GPU
    /// mismatch. Empty ⇒ unknown (check skipped). Set by plowc from `--gpu`.
    pub gpu: String,
    /// Target ISA for the `build.json` manifest (`"sm_120a"`, `"gfx950"`, …).
    /// METADATA ONLY: it changes nothing about the emitted blob — it is carried
    /// so the manifest says which toolchain a backend should render flags for.
    /// Empty ⇒ the manifest is not written (the legacy `gemma4` CLI).
    pub arch: String,
    /// Unified emit-time config. `Some` when driven by the new `plowc` CLI;
    /// `None` from the legacy `gemma4` `from_cli` path (env-var fallback).
    pub emit_cfg: Option<emit_config::EmitConfig>,
    /// Fusion candidates derived from the complete operator graph. Empty for
    /// legacy/direct callers; no model name participates in these decisions.
    pub whole_graph_fusions: WholeGraphFusionDecisions,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WholeGraphFusionDecisions {
    pub tp: u32,
    pub parallel_linear2: Vec<ParallelLinear2Decision>,
    /// `PLOW_EMIT_REWRITE`: the egglog rewrite's fused sites over the complete graph. Ignored
    /// with the knob off.
    pub rewrite_sites: Option<RewriteSites>,
    /// `PLOW_EMIT_REWRITE` for `codec.pkt` (`PLOW_TTS_CODEC_DIR`): the fused sites of the codec
    /// export's own graph. `None` keeps `codec`'s hand fusions.
    pub codec_sites: Option<RewriteSites>,
    /// The same for `s3gen.pkt` (`PLOW_TTS_VOCODER_DIR`).
    pub vocoder_sites: Option<RewriteSites>,
}

/// Fused kind → the checkpoint weight names anchoring its instances (`rewrite::FusedSites`).
pub type RewriteSites = std::collections::BTreeMap<String, std::collections::BTreeSet<String>>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParallelLinear2Decision {
    pub n0: u32,
    pub n1: u32,
    pub k: u32,
    pub instances: usize,
    /// Qualification is separate from structural eligibility. The compiler
    /// carries candidates immediately, but production emission stays unchanged
    /// until the exact full-token/performance gate promotes the shape.
    pub qualified: bool,
}

static WHOLE_GRAPH_FUSIONS: std::sync::atomic::AtomicPtr<WholeGraphFusionDecisions> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

fn install_whole_graph_fusions(decisions: WholeGraphFusionDecisions) {
    let ptr = Box::into_raw(Box::new(decisions));
    WHOLE_GRAPH_FUSIONS.store(ptr, std::sync::atomic::Ordering::Release);
}

/// `(codec, vocoder)` fused sites of [`WholeGraphFusionDecisions`], once installed.
fn whole_graph_audio_sites() -> (Option<&'static RewriteSites>, Option<&'static RewriteSites>) {
    let ptr = WHOLE_GRAPH_FUSIONS.load(std::sync::atomic::Ordering::Acquire);
    if ptr.is_null() {
        return (None, None);
    }
    // SAFETY: as `whole_graph_parallel_linear2`: installed once per compile, never freed.
    let decisions: &'static WholeGraphFusionDecisions = unsafe { &*ptr };
    (
        decisions.codec_sites.as_ref(),
        decisions.vocoder_sites.as_ref(),
    )
}

pub(crate) fn whole_graph_parallel_linear2(n0: u32, n1_local: u32, k: u32) -> bool {
    let ptr = WHOLE_GRAPH_FUSIONS.load(std::sync::atomic::Ordering::Acquire);
    if ptr.is_null() {
        return false;
    }
    // SAFETY: install stores Box::into_raw and deliberately never frees it,
    // matching emit_config's process-wide per-compile snapshot.
    let decisions = unsafe { &*ptr };
    decisions.parallel_linear2.iter().any(|d| {
        d.qualified
            && d.n0 == n0
            && d.n1 == n1_local.saturating_mul(decisions.tp)
            && d.k == k
            && d.instances > 0
    })
}

/// What the verification gate actually DID, recorded verbatim in `build.json`.
///
/// A SKIPPED GATE IS INDISTINGUISHABLE FROM A PASSING ONE unless the artifact
/// says which happened. That is this repo's signature failure — `tuning.tier`
/// reported `portable` both when the analytical model was chosen and when no
/// measurement had ever been taken, and the resulting GLM prefill numbers were
/// meaningless for a long time before anyone noticed. A warning line in a build
/// log is not a defence: the log is gone by the time someone asks "was this
/// blob verified?". The blob's own manifest has to answer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LeanReport {
    /// A Lean ordering certificate was obtained for EVERY program in the blob.
    pub verified: bool,
    /// The Lean lower-bound oracle ran and reported.
    pub oracle: bool,
    /// Checkpoint A: rewrite rule soundness verified in Lean.
    pub rewrite_verified: bool,
    /// Why `verified`/`oracle`/`rewrite_verified` are false. `None` only when all are true.
    ///
    /// Never `Some` because verification FAILED — a rejection aborts emission,
    /// so no blob with a rejected program is ever written and no manifest for
    /// one can exist.
    pub reason: Option<String>,
    /// Modular block lean summary if modular blocks are present.
    pub modular_summary: Option<plow_asset::ModularLeanSummary>,
    /// Modular blocks detailed certificates if present.
    pub modular_blocks: Vec<plow_asset::ModularBlockProg>,
    pub compile_checks: Vec<plow_asset::certificates::CompileCheckReceipt>,
    pub logical_effect_gaps: Vec<(usize, String)>,
    pub dependency_binding_gaps: Vec<(usize, String)>,
}

impl LeanReport {
    /// The gate did not run, for `reason`.
    pub fn skipped(reason: impl Into<String>) -> LeanReport {
        LeanReport {
            verified: false,
            oracle: false,
            rewrite_verified: false,
            reason: Some(reason.into()),
            modular_summary: None,
            modular_blocks: Vec::new(),
            compile_checks: Vec::new(),
            logical_effect_gaps: Vec::new(),
            dependency_binding_gaps: Vec::new(),
        }
    }
}

pub(crate) fn write_lean_receipts(packet: &std::path::Path, lean: &LeanReport) {
    use plow_asset::certificates::{PacketCheckReceipts, PACKET_CHECKS_FILE};
    let bytes = std::fs::read(packet).expect("read emitted packet for check binding");
    let compiler = std::fs::read(std::env::current_exe().expect("compiler executable path"))
        .expect("read compiler executable for check binding");
    let receipts = PacketCheckReceipts {
        schema: 1,
        packet_sha256: plow_asset::decode_objects::image_sha256(&bytes),
        compiler_sha256: plow_asset::decode_objects::image_sha256(&compiler),
        checks: lean.compile_checks.clone(),
    };
    receipts
        .validate_packet(&plow_asset::decode_objects::image_sha256(&bytes))
        .expect("compiler check receipt binding");
    let path = packet.with_file_name(PACKET_CHECKS_FILE);
    std::fs::write(
        &path,
        serde_json::to_vec(&receipts).expect("serialize compiler checks"),
    )
    .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
}

/// Batch runner for sidecar-packet obligations: `(checkpoint, payload)` requests in, the
/// certificates (as JSON) and the verifier digest out. `Ok(None)` = verifier not runnable.
pub type SidecarVerifier = Box<
    dyn Fn(
            &[(&'static str, serde_json::Value)],
        ) -> Result<Option<(Vec<serde_json::Value>, String)>, String>
        + Send,
>;

static SIDECAR_VERIFIER: std::sync::Mutex<Option<SidecarVerifier>> = std::sync::Mutex::new(None);

/// Checkpoint D (logical tensor effects) for every sidecar packet (`encoder.pkt`, `codec.pkt`,
/// `s3gen.pkt`) emitted later in this process. Not installed = those packets are not checked.
pub fn install_sidecar_verifier(verify: SidecarVerifier) {
    *SIDECAR_VERIFIER.lock().unwrap_or_else(|e| e.into_inner()) = Some(verify);
}

/// The sidecar's logical-effect obligations (one Lean check per distinct obligation), verified
/// BEFORE its blob is written (a rejection aborts emission), then the blob and
/// `<stem>.lean-checks.json`.
pub fn write_sidecar_packet(
    path: &std::path::Path,
    model: &packet::devbuild::Model,
    sections: &[packet::devbuild::SectionData],
) {
    use plow_asset::certificates::{
        request_sha256, CompileCheckReceipt, SemanticScope, SidecarCheckReceipts,
    };
    let name = path.display();
    let mut requests: Vec<(&'static str, serde_json::Value)> = Vec::new();
    let mut digests = std::collections::HashMap::new();
    let mut program_checks = Vec::new();
    let mut first_program = Vec::new();
    plow_asset::program::with_model(model, |packet| {
        for program in 0..packet.programs.len() {
            match plow_asset::logical_effects::obligation(packet, program) {
                Ok(request) => {
                    let digest = request_sha256(&request).expect("request digest");
                    let index = *digests.entry(digest).or_insert_with(|| {
                        requests.push(("D", request));
                        first_program.push(program);
                        requests.len() - 1
                    });
                    program_checks.push(Some(index));
                }
                Err(reason) => {
                    eprintln!("  {name}: program {program} logical effects NOT checked: {reason}");
                    program_checks.push(None);
                }
            }
        }
    });
    let verdict = match SIDECAR_VERIFIER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
    {
        None => Err("no sidecar verifier installed"),
        Some(verify) => match verify(&requests) {
            Ok(Some(result)) => Ok(result),
            Ok(None) => Err("verifier not runnable"),
            Err(error) => panic!("{name}: logical effects batch failed: {error}"),
        },
    };
    let checks_path = plow_asset::certificates::sidecar_checks_file(path);
    let receipts = match verdict {
        Err(reason) => {
            eprintln!("  {name}: Lean checks skipped ({reason}); not verified");
            None
        }
        Ok((certs, verifier_sha256)) => {
            assert_eq!(certs.len(), requests.len(), "{name}: certificate count");
            let mut checks = Vec::new();
            for ((cert, (checkpoint, request)), program) in
                certs.into_iter().zip(requests).zip(first_program)
            {
                if cert.get("ok").and_then(serde_json::Value::as_bool) != Some(true) {
                    panic!(
                        "{name}: program {program}: logical tensor effects REJECTED: {}",
                        cert.get("reason")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("")
                    );
                }
                checks.push(CompileCheckReceipt {
                    program: Some(program),
                    scope: SemanticScope::LogicalTensorEffects,
                    checkpoint: checkpoint.into(),
                    request_sha256: request_sha256(&request).expect("request digest"),
                    verifier_sha256: verifier_sha256.clone(),
                    request,
                    response: cert,
                });
            }
            eprintln!(
                "  {name}: logical tensor effects Lean-checked for {} of {} programs ({} distinct)",
                program_checks.iter().flatten().count(),
                program_checks.len(),
                checks.len()
            );
            Some((checks, program_checks))
        }
    };
    let mut sections = sections.to_vec();
    abi_section::append(model, &mut sections, "", "");
    if checkpoint::header_only_used() {
        sections.push(plow_asset::structure_only::section());
    }
    let blob = model.to_blob_v6(&sections);
    std::fs::write(path, &blob).unwrap_or_else(|error| panic!("{name}: {error}"));
    let Some((checks, program_checks)) = receipts else {
        // A stale file would describe an older blob.
        let _ = std::fs::remove_file(&checks_path);
        return;
    };
    let compiler = std::fs::read(std::env::current_exe().expect("compiler executable path"))
        .expect("read compiler executable for check binding");
    let receipts = SidecarCheckReceipts {
        schema: 1,
        packet_sha256: plow_asset::decode_objects::image_sha256(&blob),
        compiler_sha256: plow_asset::decode_objects::image_sha256(&compiler),
        checks,
        program_checks,
    };
    receipts
        .validate_packet(&plow_asset::decode_objects::image_sha256(&blob))
        .expect("sidecar check receipt binding");
    std::fs::write(
        &checks_path,
        serde_json::to_vec(&receipts).expect("serialize sidecar checks"),
    )
    .unwrap_or_else(|error| panic!("{}: {error}", checks_path.display()));
}

/// Read-only verification hook for [`run_verified`], called with the finished
/// [`packet::devbuild::Model`] immediately before the blob is written
/// (dense-GQA path only for now). An `Err` ABORTS emission.
///
/// `Ok` carries a [`LeanReport`] rather than `()`: the hook is allowed to
/// decline to run (no verifier binary on this machine) and the caller must be
/// able to tell that apart from a clean pass. Reserve `Err` for a verifier that
/// looked at the program and REJECTED it.
pub type VerifyHook = Box<dyn Fn(&packet::devbuild::Model) -> Result<LeanReport, String>>;

/// A hook that runs nothing and says so. Lets a caller keep the "always supply
/// a hook" shape so the *reason* for skipping is authored where it is known,
/// instead of the manifest having to guess from a `None`.
/// The decode-object LDS arena in halves for the ACTIVE emit target — the bound
/// the LdsFitSound checkpoint (plow_verify checkpoint G) verifies every staged
/// GEMV instance against. Public so the plowc verify hook can hand the Lean
/// side the same number the emitter's fusion gate used.
pub fn decode_arena_halves() -> u64 {
    gm_lds_halves()
}

pub fn skip_hook(reason: impl Into<String>) -> VerifyHook {
    let r = reason.into();
    Box::new(move |_| Ok(LeanReport::skipped(r.clone())))
}

/// Run the verification gate against the finished model, THE ONE WAY.
///
/// Every emit path calls this immediately before `std::fs::write` of the blob,
/// so "verified" means the same thing on all of them and a new emitter cannot
/// quietly acquire a different policy. `Err` is a rejection and is fatal; a
/// missing verifier is the hook's problem and arrives as `Ok(skipped)`.
pub(crate) fn apply_verify_gate(
    m: &packet::devbuild::Model,
    verify: Option<&VerifyHook>,
) -> LeanReport {
    let stray = emit_config::rung::unconsumed();
    assert!(
        stray.is_empty(),
        "PLOW_EMIT_RUNG_ENV overrides {stray:?} match no rung this emit lowered (buckets {:?}); \
         a typo'd width, or a model family that does not lower per rung",
        m.prog_t
            .iter()
            .map(|&t| packet::devbuild::program_rows(t))
            .collect::<Vec<_>>()
    );
    knob_spec::gate();
    match verify {
        Some(v) => match v(m) {
            Ok(r) => r,
            Err(e) => panic!("devblob verification rejected the emitted program: {e}"),
        },
        None => LeanReport::skipped("no verification hook supplied by the caller"),
    }
}

impl EmitArgs {
    /// Parse the legacy `gemma4`/`tinygemma` CLI: named flags anywhere, then
    /// positional `<model-dir> <max_ctx> <out.pkt> [n_cu]`. `PLOW_BLOCK` is the
    /// `--block` fallback. Preserved verbatim so the two entry points agree.
    pub fn from_cli(argv: impl Iterator<Item = String>) -> EmitArgs {
        let mut tp: u32 = 1;
        let mut embed_cubin: Option<String> = None;
        let mut embed_hsaco: Option<String> = None;
        let mut block_spec: Option<String> =
            std::env::var("PLOW_BLOCK").ok().filter(|s| !s.is_empty());
        let mut pos: Vec<String> = Vec::new();
        let mut it = argv;
        while let Some(a) = it.next() {
            match a.as_str() {
                "--tp" => {
                    tp = it
                        .next()
                        .expect("--tp needs a value")
                        .parse()
                        .expect("--tp N")
                }
                s if s.starts_with("--tp=") => tp = s[5..].parse().expect("--tp=N"),
                "--block" => {
                    block_spec = Some(it.next().expect("--block needs a value (l or l..r)"));
                }
                s if s.starts_with("--block=") => {
                    block_spec = Some(s["--block=".len()..].to_string());
                }
                "--embed-cubin" => {
                    embed_cubin = Some(it.next().expect("--embed-cubin needs a path"));
                }
                s if s.starts_with("--embed-cubin=") => {
                    embed_cubin = Some(s["--embed-cubin=".len()..].to_string());
                }
                "--embed-hsaco" => {
                    embed_hsaco = Some(it.next().expect("--embed-hsaco needs a path"));
                }
                s if s.starts_with("--embed-hsaco=") => {
                    embed_hsaco = Some(s["--embed-hsaco=".len()..].to_string());
                }
                _ => pos.push(a),
            }
        }
        let mut pa = pos.into_iter();
        let dir = PathBuf::from(
            pa.next()
                .expect("usage: gemma4 [--tp N] [--embed-cubin <path>] [--embed-hsaco <path>] <model-dir> <max_ctx> <out.pkt> [n_cu]"),
        );
        let ctx: u32 = pa.next().expect("max_ctx").parse().unwrap();
        let out = pa.next().unwrap_or_else(|| "gemma4.pkt".into());
        let n_cu: u32 = pa.next().and_then(|s| s.parse().ok()).unwrap_or(256);
        EmitArgs {
            dir,
            ctx,
            out,
            n_cu,
            tp,
            block_spec,
            embed_cubin,
            embed_hsaco,
            rope_gen: true,
            l2_layout: None,
            gpu: String::new(),
            arch: String::new(),
            emit_cfg: None,
            whole_graph_fusions: WholeGraphFusionDecisions::default(),
        }
    }
}

fn ecfg_multimodal() -> bool {
    emit_config::active().multimodal
}

/// `in.mm_table` entries for `c.mm_slab_rows` slab rows (load factor at most 1/2).
fn mm_table_capacity(c: &Cfg) -> u32 {
    (2 * c.mm_slab_rows).next_power_of_two()
}

/// Uniform surface for lowering a checkpoint into a PLOWDEV program set, per model
/// family. Phase 0: only the dense-GQA family
/// implements it, and only the `emit_phase` call sites are routed through it —
/// `declare`/orchestration and the GLM/Nemotron families move behind it in later
/// phases, at which point these signatures generalize. Behavior is byte-identical
/// to the free-function calls it forwards to (guarded by the dense goldens).
trait DevblobEmitter {
    /// Emit one prefill bucket program (`t` rows) into `b`.
    fn emit_prefill(&self, b: &mut Builder, t: u32);
    /// Emit the decode program into `b`; `kv_rows` collects the KV-write inst indices.
    fn emit_decode(&self, b: &mut Builder, dbatch: u32, dmode: Mode, kv_rows: &mut Vec<u32>);
}

/// Dense GQA (Gemma / Llama / Qwen). Arch is DATA (`Cfg.arch` switches), so ONE
/// emitter covers all three; it forwards to the shared `emit_phase`. See the
/// "one DenseGqaEmitter" design decision in the design notes.
/// Mint registry for `GEN_TMAP_BF16` descriptor tensors (sm_90a TMA prefill GEMM,
/// `PLOW_TMA_GEMM=1`). Handles are GLOBAL — `base` (the declare()-time tensor count) plus
/// the mint index — because each program's Builder adopts a clone of the declared list
/// and drops mid-emission decls at finish. `run_verified` extends the Model's
/// tensors/gen from here after every program is emitted, so all programs agree on the
/// same handles and the blob carries each map exactly once.
#[derive(Default)]
struct TmapMint {
    base: u32,
    decls: Vec<(String, GenTensor)>,
    memo: std::collections::HashMap<(u32, u32, u32), u32>,
}

impl TmapMint {
    /// `e4m3`: the target is a `[rows][k]` e4m3 tensor (GEN_TMAP_E4M3, inner box 128);
    /// else bf16 (GEN_TMAP_BF16, inner box 64). A tensor has ONE dtype, so the memo key
    /// does not need the kind.
    fn handle(&mut self, target: u32, rows: u32, k: u32, e4m3: bool) -> u32 {
        if let Some(&h) = self.memo.get(&(target, rows, k)) {
            return h;
        }
        let h = self.base + self.decls.len() as u32;
        let mut g = if e4m3 {
            GenTensor::tmap_e4m3(target, rows, k, 128)
        } else {
            GenTensor::tmap_bf16(target, rows, k, 128)
        };
        g.tensor = h; // tensor_gen would have patched this; we are our own declarer
        self.decls.push((format!("tmap.{target}.{rows}x{k}"), g));
        self.memo.insert((target, rows, k), h);
        h
    }

    /// A `GEN_TMAP_KV_PAIR` (256 B: K map + V map) for the flash-prefill TMA stager.
    /// Memoised on the (K, V) tensor pair and box rows. Reserved high row keys distinguish
    /// pair descriptors from rank-2 tensor maps.
    fn kv_pair(&mut self, kt: u32, vt: u32, ring: u32, hd: u32, nkv: u32, box_rows: u32) -> u32 {
        let key = (kt, vt, u32::MAX - box_rows);
        if let Some(&h) = self.memo.get(&key) {
            return h;
        }
        let h = self.base + self.decls.len() as u32;
        let mut g = GenTensor::tmap_kv_pair_box(kt, vt, ring, hd, nkv, box_rows);
        g.tensor = h;
        self.decls.push((format!("tmap.kv.{kt}"), g));
        self.memo.insert(key, h);
        h
    }
}

struct DenseGqaEmitter<'a> {
    c: &'a Cfg,
    ls: &'a [f32],
    /// Declared tensor-handle bundle (owned; produced by `declare` in [`Self::new`]).
    tn: Tn,
    n_cu: u32,
    ctx: u32,
    fp8: bool,
    w8a8: bool,
    fp8_kv: bool,
    fp8_kv_full: bool,
    block: std::ops::Range<usize>,
    block_mode: bool,
    /// Target is AMD. Set from `--arch`/`--gpu` at construction; reaches only `pf_gemv_head`.
    amd: bool,
    /// See [`TmapMint`]. RefCell: `emit_prefill`/`emit_decode` take `&self`.
    tmaps: std::cell::RefCell<TmapMint>,
    /// Heterogeneous prefill (see `hetero.rs`): armed per program by `emit_dense_gqa`, drained after.
    hetero_on: std::cell::Cell<bool>,
    hetero: std::cell::RefCell<hetero::ProgCollector>,
    channel: std::cell::RefCell<Vec<plow_asset::hetero_channel::Span>>,
}

impl<'a> DenseGqaEmitter<'a> {
    /// Phase 1: the emitter owns the dense tensor declaration. Runs `declare`
    /// into a fresh Builder and returns the emitter plus the declared tensor decls
    /// + gen recipes the `Model` needs. Byte-identical to the old inline `declare`
    /// call (same args, same order).
    #[allow(clippy::too_many_arguments)]
    fn new(
        c: &'a Cfg,
        ls: &'a [f32],
        n_cu: u32,
        ctx: u32,
        fp8: bool,
        w8a8: bool,
        fp8_kv: bool,
        fp8_kv_full: bool,
        block: std::ops::Range<usize>,
        block_mode: bool,
        ns_pre: u32,
        dbatch: u32,
        moe_pf: bool,
        amd: bool,
    ) -> (Self, Vec<packet::devbuild::TensorDecl>, Vec<GenTensor>) {
        let mut tb = Builder::new(n_cu);
        // NRN2 -> q/k/v fold (op 30 i3, gemv_nrn_lds): Gemma dense fp8 decode, AMD arm only.
        // The env kill-switch mirrors PLOW_NO_FUSE_QKV; the op-115 opt-in disables it because
        // the fused QKV packet has no free slots to carry the fold.
        // Not on NVIDIA: the bf16 fold arms decode garbage on the H100 (nvcc hoists a barrier
        // across the __restrict__ arena), and the CPU / Metal / fp8 Gemv arms do not read it.
        let nrn_fold = amd
            // gfx942 only: the op-30 fold arm (gemv_nrn_lds) is new in this branch's
            // op_gemm.h, and there is no marker-symbol check to refuse a pre-fold gfx950
            // object served against a folded blob (an old object reads t1=xr — the raw
            // un-normed residual — and decodes fluent garbage). gfx950 keeps main's
            // emission until the fold is measured there and a marker check lands.
            && amd_target::active().1 == hwspec::IsaLevel::Gfx942
            && fp8
            && c.arch.is_gemma()
            && !c.moe
            && !emit_config::active().no_fuse_nrn
            && !emit_config::active().fuse_qkv_fp8;
        // [MERGE-FOLD] opt-in (PLOW_FUSE_MERGE=1) and rides the NRF packet's spare bits, so it
        // additionally requires the hnr fold's per-layer gates at emit time — this flag only
        // declares the counter tensor. Same arch scoping as nrn_fold (gfx942, measured there).
        let merge_fold = (amd
            && amd_target::active().1 == hwspec::IsaLevel::Gfx942
            && fp8
            && c.arch.is_gemma()
            && !c.moe
            && emit_config::active().fuse_hnr
            && emit_config::active().fuse_merge)
            || nv_decode_merge_fold(c, fp8_kv);
        let tn = declare(
            &mut tb,
            c,
            ctx,
            ns_pre,
            fp8,
            w8a8,
            fp8_kv,
            fp8_kv_full,
            dbatch,
            moe_pf,
            block.clone(),
            nrn_fold,
            merge_fold,
        );
        let tensors = tb.tensors();
        let gen = tb.gen_tensors();
        let e = DenseGqaEmitter {
            c,
            ls,
            tn,
            n_cu,
            ctx,
            fp8,
            w8a8,
            fp8_kv,
            fp8_kv_full,
            block,
            block_mode,
            amd,
            tmaps: std::cell::RefCell::new(TmapMint {
                base: tensors.len() as u32,
                ..Default::default()
            }),
            hetero_on: std::cell::Cell::new(false),
            hetero: std::cell::RefCell::new(hetero::ProgCollector::default()),
            channel: std::cell::RefCell::new(Vec::new()),
        };
        (e, tensors, gen)
    }

    /// Drain the [`TmapMint`] registry into `(decls, gen)` for the Model tables.
    /// Call AFTER every program is emitted.
    fn take_tmaps(&self) -> (Vec<packet::devbuild::TensorDecl>, Vec<GenTensor>) {
        let mint = std::mem::take(&mut *self.tmaps.borrow_mut());
        let mut decls = Vec::with_capacity(mint.decls.len());
        let mut gens = Vec::with_capacity(mint.decls.len());
        for (name, g) in mint.decls {
            decls.push(packet::devbuild::TensorDecl {
                name,
                bytes: g.byte_len(),
                init: None,
            });
            gens.push(g);
        }
        (decls, gens)
    }

    /// The `hetero.json` sidecar (see `hetero.rs`): activation/weight tensor NAMES so the runtime
    /// binds by name, plus the per-program lane plans collected during `emit_prefill`.
    fn hetero_plan(
        &self,
        programs: Vec<hetero::ProgPlan>,
        tensors: &[packet::devbuild::TensorDecl],
        fp8: bool,
    ) -> hetero::HeteroPlan {
        use plow_asset::hetero::WeightEncoding;
        let mx4 = mx4_prefill_on();
        let name = |h: u32| tensors[h as usize].name.clone();
        let opt = |h: u32| (h != TENSOR_NONE).then(|| name(h));
        let n = &self.tn;
        let c = self.c;
        let split = hetero::RowSplit::from_env().unwrap_or_default();
        hetero::HeteroPlan {
            schema: plow_asset::hetero::SCHEMA.into(),
            arch: format!("{:?}", c.arch).to_ascii_lowercase(),
            hidden: c.hidden,
            inter: c.inter,
            qd: c.heads * c.hd_full,
            kd: c.kvh_full * c.hd_full,
            eps: c.eps,
            mlp_act: c.mlp_act,
            fp8,
            weight_encoding: if mx4 {
                WeightEncoding::Mxfp4
            } else if fp8 {
                WeightEncoding::Fp8
            } else {
                WeightEncoding::Bf16
            },
            ane_pct: split.ane_pct,
            cpu_pct: split.cpu_pct,
            tensors: hetero::ActTensors {
                x: name(n.x),
                hn: name(n.hn),
                qg: name(n.qg),
                kg: name(n.kg),
                vg: name(n.vg),
                at: name(n.at),
                og: name(n.og),
                fu: name(n.fu),
                dg: name(n.dg),
            },
            layers: n
                .lw
                .iter()
                .map(|w| hetero::LayerWeights {
                    g_in: name(w.g_in),
                    g_pa: name(w.g_pa),
                    wq: name(if fp8 || mx4 { w.wq8 } else { w.wq }),
                    wk: name(if fp8 || mx4 { w.wk8 } else { w.wk }),
                    wv: name(if fp8 || mx4 { w.wv8 } else { w.wv }),
                    wo: name(if fp8 || mx4 { w.wo8 } else { w.wo }),
                    wg: name(if fp8 || mx4 { w.wg8 } else { w.wg }),
                    wu: name(if fp8 || mx4 { w.wu8 } else { w.wu }),
                    wd: name(if fp8 || mx4 { w.wd8 } else { w.wd }),
                    sq: opt(w.sq),
                    sk: opt(w.sk),
                    sv: opt(w.sv),
                    so: opt(w.so),
                    sg: opt(w.sg),
                    su: opt(w.su),
                    sd: opt(w.sd),
                })
                .collect(),
            programs,
        }
    }
}

impl DevblobEmitter for DenseGqaEmitter<'_> {
    fn emit_prefill(&self, b: &mut Builder, t: u32) {
        let mut dummy = Vec::new();
        emit_phase(
            b,
            self.c,
            self.ls,
            &self.tn,
            t,
            self.ctx,
            Mode::Prefill,
            self.n_cu,
            &mut dummy,
            self.fp8,
            self.w8a8,
            self.fp8_kv,
            self.fp8_kv_full,
            self.block.clone(),
            self.block_mode,
            self.amd,
            &self.tmaps,
            self.hetero_on.get().then_some(&self.hetero),
            (emit_config::active().ane_mlp_channels.is_some() && t == 128).then_some(&self.channel),
        );
    }
    fn emit_decode(&self, b: &mut Builder, dbatch: u32, dmode: Mode, kv_rows: &mut Vec<u32>) {
        let w8a8 = self.fp8 && emit_config::active().decode_cublaslt_at(dbatch);
        emit_phase(
            b,
            self.c,
            self.ls,
            &self.tn,
            dbatch,
            self.ctx,
            dmode,
            self.n_cu,
            kv_rows,
            self.fp8,
            w8a8,
            self.fp8_kv,
            self.fp8_kv_full,
            self.block.clone(),
            self.block_mode,
            self.amd,
            &self.tmaps,
            None,
            None,
        );
    }
}

/// Compile a checkpoint into a PLOWDEV device blob at `args.out`. This is the
/// former `gemma4` binary's `main`, verbatim below the argument parsing — the
/// same arch dispatch, the same env knobs, the same byte output.
pub fn run(args: EmitArgs) {
    run_verified(args, None)
}

#[derive(Clone, Copy)]
struct EmitCapabilities {
    /// Gemma dense families. Kept separate from `dense_packet_contracts`: a
    /// shape-qualified Gemma recipe must not silently become a Llama/Qwen one.
    gemma: bool,
    dense_packet_contracts: bool,
    decode_objects: bool,
    cublaslt_decode: bool,
    decode_ladder: bool,
    /// The emitter carries the AMD packed-prefill SIBLING topology (`mla::glm_emit_full`'s
    /// second pass): every dense prefill bucket a second time with family-pure norm/flash
    /// segments, which is what lets the serve mux pack several requests' spans into one rung.
    packed_prefill_siblings: bool,
    /// The GLM emitter family (`mla::glm_emit_full`), which is what the qualified gfx942 TP8
    /// `glm_*` recipe was measured on. Deliberately NOT read off `packed_prefill_siblings`: that
    /// one names an emitter capability — a second pass over the dense prefill buckets — and the
    /// next family to grow it must not silently inherit a recipe qualified on GLM's weights,
    /// geometry and kernels.
    glm: bool,
    /// GLM-5.3 (`glm5_next`, `mla::glm53_emit_full`): its gfx950 serve path mixes decode rows
    /// into packed prefill launches, so the packed siblings are part of its default topology.
    glm53: bool,
    /// Routed experts in `config.json` (`num_experts`, `num_local_experts`, `n_routed_experts`).
    moe: bool,
    /// Inkling recurrent hybrid MoE families (`inkling2_loop`, `inkling2_loop_text`).
    inkling: bool,
    /// Full-attention layers at head dim 512 (`config.json` `global_head_dim`): the hybrid
    /// geometry the sm_90a hd512 segment objects and the balanced decode split are built for.
    full_attn_hd512: bool,
}

impl EmitCapabilities {
    /// The capabilities as checkpoint K target atoms.
    fn caps(self) -> Vec<&'static str> {
        [
            ("gemma", self.gemma),
            ("dense_packet_contracts", self.dense_packet_contracts),
            ("decode_objects", self.decode_objects),
            ("cublaslt_decode", self.cublaslt_decode),
            ("decode_ladder", self.decode_ladder),
            ("packed_prefill_siblings", self.packed_prefill_siblings),
            ("glm", self.glm),
            ("glm53", self.glm53),
            ("moe", self.moe),
            ("inkling", self.inkling),
            ("full_attn_hd512", self.full_attn_hd512),
        ]
        .into_iter()
        .filter_map(|(name, on)| on.then_some(name))
        .collect()
    }

    /// The geometry capabilities a model type does not name, read from `config.json`.
    fn with_config(mut self, config: Option<&Value>) -> Self {
        let text = config.map(|c| c.get("text_config").unwrap_or(c));
        let field = |k: &str| text.and_then(|t| t.get(k)?.as_u64());
        self.moe = ["num_experts", "num_local_experts", "n_routed_experts"]
            .into_iter()
            .any(|k| field(k).is_some_and(|n| n > 0));
        self.full_attn_hd512 = field("global_head_dim") == Some(512);
        self
    }
}

fn emit_capabilities(model_type: &str) -> EmitCapabilities {
    let gemma = matches!(
        model_type,
        "gemma3"
            | "gemma3_text"
            | "gemma4"
            | "gemma4_text"
            | "gemma4_unified"
            | "gemma4_unified_text"
    );
    let dense = gemma || matches!(model_type, "llama" | "qwen3" | "qwen3_asr");
    let inkling = matches!(
        model_type,
        "inkling2_loop" | "inkling2_loop_text" | "inkling"
    );
    EmitCapabilities {
        gemma,
        dense_packet_contracts: dense,
        decode_objects: dense || matches!(model_type, "qwen3_5" | "qwen4_moe" | "qwen4_moe_text"),
        cublaslt_decode: gemma
            || matches!(
                model_type,
                "llama" | "qwen3" | "qwen3_asr" | "qwen3_5" | "qwen4_moe" | "qwen4_moe_text"
            ),
        decode_ladder: dense || model_type == "gpt_oss" || inkling,
        packed_prefill_siblings: matches!(model_type, "glm_moe_dsa" | "glm5_next"),
        glm: matches!(model_type, "glm_moe_dsa" | "glm5_next"),
        glm53: model_type == "glm5_next",
        moe: false,
        inkling,
        full_attn_hd512: false,
    }
}

fn apply_production_defaults(
    cfg: &mut emit_config::EmitConfig,
    capabilities: EmitCapabilities,
    arch: &str,
    tp: u32,
    n_cu: u32,
) {
    if capabilities.inkling && arch == "sm_90a" && tp == 1 {
        if !emit_config::explicitly_set("nv_moe_combine_fold") {
            cfg.nv_moe_combine_fold = true;
            emit_config::note_production_default("nv_moe_combine_fold", "true".into());
        }
        if !emit_config::explicitly_set("nv_moe_router_fold") {
            cfg.nv_moe_router_fold = true;
            emit_config::note_production_default("nv_moe_router_fold", "true".into());
        }
    }
    // Exact Gemma-4 BF16 and W8A8 4K/8K packets need pure GEMM segments to
    // reach the lean SM90 TMA/WGMMA object. The mixed topology measured 26-45%
    // slower than the pure topology. Keep the promotion on the qualified
    // dtypes/target; `=0` remains an explicit rollback.
    let bf16 = !cfg.any_fp8_weights() && !cfg.mxfp4;
    if cfg.seg_pure_gemm.is_none()
        && (cfg.w8a8 || bf16)
        && capabilities.gemma
        && arch == "sm_90a"
        && tp == 1
    {
        cfg.seg_pure_gemm = Some("1".into());
        emit_config::note_production_default("seg_pure_gemm", "1".into());
    }
    // Gemma-4 BF16 on sm_90a TP1: gate/up as two cuBLASLt GEMMs + the GeGLU pass beat the fused
    // GLU role at every bucket Lt covers (`knob_spec::LT_GLU_QUALIFIED`). Both knobs stay
    // explicit rollbacks (`=0`); the fused-GLU role knob is opt-in and is not touched here.
    if bf16 && capabilities.gemma && arch == "sm_90a" && tp == 1 {
        if !emit_config::explicitly_set("prefill_cublaslt") {
            cfg.prefill_cublaslt = true;
            emit_config::note_production_default("prefill_cublaslt", "true".into());
        }
        if !emit_config::explicitly_set("no_glu_fuse") {
            cfg.no_glu_fuse = true;
            emit_config::note_production_default("no_glu_fuse", "true".into());
        }
    }
    // The H100 Gemma-4 recipe's generic arms (`knob_spec::GEMMA4_HOPPER`): BF16 hybrid attention
    // (sliding hd256 + full hd512) on sm_90a TP1. Each stays an explicit rollback.
    if bf16 && capabilities.gemma && capabilities.full_attn_hd512 && arch == "sm_90a" && tp == 1 {
        let mut flags = vec![
            (&mut cfg.sliding_ns_grid, "sliding_ns_grid"),
            (&mut cfg.sliding_ns_cap, "sliding_ns_cap"),
        ];
        // MoE: the grouped expert GEMMs go to cuBLASLt (prefill, and decode rungs >= 4 rows).
        // Dense: the decode GEMV L2 prefetch, measured on the dense 12B only.
        // `PLOW_GEMMA_MOE_DEC_GROUP=0` rolls the grouped decode arm back, and its Lt route with it.
        let dec_group_off = cfg.gemma_moe_dec_group == Some(0);
        if capabilities.moe {
            flags.push((&mut cfg.moe_pf_lt, "moe_pf_lt"));
            if !dec_group_off {
                flags.push((&mut cfg.moe_dec_lt, "moe_dec_lt"));
            }
        } else {
            flags.push((&mut cfg.gemv_prefetch, "gemv_prefetch"));
        }
        for (field, id) in flags {
            if !emit_config::explicitly_set(id) {
                *field = true;
                emit_config::note_production_default(id, "true".into());
            }
        }
        if capabilities.moe && cfg.gemma_moe_dec_group.is_none() {
            cfg.gemma_moe_dec_group = Some(4);
            emit_config::note_production_default("gemma_moe_dec_group", "4".into());
        }
        if dec_group_off {
            cfg.gemma_moe_dec_group = None;
        }
        if cfg.attention_decode_balance_gf.is_none() {
            cfg.attention_decode_balance_gf = Some(4);
            emit_config::note_production_default("attention_decode_balance_gf", "4".into());
        } else if cfg.attention_decode_balance_gf == Some(0) {
            // `=0` is the rollback: the unbalanced split and PLOW_FA_GF_FULL's own GF.
            cfg.attention_decode_balance_gf = None;
        }
        if cfg.seg_fa512.is_none() {
            cfg.seg_fa512 = Some("1".into());
            emit_config::note_production_default("seg_fa512", "1".into());
        }
        if cfg.seg_fa256_gqa2.is_none() {
            cfg.seg_fa256_gqa2 = Some(true);
            emit_config::note_production_default("seg_fa256_gqa2", "true".into());
        }
    }
    // The paired-GQA2 role also takes the whole-tile rungs above 4096 wherever it is on
    // (`knob_spec::GQA2_WIDE_QUALIFIED`); `PLOW_GEMMA4_SM90_HD256_GQA2_WIDE=0` is the rollback.
    if cfg.gemma4_sm90_hd256_gqa2_role
        && !emit_config::explicitly_set("gemma4_sm90_hd256_gqa2_wide")
    {
        cfg.gemma4_sm90_hd256_gqa2_wide = true;
        emit_config::note_production_default("gemma4_sm90_hd256_gqa2_wide", "true".into());
    }
    // gfx942 STOPS AT 8, sm_90a KEEPS 16 — and the reason is the OBJECT, not the rung.
    //
    // The fusion argument that stood here was wrong twice, and [`gemv_staged_rows`] now
    // carries the measurement. It cited `16 * 5376 > 73728`, which is gfx950's decode arena;
    // gfx942's is 15,360 halves, so the 4 and 8 rungs this ladder already ships have no
    // fusions either and `PLOW_GEMV_WALK` cannot bring them back. And 202.3 -> 142.4 does not
    // reproduce: re-measured at n_cu 304 with blob and object matched, B=8 is 130.7 tok/s and
    // B=16 is 163.3 — the 16 rung is a 25% THROUGHPUT WIN at 1.6x the per-token latency.
    //
    // What still stops it is that a ladder has ONE decode object. `PLOW_GEMV_MM` is a
    // compiled ceiling whose dead rows are computed and discarded, so the MM=16 object a 16
    // rung needs costs every NARROWER rung: served through the mux, c=8 measures 117.3 tok/s
    // on the MM=8 object and 85.0 on the MM=16 one — -27.5% for concurrency the rung never
    // reaches. Adding the rung trades a quarter of the c<=8 throughput for a quarter more at
    // c=16, which is a loss for a mux that spends most of its time below 8.
    // `PLOW_DECODE_TIERS` (a per-rung object) is what makes the 16 rung payable; until a
    // tiered gfx942 recipe ships and is measured, the ladder stops at 8.
    let ladder = match arch {
        "sm_90a" | "sm_120a" => Some("1,2,4,8,16"),
        "gfx942" => Some("1,2,4,8"),
        _ => None,
    };
    let eligible = cfg.decode_ladder.is_none()
        && cfg.decode_batch == 1
        && capabilities.decode_ladder
        && tp == 1;
    if let (Some(ladder), true) = (ladder, eligible) {
        cfg.decode_ladder = Some(ladder.into());
        cfg.decode_ladder_default = true;
        // The knob record must describe the config that EMITTED the blob, not the one that was
        // parsed. This is the only place in the tree where the two differ.
        emit_config::note_production_default("decode_ladder", ladder.into());
    }
    cfg.packed_prefill_default = capabilities.dense_packet_contracts
        && tp == 1
        && !cfg.fp8_kv
        && (arch == "sm_90a" || (arch == "gfx942" && !cfg.any_fp8_weights()));
    // FP8-KV segmented prefill runs only through the packed request contract (plowrt refuses the
    // packet otherwise), W8A8 included, so a segmented FP8-KV emit on sm_120a carries it unless
    // the recipe says otherwise. sm_90a recipes set it explicitly; there an unset knob keeps the
    // contract optional (declined when it does not fit).
    if cfg.fp8_kv
        && !cfg.uniseg
        && tp == 1
        && capabilities.dense_packet_contracts
        && arch == "sm_120a"
        && cfg.emit_packed_prefill.is_none()
    {
        cfg.emit_packed_prefill = Some(true);
        cfg.packed_prefill_fp8kv_default = true;
        emit_config::note_production_default("emit_packed_prefill", "true".into());
    }
    // GLM on gfx942: the packed siblings are a SECOND copy of the dense prefill buckets, and the
    // ordinary programs are byte-identical with or without them (`glm_tests`), so the packet
    // can carry them by default. The serve side arms its packed route from their presence.
    // `--emit-packed-prefill=false` is the rollback and a replayed recipe keeps its own value.
    // GLM-5.3 on gfx950 likewise: its serve path rides decode rows on the packed launches.
    if capabilities.packed_prefill_siblings
        && (arch == "gfx942" || (capabilities.glm53 && arch == "gfx950"))
    {
        cfg.packed_prefill_default = true;
        if cfg.emit_packed_prefill.is_none() {
            emit_config::note_production_default("emit_packed_prefill", "true".into());
        }
    }
    // THE QUALIFIED GLM RECIPE IS THE DEFAULT, not a thing you have to remember to type.
    //
    // Eight `glm_*` knobs were each measured and kept (select-local +10.6% at c=20 and -19%
    // median ITL, index-tp +8.2% serving, gemm-lt +2.1%, …) and the COMBINATION is what is
    // qualified end-to-end: 47-50 out tok/s on 8x MI300X with the 18-case retrieval screen at
    // 18/18. Before this they were eight `default_value_t = false` flags, so the serving
    // configuration existed only as an incantation in a shell script and dropping one of them
    // emitted a slower packet that still loaded and still served — a silent regression with no
    // failing gate anywhere.
    //
    // The gate is the target the recipe was measured on and, separately, the target its
    // emitters will ACCEPT: `glm_gemm_lt`, `glm_index_tp`, `glm_moe_aiter` and
    // `glm_moe_resident` each assert gfx942 / tp == 8 / n_cu == 304 at their emit site, so a
    // default that fired more widely would turn a working TP1 or MI300A emit into a panic.
    // mxfp4 is excluded for the same reason: the native MoE arms are block-fp8 only.
    //
    // Only knobs nobody has spoken for are set — `Option<bool>` is what makes "unset" and
    // "explicitly false" different values — and each is recorded as `production_default` so
    // `build.json` says who decided, and so `replay` omits it and a replayed recipe follows the
    // tree's defaults rather than pinning today's.
    // GLM on gfx950: the batched-decode RmsNorm and shared-expert Glu packets span their rows'
    // workgroups instead of one (bit-identical; GLM-5.3-Flash MI350X B=128 104 -> 17 us per
    // norm). `PLOW_GLM_DECODE_NORM_ROWS=0` / `PLOW_GLM_DECODE_GLU_ROWS=0` roll back.
    if capabilities.glm && arch == "gfx950" {
        if cfg.glm_decode_norm_rows.is_none() {
            cfg.glm_decode_norm_rows = Some(true);
            emit_config::note_production_default("glm_decode_norm_rows", "true".into());
        }
        if !emit_config::explicitly_set("glm_decode_glu_rows") {
            cfg.glm_decode_glu_rows = true;
            emit_config::note_production_default("glm_decode_glu_rows", "true".into());
        }
        if cfg.glm53_mla_hpack_gather.is_none() {
            cfg.glm53_mla_hpack_gather = Some(1);
            emit_config::note_production_default("glm53_mla_hpack_gather", "1".into());
        }
    }
    if capabilities.glm && arch == "gfx942" && tp == 8 && n_cu == 304 && !cfg.mxfp4 {
        cfg.glm_production_defaults = true;
        if cfg.decode_ladder.is_none() {
            cfg.decode_ladder = Some("1,2,4,8,16,32".into());
            cfg.decode_ladder_default = true;
            emit_config::note_production_default("decode_ladder", "1,2,4,8,16,32".into());
        }
        // "if nothing asked", not "always": both knobs are plain `bool`, so an explicit
        // `PLOW_TOKEN_BATCH_TP=0` is indistinguishable from unset at the field, and turning them
        // on unconditionally made the recipe UNTESTABLE — the control arm of any A/B emitted the
        // treatment. `*_explicit` records that the environment named the knob, which is the same
        // provenance `decode_ladder_default` already keeps, not a new knob.
        // Read the variable, not a field: `EmitConfig` is built by clap on the plowc path and by
        // `from_env` elsewhere, so a field set in one constructor is silently `false` in the other.
        // Both knobs are already registered, so this adds no unregistered env read.
        let named = |k: &str| std::env::var(k).is_ok();
        if !cfg.token_batch_tp && !named("PLOW_TOKEN_BATCH_TP") {
            cfg.token_batch_tp = true;
            emit_config::note_production_default("token_batch_tp", "true".into());
        }
        // Neither row-band attention nor the sequence-parallel seams compose with token-batch
        // bodies. The seams were re-rated composable on a source reading (narrow seam norms moved
        // back to the primary object), but the measured failure behind
        // `token_batch_tp_excludes_seq_par` — review log #63, retrieval 9/18 base, 0/21 tail —
        // was never re-run with both arms on. Until it is, the recipe FORCES both off rather than
        // defaulting them off: a default yields to an explicit `--glm-seq-par=true`, and the
        // resulting packet is silent long-context corruption, not a fault. Every force is recorded,
        // so `build.json` still names what the flag asked for and what the recipe did.
        if cfg.token_batch_tp {
            if cfg.glm_rowband_attn == Some(true) {
                cfg.glm_rowband_attn = Some(false);
                emit_config::note_production_default("glm_rowband_attn", "false".into());
            }
            for (field, id) in [
                (&mut cfg.glm_seq_par, "glm_seq_par"),
                (&mut cfg.glm_seq_par_proj, "glm_seq_par_proj"),
            ] {
                if *field != Some(false) {
                    *field = Some(false);
                    emit_config::note_production_default(id, "false".into());
                }
            }
        }
        if !cfg.packed_sparse_pf && !named("PLOW_PACKED_SPARSE_PF") {
            cfg.packed_sparse_pf = true;
            emit_config::note_production_default("packed_sparse_pf", "true".into());
        }
        // Declared qualified in GLM53_RECIPE and applied by NOTHING until now: an unflagged emit
        // produced a different packet from the recipe for each of these, and only the driver
        // script typing them out kept production right.
        // `every_glm_recipe_entry_holds_without_being_named` is the gate that found them and is
        // what stops the next one. Same `named()` shape as token_batch_tp above, for the same
        // reason: a plain `bool` cannot tell `=0` from unset, so the rollback has to read the
        // variable.
        for (field, env, id) in [
            (&mut cfg.glm_shard_head, "GLM_SHARD_HEAD", "glm_shard_head"),
            (&mut cfg.glm_fuse_b1, "PLOW_GLM_FUSE_B1", "glm_fuse_b1"),
            (
                &mut cfg.glm_fuse_seam,
                "PLOW_GLM_FUSE_SEAM",
                "glm_fuse_seam",
            ),
        ] {
            if !*field && !named(env) {
                *field = true;
                emit_config::note_production_default(id, "true".into());
            }
        }
        // The prefill bucket set. `Option`, so unset is unambiguous and no `named()` is needed.
        if cfg.mla_prefill.is_none() {
            cfg.mla_prefill = Some(emit_config::GLM53_MLA_PREFILL.into());
            emit_config::note_production_default(
                "mla_prefill",
                emit_config::GLM53_MLA_PREFILL.into(),
            );
        }
        for (id, unset, value) in cfg.glm_recipe_unset() {
            if unset {
                emit_config::note_production_default(id, value.to_string());
            }
        }
        // The one recipe knob that is a group list rather than a bool; the accessor resolves the
        // same default, so only the record needs it.
        if cfg.glm_gemm_lt_pf_ext.is_none() {
            emit_config::note_production_default(
                "glm_gemm_lt_pf_ext",
                emit_config::GLM_GEMM_LT_PF_EXT_QUALIFIED.to_string(),
            );
        }
        // DCP shards the latent cache per rank. Token-batch bodies, packed prefill and the
        // row-split/row-band arms read the local cache directly instead of the owner gather
        // (`emit_glm_mla_prefill` asserts it), so under `--dcp > 1` the recipe FORCES them off,
        // recorded like the seq-par force above.
        if cfg.dcp.is_some_and(|d| d > 1) {
            if cfg.token_batch_tp {
                cfg.token_batch_tp = false;
                emit_config::note_production_default("token_batch_tp", "false".into());
            }
            if cfg.packed_sparse_pf {
                cfg.packed_sparse_pf = false;
                emit_config::note_production_default("packed_sparse_pf", "false".into());
            }
            for (field, id) in [
                (&mut cfg.emit_packed_prefill, "emit_packed_prefill"),
                (&mut cfg.glm_rowband_attn, "glm_rowband_attn"),
                (&mut cfg.glm_rowsplit_attn, "glm_rowsplit_attn"),
            ] {
                if *field != Some(false) {
                    *field = Some(false);
                    emit_config::note_production_default(id, "false".into());
                }
            }
        }
    }
}

/// CUDA targets where cuBLASLt has OUTER_VEC (per-row/per-column) FP8 scaling algorithms.
fn cublaslt_fp8_vector_scale_arch(arch: &str) -> bool {
    matches!(arch, "sm_90a" | "sm_89")
}

/// CUDA targets whose prefill objects carry the packed-request ABI (`PLOW_NV_PACKED_REQUEST`):
/// the interpreter's non-wgmma packed arms compile for Ada and GB202 as well as Hopper.
fn nv_packed_request_arch(arch: &str) -> bool {
    matches!(arch, "sm_89" | "sm_90a" | "sm_120a")
}

fn cublaslt_emit_supported(
    capabilities: EmitCapabilities,
    arch: &str,
    tp: u32,
    has_decode_objects: bool,
) -> bool {
    capabilities.cublaslt_decode
        && matches!(arch, "sm_90a" | "sm_89" | "sm_120a")
        && tp == 1
        && !has_decode_objects
}

fn write_speech_only_manifest(
    outp: &std::path::Path,
    model: &packet::devbuild::Model,
    arch: &str,
    lean: &LeanReport,
    speech_cubins: Vec<serde_json::Value>,
    external_weights: bool,
) {
    let mut man = manifest::build_without_depth(model, arch, lean);
    man["objects"]["speech_only"] = serde_json::json!(true);
    man["objects"]["speech_cubins"] = serde_json::json!(speech_cubins);
    if external_weights {
        man["objects"]["external_weights"] = serde_json::json!(true);
    }
    std::fs::write(
        outp.with_file_name("build.json"),
        serde_json::to_vec_pretty(&man).unwrap(),
    )
    .expect("speech build manifest");
}

fn detect_model_type(dir: &std::path::Path, cfg: Option<&Value>) -> String {
    if let Some(v) = cfg {
        if let Some(mt) = v.get("model_type").and_then(|m| m.as_str()) {
            return mt.to_string();
        }
        if let Some(arr) = v.get("architectures").and_then(|a| a.as_array()) {
            if arr
                .iter()
                .any(|s| s.as_str().is_some_and(|n| n.contains("CohereAsr")))
            {
                return "cohere_asr".to_string();
            }
            if arr.iter().any(|s| {
                s.as_str()
                    .is_some_and(|n| n.contains("Nemotron") && n.contains("Asr"))
            }) {
                return "nemotron_asr_streaming".to_string();
            }
        }
    }
    if let Some((_, mt)) = asr::rnnt_compile::detect_asr_gguf(dir) {
        return mt.to_string();
    }
    String::new()
}

/// [`run`] plus an optional pre-write verification gate (see [`VerifyHook`]).
/// `run(args)` ≡ `run_verified(args, None)` — byte-identical emission.
pub fn run_verified(args: EmitArgs, verify: Option<VerifyHook>) {
    let EmitArgs {
        dir,
        ctx,
        out,
        n_cu,
        tp,
        block_spec,
        embed_cubin,
        embed_hsaco,
        rope_gen,
        l2_layout,
        gpu,
        arch,
        emit_cfg: _emit_cfg,
        whole_graph_fusions,
    } = args;

    let model_config = std::fs::read(dir.join("config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok());
    let model_type = detect_model_type(&dir, model_config.as_ref());
    let capabilities = emit_capabilities(&model_type).with_config(model_config.as_ref());
    let mut emit_cfg = _emit_cfg.unwrap_or_else(emit_config::EmitConfig::from_env);
    apply_production_defaults(&mut emit_cfg, capabilities, &arch, tp, n_cu);
    let mut knob_caps = capabilities.caps();
    // GLM-5.3-Flash nests the text geometry under `text_config`.
    if model_config
        .as_ref()
        .and_then(|v| {
            v.get("index_kpool")
                .or_else(|| v.get("text_config")?.get("index_kpool"))?
                .as_u64()
        })
        .is_some_and(|k| k > 1)
    {
        knob_caps.push("indexer_pooled");
    }
    knob_spec::note_target(
        &arch,
        tp,
        n_cu,
        &model_type,
        knob_caps,
        block_spec.as_deref(),
    );
    if emit_cfg.affine_q4 {
        assert!(
            (arch == "metal3" || (arch.is_empty() && gpu.is_empty()))
                && matches!(model_type.as_str(), "qwen3_asr" | "qwen3" | "llama")
                && tp == 1,
            "affine Q4 requires a dense Qwen3/Llama model on Metal or the CPU tier, TP1"
        );
        assert!(
            !emit_cfg.fp8
                && !emit_cfg.w8a8
                && !emit_cfg.w8a16
                && !emit_cfg.mxfp4
                && !emit_cfg.fp8_head
                && emit_cfg.mx4_head.is_none(),
            "affine Q4 is exclusive with FP8/MXFP4 weight and head options"
        );
        assert!(
            emit_cfg.row_split.is_none()
                && emit_cfg.ane_mlp_channels.is_none()
                && !emit_cfg.packed_prefill_on(),
            "affine Q4 does not yet support heterogeneous or packed prefill"
        );
    }
    if emit_cfg.ane_mlp_channels.is_some() {
        assert!(
            arch == "metal3" && tp == 1 && matches!(model_type.as_str(), "llama" | "qwen3"),
            "channel MLP requires Metal dense Llama/Qwen3 TP1"
        );
        assert!(
            emit_cfg.row_split.is_none()
                && !emit_cfg.w8a8
                && !emit_cfg.packed_prefill_on()
                && block_spec.is_none(),
            "channel MLP cannot combine row split, packed prefill, W8A8 or block mode"
        );
    }

    // Installed process-wide so deeply nested emit functions can call emit_config::active().
    emit_config::install(emit_cfg);
    let mut whole_graph_fusions = whole_graph_fusions;
    rewrite_lower::install(whole_graph_fusions.rewrite_sites.take());
    install_whole_graph_fusions(whole_graph_fusions);
    clear_attention_decisions();

    // BEFORE any emitter runs: the GEMV census needs the store's answer in hand by the time
    // the first `Builder::emit_dep` fires. Costs one store read on a `PLOW_TUNE_DUMP` run and
    // one on every other run too — the same read `pick_tile` already does, and a compile is a
    // process. Placed at the single entry point rather than per-emitter so no emit path can
    // be added that skips it.
    install_gfx950_gemv_cases();

    if emit_config::active().max_request_chunk.is_some() {
        assert!(
            model_type.starts_with("gemma4")
                && nv_packed_request_arch(&arch)
                && tp == 1
                && (!emit_config::active().any_fp8_weights() || emit_config::active().w8a8)
                && !emit_config::active().mxfp4
                && emit_config::active().packed_prefill_metadata_on(),
            "request chunk limits require packed Gemma 4 BF16 or W8A8 weights on a packed-request CUDA target (sm_90a, sm_120a) at TP1"
        );
    }

    // GLM-5.2 (GlmMoeDsa) — MLA + DSA + block-fp8 MoE — is a wholly separate emit path (glm_main).
    // Dispatch on model_type before the dense-GQA cfg parse, which would panic on GLM's config.
    // GPT-OSS: its own emitter (gptoss.rs) over the CPU-tier contracts; `cfg_from` would panic
    // on its config and the dense path has no MoE-with-bias/sinks arm.
    if model_type == "gpt_oss" {
        assert!(
            embed_cubin.is_none() && embed_hsaco.is_none(),
            "gpt_oss has no GPU interpreter object to embed (CPU-tier ops only)"
        );
        let _apple_target = EmitAppleGuard::set(arch == "metal3");
        gptoss::run(
            &dir,
            ctx,
            &out,
            n_cu,
            tp,
            block_spec.as_deref(),
            rope_gen,
            &arch,
            &gpu,
            verify.as_ref(),
        );
        return;
    }
    if model_type == "voxcpm2" {
        assert!(
            embed_cubin.is_none() && embed_hsaco.is_none(),
            "voxcpm2 runs on speech interpreter objects; do not embed LLM cubins"
        );
        let target = packet::devbuild::gpu_fingerprint(&arch);
        let fp8 = emit_config::active().fp8;
        let (model, section) =
            voxcpm::lower_voxcpm2_with_fp8(&dir, n_cu, target, fp8).expect("lower voxcpm2");
        let lean = match verify.as_ref() {
            Some(hook) => hook(&model).expect("voxcpm2 lean verification failed"),
            None => LeanReport::skipped("no verification hook"),
        };
        let outp = std::path::Path::new(&out);
        write_sidecar_packet(outp, &model, &[section]);
        eprintln!(
            "voxcpm2: {} tensors, {} programs, precision={} -> {}",
            model.tensors.len(),
            model.progs.len(),
            if fp8 { "fp8" } else { "bf16" },
            outp.display(),
        );
        let mut speech_cubins = vec![serde_json::json!({
            "out": format!("interp_{}_speech.cubin", arch.replace('_', "")),
            "defines": manifest::speech_cubin_defines(&model, &arch, &[]),
        })];
        if let Some(vae_dir) = emit_config::active().tts_codec.clone() {
            let (vae_model, vae_section) =
                voxcpm_vae::lower_voxcpm_audiovae(&vae_dir, n_cu, target)
                    .expect("lower voxcpm audiovae");
            if let Some(hook) = verify.as_ref() {
                hook(&vae_model).expect("voxcpm2 audiovae lean verification failed");
            }
            let codec_dir = outp
                .parent()
                .unwrap_or_else(|| std::path::Path::new("."))
                .join("codec");
            std::fs::create_dir_all(&codec_dir).expect("create voxcpm2 codec dir");
            let codec_pkt = codec_dir.join("audiovae.pkt");
            write_sidecar_packet(&codec_pkt, &vae_model, &[vae_section]);
            eprintln!(
                "voxcpm2 audiovae: {} tensors, {} programs -> {}",
                vae_model.tensors.len(),
                vae_model.progs.len(),
                codec_pkt.display(),
            );
            speech_cubins.push(serde_json::json!({
                "out": format!("codec/interp_{}_speech.cubin", arch.replace('_', "")),
                "defines": manifest::speech_cubin_defines(
                    &vae_model,
                    &arch,
                    &["-DPLOW_SPEECH_CONV_TF32_1X=1"],
                ),
            }));
        }
        if let Some(out_dir) = outp.parent() {
            for fname in [
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "time_mlp.safetensors",
            ] {
                let src = dir.join(fname);
                if src.is_file() {
                    let _ = std::fs::copy(&src, out_dir.join(fname));
                }
            }
        }
        if !arch.is_empty() {
            write_speech_only_manifest(outp, &model, &arch, &lean, speech_cubins, false);
        }
        return;
    }
    if matches!(model_type.as_str(), "canary" | "indic_canary") {
        assert!(
            embed_cubin.is_none() && embed_hsaco.is_none(),
            "canary runs on speech interpreter objects; do not embed LLM cubins"
        );
        let (model, sections) =
            asr::canary::compile_canary_model(&dir, n_cu).expect("lower canary");
        let lean = match verify.as_ref() {
            Some(hook) => hook(&model).expect("canary lean verification failed"),
            None => LeanReport::skipped("no verification hook"),
        };
        let outp = std::path::Path::new(&out);
        write_sidecar_packet(outp, &model, &sections);
        eprintln!(
            "{model_type}: {} tensors, {} programs -> {}",
            model.tensors.len(),
            model.progs.len(),
            outp.display(),
        );
        if let Some(out_dir) = outp.parent() {
            for fname in [
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ] {
                let src = dir.join(fname);
                if src.is_file() {
                    let _ = std::fs::copy(&src, out_dir.join(fname));
                }
            }
            if !out_dir.join("tokenizer.json").is_file() {
                if let Ok(Some(json_bytes)) = asr::canary::export_indic_tokenizer_json(&dir) {
                    let _ = std::fs::write(out_dir.join("tokenizer.json"), json_bytes);
                }
            }
        }
        if !arch.is_empty() {
            let speech_cubins = vec![serde_json::json!({
                "out": format!("interp_{}_speech.cubin", arch.replace('_', "")),
                "defines": manifest::speech_cubin_defines(&model, &arch, &[]),
            })];
            let ext = sections
                .iter()
                .any(|s| s.name == plow_asset::packet_weights::SECTION);
            write_speech_only_manifest(outp, &model, &arch, &lean, speech_cubins, ext);
        }
        return;
    }
    if matches!(
        model_type.as_str(),
        "cohere_asr" | "cohere_asr_v2" | "cohere_transcribe"
    ) {
        assert!(
            embed_cubin.is_none() && embed_hsaco.is_none(),
            "cohere_asr runs on speech interpreter objects; do not embed LLM cubins"
        );
        let (model, sections) =
            asr::encdec::compile_encdec_model(&dir, n_cu).expect("lower cohere_asr");
        let lean = match verify.as_ref() {
            Some(hook) => hook(&model).expect("cohere_asr lean verification failed"),
            None => LeanReport::skipped("no verification hook"),
        };
        let outp = std::path::Path::new(&out);
        write_sidecar_packet(outp, &model, &sections);
        eprintln!(
            "cohere_asr: {} tensors, {} programs -> {}",
            model.tensors.len(),
            model.progs.len(),
            outp.display(),
        );
        if let Some(out_dir) = outp.parent() {
            for fname in [
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ] {
                let src = dir.join(fname);
                if src.is_file() {
                    let _ = std::fs::copy(&src, out_dir.join(fname));
                }
            }
        }
        if !arch.is_empty() {
            let speech_cubins = vec![serde_json::json!({
                "out": format!("interp_{}_speech.cubin", arch.replace('_', "")),
                "defines": manifest::speech_cubin_defines(&model, &arch, &[]),
            })];
            let ext = sections
                .iter()
                .any(|s| s.name == plow_asset::packet_weights::SECTION);
            write_speech_only_manifest(outp, &model, &arch, &lean, speech_cubins, ext);
        }
        return;
    }
    if model_type == "silero_vad_v5" {
        assert!(
            embed_cubin.is_none() && embed_hsaco.is_none(),
            "silero_vad_v5 runs on the host CPU; do not embed GPU cubins"
        );
        let (model, section) = vad::compile_silero_vad(&dir).expect("lower silero_vad_v5");
        let lean = match verify.as_ref() {
            Some(hook) => hook(&model).expect("silero_vad_v5 lean verification failed"),
            None => LeanReport::skipped("no verification hook"),
        };
        let outp = std::path::Path::new(&out);
        write_sidecar_packet(outp, &model, &[section]);
        eprintln!(
            "silero_vad_v5: {} tensors, {} programs -> {}",
            model.tensors.len(),
            model.progs.len(),
            outp.display(),
        );
        if !arch.is_empty() {
            write_speech_only_manifest(outp, &model, &arch, &lean, Vec::new(), false);
        }
        return;
    }
    if matches!(
        model_type.as_str(),
        "nemotron3_5_asr"
            | "nemotron_asr_streaming"
            | "nemotron_asr_streaming_encoder"
            | "parakeet_tdt"
    ) {
        assert!(
            embed_cubin.is_none() && embed_hsaco.is_none(),
            "{model_type} runs on speech interpreter objects; do not embed LLM cubins"
        );
        let (gguf_path, detected) = asr::rnnt_compile::detect_asr_gguf(&dir)
            .expect("expected ASR RNNT/TDT GGUF file or directory");
        let (model, sections, summary) = if detected == "parakeet_tdt" {
            let cfg = asr::rnnt_compile::ParakeetCompileCfg::from_emit_config(
                n_cu,
                &emit_config::active(),
            )
            .expect("parakeet compile config");
            asr::rnnt_compile::compile_parakeet_model(&gguf_path, &cfg).expect("lower parakeet_tdt")
        } else {
            let cfg = asr::rnnt_compile::NemotronCompileCfg::from_emit_config(
                n_cu,
                &arch,
                &emit_config::active(),
            )
            .expect("nemotron compile config");
            asr::rnnt_compile::compile_nemotron_model(&gguf_path, &cfg)
                .expect("lower nemotron_asr_streaming")
        };
        let lean = match verify.as_ref() {
            Some(hook) => hook(&model).expect("rnnt asr lean verification failed"),
            None => LeanReport::skipped("no verification hook"),
        };
        let outp = std::path::Path::new(&out);
        write_sidecar_packet(outp, &model, &sections);
        eprintln!("{detected}: {summary} -> {}", outp.display());
        if !arch.is_empty() {
            let speech_cubins = vec![serde_json::json!({
                "out": format!("interp_{}_speech.cubin", arch.replace('_', "")),
                "defines": manifest::speech_cubin_defines(&model, &arch, &[]),
            })];
            let ext = sections
                .iter()
                .any(|s| s.name == plow_asset::packet_weights::SECTION);
            write_speech_only_manifest(outp, &model, &arch, &lean, speech_cubins, ext);
        }
        return;
    }
    if emit_config::active().decode_cublaslt || emit_config::active().decode_native_tc {
        assert!(
            !emit_config::active().decode_native_tc || model_type.starts_with("gemma4"),
            "native tensor-core decode currently requires the Gemma 4 emitter"
        );
        assert!(
            !(emit_config::active().decode_cublaslt && emit_config::active().decode_native_tc),
            "select one decode projection backend"
        );
        assert!(
            cublaslt_emit_supported(
                capabilities,
                &arch,
                tp,
                emit_config::active().decode_objects.is_some(),
            ),
            "cuBLASLt decode emission requires a supported single-GPU CUDA emitter without decode objects"
        );
        assert!(
            !emit_config::active().decode_cublaslt
                || !emit_config::active().any_fp8_weights()
                || cublaslt_fp8_vector_scale_arch(&arch),
            "FP8 cuBLASLt decode needs vector-scale FP8 cuBLASLt algorithms, which only sm_90a has \
             (cuBLASLt 12.9 returns NOT_SUPPORTED on sm_120a); use the native FP8 decode routes"
        );
    }
    if emit_config::active().prefill_cublaslt {
        assert!(
            ((model_type.starts_with("gemma4") || model_type == "llama" || model_type == "qwen3_asr" || model_type == "qwen3"
                || model_type == "qwen3_5" || model_type == "qwen4_moe" || model_type == "qwen4_moe_text")
                && arch == "sm_90a"
                || (model_type == "qwen3_asr" || model_type == "qwen3" || model_type == "llama" || model_type.starts_with("gemma4"))
                    && matches!(arch.as_str(), "sm_89" | "sm_120a"))
                && tp == 1
                && (!emit_config::active().any_fp8_weights()
                    || ((model_type.starts_with("gemma4")
                        || model_type == "qwen3_5"
                        || model_type == "qwen3_asr"
                        || model_type == "qwen3"
                        || model_type == "llama")
                        && emit_config::active().w8a8))
                && !emit_config::active().mxfp4,
            "cuBLASLt prefill emission requires Gemma 4 / Qwen3.5 / Qwen3 / Qwen3-ASR / Llama W8A8 or supported BF16 on single-GPU SM90 (Qwen3-ASR, Qwen3, Llama and Gemma 4 also on SM89 and SM120)"
        );
    }
    if emit_config::active().gemma4_sm90_gemm_glu_role {
        assert!(
            model_type.starts_with("gemma4")
                && arch == "sm_90a"
                && tp == 1
                && !emit_config::active().any_fp8_weights()
                && !emit_config::active().mxfp4
                && emit_config::active().tma_gemm,
            "Gemma-4 BF16 GemmGlu role requires BF16 Gemma 4, SM90 TP1, and --tma-gemm"
        );
    }
    if emit_config::active().gemma4_sm90_w8a8_gemm_glu_role {
        assert!(
            model_type.starts_with("gemma4")
                && arch == "sm_90a"
                && tp == 1
                && emit_config::active().w8a8
                && !emit_config::active().mxfp4
                && emit_config::active().tma_gemm,
            "Gemma-4 W8A8 GemmGlu role requires W8A8 Gemma 4, SM90 TP1, and --tma-gemm"
        );
    }
    assert!(
        !emit_config::active().gemv_decode_role || capabilities.dense_packet_contracts,
        "GEMV decode role currently requires the dense BF16 emitter"
    );
    if emit_config::active().packed_prefill_on() {
        // ONE FLAG, TWO THINGS, and asserting one contract for both made the second
        // unreachable. On NVIDIA `PLOW_EMIT_PACKED_PREFILL` emits the packed-REQUEST ABI — a
        // metadata section plus `pf.request.*` tensors — which really is a Hopper / TP1 /
        // direct-KV contract. On AMD it emits the family-segmented sibling TOPOLOGY: the same
        // buckets a second time with `set_packed_prefill_segments`, which the runtime
        // resolves to only while it is staging a packed binding. That has no Hopper, no TP1
        // and no KV-encoding requirement, and it is what `PLOW_PACKED_PREFILL_ROUTE=1` needs
        // in order to find a pure MLA/KDA segment to route.
        //
        // `mla/kimi_k3.rs` has asked for the sibling topology since it was written and this
        // assertion is why it could never be given one; a GLM-5.3 gfx942 TP4 emit died here.
        assert!(
            emit_is_amd() || (nv_packed_request_arch(&arch) && tp == 1),
            "packed request emission requires a packed-request CUDA target (sm_90a, sm_120a), single-GPU direct KV"
        );
        assert!(
            emit_is_amd() || capabilities.dense_packet_contracts,
            "packed requests require the compiled direct-KV emitter access contract"
        );
    }
    if emit_config::active().decode_projection_tuning {
        assert!(
            arch == "sm_90a" && tp == 1 && emit_config::active().decode_objects.is_some(),
            "projection tuning requires Hopper cooperative decode object bindings"
        );
        assert!(
            capabilities.dense_packet_contracts,
            "projection tuning is not wired to this emitter's opcode/access contracts"
        );
    }
    if emit_config::active().decode_objects.is_some() {
        assert!(
            matches!(arch.as_str(), "sm_90a" | "sm_120" | "sm_120a") && tp == 1,
            "decode objects require a supported single-GPU CUDA target"
        );
        assert!(
            capabilities.decode_objects,
            "decode object bindings are not wired to this emitter"
        );
    }
    if model_type == "qwen3_5" {
        assert!(
            embed_cubin.is_none() && embed_hsaco.is_none(),
            "Qwen uses an external paired CUDA interpreter"
        );
        qwen35::run(
            &dir,
            ctx,
            &out,
            n_cu,
            tp,
            block_spec.as_deref(),
            rope_gen,
            &arch,
            &gpu,
            verify.as_ref(),
        );
        return;
    }
    if matches!(model_type.as_str(), "qwen4_moe" | "qwen4_moe_text") {
        assert!(
            embed_cubin.is_none() && embed_hsaco.is_none(),
            "Qwen4 uses an external paired CUDA interpreter"
        );
        qwen4::run(
            &dir,
            ctx,
            &out,
            n_cu,
            tp,
            block_spec.as_deref(),
            rope_gen,
            &arch,
            &gpu,
            verify.as_ref(),
        );
        return;
    }
    // PLOW_L2_PLACE is wired only on the dense-GQA path below (b/bd builders). The
    // GLM/Kimi/DeepSeek/Nemotron emitters have their own builders and never call
    // set_l2_placement, so the flag would silently no-op there — say so rather
    // than let a user believe placement is active. See the design notes.
    //
    // AMD IS NO LONGER REFUSED HERE, and the reason the refusal existed is worth keeping.
    //
    // `StreamEnt::seg` carries the wave class the AMD host relaunches each segment at: 4 waves for
    // a `FlashPrefill` run, 8 for everything else. Placement REPURPOSES that field as an L2
    // domain, which is fine on sm_120 — that interpreter runs one cooperative launch at a fixed
    // block size and never reads a wave class — and catastrophic on a MULTI-SEGMENT gfx950
    // program, where losing the tags collapses the whole prefill program into segment 0. The host
    // then sees flash packets in that segment, dispatches the ENTIRE program on the 4-wave flash
    // object, and that object's body is `if (op == FLASH_PREFILL…)` with no switch: every GEMM,
    // every norm and the lm_head are silently dropped. Prefill "succeeds" in 8.7 ms instead of
    // 72.1 and `act.logits` is all zeros. This cost three agents a long time to find, because the
    // packet loads, runs, and differs from a correct one ONLY in this field.
    //
    // But the conflict is a property of the PROGRAM, not of the target. It exists exactly when a
    // program has more than one wave class. Decode has no `FlashPrefill` op at all, so every
    // `seg` is already 0 and there is nothing in the field to destroy — and decode is where the
    // locality lever is (§7b: 66% of packets and 45.5% of the token on ≤32 effective workgroups).
    // Refusing the whole target therefore gave up the case that matters to keep the case that
    // breaks. `Builder::finish` now applies the real test — it is the only place that knows
    // `cur_seg` — and skips placement per program, byte-identically, when the program is
    // segmented. Prefill on AMD is still not placed; it just is not the flag's decision to make
    // from the target name.
    //
    // The other half of the old reasoning — "the flag is explicitly NVIDIA-named, so using it
    // here buys nothing" — is why the flag was renamed. An L2 domain is a GPC on NVIDIA and an
    // XCD on AMD; `hwspec` describes both.
    //
    // Resolved once: three flags now depend on `amd`, and computing it per site is how the second
    // and third of them ended up ungated.
    let amd = target_is_amd(&arch, &gpu);
    // Point the tile selector at the part actually being built for. Without this every AMD tile
    // is costed against MI350X -- 160 KiB of LDS and double-rate MFMA -- whatever --gpu said.
    // `--arch` is passed as the fallback: an unresolvable --gpu used to leave the gfx950 default
    // standing on a gfx942 build, warn once, and cost every tile wrong.
    if amd {
        set_amd_target_for(&arch, &gpu);
    }
    warn_uniseg_on_amd(amd);
    // Bind pick_tile for every emit path below (dense / GLM / Kimi / …). Nested
    // `EmitAmdGuard`s in emit_dense_gqa restore correctly on drop. NO target at all
    // (empty arch AND gpu — the golden tests' legacy mode) keeps the AMD inventory:
    // `target_is_amd("","")` is false, but "no target => unchanged emission" is the
    // invariant `target_is_amd_reads_either_signal` documents.
    let _emit_target = EmitAmdGuard::set(amd || (arch.is_empty() && gpu.is_empty()));
    if l2_layout.is_some()
        && matches!(
            model_type.as_str(),
            "kimi_k2"
                | "kimi"
                | "kimi_k25"
                | "deepseek_v3"
                | "deepseek_v2"
                | "nemotron_h"
                | "nemotron3"
                | "nemotron"
        )
    {
        eprintln!(
            "  PLOW_L2_PLACE ignored: L2-domain placement is dense-GQA only, not wired for \
             model_type {model_type:?} (its emitter is a separate path)"
        );
    }
    // Kimi-K3 (`kimi_k3`): multimodal wrapper over a hybrid MLA+KDA `kimi_linear` text tower with
    // a latent mxfp4 MoE. Claimed HERE, before anything else, for two reasons. (1) It nests its
    // geometry under `text_config`, which `cfg_from` (crates/devgen/src/config.rs:70) treats as
    // "Gemma-4 multimodal" unconditionally — that is why an unmodified plowc died on
    // `config.rs:93` unwrapping Gemma's `layer_types`, an error naming the wrong field of the
    // wrong architecture. (2) Its MLA keys have the SAME spelling as DeepSeek's, so the `kimi`
    // arm below would parse it, mis-read the MoE (`n_routed_experts` is absent) and emit a blob
    // for a model that is 69/93 linear attention. It would ALSO have defaulted the absent
    // `rope_theta` to GLM's 8e6 — that half is now closed independently: `cfg_glm` reads the
    // theta as an `Option` and `require_mla_rope` refuses a NoPE checkpoint, so the `kimi` arm
    // is loud about this one too even without the claim above. `kimi_k3_emit` never returns: it
    // validates everything the front end can and then reports what is not implemented.
    // Muse Spark nests under `text_config` too; unclaimed, `cfg_from` reads it as Gemma-4 and dies
    // on the absent `global_head_dim`.
    if matches!(model_type.as_str(), "muse_spark" | "muse_spark_text") {
        muse::run(
            &dir,
            ctx,
            &out,
            n_cu,
            tp,
            block_spec.as_deref(),
            rope_gen,
            &arch,
            &gpu,
            verify.as_ref(),
        );
        return;
    }
    if matches!(model_type.as_str(), "inkling2_loop" | "inkling2_loop_text") {
        inkling::run(
            &dir,
            ctx,
            &out,
            n_cu,
            tp,
            block_spec.as_deref(),
            rope_gen,
            &arch,
            &gpu,
            verify.as_ref(),
        );
        return;
    }
    if model_type == "kimi_k3" {
        // The hybrid emitter is the production default. Keep the old itemised
        // capability report behind `K3_FULL=0` as a diagnostic; experiments
        // must otherwise consume the same complete graph/packet path serving
        // uses, including graph-derived phase and EP rewrites.
        if emit_config::active().k3_full {
            mla::k3_emit_full(
                &dir,
                ctx,
                &out,
                n_cu,
                tp,
                rope_gen,
                &arch,
                verify.as_ref(),
                l2_layout,
            );
            return;
        }
        mla::kimi_k3_emit(&dir, ctx, tp, block_spec.as_deref());
    }
    if model_type == "deepseek_v41" || model_type == "deepseek_v41_text" {
        // `--block l` or `--block l..r` emits a multi-layer devblob whose rope tables and
        // KV-pool geometry are validated for those layers; any other invocation falls through
        // to the refusal below.
        let single = emit_config::active().layer_cfg().2;
        let layers: Option<Vec<u32>> = block_spec
            .as_deref()
            .map(|s| {
                let p: Vec<&str> = s.split("..").collect();
                let bad = || panic!("--block {s:?}: expected `l` or `l..r` with l <= r");
                match p.as_slice() {
                    [one] => vec![one.parse::<u32>().unwrap_or_else(|_| bad())],
                    [lo, hi] => {
                        let (lo, hi) = (
                            lo.parse::<u32>().unwrap_or_else(|_| bad()),
                            hi.parse::<u32>().unwrap_or_else(|_| bad()),
                        );
                        if lo > hi {
                            bad();
                        }
                        (lo..=hi).collect()
                    }
                    _ => panic!("--block {s:?}: expected `l` or `l..r` with l <= r"),
                }
            })
            .or_else(|| single.map(|l| vec![l]));
        if let Some(layers) = layers {
            let l = layers[0];
            // A config that does not parse is a DIFFERENT failure from an unemitted part, and
            // saying so keeps a checkpoint problem from reading as missing emit work.
            let c = mla::cfg_dsv41(&dir).unwrap_or_else(|e| {
                panic!(
                    "deepseek_v41 --block {l}: the config does not parse, \
                     so there is nothing to plan a rung against: {e}"
                )
            });
            // Every layer, not just the first: a range whose tail is unemittable must say so
            // before it writes a blob that is short some layers.
            let plan = layers
                .iter()
                .try_fold((), |_, &li| mla::dsv41_emit_block_plan(&c, li).map(|_| ()));
            match plan {
                Ok(_) => {
                    // Every part of this layer is emitted, so write the rung. The prefill width
                    // is the largest requested bucket; `ctx` bounds the rope tables.
                    let t = mla::glm_prefill_buckets_env(ctx)
                        .0
                        .last()
                        .copied()
                        .unwrap_or_else(|| ctx.min(1024));
                    mla::dsv41_emit_block(
                        &dir,
                        &layers,
                        ctx,
                        t,
                        &out,
                        n_cu,
                        tp,
                        rope_gen,
                        &arch,
                        verify.as_ref(),
                    );
                    return;
                }
                Err(report) => panic!("{report}"),
            }
        }
        panic!("{}", dsv41_refusal(&dir));
    }
    if model_type == "glm5_next" {
        assert!(
            block_spec.is_none(),
            "glm5_next currently emits the complete serving model"
        );
        mla::glm53_emit_full(
            &dir,
            ctx,
            &out,
            n_cu,
            tp,
            rope_gen,
            &arch,
            verify.as_ref(),
            l2_layout.filter(|_| emit_config::active().glm53_l2_place),
        );
        return;
    }
    if model_type == "glm_moe_dsa" {
        // GLM `--block` (M2): single-block
        // extraction on the separate GLM emitter. Absent => the unchanged glm_main
        // path (byte-identical).
        // THE HOOK USED TO STOP HERE. `verify` was moved into `emit_dense_gqa` and
        // these early returns dropped it, so `--lean-verify --emit devblob` on
        // GLM-5.2 — the model this repo actually ships — verified nothing and said
        // nothing. That is §4's recurring shape (an arm exists and nothing routes
        // to it) applied to a safety gate, and it is exactly why the manifest now
        // has to state whether the gate ran.
        match &block_spec {
            Some(spec) => glm_emit_block(
                &dir,
                ctx,
                &out,
                n_cu,
                tp,
                spec,
                rope_gen,
                &arch,
                verify.as_ref(),
            ),
            None => glm_main(
                &dir,
                ctx,
                &out,
                n_cu,
                tp,
                rope_gen,
                &arch,
                l2_layout,
                verify.as_ref(),
            ),
        }
        return;
    }
    // Kimi K2.7 / DeepSeek-V2/V3 (plan §5.0/§5.3, M3): plain MLA + MoE, reusing GLM's MLA + MoE emit
    // (NOT rewrite/kimi.rs). model_type "kimi_k2"/"kimi" => Kimi tag; "deepseek_v3"/"deepseek_v2" =>
    // DeepSeek tag. Only the block-extraction (`--block`) device path is wired in M3; a full-model
    // Kimi device emit (the glm_main analogue) is a later milestone.
    // `kimi_k25` is Kimi-K2.7-Code's multimodal wrapper (KimiK25ForConditionalGeneration)
    // over a `kimi_k2` text tower. It is claimed HERE for the same reason `kimi_k3` is
    // claimed above: it nests its geometry under `text_config`, which `cfg_from`
    // (crates/devgen/src/config.rs) treats as "Gemma-4 multimodal" unconditionally, so an
    // unclaimed checkpoint died on Gemma's `layer_types` unwrap — an error naming the
    // wrong field of the wrong architecture. `cfg_glm` reads the nested geometry and the
    // `language_model.model.` weight prefix off the same probe.
    if matches!(
        model_type.as_str(),
        "kimi_k2" | "kimi" | "kimi_k25" | "deepseek_v3" | "deepseek_v2"
    ) {
        let mla_arch = if model_type.starts_with("kimi") {
            MlaArch::Kimi
        } else {
            MlaArch::DeepSeek
        };
        match &block_spec {
            Some(spec) => kimi_emit_block(
                &dir, ctx, &out, n_cu, tp, spec, mla_arch, rope_gen, &arch, verify.as_ref(),
            ),
            None => panic!(
                "{model_type}: M3 supports only single-block extraction on the device path — pass \
                 --block <l>[..<r>] (or PLOW_BLOCK). Full-model Kimi/DeepSeek device emit is a later \
                 milestone."
            ),
        }
        return;
    }
    // Nemotron-3 Mamba-2 hybrid (plan §7, M4): mamba mixer (NEW op) + GQA attn + MoE, one block at a
    // time. Only the `--block` device path is wired in M4; a full-model Nemotron emit is a later
    // milestone (the hybrid layer-count + carried-state plumbing).
    if matches!(model_type.as_str(), "nemotron_h" | "nemotron3" | "nemotron") {
        match &block_spec {
            Some(spec) => nemotron_emit_block(&dir, ctx, &out, n_cu, tp, spec, rope_gen),
            None => panic!(
                "{model_type}: M4 supports only single-block extraction — pass --block <l>[..<r>] \
                 (or PLOW_BLOCK). Full-model Nemotron device emit is a later milestone."
            ),
        }
        return;
    }

    // Phase 2: the dense-GQA family is its own
    // function, so run_verified is now pure dispatch (GLM/Kimi/Nemotron early-return
    // above; everything else is dense). Byte-identical — the body moved verbatim.
    emit_dense_gqa(
        dir,
        ctx,
        out,
        n_cu,
        tp,
        block_spec,
        embed_cubin,
        embed_hsaco,
        rope_gen,
        l2_layout,
        gpu,
        arch,
        verify,
    );
}

#[cfg(test)]
#[path = "lib_tests/flash_merge_map.rs"]
mod flash_merge_map_tests;

#[cfg(test)]
#[path = "lib_tests/gemma_router_emit.rs"]
mod gemma_router_emit_tests;

#[cfg(test)]
#[path = "lib_tests/mode.rs"]
mod mode_tests;

#[cfg(test)]
#[path = "lib_tests/gfx950_coverage.rs"]
mod gfx950_coverage_tests;

/// `require_mla_rope`: the MLA positional-encoding contract, pinned.
///
/// Every case is stated as "this config JSON, therefore this outcome", with the expected theta
/// read back OUT of the same JSON rather than written as a literal — so if the value moves the
/// test moves with it instead of quietly asserting the old number.
#[cfg(test)]
#[path = "lib_tests/mla_rope.rs"]
mod mla_rope_tests;

#[cfg(test)]
#[path = "lib_tests/fp8_key.rs"]
mod fp8_key_tests;

#[cfg(test)]
#[path = "lib_tests/fp8_profile.rs"]
mod fp8_profile_tests;

#[cfg(test)]
#[path = "lib_tests/pick_tile.rs"]
mod pick_tile_tests;

#[cfg(test)]
#[path = "lib_tests/chunk_default.rs"]
mod chunk_default_tests;

#[cfg(test)]
#[path = "lib_tests/emit_capabilities.rs"]
mod emit_capabilities_tests;

#[cfg(test)]
#[path = "lib_tests/token_batch_contract.rs"]
mod token_batch_contract_tests;

#[cfg(test)]
#[path = "lib_tests/xalltoall_heads.rs"]
mod xalltoall_heads_tests;

pub mod fp8_m1_role;
