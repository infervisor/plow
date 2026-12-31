//! Cross-language ABI lock for the device ISA.
//!
//! `crates/packet/src/dev.rs` and `runtime/common/dev_isa.h` describe the same
//! bytes: the Rust side builds the instruction stream, the HIP interpreter
//! executes it. If they drift, the GPU reads garbage — and it reads it silently,
//! because there is no tag to check against.
//!
//! Rather than hand-copy the numbers into two places and hope, this test
//! *compiles the C header* and asks the C compiler for its sizes and offsets,
//! then compares them to Rust's. A field reordered on either side fails here.

use std::mem::{offset_of, size_of};
use std::process::Command;

use packet::dev::{
    DevInst64, DevProgram, PrefillSpan, StreamEnt, TokenBatch, TraceRec, Wait, CTR_STRIDE,
    SPEECH_ATTN_OUT_BF16, SPEECH_ATTN_OUT_FP8_BLK128, SPEECH_ATTN_OUT_Q8, SPEECH_ATTN_QKV_F16,
    SPEECH_CONV2D_ACT_SILU, SPEECH_CONV2D_FUSED_C0_C2, SPEECH_CONV2D_IN_F16, SPEECH_CONV2D_OUT_F16,
    SPEECH_DWCONV_CACHED_GLU_FLAG, SPEECH_DWCONV_IO_BF16, SPEECH_DWCONV_MODE_PACKED_GLU,
    SPEECH_DWCONV_MODE_PACKED_MOD, SPEECH_DWCONV_PW1_F16, SPEECH_DWCONV_WEIGHT_F32,
    SPEECH_ENCDEC_FLAG_BF16, SPEECH_ENCDEC_FLAG_FUSED_QKV, SPEECH_ENCDEC_FLAG_IN_F16,
    SPEECH_ENCDEC_OP_BIDIR_ATTN, SPEECH_ENCDEC_OP_BIDIR_ATTN_TC, SPEECH_ENCDEC_OP_CROSS_KV_PACK,
    SPEECH_ENCDEC_OP_DEC_CROSS_ATTN, SPEECH_ENCDEC_OP_DEC_SELF_ATTN,
    SPEECH_ENCDEC_OP_QKV_NORM_ROPE_F16, SPEECH_ENCDEC_OP_QK_NORM_ROPE,
    SPEECH_ENCDEC_OP_REL_BIDIR_ATTN_TC, SPEECH_ENCDEC_OP_SUB_PACK_FP8, SPEECH_GA_FUSED_QKV_F16,
    SPEECH_GEMM_PATH_ACT_IN, SPEECH_GEMM_PATH_ACT_OUT, SPEECH_GEMM_PATH_BF16,
    SPEECH_GEMM_PATH_DYN_M, SPEECH_GEMM_PATH_F32, SPEECH_GEMM_PATH_FP8_ROW,
    SPEECH_GEMM_PATH_FP8_ROW_IN, SPEECH_GEMM_PATH_FUSED_LN, SPEECH_GEMM_PATH_OUT_F16,
    SPEECH_GEMM_PATH_Q8_PLANAR, SPEECH_GEMM_PATH_Q8_ROW_IN, SPEECH_GLU_SWIGLU_FP8,
    SPEECH_GLU_SWIGLU_GEMM_FP8, SPEECH_GLU_SWIGLU_GEMM_FP8_ROW, SPEECH_JOINT_WEIGHT_BF16,
    SPEECH_JOINT_WEIGHT_F32, SPEECH_JOINT_WEIGHT_FP8, SPEECH_JOINT_WEIGHT_Q8_PLANAR,
    SPEECH_LM_HEAD_ARGMAX_PART, SPEECH_LM_HEAD_ARGMAX_PART_BF16, SPEECH_LN_DOUBLE,
    SPEECH_LN_OUT_BF16, SPEECH_LN_OUT_FP8_BLK128, SPEECH_LN_OUT_FP8_ROW, SPEECH_LN_OUT_Q8,
    SPEECH_LN_OUT_Q8_ROW, SPEECH_REL_ATTN_MODE_PACKED_TC, SPEECH_RMSNORM_OUT_FP8,
    SPEECH_RMSNORM_OUT_FP8_ROW, SPEECH_RNNT_DECODE_ADVANCE, SPEECH_RNNT_JOINT_ARGMAX_PART,
    SPEECH_RNNT_JOINT_ARGMAX_REDUCE, TENSOR_NONE16, TOKEN_BATCH_VERSION,
};
use packet::devbuild::{
    BlobHeader, BlobProgHeader, BlobSectionEntry, BlobTensor, BLOB_MAGIC, BLOB_MAGIC_V7, INIT_NONE,
    NAME_LEN, SECT_F_MUST_UNDERSTAND, SECT_NAME_LEN,
};
use packet::rope::GenTensor;

/// Ask C for `sizeof`/`offsetof` of everything we mirror.
fn c_layout() -> Option<Vec<(String, usize)>> {
    let dir = std::env::temp_dir().join(format!("plow_dev_abi_{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok()?;
    let src = dir.join("probe.c");
    let bin = dir.join("probe");

    let hdr = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../runtime/common/dev_blob.h"
    );
    if !std::path::Path::new(hdr).exists() {
        return None;
    }

    let probe = format!(
        r#"
#include <stddef.h>
#include <stdio.h>
#include "{hdr}"
int main(void) {{
    printf("Wait.size %zu\n", sizeof(PlowWait));
    printf("StreamEnt.size %zu\n", sizeof(PlowStreamEnt));
    printf("DevProgram.size %zu\n", sizeof(PlowProgram));
    printf("DevProgram.trace %zu\n", offsetof(PlowProgram, trace));
    printf("DevProgram.prefill_spans %zu\n", offsetof(PlowProgram, prefill_spans));
    printf("DevProgram.n_prefill_rows %zu\n", offsetof(PlowProgram, n_prefill_rows));
    printf("DevProgram.token_batch %zu\n", offsetof(PlowProgram, token_batch));
    /* The unified token-batch descriptor. It is memcpy'd to the device, so its size and every
     * offset are the ABI; an implicit padding gap would ship stack garbage. */
    printf("TokenBatch.size %zu\n", sizeof(PlowTokenBatch));
    printf("TokenBatch.version %zu\n", offsetof(PlowTokenBatch, version));
    printf("TokenBatch.row_capacity %zu\n", offsetof(PlowTokenBatch, row_capacity));
    printf("TokenBatch.real_rows %zu\n", offsetof(PlowTokenBatch, real_rows));
    printf("TokenBatch.sample_rows %zu\n", offsetof(PlowTokenBatch, sample_rows));
    printf("TokenBatch.n_spans %zu\n", offsetof(PlowTokenBatch, n_spans));
    printf("TokenBatch.flags %zu\n", offsetof(PlowTokenBatch, flags));
    printf("TokenBatch.spans %zu\n", offsetof(PlowTokenBatch, spans));
    printf("TokenBatch.input_ids %zu\n", offsetof(PlowTokenBatch, input_ids));
    printf("TokenBatch.positions %zu\n", offsetof(PlowTokenBatch, positions));
    printf("TokenBatch.active %zu\n", offsetof(PlowTokenBatch, active));
    printf("TokenBatch.sample_rows_idx %zu\n", offsetof(PlowTokenBatch, sample_rows_idx));
    printf("TOKEN_BATCH_VERSION %u\n", (unsigned)PLOW_TOKEN_BATCH_VERSION);
    printf("PrefillSpan.size %zu\n", sizeof(PlowPrefillSpan));
    printf("TraceRec.size %zu\n", sizeof(PlowTraceRec));
    printf("TraceRec.cu %zu\n", offsetof(PlowTraceRec, cu));
    printf("TraceRec.pc %zu\n", offsetof(PlowTraceRec, pc));
    printf("TraceRec.inst %zu\n", offsetof(PlowTraceRec, inst));
    printf("TraceRec.op %zu\n", offsetof(PlowTraceRec, op));
    printf("TraceRec.slice %zu\n", offsetof(PlowTraceRec, slice));
    printf("TraceRec.t_arrive %zu\n", offsetof(PlowTraceRec, t_arrive));
    printf("TraceRec.t_ready %zu\n", offsetof(PlowTraceRec, t_ready));
    printf("TraceRec.t_end %zu\n", offsetof(PlowTraceRec, t_end));
    printf("CTR_STRIDE %u\n", (unsigned)PLOW_CTR_STRIDE);
    /* The container format. It was duplicated by hand and broke twice; now it is locked. */
    printf("BlobTensor.size %zu\n", sizeof(PlowTensorDecl));
    printf("BlobTensor.name %zu\n", offsetof(PlowTensorDecl, name));
    printf("BlobTensor.bytes %zu\n", offsetof(PlowTensorDecl, bytes));
    printf("BlobTensor.init_off %zu\n", offsetof(PlowTensorDecl, init_off));
    printf("NAME_LEN %u\n", (unsigned)PLOW_NAME_LEN);
    printf("BlobHeader.size %zu\n", sizeof(PlowBlobHeader));
    printf("BlobHeader.n_cu %zu\n", offsetof(PlowBlobHeader, n_cu));
    printf("BlobHeader.n_tensor %zu\n", offsetof(PlowBlobHeader, n_tensor));
    printf("BlobHeader.n_prog %zu\n", offsetof(PlowBlobHeader, n_prog));
    printf("BlobHeader.n_kvrow %zu\n", offsetof(PlowBlobHeader, n_kvrow));
    printf("BlobHeader.init_bytes %zu\n", offsetof(PlowBlobHeader, init_bytes));
    printf("ProgHeader.size %zu\n", sizeof(PlowProgHeader));
    printf("ProgHeader.n_counter %zu\n", offsetof(PlowProgHeader, n_counter));
    printf("ProgHeader.t %zu\n", offsetof(PlowProgHeader, t));
    printf("DevInst.size %zu\n", sizeof(PlowDevInst));
    printf("DevInst.op %zu\n", offsetof(PlowDevInst, op));
    printf("DevInst.blocks %zu\n", offsetof(PlowDevInst, blocks));
    printf("DevInst.t %zu\n", offsetof(PlowDevInst, t));
    printf("DevInst.i %zu\n", offsetof(PlowDevInst, i));
    printf("DevInst.fj %zu\n", offsetof(PlowDevInst, fj));
    printf("TENSOR_NONE %u\n", (unsigned)PLOW_TENSOR_NONE);
    /* StreamEnt gates are the ONLY gates on the wire now — lock their offsets too. */
    printf("StreamEnt.wait_ofs %zu\n", offsetof(PlowStreamEnt, wait_ofs));
    printf("StreamEnt.succ_ofs %zu\n", offsetof(PlowStreamEnt, succ_ofs));
    printf("StreamEnt.wait_len %zu\n", offsetof(PlowStreamEnt, wait_len));
    printf("StreamEnt.succ_len %zu\n", offsetof(PlowStreamEnt, succ_len));
    /* v6 section directory */
    printf("SectionEntry.size %zu\n", sizeof(PlowSectionEntry));
    printf("SectionEntry.kind %zu\n", offsetof(PlowSectionEntry, kind));
    printf("SectionEntry.offset %zu\n", offsetof(PlowSectionEntry, offset));
    printf("SectionEntry.size_f %zu\n", offsetof(PlowSectionEntry, size));
    printf("SectionEntry.flags %zu\n", offsetof(PlowSectionEntry, flags));
    printf("SectionEntry.name %zu\n", offsetof(PlowSectionEntry, name));
    printf("SECT_F_MUST_UNDERSTAND %u\n", (unsigned)PLOW_SECT_F_MUST_UNDERSTAND);
    printf("SECT_NAME_LEN %u\n", (unsigned)PLOW_SECT_NAME_LEN);
    /* v7 generated-tensor recipe */
    printf("GenTensor.size %zu\n", sizeof(PlowGenTensor));
    printf("GenTensor.tensor %zu\n", offsetof(PlowGenTensor, tensor));
    printf("GenTensor.kind %zu\n", offsetof(PlowGenTensor, kind));
    printf("GenTensor.ctx %zu\n", offsetof(PlowGenTensor, ctx));
    printf("GenTensor.hd %zu\n", offsetof(PlowGenTensor, hd));
    printf("GenTensor.aux %zu\n", offsetof(PlowGenTensor, aux));
    printf("GenTensor.scale %zu\n", offsetof(PlowGenTensor, scale));
    printf("GenTensor.theta %zu\n", offsetof(PlowGenTensor, theta));
    printf("GenTensor.frac %zu\n", offsetof(PlowGenTensor, frac));
    printf("GenTensor.factor %zu\n", offsetof(PlowGenTensor, factor));
    printf("GenTensor.orig %zu\n", offsetof(PlowGenTensor, orig));
    /* Speech extension ABI mode & flag constants */
    printf("SPEECH_CONV2D_FUSED_C0_C2 %u\n", (unsigned)PLOW_SPEECH_CONV2D_FUSED_C0_C2);
    printf("SPEECH_CONV2D_IN_F16 %u\n", (unsigned)PLOW_SPEECH_CONV2D_IN_F16);
    printf("SPEECH_CONV2D_OUT_F16 %u\n", (unsigned)PLOW_SPEECH_CONV2D_OUT_F16);
    printf("SPEECH_CONV2D_ACT_SILU %u\n", (unsigned)PLOW_SPEECH_CONV2D_ACT_SILU);
    printf("SPEECH_GLU_SWIGLU_FP8 %u\n", (unsigned)PLOW_SPEECH_GLU_SWIGLU_FP8);
    printf("SPEECH_GLU_SWIGLU_GEMM_FP8 %u\n", (unsigned)PLOW_SPEECH_GLU_SWIGLU_GEMM_FP8);
    printf("SPEECH_GLU_SWIGLU_GEMM_FP8_ROW %u\n", (unsigned)PLOW_SPEECH_GLU_SWIGLU_GEMM_FP8_ROW);
    printf("SPEECH_RMSNORM_OUT_FP8 %u\n", (unsigned)PLOW_SPEECH_RMSNORM_OUT_FP8);
    printf("SPEECH_RMSNORM_OUT_FP8_ROW %u\n", (unsigned)PLOW_SPEECH_RMSNORM_OUT_FP8_ROW);
    printf("SPEECH_DWCONV_MODE_PACKED_MOD %u\n", (unsigned)PLOW_SPEECH_DWCONV_MODE_PACKED_MOD);
    printf("SPEECH_DWCONV_MODE_PACKED_GLU %u\n", (unsigned)PLOW_SPEECH_DWCONV_MODE_PACKED_GLU);
    printf("SPEECH_DWCONV_CACHED_GLU_FLAG %u\n", (unsigned)PLOW_SPEECH_DWCONV_CACHED_GLU_FLAG);
    printf("SPEECH_DWCONV_PW1_F16 %u\n", (unsigned)PLOW_SPEECH_DWCONV_PW1_F16);
    printf("SPEECH_DWCONV_WEIGHT_F32 %u\n", (unsigned)PLOW_SPEECH_DWCONV_WEIGHT_F32);
    printf("SPEECH_DWCONV_IO_BF16 %u\n", (unsigned)PLOW_SPEECH_DWCONV_IO_BF16);
    printf("SPEECH_REL_ATTN_MODE_PACKED_TC %u\n", (unsigned)PLOW_SPEECH_REL_ATTN_MODE_PACKED_TC);
    printf("SPEECH_ENCDEC_OP_QK_NORM_ROPE %u\n", (unsigned)PLOW_SPEECH_ENCDEC_OP_QK_NORM_ROPE);
    printf("SPEECH_ENCDEC_OP_BIDIR_ATTN %u\n", (unsigned)PLOW_SPEECH_ENCDEC_OP_BIDIR_ATTN);
    printf("SPEECH_ENCDEC_OP_QKV_NORM_ROPE_F16 %u\n", (unsigned)PLOW_SPEECH_ENCDEC_OP_QKV_NORM_ROPE_F16);
    printf("SPEECH_ENCDEC_OP_BIDIR_ATTN_TC %u\n", (unsigned)PLOW_SPEECH_ENCDEC_OP_BIDIR_ATTN_TC);
    printf("SPEECH_ENCDEC_OP_REL_BIDIR_ATTN_TC %u\n", (unsigned)PLOW_SPEECH_ENCDEC_OP_REL_BIDIR_ATTN_TC);
    printf("SPEECH_ENCDEC_OP_CROSS_KV_PACK %u\n", (unsigned)PLOW_SPEECH_ENCDEC_OP_CROSS_KV_PACK);
    printf("SPEECH_ENCDEC_OP_DEC_SELF_ATTN %u\n", (unsigned)PLOW_SPEECH_ENCDEC_OP_DEC_SELF_ATTN);
    printf("SPEECH_ENCDEC_OP_DEC_CROSS_ATTN %u\n", (unsigned)PLOW_SPEECH_ENCDEC_OP_DEC_CROSS_ATTN);
    printf("SPEECH_ENCDEC_OP_SUB_PACK_FP8 %u\n", (unsigned)PLOW_SPEECH_ENCDEC_OP_SUB_PACK_FP8);
    printf("SPEECH_ENCDEC_FLAG_IN_F16 %u\n", (unsigned)PLOW_SPEECH_ENCDEC_FLAG_IN_F16);
    printf("SPEECH_ENCDEC_FLAG_FUSED_QKV %u\n", (unsigned)PLOW_SPEECH_ENCDEC_FLAG_FUSED_QKV);
    printf("SPEECH_ENCDEC_FLAG_BF16 %u\n", (unsigned)PLOW_SPEECH_ENCDEC_FLAG_BF16);
    printf("SPEECH_GA_FUSED_QKV_F16 %u\n", (unsigned)PLOW_SPEECH_GA_FUSED_QKV_F16);
    printf("SPEECH_RNNT_JOINT_ARGMAX_PART %u\n", (unsigned)PLOW_SPEECH_RNNT_JOINT_ARGMAX_PART);
    printf("SPEECH_RNNT_JOINT_ARGMAX_REDUCE %u\n", (unsigned)PLOW_SPEECH_RNNT_JOINT_ARGMAX_REDUCE);
    printf("SPEECH_RNNT_DECODE_ADVANCE %u\n", (unsigned)PLOW_SPEECH_RNNT_DECODE_ADVANCE);
    printf("SPEECH_LM_HEAD_ARGMAX_PART %u\n", (unsigned)PLOW_SPEECH_LM_HEAD_ARGMAX_PART);
    printf("SPEECH_LM_HEAD_ARGMAX_PART_BF16 %u\n", (unsigned)PLOW_SPEECH_LM_HEAD_ARGMAX_PART_BF16);
    printf("SPEECH_GEMM_PATH_Q8_PLANAR %u\n", (unsigned)PLOW_SPEECH_GEMM_PATH_Q8_PLANAR);
    printf("SPEECH_GEMM_PATH_ACT_IN %u\n", (unsigned)PLOW_SPEECH_GEMM_PATH_ACT_IN);
    printf("SPEECH_GEMM_PATH_ACT_OUT %u\n", (unsigned)PLOW_SPEECH_GEMM_PATH_ACT_OUT);
    printf("SPEECH_GEMM_PATH_FP8_ROW %u\n", (unsigned)PLOW_SPEECH_GEMM_PATH_FP8_ROW);
    printf("SPEECH_GEMM_PATH_FP8_ROW_IN %u\n", (unsigned)PLOW_SPEECH_GEMM_PATH_FP8_ROW_IN);
    printf("SPEECH_GEMM_PATH_BF16 %u\n", (unsigned)PLOW_SPEECH_GEMM_PATH_BF16);
    printf("SPEECH_GEMM_PATH_Q8_ROW_IN %u\n", (unsigned)PLOW_SPEECH_GEMM_PATH_Q8_ROW_IN);
    printf("SPEECH_GEMM_PATH_DYN_M %u\n", (unsigned)PLOW_SPEECH_GEMM_PATH_DYN_M);
    printf("SPEECH_GEMM_PATH_OUT_F16 %u\n", (unsigned)PLOW_SPEECH_GEMM_PATH_OUT_F16);
    printf("SPEECH_GEMM_PATH_F32 %u\n", (unsigned)PLOW_SPEECH_GEMM_PATH_F32);
    printf("SPEECH_GEMM_PATH_FUSED_LN %u\n", (unsigned)PLOW_SPEECH_GEMM_PATH_FUSED_LN);
    printf("SPEECH_LN_OUT_Q8 %u\n", (unsigned)PLOW_SPEECH_LN_OUT_Q8);
    printf("SPEECH_LN_OUT_FP8_BLK128 %u\n", (unsigned)PLOW_SPEECH_LN_OUT_FP8_BLK128);
    printf("SPEECH_LN_OUT_FP8_ROW %u\n", (unsigned)PLOW_SPEECH_LN_OUT_FP8_ROW);
    printf("SPEECH_LN_OUT_BF16 %u\n", (unsigned)PLOW_SPEECH_LN_OUT_BF16);
    printf("SPEECH_LN_OUT_Q8_ROW %u\n", (unsigned)PLOW_SPEECH_LN_OUT_Q8_ROW);
    printf("SPEECH_LN_DOUBLE %u\n", (unsigned)PLOW_SPEECH_LN_DOUBLE);
    printf("SPEECH_ATTN_OUT_Q8 %u\n", (unsigned)PLOW_SPEECH_ATTN_OUT_Q8);
    printf("SPEECH_ATTN_OUT_FP8_BLK128 %u\n", (unsigned)PLOW_SPEECH_ATTN_OUT_FP8_BLK128);
    printf("SPEECH_ATTN_OUT_BF16 %u\n", (unsigned)PLOW_SPEECH_ATTN_OUT_BF16);
    printf("SPEECH_ATTN_QKV_F16 %u\n", (unsigned)PLOW_SPEECH_ATTN_QKV_F16);
    printf("SPEECH_JOINT_WEIGHT_FP8 %u\n", (unsigned)PLOW_SPEECH_JOINT_WEIGHT_FP8);
    printf("SPEECH_JOINT_WEIGHT_Q8_PLANAR %u\n", (unsigned)PLOW_SPEECH_JOINT_WEIGHT_Q8_PLANAR);
    printf("SPEECH_JOINT_WEIGHT_BF16 %u\n", (unsigned)PLOW_SPEECH_JOINT_WEIGHT_BF16);
    printf("SPEECH_JOINT_WEIGHT_F32 %u\n", (unsigned)PLOW_SPEECH_JOINT_WEIGHT_F32);
    return 0;
}}
"#
    );
    std::fs::write(&src, probe).ok()?;

    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    let out = Command::new(cc)
        .arg("-o")
        .arg(&bin)
        .arg(&src)
        .output()
        .ok()?;
    if !out.status.success() {
        panic!(
            "dev_isa.h failed to compile — its own _Static_asserts may have fired:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let run = Command::new(&bin).output().ok()?;
    let text = String::from_utf8_lossy(&run.stdout).into_owned();
    let _ = std::fs::remove_dir_all(&dir);

    Some(
        text.lines()
            .filter_map(|l| {
                let (k, v) = l.split_once(' ')?;
                Some((k.to_string(), v.trim().parse().ok()?))
            })
            .collect(),
    )
}

#[test]
fn rust_and_c_agree_on_the_device_isa() {
    let Some(c) = c_layout() else {
        // No C compiler / header: the const asserts in dev.rs still hold the line.
        eprintln!("skipping: no C toolchain or dev_isa.h not found");
        return;
    };
    let get = |k: &str| -> usize {
        c.iter()
            .find(|(n, _)| n == k)
            .unwrap_or_else(|| panic!("C probe did not report {k}"))
            .1
    };

    assert_eq!(size_of::<Wait>(), get("Wait.size"), "PlowWait size");
    assert_eq!(
        size_of::<StreamEnt>(),
        get("StreamEnt.size"),
        "PlowStreamEnt size"
    );
    assert_eq!(
        size_of::<DevProgram>(),
        get("DevProgram.size"),
        "PlowProgram size"
    );
    assert_eq!(
        offset_of!(DevProgram, trace),
        get("DevProgram.trace"),
        "DevProgram.trace"
    );
    assert_eq!(
        offset_of!(DevProgram, prefill_spans),
        get("DevProgram.prefill_spans"),
        "DevProgram.prefill_spans"
    );
    assert_eq!(
        offset_of!(DevProgram, n_prefill_rows),
        get("DevProgram.n_prefill_rows"),
        "DevProgram.n_prefill_rows"
    );
    // The appended token-batch pointer. Its OFFSET is what proves the field landed after every
    // existing one; its presence is what makes `size_of::<DevProgram>()` refuse a stale object.
    assert_eq!(
        offset_of!(DevProgram, token_batch),
        get("DevProgram.token_batch"),
        "DevProgram.token_batch"
    );
    assert_eq!(
        size_of::<TokenBatch>(),
        get("TokenBatch.size"),
        "PlowTokenBatch size"
    );
    assert_eq!(
        size_of::<PrefillSpan>(),
        get("PrefillSpan.size"),
        "PlowPrefillSpan size (the token batch reuses it verbatim)"
    );
    for (name, rust) in [
        ("TokenBatch.version", offset_of!(TokenBatch, version)),
        (
            "TokenBatch.row_capacity",
            offset_of!(TokenBatch, row_capacity),
        ),
        ("TokenBatch.real_rows", offset_of!(TokenBatch, real_rows)),
        (
            "TokenBatch.sample_rows",
            offset_of!(TokenBatch, sample_rows),
        ),
        ("TokenBatch.n_spans", offset_of!(TokenBatch, n_spans)),
        ("TokenBatch.flags", offset_of!(TokenBatch, flags)),
        ("TokenBatch.spans", offset_of!(TokenBatch, spans)),
        ("TokenBatch.input_ids", offset_of!(TokenBatch, input_ids)),
        ("TokenBatch.positions", offset_of!(TokenBatch, positions)),
        ("TokenBatch.active", offset_of!(TokenBatch, active)),
        (
            "TokenBatch.sample_rows_idx",
            offset_of!(TokenBatch, sample_rows_idx),
        ),
    ] {
        assert_eq!(rust, get(name), "{name}");
    }
    assert_eq!(
        TOKEN_BATCH_VERSION as usize,
        get("TOKEN_BATCH_VERSION"),
        "PLOW_TOKEN_BATCH_VERSION"
    );
    assert_eq!(
        size_of::<TraceRec>(),
        get("TraceRec.size"),
        "PlowTraceRec size"
    );
    assert_eq!(offset_of!(TraceRec, cu), get("TraceRec.cu"), "TraceRec.cu");
    assert_eq!(offset_of!(TraceRec, pc), get("TraceRec.pc"), "TraceRec.pc");
    assert_eq!(
        offset_of!(TraceRec, inst),
        get("TraceRec.inst"),
        "TraceRec.inst"
    );
    assert_eq!(offset_of!(TraceRec, op), get("TraceRec.op"), "TraceRec.op");
    assert_eq!(
        offset_of!(TraceRec, slice),
        get("TraceRec.slice"),
        "TraceRec.slice"
    );
    assert_eq!(
        offset_of!(TraceRec, t_arrive),
        get("TraceRec.t_arrive"),
        "TraceRec.t_arrive"
    );
    assert_eq!(
        offset_of!(TraceRec, t_ready),
        get("TraceRec.t_ready"),
        "TraceRec.t_ready"
    );
    assert_eq!(
        offset_of!(TraceRec, t_end),
        get("TraceRec.t_end"),
        "TraceRec.t_end"
    );
    assert_eq!(
        CTR_STRIDE as usize,
        get("CTR_STRIDE"),
        "counter cache-line stride"
    );

    // The container format. Hand-duplicating it cost a segfault and a silent misparse that
    // ran a stale program against a fresh interpreter; the model just spoke nonsense.
    assert_eq!(
        size_of::<BlobTensor>(),
        get("BlobTensor.size"),
        "PlowTensorDecl size"
    );
    assert_eq!(
        offset_of!(BlobTensor, name),
        get("BlobTensor.name"),
        "BlobTensor.name"
    );
    assert_eq!(
        offset_of!(BlobTensor, bytes),
        get("BlobTensor.bytes"),
        "BlobTensor.bytes"
    );
    assert_eq!(
        offset_of!(BlobTensor, init_off),
        get("BlobTensor.init_off"),
        "BlobTensor.init_off"
    );
    assert_eq!(NAME_LEN, get("NAME_LEN"), "PLOW_NAME_LEN");
    assert_eq!(
        size_of::<BlobHeader>(),
        get("BlobHeader.size"),
        "PlowBlobHeader size"
    );
    assert_eq!(
        offset_of!(BlobHeader, n_cu),
        get("BlobHeader.n_cu"),
        "BlobHeader.n_cu"
    );
    assert_eq!(
        offset_of!(BlobHeader, n_tensor),
        get("BlobHeader.n_tensor"),
        "BlobHeader.n_tensor"
    );
    assert_eq!(
        offset_of!(BlobHeader, n_prog),
        get("BlobHeader.n_prog"),
        "BlobHeader.n_prog"
    );
    assert_eq!(
        offset_of!(BlobHeader, n_kvrow),
        get("BlobHeader.n_kvrow"),
        "BlobHeader.n_kvrow"
    );
    assert_eq!(
        offset_of!(BlobHeader, init_bytes),
        get("BlobHeader.init_bytes"),
        "BlobHeader.init_bytes"
    );
    assert_eq!(
        size_of::<BlobProgHeader>(),
        get("ProgHeader.size"),
        "PlowProgHeader size"
    );
    assert_eq!(
        offset_of!(BlobProgHeader, n_counter),
        get("ProgHeader.n_counter"),
        "ProgHeader.n_counter"
    );
    assert_eq!(
        offset_of!(BlobProgHeader, t),
        get("ProgHeader.t"),
        "ProgHeader.t"
    );
    // the magic must agree too, or the runtime silently accepts an old blob
    assert_eq!(
        BLOB_MAGIC, b"PLOWDEV\x07",
        "blob magic (64-byte DevInst64 format)"
    );
    assert_eq!(INIT_NONE, u64::MAX);
    assert_eq!(
        size_of::<DevInst64>(),
        get("DevInst.size"),
        "PlowDevInst size"
    );

    // Sizes matching is not enough — a swapped pair of same-width fields keeps the
    // size and silently reinterprets the operands. Check every offset.
    assert_eq!(offset_of!(DevInst64, op), get("DevInst.op"));
    assert_eq!(offset_of!(DevInst64, blocks), get("DevInst.blocks"));
    assert_eq!(offset_of!(DevInst64, t), get("DevInst.t"));
    assert_eq!(offset_of!(DevInst64, i), get("DevInst.i"));
    assert_eq!(offset_of!(DevInst64, fj), get("DevInst.fj"));
    assert_eq!(
        TENSOR_NONE16 as usize,
        get("TENSOR_NONE"),
        "PLOW_TENSOR_NONE (u16 wire sentinel)"
    );
    // StreamEnt gates are the only wire gates — a drifted offset deadlocks silently.
    assert_eq!(offset_of!(StreamEnt, wait_ofs), get("StreamEnt.wait_ofs"));
    assert_eq!(offset_of!(StreamEnt, succ_ofs), get("StreamEnt.succ_ofs"));
    assert_eq!(offset_of!(StreamEnt, wait_len), get("StreamEnt.wait_len"));
    assert_eq!(offset_of!(StreamEnt, succ_len), get("StreamEnt.succ_len"));

    // v6 section directory entry
    assert_eq!(
        size_of::<BlobSectionEntry>(),
        get("SectionEntry.size"),
        "PlowSectionEntry size"
    );
    assert_eq!(
        offset_of!(BlobSectionEntry, kind),
        get("SectionEntry.kind"),
        "SectionEntry.kind"
    );
    assert_eq!(
        offset_of!(BlobSectionEntry, offset),
        get("SectionEntry.offset"),
        "SectionEntry.offset"
    );
    assert_eq!(
        offset_of!(BlobSectionEntry, size),
        get("SectionEntry.size_f"),
        "SectionEntry.size"
    );
    assert_eq!(
        offset_of!(BlobSectionEntry, name),
        get("SectionEntry.name"),
        "SectionEntry.name"
    );
    assert_eq!(SECT_NAME_LEN, get("SECT_NAME_LEN"), "PLOW_SECT_NAME_LEN");
    assert_eq!(
        offset_of!(BlobSectionEntry, flags),
        get("SectionEntry.flags"),
        "SectionEntry.flags"
    );
    assert_eq!(
        SECT_F_MUST_UNDERSTAND as usize,
        get("SECT_F_MUST_UNDERSTAND"),
        "PLOW_SECT_F_MUST_UNDERSTAND"
    );

    // v7 generated-tensor recipe. A drifted offset here means the runtime builds
    // a RoPE table from the wrong scalars — fluent, wrong output, no error.
    assert_eq!(
        size_of::<GenTensor>(),
        get("GenTensor.size"),
        "PlowGenTensor size"
    );
    assert_eq!(offset_of!(GenTensor, tensor), get("GenTensor.tensor"));
    assert_eq!(offset_of!(GenTensor, kind), get("GenTensor.kind"));
    assert_eq!(offset_of!(GenTensor, ctx), get("GenTensor.ctx"));
    assert_eq!(offset_of!(GenTensor, hd), get("GenTensor.hd"));
    assert_eq!(offset_of!(GenTensor, aux), get("GenTensor.aux"));
    assert_eq!(offset_of!(GenTensor, scale), get("GenTensor.scale"));
    assert_eq!(offset_of!(GenTensor, theta), get("GenTensor.theta"));
    assert_eq!(offset_of!(GenTensor, frac), get("GenTensor.frac"));
    assert_eq!(offset_of!(GenTensor, factor), get("GenTensor.factor"));
    assert_eq!(offset_of!(GenTensor, orig), get("GenTensor.orig"));
    assert_eq!(
        BLOB_MAGIC_V7, b"PLOWDEV\x09",
        "v7 blob magic (generated tensors)"
    );
    // Speech extension ABI constants — Rust and C header must agree identically.
    for (name, rust_val) in [
        ("SPEECH_CONV2D_FUSED_C0_C2", SPEECH_CONV2D_FUSED_C0_C2),
        ("SPEECH_CONV2D_IN_F16", SPEECH_CONV2D_IN_F16),
        ("SPEECH_CONV2D_OUT_F16", SPEECH_CONV2D_OUT_F16),
        ("SPEECH_CONV2D_ACT_SILU", SPEECH_CONV2D_ACT_SILU),
        ("SPEECH_GLU_SWIGLU_FP8", SPEECH_GLU_SWIGLU_FP8),
        ("SPEECH_GLU_SWIGLU_GEMM_FP8", SPEECH_GLU_SWIGLU_GEMM_FP8),
        (
            "SPEECH_GLU_SWIGLU_GEMM_FP8_ROW",
            SPEECH_GLU_SWIGLU_GEMM_FP8_ROW,
        ),
        ("SPEECH_RMSNORM_OUT_FP8", SPEECH_RMSNORM_OUT_FP8),
        ("SPEECH_RMSNORM_OUT_FP8_ROW", SPEECH_RMSNORM_OUT_FP8_ROW),
        (
            "SPEECH_DWCONV_MODE_PACKED_MOD",
            SPEECH_DWCONV_MODE_PACKED_MOD,
        ),
        (
            "SPEECH_DWCONV_MODE_PACKED_GLU",
            SPEECH_DWCONV_MODE_PACKED_GLU,
        ),
        (
            "SPEECH_DWCONV_CACHED_GLU_FLAG",
            SPEECH_DWCONV_CACHED_GLU_FLAG,
        ),
        ("SPEECH_DWCONV_PW1_F16", SPEECH_DWCONV_PW1_F16),
        ("SPEECH_DWCONV_WEIGHT_F32", SPEECH_DWCONV_WEIGHT_F32),
        ("SPEECH_DWCONV_IO_BF16", SPEECH_DWCONV_IO_BF16),
        (
            "SPEECH_REL_ATTN_MODE_PACKED_TC",
            SPEECH_REL_ATTN_MODE_PACKED_TC,
        ),
        (
            "SPEECH_ENCDEC_OP_QK_NORM_ROPE",
            SPEECH_ENCDEC_OP_QK_NORM_ROPE,
        ),
        ("SPEECH_ENCDEC_OP_BIDIR_ATTN", SPEECH_ENCDEC_OP_BIDIR_ATTN),
        (
            "SPEECH_ENCDEC_OP_QKV_NORM_ROPE_F16",
            SPEECH_ENCDEC_OP_QKV_NORM_ROPE_F16,
        ),
        (
            "SPEECH_ENCDEC_OP_BIDIR_ATTN_TC",
            SPEECH_ENCDEC_OP_BIDIR_ATTN_TC,
        ),
        (
            "SPEECH_ENCDEC_OP_REL_BIDIR_ATTN_TC",
            SPEECH_ENCDEC_OP_REL_BIDIR_ATTN_TC,
        ),
        (
            "SPEECH_ENCDEC_OP_CROSS_KV_PACK",
            SPEECH_ENCDEC_OP_CROSS_KV_PACK,
        ),
        (
            "SPEECH_ENCDEC_OP_DEC_SELF_ATTN",
            SPEECH_ENCDEC_OP_DEC_SELF_ATTN,
        ),
        (
            "SPEECH_ENCDEC_OP_DEC_CROSS_ATTN",
            SPEECH_ENCDEC_OP_DEC_CROSS_ATTN,
        ),
        (
            "SPEECH_ENCDEC_OP_SUB_PACK_FP8",
            SPEECH_ENCDEC_OP_SUB_PACK_FP8,
        ),
        ("SPEECH_ENCDEC_FLAG_IN_F16", SPEECH_ENCDEC_FLAG_IN_F16),
        ("SPEECH_ENCDEC_FLAG_FUSED_QKV", SPEECH_ENCDEC_FLAG_FUSED_QKV),
        ("SPEECH_ENCDEC_FLAG_BF16", SPEECH_ENCDEC_FLAG_BF16),
        ("SPEECH_GA_FUSED_QKV_F16", SPEECH_GA_FUSED_QKV_F16),
        (
            "SPEECH_RNNT_JOINT_ARGMAX_PART",
            SPEECH_RNNT_JOINT_ARGMAX_PART,
        ),
        (
            "SPEECH_RNNT_JOINT_ARGMAX_REDUCE",
            SPEECH_RNNT_JOINT_ARGMAX_REDUCE,
        ),
        ("SPEECH_RNNT_DECODE_ADVANCE", SPEECH_RNNT_DECODE_ADVANCE),
        ("SPEECH_LM_HEAD_ARGMAX_PART", SPEECH_LM_HEAD_ARGMAX_PART),
        (
            "SPEECH_LM_HEAD_ARGMAX_PART_BF16",
            SPEECH_LM_HEAD_ARGMAX_PART_BF16,
        ),
        ("SPEECH_GEMM_PATH_Q8_PLANAR", SPEECH_GEMM_PATH_Q8_PLANAR),
        ("SPEECH_GEMM_PATH_ACT_IN", SPEECH_GEMM_PATH_ACT_IN),
        ("SPEECH_GEMM_PATH_ACT_OUT", SPEECH_GEMM_PATH_ACT_OUT),
        ("SPEECH_GEMM_PATH_FP8_ROW", SPEECH_GEMM_PATH_FP8_ROW),
        ("SPEECH_GEMM_PATH_FP8_ROW_IN", SPEECH_GEMM_PATH_FP8_ROW_IN),
        ("SPEECH_GEMM_PATH_BF16", SPEECH_GEMM_PATH_BF16),
        ("SPEECH_GEMM_PATH_Q8_ROW_IN", SPEECH_GEMM_PATH_Q8_ROW_IN),
        ("SPEECH_GEMM_PATH_DYN_M", SPEECH_GEMM_PATH_DYN_M),
        ("SPEECH_GEMM_PATH_OUT_F16", SPEECH_GEMM_PATH_OUT_F16),
        ("SPEECH_GEMM_PATH_F32", SPEECH_GEMM_PATH_F32),
        ("SPEECH_GEMM_PATH_FUSED_LN", SPEECH_GEMM_PATH_FUSED_LN),
        ("SPEECH_LN_OUT_Q8", SPEECH_LN_OUT_Q8),
        ("SPEECH_LN_OUT_FP8_BLK128", SPEECH_LN_OUT_FP8_BLK128),
        ("SPEECH_LN_OUT_FP8_ROW", SPEECH_LN_OUT_FP8_ROW),
        ("SPEECH_LN_OUT_BF16", SPEECH_LN_OUT_BF16),
        ("SPEECH_LN_OUT_Q8_ROW", SPEECH_LN_OUT_Q8_ROW),
        ("SPEECH_LN_DOUBLE", SPEECH_LN_DOUBLE),
        ("SPEECH_ATTN_OUT_Q8", SPEECH_ATTN_OUT_Q8),
        ("SPEECH_ATTN_OUT_FP8_BLK128", SPEECH_ATTN_OUT_FP8_BLK128),
        ("SPEECH_ATTN_OUT_BF16", SPEECH_ATTN_OUT_BF16),
        ("SPEECH_ATTN_QKV_F16", SPEECH_ATTN_QKV_F16),
        ("SPEECH_JOINT_WEIGHT_FP8", SPEECH_JOINT_WEIGHT_FP8),
        (
            "SPEECH_JOINT_WEIGHT_Q8_PLANAR",
            SPEECH_JOINT_WEIGHT_Q8_PLANAR,
        ),
        ("SPEECH_JOINT_WEIGHT_BF16", SPEECH_JOINT_WEIGHT_BF16),
        ("SPEECH_JOINT_WEIGHT_F32", SPEECH_JOINT_WEIGHT_F32),
    ] {
        assert_eq!(rust_val as usize, get(name), "{name}");
    }
}

#[test]
fn speech_typed_data_buffer_layouts_and_zero_copy_views() {
    use packet::typed_abi::{
        speech_rnnt_decode_state_u32s, speech_rnnt_decode_state_view, SpeechEncDecDecMeta,
        SpeechEncDecRowMeta, SpeechPackedRowBounds, SpeechRnntDecodeClipState,
        SpeechRnntDecodeHeader,
    };

    // Exact #[repr(C)] layout lock for CUDA host<->device buffers.
    assert_eq!(size_of::<SpeechPackedRowBounds>(), 8);
    assert_eq!(offset_of!(SpeechPackedRowBounds, start), 0);
    assert_eq!(offset_of!(SpeechPackedRowBounds, end), 4);

    assert_eq!(size_of::<SpeechEncDecRowMeta>(), 8);
    assert_eq!(offset_of!(SpeechEncDecRowMeta, slot), 0);
    assert_eq!(offset_of!(SpeechEncDecRowMeta, frame), 4);

    assert_eq!(size_of::<SpeechEncDecDecMeta>(), 16);
    assert_eq!(offset_of!(SpeechEncDecDecMeta, slot), 0);
    assert_eq!(offset_of!(SpeechEncDecDecMeta, pos), 4);
    assert_eq!(offset_of!(SpeechEncDecDecMeta, enc_len), 8);
    assert_eq!(offset_of!(SpeechEncDecDecMeta, active), 12);

    assert_eq!(size_of::<SpeechRnntDecodeHeader>(), 32);
    assert_eq!(offset_of!(SpeechRnntDecodeHeader, n_clips), 0);
    assert_eq!(offset_of!(SpeechRnntDecodeHeader, pred_count), 4);
    assert_eq!(offset_of!(SpeechRnntDecodeHeader, joint_rows), 8);
    assert_eq!(offset_of!(SpeechRnntDecodeHeader, window_w), 12);
    assert_eq!(offset_of!(SpeechRnntDecodeHeader, max_sym), 16);
    assert_eq!(offset_of!(SpeechRnntDecodeHeader, blank_id), 20);
    assert_eq!(offset_of!(SpeechRnntDecodeHeader, scratch_slot), 24);
    assert_eq!(offset_of!(SpeechRnntDecodeHeader, max_toks), 28);

    assert_eq!(size_of::<SpeechRnntDecodeClipState>(), 32);
    assert_eq!(offset_of!(SpeechRnntDecodeClipState, enc_base), 0);
    assert_eq!(offset_of!(SpeechRnntDecodeClipState, enc_frames), 4);
    assert_eq!(offset_of!(SpeechRnntDecodeClipState, cur_frame), 8);
    assert_eq!(offset_of!(SpeechRnntDecodeClipState, sym_at_frame), 12);
    assert_eq!(offset_of!(SpeechRnntDecodeClipState, slot), 16);
    assert_eq!(offset_of!(SpeechRnntDecodeClipState, done_flag), 20);
    assert_eq!(offset_of!(SpeechRnntDecodeClipState, out_len), 24);
    assert_eq!(offset_of!(SpeechRnntDecodeClipState, row_start), 28);

    // Zero-copy round-trip of dec_state buffer (`[header | clips[rung] | toks[rung][max_toks]]`).
    let rung_items = 4usize;
    let max_toks = 32usize;
    let mut words = vec![0u32; speech_rnnt_decode_state_u32s(rung_items, max_toks)];
    let hdr = SpeechRnntDecodeHeader {
        n_clips: 2,
        pred_count: 1,
        joint_rows: 16,
        window_w: 8,
        max_sym: 10,
        blank_id: 1024,
        scratch_slot: 63,
        max_toks: max_toks as u32,
    };
    words[..8].copy_from_slice(&[
        hdr.n_clips,
        hdr.pred_count,
        hdr.joint_rows,
        hdr.window_w,
        hdr.max_sym,
        hdr.blank_id,
        hdr.scratch_slot,
        hdr.max_toks,
    ]);
    let clip1 = SpeechRnntDecodeClipState {
        enc_base: 100,
        enc_frames: 50,
        cur_frame: 12,
        sym_at_frame: 1,
        slot: 5,
        done_flag: 0,
        out_len: 2,
        row_start: 8,
    };
    words[16..24].copy_from_slice(&[
        clip1.enc_base,
        clip1.enc_frames,
        clip1.cur_frame,
        clip1.sym_at_frame,
        clip1.slot,
        clip1.done_flag,
        clip1.out_len,
        clip1.row_start,
    ]);
    let tok_base = 8 + rung_items * 8;
    words[tok_base + max_toks] = 42;
    words[tok_base + max_toks + 1] = 77;

    let (parsed_hdr, parsed_clips, parsed_toks) =
        speech_rnnt_decode_state_view(&words, rung_items, 2, max_toks);
    assert_eq!(*parsed_hdr, hdr);
    assert_eq!(parsed_clips[1], clip1);
    assert_eq!(parsed_toks[max_toks..max_toks + 2], [42, 77]);
}
