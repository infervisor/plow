//! Zero-cost `#[repr(C)]` 64-byte typed instruction overlays for [`DevInst64`]
//! (and matching borrowed views for unpacked compiler [`DevInst`]).
//!
//! Every `*Inst64` struct is layout-identical to [`DevInst64`] (64 bytes, 4-byte
//! aligned, `t` handles at byte 16 for the GPU's 16-byte vector load), locked by
//! compile-time `size_of` / `align_of` / `offset_of!` assertions and mirrored
//! byte-for-byte in `runtime/common/dev_isa.h`.

use crate::dev::{DevInst, DevInst64, DevOp, TENSOR_NONE16};

macro_rules! assert_inst64_layout {
    ($ty:ty, $first_t:ident, $first_i:ident) => {
        const _: () = assert!(std::mem::size_of::<$ty>() == std::mem::size_of::<DevInst64>());
        const _: () = assert!(std::mem::align_of::<$ty>() == std::mem::align_of::<DevInst64>());
        const _: () = assert!(std::mem::offset_of!($ty, op) == std::mem::offset_of!(DevInst64, op));
        const _: () =
            assert!(std::mem::offset_of!($ty, blocks) == std::mem::offset_of!(DevInst64, blocks));
        const _: () =
            assert!(std::mem::offset_of!($ty, $first_t) == std::mem::offset_of!(DevInst64, t));
        const _: () =
            assert!(std::mem::offset_of!($ty, $first_i) == std::mem::offset_of!(DevInst64, i));
    };
}

/// Safe zero-copy overlay cast between `DevInst64` and a layout-verified 64-byte view.
///
/// # Safety
/// Every `*Inst64` type is `#[repr(C)]`, size 64, align 4, and consists solely of
/// `u16`/`u32` fields where every bit pattern is valid.
#[inline(always)]
unsafe fn ref_as<T>(inst: &DevInst64) -> &T {
    debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<DevInst64>());
    debug_assert_eq!(std::mem::align_of::<T>(), std::mem::align_of::<DevInst64>());
    // SAFETY: caller guarantees `T` is a 64-byte all-POD `#[repr(C)]` overlay of `DevInst64`.
    unsafe { &*(inst as *const DevInst64 as *const T) }
}

#[inline(always)]
unsafe fn mut_as<T>(inst: &mut DevInst64) -> &mut T {
    debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<DevInst64>());
    debug_assert_eq!(std::mem::align_of::<T>(), std::mem::align_of::<DevInst64>());
    // SAFETY: caller guarantees `T` is a 64-byte all-POD `#[repr(C)]` overlay of `DevInst64`.
    unsafe { &mut *(inst as *mut DevInst64 as *mut T) }
}

/// Typed 64-byte view for GEMM/FP8-GEMM ops (`Gemm`, `GemmMed`, `GemmSmall`, `GemmWide`,
/// `GemmFp8`, `GemmMedFp8`, `GemmSmallFp8`, `GemmWideFp8`, `GemmC5Fp8`, `GemmFp8Mx`, `GemmNorm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct GemmInst64 {
    pub op: u16,
    pub blocks: u16,
    pub fj: [u32; 3],
    pub c: u16,
    pub a: u16,
    pub b: u16,
    pub a_scale: u16,
    pub w_scale: u16,
    pub t5: u16,
    pub t6: u16,
    pub bias: u16,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub rope_off: u32,
    pub a_row0: u32,
    pub c_row0: u32,
    pub tmap_a: u32,
    pub tmap_b: u32,
}
assert_inst64_layout!(GemmInst64, c, m);

/// Typed 64-byte view for `GemmGlu` and `GemmGluFp8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct GemmGluInst64 {
    pub op: u16,
    pub blocks: u16,
    pub alpha_bits: u32,
    pub limit_bits: u32,
    pub fj2: u32,
    pub fu: u16,
    pub a: u16,
    pub w_gate: u16,
    pub a_scale: u16,
    pub g_scale: u16,
    pub w_up: u16,
    pub u_scale: u16,
    pub bias_up: u16,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub tmap_a: u32,
    pub a_row0: u32,
    pub act: u32,
    pub tmap_gate: u32,
    pub tmap_up: u32,
}
assert_inst64_layout!(GemmGluInst64, fu, m);

/// Typed 64-byte view for `QuantFp8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct QuantFp8Inst64 {
    pub op: u16,
    pub blocks: u16,
    pub fj: [u32; 3],
    pub xq: u16,
    pub x: u16,
    pub a_scale: u16,
    pub gate: u16,
    pub up: u16,
    pub t5: u16,
    pub t6: u16,
    pub t7: u16,
    pub m: u32,
    pub k: u32,
    pub act: u32,
    pub i3: u32,
    pub i4: u32,
    pub i5: u32,
    pub i6: u32,
    pub i7: u32,
}
assert_inst64_layout!(QuantFp8Inst64, xq, m);

/// Typed 64-byte view for `RmsNorm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RmsNormInst64 {
    pub op: u16,
    pub blocks: u16,
    pub eps_bits: u32,
    pub fj1: u32,
    pub fj2: u32,
    pub out: u16,
    pub x: u16,
    pub gamma: u16,
    pub xq: u16,
    pub ascale: u16,
    pub t5: u16,
    pub t6: u16,
    pub t7: u16,
    pub rows: u32,
    pub feat: u32,
    pub flags: u32,
    pub i3: u32,
    pub i4: u32,
    pub i5: u32,
    pub i6: u32,
    pub norm_offset: u32,
}
assert_inst64_layout!(RmsNormInst64, out, rows);

/// Typed 64-byte view for `NormResidualNorm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct NormResidualNormInst64 {
    pub op: u16,
    pub blocks: u16,
    pub eps_bits: u32,
    pub scale_bits: u32,
    pub fj2: u32,
    pub out: u16,
    pub resid: u16,
    pub a: u16,
    pub b: u16,
    pub gamma_b: u16,
    pub gamma_n: u16,
    pub t6: u16,
    pub t7: u16,
    pub rows: u32,
    pub feat: u32,
    pub i2: u32,
    pub i3: u32,
    pub i4: u32,
    pub i5: u32,
    pub i6: u32,
    pub i7: u32,
}
assert_inst64_layout!(NormResidualNormInst64, out, rows);

/// Typed 64-byte view for `HeadNormRope` and `HeadNormRopeFp8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct HeadNormRopeInst64 {
    pub op: u16,
    pub blocks: u16,
    pub eps_bits: u32,
    pub out_stride: u32,
    pub kv_mask: u32,
    pub out: u16,
    pub x: u16,
    pub gamma: u16,
    pub cos: u16,
    pub sin: u16,
    pub pos: u16,
    pub scale: u16,
    pub t7: u16,
    pub ntok: u32,
    pub nhead: u32,
    pub hd: u32,
    pub out_row0: u32,
    pub flags: u32,
    pub pair_mode: u32,
    pub n_batch_kv: u32,
    pub i7: u32,
}
assert_inst64_layout!(HeadNormRopeInst64, out, ntok);

/// Typed 64-byte view for `FlashPrefill` and `FlashPrefillFp8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct FlashPrefillInst64 {
    pub op: u16,
    pub blocks: u16,
    pub scale_bits: u32,
    pub kv_stride: u32,
    pub kv_mask: u32,
    pub o_part: u16,
    pub ml_part: u16,
    pub q: u16,
    pub k: u16,
    pub v: u16,
    pub o_final: u16,
    pub k_scale: u16,
    pub v_scale: u16,
    pub n_q: u32,
    pub n_kv: u32,
    pub n_head: u32,
    pub n_kv_head: u32,
    pub q_pos0: u32,
    pub window: u32,
    pub hd: u32,
    pub nsplit: u32,
}
assert_inst64_layout!(FlashPrefillInst64, o_part, n_q);

/// Typed 64-byte view for `FlashDecode` and `FlashDecodeFp8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct FlashDecodeInst64 {
    pub op: u16,
    pub blocks: u16,
    pub scale_bits: u32,
    pub fj1: u32,
    pub fj2: u32,
    pub o_part: u16,
    pub ml_part: u16,
    pub q: u16,
    pub k: u16,
    pub v: u16,
    pub kv_len: u16,
    pub decode_slot_or_k_scale: u16,
    pub v_scale: u16,
    pub n_batch: u32,
    pub n_head: u32,
    pub n_kv_head: u32,
    pub kv_stride: u32,
    pub window: u32,
    pub nsplit: u32,
    pub hd: u32,
    pub i7: u32,
}
assert_inst64_layout!(FlashDecodeInst64, o_part, n_batch);

impl FlashDecodeInst64 {
    /// Folded depth-attention output tensor handle packed in the low 16 bits of `fj2`.
    #[inline]
    pub const fn fold_out_handle(&self) -> u16 {
        (self.fj2 & 0xffff) as u16
    }
}

/// Typed 64-byte view for `MoeRouterGemmaPf`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct MoeRouterGemmaPfInst64 {
    pub op: u16,
    pub blocks: u16,
    pub root_bits: u32,
    pub eps_bits: u32,
    pub fj2: u32,
    pub table: u16,
    pub resid: u16,
    pub proj: u16,
    pub scale: u16,
    pub per_expert_scale: u16,
    pub t5: u16,
    pub t6: u16,
    pub t7: u16,
    pub hidden: u32,
    pub n_exp: u32,
    pub k: u32,
    pub rows: u32,
    pub i4: u32,
    pub i5: u32,
    pub i6: u32,
    pub i7: u32,
}
assert_inst64_layout!(MoeRouterGemmaPfInst64, table, hidden);

/// Typed 64-byte view for `MoeAlignGemmaPf`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct MoeAlignGemmaInst64 {
    pub op: u16,
    pub blocks: u16,
    pub fj: [u32; 3],
    pub meta: u16,
    pub table: u16,
    pub row_token: u16,
    pub row_partidx: u16,
    pub row_gate: u16,
    pub t5: u16,
    pub t6: u16,
    pub t7: u16,
    pub rows: u32,
    pub n_exp: u32,
    pub k: u32,
    pub min_rows: u32,
    pub i4: u32,
    pub i5: u32,
    pub i6: u32,
    pub i7: u32,
}
assert_inst64_layout!(MoeAlignGemmaInst64, meta, rows);

/// Typed 64-byte view for `MoeGroupGluGemmaPf` and `MoeGroupGluGemmaPfW8a8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct MoeGroupGluGemmaPfInst64 {
    pub op: u16,
    pub blocks: u16,
    pub fj: [u32; 3],
    pub fu: u16,
    pub x: u16,
    pub ewt: u16,
    pub meta: u16,
    pub row_token: u16,
    pub ascale: u16,
    pub est: u16,
    pub t7: u16,
    pub inter: u32,
    pub hidden: u32,
    pub n_exp: u32,
    pub i3: u32,
    pub i4: u32,
    pub act: u32,
    pub i6: u32,
    pub i7: u32,
}
assert_inst64_layout!(MoeGroupGluGemmaPfInst64, fu, inter);

/// Typed 64-byte view for `MoeGroupDownGemmaPf` and `MoeGroupDownGemmaPfW8a8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct MoeGroupDownGemmaPfInst64 {
    pub op: u16,
    pub blocks: u16,
    pub fj: [u32; 3],
    pub part: u16,
    pub fu: u16,
    pub ewt: u16,
    pub meta: u16,
    pub row_partidx: u16,
    pub row_gate: u16,
    pub est: u16,
    pub fscale: u16,
    pub hidden: u32,
    pub inter: u32,
    pub n_exp: u32,
    pub i3: u32,
    pub i4: u32,
    pub i5: u32,
    pub i6: u32,
    pub i7: u32,
}
assert_inst64_layout!(MoeGroupDownGemmaPfInst64, part, hidden);

/// Typed 64-byte view for `MoeExpertGluNormGemma` and `MoeExpertGluGemmaFp8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct MoeExpertGluGemmaInst64 {
    pub op: u16,
    pub blocks: u16,
    pub eps_bits: u32,
    pub fj1: u32,
    pub fj2: u32,
    pub fu: u16,
    pub x: u16,
    pub table: u16,
    pub ewt: u16,
    /// `gamma` for `MoeExpertGluNormGemma`, `est` (expert scale table) for `MoeExpertGluGemmaFp8`.
    pub gamma_or_est: u16,
    pub xn_scratch: u16,
    pub meta: u16,
    pub row_token: u16,
    pub k: u32,
    pub inter: u32,
    pub hidden: u32,
    pub n_exp: u32,
    pub act_bf16: u32,
    pub batch_rows: u32,
    pub group_min_rows: u32,
    pub act_fp8: u32,
}
assert_inst64_layout!(MoeExpertGluGemmaInst64, fu, k);

/// Typed 64-byte view for `MoeExpertDownGemma` and `MoeExpertDownGemmaFp8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct MoeExpertDownGemmaInst64 {
    pub op: u16,
    pub blocks: u16,
    pub fj: [u32; 3],
    pub part: u16,
    pub fu: u16,
    pub table: u16,
    pub ewt: u16,
    pub est: u16,
    pub meta: u16,
    pub row_partidx: u16,
    pub row_gate: u16,
    pub k: u32,
    pub hidden: u32,
    pub inter: u32,
    pub n_exp: u32,
    pub i4: u32,
    pub batch_rows: u32,
    pub group_min_rows: u32,
    pub i7: u32,
}
assert_inst64_layout!(MoeExpertDownGemmaInst64, part, k);

/// Typed 64-byte view for `MoeCombineNormGemma` and `MoeCombineNormGemmaPf`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct MoeCombineGemmaInst64 {
    pub op: u16,
    pub blocks: u16,
    pub eps_bits: u32,
    pub fj1: u32,
    pub fj2: u32,
    pub out: u16,
    pub part: u16,
    pub resid: u16,
    pub gamma: u16,
    pub t4: u16,
    pub t5: u16,
    pub t6: u16,
    pub t7: u16,
    pub hidden: u32,
    pub k: u32,
    pub rows: u32,
    pub i3: u32,
    pub i4: u32,
    pub i5: u32,
    pub i6: u32,
    pub i7: u32,
}
assert_inst64_layout!(MoeCombineGemmaInst64, out, hidden);

/// Typed 64-byte view for `RowGather`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RowGatherInst64 {
    pub op: u16,
    pub blocks: u16,
    pub fj: [u32; 3],
    pub out: u16,
    pub x: u16,
    pub rows: u16,
    pub t3: u16,
    pub t4: u16,
    pub t5: u16,
    pub t6: u16,
    pub t7: u16,
    pub count: u32,
    pub hidden: u32,
    pub max_rows: u32,
    pub i3: u32,
    pub i4: u32,
    pub i5: u32,
    pub i6: u32,
    pub i7: u32,
}
assert_inst64_layout!(RowGatherInst64, out, count);

/// Typed 64-byte view for `SoftCap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SoftCapInst64 {
    pub op: u16,
    pub blocks: u16,
    pub cap_bits: u32,
    pub fj1: u32,
    pub fj2: u32,
    pub out: u16,
    pub x: u16,
    pub t2: u16,
    pub t3: u16,
    pub t4: u16,
    pub t5: u16,
    pub t6: u16,
    pub t7: u16,
    pub elements: u32,
    pub i1: u32,
    pub i2: u32,
    pub i3: u32,
    pub i4: u32,
    pub i5: u32,
    pub i6: u32,
    pub i7: u32,
}
assert_inst64_layout!(SoftCapInst64, out, elements);

/// Typed 64-byte view for `Argmax`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ArgmaxInst64 {
    pub op: u16,
    pub blocks: u16,
    pub fj: [u32; 3],
    pub part: u16,
    pub x: u16,
    pub t2: u16,
    pub t3: u16,
    pub t4: u16,
    pub t5: u16,
    pub t6: u16,
    pub t7: u16,
    pub n: u32,
    pub n_batch: u32,
    pub i2: u32,
    pub i3: u32,
    pub i4: u32,
    pub i5: u32,
    pub i6: u32,
    pub i7: u32,
}
assert_inst64_layout!(ArgmaxInst64, part, n);

/// Typed 64-byte view for `ArgmaxFin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ArgmaxFinInst64 {
    pub op: u16,
    pub blocks: u16,
    pub fj: [u32; 3],
    pub ids: u16,
    pub part: u16,
    pub t2: u16,
    pub t3: u16,
    pub t4: u16,
    pub t5: u16,
    pub t6: u16,
    pub t7: u16,
    pub n_blocks: u32,
    pub n_batch: u32,
    pub i2: u32,
    pub i3: u32,
    pub i4: u32,
    pub i5: u32,
    pub i6: u32,
    pub i7: u32,
}
assert_inst64_layout!(ArgmaxFinInst64, ids, n_blocks);

/// Typed 64-byte view for `GemvF32Out`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct GemvF32OutInst64 {
    pub op: u16,
    pub blocks: u16,
    pub f0_bits: u32,
    pub fj1: u32,
    pub fj2: u32,
    pub out: u16,
    pub x: u16,
    pub w: u16,
    pub t3: u16,
    pub t4: u16,
    pub t5: u16,
    pub t6: u16,
    pub t7: u16,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub i3: u32,
    pub i4: u32,
    pub i5: u32,
    pub i6: u32,
    pub flags: u32,
}
assert_inst64_layout!(GemvF32OutInst64, out, m);

/// Typed 64-byte view for `GemvFp8` (per-channel E4M3 weight-only decode GEMV).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct GemvFp8Inst64 {
    pub op: u16,
    pub blocks: u16,
    pub fj: [u32; 3],
    pub out: u16,
    pub x: u16,
    pub w_fp8: u16,
    pub t3: u16,
    pub t4: u16,
    pub w_scale: u16,
    pub t6: u16,
    pub bias: u16,
    pub rows: u32,
    pub n: u32,
    pub k: u32,
    pub i3: u32,
    pub i4: u32,
    pub i5: u32,
    pub i6: u32,
    pub i7: u32,
}
assert_inst64_layout!(GemvFp8Inst64, out, rows);

/// Typed 64-byte view for `GemvQkv` and `GemvQkvFp8`.
/// For `GemvQkvFp8`, `i5`/`i6`/`i7` hold the tensor handles for `(sq, sk, sv)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct GemvQkvInst64 {
    pub op: u16,
    pub blocks: u16,
    pub fj: [u32; 3],
    pub qg: u16,
    pub x: u16,
    pub wq: u16,
    pub kg: u16,
    pub wk: u16,
    pub vg: u16,
    pub wv: u16,
    pub t7: u16,
    pub m: u32,
    pub qd: u32,
    pub k: u32,
    pub kd: u32,
    pub vd: u32,
    pub i5: u32,
    pub i6: u32,
    pub i7: u32,
}
assert_inst64_layout!(GemvQkvInst64, qg, m);

impl GemvQkvInst64 {
    /// Per-channel scale tensor handles `(sq, sk, sv)` for `GemvQkvFp8`.
    #[inline]
    pub fn fp8_scale_handles(&self) -> Option<(u16, u16, u16)> {
        Some((
            u16::try_from(self.i5).ok()?,
            u16::try_from(self.i6).ok()?,
            u16::try_from(self.i7).ok()?,
        ))
    }
}

/// Typed 64-byte view for `GemvGlu` and `GemvGluFp8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct GemvGluInst64 {
    pub op: u16,
    pub blocks: u16,
    pub fj: [u32; 3],
    pub fu: u16,
    pub x: u16,
    pub w_gate: u16,
    pub g_scale: u16,
    pub u_scale: u16,
    pub w_up: u16,
    pub t6: u16,
    pub t7: u16,
    pub m: u32,
    pub inter: u32,
    pub k: u32,
    pub i3: u32,
    pub i4: u32,
    pub act: u32,
    pub i6: u32,
    pub i7: u32,
}
assert_inst64_layout!(GemvGluInst64, fu, m);

/// Typed 64-byte view for `AddNorm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct AddNormInst64 {
    pub op: u16,
    pub blocks: u16,
    pub eps_bits: u32,
    pub fj1: u32,
    pub fj2: u32,
    pub out: u16,
    pub resid: u16,
    pub a: u16,
    pub delta: u16,
    pub gamma: u16,
    pub t5: u16,
    pub t6: u16,
    pub t7: u16,
    pub rows: u32,
    pub hidden: u32,
    pub i2: u32,
    pub i3: u32,
    pub i4: u32,
    pub i5: u32,
    pub i6: u32,
    pub i7: u32,
}
assert_inst64_layout!(AddNormInst64, out, rows);

/// Typed 64-byte view for `SampleSmallF32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SampleSmallF32Inst64 {
    pub op: u16,
    pub blocks: u16,
    pub fj0: u32,
    pub eoff: u32,
    pub fj2: u32,
    pub out_codes: u16,
    pub logits: u16,
    pub params: u16,
    pub ctl: u16,
    pub seed: u16,
    pub history: u16,
    pub force: u16,
    pub eidx: u16,
    pub rows: u32,
    pub vocab: u32,
    pub codebooks: u32,
    pub out_col0: u32,
    pub coord: u32,
    pub bitmap_words: u32,
    pub min_frames: u32,
    pub i7: u32,
}
assert_inst64_layout!(SampleSmallF32Inst64, out_codes, rows);

/// Typed 64-byte view for `SampleFishBf16`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SampleFishBf16Inst64 {
    pub op: u16,
    pub blocks: u16,
    pub fj0: u32,
    pub ras_limit: u32,
    pub fj2: u32,
    pub out_codes: u16,
    pub logits: u16,
    pub params: u16,
    pub top_k: u16,
    pub seed: u16,
    pub step: u16,
    pub history: u16,
    pub out_flat: u16,
    pub rows: u32,
    pub vocab: u32,
    pub codebooks: u32,
    pub out_col0: u32,
    pub coord: u32,
    pub ras_window: u32,
    pub flags: u32,
    pub lstride: u32,
}
assert_inst64_layout!(SampleFishBf16Inst64, out_codes, rows);

/// Typed 64-byte view for `Embed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct EmbedInst64 {
    pub op: u16,
    pub blocks: u16,
    pub scale_bits: u32,
    pub fj1: u32,
    pub fj2: u32,
    pub out: u16,
    pub table: u16,
    pub idx: u16,
    pub t3: u16,
    pub t4: u16,
    pub t5: u16,
    pub t6: u16,
    pub t7: u16,
    pub rows: u32,
    pub hidden: u32,
    pub i2: u32,
    pub i3: u32,
    pub i4: u32,
    pub i5: u32,
    pub i6: u32,
    pub i7: u32,
}
assert_inst64_layout!(EmbedInst64, out, rows);

/// Typed 64-byte view for `FlashMerge`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct FlashMergeInst64 {
    pub op: u16,
    pub blocks: u16,
    pub fj: [u32; 3],
    pub out: u16,
    pub o_part: u16,
    pub ml_part: u16,
    pub t3: u16,
    pub t4: u16,
    pub t5: u16,
    pub t6: u16,
    pub t7: u16,
    pub rows: u32,
    pub heads: u32,
    pub splits: u32,
    pub head_dim: u32,
    pub i4: u32,
    pub i5: u32,
    pub i6: u32,
    pub i7: u32,
}
assert_inst64_layout!(FlashMergeInst64, out, rows);

/// Typed 64-byte view for `EmbedFrameBf16`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct EmbedFrameBf16Inst64 {
    pub op: u16,
    pub blocks: u16,
    pub div_bits: u32,
    pub eps_bits: u32,
    pub fj2: u32,
    pub out: u16,
    pub table: u16,
    pub tokens: u16,
    pub cb: u16,
    pub codes: u16,
    pub nw: u16,
    pub t6: u16,
    pub t7: u16,
    pub rows: u32,
    pub width: u32,
    pub vocab: u32,
    pub k: u32,
    pub cb_size: u32,
    pub frame_lo: u32,
    pub frame_rows: u32,
    pub mode: u32,
}
assert_inst64_layout!(EmbedFrameBf16Inst64, out, rows);

/// Typed 11-word descriptor for folded depth attention (`FlashDecode` `t[7]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthAttnFoldDesc {
    pub qg: u16,
    pub kg: u16,
    pub vg: u16,
    pub gamma_q: u16,
    pub gamma_k: u16,
    pub cos: u16,
    pub sin: u16,
    pub pos: u16,
    pub eps_bits: u32,
    pub qk_skip: u32,
    pub v_skip: u32,
}

impl DepthAttnFoldDesc {
    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < 11 * 4 {
            return None;
        }
        let word = |idx: usize| -> u32 {
            u32::from_le_bytes(raw[idx * 4..idx * 4 + 4].try_into().unwrap())
        };
        let handle = |idx: usize| -> Option<u16> {
            let w = word(idx);
            if w == crate::TENSOR_NONE {
                Some(TENSOR_NONE16)
            } else {
                u16::try_from(w).ok()
            }
        };
        Some(Self {
            qg: handle(0)?,
            kg: handle(1)?,
            vg: handle(2)?,
            gamma_q: handle(3)?,
            gamma_k: handle(4)?,
            cos: handle(5)?,
            sin: handle(6)?,
            pos: handle(7)?,
            eps_bits: word(8),
            qk_skip: word(9),
            v_skip: word(10),
        })
    }
}

impl RowGatherInst64 {
    /// Construct a `RowGather` instruction with absent optional handles set to [`TENSOR_NONE16`].
    pub const fn new(
        blocks: u16,
        out: u16,
        x: u16,
        rows: u16,
        count: u32,
        hidden: u32,
        max_rows: u32,
    ) -> Self {
        Self {
            op: DevOp::RowGather as u16,
            blocks,
            fj: [0; 3],
            out,
            x,
            rows,
            t3: TENSOR_NONE16,
            t4: TENSOR_NONE16,
            t5: TENSOR_NONE16,
            t6: TENSOR_NONE16,
            t7: TENSOR_NONE16,
            count,
            hidden,
            max_rows,
            i3: 0,
            i4: 0,
            i5: 0,
            i6: 0,
            i7: 0,
        }
    }

    #[inline(always)]
    pub const fn into_raw(self) -> DevInst64 {
        // SAFETY: `RowGatherInst64` is layout-identical to `DevInst64` (compile-time asserted).
        unsafe { std::mem::transmute(self) }
    }
}

#[inline(always)]
fn is_gemm_op(op: u16) -> bool {
    matches!(
        op,
        x if x == DevOp::Gemm as u16
            || x == DevOp::GemmMed as u16
            || x == DevOp::GemmSmall as u16
            || x == DevOp::GemmWide as u16
            || x == DevOp::GemmFp8 as u16
            || x == DevOp::GemmMedFp8 as u16
            || x == DevOp::GemmSmallFp8 as u16
            || x == DevOp::GemmWideFp8 as u16
            || x == DevOp::GemmC5Fp8 as u16
            || x == DevOp::GemmFp8Mx as u16
            || x == DevOp::GemmNorm as u16
            || x == DevOp::Gemv as u16
    )
}

impl DevInst64 {
    #[inline(always)]
    pub fn as_gemm(&self) -> Option<&GemmInst64> {
        is_gemm_op(self.op).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_gemm_mut(&mut self) -> Option<&mut GemmInst64> {
        is_gemm_op(self.op).then(|| unsafe { mut_as(self) })
    }

    #[inline(always)]
    pub fn as_gemm_glu(&self) -> Option<&GemmGluInst64> {
        (self.op == DevOp::GemmGlu as u16 || self.op == DevOp::GemmGluFp8 as u16)
            .then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_gemm_glu_mut(&mut self) -> Option<&mut GemmGluInst64> {
        (self.op == DevOp::GemmGlu as u16 || self.op == DevOp::GemmGluFp8 as u16)
            .then(|| unsafe { mut_as(self) })
    }

    #[inline(always)]
    pub fn as_quant_fp8(&self) -> Option<&QuantFp8Inst64> {
        (self.op == DevOp::QuantFp8 as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_quant_fp8_mut(&mut self) -> Option<&mut QuantFp8Inst64> {
        (self.op == DevOp::QuantFp8 as u16).then(|| unsafe { mut_as(self) })
    }

    #[inline(always)]
    pub fn as_rms_norm(&self) -> Option<&RmsNormInst64> {
        (self.op == DevOp::RmsNorm as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_rms_norm_mut(&mut self) -> Option<&mut RmsNormInst64> {
        (self.op == DevOp::RmsNorm as u16).then(|| unsafe { mut_as(self) })
    }

    #[inline(always)]
    pub fn as_norm_residual_norm(&self) -> Option<&NormResidualNormInst64> {
        (self.op == DevOp::NormResidualNorm as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_norm_residual_norm_mut(&mut self) -> Option<&mut NormResidualNormInst64> {
        (self.op == DevOp::NormResidualNorm as u16).then(|| unsafe { mut_as(self) })
    }

    #[inline(always)]
    pub fn as_head_norm_rope(&self) -> Option<&HeadNormRopeInst64> {
        (self.op == DevOp::HeadNormRope as u16 || self.op == DevOp::HeadNormRopeFp8 as u16)
            .then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_head_norm_rope_mut(&mut self) -> Option<&mut HeadNormRopeInst64> {
        (self.op == DevOp::HeadNormRope as u16 || self.op == DevOp::HeadNormRopeFp8 as u16)
            .then(|| unsafe { mut_as(self) })
    }

    #[inline(always)]
    pub fn as_flash_prefill(&self) -> Option<&FlashPrefillInst64> {
        (self.op == DevOp::FlashPrefill as u16 || self.op == DevOp::FlashPrefillFp8 as u16)
            .then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_flash_prefill_mut(&mut self) -> Option<&mut FlashPrefillInst64> {
        (self.op == DevOp::FlashPrefill as u16 || self.op == DevOp::FlashPrefillFp8 as u16)
            .then(|| unsafe { mut_as(self) })
    }

    #[inline(always)]
    pub fn as_flash_decode(&self) -> Option<&FlashDecodeInst64> {
        (self.op == DevOp::FlashDecode as u16 || self.op == DevOp::FlashDecodeFp8 as u16)
            .then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_flash_decode_mut(&mut self) -> Option<&mut FlashDecodeInst64> {
        (self.op == DevOp::FlashDecode as u16 || self.op == DevOp::FlashDecodeFp8 as u16)
            .then(|| unsafe { mut_as(self) })
    }

    #[inline(always)]
    pub fn as_moe_router_gemma_pf(&self) -> Option<&MoeRouterGemmaPfInst64> {
        (self.op == DevOp::MoeRouterGemmaPf as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_moe_align_gemma(&self) -> Option<&MoeAlignGemmaInst64> {
        (self.op == DevOp::MoeAlignGemmaPf as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_moe_group_glu_gemma_pf(&self) -> Option<&MoeGroupGluGemmaPfInst64> {
        (self.op == DevOp::MoeGroupGluGemmaPf as u16
            || self.op == DevOp::MoeGroupGluGemmaPfW8a8 as u16)
            .then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_moe_group_down_gemma_pf(&self) -> Option<&MoeGroupDownGemmaPfInst64> {
        (self.op == DevOp::MoeGroupDownGemmaPf as u16
            || self.op == DevOp::MoeGroupDownGemmaPfW8a8 as u16)
            .then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_moe_expert_glu_gemma(&self) -> Option<&MoeExpertGluGemmaInst64> {
        (self.op == DevOp::MoeExpertGluNormGemma as u16
            || self.op == DevOp::MoeExpertGluGemma as u16
            || self.op == DevOp::MoeExpertGluGemmaFp8 as u16)
            .then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_moe_expert_down_gemma(&self) -> Option<&MoeExpertDownGemmaInst64> {
        (self.op == DevOp::MoeExpertDownGemma as u16
            || self.op == DevOp::MoeExpertDownGemmaFp8 as u16)
            .then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_moe_combine_gemma(&self) -> Option<&MoeCombineGemmaInst64> {
        (self.op == DevOp::MoeCombineNormGemma as u16
            || self.op == DevOp::MoeCombineNormGemmaPf as u16)
            .then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_row_gather(&self) -> Option<&RowGatherInst64> {
        (self.op == DevOp::RowGather as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_row_gather_mut(&mut self) -> Option<&mut RowGatherInst64> {
        (self.op == DevOp::RowGather as u16).then(|| unsafe { mut_as(self) })
    }

    #[inline(always)]
    pub fn as_soft_cap(&self) -> Option<&SoftCapInst64> {
        (self.op == DevOp::SoftCap as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_soft_cap_mut(&mut self) -> Option<&mut SoftCapInst64> {
        (self.op == DevOp::SoftCap as u16).then(|| unsafe { mut_as(self) })
    }

    #[inline(always)]
    pub fn as_argmax(&self) -> Option<&ArgmaxInst64> {
        (self.op == DevOp::Argmax as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_argmax_mut(&mut self) -> Option<&mut ArgmaxInst64> {
        (self.op == DevOp::Argmax as u16).then(|| unsafe { mut_as(self) })
    }

    #[inline(always)]
    pub fn as_argmax_fin(&self) -> Option<&ArgmaxFinInst64> {
        (self.op == DevOp::ArgmaxFin as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_gemv_f32_out(&self) -> Option<&GemvF32OutInst64> {
        (self.op == DevOp::GemvF32Out as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_gemv_fp8(&self) -> Option<&GemvFp8Inst64> {
        (self.op == DevOp::GemvFp8 as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_gemv_qkv(&self) -> Option<&GemvQkvInst64> {
        (self.op == DevOp::GemvQkv as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_gemv_qkv_fp8(&self) -> Option<&GemvQkvInst64> {
        (self.op == DevOp::GemvQkvFp8 as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_gemv_glu(&self) -> Option<&GemvGluInst64> {
        (self.op == DevOp::GemvGlu as u16 || self.op == DevOp::GemvGluFp8 as u16)
            .then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_add_norm(&self) -> Option<&AddNormInst64> {
        (self.op == DevOp::AddNorm as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_sample_small_f32(&self) -> Option<&SampleSmallF32Inst64> {
        (self.op == DevOp::SampleSmallF32 as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_sample_fish_bf16(&self) -> Option<&SampleFishBf16Inst64> {
        (self.op == DevOp::SampleFishBf16 as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_embed(&self) -> Option<&EmbedInst64> {
        (self.op == DevOp::Embed as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_embed_frame_bf16(&self) -> Option<&EmbedFrameBf16Inst64> {
        (self.op == DevOp::EmbedFrameBf16 as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_flash_merge(&self) -> Option<&FlashMergeInst64> {
        (self.op == DevOp::FlashMerge as u16).then(|| unsafe { ref_as(self) })
    }

    #[inline(always)]
    pub fn as_argmax_fin_mut(&mut self) -> Option<&mut ArgmaxFinInst64> {
        (self.op == DevOp::ArgmaxFin as u16).then(|| unsafe { mut_as(self) })
    }
}

/// Compiler-side zero-allocation borrowed views for unpacked [`DevInst`] (`t: [u32; 8]`).
#[derive(Clone, Copy)]
pub struct QuantFp8View<'a>(&'a DevInst);
impl QuantFp8View<'_> {
    #[inline(always)]
    pub fn xq(&self) -> u32 {
        self.0.t[0]
    }
    #[inline(always)]
    pub fn x(&self) -> u32 {
        self.0.t[1]
    }
    #[inline(always)]
    pub fn a_scale(&self) -> u32 {
        self.0.t[2]
    }
    #[inline(always)]
    pub fn gate(&self) -> u32 {
        self.0.t[3]
    }
    #[inline(always)]
    pub fn up(&self) -> u32 {
        self.0.t[4]
    }
    #[inline(always)]
    pub fn m(&self) -> u32 {
        self.0.i[0]
    }
    #[inline(always)]
    pub fn k(&self) -> u32 {
        self.0.i[1]
    }
    #[inline(always)]
    pub fn act(&self) -> u32 {
        self.0.i[2]
    }
}

#[derive(Clone, Copy)]
pub struct RmsNormView<'a>(&'a DevInst);
impl RmsNormView<'_> {
    #[inline(always)]
    pub fn out(&self) -> u32 {
        self.0.t[0]
    }
    #[inline(always)]
    pub fn x(&self) -> u32 {
        self.0.t[1]
    }
    #[inline(always)]
    pub fn gamma(&self) -> u32 {
        self.0.t[2]
    }
    #[inline(always)]
    pub fn xq(&self) -> u32 {
        self.0.t[3]
    }
    #[inline(always)]
    pub fn ascale(&self) -> u32 {
        self.0.t[4]
    }
    #[inline(always)]
    pub fn rows(&self) -> u32 {
        self.0.i[0]
    }
    #[inline(always)]
    pub fn feat(&self) -> u32 {
        self.0.i[1]
    }
    #[inline(always)]
    pub fn flags(&self) -> u32 {
        self.0.i[2]
    }
    #[inline(always)]
    pub fn norm_offset(&self) -> u32 {
        self.0.i[7]
    }
}

#[derive(Clone, Copy)]
pub struct NormResidualNormView<'a>(&'a DevInst);
impl NormResidualNormView<'_> {
    #[inline(always)]
    pub fn out(&self) -> u32 {
        self.0.t[0]
    }
    #[inline(always)]
    pub fn resid(&self) -> u32 {
        self.0.t[1]
    }
    #[inline(always)]
    pub fn a(&self) -> u32 {
        self.0.t[2]
    }
    #[inline(always)]
    pub fn b(&self) -> u32 {
        self.0.t[3]
    }
    #[inline(always)]
    pub fn gamma_b(&self) -> u32 {
        self.0.t[4]
    }
    #[inline(always)]
    pub fn gamma_n(&self) -> u32 {
        self.0.t[5]
    }
    #[inline(always)]
    pub fn rows(&self) -> u32 {
        self.0.i[0]
    }
    #[inline(always)]
    pub fn feat(&self) -> u32 {
        self.0.i[1]
    }
}

#[derive(Clone, Copy)]
pub struct MoeRouterGemmaPfView<'a>(&'a DevInst);
impl MoeRouterGemmaPfView<'_> {
    #[inline(always)]
    pub fn table(&self) -> u32 {
        self.0.t[0]
    }
    #[inline(always)]
    pub fn resid(&self) -> u32 {
        self.0.t[1]
    }
    #[inline(always)]
    pub fn proj(&self) -> u32 {
        self.0.t[2]
    }
    #[inline(always)]
    pub fn scale(&self) -> u32 {
        self.0.t[3]
    }
    #[inline(always)]
    pub fn per_expert_scale(&self) -> u32 {
        self.0.t[4]
    }
    #[inline(always)]
    pub fn hidden(&self) -> u32 {
        self.0.i[0]
    }
    #[inline(always)]
    pub fn n_exp(&self) -> u32 {
        self.0.i[1]
    }
    #[inline(always)]
    pub fn k(&self) -> u32 {
        self.0.i[2]
    }
    #[inline(always)]
    pub fn rows(&self) -> u32 {
        self.0.i[3]
    }
}

#[derive(Clone, Copy)]
pub struct MoeAlignGemmaView<'a>(&'a DevInst);
impl MoeAlignGemmaView<'_> {
    #[inline(always)]
    pub fn meta(&self) -> u32 {
        self.0.t[0]
    }
    #[inline(always)]
    pub fn table(&self) -> u32 {
        self.0.t[1]
    }
    #[inline(always)]
    pub fn row_token(&self) -> u32 {
        self.0.t[2]
    }
    #[inline(always)]
    pub fn row_partidx(&self) -> u32 {
        self.0.t[3]
    }
    #[inline(always)]
    pub fn row_gate(&self) -> u32 {
        self.0.t[4]
    }
    #[inline(always)]
    pub fn rows(&self) -> u32 {
        self.0.i[0]
    }
    #[inline(always)]
    pub fn n_exp(&self) -> u32 {
        self.0.i[1]
    }
    #[inline(always)]
    pub fn k(&self) -> u32 {
        self.0.i[2]
    }
    #[inline(always)]
    pub fn min_rows(&self) -> u32 {
        self.0.i[3]
    }
}

#[derive(Clone, Copy)]
pub struct MoeGroupGluGemmaPfView<'a>(&'a DevInst);
impl MoeGroupGluGemmaPfView<'_> {
    #[inline(always)]
    pub fn op(&self) -> u16 {
        self.0.op
    }
    #[inline(always)]
    pub fn fu(&self) -> u32 {
        self.0.t[0]
    }
    #[inline(always)]
    pub fn x(&self) -> u32 {
        self.0.t[1]
    }
    #[inline(always)]
    pub fn ewt(&self) -> u32 {
        self.0.t[2]
    }
    #[inline(always)]
    pub fn meta(&self) -> u32 {
        self.0.t[3]
    }
    #[inline(always)]
    pub fn row_token(&self) -> u32 {
        self.0.t[4]
    }
    #[inline(always)]
    pub fn ascale(&self) -> u32 {
        self.0.t[5]
    }
    #[inline(always)]
    pub fn est(&self) -> u32 {
        self.0.t[6]
    }
    #[inline(always)]
    pub fn inter(&self) -> u32 {
        self.0.i[0]
    }
    #[inline(always)]
    pub fn hidden(&self) -> u32 {
        self.0.i[1]
    }
    #[inline(always)]
    pub fn n_exp(&self) -> u32 {
        self.0.i[2]
    }
    #[inline(always)]
    pub fn act(&self) -> u32 {
        self.0.i[5]
    }
}

#[derive(Clone, Copy)]
pub struct MoeGroupDownGemmaPfView<'a>(&'a DevInst);
impl MoeGroupDownGemmaPfView<'_> {
    #[inline(always)]
    pub fn op(&self) -> u16 {
        self.0.op
    }
    #[inline(always)]
    pub fn part(&self) -> u32 {
        self.0.t[0]
    }
    #[inline(always)]
    pub fn fu(&self) -> u32 {
        self.0.t[1]
    }
    #[inline(always)]
    pub fn ewt(&self) -> u32 {
        self.0.t[2]
    }
    #[inline(always)]
    pub fn meta(&self) -> u32 {
        self.0.t[3]
    }
    #[inline(always)]
    pub fn row_partidx(&self) -> u32 {
        self.0.t[4]
    }
    #[inline(always)]
    pub fn row_gate(&self) -> u32 {
        self.0.t[5]
    }
    #[inline(always)]
    pub fn est(&self) -> u32 {
        self.0.t[6]
    }
    #[inline(always)]
    pub fn fscale(&self) -> u32 {
        self.0.t[7]
    }
    #[inline(always)]
    pub fn hidden(&self) -> u32 {
        self.0.i[0]
    }
    #[inline(always)]
    pub fn inter(&self) -> u32 {
        self.0.i[1]
    }
    #[inline(always)]
    pub fn n_exp(&self) -> u32 {
        self.0.i[2]
    }
}

#[derive(Clone, Copy)]
pub struct MoeExpertGluGemmaView<'a>(&'a DevInst);
impl MoeExpertGluGemmaView<'_> {
    #[inline(always)]
    pub fn op(&self) -> u16 {
        self.0.op
    }
    #[inline(always)]
    pub fn blocks(&self) -> u16 {
        self.0.blocks
    }
    #[inline(always)]
    pub fn fu(&self) -> u32 {
        self.0.t[0]
    }
    #[inline(always)]
    pub fn x(&self) -> u32 {
        self.0.t[1]
    }
    #[inline(always)]
    pub fn table(&self) -> u32 {
        self.0.t[2]
    }
    #[inline(always)]
    pub fn ewt(&self) -> u32 {
        self.0.t[3]
    }
    #[inline(always)]
    pub fn gamma_or_est(&self) -> u32 {
        self.0.t[4]
    }
    #[inline(always)]
    pub fn xn_scratch(&self) -> u32 {
        self.0.t[5]
    }
    #[inline(always)]
    pub fn meta(&self) -> u32 {
        self.0.t[6]
    }
    #[inline(always)]
    pub fn row_token(&self) -> u32 {
        self.0.t[7]
    }
    #[inline(always)]
    pub fn k(&self) -> u32 {
        self.0.i[0]
    }
    #[inline(always)]
    pub fn inter(&self) -> u32 {
        self.0.i[1]
    }
    #[inline(always)]
    pub fn hidden(&self) -> u32 {
        self.0.i[2]
    }
    #[inline(always)]
    pub fn n_exp(&self) -> u32 {
        self.0.i[3]
    }
    #[inline(always)]
    pub fn batch_rows(&self) -> u32 {
        self.0.i[5]
    }
    #[inline(always)]
    pub fn group_min_rows(&self) -> u32 {
        self.0.i[6]
    }
}

#[derive(Clone, Copy)]
pub struct MoeExpertDownGemmaView<'a>(&'a DevInst);
impl MoeExpertDownGemmaView<'_> {
    #[inline(always)]
    pub fn op(&self) -> u16 {
        self.0.op
    }
    #[inline(always)]
    pub fn blocks(&self) -> u16 {
        self.0.blocks
    }
    #[inline(always)]
    pub fn part(&self) -> u32 {
        self.0.t[0]
    }
    #[inline(always)]
    pub fn fu(&self) -> u32 {
        self.0.t[1]
    }
    #[inline(always)]
    pub fn table(&self) -> u32 {
        self.0.t[2]
    }
    #[inline(always)]
    pub fn ewt(&self) -> u32 {
        self.0.t[3]
    }
    #[inline(always)]
    pub fn est(&self) -> u32 {
        self.0.t[4]
    }
    #[inline(always)]
    pub fn meta(&self) -> u32 {
        self.0.t[5]
    }
    #[inline(always)]
    pub fn row_partidx(&self) -> u32 {
        self.0.t[6]
    }
    #[inline(always)]
    pub fn row_gate(&self) -> u32 {
        self.0.t[7]
    }
    #[inline(always)]
    pub fn k(&self) -> u32 {
        self.0.i[0]
    }
    #[inline(always)]
    pub fn hidden(&self) -> u32 {
        self.0.i[1]
    }
    #[inline(always)]
    pub fn inter(&self) -> u32 {
        self.0.i[2]
    }
    #[inline(always)]
    pub fn n_exp(&self) -> u32 {
        self.0.i[3]
    }
    #[inline(always)]
    pub fn batch_rows(&self) -> u32 {
        self.0.i[5]
    }
    #[inline(always)]
    pub fn group_min_rows(&self) -> u32 {
        self.0.i[6]
    }
}

#[derive(Clone, Copy)]
pub struct MoeCombineGemmaView<'a>(&'a DevInst);
impl MoeCombineGemmaView<'_> {
    #[inline(always)]
    pub fn op(&self) -> u16 {
        self.0.op
    }
    #[inline(always)]
    pub fn out(&self) -> u32 {
        self.0.t[0]
    }
    #[inline(always)]
    pub fn part(&self) -> u32 {
        self.0.t[1]
    }
    #[inline(always)]
    pub fn resid(&self) -> u32 {
        self.0.t[2]
    }
    #[inline(always)]
    pub fn gamma(&self) -> u32 {
        self.0.t[3]
    }
    #[inline(always)]
    pub fn hidden(&self) -> u32 {
        self.0.i[0]
    }
    #[inline(always)]
    pub fn k(&self) -> u32 {
        self.0.i[1]
    }
    #[inline(always)]
    pub fn rows(&self) -> u32 {
        self.0.i[2]
    }
}

#[derive(Clone, Copy)]
pub struct FlashPrefillView<'a>(&'a DevInst);
impl FlashPrefillView<'_> {
    #[inline(always)]
    pub fn op(&self) -> u16 {
        self.0.op
    }
    #[inline(always)]
    pub fn o_part(&self) -> u32 {
        self.0.t[0]
    }
    #[inline(always)]
    pub fn ml_part(&self) -> u32 {
        self.0.t[1]
    }
    #[inline(always)]
    pub fn q(&self) -> u32 {
        self.0.t[2]
    }
    #[inline(always)]
    pub fn k(&self) -> u32 {
        self.0.t[3]
    }
    #[inline(always)]
    pub fn v(&self) -> u32 {
        self.0.t[4]
    }
    #[inline(always)]
    pub fn o_final(&self) -> u32 {
        self.0.t[5]
    }
    #[inline(always)]
    pub fn n_q(&self) -> u32 {
        self.0.i[0]
    }
    #[inline(always)]
    pub fn n_kv(&self) -> u32 {
        self.0.i[1]
    }
    #[inline(always)]
    pub fn n_head(&self) -> u32 {
        self.0.i[2]
    }
    #[inline(always)]
    pub fn n_kv_head(&self) -> u32 {
        self.0.i[3]
    }
    #[inline(always)]
    pub fn q_pos0(&self) -> u32 {
        self.0.i[4]
    }
    #[inline(always)]
    pub fn window(&self) -> u32 {
        self.0.i[5]
    }
    #[inline(always)]
    pub fn hd(&self) -> u32 {
        self.0.i[6]
    }
    #[inline(always)]
    pub fn nsplit(&self) -> u32 {
        self.0.i[7]
    }
}

impl DevInst {
    #[inline(always)]
    pub fn as_quant_fp8(&self) -> Option<QuantFp8View<'_>> {
        (self.op == DevOp::QuantFp8 as u16).then_some(QuantFp8View(self))
    }

    #[inline(always)]
    pub fn as_rms_norm(&self) -> Option<RmsNormView<'_>> {
        (self.op == DevOp::RmsNorm as u16).then_some(RmsNormView(self))
    }

    #[inline(always)]
    pub fn as_norm_residual_norm(&self) -> Option<NormResidualNormView<'_>> {
        (self.op == DevOp::NormResidualNorm as u16).then_some(NormResidualNormView(self))
    }

    #[inline(always)]
    pub fn as_moe_router_gemma_pf(&self) -> Option<MoeRouterGemmaPfView<'_>> {
        (self.op == DevOp::MoeRouterGemmaPf as u16).then_some(MoeRouterGemmaPfView(self))
    }

    #[inline(always)]
    pub fn as_moe_align_gemma(&self) -> Option<MoeAlignGemmaView<'_>> {
        (self.op == DevOp::MoeAlignGemmaPf as u16).then_some(MoeAlignGemmaView(self))
    }

    #[inline(always)]
    pub fn as_moe_group_glu_gemma_pf(&self) -> Option<MoeGroupGluGemmaPfView<'_>> {
        (self.op == DevOp::MoeGroupGluGemmaPf as u16
            || self.op == DevOp::MoeGroupGluGemmaPfW8a8 as u16)
            .then_some(MoeGroupGluGemmaPfView(self))
    }

    #[inline(always)]
    pub fn as_moe_group_down_gemma_pf(&self) -> Option<MoeGroupDownGemmaPfView<'_>> {
        (self.op == DevOp::MoeGroupDownGemmaPf as u16
            || self.op == DevOp::MoeGroupDownGemmaPfW8a8 as u16)
            .then_some(MoeGroupDownGemmaPfView(self))
    }

    #[inline(always)]
    pub fn as_moe_expert_glu_gemma(&self) -> Option<MoeExpertGluGemmaView<'_>> {
        (self.op == DevOp::MoeExpertGluNormGemma as u16
            || self.op == DevOp::MoeExpertGluGemma as u16
            || self.op == DevOp::MoeExpertGluGemmaFp8 as u16)
            .then_some(MoeExpertGluGemmaView(self))
    }

    #[inline(always)]
    pub fn as_moe_expert_down_gemma(&self) -> Option<MoeExpertDownGemmaView<'_>> {
        (self.op == DevOp::MoeExpertDownGemma as u16
            || self.op == DevOp::MoeExpertDownGemmaFp8 as u16)
            .then_some(MoeExpertDownGemmaView(self))
    }

    #[inline(always)]
    pub fn as_moe_combine_gemma(&self) -> Option<MoeCombineGemmaView<'_>> {
        (self.op == DevOp::MoeCombineNormGemma as u16
            || self.op == DevOp::MoeCombineNormGemmaPf as u16)
            .then_some(MoeCombineGemmaView(self))
    }

    #[inline(always)]
    pub fn as_flash_prefill(&self) -> Option<FlashPrefillView<'_>> {
        (self.op == DevOp::FlashPrefill as u16 || self.op == DevOp::FlashPrefillFp8 as u16)
            .then_some(FlashPrefillView(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slots::slots_for;

    #[test]
    fn inst64_overlay_field_offsets_match_raw_slots() {
        let mut raw = DevInst64 {
            op: DevOp::GemmFp8 as u16,
            blocks: 12,
            fj: [1, 2, 3],
            t: [10, 11, 12, 13, 14, 15, 16, 17],
            i: [100, 200, 300, 400, 500, 600, 700, 800],
        };
        {
            let g = raw.as_gemm().expect("GemmFp8 view");
            assert_eq!(
                (g.c, g.a, g.b, g.a_scale, g.w_scale, g.bias),
                (10, 11, 12, 13, 14, 17)
            );
            assert_eq!(
                (g.m, g.n, g.k, g.a_row0, g.c_row0, g.tmap_a, g.tmap_b),
                (100, 200, 300, 500, 600, 700, 800)
            );
        }
        raw.as_gemm_mut().unwrap().m = 256;
        assert_eq!(raw.i[0], 256);

        // Verify opcode gating rejects mismatched family casts.
        assert!(raw.as_quant_fp8().is_none());
        assert!(raw.as_flash_prefill().is_none());

        raw.op = DevOp::FlashPrefillFp8 as u16;
        let fp = raw.as_flash_prefill().expect("FlashPrefillFp8 view");
        assert_eq!(
            (fp.o_part, fp.ml_part, fp.q, fp.k, fp.v, fp.o_final, fp.k_scale, fp.v_scale),
            (10, 11, 12, 13, 14, 15, 16, 17)
        );
        assert_eq!((fp.scale_bits, fp.kv_stride, fp.kv_mask), (1, 2, 3));
        assert_eq!(
            (
                fp.n_q,
                fp.n_kv,
                fp.n_head,
                fp.n_kv_head,
                fp.q_pos0,
                fp.window,
                fp.hd,
                fp.nsplit
            ),
            (256, 200, 300, 400, 500, 600, 700, 800)
        );

        let gather = RowGatherInst64::new(8, 30, 31, 32, 16, 2816, 4096).into_raw();
        let gv = gather.as_row_gather().expect("RowGather view");
        assert_eq!(
            (
                gv.blocks,
                gv.out,
                gv.x,
                gv.rows,
                gv.count,
                gv.hidden,
                gv.max_rows
            ),
            (8, 30, 31, 32, 16, 2816, 4096)
        );
        assert_eq!(gather.t[3..], [TENSOR_NONE16; 5]);
    }

    #[test]
    fn overlays_agree_with_slots_table() {
        // Cross-check key named slot positions against crates/packet/src/slots.rs
        // (which itself is CI-checked against DevOp doc comments).
        let q = slots_for(DevOp::QuantFp8);
        assert_eq!(q.t[0].unwrap().name, "xq");
        assert_eq!(q.t[1].unwrap().name, "x");
        assert_eq!(q.t[2].unwrap().name, "a_scale");
        assert_eq!(q.i[0], Some("M"));
        assert_eq!(q.i[1], Some("K"));

        let nrn = slots_for(DevOp::NormResidualNorm);
        assert_eq!(nrn.t[0].unwrap().name, "out");
        assert_eq!(nrn.t[1].unwrap().name, "resid");
        assert_eq!(nrn.t[2].unwrap().name, "a");
        assert_eq!(nrn.t[3].unwrap().name, "b");
        assert_eq!(nrn.f0, Some("eps"));
        assert_eq!(nrn.f1, Some("scale"));

        let fp = slots_for(DevOp::FlashPrefillFp8);
        assert_eq!(fp.t[5].unwrap().name, "O_final");
        assert_eq!(fp.t[6].unwrap().name, "k_scale");
        assert_eq!(fp.t[7].unwrap().name, "v_scale");
        assert_eq!(fp.j0, Some("kv_stride"));
        assert_eq!(fp.j1, Some("kv_mask"));

        let rg = slots_for(DevOp::RowGather);
        assert_eq!(rg.t[0].unwrap().name, "out");
        assert_eq!(rg.t[1].unwrap().name, "x");
        assert_eq!(rg.t[2].unwrap().name, "rows");
        assert_eq!(rg.i[0], Some("S"));
        assert_eq!(rg.i[1], Some("H"));
        assert_eq!(rg.i[2], Some("M"));
    }

    #[test]
    fn c_header_mirrors_all_typed_inst_overlays() {
        let header = include_str!("../../../runtime/common/dev_isa.h");
        for name in [
            "PlowGemmInst",
            "PlowGemmGluInst",
            "PlowQuantFp8Inst",
            "PlowRmsNormInst",
            "PlowNormResidualNormInst",
            "PlowHeadNormRopeInst",
            "PlowFlashPrefillInst",
            "PlowFlashDecodeInst",
            "PlowMoeRouterGemmaPfInst",
            "PlowMoeAlignGemmaInst",
            "PlowMoeGroupGluGemmaPfInst",
            "PlowMoeGroupDownGemmaPfInst",
            "PlowMoeExpertGluGemmaInst",
            "PlowMoeExpertDownGemmaInst",
            "PlowMoeCombineGemmaInst",
            "PlowRowGatherInst",
            "PlowSoftCapInst",
            "PlowArgmaxInst",
            "PlowArgmaxFinInst",
            "PlowGemvF32OutInst",
            "PlowGemvFp8Inst",
            "PlowGemvQkvInst",
            "PlowGemvGluInst",
            "PlowAddNormInst",
            "PlowSampleSmallF32Inst",
            "PlowSampleFishBf16Inst",
            "PlowEmbedInst",
            "PlowEmbedFrameBf16Inst",
            "PlowFlashMergeInst",
        ] {
            assert!(
                header.contains(name),
                "runtime/common/dev_isa.h missing typed overlay {name}"
            );
            assert!(
                header.contains(&format!("PLOW_INST_LAYOUT_ASSERT({name},")),
                "runtime/common/dev_isa.h missing PLOW_INST_LAYOUT_ASSERT for {name}"
            );
        }
    }
}
