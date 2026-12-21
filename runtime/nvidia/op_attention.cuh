#ifndef PLOW_NV_PACKED_REQUEST
#define PLOW_NV_PACKED_REQUEST 0
#endif
#include "mixed_step.h"
#if PLOW_NV_TOKEN_BATCH_BF16
#include "token_batch.h"
#endif
/* sm_120 (RTX 5090 / GB202) flash DECODE + MERGE.
 *
 * Port of runtime/amd/op_attention.h d_flash_decode / d_flash_merge to a 32-lane warp.
 * The AMD original is MFMA-free, so this is NOT a tensor-core port: the only structural
 * changes are
 *   (a) workgroup 512 threads / 8 waves of 64  ->  256 threads / 8 warps of 32,
 *   (b) every wave64 reduction (__shfl_xor off=32.. , wave_sum) RE-DERIVED for 32 lanes,
 *   (c) FA_DEC_TILE follows the thread count (one KV row per thread), so the tile is 256
 *       rows here instead of 512 and NG (row-groups) halves with it.
 *
 * The (Opart f32, mlpart f32) split-KV contract is UNCHANGED, so d_flash_merge below is the
 * exact partner: decode writes per-split (O_partial, m, l) in log2 domain, merge folds them.
 *
 * NOT ported: the fp8-KV arm (FP8KV) and the FA_DEC_VPIPE A/B path. There is no fp8 code in
 * runtime/nvidia at all; adding it here would be untested surface.
 *
 * OPERAND CONTRACT (read off the EMITTER crates/plowc/src/bin/gemma4.rs:1070-1080 and the
 * consumer runtime/amd/interp.hip, NOT crates/packet/src/dev.rs which is stale):
 *   FLASH_DECODE  t0=Opart(f32)  t1=mlpart(f32)  t2=Q(bf16)  t3=K  t4=V  t5=kv_len(i32)
 *                 t6=decode_slot (bf16 only; TENSOR_NONE means compact b == physical slot)
 *                 t6=k_scale     t7=v_scale                (fp8 only)
 *                 i0=n_batch i1=n_head i2=n_kv_head i3=kv_stride i4=window
 *                 i5=nsplit  i6=head_dim i7=kv_mask        <-- i7 IS kv_mask (dev.rs omits it)
 *                 f0=scale
 *   FLASH_MERGE   t0=O(bf16) t1=Opart t2=mlpart
 *                 i0=n_batch i1=n_head i2=nsplit i3=head_dim
 * Opart is [b][head][split][D] f32; mlpart is [b][head][split][2] f32 = (m, l).
 * K/V are HEAD-MAJOR: ((b*n_kv_head + hkv)*kv_stride + row)*D.  kv_mask is the RING mask
 * (0xFFFFFFFF on a full-attention layer, kv_stride-1 on a sliding one).
 */
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#define PLOW_NV_THREADS 256u
#define PLOW_NV_WARPS 8u
#define FA_NEG_INF (-3.0e38f)
/* Scores are carried in LOG2 domain: fold log2(e) into the softmax scale once, then every
 * exp() is a hardware exp2. m/l and therefore mlpart are log2-domain too, so d_flash_merge
 * MUST use the same pair. (Same trick as the AMD FA_EXP/FA_SCALE macros.) */
/* Raw hardware exp2 (one MUFU.EX2), not exp2f: exp2f adds a 3-instr guard (FSETP + 2
 * predicated FMUL) that only produces SUBNORMAL results for x in (-149,-126). A softmax
 * weight below 2^-126 is zero for all practical purposes; ftz flushing it to 0 removes at
 * most a <=1e-38 term, and every normal-range result is the same MUFU.EX2 bits. */
__device__ __forceinline__ float __fa_ex2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
#define FA_EXP(x) __fa_ex2(x)
#define FA_SCALE(s) ((s) * 1.4426950408889634f)

/* One KV row per thread per pass. */
#define FA_DEC_TILE ((int)PLOW_NV_THREADS)

/* K-stream pre-issue depth for d_flash_decode (H100 campaign round 6). 1 = the original
 * consume-immediately loop, byte-identical. See perf-data/gemma26b-h100-gemv-mlp.md. */
#ifndef PLOW_NV_FA_KUN
#define PLOW_NV_FA_KUN 1
#endif
/* Warp-per-row flash score phase. 0 = the original one-row-per-thread body, byte-identical. */
#ifndef PLOW_NV_FA_WPR
#define PLOW_NV_FA_WPR 0
#endif
#ifndef PLOW_NV_FA_WPR_FP8
#define PLOW_NV_FA_WPR_FP8 0
#endif
#if PLOW_NV_FA_WPR_FP8 && !PLOW_NV_FA_WPR
#error "PLOW_NV_FA_WPR_FP8 requires PLOW_NV_FA_WPR"
#endif
/* Skip staging Q into smem and read it from global instead (WPR path only). Q is GF*D bf16 --
 * 1 KiB at GF=2,D=256 -- and L2-resident, while the staging costs a full __syncthreads on
 * EVERY work item. At nsplit=32 an item owns only 32 of the 256 tile rows, so that fixed cost
 * is a large share of it: flash runs at 640 GB/s where the occ-2 ceiling is 3269. 0 = stage. */
#ifndef PLOW_NV_FA_QGLOB
#define PLOW_NV_FA_QGLOB 0
#endif
#ifndef PLOW_NV_FA_QREG
#define PLOW_NV_FA_QREG 0
#endif
/* Rows a warp carries CONCURRENTLY in the warp-per-row score phase. With nsplit=32 a work item
 * owns ~32 of the 256 tile rows, so each of the 8 warps gets ~4 -- and processing them one at a
 * time leaves ~1 load in flight, which is why flash measured 688 GB/s against a 3269 ceiling
 * while the arm is latency-bound rather than bandwidth-bound. Batching them puts RB independent
 * row loads in flight for one warp reduction each. 1 = the original sequential sweep. */
#ifndef PLOW_NV_FA_WPR_RB
#define PLOW_NV_FA_WPR_RB 2
#endif
/* Bound the two softmax reductions to the tile's LIVE rows. Entries past rmax_t are NEG_INF in
 * both score bodies, so scanning them is pure waste -- and at nsplit=32 a work item owns ~32 of
 * the 256 tile rows, so 7 of every 8 iterations reduce padding. 0 = sweep the whole tile. */
#ifndef PLOW_NV_FA_REDBOUND
#define PLOW_NV_FA_REDBOUND 0
#endif
/* Thread map for the V phase / O accumulator: 8 consecutive head-dims per thread, so both K
 * and V move 16 bytes per lane contiguously (one 128-bit global load), and the block's rows
 * are split across NG row-groups whose partial O is folded once at the end. */
#define FA_DEC_NDT(D) ((D) / 8)                          /* threads covering one row: 16 at D=128 */
#define FA_DEC_NG(D) ((int)PLOW_NV_THREADS / FA_DEC_NDT(D)) /* row-groups: 16 at D=128 */
/* smem floats: Ssm[GF][TILE] + hmax[WARPS] + hsum[WARPS] + qsm[GF][D] bf16 + osm[NG][D].
 * D=128,GF=2 -> 512 + 16 + 128 + 2048 floats = 10.6 KiB, well inside the 48 KiB default. */
#ifndef PLOW_NV_FA_GF16_BENCH
#define PLOW_NV_FA_GF16_BENCH 0
#endif
#if PLOW_NV_FA_GF16_BENCH
#define FA_DEC_REDUCTION_HEADS(GF) ((GF) > (int)PLOW_NV_WARPS ? (GF) : (int)PLOW_NV_WARPS)
#else
#define FA_DEC_REDUCTION_HEADS(GF) ((int)PLOW_NV_WARPS)
#endif
#ifndef PLOW_NV_FA_TC_GQA8_HD512
#define PLOW_NV_FA_TC_GQA8_HD512 0
#endif
/* Opt-in HD512/GQA8 decode candidate: 16 padded Q rows and a two-stage 64-row K/V ring. */
#define FA_DEC_TC_GQA8(HD, GF) (PLOW_NV_FA_TC_GQA8_HD512 && (HD) == 512 && ((GF) == 8 || (GF) == 16))
#define FA_DEC_TC_GQA8_FP8(HD, GF) (FA_DEC_TC_GQA8(HD, GF) && FA_DEC_MMAQK(HD, GF))
#define FA_DEC_BASE_SMEM_FLOATS(D, GF)                                                         \
    ((GF) * FA_DEC_TILE + 2 * FA_DEC_REDUCTION_HEADS(GF) + (GF) * ((D) / 2) + FA_DEC_NG(D) * (D))
/* SCORE PARTIALS IN SMEM (the WPR path, GF 2/4/8). The warp-per-row dot ends in a 5-round lane
 * reduction per (row, head), which also serializes the K loads: only PLOW_NV_FA_WPR_RB rows are
 * ever in flight, against 8 V rows in the P.V loop that moves the same bytes 2.3x faster. Here
 * log2(GF/2) rounds leave 64/GF lane-group partials per (row, head); the lanes park them in smem
 * and each thread folds its own row after the barrier (16 four-float loads whatever GF is).
 * At GF=2 that is NO sync point in the score loop, so hd256 can hold PLOW_NV_FA_WPR_RB256 rows in
 * flight: hd512/GF8 owns the decode entry's register peak and keeps PLOW_NV_FA_WPR_RB, hd256/GF2
 * fits 8 rows at the same 239 registers.
 * MEASURED h100-sxm5, Gemma-4-12B step_bench ctx 1024, B=1/4/16, against a control with the
 * same smem claim (10.93/11.81/15.14; the claim alone is worth 0.10/0.17/0.10 on this packet):
 * depth 8 alone 10.97/11.80/14.54, + partials 11.00/11.66/14.34, + tensor-core hd512
 * 10.98/11.70/14.26 (and ctx 8192 B=1/4 11.25/13.18 -> 11.21/12.29). Body ablation of the B=16
 * step: score 2.71 ms (shuffles 0.56), P.V 1.16, rest of FlashDecode ~0.5.
 * Costs TILE*64 floats (64 KiB) of arena. Score sums change order: not bit-identical. */
#ifndef PLOW_NV_FA_SPART
#define PLOW_NV_FA_SPART 0
#endif
#ifndef PLOW_NV_FA_WPR_RB256
#define PLOW_NV_FA_WPR_RB256 PLOW_NV_FA_WPR_RB
#endif
/* The deep hd256 loop only for tiles with this many live rows: at B=1 a sliding item is <= 64
 * rows (8 per warp), where depth 8 is one iteration of mostly dead loads and costs the step
 * 0.10 ms at ctx 1024, 0.16 at ctx 192 (12B, measured with everything else equal). */
#ifndef PLOW_NV_FA_WPR_RB256_MINROWS
#define PLOW_NV_FA_WPR_RB256_MINROWS 128
#endif
/* SCORE ON THE TENSOR CORES, K STRAIGHT FROM GLOBAL: the decode GEMV walk's form
 * (op_gemv_mma.cuh) with the roles swapped -- the mma's 16 A rows are 16 KV rows, its 8 B rows
 * the item's GF query heads. A warp scores 16 of its tile rows per walk: lane (g = lane>>2,
 * t = lane&3) streams the 16-byte K fragments of rows g and g+8 for all D/32 k-steps, loads the
 * matching Q fragment of head g from smem, and after 2*D/32 mmas holds the FINISHED scores of
 * rows g, g+8 x heads 2t, 2t+1: no FMA chain, no widening, no lane reduction, and no partials in
 * smem (a shape that scores here does not claim PLOW_NV_FA_SPART's 64 KiB). Heads >= GF and rows
 * past the tile read a clamped valid fragment and are not stored. Both operands take the same
 * virtual K order, so a score is exact w.r.t. the true dot; the f32 sum order differs from
 * dot8's: not bit-identical. */
#ifndef PLOW_NV_FA_MMAQK
#define PLOW_NV_FA_MMAQK 0
#endif
#if PLOW_NV_FA_MMAQK && PLOW_NV_FA_QGLOB
#error PLOW_NV_FA_MMAQK reads the staged Q (qsm); PLOW_NV_FA_QGLOB skips that staging
#endif
#ifndef PLOW_NV_FA_MMAQK_DEPTH
#define PLOW_NV_FA_MMAQK_DEPTH 8
#endif
/* Bit 0: hd256. Bit 1: hd512, where it replaces the staged-K score of PLOW_NV_FA_TC_GQA8_HD512
 * (whose P.V stays). Bit 2: hd64/hd128 with GF 2..8 (the per-thread score row there is 32
 * scattered sectors per warp load; at GF 1 seven eighths of the mma is padding). */
#define FA_DEC_MMAQK(D, GF)                                                                    \
    ((((((PLOW_NV_FA_MMAQK) & 1) && (D) == 256) || (((PLOW_NV_FA_MMAQK) & 2) && (D) == 512)) && \
      ((GF) == 2 || (GF) == 4 || (GF) == 8 || (GF) == 16)) ||                                  \
     (((PLOW_NV_FA_MMAQK) & 4) && (D) <= 128 && (D) % 32 == 0 && (GF) >= 2 && (GF) <= 8))
/* Rows per stage of the TC P.V ring. The staged-K score walks 64-row stages, so 64 there; with
 * the mma score (bit 1) the ring only feeds P.V and 32 halves the claim (hd512/GF8 154 -> 91 KiB),
 * which the dense 12B pays for in L1: p12m B=1/4/16 ctx 1024 10.663/11.204/13.384 -> 10.591/
 * 11.088/13.011, ctx 8192 10.765/11.665/15.137 -> 10.676/11.570/14.880. */
#ifndef PLOW_NV_FA_TC_RING_ROWS
#define PLOW_NV_FA_TC_RING_ROWS (((PLOW_NV_FA_MMAQK) & 2) ? 32 : 64)
#endif
#if !((PLOW_NV_FA_MMAQK) & 2) && PLOW_NV_FA_TC_RING_ROWS != 64
#error the staged-K TC score walks 64-row stages; PLOW_NV_FA_TC_RING_ROWS != 64 needs PLOW_NV_FA_MMAQK bit 1
#endif
template <int V> struct fa_depth { static constexpr int v = V; };
#define FA_DEC_SPART(D, GF)                                                                    \
    (PLOW_NV_FA_SPART && (D) >= 256 && ((GF) == 2 || (GF) == 4 || (GF) == 8) &&               \
     !FA_DEC_TC_GQA8(D, GF) && !FA_DEC_MMAQK(D, GF))
#define FA_DEC_SPART_NP(GF) (64 / (GF))
#define FA_DEC_SMEM_FLOATS0(D, GF)                                                             \
    (FA_DEC_BASE_SMEM_FLOATS(D, GF) +                                                         \
     (FA_DEC_TC_GQA8(D, GF) ? ((FA_DEC_MMAQK(D, GF) ? 0 : 16) + 2 * PLOW_NV_FA_TC_RING_ROWS) * ((D) + 8) / 2 : 0) +   \
     (FA_DEC_SPART(D, GF) ? FA_DEC_TILE * 64 : 0))
/* The staged row-group body (PLOW_NV_FA_RGT) claims its rings on the arms that take it. */
#define FA_DEC_RGT_TAKES(D, GF)                                                                \
    (PLOW_NV_FA_RGT && PLOW_NV_FA_RG && ((D) == 128 || (PLOW_NV_FA_RG_WIDE && ((D) == 256 || (D) == 512))) && \
     (GF) >= 2 && (GF) <= 4)
#define FA_DEC_RGM_TAKES(D, GF)                                                                \
    (PLOW_NV_FA_RGM && PLOW_NV_FA_RG && ((D) == 128 || (PLOW_NV_FA_RG_WIDE && (D) == 256)) &&     \
     (GF) >= 2 && (GF) <= 4)
#define FA_DEC_SMEM_FLOATS1(D, GF)                                                             \
    (FA_DEC_RGT_TAKES(D, GF) && FA_RGT_SMEM_FLOATS(D) > FA_DEC_SMEM_FLOATS0(D, GF)            \
         ? FA_RGT_SMEM_FLOATS(D)                                                               \
         : FA_DEC_SMEM_FLOATS0(D, GF))
#define FA_DEC_SMEM_FLOATS(D, GF)                                                              \
    (FA_DEC_RGM_TAKES(D, GF) && FA_RGM_SMEM_FLOATS(D) > FA_DEC_SMEM_FLOATS1(D, GF)            \
         ? FA_RGM_SMEM_FLOATS(D)                                                               \
         : FA_DEC_SMEM_FLOATS1(D, GF))

/* V rows in flight per thread. A fused row feeds GF accumulators, so arithmetic per load
 * grows with GF and the unroll can shrink before the 255-register cliff. */
#define FA_DEC_VU(GF) ((GF) >= 8 ? 2 : ((GF) >= 4 ? 4 : 8))

struct bf16v8 {
    __nv_bfloat16 x[8];
};

__device__ __forceinline__ bf16v8 ld_glob8(const __nv_bfloat16* p) {
    bf16v8 r;
    *(uint4*)&r = *(const uint4*)p; /* 16B, naturally aligned: D and dbase are multiples of 8 */
    return r;
}
__device__ __forceinline__ bf16v8 ld_smem8(const __nv_bfloat16* p) {
    bf16v8 r;
    *(uint4*)&r = *(const uint4*)p;
    return r;
}
/* Streaming (evict-first) twin of ld_glob8 for ONCE-STREAMED rows — the KV cache and GEMV
 * weight rows, read exactly once per token, which can only displace reused lines (the x row,
 * neighbouring packets' operands) from L1/L2. Identical bytes; cache policy only. */
__device__ __forceinline__ bf16v8 ld_glob8_cs(const __nv_bfloat16* p) {
    bf16v8 r;
    *(uint4*)&r = __ldcs((const uint4*)p);
    return r;
}
__device__ __forceinline__ float dot8(const bf16v8& a, const bf16v8& b, float acc) {
#pragma unroll
    for (int i = 0; i < 8; i++) acc = fmaf(__bfloat162float(a.x[i]), __bfloat162float(b.x[i]), acc);
    return acc;
}

/* ---- KVZIP-SZ12 v1.2 lossless KV row blob (bench-only until KV-3) --
 * Row blob = [D/2 B code plane (4-bit codes, low nibble = even dim) | D B lo plane (sign<<7|mant7)
 * | 32 B tail: u32 hdr = base | nesc<<8, then 9 x 3 B escape slots {exp u8, dim u16 LE}].
 * code c in [0,14]: exp = base + c; c == 15: exp from the slot carrying this dim. Decode is exact
 * bit reassembly of the original bf16 (sign | exp | mant7), so QK/PV below stays BYTE-IDENTICAL
 * to the bf16 cache — same bf16v8, same dot8 — only the load path (1.28x fewer bytes) differs.
 * Escape rows are <0.15% of rows (oracle, 21 GB): the slot scan is real but almost never taken. */
#define FA_SZ_ROWB(D) ((unsigned)((D) / 2 + (D) + 32))
template <int D>
__device__ __forceinline__ bf16v8 fa_sz12_dec8(const unsigned char* __restrict__ row, int d,
                                               unsigned hdr) {
    const unsigned base = hdr & 0xFFu, nesc = (hdr >> 8) & 0xFFu;
    const unsigned codes = __ldcs((const unsigned*)(row + (d >> 1)));
    const uint2 lov = __ldcs((const uint2*)(row + D / 2 + d));
    bf16v8 r;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned c = (codes >> (4 * i)) & 0xFu;
        const unsigned lo = ((i < 4 ? lov.x : lov.y) >> (8 * (i & 3))) & 0xFFu;
        unsigned e = base + c;
        if (nesc && c == 15u) {
            e = 0u;
#pragma unroll 1
            for (unsigned j = 0; j < nesc; j++) {
                const unsigned char* sl = row + D / 2 + D + 4 + 3 * j;
                if ((unsigned)(sl[1] | (sl[2] << 8)) == (unsigned)(d + i)) { e = sl[0]; break; }
            }
        }
        __nv_bfloat16_raw br;
        br.x = (unsigned short)(((lo & 0x80u) << 8) | (e << 7) | (lo & 0x7Fu));
        r.x[i] = __nv_bfloat16(br);
    }
    return r;
}

/* ---- FP8 (OCP e4m3) KV-cache helpers (PLOW_FP8_KV) ------------------------------------------------
 * NVIDIA port of the amd_common.h KV twins. The decode/prefill flash reads the K/V cache as e4m3
 * (1 byte/elem, HALF the HBM bytes) with a PER-ROW f32 dequant scale; d_headnorm_rope_fp8 writes it.
 * e4m3 has 3 mantissa bits, which fit EXACTLY in bf16, so fp8 -> bf16 is lossless and the QK/PV
 * math is byte-identical to a bf16 cache holding the same rounded values — the only loss is the
 * e4m3 quantization at the write, which attention tolerates (vLLM/CK/AITER all ship fp8 KV). */
#define PLOW_FP8_E4M3_MAX 448.0f
struct fp8v8 {
    uint8_t x[8];
};
/* 8 e4m3 == 8 B == one uint2: the V phase reads only its 8 owned head-dims per lane; a K row is
 * streamed 8 at a time. D and dbase are multiples of 8, so this is a naturally aligned 8-byte load. */
__device__ __forceinline__ fp8v8 ld_glob_fp8v8(const unsigned char* p) {
    fp8v8 r;
    *(uint2*)&r = *(const uint2*)p;
    return r;
}
/* Decode 8 e4m3 bytes -> bf16v8 (reuses the exact op_gemm.cuh fp8x2 idiom). fp8 -> half -> bf16 is
 * exact for e4m3 (3 mantissa bits < bf16's 7), so no precision is lost beyond the stored quantization. */
__device__ __forceinline__ bf16v8 fp8v8_to_bf16v8(fp8v8 w) {
    const uint16_t* wp = (const uint16_t*)&w; /* 4 packed fp8x2 pairs */
    bf16v8 d;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)wp[j], __NV_E4M3);
        float2 f = __half22float2(*reinterpret_cast<__half2*>(&h));
        d.x[2 * j] = __float2bfloat16(f.x);
        d.x[2 * j + 1] = __float2bfloat16(f.y);
    }
    return d;
}
/* ---- PLOW_FP8_FAST dequant path (beat26b-flashdec) ------------------------------------------
 * The shipped fp8 arm converts e4m3 -> bf16 (fp8v8_to_bf16v8) then the dot converts bf16 -> f32,
 * a double rounding + extra ALU per element. The hd512 full-attn decode microbench shows the fp8
 * read is DEQUANT-ALU bound, not bandwidth bound (issued BW plateaus ~1300 GB/s, below the 1535
 * ceiling and far below the L2-boosted bf16 path). Two ALU cuts, fp8-arm only, flag-gated so the
 * shipped fp8 path + all bf16 paths stay byte-identical:
 *   (a) 16-byte K loads (uint4 = 16 e4m3) in the score phase -> half the load instructions.
 *   (b) e4m3 -> f32 DIRECTLY (skip the intermediate __float2bfloat16), then fma against f32(Q). */
struct fp8v16 { uint8_t x[16]; };
__device__ __forceinline__ fp8v16 ld_glob_fp8v16(const unsigned char* p) {
    fp8v16 r;
    *(uint4*)&r = *(const uint4*)p; /* 16 e4m3 == 16 B == one uint4; d steps by 16, base row-aligned */
    return r;
}
/* 16 e4m3 -> 16 f32 (exact), no bf16 intermediate. */
__device__ __forceinline__ void fp8v16_to_f32(const fp8v16& w, float out[16]) {
    const uint16_t* wp = (const uint16_t*)&w; /* 8 packed fp8x2 pairs */
#pragma unroll
    for (int j = 0; j < 8; j++) {
        __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)wp[j], __NV_E4M3);
        float2 f = __half22float2(*reinterpret_cast<__half2*>(&h));
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
/* 8 e4m3 -> 8 f32 (exact), no bf16 intermediate — the V phase per-lane 8-dim decode. */
__device__ __forceinline__ void fp8v8_to_f32(fp8v8 w, float out[8]) {
    const uint16_t* wp = (const uint16_t*)&w;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)wp[j], __NV_E4M3);
        float2 f = __half22float2(*reinterpret_cast<__half2*>(&h));
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
/* fp8v8_to_f32 on the 8 bytes as two words: the converts take each 16-bit half in place instead of
 * the byte-by-byte repack the uint8_t view compiles to (same converts, same values). */
__device__ __forceinline__ void fp8w2_to_f32(uint2 w, float out[8]) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const unsigned word = j < 2 ? w.x : w.y;
        __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(word >> (16 * (j & 1))), __NV_E4M3);
        float2 f = __half22float2(*reinterpret_cast<__half2*>(&h));
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
/* f32 -> one e4m3 byte; hardware round-to-nearest-even + saturation to 448 (same rounding the
 * offline w8a8 activation quant uses in d_quant_fp8). */
__device__ __forceinline__ uint8_t quant_fp8(float v) {
    __nv_fp8_e4m3 q(v);
    return *(const uint8_t*)&q;
}
/* One e4m3 byte -> f32 (exact). The prefill fp8 dequant stages one head-dim per thread. */
__device__ __forceinline__ float fp8_to_f32(uint8_t b) {
    __nv_fp8_e4m3 q;
    *(uint8_t*)&q = b;
    return (float)q;
}
/* 32-LANE reductions. The AMD twins are wave64 (offsets start at 32); transliterating them
 * would leave half of every tile unreduced and silently produce a too-small max / partial sum. */
/* FA_NV_WAVE64_NEGCTRL builds the WRONG (naively transliterated wave64) reduction on purpose,
 * so the test suite can prove it catches exactly this bug. Never define it in a real build. */
#ifdef FA_NV_WAVE64_NEGCTRL
#define FA_RED_OFF0 32
#else
#define FA_RED_OFF0 16
#endif
__device__ __forceinline__ float warp_max32(float v) {
#pragma unroll
    for (int off = FA_RED_OFF0; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
    return v;
}
__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int off = FA_RED_OFF0; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    return v;
}

/* ---- mma.sync m16n8k16 primitives for the flash-prefill QK^T (rtx-05 T1) ------------------------
 * Flash-local copies of the ldmatrix/mma atoms. op_attention.cuh is included BEFORE op_gemm.cuh
 * (via sm120_common.cuh), so the pgm_* twins there are not yet in scope here; these fa_* wrappers
 * are byte-identical asm so the QK^T tile reuses the exact operand layout the tiled GEMM validates.
 * A = Q [16 query][16 hd] row-major (ldmatrix.x4); B = K^T [16 hd][8 kv], staged transposed to
 * [hd][kv] and loaded with ldmatrix.x2.trans, EXACTLY as d_gemm loads its B=weight operand. */
__device__ __forceinline__ void fa_ldmatrix_x4(unsigned (&r)[4], const void* smem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void fa_ldmatrix_x2_trans(unsigned (&r)[2], const void* smem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}
__device__ __forceinline__ void fa_mma(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2],
                                       const float (&c)[4]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]),
                   "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
/* m16n8k32 e4m3 mma (2x-rate on sm_120), f32 acc — flash-local twin of op_gemm.cuh's
 * pgm_mma_fp8_k32 (op_attention.cuh is included first, see the fa_* note above). Fragment layout
 * verified in experiments/fp8_verify.cu: the f32 ACCUMULATOR layout is IDENTICAL to the bf16
 * m16n8k16 accumulator (row=(L>>2)+8*(e>>1), col=2*(L&3)+(e&1)); operands are PLAIN u32 smem
 * reads (8-bit has no ldmatrix): A lane L holds rows (L>>2)/(L>>2)+8 at k-bytes 8*(L&3)..+7
 * (a[0]=rlo k..k+3, a[2]=rlo k+4..k+7, a[1]/a[3] same for rhi); B lane L holds col (L>>2) at the
 * same k-bytes (b[0]=k..k+3, b[1]=k+4..k+7). */
__device__ __forceinline__ void fa_mma_fp8_k32(float (&d)[4], const unsigned (&a)[4],
                                               const unsigned (&b)[2], const float (&c)[4]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]),
                   "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
/* m16n8k16 FP16-operand mma, f32 acc — the fp8mma P.V twin (V dequants e4m3 -> half via the
 * single-instruction cvt.f16x2.e4m3x2, so the P.V tile stays fp16; same rate as bf16 mma). */
__device__ __forceinline__ void fa_mma_f16(float (&d)[4], const unsigned (&a)[4],
                                           const unsigned (&b)[2], const float (&c)[4]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]),
                   "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

/* ---- cp.async KV-stream pipeline for flash prefill (rtx-07 T5, PLOW_NV_FA_PIPE) -----------------
 * The T4 flash-prefill stages each K/V tile with plain vectorized loads + a __syncthreads, so the
 * mma waits on the whole tile landing from HBM (the 128k HBM-KV-bound tail). This is the same
 * cp.async ring discipline the tiled GEMM proved in T3 (op_gemm.cuh pgm_*): the K/V rows are
 * contiguous [kv][hd] in the cache, so 16-byte cp.async.cg lines fill smem gmem->smem with no
 * register round-trip and overlap with the mma.
 *
 * KEY REUSE (T3): the QK^T B operand is K^T. T4 staged K TRANSPOSED into KsT[hd][kv] and read it
 * with ldmatrix.x2.trans — a scatter cp.async cannot express. Instead stage K NATURAL [kv][hd]
 * (contiguous, cp.async-friendly, EXACTLY the Vs layout) and read the mma B fragment with
 * ldmatrix.x2 NON-.trans (fa_ldmatrix_x2 below), which T3 proved bit-identical to the transposed
 * path (t3_pipe_probe.cu, 0/2048). V staging is already natural; only its load becomes cp.async.
 *
 * SMEM WALL (measured, sm_120 = 99 KiB opt-in): a full cross-tile double-buffer of BOTH K and V
 * (+33 KiB at hd256) exceeds 99 KiB, so it does NOT fit. This pipeline stays SINGLE-buffered and
 * still overlaps both loads with compute by exploiting the operand lifetimes: K is dead after QK,
 * so K[t+1] is prefetched right after QK[t] (overlaps softmax[t]+P.V[t]); V is needed last, so
 * V[t] is loaded at the tile top (overlaps QK[t]+softmax[t]). Natural K also SHRINKS the arena
 * (KsT[hd][kv] 10240 -> Ks[kv][hd] 8448 bf16 at hd256), so occupancy is unchanged.
 *
 * DEFAULT 1 (rtx-07 T5, proven): bit-identical to the T4 sync path (natural-K is the T3-proven
 * non-.trans equivalent; cp.async moves the same bytes — GPU-verified LOGITS BIT-IDENTICAL vs the
 * T4 build), and −16%@4k / −35%@16k / −46%@32k / −62%@64k / −81%@128k end-to-end prefill (the win
 * grows with ctx as the O(ctx²) HBM-KV-bound full-attention share rises). Build
 * with -DPLOW_NV_FA_PIPE=0 for the T4 synchronous-staging A/B control. Only objects that compile
 * d_flash_prefill (the _pf prefill object + flash oracle) are affected; decode/Qwen objects do not
 * carry flash-prefill and stay byte-identical either way. */
#ifndef PLOW_NV_FA_PIPE
#define PLOW_NV_FA_PIPE 1
#endif
__device__ __forceinline__ void fa_ldmatrix_x2(unsigned (&r)[2], const void* smem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}
/* ---- PX-8: the 8-bit TRANSPOSING ldmatrix (sm_120a) ----------------------------------------
 * mma.m16n8k32 needs both operands with the CONTRACTION dim contiguous per lane. For the P.V the
 * contraction is kv, and V is staged natural Vs8[kv][hd] — so an fp8 P.V needs V transposed. This
 * instruction does it in the load. Only compiled into the PX-8 arm (PLOW_NV_FA_FP8PV), which is
 * sm_120a-only; ptxas rejects it on every other target, and -arch=sm_120a is NOT enough (it also
 * emits a compute_120 PTX image) — build with -gencode arch=compute_120a,code=sm_120a.
 *
 * MEASURED fragment map (perf-data/px8_flash_fp8pv_bench.cu `layout`): lane L supplies the address
 * of source row L (rows 0..15 = matrix 0, 16..31 = matrix 1) and receives, for source column n:
 *   r[0] = T[n = L>>2    ][srcrow 4*(L&3) .. +3]  (matrix 0)
 *   r[1] = T[n = (L>>2)+8][srcrow 4*(L&3) .. +3]  (matrix 0)
 *   r[2], r[3] = the same two columns out of matrix 1
 * The mma's B operand instead wants lane L to hold B[n=L>>2][k = 8*(L&3) .. +7], which differs by a
 * QUAD PERMUTATION of k. FA_PX8_VROW absorbs that permutation into the smem ROW ORDER V is staged
 * in — cp.async copies whole 16B lines, so only the destination row index changes and the whole
 * transpose costs nothing. With it, {r0,r2} and {r1,r3} ARE the two B operands. */
#ifndef PLOW_NV_FA_FP8PV
#define PLOW_NV_FA_FP8PV 0
#endif
#if PLOW_NV_FA_FP8PV
__device__ __forceinline__ void fa_ldmatrix_x2_trans_b8(unsigned (&r)[4], const void* smem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
#endif
/* kv row -> smem row for the V tile of the PX-8 arm (BKV=32). Bijection; see above. */
#define FA_PX8_VROW(kv) ((((kv) & 4) ? 16 : 0) + 4 * ((kv) >> 3) + ((kv) & 3))
__device__ __forceinline__ void fa_cp_async_cg16(void* smem, const void* gmem, int src_bytes) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem),
                 "r"(src_bytes));
}
__device__ __forceinline__ void fa_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void fa_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

#if PLOW_NV_FA_TC_GQA8_HD512
__device__ __forceinline__ unsigned fa_tf32_rn(float value) {
    unsigned bits;
    asm volatile("cvt.rn.tf32.f32 %0, %1;" : "=r"(bits) : "f"(value));
    return bits;
}

__device__ __forceinline__ void fa_mma_tf32(float (&d)[4], const unsigned (&a)[4],
                                             const unsigned (&b)[2], const float (&c)[4]) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                   "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

template <int D, int GF>
__device__ __forceinline__ void fa_decode_qk_tc_gqa8(
    float* scores, const __nv_bfloat16* qtile, __nv_bfloat16* ktile,
    const __nv_bfloat16* kbase, unsigned kv0, unsigned live_rows, unsigned kv_mask,
    float scale) {
    static_assert(D == 512 && (GF == 8 || GF == 16), "tensor-core decode is HD512, GQA8 or GQA16");
    constexpr unsigned STRIDE = D + 8;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    for (unsigned r = live_rows + tid; r < FA_DEC_TILE; r += PLOW_NV_THREADS)
#pragma unroll
        for (int g = 0; g < GF; ++g) scores[g * FA_DEC_TILE + r] = FA_NEG_INF;
    constexpr unsigned TILE_ELEMS = 64 * STRIDE;
    {
        const unsigned nr = live_rows < 64 ? live_rows : 64;
        const unsigned kv_b0 = plow_kv_row(kv0, kv_mask);
        for (unsigned v = tid; v < 64u * (D / 8); v += PLOW_NV_THREADS) {
            const unsigned r = v / (D / 8), c = (v % (D / 8)) * 8;
            const bool live = r < nr;
            const __nv_bfloat16* in = live
                ? kbase + (size_t)plow_kv_step(kv_b0 + r, kv_mask) * D + c
                : kbase;
            fa_cp_async_cg16(ktile + r * STRIDE + c, in, live ? 16 : 0);
        }
        fa_cp_commit();
    }
    for (unsigned first = 0; first < live_rows; first += 64) {
        const unsigned nr = live_rows - first < 64 ? live_rows - first : 64;
        const unsigned next = first + 64;
        if (next < live_rows) {
            const unsigned next_nr = live_rows - next < 64 ? live_rows - next : 64;
            const unsigned next_b0 = plow_kv_row(kv0 + next, kv_mask);
            __nv_bfloat16* next_tile = ktile + (((first / 64) + 1) & 1) * TILE_ELEMS;
            for (unsigned v = tid; v < 64u * (D / 8); v += PLOW_NV_THREADS) {
                const unsigned r = v / (D / 8), c = (v % (D / 8)) * 8;
                const bool live = r < next_nr;
                const __nv_bfloat16* in = live
                    ? kbase + (size_t)plow_kv_step(next_b0 + r, kv_mask) * D + c
                    : kbase;
                fa_cp_async_cg16(next_tile + r * STRIDE + c, in, live ? 16 : 0);
            }
            fa_cp_commit();
            fa_cp_wait<1>();
        } else {
            fa_cp_wait<0>();
        }
        __syncthreads();
        const __nv_bfloat16* current_tile = ktile + ((first / 64) & 1) * TILE_ELEMS;
        float acc[4] = {};
#pragma unroll
        for (unsigned k0 = 0; k0 < D; k0 += 64) {
            float partial[4] = {};
#pragma unroll
            for (unsigned k = k0; k < k0 + 64; k += 16) {
                unsigned a[4], b[2];
                fa_ldmatrix_x4(a, qtile + (lane % 16) * STRIDE + k + (lane / 16) * 8);
                fa_ldmatrix_x2(b, current_tile + (warp * 8 + (lane & 7)) * STRIDE + k +
                                                   ((lane >> 3) & 1) * 8);
                fa_mma(partial, a, b, partial);
            }
#pragma unroll
            for (unsigned e = 0; e < 4; ++e) acc[e] = __fadd_rn(acc[e], partial[e]);
        }
#pragma unroll
        for (unsigned e = 0; e < 4; ++e) {
            const unsigned g = lane / 4 + (e / 2) * 8;
            const unsigned r = warp * 8 + (lane % 4) * 2 + (e % 2);
            if (g < GF && r < nr)
                scores[g * FA_DEC_TILE + first + r] = acc[e] * FA_SCALE(scale);
        }
        __syncthreads();
    }
}

template <int D, int GF>
__device__ __forceinline__ void fa_decode_pv_tc_gqa8(
    float (&acc)[D / 64][4], const float* scores, __nv_bfloat16* vtile,
    const __nv_bfloat16* vbase, unsigned kv0, unsigned live_rows, unsigned kv_mask,
    const float* corr_shared) {
    static_assert(D == 512 && (GF == 8 || GF == 16), "tensor-core decode is HD512, GQA8 or GQA16");
    constexpr unsigned STRIDE = D + 8, NJ = D / 64, SR = PLOW_NV_FA_TC_RING_ROWS;
    static_assert(SR == 64 || SR == 32 || SR == 16, "TC P.V ring stage rows");
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const float resc[2] = {lane / 4 < GF ? corr_shared[lane / 4] : 0.0f,
                           lane / 4 + 8 < GF ? corr_shared[lane / 4 + 8] : 0.0f};
#pragma unroll
    for (unsigned j = 0; j < NJ; ++j)
#pragma unroll
        for (unsigned e = 0; e < 4; ++e) acc[j][e] *= resc[e / 2];
    constexpr unsigned TILE_ELEMS = SR * STRIDE;
    {
        const unsigned nr = live_rows < SR ? live_rows : SR;
        const unsigned kv_b0 = plow_kv_row(kv0, kv_mask);
        for (unsigned i = tid; i < SR * (D / 8); i += PLOW_NV_THREADS) {
            const unsigned r = i / (D / 8), c = (i % (D / 8)) * 8;
            const bool live = r < nr;
            const __nv_bfloat16* in = live
                ? vbase + (size_t)plow_kv_step(kv_b0 + r, kv_mask) * D + c
                : vbase;
            fa_cp_async_cg16(vtile + r * STRIDE + c, in, live ? 16 : 0);
        }
        fa_cp_commit();
    }
    for (unsigned first = 0; first < live_rows; first += SR) {
        const unsigned nr = live_rows - first < SR ? live_rows - first : SR;
        const unsigned next = first + SR;
        if (next < live_rows) {
            const unsigned next_nr = live_rows - next < SR ? live_rows - next : SR;
            const unsigned next_b0 = plow_kv_row(kv0 + next, kv_mask);
            __nv_bfloat16* next_tile = vtile + (((first / SR) + 1) & 1) * TILE_ELEMS;
            for (unsigned i = tid; i < SR * (D / 8); i += PLOW_NV_THREADS) {
                const unsigned r = i / (D / 8), c = (i % (D / 8)) * 8;
                const bool live = r < next_nr;
                const __nv_bfloat16* in = live
                    ? vbase + (size_t)plow_kv_step(next_b0 + r, kv_mask) * D + c
                    : vbase;
                fa_cp_async_cg16(next_tile + r * STRIDE + c, in, live ? 16 : 0);
            }
            fa_cp_commit();
            fa_cp_wait<1>();
        } else {
            fa_cp_wait<0>();
        }
        __syncthreads();
        const __nv_bfloat16* current_tile = vtile + ((first / SR) & 1) * TILE_ELEMS;
#pragma unroll
        for (unsigned k = 0; k < SR; k += 8) {
            unsigned hi[4], lo[4];
#pragma unroll
            for (unsigned e = 0; e < 4; ++e) {
                const unsigned g = lane / 4 + (e & 1) * 8;
                const unsigned r = k + lane % 4 + (e / 2) * 4;
                const float p = g < GF && r < nr
                    ? scores[g * FA_DEC_TILE + first + r]
                    : 0.0f;
                /* The low term retains the signed residual from the first TF32 rounding. */
                hi[e] = fa_tf32_rn(p);
                lo[e] = fa_tf32_rn(__fsub_rn(p, __uint_as_float(hi[e])));
            }
#pragma unroll
            for (unsigned j = 0; j < NJ; ++j) {
                const unsigned col = (warp * NJ + j) * 8 + lane / 4;
                unsigned b[2] = {
                    __float_as_uint(__bfloat162float(current_tile[(k + lane % 4) * STRIDE + col])),
                    __float_as_uint(__bfloat162float(
                        current_tile[(k + lane % 4 + 4) * STRIDE + col]))};
                fa_mma_tf32(acc[j], lo, b, acc[j]);
                fa_mma_tf32(acc[j], hi, b, acc[j]);
            }
        }
        __syncthreads();
    }
}

/* FP8-KV tensor-core P.V (D=512, GF=8/16): stages uint8 V rows via cp.async (half the HBM and
 * smem of BF16), scales softmax weights by v_scale, and runs TF32 hi+lo mma.sync.m16n8k8. */
template <int D, int GF>
__device__ __forceinline__ void fa_decode_pv_tc_gqa8_fp8(
    float (&acc)[D / 64][4], const float* scores, unsigned char* vtile,
    const unsigned char* vbase, const float* vsc, unsigned kv0, unsigned live_rows,
    unsigned kv_mask, const float* corr_shared) {
    static_assert(D == 512 && (GF == 8 || GF == 16), "tensor-core FP8 decode is HD512, GQA8/16");
    constexpr unsigned STRIDE = D + 16, NJ = D / 64, SR = PLOW_NV_FA_TC_RING_ROWS;
    static_assert(SR == 64 || SR == 32 || SR == 16, "TC P.V ring stage rows");
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const float resc[2] = {lane / 4 < GF ? corr_shared[lane / 4] : 0.0f,
                           lane / 4 + 8 < GF ? corr_shared[lane / 4 + 8] : 0.0f};
#pragma unroll
    for (unsigned j = 0; j < NJ; ++j)
#pragma unroll
        for (unsigned e = 0; e < 4; ++e) acc[j][e] *= resc[e / 2];
    constexpr unsigned TILE_BYTES = SR * STRIDE;
    {
        const unsigned nr = live_rows < SR ? live_rows : SR;
        const unsigned kv_b0 = plow_kv_row(kv0, kv_mask);
        for (unsigned i = tid; i < SR * (D / 16u); i += PLOW_NV_THREADS) {
            const unsigned r = i / (D / 16u), c = (i % (D / 16u)) * 16u;
            const bool live = r < nr;
            const unsigned char* in = live
                ? vbase + (size_t)plow_kv_step(kv_b0 + r, kv_mask) * D + c
                : vbase;
            fa_cp_async_cg16(vtile + r * STRIDE + c, in, live ? 16 : 0);
        }
        fa_cp_commit();
    }
    for (unsigned first = 0; first < live_rows; first += SR) {
        const unsigned nr = live_rows - first < SR ? live_rows - first : SR;
        const unsigned first_b0 = plow_kv_row(kv0 + first, kv_mask);
        const unsigned next = first + SR;
        if (next < live_rows) {
            const unsigned next_nr = live_rows - next < SR ? live_rows - next : SR;
            const unsigned next_b0 = plow_kv_row(kv0 + next, kv_mask);
            unsigned char* next_tile = vtile + (((first / SR) + 1) & 1) * TILE_BYTES;
            for (unsigned i = tid; i < SR * (D / 16u); i += PLOW_NV_THREADS) {
                const unsigned r = i / (D / 16u), c = (i % (D / 16u)) * 16u;
                const bool live = r < next_nr;
                const unsigned char* in = live
                    ? vbase + (size_t)plow_kv_step(next_b0 + r, kv_mask) * D + c
                    : vbase;
                fa_cp_async_cg16(next_tile + r * STRIDE + c, in, live ? 16 : 0);
            }
            fa_cp_commit();
            fa_cp_wait<1>();
        } else {
            fa_cp_wait<0>();
        }
        __syncthreads();
        const unsigned char* current_tile = vtile + ((first / SR) & 1) * TILE_BYTES;
#pragma unroll
        for (unsigned k = 0; k < SR; k += 8) {
            unsigned hi[4], lo[4];
#pragma unroll
            for (unsigned e = 0; e < 4; ++e) {
                const unsigned g = lane / 4 + (e & 1) * 8;
                const unsigned r = k + lane % 4 + (e / 2) * 4;
                const float p = g < GF && r < nr
                    ? scores[g * FA_DEC_TILE + first + r] * vsc[plow_kv_step(first_b0 + r, kv_mask)]
                    : 0.0f;
                hi[e] = fa_tf32_rn(p);
                lo[e] = fa_tf32_rn(__fsub_rn(p, __uint_as_float(hi[e])));
            }
#pragma unroll
            for (unsigned j = 0; j < NJ; ++j) {
                const unsigned col = (warp * NJ + j) * 8 + lane / 4;
                const unsigned short v2 =
                    (unsigned short)current_tile[(k + lane % 4) * STRIDE + col] |
                    ((unsigned short)current_tile[(k + lane % 4 + 4) * STRIDE + col] << 8);
                const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)v2, __NV_E4M3);
                const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                unsigned b[2] = {__float_as_uint(vf.x), __float_as_uint(vf.y)};
                fa_mma_tf32(acc[j], lo, b, acc[j]);
                fa_mma_tf32(acc[j], hi, b, acc[j]);
            }
        }
        __syncthreads();
    }
}
#endif

#if PLOW_NV_FA_MMAQK
__device__ __forceinline__ void fa_mma16816_acc(float (&d)[4], unsigned a0, unsigned a1,
                                                unsigned a2, unsigned a3, unsigned b0,
                                                unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* One tile's scores into scores[head][row]. Warp w owns tile rows w, w+8, ... (the P.V row
 * groups); walk j takes 16 of them. */
template <int D, int GF>
__device__ __forceinline__ void fa_decode_qk_mma(float* scores, const __nv_bfloat16* qsm,
                                                 const __nv_bfloat16* kbase, unsigned kv0,
                                                 unsigned rmax, unsigned kv_mask, float scale) {
    static_assert(D % 32 == 0 && (GF <= 8 || GF == 16), "mma score walk shape");
    constexpr unsigned NKB = D / 32;
    /* k-steps in flight per row pair: 2 * NFL 16-byte K loads ahead of the first mma. */
    constexpr unsigned NFL = NKB < (unsigned)PLOW_NV_FA_MMAQK_DEPTH ? NKB : (unsigned)PLOW_NV_FA_MMAQK_DEPTH;
    static_assert(NKB % NFL == 0, "PLOW_NV_FA_MMAQK_DEPTH must divide D/32");
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned g = lane >> 2, t = lane & 3u;
    const __nv_bfloat16* qf = qsm + (g < (unsigned)GF ? g : 0u) * D + t * 8u;
    const float sc = FA_SCALE(scale);
    for (unsigned i = tid + rmax; i < (unsigned)FA_DEC_TILE; i += PLOW_NV_THREADS)
#pragma unroll
        for (int h = 0; h < GF; h++) scores[h * FA_DEC_TILE + i] = FA_NEG_INF;
    for (unsigned j = 0; warp + 16u * j * PLOW_NV_WARPS < rmax; j++) {
        const unsigned r0 = warp + (16u * j + g) * PLOW_NV_WARPS;
        const unsigned r1 = r0 + 8u * PLOW_NV_WARPS;
        /* A dead row aliases a live one's fragment: a B=1 sliding item is <= 64 rows, 8 per warp,
         * and a second stream of dead loads would double its K traffic. */
        const unsigned a0 = r0 < rmax ? r0 : 0u, a1 = r1 < rmax ? r1 : a0;
        const __nv_bfloat16* k0 = kbase + (size_t)plow_kv_row(kv0 + a0, kv_mask) * D + t * 8u;
        const __nv_bfloat16* k1 = kbase + (size_t)plow_kv_row(kv0 + a1, kv_mask) * D + t * 8u;
        /* GF = 16: heads 8..15 are a second B operand against the same K fragments. */
        float acc[GF > 8 ? 2 : 1][4];
#pragma unroll
        for (int hs = 0; hs < (GF > 8 ? 2 : 1); hs++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[hs][e] = 0.0f;
#pragma unroll
        for (unsigned c = 0; c < NKB; c += NFL) {
            uint4 ka[NFL], kb[NFL];
#pragma unroll
            for (unsigned u = 0; u < NFL; u++) {
                ka[u] = __ldcs((const uint4*)(k0 + (c + u) * 32u));
                kb[u] = __ldcs((const uint4*)(k1 + (c + u) * 32u));
            }
#pragma unroll
            for (unsigned u = 0; u < NFL; u++)
#pragma unroll
                for (int hs = 0; hs < (GF > 8 ? 2 : 1); hs++) {
                    const uint4 q = *(const uint4*)(qf + (size_t)hs * 8u * D + (c + u) * 32u);
                    fa_mma16816_acc(acc[hs], ka[u].x, kb[u].x, ka[u].y, kb[u].y, q.x, q.y);
                    fa_mma16816_acc(acc[hs], ka[u].z, kb[u].z, ka[u].w, kb[u].w, q.z, q.w);
                }
        }
#pragma unroll
        for (int hs = 0; hs < (GF > 8 ? 2 : 1); hs++)
            if (8u * hs + 2u * t < (unsigned)GF) {
                float* s0 = scores + (8u * hs + 2u * t) * FA_DEC_TILE;
                float* s1 = s0 + FA_DEC_TILE;
                /* Odd GF: head 2t+1 == GF is past the score rows. */
                const bool h1 = 8u * hs + 2u * t + 1u < (unsigned)GF;
                if (r0 < rmax) { s0[r0] = acc[hs][0] * sc; if (h1) s1[r0] = acc[hs][1] * sc; }
                if (r1 < rmax) { s0[r1] = acc[hs][2] * sc; if (h1) s1[r1] = acc[hs][3] * sc; }
            }
    }
}

__device__ __forceinline__ unsigned fa_fp8x2_to_bf16x2(unsigned short two) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)two, __NV_E4M3);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const unsigned*>(&b);
}

/* FP8-KV tensor-core Q.K^T: direct coalesced 16-byte global K loads (64-wide K chunks), e4m3->bf16
 * in registers, mma.sync.m16n8k16 against qsm, scaled by per-row k_scale * scale. */
template <int D, int GF>
__device__ __forceinline__ void fa_decode_qk_mma_fp8(float* scores, const __nv_bfloat16* qsm,
                                                     const unsigned char* kb8, const float* ksc,
                                                     unsigned kv0, unsigned rmax, unsigned kv_mask,
                                                     float scale) {
    static_assert(D % 64 == 0 && (GF <= 8 || GF == 16), "fp8 mma score walk shape");
    constexpr unsigned NKB = D / 64;
    constexpr unsigned NFL = NKB < 4u ? NKB : 4u;
    static_assert(NKB % NFL == 0, "NFL must divide D/64");
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned g = lane >> 2, t = lane & 3u;
    const __nv_bfloat16* qf = qsm + (g < (unsigned)GF ? g : 0u) * D + t * 16u;
    const float sc = FA_SCALE(scale);
    for (unsigned i = tid + rmax; i < (unsigned)FA_DEC_TILE; i += PLOW_NV_THREADS)
#pragma unroll
        for (int h = 0; h < GF; h++) scores[h * FA_DEC_TILE + i] = FA_NEG_INF;
    for (unsigned j = 0; warp + 16u * j * PLOW_NV_WARPS < rmax; j++) {
        const unsigned r0 = warp + (16u * j + g) * PLOW_NV_WARPS;
        const unsigned r1 = r0 + 8u * PLOW_NV_WARPS;
        const unsigned a0 = r0 < rmax ? r0 : 0u, a1 = r1 < rmax ? r1 : a0;
        const unsigned kr0 = plow_kv_row(kv0 + a0, kv_mask);
        const unsigned kr1 = plow_kv_row(kv0 + a1, kv_mask);
        const unsigned char* k0 = kb8 + (size_t)kr0 * D + t * 16u;
        const unsigned char* k1 = kb8 + (size_t)kr1 * D + t * 16u;
        float acc[GF > 8 ? 2 : 1][4];
#pragma unroll
        for (int hs = 0; hs < (GF > 8 ? 2 : 1); hs++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[hs][e] = 0.0f;
#pragma unroll
        for (unsigned c = 0; c < NKB; c += NFL) {
            uint4 ka[NFL], kb[NFL];
#pragma unroll
            for (unsigned u = 0; u < NFL; u++) {
                ka[u] = __ldcs((const uint4*)(k0 + (c + u) * 64u));
                kb[u] = __ldcs((const uint4*)(k1 + (c + u) * 64u));
            }
#pragma unroll
            for (unsigned u = 0; u < NFL; u++) {
                const unsigned* wa = reinterpret_cast<const unsigned*>(&ka[u]);
                const unsigned* wb = reinterpret_cast<const unsigned*>(&kb[u]);
#pragma unroll
                for (int s = 0; s < 4; s++) {
                    const unsigned a_0 = fa_fp8x2_to_bf16x2((unsigned short)(wa[s] & 0xffffu));
                    const unsigned a_2 = fa_fp8x2_to_bf16x2((unsigned short)(wa[s] >> 16));
                    const unsigned a_1 = fa_fp8x2_to_bf16x2((unsigned short)(wb[s] & 0xffffu));
                    const unsigned a_3 = fa_fp8x2_to_bf16x2((unsigned short)(wb[s] >> 16));
#pragma unroll
                    for (int hs = 0; hs < (GF > 8 ? 2 : 1); hs++) {
                        const uint4 q = *(const uint4*)(qf + (size_t)hs * 8u * D +
                                                        (c + u) * 64u + (s < 2 ? 0u : 8u));
                        const unsigned* qw = reinterpret_cast<const unsigned*>(&q);
                        fa_mma16816_acc(acc[hs], a_0, a_1, a_2, a_3,
                                        qw[(s & 1) * 2], qw[(s & 1) * 2 + 1]);
                    }
                }
            }
        }
        const float sc0 = r0 < rmax ? sc * ksc[kr0] : 0.0f;
        const float sc1 = r1 < rmax ? sc * ksc[kr1] : 0.0f;
#pragma unroll
        for (int hs = 0; hs < (GF > 8 ? 2 : 1); hs++)
            if (8u * hs + 2u * t < (unsigned)GF) {
                float* s0 = scores + (8u * hs + 2u * t) * FA_DEC_TILE;
                float* s1 = s0 + FA_DEC_TILE;
                const bool h1 = 8u * hs + 2u * t + 1u < (unsigned)GF;
                if (r0 < rmax) { s0[r0] = acc[hs][0] * sc0; if (h1) s1[r0] = acc[hs][1] * sc0; }
                if (r1 < rmax) { s0[r1] = acc[hs][2] * sc1; if (h1) s1[r1] = acc[hs][3] * sc1; }
            }
    }
}

/* Self-contained __noinline__ FP8-KV tensor-core decode item (HD512, GF=8/16): keeps tc_oacc in
 * registers without inflating interp_sm90a's stack frame across sliding-attention layers. */
#if PLOW_NV_FA_TC_GQA8_HD512
template <int D, int GF>
__device__ __noinline__ void fa_decode_fp8_tc_item(
    float* __restrict__ Opart, float* __restrict__ mlpart, const __nv_bfloat16* __restrict__ Q,
    const unsigned char* __restrict__ kb8, const unsigned char* __restrict__ vb8,
    const float* __restrict__ ksc, const float* __restrict__ vsc, unsigned b, unsigned n_head,
    unsigned h0, unsigned nsplit, unsigned sp, unsigned lo, unsigned hi, unsigned kv_mask,
    float scale, float* lds) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    float* Ssm = lds;
    float* hmax = lds + GF * FA_DEC_TILE;
    float* hsum = hmax + FA_DEC_REDUCTION_HEADS(GF);
    __nv_bfloat16* qsm = (__nv_bfloat16*)(hsum + FA_DEC_REDUCTION_HEADS(GF));
    unsigned char* tc_kv = (unsigned char*)(lds + FA_DEC_BASE_SMEM_FLOATS(D, GF));

    __syncthreads();
    for (unsigned i = tid; i < GF * (unsigned)D; i += PLOW_NV_THREADS)
        qsm[i] = Q[((size_t)b * n_head + h0 + i / D) * D + i % D];
    __syncthreads();

    float m_st[GF], l_st[GF];
#pragma unroll
    for (int g = 0; g < GF; g++) { m_st[g] = FA_NEG_INF; l_st[g] = 0.0f; }
    float tc_oacc[D / 64][4];
#pragma unroll
    for (int j = 0; j < D / 64; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) tc_oacc[j][e] = 0.0f;

    for (unsigned kv0 = lo; kv0 < hi; kv0 += FA_DEC_TILE) {
        const unsigned rmax_t = (hi - kv0 < (unsigned)FA_DEC_TILE) ? (hi - kv0)
                                                                   : (unsigned)FA_DEC_TILE;
        fa_decode_qk_mma_fp8<D, GF>(Ssm, qsm, kb8, ksc, kv0, rmax_t, kv_mask, scale);
        __syncthreads();
        float s[GF];
#pragma unroll
        for (int g = 0; g < GF; ++g) s[g] = Ssm[g * FA_DEC_TILE + tid];

        if (warp < (unsigned)GF) {
            float mx = FA_NEG_INF;
            for (unsigned i = lane; i < rmax_t; i += 32u) mx = fmaxf(mx, Ssm[warp * FA_DEC_TILE + i]);
            mx = warp_max32(mx);
            if (lane == 0u) hmax[warp] = mx;
        }
        __syncthreads();

        float mnew[GF], corr[GF], pe[GF];
#pragma unroll
        for (int g = 0; g < GF; g++) {
            mnew[g] = fmaxf(m_st[g], hmax[g]);
            corr[g] = FA_EXP(m_st[g] - mnew[g]);
            pe[g] = FA_EXP(s[g] - mnew[g]);
        }
        __syncthreads();
        if (tid < (unsigned)GF) hmax[tid] = corr[tid];
#pragma unroll
        for (int g = 0; g < GF; g++) Ssm[g * FA_DEC_TILE + tid] = pe[g];
        __syncthreads();

        if (warp < (unsigned)GF) {
            float sm = 0.0f;
            for (unsigned i = lane; i < rmax_t; i += 32u) sm += Ssm[warp * FA_DEC_TILE + i];
            sm = warp_sum32(sm);
            if (lane == 0u) hsum[warp] = sm;
        }
        __syncthreads();

#pragma unroll
        for (int g = 0; g < GF; g++) {
            l_st[g] = l_st[g] * corr[g] + hsum[g];
            m_st[g] = mnew[g];
        }
        fa_decode_pv_tc_gqa8_fp8<D, GF>(tc_oacc, Ssm, tc_kv, vb8, vsc, kv0, rmax_t, kv_mask, hmax);
    }

#pragma unroll
    for (unsigned j = 0; j < (unsigned)(D / 64); ++j)
#pragma unroll
        for (unsigned e = 0; e < 4; ++e) {
            const unsigned g = lane / 4u + (e / 2u) * 8u;
            const unsigned d = (warp * (unsigned)(D / 64) + j) * 8u + (lane % 4u) * 2u + (e % 2u);
            if (g < (unsigned)GF)
                Opart[((size_t)(b * n_head + h0 + g) * nsplit + sp) * D + d] = tc_oacc[j][e];
        }
#pragma unroll
    for (unsigned g = 0; g < (unsigned)GF; ++g) {
        if (tid == g) {
            float* ml = mlpart + ((size_t)(b * n_head + h0 + g) * nsplit + sp) * 2;
            ml[0] = m_st[g];
            ml[1] = l_st[g];
        }
    }
    __syncthreads();
}
#endif
#endif

/* Last-arriving split of a merge-folded decode item: out[g][:] = sum_s w[g][s] O_s / L_g. The
 * weights are computed once into smem; each thread then walks its float4 columns over the splits
 * with 8 loads in flight (a per-output loop over L2 loads serializes nsplit round trips). */
template <int D, int GF>
__device__ __noinline__ void fa_fold_tail(__nv_bfloat16* __restrict__ out,
                                             const float* __restrict__ Opart,
                                             const float* __restrict__ mlpart, size_t row0,
                                             unsigned nsplit, float* sm) {
    const unsigned tid = threadIdx.x;
    float* wts = sm;               /* [GF][nsplit] */
    float* inv = sm + GF * nsplit; /* [GF] */
    if (tid < 32u * GF) {
        const unsigned g = tid >> 5, lane = tid & 31u;
        const float2* ml = (const float2*)mlpart + (row0 + g) * nsplit;
        float M = FA_NEG_INF;
        for (unsigned s = lane; s < nsplit; s += 32u) M = fmaxf(M, __ldcg(ml + s).x);
        M = warp_max32(M);
        float L = 0.0f;
        for (unsigned s = lane; s < nsplit; s += 32u) {
            const float2 v = __ldcg(ml + s);
            const float w = FA_EXP(v.x - M);
            wts[g * nsplit + s] = w;
            L = fmaf(v.y, w, L);
        }
        L = warp_sum32(L);
        if (lane == 0) inv[g] = L > 0.0f ? 1.0f / L : 0.0f;
    }
    __syncthreads();
    for (unsigned i = tid; i < GF * (unsigned)D / 4u; i += PLOW_NV_THREADS) {
        const unsigned g = i / (D / 4u), d4 = i % (D / 4u);
        const float4* op = (const float4*)(Opart + (row0 + g) * nsplit * D) + d4;
        const float* w = wts + g * nsplit;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 8
        for (unsigned s = 0; s < nsplit; s++) {
            const float4 v = __ldcg(op + (size_t)s * (D / 4u));
            acc.x = fmaf(v.x, w[s], acc.x);
            acc.y = fmaf(v.y, w[s], acc.y);
            acc.z = fmaf(v.z, w[s], acc.z);
            acc.w = fmaf(v.w, w[s], acc.w);
        }
        const float il = inv[g];
        __nv_bfloat162* o2 = (__nv_bfloat162*)(out + (row0 + g) * D) + 2u * d4;
        o2[0] = __floats2bfloat162_rn(acc.x * il, acc.y * il);
        o2[1] = __floats2bfloat162_rn(acc.z * il, acc.w * il);
    }
}

/* hd128 GQA decode item, row-group body (GF 2..4: Veena GF3, Qwen3 GF2). The tile body pays ~6
 * block barriers per 256-row tile and streams K, then V, with nothing overlapping them: measured
 * H100 Veena ctx 1024, 20-29 us per layer at B=2..8 against a 10 us KV floor. Here D/8 lanes own
 * one row (16 B each; a warp load is two contiguous rows), K and V of U rows are issued together,
 * each lane group keeps its own online softmax for the GF heads, and the NGRP group states fold
 * once per item through smem. Sum order differs from the tile body.
 * `out` != null: no FLASH_MERGE follows. At nsplit == 1 the fold normalizes into `out`; otherwise
 * every split publishes its partial and bumps `ctr` (this (b, head-group)'s counter), and the
 * last arrival merges into `out` and re-zeroes the counter (zeroed once at load). The next
 * token's flash on this layer sits behind this packet's consumers, so the reset cannot race. */
#ifndef PLOW_NV_FA_RG
#define PLOW_NV_FA_RG 0  /* manifest `fa_rg` (PLOW_NV_FA_FOLD / E-series fa_rg_wide) */
#endif
#ifndef PLOW_NV_FA_RG_U
#define PLOW_NV_FA_RG_U 4
#endif
/* The row-group body on hd256 / hd512 too (a warp per row). */
#ifndef PLOW_NV_FA_RG_WIDE
#define PLOW_NV_FA_RG_WIDE 0
#endif
/* PLOW_NV_KV_ILV (manifest `kv_ilv`): a slot's KV rows are head-interleaved, [slot][ctx][kvh][D],
 * so one 2 MiB VMM block holds 1024 rows of all four Qwen KV heads instead of 4096 rows of one
 * (head-major [slot][kvh][ctx][D]). Only the bf16 row-group body reads it; every other decode
 * body traps. */
#ifndef PLOW_NV_KV_ILV
#define PLOW_NV_KV_ILV 0
#endif
#ifndef KV_ILV_TRAP
/* A body that addresses head-major KV rows: unreachable on a PLOW_NV_KV_ILV object. */
#define KV_ILV_TRAP() do { if (PLOW_NV_KV_ILV) __trap(); } while (0)
#endif
#if PLOW_NV_KV_ILV && (PLOW_NV_FA_RGT || PLOW_NV_FA_RGM)
#error "PLOW_NV_KV_ILV: the RGT / RGM bulk copies assume head-major rows"
#endif
#ifndef PLOW_NV_HNR_FOLD
#define PLOW_NV_HNR_FOLD 0
#endif
/* HeadNormRope folded into flash decode (manifest `hnr_fold`): the raw projections, the q/k norm
 * weights and the rope tables, resolved from the packet's descriptor (t7). */
struct FaNrf {
    const __nv_bfloat16 *qg, *kg, *vg, *gq, *gk;
    const float *cs, *sn;
    const int* pos;
    float eps;
    unsigned qk_skip, v_skip;
};
#if PLOW_NV_HNR_FOLD
template <int HD>
__device__ __forceinline__ void hnr_row(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ gamma,
                                        const float* __restrict__ cosb, const float* __restrict__ sinb,
                                        unsigned pos, float eps, unsigned skip_norm, unsigned lane);
#endif
template <int D, int GF, bool QS = false>
__device__ __forceinline__ void fa_decode_rg_item(
    float* __restrict__ Opart, float* __restrict__ mlpart, __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ kbase,
    const __nv_bfloat16* __restrict__ vbase, unsigned b, unsigned n_head, unsigned h0,
    unsigned nsplit, unsigned sp, unsigned lo, unsigned hi, unsigned kv_mask, float scale,
    float* lds, unsigned* __restrict__ ctr, unsigned rs = (unsigned)D,
    const __nv_bfloat16* qs = nullptr) {
    /* D > 256: a warp owns a row and each lane NCH 8-element chunks, 256 elements apart.
     * `rs`: elements between consecutive KV rows (D head-major, kvh * D interleaved).
     * QS: `qs` holds the item's GF query heads in smem ([GF][D], the HeadNormRope fold) instead of Q. */
    constexpr unsigned NCH = D > 256 ? D / 256 : 1;
    constexpr unsigned LPR = D / (8 * NCH), GPW = 32u / LPR, NGRP = PLOW_NV_WARPS * GPW;
    constexpr int U = D > 256 ? (PLOW_NV_FA_RG_U > 2 ? 2 : PLOW_NV_FA_RG_U) : PLOW_NV_FA_RG_U;
    constexpr int E = 8 * NCH;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned sub = lane % LPR, grp = warp * GPW + lane / LPR;
    float qf[GF][E], m[GF], l[GF], o[GF][E];
#pragma unroll
    for (int g = 0; g < GF; g++) {
#pragma unroll
        for (int c = 0; c < (int)NCH; c++) {
            const bf16v8 q8 = QS ? ld_smem8(qs + g * D + c * LPR * 8u + sub * 8u)
                                 : ld_glob8(Q + ((size_t)b * n_head + h0 + g) * D + c * LPR * 8u + sub * 8u);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                qf[g][c * 8 + i] = __bfloat162float(q8.x[i]) * FA_SCALE(scale);
                o[g][c * 8 + i] = 0.0f;
            }
        }
        m[g] = FA_NEG_INF;
        l[g] = 0.0f;
    }
    /* Block-uniform trip count: the lane reductions are full-warp shuffles. */
    for (unsigned base = lo; base < hi; base += NGRP * U) {
        const unsigned r0 = base + grp;
        const unsigned r0c = min(r0, hi - 1u);
        const unsigned b0 = plow_kv_row(r0c, kv_mask);
        const unsigned rem = (hi - 1u) - r0c;
        bf16v8 k8[U][NCH], v8[U][NCH];
#pragma unroll
        for (int u = 0; u < U; u++) {
            const unsigned rr = plow_kv_step(b0 + min(NGRP * (unsigned)u, rem), kv_mask);
#pragma unroll
            for (int c = 0; c < (int)NCH; c++) {
                const size_t off = (size_t)rr * rs + c * LPR * 8u + sub * 8u;
                k8[u][c] = ld_glob8_cs(kbase + off);
                v8[u][c] = ld_glob8_cs(vbase + off);
            }
        }
        float sc[GF][U];
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int g = 0; g < GF; g++) {
                float d = 0.0f;
#pragma unroll
                for (int c = 0; c < (int)NCH; c++)
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        d = fmaf(__bfloat162float(k8[u][c].x[i]), qf[g][c * 8 + i], d);
#pragma unroll
                for (unsigned s = LPR / 2; s > 0; s >>= 1) d += __shfl_xor_sync(0xffffffffu, d, s, 32);
                sc[g][u] = r0 + NGRP * (unsigned)u < hi ? d : FA_NEG_INF;
            }
#pragma unroll
        for (int g = 0; g < GF; g++) {
            float mx = m[g];
#pragma unroll
            for (int u = 0; u < U; u++) mx = fmaxf(mx, sc[g][u]);
            /* A group with no live row yet keeps mx = NEG_INF (finite): shift by 0 so the dead
             * rows' weights are ex2(NEG_INF) = 0, not ex2(0) = 1. */
            const float mref = mx > FA_NEG_INF ? mx : 0.0f;
            const float corr = FA_EXP(m[g] - mref);
            l[g] *= corr;
#pragma unroll
            for (int i = 0; i < E; i++) o[g][i] *= corr;
#pragma unroll
            for (int u = 0; u < U; u++) {
                const float p = FA_EXP(sc[g][u] - mref);
                l[g] += p;
#pragma unroll
                for (int c = 0; c < (int)NCH; c++)
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        o[g][c * 8 + i] = fmaf(p, __bfloat162float(v8[u][c].x[i]), o[g][c * 8 + i]);
            }
            m[g] = mx;
        }
    }
    float* go = lds;              /* [NGRP][D] */
    float* gm = lds + NGRP * D;   /* [NGRP] */
    float* gl = gm + NGRP;        /* [NGRP] */
#pragma unroll
    for (int g = 0; g < GF; g++) {
        __syncthreads(); /* the previous head's (or item's) fold has read go/gm/gl */
#pragma unroll
        for (int c = 0; c < (int)NCH; c++)
#pragma unroll
            for (int i = 0; i < 8; i++) go[grp * D + c * LPR * 8u + sub * 8u + i] = o[g][c * 8 + i];
        if (sub == 0) { gm[grp] = m[g]; gl[grp] = l[g]; }
        __syncthreads();
        const size_t row = (size_t)b * n_head + h0 + g;
        for (unsigned d = tid; d < (unsigned)D; d += PLOW_NV_THREADS) {
            float M = FA_NEG_INF;
#pragma unroll
            for (unsigned j = 0; j < NGRP; j++) M = fmaxf(M, gm[j]);
            float acc = 0.0f, L = 0.0f;
#pragma unroll
            for (unsigned j = 0; j < NGRP; j++) {
                const float w = FA_EXP(gm[j] - M);
                acc = fmaf(go[j * D + d], w, acc);
                L = fmaf(gl[j], w, L);
            }
            if (out && nsplit == 1) {
                out[row * D + d] = __float2bfloat16(L > 0.0f ? acc / L : 0.0f);
            } else {
                Opart[(row * nsplit + sp) * D + d] = acc;
                if (d == 0) {
                    mlpart[(row * nsplit + sp) * 2] = M;
                    mlpart[(row * nsplit + sp) * 2 + 1] = L;
                }
            }
        }
    }
    if (!out || nsplit == 1) return;
    /* The interpreter's own signal pattern: the barrier publishes the block's partial stores to
     * thread 0, whose device fence then releases them ahead of the bump (and acquires after). */
    __syncthreads();
    unsigned* arrived = (unsigned*)gl;
    if (tid == 0) {
        __threadfence();
        arrived[0] = atomicAdd(ctr, 1u);
        __threadfence();
    }
    __syncthreads();
    if (arrived[0] != nsplit - 1u) return;
    const size_t row0 = (size_t)b * n_head + h0;
    if constexpr (D >= 256) {
        fa_fold_tail<D, GF>(out, Opart, mlpart, row0, nsplit, go);
    } else {
        /* Every (m, l) once into smem, all in flight together: a per-thread loop over L2 loads
         * here serializes nsplit round trips and cost the B=1 step more than the FLASH_MERGE it
         * replaces. */
        float2* mls = (float2*)go; /* [GF][nsplit] */
        for (unsigned i = tid; i < GF * nsplit; i += PLOW_NV_THREADS)
            mls[i] = __ldcg((const float2*)mlpart + row0 * nsplit + i);
        __syncthreads();
        for (unsigned i = tid; i < GF * (unsigned)D; i += PLOW_NV_THREADS) {
            const unsigned g = i / D, d = i % D;
            const float2* m2 = mls + g * nsplit;
            float M = FA_NEG_INF;
            for (unsigned s = 0; s < nsplit; s++) M = fmaxf(M, m2[s].x);
            const float* op = Opart + (row0 + g) * nsplit * D + d;
            float acc = 0.0f, L = 0.0f;
#pragma unroll 4
            for (unsigned s = 0; s < nsplit; s++) {
                const float w = FA_EXP(m2[s].x - M);
                acc = fmaf(__ldcg(op + (size_t)s * D), w, acc);
                L = fmaf(m2[s].y, w, L);
            }
            out[(row0 + g) * D + d] = __float2bfloat16(L > 0.0f ? acc / L : 0.0f);
        }
    }
    if (tid == 0) atomicExch(ctr, 0u);
}



/* FP8-KV row-group decode item (PLOW_NV_FA_RG8: 1 = hd512, 2 = hd256 and hd512). The default FP8 body
 * scores a 256-row tile one row per THREAD (uncoalesced), then walks the tile's rows serially per
 * thread in PV, with ~6 block barriers per tile: hd512 GF4 measured 8-12% of the KV roofline at
 * every nsplit. Here fa_decode_rg_item's lane map reads raw e4m3: a warp owns a row (32 lanes x 8 B
 * per 256-element chunk, coalesced), K and V of U rows are issued together, each warp keeps its own
 * online softmax and the warps fold once per item. Numerics as the default body: fp32 dot of the
 * exactly widened K row with bf16 Q, the row's k scale after the dot, the v scale on the fp32
 * weight (numerator only). Rows past `hi` are never loaded (the row index clamps to hi - 1, then
 * the ring mask). Output: Opart / mlpart partials for FLASH_MERGE, as fa_decode_rg_item with
 * out == null. Sum order differs from the default body. */
#ifndef PLOW_NV_FA_RG8
#define PLOW_NV_FA_RG8 0
#endif
/* Rows each warp has in flight: hd512 (U) and hd256 (U256). Measured H100, G26 shapes: hd512 U4, hd256 U8. */
#ifndef PLOW_NV_FA_RG8_U
#define PLOW_NV_FA_RG8_U 4
#endif
#ifndef PLOW_NV_FA_RG8_U256
#define PLOW_NV_FA_RG8_U256 8
#endif
/* Staged rows (PLOW_NV_FA_RG8S): the register body has U rows per warp in flight and nothing
 * while it computes. Here each warp streams the SAME rows through a private smem ring of
 * PLOW_NV_FA_RG8S_STAGES iterations with cp.async, so NSTG-1 iterations are in flight during the
 * dot products. Lane map, row clamp, online softmax and fold are the register body's: the
 * partials are bit-identical. Rows past `hi` are never copied (the clamp copies row hi - 1). */
#ifndef PLOW_NV_FA_RG8S
#define PLOW_NV_FA_RG8S 0
#endif
#ifndef PLOW_NV_FA_RG8S_STAGES
#define PLOW_NV_FA_RG8S_STAGES 2
#endif
#define FA_RG8_U(D) ((D) == 256 ? PLOW_NV_FA_RG8_U256 : PLOW_NV_FA_RG8_U)
/* One warp's stage: U rows of K, U of V (2 * U * D bytes). Row scales are uniform across the warp
 * and read directly through L1 cache, avoiding SMEM overhead that exceeds 64 KiB.
 * The fold scratch reuses the ring buffer after the streaming loop finishes. */
#define FA_RG8S_WST(D) (2u * (unsigned)FA_RG8_U(D) * (D))
#define FA_RG8S_RING_OFF(D) 0u
#define FA_RG8S_SMEM_FLOATS(D) \
    (PLOW_NV_FA_RG8S ? (PLOW_NV_WARPS * ((D) + 2u) > (PLOW_NV_WARPS * PLOW_NV_FA_RG8S_STAGES * FA_RG8S_WST(D) / 4u) ? \
                        PLOW_NV_WARPS * ((D) + 2u) : (PLOW_NV_WARPS * PLOW_NV_FA_RG8S_STAGES * FA_RG8S_WST(D) / 4u)) : 0u)
__device__ __forceinline__ void fa_rg8s_cp16(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void fa_rg8s_cp4(unsigned dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src) : "memory");
}
template <int N> __device__ __forceinline__ void fa_rg8s_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
template <int D, int GF>
__device__ __forceinline__ void fa_decode_rg8_item(
    float* __restrict__ Opart, float* __restrict__ mlpart, const __nv_bfloat16* __restrict__ Q,
    const unsigned char* __restrict__ kb8, const unsigned char* __restrict__ vb8,
    const float* __restrict__ ksc, const float* __restrict__ vsc, unsigned b, unsigned kv_slot,
    unsigned n_head, unsigned h0, unsigned nsplit, unsigned sp, unsigned lo, unsigned hi,
    unsigned kv_mask, float scale, float* lds) {
    static_assert(D == 256 || D == 512, "FP8 row-group decode: hd256 / hd512");
    constexpr unsigned NCH = D / 256, NGRP = PLOW_NV_WARPS;
    constexpr int U = FA_RG8_U(D), E = 8 * NCH;
    const unsigned tid = threadIdx.x, lane = tid & 31u, grp = tid >> 5;
#if PLOW_NV_FA_RG8S
    constexpr unsigned NSTG = PLOW_NV_FA_RG8S_STAGES, KB = (unsigned)U * D, WST = FA_RG8S_WST(D);
    static_assert(NSTG >= 2 && NSTG <= 8 && KB % 512u == 0 && 2u * U <= 32u, "RG8S stage shape");
    const unsigned char* const wring = (const unsigned char*)lds + grp * NSTG * WST;
    const unsigned wring_s = (unsigned)__cvta_generic_to_shared(wring);
    const unsigned nit = hi > lo ? (hi - lo + NGRP * U - 1u) / (NGRP * U) : 0u;
    /* Cyclic start offset per (kv_slot, head-group) spreads 256 KiB power-of-2 ring strides across
     * HBM/L2 partitions while keeping identical sum order between plain decode and span verify. */
    const unsigned it0 = (nit > 1u) ? ((kv_slot * (n_head / (unsigned)GF) + (h0 / (unsigned)GF)) % nit) : 0u;
    /* One commit group per iteration (empty past the last), so wait_group<NSTG-1> retires `step`. */
    auto issue = [&](unsigned step) {
        if (step < nit) {
            const unsigned it = (step + it0 >= nit) ? (step + it0 - nit) : (step + it0);
            const unsigned dst = wring_s + (step % NSTG) * WST, r0 = lo + it * (NGRP * U) + grp;
            const unsigned r0c = min(r0, hi - 1u);
            const unsigned b0 = plow_kv_row(r0c, kv_mask);
            const unsigned rem = (hi - 1u) - r0c;
#pragma unroll
            for (unsigned i = 0; i < 2u * KB / 512u; i++) {
                const unsigned q = (i * 32u + lane) % (KB / 16u), u = q / (D / 16u), col = q % (D / 16u);
                const unsigned r = plow_kv_step(b0 + min(NGRP * u, rem), kv_mask);
                fa_rg8s_cp16(dst + (i * 512u >= KB ? KB : 0u) + u * D + col * 16u,
                             (i * 512u >= KB ? vb8 : kb8) + (size_t)r * D + col * 16u);
            }
        }
        fa_cp_commit();
    };
    /* Ahead of the Q loads: the first stages' latency overlaps them. */
#pragma unroll
    for (unsigned j = 0; j + 1u < NSTG; j++) issue(j);
#endif
    float qf[GF][E], m[GF], l[GF], o[GF][E];
#pragma unroll
    for (int g = 0; g < GF; g++) {
#pragma unroll
        for (int c = 0; c < (int)NCH; c++) {
            const bf16v8 q8 = ld_glob8(Q + ((size_t)b * n_head + h0 + g) * D + c * 256u + lane * 8u);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                qf[g][c * 8 + i] = __bfloat162float(q8.x[i]) * FA_SCALE(scale);
                o[g][c * 8 + i] = 0.0f;
            }
        }
        m[g] = FA_NEG_INF;
        l[g] = 0.0f;
    }
    /* Block-uniform trip count: the score reductions are full-warp shuffles. */
#if PLOW_NV_FA_RG8S
    for (unsigned step = 0; step < nit; step++) {
        const unsigned it = (step + it0 >= nit) ? (step + it0 - nit) : (step + it0);
        const unsigned base = lo + it * (NGRP * U);
        const unsigned r0 = base + grp;
        float ks[U], vs[U];
        __syncwarp(); /* every lane has read the stage the next issue overwrites */
        issue(step + NSTG - 1u);
        const unsigned r0c = min(r0, hi - 1u);
        const unsigned b0 = plow_kv_row(r0c, kv_mask);
        const unsigned rem = (hi - 1u) - r0c;
#pragma unroll
        for (int u = 0; u < U; u++) {
            const unsigned r = plow_kv_step(b0 + min(NGRP * (unsigned)u, rem), kv_mask);
            ks[u] = ksc[r];
            vs[u] = vsc[r];
        }
        fa_rg8s_wait<NSTG - 1>();
        __syncwarp(); /* cross-lane visibility of cp.async writes before K/V smem reads */
        const unsigned char* const st = wring + (step % NSTG) * WST;
#else
    for (unsigned base = lo; base < hi; base += NGRP * U) {
        const unsigned r0 = base + grp;
        const unsigned r0c = min(r0, hi - 1u);
        const unsigned b0 = plow_kv_row(r0c, kv_mask);
        const unsigned rem = (hi - 1u) - r0c;
        float ks[U], vs[U];
        uint2 k8[U][NCH], v8[U][NCH];
#pragma unroll
        for (int u = 0; u < U; u++) {
            const unsigned r = plow_kv_step(b0 + min(NGRP * (unsigned)u, rem), kv_mask);
#pragma unroll
            for (int c = 0; c < (int)NCH; c++) {
                const size_t off = (size_t)r * D + c * 256u + lane * 8u;
                k8[u][c] = *(const uint2*)(kb8 + off);
                v8[u][c] = *(const uint2*)(vb8 + off);
            }
            ks[u] = ksc[r];
            vs[u] = vsc[r];
        }
#endif
        float sc[GF][U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            float kf[E];
#pragma unroll
            for (int c = 0; c < (int)NCH; c++) {
#if PLOW_NV_FA_RG8S
                fp8w2_to_f32(*(const uint2*)(st + (unsigned)u * D + (unsigned)c * 256u + lane * 8u),
                             kf + c * 8);
#else
                fp8w2_to_f32(k8[u][c], kf + c * 8);
#endif
            }
            if constexpr (GF == 2) {
                float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
                for (int i = 0; i < E; i++) {
                    d0 = fmaf(kf[i], qf[0][i], d0);
                    d1 = fmaf(kf[i], qf[1][i], d1);
                }
#pragma unroll
                for (unsigned sh = 16; sh > 0; sh >>= 1) {
                    d0 += __shfl_xor_sync(0xffffffffu, d0, sh, 32);
                    d1 += __shfl_xor_sync(0xffffffffu, d1, sh, 32);
                }
                const bool valid = r0 + NGRP * (unsigned)u < hi;
                sc[0][u] = valid ? d0 * ks[u] : FA_NEG_INF;
                sc[1][u] = valid ? d1 * ks[u] : FA_NEG_INF;
            } else {
                const bool valid = r0 + NGRP * (unsigned)u < hi;
#pragma unroll
                for (int g = 0; g < GF; g++) {
                    float d = 0.0f;
#pragma unroll
                    for (int i = 0; i < E; i++) d = fmaf(kf[i], qf[g][i], d);
#pragma unroll
                    for (unsigned sh = 16; sh > 0; sh >>= 1) d += __shfl_xor_sync(0xffffffffu, d, sh, 32);
                    sc[g][u] = valid ? d * ks[u] : FA_NEG_INF;
                }
            }
        }
#pragma unroll
        for (int g = 0; g < GF; g++) {
            float mx = m[g];
#pragma unroll
            for (int u = 0; u < U; u++) mx = fmaxf(mx, sc[g][u]);
            /* No live row yet: shift by 0 so dead rows weigh ex2(NEG_INF) = 0. */
            const float mref = mx > FA_NEG_INF ? mx : 0.0f;
            const float corr = FA_EXP(m[g] - mref);
            l[g] *= corr;
            if (corr != 1.0f) {
#pragma unroll
                for (int i = 0; i < E; i++) o[g][i] *= corr;
            }
            m[g] = mx;
#pragma unroll
            for (int u = 0; u < U; u++) {
                const float p = FA_EXP(sc[g][u] - mref);
                l[g] += p;
                sc[g][u] = p * vs[u];
            }
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            float vf[E];
#pragma unroll
            for (int c = 0; c < (int)NCH; c++) {
#if PLOW_NV_FA_RG8S
                fp8w2_to_f32(*(const uint2*)(st + KB + (unsigned)u * D + (unsigned)c * 256u + lane * 8u),
                             vf + c * 8);
#else
                fp8w2_to_f32(v8[u][c], vf + c * 8);
#endif
            }
            if constexpr (GF == 2) {
                const float w0 = sc[0][u], w1 = sc[1][u];
#pragma unroll
                for (int i = 0; i < E; i++) {
                    o[0][i] = fmaf(w0, vf[i], o[0][i]);
                    o[1][i] = fmaf(w1, vf[i], o[1][i]);
                }
            } else {
#pragma unroll
                for (int g = 0; g < GF; g++) {
                    const float wg = sc[g][u];
#pragma unroll
                    for (int i = 0; i < E; i++) o[g][i] = fmaf(wg, vf[i], o[g][i]);
                }
            }
        }
    }
#if PLOW_NV_FA_RG8S
    __syncthreads(); /* all warps finish streaming before lds is reused as fold scratch */
#endif
    float* go = lds;              /* [NGRP][D] */
    float* gm = lds + NGRP * D;   /* [NGRP] */
    float* gl = gm + NGRP;        /* [NGRP] */
#pragma unroll
    for (int g = 0; g < GF; g++) {
        __syncthreads(); /* the previous head's (or item's) fold has read go/gm/gl */
#pragma unroll
        for (int c = 0; c < (int)NCH; c++)
#pragma unroll
            for (int i = 0; i < 8; i++) go[grp * D + c * 256u + lane * 8u + i] = o[g][c * 8 + i];
        if (lane == 0) { gm[grp] = m[g]; gl[grp] = l[g]; }
        __syncthreads();
        const size_t row = (size_t)b * n_head + h0 + g;
        for (unsigned d = tid; d < (unsigned)D; d += PLOW_NV_THREADS) {
            float M = FA_NEG_INF;
#pragma unroll
            for (unsigned j = 0; j < NGRP; j++) M = fmaxf(M, gm[j]);
            float acc = 0.0f, L = 0.0f;
#pragma unroll
            for (unsigned j = 0; j < NGRP; j++) {
                const float w = FA_EXP(gm[j] - M);
                acc = fmaf(go[j * D + d], w, acc);
                L = fmaf(gl[j], w, L);
            }
            Opart[(row * nsplit + sp) * D + d] = acc;
            if (d == 0) {
                mlpart[(row * nsplit + sp) * 2] = M;
                mlpart[(row * nsplit + sp) * 2 + 1] = L;
            }
        }
    }
}

/* Coalesced FP8-KV row-group decode for hd128: 16 lanes x 8 B = 128 B (one full cache line) per
 * KV row, 16 half-warps per 256-thread block, U=4 rows in flight per half-warp (64 rows/iter). */
template <int GF>
__device__ __forceinline__ void fa_decode_rg8_hd128_item(
    float* __restrict__ Opart, float* __restrict__ mlpart, __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ kb8,
    const unsigned char* __restrict__ vb8, const float* __restrict__ ksc,
    const float* __restrict__ vsc, unsigned b, unsigned n_head, unsigned h0, unsigned nsplit,
    unsigned sp, unsigned lo, unsigned hi, unsigned kv_mask, float scale, float* lds,
    unsigned* __restrict__ ctr = nullptr) {
    constexpr unsigned D = 128u, NGRP = PLOW_NV_THREADS / 16u;
    constexpr int U = 4;
    const unsigned tid = threadIdx.x, lane16 = tid & 15u, grp = tid >> 4;
    float qf[GF][8], m[GF], l[GF], o[GF][8];
#pragma unroll
    for (int g = 0; g < GF; g++) {
        const bf16v8 q8 = ld_glob8(Q + ((size_t)b * n_head + h0 + g) * D + lane16 * 8u);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            qf[g][i] = __bfloat162float(q8.x[i]) * FA_SCALE(scale);
            o[g][i] = 0.0f;
        }
        m[g] = FA_NEG_INF;
        l[g] = 0.0f;
    }
    for (unsigned base = lo; base < hi; base += NGRP * U) {
        const unsigned r0 = base + grp;
        const unsigned r0c = min(r0, hi - 1u);
        const unsigned b0 = plow_kv_row(r0c, kv_mask);
        const unsigned rem = (hi - 1u) - r0c;
        uint2 k8[U], v8[U];
        float ks[U], vs[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            const unsigned r = plow_kv_step(b0 + min(NGRP * (unsigned)u, rem), kv_mask);
            const size_t off = (size_t)r * D + lane16 * 8u;
            k8[u] = *(const uint2*)(kb8 + off);
            v8[u] = *(const uint2*)(vb8 + off);
            ks[u] = ksc[r];
            vs[u] = vsc[r];
        }
        float sc[GF][U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            float kf[8];
            fp8w2_to_f32(k8[u], kf);
            const bool valid = r0 + NGRP * (unsigned)u < hi;
            if constexpr (GF == 2) {
                float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    d0 = fmaf(kf[i], qf[0][i], d0);
                    d1 = fmaf(kf[i], qf[1][i], d1);
                }
#pragma unroll
                for (unsigned sh = 8; sh > 0; sh >>= 1) {
                    d0 += __shfl_xor_sync(0xffffffffu, d0, sh, 16);
                    d1 += __shfl_xor_sync(0xffffffffu, d1, sh, 16);
                }
                sc[0][u] = valid ? d0 * ks[u] : FA_NEG_INF;
                sc[1][u] = valid ? d1 * ks[u] : FA_NEG_INF;
            } else {
#pragma unroll
                for (int g = 0; g < GF; g++) {
                    float d = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; i++) d = fmaf(kf[i], qf[g][i], d);
#pragma unroll
                    for (unsigned sh = 8; sh > 0; sh >>= 1)
                        d += __shfl_xor_sync(0xffffffffu, d, sh, 16);
                    sc[g][u] = valid ? d * ks[u] : FA_NEG_INF;
                }
            }
        }
#pragma unroll
        for (int g = 0; g < GF; g++) {
            float mx = m[g];
#pragma unroll
            for (int u = 0; u < U; u++) mx = fmaxf(mx, sc[g][u]);
            const float mref = mx > FA_NEG_INF ? mx : 0.0f;
            const float corr = FA_EXP(m[g] - mref);
            l[g] *= corr;
            if (corr != 1.0f) {
#pragma unroll
                for (int i = 0; i < 8; i++) o[g][i] *= corr;
            }
            m[g] = mx;
#pragma unroll
            for (int u = 0; u < U; u++) {
                const float p = FA_EXP(sc[g][u] - mref);
                l[g] += p;
                sc[g][u] = p * vs[u];
            }
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            float vf[8];
            fp8w2_to_f32(v8[u], vf);
            if constexpr (GF == 2) {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    o[0][i] = fmaf(sc[0][u], vf[i], o[0][i]);
                    o[1][i] = fmaf(sc[1][u], vf[i], o[1][i]);
                }
            } else {
#pragma unroll
                for (int g = 0; g < GF; g++)
#pragma unroll
                    for (int i = 0; i < 8; i++) o[g][i] = fmaf(sc[g][u], vf[i], o[g][i]);
            }
        }
    }
    float* go = lds;              /* [NGRP][D] */
    float* gm = lds + NGRP * D;   /* [NGRP] */
    float* gl = gm + NGRP;        /* [NGRP] */
#pragma unroll
    for (int g = 0; g < GF; g++) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) go[grp * D + lane16 * 8u + i] = o[g][i];
        if (lane16 == 0) { gm[grp] = m[g]; gl[grp] = l[g]; }
        __syncthreads();
        const size_t row = (size_t)b * n_head + h0 + g;
        if (tid < D) {
            float M = FA_NEG_INF;
#pragma unroll
            for (unsigned j = 0; j < NGRP; j++) M = fmaxf(M, gm[j]);
            const float mref = M > FA_NEG_INF ? M : 0.0f;
            float acc = 0.0f, L = 0.0f;
#pragma unroll
            for (unsigned j = 0; j < NGRP; j++) {
                const float w = FA_EXP(gm[j] - mref);
                acc = fmaf(go[j * D + tid], w, acc);
                L = fmaf(gl[j], w, L);
            }
            if (out && nsplit == 1u) {
                out[row * D + tid] = __float2bfloat16(L > 0.0f ? acc / L : 0.0f);
            } else {
                Opart[(row * nsplit + sp) * D + tid] = acc;
                if (tid == 0) {
                    mlpart[(row * nsplit + sp) * 2] = M;
                    mlpart[(row * nsplit + sp) * 2 + 1] = L;
                }
            }
        }
    }
    if (!out || nsplit == 1u) return;
    __syncthreads();
    unsigned* arrived = (unsigned*)gl;
    if (tid == 0) {
        __threadfence();
        arrived[0] = atomicAdd(ctr, 1u);
        __threadfence();
    }
    __syncthreads();
    if (arrived[0] != nsplit - 1u) return;
    const size_t row0 = (size_t)b * n_head + h0;
    float2* mls = (float2*)go; /* [GF][nsplit] */
    for (unsigned i = tid; i < GF * nsplit; i += PLOW_NV_THREADS)
        mls[i] = __ldcg((const float2*)mlpart + row0 * nsplit + i);
    __syncthreads();
    for (unsigned i = tid; i < GF * (unsigned)D; i += PLOW_NV_THREADS) {
        const unsigned g = i / D, d = i % D;
        const float2* m2 = mls + g * nsplit;
        float M = FA_NEG_INF;
        for (unsigned s = 0; s < nsplit; s++) M = fmaxf(M, m2[s].x);
        const float mref = M > FA_NEG_INF ? M : 0.0f;
        const float* op = Opart + (row0 + g) * nsplit * D + d;
        float acc = 0.0f, L = 0.0f;
#pragma unroll 4
        for (unsigned s = 0; s < nsplit; s++) {
            const float w = FA_EXP(m2[s].x - mref);
            acc = fmaf(__ldcg(op + (size_t)s * D), w, acc);
            L = fmaf(m2[s].y, w, L);
        }
        out[(row0 + g) * D + d] = __float2bfloat16(L > 0.0f ? acc / L : 0.0f);
    }
    if (tid == 0) atomicExch(ctr, 0u);
}

/* Streamed row-group decode (PLOW_DECODE_LIGHT_FLASH): fa_decode_rg_item's lane map, U-row
 * online softmax and group fold, bit for bit, with K/V (and each item's q rows) fed through a smem
 * ring by one producer warp. The register body holds ~32 KiB in flight per SM and drains at every
 * item boundary; here the producer streams the block's whole item sequence ahead (NST stages of
 * FA_ST_TR K rows + FA_ST_TR V rows + the item's GF q rows), so short items are not latency-bound.
 * Needs nsplit 1, no window, no ring wrap, and a merge-folded output. Block = FA_ST_THREADS. */
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
#ifndef PLOW_NV_FA_ST_STAGES
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
#define PLOW_NV_FA_ST_STAGES 2 /* 4 stages at hd 128 = 140 KiB > GB202's 99 KiB opt-in */
#else
#define PLOW_NV_FA_ST_STAGES 4
#endif
#endif
#define FA_ST_TR (16u * (unsigned)PLOW_NV_FA_RG_U)
#define FA_ST_THREADS (PLOW_NV_THREADS + 32u)
#define FA_ST_Q_OFF(D) (2u * FA_ST_TR * (unsigned)(D) * 2u)
#define FA_ST_STAGE_BYTES(D) (FA_ST_Q_OFF(D) + 4u * (unsigned)(D) * 2u) /* q slot: GF <= 4 rows */
#define FA_ST_FOLD_OFF(D) ((unsigned)PLOW_NV_FA_ST_STAGES * FA_ST_STAGE_BYTES(D))
#define FA_ST_BAR_OFF(D) (FA_ST_FOLD_OFF(D) + (16u * (unsigned)(D) + 32u) * 4u)
#define FA_ST_SMEM_BYTES(D) (FA_ST_BAR_OFF(D) + 16u * (unsigned)PLOW_NV_FA_ST_STAGES)

__device__ __forceinline__ void fa_st_wait(unsigned bar, unsigned parity) {
    asm volatile("{\n\t.reg .pred P%=;\n"
                 "LAB%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 P%=, [%0], %1;\n"
                 "\t@!P%= bra LAB%=;\n\t}\n" ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void fa_st_bulk(unsigned dst, const void* src, unsigned bytes, unsigned bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

/* The layer's HeadNormRope folded in (skip_norm, no gamma, half-split rope, hd128, n_batch_kv
 * rows): the producer ropes the item's q rows into the ring and the new k row into the cache, and
 * copies the new v row, before it streams the item. Same fp32 expressions as d_headnorm_rope.
 * `pos` null = no fold (the q rows are bulk-copied from Q). Row r of q / k / v is at
 * `x + r * x_row + head * 128`; the new rows land at cache row pos[b]. */
struct FaStHnr {
    const __nv_bfloat16 *qx, *kx, *vx;
    unsigned q_row, k_row, v_row;
    const float *cosb, *sinb;
    const int* pos;
};

template <int D, int GF>
__device__ void d_flash_decode_stream(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ Q,
                                      __nv_bfloat16* __restrict__ K, __nv_bfloat16* __restrict__ V,
                                      const int* __restrict__ kv_len,
                                      const int* __restrict__ decode_slot, unsigned n_batch,
                                      unsigned n_head, unsigned n_kv_head, unsigned kv_stride,
                                      float scale, unsigned slice, unsigned nblk,
                                      unsigned char* smem, FaStHnr hnr = {}) {
    KV_ILV_TRAP();
    constexpr unsigned LPR = D / 8, GPW = 32u / LPR, NGRP = PLOW_NV_WARPS * GPW;
    constexpr int U = PLOW_NV_FA_RG_U;
    constexpr unsigned NST = PLOW_NV_FA_ST_STAGES, TR = FA_ST_TR;
    static_assert(D == 128 && NGRP == 16 && NGRP * U == TR && GF <= 4, "streamed decode: hd128 row groups");
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned gqa = n_head / n_kv_head, n_grp = n_head / GF, n_work = n_batch * n_grp;
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned full = sbase + FA_ST_BAR_OFF(D), empty = full + 8u * NST;
    if (tid == 0) {
#pragma unroll
        for (unsigned s = 0; s < NST; s++) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(full + 8u * s));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(empty + 8u * s), "r"(PLOW_NV_WARPS));
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    if (warp == PLOW_NV_WARPS) {
        /* chunk = 8 elements; lane l ropes chunk l of heads (0,1), then of (2, new k), then v */
        const unsigned sub = lane & 15u;
        unsigned t = 0;
        for (unsigned w = slice; w < n_work; w += nblk) {
            const unsigned b = w / n_grp, h0 = (w % n_grp) * GF, hkv = h0 / gqa;
            const size_t slot = decode_slot ? (size_t)decode_slot[b] : (size_t)b;
            const unsigned len = (unsigned)kv_len[b];
            const size_t kv0 = (slot * n_kv_head + hkv) * (size_t)kv_stride * D;
            bf16v8 q8[2];
            if (hnr.pos) {
                if (GF > 3) __trap();
                const unsigned p = (unsigned)hnr.pos[b];
                const unsigned j = (lane & 7u) * 8u;
                const float4 c0 = *(const float4*)(hnr.cosb + (size_t)p * 64u + j);
                const float4 c1 = *(const float4*)(hnr.cosb + (size_t)p * 64u + j + 4u);
                const float4 s0 = *(const float4*)(hnr.sinb + (size_t)p * 64u + j);
                const float4 s1 = *(const float4*)(hnr.sinb + (size_t)p * 64u + j + 4u);
                const float c[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
                const float sn[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
                const __nv_bfloat16* qrow = hnr.qx + (size_t)b * hnr.q_row + h0 * D;
                const bf16v8 x0 = ld_glob8(qrow + lane * 8u); /* heads h0, h0+1 */
                const bf16v8 x1 = lane < 16u ? ld_glob8(qrow + 2u * D + sub * 8u)
                                             : ld_glob8(hnr.kx + (size_t)b * hnr.k_row + hkv * D + sub * 8u);
                const bf16v8 xv = ld_glob8(hnr.vx + (size_t)b * hnr.v_row + hkv * D + (lane & 15u) * 8u);
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    const bf16v8& x = r ? x1 : x0;
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        const float v = __bfloat162float(x.x[i]);
                        const float partner = __shfl_xor_sync(0xffffffffu, v, 8, 32);
                        q8[r].x[i] = __float2bfloat16(sub < 8u ? (v * c[i] - partner * sn[i])
                                                               : (v * c[i] + partner * sn[i]));
                    }
                }
                /* new cache rows at pos[b]: k from lanes 16-31 of round 1, v copied by 0-15 */
                __nv_bfloat16* dst = lane < 16u ? V : K;
                *(uint4*)(dst + kv0 + (size_t)p * D + sub * 8u) = lane < 16u ? *(const uint4*)&xv : *(const uint4*)&q8[1];
                asm volatile("fence.proxy.async.global;\n" ::: "memory");
            }
            for (unsigned r0 = 0; r0 < len; r0 += TR, t++) {
                const unsigned s = t % NST;
                if (t >= NST) fa_st_wait(empty + 8u * s, ((t / NST) - 1u) & 1u);
                const unsigned dst = sbase + s * FA_ST_STAGE_BYTES(D);
                const unsigned qbytes = r0 == 0 && !hnr.pos ? GF * (unsigned)D * 2u : 0u;
                if (r0 == 0 && hnr.pos) {
                    __nv_bfloat16* qs = (__nv_bfloat16*)(smem + s * FA_ST_STAGE_BYTES(D) + FA_ST_Q_OFF(D));
                    *(uint4*)(qs + lane * 8u) = *(const uint4*)&q8[0];
                    if (GF > 2 && lane < 16u) *(uint4*)(qs + 2u * D + sub * 8u) = *(const uint4*)&q8[1];
                }
                __syncwarp();
                if (lane == 0) {
                    const unsigned bytes = min(TR, len - r0) * (unsigned)D * 2u;
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                                 ::"r"(full + 8u * s), "r"(2u * bytes + qbytes) : "memory");
                    fa_st_bulk(dst, K + kv0 + (size_t)r0 * D, bytes, full + 8u * s);
                    fa_st_bulk(dst + TR * D * 2u, V + kv0 + (size_t)r0 * D, bytes, full + 8u * s);
                    if (qbytes)
                        fa_st_bulk(dst + FA_ST_Q_OFF(D), Q + ((size_t)b * n_head + h0) * D, qbytes, full + 8u * s);
                }
            }
        }
        return;
    }
    const unsigned sub = lane % LPR, grp = warp * GPW + lane / LPR;
    float* go = (float*)(smem + FA_ST_FOLD_OFF(D)); /* [NGRP][D] */
    float* gm = go + NGRP * D;
    float* gl = gm + NGRP;
    unsigned t = 0;
    for (unsigned w = slice; w < n_work; w += nblk) {
        const unsigned b = w / n_grp, h0 = (w % n_grp) * GF;
        const unsigned hi = (unsigned)kv_len[b];
        float qf[GF][8], m[GF], l[GF], o[GF][8];
        if (hi) fa_st_wait(full + 8u * (t % NST), (t / NST) & 1u);
        const __nv_bfloat16* qs = (const __nv_bfloat16*)(smem + (t % NST) * FA_ST_STAGE_BYTES(D) + FA_ST_Q_OFF(D));
#pragma unroll
        for (int g = 0; g < GF; g++) {
            const bf16v8 q8 = hi ? ld_smem8(qs + g * D + sub * 8u) : bf16v8{};
#pragma unroll
            for (int i = 0; i < 8; i++) {
                qf[g][i] = __bfloat162float(q8.x[i]) * FA_SCALE(scale);
                o[g][i] = 0.0f;
            }
            m[g] = FA_NEG_INF;
            l[g] = 0.0f;
        }
        for (unsigned base = 0; base < hi; base += TR, t++) {
            const unsigned s = t % NST;
            fa_st_wait(full + 8u * s, (t / NST) & 1u);
            const __nv_bfloat16* kt = (const __nv_bfloat16*)(smem + s * FA_ST_STAGE_BYTES(D));
            const __nv_bfloat16* vt = kt + TR * D;
            const unsigned r0 = base + grp;
            bf16v8 k8[U], v8[U];
#pragma unroll
            for (int u = 0; u < U; u++) {
                const unsigned r = min(r0 + NGRP * (unsigned)u, hi - 1u) - base;
                k8[u] = ld_smem8(kt + r * D + sub * 8u);
                v8[u] = ld_smem8(vt + r * D + sub * 8u);
            }
            __syncwarp();
            if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(empty + 8u * s) : "memory");
            float sc[GF][U];
#pragma unroll
            for (int u = 0; u < U; u++)
#pragma unroll
                for (int g = 0; g < GF; g++) {
                    float d = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; i++) d = fmaf(__bfloat162float(k8[u].x[i]), qf[g][i], d);
#pragma unroll
                    for (unsigned sh = LPR / 2; sh > 0; sh >>= 1) d += __shfl_xor_sync(0xffffffffu, d, sh, 32);
                    sc[g][u] = r0 + NGRP * (unsigned)u < hi ? d : FA_NEG_INF;
                }
#pragma unroll
            for (int g = 0; g < GF; g++) {
                float mx = m[g];
#pragma unroll
                for (int u = 0; u < U; u++) mx = fmaxf(mx, sc[g][u]);
                const float mref = mx > FA_NEG_INF ? mx : 0.0f;
                const float corr = FA_EXP(m[g] - mref);
                l[g] *= corr;
#pragma unroll
                for (int i = 0; i < 8; i++) o[g][i] *= corr;
#pragma unroll
                for (int u = 0; u < U; u++) {
                    const float p = FA_EXP(sc[g][u] - mref);
                    l[g] += p;
#pragma unroll
                    for (int i = 0; i < 8; i++) o[g][i] = fmaf(p, __bfloat162float(v8[u].x[i]), o[g][i]);
                }
                m[g] = mx;
            }
        }
#pragma unroll
        for (int g = 0; g < GF; g++) {
            asm volatile("bar.sync 1, %0;\n" ::"r"(PLOW_NV_THREADS) : "memory");
#pragma unroll
            for (int i = 0; i < 8; i++) go[grp * D + sub * 8u + i] = o[g][i];
            if (sub == 0) { gm[grp] = m[g]; gl[grp] = l[g]; }
            asm volatile("bar.sync 1, %0;\n" ::"r"(PLOW_NV_THREADS) : "memory");
            const size_t row = (size_t)b * n_head + h0 + g;
            for (unsigned d = tid; d < (unsigned)D; d += PLOW_NV_THREADS) {
                float M = FA_NEG_INF;
#pragma unroll
                for (unsigned j = 0; j < NGRP; j++) M = fmaxf(M, gm[j]);
                float acc = 0.0f, L = 0.0f;
#pragma unroll
                for (unsigned j = 0; j < NGRP; j++) {
                    const float wj = FA_EXP(gm[j] - M);
                    acc = fmaf(go[j * D + d], wj, acc);
                    L = fmaf(gl[j], wj, L);
                }
                out[row * D + d] = __float2bfloat16(L > 0.0f ? acc / L : 0.0f);
            }
        }
    }
}
#endif

/* Row-group decode with the K/V rows staged through smem by the bulk-copy engine (sm_90+,
 * PLOW_NV_FA_RGT). Same lane map, per-group online softmax and fold as fa_decode_rg_item; what
 * changes is how the rows arrive. The register body keeps U rows per warp in flight and nothing
 * while it computes, ~32 KiB per SM, about half the loaded-latency x bandwidth product, so it
 * streams at ~50% of HBM. Here each warp owns a contiguous chunk of the item's rows and a private
 * ring of NSTG stages (GPW*U rows of K and of V, 2 KiB each at every head dim), refilled by its
 * lane 0 with cp.async.bulk as soon as the warp has read a stage: 8 x NSTG x 4 KiB in flight per
 * SM, no block barrier inside an item, and no K/V registers held across the dot products. Rows are
 * contiguous in the head-major ring, so a stage is one copy (two where it wraps kv_mask). Rows
 * past `hi` in the last stage are never copied: their scores are masked and their V rows zeroed.
 * The sum order differs from the register body (contiguous chunks instead of interleaved rows). */
#ifndef PLOW_NV_FA_RGT
#define PLOW_NV_FA_RGT 0
#endif
#ifndef PLOW_NV_FA_RGM
#define PLOW_NV_FA_RGM 0
#endif
#ifndef PLOW_NV_FA_RGT_STAGES
#define PLOW_NV_FA_RGT_STAGES 4
#endif
/* 8-element chunks per lane at hd <= 256 (hd512 always 2): 2 halves the lanes per row, so the
 * dot-product reductions take one shuffle step less and serve twice the rows per step. */
#ifndef PLOW_NV_FA_RGT_NCH
#define PLOW_NV_FA_RGT_NCH 1
#endif
#define FA_RGT_NCH(D) ((D) > 256 ? 2u : (unsigned)PLOW_NV_FA_RGT_NCH)
#define FA_RGT_STAGE_BYTES 4096u /* 2 KiB K + 2 KiB V */
#define FA_RGT_FOLD_FLOATS(D) ((unsigned)(PLOW_NV_WARPS * 32u / ((D) / (8u * FA_RGT_NCH(D))) * ((D) + 2u)))
/* fold area (rounded to 128 B), then the rings, then one mbarrier per (warp, stage). */
#define FA_RGT_RING_OFF(D) (((FA_RGT_FOLD_FLOATS(D) + 31u) / 32u) * 32u)
#define FA_RGT_SMEM_FLOATS(D)                                                                      \
    (FA_RGT_RING_OFF(D) + PLOW_NV_WARPS * PLOW_NV_FA_RGT_STAGES * (FA_RGT_STAGE_BYTES / 4u) +      \
     PLOW_NV_WARPS * PLOW_NV_FA_RGT_STAGES * 2u)

#if PLOW_NV_FA_RGT || PLOW_NV_FA_RGM
__device__ __forceinline__ void fa_rgt_bulk(unsigned dst, const void* src, unsigned bytes, unsigned bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void fa_rgt_wait(unsigned bar, unsigned parity) {
    asm volatile("{\n\t.reg .pred P%=;\n"
                 "LAB%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 P%=, [%0], %1;\n"
                 "\t@!P%= bra LAB%=;\n\t}\n" ::"r"(bar), "r"(parity) : "memory");
}
#endif
#if PLOW_NV_FA_RGT

/* Per-op setup: every warp's barriers are (re)initialised, since the arena is shared with the
 * other ops of the program. Returns this warp's ring / barrier smem addresses. */
template <int D>
__device__ __forceinline__ void fa_rgt_init(float* lds, unsigned& ring, unsigned& bars) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned base = (unsigned)__cvta_generic_to_shared(lds);
    ring = base + FA_RGT_RING_OFF(D) * 4u + warp * PLOW_NV_FA_RGT_STAGES * FA_RGT_STAGE_BYTES;
    bars = base + (FA_RGT_RING_OFF(D) + PLOW_NV_WARPS * PLOW_NV_FA_RGT_STAGES * (FA_RGT_STAGE_BYTES / 4u)) * 4u +
           warp * PLOW_NV_FA_RGT_STAGES * 8u;
    __syncthreads(); /* the previous op's reads of this arena are done */
    if (lane == 0) {
#pragma unroll
        for (int s = 0; s < PLOW_NV_FA_RGT_STAGES; s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bars + 8u * s));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncwarp();
}

/* noinline: its own register allocation, not the megakernel's merged pressure. */
template <int D, int GF>
__device__ __noinline__ void fa_decode_rgt_item(
    float* __restrict__ Opart, float* __restrict__ mlpart, __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ kbase,
    const __nv_bfloat16* __restrict__ vbase, unsigned b, unsigned n_head, unsigned h0,
    unsigned nsplit, unsigned sp, unsigned lo, unsigned hi, unsigned kv_mask, float scale,
    float* lds, unsigned* __restrict__ ctr, unsigned ring, unsigned bars, unsigned& seq) {
    constexpr unsigned NCH = FA_RGT_NCH(D);
    constexpr unsigned LPR = D / (8 * NCH), GPW = 32u / LPR, NGRP = PLOW_NV_WARPS * GPW;
    constexpr unsigned RS = FA_RGT_STAGE_BYTES / 2u / (2u * D); /* rows per stage */
    constexpr unsigned U = RS / GPW;                             /* rows per group per stage */
    constexpr unsigned NSTG = PLOW_NV_FA_RGT_STAGES;
    constexpr int E = 8 * NCH;
    static_assert(RS % GPW == 0 && U >= 1, "stage rows");
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned sub = lane % LPR, gw = lane / LPR, grp = warp * GPW + gw;
    float qf[GF][E], m[GF], l[GF], o[GF][E];
#pragma unroll
    for (int g = 0; g < GF; g++) {
#pragma unroll
        for (int c = 0; c < (int)NCH; c++) {
            const bf16v8 q8 = ld_glob8(Q + ((size_t)b * n_head + h0 + g) * D + c * LPR * 8u + sub * 8u);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                qf[g][c * 8 + i] = __bfloat162float(q8.x[i]) * FA_SCALE(scale);
                o[g][c * 8 + i] = 0.0f;
            }
        }
        m[g] = FA_NEG_INF;
        l[g] = 0.0f;
    }
    /* This warp's rows: a contiguous chunk, a whole number of stages long. */
    const unsigned n = hi > lo ? hi - lo : 0u; /* a split past a short context has no rows */
    const unsigned cw = ((n + PLOW_NV_WARPS - 1u) / PLOW_NV_WARPS + RS - 1u) / RS * RS;
    const unsigned wlo = min(lo + warp * cw, hi), whi = min(wlo + cw, hi);
    const unsigned nst = (whi - wlo + RS - 1u) / RS;
    auto issue = [&](unsigned j) {
        const unsigned s = (seq + j) % NSTG;
        const unsigned r0 = wlo + j * RS, nr = min(RS, whi - r0);
        const unsigned kd = ring + s * FA_RGT_STAGE_BYTES, vd = kd + FA_RGT_STAGE_BYTES / 2u;
        const unsigned bar = bars + 8u * s;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar),
                     "r"(2u * nr * D * 2u) : "memory");
        const unsigned p0 = plow_kv_row(r0, kv_mask);
        const unsigned n1 = (kv_mask != 0xFFFFFFFFu && p0 + nr > kv_mask + 1u) ? kv_mask + 1u - p0 : nr;
        fa_rgt_bulk(kd, kbase + (size_t)p0 * D, n1 * D * 2u, bar);
        fa_rgt_bulk(vd, vbase + (size_t)p0 * D, n1 * D * 2u, bar);
        if (n1 < nr) {
            fa_rgt_bulk(kd + n1 * D * 2u, kbase, (nr - n1) * D * 2u, bar);
            fa_rgt_bulk(vd + n1 * D * 2u, vbase, (nr - n1) * D * 2u, bar);
        }
    };
    if (lane == 0)
        for (unsigned j = 0; j < min(nst, NSTG); j++) issue(j);
    const __nv_bfloat16* const stg = (const __nv_bfloat16*)(lds + FA_RGT_RING_OFF(D)) +
                                     (size_t)warp * NSTG * (FA_RGT_STAGE_BYTES / 2u);
    for (unsigned j = 0; j < nst; j++) {
        const unsigned s = (seq + j) % NSTG;
        fa_rgt_wait(bars + 8u * s, ((seq + j) / NSTG) & 1u);
        const unsigned r0 = wlo + j * RS, nr = min(RS, whi - r0);
        const __nv_bfloat16* ks = stg + (size_t)s * (FA_RGT_STAGE_BYTES / 2u);
        __nv_bfloat16* vs = (__nv_bfloat16*)ks + FA_RGT_STAGE_BYTES / 4u;
        if (nr < RS) {
            /* Rows never copied hold stale smem (possibly NaN): P is 0 there, 0 * NaN is not. */
            for (unsigned i = lane; i < (RS - nr) * D / 8u; i += 32u)
                *(uint4*)(vs + nr * D + i * 8u) = make_uint4(0, 0, 0, 0);
            __syncwarp();
        }
        float sc[GF][U];
#pragma unroll
        for (int u = 0; u < (int)U; u++) {
            const unsigned rr = gw * U + (unsigned)u;
            bf16v8 k8[NCH];
#pragma unroll
            for (int c = 0; c < (int)NCH; c++) k8[c] = ld_smem8(ks + rr * D + c * LPR * 8u + sub * 8u);
#pragma unroll
            for (int g = 0; g < GF; g++) {
                float d = 0.0f;
#pragma unroll
                for (int c = 0; c < (int)NCH; c++)
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        d = fmaf(__bfloat162float(k8[c].x[i]), qf[g][c * 8 + i], d);
#pragma unroll
                for (unsigned o2 = LPR / 2; o2 > 0; o2 >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o2, 32);
                sc[g][u] = rr < nr ? d : FA_NEG_INF;
            }
        }
#pragma unroll
        for (int g = 0; g < GF; g++) {
            float mx = m[g];
#pragma unroll
            for (int u = 0; u < (int)U; u++) mx = fmaxf(mx, sc[g][u]);
            const float mref = mx > FA_NEG_INF ? mx : 0.0f;
            const float corr = FA_EXP(m[g] - mref);
            l[g] *= corr;
#pragma unroll
            for (int i = 0; i < E; i++) o[g][i] *= corr;
            m[g] = mx;
        }
#pragma unroll
        for (int u = 0; u < (int)U; u++) {
            const unsigned rr = gw * U + (unsigned)u;
            bf16v8 v8[NCH];
#pragma unroll
            for (int c = 0; c < (int)NCH; c++) v8[c] = ld_smem8(vs + rr * D + c * LPR * 8u + sub * 8u);
#pragma unroll
            for (int g = 0; g < GF; g++) {
                const float mref = m[g] > FA_NEG_INF ? m[g] : 0.0f;
                const float p = FA_EXP(sc[g][u] - mref);
                l[g] += p;
#pragma unroll
                for (int c = 0; c < (int)NCH; c++)
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        o[g][c * 8 + i] = fmaf(p, __bfloat162float(v8[c].x[i]), o[g][c * 8 + i]);
            }
        }
        __syncwarp();
        if (lane == 0 && j + NSTG < nst) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            issue(j + NSTG);
        }
    }
    seq += nst;
    /* Fold: identical to fa_decode_rg_item. */
    float* go = lds;
    float* gm = lds + NGRP * D;
    float* gl = gm + NGRP;
#pragma unroll
    for (int g = 0; g < GF; g++) {
        __syncthreads();
#pragma unroll
        for (int c = 0; c < (int)NCH; c++)
#pragma unroll
            for (int i = 0; i < 8; i++) go[grp * D + c * LPR * 8u + sub * 8u + i] = o[g][c * 8 + i];
        if (sub == 0) { gm[grp] = m[g]; gl[grp] = l[g]; }
        __syncthreads();
        const size_t row = (size_t)b * n_head + h0 + g;
        for (unsigned d = tid; d < (unsigned)D; d += PLOW_NV_THREADS) {
            float M = FA_NEG_INF;
#pragma unroll
            for (unsigned j = 0; j < NGRP; j++) M = fmaxf(M, gm[j]);
            float acc = 0.0f, L = 0.0f;
#pragma unroll
            for (unsigned j = 0; j < NGRP; j++) {
                const float w = FA_EXP(gm[j] - M);
                acc = fmaf(go[j * D + d], w, acc);
                L = fmaf(gl[j], w, L);
            }
            if (out && nsplit == 1) {
                out[row * D + d] = __float2bfloat16(L > 0.0f ? acc / L : 0.0f);
            } else {
                Opart[(row * nsplit + sp) * D + d] = acc;
                if (d == 0) {
                    mlpart[(row * nsplit + sp) * 2] = M;
                    mlpart[(row * nsplit + sp) * 2 + 1] = L;
                }
            }
        }
    }
    if (!out || nsplit == 1) return;
    __syncthreads();
    unsigned* arrived = (unsigned*)gl;
    if (tid == 0) {
        __threadfence();
        arrived[0] = atomicAdd(ctr, 1u);
        __threadfence();
    }
    __syncthreads();
    if (arrived[0] != nsplit - 1u) return;
    fa_fold_tail<D, GF>(out, Opart, mlpart, (size_t)b * n_head + h0, nsplit, go);
    if (tid == 0) atomicExch(ctr, 0u);
}
#endif /* PLOW_NV_FA_RGT */

/* Tensor-core decode item (PLOW_NV_FA_RGM; hd <= 256, GF <= 8). The CUDA-core row-group bodies
 * are issue-bound at hd256: ~160 warp instructions per KV row (GF x 5-step shuffle reductions,
 * per-head exps, bf16 converts), ~82 cycles per row per SM against a ~70-cycle HBM budget with
 * every SM busy. Here a warp streams its contiguous chunk of the item's rows in 8-row stages
 * through a private ring (one cp.async.bulk per row, rows padded 16 B so ldmatrix is conflict
 * free) and does both products on mma.sync:
 *   S[head][row]  = Q . K^T      m16n8k16, A = Q (heads 0..GF-1 of 16), B = K via ldmatrix
 *   O^T[d][head] += V^T . P^T    m16n8k8,  A = V via ldmatrix.trans, B = P packed from S's
 *                                           accumulator fragment as is (same lane layout)
 * so O^T costs hd/16 x 4 f32 per lane. P is rounded to bf16 for the second product (as the
 * prefill bodies do); scores, m, l and O stay f32. Same (Opart, mlpart) / fold contract. */
/* Stages per warp ring: ~128 KiB in flight per SM either way (4 x 4.3 KiB at hd128, 2 x 8.4 KiB at
 * hd256); a third hd256 stage does not fit next to the interpreter's static smem. */
#define FA_RGM_NSTG(D) ((D) <= 128 ? 4u : 2u)
#define FA_RGM_RB(D) ((unsigned)(D) * 2u + 16u)          /* padded smem row bytes */
#define FA_RGM_STAGE_BYTES(D) (16u * FA_RGM_RB(D))        /* 8 K rows + 8 V rows */
#define FA_RGM_FOLD_FLOATS(D) (((PLOW_NV_WARPS * ((D) + 2u)) + 31u) / 32u * 32u)
#define FA_RGM_SMEM_FLOATS(D)                                                                      \
    (FA_RGM_FOLD_FLOATS(D) + PLOW_NV_WARPS * FA_RGM_NSTG(D) * FA_RGM_STAGE_BYTES(D) / 4u +         \
     PLOW_NV_WARPS * FA_RGM_NSTG(D) * 2u)

#if PLOW_NV_FA_RGM
template <int D>
__device__ __forceinline__ void fa_rgm_init(float* lds, unsigned& ring, unsigned& bars) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned base = (unsigned)__cvta_generic_to_shared(lds);
    ring = base + FA_RGM_FOLD_FLOATS(D) * 4u + warp * FA_RGM_NSTG(D) * FA_RGM_STAGE_BYTES(D);
    bars = base + FA_RGM_FOLD_FLOATS(D) * 4u +
           PLOW_NV_WARPS * FA_RGM_NSTG(D) * FA_RGM_STAGE_BYTES(D) + warp * FA_RGM_NSTG(D) * 8u;
    __syncthreads();
    if (lane == 0) {
#pragma unroll
        for (int s = 0; s < FA_RGM_NSTG(D); s++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bars + 8u * s));
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncwarp();
}

__device__ __forceinline__ void fa_rgm_ldsm4(unsigned (&r)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void fa_rgm_ldsm4t(unsigned (&r)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void fa_rgm_mma16(float (&c)[4], unsigned a0, unsigned a2, unsigned b0,
                                             unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void fa_rgm_mma8(float (&c)[4], unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}

/* noinline: its own register allocation, not the megakernel's merged pressure. */
template <int D, int GF>
__device__ __noinline__ void fa_decode_rgm_item(
    float* __restrict__ Opart, float* __restrict__ mlpart, __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ kbase,
    const __nv_bfloat16* __restrict__ vbase, unsigned b, unsigned n_head, unsigned h0,
    unsigned nsplit, unsigned sp, unsigned lo, unsigned hi, unsigned kv_mask, float scale,
    float* lds, unsigned* __restrict__ ctr, unsigned ring, unsigned bars, unsigned& seq,
    const __nv_bfloat16* __restrict__ nkbase, const __nv_bfloat16* __restrict__ nvbase,
    unsigned nlo, unsigned nhi, unsigned& pre) {
    static_assert(D == 128 || D == 256, "rgm: hd128 / hd256");
    static_assert(GF >= 1 && GF <= 8, "rgm: heads are the 8 real rows of the m16 tile");
    constexpr unsigned RB = FA_RGM_RB(D), SB = FA_RGM_STAGE_BYTES(D), NSTG = FA_RGM_NSTG(D);
    constexpr int KS = D / 16, MT = D / 16;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned gid = lane >> 2, tig = lane & 3u;
    /* Q A-fragments (rows 8..15 are the zero registers of the mma). */
    uint32_t qa[KS][2];
#pragma unroll
    for (int k = 0; k < KS; k++) {
        if (gid < (unsigned)GF) {
            const uint32_t* qr = (const uint32_t*)(Q + ((size_t)b * n_head + h0 + gid) * D + k * 16);
            qa[k][0] = qr[tig];
            qa[k][1] = qr[4 + tig];
        } else {
            qa[k][0] = 0u;
            qa[k][1] = 0u;
        }
    }
    const float ls = FA_SCALE(scale);
    float o[MT][4];
#pragma unroll
    for (int t = 0; t < MT; t++) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.0f;
    float m = FA_NEG_INF, l = 0.0f; /* head gid; l is this lane's partial */

    /* This warp's rows of this item and of the block's next item (nhi == nlo: none). The ring
     * runs on across items: stages of the next item are issued as soon as slots free up, so its
     * first rows are in flight while this item folds. `pre` = next item stages already issued. */
    auto chunk = [&](unsigned a, unsigned z, unsigned& wa, unsigned& wz) {
        if (z <= a) { /* a split past a short context has no rows */
            wa = wz = a;
            return;
        }
        const unsigned cw = ((z - a + PLOW_NV_WARPS - 1u) / PLOW_NV_WARPS + 7u) / 8u * 8u;
        wa = min(a + warp * cw, z);
        wz = min(wa + cw, z);
    };
    unsigned wlo, whi, nwlo, nwhi;
    chunk(lo, hi, wlo, whi);
    chunk(nlo, nhi, nwlo, nwhi);
    const unsigned nst = (whi - wlo + 7u) / 8u, nst_n = (nwhi - nwlo + 7u) / 8u;
    auto issue = [&](unsigned k) {
        const bool cur = k < nst;
        const unsigned j = cur ? k : k - nst;
        const unsigned s = (seq + k) % NSTG;
        const unsigned r0 = (cur ? wlo : nwlo) + j * 8u, nr = min(8u, (cur ? whi : nwhi) - r0);
        const unsigned bar = bars + 8u * s;
        if (lane == 0)
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar),
                         "r"(2u * nr * D * 2u) : "memory");
        __syncwarp();
        if (lane < 2u * nr) {
            const unsigned r = lane >> 1, v = lane & 1u;
            const size_t src = (size_t)plow_kv_row(r0 + r, kv_mask) * D;
            const __nv_bfloat16* base = cur ? (v ? vbase : kbase) : (v ? nvbase : nkbase);
            fa_rgt_bulk(ring + s * SB + (v * 8u + r) * RB, base + src, D * 2u, bar);
        }
    };
    unsigned issued = pre;
    auto top_up = [&](unsigned consumed) {
        if (issued >= consumed + NSTG || issued >= nst + nst_n) return;
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        while (issued < consumed + NSTG && issued < nst + nst_n) issue(issued++);
    };
    top_up(0);
    for (unsigned j = 0; j < nst; j++) {
        const unsigned s = (seq + j) % NSTG;
        fa_rgt_wait(bars + 8u * s, ((seq + j) / NSTG) & 1u);
        const unsigned r0 = wlo + j * 8u, nr = min(8u, whi - r0);
        const unsigned ks = ring + s * SB, vs = ks + 8u * RB;
        if (nr < 8u) {
            /* Rows never copied hold stale smem (possibly NaN): P is 0 there, 0 * NaN is not. */
            for (unsigned i = lane; i < (8u - nr) * (D / 8u); i += 32u) {
                const unsigned r = nr + i / (D / 8u), c = i % (D / 8u);
                asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};\n" ::"r"(vs + r * RB + c * 16u), "r"(0u)
                             : "memory");
            }
            __syncwarp();
        }
        /* S = Q . K^T: two accumulators halve the dependent mma chain. */
        float sa[4] = {0.0f, 0.0f, 0.0f, 0.0f}, sb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < KS / 2; kk++) {
            unsigned kb[4];
            fa_rgm_ldsm4(kb, ks + (lane & 7u) * RB + (unsigned)(kk * 32 + (lane >> 3) * 8) * 2u);
            fa_rgm_mma16(sa, qa[2 * kk][0], qa[2 * kk][1], kb[0], kb[1]);
            fa_rgm_mma16(sb, qa[2 * kk + 1][0], qa[2 * kk + 1][1], kb[2], kb[3]);
        }
        float s0 = (2u * tig < nr) ? (sa[0] + sb[0]) * ls : FA_NEG_INF;
        float s1 = (2u * tig + 1u < nr) ? (sa[1] + sb[1]) * ls : FA_NEG_INF;
        float mx = fmaxf(s0, s1);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mn = fmaxf(m, mx);
        const float mref = mn > FA_NEG_INF ? mn : 0.0f;
        const float corr = FA_EXP(m - mref);
        const float p0 = FA_EXP(s0 - mref), p1 = FA_EXP(s1 - mref);
        m = mn;
        l = l * corr + p0 + p1;
        /* O^T rows are d, columns are heads 2 tig, 2 tig + 1: their corrections live in lanes
         * 8 tig (head 2 tig) and 8 tig + 4 (head 2 tig + 1). */
        const float ce = __shfl_sync(0xffffffffu, corr, 8u * tig);
        const float co = __shfl_sync(0xffffffffu, corr, 8u * tig + 4u);
        __nv_bfloat162 pp = __floats2bfloat162_rn(p0, p1);
        const unsigned pb = *reinterpret_cast<unsigned*>(&pp);
#pragma unroll
        for (int t = 0; t < MT; t++) {
            o[t][0] *= ce;
            o[t][1] *= co;
            o[t][2] *= ce;
            o[t][3] *= co;
        }
#pragma unroll
        for (int mm = 0; mm < MT / 2; mm++) {
            unsigned va[4];
            fa_rgm_ldsm4t(va, vs + (lane & 7u) * RB + (unsigned)(mm * 32 + (lane >> 3) * 8) * 2u);
            fa_rgm_mma8(o[2 * mm], va[0], va[1], pb);
            fa_rgm_mma8(o[2 * mm + 1], va[2], va[3], pb);
        }
        top_up(j + 1);
    }
    seq += nst;
    pre = issued - nst;
    l += __shfl_xor_sync(0xffffffffu, l, 1);
    l += __shfl_xor_sync(0xffffffffu, l, 2);
    /* Fold the 8 warps (one group each) per head, as fa_decode_rg_item does. */
    float* go = lds;                 /* [8][D] */
    float* gm = lds + PLOW_NV_WARPS * D;
    float* gl = gm + PLOW_NV_WARPS;
#pragma unroll
    for (int g = 0; g < GF; g++) {
        const float mg = __shfl_sync(0xffffffffu, m, 4u * g), lg = __shfl_sync(0xffffffffu, l, 4u * g);
        __syncthreads();
        if (tig == (unsigned)g / 2u) {
#pragma unroll
            for (int t = 0; t < MT; t++) {
                go[warp * D + t * 16 + gid] = o[t][g & 1];
                go[warp * D + t * 16 + gid + 8] = o[t][2 + (g & 1)];
            }
        }
        if (lane == 0) { gm[warp] = mg; gl[warp] = lg; }
        __syncthreads();
        const size_t row = (size_t)b * n_head + h0 + g;
        for (unsigned d = tid; d < (unsigned)D; d += PLOW_NV_THREADS) {
            float M = FA_NEG_INF;
#pragma unroll
            for (unsigned w = 0; w < PLOW_NV_WARPS; w++) M = fmaxf(M, gm[w]);
            float acc = 0.0f, L = 0.0f;
#pragma unroll
            for (unsigned w = 0; w < PLOW_NV_WARPS; w++) {
                const float wt = FA_EXP(gm[w] - M);
                acc = fmaf(go[w * D + d], wt, acc);
                L = fmaf(gl[w], wt, L);
            }
            if (out && nsplit == 1) {
                out[row * D + d] = __float2bfloat16(L > 0.0f ? acc / L : 0.0f);
            } else {
                Opart[(row * nsplit + sp) * D + d] = acc;
                if (d == 0) {
                    mlpart[(row * nsplit + sp) * 2] = M;
                    mlpart[(row * nsplit + sp) * 2 + 1] = L;
                }
            }
        }
    }
    if (!out || nsplit == 1) return;
    __syncthreads();
    unsigned* arrived = (unsigned*)gl;
    if (tid == 0) {
        __threadfence();
        arrived[0] = atomicAdd(ctr, 1u);
        __threadfence();
    }
    __syncthreads();
    if (arrived[0] != nsplit - 1u) return;
    fa_fold_tail<D, GF>(out, Opart, mlpart, (size_t)b * n_head + h0, nsplit, go);
    if (tid == 0) atomicExch(ctr, 0u);
}
#endif /* PLOW_NV_FA_RGM */


/* Persistent-grid body: this block runs work items `slice, slice+nblk, ...`.
 *
 * BATCH>1 (serving pending #4): the KV cache is [n_batch][n_kv_head][kv_stride][D] — each
 * sequence owns its own ring — and this body ALREADY indexes it per-batch (kbase/vbase below).
 * The historical blocker was NOT here: declare() sized the KV tensor for ONE sequence, so a
 * b>=1 read walked PAST it into the next arena tensor — fluent wrong text, no crash. `kv_cap`
 * is the DECLARED KV row-capacity (n_batch_alloc*n_kv_head*kv_stride); under PLOW_NV_KVBOUNDS a
 * b>=1 read past an under-sized allocation TRAPS instead of reading neighbouring memory. The
 * emitter passes cap=0 for B=1 (the check is skipped and the B=1 packet stays byte-identical). */
#ifndef PLOW_NV_KVBOUNDS
#define PLOW_NV_KVBOUNDS 0
#endif
/* hd64, one query head per KV head (GF 1: Chatterbox T3). The tile body's per-thread K row is 8
 * dependent-address 16 B loads 128 B apart per lane, and every 256-row tile pays ~8 block
 * barriers for the softmax, so a <=256-row split item is barrier/latency bound (T3 B=128 ctx 800:
 * FlashDecode 1.93 TB/s, 58% of the step). Here 8 lanes own one row (16 B each: a warp load is 4
 * whole contiguous rows, K and V issued together), every 8-lane group runs its own online softmax
 * over rows g, g+32, ... of the item, and the 32 group states fold once per item through smem.
 * Same (Opart, mlpart) contract as the tile body; the sum order differs (not bit-identical). */
#ifndef PLOW_NV_FA_D64W
#define PLOW_NV_FA_D64W 1
#endif
__device__ __forceinline__ void fa_decode_d64_item(float* __restrict__ op, float* __restrict__ ml,
                                                   const __nv_bfloat16* __restrict__ q,
                                                   const __nv_bfloat16* __restrict__ kbase,
                                                   const __nv_bfloat16* __restrict__ vbase,
                                                   unsigned lo, unsigned hi, unsigned kv_mask,
                                                   float scale, float* lds) {
    constexpr int U = 4; /* rows per group in flight; 8 measured no better (T3 B=2..128) */
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned sub = lane & 7u, grp = warp * 4u + (lane >> 3); /* 32 groups of 8 lanes */
    float qf[8];
    {
        const bf16v8 q8 = ld_glob8(q + sub * 8u);
#pragma unroll
        for (int i = 0; i < 8; i++) qf[i] = __bfloat162float(q8.x[i]) * FA_SCALE(scale);
    }
    float m = FA_NEG_INF, l = 0.0f, o[8];
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = 0.0f;
    /* Group g takes rows lo + g + 32*j: a warp's 4 groups read 4 consecutive rows (512 B). The
     * trip count is block-uniform: the lane reductions below are full-warp shuffles. */
    for (unsigned base = lo; base < hi; base += 32u * U) {
        const unsigned r0 = base + grp;
        const unsigned r0c = min(r0, hi - 1u);
        const unsigned b0 = plow_kv_row(r0c, kv_mask);
        const unsigned rem = (hi - 1u) - r0c;
        bf16v8 k8[U], v8[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            const unsigned rr = plow_kv_step(b0 + min(32u * (unsigned)u, rem), kv_mask);
            const size_t off = (size_t)rr * 64u + sub * 8u;
            k8[u] = ld_glob8_cs(kbase + off);
            v8[u] = ld_glob8_cs(vbase + off);
        }
        float sc[U];
        float mx = m;
#pragma unroll
        for (int u = 0; u < U; u++) {
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; i++) d = fmaf(__bfloat162float(k8[u].x[i]), qf[i], d);
            d += __shfl_xor_sync(0xffffffffu, d, 1, 32);
            d += __shfl_xor_sync(0xffffffffu, d, 2, 32);
            d += __shfl_xor_sync(0xffffffffu, d, 4, 32);
            sc[u] = d;
            if (r0 + 32u * (unsigned)u < hi) mx = fmaxf(mx, d);
        }
        const float corr = FA_EXP(m - mx);
        l *= corr;
#pragma unroll
        for (int i = 0; i < 8; i++) o[i] *= corr;
#pragma unroll
        for (int u = 0; u < U; u++) {
            const float pw = r0 + 32u * (unsigned)u < hi ? FA_EXP(sc[u] - mx) : 0.0f;
            l += pw;
#pragma unroll
            for (int i = 0; i < 8; i++) o[i] = fmaf(pw, __bfloat162float(v8[u].x[i]), o[i]);
        }
        m = mx;
    }
    float* go = lds;              /* [32][64] */
    float* gm = lds + 32 * 64;    /* [32] */
    float* gl = gm + 32;          /* [32] */
    __syncthreads(); /* the previous item's fold has read go/gm/gl */
#pragma unroll
    for (int i = 0; i < 8; i++) go[grp * 64u + sub * 8u + i] = o[i];
    if (sub == 0) { gm[grp] = m; gl[grp] = l; }
    __syncthreads();
    if (tid < 64u) {
        float M = FA_NEG_INF;
#pragma unroll 8
        for (int g = 0; g < 32; g++) M = fmaxf(M, gm[g]);
        float acc = 0.0f, L = 0.0f;
#pragma unroll 8
        for (int g = 0; g < 32; g++) {
            const float w = FA_EXP(gm[g] - M);
            acc = fmaf(go[g * 64 + tid], w, acc);
            L = fmaf(gl[g], w, L);
        }
        op[tid] = acc;
        if (tid == 0) { ml[0] = M; ml[1] = L; }
    }
}

/* FP8-KV hd512 decode on the tensor cores (PLOW_NV_FA_TC16, GF=8 or GF=16). One work item
 * carries GF query heads of its KV head, so each K/V row crosses HBM once. Per 128-row tile:
 *  - scores: warp w takes rows 16w..16w+15, mma m16n8k16 f16 with A = the item's Q rows rescaled
 *    into |q| <= 16 FP16 (smem, rows 8..15 zeroed when GF=8) and B = K rows e4m3 -> f16 (1-inst
 *    exact) loaded straight from global. Inside a 64-wide chunk lane t, step s covers dims
 *    16t+4s..+3 in BOTH operands, so every K load is 16 B and the dot is the true dot.
 *  - softmax: the warps agree on the tile max and tile V-scale max through smem (log2 domain);
 *    each warp keeps its rows' f32 sum of p for the denominator and writes a = p * (v_scale *
 *    vs_inv) scaled into [-1024, 1024] FP16 (PLOW_NV_FA_TC16_PV 2 default: hi/lo FP16 pair, two
 *    mmas per step; PLOW_NV_FA_TC16_PV 1: single FP16 pass, opt-in).
 *  - P.V: warp w owns output dims 64w..64w+63, mma m16n8k16 f16 with A = P (ldmatrix) and B = V
 *    rows e4m3 -> f16 (exact). Column g of n-tile j is dim 64w + 8g + j, so a lane loads 8
 *    contiguous bytes per row and pairs rows with byte permutes; accumulator column n of n-tile j
 *    is dim 64w + 8n + j.
 * Rows past hi re-read row hi - 1 (never past kv_len) and weigh 0. Output: Opart (unnormalized)
 * and mlpart (m, l) for FLASH_MERGE, as the other items. */
#ifndef PLOW_NV_FA_TC16
#define PLOW_NV_FA_TC16 0
#endif
#ifndef PLOW_NV_FA_TC16_PV
#define PLOW_NV_FA_TC16_PV 2
#endif
#define FA_TC16_TAKES(D, GF, FP8KV, SZKV) (PLOW_NV_FA_TC16 && (FP8KV) && !(SZKV) && (D) == 512 && ((GF) == 16 || (GF) == 8))
#define FA_TC16_TR 128u
#define FA_TC16_QS 520u /* fp16 per smem Q row */
#define FA_TC16_PS 136u /* fp16 per smem P row */
#define FA_TC16_SMEM_FLOATS                                                                      \
    (16u * FA_TC16_QS / 2u + 2u * 16u * FA_TC16_PS / 2u + 2u * 16u * PLOW_NV_WARPS)
#if PLOW_NV_FA_TC16
/* Single-instruction exact E4M3 -> FP16x2 conversion (avoids half-rate F2F.F32.F16 + cvt.bf16x2). */
__device__ __forceinline__ unsigned fa_e4m3x2_f16x2(unsigned two) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(two & 0xffffu), __NV_E4M3);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ void fa_mma_f16_acc(float (&d)[4], unsigned a0, unsigned a1, unsigned a2,
                                               unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int GF, bool SLOTMAP, int CLONE>
__device__ __noinline__ void fa_decode_tc16(float* __restrict__ Opart, float* __restrict__ mlpart,
                               const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ K,
                               const unsigned char* __restrict__ V, const int* __restrict__ kv_len,
                               unsigned n_batch, unsigned n_head, unsigned n_kv_head, unsigned kv_stride,
                               unsigned window, float scale, unsigned nsplit, unsigned kv_mask,
                               unsigned slice, unsigned nblk, float* lds, unsigned kv_cap,
                               const float* __restrict__ k_scale, const float* __restrict__ v_scale,
                               const int* __restrict__ decode_slot) {
    static_assert(GF == 8 || GF == 16, "TC16 decode supports GF=8 and GF=16");
    constexpr unsigned D = 512, NCH = D / 64, QS = FA_TC16_QS, PS = FA_TC16_PS;
    constexpr unsigned HH = (GF == 16) ? 2u : 1u;
    constexpr unsigned QCHUNK = (GF == 16) ? 4u : 2u;
    static_assert(PLOW_NV_THREADS == 256 && PLOW_NV_WARPS == 8, "TC16: 8 warps x 16 rows per tile, 64 dims per warp");
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, g = lane >> 2, t = lane & 3u;
    __half* qs = (__half*)lds;
    unsigned short* ph = (unsigned short*)(lds + 16u * QS / 2u);
    unsigned short* pl = ph + 16u * PS;
    float* wmax = (float*)(pl + 16u * PS);
    float* wl = wmax + 16u * PLOW_NV_WARPS;
    const unsigned gqa = n_head / n_kv_head, n_grp = n_head / (unsigned)GF;
    const unsigned n_work = n_batch * n_grp * nsplit;
    const float qscale = FA_SCALE(scale);
    if (blockDim.x != PLOW_NV_THREADS) __trap();
    if constexpr (GF == 8) {
        /* ldmatrix_x4 reads 16 rows; zero unused rows 8..15 once before the work loop. */
        __syncthreads();
        for (unsigned i = tid; i < 8u * PS / 2u; i += PLOW_NV_THREADS) {
            ((unsigned*)(ph + 8u * PS))[i] = 0u;
            if (PLOW_NV_FA_TC16_PV == 2) ((unsigned*)(pl + 8u * PS))[i] = 0u;
        }
    }
    for (unsigned w = slice; w < n_work; w += nblk) {
        const unsigned sp = w % nsplit, hg = (w / nsplit) % n_grp, b = w / (nsplit * n_grp);
        unsigned slot = b;
        if constexpr (SLOTMAP) {
            const int physical = decode_slot[b];
            if (physical < 0) __trap();
            slot = (unsigned)physical;
        }
#if PLOW_NV_ROW_SLOT
        else if (decode_slot) {
            slot = (unsigned)decode_slot[b] & 0x7FFFFFFFu;
        }
#endif
        const unsigned h0 = hg * (unsigned)GF, hkv = h0 / gqa;
        const unsigned len = (unsigned)kv_len[b];
        const unsigned first = (window && len > window) ? (len - window) : 0u;
        const unsigned per = (len - first + nsplit - 1) / nsplit;
        const unsigned lo = first + sp * per;
        const unsigned hi = (lo + per < len) ? (lo + per) : len;
#if PLOW_NV_KVBOUNDS
        if (kv_cap && (((size_t)slot * n_kv_head + hkv) * kv_stride + (kv_stride - 1)) >= kv_cap)
            __trap();
#else
        (void)kv_cap;
#endif
        const size_t kvo = ((size_t)slot * n_kv_head + hkv) * (size_t)kv_stride;
        const unsigned char* kb = K + kvo * D;
        const unsigned char* vb = V + kvo * D;
        const float* ksc = k_scale + kvo;
        const float* vsc = v_scale + kvo;
        /* Load Q once into registers, scale into safe FP16 range (|q| <= 16), store in qs smem. */
        bf16v8 qv[QCHUNK];
        float qmx = 0.0f;
#pragma unroll
        for (unsigned k = 0; k < QCHUNK; k++) {
            const unsigned i = tid + k * PLOW_NV_THREADS;
            const unsigned h = i / (D / 8u), c = (i % (D / 8u)) * 8u;
            qv[k] = ld_glob8(Q + ((size_t)b * n_head + h0 + h) * D + c);
#pragma unroll
            for (int e = 0; e < 8; e++) qmx = fmaxf(qmx, fabsf(__bfloat162float(qv[k].x[e])));
        }
#pragma unroll
        for (unsigned sh = 16; sh > 0; sh >>= 1) qmx = fmaxf(qmx, __shfl_xor_sync(0xffffffffu, qmx, sh, 32));
        __syncthreads(); /* the previous item's (or op's) readers of the arena are done */
        if (lane == 0u) wmax[warp] = qmx;
        __syncthreads();
        float q_amax = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < PLOW_NV_WARPS; i++) q_amax = fmaxf(q_amax, wmax[i]);
        const float q_norm = fmaxf(q_amax * (1.0f / 16.0f), 1e-6f);
        const float q_inv = 1.0f / q_norm;
        const float qscale_eff = qscale * q_norm;
#pragma unroll
        for (unsigned k = 0; k < QCHUNK; k++) {
            const unsigned i = tid + k * PLOW_NV_THREADS;
            const unsigned h = i / (D / 8u), c = (i % (D / 8u)) * 8u;
            __half2* dst = (__half2*)(qs + h * QS + c);
#pragma unroll
            for (int p = 0; p < 4; p++) {
                dst[p] = __floats2half2_rn(__bfloat162float(qv[k].x[2 * p]) * q_inv,
                                           __bfloat162float(qv[k].x[2 * p + 1]) * q_inv);
            }
        }
        __syncthreads();
        float m_run[2] = {FA_NEG_INF, FA_NEG_INF}, l_run[2] = {0.0f, 0.0f};
        float o[8][4];
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) o[j][e] = 0.0f;
        for (unsigned t0 = lo; t0 < hi; t0 += FA_TC16_TR) {
            /* Scores: s[j] = rows r0 + 8j + 2t + {0,1} for heads g (e 0,1) and g + 8 (e 2,3). */
            const unsigned t0_b0 = plow_kv_row(t0, kv_mask);
            const unsigned t0_rem = (hi - 1u) - t0;
            const unsigned r0 = t0 + 16u * warp;
            float s[2][4] = {};
            if (r0 < hi) {
                const unsigned char* k0p = kb + (size_t)plow_kv_step(t0_b0 + min(16u * warp + g, t0_rem), kv_mask) * D + 16u * t;
                const unsigned char* k1p = kb + (size_t)plow_kv_step(t0_b0 + min(16u * warp + 8u + g, t0_rem), kv_mask) * D + 16u * t;
                uint4 k0[4], k1[4];
#pragma unroll
                for (unsigned u = 0; u < 4; u++) {
                    k0[u] = __ldcs((const uint4*)(k0p + u * 64u));
                    k1[u] = __ldcs((const uint4*)(k1p + u * 64u));
                }
#pragma unroll
                for (unsigned c0 = 0; c0 < NCH; c0 += 4) {
                    uint4 k0_nxt[4], k1_nxt[4];
                    if (c0 + 4u < NCH) {
#pragma unroll
                        for (unsigned u = 0; u < 4; u++) {
                            k0_nxt[u] = __ldcs((const uint4*)(k0p + (c0 + 4u + u) * 64u));
                            k1_nxt[u] = __ldcs((const uint4*)(k1p + (c0 + 4u + u) * 64u));
                        }
                    }
#pragma unroll
                    for (unsigned u = 0; u < 4; u++) {
                        const __half* qa = qs + g * QS + (c0 + u) * 64u + 16u * t;
                        const uint4 qa0 = *(const uint4*)qa, qa1 = *(const uint4*)(qa + 8);
                        const unsigned A[8] = {qa0.x, qa0.y, qa0.z, qa0.w, qa1.x, qa1.y, qa1.z, qa1.w};
                        unsigned B8[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                        if constexpr (GF == 16) {
                            const uint4 qb0 = *(const uint4*)(qa + 8u * QS), qb1 = *(const uint4*)(qa + 8u * QS + 8);
                            B8[0] = qb0.x; B8[1] = qb0.y; B8[2] = qb0.z; B8[3] = qb0.w;
                            B8[4] = qb1.x; B8[5] = qb1.y; B8[6] = qb1.z; B8[7] = qb1.w;
                        }
                        const unsigned* w0 = (const unsigned*)&k0[u];
                        const unsigned* w1 = (const unsigned*)&k1[u];
#pragma unroll
                        for (unsigned st = 0; st < 4; st++) {
                            fa_mma_f16_acc(s[0], A[2 * st], B8[2 * st], A[2 * st + 1], B8[2 * st + 1],
                                           fa_e4m3x2_f16x2(w0[st]), fa_e4m3x2_f16x2(w0[st] >> 16));
                            fa_mma_f16_acc(s[1], A[2 * st], B8[2 * st], A[2 * st + 1], B8[2 * st + 1],
                                           fa_e4m3x2_f16x2(w1[st]), fa_e4m3x2_f16x2(w1[st] >> 16));
                        }
                    }
                    if (c0 + 4u < NCH) {
#pragma unroll
                        for (unsigned u = 0; u < 4; u++) { k0[u] = k0_nxt[u]; k1[u] = k1_nxt[u]; }
                    }
                }
            }
            float vs[2][2];
            float vmx = 0.0f;
#pragma unroll
            for (int j = 0; j < 2; j++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const unsigned roff = 16u * warp + 8u * j + 2u * t + e;
                    const unsigned row = t0 + roff;
                    const unsigned rr = plow_kv_step(t0_b0 + min(roff, t0_rem), kv_mask);
                    const float ks = ksc[rr];
                    vs[j][e] = vsc[rr];
                    const bool live = row < hi;
                    if (live) vmx = fmaxf(vmx, fabsf(vs[j][e]));
                    s[j][e] = live ? s[j][e] * qscale_eff * ks : FA_NEG_INF;
                    if constexpr (GF == 16) s[j][e + 2] = live ? s[j][e + 2] * qscale_eff * ks : FA_NEG_INF;
                }
            float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
            float mx1 = FA_NEG_INF;
            if constexpr (GF == 16) mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
#pragma unroll
            for (unsigned sh = 1; sh <= 2; sh <<= 1) {
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, sh, 32));
                vmx = fmaxf(vmx, __shfl_xor_sync(0xffffffffu, vmx, sh, 32));
                if constexpr (GF == 16) mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, sh, 32));
            }
            if (t == 0) {
                wmax[warp * 16u + g] = mx0;
                if constexpr (GF == 16) wmax[warp * 16u + g + 8u] = mx1;
            }
            if (lane == 0u) wl[warp] = vmx;
            __syncthreads(); /* wmax and tile vsc max published; previous tile's P.V readers are done */
            float tm0 = FA_NEG_INF, tm1 = FA_NEG_INF, vs_tile_max = 0.0f;
#pragma unroll
            for (unsigned i = 0; i < PLOW_NV_WARPS; i++) {
                tm0 = fmaxf(tm0, wmax[i * 16u + g]);
                vs_tile_max = fmaxf(vs_tile_max, wl[i]);
                if constexpr (GF == 16) tm1 = fmaxf(tm1, wmax[i * 16u + g + 8u]);
            }
            const float mn0 = fmaxf(m_run[0], tm0);
            const float mr0 = mn0 > FA_NEG_INF ? mn0 : 0.0f;
            const float cr0 = FA_EXP(m_run[0] - mr0);
            m_run[0] = mn0;
            l_run[0] *= cr0;
            float mr1 = 0.0f, cr1 = 1.0f;
            if constexpr (GF == 16) {
                const float mn1 = fmaxf(m_run[1], tm1);
                mr1 = mn1 > FA_NEG_INF ? mn1 : 0.0f;
                cr1 = FA_EXP(m_run[1] - mr1);
                m_run[1] = mn1;
                l_run[1] *= cr1;
            }
            /* Scale tile P*vsc into [-1024, 1024] FP16 to preserve subnormal headroom without overflow. */
            const float vs_inv = vs_tile_max > 0.0f ? (1024.0f / vs_tile_max) : 0.0f;
            const float tile_vscale = vs_tile_max * (1.0f / 1024.0f);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                unsigned hw[HH], lw[HH];
#pragma unroll
                for (int hh = 0; hh < (int)HH; hh++) {
                    float a2[2];
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const float p = FA_EXP(s[j][2 * hh + e] - (hh ? mr1 : mr0));
                        l_run[hh] += p;
                        a2[e] = p * (vs[j][e] * vs_inv);
                    }
                    const __half2 hv = __floats2half2_rn(a2[0], a2[1]);
                    hw[hh] = *reinterpret_cast<const unsigned*>(&hv);
                    if (PLOW_NV_FA_TC16_PV == 2) {
                        const float2 hf = __half22float2(hv);
                        const __half2 lv = __floats2half2_rn(a2[0] - hf.x, a2[1] - hf.y);
                        lw[hh] = *reinterpret_cast<const unsigned*>(&lv);
                    }
                }
                const unsigned n = 16u * warp + 8u * j + 2u * t;
                *(unsigned*)(ph + g * PS + n) = hw[0];
                if constexpr (GF == 16) *(unsigned*)(ph + (g + 8u) * PS + n) = hw[1];
                if (PLOW_NV_FA_TC16_PV == 2) {
                    *(unsigned*)(pl + g * PS + n) = lw[0];
                    if constexpr (GF == 16) *(unsigned*)(pl + (g + 8u) * PS + n) = lw[1];
                }
            }
            __syncthreads(); /* P published */
            float ot[8][4];
#pragma unroll
            for (int j = 0; j < 8; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) ot[j][e] = 0.0f;
            const unsigned live = hi - t0 < FA_TC16_TR ? hi - t0 : FA_TC16_TR;
            const unsigned nkk = (live + 15u) / 16u;
            const unsigned char* vcol = vb + 64u * warp + 8u * g;
            if (nkk > 0u) {
                uint2 vr[4];
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const unsigned roff = 2u * t + (unsigned)(q & 1) + 8u * (unsigned)(q >> 1);
                    vr[q] = __ldcs((const uint2*)(vcol + (size_t)plow_kv_step(t0_b0 + min(roff, t0_rem), kv_mask) * D));
                }
                for (unsigned kk = 0; kk < nkk; kk++) {
                    uint2 vr_next[4];
                    if (kk + 1u < nkk) {
                        const unsigned roff_next = 16u * (kk + 1u) + 2u * t;
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            const unsigned roff = roff_next + (unsigned)(q & 1) + 8u * (unsigned)(q >> 1);
                            vr_next[q] = __ldcs((const uint2*)(vcol + (size_t)plow_kv_step(t0_b0 + min(roff, t0_rem), kv_mask) * D));
                        }
                    }
                    unsigned ah[4], al[4];
                    fa_ldmatrix_x4(ah, ph + (lane & 15u) * PS + 16u * kk + (lane >> 4) * 8u);
                    if (PLOW_NV_FA_TC16_PV == 2)
                        fa_ldmatrix_x4(al, pl + (lane & 15u) * PS + 16u * kk + (lane >> 4) * 8u);
                    unsigned wv[4][4];
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        wv[q][0] = fa_e4m3x2_f16x2(vr[q].x);
                        wv[q][1] = fa_e4m3x2_f16x2(vr[q].x >> 16);
                        wv[q][2] = fa_e4m3x2_f16x2(vr[q].y);
                        wv[q][3] = fa_e4m3x2_f16x2(vr[q].y >> 16);
                    }
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const unsigned sel = (j & 1) ? 0x7632u : 0x5410u;
                        const unsigned b0 = __byte_perm(wv[0][j >> 1], wv[1][j >> 1], sel);
                        const unsigned b1 = __byte_perm(wv[2][j >> 1], wv[3][j >> 1], sel);
                        fa_mma_f16_acc(ot[j], ah[0], ah[1], ah[2], ah[3], b0, b1);
                        if (PLOW_NV_FA_TC16_PV == 2) fa_mma_f16_acc(ot[j], al[0], al[1], al[2], al[3], b0, b1);
                    }
                    if (kk + 1u < nkk) {
#pragma unroll
                        for (int q = 0; q < 4; q++) vr[q] = vr_next[q];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                o[j][0] = fmaf(ot[j][0], tile_vscale, o[j][0] * cr0);
                o[j][1] = fmaf(ot[j][1], tile_vscale, o[j][1] * cr0);
                if constexpr (GF == 16) {
                    o[j][2] = fmaf(ot[j][2], tile_vscale, o[j][2] * cr1);
                    o[j][3] = fmaf(ot[j][3], tile_vscale, o[j][3] * cr1);
                }
            }
        }
#pragma unroll
        for (unsigned sh = 1; sh <= 2; sh <<= 1) {
            l_run[0] += __shfl_xor_sync(0xffffffffu, l_run[0], sh, 32);
            if constexpr (GF == 16) l_run[1] += __shfl_xor_sync(0xffffffffu, l_run[1], sh, 32);
        }
        if (t == 0) {
            wl[warp * 16u + g] = l_run[0];
            if constexpr (GF == 16) wl[warp * 16u + g + 8u] = l_run[1];
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < (int)HH; hh++) {
            const size_t row = ((size_t)b * n_head + h0 + g + 8u * hh) * nsplit + sp;
            float* op = Opart + row * D + 64u * warp + 16u * t;
            *(float4*)op = make_float4(o[0][2 * hh], o[1][2 * hh], o[2][2 * hh], o[3][2 * hh]);
            *(float4*)(op + 4) = make_float4(o[4][2 * hh], o[5][2 * hh], o[6][2 * hh], o[7][2 * hh]);
            *(float4*)(op + 8) = make_float4(o[0][2 * hh + 1], o[1][2 * hh + 1], o[2][2 * hh + 1], o[3][2 * hh + 1]);
            *(float4*)(op + 12) = make_float4(o[4][2 * hh + 1], o[5][2 * hh + 1], o[6][2 * hh + 1], o[7][2 * hh + 1]);
            if (warp == 0 && t == 0) {
                float L = 0.0f;
#pragma unroll
                for (unsigned i = 0; i < PLOW_NV_WARPS; i++) L += wl[i * 16u + g + 8u * hh];
                mlpart[row * 2] = m_run[hh];
                mlpart[row * 2 + 1] = L;
            }
        }
    }
}
#endif

/* CLONE != 0: a separate instantiation for a second caller (a light kernel), so the
 * interpreter's copy keeps its single-caller inlining and registers. NRF: the HeadNormRope fold's
 * own instantiation, so the unfolded rungs keep the plain body's code (with a runtime `nrf` arm,
 * q17 B16 ran +2% with the fold off at that rung). */
template <int D, int GF, bool FP8KV, bool SZKV, bool SLOTMAP, int CLONE, bool NRF = false>
__device__ __forceinline__ void d_flash_decode_body(float* __restrict__ Opart, float* __restrict__ mlpart,
                                    const __nv_bfloat16* __restrict__ Q,
                                    const __nv_bfloat16* __restrict__ K,
                                    const __nv_bfloat16* __restrict__ V,
                                    const int* __restrict__ kv_len, unsigned n_batch, unsigned n_head,
                                    unsigned n_kv_head, unsigned kv_stride, unsigned window,
                                    float scale, unsigned nsplit, unsigned kv_mask, unsigned slice,
                                    unsigned nblk, float* lds, unsigned kv_cap,
                                    const float* __restrict__ k_scale,
                                    const float* __restrict__ v_scale,
                                    const int* __restrict__ decode_slot,
                                    __nv_bfloat16* __restrict__ out,
                                    unsigned* __restrict__ merge_ctr,
#if PLOW_NV_TOKEN_BATCH_BF16
                                    const FaNrf* __restrict__ nrf = nullptr,
                                    const PlowTokenBatch* row_batch = nullptr) {
#else
                                    const FaNrf* __restrict__ nrf = nullptr) {
#endif
    constexpr bool RG = PLOW_NV_FA_RG && (D == 128 || (PLOW_NV_FA_RG_WIDE && (D == 256 || D == 512))) &&
                        GF >= 2 && GF <= 4 && !FP8KV && !SZKV;
    /* The RG fold's [NGRP][D] + 2 * NGRP floats (fa_decode_rg_item: NGRP = warps * 32 / lanes
     * per row) must fit the op's arena claim; hd512 GF2 wide RG needs 4112 of a 3088 claim. The
     * FP8 twin guards this at its call site. */
    static_assert(!RG || PLOW_NV_WARPS * (32u / (D / (8u * (D > 256 ? D / 256 : 1)))) * (D + 2u) <=
                             (unsigned)FA_DEC_SMEM_FLOATS(D, GF),
                  "row-group fold scratch exceeds the flash-decode arena claim for this (D, GF)");
    constexpr bool RG8_HD128 =
#if PLOW_NV_FA_RG8 || (defined(PLOW_NV_ADA) && PLOW_NV_ADA)
        FP8KV && !SZKV && D == 128 && GF >= 2 && GF <= 4 &&
        (PLOW_NV_THREADS / 16u) * (128u + 2u) <= (unsigned)FA_DEC_SMEM_FLOATS(D, GF);
#else
        false;
#endif
    if constexpr (!RG && !RG8_HD128) {
        if (out) __trap(); /* a merge-folded packet needs the row-group body */
        if constexpr (NRF) __trap();
    }
    /* A work item carries GF CONSECUTIVE query heads sharing one KV head (needs GF | gqa).
     * Indexing by head-GROUP, not by kv_head, is what makes GF < gqa correct. */
    static_assert(GF <= (int)PLOW_NV_WARPS || (PLOW_NV_FA_GF16_BENCH && GF == 16), "unsupported decode GQA grouping");
    const unsigned gqa = n_head / n_kv_head;
    const unsigned n_grp = n_head / GF;
    const unsigned n_work = n_batch * n_grp * nsplit;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5, lane = tid & 31;

    float* Ssm = lds;
    float* hmax = lds + GF * FA_DEC_TILE;
    float* hsum = hmax + FA_DEC_REDUCTION_HEADS(GF);
    __nv_bfloat16* qsm = (__nv_bfloat16*)(hsum + FA_DEC_REDUCTION_HEADS(GF));
    float* osm = (float*)(qsm + GF * D);

    constexpr int NDT = FA_DEC_NDT(D);
    constexpr int NG = FA_DEC_NG(D);
    const unsigned dbase = (tid % NDT) * 8;
    const unsigned grp = tid / NDT;

#if PLOW_NV_FA_RGT || PLOW_NV_FA_RGM
    unsigned rgt_ring = 0, rgt_bars = 0, rgt_seq = 0, rgt_pre = 0;
#endif
    if constexpr (RG) {
#if PLOW_NV_FA_RGM
        if constexpr (D <= 256) fa_rgm_init<D>(lds, rgt_ring, rgt_bars);
#endif
#if PLOW_NV_FA_RGT
        if constexpr (!PLOW_NV_FA_RGM || D > 256) fa_rgt_init<D>(lds, rgt_ring, rgt_bars);
#endif
    }
    for (unsigned w = slice; w < n_work; w += nblk) {
        const unsigned sp = w % nsplit;
        const unsigned hg = (w / nsplit) % n_grp;
        const unsigned b = w / (nsplit * n_grp);
        unsigned slot = b;
#if PLOW_NV_TOKEN_BATCH_BF16
        PlowTokenRow token_row{};
        if (row_batch) {
            if (FP8KV || SZKV || NRF || row_batch->row_capacity != n_batch) { __trap(); return; }
            token_row = plow_token_row(row_batch, b);
            slot = token_row.slot;
        } else
#endif
        if constexpr (SLOTMAP) {
            const int physical = decode_slot[b];
            if (physical < 0) __trap();
            slot = (unsigned)physical;
        }
#if PLOW_NV_ROW_SLOT
        /* Span-mode decode: bit 31 is the NO_STORE flag of a padding row; it still reads its slot. */
        else if (decode_slot) {
            slot = (unsigned)decode_slot[b] & 0x7FFFFFFFu;
        }
#endif
        const unsigned h0 = hg * GF;
        const unsigned hkv = h0 / gqa;

#if PLOW_NV_TOKEN_BATCH_BF16
        const unsigned len = row_batch ? (token_row.active ? token_row.position + 1u : 0u) : (unsigned)kv_len[b];
#else
        const unsigned len = (unsigned)kv_len[b];
#endif
        const unsigned qpos = len - 1; /* decode: the query token is the newest one */

        /* This split's KV range, already clamped to the window so a sliding layer's work does
         * not grow with context (the AMD comment's O(ctx) fix; kept because it is free). */
        const unsigned first = (window && len > window) ? (len - window) : 0u;
        const unsigned span = len - first;
        const unsigned per = (span + nsplit - 1) / nsplit;
        const unsigned lo = first + sp * per;
        const unsigned hi = (lo + per < len) ? (lo + per) : len;

        /* Per-batch KV base: sequence b's own ring. The trap fires when this base's LAST row
         * (b*n_kv_head+hkv)*kv_stride + (kv_stride-1) exceeds the declared capacity — i.e. when
         * declare() under-sized the KV tensor for the batch this packet was emitted at. */
#if PLOW_NV_KVBOUNDS
        if constexpr (SLOTMAP) {
            if (kv_cap && (((size_t)slot * n_kv_head + hkv) * kv_stride + (kv_stride - 1)) >= kv_cap)
                __trap();
        } else {
            if (kv_cap && (((size_t)slot * n_kv_head + hkv) * kv_stride + (kv_stride - 1)) >= kv_cap)
                __trap();
        }
#endif
        const size_t kv_batch = slot;
#if PLOW_NV_KV_ILV
        if constexpr (!RG) __trap();
        const __nv_bfloat16* kbase = K + (kv_batch * kv_stride * n_kv_head + hkv) * (size_t)D;
        const __nv_bfloat16* vbase = V + (kv_batch * kv_stride * n_kv_head + hkv) * (size_t)D;
        const unsigned kv_rs = n_kv_head * D;
#else
        const __nv_bfloat16* kbase = K + (kv_batch * n_kv_head + hkv) * (size_t)kv_stride * D;
        const __nv_bfloat16* vbase = V + (kv_batch * n_kv_head + hkv) * (size_t)kv_stride * D;
        const unsigned kv_rs = D;
#endif
        if constexpr (PLOW_NV_FA_D64W && D == 64 && GF == 1 && !FP8KV && !SZKV && !PLOW_NV_KV_ILV) {
            const size_t oi = (size_t)(b * n_head + h0) * nsplit + sp;
            fa_decode_d64_item(Opart + oi * D, mlpart + oi * 2, Q + ((size_t)b * n_head + h0) * D,
                               kbase, vbase, lo, hi, kv_mask, scale, lds);
            continue;
        }
        if constexpr (RG) {
            const __nv_bfloat16* qs = nullptr;
#if PLOW_NV_HNR_FOLD
            if constexpr (NRF) {
                if (PLOW_NV_KV_ILV || PLOW_NV_FA_RGT || PLOW_NV_FA_RGM || SLOTMAP) __trap();
                /* The HeadNormRope packets' rows, computed by this item: its GF q heads into smem,
                 * and on the split holding the new row (one item per KV head: gqa == GF) the k / v
                 * rows into the cache where HeadNormRope stores them, before any warp reads them. */
                __shared__ __align__(16) __nv_bfloat16 nrf_q[GF * D];
                const unsigned pos = (unsigned)nrf->pos[b];
                if (warp < (unsigned)GF) {
                    hnr_row<D>(nrf_q + warp * D, nrf->qg + ((size_t)b * n_head + h0 + warp) * D, nrf->gq,
                               nrf->cs, nrf->sn, pos, nrf->eps, nrf->qk_skip, lane);
                } else if (warp < (unsigned)GF + 2u && lo <= qpos && qpos < hi) {
                    const bool k = warp == (unsigned)GF;
                    const size_t row = (size_t)b * n_kv_head + hkv;
                    __nv_bfloat16* dst = (__nv_bfloat16*)(k ? K : V) + (row * kv_stride + plow_kv_row(pos, kv_mask)) * D;
                    hnr_row<D>(dst, (k ? nrf->kg : nrf->vg) + row * D, k ? nrf->gk : nullptr,
                               k ? nrf->cs : nullptr, k ? nrf->sn : nullptr, pos, nrf->eps,
                               k ? nrf->qk_skip : nrf->v_skip, lane);
                }
                __syncthreads();
                qs = nrf_q;
            }
#endif
#if PLOW_NV_FA_RGM
            if constexpr (D <= 256) {
                /* The block's next item, for the ring to prefetch (same formulas as above). */
                const __nv_bfloat16 *nkb = kbase, *nvb = vbase;
                unsigned nlo = 0, nhi = 0;
                if (w + nblk < n_work) {
                    const unsigned w2 = w + nblk, sp2 = w2 % nsplit, hg2 = (w2 / nsplit) % n_grp;
                    const unsigned b2 = w2 / (nsplit * n_grp);
                    unsigned slot2 = b2;
                    if constexpr (SLOTMAP) slot2 = (unsigned)max(decode_slot[b2], 0);
#if PLOW_NV_ROW_SLOT
                    else if (decode_slot) slot2 = (unsigned)decode_slot[b2] & 0x7FFFFFFFu;
#endif
#if PLOW_NV_TOKEN_BATCH_BF16
                    PlowTokenRow next_row{};
                    if (row_batch) {
                        next_row = plow_token_row(row_batch, b2);
                        slot2 = next_row.slot;
                    }
                    const unsigned len2 = row_batch ? (next_row.active ? next_row.position + 1u : 0u) : (unsigned)kv_len[b2];
#else
                    const unsigned len2 = (unsigned)kv_len[b2];
#endif
                    const unsigned first2 = (window && len2 > window) ? (len2 - window) : 0u;
                    const unsigned per2 = (len2 - first2 + nsplit - 1) / nsplit;
                    nlo = first2 + sp2 * per2;
                    nhi = (nlo + per2 < len2) ? (nlo + per2) : len2;
                    if (nhi < nlo) nhi = nlo;
                    const size_t kvo = ((size_t)slot2 * n_kv_head + (hg2 * GF) / gqa) * (size_t)kv_stride * D;
                    nkb = K + kvo;
                    nvb = V + kvo;
                }
                fa_decode_rgm_item<D, GF>(Opart, mlpart, out, Q, kbase, vbase, b, n_head, h0,
                                          nsplit, sp, lo, hi, kv_mask, scale, lds,
                                          merge_ctr ? merge_ctr + b * n_grp + hg : nullptr,
                                          rgt_ring, rgt_bars, rgt_seq, nkb, nvb, nlo, nhi, rgt_pre);
                continue;
            }
#endif
#if PLOW_NV_FA_RGT
            fa_decode_rgt_item<D, GF>(Opart, mlpart, out, Q, kbase, vbase, b, n_head, h0, nsplit,
                                      sp, lo, hi, kv_mask, scale, lds,
                                      merge_ctr ? merge_ctr + b * n_grp + hg : nullptr, rgt_ring,
                                      rgt_bars, rgt_seq);
#else
            fa_decode_rg_item<D, GF, NRF>(Opart, mlpart, out, Q, kbase, vbase, b, n_head, h0, nsplit,
                                          sp, lo, hi, kv_mask, scale, lds,
                                          merge_ctr ? merge_ctr + b * n_grp + hg : nullptr, kv_rs, qs);
#endif
            continue;
        }
        /* FP8 KV: the cache is uint8 e4m3 (1 byte/elem, HALF the bytes) + a PER-ROW f32 scale, in
         * the SAME head-major RING layout. These byte bases and the per-(kv_head) scale slice are
         * unused on the bf16 instantiation (FP8KV=false compiles them out). */
        /* SZKV: rows are FA_SZ_ROWB(D)-byte blobs, not D elems — same head-major ring indexing. */
        constexpr size_t RB = SZKV ? (size_t)FA_SZ_ROWB(D) : (size_t)D;
        const unsigned char* kb8 = (const unsigned char*)K + (kv_batch * n_kv_head + hkv) * (size_t)kv_stride * RB;
        const unsigned char* vb8 = (const unsigned char*)V + (kv_batch * n_kv_head + hkv) * (size_t)kv_stride * RB;
        /* Offset the scale slice only on the FP8KV arm — k_scale/v_scale are null on the bf16
         * instantiation, so forming null+offset (even unused) is UB. if constexpr keeps ksc/vsc
         * in scope for the FP8KV code below with zero runtime cost. */
        const float* ksc = nullptr;
        const float* vsc = nullptr;
        if constexpr (FP8KV) {
            ksc = k_scale + (kv_batch * n_kv_head + hkv) * (size_t)kv_stride;
            vsc = v_scale + (kv_batch * n_kv_head + hkv) * (size_t)kv_stride;
        }

#if PLOW_NV_FA_RG8 || (defined(PLOW_NV_ADA) && PLOW_NV_ADA)
        if constexpr (FP8KV && !SZKV && D == 128 && GF >= 2 && GF <= 4 &&
                      (PLOW_NV_THREADS / 16u) * (128u + 2u) <= (unsigned)FA_DEC_SMEM_FLOATS(D, GF)) {
            fa_decode_rg8_hd128_item<GF>(Opart, mlpart, out, Q, kb8, vb8, ksc, vsc, b, n_head, h0, nsplit, sp,
                                         lo, hi, kv_mask, scale, lds,
                                         merge_ctr ? merge_ctr + b * n_grp + hg : nullptr);
            continue;
        }
#endif
#if PLOW_NV_FA_RG8
        /* Only where the op's arena claim covers the fold's [NGRP][D] + 2 * NGRP floats (hd512 GF2 does not). */
        if constexpr (FP8KV && !SZKV && (D == 512 || (D == 256 && PLOW_NV_FA_RG8 >= 2)) && GF >= 2 && GF <= 4 &&
                      PLOW_NV_WARPS * (D + 2u) <= (unsigned)FA_DEC_SMEM_FLOATS(D, GF)) {
            fa_decode_rg8_item<D, GF>(Opart, mlpart, Q, kb8, vb8, ksc, vsc, b, (unsigned)kv_batch,
                                      n_head, h0, nsplit, sp, lo, hi, kv_mask, scale, lds);
            continue;
        }
#endif
#if PLOW_NV_FA_TC_GQA8_HD512 && PLOW_NV_FA_MMAQK
        if constexpr (FP8KV && !SZKV && FA_DEC_TC_GQA8_FP8(D, GF)) {
            fa_decode_fp8_tc_item<D, GF>(Opart, mlpart, Q, kb8, vb8, ksc, vsc, b, n_head, h0, nsplit,
                                         sp, lo, hi, kv_mask, scale, lds);
            continue;
        }
#endif
        __syncthreads(); /* previous item's osm reads must finish before qsm is rewritten */
#if !(PLOW_NV_FA_WPR && PLOW_NV_FA_QGLOB)
        for (unsigned i = tid; i < GF * D; i += PLOW_NV_THREADS)
            qsm[i] = Q[((size_t)b * n_head + h0 + i / D) * D + i % D];
        __syncthreads();
#endif

#if PLOW_NV_FA_TC_GQA8_HD512
        __nv_bfloat16* tc_q = (__nv_bfloat16*)(lds + FA_DEC_BASE_SMEM_FLOATS(D, GF));
        /* The padded Q tile only feeds the staged-K score; the mma score reads qsm. */
        __nv_bfloat16* tc_kv = tc_q + (FA_DEC_MMAQK(D, GF) ? 0 : 16 * (D + 8));
        if constexpr (FA_DEC_TC_GQA8(D, GF) && !FA_DEC_MMAQK(D, GF) && !FP8KV && !SZKV) {
            for (unsigned i = tid; i < 16u * D; i += PLOW_NV_THREADS) {
                const unsigned g = i / D, c = i % D;
                tc_q[g * (D + 8) + c] =
                    g < GF ? qsm[g * D + c] : __float2bfloat16(0.0f);
            }
            __syncthreads();
        }
#endif

#if PLOW_NV_FA_WPR && PLOW_NV_FA_QREG
        /* Hoist invariant Q fragments across KV rows; GF>4 keeps the lower-register path. */
        bf16v8 qreg[GF][D >= 256 ? D / 256 : 1];
        if constexpr (!SZKV && !FP8KV && D >= 256 && GF <= 4) {
#pragma unroll
            for (int g = 0; g < GF; g++)
#pragma unroll
                for (int c = 0; c < D / 256; c++) {
                    const unsigned off = (unsigned)c * 256u + lane * 8u;
#if PLOW_NV_FA_QGLOB
                    qreg[g][c] = ld_glob8(Q + ((size_t)b * n_head + h0 + (unsigned)g) * D + off);
#else
                    qreg[g][c] = ld_smem8(qsm + g * D + off);
#endif
                }
        }
#endif

        float m_st[GF], l_st[GF];
#pragma unroll
        for (int g = 0; g < GF; g++) { m_st[g] = FA_NEG_INF; l_st[g] = 0.0f; }
        float oacc[GF][8];
#pragma unroll
        for (int g = 0; g < GF; g++)
#pragma unroll
            for (int u = 0; u < 8; u++) oacc[g][u] = 0.0f;
#if PLOW_NV_FA_TC_GQA8_HD512
        float tc_oacc[D / 64][4];
        if constexpr (FA_DEC_TC_GQA8(D, GF) && !FP8KV && !SZKV) {
#pragma unroll
            for (int j = 0; j < D / 64; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) tc_oacc[j][e] = 0.0f;
        }
#endif

        for (unsigned kv0 = lo; kv0 < hi; kv0 += FA_DEC_TILE) {
            /* Live rows in this tile. Entries [rmax_t, FA_DEC_TILE) are NEG_INF in BOTH bodies
             * (the per-thread one leaves s[]=NEG_INF for kv>=hi), so the softmax reductions can
             * stop at rmax_t instead of sweeping the dead tail -- at nsplit=8 that tail is half
             * the tile. */
            const unsigned rmax_t = (hi - kv0 < (unsigned)FA_DEC_TILE) ? (hi - kv0)
                                                                       : (unsigned)FA_DEC_TILE;
            float s[GF];
#if PLOW_NV_FA_MMAQK
            if constexpr (FA_DEC_MMAQK(D, GF) && !FP8KV && !SZKV) {
                fa_decode_qk_mma<D, GF>(Ssm, qsm, kbase, kv0, rmax_t, kv_mask, scale);
                __syncthreads();
#pragma unroll
                for (int g = 0; g < GF; ++g) s[g] = Ssm[g * FA_DEC_TILE + tid];
            } else
#endif
#if PLOW_NV_FA_TC_GQA8_HD512
            if constexpr (FA_DEC_TC_GQA8(D, GF) && !FP8KV && !SZKV) {
                fa_decode_qk_tc_gqa8<D, GF>(Ssm, tc_q, tc_kv, kbase, kv0, rmax_t,
                                             kv_mask, scale);
#pragma unroll
                for (int g = 0; g < GF; ++g) s[g] = Ssm[g * FA_DEC_TILE + tid];
            } else
#endif
#if PLOW_NV_FA_WPR
          /* WARP-PER-ROW SCORE PHASE (H100 round 9). The default body gives each THREAD a whole
           * KV row, so one warp instruction issues 32 requests D*2 bytes apart -- 32 scattered
           * sectors rather than one coalesced burst -- and each thread then walks its row with
           * D/8 dependent 16 B loads. flash_decode measured 237 GB/s, ~14x off roofline, and
           * neither nsplit nor an explicit K pre-issue depth (PLOW_NV_FA_KUN) moved it.
           * Here a WARP owns a row: its 32 lanes cover 32*8 = 256 elements, so a D=256 row is ONE
           * fully coalesced 512 B load (D=512 is two). The dot then costs a warp reduction per
           * query head, which the per-thread form did not need. Threads read their own row's
           * score back out of Ssm so the softmax/PV code below is untouched.
           * HD512 FP8 KV takes this path only with PLOW_NV_FA_WPR_FP8; HD256 FP8 and SZKV keep
           * the default body. The K reduction order changes, so scores are not bit-identical. */
          if constexpr (!SZKV && (!FP8KV || (PLOW_NV_FA_WPR_FP8 && D == 512 && !FA_DEC_SPART(D, GF))) && D >= 256) {
            constexpr int NC = D / 256; /* 256 = 32 lanes * 8 elems */
            /* Only [0,rmax) of the tile has live rows -- at nsplit=8 a work item owns 128 rows
             * against a 256-row tile, so half the sweep was pure loop+store overhead. Fill the
             * dead tail with NEG_INF in one cheap strided pass instead of iterating it. */
            const unsigned rmax = rmax_t;
            float* Psm = lds + FA_DEC_BASE_SMEM_FLOATS(D, GF);
            if constexpr (!FA_DEC_SPART(D, GF)) {
            for (unsigned i = tid + rmax; i < (unsigned)FA_DEC_TILE; i += PLOW_NV_THREADS) {
#pragma unroll
                for (int g = 0; g < GF; g++) Ssm[g * FA_DEC_TILE + i] = FA_NEG_INF;
            }
            }
            auto score_rows = [&](auto depth) {
            constexpr int WRB = decltype(depth)::v;
            for (unsigned rb = warp; rb < rmax; rb += PLOW_NV_WARPS * WRB) {
                /* WRB rows, strided by the warp count so each warp's batch stays disjoint. */
                bf16v8 k8[WRB][NC];
                bool live[WRB];
#pragma unroll
                for (int t = 0; t < WRB; t++) {
                    const unsigned r = rb + (unsigned)t * PLOW_NV_WARPS;
                    const unsigned kvr = kv0 + r;
                    live[t] = (r < rmax) && (kvr <= qpos) &&
                              (!window || (qpos - kvr) < window);
                    /* A masked or past-the-tile r re-reads the tile's last live row: live KV
                     * maps nothing past the sequence's committed block, so a row past rmax
                     * may be unmapped (a decode one row below a block boundary faulted).
                     * Only the dot and the store below are gated. Loading unconditionally
                     * keeps all WRB loads issued back-to-back, the point of the batch. */
                    const unsigned safe_kvr = plow_kv_row(kv0 + min(r, rmax - 1u), kv_mask);
#pragma unroll
                    for (int c = 0; c < NC; c++) {
                        if constexpr (FP8KV) {
                            const unsigned char* krow = kb8 + (size_t)safe_kvr * D;
                            k8[t][c] = fp8v8_to_bf16v8(ld_glob_fp8v8(krow + (unsigned)c * 256u + lane * 8u));
                        } else {
                            const __nv_bfloat16* krow = kbase + (size_t)safe_kvr * D;
                            k8[t][c] = ld_glob8_cs(krow + (unsigned)c * 256u + lane * 8u);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < WRB; t++) {
                    const unsigned r = rb + (unsigned)t * PLOW_NV_WARPS;
                    float sr[GF];
#pragma unroll
                    for (int g = 0; g < GF; g++) sr[g] = FA_NEG_INF;
                    float dt[GF];
#pragma unroll
                    for (int g = 0; g < GF; g++) dt[g] = 0.0f;
                    if (FA_DEC_SPART(D, GF) || live[t]) {
#pragma unroll
                        for (int c = 0; c < NC; c++) {
                            const unsigned off = (unsigned)c * 256u + lane * 8u;
#pragma unroll
                            for (int g = 0; g < GF; g++)
#if PLOW_NV_FA_QREG
                                if constexpr (!FP8KV && D >= 256 && GF <= 4)
                                    dt[g] = dot8(k8[t][c], qreg[g][c], dt[g]);
                                else
#endif
#if PLOW_NV_FA_QGLOB
                                dt[g] = dot8(k8[t][c],
                                             ld_glob8(Q + ((size_t)b * n_head + h0 + (unsigned)g) * D + off),
                                             dt[g]);
#else
                                dt[g] = dot8(k8[t][c], ld_smem8(qsm + g * D + off), dt[g]);
#endif
                        }
                        if constexpr (!FA_DEC_SPART(D, GF)) {
                        float ks = 1.0f;
                        if constexpr (FP8KV) ks = ksc[plow_kv_row(kv0 + r, kv_mask)];
#pragma unroll
                        for (int g = 0; g < GF; g++) sr[g] = warp_sum32(dt[g]) * FA_SCALE(scale) * ks;
                        }
                    }
                    if constexpr (FA_DEC_SPART(D, GF)) {
                        /* r depends on (warp, t) only, so the rounds below are lane-uniform. */
                        if (r < rmax) {
                            constexpr unsigned NP = FA_DEC_SPART_NP(GF);
                            float* pp = Psm + ((size_t)r * NP + lane) * GF;
#pragma unroll
                            for (int g = 0; g < GF; g++) {
                                float pv = dt[g];
#pragma unroll
                                for (int off = 16; off >= (int)NP; off >>= 1)
                                    pv += __shfl_xor_sync(0xffffffffu, pv, off, 32);
                                if (lane < NP) pp[g] = pv;
                            }
                        }
                    } else
                    if (lane == 0 && r < rmax) {
#pragma unroll
                        for (int g = 0; g < GF; g++) Ssm[g * FA_DEC_TILE + r] = sr[g];
                    }
                }
            }
            };
            if constexpr (D == 256 && PLOW_NV_FA_WPR_RB256 != PLOW_NV_FA_WPR_RB) {
                if (rmax >= PLOW_NV_FA_WPR_RB256_MINROWS) score_rows(fa_depth<PLOW_NV_FA_WPR_RB256>{});
                else score_rows(fa_depth<PLOW_NV_FA_WPR_RB>{});
            } else {
                score_rows(fa_depth<PLOW_NV_FA_WPR_RB>{});
            }
            __syncthreads();
            if constexpr (FA_DEC_SPART(D, GF)) {
                /* Every row of [lo, hi) is live at decode (causal + window hold by construction),
                 * so a thread's row is either live or past the tile's last row. */
                float f[GF];
#pragma unroll
                for (int g = 0; g < GF; g++) f[g] = 0.0f;
                if (tid < rmax) {
                    /* [lane-group][head] row-major: element e of the row belongs to head e % GF. */
                    const float* pp = Psm + (size_t)tid * 64u;
#pragma unroll
                    for (int j = 0; j < 16; j++) {
                        const float4 v = *(const float4*)(pp + j * 4);
                        f[(4 * j) % GF] += v.x;
                        f[(4 * j + 1) % GF] += v.y;
                        f[(4 * j + 2) % GF] += v.z;
                        f[(4 * j + 3) % GF] += v.w;
                    }
                }
#pragma unroll
                for (int g = 0; g < GF; g++) {
                    s[g] = (tid < rmax) ? f[g] * FA_SCALE(scale) : FA_NEG_INF;
                    Ssm[g * FA_DEC_TILE + tid] = s[g];
                }
                __syncthreads();
            } else {
#pragma unroll
            for (int g = 0; g < GF; g++) s[g] = Ssm[g * FA_DEC_TILE + tid];
            }
          } else
#endif
          {
            /* SCORES: each thread streams one whole K row and dots it against all GF query rows
             * out of smem — the row crosses HBM once instead of GF times (the GQA fusion). */
            const unsigned kv = kv0 + tid;
#pragma unroll
            for (int g = 0; g < GF; g++) s[g] = FA_NEG_INF;
            if (kv < hi && kv <= qpos && (!window || (qpos - kv) < window)) {
                float dot[GF];
#pragma unroll
                for (int g = 0; g < GF; g++) dot[g] = 0.0f;
                const unsigned kvr_idx = plow_kv_row(kv, kv_mask);
                if constexpr (SZKV) {
                    /* sz12: stream the 1.28x-smaller row blob, reassemble exact bf16, same dot8. */
                    const unsigned char* krow = kb8 + (size_t)kvr_idx * RB;
                    const unsigned khdr = *(const unsigned*)(krow + D / 2 + D);
#pragma unroll
                    for (int d = 0; d < D; d += 8) {
                        const bf16v8 k8 = fa_sz12_dec8<D>(krow, d, khdr);
#pragma unroll
                        for (int g = 0; g < GF; g++) dot[g] = dot8(k8, ld_smem8(qsm + g * D + d), dot[g]);
                    }
#pragma unroll
                    for (int g = 0; g < GF; g++) s[g] = dot[g] * FA_SCALE(scale);
                } else if constexpr (FP8KV) {
                    /* fp8: the K row is e4m3 (HALF the bytes). Decode 8-wide to bf16v8 (exact) and
                     * dot against the bf16 Q rows; the per-row dequant scale multiplies ONCE, after
                     * the dot (it factors out of every term). */
                    const unsigned char* krow = kb8 + (size_t)kvr_idx * D;
#if defined(PLOW_FP8_LD16)
                    /* 16B loads + e4m3->f32 direct (no bf16 round-trip). D is a multiple of 16. */
#pragma unroll
                    for (int d = 0; d < D; d += 16) {
                        float kf[16];
                        fp8v16_to_f32(ld_glob_fp8v16(krow + d), kf);
#pragma unroll
                        for (int g = 0; g < GF; g++) {
                            const bf16v8 q0 = ld_smem8(qsm + g * D + d);
                            const bf16v8 q1 = ld_smem8(qsm + g * D + d + 8);
#pragma unroll
                            for (int i = 0; i < 8; i++) dot[g] = fmaf(kf[i], __bfloat162float(q0.x[i]), dot[g]);
#pragma unroll
                            for (int i = 0; i < 8; i++) dot[g] = fmaf(kf[8 + i], __bfloat162float(q1.x[i]), dot[g]);
                        }
                    }
#elif defined(PLOW_FP8_FAST)
                    /* 8B loads + e4m3->f32 direct (no bf16 round-trip); no extra register pressure. */
#pragma unroll
                    for (int d = 0; d < D; d += 8) {
                        float kf[8];
                        fp8v8_to_f32(ld_glob_fp8v8(krow + d), kf);
#pragma unroll
                        for (int g = 0; g < GF; g++) {
                            const bf16v8 q0 = ld_smem8(qsm + g * D + d);
#pragma unroll
                            for (int i = 0; i < 8; i++) dot[g] = fmaf(kf[i], __bfloat162float(q0.x[i]), dot[g]);
                        }
                    }
#else
#pragma unroll
                    for (int d = 0; d < D; d += 8) {
                        const bf16v8 k8 = fp8v8_to_bf16v8(ld_glob_fp8v8(krow + d));
#pragma unroll
                        for (int g = 0; g < GF; g++) dot[g] = dot8(k8, ld_smem8(qsm + g * D + d), dot[g]);
                    }
#endif
                    const float ks = ksc[kvr_idx];
#pragma unroll
                    for (int g = 0; g < GF; g++) s[g] = dot[g] * FA_SCALE(scale) * ks;
                } else {
                    const __nv_bfloat16* krow = kbase + (size_t)kvr_idx * D;
#if PLOW_NV_FA_KUN > 1
                    /* Stage KUN K chunks before consuming any (the V/PV loop below already does
                     * this with vv[VU]; the K stream did not). D is constexpr so the loop was
                     * already fully unrolled, but each k8 fed its dot8 immediately and ptxas kept
                     * only ~1 load in flight under the register cap -- flash_decode measured
                     * 237 GB/s, 14x off its roofline. The d order and the g order are unchanged,
                     * so every dot[g] is BIT-IDENTICAL. D % (8*KUN) == 0 for D in {256,512}. */
#pragma unroll
                    for (int d0 = 0; d0 < D; d0 += 8 * PLOW_NV_FA_KUN) {
                        bf16v8 k8[PLOW_NV_FA_KUN];
#pragma unroll
                        for (int u = 0; u < PLOW_NV_FA_KUN; u++)
                            k8[u] = ld_glob8_cs(krow + d0 + u * 8);
#pragma unroll
                        for (int u = 0; u < PLOW_NV_FA_KUN; u++)
#pragma unroll
                            for (int g = 0; g < GF; g++)
                                dot[g] = dot8(k8[u], ld_smem8(qsm + g * D + d0 + u * 8), dot[g]);
                    }
#else
#pragma unroll
                    for (int d = 0; d < D; d += 8) {
                        const bf16v8 k8 = ld_glob8_cs(krow + d); /* KV: read once, evict first */
#pragma unroll
                        for (int g = 0; g < GF; g++) dot[g] = dot8(k8, ld_smem8(qsm + g * D + d), dot[g]);
                    }
#endif
#pragma unroll
                    for (int g = 0; g < GF; g++) s[g] = dot[g] * FA_SCALE(scale);
                }
            }
#pragma unroll
            for (int g = 0; g < GF; g++) Ssm[g * FA_DEC_TILE + tid] = s[g];
            __syncthreads();
          }

            /* GF softmax reductions, ONE PER WARP, so they run concurrently: the tile costs 3
             * barriers, not 3*GF. (8 warps, GF <= 8.) */
#if PLOW_NV_FA_GF16_BENCH
            if constexpr (GF > (int)PLOW_NV_WARPS) {
            for (unsigned g = warp; g < GF; g += PLOW_NV_WARPS) {
                float mx = FA_NEG_INF;
#if PLOW_NV_FA_REDBOUND
                for (int i = lane; i < (int)rmax_t; i += 32)
#else
                for (int i = lane; i < FA_DEC_TILE; i += 32)
#endif
                    mx = fmaxf(mx, Ssm[g * FA_DEC_TILE + i]);
                mx = warp_max32(mx);
                if (lane == 0) hmax[g] = mx;
            }
            } else
#endif
            {
            if (warp < GF) {
                float mx = FA_NEG_INF;
#if PLOW_NV_FA_REDBOUND
                for (int i = lane; i < (int)rmax_t; i += 32)
#else
                for (int i = lane; i < FA_DEC_TILE; i += 32)
#endif
                    mx = fmaxf(mx, Ssm[warp * FA_DEC_TILE + i]);
                mx = warp_max32(mx);
                if (lane == 0) hmax[warp] = mx;
            }
            }
            __syncthreads();

            /* NO NEG_INF ternaries: an EXECUTED tile always has a live lane (kv0 < hi, and every
             * kv in [lo,hi) passes the causal+window mask at decode), so hmax[g] > NEG_INF and
             * mnew[g] > NEG_INF from the first tile on. The cases the ternaries handled fall out
             * of the raw exp2: corr = ex2(NEG_INF - mnew) = 0 on the first tile (m_st still
             * NEG_INF), pe = ex2(NEG_INF - mnew) = 0 on masked lanes (s still NEG_INF) — the same
             * zeros, minus the FSETP/predicate soup. ex2.ftz flushes the <=2^-126 tail to 0. */
            float mnew[GF], corr[GF];
#pragma unroll
            for (int g = 0; g < GF; g++) {
                mnew[g] = fmaxf(m_st[g], hmax[g]);
                corr[g] = FA_EXP(m_st[g] - mnew[g]);
            }
            float pe[GF];
#pragma unroll
            for (int g = 0; g < GF; g++) pe[g] = FA_EXP(s[g] - mnew[g]);
            __syncthreads();
#if PLOW_NV_FA_TC_GQA8_HD512
            if constexpr (FA_DEC_TC_GQA8(D, GF) && !FP8KV && !SZKV) {
                if (tid < GF) hmax[tid] = corr[tid];
            }
#endif
#pragma unroll
            for (int g = 0; g < GF; g++) Ssm[g * FA_DEC_TILE + tid] = pe[g];
            __syncthreads();

#if PLOW_NV_FA_GF16_BENCH
            if constexpr (GF > (int)PLOW_NV_WARPS) {
            for (unsigned g = warp; g < GF; g += PLOW_NV_WARPS) {
                float sm = 0.0f;
#if PLOW_NV_FA_REDBOUND
                for (int i = lane; i < (int)rmax_t; i += 32) sm += Ssm[g * FA_DEC_TILE + i];
#else
                for (int i = lane; i < FA_DEC_TILE; i += 32) sm += Ssm[g * FA_DEC_TILE + i];
#endif
                sm = warp_sum32(sm);
                if (lane == 0) hsum[g] = sm;
            }
            } else
#endif
            {
            if (warp < GF) {
                float sm = 0.0f;
#if PLOW_NV_FA_REDBOUND
                for (int i = lane; i < (int)rmax_t; i += 32) sm += Ssm[warp * FA_DEC_TILE + i];
#else
                for (int i = lane; i < FA_DEC_TILE; i += 32) sm += Ssm[warp * FA_DEC_TILE + i];
#endif
                sm = warp_sum32(sm);
                if (lane == 0) hsum[warp] = sm;
            }
            }
            __syncthreads();

#pragma unroll
            for (int g = 0; g < GF; g++) {
                l_st[g] = l_st[g] * corr[g] + hsum[g];
                m_st[g] = mnew[g];
            }
#if PLOW_NV_FA_TC_GQA8_HD512
            if constexpr (FA_DEC_TC_GQA8(D, GF) && !FP8KV && !SZKV) {
                fa_decode_pv_tc_gqa8<D, GF>(tc_oacc, Ssm, tc_kv, vbase, kv0,
                                             rmax_t, kv_mask, hmax);
            } else
#endif
            {
#pragma unroll
            for (int g = 0; g < GF; g++)
#pragma unroll
                for (int u = 0; u < 8; u++) oacc[g][u] *= corr[g];

            /* o[dbase..+8) += sum_r p[r]*V[r][dbase..+8) over this thread's row-group.
             * The V row is loaded ONCE and accumulated into all GF outputs (other half of the
             * fusion). No `if (pw != 0)`: predicating the loads stops them batching. */
            constexpr int VU = FA_DEC_VU(GF);
            const unsigned rmax = (hi - kv0 < (unsigned)FA_DEC_TILE) ? (hi - kv0) : (unsigned)FA_DEC_TILE;
            unsigned r = grp;
            for (; r + (VU - 1) * NG < rmax; r += VU * NG) {
                const unsigned vr0 = plow_kv_row(kv0 + r, kv_mask);
                if constexpr (FP8KV) {
                    /* fp8: this lane reads only its 8 owned head-dims (b64), decodes to f32
                     * (PLOW_FP8_FAST: no bf16 round-trip), and folds v_scale into pw once/row. */
                    float vf[VU][8];
                    float vsf[VU];
#pragma unroll
                    for (int c = 0; c < VU; c++) {
                        const unsigned rr = plow_kv_step(vr0 + (unsigned)c * NG, kv_mask);
#ifdef PLOW_FP8_FAST
                        fp8v8_to_f32(ld_glob_fp8v8(vb8 + (size_t)rr * D + dbase), vf[c]);
#else
                        const bf16v8 t = fp8v8_to_bf16v8(ld_glob_fp8v8(vb8 + (size_t)rr * D + dbase));
#pragma unroll
                        for (int u = 0; u < 8; u++) vf[c][u] = __bfloat162float(t.x[u]);
#endif
                        vsf[c] = vsc[rr];
                    }
#pragma unroll
                    for (int c = 0; c < VU; c++)
#pragma unroll
                        for (int g = 0; g < GF; g++) {
                            const float pw = Ssm[g * FA_DEC_TILE + r + (unsigned)c * NG] * vsf[c];
#pragma unroll
                            for (int u = 0; u < 8; u++)
                                oacc[g][u] = fmaf(pw, vf[c][u], oacc[g][u]);
                        }
                } else {
                    bf16v8 vv[VU];
                    float vsf[VU];
#pragma unroll
                    for (int c = 0; c < VU; c++) {
                        const unsigned rr = plow_kv_step(vr0 + (unsigned)c * NG, kv_mask);
                        if constexpr (SZKV) {
                            const unsigned char* vrow = vb8 + (size_t)rr * RB;
                            vv[c] = fa_sz12_dec8<D>(vrow, (int)dbase,
                                                    *(const unsigned*)(vrow + D / 2 + D));
                        } else {
                            vv[c] = ld_glob8_cs(vbase + (size_t)rr * D + dbase);
                        }
                        vsf[c] = 1.0f;
                    }
#pragma unroll
                    for (int c = 0; c < VU; c++)
#pragma unroll
                        for (int g = 0; g < GF; g++) {
                            const float pw = Ssm[g * FA_DEC_TILE + r + (unsigned)c * NG] * vsf[c];
#pragma unroll
                            for (int u = 0; u < 8; u++)
                                oacc[g][u] = fmaf(pw, __bfloat162float(vv[c].x[u]), oacc[g][u]);
                        }
                }
            }
            if constexpr (!FP8KV && !SZKV) {
                /* The ragged last batch (at most VU-1 rows) with its loads still in flight: a
                 * row past rmax re-reads the tile's last live row (in bounds, finite) at weight
                 * 0 and adds exactly +0, so the sum is unchanged. The one-row loop below kept a
                 * single load in flight; at hd64 GF1 a <=224-row split item is ALL tail. */
                if (r < rmax) {
                    const unsigned vr0 = plow_kv_row(kv0 + r, kv_mask);
                    const unsigned vrem = (rmax - 1u) - r;
                    bf16v8 vv[VU];
#pragma unroll
                    for (int c = 0; c < VU; c++) {
                        const unsigned rr = plow_kv_step(vr0 + min((unsigned)c * NG, vrem), kv_mask);
                        vv[c] = ld_glob8_cs(vbase + (size_t)rr * D + dbase);
                    }
#pragma unroll
                    for (int c = 0; c < VU; c++)
#pragma unroll
                        for (int g = 0; g < GF; g++) {
                            const unsigned rc = r + (unsigned)c * NG;
                            const float pw = rc < rmax ? Ssm[g * FA_DEC_TILE + rc] : 0.0f;
#pragma unroll
                            for (int u = 0; u < 8; u++)
                                oacc[g][u] = fmaf(pw, __bfloat162float(vv[c].x[u]), oacc[g][u]);
                        }
                    r = rmax;
                }
            }
            for (; r < rmax; r += NG) {
                const unsigned rr = plow_kv_row(kv0 + r, kv_mask);
                bf16v8 v;
                float vsf;
                if constexpr (SZKV) {
                    const unsigned char* vrow = vb8 + (size_t)rr * RB;
                    v = fa_sz12_dec8<D>(vrow, (int)dbase, *(const unsigned*)(vrow + D / 2 + D));
                    vsf = 1.0f;
                } else if constexpr (FP8KV) {
                    v = fp8v8_to_bf16v8(ld_glob_fp8v8(vb8 + (size_t)rr * D + dbase));
                    vsf = vsc[rr];
                } else {
                    v = ld_glob8_cs(vbase + (size_t)rr * D + dbase);
                    vsf = 1.0f;
                }
#pragma unroll
                for (int g = 0; g < GF; g++) {
                    const float pw = Ssm[g * FA_DEC_TILE + r] * vsf;
#pragma unroll
                    for (int u = 0; u < 8; u++)
                        oacc[g][u] = fmaf(pw, __bfloat162float(v.x[u]), oacc[g][u]);
                }
            }
            __syncthreads();
            }
        }

#if PLOW_NV_FA_TC_GQA8_HD512
        if constexpr (FA_DEC_TC_GQA8(D, GF) && !FP8KV && !SZKV) {
#pragma unroll
            for (unsigned j = 0; j < D / 64; ++j)
#pragma unroll
                for (unsigned e = 0; e < 4; ++e) {
                    const unsigned g = lane / 4 + (e / 2) * 8;
                    const unsigned d =
                        (warp * (D / 64) + j) * 8 + (lane % 4) * 2 + (e % 2);
                    if (g < GF)
                        Opart[((size_t)(b * n_head + h0 + g) * nsplit + sp) * D + d] =
                            tc_oacc[j][e];
                }
#pragma unroll
            for (unsigned g = 0; g < GF; ++g) {
                if (tid == g) {
                    float* ml =
                        mlpart + ((size_t)(b * n_head + h0 + g) * nsplit + sp) * 2;
                    ml[0] = m_st[g];
                    ml[1] = l_st[g];
                }
            }
        } else
#endif
        {
        /* Fold the NG row-group partials, one query head at a time; osm is REUSED across the GF
         * heads rather than sized GF*NG*D. Runs once per work item, so the barriers are free. */
#pragma unroll
        for (int g = 0; g < GF; g++) {
            __syncthreads();
#pragma unroll
            for (int u = 0; u < 8; u++) osm[grp * D + dbase + u] = oacc[g][u];
            __syncthreads();

            const unsigned h = h0 + (unsigned)g;
            float* op = Opart + ((size_t)(b * n_head + h) * nsplit + sp) * D;
            for (unsigned d = tid; d < D; d += PLOW_NV_THREADS) {
                float acc = 0.0f;
#pragma unroll
                for (int gg = 0; gg < NG; gg++) acc += osm[gg * D + d];
                op[d] = acc;
            }
            if (tid == 0) {
                float* ml = mlpart + ((size_t)(b * n_head + h) * nsplit + sp) * 2;
                ml[0] = m_st[g];
                ml[1] = l_st[g];
            }
        }
        }
    }
}

template <int D, int GF, bool FP8KV = false, bool SZKV = false, bool SLOTMAP = false, int CLONE = 0,
          bool NRF = false>
__device__ void d_flash_decode(float* __restrict__ Opart, float* __restrict__ mlpart,
                                               const __nv_bfloat16* __restrict__ Q,
                                               const __nv_bfloat16* __restrict__ K,
                                               const __nv_bfloat16* __restrict__ V,
                                               const int* __restrict__ kv_len, unsigned n_batch,
                                               unsigned n_head, unsigned n_kv_head, unsigned kv_stride,
                                               unsigned window, float scale, unsigned nsplit,
                                               unsigned kv_mask, unsigned slice, unsigned nblk,
                                               float* lds, unsigned kv_cap = 0,
                                               const float* __restrict__ k_scale = nullptr,
                                               const float* __restrict__ v_scale = nullptr,
                                               const int* __restrict__ decode_slot = nullptr,
                                               __nv_bfloat16* __restrict__ out = nullptr,
                                               unsigned* __restrict__ merge_ctr = nullptr,
#if PLOW_NV_TOKEN_BATCH_BF16
                                               const FaNrf* __restrict__ nrf = nullptr,
                                               const PlowTokenBatch* row_batch = nullptr) {
#else
                                               const FaNrf* __restrict__ nrf = nullptr) {
#endif
#if PLOW_NV_FA_TC16
    if constexpr (FA_TC16_TAKES(D, GF, FP8KV, SZKV) && !NRF) {
        static_assert(FA_TC16_SMEM_FLOATS <= (unsigned)FA_DEC_SMEM_FLOATS(512, GF),
                      "TC16 decode item outgrows the hd512 flash claim");
        (void)merge_ctr;
        if (out) __trap(); /* no merge fold on this item */
        fa_decode_tc16<GF, SLOTMAP, CLONE>(Opart, mlpart, Q, (const unsigned char*)K, (const unsigned char*)V,
                                           kv_len, n_batch, n_head, n_kv_head, kv_stride, window, scale, nsplit,
                                           kv_mask, slice, nblk, lds, kv_cap, k_scale, v_scale, decode_slot);
        return;
    } else
#endif
    {
        d_flash_decode_body<D, GF, FP8KV, SZKV, SLOTMAP, CLONE, NRF>(
            Opart, mlpart, Q, K, V, kv_len, n_batch, n_head, n_kv_head, kv_stride, window, scale,
#if PLOW_NV_TOKEN_BATCH_BF16
            nsplit, kv_mask, slice, nblk, lds, kv_cap, k_scale, v_scale, decode_slot, out, merge_ctr, nrf, row_batch);
#else
            nsplit, kv_mask, slice, nblk, lds, kv_cap, k_scale, v_scale, decode_slot, out, merge_ctr, nrf);
#endif
    }
}

template <int D, int GF, int CLONE = 0>
__device__ __noinline__ void d_flash_decode_slots(
    float* Opart, float* mlpart, const __nv_bfloat16* Q, const __nv_bfloat16* K,
    const __nv_bfloat16* V, const int* kv_len, unsigned n_batch, unsigned n_head,
    unsigned n_kv_head, unsigned kv_stride, unsigned window, float scale, unsigned nsplit,
    unsigned kv_mask, unsigned slice, unsigned nblk, float* lds, unsigned kv_cap,
#if PLOW_NV_TOKEN_BATCH_BF16
    const int* decode_slot, __nv_bfloat16* out = nullptr, unsigned* merge_ctr = nullptr,
    const PlowTokenBatch* row_batch = nullptr) {
#else
    const int* decode_slot, __nv_bfloat16* out = nullptr, unsigned* merge_ctr = nullptr) {
#endif
    d_flash_decode<D, GF, false, false, true, CLONE>(
        Opart, mlpart, Q, K, V, kv_len, n_batch, n_head, n_kv_head, kv_stride, window, scale,
#if PLOW_NV_TOKEN_BATCH_BF16
        nsplit, kv_mask, slice, nblk, lds, kv_cap, nullptr, nullptr, decode_slot, out, merge_ctr, nullptr, row_batch);
#else
        nsplit, kv_mask, slice, nblk, lds, kv_cap, nullptr, nullptr, decode_slot, out, merge_ctr);
#endif
}

/* Combine the split partials: standard online-softmax merge, work unit = (batch, head).
 * Deliberately NOT split over the feature axis — see the AMD comment: widening the merge
 * widens its consumer's gate and made the TOKEN slower there. Kept identical here. */
/* HD128 BF16 relative attention with FP32 split partials. */
template <bool PREFILL>
static __device__ void d_flash_relative128(
    float* out, float* ml, const __nv_bfloat16* q, const __nv_bfloat16* k,
    const __nv_bfloat16* v, const __nv_bfloat16* bias, const int* lengths,
    const int* slots, unsigned rows, unsigned heads, unsigned kv_heads,
    unsigned stride, unsigned mask, unsigned window, unsigned splits,
    unsigned key_rows, unsigned q0, float scale, unsigned slice, unsigned nblk) {
    constexpr unsigned D = 128, E = 1024;
    const unsigned lane = threadIdx.x & 31u, warps = blockDim.x / 32;
    for (size_t work = slice * warps + threadIdx.x / 32; work < (size_t)rows * heads * splits;
         work += nblk * warps) {
        const unsigned split = work % splits, head = work / splits % heads;
        const unsigned row = work / splits / heads;
        const int slot = PREFILL ? 0 : (slots ? slots[row] : (int)row);
        const int len = PREFILL ? (int)key_rows : lengths[row];
        const int pos = PREFILL ? (int)(q0 + row) : len - 1;
        float m = FA_NEG_INF, l = 0.0f;
        float sums[4] = {};
        if (slot >= 0 && pos >= 0 && pos < len && (mask != 0xffffffffu || (unsigned)len <= stride)) {
            const unsigned live = (unsigned)pos + 1;
            const unsigned lower = window && live > window ? live - window : 0;
            const unsigned count = live - lower;
            const unsigned lo = lower + (uint64_t)count * split / splits;
            const unsigned hi = lower + (uint64_t)count * (split + 1) / splits;
            const size_t q_head = (size_t)row * heads + head;
            const size_t kv_head = (size_t)slot * kv_heads + head / (heads / kv_heads);
            const __nv_bfloat16* const qrow = q + q_head * D;
            float query[4];
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) query[i] = __bfloat162float(qrow[lane + i * 32]);
            for (unsigned key = lo; key < hi; ++key) {
                const size_t kv_off = (kv_head * stride + plow_kv_row(key, mask)) * D + lane;
                float dot = 0.0f;
#pragma unroll
                for (unsigned i = 0; i < 4; ++i)
                    dot = fmaf(query[i], __bfloat162float(k[kv_off + i * 32]), dot);
                const unsigned distance = pos - key;
                const float rel = distance < E ? __bfloat162float(bias[q_head * E + distance]) : 0.0f;
                const float score = FA_SCALE(warp_sum32(dot) * scale + rel);
                const float next = fmaxf(m, score);
                const float carry = FA_EXP(m - next), p = FA_EXP(score - next);
                l = l * carry + p;
#pragma unroll
                for (unsigned i = 0; i < 4; ++i)
                    sums[i] = fmaf(__bfloat162float(v[kv_off + i * 32]), p, sums[i] * carry);
                m = next;
            }
        }
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) out[work * D + lane + i * 32] = sums[i];
        if (lane == 0) { ml[2 * work] = m; ml[2 * work + 1] = l; }
    }
}

static __device__ __forceinline__ void d_flash_prefill_relative128(
    float* out, float* ml, const __nv_bfloat16* q, const __nv_bfloat16* k,
    const __nv_bfloat16* v, const __nv_bfloat16* bias, const int* lengths,
    const int* slots, unsigned rows, unsigned heads, unsigned kv_heads,
    unsigned stride, unsigned mask, unsigned window, unsigned splits,
    unsigned key_rows, unsigned q0, float scale, unsigned slice, unsigned nblk) {
    d_flash_relative128<true>(out, ml, q, k, v, bias, lengths, slots, rows, heads, kv_heads,
        stride, mask, window, splits, key_rows, q0, scale, slice, nblk);
}

template <int D, bool SINKS = false, bool GATED = false>
__device__ void d_flash_merge(__nv_bfloat16* __restrict__ O, const float* __restrict__ Opart,
                              const float* __restrict__ mlpart, unsigned n_batch, unsigned n_head,
                              unsigned nsplit, unsigned slice, unsigned nblk,
                              const int* req = nullptr,
                              const __nv_bfloat16* __restrict__ sinks = nullptr,
                              const __nv_bfloat16* __restrict__ gate = nullptr) {
    /* BRANCHLESS: the old body computed the exp weight under an `== NEG_INF` guard per (d, s)
     * element — nsplit FSETP+guarded-EX2 chains per output, predicate pressure high enough that
     * ptxas spilled predicates (P2R). The guard is unnecessary: an empty split carries
     * m = NEG_INF, l = 0, so ex2(NEG_INF - gm) = 0 zeroes its term exactly as `continue` did (and
     * when ALL splits are empty, every l is 0 so gl = 0 and inv = 0, output 0 either way). With
     * FA_EXP now a single MUFU.EX2, the recompute is cheaper than any spill-prone weight array.
     * (m,l) is read as one 8-byte float2 — mlpart is [split][2] f32, 8-aligned. */
    const unsigned n_work = n_batch * n_head;
    for (unsigned w = slice; w < n_work; w += nblk) {
        const unsigned h = w % n_head, b = w / n_head;
#if PLOW_NV_PACKED_REQUEST
        if (req && b >= (unsigned)(req[1 + 4 * (req[0]-1)] + req[2 + 4 * (req[0]-1)])) {
            for (unsigned d=threadIdx.x; d<D; d+=PLOW_NV_THREADS)
                O[((size_t)b*n_head+h)*D+d]=__float2bfloat16(0.0f);
            continue;
        }
#else
        if (req) __trap();
#endif
        const float2* ml2 = (const float2*)(mlpart + (size_t)(b * n_head + h) * nsplit * 2);

        float gm = FA_NEG_INF;
        for (unsigned s = 0; s < nsplit; s++) gm = fmaxf(gm, ml2[s].x);
        float sink = FA_NEG_INF;
        if constexpr (SINKS || GATED) {
            sink = FA_SCALE(__bfloat162float(sinks[GATED ? w : h]));
            gm = fmaxf(gm, sink);
        }
        float gl = 0.0f;
        for (unsigned s = 0; s < nsplit; s++) {
            const float2 ml = ml2[s];
            gl += ml.y * FA_EXP(ml.x - gm);
        }
        if constexpr (SINKS || GATED) gl += FA_EXP(sink - gm);
        const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

        for (unsigned d = threadIdx.x; d < D; d += PLOW_NV_THREADS) {
            float acc = 0.0f;
            for (unsigned s = 0; s < nsplit; s++)
                acc += Opart[((size_t)(b * n_head + h) * nsplit + s) * D + d] * FA_EXP(ml2[s].x - gm);
            const size_t col = (size_t)w * D + d;
            float out = acc * inv;
            if constexpr (GATED) out *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[col])));
            O[col] = __float2bfloat16(out);
        }
    }
}

/* ---- PREFILL flash (FA-2 tiling, mma.sync QK^T scores) -------------------------------------------
 * Multi-query-row causal / sliding-window attention for hd 256 (sliding) and 512 (full, k_eq_v).
 * (a) HD 256/512 templated; (b) SPLIT-KV so a short prompt fills the machine — a work item is
 * (q_tile, head, split) and writes the same (Opart f32, mlpart f32) partials d_flash_merge folds,
 * so the merge op above is the exact partner; (c) at nsplit==1 there is nothing to merge, so the
 * epilogue normalises in place and writes the final bf16 straight to `O` (the emitter's `n.at`),
 * and no FLASH_MERGE is emitted; (d) head-major RING KV cache (kv_stride + kv_mask), matching the
 * cache d_headnorm_rope wrote; (e) q_pos0 for chunked prefill (a chunk's rows sit at absolute
 * positions q_pos0 + local).
 *
 * T1 (rtx-05): scores S = Q.K^T are computed with mma.sync m16n8k16 (bf16, f32-acc) TENSOR CORES,
 * the exact operand layout d_gemm validates (A=Q row-major, B=K^T staged transposed, ldmatrix). The
 * whole BQ x BKV score tile lands in smem `Ss` in ONE tensor-core pass — replacing the first-cut
 * kernel's serial per-KV-element warp_sum32 dot (BKV latency-bound shuffle reductions per query row,
 * the measured bottleneck, G5).
 *
 * T4 (rtx-05): the P.V accumulation is now ALSO mma.sync m16n8k16 tensor cores (was FFMA-serial: one
 * warp per BQ/WARPS query rows streaming Vs scalar*vector — the O(ctx^2) long-ctx tail, the 25x@128k).
 * A = P (softmax probs) staged bf16 into `Ps` [query][kv] (ldmatrix.x4, same layout as QK's A=Q); B =
 * V staged NATURAL in Vs[kv][hd] (ldmatrix.x2.trans, EXACTLY KsT's B-load structure, so V needs no
 * extra transpose). O is register-resident in the mma f32 accumulator; online-softmax rescale hits the
 * accumulator fragment directly (per-query-row corr, mapped to the D-fragment (row,col) ownership).
 *
 * HD-SPLIT WARP PARTITION (T4): O[BQ][HD] is too big for one warp, so P.V splits HD across warps —
 * WPV_M = BQ/16 query-warp-rows x WPV_N hd-warp-cols = all 8 warps, each owning a 16(query) x 128(hd)
 * O tile = 64 f32 acc/lane (identical budget to the retired FFMA o[RPW][DE]). The three phases own
 * DIFFERENT warp grids (QK: query x kv; softmax: BQ/WARPS rows/warp; P.V: query x hd), so the online
 * state m/l/corr lives in SMEM, not registers, letting each phase pick its natural partition.
 *
 * QK warp grid: WQK_M = BQ/16 query-warps x WQK_N=2 kv-warps (8 warps at hd256, 4 at hd512; the rest
 * idle in QK, all 8 run softmax + P.V). Each active warp owns a 16(query) x (BKV/2)(kv) score block,
 * contracting the full HD in k16 steps. Ss carries the scaled scores; the softmax phase applies the
 * causal/sliding mask (masked/pad entries get P=0, excluded from the row max).
 *
 * Q is token-major [seq_q][n_head][hd]; K/V head-major [n_kv_head][kv_stride][hd] (RING). Opart is
 * [qrow][head][split][hd], mlpart [qrow][head][split][2] (m,l log2-domain) — b=qrow, EXACTLY the
 * (n_batch:=seq_q) layout d_flash_merge indexes. */
#define FA_PRE_PAD 8
/* smem bf16: Qs[BQ][HD+PAD] + K + Vs[BKV][HD+PAD] + Ps[BQ][BKV+PAD] (softmax probs, mma P.V A — T4).
 *   PIPE=0 (T4): K staged TRANSPOSED KsT[HD][BKV+PAD] (ldmatrix.x2.trans B operand).
 *   PIPE=1 (T5): K staged NATURAL Ks[BKV][HD+PAD] (cp.async-friendly, ldmatrix.x2 non-.trans);
 *               strictly SMALLER, and single-buffered like T4 (the +33 KiB double-buffer does not
 *               fit the 99 KiB opt-in cap — see fa_cp_* header).
 * smem f32: Ss[BQ][BKV] (the scaled QK^T tile) + m[BQ] + l[BQ] + corr[BQ] (per-row online-softmax
 *           state, smem-resident so the QK/softmax/P.V phases can own different warp partitions). */
#if PLOW_NV_FA_PIPE
#define FA_PRE_KBUF(HD, BKV) ((BKV) * ((HD) + FA_PRE_PAD))   /* Ks[kv][hd] natural */
/* rtx-07 T7 L1: TRUE 2-stage V double-buffer on the hd512 FULL-attention arm only. That arm
 * (BQ32/BKV16 = 68.9 KiB) carries the dominant O(ctx^2) 128k cost and is HBM-KV-read-bound (T5).
 * A second V buffer lets V[t+1] stream gmem->smem DURING P.V[t] compute instead of stalling at the
 * tile boundary (the single-buffer scheme could only start V[t+1] AFTER P.V[t] freed Vs). K is NOT
 * doubled: the single-buffer pipeline already issues K[t+1] right after QK[t], so K already overlaps
 * softmax[t]+P.V[t]; the tile-boundary stall is V's. Doubling BOTH K and V (+32.5 KiB -> 101.4 KiB)
 * overruns the 99 KiB opt-in cap; V-only (+16.25 KiB -> 85.1 KiB) fits with margin and captures the
 * boundary stall. hd256 sliding arm stays single-buffered (VBUF=1, T5 byte-identical).
 *
 * MEASURED NEGATIVE (T7 A/B, 12B): the V double-buffer is a WASH at 32k/64k (−0.06% / −0.30%) and
 * +2.2% SLOWER at 128k — the ctx it was meant to help. The 128k full-attention flash is
 * HBM-BANDWIDTH-bound (T5's own finding), not tile-boundary-LATENCY-bound, so a second V buffer hides
 * a latency that is not the wall while its extra smem (85 vs 79.75 KiB) + extra cp.async commits cost.
 * So the DEFAULT is 0 (T5 single-buffer, the winner, byte-identical numerics — first-gen-token
 * identical A/B at 32k/64k/128k). Build -DPLOW_NV_FA_VDBUF=1 to opt into the double-buffer path. */
#ifndef PLOW_NV_FA_VDBUF
#define PLOW_NV_FA_VDBUF 0
#endif
#define FA_PRE_VBUF(HD) ((PLOW_NV_FA_VDBUF && (HD) == 512) ? 2 : 1)
#else
#define FA_PRE_KBUF(HD, BKV) ((HD) * ((BKV) + FA_PRE_PAD))   /* KsT[hd][kv] transposed */
#define FA_PRE_VBUF(HD) 1
#endif
#define FA_PRE_BF16(HD, BQ, BKV)                                                                    \
    ((BQ) * ((HD) + FA_PRE_PAD) + FA_PRE_KBUF(HD, BKV) +                                            \
     FA_PRE_VBUF(HD) * (BKV) * ((HD) + FA_PRE_PAD) + (BQ) * ((BKV) + FA_PRE_PAD))
/* ---- PX-4 (rtx-11): restructured hd512 FULL-layer arm ---------------------------------------
 * Ablation (px4_fa_ablate.cu, RTX PRO 6000, ncu unavailable — RmProfilingAdminOnly=1) attributes
 * the T5 kernel's 2.0 us/tile as: softmax 36% (RPW_S-serial 32-lane shuffle reductions + Ps smem
 * round-trip), QK 21% (only 4 of 8 warps active, 32-deep dependent mma chains), staging exposure
 * 16%, P.V 6%, barriers 3% — NOT DRAM-bound (per-tile time flat 8k->128k). PX4 therefore:
 *   (a) REGISTER softmax fused into the P.V A-fragment: each P.V warp computes P for its own
 *       16 query rows directly in the mma A layout (quad shfl row-reductions, m/l/corr in regs,
 *       Ps buffer + its ldmatrix + one barrier GONE);
 *   (b) 8-warp QK: the HD-512 contraction splits across two warp groups (hd 0..255 / 256..511)
 *       into SsA+SsB, summed at the softmax read — halves the dependent-chain depth and puts the
 *       4 QK-idle warps to work;
 *   (c) optional TMA staging (PLOW_NV_FA_TMA=1): per-row cp.async.bulk + mbarrier instead of
 *       per-thread cp.async.cg lines (measured A/B; see perf-data/px4-flash-streaming.*).
 * hd256 (sliding) keeps the T5 path byte-identical; PLOW_NV_FA_PX4=0 restores T5 everywhere. */
#ifndef PLOW_NV_FA_PX4
#define PLOW_NV_FA_PX4 1
#endif
#ifndef PLOW_NV_FA_TMA
#define PLOW_NV_FA_TMA 0
#endif
#ifndef PLOW_NV_FA_TMA_ROW_WARP
#define PLOW_NV_FA_TMA_ROW_WARP 0
#endif
#ifndef PLOW_NV_FA_TMA_DESC
#define PLOW_NV_FA_TMA_DESC 0
#endif
#ifndef PLOW_NV_FA_SCORE_SWIZZLE
#define PLOW_NV_FA_SCORE_SWIZZLE 0
#endif
#define FA_PX4_SCORE_STRIDE(BKV) ((BKV) + (PLOW_NV_FA_SCORE_SWIZZLE ? 4 : 0))
#define FA_PX4_SCORE_INDEX(ROW, COL, BKV)                                                           \
    ((ROW) * FA_PX4_SCORE_STRIDE(BKV) +                                                            \
     (PLOW_NV_FA_SCORE_SWIZZLE ? ((COL) ^ ((ROW) & 1)) : (COL)))
#define FA_PX4_ELIGIBLE(HD) (PLOW_NV_FA_PIPE && PLOW_NV_FA_PX4 && (HD) == 512)
/* ---- fp8-KV FAST-prefill staging (beat-fp8-prefill Exp1) ------------------------------------
 * The PIPE=1 cp.async ring cannot dequant e4m3 inline, so the fp8 arm stages RAW e4m3 bytes into
 * an extra pair of uint8 smem tiles (Ks8/Vs8, row stride HD + 16B pad) and dequants stage t to the
 * bf16 Ks/Vs the mma already reads, AFTER its cp_wait, while stage t+1 streams — half the HBM
 * bytes vs the bf16 KV, pipeline structure otherwise unchanged. These extra tiles exist ONLY in
 * the fp8 object (compiled -DPLOW_FP8_KV=1); the bf16 arena (no PLOW_FP8_KV) is byte-identical. */
#if defined(PLOW_FP8_KV)
#define FA_FP8_PAD8 32 /* byte pad per uint8 staging row: multiple of 16 (cp.async line) AND
                        * row stride HD+32 == 32 mod 128 -> the fp8mma u32/uint2 fragment reads
                        * hit banks 8r+2c per half-warp = CONFLICT-FREE (16 was 2-way). */
/* 2 uint8 tiles (K,V), BKV rows x (HD+pad) bytes, rounded up to a float count. */
#define FA_FP8_STAGE_FLOATS(HD, BKV) ((2 * (BKV) * ((HD) + FA_FP8_PAD8) + 3) / 4)
#define FA_FP8_PAD8_K FA_FP8_PAD8
#else
#define FA_FP8_STAGE_FLOATS(HD, BKV) 0
#define FA_FP8_PAD8_K 32
#endif
/* ---- fp8 QK^T mma (beat-fp8-mma Lever A, fp8-KV arm only) -----------------------------------
 * The NO-GO root cause was dequant-to-bf16 ON the critical path. Lever A deletes the K half of
 * it: the QK^T runs as mma.m16n8k32.e4m3 (2x rate, half the dependent-chain depth) consuming the
 * RAW e4m3 Ks8 tile directly — no dequantK pass, no dequant barrier. Q is quantized per-row to a
 * new Qs8 tile ONCE per q-tile (amortized over the whole KV loop); the row scale multiplies the
 * score with the existing per-column k-scale. The bf16 Ks tile is DEAD in this arm and its smem
 * is re-used for Qs8 [BQ][HD+PAD8] + qsc[BQ] f32 (net +96 floats at hd512/BQ32/BKV16). V still
 * dequants to bf16 for the P.V mma (fp8 P.V needs BKV=32 to fill k32 — Lever C/D). Compiled only
 * into fp8 objects (-DPLOW_FP8_KV=1) and gated: -DPLOW_NV_FA_FP8MMA=0 restores the NO-GO arm. */
#ifndef PLOW_NV_FA_FP8MMA
#if defined(PLOW_FP8_KV)
#define PLOW_NV_FA_FP8MMA 1
#else
#define PLOW_NV_FA_FP8MMA 0
#endif
#endif
/* fp8mma V-dequant: OWN-BYTES, barrier-free. stageV ownership is per-thread (thread T stages
 * 16B lines L = T, T+256, ...), so after ITS OWN cp.async wait each thread dequants exactly the
 * bytes it staged — no visibility barrier needed before the dequant, and the post-softmax
 * __syncthreads publishes the bf16 Vs for the P.V ldmatrix. This puts the fp8 arm at the SAME
 * 4 barriers/tile as bf16 (the NO-GO arm paid 5 + a serialized block-wide dequant pass; a
 * per-warp fused variant was also measured SLOWER — 2x duplicated conversions serial in front
 * of each warp's ldmatrix). */
/* DIAGNOSTIC bitmask (microbench-only, default 0 = full kernel; NEVER set on a shipped build —
 * nonzero bits break numerics on purpose to attribute the fp8mma arm's per-tile cost):
 * bit0 skip dequantV+barrier; bit1 skip the per-q-tile Q quant; bit2 skip QK mma+store;
 * bit3 skip scale staging + vsc fold. */
#if PLOW_NV_FA_FP8MMA && defined(PLOW_FP8_KV)
#if PLOW_NV_FA_TMA
#error "PLOW_NV_FA_FP8MMA is cp.async-staging only (the TMA arm stages bf16 Ks)"
#endif
/* Qs8 bytes + qsc f32 + per-tile ksc/vsc staging (BKV f32 each), replacing the dead bf16 Ks
 * tile in the fp8mma arm. */
#define FA_PX4_KS_OR_Q8_FLOATS(HD, BQ, BKV)                                                         \
    (((BQ) * ((HD) + FA_FP8_PAD8) + 3) / 4 + (BQ) + 2 * (BKV))
#else
#define FA_PX4_KS_OR_Q8_FLOATS(HD, BQ, BKV) (((BKV) * ((HD) + FA_PRE_PAD) + 1) / 2)
#endif
/* px4 smem: mbar[2] u64 (4 floats, present in both staging arms so the layout is A/B-stable) +
 * SsA/SsB [BQ][BKV] f32 + Qs[BQ][HD+PAD] + Ks/Vs[BKV][HD+PAD] bf16. No Ps, no m/l/corr arrays.
 * fp8 (PLOW_FP8_KV) additionally reserves the raw-e4m3 Ks8/Vs8 staging pair; the fp8mma arm
 * (PLOW_NV_FA_FP8MMA) swaps the dead bf16 Ks for Qs8+qsc (FA_PX4_KS_OR_Q8_FLOATS). */
#define FA_PX4_SMEM_FLOATS(HD, BQ, BKV)                                                             \
    (4 + 2 * (BQ) * FA_PX4_SCORE_STRIDE(BKV) +                                                      \
     ((BQ) * ((HD) + FA_PRE_PAD) + (BKV) * ((HD) + FA_PRE_PAD) + 1) / 2 +                           \
     FA_PX4_KS_OR_Q8_FLOATS(HD, BQ, BKV) + FA_FP8_STAGE_FLOATS(HD, BKV))
#define FA_PX4_TMA_DESC_SMEM_FLOATS(HD, BQ, BKV)                                                    \
    (((4 + 2 * (BQ) * FA_PX4_SCORE_STRIDE(BKV) +                                                   \
       ((BQ) * ((HD) + FA_PRE_PAD) + 1) / 2 + 255) &                                               \
      ~255) +                                                                                       \
     (BKV) * (HD))
/* ---- PX-8: e4m3 P.V at BKV=32 (perf-data/px8-flash-fp8-pv.md) --------------------------------
 * The px4 fp8mma arm runs QK as mma.m16n8k32.e4m3 but dequants V to fp16 for a m16n8k16 P.V, so
 * the P.V costs 4x the tensor-core time of the QK for the same MACs. PX-8 makes it e4m3 too:
 * BKV 16 -> 32 fills the k32, V stays RAW e4m3 in smem (the dequant pass is deleted outright) and
 * the B operand comes out of fa_ldmatrix_x2_trans_b8 off a permuted-row V tile.
 *
 * NOT BQ=64. PX-7 Result 5 bundled BQ=64 into this change; it does not fit. oacc is
 * BQ*HD/(WARPS*32) f32 per lane = 64 at BQ=32 and 128 at BQ=64 (PLOW_NV_THREADS is fixed at 256),
 * measured +64 registers, which puts this arm past the 255 cap and spills accumulators that are
 * live across the whole KV loop. BQ=64 at hd512 needs a 512-thread block.
 *
 * DEFAULT 0: sm_120a-only (8-bit ldmatrix) and it changes numerics (P is quantised to e4m3), so it
 * is opt-in. -DPLOW_NV_FA_FP8PV=1 on an fp8 object with the fp8mma arm selects it. */
#if PLOW_NV_FA_FP8PV && !(PLOW_NV_FA_FP8MMA && defined(PLOW_FP8_KV) && PLOW_NV_FA_PIPE)
#error "PLOW_NV_FA_FP8PV needs the fp8mma arm: -DPLOW_FP8_KV=1 with PLOW_NV_FA_PIPE=1"
#endif
#define FA_PX8_ELIGIBLE(HD) (PLOW_NV_FA_FP8PV && (HD) == 512)
/* mbar[2] (kept for layout stability) + SsA/SsB + Qs bf16 + qsc + ksc + vsc + Qs8 + Ks8 + Vs8.
 * No bf16 Ks and no bf16 Vs at all — this arm never materialises a dequanted K or V. */
#define FA_PX8_SMEM_FLOATS(HD, BQ, BKV)                                                             \
    (4 + 2 * (BQ) * (BKV) + ((BQ) * ((HD) + FA_PRE_PAD) + 1) / 2 + (BQ) + 2 * (BKV) +                \
     ((BQ) * ((HD) + FA_FP8_PAD8_K) + 3) / 4 + 2 * (((BKV) * ((HD) + FA_FP8_PAD8_K) + 3) / 4))

/* ---- PX-23: the hd256 SLIDING-layer fp8 fast prefill arm ------------------------------------
 * An ALL-LAYER e4m3 packet (what vLLM ships by default) emits hd256 FLASH_PREFILL_FP8, and until
 * this arm existed the PIPE=1 fp8 object trapped on it — so the whole packet fell to the PIPE=0
 * synchronous-staging path at 176 s of prefill per 127k request (PX-20 §4d) against 34.9 s for the
 * same model at bf16. That one missing arm is the whole of PX-20's 7.61x conc-8 gap.
 *
 * It is a RETILE, not an instantiation of px4. Two reasons, both measured before any body was
 * written (perf-data/px23-hd256-fp8-prefill.md):
 *   (1) FA_PX4_SMEM_FLOATS(256,64,32) claims 104,464 B against a 101,376 B optin cap. The naive
 *       retile does not fail at COMPILE time — it fails as a refused module load at serve time.
 *   (2) px4's 8-warp QK grid splits HD in half (2 x 2 x 2) only because at BQ=32/BKV=16 the
 *       query x kv tile is 4 warp-blocks and it needs 8. At BQ=64/BKV=32 that tile is 4 x 4, so
 *       the hd split — and with it SsB and the SsA+SsB add at every softmax read — is dead weight.
 *
 * BQ=64 (not px4's 32) costs exactly what the shipped arm already pays: oacc is BQ*HD/THREADS f32
 * per lane = 64 at BOTH hd512/BQ32 and hd256/BQ64. PX-8 Result 3's BQ=64 register wall (128
 * f32/lane) was an hd512 property, not a BQ property. BQ=64 doubles arithmetic intensity per KV
 * byte (2*BQ FLOP/B), which matters here in a way it did not for px4: the sliding layers re-read a
 * whole `window` of KV per q-tile, so unlike PX-8's full-attention arm this one IS traffic-exposed.
 * BKV=32 halves the tile count, hence half the barriers and half the loop floor (PX-8 Result 10
 * puts loop+barrier at 18% and cp.async exposure at 24.5% of the hd512 fp8 arm).
 *
 * smem: px4 carries a bf16 Qs tile that is DEAD in the fp8mma arm — Q is staged bf16 only to be
 * read straight back by the per-q-tile quant, after which nothing reads it. px23 drops it and
 * quantizes Q out of REGISTERS straight from gmem. Layout: Ss | Vs | qsc | ksc | vsc | Qs8 | Ks8 |
 * Vs8 = 60,416 B at (256,64,32) — 40% under the cap AND under the fp8 object's existing 89,104 B
 * px4 claim, so PLOW_NV_PRE_A does not move and the shipped arena is unchanged.
 *
 * Qs8 is [BQ*HD] bytes in A-FRAGMENT order with NO row pad: it is a pure fragment array indexed
 * ((qm*KSTEPS8 + kf) << 9) + lane*16, never a [row][col] tile. */
#define FA_PX23_ELIGIBLE(HD)                                                                        \
    (PLOW_NV_FA_PIPE && PLOW_NV_FA_PX4 && PLOW_NV_FA_FP8MMA && (HD) == 256)
#define FA_PX23_SMEM_FLOATS(HD, BQ, BKV)                                                            \
    ((BQ) * (BKV) + ((BKV) * ((HD) + FA_PRE_PAD) + 1) / 2 + (BQ) + 2 * (BKV) +                      \
     ((BQ) * (HD) + 3) / 4 + FA_FP8_STAGE_FLOATS(HD, BKV))
/* NOTE: the raw-e4m3 staging pair exists ONLY in the px4 (hd512 PIPE=1) arm. The generic arm
 * never stages e4m3 smem tiles — PIPE=0 dequants inline from gmem, and the PIPE=1 generic
 * kernel has no fp8 arm — so its arena must NOT carry FA_FP8_STAGE_FLOATS: with it, the
 * hd256 (BQ64/BKV32) claim crosses the 99 KiB opt-in cap and the cooperative prefill grid
 * collapses to 0 blocks (FATAL: prefill grid 0). */
/* PX-8 runs the hd512 arm at BKV=32, so its claim is taken at (BQ, 2*BKV) and the arena is the max
 * of the two (the object still carries px4 for the A/B). 94,096 B at BQ32/BKV32 vs px4's 89,104 —
 * both are occ-1 and both fit the 101,376 B cap. */
#define FA_PX8_CLAIM(HD, BQ, BKV)                                                                   \
    (FA_PX8_ELIGIBLE(HD) ? FA_PX8_SMEM_FLOATS(HD, BQ, 2 * (BKV)) : 0)
#define FA_PRE_SMEM_BASE(HD, BQ, BKV)                                                               \
    (FA_PX4_ELIGIBLE(HD)                                                                            \
         ? (FA_PX8_CLAIM(HD, BQ, BKV) > FA_PX4_SMEM_FLOATS(HD, BQ, BKV)                             \
                ? FA_PX8_CLAIM(HD, BQ, BKV)                                                         \
                : FA_PX4_SMEM_FLOATS(HD, BQ, BKV))                                                  \
         : ((BQ) * (BKV) + 3 * (BQ) + (FA_PRE_BF16(HD, BQ, BKV) + 1) / 2))
/* ---- sm_90a FORK: the hd256 prefill arm runs on warpgroup MMA ------------------------------
 * op_attention_sm90.cuh replaces d_flash_prefill's per-tile math for the shapes it claims
 * (FA_SM90_WG_ELIGIBLE — today only <256,64,32>) with the oracle-validated wgmma flash prefill.
 * Its 128B-swizzled operand tiles + a 2-deep K/V pipeline claim more smem than the mma.sync
 * layout, so the arena high-water mark takes the max. Everything else — hd512/px4, the PIPE=0
 * fp8-KV arm, and every sm_120a build — is untouched and byte-identical. */
#if defined(PLOW_NV_HOPPER)
#include "op_attention_sm90.cuh"
#include "op_attention_sm90_v3.cuh"
/* Single-stage BF16 WGMMA never dispatches the legacy layout. */
#define FA_PRE_SMEM_FLOATS(HD, BQ, BKV)                                                             \
    (FA_SM90_WG_ELIGIBLE(HD, BQ, BKV) && PLOW_NV_FA_PIPE                                            \
         ? ((FA_SM90_STAGES(HD, BKV) == 1 ||                                                      \
             FA_SM90_PRE_FLOATS(HD, BQ, BKV) > FA_PRE_SMEM_BASE(HD, BQ, BKV))                       \
                ? FA_SM90_PRE_FLOATS(HD, BQ, BKV)                                                   \
                : FA_PRE_SMEM_BASE(HD, BQ, BKV))                                                    \
         : FA_PRE_SMEM_BASE(HD, BQ, BKV))
#else
#define FA_PRE_SMEM_FLOATS(HD, BQ, BKV) FA_PRE_SMEM_BASE(HD, BQ, BKV)
#endif

#if !PLOW_NV_FA_PIPE
template <int HD, int BQ, int BKV, bool FP8KV = false>
__device__ void d_flash_prefill(float* __restrict__ Opart, float* __restrict__ mlpart,
                                const __nv_bfloat16* __restrict__ Q,
                                const __nv_bfloat16* __restrict__ K,
                                const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ O,
                                unsigned seq_q, unsigned seq_kv, unsigned n_head, unsigned n_kv_head,
                                unsigned q_pos0, unsigned window, unsigned nsplit,
                                unsigned kv_stride, unsigned kv_mask, float scale, unsigned slice,
                                unsigned nblk, float* lds,
                                const float* __restrict__ k_scale = nullptr,
                                const float* __restrict__ v_scale = nullptr,
                                const unsigned* __restrict__ span = nullptr) {
    KV_ILV_TRAP();
    /* `span` (MmSpanExtent, indexed by this call's query row): row r also attends keys up to
     * min(q + span[r], seq_kv - 1), i.e. the rest of its media item. Null = causal. */
    static_assert(HD % 32 == 0, "HD must be a multiple of the warp width");
    static_assert(HD % 16 == 0 && BQ % 16 == 0 && BKV % 16 == 0, "mma m16n8k16 tiling");
    constexpr int PAD = FA_PRE_PAD;
    /* QK^T tensor-core grid. */
    constexpr int WQK_N = 2;                      /* kv warp columns */
    constexpr int WQK_M = BQ / 16;                /* query warp rows (each owns 16 query rows) */
    constexpr int WN = BKV / WQK_N;               /* kv cols per warp (multiple of 8) */
    constexpr int NJ = WN / 8;                    /* n8 sub-tiles per warp */
    constexpr int KSTEPS = HD / 16;               /* k16 contraction steps */
    static_assert(WN % 8 == 0, "kv cols per warp must be a multiple of 8");
    static_assert(WQK_M * WQK_N <= (int)PLOW_NV_WARPS, "QK warp grid exceeds the block");
    /* P.V tensor-core grid (T4): split HD across warps, each owns 16 query x HDW hd (64 f32 acc/lane). */
    constexpr int WPV_M = BQ / 16;                     /* query warp rows */
    constexpr int WPV_N = (int)PLOW_NV_WARPS / WPV_M;  /* hd warp cols */
    constexpr int HDW = HD / WPV_N;                    /* hd slice per warp (128 at both hd256/hd512) */
    constexpr int NJ_PV = HDW / 8;                     /* n8 hd sub-tiles per warp */
    constexpr int KSTEPS_PV = BKV / 16;                /* k16 contraction over kv */
    static_assert(WPV_M * WPV_N == (int)PLOW_NV_WARPS, "P.V grid must use all warps");
    static_assert(HD % WPV_N == 0 && HDW % 8 == 0, "hd slice must be a multiple of 8");
    /* Softmax phase: each warp owns RPW_S query rows. BKV <= 32: one lane per kv column.
     * BKV > 32: each lane owns BKV/32 columns spaced by 32, reduced locally before the warp op. */
    constexpr int RPW_S = BQ / (int)PLOW_NV_WARPS;
    constexpr int SOFT_COLS = BKV > 32 ? BKV / 32 : 1;
    static_assert(BKV <= 64, "softmax reduction supports at most 2 kv cols per lane");
    static_assert(BKV <= 32 || BKV % 32 == 0, "BKV > 32 must be a multiple of 32");

    float* Ss = lds;                                       /* [BQ][BKV] scaled scores */
    float* m_arr = Ss + BQ * BKV;                          /* [BQ] running max (log2 domain) */
    float* l_arr = m_arr + BQ;                             /* [BQ] running denom */
    float* corr_arr = l_arr + BQ;                          /* [BQ] this-tile rescale factor */
    __nv_bfloat16* Qs = (__nv_bfloat16*)(corr_arr + BQ);   /* [BQ][HD+PAD] */
    __nv_bfloat16* KsT = Qs + BQ * (HD + PAD);             /* [HD][BKV+PAD] transposed K */
    __nv_bfloat16* Vs = KsT + HD * (BKV + PAD);            /* [BKV][HD+PAD] */
    __nv_bfloat16* Ps = Vs + BKV * (HD + PAD);             /* [BQ][BKV+PAD] softmax probs (P.V A operand) */

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const unsigned gqa = n_head / n_kv_head;
    const unsigned n_qt = (seq_q + BQ - 1) / BQ;
    const unsigned n_work = n_qt * n_head * nsplit;
    const float lscale = FA_SCALE(scale);
    /* This warp's QK tile origin (query row base, kv col base) — only WQK_M*WQK_N warps are active. */
    const int qk_wm = warp / WQK_N, qk_wn = warp % WQK_N;
    const bool qk_active = warp < WQK_M * WQK_N;
    /* This warp's P.V tile origin (query row base, hd col base) — all warps active. */
    const int pv_wm = warp / WPV_N, pv_wn = warp % WPV_N;

    for (unsigned w = slice; w < n_work; w += nblk) {
        const unsigned sp = w % nsplit;
        const unsigned h = (w / nsplit) % n_head;
        const unsigned qt = w / (nsplit * n_head);
        const unsigned q0 = qt * BQ;
        const unsigned hkv = h / gqa;

        /* This split's KV slice [lo, hi). Causal/sliding masks trim it per row. */
        const unsigned per = (seq_kv + nsplit - 1) / nsplit;
        const unsigned lo = sp * per;
        const unsigned hi = (lo + per < seq_kv) ? (lo + per) : seq_kv;

        const __nv_bfloat16* Qh = Q + (size_t)q0 * n_head * HD + (size_t)h * HD;
        const __nv_bfloat16* Kb = K + (size_t)hkv * kv_stride * HD;
        const __nv_bfloat16* Vb = V + (size_t)hkv * kv_stride * HD;
        /* fp8-KV: byte bases + per-row scale slice (unused on the bf16 instantiation). */
        const unsigned char* Kb8 = (const unsigned char*)K + (size_t)hkv * kv_stride * HD;
        const unsigned char* Vb8 = (const unsigned char*)V + (size_t)hkv * kv_stride * HD;
        /* Offset only on FP8KV — null+offset on the bf16 arm is UB (see the decode flash note). */
        const float* ksc = nullptr;
        const float* vsc = nullptr;
        if constexpr (FP8KV) {
            ksc = k_scale + (size_t)hkv * kv_stride;
            vsc = v_scale + (size_t)hkv * kv_stride;
        }

        __syncthreads(); /* previous item's Qs/KsT/Vs reads done before restage */
        /* Stage this q-tile's Q (one head) resident (vectorized 16B = 8 bf16). */
        {
            constexpr int VEC_Q = HD / 8;
            for (int vidx = tid; vidx < BQ * VEC_Q; vidx += (int)PLOW_NV_THREADS) {
                const int r = vidx / VEC_Q, c = (vidx % VEC_Q) * 8;
                uint4 qv = make_uint4(0u, 0u, 0u, 0u);
                if (q0 + (unsigned)r < seq_q)
                    qv = *(const uint4*)(Qh + (size_t)r * n_head * HD + c);
                *(uint4*)(Qs + r * (HD + PAD) + c) = qv;
            }
        }
        __syncthreads();

        /* O accumulator: register-resident mma f32 fragment, this warp's 16(query) x HDW(hd) tile. */
        float oacc[NJ_PV][4];
#pragma unroll
        for (int nj = 0; nj < NJ_PV; nj++)
#pragma unroll
            for (int e = 0; e < 4; e++) oacc[nj][e] = 0.0f;
        /* Online-softmax state is smem-resident (the phases own different warp partitions). */
        for (int r = tid; r < BQ; r += (int)PLOW_NV_THREADS) {
            m_arr[r] = FA_NEG_INF;
            l_arr[r] = 0.0f;
        }
        __syncthreads();

        /* Newest absolute query position in this q-tile (upper bound; pad rows are dropped in the
         * epilogue). Drives whole-tile skips so a sliding layer is O(window), not O(ctx). */
        const int qabs_max = (int)(q_pos0 + q0 + BQ - 1);
        /* Exclusive key bound of the tile: span rows reach past the diagonal. Their bound is
         * monotone in the row (a span's rows share one end), so the last real row has the max. */
        int kv_end = qabs_max + 1;
        if (span) {
            const unsigned last = (q0 + BQ < seq_q ? q0 + BQ : seq_q) - 1;
            const int reach = (int)min(q_pos0 + last + 1 + span[last], seq_kv);
            if (reach > kv_end) kv_end = reach;
        }
        /* Jump straight to the first attended tile on a sliding layer: the OLDEST query in the tile
         * (qabs_min = q_pos0+q0) attends nothing below qabs_min-window+1, so start the loop there.
         * Align down to BKV, never below `lo`. The union of every query's window over the tile is the
         * CONTIGUOUS range [qabs_min-window+1, qabs_max], so from eff_lo up to the causal break every
         * tile is attended by SOME query — per-row masking (softmax phase) drops the rest. */
        unsigned eff_lo = lo;
        if (window) {
            const long wfloor = (long)q_pos0 + q0 - (long)window + 1;
            if (wfloor > (long)lo) eff_lo = ((unsigned)wfloor / BKV) * (unsigned)BKV;
        }
        for (unsigned kv0 = eff_lo; kv0 < hi; kv0 += BKV) {
            /* CAUSAL: once a KV tile starts beyond the newest query, no later tile is attended. */
            if ((int)kv0 >= kv_end) break;
            /* NO per-tile sliding skip here: the earlier "skip a tile below the NEWEST query's window
             * floor (qabs_max - (kv0+BKV-1) >= window)" was WRONG — it dropped tiles the OLDER queries
             * in the tile still attend (the trailing-window edge, ~BQ positions), silently corrupting
             * every sliding layer. It was masked by a degenerate oracle ref; the fixed ref catches it. */
            /* Stage a KV tile out of the RING cache: K TRANSPOSED into KsT[hd][kv] (the mma B
             * operand layout), V natural into Vs[kv][hd] (the FFMA P.V layout). */
            const unsigned kv_b0 = plow_kv_row(kv0, kv_mask);
            if constexpr (FP8KV) {
                /* Vectorized 8B e4m3 loads + fp8w2_to_f32 dequant + 16B Vs store. */
                constexpr int VEC_KV = HD / 8;
                for (int vidx = tid; vidx < BKV * VEC_KV; vidx += (int)PLOW_NV_THREADS) {
                    const int r = vidx / VEC_KV, c = (vidx % VEC_KV) * 8;
                    const unsigned kv = kv0 + (unsigned)r;
                    __nv_bfloat16 kk[8], vv[8];
                    if (kv < hi) {
                        const size_t row = (size_t)plow_kv_step(kv_b0 + (unsigned)r, kv_mask);
                        float kf[8], vf[8];
                        fp8w2_to_f32(*(const uint2*)(Kb8 + row * HD + c), kf);
                        fp8w2_to_f32(*(const uint2*)(Vb8 + row * HD + c), vf);
                        const float ks = ksc[row], vs = vsc[row];
#pragma unroll
                        for (int i = 0; i < 8; i++) {
                            kk[i] = __float2bfloat16(kf[i] * ks);
                            vv[i] = __float2bfloat16(vf[i] * vs);
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; i++) {
                            kk[i] = __float2bfloat16(0.f);
                            vv[i] = __float2bfloat16(0.f);
                        }
                    }
                    *(uint4*)(Vs + r * (HD + PAD) + c) = *(const uint4*)vv;
#pragma unroll
                    for (int i = 0; i < 8; i++) KsT[(c + i) * (BKV + PAD) + r] = kk[i];
                }
            } else {
                for (int idx = tid; idx < BKV * HD; idx += (int)PLOW_NV_THREADS) {
                    int r = idx / HD, c = idx % HD;
                    unsigned kv = kv0 + (unsigned)r;
                    __nv_bfloat16 kk = __float2bfloat16(0.f), vv = __float2bfloat16(0.f);
                    if (kv < hi) {
                        const size_t row = (size_t)plow_kv_step(kv_b0 + (unsigned)r, kv_mask);
                        kk = Kb[row * HD + c];
                        vv = Vb[row * HD + c];
                    }
                    KsT[c * (BKV + PAD) + r] = kk;
                    Vs[r * (HD + PAD) + c] = vv;
                }
            }
            __syncthreads();

            /* S = Q.K^T for this tile via mma.sync tensor cores, scaled, written to Ss[BQ][BKV]. */
            if (qk_active) {
                float acc[NJ][4];
#pragma unroll
                for (int nj = 0; nj < NJ; nj++)
#pragma unroll
                    for (int e = 0; e < 4; e++) acc[nj][e] = 0.f;
#pragma unroll
                for (int kf = 0; kf < KSTEPS; kf++) {
                    unsigned af[4];
                    fa_ldmatrix_x4(af, &Qs[(qk_wm * 16 + (lane % 16)) * (HD + PAD) +
                                          kf * 16 + (lane / 16) * 8]);
                    unsigned bf[NJ][2];
#pragma unroll
                    for (int nj = 0; nj < NJ; nj++)
                        fa_ldmatrix_x2_trans(bf[nj], &KsT[(kf * 16 + (lane % 16)) * (BKV + PAD) +
                                                          qk_wn * WN + nj * 8]);
#pragma unroll
                    for (int nj = 0; nj < NJ; nj++) fa_mma(acc[nj], af, bf[nj], acc[nj]);
                }
#pragma unroll
                for (int nj = 0; nj < NJ; nj++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        int qr = qk_wm * 16 + (lane / 4) + (e / 2) * 8;
                        int kc = qk_wn * WN + nj * 8 + (lane % 4) * 2 + (e % 2);
                        Ss[qr * BKV + kc] = acc[nj][e] * lscale;
                    }
            }
            __syncthreads();

            const unsigned rmax = (hi - kv0 < (unsigned)BKV) ? (hi - kv0) : (unsigned)BKV;

            /* SOFTMAX phase: each warp owns RPW_S query rows. When BKV <= 32, lane == kv column
             * (original path). When BKV == 64, each lane owns 2 kv columns (lane and lane+32),
             * reduced locally before the warp max/sum. */
#pragma unroll
            for (int rr = 0; rr < RPW_S; rr++) {
                const int row = warp * RPW_S + rr;
                const int qabs = (int)(q_pos0 + q0 + row);
                int lim = qabs + 1;
                if (span && q0 + row < seq_q)
                    lim = max(lim, (int)min(q_pos0 + q0 + row + 1 + span[q0 + row], seq_kv));
                float sv[SOFT_COLS];
                bool active[SOFT_COLS];
#pragma unroll
                for (int sc = 0; sc < SOFT_COLS; sc++) {
                    sv[sc] = FA_NEG_INF;
                    active[sc] = false;
                    const unsigned col = lane + sc * 32;
                    if (col < rmax) {
                        const int kv = (int)kv0 + col;
                        bool masked = (kv >= lim);
                        if (window && kv <= qabs) masked |= ((unsigned)(qabs - kv) >= window);
                        if (!masked) { sv[sc] = Ss[row * BKV + col]; active[sc] = true; }
                    }
                }
                float local_max = sv[0];
#pragma unroll
                for (int sc = 1; sc < SOFT_COLS; sc++) local_max = fmaxf(local_max, sv[sc]);
                const float rowmax = warp_max32(local_max);
                const float m_old = m_arr[row];
                const float m_new = fmaxf(m_old, rowmax);
                const float corr = (m_old == FA_NEG_INF) ? 0.0f : FA_EXP(m_old - m_new);
                float psum = 0.0f;
#pragma unroll
                for (int sc = 0; sc < SOFT_COLS; sc++) {
                    const unsigned col = lane + sc * 32;
                    const float p = (active[sc] && m_new != FA_NEG_INF)
                                      ? FA_EXP(sv[sc] - m_new) : 0.0f;
                    if (col < (unsigned)BKV)
                        Ps[row * (BKV + PAD) + col] = __float2bfloat16(p);
                    psum += p;
                }
                const float rowsum = warp_sum32(psum);
                if (lane == 0) {
                    l_arr[row] = l_arr[row] * corr + rowsum;
                    m_arr[row] = m_new;
                    corr_arr[row] = corr;
                }
            }
            __syncthreads();

            /* P.V phase: O += P.V via mma.sync tensor cores. This warp owns 16 query x HDW hd. First
             * rescale the O accumulator fragment by the per-query-row corr (D-frag row = pv_wm*16 +
             * lane/4 for e in {0,1}, +8 for e in {2,3}). Then A = P (Ps, ldmatrix.x4), B = V (Vs
             * natural, ldmatrix.x2.trans — same operand layout as QK's K^T load). */
            {
                const float c_lo = corr_arr[pv_wm * 16 + (lane >> 2)];
                const float c_hi = corr_arr[pv_wm * 16 + (lane >> 2) + 8];
#pragma unroll
                for (int nj = 0; nj < NJ_PV; nj++) {
                    oacc[nj][0] *= c_lo;
                    oacc[nj][1] *= c_lo;
                    oacc[nj][2] *= c_hi;
                    oacc[nj][3] *= c_hi;
                }
#pragma unroll
                for (int kf = 0; kf < KSTEPS_PV; kf++) {
                    unsigned af[4];
                    fa_ldmatrix_x4(af, &Ps[(pv_wm * 16 + (lane % 16)) * (BKV + PAD) +
                                          kf * 16 + (lane / 16) * 8]);
#pragma unroll
                    for (int nj = 0; nj < NJ_PV; nj++) {
                        unsigned bf[2];
                        fa_ldmatrix_x2_trans(bf, &Vs[(kf * 16 + (lane % 16)) * (HD + PAD) +
                                                     pv_wn * HDW + nj * 8]);
                        fa_mma(oacc[nj], af, bf, oacc[nj]);
                    }
                }
            }
            __syncthreads();
        }

        /* Epilogue. The O accumulator is the mma D fragment: element (nj,e) maps to query row
         * pv_wm*16 + lane/4 + (e/2)*8 and hd pv_wn*HDW + nj*8 + (lane%4)*2 + (e%2). nsplit>1: emit
         * UNNORMALISED partials for d_flash_merge. nsplit==1: normalise by l and write the bf16. */
#pragma unroll
        for (int nj = 0; nj < NJ_PV; nj++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const unsigned qrow = (unsigned)(pv_wm * 16 + (lane >> 2) + (e >> 1) * 8);
                const unsigned qabs_row = q0 + qrow;
                if (qabs_row >= seq_q) continue;
                const int hd = pv_wn * HDW + nj * 8 + (lane & 3) * 2 + (e & 1);
                if (nsplit > 1) {
                    Opart[((size_t)(qabs_row * n_head + h) * nsplit + sp) * HD + hd] = oacc[nj][e];
                } else {
                    const float lv = l_arr[qrow];
                    const float inv = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                    O[(size_t)(qabs_row * n_head + h) * HD + hd] = __float2bfloat16(oacc[nj][e] * inv);
                }
            }
        /* ml partials (nsplit>1): one write per query row, from the smem-resident (m,l). */
        if (nsplit > 1) {
            for (int qrow = tid; qrow < BQ; qrow += (int)PLOW_NV_THREADS) {
                const unsigned qabs_row = q0 + (unsigned)qrow;
                if (qabs_row >= seq_q) continue;
                float* ml = mlpart + ((size_t)(qabs_row * n_head + h) * nsplit + sp) * 2;
                ml[0] = m_arr[qrow];
                ml[1] = l_arr[qrow];
            }
        }
        /* No barrier needed here: the next work item restages behind its own leading __syncthreads,
         * which also fences these epilogue reads of the m/l smem before the next softmax rewrites it. */
    }
}
#else /* PLOW_NV_FA_PIPE — cp.async KV-stream pipeline (T5 L1). See the fa_cp_* header. */

/* ---- PX-4 TMA (cp.async.bulk + mbarrier) staging helpers (sm_120 single-CTA TMA, rtx-01 §1) - */
__device__ __forceinline__ void fa_mbar_init(void* bar, unsigned count) {
    unsigned s = (unsigned)__cvta_generic_to_shared(bar);
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(s), "r"(count));
}
__device__ __forceinline__ void fa_mbar_expect_tx(void* bar, unsigned bytes) {
    unsigned s = (unsigned)__cvta_generic_to_shared(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" ::"r"(s), "r"(bytes));
}
__device__ __forceinline__ void fa_mbar_wait(void* bar, unsigned parity) {
    unsigned s = (unsigned)__cvta_generic_to_shared(bar);
    asm volatile("{\n\t.reg .pred P%=;\n"
                 "LAB%=:\n\tmbarrier.try_wait.parity.shared.b64 P%=, [%0], %1;\n"
                 "\t@!P%= bra LAB%=;\n\t}\n" ::"r"(s), "r"(parity));
}
/* One contiguous gmem row -> smem burst; completion counted on `bar` (expect_tx set by caller). */
__device__ __forceinline__ void fa_cp_bulk_g2s(void* smem_dst, const void* gmem_src, unsigned bytes,
                                               void* bar) {
    unsigned d = (unsigned)__cvta_generic_to_shared(smem_dst);
    unsigned b = (unsigned)__cvta_generic_to_shared(bar);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1], %2, [%3];\n" ::"r"(d), "l"(gmem_src), "r"(bytes), "r"(b)
                 : "memory");
}

__device__ __forceinline__ void fa_cp_bulk_tensor_3d_g2s(
    void* smem_dst, const void* map, int x, int y, int z, void* bar) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(smem_dst);
    const unsigned b = (unsigned)__cvta_generic_to_shared(bar);
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];\n" ::
                     "r"(d), "l"(map), "r"(x), "r"(y), "r"(z), "r"(b)
                 : "memory");
}

template <int HD, int BKV>
__device__ __forceinline__ __nv_bfloat16* fa_tma_sw128_at(
    __nv_bfloat16* base, int row, int col) {
    const int col64 = col & 63;
    const int chunk = (col64 >> 3) ^ (row & 7);
    return base + (col >> 6) * BKV * 64 + row * 64 + chunk * 8 + (col64 & 7);
}

template <int HD, int BKV>
__device__ __forceinline__ const __nv_bfloat16* fa_tma_sw128_at(
    const __nv_bfloat16* base, int row, int col) {
    return fa_tma_sw128_at<HD, BKV>(const_cast<__nv_bfloat16*>(base), row, col);
}

/* PX-4 hd512 FULL-layer body. Same contract as d_flash_prefill (dispatched from it).
 * TMA_DESC stages K/V through rank-3 tensor maps into the 128-byte-swizzled fragment layout;
 * the QK, softmax, and PV arithmetic order is unchanged.
 * FP8KV (beat-fp8-prefill Exp1): the K/V cache is e4m3 (1 byte/elem) + a PER-ROW f32 dequant
 * scale. Raw bytes are cp.async-staged into Ks8/Vs8, dequanted (unscaled) to the bf16 Ks/Vs the
 * mma reads; the K-scale post-multiplies the score tile per kv column, the V-scale folds into the
 * P fragment — identical numerics to the PIPE=0 reference arm (d_flash_prefill FP8KV). */
template <int HD, int BQ, int BKV, bool FP8KV = false, int THREADS = PLOW_NV_THREADS,
          bool TMA_DESC = false, bool TMA_ELIDE_CTA_AFTER_WAIT = false,
          bool SNAKE_WORK = false>
__device__ void d_flash_prefill_px4(float* __restrict__ Opart, float* __restrict__ mlpart,
                                    const __nv_bfloat16* __restrict__ Q,
                                    const __nv_bfloat16* __restrict__ K,
                                    const __nv_bfloat16* __restrict__ V,
                                    __nv_bfloat16* __restrict__ O, unsigned seq_q, unsigned seq_kv,
                                    unsigned n_head, unsigned n_kv_head, unsigned q_pos0,
                                    unsigned window, unsigned nsplit, unsigned kv_stride,
                                    unsigned kv_mask, float scale, unsigned slice, unsigned nblk,
                                    float* lds, const float* __restrict__ k_scale = nullptr,
                                    const float* __restrict__ v_scale = nullptr,
                                    const void* tma_maps = nullptr) {
    KV_ILV_TRAP();
    static_assert(HD == 512 && (BQ == 32 || BQ == 64) && BKV == 16,
                  "px4 arm requires the hd512/BKV16 tiling");
    static_assert(THREADS == BQ * 8, "px4 needs one warp per query/kv/hd partition");
    static_assert(!TMA_DESC || (!FP8KV && PLOW_NV_FA_TMA),
                  "descriptor staging requires the BF16 TMA arm");
    static_assert(!TMA_ELIDE_CTA_AFTER_WAIT || TMA_DESC,
                  "post-wait CTA barrier elision requires descriptor TMA");
    constexpr int PAD = FA_PRE_PAD;
    /* QK: 2(khalf) x BQ/16(query groups) x 2(kv halves). */
    constexpr int KSTEPS_H = HD / 2 / 16; /* 16 k16 steps per hd half */
    /* P.V: BQ/16 query-warp-rows x 4 hd-warp-cols; softmax rides this partition. */
    constexpr int WPV_N = 4;
    constexpr int HDW = HD / WPV_N;  /* 128 */
    constexpr int NJ_PV = HDW / 8;   /* 16 */
    constexpr int HCH = HD / 8;      /* 16B cp.async lines per K/V row */
    (void)HCH;

    unsigned long long* mbar = (unsigned long long*)lds; /* [0]=K, [1]=V (TMA arm only) */
    (void)mbar;
    float* SsA = lds + 4; /* [BQ][FA_PX4_SCORE_STRIDE(BKV)] scores, hd 0..255 */
    float* SsB = SsA + BQ * FA_PX4_SCORE_STRIDE(BKV); /* scores, hd 256..511 */
    __nv_bfloat16* Qs = (__nv_bfloat16*)(SsB + BQ * FA_PX4_SCORE_STRIDE(BKV));
    constexpr int PAD8 = FA_FP8_PAD8_K; /* fp8 staging row pad (32; see FA_FP8_PAD8) */
    __nv_bfloat16* Ks;      /* [BKV][HD+PAD] natural (bf16 arms; DEAD under fp8mma) */
    __nv_bfloat16* Vs;      /* [BKV][HD+PAD] natural */
    float* qsc_s;           /* [BQ] per-query-row Q dequant scale (fp8mma arm only) */
    float* ksc_s;           /* [BKV] this tile's K row scales (fp8mma arm only) */
    float* vsc_s;           /* [BKV] this tile's V row scales (fp8mma arm only) */
    unsigned char* Qs8;     /* [BQ][HD+PAD8] e4m3 Q (fp8mma arm only) */
    unsigned char* Ks8;     /* [BKV][HD+PAD8] raw-e4m3 staging (fp8 arms) */
    unsigned char* Vs8;
#if PLOW_NV_FA_FP8MMA && defined(PLOW_FP8_KV)
    if constexpr (FP8KV) {
        /* fp8mma (Lever A): the bf16 Ks tile is DEAD (QK consumes Ks8 raw via mma.e4m3), so its
         * slot holds qsc/ksc/vsc + Qs8. Layout: Qs | Vs | qsc | ksc | vsc | Qs8 | Ks8 | Vs8
         * (== FA_PX4_SMEM_FLOATS). */
        Vs = Qs + BQ * (HD + PAD);
        Ks = nullptr;
        qsc_s = (float*)(Vs + BKV * (HD + PAD));
        ksc_s = qsc_s + BQ;
        vsc_s = ksc_s + BKV;
        Qs8 = (unsigned char*)(vsc_s + BKV);
        Ks8 = Qs8 + BQ * (HD + PAD8);
        Vs8 = Ks8 + BKV * (HD + PAD8);
    } else
#endif
    {
        /* classic layout (bf16 arm, and the NO-GO dequant fp8 arm when PLOW_NV_FA_FP8MMA=0).
         * fp8: raw-e4m3 staging pair, row stride HD + 16B pad, after the bf16 tiles. */
        Ks = Qs + BQ * (HD + PAD);
        Vs = Ks + BKV * (HD + PAD);
        qsc_s = nullptr;
        ksc_s = nullptr;
        vsc_s = nullptr;
        Qs8 = nullptr;
        Ks8 = (unsigned char*)(Vs + BKV * (HD + PAD));
        Vs8 = Ks8 + BKV * (HD + PAD8);
    }
    if constexpr (TMA_DESC) {
        const uintptr_t after_q = reinterpret_cast<uintptr_t>(Qs + BQ * (HD + PAD));
        Ks = reinterpret_cast<__nv_bfloat16*>((after_q + 1023u) & ~uintptr_t(1023u));
        Vs = Ks + BKV * HD;
    }
    (void)qsc_s;
    (void)ksc_s;
    (void)vsc_s;
    (void)Qs8;
    (void)Ks8;
    (void)Vs8;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const unsigned gqa = n_head / n_kv_head;
    const unsigned n_qt = (seq_q + BQ - 1) / BQ;
    const unsigned n_work = n_qt * n_head * nsplit;
    const float lscale = FA_SCALE(scale);
    constexpr int QK_WARPS_PER_HALF = (BQ / 16) * 2;
    const int qk_kh = warp / QK_WARPS_PER_HALF;
    const int qk_wm = (warp % QK_WARPS_PER_HALF) >> 1;
    const int qk_wn = warp & 1;
    const int pv_wm = warp >> 2, pv_wn = warp & 3;
    /* This lane's softmax/P.V ownership: rows r0 / r0+8 of the q-tile, kv cols c0,c0+1,c0+8,c0+9. */
    const int r0 = pv_wm * 16 + (lane >> 2);
    const int c0 = (lane & 3) * 2;

    for (unsigned ordinal = slice, wave = 0; ordinal < n_work;
         ordinal += nblk, ++wave) {
        unsigned w = ordinal;
        if constexpr (SNAKE_WORK) {
            /* Pair the light and heavy causal waves assigned to a CTA. Reversing odd waves
             * changes only the order of independent (query tile, head) work items; each item's
             * BKV16 accumulation order and output address remain unchanged. */
            if (seq_q == 4096u && q_pos0 == 0u && (wave & 1u)) {
                const unsigned wave_base = ordinal - slice;
                const unsigned remaining = n_work - wave_base;
                const unsigned wave_count = remaining < nblk ? remaining : nblk;
                w = wave_base + wave_count - 1u - slice;
            }
        }
        const unsigned sp = w % nsplit;
        const unsigned h = (w / nsplit) % n_head;
        const unsigned qt = w / (nsplit * n_head);
        const unsigned q0 = qt * BQ;
        const unsigned hkv = h / gqa;

        const unsigned per = (seq_kv + nsplit - 1) / nsplit;
        const unsigned lo = sp * per;
        const unsigned hi = (lo + per < seq_kv) ? (lo + per) : seq_kv;

        const __nv_bfloat16* Qh = Q + (size_t)q0 * n_head * HD + (size_t)h * HD;
        const __nv_bfloat16* Kb = K + (size_t)hkv * kv_stride * HD;
        const __nv_bfloat16* Vb = V + (size_t)hkv * kv_stride * HD;
        /* fp8: e4m3 byte bases + per-kv-row scale slices (null on the bf16 instantiation). */
        const unsigned char* Kb8 = (const unsigned char*)K + (size_t)hkv * kv_stride * HD;
        const unsigned char* Vb8 = (const unsigned char*)V + (size_t)hkv * kv_stride * HD;
        const float* ksc = nullptr;
        const float* vsc = nullptr;
        if constexpr (FP8KV) {
            ksc = k_scale + (size_t)hkv * kv_stride;
            vsc = v_scale + (size_t)hkv * kv_stride;
        }

        __syncthreads(); /* previous item's Qs/Ks/Vs/Ss reads done before restage */
        for (int idx = tid; idx < BQ * HD; idx += THREADS) {
            int r = idx / HD, c = idx % HD;
            __nv_bfloat16 v = __float2bfloat16(0.f);
            if (q0 + r < seq_q) v = Qh[(size_t)r * n_head * HD + c];
            Qs[r * (HD + PAD) + c] = v;
        }
#if PLOW_NV_FA_FP8MMA && defined(PLOW_FP8_KV)
        /* fp8mma (Lever A): quantize Q -> e4m3 ONCE per q-tile (amortized over the whole KV loop).
         * THREADS/32 warps x 4 rows each; 8 lanes per row cover HD/8=64 elems.
         * Per-row amax -> qinv, the
         * inverse scale lands in qsc_s and multiplies the score with the k-scale (both factor out
         * of the e4m3 dot exactly as the decode/GEMM w8a8 scales do). Zero rows (pad) => qinv 0 =>
         * stored bytes 0, scale 0 — masked columns aside, a zero Q row yields zero scores. */
        if constexpr (FP8KV) {
            __syncthreads(); /* Qs staged by ALL threads visible before the quant read */
            const int qr = warp * 4 + (lane >> 3);
            const int le = lane & 7;
            const int cb = le * (HD / 8);
            float amax = 0.0f;
            for (int e = 0; e < HD / 8; e++)
                amax = fmaxf(amax, fabsf(__bfloat162float(Qs[qr * (HD + PAD) + cb + e])));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            const float qinv = (amax > 0.0f) ? (PLOW_FP8_E4M3_MAX / amax) : 0.0f;
            if (le == 0) qsc_s[qr] = amax * (1.0f / PLOW_FP8_E4M3_MAX);
            /* Store in A-FRAGMENT ORDER: slot ((qm*2+kh)*8 + kf)*512 + L*16 + hi8 holds the
             * 8 k-bytes lane L reads for its (rlo|rhi, kf) m16n8k32 A operand — the QK loop
             * then reads ONE conflict-free LDS.128 per kf (consecutive lanes 16B apart)
             * instead of two strided LDS.64. */
            {
                const int qm = qr >> 4, r7 = qr & 7, hi8 = ((qr >> 3) & 1) * 8;
                for (int g = 0; g < HD / 64; g++) {
                    const int c = cb + g * 8; /* 8 consecutive k-bytes = one frag half */
                    unsigned u0 = 0, u1 = 0;
#pragma unroll
                    for (int j = 0; j < 4; j++)
                        u0 |= (unsigned)quant_fp8(
                                  __bfloat162float(Qs[qr * (HD + PAD) + c + j]) * qinv)
                              << (8 * j);
#pragma unroll
                    for (int j = 0; j < 4; j++)
                        u1 |= (unsigned)quant_fp8(
                                  __bfloat162float(Qs[qr * (HD + PAD) + c + 4 + j]) * qinv)
                              << (8 * j);
                    const int kh = c >> 8, kf = (c & 255) >> 5, L = r7 * 4 + ((c >> 3) & 3);
                    *(uint2*)&Qs8[(((qm * 2 + kh) * 8 + kf) << 9) + L * 16 + hi8] =
                        make_uint2(u0, u1);
                }
            }
        }
#endif
#if PLOW_NV_FA_TMA
        if (tid == 0) {
            fa_mbar_init(&mbar[0], 1);
            fa_mbar_init(&mbar[1], 1);
        }
        if constexpr (TMA_DESC)
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        unsigned kph = 0, vph = 0; /* mbarrier phase counters (one flip per stage) */
#endif

        float oacc[NJ_PV][4];
#pragma unroll
        for (int nj = 0; nj < NJ_PV; nj++)
#pragma unroll
            for (int e = 0; e < 4; e++) oacc[nj][e] = 0.0f;
        /* Online-softmax state: REGISTER-resident, per lane, rows r0 (j=0) and r0+8 (j=1).
         * Replicated across the WPV_N warps of a query row (identical arithmetic). */
        float m_reg[2] = {FA_NEG_INF, FA_NEG_INF}, l_reg[2] = {0.0f, 0.0f};

        const int qabs_max = (int)(q_pos0 + q0 + BQ - 1);
        unsigned eff_lo = lo;
        if (window) {
            const long wfloor = (long)q_pos0 + q0 - (long)window + 1;
            if (wfloor > (long)lo) eff_lo = ((unsigned)wfloor / BKV) * (unsigned)BKV;
        }
        long cap = (long)hi - 1;
        if ((long)qabs_max < cap) cap = (long)qabs_max;
        const int nt = (cap >= (long)eff_lo) ? (int)((cap - (long)eff_lo) / BKV) + 1 : 0;

#if PLOW_NV_FA_TMA
#if defined(PLOW_FP8_KV) && PLOW_NV_PREFILL
#error "PLOW_NV_FA_TMA staging is bf16-only; build fp8-KV prefill with PLOW_NV_FA_PIPE=0"
#endif
        /* TMA staging: one cp.async.bulk per contiguous [kv][hd] row, counted on mbar[K|V].
         * The BQ64/BKV16 object distributes those row transfers over one warp; issuing all 16
         * from lane zero leaves the TMA path on the critical path at the exact 4K/8K shapes.
         * Ragged tail V rows are ZEROED (stale smem could hold NaN bits; 0*NaN != 0 in the mma).
         * Ragged K rows only feed masked score columns, which the softmax never reads. */
        auto stageK = [&](unsigned kv0) {
            const unsigned nrows = (hi > kv0) ? ((hi - kv0 < (unsigned)BKV) ? hi - kv0 : (unsigned)BKV) : 0;
            const unsigned kv_b0 = plow_kv_row(kv0, kv_mask);
            if constexpr (TMA_DESC) {
                if (tid == 0) {
                    fa_mbar_expect_tx(&mbar[0], BKV * HD * 2);
#pragma unroll
                    for (int c = 0; c < HD; c += 64)
                        fa_cp_bulk_tensor_3d_g2s(
                            fa_tma_sw128_at<HD, BKV>(Ks, 0, c), tma_maps, c,
                            int(kv_b0), int(hkv), &mbar[0]);
                }
                return;
            }
#if PLOW_NV_FA_TMA_ROW_WARP
            static_assert(BKV <= 32, "row-warp TMA staging requires at most one warp of rows");
            if (tid == 0) fa_mbar_expect_tx(&mbar[0], nrows * HD * 2);
            __syncwarp();
            if ((unsigned)tid < nrows)
                fa_cp_bulk_g2s(&Ks[tid * (HD + PAD)],
                               Kb + (size_t)plow_kv_step(kv_b0 + (unsigned)tid, kv_mask) * HD,
                               HD * 2, &mbar[0]);
#else
            if (tid == 0) {
                fa_mbar_expect_tx(&mbar[0], nrows * HD * 2);
                for (unsigned r = 0; r < nrows; r++)
                    fa_cp_bulk_g2s(&Ks[r * (HD + PAD)], Kb + (size_t)plow_kv_step(kv_b0 + r, kv_mask) * HD,
                                   HD * 2, &mbar[0]);
            }
#endif
        };
        auto stageV = [&](unsigned kv0) {
            const unsigned nrows = (hi > kv0) ? ((hi - kv0 < (unsigned)BKV) ? hi - kv0 : (unsigned)BKV) : 0;
            const unsigned kv_b0 = plow_kv_row(kv0, kv_mask);
            if constexpr (TMA_DESC) {
                if (tid == 0) {
                    fa_mbar_expect_tx(&mbar[1], BKV * HD * 2);
                    const char* const vmap = static_cast<const char*>(tma_maps) + 128;
#pragma unroll
                    for (int c = 0; c < HD; c += 64)
                        fa_cp_bulk_tensor_3d_g2s(
                            fa_tma_sw128_at<HD, BKV>(Vs, 0, c), vmap, c,
                            int(kv_b0), int(hkv), &mbar[1]);
                }
                return;
            }
#if PLOW_NV_FA_TMA_ROW_WARP
            static_assert(BKV <= 32, "row-warp TMA staging requires at most one warp of rows");
            if (tid == 0) fa_mbar_expect_tx(&mbar[1], nrows * HD * 2);
            __syncwarp();
            if ((unsigned)tid < nrows)
                fa_cp_bulk_g2s(&Vs[tid * (HD + PAD)],
                               Vb + (size_t)plow_kv_step(kv_b0 + (unsigned)tid, kv_mask) * HD,
                               HD * 2, &mbar[1]);
#else
            if (tid == 0) {
                fa_mbar_expect_tx(&mbar[1], nrows * HD * 2);
                for (unsigned r = 0; r < nrows; r++)
                    fa_cp_bulk_g2s(&Vs[r * (HD + PAD)], Vb + (size_t)plow_kv_step(kv_b0 + r, kv_mask) * HD,
                                   HD * 2, &mbar[1]);
            }
#endif
            if (nrows < (unsigned)BKV)
                for (int idx = tid; idx < (BKV - (int)nrows) * HD; idx += THREADS) {
                    int r = (int)nrows + idx / HD, c = idx % HD;
                    Vs[r * (HD + PAD) + c] = __float2bfloat16(0.f);
                }
        };
#define FA_PX4_WAIT_K() do { fa_mbar_wait(&mbar[0], kph & 1u); kph++; } while (0)
#define FA_PX4_WAIT_V() do { fa_mbar_wait(&mbar[1], vph & 1u); vph++; } while (0)
#else
        /* fp8: HCH8 16B lines per e4m3 row (16 elems/line, HALF the bf16 lines) -> Ks8/Vs8 bytes. */
        constexpr int HCH8 = HD / 16;
        auto stageK = [&](unsigned kv0) {
            const unsigned kv_b0 = plow_kv_row(kv0, kv_mask);
            if constexpr (FP8KV) {
                for (int L = tid; L < BKV * HCH8; L += THREADS) {
                    int r = L / HCH8, c16 = (L % HCH8) * 16;
                    unsigned kv = kv0 + (unsigned)r;
                    bool in = (kv < hi);
                    const unsigned char* g = in ? Kb8 + (size_t)plow_kv_step(kv_b0 + (unsigned)r, kv_mask) * HD + c16 : Kb8;
                    fa_cp_async_cg16(&Ks8[r * (HD + PAD8) + c16], g, in ? 16 : 0);
                }
            } else {
                for (int L = tid; L < BKV * HCH; L += THREADS) {
                    int r = L / HCH, c8 = (L % HCH) * 8;
                    unsigned kv = kv0 + (unsigned)r;
                    bool in = (kv < hi);
                    const __nv_bfloat16* g = in ? Kb + (size_t)plow_kv_step(kv_b0 + (unsigned)r, kv_mask) * HD + c8 : Kb;
                    fa_cp_async_cg16(&Ks[r * (HD + PAD) + c8], g, in ? 16 : 0);
                }
            }
            fa_cp_commit();
        };
        auto stageV = [&](unsigned kv0) {
            const unsigned kv_b0 = plow_kv_row(kv0, kv_mask);
            if constexpr (FP8KV) {
                for (int L = tid; L < BKV * HCH8; L += THREADS) {
                    int r = L / HCH8, c16 = (L % HCH8) * 16;
                    unsigned kv = kv0 + (unsigned)r;
                    bool in = (kv < hi);
                    const unsigned char* g = in ? Vb8 + (size_t)plow_kv_step(kv_b0 + (unsigned)r, kv_mask) * HD + c16 : Vb8;
                    fa_cp_async_cg16(&Vs8[r * (HD + PAD8) + c16], g, in ? 16 : 0);
                }
            } else {
                for (int L = tid; L < BKV * HCH; L += THREADS) {
                    int r = L / HCH, c8 = (L % HCH) * 8;
                    unsigned kv = kv0 + (unsigned)r;
                    bool in = (kv < hi);
                    const __nv_bfloat16* g = in ? Vb + (size_t)plow_kv_step(kv_b0 + (unsigned)r, kv_mask) * HD + c8 : Vb;
                    fa_cp_async_cg16(&Vs[r * (HD + PAD) + c8], g, in ? 16 : 0);
                }
            }
            fa_cp_commit();
        };
        /* fp8: dequant a landed raw-e4m3 tile (Ks8/Vs8) -> bf16 (Ks/Vs) UNSCALED, 8 elems/thread
         * (reuses the exact fp8v8->bf16v8 idiom). Scales apply later (K post-mma, V into P). The
         * caller fences Ks8/Vs8 visible (post-wait __syncthreads) before and Ks/Vs after. */
        auto dequantK = [&]() {
            for (int L = tid; L < BKV * HCH; L += THREADS) {
                int r = L / HCH, c8 = (L % HCH) * 8;
                bf16v8 d = fp8v8_to_bf16v8(ld_glob_fp8v8(&Ks8[r * (HD + PAD8) + c8]));
                *(uint4*)&Ks[r * (HD + PAD) + c8] = *(const uint4*)&d;
            }
        };
        auto dequantV = [&]() {
            for (int L = tid; L < BKV * HCH; L += THREADS) {
                int r = L / HCH, c8 = (L % HCH) * 8;
                bf16v8 d = fp8v8_to_bf16v8(ld_glob_fp8v8(&Vs8[r * (HD + PAD8) + c8]));
                *(uint4*)&Vs[r * (HD + PAD) + c8] = *(const uint4*)&d;
            }
        };
#define FA_PX4_WAIT_K() fa_cp_wait<1>()
#define FA_PX4_WAIT_V() fa_cp_wait<1>()
#endif

        __syncthreads(); /* Qs published (+ mbar init visible) before the pipeline starts */

#if PLOW_NV_FA_FP8MMA && defined(PLOW_FP8_KV)
        /* fp8mma: prefetch tile 0's K/V row scales into a register (threads 0..2*BKV-1). */
        float sc_pf = 0.0f;
        if constexpr (FP8KV) {
            if (tid < 2 * BKV && nt > 0) {
                const unsigned kvr = eff_lo + (unsigned)(tid & (BKV - 1));
                if (kvr < hi) {
                    const unsigned ridx = plow_kv_row(kvr, kv_mask);
                    sc_pf = (tid < BKV) ? ksc[ridx] : vsc[ridx];
                }
            }
        }
        (void)sc_pf;
#endif
        if (nt > 0) stageK(eff_lo); /* prologue: K[0] in flight */

        for (int t = 0; t < nt; t++) {
            const unsigned kv0 = eff_lo + (unsigned)t * BKV;
            stageV(kv0);   /* V[t] streams under QK[t] + softmax[t] */
#if PLOW_NV_FA_FP8MMA && defined(PLOW_FP8_KV)
            /* fp8mma: publish the PREFETCHED scales for tile t (STS only — the gmem load was
             * issued a full tile ago, so its latency never touches the critical path), then
             * issue tile t+1's loads. Out-of-range rows carry 0 (their scores are masked /
             * their P is 0; 0 avoids NaN from uninitialized ring rows). The WAIT_K
             * __syncthreads below orders the STS before every consumer. */
            if constexpr (FP8KV) {
                if (tid < 2 * BKV) {
                    ((tid < BKV) ? ksc_s : vsc_s)[tid & (BKV - 1)] = sc_pf;
                    const unsigned kvn = kv0 + BKV + (unsigned)(tid & (BKV - 1));
                    sc_pf = 0.0f;
                    if (kvn < hi) {
                        const unsigned ridx = plow_kv_row(kvn, kv_mask);
                        sc_pf = (tid < BKV) ? ksc[ridx] : vsc[ridx];
                    }
                }
            }
#endif
            FA_PX4_WAIT_K();
            if constexpr (!TMA_ELIDE_CTA_AFTER_WAIT) __syncthreads();
#if !(PLOW_NV_FA_FP8MMA && defined(PLOW_FP8_KV)) && !PLOW_NV_FA_TMA
            /* fp8 NO-GO arm: K[t] landed as raw e4m3 in Ks8 — dequant (unscaled) to bf16 Ks
             * before QK. The fp8mma arm (Lever A) consumes Ks8 RAW below: no pass, no barrier.
             * TMA staging has no raw-e4m3 arm (fp8-KV prefill builds use PLOW_NV_FA_PIPE=0),
             * and the lambda only exists in the cp.async branch. */
            if constexpr (FP8KV) {
                dequantK();
                __syncthreads();
            }
#endif

            /* S = Q.K^T, all warps: this warp contracts one HD HALF for a 16(query) x 8(kv)
             * block; the halves land in SsA/SsB and are summed at the softmax read. */
            {
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
                const int khoff = qk_kh * (HD / 2);
#if PLOW_NV_FA_FP8MMA && defined(PLOW_FP8_KV)
                if constexpr (FP8KV) {
                    /* Lever A: mma.m16n8k32.e4m3 straight off Qs8/Ks8 — 2x per-instruction depth
                     * (8 k32 steps per hd half vs 16 k16), half the dependent-chain latency, and
                     * the operands are PLAIN u32 reads (no ldmatrix for 8-bit; layout per
                     * fa_mma_fp8_k32's note, validated in experiments/fp8_verify.cu). */
                    constexpr int KSTEPS8_H = HD / 2 / 32; /* 8 k32 steps per hd half */
                    const int nn = qk_wn * 8 + (lane >> 2);
                    const int kb0 = khoff + 8 * (lane & 3);
                    /* A: ONE conflict-free LDS.128 per kf from the fragment-order Qs8 (see the
                     * quant pass). B: LDS.64 from the conflict-free-strided Ks8. TWO independent
                     * accumulator chains (even/odd kf) halve the dependent-mma latency. */
                    const uint4* QsAf =
                        (const uint4*)&Qs8[(((qk_wm * 2 + qk_kh) * 8) << 9) + lane * 16];
                    /* FOUR independent accumulator chains: the dependent-QMMA latency (~28cyc)
                     * never stacks more than 2 deep over the 8 k32 steps. */
                    float accB[4] = {0.f, 0.f, 0.f, 0.f}, accC[4] = {0.f, 0.f, 0.f, 0.f},
                          accD[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int kf = 0; kf < KSTEPS8_H; kf++) {
                        const int kb = kb0 + kf * 32;
                        unsigned a8[4], b8[2];
                        const uint4 av = QsAf[kf * 32]; /* (kf<<9)/16 u4-slots */
                        const uint2 bb = *(const uint2*)&Ks8[nn * (HD + PAD8) + kb];
                        a8[0] = av.x; a8[2] = av.y;
                        a8[1] = av.z; a8[3] = av.w;
                        b8[0] = bb.x; b8[1] = bb.y;
                        switch (kf & 3) {
                            case 0: fa_mma_fp8_k32(acc, a8, b8, acc); break;
                            case 1: fa_mma_fp8_k32(accB, a8, b8, accB); break;
                            case 2: fa_mma_fp8_k32(accC, a8, b8, accC); break;
                            default: fa_mma_fp8_k32(accD, a8, b8, accD); break;
                        }
                    }
#pragma unroll
                    for (int e = 0; e < 4; e++) acc[e] += accB[e] + (accC[e] + accD[e]);
                } else
#endif
                {
#pragma unroll
                    for (int kf = 0; kf < KSTEPS_H; kf++) {
                        unsigned af[4];
                        fa_ldmatrix_x4(af, &Qs[(qk_wm * 16 + (lane % 16)) * (HD + PAD) + khoff +
                                              kf * 16 + (lane / 16) * 8]);
                        unsigned bf[2];
                        {
                            const int n = qk_wn * 8 + (lane & 7);
                            const int kcol = khoff + kf * 16 + ((lane >> 3) & 1) * 8;
                            const __nv_bfloat16* const kp =
                                TMA_DESC ? fa_tma_sw128_at<HD, BKV>(Ks, n, kcol)
                                         : &Ks[n * (HD + PAD) + kcol];
                            fa_ldmatrix_x2(bf, kp);
                        }
                        fa_mma(acc, af, bf, acc);
                    }
                }
                float* Sdst = qk_kh ? SsB : SsA;
#if PLOW_NV_FA_FP8MMA && defined(PLOW_FP8_KV)
                if constexpr (FP8KV) {
                    /* fp8mma: e-pairs (0,1)/(2,3) hit adjacent kv columns of the same row —
                     * two STS.64 instead of four STS.32. Scales smem-staged (0 out-of-range). */
                    const int kc0 = qk_wn * 8 + (lane % 4) * 2;
                    const float ks0 = ksc_s[kc0] * lscale, ks1 = ksc_s[kc0 + 1] * lscale;
                    const int qlo = qk_wm * 16 + (lane / 4);
                    const float q0s = qsc_s[qlo], q1s = qsc_s[qlo + 8];
#if PLOW_NV_FA_SCORE_SWIZZLE
                    Sdst[FA_PX4_SCORE_INDEX(qlo, kc0, BKV)] = acc[0] * ks0 * q0s;
                    Sdst[FA_PX4_SCORE_INDEX(qlo, kc0 + 1, BKV)] = acc[1] * ks1 * q0s;
                    Sdst[FA_PX4_SCORE_INDEX(qlo + 8, kc0, BKV)] = acc[2] * ks0 * q1s;
                    Sdst[FA_PX4_SCORE_INDEX(qlo + 8, kc0 + 1, BKV)] = acc[3] * ks1 * q1s;
#else
                    *(float2*)&Sdst[qlo * BKV + kc0] =
                        make_float2(acc[0] * ks0 * q0s, acc[1] * ks1 * q0s);
                    *(float2*)&Sdst[(qlo + 8) * BKV + kc0] =
                        make_float2(acc[2] * ks0 * q1s, acc[3] * ks1 * q1s);
#endif
                } else
#endif
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    int qr = qk_wm * 16 + (lane / 4) + (e / 2) * 8;
                    int kc = qk_wn * 8 + (lane % 4) * 2 + (e % 2);
                    /* fp8: K-scale is per-kv-column -> post-multiply here (factors out of the dot,
                     * identical to decode's scale-after-dot). In-range guard: masked cols aren't
                     * read by softmax, so a stale scale there is harmless. fp8mma additionally
                     * multiplies the per-query-row Q scale (same factoring). */
                    float sc = 1.0f;
                    if constexpr (FP8KV) {
                        const unsigned kvr = kv0 + (unsigned)kc;
                        if (kvr < hi) sc = ksc[plow_kv_row(kvr, kv_mask)];
                    }
                    Sdst[FA_PX4_SCORE_INDEX(qr, kc, BKV)] = acc[e] * lscale * sc;
                }
            }
            __syncthreads(); /* Ss halves published; Ks free for K[t+1] */

            if (t + 1 < nt) stageK(kv0 + BKV);
#if !PLOW_NV_FA_TMA
            else fa_cp_commit(); /* keep group counts symmetric for the V wait below */
#endif

            const unsigned rmax = (hi - kv0 < (unsigned)BKV) ? (hi - kv0) : (unsigned)BKV;

#if PLOW_NV_FA_FP8MMA && defined(PLOW_FP8_KV)
            /* fp8mma: V[t] wait + OWN-BYTES dequant, then softmax, then ONE barrier publishes
             * both. cp_wait<1> here has K[t+1] as the single allowed outstanding group (the
             * stageK/commit above kept counts symmetric), exactly as the old post-softmax wait. */
            if constexpr (FP8KV) {
                FA_PX4_WAIT_V();
                /* OWN-BYTES dequant to FP16 (one cvt.f16x2.e4m3x2 per byte-pair — no f32/bf16
                 * round-trip) with the per-row V-scale FOLDED INTO V (|V*vsc| is the actual
                 * activation magnitude, comfortably fp16; P then stays UNSCALED in [0,1] and
                 * the softmax path drops its per-element scale entirely). Vs holds half. */
                constexpr int HCH8 = HD / 16;
                for (int L = tid; L < BKV * HCH8; L += THREADS) {
                    const int r = L / HCH8, c16 = (L % HCH8) * 16;
                    const __half2 vs2 = __float2half2_rn(vsc_s[r]);
                    const uint4 raw = *(const uint4*)&Vs8[r * (HD + PAD8) + c16];
                    uint4 out0;
                    __half2 h2;
#define FA_CVT8(dst, w)                                                                             \
    {                                                                                               \
        __half2_raw hr0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)((w) & 0xffffu),        \
                                                     __NV_E4M3);                                    \
        __half2_raw hr1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)((w) >> 16), __NV_E4M3);\
        h2 = __hmul2(*(__half2*)&hr0, vs2);                                                         \
        (dst).x = *(unsigned*)&h2;                                                                  \
        h2 = __hmul2(*(__half2*)&hr1, vs2);                                                         \
        (dst).y = *(unsigned*)&h2;                                                                  \
    }
                    uint2 lo, hi2;
                    FA_CVT8(lo, raw.x);
                    FA_CVT8(hi2, raw.y);
                    out0.x = lo.x; out0.y = lo.y; out0.z = hi2.x; out0.w = hi2.y;
                    *(uint4*)&Vs[r * (HD + PAD) + c16] = out0;
                    FA_CVT8(lo, raw.z);
                    FA_CVT8(hi2, raw.w);
                    out0.x = lo.x; out0.y = lo.y; out0.z = hi2.x; out0.w = hi2.y;
                    *(uint4*)&Vs[r * (HD + PAD) + c16 + 8] = out0;
#undef FA_CVT8
                }
            }
#endif

            /* REGISTER softmax, fused into the P.V A-fragment. Each lane owns rows r0/r0+8 and
             * kv cols c0,c0+1,c0+8,c0+9 of P — exactly the mma m16n8k16 A layout — so the row
             * reductions are two quad shfls and P never touches smem. */
            unsigned af_pv[4];
            {
                float p[2][4];
                float corr[2];
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int row = r0 + j * 8;
                    const int qabs = (int)(q_pos0 + q0 + row);
                    float s[4], mx = FA_NEG_INF;
#if PLOW_NV_FA_FP8MMA && defined(PLOW_FP8_KV)
                    if constexpr (FP8KV) {
                        /* col pairs (c0,c0+1) and (c0+8,c0+9) are adjacent: 4 LDS.64. */
#if PLOW_NV_FA_SCORE_SWIZZLE
                        const float2 a0 = make_float2(SsA[FA_PX4_SCORE_INDEX(row, c0, BKV)],
                                                     SsA[FA_PX4_SCORE_INDEX(row, c0 + 1, BKV)]);
                        const float2 b0 = make_float2(SsB[FA_PX4_SCORE_INDEX(row, c0, BKV)],
                                                     SsB[FA_PX4_SCORE_INDEX(row, c0 + 1, BKV)]);
                        const float2 a1 = make_float2(SsA[FA_PX4_SCORE_INDEX(row, c0 + 8, BKV)],
                                                     SsA[FA_PX4_SCORE_INDEX(row, c0 + 9, BKV)]);
                        const float2 b1 = make_float2(SsB[FA_PX4_SCORE_INDEX(row, c0 + 8, BKV)],
                                                     SsB[FA_PX4_SCORE_INDEX(row, c0 + 9, BKV)]);
#else
                        const float2 a0 = *(const float2*)&SsA[row * BKV + c0];
                        const float2 b0 = *(const float2*)&SsB[row * BKV + c0];
                        const float2 a1 = *(const float2*)&SsA[row * BKV + c0 + 8];
                        const float2 b1 = *(const float2*)&SsB[row * BKV + c0 + 8];
#endif
                        s[0] = a0.x + b0.x; s[1] = a0.y + b0.y;
                        s[2] = a1.x + b1.x; s[3] = a1.y + b1.y;
#pragma unroll
                        for (int ci = 0; ci < 4; ci++) {
                            const int col = c0 + (ci & 1) + (ci >> 1) * 8;
                            const int kv = (int)kv0 + col;
                            bool masked = ((unsigned)col >= rmax) || (kv > qabs);
                            if (window) masked |= ((unsigned)(qabs - kv) >= window);
                            if (masked) s[ci] = FA_NEG_INF;
                            mx = fmaxf(mx, s[ci]);
                        }
                    } else
#endif
#pragma unroll
                    for (int ci = 0; ci < 4; ci++) {
                        const int col = c0 + (ci & 1) + (ci >> 1) * 8;
                        const int kv = (int)kv0 + col;
                        bool masked = ((unsigned)col >= rmax) || (kv > qabs);
                        if (window) masked |= ((unsigned)(qabs - kv) >= window);
                        s[ci] = masked ? FA_NEG_INF
                                       : SsA[FA_PX4_SCORE_INDEX(row, col, BKV)] +
                                             SsB[FA_PX4_SCORE_INDEX(row, col, BKV)];
                        mx = fmaxf(mx, s[ci]);
                    }
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                    const float m_new = fmaxf(m_reg[j], mx);
                    corr[j] = (m_reg[j] == FA_NEG_INF) ? 0.0f : FA_EXP(m_reg[j] - m_new);
                    float lsum = 0.0f;
#pragma unroll
                    for (int ci = 0; ci < 4; ci++) {
                        p[j][ci] = (s[ci] == FA_NEG_INF || m_new == FA_NEG_INF)
                                       ? 0.0f
                                       : FA_EXP(s[ci] - m_new);
                        lsum += p[j][ci];
                    }
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
                    l_reg[j] = l_reg[j] * corr[j] + lsum;
                    m_reg[j] = m_new;
                    /* fp8: V-scale is per-kv-row -> fold into P AFTER the (unscaled) lsum, mirroring
                     * decode's pw = P*v_scale. Masked cols carry p=0 (scale is a no-op there). */
#if !(PLOW_NV_FA_FP8MMA && defined(PLOW_FP8_KV))
                    if constexpr (FP8KV) {
#pragma unroll
                        for (int ci = 0; ci < 4; ci++) {
                            const int col = c0 + (ci & 1) + (ci >> 1) * 8;
                            const unsigned kvr = kv0 + (unsigned)col;
                            if (kvr < hi) p[j][ci] *= vsc[plow_kv_row(kvr, kv_mask)];
                        }
                    }
#endif /* fp8mma folds vsc into V at the fp16 dequant instead */
                }
                /* A fragment: af[0]=(r0,k-lo) af[1]=(r0+8,k-lo) af[2]=(r0,k-hi) af[3]=(r0+8,k-hi). */
#if PLOW_NV_FA_FP8MMA && defined(PLOW_FP8_KV)
                if constexpr (FP8KV) {
                    /* fp8mma: P packs to HALF (the fp16 P.V mma twin; P is unscaled [0,1]). */
                    __half2 hh;
                    hh = __floats2half2_rn(p[0][0], p[0][1]); af_pv[0] = *(unsigned*)&hh;
                    hh = __floats2half2_rn(p[1][0], p[1][1]); af_pv[1] = *(unsigned*)&hh;
                    hh = __floats2half2_rn(p[0][2], p[0][3]); af_pv[2] = *(unsigned*)&hh;
                    hh = __floats2half2_rn(p[1][2], p[1][3]); af_pv[3] = *(unsigned*)&hh;
                } else
#endif
                {
                    __nv_bfloat162 h;
                    h = __floats2bfloat162_rn(p[0][0], p[0][1]); af_pv[0] = *(unsigned*)&h;
                    h = __floats2bfloat162_rn(p[1][0], p[1][1]); af_pv[1] = *(unsigned*)&h;
                    h = __floats2bfloat162_rn(p[0][2], p[0][3]); af_pv[2] = *(unsigned*)&h;
                    h = __floats2bfloat162_rn(p[1][2], p[1][3]); af_pv[3] = *(unsigned*)&h;
                }
                /* fp8mma only — warp-uniform corr==1 skip: after the running max stabilizes,
                 * the rescale is a 64-FMUL no-op; skipping when EVERY lane's corr is exactly
                 * 1.0 (ex2(0)) is bitwise identical. The bf16 arm keeps the unconditional
                 * rescale (its compute is mma-hidden; the ballot only added overhead there,
                 * and the bf16 object must stay byte-identical). */
                constexpr bool FA_CORR_SKIP = false;
                if (!FA_CORR_SKIP ||
                    __ballot_sync(0xffffffffu, corr[0] != 1.0f || corr[1] != 1.0f) != 0u) {
#pragma unroll
                    for (int nj = 0; nj < NJ_PV; nj++) {
                        oacc[nj][0] *= corr[0];
                        oacc[nj][1] *= corr[0];
                        oacc[nj][2] *= corr[1];
                        oacc[nj][3] *= corr[1];
                    }
                }
            }

#if PLOW_NV_FA_FP8MMA && defined(PLOW_FP8_KV)
            if constexpr (FP8KV) {
                /* fp8mma: V was waited + own-bytes-dequanted before softmax; this single barrier
                 * publishes the bf16 Vs to every P.V warp (== bf16 arm's barrier count). */
                __syncthreads();
            } else {
                FA_PX4_WAIT_V();
                __syncthreads(); /* all threads' V rows visible */
            }
#else
            FA_PX4_WAIT_V();
            if constexpr (TMA_DESC) {
                for (int idx = tid; idx < (BKV - (int)rmax) * HD; idx += THREADS) {
                    const int row = (int)rmax + idx / HD;
                    const int col = idx % HD;
                    *fa_tma_sw128_at<HD, BKV>(Vs, row, col) = __float2bfloat16(0.0f);
                }
            }
            if constexpr (!TMA_ELIDE_CTA_AFTER_WAIT) {
                __syncthreads(); /* all threads' V rows visible */
            } else if (rmax < (unsigned)BKV) {
                /* Every consumer waited on the descriptor transaction itself. Only a ragged
                 * tail needs a CTA rendezvous because its zero fill is distributed by thread. */
                __syncthreads();
            }
#if !PLOW_NV_FA_TMA
            /* fp8: V[t] landed as raw e4m3 in Vs8 — dequant (unscaled; V-scale is folded into P). */
            if constexpr (FP8KV) {
                dequantV();
                __syncthreads();
            }
#endif
#endif

            /* O += P.V: BKV=16 is one k16 step; B = V natural, ldmatrix.x2.trans (as T5).
             * fp8mma: Vs holds fp16 (vsc folded) and P is half -> the f16 mma twin. */
#pragma unroll
            for (int nj = 0; nj < NJ_PV; nj++) {
                unsigned bf[2];
                const int vrow = lane % 16;
                const int vcol = pv_wn * HDW + nj * 8;
                const __nv_bfloat16* const vp =
                    TMA_DESC ? fa_tma_sw128_at<HD, BKV>(Vs, vrow, vcol)
                             : &Vs[vrow * (HD + PAD) + vcol];
                fa_ldmatrix_x2_trans(bf, vp);
#if PLOW_NV_FA_FP8MMA && defined(PLOW_FP8_KV)
                if constexpr (FP8KV) fa_mma_f16(oacc[nj], af_pv, bf, oacc[nj]);
                else fa_mma(oacc[nj], af_pv, bf, oacc[nj]);
#else
                fa_mma(oacc[nj], af_pv, bf, oacc[nj]);
#endif
            }
            __syncthreads(); /* P.V done reading Vs before V[t+1] restages it */
        }

        /* Epilogue: as T5, but m/l come straight from this lane's registers. */
#pragma unroll
        for (int nj = 0; nj < NJ_PV; nj++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const unsigned qrow = (unsigned)(r0 + (e >> 1) * 8);
                const unsigned qabs_row = q0 + qrow;
                if (qabs_row >= seq_q) continue;
                const int hd = pv_wn * HDW + nj * 8 + (lane & 3) * 2 + (e & 1);
                if (nsplit > 1) {
                    Opart[((size_t)(qabs_row * n_head + h) * nsplit + sp) * HD + hd] = oacc[nj][e];
                } else {
                    const float lv = l_reg[e >> 1];
                    const float inv = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                    O[(size_t)(qabs_row * n_head + h) * HD + hd] = __float2bfloat16(oacc[nj][e] * inv);
                }
            }
        if (nsplit > 1 && pv_wn == 0 && (lane & 3) == 0) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const unsigned qabs_row = q0 + (unsigned)(r0 + j * 8);
                if (qabs_row >= seq_q) continue;
                float* ml = mlpart + ((size_t)(qabs_row * n_head + h) * nsplit + sp) * 2;
                ml[0] = m_reg[j];
                ml[1] = l_reg[j];
            }
        }
    }
#undef FA_PX4_WAIT_K
#undef FA_PX4_WAIT_V
}

#if PLOW_NV_FA_FP8PV
/* ---- PX-8: the px4 fp8mma arm with an e4m3 P.V at BKV=32 ------------------------------------
 * Structurally d_flash_prefill_px4 (cp.async K/V ring, 8-warp hd-split QK into SsA/SsB, register
 * softmax fused into the P.V A fragment, no Ps buffer). Three differences, and only three:
 *
 *  1. BKV 16 -> 32, so the P.V contraction fills one k32. The QK warp grid keeps its 2(hd half) x
 *     2(query 16-rows) split and each warp now owns 16 kv columns (2 n8 sub-tiles) instead of 8.
 *  2. The e4m3 -> fp16 V dequant pass is DELETED. V stays raw in Vs8 and the mma B operand comes
 *     from fa_ldmatrix_x2_trans_b8 off a FA_PX8_VROW-permuted tile. There is no bf16/fp16 V tile
 *     in this arm's smem at all.
 *  3. P is quantised to e4m3. Since v_scale is per-kv-row it can no longer fold into V, and
 *     P*v_scale (~1e-2) is below e4m3's smallest normal — so P is normalised by the tile's max
 *     v_scale and the resulting unit change rides in the online-softmax `corr` multiply that is
 *     already applied to the accumulator. The epilogue multiplies by the final units (gscale).
 *     Nothing extra touches the 64 accumulator registers.
 *
 * Numerics: P carries ~2 decimal digits instead of fp16's ~3. l (the softmax denominator) is
 * accumulated from the UNQUANTISED p, so the quantisation error is confined to the numerator and
 * cannot compound through the rescale. See perf-data/px8-flash-fp8-pv.md. */
template <int HD, int BQ, int BKV, bool FP8KV = false>
__device__ void d_flash_prefill_px8(float* __restrict__ Opart, float* __restrict__ mlpart,
                                    const __nv_bfloat16* __restrict__ Q,
                                    const __nv_bfloat16* __restrict__ K,
                                    const __nv_bfloat16* __restrict__ V,
                                    __nv_bfloat16* __restrict__ O, unsigned seq_q, unsigned seq_kv,
                                    unsigned n_head, unsigned n_kv_head, unsigned q_pos0,
                                    unsigned window, unsigned nsplit, unsigned kv_stride,
                                    unsigned kv_mask, float scale, unsigned slice, unsigned nblk,
                                    float* lds, const float* __restrict__ k_scale = nullptr,
                                    const float* __restrict__ v_scale = nullptr) {
    KV_ILV_TRAP();
    static_assert(HD == 512 && BQ == 32 && BKV == 32, "px8 arm is the hd512 e4m3-P.V tiling");
    static_assert((int)PLOW_NV_WARPS == 8, "px8 warp grids assume 8 warps");
    static_assert(FP8KV, "px8 is an fp8-KV arm");
    constexpr int PAD = FA_PRE_PAD, PAD8 = FA_FP8_PAD8_K;
    constexpr int WPV_N = 4, HDW = HD / WPV_N, NJ_PV = HDW / 8; /* 128, 16 */
    constexpr int KSTEPS8_H = HD / 2 / 32;                      /* 8 k32 steps per hd half */
    constexpr int HCH8 = HD / 16;                               /* 16B cp.async lines per e4m3 row */
    constexpr float PS = 256.0f;                                /* P headroom inside e4m3 */

    float* SsA = lds + 4;
    float* SsB = SsA + BQ * BKV;
    __nv_bfloat16* Qs = (__nv_bfloat16*)(SsB + BQ * BKV);
    float* qsc_s = (float*)(Qs + BQ * (HD + PAD));
    float* ksc_s = qsc_s + BQ;
    float* vsc_s = ksc_s + BKV;
    unsigned char* Qs8 = (unsigned char*)(vsc_s + BKV);
    unsigned char* Ks8 = Qs8 + BQ * (HD + PAD8);
    unsigned char* Vs8 = Ks8 + BKV * (HD + PAD8);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const unsigned gqa = n_head / n_kv_head;
    const unsigned n_qt = (seq_q + BQ - 1) / BQ;
    const unsigned n_work = n_qt * n_head * nsplit;
    const float lscale = FA_SCALE(scale);
    const int qk_kh = warp >> 2, qk_wm = (warp >> 1) & 1, qk_wn = warp & 1;
    const int pv_wm = warp >> 2, pv_wn = warp & 3;
    const int r0 = pv_wm * 16 + (lane >> 2); /* this lane's softmax rows: r0 and r0+8 */
    const int kb0 = (lane & 3) * 8;          /* its 8 CONSECUTIVE kv columns (the k32 A fragment) */

    for (unsigned w = slice; w < n_work; w += nblk) {
        const unsigned sp = w % nsplit;
        const unsigned h = (w / nsplit) % n_head;
        const unsigned qt = w / (nsplit * n_head);
        const unsigned q0 = qt * BQ;
        const unsigned hkv = h / gqa;

        const unsigned per = (seq_kv + nsplit - 1) / nsplit;
        const unsigned lo = sp * per;
        const unsigned hi = (lo + per < seq_kv) ? (lo + per) : seq_kv;

        const __nv_bfloat16* Qh = Q + (size_t)q0 * n_head * HD + (size_t)h * HD;
        const unsigned char* Kb8 = (const unsigned char*)K + (size_t)hkv * kv_stride * HD;
        const unsigned char* Vb8 = (const unsigned char*)V + (size_t)hkv * kv_stride * HD;
        const float* ksc = k_scale + (size_t)hkv * kv_stride;
        const float* vsc = v_scale + (size_t)hkv * kv_stride;

        __syncthreads(); /* previous item's reads done before restage */
        for (int idx = tid; idx < BQ * HD; idx += (int)PLOW_NV_THREADS) {
            int r = idx / HD, c = idx % HD;
            __nv_bfloat16 v = __float2bfloat16(0.f);
            if (q0 + r < seq_q) v = Qh[(size_t)r * n_head * HD + c];
            Qs[r * (HD + PAD) + c] = v;
        }
        __syncthreads();
        /* Q -> e4m3 once per q-tile, stored in mma A-fragment order (px4's layout, verbatim). */
        {
            const int qr = warp * (BQ / 8) + (lane >> 3);
            const int le = lane & 7;
            const int cb = le * (HD / 8);
            float amax = 0.0f;
            for (int e = 0; e < HD / 8; e++)
                amax = fmaxf(amax, fabsf(__bfloat162float(Qs[qr * (HD + PAD) + cb + e])));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            const float qinv = (amax > 0.0f) ? (PLOW_FP8_E4M3_MAX / amax) : 0.0f;
            if (le == 0) qsc_s[qr] = amax * (1.0f / PLOW_FP8_E4M3_MAX);
            const int qm = qr >> 4, r7 = qr & 7, hi8 = ((qr >> 3) & 1) * 8;
            for (int g = 0; g < HD / 64; g++) {
                const int c = cb + g * 8;
                unsigned u0 = 0, u1 = 0;
#pragma unroll
                for (int j = 0; j < 4; j++)
                    u0 |= (unsigned)quant_fp8(__bfloat162float(Qs[qr * (HD + PAD) + c + j]) * qinv)
                          << (8 * j);
#pragma unroll
                for (int j = 0; j < 4; j++)
                    u1 |= (unsigned)quant_fp8(
                              __bfloat162float(Qs[qr * (HD + PAD) + c + 4 + j]) * qinv)
                          << (8 * j);
                const int kh = c >> 8, kf = (c & 255) >> 5, L = r7 * 4 + ((c >> 3) & 3);
                *(uint2*)&Qs8[(((qm * 2 + kh) * 8 + kf) << 9) + L * 16 + hi8] = make_uint2(u0, u1);
            }
        }

        float oacc[NJ_PV][4];
#pragma unroll
        for (int nj = 0; nj < NJ_PV; nj++)
#pragma unroll
            for (int e = 0; e < 4; e++) oacc[nj][e] = 0.0f;
        float m_reg[2] = {FA_NEG_INF, FA_NEG_INF}, l_reg[2] = {0.0f, 0.0f};
        float gscale = 0.0f; /* the accumulator's units; see the P normaliser below */

        const int qabs_max = (int)(q_pos0 + q0 + BQ - 1);
        unsigned eff_lo = lo;
        if (window) {
            const long wfloor = (long)q_pos0 + q0 - (long)window + 1;
            if (wfloor > (long)lo) eff_lo = ((unsigned)wfloor / BKV) * (unsigned)BKV;
        }
        long cap = (long)hi - 1;
        if ((long)qabs_max < cap) cap = (long)qabs_max;
        const int nt = (cap >= (long)eff_lo) ? (int)((cap - (long)eff_lo) / BKV) + 1 : 0;

        auto stageK = [&](unsigned kv0) {
            const unsigned kv_b0 = plow_kv_row(kv0, kv_mask);
            for (int L = tid; L < BKV * HCH8; L += (int)PLOW_NV_THREADS) {
                int r = L / HCH8, c16 = (L % HCH8) * 16;
                unsigned kv = kv0 + (unsigned)r;
                bool in = (kv < hi);
                const unsigned char* g = in ? Kb8 + (size_t)plow_kv_step(kv_b0 + (unsigned)r, kv_mask) * HD + c16 : Kb8;
                fa_cp_async_cg16(&Ks8[r * (HD + PAD8) + c16], g, in ? 16 : 0);
            }
            fa_cp_commit();
        };
        /* kv row r lands in smem row FA_PX8_VROW(r) — the free half of the fp8 P.V. */
        auto stageV = [&](unsigned kv0) {
            const unsigned kv_b0 = plow_kv_row(kv0, kv_mask);
            for (int L = tid; L < BKV * HCH8; L += (int)PLOW_NV_THREADS) {
                int r = L / HCH8, c16 = (L % HCH8) * 16;
                unsigned kv = kv0 + (unsigned)r;
                bool in = (kv < hi);
                const unsigned char* g = in ? Vb8 + (size_t)plow_kv_step(kv_b0 + (unsigned)r, kv_mask) * HD + c16 : Vb8;
                fa_cp_async_cg16(&Vs8[FA_PX8_VROW(r) * (HD + PAD8) + c16], g, in ? 16 : 0);
            }
            fa_cp_commit();
        };

        __syncthreads(); /* Qs8 published before the pipeline starts */
        float sc_pf = 0.0f;
        if (tid < 2 * BKV && nt > 0) {
            const unsigned kvr = eff_lo + (unsigned)(tid & (BKV - 1));
            if (kvr < hi) {
                const unsigned ridx = plow_kv_row(kvr, kv_mask);
                sc_pf = (tid < BKV) ? ksc[ridx] : vsc[ridx];
            }
        }
        if (nt > 0) stageK(eff_lo);

        for (int t = 0; t < nt; t++) {
            const unsigned kv0 = eff_lo + (unsigned)t * BKV;
            stageV(kv0);
            if (tid < 2 * BKV) {
                ((tid < BKV) ? ksc_s : vsc_s)[tid & (BKV - 1)] = sc_pf;
                const unsigned kvn = kv0 + BKV + (unsigned)(tid & (BKV - 1));
                sc_pf = 0.0f;
                if (kvn < hi) {
                    const unsigned ridx = plow_kv_row(kvn, kv_mask);
                    sc_pf = (tid < BKV) ? ksc[ridx] : vsc[ridx];
                }
            }
            fa_cp_wait<1>(); /* K[t] */
            __syncthreads();

            /* S = Q.K^T, e4m3 k32. Each warp: one hd half x 16 query rows x 16 kv (2 n8). */
            {
                float acc[2][4], accB[2][4];
#pragma unroll
                for (int j = 0; j < 2; j++)
#pragma unroll
                    for (int e = 0; e < 4; e++) { acc[j][e] = 0.f; accB[j][e] = 0.f; }
                const int khoff = qk_kh * (HD / 2);
                const int kbq = khoff + 8 * (lane & 3);
                const uint4* QsAf = (const uint4*)&Qs8[(((qk_wm * 2 + qk_kh) * 8) << 9) + lane * 16];
#pragma unroll
                for (int kf = 0; kf < KSTEPS8_H; kf++) {
                    const int kb = kbq + kf * 32;
                    unsigned a8[4];
                    const uint4 av = QsAf[kf * 32];
                    a8[0] = av.x; a8[2] = av.y; a8[1] = av.z; a8[3] = av.w;
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        const int nn = qk_wn * 16 + j * 8 + (lane >> 2);
                        const uint2 bb = *(const uint2*)&Ks8[nn * (HD + PAD8) + kb];
                        unsigned b8[2] = {bb.x, bb.y};
                        if (kf & 1) fa_mma_fp8_k32(accB[j], a8, b8, accB[j]);
                        else        fa_mma_fp8_k32(acc[j], a8, b8, acc[j]);
                    }
                }
                float* Sdst = qk_kh ? SsB : SsA;
                const int qlo = qk_wm * 16 + (lane / 4);
                const float q0s = qsc_s[qlo], q1s = qsc_s[qlo + 8];
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int kc0 = qk_wn * 16 + j * 8 + (lane % 4) * 2;
                    const float ks0 = ksc_s[kc0] * lscale, ks1 = ksc_s[kc0 + 1] * lscale;
                    const float a0 = acc[j][0] + accB[j][0], a1 = acc[j][1] + accB[j][1];
                    const float a2 = acc[j][2] + accB[j][2], a3 = acc[j][3] + accB[j][3];
                    *(float2*)&Sdst[qlo * BKV + kc0] = make_float2(a0 * ks0 * q0s, a1 * ks1 * q0s);
                    *(float2*)&Sdst[(qlo + 8) * BKV + kc0] =
                        make_float2(a2 * ks0 * q1s, a3 * ks1 * q1s);
                }
            }
            __syncthreads(); /* Ss published; Ks8 free for K[t+1] */
            if (t + 1 < nt) stageK(kv0 + BKV);
            else fa_cp_commit(); /* keep group counts symmetric for the V wait */

            const unsigned rmax = (hi - kv0 < (unsigned)BKV) ? (hi - kv0) : (unsigned)BKV;
            fa_cp_wait<1>(); /* V[t] */

            /* Register softmax fused into the e4m3 P.V A fragment. */
            unsigned af_pv[4];
            {
                float vmax = 0.0f;
#pragma unroll
                for (int i = 0; i < BKV; i += 4) {
                    const float4 v4 = *(const float4*)&vsc_s[i];
                    vmax = fmaxf(fmaxf(vmax, v4.x), fmaxf(fmaxf(v4.y, v4.z), v4.w));
                }
                const float vnorm = (vmax > 0.0f) ? (PS / vmax) : 0.0f;
                float p[2][8];
                float corr[2];
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int row = r0 + j * 8;
                    const int qabs = (int)(q_pos0 + q0 + row);
                    float s[8], mx = FA_NEG_INF;
                    const float4 a0 = *(const float4*)&SsA[row * BKV + kb0];
                    const float4 a1 = *(const float4*)&SsA[row * BKV + kb0 + 4];
                    const float4 b0 = *(const float4*)&SsB[row * BKV + kb0];
                    const float4 b1 = *(const float4*)&SsB[row * BKV + kb0 + 4];
                    s[0] = a0.x + b0.x; s[1] = a0.y + b0.y; s[2] = a0.z + b0.z; s[3] = a0.w + b0.w;
                    s[4] = a1.x + b1.x; s[5] = a1.y + b1.y; s[6] = a1.z + b1.z; s[7] = a1.w + b1.w;
#pragma unroll
                    for (int ci = 0; ci < 8; ci++) {
                        const int col = kb0 + ci;
                        const int kv = (int)kv0 + col;
                        bool masked = ((unsigned)col >= rmax) || (kv > qabs);
                        if (window) masked |= ((unsigned)(qabs - kv) >= window);
                        if (masked) s[ci] = FA_NEG_INF;
                        mx = fmaxf(mx, s[ci]);
                    }
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                    const float m_new = fmaxf(m_reg[j], mx);
                    corr[j] = (m_reg[j] == FA_NEG_INF) ? 0.0f : FA_EXP(m_reg[j] - m_new);
                    float lsum = 0.0f;
#pragma unroll
                    for (int ci = 0; ci < 8; ci++) {
                        p[j][ci] = (s[ci] == FA_NEG_INF || m_new == FA_NEG_INF)
                                       ? 0.0f : FA_EXP(s[ci] - m_new);
                        lsum += p[j][ci];
                    }
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
                    l_reg[j] = l_reg[j] * corr[j] + lsum; /* l uses the UNQUANTISED p */
                    m_reg[j] = m_new;
#pragma unroll
                    for (int ci = 0; ci < 8; ci++) p[j][ci] *= vsc_s[kb0 + ci] * vnorm;
                }
                /* A fragment: a0=(r0,k0..3) a1=(r0+8,k0..3) a2=(r0,k4..7) a3=(r0+8,k4..7) */
                unsigned u[4] = {0, 0, 0, 0};
#pragma unroll
                for (int b = 0; b < 4; b++) {
                    u[0] |= (unsigned)quant_fp8(p[0][b]) << (8 * b);
                    u[1] |= (unsigned)quant_fp8(p[1][b]) << (8 * b);
                    u[2] |= (unsigned)quant_fp8(p[0][4 + b]) << (8 * b);
                    u[3] |= (unsigned)quant_fp8(p[1][4 + b]) << (8 * b);
                }
                af_pv[0] = u[0]; af_pv[1] = u[1]; af_pv[2] = u[2]; af_pv[3] = u[3];
                /* The tile's P normaliser must NOT multiply the 64 mma outputs. Carry it in the
                 * accumulator's UNITS instead: oacc == O/gscale, and the unit change folds into
                 * the corr multiply that is applied anyway. */
                const float sc_pv = (vmax > 0.0f) ? (vmax / PS) : 0.0f;
                float cadj = 1.0f;
                if (sc_pv > 0.0f) {
                    cadj = (gscale > 0.0f) ? (gscale / sc_pv) : 0.0f;
                    gscale = sc_pv;
                }
                const float c0 = corr[0] * cadj, c1 = corr[1] * cadj;
#pragma unroll
                for (int nj = 0; nj < NJ_PV; nj++) {
                    oacc[nj][0] *= c0; oacc[nj][1] *= c0;
                    oacc[nj][2] *= c1; oacc[nj][3] *= c1;
                }
            }
            __syncthreads(); /* every thread's V[t] bytes visible to every P.V warp */

            /* O += P.V, e4m3 k32, straight off the RAW permuted-row Vs8 tile. */
#pragma unroll
            for (int nj = 0; nj < NJ_PV; nj += 2) {
                unsigned rb[4];
                fa_ldmatrix_x2_trans_b8(rb, &Vs8[lane * (HD + PAD8) + pv_wn * HDW + nj * 8]);
                unsigned b0[2] = {rb[0], rb[2]}, b1[2] = {rb[1], rb[3]};
                fa_mma_fp8_k32(oacc[nj], af_pv, b0, oacc[nj]);
                fa_mma_fp8_k32(oacc[nj + 1], af_pv, b1, oacc[nj + 1]);
            }
            __syncthreads(); /* P.V done reading Vs8 before V[t+1] restages it */
        }

#pragma unroll
        for (int nj = 0; nj < NJ_PV; nj++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const unsigned qrow = (unsigned)(r0 + (e >> 1) * 8);
                const unsigned qabs_row = q0 + qrow;
                if (qabs_row >= seq_q) continue;
                const int hd = pv_wn * HDW + nj * 8 + (lane & 3) * 2 + (e & 1);
                if (nsplit > 1) {
                    Opart[((size_t)(qabs_row * n_head + h) * nsplit + sp) * HD + hd] =
                        oacc[nj][e] * gscale;
                } else {
                    const float lv = l_reg[e >> 1];
                    const float inv = (lv > 0.0f) ? (gscale / lv) : 0.0f;
                    O[(size_t)(qabs_row * n_head + h) * HD + hd] =
                        __float2bfloat16(oacc[nj][e] * inv);
                }
            }
        if (nsplit > 1 && pv_wn == 0 && (lane & 3) == 0) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const unsigned qabs_row = q0 + (unsigned)(r0 + j * 8);
                if (qabs_row >= seq_q) continue;
                float* ml = mlpart + ((size_t)(qabs_row * n_head + h) * nsplit + sp) * 2;
                ml[0] = m_reg[j];
                ml[1] = l_reg[j];
            }
        }
    }
}
#endif /* PLOW_NV_FA_FP8PV */

#if PLOW_NV_FA_FP8MMA && defined(PLOW_FP8_KV) && !PLOW_NV_FA_TMA
/* ============================ PX-23: hd256 SLIDING-layer fp8 fast prefill ====================
 * The arm PX-20 §5 named as the single most actionable finding in the campaign: an all-layer
 * e4m3 packet emits hd256 FLASH_PREFILL_FP8, the PIPE=1 fp8 object trapped on it, and the whole
 * packet fell to the PIPE=0 synchronous-staging path at 176 s of prefill per 127k request.
 *
 * Same contract as d_flash_prefill (FP8KV=true): e4m3 K/V cache + PER-ROW f32 dequant scales.
 * Same numerics discipline as the px4 fp8mma arm, which is already validated against the PIPE=0
 * reference: QK runs as mma.m16n8k32.e4m3 straight off a per-q-tile-quantized Q and the RAW Ks8
 * tile (the Q row scale and the K column scale both factor out of the dot and post-multiply the
 * score); V dequants e4m3 -> fp16 with its row scale FOLDED IN, so P stays unscaled in [0,1] and
 * the P.V is the fp16 mma twin.
 *
 * Tiling rationale, smem budget and the warp-specialization decision: see FA_PX23_SMEM_FLOATS
 * above and the design notes. In one line: BQ=64/BKV=32 with a 4x2 warp grid and NO hd
 * split, because at hd256 the query x kv tile already fills 8 warps — which deletes px4's second
 * score tile, and with it the naive retile's 104,464 B arena (over the 101,376 B cap). */
template <int HD, int BQ, int BKV>
__device__ void d_flash_prefill_px23(float* __restrict__ Opart, float* __restrict__ mlpart,
                                     const __nv_bfloat16* __restrict__ Q,
                                     const __nv_bfloat16* __restrict__ K,
                                     const __nv_bfloat16* __restrict__ V,
                                     __nv_bfloat16* __restrict__ O, unsigned seq_q, unsigned seq_kv,
                                     unsigned n_head, unsigned n_kv_head, unsigned q_pos0,
                                     unsigned window, unsigned nsplit, unsigned kv_stride,
                                     unsigned kv_mask, float scale, unsigned slice, unsigned nblk,
                                     float* lds, const float* __restrict__ k_scale,
                                     const float* __restrict__ v_scale) {
    KV_ILV_TRAP();
    static_assert(HD == 256 && BQ == 64 && BKV == 32, "px23 arm is the hd256 SLIDING-layer tiling");
    static_assert((int)PLOW_NV_WARPS == 8 && (int)PLOW_NV_THREADS == 256,
                  "px23 warp grids assume 8 warps / 256 threads");
    /* The arm must never outgrow the arena the host allocated (PLOW_NV_PRE_A). A too-large claim
     * does NOT fail at compile time otherwise — it fails as a refused module load at serve time. */
    static_assert(FA_PX23_SMEM_FLOATS(HD, BQ, BKV) <= FA_PRE_SMEM_FLOATS(HD, BQ, BKV),
                  "px23 smem claim exceeds the prefill arena");
    constexpr int PAD = FA_PRE_PAD;      /* bf16/fp16 row pad, 8 elems */
    constexpr int PAD8 = FA_FP8_PAD8_K;  /* e4m3 row pad, 32 bytes */
    constexpr int KSTEPS8 = HD / 32;     /* 8 k32 QK steps (no hd split) */
    constexpr int NJ_QK = BKV / 16;      /* 2 n8 QK sub-tiles per warp (WQK_N = 2) */
    constexpr int WPV_N = 2;             /* hd warp cols */
    constexpr int HDW = HD / WPV_N;      /* 128 */
    constexpr int NJ_PV = HDW / 8;       /* 16 */
    constexpr int KSTEPS_PV = BKV / 16;  /* 2 k16 P.V steps */
    constexpr int HCH8 = HD / 16;        /* 16B cp.async lines per e4m3 row */
    constexpr int QPL = HD / 8;          /* Q elems per lane in the quant pass (8 lanes/row) */

    /* smem: Ss | Vs | qsc | ksc | vsc | Qs8 | Ks8 | Vs8  (== FA_PX23_SMEM_FLOATS).
     * px4's bf16 Qs tile is GONE: it only ever fed the quant pass, which here reads gmem into
     * registers instead. That is what brings hd256 under the cap. */
    float* Ss = lds;                                      /* [BQ][BKV] f32 scores */
    __half* Vs = (__half*)(Ss + BQ * BKV);                /* [BKV][HD+PAD] fp16, v_scale folded */
    float* qsc_s = (float*)(Vs + BKV * (HD + PAD));       /* [BQ] per-query-row Q scale */
    float* ksc_s = qsc_s + BQ;                            /* [BKV] this tile's K row scales */
    float* vsc_s = ksc_s + BKV;                           /* [BKV] this tile's V row scales */
    unsigned char* Qs8 = (unsigned char*)(vsc_s + BKV);   /* [BQ*HD] e4m3, A-FRAGMENT order */
    unsigned char* Ks8 = Qs8 + BQ * HD;                   /* [BKV][HD+PAD8] raw e4m3 */
    unsigned char* Vs8 = Ks8 + BKV * (HD + PAD8);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    /* ONE warp map for both phases: warp owns query rows [wm*16, +16) throughout.
     * QK  : wm = query warp row (4), wn = kv warp col (2, 16 kv cols each, NJ_QK n8 sub-tiles).
     * P.V : wm = query warp row (4), wn = hd warp col (2, HDW=128 each). */
    const int wm = warp >> 1, wn = warp & 1;
    const int r0 = wm * 16 + (lane >> 2); /* this lane's P rows: r0 and r0+8 */
    const int c0 = (lane & 3) * 2;        /* ... and P cols c0,c0+1,c0+8,c0+9 per k16 step */

    const unsigned gqa = n_head / n_kv_head;
    const unsigned n_qt = (seq_q + BQ - 1) / BQ;
    const unsigned n_work = n_qt * n_head * nsplit;
    const float lscale = FA_SCALE(scale);

    for (unsigned w = slice; w < n_work; w += nblk) {
        const unsigned sp = w % nsplit;
        const unsigned h = (w / nsplit) % n_head;
        const unsigned qt = w / (nsplit * n_head);
        const unsigned q0 = qt * BQ;
        const unsigned hkv = h / gqa;

        const unsigned per = (seq_kv + nsplit - 1) / nsplit;
        const unsigned lo = sp * per;
        const unsigned hi = (lo + per < seq_kv) ? (lo + per) : seq_kv;

        const __nv_bfloat16* Qh = Q + (size_t)q0 * n_head * HD + (size_t)h * HD;
        const unsigned char* Kb8 = (const unsigned char*)K + (size_t)hkv * kv_stride * HD;
        const unsigned char* Vb8 = (const unsigned char*)V + (size_t)hkv * kv_stride * HD;
        const float* ksc = k_scale + (size_t)hkv * kv_stride;
        const float* vsc = v_scale + (size_t)hkv * kv_stride;

        __syncthreads(); /* previous item's Vs/Ss/Qs8 reads done before restage */

        /* ---- Q -> e4m3, ONCE per q-tile, straight from gmem through REGISTERS ----------------
         * 8 lanes per row, each owning QPL = HD/8 contiguous bf16 (one coalesced 512 B burst per
         * 8 lanes); 8 warps x 4 rows = 32 rows per pass, BQ/32 passes. Per-row amax via 3 quad
         * shfls -> qinv; the inverse scale lands in qsc_s and multiplies the score together with
         * the K column scale (both factor out of the e4m3 dot exactly as the w8a8 GEMM scales do).
         * Out-of-range rows: amax 0 => qinv 0 => stored bytes 0 and scale 0.
         * No barrier is needed here at all — px4 needed one only because it round-tripped Q
         * through a shared Qs tile that this arm does not have.
         *
         * Store is in A-FRAGMENT order: slot ((qm*KSTEPS8 + kf) << 9) + L*16 + hi8 holds the 8
         * k-bytes lane L reads for its (row lo|hi, kf) m16n8k32 A operand, so the QK loop is ONE
         * conflict-free LDS.128 per k32 step. */
        {
            const int le = lane & 7;
            const int cb = le * QPL;
#pragma unroll 1
            for (int qr = warp * 4 + (lane >> 3); qr < BQ; qr += 32) {
                __nv_bfloat16 qv[QPL];
                const bool inq = (q0 + (unsigned)qr) < seq_q;
                const __nv_bfloat16* src = Qh + (size_t)qr * n_head * HD + cb;
                float amax = 0.0f;
#pragma unroll
                for (int e = 0; e < QPL; e += 8) {
                    uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    if (inq) z = *(const uint4*)(src + e);
                    *(uint4*)&qv[e] = z;
                }
#pragma unroll
                for (int e = 0; e < QPL; e++) amax = fmaxf(amax, fabsf(__bfloat162float(qv[e])));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                const float qinv = (amax > 0.0f) ? (PLOW_FP8_E4M3_MAX / amax) : 0.0f;
                if (le == 0) qsc_s[qr] = amax * (1.0f / PLOW_FP8_E4M3_MAX);
                const int qm = qr >> 4, r7 = qr & 7, hi8 = ((qr >> 3) & 1) * 8;
#pragma unroll
                for (int g = 0; g < QPL / 8; g++) {
                    unsigned u0 = 0, u1 = 0;
#pragma unroll
                    for (int j = 0; j < 4; j++)
                        u0 |= (unsigned)quant_fp8(__bfloat162float(qv[g * 8 + j]) * qinv) << (8 * j);
#pragma unroll
                    for (int j = 0; j < 4; j++)
                        u1 |= (unsigned)quant_fp8(__bfloat162float(qv[g * 8 + 4 + j]) * qinv)
                              << (8 * j);
                    const int c = cb + g * 8;
                    const int kf = c >> 5, L = r7 * 4 + ((c >> 3) & 3);
                    *(uint2*)&Qs8[(((qm * KSTEPS8) + kf) << 9) + L * 16 + hi8] = make_uint2(u0, u1);
                }
            }
        }

        float oacc[NJ_PV][4];
#pragma unroll
        for (int nj = 0; nj < NJ_PV; nj++)
#pragma unroll
            for (int e = 0; e < 4; e++) oacc[nj][e] = 0.0f;
        /* Online-softmax state: REGISTER-resident, rows r0 (j=0) and r0+8 (j=1). Replicated
         * across the WPV_N warps of a query row (identical arithmetic). */
        float m_reg[2] = {FA_NEG_INF, FA_NEG_INF}, l_reg[2] = {0.0f, 0.0f};

        const int qabs_max = (int)(q_pos0 + q0 + BQ - 1);
        unsigned eff_lo = lo;
        if (window) {
            const long wfloor = (long)q_pos0 + q0 - (long)window + 1;
            if (wfloor > (long)lo) eff_lo = ((unsigned)wfloor / BKV) * (unsigned)BKV;
        }
        long cap = (long)hi - 1;
        if ((long)qabs_max < cap) cap = (long)qabs_max;
        const int nt = (cap >= (long)eff_lo) ? (int)((cap - (long)eff_lo) / BKV) + 1 : 0;

        /* Staging: BKV*HCH8 = 512 16B lines per tile over 256 threads = 2 lines each. Ownership
         * is per-thread, which is what makes the V dequant below barrier-free. */
        auto stageK = [&](unsigned kv0) {
            const unsigned kv_b0 = plow_kv_row(kv0, kv_mask);
#pragma unroll
            for (int L = tid; L < BKV * HCH8; L += (int)PLOW_NV_THREADS) {
                const int r = L / HCH8, c16 = (L % HCH8) * 16;
                const unsigned kv = kv0 + (unsigned)r;
                const bool in = (kv < hi);
                const unsigned char* g = in ? Kb8 + (size_t)plow_kv_step(kv_b0 + (unsigned)r, kv_mask) * HD + c16 : Kb8;
                fa_cp_async_cg16(&Ks8[r * (HD + PAD8) + c16], g, in ? 16 : 0);
            }
            fa_cp_commit();
        };
        auto stageV = [&](unsigned kv0) {
            const unsigned kv_b0 = plow_kv_row(kv0, kv_mask);
#pragma unroll
            for (int L = tid; L < BKV * HCH8; L += (int)PLOW_NV_THREADS) {
                const int r = L / HCH8, c16 = (L % HCH8) * 16;
                const unsigned kv = kv0 + (unsigned)r;
                const bool in = (kv < hi);
                const unsigned char* g = in ? Vb8 + (size_t)plow_kv_step(kv_b0 + (unsigned)r, kv_mask) * HD + c16 : Vb8;
                fa_cp_async_cg16(&Vs8[r * (HD + PAD8) + c16], g, in ? 16 : 0);
            }
            fa_cp_commit();
        };

        __syncthreads(); /* Qs8 published before the QK loop reads it */

        /* Prefetch tile 0's K/V row scales into a register (threads 0..2*BKV-1). */
        float sc_pf = 0.0f;
        if (tid < 2 * BKV && nt > 0) {
            const unsigned kvr = eff_lo + (unsigned)(tid & (BKV - 1));
            if (kvr < hi) {
                const unsigned ridx = plow_kv_row(kvr, kv_mask);
                sc_pf = (tid < BKV) ? ksc[ridx] : vsc[ridx];
            }
        }
        if (nt > 0) stageK(eff_lo); /* prologue: K[0] in flight */

        for (int t = 0; t < nt; t++) {
            const unsigned kv0 = eff_lo + (unsigned)t * BKV;
            stageV(kv0); /* V[t] streams under QK[t] + softmax[t] */
            /* Publish the PREFETCHED scales for tile t (STS only — the gmem load was issued a
             * full tile ago), then issue tile t+1's loads. Out-of-range rows carry 0. */
            if (tid < 2 * BKV) {
                ((tid < BKV) ? ksc_s : vsc_s)[tid & (BKV - 1)] = sc_pf;
                const unsigned kvn = kv0 + BKV + (unsigned)(tid & (BKV - 1));
                sc_pf = 0.0f;
                if (kvn < hi) {
                    const unsigned ridx = plow_kv_row(kvn, kv_mask);
                    sc_pf = (tid < BKV) ? ksc[ridx] : vsc[ridx];
                }
            }
            fa_cp_wait<1>(); /* K[t] landed (V[t] is the one outstanding group) */
            __syncthreads();

            /* ---- S = Q.K^T : mma.m16n8k32.e4m3 off Qs8 (A-fragment order) and RAW Ks8 --------
             * 4 independent accumulator chains (NJ_QK sub-tiles x kf parity) so the ~28cyc
             * dependent-QMMA latency never stacks more than 2 deep over the 8 k32 steps. */
            {
                float acc[NJ_QK][4], accB[NJ_QK][4];
#pragma unroll
                for (int nj = 0; nj < NJ_QK; nj++)
#pragma unroll
                    for (int e = 0; e < 4; e++) { acc[nj][e] = 0.0f; accB[nj][e] = 0.0f; }
                const int nn0 = wn * 16 + (lane >> 2);
                const int kb0 = 8 * (lane & 3);
                const uint4* QsAf = (const uint4*)&Qs8[((wm * KSTEPS8) << 9) + lane * 16];
#pragma unroll
                for (int kf = 0; kf < KSTEPS8; kf++) {
                    const uint4 av = QsAf[kf * 32]; /* (kf<<9)/16 uint4 slots */
                    unsigned a8[4];
                    a8[0] = av.x; a8[2] = av.y;
                    a8[1] = av.z; a8[3] = av.w;
#pragma unroll
                    for (int nj = 0; nj < NJ_QK; nj++) {
                        const uint2 bb =
                            *(const uint2*)&Ks8[(nn0 + nj * 8) * (HD + PAD8) + kb0 + kf * 32];
                        unsigned b8[2] = {bb.x, bb.y};
                        if (kf & 1) fa_mma_fp8_k32(accB[nj], a8, b8, accB[nj]);
                        else fa_mma_fp8_k32(acc[nj], a8, b8, acc[nj]);
                    }
                }
                /* C layout: acc[0],acc[1] = row (lane>>2), kv cols 2*(lane&3),+1; acc[2],acc[3]
                 * = row +8. Adjacent kv cols -> two STS.64 per sub-tile. */
                const int kc0 = wn * 16 + (lane & 3) * 2;
                const int qlo = wm * 16 + (lane >> 2);
                const float q0s = qsc_s[qlo], q1s = qsc_s[qlo + 8];
#pragma unroll
                for (int nj = 0; nj < NJ_QK; nj++) {
                    const int kc = kc0 + nj * 8;
                    const float ks0 = ksc_s[kc] * lscale, ks1 = ksc_s[kc + 1] * lscale;
                    const float a0 = acc[nj][0] + accB[nj][0], a1 = acc[nj][1] + accB[nj][1],
                                a2 = acc[nj][2] + accB[nj][2], a3 = acc[nj][3] + accB[nj][3];
                    *(float2*)&Ss[qlo * BKV + kc] = make_float2(a0 * ks0 * q0s, a1 * ks1 * q0s);
                    *(float2*)&Ss[(qlo + 8) * BKV + kc] =
                        make_float2(a2 * ks0 * q1s, a3 * ks1 * q1s);
                }
            }
            __syncthreads(); /* Ss published; Ks8 free for K[t+1] */

            if (t + 1 < nt) stageK(kv0 + BKV);
            else fa_cp_commit(); /* keep group counts symmetric for the V wait below */

            const unsigned rmax = (hi - kv0 < (unsigned)BKV) ? (hi - kv0) : (unsigned)BKV;

            /* ---- V[t] wait + OWN-BYTES dequant e4m3 -> fp16, v_scale FOLDED IN ----------------
             * Each thread dequants exactly the lines it staged, so no visibility barrier is
             * needed before it; the post-softmax __syncthreads publishes Vs to every P.V warp.
             * |V*vsc| is the real activation magnitude (comfortably fp16), so P stays unscaled
             * in [0,1] and the softmax path carries no per-element scale. */
            fa_cp_wait<1>();
            {
#pragma unroll
                for (int L = tid; L < BKV * HCH8; L += (int)PLOW_NV_THREADS) {
                    const int r = L / HCH8, c16 = (L % HCH8) * 16;
                    const __half2 vs2 = __float2half2_rn(vsc_s[r]);
                    const uint4 raw = *(const uint4*)&Vs8[r * (HD + PAD8) + c16];
                    __half2 h2;
                    uint2 dlo, dhi;
                    uint4 out0;
#define FA_PX23_CVT8(dst, wrd)                                                                      \
    {                                                                                               \
        __half2_raw hr0 =                                                                           \
            __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)((wrd) & 0xffffu), __NV_E4M3);         \
        __half2_raw hr1 =                                                                           \
            __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)((wrd) >> 16), __NV_E4M3);             \
        h2 = __hmul2(*(__half2*)&hr0, vs2);                                                         \
        (dst).x = *(unsigned*)&h2;                                                                  \
        h2 = __hmul2(*(__half2*)&hr1, vs2);                                                         \
        (dst).y = *(unsigned*)&h2;                                                                  \
    }
                    FA_PX23_CVT8(dlo, raw.x);
                    FA_PX23_CVT8(dhi, raw.y);
                    out0.x = dlo.x; out0.y = dlo.y; out0.z = dhi.x; out0.w = dhi.y;
                    *(uint4*)&Vs[r * (HD + PAD) + c16] = out0;
                    FA_PX23_CVT8(dlo, raw.z);
                    FA_PX23_CVT8(dhi, raw.w);
                    out0.x = dlo.x; out0.y = dlo.y; out0.z = dhi.x; out0.w = dhi.y;
                    *(uint4*)&Vs[r * (HD + PAD) + c16 + 8] = out0;
#undef FA_PX23_CVT8
                }
            }

            /* ---- REGISTER softmax, fused into the P.V A-fragments ----------------------------
             * BKV=32 is TWO k16 P.V steps, so each lane owns 8 P elements: cols
             * {c0,c0+1,c0+8,c0+9} and the same +16. The row reduction is still two quad shfls
             * (4 lanes x 8 elems = 32 cols = BKV) and P never touches smem. */
            unsigned af_pv[KSTEPS_PV][4];
            {
                float p[2][4 * KSTEPS_PV];
                float corr[2];
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int row = r0 + j * 8;
                    const int qabs = (int)(q_pos0 + q0 + row);
                    float s[4 * KSTEPS_PV], mx = FA_NEG_INF;
#pragma unroll
                    for (int ks = 0; ks < KSTEPS_PV; ks++) {
                        const float2 v0 = *(const float2*)&Ss[row * BKV + ks * 16 + c0];
                        const float2 v1 = *(const float2*)&Ss[row * BKV + ks * 16 + c0 + 8];
                        s[ks * 4 + 0] = v0.x; s[ks * 4 + 1] = v0.y;
                        s[ks * 4 + 2] = v1.x; s[ks * 4 + 3] = v1.y;
                    }
#pragma unroll
                    for (int ci = 0; ci < 4 * KSTEPS_PV; ci++) {
                        const int col = (ci >> 2) * 16 + c0 + (ci & 1) + ((ci >> 1) & 1) * 8;
                        const int kv = (int)kv0 + col;
                        bool masked = ((unsigned)col >= rmax) || (kv > qabs);
                        if (window) masked |= ((unsigned)(qabs - kv) >= window);
                        if (masked) s[ci] = FA_NEG_INF;
                        mx = fmaxf(mx, s[ci]);
                    }
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                    const float m_new = fmaxf(m_reg[j], mx);
                    corr[j] = (m_reg[j] == FA_NEG_INF) ? 0.0f : FA_EXP(m_reg[j] - m_new);
                    float lsum = 0.0f;
#pragma unroll
                    for (int ci = 0; ci < 4 * KSTEPS_PV; ci++) {
                        p[j][ci] = (s[ci] == FA_NEG_INF || m_new == FA_NEG_INF)
                                       ? 0.0f
                                       : FA_EXP(s[ci] - m_new);
                        lsum += p[j][ci];
                    }
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
                    l_reg[j] = l_reg[j] * corr[j] + lsum;
                    m_reg[j] = m_new;
                }
                /* A fragment per k16 step: [0]=(r0,klo) [1]=(r0+8,klo) [2]=(r0,khi) [3]=(r0+8,khi). */
#pragma unroll
                for (int ks = 0; ks < KSTEPS_PV; ks++) {
                    __half2 hh;
                    hh = __floats2half2_rn(p[0][ks * 4 + 0], p[0][ks * 4 + 1]);
                    af_pv[ks][0] = *(unsigned*)&hh;
                    hh = __floats2half2_rn(p[1][ks * 4 + 0], p[1][ks * 4 + 1]);
                    af_pv[ks][1] = *(unsigned*)&hh;
                    hh = __floats2half2_rn(p[0][ks * 4 + 2], p[0][ks * 4 + 3]);
                    af_pv[ks][2] = *(unsigned*)&hh;
                    hh = __floats2half2_rn(p[1][ks * 4 + 2], p[1][ks * 4 + 3]);
                    af_pv[ks][3] = *(unsigned*)&hh;
                }
#pragma unroll
                for (int nj = 0; nj < NJ_PV; nj++) {
                    oacc[nj][0] *= corr[0];
                    oacc[nj][1] *= corr[0];
                    oacc[nj][2] *= corr[1];
                    oacc[nj][3] *= corr[1];
                }
            }

            __syncthreads(); /* the own-bytes fp16 Vs is now visible to every P.V warp */

            /* O += P.V, fp16 mma twin. ks outer / nj inner: all NJ_PV mmas of a step are
             * independent, so the dependent chain is KSTEPS_PV deep, not NJ_PV*KSTEPS_PV. */
#pragma unroll
            for (int ks = 0; ks < KSTEPS_PV; ks++)
#pragma unroll
                for (int nj = 0; nj < NJ_PV; nj++) {
                    unsigned bf[2];
                    fa_ldmatrix_x2_trans(
                        bf, &Vs[(ks * 16 + (lane % 16)) * (HD + PAD) + wn * HDW + nj * 8]);
                    fa_mma_f16(oacc[nj], af_pv[ks], bf, oacc[nj]);
                }
            __syncthreads(); /* P.V done reading Vs before V[t+1] restages it */
        }

        /* Epilogue: m/l come straight from this lane's registers. */
#pragma unroll
        for (int nj = 0; nj < NJ_PV; nj++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const unsigned qrow = (unsigned)(r0 + (e >> 1) * 8);
                const unsigned qabs_row = q0 + qrow;
                if (qabs_row >= seq_q) continue;
                const int hd = wn * HDW + nj * 8 + (lane & 3) * 2 + (e & 1);
                if (nsplit > 1) {
                    Opart[((size_t)(qabs_row * n_head + h) * nsplit + sp) * HD + hd] = oacc[nj][e];
                } else {
                    const float lv = l_reg[e >> 1];
                    const float inv = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                    O[(size_t)(qabs_row * n_head + h) * HD + hd] =
                        __float2bfloat16(oacc[nj][e] * inv);
                }
            }
        if (nsplit > 1 && wn == 0 && (lane & 3) == 0) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const unsigned qabs_row = q0 + (unsigned)(r0 + j * 8);
                if (qabs_row >= seq_q) continue;
                float* ml = mlpart + ((size_t)(qabs_row * n_head + h) * nsplit + sp) * 2;
                ml[0] = m_reg[j];
                ml[1] = l_reg[j];
            }
        }
    }
}
#endif /* PX-23 hd256 fp8 arm */

/* PX-1 STAGE 2 (varlen): `req` (default nullptr = legacy single-request, byte-identical) is the
 * packed chunk's request table [R, {q0, qlen, slot, kvlen} per request]. In varlen mode ONE
 * persistent-grid pass enumerates the UNION of every request's (q_tile, head) work items —
 * request-major, head-fastest — instead of stage 1's R serial full-grid passes (each paying its
 * own partial-wave tail). Query tiles are PER-REQUEST (tile r,qt covers rows [q0 + qt*BQ,
 * q0 + min((qt+1)*BQ, qlen)) and never spans a request boundary; tail rows past qlen stage zero
 * and are dropped by the sq epilogue bound), and each item's K/V base is slot-offset into the
 * batch-major cache — so cross-request attention is impossible by construction (block-diagonal
 * causal on full layers; per-request independent windows on sliding layers), and the per-item
 * math is IDENTICAL to the stage-1 serial per-request call (bit-exact outputs). nsplit is forced
 * to 1 per item (fused epilogue; the host neuters FLASH_MERGE in batched mode). */
template <int HD, int BQ, int BKV>
__device__ void d_flash_prefill(float* __restrict__ Opart, float* __restrict__ mlpart,
                                const __nv_bfloat16* __restrict__ Q,
                                const __nv_bfloat16* __restrict__ K,
                                const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ O,
                                unsigned seq_q, unsigned seq_kv, unsigned n_head, unsigned n_kv_head,
                                unsigned q_pos0, unsigned window, unsigned nsplit,
                                unsigned kv_stride, unsigned kv_mask, float scale, unsigned slice,
                                unsigned nblk, float* lds, const int* __restrict__ req = nullptr,
                                const void* __restrict__ mapkv = nullptr) {
    KV_ILV_TRAP();
#if defined(PLOW_NV_HOPPER)
    /* sm_90a FORK first: when the wgmma arm claims the shape (always for <256,64,32>; for
     * <512,64,16> under PLOW_NV_FA512_WG) it beats the px4 mma.sync arm below. */
    if constexpr (FA_SM90_WG_ELIGIBLE(HD, BQ, BKV)) {
#if PLOW_NV_FA_V3
        /* v3 needs the TMA K/V maps and the fused (nsplit 1) epilogue; anything else keeps
         * the shipped body. */
        if constexpr (HD == 256 || HD == 512) {
            if (nsplit == 1 && O && mapkv) {
                /* fused: mlpart carries the split-KV workspace (devgen `fa_ws`) */
                d_flash_prefill_sm90_v3<HD>(Q, O, seq_q, seq_kv, n_head, n_kv_head, q_pos0, window,
                                            kv_stride, kv_mask, scale, slice, nblk, lds, req,
                                            mapkv, mlpart);
                return;
            }
#if PLOW_NV_FA_V3 >= 2
            /* v3-only object: the shipped bodies are not compiled in. */
            __trap();
            return;
#endif
        }
        if constexpr (!(PLOW_NV_FA_V3 >= 2 && (HD == 256 || HD == 512)))
#endif
        d_flash_prefill_sm90<HD, BQ, BKV>(Opart, mlpart, Q, K, V, O, seq_q, seq_kv, n_head,
                                          n_kv_head, q_pos0, window, nsplit, kv_stride, kv_mask,
                                          scale, slice, nblk, lds, req, mapkv);
        return;
    }
#endif
    /* px4 must not even INSTANTIATE when the wgmma arm claims the shape: its static_assert
     * pins BQ==32, and the <512,64,16> flagged shape reaches here as compiled-but-dead code. */
#if defined(PLOW_NV_HOPPER)
    constexpr bool fa_px4_takes = FA_PX4_ELIGIBLE(HD) && !FA_SM90_WG_ELIGIBLE(HD, BQ, BKV);
#else
    constexpr bool fa_px4_takes = FA_PX4_ELIGIBLE(HD);
#endif
    if constexpr (fa_px4_takes) {
        /* MERGE (px4 + PX-1 stage-2): the restructured hd512 kernel has NO req/varlen awareness,
         * so route only the legacy single-request path (req==nullptr) through it. Batched varlen
         * (req!=nullptr) falls through to the block-diagonal body below on ALL HD to preserve
         * per-request masking (Gate B); px1-varlen measured full-layer varlen as locality-neutral,
         * so no perf is left on the table here. */
        if (req == nullptr) {
            d_flash_prefill_px4<HD, BQ, BKV>(Opart, mlpart, Q, K, V, O, seq_q, seq_kv, n_head,
                                             n_kv_head, q_pos0, window, nsplit, kv_stride, kv_mask,
                                             scale, slice, nblk, lds);
            return;
        }
    }
    /* T21: the shared mma.sync body must not INSTANTIATE for wgmma-claimed shapes —
     * <256,64,64>'s BKV breaks its lane-per-kv softmax static_assert. The asserts below are
     * template-dependent, so the discarded branch stays uninstantiated. */
#if defined(PLOW_NV_HOPPER)
    if constexpr (!FA_SM90_WG_ELIGIBLE(HD, BQ, BKV)) {
#else
    if constexpr (true) {
#endif
    static_assert(HD % 32 == 0, "HD must be a multiple of the warp width");
    static_assert(HD % 16 == 0 && BQ % 16 == 0 && BKV % 16 == 0, "mma m16n8k16 tiling");
    constexpr int PAD = FA_PRE_PAD;
    constexpr int WQK_N = 2;
    constexpr int WQK_M = BQ / 16;
    constexpr int WN = BKV / WQK_N;
    constexpr int NJ = WN / 8;
    constexpr int KSTEPS = HD / 16;
    static_assert(WN % 8 == 0, "kv cols per warp must be a multiple of 8");
    static_assert(WQK_M * WQK_N <= (int)PLOW_NV_WARPS, "QK warp grid exceeds the block");
    constexpr int WPV_M = BQ / 16;
    constexpr int WPV_N = (int)PLOW_NV_WARPS / WPV_M;
    constexpr int HDW = HD / WPV_N;
    constexpr int NJ_PV = HDW / 8;
    constexpr int KSTEPS_PV = BKV / 16;
    static_assert(WPV_M * WPV_N == (int)PLOW_NV_WARPS, "P.V grid must use all warps");
    static_assert(HD % WPV_N == 0 && HDW % 8 == 0, "hd slice must be a multiple of 8");
    constexpr int RPW_S = BQ / (int)PLOW_NV_WARPS;
    constexpr int SOFT_COLS = BKV > 32 ? BKV / 32 : 1;
    static_assert(BKV <= 64, "softmax reduction supports at most 2 kv cols per lane");
    static_assert(BKV <= 32 || BKV % 32 == 0, "BKV > 32 must be a multiple of 32");
    constexpr int HCH = HD / 8; /* 16B cp.async lines per K/V row */
    constexpr int VBUF = FA_PRE_VBUF(HD); /* T7 L1: 2 on hd512 (V double-buffer), 1 on hd256 */
    constexpr int VBSZ = BKV * (HD + PAD); /* one V buffer's bf16 count */

    float* Ss = lds;
    float* m_arr = Ss + BQ * BKV;
    float* l_arr = m_arr + BQ;
    float* corr_arr = l_arr + BQ;
    __nv_bfloat16* Qs = (__nv_bfloat16*)(corr_arr + BQ);   /* [BQ][HD+PAD] */
    __nv_bfloat16* Ks = Qs + BQ * (HD + PAD);              /* [BKV][HD+PAD] NATURAL (cp.async) */
    __nv_bfloat16* Vs = Ks + BKV * (HD + PAD);             /* [VBUF][BKV][HD+PAD] natural ring */
    __nv_bfloat16* Ps = Vs + VBUF * VBSZ;                  /* [BQ][BKV+PAD] softmax probs */

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const unsigned gqa = n_head / n_kv_head;
    const float lscale = FA_SCALE(scale);
    const int qk_wm = warp / WQK_N, qk_wn = warp % WQK_N;
    const bool qk_active = warp < WQK_M * WQK_N;
    const int pv_wm = warp / WPV_N, pv_wn = warp % WPV_N;

    /* Work-item count. Varlen: Σ_r ceil(qlen_r/BQ) * n_head (nsplit forced 1); qlen<=0 requests
     * contribute nothing. req is block-uniform gmem, so this scan (and the per-item decode below)
     * is a handful of broadcast loads — noise against a tile of tensor-core work. */
    unsigned n_work;
    if (req) {
        n_work = 0;
        for (int r = 0; r < req[0]; r++) {
            const int qlen = req[2 + 4 * r];
            if (qlen > 0) n_work += (unsigned)((qlen + BQ - 1) / BQ) * n_head;
        }
    } else {
        n_work = ((seq_q + BQ - 1) / BQ) * n_head * nsplit;
    }

    for (unsigned w = slice; w < n_work; w += nblk) {
        /* Decode w -> (request, q_tile, head). Per-item locals shadow the single-request params:
         * sq/skv/qp0/ns and the request's Q/O row base + slot KV base. Legacy (req==nullptr) keeps
         * the exact stage-1 decode and zero offsets — byte-identical. */
        unsigned sp, h, q0, sq = seq_q, skv = seq_kv, qp0 = q_pos0, ns = nsplit;
        size_t qoff = 0, kvoff = 0;
        if (req) {
            unsigned rem = w;
            int r = 0, qlen;
            for (;;) {
                qlen = req[2 + 4 * r];
                const unsigned nw_r =
                    (qlen > 0) ? (unsigned)((qlen + BQ - 1) / BQ) * n_head : 0u;
                if (rem < nw_r) break;
                rem -= nw_r;
                r++;
            }
            const int rq0 = req[1 + 4 * r], slot = req[3 + 4 * r], kvlen = req[4 + 4 * r];
            sp = 0;
            ns = 1;
            h = rem % n_head;
            q0 = (rem / n_head) * BQ;
            sq = (unsigned)qlen;
            skv = (unsigned)kvlen;
            qp0 = (unsigned)(kvlen - qlen);
            qoff = (size_t)rq0 * n_head * HD;
            kvoff = (size_t)slot * n_kv_head * (size_t)kv_stride * HD;
        } else {
            sp = w % nsplit;
            h = (w / nsplit) % n_head;
            q0 = (w / (nsplit * n_head)) * BQ;
        }
        const unsigned hkv = h / gqa;

        const unsigned per = (skv + ns - 1) / ns;
        const unsigned lo = sp * per;
        const unsigned hi = (lo + per < skv) ? (lo + per) : skv;

        const __nv_bfloat16* Qh = Q + qoff + (size_t)q0 * n_head * HD + (size_t)h * HD;
        const __nv_bfloat16* Kb = K + kvoff + (size_t)hkv * kv_stride * HD;
        const __nv_bfloat16* Vb = V + kvoff + (size_t)hkv * kv_stride * HD;

        __syncthreads(); /* previous item's Qs/Ks/Vs reads done before restage */
        for (int idx = tid; idx < BQ * HD; idx += (int)PLOW_NV_THREADS) {
            int r = idx / HD, c = idx % HD;
            __nv_bfloat16 v = __float2bfloat16(0.f);
            if (q0 + r < sq) v = Qh[(size_t)r * n_head * HD + c];
            Qs[r * (HD + PAD) + c] = v;
        }

        float oacc[NJ_PV][4];
#pragma unroll
        for (int nj = 0; nj < NJ_PV; nj++)
#pragma unroll
            for (int e = 0; e < 4; e++) oacc[nj][e] = 0.0f;
        for (int r = tid; r < BQ; r += (int)PLOW_NV_THREADS) {
            m_arr[r] = FA_NEG_INF;
            l_arr[r] = 0.0f;
        }

        /* Tile enumeration: same union range [eff_lo, causal/hi cap) as T4, but computed up front so
         * the cp.async pipeline can prefetch across the fixed tile count. */
        const int qabs_max = (int)(qp0 + q0 + BQ - 1);
        unsigned eff_lo = lo;
        if (window) {
            const long wfloor = (long)qp0 + q0 - (long)window + 1;
            if (wfloor > (long)lo) eff_lo = ((unsigned)wfloor / BKV) * (unsigned)BKV;
        }
        long cap = (long)hi - 1;                       /* last kv0 < hi */
        if ((long)qabs_max < cap) cap = (long)qabs_max; /* causal: no tile beyond newest query */
        const int nt = (cap >= (long)eff_lo) ? (int)((cap - (long)eff_lo) / BKV) + 1 : 0;

        /* Stage helpers: K/V rows are contiguous [kv][hd]; each thread cp.async's 16B (8 bf16) lines,
         * zero-filling out-of-range kv (src-size 0). K NATURAL Ks[kv][hd] (was KsT[hd][kv]). */
        auto stageK = [&](unsigned kv0) {
            const unsigned kv_b0 = plow_kv_row(kv0, kv_mask);
            for (int L = tid; L < BKV * HCH; L += (int)PLOW_NV_THREADS) {
                int r = L / HCH, c8 = (L % HCH) * 8;
                unsigned kv = kv0 + (unsigned)r;
                bool in = (kv < hi);
                const __nv_bfloat16* g = in ? Kb + (size_t)plow_kv_step(kv_b0 + (unsigned)r, kv_mask) * HD + c8 : Kb;
                fa_cp_async_cg16(&Ks[r * (HD + PAD) + c8], g, in ? 16 : 0);
            }
            fa_cp_commit();
        };
        auto stageV = [&](unsigned kv0, int buf) {
            const unsigned kv_b0 = plow_kv_row(kv0, kv_mask);
            __nv_bfloat16* dst = Vs + (size_t)buf * VBSZ;
            for (int L = tid; L < BKV * HCH; L += (int)PLOW_NV_THREADS) {
                int r = L / HCH, c8 = (L % HCH) * 8;
                unsigned kv = kv0 + (unsigned)r;
                bool in = (kv < hi);
                const __nv_bfloat16* g = in ? Vb + (size_t)plow_kv_step(kv_b0 + (unsigned)r, kv_mask) * HD + c8 : Vb;
                fa_cp_async_cg16(&dst[r * (HD + PAD) + c8], g, in ? 16 : 0);
            }
            fa_cp_commit();
        };

        __syncthreads(); /* Qs + m/l init published before the pipeline reads/writes */

        if (nt > 0) {
            stageK(eff_lo);                        /* prologue: K[0] in flight */
            if (VBUF > 1) stageV(eff_lo, 0);       /* double-buffer: V[0] prefetched too */
        }

        for (int t = 0; t < nt; t++) {
            const unsigned kv0 = eff_lo + (unsigned)t * BKV;
            const int vb = t % VBUF;               /* V[t]'s buffer in the ring */
            /* Single-buffer (hd256): V[t] staged at the tile top, overlaps QK[t]+softmax[t] only.
             * Double-buffer (hd512): V[t] is ALREADY in flight (prologue or the previous iter's
             * prefetch), so nothing is staged here — V[t+1] is prefetched below, during P.V[t]. */
            if (VBUF == 1) stageV(kv0, 0);
            fa_cp_wait<1>();       /* K[t] (older group) landed; V[t] may still stream */
            __syncthreads();

            /* S = Q.K^T for this tile via mma.sync, scaled, written to Ss[BQ][BKV]. K read NON-.trans
             * from the natural Ks[kv][hd] — the T3-proven equivalent of the T4 transposed .trans read. */
            if (qk_active) {
                float acc[NJ][4];
#pragma unroll
                for (int nj = 0; nj < NJ; nj++)
#pragma unroll
                    for (int e = 0; e < 4; e++) acc[nj][e] = 0.f;
#pragma unroll
                for (int kf = 0; kf < KSTEPS; kf++) {
                    unsigned af[4];
                    fa_ldmatrix_x4(af, &Qs[(qk_wm * 16 + (lane % 16)) * (HD + PAD) +
                                          kf * 16 + (lane / 16) * 8]);
                    unsigned bf[NJ][2];
#pragma unroll
                    for (int nj = 0; nj < NJ; nj++) {
                        const int n = qk_wn * WN + nj * 8 + (lane & 7);
                        const int kcol = kf * 16 + ((lane >> 3) & 1) * 8;
                        fa_ldmatrix_x2(bf[nj], &Ks[n * (HD + PAD) + kcol]);
                    }
#pragma unroll
                    for (int nj = 0; nj < NJ; nj++) fa_mma(acc[nj], af, bf[nj], acc[nj]);
                }
#pragma unroll
                for (int nj = 0; nj < NJ; nj++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        int qr = qk_wm * 16 + (lane / 4) + (e / 2) * 8;
                        int kc = qk_wn * WN + nj * 8 + (lane % 4) * 2 + (e % 2);
                        Ss[qr * BKV + kc] = acc[nj][e] * lscale;
                    }
            }
            __syncthreads(); /* Ss published; Ks now free to be overwritten by K[t+1] */

            /* K is dead after QK: prefetch K[t+1] now so it streams under softmax[t]+P.V[t]. On the
             * last tile issue an EMPTY commit so the group count stays right and the V wait below
             * (which must complete V[t], an older group) is never a no-op. */
            if (t + 1 < nt) stageK(kv0 + BKV);
            else fa_cp_commit();

            /* Double-buffer only: prefetch V[t+1] into the OTHER ring buffer NOW, so it streams
             * gmem->smem during softmax[t]+P.V[t] instead of stalling at the next tile's top. The
             * target buffer (t+1)%VBUF was last read by P.V[t-1] whose trailing __syncthreads freed
             * it; V[t] lives in the DISTINCT buffer vb, so this write cannot clobber the P.V[t] read.
             * Empty commit on the last tile keeps the group count symmetric with K's. */
            if (VBUF > 1) {
                if (t + 1 < nt) stageV(kv0 + BKV, (t + 1) % VBUF);
                else fa_cp_commit();
            }

            const unsigned rmax = (hi - kv0 < (unsigned)BKV) ? (hi - kv0) : (unsigned)BKV;

#pragma unroll
            for (int rr = 0; rr < RPW_S; rr++) {
                const int row = warp * RPW_S + rr;
                const int qabs = (int)(qp0 + q0 + row);
                float sv[SOFT_COLS];
                bool active[SOFT_COLS];
#pragma unroll
                for (int sc = 0; sc < SOFT_COLS; sc++) {
                    sv[sc] = FA_NEG_INF;
                    active[sc] = false;
                    const unsigned col = lane + sc * 32;
                    if (col < rmax) {
                        const int kv = (int)kv0 + col;
                        bool masked = (kv > qabs);
                        if (window) masked |= ((unsigned)(qabs - kv) >= window);
                        if (!masked) { sv[sc] = Ss[row * BKV + col]; active[sc] = true; }
                    }
                }
                float local_max = sv[0];
#pragma unroll
                for (int sc = 1; sc < SOFT_COLS; sc++) local_max = fmaxf(local_max, sv[sc]);
                const float rowmax = warp_max32(local_max);
                const float m_old = m_arr[row];
                const float m_new = fmaxf(m_old, rowmax);
                const float corr = (m_old == FA_NEG_INF) ? 0.0f : FA_EXP(m_old - m_new);
                float psum = 0.0f;
#pragma unroll
                for (int sc = 0; sc < SOFT_COLS; sc++) {
                    const unsigned col = lane + sc * 32;
                    const float p = (active[sc] && m_new != FA_NEG_INF)
                                      ? FA_EXP(sv[sc] - m_new) : 0.0f;
                    if (col < (unsigned)BKV)
                        Ps[row * (BKV + PAD) + col] = __float2bfloat16(p);
                    psum += p;
                }
                const float rowsum = warp_sum32(psum);
                if (lane == 0) {
                    l_arr[row] = l_arr[row] * corr + rowsum;
                    m_arr[row] = m_new;
                    corr_arr[row] = corr;
                }
            }
            /* Drain V[t]. Single-buffer: {V[t], K[t+1]/empty} in flight, wait<1> completes V[t].
             * Double-buffer: {K[t+1]/empty, V[t+1]/empty} are ALSO in flight, so V[t] is 3rd-oldest
             * of {V[t], K[t+1], V[t+1]} — wait<2> completes it while leaving K[t+1]+V[t+1] streaming. */
            if (VBUF > 1) fa_cp_wait<2>();
            else fa_cp_wait<1>();
            __syncthreads();

            __nv_bfloat16* Vd = Vs + (size_t)vb * VBSZ; /* this tile's V ring buffer */
            {
                const float c_lo = corr_arr[pv_wm * 16 + (lane >> 2)];
                const float c_hi = corr_arr[pv_wm * 16 + (lane >> 2) + 8];
#pragma unroll
                for (int nj = 0; nj < NJ_PV; nj++) {
                    oacc[nj][0] *= c_lo;
                    oacc[nj][1] *= c_lo;
                    oacc[nj][2] *= c_hi;
                    oacc[nj][3] *= c_hi;
                }
#pragma unroll
                for (int kf = 0; kf < KSTEPS_PV; kf++) {
                    unsigned af[4];
                    fa_ldmatrix_x4(af, &Ps[(pv_wm * 16 + (lane % 16)) * (BKV + PAD) +
                                          kf * 16 + (lane / 16) * 8]);
#pragma unroll
                    for (int nj = 0; nj < NJ_PV; nj++) {
                        unsigned bf[2];
                        fa_ldmatrix_x2_trans(bf, &Vd[(kf * 16 + (lane % 16)) * (HD + PAD) +
                                                     pv_wn * HDW + nj * 8]);
                        fa_mma(oacc[nj], af, bf, oacc[nj]);
                    }
                }
            }
            __syncthreads(); /* P.V done reading Vs[vb] before it is reused VBUF tiles later */
        }

        /* Epilogue — identical to T4; varlen (ns==1) writes land at the request's O row base. */
#pragma unroll
        for (int nj = 0; nj < NJ_PV; nj++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const unsigned qrow = (unsigned)(pv_wm * 16 + (lane >> 2) + (e >> 1) * 8);
                const unsigned qabs_row = q0 + qrow;
                if (qabs_row >= sq) continue;
                const int hd = pv_wn * HDW + nj * 8 + (lane & 3) * 2 + (e & 1);
                if (ns > 1) {
                    Opart[((size_t)(qabs_row * n_head + h) * ns + sp) * HD + hd] = oacc[nj][e];
                } else {
                    const float lv = l_arr[qrow];
                    const float inv = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                    O[qoff + (size_t)(qabs_row * n_head + h) * HD + hd] =
                        __float2bfloat16(oacc[nj][e] * inv);
                }
            }
        if (ns > 1) {
            for (int qrow = tid; qrow < BQ; qrow += (int)PLOW_NV_THREADS) {
                const unsigned qabs_row = q0 + (unsigned)qrow;
                if (qabs_row >= sq) continue;
                float* ml = mlpart + ((size_t)(qabs_row * n_head + h) * ns + sp) * 2;
                ml[0] = m_arr[qrow];
                ml[1] = l_arr[qrow];
            }
        }
    }
    }
}
#endif /* PLOW_NV_FA_PIPE */

/* ---- PX-1 cross-request batched prefill: block-diagonal varlen flash (STAGE 2) -----------------
 * `req` (host-patched t6, nullptr on every legacy packet) is the packed chunk's request table:
 *   req[0] = R;  req[1+4r..] = { q0, qlen, slot, kvlen } per request r.
 * The packed launch's GEMMs run all requests' rows as one M = Σ qlen matrix (rows are
 * independent), but attention is BLOCK-DIAGONAL: request r's queries (rows [q0, q0+qlen) of the
 * activation tile, absolute positions [kvlen-qlen, kvlen)) attend ONLY request r's KV, which
 * lives in seq-slot `slot` of the batch-major cache (+ slot*n_kv_head*kv_stride*HD elements).
 * STAGE 2 (PIPE=1, the shipped object): for the sliding (hd256) layers d_flash_prefill enumerates
 * all requests' query tiles in ONE persistent-grid pass (the standard varlen/cu_seqlens layout,
 * req as the seqlens table) — no more R serial passes each paying a partial-wave tail. The hd512
 * FULL layers stay serial-per-request (see the merge note in d_flash_prefill_mux: px4 has no varlen
 * arm and fused hd512 varlen is locality-negative). Per-item math is identical to the stage-1
 * serial call, so outputs are bit-exact either way. The PIPE=0 A/B control object keeps the
 * stage-1 serial loop (its d_flash_prefill has no varlen arm). */
template <int HD, int BQ, int BKV>
__device__ void d_flash_prefill_mux(const int* __restrict__ req, float* __restrict__ Opart,
                                    float* __restrict__ mlpart,
                                    const __nv_bfloat16* __restrict__ Q,
                                    const __nv_bfloat16* __restrict__ K,
                                    const __nv_bfloat16* __restrict__ V,
                                    __nv_bfloat16* __restrict__ O, unsigned seq_q, unsigned seq_kv,
                                    unsigned n_head, unsigned n_kv_head, unsigned q_pos0,
                                    unsigned window, unsigned nsplit, unsigned kv_stride,
                                    unsigned kv_mask, float scale, unsigned slice, unsigned nblk,
                                    float* lds, const void* __restrict__ mapkv = nullptr,
                                    const unsigned* __restrict__ span = nullptr) {
    KV_ILV_TRAP();
    /* `span` (FlashPrefill i7 high half; an encoder's bidirectional rows, indexed by packed query
     * row): only the PIPE=0, non-V3 body masks it. */
#if PLOW_NV_FA_PIPE || PLOW_NV_FA_V3
    if (span) { __trap(); return; }
#endif
#if PLOW_NV_PACKED_REQUEST
    if (req) {
        const unsigned count=(unsigned)req[0];
#if defined(PLOW_NV_HOPPER) && PLOW_NV_FA_PIPE && defined(PLOW_NV_PACKED_FA_WGMMA) && PLOW_NV_PACKED_FA_WGMMA
        if constexpr (FA_SM90_WG_ELIGIBLE(HD, BQ, BKV)) {
            if (O && nsplit == 1) {
                // Packed mapkv holds per-slot pointers, not a CUtensorMap pair.
#if defined(PLOW_NV_PACKED_FA_TMA) && PLOW_NV_PACKED_FA_TMA
                const void* packed_maps = mapkv;
#else
                const void* packed_maps = nullptr;
#endif
                d_flash_prefill<HD,BQ,BKV>(Opart,mlpart,Q,K,V,O,seq_q,seq_kv,
                    n_head,n_kv_head,q_pos0,window,nsplit,kv_stride,kv_mask,
                    scale,slice,nblk,lds,req,packed_maps);
                const unsigned real=req[1+4*(count-1)]+req[2+4*(count-1)];
                const size_t begin=(size_t)real*n_head*HD, end=(size_t)seq_q*n_head*HD;
                for (size_t i=begin+(size_t)slice*blockDim.x+threadIdx.x;i<end;i+=(size_t)nblk*blockDim.x)
                    O[i]=__float2bfloat16(0.0f);
                return;
            }
        }
#endif
#if PLOW_NV_FA_PIPE
        /* hd128: ONE varlen pass over every request's (q tile, head) items (the stage-2 body,
         * per-item math identical to the serial loop below) instead of R serial passes that
         * each fill 2 x n_head of the grid's blocks (Veena 4 x 128-row prompts: 62 us). */
        if constexpr (HD == 128) {
            if (O && nsplit == 1) {
#if defined(PLOW_NV_PACKED_FA_TMA) && PLOW_NV_PACKED_FA_TMA
                const void* packed_maps = mapkv;
#else
                const void* packed_maps = nullptr;
#endif
                d_flash_prefill<HD,BQ,BKV>(Opart,mlpart,Q,K,V,O,seq_q,seq_kv,
                    n_head,n_kv_head,q_pos0,window,nsplit,kv_stride,kv_mask,
                    scale,slice,nblk,lds,req,packed_maps);
                const unsigned real=req[1+4*(count-1)]+req[2+4*(count-1)];
                const size_t begin=(size_t)real*n_head*HD, end=(size_t)seq_q*n_head*HD;
                for (size_t i=begin+(size_t)slice*blockDim.x+threadIdx.x;i<end;i+=(size_t)nblk*blockDim.x)
                    O[i]=__float2bfloat16(0.0f);
                return;
            }
        }
#endif
        for (unsigned r=0; r<count; ++r) {
            const unsigned q0=req[1+4*r], qlen=req[2+4*r], slot=req[3+4*r], kvlen=req[4+4*r];
            const size_t qoff=(size_t)q0*n_head*HD;
            const size_t kvoff=(size_t)slot*n_kv_head*kv_stride*HD;
#if PLOW_NV_FA_PIPE
            const void* descriptor=mapkv ? (const void*)((const uint64_t*)mapkv)[slot] : nullptr;
#endif
            d_flash_prefill<HD,BQ,BKV>(Opart+qoff*nsplit,
                mlpart+(size_t)q0*n_head*nsplit*2, Q+qoff,K+kvoff,V+kvoff,
                O ? O+qoff : nullptr,qlen,kvlen,n_head,n_kv_head,kvlen-qlen,
                window,nsplit,kv_stride,kv_mask,scale,slice,nblk,lds
#if PLOW_NV_FA_PIPE
                ,nullptr,descriptor
#else
                ,nullptr,nullptr,span ? span+q0 : nullptr
#endif
            );
            __syncthreads();
        }
        if (O) {
            const unsigned real=req[1+4*(count-1)]+req[2+4*(count-1)];
            const size_t begin=(size_t)real*n_head*HD, end=(size_t)seq_q*n_head*HD;
            for (size_t i=begin+(size_t)slice*blockDim.x+threadIdx.x;i<end;i+=(size_t)nblk*blockDim.x)
                O[i]=__float2bfloat16(0.0f);
        }
        return;
    }
#endif
    if (req && O == nullptr) __trap(); /* legacy fused request ABI */
    /* MERGE (px4 + PX-1 stage-2) routing. The fused varlen body handles the sliding (hd256) layers
     * in ONE block-diagonal pass — the PX-1 stage-2 win (1.30-2.57x at R=2..8). The hd512 FULL
     * layers instead run each request SERIALLY (offset bases): px4's restructured single-request
     * kernel has no varlen arm, fused hd512 varlen was measured locality-negative (no win over
     * serial), and serial-per-request stays BIT-EXACT with the single-request px4 path (which the
     * non-batched prefill uses). PIPE=0 (the A/B control object) always serializes. FA_PX4_ELIGIBLE
     * already folds in PLOW_NV_FA_PIPE, so OR in !PIPE for the control object. */
    constexpr bool USE_SERIAL = FA_PX4_ELIGIBLE(HD) || !PLOW_NV_FA_PIPE;
    if constexpr (!USE_SERIAL) {
        d_flash_prefill<HD, BQ, BKV>(Opart, mlpart, Q, K, V, O, seq_q, seq_kv, n_head, n_kv_head,
                                     q_pos0, window, nsplit, kv_stride, kv_mask, scale, slice, nblk,
                                     lds, req, mapkv);
    } else {
        const int R = req ? req[0] : 1;
        for (int r = 0; r < R; r++) {
            size_t qoff = 0, kvoff = 0;
            unsigned sq = seq_q, skv = seq_kv, qp0 = q_pos0, ns = nsplit;
            if (req) {
                const int q0 = req[1 + 4 * r], qlen = req[2 + 4 * r], slot = req[3 + 4 * r],
                          kvlen = req[4 + 4 * r];
                if (qlen <= 0) continue; /* uniform: req is identical for every thread */
                qoff = (size_t)q0 * n_head * HD;
                kvoff = (size_t)slot * n_kv_head * kv_stride * HD;
                sq = (unsigned)qlen;
                skv = (unsigned)kvlen;
                qp0 = (unsigned)(kvlen - qlen);
                ns = 1;
            }
            d_flash_prefill<HD, BQ, BKV>(Opart, mlpart, Q + qoff, K + kvoff, V + kvoff,
                                         O ? O + qoff : O, sq, skv, n_head, n_kv_head, qp0, window,
                                         ns, kv_stride, kv_mask, scale, slice, nblk, lds
#if PLOW_NV_FA_V3
                                         /* the single-request map covers the whole cache */
                                         , nullptr, req ? nullptr : mapkv
#elif !PLOW_NV_FA_PIPE
                                         , nullptr, nullptr,
                                         span ? span + (req ? req[1 + 4 * r] : 0) : nullptr
#endif
            );
        }
    }
}

#ifndef PLOW_NV_FP8_PACKED_VARLEN
#if defined(PLOW_NV_ADA) && PLOW_NV_ADA
#define PLOW_NV_FP8_PACKED_VARLEN 1
#else
#define PLOW_NV_FP8_PACKED_VARLEN 0
#endif
#endif
#if PLOW_FP8_KV && PLOW_NV_PACKED_REQUEST
template <int HD>
__device__ void d_flash_prefill_fp8_mux(
    const int* __restrict__ req, float* __restrict__ Opart, float* __restrict__ mlpart,
    const __nv_bfloat16* __restrict__ Q, const uint8_t* __restrict__ K,
    const uint8_t* __restrict__ V, __nv_bfloat16* __restrict__ O,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    unsigned seq_q, unsigned seq_kv, unsigned n_head, unsigned n_kv_head,
    unsigned q_pos0, unsigned window, unsigned nsplit, unsigned kv_stride,
    unsigned kv_mask, float scale, unsigned slice, unsigned nblk, float* lds,
    const unsigned* __restrict__ span = nullptr) {
    KV_ILV_TRAP();
    const unsigned count = req ? (unsigned)req[0] : 1;
#if PLOW_NV_FA_PIPE
    if (span) __trap(); /* bidirectional media spans: only the PIPE=0 arm masks them */
#endif
#if PLOW_NV_FP8_PACKED_VARLEN && (!PLOW_NV_FA_PIPE || PLOW_NV_FA_FP8MMA)
    if ((HD == 128 || HD == 256) && req && O && nsplit == 1 && !span) {
        unsigned total = 0;
        for (unsigned r = 0; r < count; ++r)
            total += ((unsigned)req[2 + 4*r] + 63) / 64 * n_head;
        for (unsigned flat = slice; flat < total; flat += nblk) {
            unsigned base = 0;
            for (unsigned r = 0; r < count; ++r) {
                const unsigned q0 = (unsigned)req[1 + 4*r];
                const unsigned qlen = (unsigned)req[2 + 4*r];
                const unsigned work = ((qlen + 63) / 64) * n_head;
                if (flat >= base + work) { base += work; continue; }
                const unsigned slot = (unsigned)req[3 + 4*r];
                const unsigned kvlen = (unsigned)req[4 + 4*r];
                const size_t qoff = (size_t)q0 * n_head * HD;
                const size_t soff = (size_t)slot * n_kv_head * kv_stride;
#if PLOW_NV_FA_PIPE && PLOW_NV_FA_FP8MMA
                if constexpr (HD == 256)
                    d_flash_prefill_px23<256, 64, 32>(
                        Opart + qoff, mlpart + (size_t)q0 * n_head * 2, Q + qoff,
                        (const __nv_bfloat16*)(K + soff * HD),
                        (const __nv_bfloat16*)(V + soff * HD), O + qoff,
                        qlen, kvlen, n_head, n_kv_head, kvlen - qlen, window, 1,
                        kv_stride, kv_mask, scale, flat - base, total, lds,
                        k_scale + soff, v_scale + soff);
                else
                    __trap();
#else
                if constexpr (HD == 128 || HD == 256)
                    d_flash_prefill<HD, 64, 32, true>(
                        Opart + qoff, mlpart + (size_t)q0 * n_head * 2, Q + qoff,
                        (const __nv_bfloat16*)(K + soff * HD),
                        (const __nv_bfloat16*)(V + soff * HD), O + qoff,
                        qlen, kvlen, n_head, n_kv_head, kvlen - qlen, window, 1,
                        kv_stride, kv_mask, scale, flat - base, total, lds,
                        k_scale + soff, v_scale + soff);
#endif
                break;
            }
            __syncthreads();
        }
    } else
#endif
    for (unsigned r = 0; r < count; ++r) {
        const unsigned q0 = req ? (unsigned)req[1 + 4*r] : 0;
        const unsigned qlen = req ? (unsigned)req[2 + 4*r] : seq_q;
        const unsigned slot = req ? (unsigned)req[3 + 4*r] : 0;
        const unsigned kvlen = req ? (unsigned)req[4 + 4*r] : seq_kv;
        const unsigned pos0 = req ? kvlen - qlen : q_pos0;
        const size_t qoff = (size_t)q0 * n_head * HD;
        const size_t soff = (size_t)slot * n_kv_head * kv_stride;
        // KV offsets are bytes; scale offsets count F32 rows.
#define PLOW_FP8_REQUEST_ARGS \
        Opart + qoff * nsplit, mlpart + (size_t)q0 * n_head * nsplit * 2, Q + qoff, \
        (const __nv_bfloat16*)(K + soff * HD), (const __nv_bfloat16*)(V + soff * HD), \
        O ? O + qoff : nullptr, qlen, kvlen, n_head, n_kv_head, pos0, window, nsplit, \
        kv_stride, kv_mask, scale, slice, nblk, lds, k_scale + soff, v_scale + soff
#if PLOW_NV_FA_PIPE
#if PLOW_NV_FA_FP8MMA
        if constexpr (HD == 256) {
            d_flash_prefill_px23<256, 64, 32>(PLOW_FP8_REQUEST_ARGS);
        } else {
#if PLOW_NV_FA_FP8PV
            d_flash_prefill_px8<512, 32, 32, true>(PLOW_FP8_REQUEST_ARGS);
#else
            d_flash_prefill_px4<512, 32, 16, true>(PLOW_FP8_REQUEST_ARGS);
#endif
        }
#else
        __trap();
#endif
#else
        d_flash_prefill<HD, HD <= 256 ? 64 : 32, HD <= 256 ? 32 : 16, true>(
            PLOW_FP8_REQUEST_ARGS, span ? span + q0 : nullptr);
#endif
#undef PLOW_FP8_REQUEST_ARGS
        __syncthreads();
    }
    if (req && O) {
        const unsigned real = req[1 + 4*(count-1)] + req[2 + 4*(count-1)];
        const size_t end = (size_t)seq_q * n_head * HD;
        for (size_t i = (size_t)real * n_head * HD + (size_t)slice * blockDim.x + threadIdx.x;
             i < end; i += (size_t)nblk * blockDim.x)
            O[i] = __float2bfloat16(0.0f);
    }
}
#endif

#if PLOW_MIXED_STEP
template <int HD, int BQ, int BKV>
__device__ void d_flash_prefill_mixed(const PlowProgram* prog, float* __restrict__ Opart,
                                     float* __restrict__ mlpart,
                                     const __nv_bfloat16* __restrict__ Q,
                                     const __nv_bfloat16* __restrict__ K,
                                     const __nv_bfloat16* __restrict__ V,
                                     __nv_bfloat16* __restrict__ O, unsigned seq_q,
                                     unsigned n_head, unsigned n_kv_head, unsigned window,
                                     unsigned nsplit, unsigned kv_stride, unsigned kv_mask,
                                     float scale, unsigned slice, unsigned nblk, float* lds,
                                     const void* __restrict__ mapkv = nullptr) {
    KV_ILV_TRAP();
    if (!plow_mixed_step_enabled(prog) || seq_q != prog->n_prefill_rows || nsplit != 1u || !O)
        __trap();
    for (unsigned si = 0; si < prog->n_prefill_spans; ++si) {
        const PlowPrefillSpan* span = plow_mixed_prefill_span(prog, si);
        const size_t qoff = (size_t)span->row0 * n_head * HD;
        const size_t kvoff = (size_t)span->slot * n_kv_head * kv_stride * HD;
        const void* descriptor = mapkv ? (const void*)((const uint64_t*)mapkv)[span->slot] : nullptr;
        d_flash_prefill<HD, BQ, BKV>(
            Opart + qoff, mlpart + (size_t)span->row0 * n_head * 2u, Q + qoff, K + kvoff,
            V + kvoff, O + qoff, span->n_rows, span->kv_len, n_head, n_kv_head,
            span->kv_row0, window, 1u, kv_stride, kv_mask, scale, slice, nblk, lds, nullptr,
            descriptor);
        __syncthreads();
    }
}

/* FP8-KV tensor-core P.V (D=512, GF=8/16): stages uint8 V rows via cp.async (half the HBM and
 * smem of BF16), scales softmax weights by v_scale, and runs TF32 hi+lo mma.sync.m16n8k8. */
template <int D, int GF>
__device__ __forceinline__ void fa_decode_pv_tc_gqa8_fp8(
    float (&acc)[D / 64][4], const float* scores, unsigned char* vtile,
    const unsigned char* vbase, const float* vsc, unsigned kv0, unsigned live_rows,
    unsigned kv_mask, const float* corr_shared) {
    static_assert(D == 512 && (GF == 8 || GF == 16), "tensor-core FP8 decode is HD512, GQA8/16");
    constexpr unsigned STRIDE = D + 16, NJ = D / 64, SR = PLOW_NV_FA_TC_RING_ROWS;
    static_assert(SR == 64 || SR == 32 || SR == 16, "TC P.V ring stage rows");
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const float resc[2] = {lane / 4 < GF ? corr_shared[lane / 4] : 0.0f,
                           lane / 4 + 8 < GF ? corr_shared[lane / 4 + 8] : 0.0f};
#pragma unroll
    for (unsigned j = 0; j < NJ; ++j)
#pragma unroll
        for (unsigned e = 0; e < 4; ++e) acc[j][e] *= resc[e / 2];
    constexpr unsigned TILE_BYTES = SR * STRIDE;
    {
        const unsigned nr = live_rows < SR ? live_rows : SR;
        const unsigned kv_b0 = plow_kv_row(kv0, kv_mask);
        for (unsigned i = tid; i < SR * (D / 16u); i += PLOW_NV_THREADS) {
            const unsigned r = i / (D / 16u), c = (i % (D / 16u)) * 16u;
            const bool live = r < nr;
            const unsigned char* in = live
                ? vbase + (size_t)plow_kv_step(kv_b0 + r, kv_mask) * D + c
                : vbase;
            fa_cp_async_cg16(vtile + r * STRIDE + c, in, live ? 16 : 0);
        }
        fa_cp_commit();
    }
    for (unsigned first = 0; first < live_rows; first += SR) {
        const unsigned nr = live_rows - first < SR ? live_rows - first : SR;
        const unsigned first_b0 = plow_kv_row(kv0 + first, kv_mask);
        const unsigned next = first + SR;
        if (next < live_rows) {
            const unsigned next_nr = live_rows - next < SR ? live_rows - next : SR;
            const unsigned next_b0 = plow_kv_row(kv0 + next, kv_mask);
            unsigned char* next_tile = vtile + (((first / SR) + 1) & 1) * TILE_BYTES;
            for (unsigned i = tid; i < SR * (D / 16u); i += PLOW_NV_THREADS) {
                const unsigned r = i / (D / 16u), c = (i % (D / 16u)) * 16u;
                const bool live = r < next_nr;
                const unsigned char* in = live
                    ? vbase + (size_t)plow_kv_step(next_b0 + r, kv_mask) * D + c
                    : vbase;
                fa_cp_async_cg16(next_tile + r * STRIDE + c, in, live ? 16 : 0);
            }
            fa_cp_commit();
            fa_cp_wait<1>();
        } else {
            fa_cp_wait<0>();
        }
        __syncthreads();
        const unsigned char* current_tile = vtile + ((first / SR) & 1) * TILE_BYTES;
#pragma unroll
        for (unsigned k = 0; k < SR; k += 8) {
            unsigned hi[4], lo[4];
#pragma unroll
            for (unsigned e = 0; e < 4; ++e) {
                const unsigned g = lane / 4 + (e & 1) * 8;
                const unsigned r = k + lane % 4 + (e / 2) * 4;
                const float p = g < GF && r < nr
                    ? scores[g * FA_DEC_TILE + first + r] * vsc[plow_kv_step(first_b0 + r, kv_mask)]
                    : 0.0f;
                hi[e] = fa_tf32_rn(p);
                lo[e] = fa_tf32_rn(__fsub_rn(p, __uint_as_float(hi[e])));
            }
#pragma unroll
            for (unsigned j = 0; j < NJ; ++j) {
                const unsigned col = (warp * NJ + j) * 8 + lane / 4;
                const unsigned short v2 =
                    (unsigned short)current_tile[(k + lane % 4) * STRIDE + col] |
                    ((unsigned short)current_tile[(k + lane % 4 + 4) * STRIDE + col] << 8);
                const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)v2, __NV_E4M3);
                const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                unsigned b[2] = {__float_as_uint(vf.x), __float_as_uint(vf.y)};
                fa_mma_tf32(acc[j], lo, b, acc[j]);
                fa_mma_tf32(acc[j], hi, b, acc[j]);
            }
        }
        __syncthreads();
    }
}
#endif
