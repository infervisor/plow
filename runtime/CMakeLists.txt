cmake_minimum_required(VERSION 3.18)
project(plow_runtime C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

option(PLOW_CUDA "Build the CUDA (Hopper/Blackwell) kernel backend" OFF)
# --- kernel-arm options shared by BOTH nvidia build paths ---------------------
# Declared here, once, because two consumers read them: the STATIC LIBS the
# tests link (under `if(PLOW_CUDA)` below) and the SERVED .cubin artifacts
# (`if(PLOW_SM120_CUBIN)`, further down). They used to be declared only inside
# the CUDA block while scripts/build_sm120_cubin.sh carried its own hand-written
# copy of every define set — and the two drifted. See the cubin section's header
# comment for what that cost.
#
# rtx-11 PX-2: PLOW_NV_W8A8 selects the true w8a8 fp8 mma.sync.m16n8k32 prefill
# path (both operands e4m3 + per-row activation quant) on ALL gemma interp
# objects, so a w8a8 pkt traces/runs consistently. OFF keeps the w8a16 dequant
# path.
option(PLOW_NV_W8A8 "Build the gemma interp objects with the true w8a8 fp8 mma path" OFF)
# Weight-only fp8 decode GEMV/GLU arms in an hd<=128 (non-Gemma) object: a W8A16 Qwen-shaped packet.
option(PLOW_NV_W8A16 "Build the w8a16 fp8 decode GEMV arms into non-Gemma interp objects" OFF)
# rtx-19 E3: fp8 (e4m3) KV cache. Compiles the HEADNORM_ROPE_FP8 /
# FLASH_DECODE_FP8 arms into every gemma object so the shared dispatch is
# consistent decode/prefill/seg. OFF => bf16 KV, byte-identical to HEAD.
option(PLOW_FP8_KV "Build the gemma interp objects with the fp8 e4m3 KV-cache arms" OFF)
# beat-fp8-mma: keep the fp8-KV prefill objects on the FAST PIPE=1 build — the
# FLASH_PREFILL_FP8 op then runs an fp8-mma arm instead of the synchronous PIPE=0
# staging path. OFF preserves the legacy all-layer fp8-KV PIPE=0 prefill.
#
# NO LONGER hd512-only. Until PX-23 the only fast arm was px4 (hd512 FULL layers),
# so an ALL-LAYER e4m3 packet emitted hd256 FLASH_PREFILL_FP8, trapped, and the
# whole packet fell to PIPE=0 at ~176 s of prefill per 127k request — the whole of
# PX-20's measured 7.61x all-fp8 gap. d_flash_prefill_px23<256,64,32> covers hd256
# now, so BOTH head dims run the fast path and the mixed-packet workaround
# (PLOW_FP8_KV_FULL=1) is no longer required to avoid the trap.
option(PLOW_FP8_KV_FASTPF "fp8-KV prefill via the PIPE=1 fp8-mma arms (hd256 px23 + hd512 px4)" OFF)
option(PLOW_ROCM "Build the ROCm (MI300/MI350) kernel backend" OFF)

# CDNA3 (MI300X/MI325X) and CDNA4 (MI350X/MI355X). Both are compiled into the
# one plugin; the loader picks the per-arch table at runtime. Override to a
# single arch to halve device-compile time during kernel iteration, e.g.
#   -DPLOW_HIP_ARCH=gfx950
set(PLOW_HIP_ARCH "gfx942;gfx950" CACHE STRING "HIP offload architectures")

set(PLOW_INCLUDE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu)

# --- host library: ABI decode + dispatch + interpreter + CPU golden kernels ---
add_library(plow_runtime STATIC
    common/dispatch.c
    common/decode.c
    common/interp.c
    common/memmap.c
    cpu/gemm.c
    cpu/flash.c
    cpu/row.c
    cpu/layout.c
    cpu/dma.c
    cpu/rdma.c
    cpu/control.c
    cpu/register.c)
target_include_directories(plow_runtime PUBLIC ${PLOW_INCLUDE})
target_compile_options(plow_runtime PRIVATE -Wall -Wextra)
# PIC: the GPU backends below are SHARED plugins that link this core statically,
# and a shared object can only absorb PIC objects.
set_target_properties(plow_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(NOT WIN32)
    target_link_libraries(plow_runtime PUBLIC m)
endif()

# --- tests --------------------------------------------------------------------
enable_testing()

add_executable(abi_layout tests/abi_layout.c)
target_link_libraries(abi_layout PRIVATE plow_runtime)
add_test(NAME abi_layout COMMAND abi_layout)

add_executable(golden_program tests/golden_program.c)
target_link_libraries(golden_program PRIVATE plow_runtime)
add_test(NAME golden_program COMMAND golden_program)

add_executable(memmap_test tests/memmap_test.c)
target_link_libraries(memmap_test PRIVATE plow_runtime)
add_test(NAME memmap_test COMMAND memmap_test)

# --- CPU device-ISA kernel library (runtime/cpu/dev): golden tier + cpuid dispatch ----------
# plowrt's build.rs compiles the same sources through `cc`; this target exists so the kernels
# have a Rust-free build and their own ctest.
file(GLOB PLOW_CPU_DEV_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu/dev/*.c
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu/dev/golden/*.c)
# Tier sources carry their own -m flags (runtime cpuid picks the tier, so the base
# library must stay runnable on a non-AVX-512 host). Mirrors plowrt/build.rs.
# Tier directories are per target ISA (x86_64: avx512/ amx/; aarch64: neon/).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    file(GLOB PLOW_CPU_DEV_AVX512_SRC ${CMAKE_CURRENT_SOURCE_DIR}/cpu/dev/avx512/*.c)
    file(GLOB PLOW_CPU_DEV_AMX_SRC ${CMAKE_CURRENT_SOURCE_DIR}/cpu/dev/amx/*.c)
    set_source_files_properties(${PLOW_CPU_DEV_AVX512_SRC} PROPERTIES COMPILE_OPTIONS
        "-mavx512f;-mavx512bw;-mavx512vl;-mavx512bf16;-mavx512vnni")
    set_source_files_properties(${PLOW_CPU_DEV_AMX_SRC} PROPERTIES COMPILE_OPTIONS
        "-mavx512f;-mavx512bw;-mavx512vl;-mavx512bf16;-mavx512vnni;-mamx-tile;-mamx-bf16;-mamx-int8")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    file(GLOB PLOW_CPU_DEV_NEON_SRC ${CMAKE_CURRENT_SOURCE_DIR}/cpu/dev/neon/*.c)
    set_source_files_properties(${PLOW_CPU_DEV_NEON_SRC} PROPERTIES COMPILE_OPTIONS
        "-march=armv8.6-a+bf16+i8mm+fp16")
endif()
add_library(plow_cpu_dev STATIC ${PLOW_CPU_DEV_SRC} ${PLOW_CPU_DEV_AVX512_SRC} ${PLOW_CPU_DEV_AMX_SRC}
    ${PLOW_CPU_DEV_NEON_SRC})
target_include_directories(plow_cpu_dev PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu/dev)
target_compile_options(plow_cpu_dev PRIVATE -Wall -Wextra -Werror -O2)
# ISO C11 as plowrt/build.rs compiles it: CMake's default gnu11 lets gcc contract a*b+c into FMA
# in the AVX-512/AMX tiers, so the tests would check different rounding than plowrt ships.
set_target_properties(plow_cpu_dev PROPERTIES POSITION_INDEPENDENT_CODE ON C_EXTENSIONS OFF)
if(NOT WIN32)
    target_link_libraries(plow_cpu_dev PUBLIC m)
endif()

add_executable(cpu_dev_golden_test tests/cpu_dev_golden_test.c)
target_compile_options(cpu_dev_golden_test PRIVATE -Wall -Wextra -Werror -O2)
target_link_libraries(cpu_dev_golden_test PRIVATE plow_cpu_dev)
add_test(NAME cpu_dev_golden COMMAND cpu_dev_golden_test)

# Tier tests: each compares its tier's kernels against the golden tier on random inputs.
# Guarded so the tree configures before a tier's test exists.
set(PLOW_CPU_TEST_TIERS gptoss route route_key)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Uses Linux thread affinity and pthread barriers, including in --bench mode.
    list(APPEND PLOW_CPU_TEST_TIERS moe_gemma)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    list(APPEND PLOW_CPU_TEST_TIERS avx512 avx512_attn avx512_gemm amx fp8)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    list(APPEND PLOW_CPU_TEST_TIERS neon neon_attn neon_gemm neon_fp8)
endif()
foreach(tier IN LISTS PLOW_CPU_TEST_TIERS)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/cpu_dev_${tier}_test.c)
        add_executable(cpu_dev_${tier}_test tests/cpu_dev_${tier}_test.c)
        target_compile_options(cpu_dev_${tier}_test PRIVATE -Wall -Wextra -Werror -O2)
        target_link_libraries(cpu_dev_${tier}_test PRIVATE plow_cpu_dev)
        add_test(NAME cpu_dev_${tier} COMMAND cpu_dev_${tier}_test)
        set_tests_properties(cpu_dev_${tier} PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endforeach()

# Same MoE test at AMX-shaped geometry (K % 32 == 0, > 32 rows per expert, partial weight tiles).
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/cpu_dev_moe_gemma_test.c)
    add_executable(cpu_dev_moe_gemma_big_test tests/cpu_dev_moe_gemma_test.c)
    target_compile_options(cpu_dev_moe_gemma_big_test PRIVATE -Wall -Wextra -Werror -O2 -DMOE_BIG=1)
    target_link_libraries(cpu_dev_moe_gemma_big_test PRIVATE plow_cpu_dev)
    add_test(NAME cpu_dev_moe_gemma_big COMMAND cpu_dev_moe_gemma_big_test)
endif()

# --- GPU backends (build-gated; unrunnable without a toolchain) ---------------
#
# These are SHARED plugins, not static libs: nothing in the host links them, and
# nothing should. `plowrt` is a static binary that `dlopen`s a vendor backend on
# the machine that actually has the hardware, then `dlsym`s one `plow_register_*`
# to populate its `dispatch_table` (the table is a plain function-pointer array,
# so it crosses the .so boundary as data). That keeps the NVIDIA and AMD
# toolchains out of the host build entirely, and lets one process carry both.
#
# Each plugin absorbs the (PIC) core statically, so it is self-contained apart
# from its vendor runtime.
if(PLOW_CUDA)
    enable_language(CUDA)
    add_library(plow_runtime_cuda SHARED
        nvidia/gemm.cu
        nvidia/flash.cu
        nvidia/row.cu
        nvidia/layout.cu
        nvidia/dma.cu
        nvidia/gemma_sm120.cu
        nvidia/register_hopper.cu
        nvidia/register_blackwell.cu
        nvidia/register_rtx6000.cu)
    target_include_directories(plow_runtime_cuda PUBLIC ${PLOW_INCLUDE})
    # Hopper sm_90a / datacenter Blackwell sm_100a / consumer Blackwell (RTX 6000
    # Pro, RTX 5090) sm_120a. All compiled; the loader picks the per-arch table.
    set_target_properties(plow_runtime_cuda PROPERTIES
        CUDA_ARCHITECTURES "90a;100a;120a"
        OUTPUT_NAME plow_rt_cuda)
    # PRIVATE: the core is absorbed, not re-exported to whoever dlopens us.
    target_link_libraries(plow_runtime_cuda PRIVATE plow_runtime)

    # Standalone Hopper correctness harnesses. They are build targets rather
    # than CTest entries because a PLOW_CUDA build may run on a non-Hopper GPU.
    foreach(target gemma3_norm_sm90 packed_flash_fp8_sm90_correct packed_kv_padding_sm90)
        add_executable(${target} tests/${target}.cu)
        target_include_directories(${target} PRIVATE nvidia common ${PLOW_INCLUDE})
        set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES "90a" CUDA_STANDARD 17)
    endforeach()
    target_link_libraries(packed_flash_fp8_sm90_correct PRIVATE cuda)
    target_link_libraries(packed_kv_padding_sm90 PRIVATE cuda)

    add_executable(packed_flash_sm90_correct tests/packed_flash_sm90_correct.cu)
    target_include_directories(packed_flash_sm90_correct PRIVATE nvidia common ${PLOW_INCLUDE})
    target_compile_definitions(packed_flash_sm90_correct PRIVATE
        PLOW_NV_FA_WGITEM=1 PLOW_NV_FA_GQA2_PAIR=1 PLOW_TEST_FA_HD256_ONLY=1)
    target_link_libraries(packed_flash_sm90_correct PRIVATE cuda)
    set_target_properties(packed_flash_sm90_correct PROPERTIES
        CUDA_ARCHITECTURES "90a" CUDA_STANDARD 17)

    # Numeric validation of the sm_120 kernels against the CPU f32 golden oracle.
    # GUARDED: tests/sm120_numeric_test.cu is authored on a concurrent branch (the
    # gemma_sm120.cu B-tile fix). Configuring without it is a hard CMake error, which
    # blocks every OTHER CUDA target in this file — including the interpreter and the
    # end-to-end chat harness, neither of which depends on it. Skip rather than fail;
    # the block below is unchanged and comes back the moment the file lands.
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/sm120_numeric_test.cu)
    add_executable(sm120_numeric_test tests/sm120_numeric_test.cu)
    set_target_properties(sm120_numeric_test PROPERTIES CUDA_ARCHITECTURES "120a")
    target_link_libraries(sm120_numeric_test PRIVATE plow_runtime_cuda plow_runtime)

    # ONE CTest entry PER CASE, not one run of the whole binary: a CUDA fault is
    # sticky, so a single-process run aborts at the first failing case and every
    # case after it is silently never executed. Separate processes also make the
    # failing case obvious from the ctest summary.
    set(SM120_CASES
        gemm_exact_1tile gemm_exact_multi gemm_exact_ragged
        gemm_exact_ragged_k gemm_exact_ragged_k40 gemm_real
        gemm_norm gemm_norm_small gemm_splitk gemm_norm_splitk
        flash_causal_small flash_causal_big flash_decode
        flash_sliding flash_sliding_small
        row_rmsnorm row_residual row_swiglu
        row_normrope row_normropescale row_normrope_pos
        row_normrope_hd64 row_normrope_hd32
        layout_gather
        negctl_gemm negctl_rmsnorm negctl_flash negctl_gemm_ragged_k)
    foreach(case ${SM120_CASES})
        add_test(NAME sm120_${case} COMMAND sm120_numeric_test ${case})
    endforeach()
    # Guard the guard: an unmatched case name must fail, or a typo above would
    # read as a pass having run nothing.
    add_test(NAME sm120_unknown_case_fails COMMAND sm120_numeric_test __no_such_case__)
    set_tests_properties(sm120_unknown_case_fails PROPERTIES WILL_FAIL TRUE)
    endif()

    if(PLOW_SM120_CUBIN)
        add_executable(gdn_prefill_sm120_test
            tests/gdn_prefill_sm120_test.cu nvidia/gdn_prefill_sm120.cu)
        set_target_properties(gdn_prefill_sm120_test PROPERTIES
            CUDA_ARCHITECTURES "120a" CUDA_STANDARD 17)
        target_include_directories(gdn_prefill_sm120_test PRIVATE nvidia)
        target_compile_options(gdn_prefill_sm120_test PRIVATE -O3 -Xptxas=-v -Xcompiler=-ffp-contract=off)
        add_test(NAME gdn_prefill_sm120 COMMAND gdn_prefill_sm120_test)
    endif()

    # ---- the persistent packet interpreter -------------------------------------------
    # Built as its own object library rather than folded into plow_runtime_cuda: it is a
    # COOPERATIVE-launch megakernel with a 154-register footprint, and it must be compiled
    # for sm_120a alone. plow_runtime_cuda is built for "90a;100a;120a", and this kernel
    # has no Hopper story (its occupancy and grid sizing are derived from GB202's 170 SMs).
    add_library(plow_interp_sm120 STATIC nvidia/interp_sm120.cu)
    target_include_directories(plow_interp_sm120 PUBLIC ${PLOW_INCLUDE} nvidia)
    set_target_properties(plow_interp_sm120 PROPERTIES
        CUDA_ARCHITECTURES "120a"
        CUDA_SEPARABLE_COMPILATION OFF
        POSITION_INDEPENDENT_CODE ON)

    # Hopper persistent interpreter. H100 and H200 are both sm_90a; runtime SM
    # count and the occupancy-derived cooperative grid distinguish SKUs/MIG.
    add_library(plow_interp_sm90a STATIC nvidia/interp_sm90a.cu)
    target_include_directories(plow_interp_sm90a PUBLIC ${PLOW_INCLUDE} nvidia)
    set_target_properties(plow_interp_sm90a PROPERTIES
        CUDA_ARCHITECTURES "90a" CUDA_SEPARABLE_COMPILATION OFF
        POSITION_INDEPENDENT_CODE ON)

    # Per-op numeric validation of the interpreter's dispatch arms against the CPU golden.
    add_executable(sm120_interp_op_test tests/sm120_interp_op_test.cu)
    set_target_properties(sm120_interp_op_test PROPERTIES CUDA_ARCHITECTURES "120a")
    target_include_directories(sm120_interp_op_test PRIVATE nvidia common)
    target_link_libraries(sm120_interp_op_test PRIVATE plow_interp_sm120 plow_runtime)
    add_test(NAME sm120_interp_ops COMMAND sm120_interp_op_test)

    # FP32 speech arms (op_speech_f32.cuh) against the CPU golden f32_primitives.c.
    # The golden is compiled here, not linked from plow_cpu_dev: -ffp-contract=off keeps its
    # float sums as written, which the arms reproduce bit for bit.
    add_executable(speech_f32_op_test tests/speech_f32_op_test.cu cpu/dev/golden/f32_primitives.c)
    set_target_properties(speech_f32_op_test PROPERTIES CUDA_ARCHITECTURES "90a")
    target_include_directories(speech_f32_op_test PRIVATE nvidia common cpu/dev)
    # sm_90a: the wgmma arms (and their cases) compile only under PLOW_NV_HOPPER.
    target_compile_definitions(speech_f32_op_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:PLOW_NV_HOPPER=1> $<$<COMPILE_LANGUAGE:CUDA>:PLOW_NV_SPEECH=1> $<$<COMPILE_LANGUAGE:CUDA>:PLOW_SPEECH_SPLIT_A=1> $<$<COMPILE_LANGUAGE:CUDA>:PLOW_SPEECH_CONV_BF16=1>)
    target_compile_options(speech_f32_op_test PRIVATE $<$<COMPILE_LANGUAGE:C>:-O2 -ffp-contract=off>)
    target_link_libraries(speech_f32_op_test PRIVATE m)
    add_test(NAME speech_f32_ops COMMAND speech_f32_op_test)

    # Ada (sm_89) twin of speech_f32_op_test against the same CPU golden f32_primitives.c.
    add_executable(speech_f32_op_test_sm89 tests/speech_f32_op_test.cu cpu/dev/golden/f32_primitives.c)
    set_target_properties(speech_f32_op_test_sm89 PROPERTIES CUDA_ARCHITECTURES "89")
    target_include_directories(speech_f32_op_test_sm89 PRIVATE nvidia common cpu/dev)
    target_compile_definitions(speech_f32_op_test_sm89 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:PLOW_NV_ADA=1> $<$<COMPILE_LANGUAGE:CUDA>:PLOW_NV_SPEECH=1>)
    target_compile_options(speech_f32_op_test_sm89 PRIVATE $<$<COMPILE_LANGUAGE:C>:-O2 -ffp-contract=off>)
    target_link_libraries(speech_f32_op_test_sm89 PRIVATE m)
    add_test(NAME speech_f32_ops_sm89 COMMAND speech_f32_op_test_sm89)

    # Radix top-k vs the K-round block_max selection in d_sample_small / d_sample_fish: bit-identical
    # codes on synthetic rows (optional args: recorded depth [rows][2048] and backbone [rows][2049]
    # f32 logits).
    add_executable(sample_topk_test tests/sample_topk_test.cu)
    set_target_properties(sample_topk_test PROPERTIES CUDA_ARCHITECTURES "90a")
    target_include_directories(sample_topk_test PRIVATE nvidia common)
    add_test(NAME sample_topk COMMAND sample_topk_test)

    # NEGATIVE CONTROL AS A BUILD TARGET. The same test compiled with the naively
    # transliterated wave64 reduction offsets (__shfl_xor starting at 32 on a 32-lane warp).
    # It MUST fail: measured, it breaks 7 of 10 ops (HEADNORM_ROPE relL2 0.29, FLASH 0.50).
    # This is what makes the passing run above mean something — it proves the suite detects
    # exactly the wave64->warp32 porting bug the whole exercise is exposed to.
    # It compiles interp_sm120.cu into ITSELF rather than linking plow_interp_sm120: the
    # define has to reach the reductions inside the INTERPRETER's op bodies, and the library
    # above is (correctly) built without it. Linking the good library here would produce a
    # control that silently passes, which is the exact failure mode this target exists to
    # rule out elsewhere.
    add_executable(sm120_interp_op_test_w64
        tests/sm120_interp_op_test.cu nvidia/interp_sm120.cu)
    set_target_properties(sm120_interp_op_test_w64 PROPERTIES CUDA_ARCHITECTURES "120a")
    target_include_directories(sm120_interp_op_test_w64 PRIVATE nvidia common)
    target_compile_definitions(sm120_interp_op_test_w64 PRIVATE FA_NV_WAVE64_NEGCTRL)
    target_link_libraries(sm120_interp_op_test_w64 PRIVATE plow_runtime)
    add_test(NAME sm120_interp_wave64_negctrl COMMAND sm120_interp_op_test_w64)
    set_tests_properties(sm120_interp_wave64_negctrl PROPERTIES WILL_FAIL TRUE)

    # End-to-end: a real Qwen3-4B token from real weights, greedy-decoded against an HF
    # reference. NOT registered as a ctest — it needs a 7.5 GiB checkpoint on disk, a
    # compiled .pkt and a tokenized prompt, none of which the build tree provides.
    add_executable(qwen3_sm120_chat tests/qwen3_sm120_chat.cu)
    set_target_properties(qwen3_sm120_chat PROPERTIES CUDA_ARCHITECTURES "120a")
    target_include_directories(qwen3_sm120_chat PRIVATE nvidia common ${PLOW_INCLUDE})
    target_link_libraries(qwen3_sm120_chat PRIVATE plow_interp_sm120)

    # ---- Gemma-4 objects: DECODE (hd 256/512, GF=2) and PREFILL (tiled GEMM + FLASH_PREFILL) ----
    # Two objects from the ONE interp_sm120.cu: the prefill arms (mma.sync GEMM, hd 256/512 flash
    # prefill) are register/smem-hungry (217 regs, ~68 KiB smem) so they build SEPARATELY from the
    # 150-reg decode object rather than stacking (rtx-04 §3 / rtx-06 register warning). The prefill
    # object's exported symbols are suffixed `_pf` (PLOW_SYM), so both link into one harness.
    # rtx-11 PX-2: -DPLOW_NV_W8A8=ON (declared at the top of this file, shared with the served
    # cubins) selects the true w8a8 fp8 mma.sync.m16n8k32 prefill path (both operands e4m3 +
    # per-row activation quant) on ALL gemma interp objects, so a w8a8 pkt traces/runs
    # consistently. OFF keeps the w8a16 dequant path. Applied to every gemma object so the shared
    # PLOW_NV_W8A8 dispatch + d_quant_fp8 compile identically across decode/prefill/seg.
    set(PLOW_NV_W8A8_DEFS "")
    if(PLOW_NV_W8A8)
        set(PLOW_NV_W8A8_DEFS PLOW_NV_W8A8=1)
    endif()

    # fp8 (e4m3) KV cache (rtx-19 E3; PLOW_FP8_KV is declared at the top of this file, shared with
    # the served cubins). Compiles the HEADNORM_ROPE_FP8 / FLASH_DECODE_FP8 arms into every gemma
    # object so the shared dispatch is consistent decode/prefill/seg. OFF => bf16 KV,
    # byte-identical to HEAD. Applied via ${PLOW_FP8_KV_DEFS} alongside the w8a8 defs.
    set(PLOW_FP8_KV_DEFS "")
    # The prefill-family objects (_pf/_seg/_gemm) additionally need PLOW_NV_FA_PIPE=0 when fp8-KV is
    # on: the FLASH_PREFILL_FP8 arm dequants at the smem stage (cp.async cannot convert fp8 inline),
    # so it only exists on the synchronous-staging (PIPE=0) build and traps under PIPE=1. Decode is
    # PIPE-agnostic. bf16-KV runs use the default (PIPE=1) harness, so this does not affect them.
    set(PLOW_FP8_KV_PF_DEFS "")
    # beat-fp8-mma: PLOW_FP8_KV_FASTPF (declared at the top of this file, shared with the served
    # cubins) keeps the prefill objects on the FAST PIPE=1 build — the FLASH_PREFILL_FP8 op then
    # runs the px4 fp8-mma arm (hd512 only; pair with mixed-KV packets, PLOW_FP8_KV_FULL=1). OFF
    # preserves the legacy all-layer fp8-KV PIPE=0 prefill.
    # PX-8: the fp8-mma prefill arm with an e4m3 P.V at BKV=32 (perf-data/px8-flash-fp8-pv.md).
    # Only meaningful ON TOP OF PLOW_FP8_KV_FASTPF, since it replaces that arm's P.V; it is an
    # sm_120a-only opcode (the 8-bit transposing ldmatrix) and it changes numerics, so it is OFF
    # by default and only the prefill-family objects ever see it.
    option(PLOW_NV_FA_FP8PV "fp8-KV prefill P.V as mma.m16n8k32.e4m3 (needs PLOW_FP8_KV_FASTPF)" OFF)
    if(PLOW_FP8_KV)
        set(PLOW_FP8_KV_DEFS PLOW_FP8_KV=1)
        if(PLOW_FP8_KV_FASTPF)
            set(PLOW_FP8_KV_PF_DEFS PLOW_FP8_KV=1)
            if(PLOW_NV_FA_FP8PV)
                list(APPEND PLOW_FP8_KV_PF_DEFS PLOW_NV_FA_FP8PV=1)
            endif()
        else()
            set(PLOW_FP8_KV_PF_DEFS PLOW_FP8_KV=1 PLOW_NV_FA_PIPE=0)
            if(PLOW_NV_FA_FP8PV)
                message(FATAL_ERROR "PLOW_NV_FA_FP8PV needs PLOW_FP8_KV_FASTPF=ON (it replaces "
                                    "the px4 fp8-mma arm's P.V, and FASTPF=OFF has no such arm)")
            endif()
            # Not an error — this is a valid, just slower, path — but the cost is invisible at
            # runtime, so say it at configure time. FASTPF is not defaulted ON here because a raw
            # CMake build cannot see which packet it will load (the served nix package defaults
            # it ON instead, flake.nix:292). Since PX-23 (op_attention.cuh:2443) FASTPF=ON is safe
            # for BOTH mixed (PLOW_FP8_KV_FULL=1) and all-layer fp8-KV packets — both head dims
            # have a fast PIPE=1 arm (hd256 px23, hd512 px4/px8); it no longer traps on all-layer
            # packets. Live-verified perf-data/sm120-iter1-fastpf-routing-2026-08-26.md. Measured:
            # 13843 -> 10947 ms, -21% total prefill at 67k (perf-data/px8-flash-fp8-pv.md).
            message(WARNING
                "PLOW_FP8_KV=ON with PLOW_FP8_KV_FASTPF=OFF: the prefill objects fall back to "
                "PLOW_NV_FA_PIPE=0, losing the cp.async flash pipeline for prefill (-21% at 67k). "
                "Since PX-23, FASTPF=ON is safe for both mixed AND all-layer fp8-KV packets -- "
                "turn it on unless you have a specific reason not to.")
        endif()
    endif()

    add_library(plow_interp_sm120_gemma STATIC nvidia/interp_sm120.cu)
    target_include_directories(plow_interp_sm120_gemma PUBLIC ${PLOW_INCLUDE} nvidia)
    target_compile_definitions(plow_interp_sm120_gemma PRIVATE PLOW_NV_GEMMA=1 PLOW_NV_FA_GF=2 ${PLOW_NV_W8A8_DEFS} ${PLOW_FP8_KV_DEFS})
    # Opt-in per-op cycle attribution for the DECODE program. -DPLOW_NV_TRACE_DECODE=ON compiles
    # ONLY the decode object with PLOW_NV_TRACE=1; the launch helper self-dumps block-0's per-packet
    # gate/body/sig for the first decode step (PLOW_TRACE lines on stdout; PLOW_NV_TRACE_SKIP env
    # picks a warm launch index). Mutually exclusive with PLOW_NV_TRACE_PF so the g_tr_* device
    # globals resolve to exactly one definition. PLOW_NV_TRACE_DEC is the T9a-era alias.
    option(PLOW_NV_TRACE_DECODE "Instrument the decode object with per-op cycle trace" OFF)
    option(PLOW_NV_TRACE_DEC "Alias of PLOW_NV_TRACE_DECODE" OFF)
    if(PLOW_NV_TRACE_DECODE OR PLOW_NV_TRACE_DEC)
        target_compile_definitions(plow_interp_sm120_gemma PRIVATE PLOW_NV_TRACE=1)
    endif()
    # Measurement-only: run the decode gate/signal skeleton with NO op bodies (garbage logits) to
    # size the interpreter's pure scheduling floor. -DPLOW_NV_SKELETON_DECODE=ON.
    option(PLOW_NV_SKELETON_DECODE "Build decode object with op bodies removed (dispatch floor)" OFF)
    if(PLOW_NV_SKELETON_DECODE)
        target_compile_definitions(plow_interp_sm120_gemma PRIVATE PLOW_NV_SKELETON=1)
    endif()
    set_target_properties(plow_interp_sm120_gemma PROPERTIES
        CUDA_ARCHITECTURES "120a" CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)

    add_library(plow_interp_sm90a_gemma STATIC nvidia/interp_sm90a.cu)
    target_include_directories(plow_interp_sm90a_gemma PUBLIC ${PLOW_INCLUDE} nvidia)
    target_compile_definitions(plow_interp_sm90a_gemma PRIVATE
        PLOW_NV_GEMMA=1 PLOW_NV_FA_GF=2 ${PLOW_FP8_KV_DEFS})
    set_target_properties(plow_interp_sm90a_gemma PROPERTIES
        CUDA_ARCHITECTURES "90a" CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)

    add_library(plow_interp_sm90a_gemma_pf STATIC nvidia/interp_sm90a.cu)
    target_include_directories(plow_interp_sm90a_gemma_pf PUBLIC ${PLOW_INCLUDE} nvidia)
    target_compile_definitions(plow_interp_sm90a_gemma_pf PRIVATE
        PLOW_NV_GEMMA=1 PLOW_NV_PREFILL=1 PLOW_NV_FA_GF=2 ${PLOW_FP8_KV_PF_DEFS})
    set_target_properties(plow_interp_sm90a_gemma_pf PROPERTIES
        CUDA_ARCHITECTURES "90a" CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)

    add_library(plow_interp_sm120_gemma_pf STATIC nvidia/interp_sm120.cu)
    target_include_directories(plow_interp_sm120_gemma_pf PUBLIC ${PLOW_INCLUDE} nvidia)
    target_compile_definitions(plow_interp_sm120_gemma_pf PRIVATE
        PLOW_NV_GEMMA=1 PLOW_NV_PREFILL=1 PLOW_NV_FA_GF=2 ${PLOW_NV_W8A8_DEFS} ${PLOW_FP8_KV_PF_DEFS})
    # Opt-in per-op cycle attribution for the PREFILL bucket programs. -DPLOW_NV_TRACE_PF=ON
    # compiles ONLY the _pf object with PLOW_NV_TRACE=1; the launch helper self-dumps block-0's
    # per-packet gate/body/sig for the first prefill chunk (PLOW_TRACE lines on stdout). The decode
    # object stays trace-free, so the g_tr_* device globals resolve to exactly one definition.
    option(PLOW_NV_TRACE_PF "Instrument the prefill (_pf) object with per-op cycle trace" OFF)
    if(PLOW_NV_TRACE_PF)
        target_compile_definitions(plow_interp_sm120_gemma_pf PRIVATE PLOW_NV_TRACE=1)
    endif()
    # PX-6 recommendation A: compile the M=1 GEMV arm into the PREFILL object so a blob emitted
    # with PLOW_PF_GEMV_HEAD=1 can run lm_head on it instead of the tiled arm (which computes
    # BM=128 rows to keep 1). Measured 1.991 -> 1.213 ms on the op; +2 registers (236 -> 238),
    # 0 spill, occupancy unchanged. Only gemv_rows<1> is instantiated, NOT gemv_walk.
    # With this ON the object carries BOTH arms, so a base-vs-swapped A/B is one binary and two
    # blobs differing in exactly 5 bytes (the lm_head opcode, one per prefill bucket) — no
    # register or codegen delta between the two arms of the comparison.
    option(PLOW_NV_PF_GEMV_HEAD "PX-6 A: M=1 GEMV arm in the prefill object (lm_head)" OFF)
    if(PLOW_NV_PF_GEMV_HEAD)
        target_compile_definitions(plow_interp_sm120_gemma_pf PRIVATE PLOW_NV_PF_GEMV_HEAD=1)
    endif()
    set_target_properties(plow_interp_sm120_gemma_pf PROPERTIES
        CUDA_ARCHITECTURES "120a" CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)

    # T9c SEGMENTED prefill object: same prefill arms as _pf, but built PLOW_NV_SEGMENTS=1 so the
    # interpreter bounds each cooperative launch to prog.cur_seg's window. Exported symbols are
    # suffixed `_pfseg` (PLOW_SYM), so it co-links with the byte-identical single-segment _pf object.
    # The harness selects it only when PLOW_NV_SEGMENTS=1 is set at runtime, so defaults are unchanged.
    add_library(plow_interp_sm120_gemma_seg STATIC nvidia/interp_sm120.cu)
    target_include_directories(plow_interp_sm120_gemma_seg PUBLIC ${PLOW_INCLUDE} nvidia)
    target_compile_definitions(plow_interp_sm120_gemma_seg PRIVATE
        PLOW_NV_GEMMA=1 PLOW_NV_PREFILL=1 PLOW_NV_FA_GF=2 PLOW_NV_SEGMENTS=1 ${PLOW_NV_W8A8_DEFS} ${PLOW_FP8_KV_PF_DEFS})
    set_target_properties(plow_interp_sm120_gemma_seg PROPERTIES
        CUDA_ARCHITECTURES "120a" CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)

    # T9c Stage 2 — LEAN GEMM segment object (PLOW_NV_SEG_GEMM=1): the class-8 (GEMM/tier-A) segments
    # get an occupancy-2 object. FLASH_PREFILL + the dead 26B-MoE prefill arms compile out, the arena
    # shrinks to the GEMM tile (~40 KiB), and __launch_bounds__(256,2) caps at 128 regs. ptxas: 128
    # regs / occ-2 reachable (2x40 KiB < 100 KiB; 128x256x2 = 64K regs/SM exactly), ~600 B residual
    # spill from the shared switch. Built here so the register gate is CI-visible; the harness does NOT
    # yet drive it — occ-2 needs the program re-sliced to 2*n_cu blocks (the emitter slices for n_cu),
    # which is the Stage-3 prerequisite. Symbols `_pfgemm`.
    add_library(plow_interp_sm120_gemma_gemm STATIC nvidia/interp_sm120.cu)
    target_include_directories(plow_interp_sm120_gemma_gemm PUBLIC ${PLOW_INCLUDE} nvidia)
    target_compile_definitions(plow_interp_sm120_gemma_gemm PRIVATE
        PLOW_NV_GEMMA=1 PLOW_NV_PREFILL=1 PLOW_NV_FA_GF=2 PLOW_NV_SEGMENTS=1 PLOW_NV_SEG_GEMM=1 ${PLOW_NV_W8A8_DEFS} ${PLOW_FP8_KV_PF_DEFS})
    set_target_properties(plow_interp_sm120_gemma_gemm PROPERTIES
        CUDA_ARCHITECTURES "120a" CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)

    # rtx-11 PX-3 — LEAN GEMM object with a BN=64 N-tile that reaches occ-2 WITHOUT halving the
    # pipeline (PLOW_NV_SEG_GEMM_BN64=1). Unlike the T10 object above (BN=128 + halved 2/1 stages,
    # 620/780 B spill), this keeps the full 3-stage plain / 2-stage GLU ring: 45 KiB arena, 128 regs,
    # 28/40 B spill, occ-2 VERIFIED (perf-data/px3-bn64-occ2.md). Built here so the register/occupancy
    # gate is CI-visible; NOT linked into the harness (same `_pfgemm` symbols as the object above —
    # they cannot co-link) and the e2e occ-2 win is blocked on the emitter 2*n_cu re-slice (Stage-3),
    # so this is the correctness-/occupancy-verified building block, not a driven object.
    add_library(plow_interp_sm120_gemma_gemm_bn64 STATIC nvidia/interp_sm120.cu)
    target_include_directories(plow_interp_sm120_gemma_gemm_bn64 PUBLIC ${PLOW_INCLUDE} nvidia)
    target_compile_definitions(plow_interp_sm120_gemma_gemm_bn64 PRIVATE
        PLOW_NV_GEMMA=1 PLOW_NV_PREFILL=1 PLOW_NV_FA_GF=2 PLOW_NV_SEGMENTS=1 PLOW_NV_SEG_GEMM=1
        PLOW_NV_SEG_GEMM_BN64=1)
    set_target_properties(plow_interp_sm120_gemma_gemm_bn64 PROPERTIES
        CUDA_ARCHITECTURES "120a" CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)

    # DECODE GF8 TWIN (beat12b-ctx-switch): a second decode object at full-attn GQA-fusion 8.
    # Identical decode op family as plow_interp_sm120_gemma; ONLY the hd512 full-attn flash arm is
    # instantiated at GF=8 (2x KV re-read vs GF2's 8x) and its regs/arena grow (234 regs, 16448 B).
    # Symbols suffixed `_gf8` (PLOW_NV_GF8_TWIN) so it co-links with the GF2 decode object; the chat
    # harness picks the launcher per decode step by kvlen (ctx-regime switching, PLOW_GF_SWITCH).
    add_library(plow_interp_sm120_gemma_gf8 STATIC nvidia/interp_sm120.cu)
    target_include_directories(plow_interp_sm120_gemma_gf8 PUBLIC ${PLOW_INCLUDE} nvidia)
    target_compile_definitions(plow_interp_sm120_gemma_gf8 PRIVATE
        PLOW_NV_GEMMA=1 PLOW_NV_GF8_TWIN=1 PLOW_NV_FA_GF=2 PLOW_NV_FA_GF_FULL=8
        ${PLOW_NV_W8A8_DEFS} ${PLOW_FP8_KV_DEFS})
    set_target_properties(plow_interp_sm120_gemma_gf8 PROPERTIES
        CUDA_ARCHITECTURES "120a" CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)

    # End-to-end Gemma-4: chunked PREFILL (buckets) then greedy DECODE. Not a ctest (needs a
    # checkpoint + compiled .pkt). PLOW_PREFILL=0 falls back to decode-only (the Phase-0 reference).
    add_executable(gemma4_sm120_chat tests/gemma4_sm120_chat.cu)
    set_target_properties(gemma4_sm120_chat PROPERTIES CUDA_ARCHITECTURES "120a")
    target_include_directories(gemma4_sm120_chat PRIVATE nvidia common ${PLOW_INCLUDE})
    target_link_libraries(gemma4_sm120_chat PRIVATE
        plow_interp_sm120_gemma plow_interp_sm120_gemma_pf plow_interp_sm120_gemma_seg
        plow_interp_sm120_gemma_gemm plow_interp_sm120_gemma_gf8)
endif()

# --- the SERVED sm_120a cubins ------------------------------------------------
#
# `plowrt serve` does not load anything built above: the targets under
# `if(PLOW_CUDA)` are STATIC LIBS for the C test harnesses. The artifacts serve
# actually loads are .cubin files, and they were built by a SECOND, independent
# definition of the same compile — scripts/build_sm120_cubin.sh, which wrote out
# every object's define set longhand. The two drifted, and the drift was the bug:
#
#   * -DPLOW_NV_FA_GF_FULL=4 reached the PLAIN decode object but not its _fp8kv
#     sibling — the object an fp8-KV asset actually loads — so the served object
#     silently fell back to GF_FULL=2 and left a measured 1.48x on the floor;
#   * the fp8-KV PREFILL object hardcoded -DPLOW_NV_FA_PIPE=0, so the
#     PLOW_FP8_KV_FASTPF option could not reach it at all (a measured 5.4x on a
#     127k prefill for anyone who rebuilt).
#
# Both are the same structural fault: four hand-written define sets, no way for a
# flag to be checked against its sibling. Here every object's set is DERIVED from
# ONE base plus two axes (prefill?, fp8-KV?), so a flag physically cannot reach
# one object and miss the other. scripts/build_sm120_cubin.sh is now a thin
# wrapper over this target and keeps its old CLI.
#
# NOT under enable_language(CUDA), deliberately. Under `nix develop`, CPATH
# points nvcc's host pass at nix glibc headers that conflict with the CUDA math
# headers; CMake's CUDA compiler detection fails the same way the compile does.
# cmake/nvcc_cubin.sh runs nvcc under the same clean `env -i` the script always
# used, so this configures with no CUDA language support at all. One maintained
# definition of the build beats CMake purity.
option(PLOW_SM120_CUBIN "Emit the sm_120a .cubin artifacts `plowrt serve` loads" OFF)
# The Hopper twin. Same base + axes as sm_120a; what differs is the TU
# (nvidia/interp_sm90a.cu), the -arch, the mangled symbols, and the per-arch
# define set scripts/build_sm90a_cubin.sh has always applied (dead-arm gating +
# the H100 decode-arm fixes — see _nv_var_sm90a below, which cites the script).
# That script remains the way to get the experimental segmented/lean objects
# (PLOW_BUILD_SEG etc.); the two DEFAULT served objects come from here.
option(PLOW_SM90A_CUBIN "Emit the sm_90a .cubin artifacts `plowrt serve` loads" OFF)
# Ada (L4 / RTX 4090): the sm_120a TU without Hopper arms, -arch sm_89, own symbols.
option(PLOW_SM89_CUBIN "Emit the sm_89 .cubin artifacts `plowrt serve` loads" OFF)
option(PLOW_SM120_CUBIN_FP8KV "Also emit the _fp8kv cubin variants (all enabled arches)" OFF)
option(PLOW_SM120_CUBIN_SEG "Also emit the _pfseg (fat) and _pfgemm (lean occ-2) segmented prefill cubins" OFF)
option(PLOW_CUBIN_PACKED_PREFILL "Emit ordinary and packet-request ABI segmented prefill pairs" OFF)
option(PLOW_CUBIN_ROUTED_DECODE "Also emit the _routed decode cubin for cuBLASLt-routed MoE rungs" OFF)
option(PLOW_CUBIN_SPEECH "Also emit the _speech decode cubin carrying the FP32 speech arms (ASR encoder)" OFF)
option(PLOW_CUBIN_SPEECH_ONLY "Build only the _speech cubin row(s) without LLM decode/prefill/sample cubins" OFF)
option(PLOW_CUBIN_SPEECH_CONV "Also emit the sm_90a _speechconv cubin: the speech interpreter with only the wgmma conv arms, for isolated conv segments" OFF)
option(PLOW_CUBIN_DEVICE_CONTROL "Include optional device sampling and chained codec entrypoints in speech objects" OFF)
option(PLOW_CUBIN_GEMM_F16_NODE "Build the optional typed native FP16 GEMM node" OFF)
option(PLOW_CUBIN_FP8_TC64_DEPTH2 "Emit a separate depth-2 FP8 TC64 decode cubin" OFF)
option(PLOW_CUBIN_GEMV_WIDE "Also emit the _gw decode cubin carrying the wide-rung wgmma GEMV (sm_90a)" OFF)
# Speculative-decode verify/draft launches need the row -> KV slot map (-DPLOW_NV_ROW_SLOT=1); it
# costs plain decode ~1%, so the decode objects get a `_rs` twin carrying it and plain launches keep
# the object without it.
option(PLOW_CUBIN_ROW_SLOT_TWIN "Also emit _rs twins of the decode cubins with PLOW_NV_ROW_SLOT=1" OFF)
option(PLOW_CUBIN_TOKEN_BATCH_BF16 "Emit a BF16 token-batch decode object" OFF)

# GQA fusion factor for the FULL-attention (hd512) flash-decode instantiation.
# Measured: GF_FULL should equal `gqa` when the full layers have kv_heads == 1
# (perf-data/px11-flash-decode.md) — Gemma-4 is gqa=8, and the historical 4 is
# what the shipped assets were built at. This is ONE variable applied to every
# decode-family object, which is what bug #2 above needed and did not have.
set(PLOW_NV_FA_GF_FULL "4" CACHE STRING "full-attn (hd512) flash-decode GQA fusion: 1|2|4|8")
# The dev shell exports PLOW_NVCC (the nix toolkit), as plowc reads it.
if(DEFINED ENV{PLOW_NVCC})
    set(_plow_nvcc_default "$ENV{PLOW_NVCC}")
else()
    set(_plow_nvcc_default "/usr/local/cuda/bin/nvcc")
endif()
set(PLOW_CUBIN_NVCC "${_plow_nvcc_default}" CACHE FILEPATH "nvcc used for the served cubins")
set(PLOW_CUBIN_ARCH "sm_120a" CACHE STRING "-arch for the served cubins")
set(PLOW_CUBIN_DIR "${CMAKE_BINARY_DIR}/cubin" CACHE PATH "output directory for the served cubins")
# Passed through verbatim after the derived set — the decode tuner's sweep knob
# (scripts/tune_decode_sweep.sh, tuning/README-decode-tuner.md) and the escape
# hatch for a one-off A/B. Semicolon- or space-separated `-D...` tokens.
set(PLOW_EXTRA_DEFINES "" CACHE STRING "extra raw nvcc flags appended to every served cubin")
# Phase D: a generated per-packet `plow_config.h` (devgen::manifest::config_header).
# Set it and every object below compiles only the arms that packet dispatches to, and
# stamps the packet's pairing hash so `plowrt` cannot pair it with a different packet.
# UNSET (the default) => every arm compiles and the objects are byte-identical to what
# they have always been. See the header block in nvidia/interp_sm120.cu.
set(PLOW_CUBIN_CONFIG "" CACHE FILEPATH "generated plow_config.h to specialise the cubins for one packet")

if(PLOW_SM120_CUBIN OR PLOW_SM90A_CUBIN OR PLOW_SM89_CUBIN)
    # An fp8-KV build without FASTPF puts the PREFILL objects on the synchronous
    # PIPE=0 staging arm. That is correct, and it is slow: measured 175.90 s vs
    # 32.39 s on a 127k prefill. Say so at configure time rather than let it be
    # rediscovered as a benchmark regression.
    if(PLOW_FP8_KV AND NOT PLOW_FP8_KV_FASTPF)
        message(WARNING
            "PLOW_FP8_KV=ON without PLOW_FP8_KV_FASTPF: the fp8-KV prefill object is built "
            "PLOW_NV_FA_PIPE=0 (synchronous smem staging). Measured 5.4x slower on a 127k "
            "prefill than the FASTPF PIPE=1 fp8-mma arms. Since PX-23 both head dims have a "
            "fast arm (hd256 px23, hd512 px4/px8), so this no longer needs hd512-only packets "
            "-- an ALL-LAYER e4m3 packet is served by the fast path end to end.")
    endif()

    string(REPLACE " " ";" _cubin_extra "${PLOW_EXTRA_DEFINES}")
    set(_cubin_inc -I "${CMAKE_CURRENT_SOURCE_DIR}/common" -I "${CMAKE_CURRENT_SOURCE_DIR}/nvidia")
    set(_cubin_run "${CMAKE_CURRENT_SOURCE_DIR}/cmake/nvcc_cubin.sh")

    # THE ONE BASE. Every interp object below starts from exactly this.
    # PLOW_NV_GEMMA: only Gemma-family models (hd>128) need this. Default ON
    # for backward compat; plowc passes -DPLOW_CUBIN_GEMMA=OFF for hd=128-only
    # models (Qwen, etc.) so the decode cubin keeps the hd=128 arm.
    option(PLOW_CUBIN_GEMMA "Build cubins with PLOW_NV_GEMMA=1 (hd256/512 arms)" ON)
    set(_cubin_base -DPLOW_NV_EMBED_SMEM=1)
    if(PLOW_CUBIN_GEMMA)
        list(APPEND _cubin_base -DPLOW_NV_GEMMA=1 -DPLOW_NV_FA_GF=2)
    endif()
    if(PLOW_NV_W8A8)
        list(APPEND _cubin_base -DPLOW_NV_W8A8=1)
    endif()
    if(PLOW_NV_W8A16)
        list(APPEND _cubin_base -DPLOW_NV_W8A16=1)
    endif()
    # The generated header rides the BASE, so a specialised build cannot reach one
    # object and miss its sibling — the same property the axes below give the flags.
    file(GLOB_RECURSE _cubin_headers CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/nvidia/*.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/nvidia/*.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/common/*.h")
    if(PLOW_CUBIN_CONFIG)
        get_filename_component(_cfg_dir "${PLOW_CUBIN_CONFIG}" DIRECTORY)
        get_filename_component(_cfg_name "${PLOW_CUBIN_CONFIG}" NAME)
        list(APPEND _cubin_base "-DPLOW_CONFIG=\"${_cfg_name}\"")
        list(APPEND _cubin_inc -I "${_cfg_dir}")
    endif()

    # AXIS 1 — decode vs prefill. Decode carries the full-attn GF instantiation;
    # prefill carries the tiled-GEMM + FLASH_PREFILL arms.
    set(_ax_decode -DPLOW_BUCKET_DECODE=1 -DPLOW_NV_FA_GF_FULL=${PLOW_NV_FA_GF_FULL})
    # PLOW_NV_PREFILL=1 on both Gemma (hd256/512) and non-Gemma (hd128-only)
    # prefill objects. The GEMMA define comes from _cubin_base when
    # PLOW_CUBIN_GEMMA is ON; the hd128 prefill object gets PREFILL alone.
    set(_ax_prefill -DPLOW_BUCKET_DECODE=0 -DPLOW_NV_PREFILL=1)
    if(PLOW_NV_TRACE_PF)
        list(APPEND _ax_prefill -DPLOW_NV_TRACE=1)
    endif()
    # Segmented prefill axes (PLOW_SM120_CUBIN_SEG). The fat object carries all
    # arms at occ-1; the lean GEMM object compiles out flash arms and caps at
    # __maxnreg__(128) for occ-2 (2 blocks/SM).
    set(_ax_seg_fat -DPLOW_BUCKET_DECODE=0 -DPLOW_NV_PREFILL=1 -DPLOW_NV_SEGMENTS=1)
    set(_ax_seg_gemm -DPLOW_BUCKET_DECODE=0 -DPLOW_NV_PREFILL=1 -DPLOW_NV_SEGMENTS=1 -DPLOW_NV_SEG_GEMM=1)
    set(_ax_packed_seg_fat -DPLOW_BUCKET_DECODE=0 -DPLOW_NV_PREFILL=1 -DPLOW_NV_SEGMENTS=1 -DPLOW_NV_PACKED_REQUEST=1)
    set(_ax_packed_seg_gemm -DPLOW_BUCKET_DECODE=0 -DPLOW_NV_PREFILL=1 -DPLOW_NV_SEGMENTS=1 -DPLOW_NV_SEG_GEMM=1 -DPLOW_NV_PACKED_REQUEST=1)
    # Second axis of the routed decode object: the decode axis minus the expert GEMV arms.
    set(_ax_routed -DPLOW_NV_DECODE_ROUTED=1)
    # A speech encoder never emits the Mamba scan, whose per-thread state array owns 1024 B of
    # the frame: sm_120a speech stack 2112 -> 1080 B, encoder digests unchanged, rtx-5090 packed
    # encoder launch at 10/20 chunks 0.3-0.4% faster.
    set(_ax_speech -DPLOW_NV_SPEECH=1 -DPLOW_NV_MAMBA=0 -DPLOW_NV_QWEN_GDN=0)
    set(_ax_speech_conv ${_ax_speech} -DPLOW_SPEECH_CONV_OBJECT=1)
    if(PLOW_CUBIN_DEVICE_CONTROL)
        list(APPEND _ax_speech -DPLOW_NV_DEVICE_CONTROL=1)
    endif()
    set(_ax_gw -DPLOW_NV_GW_OBJECT=1)
    set(_ax_rs -DPLOW_NV_ROW_SLOT=1)
    set(_ax_token_batch_bf16 -DPLOW_NV_TOKEN_BATCH_BF16=1)
    set(_ax_gw_rs ${_ax_gw} ${_ax_rs})
    set(_ax_gw64 ${_ax_gw} -DPLOW_FP8TC_U8=2 -DPLOW_FP8TC_U8G=2)
    if(PLOW_NV_PF_GEMV_HEAD)
        list(APPEND _ax_prefill -DPLOW_NV_PF_GEMV_HEAD=1)
        list(APPEND _ax_seg_fat -DPLOW_NV_PF_GEMV_HEAD=1)
        list(APPEND _ax_seg_gemm -DPLOW_NV_PF_GEMV_HEAD=1)
        list(APPEND _ax_packed_seg_fat -DPLOW_NV_PF_GEMV_HEAD=1)
        list(APPEND _ax_packed_seg_gemm -DPLOW_NV_PF_GEMV_HEAD=1)
    endif()
    # AXIS 2 — bf16 KV vs fp8 (e4m3) KV. On the PREFILL side fp8-KV also fixes the
    # staging arm, and it comes from the OPTION, never a literal: FLASH_PREFILL_FP8
    # dequants at the smem stage (cp.async cannot convert fp8 inline), so PIPE=0 is
    # the legacy all-layer arm and PIPE=1 is the px4 fp8-mma arm FASTPF selects.
    set(_ax_fp8kv -DPLOW_FP8_KV=1)
    set(_ax_fp8kv_rs ${_ax_fp8kv} ${_ax_rs})
    set(_ax_routed_fp8kv ${_ax_routed} ${_ax_fp8kv})
    if(PLOW_FP8_KV_FASTPF)
        set(_ax_fp8kv_pf -DPLOW_FP8_KV=1 -DPLOW_NV_FA_PIPE=1)
    else()
        set(_ax_fp8kv_pf -DPLOW_FP8_KV=1 -DPLOW_NV_FA_PIPE=0)
    endif()

    # ARCH VARIANTS: <stem>|<-arch>|<TU>|<decode symbol>|<prefill symbol>|<per-arch defs var>.
    # Rows are still base + axes; a variant adds only what its arch has always
    # carried. sm_120a adds nothing. sm_90a adds the two define sets
    # scripts/build_sm90a_cubin.sh applies unconditionally:
    #   * dead-arm gating (h100-interp arm-ablation): MLA/MAMBA/DSA are op
    #     families a Gemma model never emits; compiling them out shrinks the
    #     decode cubin ~43% and its stack to 0. The flags default ON in the
    #     source, so the sm_120a objects stay byte-identical.
    #   * the H100 decode-arm fixes (perf-data/gemma26b-h100-gemv-mlp.md):
    #     GEMV row-blocking + warp router, MoE-down lane split, flash
    #     warp-per-row, fp8 RB=4. All default 0 in the sources.
    set(_nv_var_sm120a "")
    set(_nv_var_sm90a
        -DPLOW_NV_MLA=0 -DPLOW_NV_MAMBA=0 -DPLOW_NV_DSA=0
        -DPLOW_NV_GEMV_RB=1 -DPLOW_NV_RB_GEMV=1 -DPLOW_NV_RB_QKV=1 -DPLOW_NV_RB_LMHEAD=1 -DPLOW_NV_GEMV_XREG=1 -DPLOW_NV_GEMV_KPANEL=1 -DPLOW_MOE_DOWN_LANESPLIT=1 -DPLOW_NV_FA_WPR=1 -DPLOW_NV_FP8_RB=4)
    # sm_89 carries only the dead-arm gating; the H100 decode-arm fixes are unmeasured on Ada.
    set(_nv_var_sm89 -DPLOW_NV_MLA=0 -DPLOW_NV_MAMBA=0 -DPLOW_NV_DSA=0)
    set(_cubin_variants "")
    if(PLOW_SM120_CUBIN)
        list(APPEND _cubin_variants
            "interp_sm120|${PLOW_CUBIN_ARCH}|interp_sm120.cu|_Z12interp_sm12011PlowProgram|_Z15interp_sm120_pf11PlowProgram|_nv_var_sm120a")
    endif()
    if(PLOW_SM90A_CUBIN)
        list(APPEND _cubin_variants
            "interp_sm90a|sm_90a|interp_sm90a.cu|_Z12interp_sm90a11PlowProgram|_Z15interp_sm90a_pf11PlowProgram|_nv_var_sm90a")
    endif()
    if(PLOW_SM89_CUBIN)
        list(APPEND _cubin_variants
            "interp_sm89|sm_89|interp_sm89.cu|_Z11interp_sm8911PlowProgram|_Z14interp_sm89_pf11PlowProgram|_nv_var_sm89")
    endif()

    set(_cubin_outs "")
    foreach(_variant ${_cubin_variants})
        string(REPLACE "|" ";" _vf "${_variant}")
        list(GET _vf 0 _vstem)
        list(GET _vf 1 _varch)
        list(GET _vf 2 _vtu)
        list(GET _vf 3 _ksym_dec)
        list(GET _vf 4 _ksym_pf)
        list(GET _vf 5 _vdefs_var)
        set(_vsrc "${CMAKE_CURRENT_SOURCE_DIR}/nvidia/${_vtu}")

        # THE TABLE: <stem> <kernel symbol> <axis-1 var> [<axis-2 var>]. Nothing below
        # spells out a define set; every row is base + variant + axes.
        if(PLOW_CUBIN_SPEECH_ONLY)
            set(_cubin_rows "")
        else()
            set(_cubin_rows
                "${_vstem}|${_ksym_dec}|_ax_decode|"
                "${_vstem}_pf|${_ksym_pf}|_ax_prefill|")
        endif()
        if(PLOW_CUBIN_TOKEN_BATCH_BF16)
            list(APPEND _cubin_rows "${_vstem}_tb|${_ksym_dec}|_ax_decode|_ax_token_batch_bf16")
        endif()
        if(PLOW_CUBIN_ROUTED_DECODE)
            string(LENGTH "${_vstem}_routed" _len_routed)
            list(APPEND _cubin_rows
                "${_vstem}_routed|_Z${_len_routed}${_vstem}_routed11PlowProgram|_ax_decode|_ax_routed")
            if(PLOW_SM120_CUBIN_FP8KV)
                list(APPEND _cubin_rows
                    "${_vstem}_routed_fp8kv|_Z${_len_routed}${_vstem}_routed11PlowProgram|_ax_decode|_ax_routed_fp8kv")
            endif()
        endif()
        if(PLOW_CUBIN_SPEECH)
            string(LENGTH "${_vstem}_speech" _len_speech)
            list(APPEND _cubin_rows
                "${_vstem}_speech|_Z${_len_speech}${_vstem}_speech11PlowProgram|_ax_decode|_ax_speech")
        endif()
        if(PLOW_CUBIN_SPEECH_CONV AND _varch STREQUAL "sm_90a")
            string(LENGTH "${_vstem}_speechconv" _len_speech_conv)
            list(APPEND _cubin_rows
                "${_vstem}_speechconv|_Z${_len_speech_conv}${_vstem}_speechconv11PlowProgram|_ax_decode|_ax_speech_conv")
        endif()
        if(PLOW_CUBIN_GEMV_WIDE AND _varch STREQUAL "sm_90a")
            string(LENGTH "${_vstem}_gw" _len_gw)
            list(APPEND _cubin_rows
                "${_vstem}_gw|_Z${_len_gw}${_vstem}_gw11PlowProgram|_ax_decode|_ax_gw")
            if(PLOW_CUBIN_ROW_SLOT_TWIN)
                list(APPEND _cubin_rows
                    "${_vstem}_gw_rs|_Z${_len_gw}${_vstem}_gw11PlowProgram|_ax_decode|_ax_gw_rs")
            endif()
            if(PLOW_CUBIN_FP8_TC64_DEPTH2)
                list(APPEND _cubin_rows
                    "${_vstem}_gw64|_Z${_len_gw}${_vstem}_gw11PlowProgram|_ax_decode|_ax_gw64")
            endif()
        endif()
        if(PLOW_SM120_CUBIN_FP8KV)
            list(APPEND _cubin_rows
                "${_vstem}_fp8kv|${_ksym_dec}|_ax_decode|_ax_fp8kv"
                "${_vstem}_pf_fp8kv|${_ksym_pf}|_ax_prefill|_ax_fp8kv_pf")
        endif()
        if(PLOW_CUBIN_ROW_SLOT_TWIN)
            list(APPEND _cubin_rows "${_vstem}_rs|${_ksym_dec}|_ax_decode|_ax_rs")
            if(PLOW_SM120_CUBIN_FP8KV)
                list(APPEND _cubin_rows "${_vstem}_fp8kv_rs|${_ksym_dec}|_ax_decode|_ax_fp8kv_rs")
            endif()
        endif()
        if(PLOW_SM120_CUBIN_SEG OR PLOW_CUBIN_PACKED_PREFILL)
            string(LENGTH "${_vstem}_pfseg" _len_pfseg)
            string(LENGTH "${_vstem}_pfgemm" _len_pfgemm)
            set(_ksym_pfseg "_Z${_len_pfseg}${_vstem}_pfseg11PlowProgram")
            set(_ksym_pfgemm "_Z${_len_pfgemm}${_vstem}_pfgemm11PlowProgram")
            list(APPEND _cubin_rows
                "${_vstem}_pfseg|${_ksym_pfseg}|_ax_seg_fat|"
                "${_vstem}_pfgemm|${_ksym_pfgemm}|_ax_seg_gemm|")
        endif()
        if(PLOW_CUBIN_PACKED_PREFILL)
            string(LENGTH "${_vstem}_pfpackedseg" _len_pfpackedseg)
            string(LENGTH "${_vstem}_pfpackedgemm" _len_pfpackedgemm)
            set(_ksym_pfpackedseg "_Z${_len_pfpackedseg}${_vstem}_pfpackedseg11PlowProgram")
            set(_ksym_pfpackedgemm "_Z${_len_pfpackedgemm}${_vstem}_pfpackedgemm11PlowProgram")
            list(APPEND _cubin_rows
                "${_vstem}_pfpackedseg|${_ksym_pfpackedseg}|_ax_packed_seg_fat|"
                "${_vstem}_pfpackedgemm|${_ksym_pfpackedgemm}|_ax_packed_seg_gemm|")
            if(PLOW_SM120_CUBIN_FP8KV)
                list(APPEND _cubin_rows
                    "${_vstem}_pfpackedseg_fp8kv|${_ksym_pfpackedseg}|_ax_packed_seg_fat|_ax_fp8kv_pf"
                    "${_vstem}_pfpackedgemm_fp8kv|${_ksym_pfpackedgemm}|_ax_packed_seg_gemm|_ax_fp8kv_pf")
            endif()
        endif()

        foreach(_row ${_cubin_rows})
            string(REPLACE "|" ";" _f "${_row}")
            list(GET _f 0 _stem)
            list(GET _f 1 _sym)
            list(GET _f 2 _a1)
            list(GET _f 3 _a2)
            set(_defs ${_cubin_base} ${${_vdefs_var}} ${${_a1}})
            if(_varch STREQUAL "sm_90a" AND PLOW_CUBIN_GEMMA AND
               ((PLOW_NV_W8A8 AND _a1 STREQUAL "_ax_seg_gemm") OR
                (NOT PLOW_NV_W8A8 AND NOT PLOW_FP8_KV AND
                 _a1 STREQUAL "_ax_packed_seg_gemm")))
                # The 128-register cap spills Hopper GEMM accumulators.
                list(APPEND _defs -DPLOW_NV_SEG_OCC1=1)
            endif()
            if(_a2)
                list(APPEND _defs ${${_a2}})
            endif()
            set(_out "${PLOW_CUBIN_DIR}/${_stem}.cubin")
            add_custom_command(OUTPUT "${_out}"
                COMMAND bash "${_cubin_run}" "${PLOW_CUBIN_NVCC}" "${_out}" "${_sym}" required
                        -arch=${_varch} -O3 -cubin ${_cubin_inc}
                        ${_defs} ${_cubin_extra} "${_vsrc}"
                DEPENDS "${_vsrc}" "${_cubin_run}" ${PLOW_CUBIN_CONFIG} ${_cubin_headers}
                COMMENT "nvcc ${_stem}.cubin (${_defs})"
                VERBATIM)
            list(APPEND _cubin_outs "${_out}")
        endforeach()
    endforeach()

    option(PLOW_CUBIN_DEPTH_PDL "Build counter-free PDL/CUDA-graph talker+depth cubin" OFF)
    set(_depth_pdl_src "${CMAKE_CURRENT_SOURCE_DIR}/nvidia/depth_pdl_sm90.cu")
    foreach(_variant ${_cubin_variants})
        string(REPLACE "|" ";" _vf "${_variant}")
        list(GET _vf 0 _vstem)
        list(GET _vf 1 _varch)
        if(PLOW_CUBIN_DEPTH_PDL AND EXISTS "${_depth_pdl_src}" AND NOT PLOW_CUBIN_SPEECH_ONLY)
            set(_depth_pdl_out "${PLOW_CUBIN_DIR}/${_vstem}_depth_pdl.cubin")
            if(_varch STREQUAL "sm_90a")
                set(_dp_hopper 1)
            else()
                set(_dp_hopper 0)
            endif()
            add_custom_command(OUTPUT "${_depth_pdl_out}"
                COMMAND bash "${_cubin_run}" "${PLOW_CUBIN_NVCC}" "${_depth_pdl_out}"
                        plow_depth_attn_step required
                        -arch=${_varch} -O3 -std=c++17 -cubin ${_cubin_inc}
                        -DPLOW_NV_HOPPER=${_dp_hopper}
                        "${_depth_pdl_src}"
                DEPENDS "${_depth_pdl_src}" "${_cubin_run}" ${_cubin_headers}
                COMMENT "nvcc ${_vstem}_depth_pdl.cubin"
                VERBATIM)
            list(APPEND _cubin_outs "${_depth_pdl_out}")
        endif()
    endforeach()

    if(PLOW_SM90A_CUBIN AND NOT PLOW_CUBIN_SPEECH_ONLY)
        set(_w8a16_m1_src "${CMAKE_CURRENT_SOURCE_DIR}/nvidia/interp_sm90a_pfgemm_w8a16_m1.cu")
        set(_w8a16_m1_out "${PLOW_CUBIN_DIR}/interp_sm90a_pfgemm_w8a16_m1.cubin")
        add_custom_command(OUTPUT "${_w8a16_m1_out}"
            COMMAND bash "${_cubin_run}" "${PLOW_CUBIN_NVCC}" "${_w8a16_m1_out}"
                    plow_sm90a_pfgemm_w8a16_m1 required
                    -arch=sm_90a -O3 -std=c++17 -cubin ${_cubin_inc}
                    "${_w8a16_m1_src}"
            DEPENDS "${_w8a16_m1_src}" "${_cubin_run}" ${_cubin_headers}
            COMMENT "nvcc interp_sm90a_pfgemm_w8a16_m1.cubin"
            VERBATIM)
        list(APPEND _cubin_outs "${_w8a16_m1_out}")
    endif()

    if(PLOW_SM90A_CUBIN AND PLOW_CUBIN_GEMM_F16_NODE)
        set(_f16_node_src "${CMAKE_CURRENT_SOURCE_DIR}/nvidia/gemm_f16_sm90.cu")
        set(_f16_node_out "${PLOW_CUBIN_DIR}/gemm_f16_sm90.cubin")
        add_custom_command(OUTPUT "${_f16_node_out}"
            COMMAND bash "${_cubin_run}" "${PLOW_CUBIN_NVCC}" "${_f16_node_out}"
                    gemm_f16_sm90_f32_node required
                    -arch=sm_90a -O3 -std=c++17 -cubin ${_cubin_inc} "${_f16_node_src}"
            DEPENDS "${_f16_node_src}" "${_cubin_run}" ${_cubin_headers}
            COMMENT "nvcc gemm_f16_sm90.cubin"
            VERBATIM)
        list(APPEND _cubin_outs "${_f16_node_out}")
    endif()

    if(PLOW_SM90A_CUBIN AND PLOW_CUBIN_DEVICE_CONTROL)
        set(_control_src "${CMAKE_CURRENT_SOURCE_DIR}/nvidia/control_sample.cu")
        set(_control_out "${PLOW_CUBIN_DIR}/control_sample.cubin")
        add_custom_command(OUTPUT "${_control_out}"
            COMMAND bash "${_cubin_run}" "${PLOW_CUBIN_NVCC}" "${_control_out}"
                    handoff_control_sample required
                    -arch=sm_90a -O3 -std=c++17 -cubin ${_cubin_inc} "${_control_src}"
            DEPENDS "${_control_src}" "${_cubin_run}" ${_cubin_headers}
            COMMENT "nvcc control_sample.cubin"
            VERBATIM)
        list(APPEND _cubin_outs "${_control_out}")
    endif()

    # The device stochastic sampler is NOT the megakernel and shares none of its
    # defines, so it is not a row in the table above. A failure here is non-fatal:
    # serving falls back to host sampling (hence `optional`).
    set(_smp_src "${CMAKE_CURRENT_SOURCE_DIR}/nvidia/sample_sm120.cu")
    if((PLOW_SM120_CUBIN OR PLOW_SM90A_CUBIN OR PLOW_SM89_CUBIN) AND NOT PLOW_CUBIN_SPEECH_ONLY AND EXISTS "${_smp_src}")
        set(_smp_out "${PLOW_CUBIN_DIR}/sample_sm120.cubin")
        add_custom_command(OUTPUT "${_smp_out}"
            COMMAND bash "${_cubin_run}" "${PLOW_CUBIN_NVCC}" "${_smp_out}" plow_sample optional
                    -arch=${PLOW_CUBIN_ARCH} -O3 -cubin "${_smp_src}"
            DEPENDS "${_smp_src}" "${_cubin_run}"
            COMMENT "nvcc sample_sm120.cubin"
            VERBATIM)
        list(APPEND _cubin_outs "${_smp_out}")
    endif()

    if((PLOW_SM120_CUBIN OR PLOW_SM90A_CUBIN) AND NOT PLOW_CUBIN_SPEECH_ONLY)
        set(_gdn_src "${CMAKE_CURRENT_SOURCE_DIR}/nvidia/gdn_prefill_sm120.cu")
        set(_gdn_out "${PLOW_CUBIN_DIR}/gdn_prefill_sm120.cubin")
        add_custom_command(OUTPUT "${_gdn_out}"
            COMMAND bash "${_cubin_run}" "${PLOW_CUBIN_NVCC}" "${_gdn_out}"
                    gdn_prefill_sm120 required
                    -arch=${PLOW_CUBIN_ARCH} -O3 -std=c++17 -cubin -Xptxas -v "${_gdn_src}"
            DEPENDS "${_gdn_src}" "${CMAKE_CURRENT_SOURCE_DIR}/nvidia/gdn_prefill_sm120.h" "${_cubin_run}"
            COMMENT "nvcc gdn_prefill_sm120.cubin"
            VERBATIM)
        list(APPEND _cubin_outs "${_gdn_out}")
        add_custom_target(gdn_prefill_sm120_cubin DEPENDS "${_gdn_out}")
    endif()

    # Speech packets (`tts.codec_lm.v1`, codec.kind 1): the native SNAC-24k decoder the speech
    # controller loads from <assets>/codec/. Host-callable shared object, not a megakernel arm.
    option(PLOW_TTS_SNAC "Also build codec/libplow_snac.so for a SNAC-24k speech packet" OFF)
    if(PLOW_TTS_SNAC AND PLOW_SM90A_CUBIN)
        set(_snac_src "${CMAKE_CURRENT_SOURCE_DIR}/nvidia/snac/snac.cu")
        set(_snac_out "${PLOW_CUBIN_DIR}/codec/libplow_snac.so")
        add_custom_command(OUTPUT "${_snac_out}"
            COMMAND env PLOW_NVCC=${PLOW_CUBIN_NVCC}
                    bash "${CMAKE_CURRENT_SOURCE_DIR}/nvidia/snac/build.sh" "${_snac_out}"
            DEPENDS "${_snac_src}" "${CMAKE_CURRENT_SOURCE_DIR}/nvidia/snac/build.sh"
            COMMENT "nvcc codec/libplow_snac.so"
            VERBATIM)
        list(APPEND _cubin_outs "${_snac_out}")
    endif()

    # Chatterbox speech packets (`tts.t3_cfg.v1`): the native S3Gen stage (tokens -> 24 kHz PCM).
    option(PLOW_TTS_S3GEN "Also build codec/libplow_s3gen.so for a Chatterbox T3 speech packet" OFF)
    if(PLOW_TTS_S3GEN AND PLOW_SM90A_CUBIN)
        set(_s3gen_src "${CMAKE_CURRENT_SOURCE_DIR}/nvidia/s3gen/s3gen.cu")
        set(_s3gen_out "${PLOW_CUBIN_DIR}/codec/libplow_s3gen.so")
        add_custom_command(OUTPUT "${_s3gen_out}"
            COMMAND env PLOW_NVCC=${PLOW_CUBIN_NVCC}
                    bash "${CMAKE_CURRENT_SOURCE_DIR}/nvidia/s3gen/build.sh" "${_s3gen_out}"
            DEPENDS "${_s3gen_src}" "${CMAKE_CURRENT_SOURCE_DIR}/nvidia/s3gen/build.sh"
            COMMENT "nvcc codec/libplow_s3gen.so"
            VERBATIM)
        list(APPEND _cubin_outs "${_s3gen_out}")
    endif()

    # `nv_cubins` builds every enabled arch variant; `sm120_cubins` keeps the
    # name scripts/build_sm120_cubin.sh has always driven.
    add_custom_target(nv_cubins ALL DEPENDS ${_cubin_outs})
    add_custom_target(sm120_cubins DEPENDS ${_cubin_outs})
endif()

# --- the SERVED gfx950 code objects (.hsaco) ----------------------------------
#
# The AMD mirror of the cubin section above, and it exists for the same reason.
# `if(PLOW_ROCM)` below builds the LEGACY plugin (amd/{mfma,flash,row,golden}.hip
# — dead code, see its own note); it does NOT build the production megakernel.
# The objects the AMD path actually loads (runtime/tests/gemma4_chat.c dlopens
# them through ROCr) were defined ONLY by scripts/build_gfx950.sh, so the AMD
# side had exactly the second-independent-definition problem the NVIDIA side was
# just consolidated out of. Both toolchains now emit their served artifacts from
# one cmake build:
#
#   cmake -S runtime -B build -DPLOW_SM120_CUBIN=ON -DPLOW_GFX950_HSACO=ON
#
# Naming: the artifacts keep the `.elf` extension the script has always written,
# because gemma4_chat.c opens them by literal filename (`interp_prefill.elf`,
# `interp_decode_gq.elf`, ...). They are hsaco code objects; only the suffix is
# historical.
#
# NOT ported from the script: the host `chat` harness (a gcc link, not a kernel
# artifact) and the scripts/asm_audit.py instruction-selection pass, which wants
# the whole object set at once. build_gfx950.sh remains the way to get those.
option(PLOW_GFX950_HSACO "Emit the gfx950 .hsaco code objects the AMD path loads" OFF)
# The variant axes. Unlike build_gfx950.sh (where each is an opt-in env var, so
# the common case builds the bf16 pair only), these default ON: the point of the
# cmake path is that ONE configure emits every object, so a packet cannot reach
# for a variant the build quietly skipped.
option(PLOW_HSACO_GQ "Also emit the global-queue (_gq) twins" ON)
option(PLOW_HSACO_FP8 "Also emit the fp8 w8a16 decode + w8a8 prefill objects" ON)
# DECODE + PREFILL + the class-4 flash twin, not just decode — the description said "decode
# object" long after the other two rows landed, which is the same doc-vs-table drift the block
# below exists to prevent. What is still NOT composed here is MLA x fp8-KV: every MLA row pairs
# with fp8(weight)/moe/a4w4/k3 and none with this axis, because there is no `FlashMlaPrefillFp8`
# to put in one yet. `FlashMlaDecodeFp8` will need no row of its own — the MLA DECODE arm is
# unconditional, so it already rides `interp_decode_fp8kv`.
option(PLOW_HSACO_FP8KV "Also emit the fp8 e4m3 KV-cache objects (decode + prefill + flash)" ON)
option(PLOW_HSACO_MXFP4 "Also emit the MX-FP4 (e2m1 + E8M0) decode object" ON)
option(PLOW_HSACO_MLA "Also emit the MLA prefill object (Kimi/DeepSeek/GLM)" ON)
# WAS THE ONE AXIS THAT DEFAULTED OFF. It now follows the "one configure emits every object" rule
# with the rest, because the argument for the exception was WRONG — not out of date, wrong when it
# was written. It read: "defaulting this ON would put seven unreachable arms in the instruction
# stream of every object those models DO load", citing the +32% decode regression that the mere
# PRESENCE of the GF=8 flash arm cost (runtime/amd/op_attention.h:1282).
#
# This option does not do that and never did. Every `PLOW_HSACO_*` here is `list(APPEND _hs_rows)`
# — it adds OBJECTS, it does not add defines to the rows already in the list. `interp_decode` and
# `interp_prefill` carry no `-DPLOW_K3` at any setting of this flag, so a Gemma-4, Qwen or GLM-5.2
# object is BYTE-IDENTICAL either way. The op_attention precedent is about an arm entering a
# SHARED object; the K3 arms only ever enter `interp_*_k3`, which only a K3 packet loads.
#
# THE MEASUREMENT THE ROWS BELOW SAY THIS AXIS OWED, taken on ROCm 7.2.4/clang-22, gfx950.
# `interp_prefill_k3_moe*` are the rows this branch adds for the K3 MoE prefill:
#
#     object                        bytes    VGPR  occ  spill
#     interp_decode                287,328    248   2     0
#     interp_decode_k3             330,008    248   2     0     <- +14.9% size, +0 registers
#     interp_prefill               216,752    256   2     2
#     interp_prefill_mla           278,000    256   2     2
#     interp_prefill_k3            320,168    256   2     2
#     interp_prefill_k3_moe        385,032    256   2     2
#     interp_prefill_k3_moe_a4w4   524,296    256   2     6
#
# The nine arms cost ZERO registers and zero occupancy — decode holds 248/256 at 0 spill with and
# without them — so the register-cliff half of the question is settled. The size half is real
# (+14.9% on decode) and is exactly why these stay SEPARATE OBJECTS rather than becoming defines
# on the rows above. Cost of the default: ~31 s of build, doubled by the `_gq` twins, and ~3 MB.
option(PLOW_HSACO_K3 "Also emit the Kimi-K3 / KDA objects (decode + prefill)" ON)
option(PLOW_HSACO_PACKED_PREFILL_CONSUMERS
       "Emit separate default-off operator-family objects that consume packed prefill metadata" OFF)
option(PLOW_HSACO_KDA_CHUNK "Include the opt-in BT64 chunk-KDA prefill arms" OFF)
option(PLOW_HSACO_KDA_INTRA_CACHED
       "Build the standalone cached BT64/D128 KDA-intra segment" OFF)
option(PLOW_HSACO_KDA_INTRA_WAVE_ITEMS
       "Also build the packet-paired wave-item BT64/D128 KDA-intra segment" OFF)
option(PLOW_HSACO_ATTN_RES_F32MIX
       "Also build the packet-paired f32-mix AttnRes prefill object (PLOW_ATTNRES_F32MIX=1 packets)" OFF)
option(PLOW_HSACO_KDA_KEY_FACTOR
       "Build the standalone exact BT64/D128 KDA Wu/carry key-factor pair" OFF)
option(PLOW_HSACO_KDA_CARRY_REGSTATE
       "Also build the packet-paired register-resident BT64/D128 KDA carry segment" OFF)
option(PLOW_HSACO_KDA_WU_LEAN
       "Also build the packet-paired lean four-wave BT64/D128 KDA Wu segment" OFF)
option(PLOW_HSACO_KDA_CARRY_KEYFEED
       "Also build the packet-paired key-fed lean Wu + register-state carry pair" OFF)
option(PLOW_HSACO_XR_ATTNRES
       "Build the standalone two-shot XReduce+AttnRes segment object" OFF)
option(PLOW_HSACO_MOE_STAGE2_LEAN
       "Emit the standalone gfx950 MXFP4 grouped-MoE stage-2 object" ON)
option(PLOW_HSACO_MOE_STAGE1_LEAN
       "Emit the standalone gfx950 MXFP4 grouped-MoE stage-1 BK256 object" ON)
option(PLOW_HSACO_MOE_COMBINE_LEAN
       "Emit the standalone gfx950 fixed-order f32-part MoE combine object" ON)
option(PLOW_HSACO_MOE_PREFILL_EP
       "Emit the default-off gfx950 replicated-input expert-parallel boundary objects" OFF)
option(PLOW_HSACO_MOE_DECODE_GROUPED
       "Emit the default-off gfx950 grouped MXFP4 decode GLU+DOWN object" OFF)
option(PLOW_HSACO_MLA_MATERIALIZED_OPUS
       "Emit the standalone gfx950 bf16 MLA materialized hd192/v128 object" ON)
option(PLOW_K3_DECODE_MXFP4_PROJ
       "Include standalone MXFP4 projection ops in K3 decode objects" ON)
option(PLOW_K3_DECODE_GROUPED
       "Include grouped A4W4 expert ops in a K3 B=1 decode object" OFF)
option(PLOW_MXFP4_DECODE_NT
       "Use non-temporal loads for one-use decode MXFP4 projection weights" ON)
option(PLOW_MOE_PF_A4W4_WEIGHT_NT
       "Use non-temporal loads for grouped A4W4 expert weights" OFF)
option(PLOW_MOE_PF_ATOMIC
       "Fuse grouped-MoE prefill down/combine through an f32 atomic accumulator" OFF)
option(PLOW_MOE_PF_DET
       "Fuse grouped-MoE prefill down/combine through a deterministic f64 accumulator" OFF)
if(PLOW_MOE_PF_ATOMIC AND PLOW_MOE_PF_DET)
    message(FATAL_ERROR "PLOW_MOE_PF_ATOMIC and PLOW_MOE_PF_DET are mutually exclusive")
endif()
option(PLOW_K3_DECODE_TILE_BINSEARCH
       "Use binary expert-tile lookup in batched K3 decode" ON)
option(PLOW_K3_DECODE_ALIGN_PAR_PREFIX
       "Use a workgroup-parallel expert prefix in batched K3 decode" ON)
option(PLOW_K3_DECODE_ROUTER_LOCAL
       "Cache each lane's router keys across K3 top-k reductions" ON)
option(PLOW_K3_DECODE_XR_AGG
       "Aggregate batched K3 decode two-shot all-gather signals per rank" ON)
option(PLOW_XR_AGG
       "Aggregate prefill two-shot all-gather signals per rank" ON)
option(PLOW_XR_WAVE_RS
       "Use experimental TP8 wave-per-peer prefill reduce-scatter on gfx950" OFF)
option(PLOW_XR_TRACE_PHASES
       "Record diagnostic XReduceTwoShot internal phases in packet traces" OFF)
option(PLOW_XR_TAGGED
       "Decode one-shot XReduce spins on tagged data words instead of the xctr gate (TP8 gate 2026-09-04: -2.12 ms/token, exact)" ON)
option(PLOW_XR_COMBINE_FOLD
       "Decode tagged XReduce computes the K3 latent MoeCombine while publishing (L4, packet i7/t1; needs PLOW_XR_TAGGED)" OFF)
option(PLOW_KDA_FB_FOLD
       "Decode KdaStateStepG computes the K3 f_b forget-gate projection in its prologue (L3, packet flags bit2/t4/j1)" OFF)
option(PLOW_KDA_DECODE_FUSED_ARM
       "Decode KdaStateStepG runs the K3 Conv3+StepG+GatedNorm chain as one dataflow-gated packet (L7, packet flags bit3/t7 descriptor)" OFF)
option(PLOW_GEMV_PREFETCH
       "Decode interpreter issues a claimed Gemv slice's weight rows to L2 before polling its gate (L8, loads only)" OFF)
option(PLOW_KDA_PF_STATE_RESIDENT
       "Keep K3 TP8 prefill KDA state in registers across serial tokens" OFF)
option(PLOW_K3_KDA_CONV_STEP_DB
       "Fuse K3 B1 Conv3 into StateStepG with ping-pong convolution windows" OFF)
option(PLOW_MLA_PF_SV
       "Use the V2 MLA-prefill LDS swizzle and fragment staging" ON)
set(PLOW_HSACO_ARCH "gfx950" CACHE STRING "offload arch for the served code objects")
set(_PLOW_MLA_PF_TR16_DEFAULT OFF)
if(PLOW_HSACO_ARCH STREQUAL "gfx950")
    set(_PLOW_MLA_PF_TR16_DEFAULT ON)
endif()
option(PLOW_MLA_PF_TR16
       "Use gfx950 transpose LDS reads in the V2 MLA-prefill PV stage"
       ${_PLOW_MLA_PF_TR16_DEFAULT})
set(_PLOW_XR_RS_U_DEFAULT "1")
if(PLOW_HSACO_ARCH STREQUAL "gfx950")
    set(_PLOW_XR_RS_U_DEFAULT "2")
endif()
set(PLOW_XR_RS_U "${_PLOW_XR_RS_U_DEFAULT}" CACHE STRING
    "Independent-element unroll for strict-order prefill reduce-scatter (1 or 2)")
if(NOT PLOW_XR_RS_U MATCHES "^(1|2)$")
    message(FATAL_ERROR "PLOW_XR_RS_U must be 1 or 2")
endif()
# Prefill collective data-movement schedule (op_collective.h PLOW_XR_SCHED_AITER): `off` keeps
# the shipping loops; `aiter` moves the reduce-scatter and all-gather bytes as AITER's gfx950
# two-stage kernel does (16-byte packs, eight peers in flight, wave-per-peer gather) under the
# same strict rank order. Prefill objects only; every other object is untouched. The 16-byte
# form wants 40-56 collective workgroups, not 256: pair it with a packet emitted under
# `PLOW_XR_CUS=48` (op_collective.h has the sweep).
set(PLOW_XR_SCHED "off" CACHE STRING "Prefill collective data schedule: off or aiter (pair with PLOW_XR_CUS=48)")
if(NOT PLOW_XR_SCHED MATCHES "^(off|aiter)$")
    message(FATAL_ERROR "PLOW_XR_SCHED must be off or aiter")
endif()

set(PLOW_HSACO_HIPCC "/opt/rocm/bin/hipcc" CACHE FILEPATH "hipcc used for the served code objects")
# Discovered from the INSTALLED ROCm rather than pinned: this path was pinned to
# 7.0.2 once and the build died on the first box that had 7.2.4.
set(PLOW_HSACO_BUNDLER "/opt/rocm/lib/llvm/bin/clang-offload-bundler"
    CACHE FILEPATH "clang-offload-bundler that unbundles the code object")
set(PLOW_HSACO_DIR "${CMAKE_BINARY_DIR}/hsaco" CACHE PATH "output directory for the code objects")
# Raising this starves parallelism (measured 6-8x slower); it is a knob, not a tuning target.
set(PLOW_GQ_BATCH "1" CACHE STRING "global-queue claim batch")
# DECODE BATCH BUCKET. Must match the PLOW_DECODE_BATCH devgen emitted the program with:
# devgen sizes the decode program, the KV cache and the argmax for B sequences, and this
# sizes the GEMV that has to produce B logits ROWS. Left unset the kernels compiled at
# op_gemm.h's PLOW_GEMV_MM default of 1 and wrote row 0 only, so every sequence but the
# first sampled token 0 off an all-zero logits row -- with a correct B-wide program around
# it. See scripts/build_gfx950.sh for the full note.
set(PLOW_DECODE_BATCH "1" CACHE STRING "decode batch bucket")
set(PLOW_GEMV_MM "" CACHE STRING "decode GEMV rows per walk pass (empty = derived)")
option(PLOW_GEMV_WALK "Walk a <=16-row GEMV object across wider decode batches" OFF)
set(_plow_decode_tiers_default OFF)
if(PLOW_HSACO_ARCH STREQUAL "gfx942")
    set(_plow_decode_tiers_default ON)
endif()
option(PLOW_HSACO_DECODE_TIERS "Build matching narrow decode interpreter objects"
       ${_plow_decode_tiers_default})
set(_plow_l2_default OFF)
set(_plow_gate_hier_default OFF)
if(PLOW_HSACO_ARCH STREQUAL "gfx942" OR PLOW_HSACO_ARCH STREQUAL "gfx950")
    set(_plow_l2_default ON)
endif()
if(PLOW_HSACO_ARCH STREQUAL "gfx950")
    set(_plow_gate_hier_default ON)
endif()
option(PLOW_GATE_HIER
       "Use hierarchical cache-maintenance gates in gfx950 decode GQ objects"
       ${_plow_gate_hier_default})
option(PLOW_L2_PLACE_DISPATCH "Compile support for L2-domain placed packets"
       ${_plow_l2_default})
option(PLOW_MLA_PF_V2_ARM "Compile the four-wave MLA prefill V2 arm" OFF)
set(PLOW_HSACO_EXTRA_DEFINES "" CACHE STRING "extra raw hipcc flags appended to every code object")
set(PLOW_HSACO_CONFIG "" CACHE FILEPATH
    "manifest-derived plow_config.h used to specialise ordinary interpreter objects")
set(_plow_decode_inventory_prune_default OFF)
if(PLOW_HSACO_CONFIG)
    set(_plow_decode_inventory_prune_default ON)
endif()
option(PLOW_HSACO_DECODE_INVENTORY_PRUNE
       "Prune ordinary interpreter arms to the generated packet inventory"
       ${_plow_decode_inventory_prune_default})
option(PLOW_HSACO_DECODE_MLA_SEGMENTS
       "Emit the paired FlashMlaDecode+MlaMergeFold decode segment object" OFF)

if(PLOW_GFX950_HSACO)
    if(PLOW_HSACO_EXTRA_DEFINES MATCHES "(^|[ \t;])-DPLOW_GATE_HIER(=|[ \t;]|$)")
        message(FATAL_ERROR
            "PLOW_GATE_HIER must use -DPLOW_GATE_HIER=ON; it cannot be a global PLOW_HSACO_EXTRA_DEFINES flag")
    endif()
    if(PLOW_GATE_HIER AND NOT PLOW_HSACO_ARCH STREQUAL "gfx950")
        message(FATAL_ERROR "PLOW_GATE_HIER is supported only for gfx950 code objects")
    endif()
    if(PLOW_GATE_HIER AND NOT PLOW_L2_PLACE_DISPATCH)
        message(FATAL_ERROR "PLOW_GATE_HIER requires PLOW_L2_PLACE_DISPATCH=ON")
    endif()
    if(PLOW_GATE_HIER AND NOT PLOW_HSACO_GQ)
        message(FATAL_ERROR "PLOW_GATE_HIER requires PLOW_HSACO_GQ=ON")
    endif()
    if(NOT PLOW_DECODE_BATCH MATCHES "^[0-9]+$")
        message(FATAL_ERROR "PLOW_DECODE_BATCH must be an integer in 1..128")
    endif()
    if(PLOW_DECODE_BATCH LESS 1 OR PLOW_DECODE_BATCH GREATER 128)
        message(FATAL_ERROR "PLOW_DECODE_BATCH must be in 1..128")
    endif()
    if(PLOW_DECODE_BATCH GREATER 16 AND NOT PLOW_GEMV_WALK)
        message(FATAL_ERROR "PLOW_DECODE_BATCH above 16 requires PLOW_GEMV_WALK=ON")
    endif()
    string(REPLACE " " ";" _hs_extra "${PLOW_HSACO_EXTRA_DEFINES}")
    if(PLOW_L2_PLACE_DISPATCH)
        list(APPEND _hs_extra -DPLOW_L2_PLACE_DISPATCH=1)
    endif()
    set(_hs_src "${CMAKE_CURRENT_SOURCE_DIR}/amd/interp.hip")
    set(_hs_tk_src "${CMAKE_CURRENT_SOURCE_DIR}/amd/test_kernels.hip")
    set(_hs_gemma4_glu_src "${CMAKE_CURRENT_SOURCE_DIR}/amd/gemma4_gemm_glu_gfx942.hip")
    set(_hs_inc -I "${CMAKE_CURRENT_SOURCE_DIR}/amd" -I "${CMAKE_CURRENT_SOURCE_DIR}/common")
    set(_hs_config_dep "")
    set(_hs_need_kda_fused ON)
    set(_hs_need_kda_intra_wave_items OFF)
    set(_hs_need_attn_res_f32mix OFF)
    set(_hs_need_kda_carry_regstate OFF)
    set(_hs_need_kda_wu_lean OFF)
    set(_hs_need_kda_carry_keyfeed OFF)
    set(_hs_need_decode_mla ${PLOW_HSACO_DECODE_MLA_SEGMENTS})
    if(PLOW_HSACO_CONFIG)
        get_filename_component(_hs_cfg_dir "${PLOW_HSACO_CONFIG}" DIRECTORY)
        get_filename_component(_hs_cfg_name "${PLOW_HSACO_CONFIG}" NAME)
        list(APPEND _hs_inc -I "${_hs_cfg_dir}")
        list(APPEND _hs_extra "-DPLOW_CONFIG=\"${_hs_cfg_name}\"")
        set(_hs_config_dep "${PLOW_HSACO_CONFIG}")
        file(STRINGS "${PLOW_HSACO_CONFIG}" _hs_kda_fused_presence
             REGEX "^#define PLOW_PACKET_HAS_KDA_DECODE_FUSED 1$")
        if(NOT _hs_kda_fused_presence)
            set(_hs_need_kda_fused OFF)
        endif()
        file(STRINGS "${PLOW_HSACO_CONFIG}" _hs_kda_qpre_presence
             REGEX "^#define PLOW_KDA_CHUNK_QPRE 1$")
        if(_hs_kda_qpre_presence)
            list(APPEND _hs_extra -DPLOW_KDA_CHUNK_QPRE=1)
        endif()
        file(STRINGS "${PLOW_HSACO_CONFIG}" _hs_decode_mla_presence
             REGEX "^#define PLOW_PACKET_HAS_DECODE_MLA_SEGMENTS 1$")
        if(_hs_decode_mla_presence)
            set(_hs_need_decode_mla ON)
        endif()
        file(STRINGS "${PLOW_HSACO_CONFIG}" _hs_kda_intra_wave_items_presence
             REGEX "^#define PLOW_PACKET_REQUIRES_KDA_INTRA_WAVE_ITEMS 1$")
        if(_hs_kda_intra_wave_items_presence)
            set(_hs_need_kda_intra_wave_items ON)
        endif()
        file(STRINGS "${PLOW_HSACO_CONFIG}" _hs_attn_res_f32mix_presence
             REGEX "^#define PLOW_PACKET_REQUIRES_ATTN_RES_F32MIX 1$")
        if(_hs_attn_res_f32mix_presence)
            set(_hs_need_attn_res_f32mix ON)
        endif()
        # Opt-in lean MoE body variants (PLOW_MOE_STAGE1_BODY / PLOW_MOE_STAGE2_BODY at emit).
        file(STRINGS "${PLOW_HSACO_CONFIG}" _hs_moe1_body_presence
             REGEX "^#define PLOW_OBJECT_MOE_STAGE1_BODY 1$")
        if(_hs_moe1_body_presence)
            set(_hs_moe1_body_defs -DPLOW_MOE1_BODY=1)
            set(_hs_moe1_maxreg 256)
        endif()
        file(STRINGS "${PLOW_HSACO_CONFIG}" _hs_moe2_body_presence
             REGEX "^#define PLOW_OBJECT_MOE_STAGE2_BODY 1$")
        if(_hs_moe2_body_presence)
            set(_hs_moe2_body_defs -DPLOW_MOE2_BODY=1)
        endif()
    endif()
    if(NOT DEFINED _hs_moe1_maxreg)
        set(_hs_moe1_maxreg 192)
    endif()
    if(PLOW_HSACO_ATTN_RES_F32MIX AND NOT PLOW_HSACO_CONFIG)
        message(FATAL_ERROR
            "PLOW_HSACO_ATTN_RES_F32MIX requires PLOW_HSACO_CONFIG for packet pairing")
    endif()
    if(_hs_need_attn_res_f32mix AND NOT PLOW_HSACO_ARCH STREQUAL "gfx950")
        message(FATAL_ERROR
            "manifest-required f32-mix AttnRes object is supported only on gfx950")
    endif()
    if(PLOW_HSACO_CONFIG)
        file(STRINGS "${PLOW_HSACO_CONFIG}" _hs_kda_carry_regstate_presence
             REGEX "^#define PLOW_PACKET_REQUIRES_KDA_CARRY_REGSTATE 1$")
        if(_hs_kda_carry_regstate_presence)
            set(_hs_need_kda_carry_regstate ON)
        endif()
        file(STRINGS "${PLOW_HSACO_CONFIG}" _hs_kda_wu_lean_presence
             REGEX "^#define PLOW_PACKET_REQUIRES_KDA_WU_LEAN 1$")
        if(_hs_kda_wu_lean_presence)
            set(_hs_need_kda_wu_lean ON)
        endif()
        file(STRINGS "${PLOW_HSACO_CONFIG}" _hs_kda_carry_keyfeed_presence
             REGEX "^#define PLOW_PACKET_REQUIRES_KDA_CARRY_KEYFEED 1$")
        if(_hs_kda_carry_keyfeed_presence)
            set(_hs_need_kda_carry_keyfeed ON)
        endif()
    endif()
    if((PLOW_HSACO_KDA_WU_LEAN OR PLOW_HSACO_KDA_CARRY_KEYFEED) AND NOT PLOW_HSACO_CONFIG)
        message(FATAL_ERROR
            "PLOW_HSACO_KDA_WU_LEAN / PLOW_HSACO_KDA_CARRY_KEYFEED require PLOW_HSACO_CONFIG for packet pairing")
    endif()
    if((_hs_need_kda_wu_lean OR _hs_need_kda_carry_keyfeed) AND NOT PLOW_HSACO_ARCH STREQUAL "gfx950")
        message(FATAL_ERROR
            "manifest-required lean KDA Wu / keyfeed objects are supported only on gfx950")
    endif()
    if(PLOW_HSACO_DECODE_INVENTORY_PRUNE AND NOT PLOW_HSACO_CONFIG)
        message(FATAL_ERROR
            "PLOW_HSACO_DECODE_INVENTORY_PRUNE requires PLOW_HSACO_CONFIG")
    endif()
    if(PLOW_HSACO_KDA_INTRA_WAVE_ITEMS AND NOT PLOW_HSACO_CONFIG)
        message(FATAL_ERROR
            "PLOW_HSACO_KDA_INTRA_WAVE_ITEMS requires PLOW_HSACO_CONFIG for packet pairing")
    endif()
    if(_hs_need_kda_intra_wave_items AND NOT PLOW_HSACO_ARCH STREQUAL "gfx950")
        message(FATAL_ERROR
            "manifest-required KDA intra wave-item object is supported only on gfx950")
    endif()
    if(PLOW_HSACO_KDA_CARRY_REGSTATE AND NOT PLOW_HSACO_CONFIG)
        message(FATAL_ERROR
            "PLOW_HSACO_KDA_CARRY_REGSTATE requires PLOW_HSACO_CONFIG for packet pairing")
    endif()
    if(_hs_need_kda_carry_regstate AND NOT PLOW_HSACO_ARCH STREQUAL "gfx950")
        message(FATAL_ERROR
            "manifest-required KDA carry regstate object is supported only on gfx950")
    endif()
    if(_hs_need_decode_mla AND
       (NOT PLOW_HSACO_DECODE_INVENTORY_PRUNE OR NOT PLOW_HSACO_CONFIG))
        message(FATAL_ERROR
            "manifest-required decode MLA segments need packet-paired inventory pruning")
    endif()
    if(_hs_need_decode_mla AND NOT PLOW_HSACO_ARCH STREQUAL "gfx950")
        message(FATAL_ERROR "decode MLA segment objects are supported only on gfx950")
    endif()
    set(_hs_run "${CMAKE_CURRENT_SOURCE_DIR}/cmake/hipcc_hsaco.sh")
    # The op bodies live entirely in headers, so without these a kernel edit
    # leaves every .elf stale — the exact failure every guard in
    # build_gfx950.sh was written to prevent.
    file(GLOB _hs_hdrs "${CMAKE_CURRENT_SOURCE_DIR}/amd/*.h"
                       "${CMAKE_CURRENT_SOURCE_DIR}/common/*.h")

    # THE AXES. No row below spells out a define set; every row is axes only.
    set(_hs_ax_none "")
    set(_hs_ax_prefill -DPLOW_BUCKET_DECODE=0)
    if(PLOW_HSACO_DECODE_INVENTORY_PRUNE)
        list(APPEND _hs_ax_prefill -DPLOW_DECODE_INVENTORY_PRUNE=1)
    endif()
    # The same bit-exact aggregation is profitable on both CDNA3 and CDNA4. Exact K3
    # TP8 gfx950 shapes: 15.107 -> 9.032 us (T512), 19.007 -> 12.931 us (T1024).
    if(PLOW_XR_AGG AND (PLOW_HSACO_ARCH STREQUAL "gfx942" OR
                        PLOW_HSACO_ARCH STREQUAL "gfx950"))
        list(APPEND _hs_ax_prefill -DPLOW_XR_AGG=1)
    endif()
    if(PLOW_XR_TRACE_PHASES)
        list(APPEND _hs_ax_prefill -DPLOW_XR_TRACE_PHASES=1)
    endif()
    if(PLOW_XR_RS_U STREQUAL "2")
        list(APPEND _hs_ax_prefill -DPLOW_XR_RS_U=2)
    endif()
    if(PLOW_XR_SCHED STREQUAL "aiter")
        list(APPEND _hs_ax_prefill -DPLOW_XR_SCHED_AITER=1)
    endif()
    # next_pow2(PLOW_DECODE_BATCH), clamped to PLOW_GEMV_MAXM (16). Wide gfx950 objects use
    # MM=8 with the walk: the B128 production A/B retained occupancy 2 and improved output
    # throughput 10.0% over MM=16. B1..B32 retain their existing derived width.
    # One instantiation with a
    # runtime M and an `m < M` predicate serves every M <= MM, so the bucket is a ceiling, not
    # an exact width. Do NOT make this a runtime ladder -- that was built, measured at 276
    # registers, and removed (op_gemm.h:2163). Measured cost, ROCm 7.2.4/gfx950 decode object:
    # MM=1 248/occ2/spill 0, MM=2 248/occ2/spill 0, MM=4 252/occ2/spill 0, MM=8 256/occ2/spill 19.
    set(_hs_gvmm 1)
    while(_hs_gvmm LESS PLOW_DECODE_BATCH AND _hs_gvmm LESS 16)
        math(EXPR _hs_gvmm "${_hs_gvmm} * 2")
    endwhile()
    if(PLOW_HSACO_ARCH STREQUAL "gfx950" AND PLOW_DECODE_BATCH GREATER 32 AND _hs_gvmm GREATER 8)
        set(_hs_gvmm 8)
    endif()
    if(NOT PLOW_GEMV_MM STREQUAL "")
        if(NOT PLOW_GEMV_MM MATCHES "^[0-9]+$")
            message(FATAL_ERROR "PLOW_GEMV_MM must be an integer in 1..16")
        endif()
        if(PLOW_GEMV_MM LESS 1 OR PLOW_GEMV_MM GREATER 16)
            message(FATAL_ERROR "PLOW_GEMV_MM must be in 1..16")
        endif()
        if(PLOW_GEMV_MM LESS _hs_gvmm AND NOT PLOW_GEMV_WALK)
            message(FATAL_ERROR "PLOW_GEMV_MM below the derived decode width requires PLOW_GEMV_WALK=ON")
        endif()
        set(_hs_gvmm ${PLOW_GEMV_MM})
    endif()
    set(_hs_ax_decode -DPLOW_BUCKET_DECODE=1 -DPLOW_GEMV_MM=${_hs_gvmm})
    if(PLOW_HSACO_DECODE_INVENTORY_PRUNE)
        list(APPEND _hs_ax_decode -DPLOW_DECODE_INVENTORY_PRUNE=1)
    endif()
    if(PLOW_XR_TRACE_PHASES)
        list(APPEND _hs_ax_decode -DPLOW_XR_TRACE_PHASES=1)
    endif()
    if(PLOW_XR_TAGGED)
        list(APPEND _hs_ax_decode -DPLOW_XR_TAGGED=1)
    endif()
    if(PLOW_XR_COMBINE_FOLD)
        list(APPEND _hs_ax_decode -DPLOW_XR_COMBINE_FOLD=1)
    endif()
    if(PLOW_KDA_FB_FOLD)
        list(APPEND _hs_ax_decode -DPLOW_KDA_FB_FOLD=1)
    endif()
    if(PLOW_KDA_DECODE_FUSED_ARM)
        list(APPEND _hs_ax_decode -DPLOW_KDA_DECODE_FUSED_ARM=1)
    endif()
    if(PLOW_GEMV_PREFETCH)
        list(APPEND _hs_ax_decode -DPLOW_GEMV_PREFETCH=1)
    endif()
    set(_hs_ax_decode_mla ${_hs_ax_decode} -DPLOW_BUCKET_DECODE_MLA=1)
    if(PLOW_GEMV_WALK)
        list(APPEND _hs_ax_decode -DPLOW_GEMV_WALK=1)
    endif()
    # 4 waves => 1 wave/SIMD => a 512-reg budget, and ITS spill is intentional
    # (the Q-hoist spills Q to scratch, cheaper than the L2 re-read it replaces).
    set(_hs_ax_flash -DPLOW_BUCKET_DECODE=0 -DPLOW_BUCKET_FLASH -DPLOW_WG_WAVES=4
                     -DFA_DC=256 -DFA_DBUF=1)
    if(PLOW_HSACO_ARCH STREQUAL "gfx942" OR PLOW_HSACO_ARCH STREQUAL "gfx950"
       OR PLOW_MLA_PF_V2_ARM)
        list(APPEND _hs_ax_flash -DPLOW_MLA_PF_V2_ARM=1)
    endif()
    if(PLOW_HSACO_ARCH STREQUAL "gfx942")
        list(APPEND _hs_ax_flash -DPLOW_L2_PLACE_DISPATCH=1)
        if(PLOW_MLA_PF_SV)
            list(APPEND _hs_ax_flash -DPLOW_MLA_PF_SV=1)
        endif()
    endif()
    set(_hs_ax_gq -DPLOW_GLOBAL_QUEUE=1 -DPLOW_GQ_BATCH=${PLOW_GQ_BATCH})
    set(_hs_ax_gate_hier -DPLOW_GATE_HIER=1)
    # PRECISION AXES, ONE PER INDEPENDENT CHOICE. They were not independent: _hs_ax_fp8kv used
    # to expand to `-DPLOW_FP8=1 -DPLOW_FP8_KV=1`, so the KV-encoding axis silently dragged the
    # WEIGHT-encoding axis with it and a bf16-weight/fp8-KV packet — a combination the NVIDIA
    # side has always been able to build (PLOW_FP8_KV is independent of PLOW_NV_W8A8 there) —
    # had no gfx950 object at all. It would have been handed interp_decode_fp8kv, whose fp8
    # arms REPLACED the bf16 GEMV_GLU/GEMV_QKV it needs. Now the axes compose instead.
    set(_hs_ax_fp8 -DPLOW_FP8=1)          # WEIGHT encoding: fp8 e4m3 (prefill w8a8, decode w8a16)
    set(_hs_ax_fp8kv -DPLOW_FP8_KV=1)     # KV encoding: fp8 e4m3 cache + per-row scales
    if(PLOW_HSACO_ARCH STREQUAL "gfx942")
        set(_hs_ax_fp8kv_k3_flash ${_hs_ax_fp8kv} -DPLOW_K3=1)
    else()
        set(_hs_ax_fp8kv_k3_flash ${_hs_ax_fp8kv})
    endif()
    set(_hs_ax_fp8_fp8kv ${_hs_ax_fp8} ${_hs_ax_fp8kv})   # both, the shipped fp8-KV profile
    set(_hs_ax_mxfp4 -DPLOW_MXFP4=1)      # WEIGHT encoding: MXFP4 e2m1+E8M0 (w4a16 projections)
    if(NOT PLOW_MXFP4_DECODE_NT)
        list(APPEND _hs_ax_mxfp4 -DPLOW_MXFP4_DEC_NT=0)
    endif()
    set(_hs_ax_mla -DPLOW_MLA_PREFILL=1)
    set(_hs_ax_moe_pf_accum "")
    if(PLOW_MOE_PF_ATOMIC)
        set(_hs_ax_moe_pf_accum -DPLOW_MOE_PF_ATOMIC=1)
    elseif(PLOW_MOE_PF_DET)
        set(_hs_ax_moe_pf_accum -DPLOW_MOE_PF_DET=1)
    endif()
    # Composed, not spelled out: an all-fp8 Kimi K2.7 / GLM-5.2 / DeepSeek prefill
    # needs the MLA attention arms AND the w8a8 GEMM arms in the same object, and a
    # showcase run must be all-fp8 or all-bf16 — never one bucket of each.
    set(_hs_ax_mla_fp8 ${_hs_ax_mla} ${_hs_ax_fp8})
    # The FFN half of an MLA-family prefill. An MLA prefill object with no MoE arm is
    # attention-complete and FFN-incomplete — the expert packets fall through to `default:`
    # and write nothing — so these are the rows that actually make a Kimi/GLM/DeepSeek
    # prompt runnable. Measured: the grouped-expert GEMM costs occ NOTHING (see the rows).
    set(_hs_ax_mla_moe
        ${_hs_ax_mla} -DPLOW_MOE_PREFILL=1 ${_hs_ax_moe_pf_accum})
    set(_hs_ax_mla_moe_fp8
        ${_hs_ax_mla_fp8} -DPLOW_MOE_PREFILL=1 ${_hs_ax_moe_pf_accum})
    # A4W4: MXFP4 on BOTH operands through the matrix core, the encoding ATOM runs. Compile-time
    # like every other precision axis -- a runtime encoding switch would make the register
    # allocator budget for the worst body and then every body spills (interp.hip states the trap).
    set(_hs_ax_a4w4_weight "")
    if(PLOW_MOE_PF_A4W4_WEIGHT_NT)
        set(_hs_ax_a4w4_weight -DPLOW_MOE_PF_A4W4_WEIGHT_NT=1)
    endif()
    set(_hs_ax_mla_moe_a4w4
        ${_hs_ax_mla_moe} -DPLOW_MOE_PF_A4W4=1 ${_hs_ax_a4w4_weight})
    # THE ALL-MXFP4 MLA PREFILL OBJECT. A Kimi/GLM/DeepSeek all-fp4 packet needs the MXFP4
    # PROJECTIONS (GemmMxfp4, op 93 — gated by PLOW_MXFP4) and the A4W4 grouped EXPERTS (ops
    # 85/86) in the SAME object; they were previously on separate rows, so no single object
    # could run the packet even though every arm existed.
    set(_hs_ax_mla_moe_a4w4_full ${_hs_ax_mla_moe_a4w4} -DPLOW_MXFP4=1)
    # KIMI-K3 / KDA. One axis, both buckets: a K3 layer runs the same graph at T=1 and T>1, and an
    # AttnRes present only in decode would make prefill and decode compute different models. The
    # MLA prefill axis comes with it because K3's full-attention layers are MLA.
    # GV_UNROLL=14 on the K3 rows ONLY. The global default is 11 because that is `nchunk` for
    # Gemma-31B's K=5376; K3's dominant decode GEMV is K=7168, whose nchunk is exactly 14, so 11
    # issues two groups with 8 dead slots and starves the in-flight-work the op_gemm.h sweep names
    # as the sub-ceiling cause. MEASURED on the real TP8 asset, ctx 8000, interleaved repeats:
    # 39.543 ms/token at 11 vs 39.120 at 14 (-0.42 ms, -1.07%), within-arm spread 0.03 ms. SWEPT, so
    # 14 is a measured optimum and not a guess from nchunk: UN 7 -> 39.334, 11 -> 39.543,
    # 14 -> 39.135, 16 -> 39.256 ms/token. The minimum sits exactly at nchunk, which is what the
    # in-flight-work explanation predicts, and every arm reads VGPR=248 / occ=2 / spill=0. Bit-exact
    # (unroll changes only how many loads issue before they are consumed, never the accumulation
    # order) and register-free: interp_decode_fp8kv_k3 stays VGPR=248 / occ=2 / spill=0, because
    # REPLACING the unroll does not grow the register union the way adding a second arm does.
    set(_hs_ax_k3 -DPLOW_K3=1 -DGV_UNROLL=14)
    set(_hs_ax_mla_k3 ${_hs_ax_mla} -DPLOW_K3=1)
    if(PLOW_HSACO_KDA_CHUNK)
        list(APPEND _hs_ax_mla_k3 -DPLOW_KDA_CHUNK=1)
    endif()
    # K3's optional compressed-latent KV uses the same model arms with the fp8-KV swap. These are
    # separate objects: PLOW_FP8_KV removes the bf16 FlashMLA arm, so composing it into the plain
    # K3 row would make bf16 packets silently miss their dispatch case.
    set(_hs_ax_k3_fp8kv ${_hs_ax_k3} ${_hs_ax_fp8kv})
    set(_hs_ax_mla_k3_fp8kv ${_hs_ax_mla_k3} ${_hs_ax_fp8kv})
    # A BATCHED DECODE OBJECT ALSO NEEDS THE GROUPED EXPERT ARMS. At PLOW_DECODE_BATCH > 1 the
    # decode program carries B independent sequences, and devgen emits the SAME grouped chain a
    # prefill bucket uses (ops 83-87) — correctly, because MoE has no cross-row state and grouping
    # by expert is what makes an expert's weights cross HBM once for every row that chose it,
    # which is the entire memory-bound win of batching.
    #
    # Those five packets are behind PLOW_MOE_PREFILL. Without it they fall through the dispatch
    # `default:` and write NOTHING — silently, on all 92 MoE layers, leaving output that is finite
    # and plausible and wrong. This is the same trap the comment below spells out for
    # `interp_prefill_k3`, one object over.
    #
    # Gated on the batch so a B=1 object is byte-identical: at one row grouping buys nothing, and
    # adding arms grows the register union (interp_decode_fp8kv_k3 is VGPR=248 / occ=2 / spill=0
    # and that headroom is not spare).
    set(_hs_ax_k3_dec ${_hs_ax_k3})
    set(_hs_ax_k3_dec_fp8kv ${_hs_ax_k3_fp8kv})
    if(PLOW_K3_KDA_CONV_STEP_DB)
        list(APPEND _hs_ax_k3_dec -DPLOW_KDA_CONV_STEP_DB=1)
        list(APPEND _hs_ax_k3_dec_fp8kv -DPLOW_KDA_CONV_STEP_DB=1)
    endif()
    if(PLOW_DECODE_BATCH GREATER 1 OR PLOW_K3_DECODE_GROUPED)
        set(_hs_ax_k3_tile_search "")
        if(PLOW_K3_DECODE_TILE_BINSEARCH)
            set(_hs_ax_k3_tile_search -DPLOW_MOE_TILE_BINSEARCH=1)
        endif()
        set(_hs_ax_k3_align_prefix "")
        if(PLOW_K3_DECODE_ALIGN_PAR_PREFIX)
            set(_hs_ax_k3_align_prefix -DPLOW_MOE_ALIGN_PAR_PREFIX=1)
        endif()
        set(_hs_ax_k3_router_local "")
        if(PLOW_K3_DECODE_ROUTER_LOCAL)
            set(_hs_ax_k3_router_local -DPLOW_MOE_ROUTER_SELECT_LOCAL=1)
        endif()
        set(_hs_ax_k3_decode_xr_agg "")
        if(PLOW_K3_DECODE_XR_AGG)
            set(_hs_ax_k3_decode_xr_agg -DPLOW_XR_AGG=1)
        endif()
        set(_hs_ax_k3_dec_mxfp4 "")
        if(PLOW_K3_DECODE_MXFP4_PROJ)
            set(_hs_ax_k3_dec_mxfp4 ${_hs_ax_mxfp4})
        endif()
        set(_hs_ax_k3_dec ${_hs_ax_k3_dec} -DPLOW_MOE_PREFILL=1 -DPLOW_MOE_PF_A4W4=1
            ${_hs_ax_moe_pf_accum} ${_hs_ax_a4w4_weight} ${_hs_ax_k3_tile_search}
            ${_hs_ax_k3_align_prefix}
            ${_hs_ax_k3_router_local} ${_hs_ax_k3_decode_xr_agg} ${_hs_ax_k3_dec_mxfp4})
        set(_hs_ax_k3_dec_fp8kv
            ${_hs_ax_k3_dec_fp8kv} -DPLOW_MOE_PREFILL=1 -DPLOW_MOE_PF_A4W4=1
            ${_hs_ax_moe_pf_accum} ${_hs_ax_a4w4_weight} ${_hs_ax_k3_tile_search}
            ${_hs_ax_k3_align_prefix}
            ${_hs_ax_k3_router_local} ${_hs_ax_k3_decode_xr_agg} ${_hs_ax_k3_dec_mxfp4})
    endif()
    # ...and the FFN half. A K3 prefill bucket runs the GROUPED expert chain (ops 83-87), not the
    # per-slot decode ops: at T rows an expert's weights cross HBM once for every token that chose
    # it. Without PLOW_MOE_PREFILL those five packets fall through the dispatch `default:` and
    # write NOTHING, which on this interpreter is silent. So `interp_prefill_k3` above is an
    # ATTENTION-ONLY object and a whole-layer K3 prompt needs one of these two.
    set(_hs_ax_k3_moe
        ${_hs_ax_mla_k3} -DPLOW_MOE_PREFILL=1 ${_hs_ax_moe_pf_accum})
    set(_hs_ax_k3_moe_fp8kv
        ${_hs_ax_mla_k3_fp8kv} -DPLOW_MOE_PREFILL=1 ${_hs_ax_moe_pf_accum})
    set(_hs_ax_k3_pf_state "")
    if(PLOW_KDA_PF_STATE_RESIDENT)
        set(_hs_ax_k3_pf_state -DPLOW_KDA_PF_STATE_RESIDENT=1)
    endif()
    # THE ROW A K3 PACKET ACTUALLY LOADS. K3 ships MXFP4 experts, and `enc = PLOW_MOE_ENC_MXFP4`
    # on ops 85/86 selects the A4W4 body — which lives behind PLOW_MOE_PF_A4W4. Without it the arm
    # takes `moe_pf_refuse` (loud, by design) rather than computing anything. PLOW_MXFP4 rides
    # along for the same reason `_mla_moe_a4w4_full` carries it: an all-fp4 packet needs the fp4
    # PROJECTIONS (op 93) in the same object as the fp4 experts, and they were on separate rows.
    set(_hs_ax_k3_moe_a4w4
        ${_hs_ax_k3_moe} -DPLOW_MOE_PF_A4W4=1 ${_hs_ax_a4w4_weight}
        ${_hs_ax_k3_pf_state} -DPLOW_MXFP4=1)
    set(_hs_ax_packed_mla_norm
        ${_hs_ax_prefill} ${_hs_ax_mla} -DPLOW_BUCKET_PACKED_MLA_NORM=1
        -DPLOW_PACKED_PREFILL_MLA_NORM_CONSUMERS=1)
    set(_hs_ax_packed_mla_flash
        ${_hs_ax_flash} -DPLOW_MLA_PF_V2_ARM=1
        -DPLOW_PACKED_PREFILL_MLA_FLASH_CONSUMERS=1)
    # Raw single-request MLA-V2 route. Separate from the packed-prefill family object:
    # no descriptor loop, no model arms, and only the bf16 FlashMlaPrefill dispatch case.
    set(_hs_ax_mla_v2_sv_raw
        ${_hs_ax_flash} -DPLOW_MLA_PF_V2_ARM=1 -DPLOW_MLA_PF_SV=1
        -DPLOW_BUCKET_MLA_V2_RAW=1 -DPLOW_NO_SPILL=1
        -DPLOW_REQUIRED_MARKER=plow_mla_pf_v2_sv_raw_1)
    if(PLOW_MLA_PF_TR16)
        if(NOT PLOW_HSACO_ARCH STREQUAL "gfx950")
            message(FATAL_ERROR "PLOW_MLA_PF_TR16 requires gfx950")
        endif()
        list(APPEND _hs_ax_mla_v2_sv_raw -DPLOW_MLA_PF_TR16=1)
    endif()
    set(_hs_ax_packed_kda
        ${_hs_ax_prefill} -DPLOW_K3=1 -DPLOW_BUCKET_PACKED_KDA=1
        -DPLOW_PACKED_PREFILL_KDA_CONSUMERS=1)
    if(PLOW_HSACO_KDA_CHUNK)
        list(APPEND _hs_ax_packed_kda -DPLOW_KDA_CHUNK=1)
    endif()
    set(_hs_ax_k3_moe_a4w4_fp8kv
        ${_hs_ax_k3_moe_fp8kv} -DPLOW_MOE_PF_A4W4=1 ${_hs_ax_a4w4_weight}
        ${_hs_ax_k3_pf_state} -DPLOW_MXFP4=1)

    # Symbols carry the arch: the loader builds the kernel name from the LIVE
    # HSA agent name (exec/amd.rs symbol_name), so a gfx942 object must export
    # plow_interp*_gfx942. -DPLOW_ARCH_SUFFIX is what renames them; interp.hip
    # defaults it to gfx950, so passing it explicitly keeps the gfx950 objects
    # byte-identical. The CDNA3 codegen divergences (64 KiB LDS tile, single
    # buffering, MFMA halving) are NOT flags here: they are defaults in
    # op_gemm.h / amd_arch.h keyed on PLOW_CDNA4, exactly so a build that
    # forgets them still gets an arena that fits (see scripts/build_gfx942.sh).
    set(_hs_arch_def -DPLOW_ARCH_SUFFIX=${PLOW_HSACO_ARCH})
    set(_hs_kpf "plow_interp_${PLOW_HSACO_ARCH}")
    set(_hs_kdec "plow_interp_dec_${PLOW_HSACO_ARCH}")
    set(_hs_kfl "plow_interp_flash_${PLOW_HSACO_ARCH}")
    set(_hs_kpn "plow_interp_packed_mla_norm_${PLOW_HSACO_ARCH}")
    set(_hs_kpfm "plow_interp_packed_mla_flash_${PLOW_HSACO_ARCH}")
    set(_hs_kpk "plow_interp_packed_kda_${PLOW_HSACO_ARCH}")

    # THE TABLE: <stem> <kernel symbol> <axis-1> <axis-2> <max total regs> <min occ>.
    # The 8-wave interpreters must stay <= 256 total (2 waves/SIMD); the 4-wave
    # flash object <= 512 (1 wave/SIMD). Rows describe the STATIC object; the
    # global-queue twin is generated from the same row below, because it differs
    # only by the scheduling loop (that is what makes an A/B on it meaningful).
    set(_hs_rows
        "interp_prefill|${_hs_kpf}|_hs_ax_prefill|_hs_ax_none|256|2"
        "interp_decode|${_hs_kdec}|_hs_ax_decode|_hs_ax_none|256|2"
        "interp_flash|${_hs_kfl}|_hs_ax_flash|_hs_ax_none|512|1")
    if(PLOW_HSACO_ARCH STREQUAL "gfx942")
        set(_hs_ax_mixed -DPLOW_MIXED_STEP=1 -DPLOW_BUCKET_DECODE=0
            -DPLOW_WG_WAVES=4 -DPLOW_GEMV_MM=4 -DGM_BM=64 -DGM_BN=128
            -DFA_DC=256 -DFA_DBUF=1)
        set(_hs_ax_tokbatch -DPLOW_TOKEN_BATCH=1 -DPLOW_MIXED_STEP=1
            -DPLOW_BUCKET_DECODE=0 -DPLOW_WG_WAVES=4 -DPLOW_GEMV_MM=4
            -DGM_BM=256 -DGM_BN=128 -DFA_DC=256 -DFA_DBUF=1)
        list(APPEND _hs_rows
            "interp_mixed|plow_interp_mixed_gfx942|_hs_ax_mixed|_hs_ax_none|512|1"
            "interp_tokbatch|plow_interp_tokbatch_gfx942|_hs_ax_tokbatch|_hs_ax_none|512|1")
    endif()
    if(PLOW_HSACO_FP8)
        # MIXED-PRECISION OBJECTS, and the names do not say so. `interp_*_fp8` carries the fp8
        # arms IN ADDITION TO the bf16 ones, and the fp8 arms themselves are not one precision:
        # the prefill GEMMs are w8a8 (both operands e4m3 + QUANT_FP8) while the decode GEMVs are
        # w8a16 (bf16 activation, dequant on load). Both deliberate, neither visible in the stem.
        #
        # They used to SWAP for the bf16 arms. That dropped the one bf16 GEMM an fp8 prefill
        # program still emits — the lm_head, `pick_tile(1, vocab, hidden)`, unquantized unless
        # PLOW_FP8_HEAD=1 — so interp_prefill_fp8 had no `case PLOW_DOP_GEMM_SMALL`, the lm_head
        # hit `default:`, and every fp8 run sampled token id 0 from all-zero logits. Additive
        # costs NOTHING here: measured 2026-07-27 on ROCm 7.2.4, 256 VGPR / 0 AGPR / occ 2 /
        # spill 20 with and without the bf16 arms (the swap's register argument was measured on
        # 7.0.2/clang-20, where these objects landed at 262/occ-1).
        list(APPEND _hs_rows
            "interp_decode_fp8|${_hs_kdec}|_hs_ax_decode|_hs_ax_fp8|256|2"
            "interp_prefill_fp8|${_hs_kpf}|_hs_ax_prefill|_hs_ax_fp8|256|2")
    endif()
    if(PLOW_HSACO_FP8KV)
        # BOTH buckets. Only the decode object was ever built, so an fp8-KV run had
        # no prefill object at all: PLOW_DOP_FLASH_PREFILL_FP8 (39) is implemented
        # for hd 256 AND 512 and compiled into ZERO of the shipped objects, and the
        # fp8-weight prefill object (`_fp8`, PLOW_FP8 only) carries the BF16 flash.
        # A packet must not be able to ask for an arm the build quietly skipped —
        # that is the whole reason this table exists. Measured: 256 VGPR / occ 2.
        # `_fp8_fp8kv`, not `_fp8kv`: these are the fp8-WEIGHT + fp8-KV objects, which is what
        # every fp8-KV packet emitted today actually is. The stems keep their historical names
        # because gemma4_chat.c and plowrt resolve them by literal filename.
        list(APPEND _hs_rows
            "interp_decode_fp8kv|${_hs_kdec}|_hs_ax_decode|_hs_ax_fp8_fp8kv|256|2"
            "interp_prefill_fp8kv|${_hs_kpf}|_hs_ax_prefill|_hs_ax_fp8_fp8kv|256|2"
            # ...and the class-4 twin. Gemma's flash prefill runs on the 4-wave object
            # via segmented dispatch, so an fp8-KV prefill without this row had to run
            # its hd512 flash on the 8-wave interpreter — correct, but without the
            # 512-register budget the Q-hoist needs. Same cliff as the bf16 twin
            # (measured 256+256 = 512 / occ 1 / spill 228, the intentional Q-hoist).
            "interp_flash_fp8kv|${_hs_kfl}|_hs_ax_flash|_hs_ax_fp8kv_k3_flash|512|1")
    endif()
    if(PLOW_HSACO_MXFP4)
        # Same asymmetry: PLOW_DOP_GEMM_MXFP4 (93) is the w4a16 PREFILL twin of the
        # two decode mxfp4 arms and had no object to live in. (Its dispatch arm was
        # also mis-nested into the decode branch — see interp.hip; fixed with this.)
        # Measured after the fix: 256 VGPR / occ 2, same as the bf16 prefill.
        list(APPEND _hs_rows
            "interp_decode_mxfp4|${_hs_kdec}|_hs_ax_decode|_hs_ax_mxfp4|256|2"
            "interp_prefill_mxfp4|${_hs_kpf}|_hs_ax_prefill|_hs_ax_mxfp4|256|2")
    endif()
    if(PLOW_HSACO_MLA)
        set(_hs_ax_mla_small -DPLOW_BUCKET_DECODE=0 -DPLOW_WG_WAVES=8
            -DPLOW_MLA_PREFILL=1 -DPLOW_BUCKET_MLA_PREFILL_SMALL=1
            -DPLOW_L2_PLACE_DISPATCH=1)
        list(APPEND _hs_rows
            "interp_mla_small|plow_interp_mla_small_${PLOW_HSACO_ARCH}|_hs_ax_mla_small|_hs_ax_none|256|2"
            "interp_prefill_mla|${_hs_kpf}|_hs_ax_prefill|_hs_ax_mla|256|2")
        if(PLOW_HSACO_FP8KV)
            set(_hs_ax_mla_split -DPLOW_BUCKET_DECODE=0 -DPLOW_BUCKET_FLASH -DPLOW_WG_WAVES=4
                -DFA_DC=256 -DFA_DBUF=1 -DPLOW_MLA_PF_V2_ARM=1
                -DPLOW_BUCKET_MLA_PREFILL_SPLIT=1 -DPLOW_L2_PLACE_DISPATCH=1)
            list(APPEND _hs_rows
                "interp_mla_split_fp8kv|plow_interp_mla_split_${PLOW_HSACO_ARCH}|_hs_ax_mla_split|_hs_ax_fp8kv|512|1"
                "interp_mla_small_fp8kv|plow_interp_mla_small_${PLOW_HSACO_ARCH}|_hs_ax_mla_small|_hs_ax_fp8kv|256|2")
        endif()
        if(PLOW_HSACO_ARCH STREQUAL "gfx950")
            # Build-time gate: V2+SV is 348 architectural registers, occupancy 1,
            # scratch-free in the exact T8192 kernel probe.
            list(APPEND _hs_rows
                "interp_mla_v2_sv|${_hs_kfl}|_hs_ax_none|_hs_ax_mla_v2_sv_raw|384|1")
        endif()
        if(PLOW_HSACO_FP8)
            # Kimi K2.7 / GLM-5.2 / DeepSeek ship fp8, so the bf16-GEMM MLA prefill
            # object above cannot serve them without mixing dtypes across buckets.
            # Measured: 256 VGPR / 0 AGPR / occ 2 — the MLA prefill arms and the w8a8
            # GEMM arms coexist inside the cliff because the fp8 GEMMs SWAP for the
            # bf16 ones rather than adding to them.
            list(APPEND _hs_rows
                "interp_prefill_mla_fp8|${_hs_kpf}|_hs_ax_prefill|_hs_ax_mla_fp8|256|2")
        endif()
        # ...and the same two objects WITH the grouped-expert FFN. Separate rows rather than
        # folding PLOW_MOE_PREFILL into the rows above: the MLA-only objects are what agent B's
        # emitter work is currently building against, and a dense-FFN MLA model (there are none
        # today, but the axis is real) should not pay for the grouped GEMM.
        # Measured, prefill_mla: 256 VGPR / 0 AGPR / occ 2, spill 1 -> 2 with the MoE arms.
        # Measured, prefill_mla_fp8: 256 / 0 / occ 2, spill 20 -> 20 (unchanged).
        # The grouped GEMM's 81920 B double-buffered tile fits INSIDE the interpreter's existing
        # 147464 B arena, so it does not move the LDS high-water mark either.
        list(APPEND _hs_rows
            "interp_prefill_mla_moe|${_hs_kpf}|_hs_ax_prefill|_hs_ax_mla_moe|256|2")
        if(PLOW_HSACO_FP8)
            list(APPEND _hs_rows
                "interp_prefill_mla_moe_fp8|${_hs_kpf}|_hs_ax_prefill|_hs_ax_mla_moe_fp8|256|2")
        endif()
        if(PLOW_HSACO_MXFP4)
            # Measured: 256 VGPR / 0 AGPR / occ 2 / spill 2 -- IDENTICAL to the w8a16 twin, because
            # the hardware applies both E8M0 scales and the software promotion accumulator the
            # block-fp8 body needs disappears. A4W4 is CHEAPER in registers, not dearer.
            list(APPEND _hs_rows
                "interp_prefill_mla_moe_a4w4|${_hs_kpf}|_hs_ax_prefill|_hs_ax_mla_moe_a4w4|256|2"
                # ...and the object an all-MXFP4 packet actually loads: projections AND experts.
                "interp_prefill_mla_moe_a4w4_full|${_hs_kpf}|_hs_ax_prefill|_hs_ax_mla_moe_a4w4_full|256|2")
        endif()
    endif()
    # KIMI-K3 / KDA objects. Both buckets, for the reason the axis note gives. The register
    # budgets are the ordinary 256/occ-2 the other decode and prefill rows use, and the arms fit
    # inside them with room: the table at the option above records 248/occ-2/spill-0 for decode,
    # IDENTICAL to the object without them. The gate stays because a gate that only fires on
    # regression is doing its job — it turns HSA_STATUS_ERROR_INVALID_ISA at launch into a build
    # error — and because op_attention.h:1282 is why "it fits" was never the whole question.
    if(_hs_need_decode_mla)
        list(APPEND _hs_rows
            "interp_decode_mla|plow_interp_decode_mla_${PLOW_HSACO_ARCH}|_hs_ax_decode_mla|_hs_ax_none|256|2")
    endif()
    if(PLOW_HSACO_K3)
        list(APPEND _hs_rows
            "interp_decode_k3|${_hs_kdec}|_hs_ax_decode|_hs_ax_k3_dec|256|2"
            "interp_prefill_k3|${_hs_kpf}|_hs_ax_prefill|_hs_ax_mla_k3|256|2"
            "interp_prefill_k3_moe|${_hs_kpf}|_hs_ax_prefill|_hs_ax_k3_moe|256|2"
            "interp_prefill_k3_moe_a4w4|${_hs_kpf}|_hs_ax_prefill|_hs_ax_k3_moe_a4w4|256|2")
        if(PLOW_HSACO_FP8KV)
            # Variant precedes the model arm in object_name(): interp_*_fp8kv_k3{,_moe...}.
            list(APPEND _hs_rows
                "interp_decode_fp8kv_k3|${_hs_kdec}|_hs_ax_decode|_hs_ax_k3_dec_fp8kv|256|2"
                "interp_prefill_fp8kv_k3|${_hs_kpf}|_hs_ax_prefill|_hs_ax_mla_k3_fp8kv|256|2"
                "interp_prefill_fp8kv_k3_moe|${_hs_kpf}|_hs_ax_prefill|_hs_ax_k3_moe_fp8kv|256|2"
                "interp_prefill_fp8kv_k3_moe_a4w4|${_hs_kpf}|_hs_ax_prefill|_hs_ax_k3_moe_a4w4_fp8kv|256|2")
        endif()
        if(PLOW_HSACO_PACKED_PREFILL_CONSUMERS OR PLOW_HSACO_KDA_CHUNK)
            # Family objects are deliberately lean: compiling any packed call arm into the full
            # K3 interpreter raises its VGPR spill count to 116 even when metadata is null.
            # A model requiring chunk KDA packages the exact family object even without live
            # mux; runtime use for ordinary segments remains behind PLOW_KDA_FAMILY_ROUTE.
            list(APPEND _hs_rows
                "interp_packed_kda|${_hs_kpk}|_hs_ax_prefill|_hs_ax_packed_kda|256|2")
            if(PLOW_HSACO_PACKED_PREFILL_CONSUMERS)
                list(APPEND _hs_rows
                    "interp_packed_mla_norm|${_hs_kpn}|_hs_ax_prefill|_hs_ax_packed_mla_norm|256|2"
                    "interp_packed_mla_flash|${_hs_kpfm}|_hs_ax_prefill|_hs_ax_packed_mla_flash|512|1")
            endif()
            if(PLOW_HSACO_PACKED_PREFILL_CONSUMERS AND PLOW_HSACO_FP8KV)
                set(_hs_ax_packed_mla_norm_fp8kv ${_hs_ax_packed_mla_norm} ${_hs_ax_fp8kv})
                set(_hs_ax_packed_mla_flash_fp8kv ${_hs_ax_packed_mla_flash} ${_hs_ax_fp8kv})
                list(APPEND _hs_rows
                    "interp_packed_mla_norm_fp8kv|${_hs_kpn}|_hs_ax_prefill|_hs_ax_packed_mla_norm_fp8kv|256|2"
                    "interp_packed_mla_flash_fp8kv|${_hs_kpfm}|_hs_ax_prefill|_hs_ax_packed_mla_flash_fp8kv|512|1")
            endif()
        endif()
    endif()

    set(_hs_kinds static)
    if(PLOW_HSACO_GQ)
        list(APPEND _hs_kinds gq)
    endif()

    set(_hs_outs "")
    foreach(_row ${_hs_rows})
        string(REPLACE "|" ";" _f "${_row}")
        list(GET _f 0 _stem)
        list(GET _f 1 _sym)
        list(GET _f 2 _a1)
        list(GET _f 3 _a2)
        list(GET _f 4 _maxreg)
        list(GET _f 5 _minocc)
        foreach(_kind ${_hs_kinds})
            set(_sfx "")
            set(_gq "")
            set(_row_kind_extra "")
            set(_row_extra ${_hs_extra})
            if(_a1 STREQUAL "_hs_ax_mixed" OR _a1 STREQUAL "_hs_ax_tokbatch")
                # Runtime-built schedules require the universal qualified object.
                set(_row_extra "")
            endif()
            if(_kind STREQUAL "gq")
                # Both the filename and the kernel symbol take the suffix, and
                # gemma4_chat.c resolves both by name.
                set(_sfx "_gq")
                set(_gq ${_hs_ax_gq})
                if(PLOW_GATE_HIER AND
                   (_a1 STREQUAL "_hs_ax_decode" OR _a1 STREQUAL "_hs_ax_decode_mla"))
                    set(_row_kind_extra ${_hs_ax_gate_hier})
                endif()
            endif()
            set(_out "${PLOW_HSACO_DIR}/${_stem}${_sfx}.elf")
            add_custom_command(OUTPUT "${_out}"
                COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                        "${PLOW_HSACO_ARCH}" "${_out}" "${_sym}${_sfx}" ${_maxreg} ${_minocc}
                        ${_hs_inc} ${_hs_arch_def} ${${_a1}} ${${_a2}} ${_gq}
                        ${_row_kind_extra} ${_row_extra} "${_hs_src}"
                DEPENDS "${_hs_src}" "${_hs_run}" ${_hs_hdrs} ${_hs_config_dep}
                COMMENT "hipcc ${_stem}${_sfx}.elf"
                VERBATIM)
            list(APPEND _hs_outs "${_out}")
            if(PLOW_HSACO_DECODE_TIERS AND _a1 STREQUAL "_hs_ax_decode")
                foreach(_width 1 2 4 8)
                    if(_width GREATER_EQUAL _hs_gvmm)
                        continue()
                    endif()
                    set(_tier_decode ${_hs_ax_decode})
                    list(REMOVE_ITEM _tier_decode -DPLOW_GEMV_MM=${_hs_gvmm})
                    list(APPEND _tier_decode -DPLOW_GEMV_MM=${_width})
                    set(_tier_out "${PLOW_HSACO_DIR}/lowrung${_width}/${_stem}${_sfx}.elf")
                    add_custom_command(OUTPUT "${_tier_out}"
                        COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                                "${PLOW_HSACO_ARCH}" "${_tier_out}" "${_sym}${_sfx}" ${_maxreg} ${_minocc}
                                ${_hs_inc} ${_hs_arch_def} ${_tier_decode} ${${_a2}} ${_gq}
                                ${_row_kind_extra} ${_row_extra} "${_hs_src}"
                        DEPENDS "${_hs_src}" "${_hs_run}" ${_hs_hdrs} ${_hs_config_dep}
                        COMMENT "hipcc lowrung${_width}/${_stem}${_sfx}.elf"
                        VERBATIM)
                    list(APPEND _hs_outs "${_tier_out}")
                endforeach()
            endif()
        endforeach()
    endforeach()

    if(PLOW_HSACO_ARCH STREQUAL "gfx950" AND PLOW_XR_WAVE_RS)
        foreach(_kind static gq)
            set(_sfx "")
            set(_gq "")
            if(_kind STREQUAL "gq")
                set(_sfx "_gq")
                set(_gq ${_hs_ax_gq})
            endif()
            set(_out "${PLOW_HSACO_DIR}/interp_xreduce${_sfx}.elf")
            add_custom_command(OUTPUT "${_out}"
                COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                        "${PLOW_HSACO_ARCH}" "${_out}"
                        "plow_interp_xreduce_${PLOW_HSACO_ARCH}${_sfx}" 256 2
                        ${_hs_inc} ${_hs_arch_def} -DPLOW_BUCKET_XREDUCE=1
                        -DPLOW_XR_AGG=1 -DPLOW_XR_WAVE_RS=1 ${_gq} ${_hs_extra}
                        -DPLOW_NO_SPILL=1 -DPLOW_NO_SGPR_SPILL=1
                        -DPLOW_REQUIRED_MARKER=plow_xreduce_wave_rs_segments_1 "${_hs_src}"
                DEPENDS "${_hs_src}" "${_hs_run}" ${_hs_hdrs} ${_hs_config_dep}
                COMMENT "hipcc interp_xreduce${_sfx}.elf"
                VERBATIM)
            list(APPEND _hs_outs "${_out}")
        endforeach()
    endif()

    if(PLOW_HSACO_ARCH STREQUAL "gfx950" AND _hs_need_kda_fused)
        set(_hs_kda_fused_src "${CMAKE_CURRENT_SOURCE_DIR}/amd/kda_decode_fused.hip")
        set(_hs_kda_fused_out "${PLOW_HSACO_DIR}/kda_decode_fused_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_kda_fused_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_kda_fused_out}"
                    plow_kda_decode_fused_256x16_v2 128 4
                    ${_hs_inc} -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_kda_decode_fused_256x16_2
                    "${_hs_kda_fused_src}"
            DEPENDS "${_hs_kda_fused_src}" "${_hs_run}" ${_hs_hdrs}
            COMMENT "hipcc kda_decode_fused_gfx950.elf"
            VERBATIM)
        add_custom_target(kda_decode_fused_gfx950 DEPENDS "${_hs_kda_fused_out}")
        list(APPEND _hs_outs "${_hs_kda_fused_out}")

    endif()

    if(PLOW_HSACO_ARCH STREQUAL "gfx950" AND PLOW_HSACO_KDA_INTRA_CACHED)
        set(_hs_kda_intra_src "${CMAKE_CURRENT_SOURCE_DIR}/amd/kda_chunk_intra_cached.hip")
        set(_hs_kda_intra_out "${PLOW_HSACO_DIR}/kda_chunk_intra_cached_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_kda_intra_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_kda_intra_out}"
                    plow_kda_chunk_intra_cached_gfx950 96 1
                    ${_hs_inc} -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_kda_intra_cached_abi_1
                    "${_hs_kda_intra_src}"
            DEPENDS "${_hs_kda_intra_src}" "${_hs_run}" ${_hs_hdrs}
            COMMENT "hipcc kda_chunk_intra_cached_gfx950.elf"
            VERBATIM)
        add_custom_target(kda_chunk_intra_cached_gfx950 DEPENDS "${_hs_kda_intra_out}")
        list(APPEND _hs_outs "${_hs_kda_intra_out}")
    endif()

    if(PLOW_HSACO_ARCH STREQUAL "gfx950" AND
       (PLOW_HSACO_KDA_INTRA_WAVE_ITEMS OR _hs_need_kda_intra_wave_items))
        set(_hs_kda_intra_wave_src "${CMAKE_CURRENT_SOURCE_DIR}/amd/kda_chunk_intra_wave_items.hip")
        set(_hs_kda_intra_wave_out "${PLOW_HSACO_DIR}/kda_chunk_intra_wave_items_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_kda_intra_wave_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_kda_intra_wave_out}"
                    plow_kda_chunk_intra_wave_items_gfx950 96 2
                    ${_hs_inc} ${_hs_extra} -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1
                    -DPLOW_NO_SGPR_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_kda_intra_wave_items_abi_1
                    "${_hs_kda_intra_wave_src}"
            DEPENDS "${_hs_kda_intra_wave_src}" "${_hs_run}" ${_hs_hdrs} ${_hs_config_dep}
            COMMENT "hipcc kda_chunk_intra_wave_items_gfx950.elf"
            VERBATIM)
        add_custom_target(kda_chunk_intra_wave_items_gfx950 DEPENDS "${_hs_kda_intra_wave_out}")
        list(APPEND _hs_outs "${_hs_kda_intra_wave_out}")
    endif()

    # -fno-slp-vectorize: packed-f32 FMA formation costs this object ~30 VGPRs of operand
    # shuffling and pushes it over the register cliff; see the source header.
    if(PLOW_HSACO_ARCH STREQUAL "gfx950" AND
       (PLOW_HSACO_ATTN_RES_F32MIX OR _hs_need_attn_res_f32mix))
        set(_hs_attn_res_f32mix_src "${CMAKE_CURRENT_SOURCE_DIR}/amd/attn_res_f32mix_gfx950.hip")
        set(_hs_attn_res_f32mix_out "${PLOW_HSACO_DIR}/attn_res_f32mix_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_attn_res_f32mix_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_attn_res_f32mix_out}"
                    plow_attn_res_f32mix_gfx950 168 3
                    ${_hs_inc} ${_hs_extra} -fno-slp-vectorize
                    -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1 -DPLOW_NO_SGPR_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_attn_res_f32mix_abi_1
                    "${_hs_attn_res_f32mix_src}"
            DEPENDS "${_hs_attn_res_f32mix_src}" "${_hs_run}" ${_hs_hdrs} ${_hs_config_dep}
            COMMENT "hipcc attn_res_f32mix_gfx950.elf"
            VERBATIM)
        add_custom_target(attn_res_f32mix_gfx950 DEPENDS "${_hs_attn_res_f32mix_out}")
        list(APPEND _hs_outs "${_hs_attn_res_f32mix_out}")
    endif()
    if(PLOW_HSACO_ARCH STREQUAL "gfx950" AND
       (PLOW_HSACO_KDA_CARRY_REGSTATE OR _hs_need_kda_carry_regstate))
        set(_hs_kda_carry_reg_src "${CMAKE_CURRENT_SOURCE_DIR}/amd/kda_chunk_carry_regstate.hip")
        set(_hs_kda_carry_reg_out "${PLOW_HSACO_DIR}/kda_chunk_carry_regstate_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_kda_carry_reg_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_kda_carry_reg_out}"
                    plow_kda_chunk_carry_regstate_gfx950 256 1
                    ${_hs_inc} ${_hs_extra} -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1
                    -DPLOW_NO_SGPR_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_kda_carry_regstate_abi_1
                    "${_hs_kda_carry_reg_src}"
            DEPENDS "${_hs_kda_carry_reg_src}" "${_hs_run}" ${_hs_hdrs} ${_hs_config_dep}
            COMMENT "hipcc kda_chunk_carry_regstate_gfx950.elf"
            VERBATIM)
        add_custom_target(kda_chunk_carry_regstate_gfx950 DEPENDS "${_hs_kda_carry_reg_out}")
        list(APPEND _hs_outs "${_hs_kda_carry_reg_out}")
    endif()
    if(PLOW_HSACO_ARCH STREQUAL "gfx950" AND
       (PLOW_HSACO_KDA_WU_LEAN OR _hs_need_kda_wu_lean))
        set(_hs_kda_wu_lean_src "${CMAKE_CURRENT_SOURCE_DIR}/amd/kda_chunk_wu_lean.hip")
        set(_hs_kda_wu_lean_out "${PLOW_HSACO_DIR}/kda_chunk_wu_lean_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_kda_wu_lean_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_kda_wu_lean_out}"
                    plow_kda_chunk_wu_lean_gfx950 256 2
                    ${_hs_inc} ${_hs_extra} -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1
                    -DPLOW_NO_SGPR_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_kda_wu_lean_abi_1
                    "${_hs_kda_wu_lean_src}"
            DEPENDS "${_hs_kda_wu_lean_src}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/amd/kda_chunk_wu_lean_common.h"
                    "${_hs_run}" ${_hs_hdrs} ${_hs_config_dep}
            COMMENT "hipcc kda_chunk_wu_lean_gfx950.elf"
            VERBATIM)
        add_custom_target(kda_chunk_wu_lean_gfx950 DEPENDS "${_hs_kda_wu_lean_out}")
        list(APPEND _hs_outs "${_hs_kda_wu_lean_out}")
    endif()
    if(PLOW_HSACO_ARCH STREQUAL "gfx950" AND
       (PLOW_HSACO_KDA_CARRY_KEYFEED OR _hs_need_kda_carry_keyfeed))
        set(_hs_kda_wu_keys_src "${CMAKE_CURRENT_SOURCE_DIR}/amd/kda_chunk_wu_lean_keys.hip")
        set(_hs_kda_wu_keys_out "${PLOW_HSACO_DIR}/kda_chunk_wu_lean_keys_gfx950.elf")
        set(_hs_kda_keyfeed_src
            "${CMAKE_CURRENT_SOURCE_DIR}/amd/kda_chunk_carry_regstate_keyfeed.hip")
        set(_hs_kda_keyfeed_out "${PLOW_HSACO_DIR}/kda_chunk_carry_regstate_keyfeed_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_kda_wu_keys_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_kda_wu_keys_out}"
                    plow_kda_chunk_wu_lean_keys_gfx950 256 2
                    ${_hs_inc} ${_hs_extra} -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1
                    -DPLOW_NO_SGPR_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_kda_wu_lean_abi_1
                    "${_hs_kda_wu_keys_src}"
            DEPENDS "${_hs_kda_wu_keys_src}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/amd/kda_chunk_wu_lean_common.h"
                    "${_hs_run}" ${_hs_hdrs} ${_hs_config_dep}
            COMMENT "hipcc kda_chunk_wu_lean_keys_gfx950.elf"
            VERBATIM)
        add_custom_command(OUTPUT "${_hs_kda_keyfeed_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_kda_keyfeed_out}"
                    plow_kda_chunk_carry_regstate_keyfeed_gfx950 256 1
                    ${_hs_inc} ${_hs_extra} -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1
                    -DPLOW_NO_SGPR_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_kda_carry_keyfeed_abi_1
                    "${_hs_kda_keyfeed_src}"
            DEPENDS "${_hs_kda_keyfeed_src}" "${_hs_run}" ${_hs_hdrs} ${_hs_config_dep}
            COMMENT "hipcc kda_chunk_carry_regstate_keyfeed_gfx950.elf"
            VERBATIM)
        add_custom_target(kda_chunk_carry_keyfeed_gfx950
            DEPENDS "${_hs_kda_wu_keys_out}" "${_hs_kda_keyfeed_out}")
        list(APPEND _hs_outs "${_hs_kda_wu_keys_out}" "${_hs_kda_keyfeed_out}")
    endif()

    if(PLOW_HSACO_ARCH STREQUAL "gfx950" AND PLOW_HSACO_KDA_KEY_FACTOR)
        set(_hs_kda_key_wu_src "${CMAKE_CURRENT_SOURCE_DIR}/amd/kda_chunk_key_factor_wu.hip")
        set(_hs_kda_key_carry_src "${CMAKE_CURRENT_SOURCE_DIR}/amd/kda_chunk_key_factor_carry.hip")
        set(_hs_kda_key_wu_out "${PLOW_HSACO_DIR}/kda_chunk_key_factor_wu_gfx950.elf")
        set(_hs_kda_key_carry_out "${PLOW_HSACO_DIR}/kda_chunk_key_factor_carry_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_kda_key_wu_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_kda_key_wu_out}"
                    plow_kda_chunk_key_factor_wu_gfx950 160 3
                    ${_hs_inc} ${_hs_extra} -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1
                    -DPLOW_NO_SGPR_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_kda_key_factor_wu_1
                    "${_hs_kda_key_wu_src}"
            DEPENDS "${_hs_kda_key_wu_src}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/amd/kda_chunk_key_factor_common.h"
                    "${_hs_run}" ${_hs_hdrs} ${_hs_config_dep}
            COMMENT "hipcc kda_chunk_key_factor_wu_gfx950.elf"
            VERBATIM)
        add_custom_command(OUTPUT "${_hs_kda_key_carry_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_kda_key_carry_out}"
                    plow_kda_chunk_key_factor_carry_gfx950 160 3
                    ${_hs_inc} ${_hs_extra} -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1
                    -DPLOW_NO_SGPR_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_kda_key_factor_carry_1
                    "${_hs_kda_key_carry_src}"
            DEPENDS "${_hs_kda_key_carry_src}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/amd/kda_chunk_key_factor_common.h"
                    "${_hs_run}" ${_hs_hdrs} ${_hs_config_dep}
            COMMENT "hipcc kda_chunk_key_factor_carry_gfx950.elf"
            VERBATIM)
        add_custom_target(kda_chunk_key_factor_gfx950
            DEPENDS "${_hs_kda_key_wu_out}" "${_hs_kda_key_carry_out}")
        list(APPEND _hs_outs "${_hs_kda_key_wu_out}" "${_hs_kda_key_carry_out}")
    endif()

    if(PLOW_HSACO_ARCH STREQUAL "gfx950" AND PLOW_HSACO_XR_ATTNRES)
        set(_hs_xr_attnres_src "${CMAKE_CURRENT_SOURCE_DIR}/amd/xreduce_attnres_fused.hip")
        set(_hs_xr_attnres_out "${PLOW_HSACO_DIR}/xreduce_attnres_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_xr_attnres_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_xr_attnres_out}"
                    plow_xreduce_attnres_gfx950 256 2
                    ${_hs_inc} ${_hs_arch_def} ${_hs_extra}
                    -DPLOW_K3=1 -DPLOW_XR_ATTNRES=1
                    -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1 -DPLOW_NO_SGPR_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_xr_attnres_wave64_nospill_1
                    "${_hs_xr_attnres_src}"
            DEPENDS "${_hs_xr_attnres_src}" "${_hs_run}" ${_hs_hdrs}
            COMMENT "hipcc xreduce_attnres_gfx950.elf"
            VERBATIM)
        add_custom_target(xreduce_attnres_gfx950 DEPENDS "${_hs_xr_attnres_out}")
        list(APPEND _hs_outs "${_hs_xr_attnres_out}")
    endif()

    if(PLOW_HSACO_ARCH STREQUAL "gfx950" AND PLOW_HSACO_MOE_STAGE2_LEAN)
        set(_hs_moe2_src
            "${CMAKE_CURRENT_SOURCE_DIR}/bench/amd/lean_moe_stage2_ref/native_kernel.hip")
        set(_hs_moe2_out "${PLOW_HSACO_DIR}/moe_stage2_mxfp4_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_moe2_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_moe2_out}"
                    plow_moe2_mxfp4_16x16x128_gfx950 100 2
                    -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_moe2_mxfp4_stage2_abi_3
                    ${_hs_moe2_body_defs}
                    "${_hs_moe2_src}"
            DEPENDS "${_hs_moe2_src}" "${_hs_run}" ${_hs_config_dep}
            COMMENT "hipcc moe_stage2_mxfp4_gfx950.elf"
            VERBATIM)
        list(APPEND _hs_outs "${_hs_moe2_out}")
    endif()

    if(PLOW_HSACO_ARCH STREQUAL "gfx950" AND PLOW_HSACO_MOE_STAGE1_LEAN)
        set(_hs_moe1_src
            "${CMAKE_CURRENT_SOURCE_DIR}/bench/amd/lean_moe_stage1_ref/reuse_kernel.hip")
        set(_hs_moe1_out "${PLOW_HSACO_DIR}/moe_stage1_mxfp4_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_moe1_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_moe1_out}"
                    plow_moe1_a4_reuse_16x16x128_gfx950 ${_hs_moe1_maxreg} 2
                    ${_hs_inc} -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_moe1_a4_reuse_abi_1
                    ${_hs_moe1_body_defs}
                    "${_hs_moe1_src}"
            DEPENDS "${_hs_moe1_src}" "${_hs_run}" ${_hs_hdrs} ${_hs_config_dep}
            COMMENT "hipcc moe_stage1_mxfp4_gfx950.elf"
            VERBATIM)
        list(APPEND _hs_outs "${_hs_moe1_out}")
    endif()

    if(PLOW_HSACO_ARCH STREQUAL "gfx950" AND PLOW_HSACO_MOE_COMBINE_LEAN)
        set(_hs_moe_combine_src
            "${CMAKE_CURRENT_SOURCE_DIR}/bench/amd/lean_moe_combine_ref/kernel.hip")
        set(_hs_moe_combine_out "${PLOW_HSACO_DIR}/moe_combine_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_moe_combine_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_moe_combine_out}"
                    plow_moe_combine_fixed_order_gfx950 64 4
                    ${_hs_inc} -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1
                    -DPLOW_NO_SGPR_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_moe_combine_fixed_order_abi_1
                    "${_hs_moe_combine_src}"
            DEPENDS "${_hs_moe_combine_src}" "${_hs_run}" ${_hs_hdrs}
            COMMENT "hipcc moe_combine_gfx950.elf"
            VERBATIM)
        add_custom_target(moe_combine_gfx950 DEPENDS "${_hs_moe_combine_out}")
        list(APPEND _hs_outs "${_hs_moe_combine_out}")
    endif()

    if(PLOW_HSACO_ARCH STREQUAL "gfx950" AND PLOW_HSACO_MOE_PREFILL_EP)
        set(_hs_moe_ep_dir "${CMAKE_CURRENT_SOURCE_DIR}/bench/amd/moe_ep_boundary")
        set(_hs_moe_ep_align_out "${PLOW_HSACO_DIR}/moe_ep_align_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_moe_ep_align_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_moe_ep_align_out}"
                    plow_moe_ep_filter_align_gfx950 64 2
                    -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1 -DPLOW_NO_SGPR_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_moe_ep_filter_align_no_spill_1
                    "${_hs_moe_ep_dir}/filter_align.hip"
            DEPENDS "${_hs_moe_ep_dir}/filter_align.hip" "${_hs_run}"
            COMMENT "hipcc moe_ep_align_gfx950.elf"
            VERBATIM)
        set(_hs_moe_ep_stage2_out "${PLOW_HSACO_DIR}/moe_ep_stage2_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_moe_ep_stage2_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_moe_ep_stage2_out}"
                    plow_moe2_ep_full_i_16x16x128_gfx950 128 2
                    -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1 -DPLOW_NO_SGPR_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_moe2_ep_full_i_vgpr_le_128
                    "${_hs_moe_ep_dir}/stage2_full_i.hip"
            DEPENDS "${_hs_moe_ep_dir}/stage2_full_i.hip" "${_hs_run}"
            COMMENT "hipcc moe_ep_stage2_gfx950.elf"
            VERBATIM)
        set(_hs_moe_ep_combine_out "${PLOW_HSACO_DIR}/moe_ep_combine_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_moe_ep_combine_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_moe_ep_combine_out}"
                    plow_moe_ep_combine_gfx950 64 2
                    -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1 -DPLOW_NO_SGPR_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_moe_ep_combine_no_spill_1
                    "${_hs_moe_ep_dir}/combine.hip"
            DEPENDS "${_hs_moe_ep_dir}/combine.hip" "${_hs_run}"
            COMMENT "hipcc moe_ep_combine_gfx950.elf"
            VERBATIM)
        list(APPEND _hs_outs
             "${_hs_moe_ep_align_out}" "${_hs_moe_ep_stage2_out}" "${_hs_moe_ep_combine_out}")
    endif()

    if(PLOW_HSACO_ARCH STREQUAL "gfx950" AND PLOW_HSACO_MOE_DECODE_GROUPED)
        set(_hs_moe_decode_grouped_src
            "${CMAKE_CURRENT_SOURCE_DIR}/amd/moe_decode_grouped_mxfp4.hip")
        set(_hs_moe_decode_grouped_out
            "${PLOW_HSACO_DIR}/moe_decode_grouped_mxfp4_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_moe_decode_grouped_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_moe_decode_grouped_out}"
                    plow_moe_decode_grouped_glu_mxfp4_gfx950 96 5
                    ${_hs_inc} -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1
                    -DPLOW_NO_SGPR_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_moe_decode_grouped_mxfp4_abi_1
                    "${_hs_moe_decode_grouped_src}"
            DEPENDS "${_hs_moe_decode_grouped_src}" "${_hs_run}" ${_hs_hdrs}
            COMMENT "hipcc moe_decode_grouped_mxfp4_gfx950.elf"
            VERBATIM)
        add_custom_target(moe_decode_grouped_mxfp4_gfx950
                          DEPENDS "${_hs_moe_decode_grouped_out}")
        list(APPEND _hs_outs "${_hs_moe_decode_grouped_out}")
    endif()

    if(PLOW_HSACO_ARCH STREQUAL "gfx950" AND PLOW_HSACO_MLA_MATERIALIZED_OPUS)
        set(_hs_mla_materialized_src
            "${CMAKE_CURRENT_SOURCE_DIR}/amd/mla_materialized_opus.hip")
        set(_hs_mla_materialized_inc
            "${CMAKE_CURRENT_SOURCE_DIR}/amd/third_party/aiter_opus")
        set(_hs_mla_materialized_out
            "${PLOW_HSACO_DIR}/mla_materialized_hd192_v128_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_mla_materialized_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_mla_materialized_out}"
                    plow_mla_materialized_hd192_v128_gfx950 256 2
                    -std=c++20 -I${_hs_mla_materialized_inc}
                    -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1 -DPLOW_NO_SGPR_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_mla_materialized_opus_abi_1
                    "${_hs_mla_materialized_src}"
            DEPENDS "${_hs_mla_materialized_src}" "${_hs_run}"
                    "${_hs_mla_materialized_inc}/fmha_fwd_hd192_v128_bf16_opus_defs.h"
                    "${_hs_mla_materialized_inc}/fmha_fwd_hd192_v128_bf16_opus_kernel.hpp"
                    "${_hs_mla_materialized_inc}/opus/opus.hpp"
                    "${_hs_mla_materialized_inc}/LICENSE"
            COMMENT "hipcc mla_materialized_hd192_v128_gfx950.elf"
            VERBATIM)
        add_custom_target(mla_materialized_hd192_v128_gfx950
                          DEPENDS "${_hs_mla_materialized_out}")
        list(APPEND _hs_outs "${_hs_mla_materialized_out}")

        set(_hs_mla_pack_src "${CMAKE_CURRENT_SOURCE_DIR}/amd/mla_materialize_pack.hip")
        set(_hs_mla_pack_out "${PLOW_HSACO_DIR}/mla_materialize_pack_gfx950.elf")
        add_custom_command(OUTPUT "${_hs_mla_pack_out}"
            COMMAND bash "${_hs_run}" "${PLOW_HSACO_HIPCC}" "${PLOW_HSACO_BUNDLER}"
                    "${PLOW_HSACO_ARCH}" "${_hs_mla_pack_out}"
                    plow_mla_materialize_pack_gfx950 64 4
                    -DPLOW_LEAN_OBJECT=1 -DPLOW_NO_SPILL=1 -DPLOW_NO_SGPR_SPILL=1
                    -DPLOW_REQUIRED_MARKER=plow_mla_materialize_pack_abi_1
                    "${_hs_mla_pack_src}"
            DEPENDS "${_hs_mla_pack_src}" "${_hs_run}"
            COMMENT "hipcc mla_materialize_pack_gfx950.elf"
            VERBATIM)
        add_custom_target(mla_materialize_pack_gfx950 DEPENDS "${_hs_mla_pack_out}")
        add_dependencies(mla_materialized_hd192_v128_gfx950 mla_materialize_pack_gfx950)
        list(APPEND _hs_outs "${_hs_mla_pack_out}")
    endif()

    # Golden __device__ wrappers. They call the SAME op_*.h bodies the
    # interpreter runs, so they are rebuilt WITH it — building the interpreter
    # and not these is how `t_attn` once passed three times against a stale
    # kernel. Not a table row: many entry points, no single symbol to gate, and
    # no register cliff (nothing dispatches them from the interpreter).
    set(_hs_tk_out "${PLOW_HSACO_DIR}/test_kernels.elf")
    add_custom_command(OUTPUT "${_hs_tk_out}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${PLOW_HSACO_DIR}"
        COMMAND "${CMAKE_COMMAND}" -E rm -f "${_hs_tk_out}" "${_hs_tk_out}.co"
        COMMAND "${PLOW_HSACO_HIPCC}" --offload-arch=${PLOW_HSACO_ARCH} -O3 -w --genco
                ${_hs_inc} "${_hs_tk_src}" -o "${_hs_tk_out}.co"
        # No quotes around the paths: VERBATIM already quotes each argument, and
        # a second pair ends up as literal characters in the filename.
        COMMAND "${PLOW_HSACO_BUNDLER}" --unbundle --type=o
                --targets=hipv4-amdgcn-amd-amdhsa--${PLOW_HSACO_ARCH}
                --input=${_hs_tk_out}.co --output=${_hs_tk_out}
        COMMAND "${CMAKE_COMMAND}" -E rm -f "${_hs_tk_out}.co"
        DEPENDS "${_hs_tk_src}" ${_hs_hdrs}
        COMMENT "hipcc test_kernels.elf"
        VERBATIM)
    list(APPEND _hs_outs "${_hs_tk_out}")

    if(PLOW_HSACO_ARCH STREQUAL "gfx942")
        set(_hs_gemma4_glu_out "${PLOW_HSACO_DIR}/gemma4_gemm_glu_gfx942.elf")
        add_custom_command(OUTPUT "${_hs_gemma4_glu_out}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${PLOW_HSACO_DIR}"
            COMMAND "${CMAKE_COMMAND}" -E rm -f
                    "${_hs_gemma4_glu_out}" "${_hs_gemma4_glu_out}.co"
            COMMAND "${PLOW_HSACO_HIPCC}" --offload-arch=gfx942 -O3 -w --genco
                    ${_hs_inc} "${_hs_gemma4_glu_src}" -o "${_hs_gemma4_glu_out}.co"
            COMMAND "${PLOW_HSACO_BUNDLER}" --unbundle --type=o
                    --targets=hipv4-amdgcn-amd-amdhsa--gfx942
                    --input=${_hs_gemma4_glu_out}.co --output=${_hs_gemma4_glu_out}
            COMMAND "${CMAKE_COMMAND}" -E rm -f "${_hs_gemma4_glu_out}.co"
            DEPENDS "${_hs_gemma4_glu_src}" ${_hs_hdrs}
            COMMENT "hipcc gemma4_gemm_glu_gfx942.elf"
            VERBATIM)
        list(APPEND _hs_outs "${_hs_gemma4_glu_out}")
    endif()

    add_custom_target(gfx950_hsaco ALL DEPENDS ${_hs_outs})
endif()

if(PLOW_ROCM)
    enable_language(HIP)
    # The gfx950 device code is compiled to a RAW code object and loaded through
    # ROCr by amd/hsa_backend.c — it is not linked into this plugin. hipcc is used
    # purely as a compiler here.
    #
    # The AMD MEGAKERNEL (amd/interp.hip + amd/op_*.h -- the AMD production path)
    # has NO CMake target. It is built only by scripts/build_gfx950.sh and
    # build_gfx950_qwen.sh via `hipcc --genco` + `clang-offload-bundler --unbundle`,
    # and loaded through ROCr by amd/hsa_backend.c. This comment used to point at a
    # `plow_gfx950_code_object` target "below"; no such target exists in this file.
    #
    # NOTE (dead code): amd/{mfma,flash,row,golden}.hip and amd/register_mi300.hip
    # are the pre-existing CDNA3 golden/stub tier. mfma.hip is 14 empty TODO
    # bodies and register_mi300.hip leaves every performant slot unregistered.
    # They are superseded by amd/op_*.h + amd/interp.hip but left in place rather
    # than deleted.
    add_library(plow_runtime_rocm SHARED
        amd/golden.hip
        amd/flash.hip
        amd/row.hip
        amd/mfma.hip
        amd/register_mi300.hip)
    target_include_directories(plow_runtime_rocm PUBLIC ${PLOW_INCLUDE})
    set_target_properties(plow_runtime_rocm PROPERTIES
        HIP_ARCHITECTURES "${PLOW_HIP_ARCH}"
        OUTPUT_NAME plow_rt_rocm)
    target_link_libraries(plow_runtime_rocm PRIVATE plow_runtime)
endif()

# --- Trainium executables ------------------------------------------------------
set(PLOW_NEFF_PROGRAMS "" CACHE STRING "Tile programs and step plans (*.plan.json) to compile to .neff beside them")
set(PLOW_NEURON_PYTHON "" CACHE FILEPATH "Python of an environment with the Neuron SDK's nki and neuronx-cc")
if(PLOW_NEFF_PROGRAMS)
    if(NOT PLOW_NEURON_PYTHON)
        message(FATAL_ERROR "PLOW_NEFF_PROGRAMS needs PLOW_NEURON_PYTHON")
    endif()
    set(_neffs)
    foreach(_program ${PLOW_NEFF_PROGRAMS})
        get_filename_component(_dir ${_program} DIRECTORY)
        get_filename_component(_stem ${_program} NAME_WLE)
        set(_neff_tool ${CMAKE_CURRENT_SOURCE_DIR}/aws/tile_program.py)
        set(_neff_kernels)
        if(_stem MATCHES "\\.plan$")
            string(REGEX REPLACE "\\.plan$" "" _stem ${_stem})
            set(_neff_kernels ${_neff_tool})
            foreach(_kernels neuron_ops tile_ops expert_pieces)
                list(APPEND _neff_kernels ${CMAKE_CURRENT_SOURCE_DIR}/aws/${_kernels}.py)
            endforeach()
            set(_neff_tool ${CMAKE_CURRENT_SOURCE_DIR}/aws/step_program.py)
        endif()
        add_custom_command(
            OUTPUT ${_dir}/${_stem}.neff
            COMMAND ${PLOW_NEURON_PYTHON} ${_neff_tool} ${_program} --neff ${_dir}/${_stem}.neff
            DEPENDS ${_program} ${_neff_tool} ${_neff_kernels}
            VERBATIM)
        list(APPEND _neffs ${_dir}/${_stem}.neff)
    endforeach()
    add_custom_target(neuron_neffs DEPENDS ${_neffs})
endif()

# --- micro-benchmarks (μBench) -----------------------------------------------
add_subdirectory(ubench)

# --- system-level benchmarks --------------------------------------------------
add_subdirectory(bench)

# --- install ------------------------------------------------------------------
include(GNUInstallDirs)
install(TARGETS plow_runtime ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/../include/packet.h
    common/dispatch.h
    common/kernel.h
    common/decode.h
    common/interp.h
    common/memmap.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/plow)
foreach(gpu_target plow_runtime_cuda plow_runtime_rocm)
    if(TARGET ${gpu_target})
        install(TARGETS ${gpu_target} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
    endif()
endforeach()
