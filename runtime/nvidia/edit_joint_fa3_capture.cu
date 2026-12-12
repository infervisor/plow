// Built by scripts/gen_kernels/build_edit_joint_fa3.py against its pinned FA3 and CUTLASS sources.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "capture_tma.h"
#include "selected_flash_fwd.h"

extern "C" void edit_joint_fa3(void* q, void* k, void* v, void* out, float* lse,
                               int rows, cudaStream_t stream) {
    Flash_fwd_params p{};
    p.q_ptr = q;
    p.k_ptr = k;
    p.v_ptr = v;
    p.o_ptr = out;
    p.softmax_lse_ptr = lse;
    p.h = p.h_k = 24;
    p.d = p.dv = 128;
    p.arch = 90;
    p.num_sm = 132;
    p.seqlen_q = p.seqlen_k = p.total_q = p.total_k = rows;
    p.b = p.b_k = p.num_splits = p.cp_world_size = 1;
    p.q_row_stride = p.k_row_stride = p.v_row_stride = p.o_row_stride = 3072;
    p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = 128;
    p.q_batch_stride = p.k_batch_stride = p.v_batch_stride = p.o_batch_stride = 3072LL * rows;
    p.scale_softmax = 0.08838834764831845f;
    p.window_size_left = p.window_size_right = -1;
    p.cu_seqlens_q = p.cu_seqlens_k = reinterpret_cast<int*>(0x6666600000ull);
    p.prepare_seqlen_q_ptr = reinterpret_cast<int*>(0x7777700000ull);
    p.tile_count_semaphore = reinterpret_cast<int*>(0x7777700010ull);
    p.skip_scheduler_metadata_computation = true;
    using Bf16 = cutlass::bfloat16_t;
    run_flash_fwd<90, 128, 128, 1, Bf16, Bf16, false, false, false, true, false, false,
                  false, false, true, false, false, false>(p, stream);
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    params_file = std::fopen(argv[2], "wb");
    if (!params_file) return 3;
    edit_joint_fa3(reinterpret_cast<void*>(0x1111100000ull), reinterpret_cast<void*>(0x2222200000ull),
                   reinterpret_cast<void*>(0x3333300000ull), reinterpret_cast<void*>(0x4444400000ull),
                   reinterpret_cast<float*>(0x5555500000ull), std::atoi(argv[1]), nullptr);
    return std::fclose(params_file) != 0;
}
