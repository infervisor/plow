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
