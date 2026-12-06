/*
 * ops_all.cu - aggregation TU for nvcc: one cubin containing every operator
 * kernel (nvcc -cubin takes a single input file).  Each included file is the
 * same single-source kernel the CPU sim compiles as a C twin.
 */
#include "../libs/kuda/ops/vec_add.cu"
#include "../libs/kuda/ops/gemm.cu"
#include "../libs/kuda/ops/gemm_ex.cu"
#include "../libs/kuda/ops/layernorm.cu"
#include "../libs/kuda/ops/softmax.cu"
#include "../libs/kuda/ops/gelu.cu"
#include "../libs/kuda/ops/rmsnorm.cu"
#include "../libs/kuda/ops/rope.cu"
#include "../libs/kuda/ops/silu.cu"
#include "../libs/kuda/ops/gemv.cu"
#include "../libs/kuda/ops/vec_mul.cu"
#include "../libs/kuda/ops/attention_decode.cu"
#include "../libs/kuda/ops/q4k_gemv.cu"
#include "../libs/kuda/ops/q6k_gemv.cu"
#include "../libs/kuda/ops/q46k_gemv.cu"
#include "../libs/kuda/ops/gemv_an.cu"
#include "../libs/kuda/ops/q4k_row.cu"
#include "../libs/kuda/ops/q6k_row.cu"
#include "../libs/kuda/ops/q5k_row.cu"
#include "../libs/kuda/ops/scale_f32.cu"
#include "../libs/kuda/ops/rms_add.cu"
#include "../libs/kuda/ops/gelu_mul.cu"
#include "../libs/kuda/ops/rms_add_scale.cu"
#include "../libs/kuda/ops/rms_add_scale_norm.cu"
#include "../libs/kuda/ops/rope_neox.cu"
#include "../libs/kuda/ops/rope_neox_scaled.cu"
#include "../libs/kuda/ops/rope_scaled.cu"
#include "../libs/kuda/ops/attention_decode_gqa.cu"
#include "../libs/kuda/ops/add_rmsnorm.cu"
#include "../libs/kuda/ops/silu_mul.cu"
#include "../libs/kuda/ops/rope_qk.cu"
#include "../libs/kuda/ops/argmax_f32.cu"
/* GPU-only performance kernels (shared memory / WMMA): nvcc compiles these,
 * the sim builds sequential C twins from ops/sim_perf.c instead. */
#include "../libs/kuda/ops/gpu/tiled_gemm.cu"
#include "../libs/kuda/ops/gpu/wmma_gemm.cu"
#include "../libs/kuda/ops/gpu/tf32rate_gemm.cu"  /* research rate probe (lossy) */
