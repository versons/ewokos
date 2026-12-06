/*
 * gemm_ex.cu - general column-major GEMM matching the cuBLAS Sgemm contract:
 *   C[m,n](ldc) = alpha*op(A)(ld)*op(B)(ld)*... , one thread per output element.
 *
 * op(A) is m x k, op(B) is k x n, C is m x n, all column-major: element (i,j)
 * of an (r x c, ld) matrix lives at [j*ld + i].  opA/opB select no-transpose
 * (0, CUBLAS_OP_N) or transpose (1, CUBLAS_OP_T).  C is read for the beta term
 * and written in place, so aliasing C with a legal input is the caller's care.
 *
 * The existing gemm/gemv kernels stay the optimized LLM-decode path (row-major,
 * alpha=1/beta=0); this general twin exists so a cuBLAS-shaped caller (arbitrary
 * transpose flags, alpha/beta, leading dimensions) can bind a single kernel.
 *
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (CPU sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

__global__ void gemm_ex(float alpha, const float *A, int lda, int opA,
                        const float *B, int ldb, int opB,
                        float beta, float *C, int ldc,
                        int m, int n, int k)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * n)
        return;
    int i = idx % m; /* column-major row of the C tile */
    int j = idx / m; /* column-major column of the C tile */
    float acc = 0.0f;
    for (int t = 0; t < k; t++) {
        float a = opA ? A[i * lda + t] : A[t * lda + i];
        float b = opB ? B[t * ldb + j] : B[j * ldb + t];
        acc += a * b;
    }
    C[j * ldc + i] = alpha * acc + beta * C[j * ldc + i];
}

#ifdef __cplusplus
}
#endif
