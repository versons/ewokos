/*
 * cublas.c - KUBLAS thin shell: cuBLAS FP32 GEMM/GEMV mapped onto the KUDA
 * general column-major gemm_ex kernel.
 *
 * The handle owns a module (loaded from the operator descriptor) and the
 * gemm_ex function; every routine validates its arguments against the cuBLAS
 * contract, packs the gemm_ex parameter window and launches it on the handle's
 * stream.  Matrix arguments arrive as device addresses (a CUdeviceptr is the
 * sim backend's host pointer), carried verbatim into the 8-byte pointer slots.
 *
 * Only the current context's default/explicit stream is used; KUDA launches
 * are synchronous on the sim backend, so a routine has completed on return.
 */
#include <cublas_v2.h>
#include <kuda_sim.h>
#include <stdint.h>
#include <stdlib.h>

struct cublasContext {
    CUcontext ctx;
    CUstream stream;
    CUmodule mod;
    CUfunction f_gemm_ex;
    cublasPointerMode_t pm;
    cublasMath_t math;
};

#define KUBLAS_BLOCK 256

static cublasStatus_t to_status(CUresult r)
{
    switch (r) {
    case KUDA_SUCCESS:              return CUBLAS_STATUS_SUCCESS;
    case KUDA_ERROR_INVALID_VALUE:
    case KUDA_ERROR_INVALID_HANDLE: return CUBLAS_STATUS_INVALID_VALUE;
    case KUDA_ERROR_OUT_OF_MEMORY:  return CUBLAS_STATUS_ALLOC_FAILED;
    case KUDA_ERROR_NOT_INITIALIZED:
    case KUDA_ERROR_INVALID_CONTEXT:
    case KUDA_ERROR_CONTEXT_IS_DESTROYED: return CUBLAS_STATUS_NOT_INITIALIZED;
    case KUDA_ERROR_NOT_SUPPORTED:
    case KUDA_ERROR_NO_BINARY_FOR_GPU:    return CUBLAS_STATUS_NOT_SUPPORTED;
    case KUDA_ERROR_LAUNCH_FAILED:
    case KUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: return CUBLAS_STATUS_EXECUTION_FAILED;
    default:                        return CUBLAS_STATUS_INTERNAL_ERROR;
    }
}

cublasStatus_t cublasCreate_v2(cublasHandle_t *handle)
{
    if (!handle)
        return CUBLAS_STATUS_INVALID_VALUE;
    CUresult r = kuInit(0);
    if (r)
        return to_status(r);
    CUcontext ctx = NULL;
    r = kuCtxGetCurrent(&ctx);
    if (r || !ctx)
        return CUBLAS_STATUS_NOT_INITIALIZED;

    cublasHandle_t h = (cublasHandle_t)calloc(1, sizeof(*h));
    if (!h)
        return CUBLAS_STATUS_ALLOC_FAILED;
    h->ctx = ctx;
    h->stream = NULL; /* default stream */
    h->pm = CUBLAS_POINTER_MODE_HOST;
    h->math = CUBLAS_DEFAULT_MATH;

    /* Bind the operator set.  On the CPU sim the descriptor module is the
     * image; a GPU BSP supplies the same symbol backed by its cubin. */
    r = kuModuleLoadData(&h->mod, (const void *)&kuda_sim_module_ops);
    if (r) {
        free(h);
        return to_status(r);
    }
    r = kuModuleGetFunction(&h->f_gemm_ex, h->mod, "gemm_ex");
    if (r) {
        kuModuleUnload(h->mod);
        free(h);
        return to_status(r);
    }
    *handle = h;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDestroy(cublasHandle_t handle)
{
    if (!handle)
        return CUBLAS_STATUS_INVALID_VALUE;
    /* Unload is a no-op if the owning context is already gone (the core
     * rejects a stale module handle); the handle itself is ours to free. */
    kuModuleUnload(handle->mod);
    free(handle);
    return CUBLAS_STATUS_SUCCESS;
}

/* ---- stream / mode ----------------------------------------------------- */

cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, CUstream stream)
{
    if (!handle)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    /* NULL is NVIDIA's default stream; a bad non-NULL handle is caught at
     * launch time by the core, which owns the live-handle table. */
    handle->stream = stream;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetStream_v2(cublasHandle_t handle, CUstream *stream)
{
    if (!handle)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!stream)
        return CUBLAS_STATUS_INVALID_VALUE;
    *stream = handle->stream;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetPointerMode(cublasHandle_t handle, cublasPointerMode_t mode)
{
    if (!handle)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    if (mode != CUBLAS_POINTER_MODE_HOST && mode != CUBLAS_POINTER_MODE_DEVICE)
        return CUBLAS_STATUS_INVALID_VALUE;
    handle->pm = mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetPointerMode(cublasHandle_t handle, cublasPointerMode_t *mode)
{
    if (!handle)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!mode)
        return CUBLAS_STATUS_INVALID_VALUE;
    *mode = handle->pm;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode)
{
    if (!handle)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    handle->math = mode; /* recorded; FP32 path is unaffected */
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetMathMode(cublasHandle_t handle, cublasMath_t *mode)
{
    if (!handle)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!mode)
        return CUBLAS_STATUS_INVALID_VALUE;
    *mode = handle->math;
    return CUBLAS_STATUS_SUCCESS;
}

/* ---- core launch ------------------------------------------------------- */

/* C[m,n](ldc) = alpha*op(A)*op(B) + beta*C, column-major, one kernel. */
static cublasStatus_t gemm_ex_launch(cublasHandle_t h, int opA, int opB,
                                     int m, int n, int k, float alpha,
                                     CUdeviceptr A, int lda, CUdeviceptr B,
                                     int ldb, float beta, CUdeviceptr C, int ldc)
{
    int total = m * n;
    unsigned grid = (unsigned)((total + KUBLAS_BLOCK - 1) / KUBLAS_BLOCK);
    void *p[13] = { &alpha, &A,  &lda, &opA, &B,  &ldb, &opB,
                    &beta,  &C,  &ldc, &m,   &n,  &k };
    CUresult r = kuLaunchKernel(h->f_gemm_ex, grid, 1, 1, KUBLAS_BLOCK, 1, 1,
                                0, h->stream, p, NULL);
    return to_status(r);
}

cublasStatus_t cublasSgemm_v2(cublasHandle_t handle, cublasOperation_t transa,
                              cublasOperation_t transb, int m, int n, int k,
                              const float *alpha, const float *A, int lda,
                              const float *B, int ldb, const float *beta,
                              float *C, int ldc)
{
    if (!handle)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (handle->pm != CUBLAS_POINTER_MODE_HOST)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (transa == CUBLAS_OP_C || transb == CUBLAS_OP_C)
        return CUBLAS_STATUS_NOT_SUPPORTED; /* complex transpose unsupported */
    if (m < 0 || n < 0 || k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0)
        return CUBLAS_STATUS_SUCCESS; /* empty output */
    if (!A || !B || !C)
        return CUBLAS_STATUS_INVALID_VALUE;

    return gemm_ex_launch(handle, (int)transa, (int)transb, m, n, k, *alpha,
                          (CUdeviceptr)(uintptr_t)A, lda,
                          (CUdeviceptr)(uintptr_t)B, ldb, *beta,
                          (CUdeviceptr)(uintptr_t)C, ldc);
}

/* Shared front-end validation for the batched level-3 calls: the same cuBLAS
 * contract as cublasSgemm_v2 plus batchCount, host pointer mode and the array
 * of matrix pointers.  Returns a status; on SUCCESS the caller loops. */
static cublasStatus_t gemm_batched_check(cublasHandle_t handle,
                                         cublasOperation_t transa,
                                         cublasOperation_t transb, int m, int n,
                                         int k, const float *alpha,
                                         const float *beta, int lda, int ldb,
                                         int ldc, int batchCount)
{
    if (!handle)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (handle->pm != CUBLAS_POINTER_MODE_HOST)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (transa == CUBLAS_OP_C || transb == CUBLAS_OP_C)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (m < 0 || n < 0 || k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0 ||
        batchCount < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSgemmBatched(cublasHandle_t handle, cublasOperation_t transa,
                                  cublasOperation_t transb, int m, int n, int k,
                                  const float *alpha, const float *Aarray[],
                                  int lda, const float *Barray[], int ldb,
                                  const float *beta, float *Carray[], int ldc,
                                  int batchCount)
{
    cublasStatus_t chk = gemm_batched_check(handle, transa, transb, m, n, k,
                                            alpha, beta, lda, ldb, ldc, batchCount);
    if (chk != CUBLAS_STATUS_SUCCESS)
        return chk;
    if (m == 0 || n == 0)
        return CUBLAS_STATUS_SUCCESS; /* empty output */
    if (batchCount == 0)
        return CUBLAS_STATUS_SUCCESS; /* no-op: nothing to iterate */
    if (!Aarray || !Barray || !Carray)
        return CUBLAS_STATUS_INVALID_VALUE;
    for (int i = 0; i < batchCount; i++) {
        const float *A = Aarray[i];
        const float *B = Barray[i];
        float *C = Carray[i];
        if (!A || !B || !C)
            return CUBLAS_STATUS_INVALID_VALUE;
        cublasStatus_t st = gemm_ex_launch(handle, (int)transa, (int)transb, m, n,
                                           k, *alpha,
                                           (CUdeviceptr)(uintptr_t)A, lda,
                                           (CUdeviceptr)(uintptr_t)B, ldb, *beta,
                                           (CUdeviceptr)(uintptr_t)C, ldc);
        if (st != CUBLAS_STATUS_SUCCESS)
            return st;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t handle,
                                  cublasOperation_t transa,
                                  cublasOperation_t transb, int m, int n, int k,
                                  const float *alpha, const float *A, int lda,
                                  long long int strideA, const float *B, int ldb,
                                  long long int strideB, const float *beta,
                                  float *C, int ldc, long long int strideC,
                                  int batchCount)
{
    cublasStatus_t chk = gemm_batched_check(handle, transa, transb, m, n, k,
                                            alpha, beta, lda, ldb, ldc, batchCount);
    if (chk != CUBLAS_STATUS_SUCCESS)
        return chk;
    if (m == 0 || n == 0)
        return CUBLAS_STATUS_SUCCESS; /* empty output */
    if (batchCount == 0)
        return CUBLAS_STATUS_SUCCESS; /* no-op: nothing to iterate */
    if (!A || !B || !C)
        return CUBLAS_STATUS_INVALID_VALUE;
    for (int i = 0; i < batchCount; i++) {
        /* strides are counted in elements; offsets stay in 64-bit to avoid
         * overflow before the pointer add */
        const float *Ai = A + (long long)i * strideA;
        const float *Bi = B + (long long)i * strideB;
        float *Ci = C + (long long)i * strideC;
        cublasStatus_t st = gemm_ex_launch(handle, (int)transa, (int)transb, m, n,
                                           k, *alpha,
                                           (CUdeviceptr)(uintptr_t)Ai, lda,
                                           (CUdeviceptr)(uintptr_t)Bi, ldb, *beta,
                                           (CUdeviceptr)(uintptr_t)Ci, ldc);
        if (st != CUBLAS_STATUS_SUCCESS)
            return st;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSgemv_v2(cublasHandle_t handle, cublasOperation_t trans,
                              int m, int n, const float *alpha, const float *A,
                              int lda, const float *x, int incx,
                              const float *beta, float *y, int incy)
{
    if (!handle)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (handle->pm != CUBLAS_POINTER_MODE_HOST)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (trans == CUBLAS_OP_C)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (m < 0 || n < 0 || lda <= 0 || incx == 0 || incy == 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    /* The general kernel walks a contiguous column, so strided vectors would
     * need a dedicated twin; reject rather than read the wrong elements. */
    if (incx != 1 || incy != 1)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (m == 0)
        return CUBLAS_STATUS_SUCCESS; /* empty y */
    if (!A || !x || !y)
        return CUBLAS_STATUS_INVALID_VALUE;

    /* y[m] = alpha*op(A)[m,n]*x[n] + beta*y[m]: a matrix-vector is GEMM with
     * n=1, x as an (n x 1) column (ldb = n) and y as an (m x 1) column. */
    return gemm_ex_launch(handle, (int)trans, (int)CUBLAS_OP_N, m, 1, n, *alpha,
                          (CUdeviceptr)(uintptr_t)A, lda,
                          (CUdeviceptr)(uintptr_t)x, n > 0 ? n : 1, *beta,
                          (CUdeviceptr)(uintptr_t)y, m);
}

cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t transa,
                            cublasOperation_t transb, int m, int n, int k,
                            const void *alpha, const void *A, cudaDataType_t Atype,
                            int lda, const void *B, cudaDataType_t Btype, int ldb,
                            const void *beta, void *C, cudaDataType_t Ctype,
                            int ldc, cublasComputeType_t computeType,
                            cublasGemmAlgo_t algo)
{
    (void)algo;
    if (!handle)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    /* FP32 only, in and out, with a 32-bit accumulate. */
    if (Atype != CUDA_R_32F || Btype != CUDA_R_32F || Ctype != CUDA_R_32F)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (computeType != CUBLAS_COMPUTE_32F &&
        computeType != CUBLAS_COMPUTE_32F_PEDANTIC &&
        computeType != CUBLAS_COMPUTE_32F_FAST_TF32)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    return cublasSgemm_v2(handle, transa, transb, m, n, k,
                          (const float *)alpha, (const float *)A, lda,
                          (const float *)B, ldb, (const float *)beta,
                          (float *)C, ldc);
}

const char *cublasGetStatusString(cublasStatus_t status)
{
    switch (status) {
    case CUBLAS_STATUS_SUCCESS:          return "success";
    case CUBLAS_STATUS_NOT_INITIALIZED:  return "not initialized";
    case CUBLAS_STATUS_ALLOC_FAILED:     return "resource allocation failed";
    case CUBLAS_STATUS_INVALID_VALUE:    return "invalid value";
    case CUBLAS_STATUS_ARCH_MISMATCH:    return "architecture mismatch";
    case CUBLAS_STATUS_MAPPING_ERROR:    return "mapping error";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "execution failed";
    case CUBLAS_STATUS_INTERNAL_ERROR:   return "internal error";
    case CUBLAS_STATUS_NOT_SUPPORTED:    return "not supported";
    case CUBLAS_STATUS_LICENSE_ERROR:    return "license error";
    default:                             return "unrecognized status";
    }
}
