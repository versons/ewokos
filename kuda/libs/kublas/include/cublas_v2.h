/*
 * cublas_v2.h - KUBLAS: a cuBLAS-compatible thin shell over the KUDA ops.
 *
 * Types, enum values and the FP32 GEMM/GEMV signatures follow NVIDIA's
 * cublas_v2.h so cuBLAS-shaped sources compile unchanged against libkublas.a.
 * Every matrix argument is a device pointer: on the CPU sim backend a
 * CUdeviceptr is a host address, so the `float *` convention is accepted and
 * carried through to the kernel parameter window verbatim.
 *
 * Scope (M0): the column-major FP32 level that LLM linear layers and the
 * common cuBLAS call sites need -- cublasSgemm, cublasSgemv and cublasGemmEx
 * (R_32F only).  All of them dispatch to the general column-major gemm_ex
 * kernel, so arbitrary transpose flags, alpha/beta and leading dimensions are
 * honored.  Host pointer mode is required (device-mode scalars return
 * NOT_SUPPORTED).  Not implemented: half/bfloat64/int8 types, batched and
 * strided-batched variants, gem3m, the level-1/2 routines beyond Sgemv,
 * math-mode effects.  Those return CUBLAS_STATUS_NOT_SUPPORTED at the seam.
 */
#ifndef __cublas_v2_h__
#define __cublas_v2_h__

#include <kuda.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KUBLAS_VERSION 12000

typedef enum {
    CUBLAS_STATUS_SUCCESS          = 0,
    CUBLAS_STATUS_NOT_INITIALIZED  = 1,
    CUBLAS_STATUS_ALLOC_FAILED     = 3,
    CUBLAS_STATUS_INVALID_VALUE    = 7,
    CUBLAS_STATUS_ARCH_MISMATCH    = 8,
    CUBLAS_STATUS_MAPPING_ERROR    = 11,
    CUBLAS_STATUS_EXECUTION_FAILED = 13,
    CUBLAS_STATUS_INTERNAL_ERROR   = 14,
    CUBLAS_STATUS_NOT_SUPPORTED    = 16,
    CUBLAS_STATUS_LICENSE_ERROR    = 17
} cublasStatus_t;

typedef struct cublasContext *cublasHandle_t;

typedef enum {
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_OP_C = 2
} cublasOperation_t;

typedef enum {
    CUBLAS_POINTER_MODE_HOST   = 0,
    CUBLAS_POINTER_MODE_DEVICE = 1
} cublasPointerMode_t;

typedef enum {
    CUBLAS_DEFAULT_MATH                      = 0x000,
    CUBLAS_PEDANTIC_MATH                     = 0x0100,
    CUBLAS_TF32_TENSOR_OP_MATH               = 0x001,
    CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION = 0x0200
} cublasMath_t;

/* cudaDataType subset (NVIDIA values) recognized by cublasGemmEx. */
typedef enum {
    CUDA_R_16F  = 2,
    CUDA_R_32F  = 0,
    CUDA_R_64F  = 1,
    CUDA_R_16BF = 14,
    CUDA_R_32I  = 10,
    CUDA_R_8I   = 3
} cudaDataType_t;

typedef enum {
    CUBLAS_COMPUTE_32F             = 68,
    CUBLAS_COMPUTE_32F_PEDANTIC    = 69,
    CUBLAS_COMPUTE_32F_FAST_TF32   = 77,
    CUBLAS_COMPUTE_16F             = 70
} cublasComputeType_t;

typedef enum {
    CUBLAS_GEMM_DEFAULT        = -1,
    CUBLAS_GEMM_ALGO0          = 0,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP = CUBLAS_GEMM_DEFAULT
} cublasGemmAlgo_t;

/* ---- lifecycle / stream / mode ---------------------------------------- */
cublasStatus_t cublasCreate_v2(cublasHandle_t *handle);
cublasStatus_t cublasDestroy(cublasHandle_t handle);
cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, CUstream stream);
cublasStatus_t cublasGetStream_v2(cublasHandle_t handle, CUstream *stream);
cublasStatus_t cublasSetPointerMode(cublasHandle_t handle, cublasPointerMode_t mode);
cublasStatus_t cublasGetPointerMode(cublasHandle_t handle, cublasPointerMode_t *mode);
cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode);
cublasStatus_t cublasGetMathMode(cublasHandle_t handle, cublasMath_t *mode);

/* ---- level 2/3 (column-major, host scalars) --------------------------- */
cublasStatus_t cublasSgemv_v2(cublasHandle_t handle, cublasOperation_t trans,
                              int m, int n, const float *alpha, const float *A,
                              int lda, const float *x, int incx,
                              const float *beta, float *y, int incy);
cublasStatus_t cublasSgemm_v2(cublasHandle_t handle, cublasOperation_t transa,
                              cublasOperation_t transb, int m, int n, int k,
                              const float *alpha, const float *A, int lda,
                              const float *B, int ldb, const float *beta,
                              float *C, int ldc);
/* Batched level 3 (M0): batchCount independent GEMMs, host scalars only.
 * SgemmBatched takes a host array of device matrix pointers; SgemmStridedBatched
 * walks one buffer per operand by a per-matrix element stride.  Both are the
 * shell looping gemm_ex; they add no new kernel. */
cublasStatus_t cublasSgemmBatched(cublasHandle_t handle, cublasOperation_t transa,
                                  cublasOperation_t transb, int m, int n, int k,
                                  const float *alpha, const float *Aarray[],
                                  int lda, const float *Barray[], int ldb,
                                  const float *beta, float *Carray[], int ldc,
                                  int batchCount);
cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t handle,
                                  cublasOperation_t transa,
                                  cublasOperation_t transb, int m, int n, int k,
                                  const float *alpha, const float *A, int lda,
                                  long long int strideA, const float *B, int ldb,
                                  long long int strideB, const float *beta,
                                  float *C, int ldc, long long int strideC,
                                  int batchCount);
cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t transa,
                            cublasOperation_t transb, int m, int n, int k,
                            const void *alpha, const void *A, cudaDataType_t Atype,
                            int lda, const void *B, cudaDataType_t Btype, int ldb,
                            const void *beta, void *C, cudaDataType_t Ctype,
                            int ldc, cublasComputeType_t computeType,
                            cublasGemmAlgo_t algo);

const char *cublasGetStatusString(cublasStatus_t status);

/* plain-name aliases, matching NVIDIA's header convention */
#define cublasCreate    cublasCreate_v2
#define cublasSetStream cublasSetStream_v2
#define cublasGetStream cublasGetStream_v2
#define cublasSgemv     cublasSgemv_v2
#define cublasSgemm     cublasSgemm_v2

#ifdef __cplusplus
}
#endif

#endif /* __cublas_v2_h__ */
