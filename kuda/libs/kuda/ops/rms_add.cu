/*
 * rms_add.cu - fused residual add + RMSNorm: y = r + gamma * x / rms(x).
 * Matches the k_rms_add fallback: k_rms(x, g, y, rows, cols); k_add(r, y, y).
 * One thread per row (legacy path; correct under any 1D config covering
 * rows threads).  Single source: nvcc -arch=sm_87 -cubin (GPU) or
 * cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <stdint.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

__global__ void rms_add(const float *x, const float *gamma, const float *r,
                        float *y, int rows, int cols, float eps)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    const float *xr = x + (size_t)row * cols;
    const float *rr = r + (size_t)row * cols;
    float *yr = y + (size_t)row * cols;

    float ss = 0.0f;
    for (int j = 0; j < cols; j++)
        ss += xr[j] * xr[j];
    float inv = 1.0f / sqrtf(ss / (float)cols + eps);
    for (int j = 0; j < cols; j++)
        yr[j] = rr[j] + gamma[j] * xr[j] * inv;
}

#ifdef __cplusplus
}
#endif
