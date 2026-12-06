/*
 * rms_add_scale_norm.cu - dual-output fusion:
 *   y  = (r + gamma * x / rms(x)) * scale[0]
 *   y2 = g2 * y / rms(y)
 * Matches the k_rms_add_scale_norm fallback: k_rms_add_scale(x, g, r, s, y);
 * k_rms(y, g2, y2).  One thread per row (legacy path).
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <stdint.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

__global__ void rms_add_scale_norm(const float *x, const float *gamma,
                                   const float *r, const float *scale,
                                   float *y, const float *g2, float *y2,
                                   int rows, int cols, float eps)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    const float *xr = x + (size_t)row * cols;
    const float *rr = r + (size_t)row * cols;
    float *yr = y + (size_t)row * cols;
    float *y2r = y2 + (size_t)row * cols;
    float s = *scale;

    float ss = 0.0f;
    for (int j = 0; j < cols; j++)
        ss += xr[j] * xr[j];
    float inv = 1.0f / sqrtf(ss / (float)cols + eps);
    for (int j = 0; j < cols; j++)
        yr[j] = (rr[j] + gamma[j] * xr[j] * inv) * s;

    float ss2 = 0.0f;
    for (int j = 0; j < cols; j++)
        ss2 += yr[j] * yr[j];
    float inv2 = 1.0f / sqrtf(ss2 / (float)cols + eps);
    for (int j = 0; j < cols; j++)
        y2r[j] = g2[j] * yr[j] * inv2;
}

#ifdef __cplusplus
}
#endif
