/*
 * rms_add_scale.cu - y = (r + gamma * x / rms(x)) * scale[0].
 * Matches the k_rms_add_scale fallback: k_rms_add(x, g, r, y, ...);
 * k_scale(y, s, rows * cols).  One thread per row (legacy path).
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

__global__ void rms_add_scale(const float *x, const float *gamma,
                              const float *r, const float *scale, float *y,
                              int rows, int cols, float eps)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    const float *xr = x + (size_t)row * cols;
    const float *rr = r + (size_t)row * cols;
    float *yr = y + (size_t)row * cols;
    float s = *scale;

    float ss = 0.0f;
    for (int j = 0; j < cols; j++)
        ss += xr[j] * xr[j];
    float inv = 1.0f / sqrtf(ss / (float)cols + eps);
    for (int j = 0; j < cols; j++)
        yr[j] = (rr[j] + gamma[j] * xr[j] * inv) * s;
}

#ifdef __cplusplus
}
#endif
