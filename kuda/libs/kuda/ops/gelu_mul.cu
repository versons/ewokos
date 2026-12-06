/*
 * gelu_mul.cu - h[i] = gelu(g[i]) * u[i] (fused GLU gate, tanh-approx GELU).
 * Matches the k_gelu_mul fallback: k_gelu(g, n); k_mul(g, u, h, n).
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

__device__ static inline float gelu_mul1(float v)
{
    float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
    return 0.5f * v * (1.0f + tanhf(inner));
}

__global__ void gelu_mul(const float *g, const float *u, float *h, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    h[i] = gelu_mul1(g[i]) * u[i];
}

#ifdef __cplusplus
}
#endif
