/*
 * scale_f32.cu - in-place x[i] *= scale[0] (scalar broadcast).
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

__global__ void scale_f32(float *x, const float *scale, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    x[i] *= *scale;
}

#ifdef __cplusplus
}
#endif
