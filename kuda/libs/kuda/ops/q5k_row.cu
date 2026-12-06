/*
 * q5k_row.cu - dequantize one row of a Q5_K [K, N] tensor to fp32 y[K]
 * (gemma4 ple embedding lookup).  One thread per 256-weight super-block.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 * Block layout (176 B/256 weights): d@0, dmin@2, scales@4, qh@16, ql@48 —
 * matches ggml block_q5_K / deq_q5_k in the llm gguf reader.
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include "quant.h"

#ifdef __cplusplus
extern "C" {
#endif

__global__ void q5k_row(const uint8_t *W, float *y, int row, int K)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int nb = K / 256;
    if (b >= nb)
        return;
    const uint8_t *blk = W + ((size_t)row * nb + b) * 176;
    float d = qk_h2f(qk_rd16(blk));
    float dmin = qk_h2f(qk_rd16(blk + 2));
    const uint8_t *sc = blk + 4;
    const uint8_t *qh = blk + 16;
    const uint8_t *qs = blk + 48;
    float *yb = y + b * 256;
    for (int j = 0; j < 8; j++) {
        float s, m;
        qk_scale_min(sc, j, &s, &m);
        float ds = d * s, mm = dmin * m;
        const uint8_t *q = qs + (j / 2) * 32;
        for (int l = 0; l < 32; l++) {
            uint32_t v = (j & 1) ? (q[l] >> 4) : (q[l] & 0xF);
            v |= ((uint32_t)(qh[l] >> j) & 1u) << 4;
            yb[j * 32 + l] = ds * (float)v - mm;
        }
    }
}

#ifdef __cplusplus
}
#endif
