/*
 * sim_kernels.c - sim module descriptor for the built-in operator set.
 *
 * Each entry binds a kernel name to its C twin (compiled from the same .cu
 * source nvcc uses) plus an invoker that unpacks the cbank0 parameter window
 * packed by kuLaunchKernel.  Offsets follow KUDA's natural-alignment rule in
 * declaration order and MUST match param_size[] below; the core rebuilds the
 * same layout into cubin_image at kuModuleLoadData time.
 */
#include <kuda_sim.h>
#include <stdint.h>
#include <string.h>
#include "kernels.h"
#include "perf_kernels.h"

static uint64_t rd64(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static uint32_t rd32(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static float rdflt(const uint8_t *p)
{
    float v;
    memcpy(&v, p, 4);
    return v;
}

#define PTR(b, off, T) ((T)(uintptr_t)rd64((b) + (off)))
#define INT(b, off)    ((int)rd32((b) + (off)))

/* vec_add(a@0, b@8, c@16, n@24) */
static void inv_vec_add(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    vec_add(PTR(b, 0, const float *), PTR(b, 8, const float *),
            PTR(b, 16, float *), INT(b, 24));
}

/* gemm(A@0, B@8, bias@16, C@24, M@32, N@36, K@40) */
static void inv_gemm(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    gemm(PTR(b, 0, const float *), PTR(b, 8, const float *),
         PTR(b, 16, const float *), PTR(b, 24, float *),
         INT(b, 32), INT(b, 36), INT(b, 40));
}

/* gemm_ex(alpha@0, A@8, lda@16, opA@20, B@24, ldb@32, opB@36,
 *         beta@40, C@48, ldc@56, m@60, n@64, k@68) */
static void inv_gemm_ex(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    gemm_ex(rdflt(b + 0), PTR(b, 8, const float *), INT(b, 16), INT(b, 20),
            PTR(b, 24, const float *), INT(b, 32), INT(b, 36),
            rdflt(b + 40), PTR(b, 48, float *), INT(b, 56),
            INT(b, 60), INT(b, 64), INT(b, 68));
}

/* layernorm(x@0, gamma@8, beta@16, y@24, rows@32, cols@36, eps@40) */
static void inv_layernorm(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    layernorm(PTR(b, 0, const float *), PTR(b, 8, const float *),
              PTR(b, 16, const float *), PTR(b, 24, float *),
              INT(b, 32), INT(b, 36), rdflt(b + 40));
}

/* softmax(x@0, y@8, rows@16, cols@20) */
static void inv_softmax(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    softmax(PTR(b, 0, const float *), PTR(b, 8, float *),
            INT(b, 16), INT(b, 20));
}

/* gelu(x@0, n@8) */
static void inv_gelu(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    gelu(PTR(b, 0, float *), INT(b, 8));
}

/* rmsnorm(x@0, gamma@8, y@16, rows@24, cols@28, eps@32) */
static void inv_rmsnorm(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    rmsnorm(PTR(b, 0, const float *), PTR(b, 8, const float *),
            PTR(b, 16, float *), INT(b, 24), INT(b, 28), rdflt(b + 32));
}

/* rope(x@0, rows@8, cols@12, heads@16, pos0@20, base@24) */
static void inv_rope(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    rope(PTR(b, 0, float *), INT(b, 8), INT(b, 12), INT(b, 16), INT(b, 20),
         rdflt(b + 24));
}

/* vec_mul(a@0, b@8, c@16, n@24) */
static void inv_vec_mul(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    vec_mul(PTR(b, 0, const float *), PTR(b, 8, const float *),
            PTR(b, 16, float *), INT(b, 24));
}

/* silu(x@0, n@8) */
static void inv_silu(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    silu(PTR(b, 0, float *), INT(b, 8));
}

/* gemv(W@0, x@8, bias@16, y@24, N@32, K@36) */
static void inv_gemv(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    gemv(PTR(b, 0, const float *), PTR(b, 8, const float *),
         PTR(b, 16, const float *), PTR(b, 24, float *), INT(b, 32), INT(b, 36));
}

/* attention_decode(q@0, K@8, V@16, out@24, heads@32, hd@36, plen@40,
 *                  maxpos@44, scale@48) */
static void inv_attention_decode(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    attention_decode(PTR(b, 0, const float *), PTR(b, 8, const float *),
                     PTR(b, 16, const float *), PTR(b, 24, float *),
                     INT(b, 32), INT(b, 36), INT(b, 40), INT(b, 44),
                     rdflt(b + 48));
}

/* tiled_gemm / wmma_gemm share the gemm ABI (pointers 8B, ints 4B); the
 * wmma A/B pointers carry fp16 bits, unpacked as uint16_t by the twin.  Both
 * twins compute the full matrix per call, hence WHOLE_LAUNCH below. */
static void inv_tiled_gemm(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    tiled_gemm(PTR(b, 0, const float *), PTR(b, 8, const float *),
               PTR(b, 16, const float *), PTR(b, 24, float *),
               INT(b, 32), INT(b, 36), INT(b, 40));
}

static void inv_wmma_gemm(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    wmma_gemm(PTR(b, 0, const uint16_t *), PTR(b, 8, const uint16_t *),
              PTR(b, 16, const float *), PTR(b, 24, float *),
              INT(b, 32), INT(b, 36), INT(b, 40));
}

/* vadd(a@0, b@8, c@16) - vectorAdd smoke kernel, no bounds check; the app
 * launches exactly N threads, so vec_add with an unbounded n is equivalent. */
static void inv_vadd(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    vec_add(PTR(b, 0, const float *), PTR(b, 8, const float *),
            PTR(b, 16, float *), 0x7fffffff);
}

/* q4k_gemv / q6k_gemv(W@0, x@8, y@16, N@24, K@28) */
static void inv_q4k_gemv(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q4k_gemv(PTR(b, 0, const uint8_t *), PTR(b, 8, const float *),
             PTR(b, 16, float *), INT(b, 24), INT(b, 28));
}

static void inv_q4k_gemvr(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q4k_gemvr(PTR(b, 0, const uint8_t *), PTR(b, 8, const float *),
              PTR(b, 16, float *), INT(b, 24), INT(b, 28));
}

static void inv_q6k_gemv(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q6k_gemv(PTR(b, 0, const uint8_t *), PTR(b, 8, const float *),
             PTR(b, 16, float *), INT(b, 24), INT(b, 28));
}

static void inv_q6k_gemvr(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q6k_gemvr(PTR(b, 0, const uint8_t *), PTR(b, 8, const float *),
              PTR(b, 16, float *), INT(b, 24), INT(b, 28));
}

/* q4k_row / q6k_row(W@0, y@8, row@16, K@20) */
static void inv_q4k_row(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q4k_row(PTR(b, 0, const uint8_t *), PTR(b, 8, float *),
            INT(b, 16), INT(b, 20));
}

static void inv_q4k_rowr(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q4k_rowr(PTR(b, 0, const uint8_t *), PTR(b, 8, float *),
             INT(b, 16), INT(b, 20));
}

static void inv_q6k_row(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q6k_row(PTR(b, 0, const uint8_t *), PTR(b, 8, float *),
            INT(b, 16), INT(b, 20));
}

static void inv_q6k_rowr(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q6k_rowr(PTR(b, 0, const uint8_t *), PTR(b, 8, float *),
             INT(b, 16), INT(b, 20));
}

/* q5k_row(W@0, y@8, row@16, K@20) */
static void inv_q5k_row(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q5k_row(PTR(b, 0, const uint8_t *), PTR(b, 8, float *),
            INT(b, 16), INT(b, 20));
}

/* scale_f32(x@0, scale@8, n@16) */
static void inv_scale_f32(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    scale_f32(PTR(b, 0, float *), PTR(b, 8, const float *), INT(b, 16));
}

/* rms_add(x@0, gamma@8, r@16, y@24, rows@32, cols@36, eps@40) */
static void inv_rms_add(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    rms_add(PTR(b, 0, const float *), PTR(b, 8, const float *),
            PTR(b, 16, const float *), PTR(b, 24, float *),
            INT(b, 32), INT(b, 36), rdflt(b + 40));
}

/* gelu_mul(g@0, u@8, h@16, n@24) */
static void inv_gelu_mul(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    gelu_mul(PTR(b, 0, const float *), PTR(b, 8, const float *),
             PTR(b, 16, float *), INT(b, 24));
}

/* rms_add_scale(x@0, g@8, r@16, s@24, y@32, rows@40, cols@44, eps@48) */
static void inv_rms_add_scale(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    rms_add_scale(PTR(b, 0, const float *), PTR(b, 8, const float *),
                  PTR(b, 16, const float *), PTR(b, 24, const float *),
                  PTR(b, 32, float *), INT(b, 40), INT(b, 44), rdflt(b + 48));
}

/* rms_add_scale_norm(x@0, g@8, r@16, s@24, y@32, g2@40, y2@48,
                      rows@56, cols@60, eps@64) */
static void inv_rms_add_scale_norm(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    rms_add_scale_norm(PTR(b, 0, const float *), PTR(b, 8, const float *),
                       PTR(b, 16, const float *), PTR(b, 24, const float *),
                       PTR(b, 32, float *), PTR(b, 40, const float *),
                       PTR(b, 48, float *), INT(b, 56), INT(b, 60),
                       rdflt(b + 64));
}

/* rope_neox(x@0, rows@8, cols@12, heads@16, pos0@20, base@24) */
static void inv_rope_neox(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    rope_neox(PTR(b, 0, float *), INT(b, 8), INT(b, 12), INT(b, 16),
              INT(b, 20), rdflt(b + 24));
}

/* rope_neox_scaled(x@0, rows@8, cols@12, heads@16, pos0@20, base@24, ff@32) */
static void inv_rope_neox_scaled(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    rope_neox_scaled(PTR(b, 0, float *), INT(b, 8), INT(b, 12), INT(b, 16),
                     INT(b, 20), rdflt(b + 24), PTR(b, 32, const float *));
}

/* rope_scaled(x@0, rows@8, cols@12, heads@16, pos0@20, base@24, ff@32) */
static void inv_rope_scaled(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    rope_scaled(PTR(b, 0, float *), INT(b, 8), INT(b, 12), INT(b, 16),
                INT(b, 20), rdflt(b + 24), PTR(b, 32, const float *));
}

/* attention_decode_gqa(q@0, K@8, V@16, out@24, heads@32, kv_heads@36,
 *                      hd@40, plen@44, maxpos@48, scale@52) */
static void inv_attention_decode_gqa(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    attention_decode_gqa(PTR(b, 0, const float *), PTR(b, 8, const float *),
                         PTR(b, 16, const float *), PTR(b, 24, float *),
                         INT(b, 32), INT(b, 36), INT(b, 40), INT(b, 44),
                         INT(b, 48), rdflt(b + 52));
}

/* attention_decode_gqa_sc(... scale@52, softcap@56) */
static void inv_attention_decode_gqa_sc(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    attention_decode_gqa_sc(PTR(b, 0, const float *), PTR(b, 8, const float *),
                            PTR(b, 16, const float *), PTR(b, 24, float *),
                            INT(b, 32), INT(b, 36), INT(b, 40), INT(b, 44),
                            INT(b, 48), rdflt(b + 52), rdflt(b + 56));
}

static void inv_attention_decode_gqa2(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    attention_decode_gqa2(PTR(b, 0, const float *), PTR(b, 8, const float *),
                          PTR(b, 16, const float *), PTR(b, 24, float *),
                          INT(b, 32), INT(b, 36), INT(b, 40), INT(b, 44),
                          INT(b, 48), rdflt(b + 52));
}

static void inv_attention_decode_gqa3(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    attention_decode_gqa3(PTR(b, 0, const float *), PTR(b, 8, const float *),
                          PTR(b, 16, const float *), PTR(b, 24, float *),
                          INT(b, 32), INT(b, 36), INT(b, 40), INT(b, 44),
                          INT(b, 48), rdflt(b + 52));
}

/* q4k_gemv3 / q6k_gemv3(W0@0, y0@8, N0@16, W1@24, y1@32, N1@40, W2@48, y2@56,
 *                       N2@64, x@72, K@80) */
static void inv_q4k_gemv3(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q4k_gemv3(PTR(b, 0, const uint8_t *), PTR(b, 8, float *), INT(b, 16),
              PTR(b, 24, const uint8_t *), PTR(b, 32, float *), INT(b, 40),
              PTR(b, 48, const uint8_t *), PTR(b, 56, float *), INT(b, 64),
              PTR(b, 72, const float *), INT(b, 80));
}

static void inv_q4k_gemv3r(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q4k_gemv3r(PTR(b, 0, const uint8_t *), PTR(b, 8, float *), INT(b, 16),
               PTR(b, 24, const uint8_t *), PTR(b, 32, float *), INT(b, 40),
               PTR(b, 48, const uint8_t *), PTR(b, 56, float *), INT(b, 64),
               PTR(b, 72, const float *), INT(b, 80));
}

/* q4k_gemv2r(W@0, x@8, y@16, N@24, K@28) */
static void inv_q4k_gemv2r(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q4k_gemv2r(PTR(b, 0, const uint8_t *), PTR(b, 8, const float *),
               PTR(b, 16, float *), INT(b, 24), INT(b, 28));
}

/* q4k_gemvc3r(W@0, x@8, y@16, N@24, K@28) */
static void inv_q4k_gemvc3r(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q4k_gemvc3r(PTR(b, 0, const uint8_t *), PTR(b, 8, const float *),
                PTR(b, 16, float *), INT(b, 24), INT(b, 28));
}

#define T6_INV(nm, fn) \
static void inv_##nm(const void *packed) \
{ \
    const uint8_t *b = (const uint8_t *)packed; \
    fn(PTR(b, 0, const uint8_t *), PTR(b, 8, const float *), \
       PTR(b, 16, float *), INT(b, 24), INT(b, 28)); \
}
T6_INV(q6k_gemv2r, q6k_gemv2r)
T6_INV(q6k_gemvc3r, q6k_gemvc3r)

#define MX_INV(nm, fn) \
static void inv_##nm(const void *packed) \
{ \
    const uint8_t *b = (const uint8_t *)packed; \
    fn(PTR(b, 0, const uint8_t *), PTR(b, 8, const float *), \
       PTR(b, 16, float *), INT(b, 24), INT(b, 28)); \
}
MX_INV(q4k_gemvc6r, q4k_gemvc6r)
MX_INV(q4k_gemvc8r, q4k_gemvc8r)
MX_INV(q4k_gemvc7r, q4k_gemvc7r)
MX_INV(q6k_gemvc6r, q6k_gemvc6r)
MX_INV(q6k_gemvc8r, q6k_gemvc8r)
MX_INV(q6k_gemvc7r, q6k_gemvc7r)

/* add_rmsnorm_rows(a@0, b@8, s@16, gamma@24, y@32, cols@40, eps@44) */
static void inv_add_rmsnorm_rows(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    add_rmsnorm_rows(PTR(b, 0, const float *), PTR(b, 8, const float *),
                     PTR(b, 16, float *), PTR(b, 24, const float *),
                     PTR(b, 32, float *), INT(b, 40), rdflt(b + 44));
}

/* attention_decode_gqa_rows(q@0, K@8, V@16, out@24, heads@32, kv@36, hd@40,
 * plen@44, maxpos@48, scale@52) */
static void inv_attention_decode_gqa_rows(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    attention_decode_gqa_rows(PTR(b, 0, const float *), PTR(b, 8, const float *),
                              PTR(b, 16, const float *), PTR(b, 24, float *),
                              INT(b, 32), INT(b, 36), INT(b, 40), INT(b, 44),
                              INT(b, 48), rdflt(b + 52));
}

static void inv_q4k_gemv3r_rope(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q4k_gemv3r_rope(PTR(b, 0, const uint8_t *), PTR(b, 8, float *), INT(b, 16),
                    PTR(b, 24, const uint8_t *), PTR(b, 32, float *), INT(b, 40),
                    PTR(b, 48, const uint8_t *), PTR(b, 56, float *), INT(b, 64),
                    PTR(b, 72, const float *), INT(b, 80),
                    PTR(b, 88, const float *), INT(b, 96));
}

static void inv_q6k_gemv3(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q6k_gemv3(PTR(b, 0, const uint8_t *), PTR(b, 8, float *), INT(b, 16),
              PTR(b, 24, const uint8_t *), PTR(b, 32, float *), INT(b, 40),
              PTR(b, 48, const uint8_t *), PTR(b, 56, float *), INT(b, 64),
              PTR(b, 72, const float *), INT(b, 80));
}

static void inv_q6k_gemv3r(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q6k_gemv3r(PTR(b, 0, const uint8_t *), PTR(b, 8, float *), INT(b, 16),
               PTR(b, 24, const uint8_t *), PTR(b, 32, float *), INT(b, 40),
               PTR(b, 48, const uint8_t *), PTR(b, 56, float *), INT(b, 64),
               PTR(b, 72, const float *), INT(b, 80));
}

static void inv_q4q6k_gemv3r(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q4q6k_gemv3r(PTR(b, 0, const uint8_t *), PTR(b, 8, float *), INT(b, 16),
                 PTR(b, 24, const uint8_t *), PTR(b, 32, float *), INT(b, 40),
                 PTR(b, 48, const uint8_t *), PTR(b, 56, float *), INT(b, 64),
                 PTR(b, 72, const float *), INT(b, 80));
}

static void inv_q4q6k_gemv3r_rope(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q4q6k_gemv3r_rope(PTR(b, 0, const uint8_t *), PTR(b, 8, float *), INT(b, 16),
                      PTR(b, 24, const uint8_t *), PTR(b, 32, float *), INT(b, 40),
                      PTR(b, 48, const uint8_t *), PTR(b, 56, float *), INT(b, 64),
                      PTR(b, 72, const float *), INT(b, 80),
                      PTR(b, 88, const float *), INT(b, 96));
}

/* add_rmsnorm(a@0, b@8, s@16, gamma@24, y@32, cols@40, eps@44) */
static void inv_add_rmsnorm(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    add_rmsnorm(PTR(b, 0, const float *), PTR(b, 8, const float *),
                PTR(b, 16, float *), PTR(b, 24, const float *),
                PTR(b, 32, float *), INT(b, 40), rdflt(b + 44));
}

#define INV_ROPE_AN(fn) \
    fn(PTR(b, 0, const uint8_t *), PTR(b, 8, float *), INT(b, 16), \
       PTR(b, 24, const uint8_t *), PTR(b, 32, float *), INT(b, 40), \
       PTR(b, 48, const uint8_t *), PTR(b, 56, float *), INT(b, 64), \
       PTR(b, 72, const float *), PTR(b, 80, const float *), \
       PTR(b, 88, float *), PTR(b, 96, const float *), INT(b, 104), \
       rdflt(b + 108), PTR(b, 112, const float *), INT(b, 120))

static void inv_q4k_gemv3r_rope_an(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    INV_ROPE_AN(q4k_gemv3r_rope_an);
}

static void inv_q4q6k_gemv3r_rope_an(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    INV_ROPE_AN(q4q6k_gemv3r_rope_an);
}

static void inv_q4k_gemv3r_rope_an_2560(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    INV_ROPE_AN(q4k_gemv3r_rope_an_2560);
}

static void inv_q4q6k_gemv3r_rope_an_2560(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    INV_ROPE_AN(q4q6k_gemv3r_rope_an_2560);
}

/* q4k_ffn_an(Wg@0, Wu@8, h@16, N@24, res@32, add@40, s@48, gamma@56, K@64, eps@68) */
static void inv_q4k_ffn_an(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q4k_ffn_an(PTR(b, 0, const uint8_t *), PTR(b, 8, const uint8_t *),
               PTR(b, 16, float *), INT(b, 24), PTR(b, 32, const float *),
               PTR(b, 40, const float *), PTR(b, 48, float *),
               PTR(b, 56, const float *), INT(b, 64), rdflt(b + 68));
}

static void inv_q4k_ffn_an_2560(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    q4k_ffn_an_2560(PTR(b, 0, const uint8_t *), PTR(b, 8, const uint8_t *),
                    PTR(b, 16, float *), INT(b, 24), PTR(b, 32, const float *),
                    PTR(b, 40, const float *), PTR(b, 48, float *),
                    PTR(b, 56, const float *), INT(b, 64), rdflt(b + 68));
}

/* silu_mul(g@0, u@8, h@16, n@24) */
static void inv_silu_mul(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    silu_mul(PTR(b, 0, const float *), PTR(b, 8, const float *),
             PTR(b, 16, float *), INT(b, 24));
}

/* rope_qk(xq@0, rows_q@8, heads_q@12, xk@16, rows_k@24, heads_k@28, cols@32,
 *         pos0@36, base@40, ff@48, neox@56) */
static void inv_rope_qk(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    rope_qk(PTR(b, 0, float *), INT(b, 8), INT(b, 12), PTR(b, 16, float *),
            INT(b, 24), INT(b, 28), INT(b, 32), INT(b, 36), rdflt(b + 40),
            PTR(b, 48, const float *), INT(b, 56));
}

/* argmax_f32(x@0, n@8, out@16) */
static void inv_argmax_f32(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    argmax_f32(PTR(b, 0, const float *), INT(b, 8), PTR(b, 16, int *));
}

static const struct kuda_sim_kernel sim_kernels[] = {
    { "vec_add",   4, { 8, 8, 8, 4 },          inv_vec_add, 0 },
    { "gemm",      7, { 8, 8, 8, 8, 4, 4, 4 }, inv_gemm, 0 },
    { "gemm_ex",  13, { 4, 8, 4, 4, 8, 4, 4, 4, 8, 4, 4, 4, 4 }, inv_gemm_ex, 0 },
    { "layernorm", 7, { 8, 8, 8, 8, 4, 4, 4 }, inv_layernorm, 0 },
    { "softmax",   4, { 8, 8, 4, 4 },          inv_softmax, 0 },
    { "gelu",      2, { 8, 4 },                inv_gelu, 0 },
    { "rmsnorm",   6, { 8, 8, 8, 4, 4, 4 },    inv_rmsnorm, 0 },
    { "rope",      6, { 8, 4, 4, 4, 4, 4 },    inv_rope, 0 },
    { "vec_mul",   4, { 8, 8, 8, 4 },          inv_vec_mul, 0 },
    { "silu",      2, { 8, 4 },                inv_silu, 0 },
    { "gemv",      6, { 8, 8, 8, 8, 4, 4 },    inv_gemv, 0 },
    { "attention_decode", 9, { 8, 8, 8, 8, 4, 4, 4, 4, 4 },
      inv_attention_decode, 0 },
    { "q4k_gemv", 5, { 8, 8, 8, 4, 4 }, inv_q4k_gemv, 0 },
    { "q4k_gemvr", 5, { 8, 8, 8, 4, 4 }, inv_q4k_gemvr, 0 },
    { "q4k_gemv2r", 5, { 8, 8, 8, 4, 4 }, inv_q4k_gemv2r, 0 },
    { "q4k_gemvc3r", 5, { 8, 8, 8, 4, 4 }, inv_q4k_gemvc3r, 0 },
    { "q6k_gemv2r", 5, { 8, 8, 8, 4, 4 }, inv_q6k_gemv2r, 0 },
    { "q6k_gemvc3r", 5, { 8, 8, 8, 4, 4 }, inv_q6k_gemvc3r, 0 },
    { "q4k_gemvc6r", 5, { 8, 8, 8, 4, 4 }, inv_q4k_gemvc6r, 0 },
    { "q4k_gemvc8r", 5, { 8, 8, 8, 4, 4 }, inv_q4k_gemvc8r, 0 },

    { "q4k_gemvc7r", 5, { 8, 8, 8, 4, 4 }, inv_q4k_gemvc7r, 0 },
    { "q6k_gemvc6r", 5, { 8, 8, 8, 4, 4 }, inv_q6k_gemvc6r, 0 },
    { "q6k_gemvc8r", 5, { 8, 8, 8, 4, 4 }, inv_q6k_gemvc8r, 0 },
    { "q6k_gemvc7r", 5, { 8, 8, 8, 4, 4 }, inv_q6k_gemvc7r, 0 },
    { "q6k_gemv", 5, { 8, 8, 8, 4, 4 }, inv_q6k_gemv, 0 },
    { "q6k_gemvr", 5, { 8, 8, 8, 4, 4 }, inv_q6k_gemvr, 0 },
    { "q4k_row",  4, { 8, 8, 4, 4 },    inv_q4k_row, 0 },
    { "q4k_rowr", 4, { 8, 8, 4, 4 },    inv_q4k_rowr, 0 },
    { "q6k_row",  4, { 8, 8, 4, 4 },    inv_q6k_row, 0 },
    { "q6k_rowr", 4, { 8, 8, 4, 4 },    inv_q6k_rowr, 0 },
    { "q5k_row",  4, { 8, 8, 4, 4 },    inv_q5k_row, 0 },
    { "scale_f32", 3, { 8, 8, 4 },      inv_scale_f32, 0 },
    { "rms_add",  7, { 8, 8, 8, 8, 4, 4, 4 }, inv_rms_add, 0 },
    { "gelu_mul", 4, { 8, 8, 8, 4 }, inv_gelu_mul, 0 },
    { "rms_add_scale", 8, { 8, 8, 8, 8, 8, 4, 4, 4 }, inv_rms_add_scale, 0 },
    { "rms_add_scale_norm", 10, { 8, 8, 8, 8, 8, 8, 8, 4, 4, 4 },
      inv_rms_add_scale_norm, 0 },
    { "rope_neox", 6, { 8, 4, 4, 4, 4, 4 }, inv_rope_neox, 0 },
    { "rope_neox_scaled", 7, { 8, 4, 4, 4, 4, 4, 8 }, inv_rope_neox_scaled, 0 },
    { "rope_scaled", 7, { 8, 4, 4, 4, 4, 4, 8 }, inv_rope_scaled, 0 },
    { "attention_decode_gqa_rows", 10, { 8, 8, 8, 8, 4, 4, 4, 4, 4, 4 },
      inv_attention_decode_gqa_rows, 0 },
    { "attention_decode_gqa", 10, { 8, 8, 8, 8, 4, 4, 4, 4, 4, 4 },
      inv_attention_decode_gqa, 0 },
    { "attention_decode_gqa2", 10, { 8, 8, 8, 8, 4, 4, 4, 4, 4, 4 },
      inv_attention_decode_gqa2, 0 },
    { "attention_decode_gqa3", 10, { 8, 8, 8, 8, 4, 4, 4, 4, 4, 4 },
      inv_attention_decode_gqa3, 0 },
    { "attention_decode_gqa_sc", 11, { 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4 },
      inv_attention_decode_gqa_sc, 0 },
    { "q4k_gemv3", 11, { 8, 8, 4, 8, 8, 4, 8, 8, 4, 8, 4 }, inv_q4k_gemv3, 0 },
    { "q4k_gemv3r", 11, { 8, 8, 4, 8, 8, 4, 8, 8, 4, 8, 4 }, inv_q4k_gemv3r, 0 },
    { "q4k_gemv3r_rope", 13, { 8, 8, 4, 8, 8, 4, 8, 8, 4, 8, 4, 8, 4 },
      inv_q4k_gemv3r_rope, KUDA_SIM_KERNEL_WHOLE_LAUNCH },
    { "q6k_gemv3", 11, { 8, 8, 4, 8, 8, 4, 8, 8, 4, 8, 4 }, inv_q6k_gemv3, 0 },
    { "q6k_gemv3r", 11, { 8, 8, 4, 8, 8, 4, 8, 8, 4, 8, 4 }, inv_q6k_gemv3r, 0 },
    { "q4q6k_gemv3r", 11, { 8, 8, 4, 8, 8, 4, 8, 8, 4, 8, 4 }, inv_q4q6k_gemv3r, 0 },
    { "q4q6k_gemv3r_rope", 13, { 8, 8, 4, 8, 8, 4, 8, 8, 4, 8, 4, 8, 4 },
      inv_q4q6k_gemv3r_rope, KUDA_SIM_KERNEL_WHOLE_LAUNCH },
    { "add_rmsnorm", 7, { 8, 8, 8, 8, 8, 4, 4 }, inv_add_rmsnorm, 0 },
    { "add_rmsnorm_rows", 7, { 8, 8, 8, 8, 8, 4, 4 }, inv_add_rmsnorm_rows, 0 },
    { "silu_mul", 4, { 8, 8, 8, 4 }, inv_silu_mul, 0 },
    { "q4k_gemv3r_rope_an", 17,
      { 8, 8, 4, 8, 8, 4, 8, 8, 4, 8, 8, 8, 8, 4, 4, 8, 4 },
      inv_q4k_gemv3r_rope_an, KUDA_SIM_KERNEL_WHOLE_LAUNCH },
    { "q4q6k_gemv3r_rope_an", 17,
      { 8, 8, 4, 8, 8, 4, 8, 8, 4, 8, 8, 8, 8, 4, 4, 8, 4 },
      inv_q4q6k_gemv3r_rope_an, KUDA_SIM_KERNEL_WHOLE_LAUNCH },
    { "q4k_ffn_an", 10, { 8, 8, 8, 4, 8, 8, 8, 8, 4, 4 }, inv_q4k_ffn_an,
      KUDA_SIM_KERNEL_WHOLE_LAUNCH },
    { "q4k_gemv3r_rope_an_2560", 17,
      { 8, 8, 4, 8, 8, 4, 8, 8, 4, 8, 8, 8, 8, 4, 4, 8, 4 },
      inv_q4k_gemv3r_rope_an_2560, KUDA_SIM_KERNEL_WHOLE_LAUNCH },
    { "q4q6k_gemv3r_rope_an_2560", 17,
      { 8, 8, 4, 8, 8, 4, 8, 8, 4, 8, 8, 8, 8, 4, 4, 8, 4 },
      inv_q4q6k_gemv3r_rope_an_2560, KUDA_SIM_KERNEL_WHOLE_LAUNCH },
    { "q4k_ffn_an_2560", 10, { 8, 8, 8, 4, 8, 8, 8, 8, 4, 4 },
      inv_q4k_ffn_an_2560, KUDA_SIM_KERNEL_WHOLE_LAUNCH },
    { "rope_qk", 11, { 8, 4, 4, 8, 4, 4, 4, 4, 4, 8, 4 }, inv_rope_qk, 0 },
    { "argmax_f32", 3, { 8, 4, 8 }, inv_argmax_f32,
      KUDA_SIM_KERNEL_WHOLE_LAUNCH },
    { "tiled_gemm", 7, { 8, 8, 8, 8, 4, 4, 4 }, inv_tiled_gemm,
      KUDA_SIM_KERNEL_WHOLE_LAUNCH },
    { "wmma_gemm",  7, { 8, 8, 8, 8, 4, 4, 4 }, inv_wmma_gemm,
      KUDA_SIM_KERNEL_WHOLE_LAUNCH },
    { "vadd",      3, { 8, 8, 8 },             inv_vadd, 0 },
};

const struct kuda_sim_module kuda_sim_module_ops = {
    KUDA_SIM_MODULE_MAGIC,
    sizeof(sim_kernels) / sizeof(sim_kernels[0]),
    sim_kernels,
};