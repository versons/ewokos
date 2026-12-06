/*
 * kernels.h - C prototypes of the single-source operator kernels.
 * Under nvcc the .cu files define these as extern "C" __global__ functions;
 * under -DKUDA_SIM they are plain C functions driven by the sim harness.
 */
#ifndef KUDA_OPS_KERNELS_H
#define KUDA_OPS_KERNELS_H

#include <stdint.h>

void vec_add(const float *a, const float *b, float *c, int n);
void gemm(const float *A, const float *B, const float *bias, float *C,
          int M, int N, int K);
/* General column-major GEMM (cuBLAS Sgemm contract): opA/opB 0=N,1=T. */
void gemm_ex(float alpha, const float *A, int lda, int opA,
             const float *B, int ldb, int opB,
             float beta, float *C, int ldc, int m, int n, int k);
void layernorm(const float *x, const float *gamma, const float *beta, float *y,
               int rows, int cols, float eps);
void softmax(const float *x, float *y, int rows, int cols);
void gelu(float *x, int n);
void rmsnorm(const float *x, const float *gamma, float *y,
             int rows, int cols, float eps);
void rope(float *x, int rows, int cols, int heads, int pos0, float base);
void vec_mul(const float *a, const float *b, float *c, int n);
void silu(float *x, int n);
void gemv(const float *W, const float *x, const float *bias, float *y,
          int N, int K);
void attention_decode(const float *q, const float *K, const float *V,
                      float *out, int heads, int hd, int plen, int maxpos,
                      float scale);

void q4k_gemv(const uint8_t *W, const float *x, float *y, int N, int K);
void q4k_gemvr(const uint8_t *W, const float *x, float *y, int N, int K);
void q4k_gemv2r(const uint8_t *W, const float *x, float *y, int N, int K);
void q4k_gemvc3r(const uint8_t *W, const float *x, float *y, int N, int K);
void q4k_gemvc6r(const uint8_t *W, const float *x, float *y, int N, int K);
void q4k_gemvc8r(const uint8_t *W, const float *x, float *y, int N, int K);
void q4k_gemvc7r(const uint8_t *W, const float *x, float *y, int N, int K);
void q6k_gemv(const uint8_t *W, const float *x, float *y, int N, int K);
void q6k_gemvr(const uint8_t *W, const float *x, float *y, int N, int K);
void q6k_gemv2r(const uint8_t *W, const float *x, float *y, int N, int K);
void q6k_gemvc3r(const uint8_t *W, const float *x, float *y, int N, int K);
void q6k_gemvc6r(const uint8_t *W, const float *x, float *y, int N, int K);
void q6k_gemvc8r(const uint8_t *W, const float *x, float *y, int N, int K);
void q6k_gemvc7r(const uint8_t *W, const float *x, float *y, int N, int K);
void q4k_row(const uint8_t *W, float *y, int row, int K);
void q4k_rowr(const uint8_t *W, float *y, int row, int K);
void q6k_row(const uint8_t *W, float *y, int row, int K);
void q6k_rowr(const uint8_t *W, float *y, int row, int K);
void q5k_row(const uint8_t *W, float *y, int row, int K);
void scale_f32(float *x, const float *scale, int n);
void rms_add(const float *x, const float *gamma, const float *r, float *y,
             int rows, int cols, float eps);
void gelu_mul(const float *g, const float *u, float *h, int n);
void rms_add_scale(const float *x, const float *gamma, const float *r,
                   const float *s, float *y, int rows, int cols, float eps);
void rms_add_scale_norm(const float *x, const float *gamma, const float *r,
                        const float *s, float *y, const float *g2, float *y2,
                        int rows, int cols, float eps);
void rope_neox(float *x, int rows, int cols, int heads, int pos0, float base);
void rope_neox_scaled(float *x, int rows, int cols, int heads, int pos0,
                      float base, const float *ff);
void rope_scaled(float *x, int rows, int cols, int heads, int pos0,
                 float base, const float *ff);
void attention_decode_gqa(const float *q, const float *K, const float *V,
                          float *out, int heads, int kv_heads, int hd,
                          int plen, int maxpos, float scale);
void attention_decode_gqa_rows(const float *q, const float *K, const float *V,
                               float *out, int heads, int kv_heads, int hd,
                               int plen, int maxpos, float scale);
void attention_decode_gqa_sc(const float *q, const float *K, const float *V,
                             float *out, int heads, int kv_heads, int hd,
                             int plen, int maxpos, float scale, float softcap);
void attention_decode_gqa2(const float *q, const float *K, const float *V,
                           float *out, int heads, int kv_heads, int hd,
                           int plen, int maxpos, float scale);
void attention_decode_gqa3(const float *q, const float *K, const float *V,
                           float *out, int heads, int kv_heads, int hd,
                           int plen, int maxpos, float scale);

void q4k_gemv3(const uint8_t *W0, float *y0, int N0,
               const uint8_t *W1, float *y1, int N1,
               const uint8_t *W2, float *y2, int N2, const float *x, int K);
void q4k_gemv3r(const uint8_t *W0, float *y0, int N0,
                const uint8_t *W1, float *y1, int N1,
                const uint8_t *W2, float *y2, int N2, const float *x, int K);
void q4k_gemv3r_rope(const uint8_t *W0, float *y0, int N0,
                     const uint8_t *W1, float *y1, int N1,
                     const uint8_t *W2, float *y2, int N2, const float *x, int K,
                     const float *cs, int hd);
void q6k_gemv3(const uint8_t *W0, float *y0, int N0,
               const uint8_t *W1, float *y1, int N1,
               const uint8_t *W2, float *y2, int N2, const float *x, int K);
void q6k_gemv3r(const uint8_t *W0, float *y0, int N0,
                const uint8_t *W1, float *y1, int N1,
                const uint8_t *W2, float *y2, int N2, const float *x, int K);
void q4q6k_gemv3r(const uint8_t *W0, float *y0, int N0,
                  const uint8_t *W1, float *y1, int N1,
                  const uint8_t *W2, float *y2, int N2, const float *x, int K);
void q4q6k_gemv3r_rope(const uint8_t *W0, float *y0, int N0,
                       const uint8_t *W1, float *y1, int N1,
                       const uint8_t *W2, float *y2, int N2, const float *x, int K,
                       const float *cs, int hd);
float q4kr_row_dot_sim(const uint8_t *W, const float *x, int row, int nb);
float q6kr_row_dot_sim(const uint8_t *W, const float *x, int row, int nb);
void add_rmsnorm(const float *a, const float *b, float *s, const float *gamma,
                 float *y, int cols, float eps);
void add_rmsnorm_rows(const float *a, const float *b, float *s,
                      const float *gamma, float *y, int cols, float eps);
void silu_mul(const float *g, const float *u, float *h, int n);
void q4k_gemv3r_rope_an(const uint8_t *W0, float *y0, int N0,
                        const uint8_t *W1, float *y1, int N1,
                        const uint8_t *W2, float *y2, int N2,
                        const float *res, const float *add, float *s,
                        const float *gamma, int K, float eps,
                        const float *cs, int hd);
void q4q6k_gemv3r_rope_an(const uint8_t *W0, float *y0, int N0,
                          const uint8_t *W1, float *y1, int N1,
                          const uint8_t *W2, float *y2, int N2,
                          const float *res, const float *add, float *s,
                          const float *gamma, int K, float eps,
                          const float *cs, int hd);
void q4k_ffn_an(const uint8_t *Wg, const uint8_t *Wu, float *h, int N,
                const float *res, const float *add, float *s,
                const float *gamma, int K, float eps);
void q4k_gemv3r_rope_an_2560(const uint8_t *W0, float *y0, int N0,
                             const uint8_t *W1, float *y1, int N1,
                             const uint8_t *W2, float *y2, int N2,
                             const float *res, const float *add, float *s,
                             const float *gamma, int K, float eps,
                             const float *cs, int hd);
void q4q6k_gemv3r_rope_an_2560(const uint8_t *W0, float *y0, int N0,
                               const uint8_t *W1, float *y1, int N1,
                               const uint8_t *W2, float *y2, int N2,
                               const float *res, const float *add, float *s,
                               const float *gamma, int K, float eps,
                               const float *cs, int hd);
void q4k_ffn_an_2560(const uint8_t *Wg, const uint8_t *Wu, float *h, int N,
                     const float *res, const float *add, float *s,
                     const float *gamma, int K, float eps);
void rope_qk(float *xq, int rows_q, int heads_q, float *xk, int rows_k,
             int heads_k, int cols, int pos0, float base, const float *ff,
             int neox);
void argmax_f32(const float *x, int n, int *out);

#endif /* KUDA_OPS_KERNELS_H */
