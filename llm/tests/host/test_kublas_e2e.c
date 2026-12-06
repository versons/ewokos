/*
 * test_kublas_e2e.c - End-to-end integration of libkublas + CUDA Graphs with
 * the real KUDA ops the LLM engine drives.
 *
 * Two contracts, both checked against the dedicated kernels as the oracle:
 *
 *   A. The exact cublasSgemv mapping llm.c's w_gemv F32 branch now uses --
 *      a row-major y[N] = W[N,K] x is the column-major gemv y = A^T x with A
 *      the same buffer viewed as K x N (trans=OP_T, m=N, n=K, lda=K) -- must
 *      reproduce the gemv kernel on LLM-sized projections (qkv/o/gate/up/down).
 *
 *   B. A full transformer decode sub-layer (rmsnorm -> gate/up gemv -> silu ->
 *      mul -> down gemv -> residual add) captured into a CUDA graph and
 *      replayed must produce the same output as launching the seven kernels
 *      sequentially, proving graph capture/replay is correct over the real op
 *      mix rather than only the vec_add fixtures in kudatest.
 *
 * Runs entirely on the CPU sim backend: no model file, no GPU.
 */
#include <kuda.h>
#include <kuda_sim.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

static int g_checks, g_fails;
#define CHECK(c) do { g_checks++; if (!(c)) { g_fails++; \
    printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)
#define CHECK_R(c) CHECK((c) == KUDA_SUCCESS)
#define CHECK_CB(c) CHECK((c) == CUBLAS_STATUS_SUCCESS)

static int closef(float a, float b, float tol)
{
    return fabsf(a - b) <= tol * fmaxf(1.0f, fabsf(b));
}

static CUfunction f_gemv, f_rms, f_silu, f_add, f_mul;
static CUstream sm;

static CUresult launch1d(CUfunction f, CUstream s, int n, int block, void **p)
{
    return kuLaunchKernel(f, (n + block - 1) / block, 1, 1, block, 1, 1,
                          0, s, p, NULL);
}

/* deterministic weight fill so both paths see identical inputs */
static void fill(float *a, int n, unsigned seed)
{
    uint32_t x = seed | 1u;
    for (int i = 0; i < n; i++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        a[i] = ((int)(x & 0xffff) - 32768) / 32768.0f;
    }
}

/* ---- A: cublasSgemv mapping vs the gemv kernel -------------------------- */
static void test_gemv_shapes(void)
{
    /* (N,K) drawn from llama-style projections: hidden 2048, ffn 8192 */
    static const int shapes[][2] = {
        { 2048, 2048 }, { 256, 2048 }, { 2048, 256 },
        { 8192, 2048 }, { 2048, 8192 }
    };
    const int nsh = (int)(sizeof(shapes) / sizeof(shapes[0]));
    cublasHandle_t h;
    CHECK_CB(cublasCreate(&h));
    CHECK_CB(cublasSetStream(h, sm));

    for (int s = 0; s < nsh; s++) {
        int N = shapes[s][0], K = shapes[s][1];
        float *W = (float *)malloc((size_t)N * K * 4);
        float *x = (float *)malloc((size_t)K * 4);
        float *y1 = (float *)malloc((size_t)N * 4);
        float *y2 = (float *)malloc((size_t)N * 4);
        fill(W, N * K, 0x9e37u + (unsigned)(N * 131 + K));
        fill(x, K, 0x85ebca6bu + (unsigned)K);

        CUdeviceptr dW = 0, dx = 0, dy1 = 0, dy2 = 0, nb = 0;
        CHECK_R(kuMemAlloc(&dW, (size_t)N * K * 4));
        CHECK_R(kuMemAlloc(&dx, (size_t)K * 4));
        CHECK_R(kuMemAlloc(&dy1, (size_t)N * 4));
        CHECK_R(kuMemAlloc(&dy2, (size_t)N * 4));
        CHECK_R(kuMemcpyHtoD(dW, W, (size_t)N * K * 4));
        CHECK_R(kuMemcpyHtoD(dx, x, (size_t)K * 4));
        CHECK_R(kuMemsetD32(dy1, 0, N));
        CHECK_R(kuMemsetD32(dy2, 0, N));

        /* oracle: the dedicated gemv kernel, exactly as the engine calls it */
        void *p[6] = { &dW, &dx, &nb, &dy1, &N, &K };
        CHECK_R(launch1d(f_gemv, sm, N * 32, 256, p));

        /* integration path: the mapping wired into llm.c w_gemv */
        float one = 1.0f, zero = 0.0f;
        CHECK_CB(cublasSgemv(h, CUBLAS_OP_T, N, K, &one,
                             (const float *)(uintptr_t)dW, K,
                             (const float *)(uintptr_t)dx, 1, &zero,
                             (float *)(uintptr_t)dy2, 1));

        CHECK_R(kuMemcpyDtoH(y1, dy1, (size_t)N * 4));
        CHECK_R(kuMemcpyDtoH(y2, dy2, (size_t)N * 4));
        int ok = 1;
        for (int i = 0; i < N; i++)
            if (!closef(y2[i], y1[i], 1e-3f)) { ok = 0; break; }
        CHECK(ok);
        printf("  gemv N=%5d K=%5d: %s\n", N, K, ok ? "match" : "MISMATCH");

        CHECK_R(kuMemFree(dW)); CHECK_R(kuMemFree(dx));
        CHECK_R(kuMemFree(dy1)); CHECK_R(kuMemFree(dy2));
        free(W); free(x); free(y1); free(y2);
    }
    CHECK_CB(cublasDestroy(h));
}

/* ---- B: graph capture/replay of a decode sub-layer ---------------------- */
/* one transformer block's post-attn + FFN, run via Hops on stream s */
static void run_block(CUstream s, CUdeviceptr x, CUdeviceptr gamma,
                      CUdeviceptr xn, CUdeviceptr Wgate, CUdeviceptr Wup,
                      CUdeviceptr Wdown, CUdeviceptr g, CUdeviceptr u,
                      CUdeviceptr hid, CUdeviceptr d, CUdeviceptr out,
                      int H, int FF, float eps)
{
    CUdeviceptr nb = 0;
    int rows = 1;
    void *prms[6] = { &x, &gamma, &xn, &rows, &H, &eps };
    launch1d(f_rms, s, rows * 64, 64, prms);
    void *pg[6] = { &Wgate, &xn, &nb, &g, &FF, &H };
    launch1d(f_gemv, s, FF * 32, 256, pg);
    void *pu[6] = { &Wup, &xn, &nb, &u, &FF, &H };
    launch1d(f_gemv, s, FF * 32, 256, pu);
    void *ps[2] = { &g, &FF };
    launch1d(f_silu, s, FF, 128, ps);
    void *pm[4] = { &g, &u, &hid, &FF };
    launch1d(f_mul, s, FF, 128, pm);
    void *pd[6] = { &Wdown, &hid, &nb, &d, &H, &FF };
    launch1d(f_gemv, s, H * 32, 256, pd);
    void *pa[4] = { &x, &d, &out, &H };
    launch1d(f_add, s, H, 128, pa);
}

static void test_graph_block(void)
{
    const int H = 512, FF = 1024;
    float eps = 1e-5f;
    size_t bytesH = (size_t)H * 4, bytesFF = (size_t)FF * 4;
    float *hx = (float *)malloc(bytesH);
    float *hgamma = (float *)malloc(bytesH);
    float *hWg = (float *)malloc((size_t)FF * H * 4);
    float *hWu = (float *)malloc((size_t)FF * H * 4);
    float *hWd = (float *)malloc((size_t)FF * H * 4);
    float *o1 = (float *)malloc(bytesH);
    float *o2 = (float *)malloc(bytesH);
    fill(hx, H, 0x1234u);
    for (int i = 0; i < H; i++) hgamma[i] = 1.0f;
    fill(hWg, FF * H, 0xaaaa1u);
    fill(hWu, FF * H, 0xbbbb2u);
    fill(hWd, FF * H, 0xcccc3u);

    CUdeviceptr x, gamma, xn, Wg, Wu, Wd, g, u, hid, d, out;
    CHECK_R(kuMemAlloc(&x, bytesH));   CHECK_R(kuMemAlloc(&gamma, bytesH));
    CHECK_R(kuMemAlloc(&xn, bytesH));  CHECK_R(kuMemAlloc(&g, bytesFF));
    CHECK_R(kuMemAlloc(&u, bytesFF));  CHECK_R(kuMemAlloc(&hid, bytesFF));
    CHECK_R(kuMemAlloc(&d, bytesH));   CHECK_R(kuMemAlloc(&out, bytesH));
    CHECK_R(kuMemAlloc(&Wg, (size_t)FF * H * 4));
    CHECK_R(kuMemAlloc(&Wu, (size_t)FF * H * 4));
    CHECK_R(kuMemAlloc(&Wd, (size_t)FF * H * 4));
    CHECK_R(kuMemcpyHtoD(x, hx, bytesH));
    CHECK_R(kuMemcpyHtoD(gamma, hgamma, bytesH));
    CHECK_R(kuMemcpyHtoD(Wg, hWg, (size_t)FF * H * 4));
    CHECK_R(kuMemcpyHtoD(Wu, hWu, (size_t)FF * H * 4));
    CHECK_R(kuMemcpyHtoD(Wd, hWd, (size_t)FF * H * 4));

    /* reference: sequential launches */
    run_block(sm, x, gamma, xn, Wg, Wu, Wd, g, u, hid, d, out, H, FF, eps);
    CHECK_R(kuMemcpyDtoH(o1, out, bytesH));

    /* capture the identical hop sequence into a graph */
    CUstream cs = NULL;
    CHECK_R(kuStreamCreate(&cs, 0));
    CHECK_R(kuStreamBeginCapture(cs, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    run_block(cs, x, gamma, xn, Wg, Wu, Wd, g, u, hid, d, out, H, FF, eps);
    CUgraph graph = NULL;
    CHECK_R(kuStreamEndCapture(cs, &graph));

    size_t nn = 0;
    CHECK_R(kuGraphGetNodes(graph, NULL, &nn));
    CHECK(nn == 7);

    CUgraphExec exec = NULL;
    CHECK_R(kuGraphInstantiate(&exec, graph, 0));

    /* wipe out, replay the graph, compare against the sequential result */
    CHECK_R(kuMemsetD32(out, 0, H));
    CHECK_R(kuGraphLaunch(exec, sm));
    CHECK_R(kuMemcpyDtoH(o2, out, bytesH));

    int ok = 1;
    for (int i = 0; i < H; i++)
        if (!closef(o2[i], o1[i], 1e-3f)) { ok = 0; break; }
    CHECK(ok);
    printf("  graph replay of decode block: %s (7 nodes, H=%d FF=%d)\n",
           ok ? "match" : "MISMATCH", H, FF);

    CHECK_R(kuGraphExecDestroy(exec));
    CHECK_R(kuGraphDestroy(graph));
    CHECK_R(kuStreamDestroy(cs));
    CHECK_R(kuMemFree(x)); CHECK_R(kuMemFree(gamma)); CHECK_R(kuMemFree(xn));
    CHECK_R(kuMemFree(g)); CHECK_R(kuMemFree(u)); CHECK_R(kuMemFree(hid));
    CHECK_R(kuMemFree(d)); CHECK_R(kuMemFree(out));
    CHECK_R(kuMemFree(Wg)); CHECK_R(kuMemFree(Wu)); CHECK_R(kuMemFree(Wd));
    free(hx); free(hgamma); free(hWg); free(hWu); free(hWd);
    free(o1); free(o2);
}

int main(void)
{
    printf("== kublas/graphs e2e (CPU sim) ==\n");
    CHECK_R(kuInit(0));
    CUdevice dev;
    CHECK_R(kuDeviceGet(&dev, 0));
    CUcontext ctx;
    CHECK_R(kuCtxCreate(&ctx, 0, dev));
    CHECK_R(kuStreamCreate(&sm, 0));

    CUmodule mod;
    CHECK_R(kuModuleLoadData(&mod, (const void *)&kuda_sim_module_ops));
    CHECK_R(kuModuleGetFunction(&f_gemv, mod, "gemv"));
    CHECK_R(kuModuleGetFunction(&f_rms, mod, "rmsnorm"));
    CHECK_R(kuModuleGetFunction(&f_silu, mod, "silu"));
    CHECK_R(kuModuleGetFunction(&f_add, mod, "vec_add"));
    CHECK_R(kuModuleGetFunction(&f_mul, mod, "vec_mul"));

    test_gemv_shapes();
    test_graph_block();

    CHECK_R(kuModuleUnload(mod));
    CHECK_R(kuCtxDestroy(ctx));
    printf("== %d checks, %d failures ==\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
