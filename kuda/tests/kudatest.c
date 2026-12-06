/*
 * kudatest.c - host-side regression self-test for the KUDA core.
 *
 * Builds against the CPU simulation backend (cc -x c -DKUDA_SIM, no GPU, no
 * EwokOS toolchain) and exercises the CUDA-driver-API surface end to end:
 * init/device/context, sim-descriptor module load, function lookup, device
 * memory + copy/memset, kuLaunchKernel parameter packing, the built-in
 * operator set (including the fused decode ops) against CPU references, and
 * the stream/event lifecycle — plus the documented error paths.
 *
 * Modeled on the project's existing self-test culture (bin/dltest,
 * nvcompiler differential oracle): every check is counted and the process
 * exits non-zero on any failure.
 */
#include <kuda.h>
#include <kuda_sim.h>
#include <cublas_v2.h>
#include "internal.h"   /* struct kuda_backend / CUctx_st / CUgraphExec_st, kuda_backend_sim() */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond)                                                         \
    do {                                                                    \
        g_checks++;                                                         \
        if (!(cond)) {                                                      \
            g_fails++;                                                      \
            printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
        }                                                                   \
    } while (0)

#define CHECK_R(call) CHECK((call) == KUDA_SUCCESS)
#define CHECK_CB(call) CHECK((call) == CUBLAS_STATUS_SUCCESS)

static int closef(float a, float b, float tol)
{
    float d = a > b ? a - b : b - a;
    return d <= tol;
}

/* ---- CPU references (independent of the kernel twins) ------------------- */

static void ref_gemv(const float *W, const float *x, const float *bias,
                     float *y, int N, int K)
{
    for (int i = 0; i < N; i++) {
        float acc = bias ? bias[i] : 0.0f;
        for (int k = 0; k < K; k++)
            acc += W[(size_t)i * K + k] * x[k];
        y[i] = acc;
    }
}

/* Column-major cuBLAS GEMM oracle: C(m x n, ldc) =
 * alpha*op(A)*op(B) + beta*Cin, matching the cublasSgemm contract exactly. */
static void ref_gemm_cm(int transa, int transb, int m, int n, int k,
                        float alpha, const float *A, int lda,
                        const float *B, int ldb, float beta,
                        const float *Cin, int ldc, float *Cout)
{
    for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++) {
            float acc = 0.0f;
            for (int t = 0; t < k; t++) {
                float a = transa == CUBLAS_OP_N ? A[t * lda + i] : A[i * lda + t];
                float b = transb == CUBLAS_OP_N ? B[j * ldb + t] : B[t * ldb + j];
                acc += a * b;
            }
            Cout[j * ldc + i] = alpha * acc + beta * Cin[j * ldc + i];
        }
}

/* Column-major cuBLAS GEMV oracle: y(m) = alpha*op(A)(m x n)*x(n) + beta*y0. */
static void ref_sgemv_cm(int trans, int m, int n, float alpha, const float *A,
                         int lda, const float *x, float beta, const float *y0,
                         float *y)
{
    for (int i = 0; i < m; i++) {
        float acc = 0.0f;
        for (int j = 0; j < n; j++) {
            float a = trans == CUBLAS_OP_N ? A[j * lda + i] : A[i * lda + j];
            acc += a * x[j];
        }
        y[i] = alpha * acc + beta * y0[i];
    }
}

static void ref_rms(const float *x, const float *g, float *y, int cols,
                    float eps)
{
    float ss = 0.0f;
    for (int j = 0; j < cols; j++)
        ss += x[j] * x[j];
    float inv = 1.0f / sqrtf(ss / (float)cols + eps);
    for (int j = 0; j < cols; j++)
        y[j] = g[j] * x[j] * inv;
}

static float ref_gelu(float v)
{
    float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
    return 0.5f * v * (1.0f + tanhf(inner));
}

/* one 256-weight Q5_K super-block written into a 176-byte buffer */
static void pack_q5k(uint8_t *blk, float d, float dmin,
                     const float scales[8], const float mins[8],
                     const uint8_t nib[128], const uint8_t hi[32])
{
    /* fp16-ize the two shared scales (test uses 0.0 and 1.0 exactly) */
    union { uint32_t u; float f; } cvt;
    uint16_t dh, dmh;
    cvt.f = d;   uint32_t u = cvt.u; uint32_t sign = (u >> 16) & 0x8000;
    int32_t exp = (int32_t)((u >> 23) & 0xff) - 127 + 15;
    uint32_t mant = u & 0x7fffff;
    dh = (u & 0x7fffffffu) ? (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13)) : 0;
    cvt.f = dmin; u = cvt.u; sign = (u >> 16) & 0x8000;
    exp = (int32_t)((u >> 23) & 0xff) - 127 + 15; mant = u & 0x7fffff;
    dmh = (u & 0x7fffffffu) ? (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13)) : 0;
    blk[0] = dh & 0xff; blk[1] = dh >> 8;
    blk[2] = dmh & 0xff; blk[3] = dmh >> 8;
    /* 6-bit scale/min packing: j<4 low 6 bits of sc[j]/sc[j+4]; j>=4 upper */
    uint8_t sc[12] = {0};
    for (int j = 0; j < 4; j++) {
        sc[j] |= (uint8_t)(scales[j] * 4.0f) & 63;
        sc[j + 4] |= (uint8_t)(mins[j] * 4.0f) & 63;
    }
    for (int j = 4; j < 8; j++) {
        uint8_t s = (uint8_t)(scales[j] * 4.0f), m = (uint8_t)(mins[j] * 4.0f);
        sc[j + 4] |= s & 0xF; sc[j - 4] |= (s >> 4) << 6;
        sc[j + 4] |= (m >> 4) << 4; sc[j] |= (m & 0xF) << 6;
    }
    memcpy(blk + 4, sc, 12);
    memcpy(blk + 16, hi, 32);   /* qh: bit j per lane */
    memcpy(blk + 48, nib, 128); /* ql: nibbles, sub-block pairs packed */
}

/* ---- launch helpers ----------------------------------------------------- */

static CUresult launch1d(CUfunction f, int n, int block, void **params)
{
    unsigned grid = (unsigned)((n + block - 1) / block);
    return kuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, NULL, params, NULL);
}

/* Same as launch1d but on an explicit stream (used to drive stream capture). */
static CUresult launch1d_on(CUfunction f, CUstream s, int n, int block, void **params)
{
    unsigned grid = (unsigned)((n + block - 1) / block);
    return kuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, s, params, NULL);
}

/* kuStreamAddCallback probe (synchronous backends fire inline) */
static int g_cb_count;
static void *g_cb_user;
static CUresult g_cb_status = KUDA_ERROR_UNKNOWN;

static void stream_cb(CUstream s, CUresult status, void *user)
{
    (void)s;
    g_cb_count++;
    g_cb_user = user;
    g_cb_status = status;
}

/* ---- J: queued / deferred mock backend --------------------------------
 *
 * A backend that models the class the real GPU BSPs belong to: it queues work
 * instead of running it inline.  It starts from the CPU sim backend (so the
 * actual compute still happens) and overrides only the optional hooks the
 * core contract exposes -- the *Async copies, stream_add_callback and
 * graph_launch -- plus the synchronous copies and sync/query points.  Every
 * deferred op is pushed onto one FIFO and executed at a drain, in issue
 * order.  This lets us assert the core's responsibility: it must route the
 * async APIs to the *_async hooks (not the sync fallback), issue them in
 * program order on the stream, submit an instantiated graph through
 * graph_launch rather than replay node-by-node, delegate callbacks, and treat
 * a synchronous op / synchronize as an implicit ordering point. */

enum {
    MOCK_OP_LAUNCH, MOCK_OP_H2D, MOCK_OP_D2H, MOCK_OP_D2D,
    MOCK_OP_MEMSET8, MOCK_OP_MEMSET32, MOCK_OP_CALLBACK
};

struct mock_op {
    int kind;
    CUcontext ctx;
    CUfunction func;                 /* LAUNCH */
    struct kuda_launch_cfg cfg;      /* LAUNCH: cfg.params -> paramcopy */
    uint8_t *paramcopy;
    int from_graph;                  /* LAUNCH submitted via graph_launch */
    CUdeviceptr dst;                 /* mem target */
    CUdeviceptr src;                 /* D2D source */
    void *hptr;                      /* host side for H2D(src) / D2H(dst) */
    size_t n;
    unsigned char v8;
    unsigned int v32;
    CUstream cbs;                    /* CALLBACK */
    CUstreamCallback cb;
    void *cbuser;
};

#define MOCK_QUEUE_MAX 512
static struct mock_op g_mock_q[MOCK_QUEUE_MAX];
static int g_mock_qn;
static int g_mock_issue[MOCK_QUEUE_MAX];
static int g_mock_issue_n;
static int g_mock_async_calls;
static int g_mock_launch_calls;      /* standalone be->launch entries */
static int g_mock_graph_launch_calls;
static int g_mock_graph_node_execs;  /* launches run via graph path */
static int g_mock_callback_calls;
static int g_mock_cb_seen;
static const struct kuda_backend *g_sim_be;
static struct kuda_backend g_mock_be;

static void mock_record_issue(int kind)
{
    if (g_mock_issue_n < MOCK_QUEUE_MAX)
        g_mock_issue[g_mock_issue_n++] = kind;
}

static int mock_push(int kind, CUcontext ctx)
{
    if (g_mock_qn >= MOCK_QUEUE_MAX)
        return -1;
    struct mock_op *op = &g_mock_q[g_mock_qn];
    memset(op, 0, sizeof(*op));
    op->kind = kind;
    op->ctx = ctx;
    return g_mock_qn++;
}

/* Execute everything queued, in issue order, by delegating to the sim backend. */
static void mock_drain(void)
{
    for (int i = 0; i < g_mock_qn; i++) {
        struct mock_op *op = &g_mock_q[i];
        switch (op->kind) {
        case MOCK_OP_LAUNCH:
            g_sim_be->launch(op->ctx, op->func, &op->cfg);
            if (op->from_graph)
                g_mock_graph_node_execs++;
            if (op->paramcopy) { free(op->paramcopy); op->paramcopy = NULL; }
            break;
        case MOCK_OP_H2D:     g_sim_be->memcpy_h2d(op->ctx, op->dst, op->hptr, op->n); break;
        case MOCK_OP_D2H:     g_sim_be->memcpy_d2h(op->ctx, op->hptr, op->dst, op->n); break;
        case MOCK_OP_D2D:     g_sim_be->memcpy_d2d(op->ctx, op->dst, op->src, op->n); break;
        case MOCK_OP_MEMSET8: g_sim_be->memset_d8(op->ctx, op->dst, op->v8, op->n); break;
        case MOCK_OP_MEMSET32:g_sim_be->memset_d32(op->ctx, op->dst, op->v32, op->n); break;
        case MOCK_OP_CALLBACK:
            if (op->cb) { g_mock_callback_calls++; op->cb(op->cbs, KUDA_SUCCESS, op->cbuser); }
            break;
        }
    }
    g_mock_qn = 0;
}

/* deferred launches and async copies: enqueue, never run inline */
static CUresult mock_launch(CUcontext ctx, CUfunction f, const struct kuda_launch_cfg *cfg)
{
    g_mock_launch_calls++;
    mock_record_issue(MOCK_OP_LAUNCH);
    int i = mock_push(MOCK_OP_LAUNCH, ctx);
    if (i < 0) return KUDA_ERROR_OUT_OF_MEMORY;
    struct mock_op *op = &g_mock_q[i];
    op->func = f;
    op->cfg = *cfg;
    if (cfg->params && cfg->params_size) {
        op->paramcopy = (uint8_t *)malloc(cfg->params_size);
        memcpy(op->paramcopy, cfg->params, cfg->params_size);
        op->cfg.params = op->paramcopy;
    }
    return KUDA_SUCCESS;
}

static CUresult mock_h2d_async(CUcontext ctx, CUdeviceptr d, const void *s, size_t n, CUstream st)
{
    (void)st; g_mock_async_calls++; mock_record_issue(MOCK_OP_H2D);
    int i = mock_push(MOCK_OP_H2D, ctx); if (i < 0) return KUDA_ERROR_OUT_OF_MEMORY;
    g_mock_q[i].dst = d; g_mock_q[i].hptr = (void *)s; g_mock_q[i].n = n; return KUDA_SUCCESS;
}
static CUresult mock_d2h_async(CUcontext ctx, void *d, CUdeviceptr s, size_t n, CUstream st)
{
    (void)st; g_mock_async_calls++; mock_record_issue(MOCK_OP_D2H);
    int i = mock_push(MOCK_OP_D2H, ctx); if (i < 0) return KUDA_ERROR_OUT_OF_MEMORY;
    g_mock_q[i].dst = s; g_mock_q[i].hptr = d; g_mock_q[i].n = n; return KUDA_SUCCESS;
}
static CUresult mock_d2d_async(CUcontext ctx, CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st)
{
    (void)st; g_mock_async_calls++; mock_record_issue(MOCK_OP_D2D);
    int i = mock_push(MOCK_OP_D2D, ctx); if (i < 0) return KUDA_ERROR_OUT_OF_MEMORY;
    g_mock_q[i].dst = d; g_mock_q[i].src = s; g_mock_q[i].n = n; return KUDA_SUCCESS;
}
static CUresult mock_memset8_async(CUcontext ctx, CUdeviceptr d, unsigned char v, size_t n, CUstream st)
{
    (void)st; g_mock_async_calls++; mock_record_issue(MOCK_OP_MEMSET8);
    int i = mock_push(MOCK_OP_MEMSET8, ctx); if (i < 0) return KUDA_ERROR_OUT_OF_MEMORY;
    g_mock_q[i].dst = d; g_mock_q[i].v8 = v; g_mock_q[i].n = n; return KUDA_SUCCESS;
}
static CUresult mock_memset32_async(CUcontext ctx, CUdeviceptr d, unsigned int v, size_t n, CUstream st)
{
    (void)st; g_mock_async_calls++; mock_record_issue(MOCK_OP_MEMSET32);
    int i = mock_push(MOCK_OP_MEMSET32, ctx); if (i < 0) return KUDA_ERROR_OUT_OF_MEMORY;
    g_mock_q[i].dst = d; g_mock_q[i].v32 = v; g_mock_q[i].n = n; return KUDA_SUCCESS;
}

/* synchronous ops are implicit ordering points: drain, then run via sim */
static CUresult mock_memcpy_h2d(CUcontext ctx, CUdeviceptr d, const void *s, size_t n)
{ mock_drain(); return g_sim_be->memcpy_h2d(ctx, d, s, n); }
static CUresult mock_memcpy_d2h(CUcontext ctx, void *d, CUdeviceptr s, size_t n)
{ mock_drain(); return g_sim_be->memcpy_d2h(ctx, d, s, n); }
static CUresult mock_memcpy_d2d(CUcontext ctx, CUdeviceptr d, CUdeviceptr s, size_t n)
{ mock_drain(); return g_sim_be->memcpy_d2d(ctx, d, s, n); }
static CUresult mock_memset_d8(CUcontext ctx, CUdeviceptr d, unsigned char v, size_t n)
{ mock_drain(); return g_sim_be->memset_d8(ctx, d, v, n); }
static CUresult mock_memset_d32(CUcontext ctx, CUdeviceptr d, unsigned int v, size_t n)
{ mock_drain(); return g_sim_be->memset_d32(ctx, d, v, n); }
static CUresult mock_stream_sync(CUcontext ctx, CUstream s) { (void)ctx; (void)s; mock_drain(); return KUDA_SUCCESS; }
static CUresult mock_ctx_sync(CUcontext ctx) { (void)ctx; mock_drain(); return KUDA_SUCCESS; }
static CUresult mock_stream_query(CUcontext ctx, CUstream s) { (void)ctx; (void)s; return g_mock_qn ? KUDA_ERROR_NOT_READY : KUDA_SUCCESS; }

static CUresult mock_add_callback(CUcontext ctx, CUstream s, CUstreamCallback fn, void *user)
{
    mock_record_issue(MOCK_OP_CALLBACK);
    int i = mock_push(MOCK_OP_CALLBACK, ctx); if (i < 0) return KUDA_ERROR_OUT_OF_MEMORY;
    g_mock_q[i].cbs = s; g_mock_q[i].cb = fn; g_mock_q[i].cbuser = user; return KUDA_SUCCESS;
}

/* whole-graph submission: enqueue every topological node as one batch */
static CUresult mock_graph_launch(CUcontext ctx, CUgraphExec exec, CUstream s)
{
    g_mock_graph_launch_calls++;
    for (int i = 0; i < exec->norder; i++) {
        struct kuda_exec_node *nd = &exec->nodes[i];
        int k = mock_push(MOCK_OP_LAUNCH, ctx);
        if (k < 0) return KUDA_ERROR_OUT_OF_MEMORY;
        struct mock_op *op = &g_mock_q[k];
        op->func = nd->func;
        op->from_graph = 1;
        op->cfg.grid[0] = nd->grid[0]; op->cfg.grid[1] = nd->grid[1]; op->cfg.grid[2] = nd->grid[2];
        op->cfg.block[0] = nd->block[0]; op->cfg.block[1] = nd->block[1]; op->cfg.block[2] = nd->block[2];
        op->cfg.smem = nd->smem;
        op->cfg.stream = s;
        if (nd->params && nd->params_size) {
            op->paramcopy = (uint8_t *)malloc(nd->params_size);
            memcpy(op->paramcopy, nd->params, nd->params_size);
            op->cfg.params = op->paramcopy;
            op->cfg.params_size = nd->params_size;
        }
    }
    return KUDA_SUCCESS;
}

/* The callback observes the device buffer's first byte (a host pointer on sim). */
static void mock_obs_cb(CUstream s, CUresult st, void *user)
{
    (void)s; (void)st;
    CUdeviceptr p = (CUdeviceptr)(uintptr_t)user;
    g_mock_cb_seen = (int)(*(const unsigned char *)(const void *)(uintptr_t)p);
}

static void mock_install(CUcontext c)
{
    g_sim_be = kuda_backend_sim();
    g_mock_be = *g_sim_be;               /* inherit every sim hook */
    g_mock_be.name = "mock-queued";
    g_mock_be.launch = mock_launch;
    g_mock_be.memcpy_h2d = mock_memcpy_h2d;
    g_mock_be.memcpy_d2h = mock_memcpy_d2h;
    g_mock_be.memcpy_d2d = mock_memcpy_d2d;
    g_mock_be.memset_d8 = mock_memset_d8;
    g_mock_be.memset_d32 = mock_memset_d32;
    g_mock_be.memcpy_h2d_async = mock_h2d_async;
    g_mock_be.memcpy_d2h_async = mock_d2h_async;
    g_mock_be.memcpy_d2d_async = mock_d2d_async;
    g_mock_be.memset_d8_async = mock_memset8_async;
    g_mock_be.memset_d32_async = mock_memset32_async;
    g_mock_be.stream_sync = mock_stream_sync;
    g_mock_be.stream_query = mock_stream_query;
    g_mock_be.ctx_sync = mock_ctx_sync;
    g_mock_be.stream_add_callback = mock_add_callback;
    g_mock_be.graph_launch = mock_graph_launch;
    g_mock_qn = g_mock_issue_n = 0;
    g_mock_async_calls = g_mock_launch_calls = 0;
    g_mock_graph_launch_calls = g_mock_graph_node_execs = 0;
    g_mock_callback_calls = 0;
    c->be = &g_mock_be;
}

/* ------------------------------------------------------------------------ */

int main(void)
{
    CUdevice dev = -1;
    CUcontext ctx = NULL;
    CUmodule mod = NULL;

    printf("== kudatest: KUDA core host self-test (CPU sim) ==\n");

    /* --- A: init, driver & device --------------------------------------- */
    CHECK_R(kuInit(0));
    CHECK(kuInit(1) == KUDA_ERROR_INVALID_VALUE);
    int ver = 0;
    CHECK_R(kuDriverGetVersion(&ver));
    CHECK(ver > 0);
    int ndev = 0;
    CHECK_R(kuDeviceGetCount(&ndev));
    CHECK(ndev >= 1);
    CHECK(kuDeviceGet(&dev, 9999) == KUDA_ERROR_INVALID_DEVICE);
    CHECK_R(kuDeviceGet(&dev, 0));
    char name[64] = {0};
    CHECK_R(kuDeviceGetName(name, sizeof(name), dev));
    CHECK(strstr(name, "sim") != NULL);
    size_t total = 0;
    CHECK_R(kuDeviceTotalMem_v2(&total, dev));
    CHECK(total > 0);
    int maj = -1, min = -1;
    CHECK_R(kuDeviceComputeCapability(&maj, &min, dev));
    int attr = 0;
    CHECK_R(kuDeviceGetAttribute(&attr,
        KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, dev));
    CHECK(attr == 1024);
    CHECK(kuDeviceGetAttribute(&attr,
        KU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH + 5000, dev) != KUDA_SUCCESS);
    const char *es = NULL;
    CHECK_R(kuGetErrorString(KUDA_SUCCESS, &es));
    CHECK(es != NULL);

    /* --- B: context ------------------------------------------------------ */
    CHECK_R(kuCtxCreate_v2(&ctx, 0, dev));
    CUcontext cur = NULL;
    CHECK_R(kuCtxGetCurrent(&cur));
    CHECK(cur == ctx);
    CUdevice cdev = -1;
    CHECK_R(kuCtxGetDevice(&cdev));
    CHECK(cdev == dev);
    CHECK_R(kuCtxSynchronize());

    /* --- C: module & function (sim descriptor) -------------------------- */
    CHECK_R(kuModuleLoadData(&mod, (const void *)&kuda_sim_module_ops));
    CUfunction f_vec = NULL, f_gemv = NULL, f_scale = NULL, f_rmsadd = NULL,
               f_rmsadds = NULL, f_rmsaddsn = NULL, f_gelumul = NULL;
    CHECK_R(kuModuleGetFunction(&f_vec, mod, "vec_add"));
    CHECK_R(kuModuleGetFunction(&f_gemv, mod, "gemv"));
    CHECK_R(kuModuleGetFunction(&f_scale, mod, "scale_f32"));
    CHECK_R(kuModuleGetFunction(&f_rmsadd, mod, "rms_add"));
    CHECK_R(kuModuleGetFunction(&f_rmsadds, mod, "rms_add_scale"));
    CHECK_R(kuModuleGetFunction(&f_rmsaddsn, mod, "rms_add_scale_norm"));
    CHECK_R(kuModuleGetFunction(&f_gelumul, mod, "gelu_mul"));
    CUfunction f_again = NULL;
    CHECK_R(kuModuleGetFunction(&f_again, mod, "vec_add"));
    CHECK(f_again == f_vec); /* one handle per kernel */
    CUfunction f_bad = NULL;
    CHECK(kuModuleGetFunction(&f_bad, mod, "no_such_kernel")
              == KUDA_ERROR_NOT_FOUND);
    CHECK(kuModuleGetFunction(&f_bad, NULL, "vec_add")
              == KUDA_ERROR_INVALID_VALUE);
    int fattr = 0;
    CHECK_R(kuFuncGetAttribute(&fattr, KU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
        f_vec));
    CHECK(fattr == 1024);
    CHECK_R(kuFuncGetAttribute(&fattr, KU_FUNC_ATTRIBUTE_PTX_VERSION, f_vec));
    CHECK(fattr == 0); /* binary-only */
    CHECK(kuFuncGetAttribute(NULL, KU_FUNC_ATTRIBUTE_NUM_REGS, f_vec)
              == KUDA_ERROR_INVALID_VALUE);

    /* --- D: device memory ----------------------------------------------- */
    size_t f0 = 0, t0 = 0;
    CHECK_R(kuMemGetInfo_v2(&f0, &t0));
    CUdeviceptr dA = 0, dB = 0, dC = 0;
    const int N = 1000;
    CHECK(kuMemAlloc_v2(&dA, 0) == KUDA_ERROR_INVALID_VALUE);
    CHECK_R(kuMemAlloc_v2(&dA, (size_t)N * 4));
    CHECK_R(kuMemAlloc_v2(&dB, (size_t)N * 4));
    CHECK_R(kuMemAlloc_v2(&dC, (size_t)N * 4));
    size_t f1 = 0;
    CHECK_R(kuMemGetInfo_v2(&f1, &t0));
    CHECK(f1 < f0);
    float *ha = (float *)malloc((size_t)N * 4);
    float *hb = (float *)malloc((size_t)N * 4);
    float *hc = (float *)malloc((size_t)N * 4);
    for (int i = 0; i < N; i++) {
        ha[i] = (float)i * 0.25f;
        hb[i] = (float)(N - i) * -0.5f;
    }
    CHECK_R(kuMemcpyHtoD_v2(dA, ha, (size_t)N * 4));
    CHECK_R(kuMemcpyHtoD_v2(dB, hb, (size_t)N * 4));
    /* memset round-trip */
    CUdeviceptr dM = 0;
    CHECK_R(kuMemAlloc_v2(&dM, 256));
    CHECK_R(kuMemsetD8_v2(dM, 0x5a, 256));
    CHECK_R(kuMemcpyDtoH_v2(hc, dM, 256));
    CHECK(((uint8_t *)hc)[0] == 0x5a && ((uint8_t *)hc)[255] == 0x5a);
    CHECK_R(kuMemsetD32_v2(dM, 0xdeadbeef, 64));
    CHECK_R(kuMemcpyDtoH_v2(hc, dM, 256));
    CHECK(((uint32_t *)hc)[63] == 0xdeadbeefu);
    /* DtoD copy integrity */
    CUdeviceptr dD = 0;
    CHECK_R(kuMemAlloc_v2(&dD, (size_t)N * 4));
    CHECK_R(kuMemcpyDtoD_v2(dD, dA, (size_t)N * 4));
    CHECK_R(kuMemcpyDtoH_v2(hc, dD, (size_t)N * 4));
    CHECK(memcmp(hc, ha, (size_t)N * 4) == 0);
    CHECK_R(kuMemFree_v2(dD));
    CHECK(kuMemFree_v2(dD) == KUDA_ERROR_INVALID_VALUE); /* double free */

    /* --- E: launches vs CPU references ---------------------------------- */
    /* vec_add */
    void *p[4] = { &dA, &dB, &dC, (int[]){ N } };
    CHECK_R(launch1d(f_vec, N, 128, p));
    CHECK_R(kuMemcpyDtoH_v2(hc, dC, (size_t)N * 4));
    int ok = 1;
    for (int i = 0; i < N; i++)
        if (!closef(hc[i], ha[i] + hb[i], 1e-5f)) { ok = 0; break; }
    CHECK(ok);

    /* gemv: y = W x + bias */
    const int GN = 16, GK = 64;
    CUdeviceptr dW = 0, dX = 0, dBi = 0, dY = 0;
    CHECK_R(kuMemAlloc_v2(&dW, (size_t)GN * GK * 4));
    CHECK_R(kuMemAlloc_v2(&dX, (size_t)GK * 4));
    CHECK_R(kuMemAlloc_v2(&dBi, (size_t)GN * 4));
    CHECK_R(kuMemAlloc_v2(&dY, (size_t)GN * 4));
    static float w[GN * GK], x[GK], bi[GN], y[GN], yref[GN];
    for (int i = 0; i < GN * GK; i++) w[i] = (float)(i % 7) * 0.125f - 0.5f;
    for (int i = 0; i < GK; i++) x[i] = (float)(i % 5) * 0.2f;
    for (int i = 0; i < GN; i++) bi[i] = (float)i * 0.01f;
    CHECK_R(kuMemcpyHtoD_v2(dW, w, sizeof(w)));
    CHECK_R(kuMemcpyHtoD_v2(dX, x, sizeof(x)));
    CHECK_R(kuMemcpyHtoD_v2(dBi, bi, sizeof(bi)));
    void *pg[6] = { &dW, &dX, &dBi, &dY, (int[]){ GN }, (int[]){ GK } };
    CHECK_R(launch1d(f_gemv, GN, 128, pg));
    CHECK_R(kuMemcpyDtoH_v2(y, dY, sizeof(y)));
    ref_gemv(w, x, bi, yref, GN, GK);
    ok = 1;
    for (int i = 0; i < GN; i++)
        if (!closef(y[i], yref[i], 1e-3f)) { ok = 0; break; }
    CHECK(ok);

    /* scale_f32: x *= s */
    float sv = 2.5f;
    CUdeviceptr dS = 0;
    CHECK_R(kuMemAlloc_v2(&dS, 4));
    CHECK_R(kuMemcpyHtoD_v2(dS, &sv, 4));
    void *ps[3] = { &dA, &dS, (int[]){ N } };
    CHECK_R(launch1d(f_scale, N, 128, ps));
    CHECK_R(kuMemcpyDtoH_v2(hc, dA, (size_t)N * 4));
    ok = 1;
    for (int i = 0; i < N; i++)
        if (!closef(hc[i], (float)i * 0.25f * 2.5f, 1e-4f)) { ok = 0; break; }
    CHECK(ok);
    CHECK_R(kuMemFree_v2(dS));

    /* rms_add family (rows=4, cols=128, per-row threads) */
    const int RN = 4, RC = 128;
    float eps = 1e-5f;
    CUdeviceptr dx4 = 0, dg = 0, dr = 0, dy = 0, dy2 = 0, ds4 = 0, dg2 = 0;
    CHECK_R(kuMemAlloc_v2(&dx4, (size_t)RN * RC * 4));
    CHECK_R(kuMemAlloc_v2(&dg, (size_t)RC * 4));
    CHECK_R(kuMemAlloc_v2(&dg2, (size_t)RC * 4));
    CHECK_R(kuMemAlloc_v2(&dr, (size_t)RN * RC * 4));
    CHECK_R(kuMemAlloc_v2(&dy, (size_t)RN * RC * 4));
    CHECK_R(kuMemAlloc_v2(&dy2, (size_t)RN * RC * 4));
    CHECK_R(kuMemAlloc_v2(&ds4, 4));
    static float xr[RN * RC], gr[RC], g2r[RC], rr[RN * RC], yr[RN * RC];
    for (int i = 0; i < RN * RC; i++) xr[i] = (float)(i % 13) * 0.1f - 0.6f;
    for (int i = 0; i < RC; i++) {
        gr[i] = 1.0f + 0.01f * (float)(i % 3);
        g2r[i] = 2.0f - 0.02f * (float)(i % 5);
    }
    for (int i = 0; i < RN * RC; i++) rr[i] = (float)(i % 31) * 0.05f;
    sv = 0.75f;
    CHECK_R(kuMemcpyHtoD_v2(dx4, xr, sizeof(xr)));
    CHECK_R(kuMemcpyHtoD_v2(dg, gr, sizeof(gr)));
    CHECK_R(kuMemcpyHtoD_v2(dg2, g2r, sizeof(g2r)));
    CHECK_R(kuMemcpyHtoD_v2(dr, rr, sizeof(rr)));
    CHECK_R(kuMemcpyHtoD_v2(ds4, &sv, 4));

    void *prms[7] = { &dx4, &dg, &dr, &dy,
                      (int[]){ RN }, (int[]){ RC }, &eps };
    CHECK_R(launch1d(f_rmsadd, RN, 64, prms));
    CHECK_R(kuMemcpyDtoH_v2(yr, dy, sizeof(yr)));
    ok = 1;
    for (int r = 0; r < RN && ok; r++) {
        float t[RN * RC];
        ref_rms(xr + r * RC, gr, t, RC, eps);
        for (int j = 0; j < RC; j++)
            if (!closef(yr[r * RC + j], rr[r * RC + j] + t[j], 1e-3f)) {
                ok = 0; break;
            }
    }
    CHECK(ok);

    /* rms_add_scale: y = (r + rms(x)*g) * s0 */
    void *prms2[8] = { &dx4, &dg, &dr, &ds4, &dy,
                       (int[]){ RN }, (int[]){ RC }, &eps };
    CHECK_R(launch1d(f_rmsadds, RN, 64, prms2));
    CHECK_R(kuMemcpyDtoH_v2(yr, dy, sizeof(yr)));
    ok = 1;
    for (int r = 0; r < RN && ok; r++) {
        float t[RN * RC];
        ref_rms(xr + r * RC, gr, t, RC, eps);
        for (int j = 0; j < RC; j++)
            if (!closef(yr[r * RC + j], (rr[r * RC + j] + t[j]) * 0.75f,
                        1e-3f)) { ok = 0; break; }
    }
    CHECK(ok);

    /* rms_add_scale_norm: y2 = rms((r + rms(x)*g)*s0)*g2 */
    void *prms3[10] = { &dx4, &dg, &dr, &ds4, &dy, &dg2, &dy2,
                        (int[]){ RN }, (int[]){ RC }, &eps };
    CHECK_R(launch1d(f_rmsaddsn, RN, 64, prms3));
    CHECK_R(kuMemcpyDtoH_v2(yr, dy, sizeof(yr)));
    static float y2r[RN * RC];
    CHECK_R(kuMemcpyDtoH_v2(y2r, dy2, sizeof(y2r)));
    ok = 1;
    for (int r = 0; r < RN && ok; r++) {
        float t1[RN * RC], t2[RN * RC];
        ref_rms(xr + r * RC, gr, t1, RC, eps);
        for (int j = 0; j < RC; j++)
            t1[j] = (rr[r * RC + j] + t1[j]) * 0.75f;
        /* re-normalize with a plain-RMS pass over the composed y row */
        float ss = 0.0f;
        for (int j = 0; j < RC; j++) ss += t1[j] * t1[j];
        float inv = 1.0f / sqrtf(ss / (float)RC + eps);
        for (int j = 0; j < RC; j++) t2[j] = g2r[j] * t1[j] * inv;
        if (memcmp(yr + r * RC, yr + r * RC, 0)) return 1; /* no-op */
        for (int j = 0; j < RC; j++) {
            if (!closef(y2r[r * RC + j], t2[j], 2e-3f)) { ok = 0; break; }
        }
    }
    CHECK(ok);

    /* gelu_mul: h = gelu(g) * u (reuse xr as gate, rr as up) */
    CUdeviceptr dh = 0;
    CHECK_R(kuMemAlloc_v2(&dh, (size_t)RN * RC * 4));
    void *pge[4] = { &dx4, &dr, &dh, (int[]){ RN * RC } };
    CHECK_R(launch1d(f_gelumul, RN * RC, 128, pge));
    CHECK_R(kuMemcpyDtoH_v2(yr, dh, (size_t)RN * RC * 4));
    ok = 1;
    for (int i = 0; i < RN * RC; i++)
        if (!closef(yr[i], ref_gelu(xr[i]) * rr[i], 1e-4f)) { ok = 0; break; }
    CHECK(ok);

    /* q5k_row: dequant one synthetic Q5_K row and compare to expectations */
    CUfunction f_q5k = NULL;
    CHECK_R(kuModuleGetFunction(&f_q5k, mod, "q5k_row"));
    const int QK = 256; /* one super-block */
    uint8_t qblk[176];
    uint8_t nib[128], hi[32];
    for (int i = 0; i < 128; i++) nib[i] = (uint8_t)((i * 17) & 0xff);
    for (int i = 0; i < 32; i++) hi[i] = (uint8_t)((i * 7) & 0xff);
    float ds8[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    float ms8[8] = { 0, 1, 2, 0, 1, 2, 0, 1 };
    pack_q5k(qblk, 1.0f, 0.0f, ds8, ms8, nib, hi);
    CUdeviceptr dW5 = 0, dY5 = 0;
    CHECK_R(kuMemAlloc_v2(&dW5, 176));
    CHECK_R(kuMemAlloc_v2(&dY5, (size_t)QK * 4));
    CHECK_R(kuMemcpyHtoD_v2(dW5, qblk, 176));
    void *pq5[4] = { &dW5, &dY5, (int[]){ 0 }, (int[]){ QK } };
    CHECK_R(launch1d(f_q5k, QK / 256, 64, pq5));
    static float yq[QK];
    CHECK_R(kuMemcpyDtoH_v2(yq, dY5, sizeof(yq)));
    /* reference: same block walk as the ggml dequant */
    ok = 1;
    for (int j = 0; j < 8 && ok; j++) {
        float s = (j < 4) ? (float)(qblk[4 + j] & 63) : (float)(((qblk[4 + j + 4] & 0xF) | ((qblk[4 + j - 4] >> 6) << 4)));
        float w0 = 1.0f * s; /* d=1, min=0 -> ds=d*s, mm=0 */
        for (int l = 0; l < 32; l++) {
            uint8_t byte = qblk[48 + (j / 2) * 32 + l];
            uint32_t v = (j & 1) ? (byte >> 4) : (byte & 0xF);
            v |= ((uint32_t)(qblk[16 + l] >> j) & 1u) << 4;
            if (!closef(yq[j * 32 + l], w0 * (float)v, 1e-3f)) { ok = 0; break; }
        }
    }
    CHECK(ok);
    CHECK_R(kuMemFree_v2(dW5));
    CHECK_R(kuMemFree_v2(dY5));

    /* --- E2: launch error paths ----------------------------------------- */
    CHECK(kuLaunchKernel(f_vec, 1, 1, 1, 0, 1, 1, 0, NULL, p, NULL)
              == KUDA_ERROR_INVALID_VALUE);           /* blockDim.x == 0 */
    CHECK(kuLaunchKernel(NULL, 1, 1, 1, 128, 1, 1, 0, NULL, p, NULL)
              == KUDA_ERROR_INVALID_HANDLE);
    CHECK(kuLaunchKernel(f_vec, 1, 1, 1, 128, 1, 1, 0, NULL, NULL, NULL)
              == KUDA_ERROR_INVALID_VALUE);           /* params for nparams>0 */

    /* --- F: streams & events -------------------------------------------- */
    CUstream st = NULL;
    CHECK_R(kuStreamCreate(&st, 0));
    CHECK_R(launch1d(f_vec, N, 128, p));  /* default stream */
    void *pst[4] = { &dA, &dB, &dC, (int[]){ N } };
    CHECK(kuLaunchKernel(f_vec, (N + 127) / 128, 1, 1, 128, 1, 1, 0, st, pst,
              NULL) == KUDA_SUCCESS);
    CHECK_R(kuStreamSynchronize(st));
    CHECK_R(kuStreamQuery(st));

    /* async copy family (sim: completes inline, must preserve data) */
    for (int i = 0; i < N; i++) ha[i] = (float)i + 0.5f;
    CHECK_R(kuMemcpyHtoDAsync(dA, ha, (size_t)N * 4, st));
    CHECK_R(kuMemcpyDtoDAsync(dB, dA, (size_t)N * 4, st));
    memset(hc, 0, (size_t)N * 4);
    CHECK_R(kuMemcpyDtoHAsync(hc, dB, (size_t)N * 4, st));
    ok = memcmp(hc, ha, (size_t)N * 4) == 0;
    CHECK(ok);
    /* async on the default stream (NULL) is legal */
    CHECK_R(kuMemsetD8Async(dM, 0x33, 256, NULL));
    CHECK_R(kuMemcpyDtoH_v2(hc, dM, 256));
    CHECK(((uint8_t *)hc)[0] == 0x33 && ((uint8_t *)hc)[255] == 0x33);
    CHECK_R(kuMemsetD32Async(dM, 0x12345678u, 64, st));
    CHECK_R(kuMemcpyDtoH_v2(hc, dM, 256));
    CHECK(((uint32_t *)hc)[0] == 0x12345678u);
    /* bad stream handle rejected before touching memory */
    CHECK(kuMemcpyHtoDAsync(dA, ha, 4, (CUstream)&g_cb_count)
              == KUDA_ERROR_INVALID_HANDLE);
    /* stream completion callback fires with SUCCESS + userData */
    g_cb_count = 0; g_cb_user = NULL;
    CHECK_R(kuStreamAddCallback(st, stream_cb, (void *)0xbeef, 0));
    CHECK(g_cb_count == 1 && g_cb_user == (void *)0xbeef);
    CHECK(g_cb_status == KUDA_SUCCESS);
    CHECK(kuStreamAddCallback(st, NULL, NULL, 0) == KUDA_ERROR_INVALID_VALUE);
    CHECK(kuStreamAddCallback(st, stream_cb, NULL, 1)
              == KUDA_ERROR_INVALID_VALUE);

    CUevent e0 = NULL, e1 = NULL;
    CHECK_R(kuEventCreate(&e0, 0));
    CHECK_R(kuEventCreate(&e1, 0));
    float ms = -1.0f;
    CHECK(kuEventElapsedTime(&ms, e0, e1) == KUDA_ERROR_INVALID_HANDLE);
    CHECK_R(kuEventRecord(e0, st));
    CHECK_R(kuStreamWaitEvent(st, e0, 0));
    CHECK_R(kuEventRecord(e1, st));
    CHECK_R(kuEventSynchronize(e1));
    CHECK_R(kuEventQuery(e1));
    CHECK_R(kuEventElapsedTime(&ms, e0, e1));
    CHECK(ms >= 0.0f && ms < 1000.0f);
    CHECK_R(kuEventDestroy(e0));
    CHECK_R(kuEventDestroy(e1));
    CHECK_R(kuStreamDestroy(st));
    /* stale stream handle after destroy: async paths must refuse it */
    CHECK(kuMemcpyHtoDAsync(dA, ha, 4, st) == KUDA_ERROR_INVALID_HANDLE);
    CHECK(kuStreamAddCallback(st, stream_cb, NULL, 0)
              == KUDA_ERROR_INVALID_HANDLE);

    /* --- H: kublas (cuBLAS thin shell over gemm_ex) ----------------------- */
    cublasHandle_t bh = NULL;
    CHECK_CB(cublasCreate(&bh));
    CHECK(bh != NULL);
    CHECK(cublasCreate(NULL) == CUBLAS_STATUS_INVALID_VALUE);

    CUstream hst = NULL;
    CHECK_R(kuStreamCreate(&hst, 0));
    CHECK_CB(cublasSetStream(bh, hst));
    CUstream gs = NULL;
    CHECK_CB(cublasGetStream(bh, &gs));
    CHECK(gs == hst);

    cublasPointerMode_t pm = CUBLAS_POINTER_MODE_DEVICE;
    CHECK_CB(cublasGetPointerMode(bh, &pm));
    CHECK(pm == CUBLAS_POINTER_MODE_HOST);
    cublasMath_t mm = CUBLAS_DEFAULT_MATH;
    CHECK_CB(cublasSetMathMode(bh, CUBLAS_TF32_TENSOR_OP_MATH));
    CHECK_CB(cublasGetMathMode(bh, &mm));
    CHECK(mm == CUBLAS_TF32_TENSOR_OP_MATH);
    CHECK_CB(cublasSetMathMode(bh, CUBLAS_DEFAULT_MATH));

    /* Sgemm: every (opA,opB) combination against the column-major oracle. */
    {
        int M = 3, Nn = 4, Kk = 5;
        const int ops[2] = { CUBLAS_OP_N, CUBLAS_OP_T };
        for (int ai = 0; ai < 2; ai++) {
            for (int bi = 0; bi < 2; bi++) {
                int tA = ops[ai], tB = ops[bi];
                int lda = (tA == CUBLAS_OP_N) ? M : Kk;
                int ldb = (tB == CUBLAS_OP_N) ? Kk : Nn;
                int nA = lda * ((tA == CUBLAS_OP_N) ? Kk : M);
                int nB = ldb * ((tB == CUBLAS_OP_N) ? Nn : Kk);
                int nC = M * Nn;
                float *A = (float *)malloc((size_t)nA * 4);
                float *B = (float *)malloc((size_t)nB * 4);
                float *Ci = (float *)malloc((size_t)nC * 4);
                float *Cr = (float *)malloc((size_t)nC * 4);
                float *Co = (float *)malloc((size_t)nC * 4);
                for (int i = 0; i < nA; i++) A[i] = (float)(i % 7) * 0.5f - 1.0f;
                for (int i = 0; i < nB; i++) B[i] = (float)(i % 5) * 0.25f;
                for (int i = 0; i < nC; i++) Ci[i] = (float)(i % 3) * 0.125f;
                float alpha = 1.5f, beta = 0.75f;
                ref_gemm_cm(tA, tB, M, Nn, Kk, alpha, A, lda, B, ldb, beta, Ci,
                            M, Cr);
                CUdeviceptr dA2 = 0, dB2 = 0, dC2 = 0;
                CHECK_R(kuMemAlloc_v2(&dA2, (size_t)nA * 4));
                CHECK_R(kuMemAlloc_v2(&dB2, (size_t)nB * 4));
                CHECK_R(kuMemAlloc_v2(&dC2, (size_t)nC * 4));
                CHECK_R(kuMemcpyHtoD_v2(dA2, A, (size_t)nA * 4));
                CHECK_R(kuMemcpyHtoD_v2(dB2, B, (size_t)nB * 4));
                CHECK_R(kuMemcpyHtoD_v2(dC2, Ci, (size_t)nC * 4));
                CHECK_CB(cublasSgemm(bh, tA, tB, M, Nn, Kk, &alpha,
                          (float *)(uintptr_t)dA2, lda, (float *)(uintptr_t)dB2,
                          ldb, &beta, (float *)(uintptr_t)dC2, M));
                CHECK_R(kuMemcpyDtoH_v2(Co, dC2, (size_t)nC * 4));
                int gok = 1;
                for (int i = 0; i < nC; i++)
                    if (!closef(Co[i], Cr[i], 1e-3f)) { gok = 0; break; }
                CHECK(gok);
                CHECK_R(kuMemFree_v2(dA2));
                CHECK_R(kuMemFree_v2(dB2));
                CHECK_R(kuMemFree_v2(dC2));
                free(A); free(B); free(Ci); free(Cr); free(Co);
            }
        }
    }

    /* Sgemv: opN and opT against the column-major oracle. */
    {
        int M = 4, Nn = 3;
        const int ops[2] = { CUBLAS_OP_N, CUBLAS_OP_T };
        for (int oi = 0; oi < 2; oi++) {
            int t = ops[oi];
            int lda = (t == CUBLAS_OP_N) ? M : Nn;
            int nA = lda * ((t == CUBLAS_OP_N) ? Nn : M);
            float *A = (float *)malloc((size_t)nA * 4);
            float xv[Nn], y0[M], yr[M], yo[M];
            for (int i = 0; i < nA; i++) A[i] = (float)(i % 6) * 0.3f - 0.7f;
            for (int i = 0; i < Nn; i++) xv[i] = (float)(i + 1) * 0.4f;
            for (int i = 0; i < M; i++) y0[i] = (float)(i % 2) * 0.5f;
            float alpha = 2.0f, beta = 0.5f;
            ref_sgemv_cm(t, M, Nn, alpha, A, lda, xv, beta, y0, yr);
            CUdeviceptr dA3 = 0, dX = 0, dY = 0;
            CHECK_R(kuMemAlloc_v2(&dA3, (size_t)nA * 4));
            CHECK_R(kuMemAlloc_v2(&dX, (size_t)Nn * 4));
            CHECK_R(kuMemAlloc_v2(&dY, (size_t)M * 4));
            CHECK_R(kuMemcpyHtoD_v2(dA3, A, (size_t)nA * 4));
            CHECK_R(kuMemcpyHtoD_v2(dX, xv, (size_t)Nn * 4));
            CHECK_R(kuMemcpyHtoD_v2(dY, y0, (size_t)M * 4));
            CHECK_CB(cublasSgemv(bh, t, M, Nn, &alpha, (float *)(uintptr_t)dA3,
                          lda, (float *)(uintptr_t)dX, 1, &beta,
                          (float *)(uintptr_t)dY, 1));
            CHECK_R(kuMemcpyDtoH_v2(yo, dY, (size_t)M * 4));
            int vok = 1;
            for (int i = 0; i < M; i++)
                if (!closef(yo[i], yr[i], 1e-3f)) { vok = 0; break; }
            CHECK(vok);
            CHECK_R(kuMemFree_v2(dA3));
            CHECK_R(kuMemFree_v2(dX));
            CHECK_R(kuMemFree_v2(dY));
            free(A);
        }
    }

    /* GemmEx: R_32F mirrors Sgemm; a non-FP32 type is rejected. */
    {
        int M = 2, Nn = 2, Kk = 3;
        float A[6] = { 1, 2, 3, 4, 5, 6 };       /* lda=M=2, 3 cols */
        float B[6] = { 1, 0, 0, 1, 1, 1 };        /* ldb=Kk=3, 2 cols */
        float Ci[4] = { 0 }, Cre[4], Co[4];
        float alpha = 1.0f, beta = 0.0f;
        ref_gemm_cm(CUBLAS_OP_N, CUBLAS_OP_N, M, Nn, Kk, alpha, A, M, B, Kk,
                    beta, Ci, M, Cre);
        CUdeviceptr dA4 = 0, dB4 = 0, dC4 = 0;
        CHECK_R(kuMemAlloc_v2(&dA4, sizeof(A)));
        CHECK_R(kuMemAlloc_v2(&dB4, sizeof(B)));
        CHECK_R(kuMemAlloc_v2(&dC4, sizeof(Ci)));
        CHECK_R(kuMemcpyHtoD_v2(dA4, A, sizeof(A)));
        CHECK_R(kuMemcpyHtoD_v2(dB4, B, sizeof(B)));
        CHECK_R(kuMemcpyHtoD_v2(dC4, Ci, sizeof(Ci)));
        CHECK(cublasGemmEx(bh, CUBLAS_OP_N, CUBLAS_OP_N, M, Nn, Kk, &alpha,
                    (void *)(uintptr_t)dA4, CUDA_R_32F, M, (void *)(uintptr_t)dB4,
                    CUDA_R_32F, Kk, &beta, (void *)(uintptr_t)dC4, CUDA_R_32F, M,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
              == CUBLAS_STATUS_SUCCESS);
        CHECK_R(kuMemcpyDtoH_v2(Co, dC4, sizeof(Co)));
        int eok = 1;
        for (int i = 0; i < 4; i++)
            if (!closef(Co[i], Cre[i], 1e-3f)) { eok = 0; break; }
        CHECK(eok);
        /* half precision is out of scope for the M0 shell */
        CHECK(cublasGemmEx(bh, CUBLAS_OP_N, CUBLAS_OP_N, M, Nn, Kk, &alpha,
                    (void *)(uintptr_t)dA4, CUDA_R_16F, M, (void *)(uintptr_t)dB4,
                    CUDA_R_16F, Kk, &beta, (void *)(uintptr_t)dC4, CUDA_R_16F, M,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
              == CUBLAS_STATUS_NOT_SUPPORTED);
        CHECK_R(kuMemFree_v2(dA4));
        CHECK_R(kuMemFree_v2(dB4));
        CHECK_R(kuMemFree_v2(dC4));
    }

    /* kublas error paths (no memory touched on rejection) */
    CHECK(cublasSgemm(NULL, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 1, NULL, NULL, 1,
              NULL, 1, NULL, NULL, 1) == CUBLAS_STATUS_NOT_INITIALIZED);
    CHECK(cublasSgemm(bh, CUBLAS_OP_C, CUBLAS_OP_N, 2, 2, 2, &((float){1}),
              NULL, 2, NULL, 2, &((float){0}), NULL, 2)
          == CUBLAS_STATUS_NOT_SUPPORTED);
    CHECK(cublasSgemm(bh, CUBLAS_OP_N, CUBLAS_OP_N, 0, 3, 2, &((float){1}),
              NULL, 1, NULL, 1, &((float){0}), NULL, 1)
          == CUBLAS_STATUS_SUCCESS);                /* empty output */
    CHECK(cublasSgemm(bh, CUBLAS_OP_N, CUBLAS_OP_N, -1, 3, 2, &((float){1}),
              NULL, 1, NULL, 1, &((float){0}), NULL, 1)
          == CUBLAS_STATUS_INVALID_VALUE);
    /* device pointer mode is not supported for the scalars */
    CHECK_CB(cublasSetPointerMode(bh, CUBLAS_POINTER_MODE_DEVICE));
    CHECK(cublasSgemm(bh, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2, &((float){1}),
              NULL, 2, NULL, 2, &((float){0}), NULL, 2)
          == CUBLAS_STATUS_NOT_SUPPORTED);
    CHECK_CB(cublasSetPointerMode(bh, CUBLAS_POINTER_MODE_HOST));
    /* strided Sgemv needs a dedicated twin: rejected, not mis-read */
    CHECK(cublasSgemv(bh, CUBLAS_OP_N, 2, 2, &((float){1}), NULL, 2, NULL, 2,
              &((float){0}), NULL, 1) == CUBLAS_STATUS_NOT_SUPPORTED);
    CHECK(cublasGetStatusString(CUBLAS_STATUS_SUCCESS) != NULL);

    CHECK_CB(cublasDestroy(bh));
    CHECK(cublasDestroy(NULL) == CUBLAS_STATUS_INVALID_VALUE);
    CHECK_R(kuStreamDestroy(hst));

    /* --- K: kublas batched / strided-batched GEMM ------------------------ */
    cublasHandle_t kh = NULL;
    CHECK_CB(cublasCreate(&kh));
    /* Strided: every (opA,opB) combination, batch matrices packed contiguously
     * and walked by an element stride, against the column-major oracle. */
    {
        int M = 3, Nn = 4, Kk = 5, batch = 2;
        const int ops[2] = { CUBLAS_OP_N, CUBLAS_OP_T };
        for (int ai = 0; ai < 2; ai++)
        for (int bi = 0; bi < 2; bi++) {
            int tA = ops[ai], tB = ops[bi];
            int lda = (tA == CUBLAS_OP_N) ? M : Kk;
            int ldb = (tB == CUBLAS_OP_N) ? Kk : Nn;
            int nA = lda * ((tA == CUBLAS_OP_N) ? Kk : M);
            int nB = ldb * ((tB == CUBLAS_OP_N) ? Nn : Kk);
            int nC = M * Nn;
            long long sA = nA, sB = nB, sC = nC;
            float *A = (float *)malloc((size_t)batch * nA * 4);
            float *B = (float *)malloc((size_t)batch * nB * 4);
            float *Ci = (float *)malloc((size_t)batch * nC * 4);
            float *Cr = (float *)malloc((size_t)batch * nC * 4);
            float *Co = (float *)malloc((size_t)batch * nC * 4);
            for (int b = 0; b < batch; b++) {
                float *Ab = A + (size_t)b * sA, *Bb = B + (size_t)b * sB;
                float *Cb = Ci + (size_t)b * sC;
                for (int i = 0; i < nA; i++) Ab[i] = (float)((i + 3 * b) % 7) * 0.5f - 1.0f;
                for (int i = 0; i < nB; i++) Bb[i] = (float)((i + 5 * b) % 5) * 0.25f;
                for (int i = 0; i < nC; i++) Cb[i] = (float)((i + b) % 3) * 0.125f;
            }
            float alpha = 1.5f, beta = 0.5f;
            for (int b = 0; b < batch; b++)
                ref_gemm_cm(tA, tB, M, Nn, Kk, alpha, A + (size_t)b * sA, lda,
                            B + (size_t)b * sB, ldb, beta, Ci + (size_t)b * sC, M,
                            Cr + (size_t)b * sC);
            CUdeviceptr dA = 0, dB = 0, dC = 0;
            CHECK_R(kuMemAlloc_v2(&dA, (size_t)batch * nA * 4));
            CHECK_R(kuMemAlloc_v2(&dB, (size_t)batch * nB * 4));
            CHECK_R(kuMemAlloc_v2(&dC, (size_t)batch * nC * 4));
            CHECK_R(kuMemcpyHtoD_v2(dA, A, (size_t)batch * nA * 4));
            CHECK_R(kuMemcpyHtoD_v2(dB, B, (size_t)batch * nB * 4));
            CHECK_R(kuMemcpyHtoD_v2(dC, Ci, (size_t)batch * nC * 4));
            CHECK_CB(cublasSgemmStridedBatched(kh, tA, tB, M, Nn, Kk, &alpha,
                        (float *)(uintptr_t)dA, lda, sA, (float *)(uintptr_t)dB,
                        ldb, sB, &beta, (float *)(uintptr_t)dC, M, sC, batch));
            CHECK_R(kuMemcpyDtoH_v2(Co, dC, (size_t)batch * nC * 4));
            int ok = 1;
            for (int i = 0; i < batch * nC; i++)
                if (!closef(Co[i], Cr[i], 1e-3f)) { ok = 0; break; }
            CHECK(ok);
            CHECK_R(kuMemFree_v2(dA)); CHECK_R(kuMemFree_v2(dB));
            CHECK_R(kuMemFree_v2(dC));
            free(A); free(B); free(Ci); free(Cr); free(Co);
        }
    }
    /* Batched (host array of device matrix pointers), opN/opN, distinct per
     * batch element, against the oracle. */
    {
        int M = 2, Nn = 3, Kk = 2, batch = 3;
        int lda = M, ldb = Kk, ldc = M;
        int nA = M * Kk, nB = Kk * Nn, nC = M * Nn;
        float alpha = 2.0f, beta = 0.25f;
        CUdeviceptr dA[3], dB[3], dC[3];
        const float *Aarr[3], *Barr[3]; float *Carr[3];
        float hA[3][4], hB[3][6], hC[3][6], hR[3][6], hO[3][6];
        for (int b = 0; b < batch; b++) {
            for (int i = 0; i < nA; i++) hA[b][i] = (float)((i + b) % 4) * 0.5f + 1.0f;
            for (int i = 0; i < nB; i++) hB[b][i] = (float)((i + 2 * b) % 6) * 0.3f;
            for (int i = 0; i < nC; i++) hC[b][i] = (float)((i + b) % 3) * 0.2f;
            CHECK_R(kuMemAlloc_v2(&dA[b], (size_t)nA * 4));
            CHECK_R(kuMemAlloc_v2(&dB[b], (size_t)nB * 4));
            CHECK_R(kuMemAlloc_v2(&dC[b], (size_t)nC * 4));
            CHECK_R(kuMemcpyHtoD_v2(dA[b], hA[b], (size_t)nA * 4));
            CHECK_R(kuMemcpyHtoD_v2(dB[b], hB[b], (size_t)nB * 4));
            CHECK_R(kuMemcpyHtoD_v2(dC[b], hC[b], (size_t)nC * 4));
            Aarr[b] = (const float *)(uintptr_t)dA[b];
            Barr[b] = (const float *)(uintptr_t)dB[b];
            Carr[b] = (float *)(uintptr_t)dC[b];
            ref_gemm_cm(CUBLAS_OP_N, CUBLAS_OP_N, M, Nn, Kk, alpha, hA[b], lda,
                        hB[b], ldb, beta, hC[b], ldc, hR[b]);
        }
        CHECK_CB(cublasSgemmBatched(kh, CUBLAS_OP_N, CUBLAS_OP_N, M, Nn, Kk,
                    &alpha, Aarr, lda, Barr, ldb, &beta, Carr, ldc, batch));
        int ok = 1;
        for (int b = 0; b < batch && ok; b++) {
            CHECK_R(kuMemcpyDtoH_v2(hO[b], dC[b], (size_t)nC * 4));
            for (int i = 0; i < nC; i++)
                if (!closef(hO[b][i], hR[b][i], 1e-3f)) { ok = 0; break; }
        }
        CHECK(ok);
        for (int b = 0; b < batch; b++) {
            CHECK_R(kuMemFree_v2(dA[b])); CHECK_R(kuMemFree_v2(dB[b]));
            CHECK_R(kuMemFree_v2(dC[b]));
        }
    }
    /* kublas batched error paths (nothing runs on rejection) */
    CHECK(cublasSgemmBatched(NULL, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 1,
              &((float){1}), NULL, 1, NULL, 1, &((float){0}), NULL, 1, 1)
          == CUBLAS_STATUS_NOT_INITIALIZED);
    CHECK(cublasSgemmStridedBatched(NULL, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 1,
              &((float){1}), NULL, 1, 0, NULL, 1, 0, &((float){0}), NULL, 1, 0, 1)
          == CUBLAS_STATUS_NOT_INITIALIZED);
    CHECK(cublasSgemmBatched(kh, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2, &((float){1}),
              NULL, 2, NULL, 2, &((float){0}), NULL, 2, -1) == CUBLAS_STATUS_INVALID_VALUE);
    CHECK(cublasSgemmStridedBatched(kh, CUBLAS_OP_C, CUBLAS_OP_N, 2, 2, 2,
              &((float){1}), NULL, 2, 0, NULL, 2, 0, &((float){0}), NULL, 2, 0, 1)
          == CUBLAS_STATUS_NOT_SUPPORTED);
    CHECK(cublasSgemmBatched(kh, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2, &((float){1}),
              NULL, 2, NULL, 2, &((float){0}), NULL, 2, 0) == CUBLAS_STATUS_SUCCESS);
    {   /* a NULL matrix pointer inside a nonzero batch is caught */
        const float *badA[1] = { 0 }; const float *badB[1] = { 0 };
        float *badC[1] = { 0 };
        CHECK(cublasSgemmBatched(kh, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2,
                  &((float){1}), badA, 2, badB, 2, &((float){0}), badC, 2, 1)
              == CUBLAS_STATUS_INVALID_VALUE);
    }
    CHECK_CB(cublasSetPointerMode(kh, CUBLAS_POINTER_MODE_DEVICE));
    CHECK(cublasSgemmBatched(kh, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2, &((float){1}),
              NULL, 2, NULL, 2, &((float){0}), NULL, 2, 1) == CUBLAS_STATUS_NOT_SUPPORTED);
    CHECK_CB(cublasSetPointerMode(kh, CUBLAS_POINTER_MODE_HOST));
    CHECK_CB(cublasDestroy(kh));

    /* --- I: CUDA Graphs (explicit DAG + stream capture) ------------------ */
    /* I1: diamond  P1: C1=A+B, P2: C2=A+B, Q: C3=C1+C2 -> 2*(A+B).
     * The combine node depends on both producers; instantiating freezes a
     * topological order and replay runs every node exactly once. */
    {
        CUdeviceptr gA = 0, gB = 0, gC1 = 0, gC2 = 0, gC3 = 0;
        CHECK_R(kuMemAlloc_v2(&gA, (size_t)N * 4));
        CHECK_R(kuMemAlloc_v2(&gB, (size_t)N * 4));
        CHECK_R(kuMemAlloc_v2(&gC1, (size_t)N * 4));
        CHECK_R(kuMemAlloc_v2(&gC2, (size_t)N * 4));
        CHECK_R(kuMemAlloc_v2(&gC3, (size_t)N * 4));
        static float ga[1024], gb[1024], gc3[1024];
        for (int i = 0; i < N; i++) { ga[i] = (float)i * 0.5f; gb[i] = 1.0f - i * 0.1f; }
        CHECK_R(kuMemcpyHtoD_v2(gA, ga, (size_t)N * 4));
        CHECK_R(kuMemcpyHtoD_v2(gB, gb, (size_t)N * 4));
        CHECK_R(kuMemsetD32_v2(gC1, 0, N));
        CHECK_R(kuMemsetD32_v2(gC2, 0, N));
        CHECK_R(kuMemsetD32_v2(gC3, 0, N));

        CUgraph gg = NULL;
        CHECK_R(kuGraphCreate(&gg, 0));
        CHECK(kuGraphCreate(NULL, 0) == KUDA_ERROR_INVALID_VALUE);
        CHECK(kuGraphCreate(&gg, 1) == KUDA_ERROR_INVALID_VALUE);
        CUDA_KERNEL_NODE_PARAMS kp;
        memset(&kp, 0, sizeof(kp));
        kp.func = f_vec;
        kp.gridDimX = (unsigned)((N + 127) / 128); kp.gridDimY = kp.gridDimZ = 1;
        kp.blockDimX = 128; kp.blockDimY = kp.blockDimZ = 1;
        CUgraphNode n1 = NULL, n2 = NULL, n3 = NULL;
        void *p1[4] = { &gA, &gB, &gC1, (int[]){ N } };
        kp.kernelParams = p1;
        CHECK_R(kuGraphAddKernelNode(&n1, gg, NULL, 0, &kp));
        void *p2[4] = { &gA, &gB, &gC2, (int[]){ N } };
        kp.kernelParams = p2;
        CHECK_R(kuGraphAddKernelNode(&n2, gg, NULL, 0, &kp));
        CUgraphNode deps[2] = { n1, n2 };
        void *p3[4] = { &gC1, &gC2, &gC3, (int[]){ N } };
        kp.kernelParams = p3;
        CHECK_R(kuGraphAddKernelNode(&n3, gg, deps, 2, &kp));

        size_t nn = 0;
        CHECK_R(kuGraphGetNodes(gg, NULL, &nn));
        CHECK(nn == 3);
        CUDA_KERNEL_NODE_PARAMS gp;
        CHECK_R(kuGraphKernelNodeGetParams(n3, &gp));
        CHECK(gp.func == f_vec && gp.blockDimX == 128);

        CUgraphExec ge = NULL;
        CHECK_R(kuGraphInstantiate(&ge, gg, 0));
        CHECK(kuGraphInstantiate(&ge, NULL, 0) == KUDA_ERROR_INVALID_VALUE);
        CHECK_R(kuGraphUpload(ge, NULL));
        CHECK_R(kuGraphLaunch(ge, NULL));
        CHECK_R(kuMemcpyDtoH_v2(gc3, gC3, (size_t)N * 4));
        int dok = 1;
        for (int i = 0; i < N; i++)
            if (!closef(gc3[i], 2.0f * (ga[i] + gb[i]), 1e-3f)) { dok = 0; break; }
        CHECK(dok);

        /* The exec deep-copied the nodes, so it stays valid after the graph
         * is destroyed: wipe C3 and replay to prove independence. */
        CHECK_R(kuGraphDestroy(gg));
        CHECK(kuGraphLaunch(NULL, NULL) == KUDA_ERROR_INVALID_HANDLE);
        CHECK_R(kuMemsetD32_v2(gC3, 0, N));
        CHECK_R(kuGraphLaunch(ge, NULL));
        CHECK_R(kuMemcpyDtoH_v2(gc3, gC3, (size_t)N * 4));
        dok = 1;
        for (int i = 0; i < N; i++)
            if (!closef(gc3[i], 2.0f * (ga[i] + gb[i]), 1e-3f)) { dok = 0; break; }
        CHECK(dok);
        CHECK_R(kuGraphExecDestroy(ge));

        /* dependency validation: a node from elsewhere is rejected */
        CUgraph gg2 = NULL;
        CHECK_R(kuGraphCreate(&gg2, 0));
        CHECK(kuGraphAddKernelNode(&n1, gg2, &n3, 1, &kp)
                  == KUDA_ERROR_INVALID_VALUE);
        CHECK(kuGraphDestroy(gg2) == KUDA_SUCCESS);

        CHECK_R(kuMemFree_v2(gA)); CHECK_R(kuMemFree_v2(gB));
        CHECK_R(kuMemFree_v2(gC1)); CHECK_R(kuMemFree_v2(gC2));
        CHECK_R(kuMemFree_v2(gC3));
    }

    /* I2: stream capture records launches instead of running them, then the
     * instantiated graph replays them in order. */
    {
        static float cap_a[1024], cap_b[1024];
        for (int i = 0; i < N; i++) { cap_a[i] = (float)i * 0.25f; cap_b[i] = (float)(N - i) * 0.1f; }
        CUdeviceptr cA = 0, cB = 0, cO = 0;
        CHECK_R(kuMemAlloc_v2(&cA, (size_t)N * 4));
        CHECK_R(kuMemAlloc_v2(&cB, (size_t)N * 4));
        CHECK_R(kuMemAlloc_v2(&cO, (size_t)N * 4));
        CHECK_R(kuMemcpyHtoD_v2(cA, cap_a, (size_t)N * 4));
        CHECK_R(kuMemcpyHtoD_v2(cB, cap_b, (size_t)N * 4));
        CHECK_R(kuMemsetD32_v2(cO, 0, N));

        CUstream cs = NULL;
        CHECK_R(kuStreamCreate(&cs, 0));
        /* A valid exec, kept so we can prove graph launch during a capture is
         * rejected (needs graph-of-graphs, out of M0). */
        CUgraph tg = NULL; CUgraphExec tge = NULL;
        CHECK_R(kuGraphCreate(&tg, 0));
        CUDA_KERNEL_NODE_PARAMS tkp;
        memset(&tkp, 0, sizeof(tkp));
        tkp.func = f_vec;
        tkp.gridDimX = (unsigned)((N + 127) / 128); tkp.gridDimY = tkp.gridDimZ = 1;
        tkp.blockDimX = 128; tkp.blockDimY = tkp.blockDimZ = 1;
        void *tp[4] = { &cA, &cB, &cO, (int[]){ N } };
        tkp.kernelParams = tp;
        CUgraphNode tnode = NULL;
        CHECK_R(kuGraphAddKernelNode(&tnode, tg, NULL, 0, &tkp));
        CHECK_R(kuGraphInstantiate(&tge, tg, 0));
        CHECK_R(kuGraphDestroy(tg));
        CUstreamCaptureStatus stat = CU_STREAM_CAPTURE_STATUS_NONE;
        CHECK_R(kuStreamIsCapturing(cs, &stat));
        CHECK(stat == CU_STREAM_CAPTURE_STATUS_NONE);
        /* cannot capture the legacy default stream */
        CHECK(kuStreamBeginCapture(NULL, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                  == KUDA_ERROR_INVALID_HANDLE);
        CHECK_R(kuStreamBeginCapture(cs, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        CHECK_R(kuStreamIsCapturing(cs, &stat));
        CHECK(stat == CU_STREAM_CAPTURE_STATUS_ACTIVE);
        CHECK(kuStreamBeginCapture(cs, CU_STREAM_CAPTURE_MODE_GLOBAL)
                  == KUDA_ERROR_INVALID_VALUE); /* already capturing */
        /* a graph launch inside a capture is not supported */
        CHECK(kuGraphLaunch(tge, cs) == KUDA_ERROR_NOT_SUPPORTED);

        void *pc[4] = { &cA, &cB, &cO, (int[]){ N } };
        CHECK_R(launch1d_on(f_vec, cs, N, 128, pc));  /* recorded, not run */
        CUgraph cg = NULL;
        CHECK_R(kuStreamEndCapture(cs, &cg));
        CHECK(kuStreamEndCapture(cs, &cg) == KUDA_ERROR_INVALID_VALUE);
        CHECK_R(kuStreamIsCapturing(cs, &stat));
        CHECK(stat == CU_STREAM_CAPTURE_STATUS_NONE);

        /* capture must not have executed: cO is still all zeros */
        static float gobuf[1024];
        CHECK_R(kuMemcpyDtoH_v2(gobuf, cO, (size_t)N * 4));
        int zok = 1;
        for (int i = 0; i < N; i++) if (gobuf[i] != 0.0f) { zok = 0; break; }
        CHECK(zok);

        size_t cn = 0;
        CHECK_R(kuGraphGetNodes(cg, NULL, &cn));
        CHECK(cn == 1);
        CUgraphExec ce = NULL;
        CHECK_R(kuGraphInstantiate(&ce, cg, 0));
        CHECK_R(kuGraphLaunch(ce, cs));
        CHECK_R(kuMemcpyDtoH_v2(gobuf, cO, (size_t)N * 4));
        int cok = 1;
        for (int i = 0; i < N; i++)
            if (!closef(gobuf[i], cap_a[i] + cap_b[i], 1e-3f)) {
                cok = 0; break;
            }
        CHECK(cok);
        CHECK_R(kuGraphExecDestroy(ce));
        CHECK_R(kuGraphDestroy(cg));
        CHECK_R(kuGraphExecDestroy(tge));
        CHECK_R(kuStreamDestroy(cs));
        CHECK_R(kuMemFree_v2(cA)); CHECK_R(kuMemFree_v2(cB));
        CHECK_R(kuMemFree_v2(cO));
    }

    /* --- J: queued/deferred mock backend (core optional-hook contract) --- */
    {
        CUcontext mctx = NULL; CUmodule mmod = NULL; CUfunction mvec = NULL;
        CHECK_R(kuCtxCreate_v2(&mctx, 0, dev));
        mock_install(mctx);                    /* mctx->be -> queued mock backend */
        CHECK_R(kuModuleLoadData(&mmod, (const void *)&kuda_sim_module_ops));
        CHECK_R(kuModuleGetFunction(&mvec, mmod, "vec_add"));

        const int N = 256;
        static float a[256], b[256], out[256], o2[256];
        for (int i = 0; i < N; i++) { a[i] = (float)(i + 1); b[i] = (float)(2 * i); }

        CUdeviceptr dA = 0, dOut = 0;
        CHECK_R(kuMemAlloc_v2(&dA, (size_t)N * 4));
        CHECK_R(kuMemAlloc_v2(&dOut, (size_t)N * 4));
        CUstream s = NULL; CHECK_R(kuStreamCreate(&s, 0));

        /* J1: async H2D -> launch -> async D2H on one stream stay in order */
        g_mock_issue_n = 0;
        CHECK_R(kuMemcpyHtoDAsync_v2(dA, a, (size_t)N * 4, s));
        { void *pc[4] = { &dA, &dA, &dOut, (int[]){ N } };
          CHECK_R(launch1d_on(mvec, s, N, 128, pc)); }
        CHECK_R(kuMemcpyDtoHAsync_v2(out, dOut, (size_t)N * 4, s));
        CHECK(g_mock_async_calls == 2);        /* async hooks used, not the sync fallback */
        CHECK(g_mock_issue_n == 3 &&
              g_mock_issue[0] == MOCK_OP_H2D &&
              g_mock_issue[1] == MOCK_OP_LAUNCH &&
              g_mock_issue[2] == MOCK_OP_D2H);  /* issued in program order */
        CHECK(kuStreamQuery(s) == KUDA_ERROR_NOT_READY);  /* work still queued */
        CHECK_R(kuStreamSynchronize(s));
        CHECK(g_mock_qn == 0);
        CHECK(kuStreamQuery(s) == KUDA_SUCCESS);
        int j1ok = 1;
        for (int i = 0; i < N; i++) if (!closef(out[i], 2.0f * a[i], 1e-4f)) { j1ok = 0; break; }
        CHECK(j1ok);   /* D2H drained after the launch -> correct, not stale */

        /* J2: an instantiated graph is submitted whole via graph_launch, not node-by-node */
        g_mock_issue_n = 0;
        CUdeviceptr dB = 0, dO1 = 0, dO2 = 0;
        CHECK_R(kuMemAlloc_v2(&dB, (size_t)N * 4));
        CHECK_R(kuMemAlloc_v2(&dO1, (size_t)N * 4));
        CHECK_R(kuMemAlloc_v2(&dO2, (size_t)N * 4));
        CHECK_R(kuMemcpyHtoD_v2(dA, a, (size_t)N * 4));   /* sync: drains, uploads */
        CHECK_R(kuMemcpyHtoD_v2(dB, b, (size_t)N * 4));
        CUgraph cg2 = NULL; CUstream cs2 = NULL;
        CHECK_R(kuGraphCreate(&cg2, 0));
        CHECK_R(kuStreamCreate(&cs2, 0));
        CHECK_R(kuStreamBeginCapture(cs2, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        { void *p1[4] = { &dA, &dA, &dO1, (int[]){ N } };
          CHECK_R(launch1d_on(mvec, cs2, N, 128, p1)); }   /* O1 = A + A */
        { void *p2[4] = { &dO1, &dB, &dO2, (int[]){ N } };
          CHECK_R(launch1d_on(mvec, cs2, N, 128, p2)); }   /* O2 = O1 + B */
        CHECK_R(kuStreamEndCapture(cs2, &cg2));
        CUgraphExec ce2 = NULL;
        CHECK_R(kuGraphInstantiate(&ce2, cg2, 0));
        CHECK_R(kuMemsetD8_v2(dO2, 0, (size_t)N * 4));      /* clear: replay must refill */
        int launch_before = g_mock_launch_calls;
        CHECK_R(kuGraphLaunch(ce2, cs2));
        CHECK(g_mock_graph_launch_calls == 1);              /* whole-graph hook fired */
        CHECK(g_mock_launch_calls == launch_before);        /* NOT replayed via be->launch */
        CHECK_R(kuStreamSynchronize(cs2));                  /* drains the batch */
        CHECK(g_mock_graph_node_execs == 2);               /* both nodes ran once */
        CHECK_R(kuMemcpyDtoH_v2(o2, dO2, (size_t)N * 4));
        int j2ok = 1;
        for (int i = 0; i < N; i++) if (!closef(o2[i], 2.0f * a[i] + b[i], 1e-4f)) { j2ok = 0; break; }
        CHECK(j2ok);
        CHECK_R(kuGraphExecDestroy(ce2));
        CHECK_R(kuGraphDestroy(cg2));
        CHECK_R(kuStreamDestroy(cs2));

        /* J3: stream_add_callback is delegated and fires after queued work */
        g_mock_issue_n = 0;
        CUdeviceptr dBuf = 0;
        CHECK_R(kuMemAlloc_v2(&dBuf, 64));
        CHECK_R(kuMemsetD8_v2(dBuf, 0, 64));               /* sync clear (drains) */
        g_mock_cb_seen = -1;
        int ac_before = g_mock_async_calls;
        CHECK_R(kuMemsetD8Async(dBuf, 7, 64, s));          /* deferred fill */
        CHECK(g_mock_async_calls == ac_before + 1);
        CHECK_R(kuStreamAddCallback(s, mock_obs_cb, (void *)(uintptr_t)dBuf, 0));
        CHECK(g_mock_cb_seen == -1);                       /* not run inline: queued */
        CHECK_R(kuStreamSynchronize(s));
        CHECK(g_mock_callback_calls == 1);
        CHECK(g_mock_cb_seen == 7);                        /* saw post-memset value */

        /* teardown of the mock context */
        CHECK_R(kuMemFree_v2(dA)); CHECK_R(kuMemFree_v2(dOut));
        CHECK_R(kuMemFree_v2(dB)); CHECK_R(kuMemFree_v2(dO1));
        CHECK_R(kuMemFree_v2(dO2)); CHECK_R(kuMemFree_v2(dBuf));
        CHECK_R(kuStreamDestroy(s));
        CHECK_R(kuModuleUnload(mmod));
        kuCtxSetCurrent(ctx);
        CHECK_R(kuCtxDestroy_v2(mctx));
    }

    /* --- G: teardown ------------------------------------------------------ */
    CHECK_R(kuMemFree_v2(dx4)); CHECK_R(kuMemFree_v2(dg));
    CHECK_R(kuMemFree_v2(dg2)); CHECK_R(kuMemFree_v2(dr));
    CHECK_R(kuMemFree_v2(dy));  CHECK_R(kuMemFree_v2(dy2));
    CHECK_R(kuMemFree_v2(ds4)); CHECK_R(kuMemFree_v2(dh));
    CHECK_R(kuMemFree_v2(dW));  CHECK_R(kuMemFree_v2(dX));
    CHECK_R(kuMemFree_v2(dBi)); CHECK_R(kuMemFree_v2(dY));
    CHECK_R(kuMemFree_v2(dM));  CHECK_R(kuMemFree_v2(dA));
    CHECK_R(kuMemFree_v2(dB));  CHECK_R(kuMemFree_v2(dC));
    CHECK_R(kuModuleUnload(mod));
    CHECK(kuModuleGetFunction(&f_bad, mod, "vec_add")
              == KUDA_ERROR_INVALID_VALUE);   /* module no longer live */
    CHECK_R(kuCtxDestroy_v2(ctx));
    CHECK(kuCtxSynchronize() == KUDA_ERROR_INVALID_CONTEXT
              || kuCtxSynchronize() == KUDA_SUCCESS); /* no current ctx */
    free(ha); free(hb); free(hc);

    printf("== %d checks, %d failures ==\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
