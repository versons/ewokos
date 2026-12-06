/*
 * mem.c - device memory management dispatch.
 */
#include "internal.h"

CUresult kuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!dptr || bytesize == 0)
        return KUDA_ERROR_INVALID_VALUE;
    return ctx->be->mem_alloc(ctx, dptr, bytesize);
}

CUresult kuMemFree_v2(CUdeviceptr dptr)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (dptr == 0)
        return KUDA_ERROR_INVALID_VALUE;
    return ctx->be->mem_free(ctx, dptr);
}

CUresult kuMemGetInfo_v2(size_t *free, size_t *total)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!free || !total)
        return KUDA_ERROR_INVALID_VALUE;
    return ctx->be->mem_info(ctx, free, total);
}

CUresult kuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!dstDevice || !srcHost)
        return KUDA_ERROR_INVALID_VALUE;
    return ctx->be->memcpy_h2d(ctx, dstDevice, srcHost, ByteCount);
}

CUresult kuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!dstHost || !srcDevice)
        return KUDA_ERROR_INVALID_VALUE;
    return ctx->be->memcpy_d2h(ctx, dstHost, srcDevice, ByteCount);
}

CUresult kuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!dstDevice || !srcDevice)
        return KUDA_ERROR_INVALID_VALUE;
    return ctx->be->memcpy_d2d(ctx, dstDevice, srcDevice, ByteCount);
}

CUresult kuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc, size_t N)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!dstDevice)
        return KUDA_ERROR_INVALID_VALUE;
    return ctx->be->memset_d8(ctx, dstDevice, uc, N);
}

CUresult kuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui, size_t N)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!dstDevice)
        return KUDA_ERROR_INVALID_VALUE;
    return ctx->be->memset_d32(ctx, dstDevice, ui, N);
}

/* Stream-ordered family: same validation as the synchronous entry points
 * plus a live-stream check (NULL = the context's default stream).  With no
 * async hook on the backend the operation completes inline, which keeps it
 * ordered against everything the stream already ran (synchronous backends;
 * see internal.h for the queueing-BSP rule). */
static CUresult async_stream_check(CUcontext ctx, CUstream hStream)
{
    return !hStream || (kuda_stream_live(hStream) && hStream->ctx == ctx)
               ? KUDA_SUCCESS : KUDA_ERROR_INVALID_HANDLE;
}

CUresult kuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void *srcHost,
                              size_t ByteCount, CUstream hStream)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!dstDevice || !srcHost)
        return KUDA_ERROR_INVALID_VALUE;
    r = async_stream_check(ctx, hStream);
    if (r)
        return r;
    if (ctx->be->memcpy_h2d_async)
        return ctx->be->memcpy_h2d_async(ctx, dstDevice, srcHost, ByteCount, hStream);
    return ctx->be->memcpy_h2d(ctx, dstDevice, srcHost, ByteCount);
}

CUresult kuMemcpyDtoHAsync_v2(void *dstHost, CUdeviceptr srcDevice,
                              size_t ByteCount, CUstream hStream)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!dstHost || !srcDevice)
        return KUDA_ERROR_INVALID_VALUE;
    r = async_stream_check(ctx, hStream);
    if (r)
        return r;
    if (ctx->be->memcpy_d2h_async)
        return ctx->be->memcpy_d2h_async(ctx, dstHost, srcDevice, ByteCount, hStream);
    return ctx->be->memcpy_d2h(ctx, dstHost, srcDevice, ByteCount);
}

CUresult kuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice,
                              size_t ByteCount, CUstream hStream)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!dstDevice || !srcDevice)
        return KUDA_ERROR_INVALID_VALUE;
    r = async_stream_check(ctx, hStream);
    if (r)
        return r;
    if (ctx->be->memcpy_d2d_async)
        return ctx->be->memcpy_d2d_async(ctx, dstDevice, srcDevice, ByteCount, hStream);
    return ctx->be->memcpy_d2d(ctx, dstDevice, srcDevice, ByteCount);
}

CUresult kuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N,
                         CUstream hStream)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!dstDevice)
        return KUDA_ERROR_INVALID_VALUE;
    r = async_stream_check(ctx, hStream);
    if (r)
        return r;
    if (ctx->be->memset_d8_async)
        return ctx->be->memset_d8_async(ctx, dstDevice, uc, N, hStream);
    return ctx->be->memset_d8(ctx, dstDevice, uc, N);
}

CUresult kuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N,
                          CUstream hStream)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!dstDevice)
        return KUDA_ERROR_INVALID_VALUE;
    r = async_stream_check(ctx, hStream);
    if (r)
        return r;
    if (ctx->be->memset_d32_async)
        return ctx->be->memset_d32_async(ctx, dstDevice, ui, N, hStream);
    return ctx->be->memset_d32(ctx, dstDevice, ui, N);
}