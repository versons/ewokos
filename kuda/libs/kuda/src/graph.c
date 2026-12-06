/*
 * graph.c - CUDA Graph objects: build, instantiate (topological freeze) and
 * replay, plus stream capture (M0, kernel nodes only).
 *
 * The graph owns its nodes (a singly-linked list on the context); a node is a
 * snapshot of one launch (function + geometry + a heap copy of the packed
 * parameter window) and the set of nodes it depends on.  Instantiating runs a
 * repeated-scan topological sort and deep-copies each node into the exec so the
 * exec is independent of the source graph's lifetime, matching NVIDIA's rule
 * that cuGraphDestroy may follow cuGraphInstantiate immediately.
 *
 * Replay goes through the backend graph_launch hook when present (a GPU BSP
 * that submits the whole batch); otherwise the core launches node by node in
 * order via launch(), which on the fully synchronous CPU sim is correct and
 * ordered by construction.  Every replay re-validates each function handle, so
 * a graph never dereferences a module freed since it was recorded.
 */
#include "internal.h"
#include <stdlib.h>
#include <string.h>

/* ---- graph lifetime ---------------------------------------------------- */

static void graph_link(CUgraph g, CUcontext ctx)
{
    g->next = ctx->graphs;
    ctx->graphs = g;
}

static void node_free(CUgraphNode n)
{
    free(n->params);
    free(n->deps);
    free(n->children);
    free(n);
}

void kuda_graph_destroy(CUgraph g)
{
    CUgraph *pp = &g->ctx->graphs;
    while (*pp && *pp != g)
        pp = &(*pp)->next;
    if (*pp)
        *pp = g->next;
    /* A stream still capturing into this graph must forget it. */
    for (CUstream s = g->ctx->streams; s; s = s->next)
        if (s->capture == g) {
            s->capture = NULL;
            s->capture_tail = NULL;
        }
    CUgraphNode n = g->nodes;
    while (n) {
        CUgraphNode next = n->next;
        node_free(n);
        n = next;
    }
    free(g);
}

void kuda_graphexec_destroy(CUgraphExec e)
{
    CUgraphExec *pp = &e->ctx->graphexecs;
    while (*pp && *pp != e)
        pp = &(*pp)->next;
    if (*pp)
        *pp = e->next;
    if (e->nodes) {
        for (int i = 0; i < e->norder; i++)
            free(e->nodes[i].params);
        free(e->nodes);
    }
    free(e);
}

CUresult kuGraphCreate(CUgraph *phGraph, unsigned int flags)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!phGraph || flags != 0)
        return KUDA_ERROR_INVALID_VALUE;
    CUgraph g = (CUgraph)calloc(1, sizeof(*g));
    if (!g)
        return KUDA_ERROR_OUT_OF_MEMORY;
    g->ctx = ctx;
    graph_link(g, ctx);
    *phGraph = g;
    return KUDA_SUCCESS;
}

CUresult kuGraphDestroy(CUgraph hGraph)
{
    if (!kuda_graph_live(hGraph))
        return KUDA_ERROR_INVALID_HANDLE;
    kuda_graph_destroy(hGraph);
    return KUDA_SUCCESS;
}

/* ---- node construction ------------------------------------------------- */

/* Shared by explicit add and capture: build a kernel node from a function,
 * geometry and an already-packed parameter window (copied into the node). */
static CUresult graph_add_kernel_node(CUgraph g, CUfunction f,
                                      const unsigned *grid, const unsigned *block,
                                      unsigned smem, const uint8_t *params,
                                      unsigned params_size,
                                      const CUgraphNode *deps, size_t ndeps,
                                      CUgraphNode *out)
{
    /* Every dependency must be a live node of this graph, and the geometry
     * must fit the device limits (checked through the same path as a launch). */
    for (size_t i = 0; i < ndeps; i++) {
        if (!deps || !kuda_graphnode_live(deps[i]) || deps[i]->graph != g)
            return KUDA_ERROR_INVALID_VALUE;
    }
    CUresult r = kuda_check_launch_dims(g->ctx, grid, block);
    if (r)
        return r;
    if (!kuda_func_live(f) || f->mod->ctx != g->ctx)
        return KUDA_ERROR_INVALID_HANDLE;

    CUgraphNode n = (CUgraphNode)calloc(1, sizeof(*n));
    if (!n)
        return KUDA_ERROR_OUT_OF_MEMORY;
    n->graph = g;
    n->kind = KUDA_GRAPH_NODE_KERNEL;
    n->func = f;
    n->grid[0] = grid[0]; n->grid[1] = grid[1]; n->grid[2] = grid[2];
    n->block[0] = block[0]; n->block[1] = block[1]; n->block[2] = block[2];
    n->smem = smem;
    if (params_size && params) {
        n->params = (uint8_t *)malloc(params_size);
        if (!n->params) {
            free(n);
            return KUDA_ERROR_OUT_OF_MEMORY;
        }
        memcpy(n->params, params, params_size);
        n->params_size = params_size;
    }
    if (ndeps) {
        n->deps = (CUgraphNode *)malloc(ndeps * sizeof(*n->deps));
        if (!n->deps) {
            free(n->params);
            free(n);
            return KUDA_ERROR_OUT_OF_MEMORY;
        }
        for (size_t i = 0; i < ndeps; i++)
            n->deps[i] = (CUgraphNode)deps[i];
        n->ndeps = (int)ndeps;
    }
    /* Append at the tail to keep insertion order deterministic for topo. */
    n->next = NULL;
    if (!g->nodes)
        g->nodes = n;
    else {
        CUgraphNode t = g->nodes;
        while (t->next)
            t = t->next;
        t->next = n;
    }
    g->nnodes++;
    if (out)
        *out = n;
    return KUDA_SUCCESS;
}

CUresult kuGraphAddKernelNode(CUgraphNode *phGraphNode, CUgraph hGraph,
                              const CUgraphNode *dependencies,
                              size_t numDependencies,
                              const CUDA_KERNEL_NODE_PARAMS *nodeParams)
{
    if (!phGraphNode || !kuda_graph_live(hGraph) || !nodeParams)
        return KUDA_ERROR_INVALID_VALUE;
    if (numDependencies && !dependencies)
        return KUDA_ERROR_INVALID_VALUE;
    if (!nodeParams->func)
        return KUDA_ERROR_INVALID_VALUE;

    const unsigned grid[3] = { nodeParams->gridDimX, nodeParams->gridDimY,
                               nodeParams->gridDimZ };
    const unsigned block[3] = { nodeParams->blockDimX, nodeParams->blockDimY,
                                nodeParams->blockDimZ };
    uint8_t *win = NULL;
    unsigned wsz = 0;
    CUresult r = kuda_launch_pack_copy(nodeParams->func, nodeParams->kernelParams,
                                       nodeParams->extra, &win, &wsz);
    if (r)
        return r;
    r = graph_add_kernel_node(hGraph, nodeParams->func, grid, block,
                              nodeParams->sharedMemBytes, win, wsz,
                              dependencies, numDependencies, phGraphNode);
    free(win);
    return r;
}

CUresult kuGraphGetNodes(CUgraph hGraph, CUgraphNode *nodes, size_t *numNodes)
{
    if (!kuda_graph_live(hGraph) || !numNodes)
        return KUDA_ERROR_INVALID_VALUE;
    int n = hGraph->nnodes;
    if (!nodes) {
        *numNodes = (size_t)n;
        return KUDA_SUCCESS;
    }
    int i = 0;
    for (CUgraphNode x = hGraph->nodes; x && i < (int)*numNodes; x = x->next)
        nodes[i++] = x;
    *numNodes = (size_t)i;
    return KUDA_SUCCESS;
}

CUresult kuGraphKernelNodeGetParams(CUgraphNode hNode,
                                    CUDA_KERNEL_NODE_PARAMS *nodeParams)
{
    if (!kuda_graphnode_live(hNode) || !nodeParams)
        return KUDA_ERROR_INVALID_VALUE;
    if (hNode->kind != KUDA_GRAPH_NODE_KERNEL)
        return KUDA_ERROR_INVALID_VALUE;
    memset(nodeParams, 0, sizeof(*nodeParams));
    nodeParams->func = hNode->func;
    nodeParams->gridDimX = hNode->grid[0];
    nodeParams->gridDimY = hNode->grid[1];
    nodeParams->gridDimZ = hNode->grid[2];
    nodeParams->blockDimX = hNode->block[0];
    nodeParams->blockDimY = hNode->block[1];
    nodeParams->blockDimZ = hNode->block[2];
    nodeParams->sharedMemBytes = hNode->smem;
    /* The node keeps a packed window, not the original void* array, so the
     * scalar/array parameter contents are not reconstructed here. */
    nodeParams->kernelParams = NULL;
    nodeParams->extra = NULL;
    return KUDA_SUCCESS;
}

/* ---- instantiate (topological freeze + deep copy) ---------------------- */

CUresult kuGraphInstantiate_v2(CUgraphExec *phGraphExec, CUgraph hGraph,
                               unsigned long long flags)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!phGraphExec || !kuda_graph_live(hGraph) || flags != 0)
        return KUDA_ERROR_INVALID_VALUE;
    if (hGraph->ctx != ctx)
        return KUDA_ERROR_INVALID_CONTEXT;

    int nn = hGraph->nnodes;
    CUgraphNode *ns = NULL;
    unsigned char *done = NULL;
    int emitted = 0;
    CUgraphExec e = (CUgraphExec)calloc(1, sizeof(*e));
    if (!e)
        return KUDA_ERROR_OUT_OF_MEMORY;
    e->ctx = ctx;

    if (nn > 0) {
        ns = (CUgraphNode *)malloc(nn * sizeof(*ns));
        done = (unsigned char *)calloc(nn, 1);
        if (!ns || !done) {
            free(ns);
            free(done);
            free(e);
            return KUDA_ERROR_OUT_OF_MEMORY;
        }
        int i = 0;
        for (CUgraphNode x = hGraph->nodes; x; x = x->next)
            ns[i++] = x;

        e->nodes = (struct kuda_exec_node *)calloc(nn, sizeof(*e->nodes));
        if (!e->nodes) {
            free(ns);
            free(done);
            free(e);
            return KUDA_ERROR_OUT_OF_MEMORY;
        }

        /* Repeated-scan topo sort: emit any not-yet-done node whose deps are
         * all done; no progress means a cycle.  O(nn^2) is fine for the graph
         * sizes here and keeps the order stable (insertion order on ties). */
        while (emitted < nn) {
            int progress = 0;
            for (i = 0; i < nn; i++) {
                if (done[i])
                    continue;
                int ready = 1;
                for (int d = 0; d < ns[i]->ndeps && ready; d++) {
                    int di = -1;
                    for (int q = 0; q < nn; q++)
                        if (ns[q] == ns[i]->deps[d]) { di = q; break; }
                    if (di < 0 || !done[di])
                        ready = 0;
                }
                if (!ready)
                    continue;
                if (!kuda_func_live(ns[i]->func) ||
                    ns[i]->func->mod->ctx != ctx) {
                    r = KUDA_ERROR_INVALID_HANDLE;
                    goto fail;
                }
                struct kuda_exec_node *en = &e->nodes[emitted];
                en->func = ns[i]->func;
                en->grid[0] = ns[i]->grid[0]; en->grid[1] = ns[i]->grid[1];
                en->grid[2] = ns[i]->grid[2];
                en->block[0] = ns[i]->block[0]; en->block[1] = ns[i]->block[1];
                en->block[2] = ns[i]->block[2];
                en->smem = ns[i]->smem;
                en->params_size = ns[i]->params_size;
                if (ns[i]->params_size && ns[i]->params) {
                    en->params = (uint8_t *)malloc(ns[i]->params_size);
                    if (!en->params) {
                        r = KUDA_ERROR_OUT_OF_MEMORY;
                        goto fail;
                    }
                    memcpy(en->params, ns[i]->params, ns[i]->params_size);
                }
                emitted++;
                done[i] = 1;
                progress = 1;
            }
            if (!progress) {
                r = KUDA_ERROR_INVALID_VALUE; /* cycle */
                goto fail;
            }
        }
        e->norder = emitted;
        free(ns);
        free(done);
    }

    e->next = ctx->graphexecs;
    ctx->graphexecs = e;
    *phGraphExec = e;
    return KUDA_SUCCESS;

fail:
    for (int q = 0; q < emitted; q++)
        free(e->nodes[q].params);
    free(e->nodes);
    free(ns);
    free(done);
    free(e);
    return r;
}

CUresult kuGraphExecDestroy(CUgraphExec hGraphExec)
{
    if (!kuda_graphexec_live(hGraphExec))
        return KUDA_ERROR_INVALID_HANDLE;
    kuda_graphexec_destroy(hGraphExec);
    return KUDA_SUCCESS;
}

CUresult kuGraphUpload(CUgraphExec hGraphExec, CUstream hStream)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!kuda_graphexec_live(hGraphExec) || hGraphExec->ctx != ctx)
        return KUDA_ERROR_INVALID_HANDLE;
    if (hStream && (!kuda_stream_live(hStream) || hStream->ctx != ctx))
        return KUDA_ERROR_INVALID_HANDLE;
    /* No device-side pre-upload on the CPU sim; a GPU BSP would push the
     * batch here so the first launch skips the setup cost. */
    return KUDA_SUCCESS;
}

/* ---- replay ------------------------------------------------------------ */

CUresult kuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!kuda_graphexec_live(hGraphExec) || hGraphExec->ctx != ctx)
        return KUDA_ERROR_INVALID_HANDLE;
    if (hStream) {
        if (!kuda_stream_live(hStream) || hStream->ctx != ctx)
            return KUDA_ERROR_INVALID_HANDLE;
        /* Capturing a graph launch would need graph-of-graphs; out of M0. */
        if (hStream->capture)
            return KUDA_ERROR_NOT_SUPPORTED;
    }
    if (ctx->be->graph_launch)
        return ctx->be->graph_launch(ctx, hGraphExec, hStream);

    for (int i = 0; i < hGraphExec->norder; i++) {
        struct kuda_exec_node *en = &hGraphExec->nodes[i];
        if (!kuda_func_live(en->func) || en->func->mod->ctx != ctx)
            return KUDA_ERROR_INVALID_HANDLE;
        struct kuda_launch_cfg cfg;
        cfg.grid[0] = en->grid[0]; cfg.grid[1] = en->grid[1]; cfg.grid[2] = en->grid[2];
        cfg.block[0] = en->block[0]; cfg.block[1] = en->block[1]; cfg.block[2] = en->block[2];
        cfg.smem = en->smem;
        cfg.stream = hStream;
        cfg.params = en->params;
        cfg.params_size = en->params_size;
        r = ctx->be->launch(ctx, en->func, &cfg);
        if (r)
            return r;
    }
    return KUDA_SUCCESS;
}

/* ---- stream capture ---------------------------------------------------- */

CUresult kuStreamBeginCapture_v2(CUstream hStream, CUstreamCaptureMode mode)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!kuda_stream_live(hStream) || hStream->ctx != ctx)
        return KUDA_ERROR_INVALID_HANDLE;
    if (mode != CU_STREAM_CAPTURE_MODE_GLOBAL &&
        mode != CU_STREAM_CAPTURE_MODE_THREAD_LOCAL &&
        mode != CU_STREAM_CAPTURE_MODE_RELAXED)
        return KUDA_ERROR_INVALID_VALUE;
    if (hStream->capture)
        return KUDA_ERROR_INVALID_VALUE; /* already capturing */

    CUgraph g = (CUgraph)calloc(1, sizeof(*g));
    if (!g)
        return KUDA_ERROR_OUT_OF_MEMORY;
    g->ctx = ctx;
    graph_link(g, ctx);
    hStream->capture = g;
    hStream->capture_tail = NULL;
    hStream->capture_mode = (unsigned)mode;
    return KUDA_SUCCESS;
}

CUresult kuStreamEndCapture(CUstream hStream, CUgraph *phGraph)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!phGraph)
        return KUDA_ERROR_INVALID_VALUE;
    if (!kuda_stream_live(hStream) || hStream->ctx != ctx)
        return KUDA_ERROR_INVALID_HANDLE;
    if (!hStream->capture)
        return KUDA_ERROR_INVALID_VALUE; /* not capturing */

    *phGraph = hStream->capture;
    hStream->capture = NULL;
    hStream->capture_tail = NULL;
    hStream->capture_mode = 0;
    return KUDA_SUCCESS;
}

CUresult kuStreamIsCapturing(CUstream hStream, CUstreamCaptureStatus *captureStatus)
{
    if (!captureStatus)
        return KUDA_ERROR_INVALID_VALUE;
    if (hStream && !kuda_stream_live(hStream))
        return KUDA_ERROR_INVALID_HANDLE;
    *captureStatus = (hStream && hStream->capture) ? CU_STREAM_CAPTURE_STATUS_ACTIVE
                                                   : CU_STREAM_CAPTURE_STATUS_NONE;
    return KUDA_SUCCESS;
}

/* Called from kuLaunchKernel when the target stream is capturing: record the
 * launch (a linear dependency on the previous captured node) instead of
 * executing it.  cfg->params is the freshly packed window; copied into the node. */
CUresult kuda_stream_capture_launch(CUstream s, CUfunction f,
                                    const struct kuda_launch_cfg *cfg)
{
    CUgraph g = s->capture;
    const CUgraphNode *deps = s->capture_tail ? &s->capture_tail : NULL;
    size_t ndeps = s->capture_tail ? 1 : 0;
    CUgraphNode node = NULL;
    CUresult r = graph_add_kernel_node(g, f, cfg->grid, cfg->block, cfg->smem,
                                       (const uint8_t *)cfg->params,
                                       (unsigned)cfg->params_size, deps, ndeps,
                                       &node);
    if (r) {
        s->capture = NULL; /* invalidate the capture on failure */
        s->capture_tail = NULL;
        return r;
    }
    s->capture_tail = node;
    return KUDA_SUCCESS;
}
