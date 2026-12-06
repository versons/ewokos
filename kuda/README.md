# kuda — CUDA driver-API style GPU compute library

In-house GPU compute driver API library **libkuda** (named independently
of NVIDIA's CUDA trademark). Types, enums and function signatures follow
NVIDIA's driver API (`cu*` style, `_v2` aliases), so CUDA driver-API
sources compile against it largely unchanged.

## M0 scope

Implemented: init / device / context, **cubin module load**, function
query, memory management, kernel launch, streams and events (including
`kuStreamAddCallback` and the asynchronous copy/memset family:
`kuMemcpyAsync`, `kuMemcpy2DAsync`, `kuMemcpyHtoD/DtoH/DtoDAsync`,
`kuMemsetD8/D16/D32Async`); **CUDA Graphs** — kernel-node graphs built
explicitly (`kuGraphAddKernelNode`) or by stream capture
(`kuStreamBeginCapture`/`kuStreamEndCapture`), instantiated into a frozen
topological order and replayed (`kuGraphInstantiate`/`kuGraphLaunch`); and a
companion **libkublas** cuBLAS-compatible thin shell over a general
column-major `gemm_ex` kernel (`cublasSgemm`, `cublasSgemv`,
`cublasGemmEx`, and the batched `cublasSgemmBatched` /
`cublasSgemmStridedBatched`, all FP32, host pointer mode). The cubin loader,
QMD builder and API dispatch are fully functional without a GPU.

Not implemented: PTX JIT (compile offline with `nvcc -cubin`),
arrays/textures, graphics interop, unified memory, IPC. Graph support is
kernel-node only (no memcpy/memset nodes, no graph-of-graphs), and only the
FP32 column-major cuBLAS level is covered; the rest returns
`KUDA_ERROR_NOT_SUPPORTED` / `CUBLAS_STATUS_NOT_SUPPORTED` at the seam.
Hardware paths return `KUDA_ERROR_NOT_SUPPORTED` until the nvgpu GR driver
(M1) lands.

Deviations from NVIDIA: the current context is process-wide (not
per-thread) and the library is not thread-safe.

## Backend contract (core / BSP split)

The machine-independent core (`libs/kuda/src`) links against each machine's
`libkudabsp` through a few weak symbols (`kuda_backend_bsp`,
`kuda_sim_module_ops`, `kuda_sim_device_attr`, `kuda_sim_arch_ok`) and reaches
the device only through the `struct kuda_backend` returned by the BSP (held per
context as `ctx->be`). `internal.h` is the single source of truth for the
table below.

**Mandatory hooks** — the core calls these unconditionally, so a real GPU BSP
must supply every one: `probe`, `device_name` / `device_attr` /
`device_total_mem`, `ctx_create` / `ctx_destroy` / `ctx_sync`,
`module_load_image` / `module_load` / `module_unload`, `mem_alloc` /
`mem_free` / `mem_info`, the synchronous `memcpy_h2d` / `memcpy_d2h` /
`memcpy_d2d` and `memset_d8` / `memset_d32`, `launch`, and the
stream/event lifecycle (`stream_create` / `stream_destroy` / `stream_sync` /
`stream_query` / `stream_wait_event`, `event_*`).

**Optional tail hooks** — appended at the end of the struct and `NULL`-checked,
so a backend that runs every operation inline (the CPU sim, and any BSP that
does not yet batch) may leave them unset and the core falls back to a correct
ordered path. A BSP that *queues* work must override them:

| Hook | If `NULL`, the core … | A queueing GPU BSP sets it to … |
|---|---|---|
| `memcpy_h2d/d2h/d2d_async` | call the synchronous copy | keep the copy stream-ordered against queued launches |
| `memset_d8/d32_async` | call the synchronous memset | same ordering guarantee |
| `stream_add_callback` | run the callback inline | run it once the stream's queued work completes |
| `graph_launch` | replay the frozen topological order node-by-node through `launch()` | submit the whole instantiated graph as one batch (a GPU channel / deferred submit) |

Design notes for BSP authors:

- `stream_sync` / `ctx_sync` (mandatory) are the implicit ordering points; a
  queueing backend must flush pending work there, and `stream_query` must
  report `KUDA_ERROR_NOT_READY` while work is still outstanding.
- The async-copy, callback and graph hooks are all *stream*-tagged; the core
  hands the `CUstream` through so a multi-channel backend can order per stream
  (`s == NULL` is the context's default stream).
- Extend the struct only tail-first and keep the designated-initializer form:
  existing BSPs then leave new pointers `NULL` and keep linking unchanged.

The optional-hook contract is verified without hardware by `kudatest` group J,
which installs a mock backend (a copy of the sim with exactly these hooks
overridden by a FIFO queue) and asserts the core routes `*Async` to the
`*_async` hooks, submits a graph whole via `graph_launch` rather than
node-by-node, delegates and orders `stream_add_callback`, and treats a
synchronous op / `synchronize` as an ordering point.

## Host testing (CPU sim)

The `kuda_sim` backend treats a `CUdeviceptr` as a host address and executes
every launch synchronously, so the full stack is testable on a Mac/Linux host
with no GPU or model file.

```bash
cd tests && make check   # kudatest: 514 differential checks against a CPU oracle
```

`tests/kudatest.c` covers init/device/context, the cubin + sim module-load
paths, memory, the async copy family, the operator library, the libkublas
thin shell (single, batched and strided-batched), CUDA Graphs (explicit DAG +
stream capture) and, via a mock queued backend, the core's optional-hook
contract (group J). The `projects/llm` engine additionally wires libkublas and
graph capture into its real FP32 projection path (env `LLM_KUBLAS`), validated
end-to-end by `projects/llm/scripts/run_kublas_e2e.sh`.

| Directory | Content |
|---|---|
| `libs/kuda` | The driver-API library (`include/kuda.h` + src + ops) |
| `libs/kublas` | cuBLAS-compatible thin shell (`include/cublas_v2.h` + src) |
| `tests` | `kudatest` host regression suite (CPU sim) |
| `cubin` | Sample cubin / fatbin files (ops, vectorAdd, sm_87) |
| `scripts` | `build_cubins.sh` (offline nvcc compilation), `ops_all.cu` |

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

With `HW=8gen3` only `libs` is built. Library and headers are staged into
the shared SDK tree.

## Consumers

`projects/llm`'s inference engine dispatches compute through KUDA to the
GA10B GPU (orin.nano via gpud); its FP32 GEMV path can route through
`libkublas` under `LLM_KUBLAS`. Background and handover details:
`projects/llm/docs/handover.md`.
