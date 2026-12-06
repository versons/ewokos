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
`cublasGemmEx`, FP32). The cubin loader, QMD builder and API dispatch are
fully functional without a GPU.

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
`kuda_sim_module_ops`, `kuda_sim_device_attr`, `kuda_sim_arch_ok`). The
backend struct is extended tail-first with optional hooks; a `NULL` hook
means the core falls back to a correct synchronous path. For example the
CPU sim leaves `graph_launch` unset so the core replays an instantiated
graph node-by-node through `launch()`, and a real GPU BSP can later set it
to submit the whole batch.

## Host testing (CPU sim)

The `kuda_sim` backend treats a `CUdeviceptr` as a host address and executes
every launch synchronously, so the full stack is testable on a Mac/Linux host
with no GPU or model file.

```bash
cd tests && make check   # kudatest: 366 differential checks against a CPU oracle
```

`tests/kudatest.c` covers init/device/context, the cubin + sim module-load
paths, memory, the async copy family, the operator library, the libkublas
thin shell and CUDA Graphs (explicit DAG + stream capture). The
`projects/llm` engine additionally wires libkublas and graph capture into its
real FP32 projection path (env `LLM_KUBLAS`), validated end-to-end by
`projects/llm/scripts/run_kublas_e2e.sh`.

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
