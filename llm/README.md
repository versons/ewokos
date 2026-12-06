# llm — GGUF LLM inference + OpenAI-compatible API

Local large-model inference stack, replacing the earlier model-specific
`projects/qwen` / `projects/llama`. Compute is dispatched through **KUDA**
(`projects/kuda`) to the GA10B GPU (orin.nano via gpud); the same C sources
also build on a host with `-DLLM_HOST -DKUDA_SIM` for protocol-level
verification.

| Directory | Content |
|---|---|
| `libs/gguf` | GGUF model file parsing |
| `libs/tok` | Tokenizer |
| `libs/engine` | **libllm**: generic dense inference engine; picks the architecture variant from `general.architecture` (llama / mistral / qwen2 / qwen3 / gemma / gemma2 / phi3) |
| `bin/llm` | CLI: interactive chat by default (multi-turn history, streaming output); `-s` starts the OpenAI HTTP service (`--port`, default 8080); also `--gen/--raw/--selftest/--turn/--prof` |
| `bin/llm_server` | Standalone HTTP service: `/v1/models`, `/v1/chat/completions`, `/v1/completions`, both SSE streaming and non-streaming |
| `scripts` | Host build / selftest / OpenAI API test scripts |
| `docs` | [handover.md](docs/handover.md) handover document (architecture table, on-board status, performance) |

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

The top-level Makefile orders `bin` after `libs` (gguf -> tok -> engine).

## Running

Requires a GGUF model file; supported architectures and chat templates
are detailed in the handover document, section 2.

## KUDA library integration (host)

The generic engine dispatches every layer through KUDA's kernel API. Two
higher-level KUDA paths are wired into the real FP32 projection route so the
`libkublas` thin shell and CUDA Graphs are exercised inside the engine, not
just in unit fixtures:

- **libkublas** — under the host build (`-DLLM_HOST`), setting the `LLM_KUBLAS`
  environment variable creates a `cublasHandle_t` at device setup and routes
  the FP32 `w_gemv` projections through `cublasSgemv` instead of the
  dedicated `gemv` kernel. A row-major `y[N] = W[N,K] x` maps to the
  column-major gemv `y = A^T x` (`CUBLAS_OP_T`, `m=N`, `n=K`, `lda=K`). It is
  strictly opt-in: with the variable unset the path is untouched, BF16 stays
  on the kernel, and any library failure falls back to the direct launch.
- **CUDA Graphs** — a transformer decode sub-layer (rmsnorm -> gate/up gemv ->
  silu -> mul -> down gemv -> residual add) can be captured on a stream and
  replayed as an instantiated graph.

Both are validated end-to-end on the CPU sim backend with no GPU or model
file, against the dedicated kernels as the oracle:

```bash
scripts/build_host_server.sh   # links libs/kublas into llm_server_host.bin
scripts/run_kublas_e2e.sh      # cublasSgemv == gemv on LLM shapes; graph replay == sequential
```

Because the sim backend executes every launch synchronously on one stream,
the routed result is numerically identical to the default path.