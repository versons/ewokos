#!/bin/sh
# Build llm_server for the host (macOS/Linux) against the libkuda CPU sim
# backend, real tinyjson + mstr sources, and small header shims.  Used by
# scripts/test_openai.sh for curl end-to-end protocol tests.
set -e
cd "$(dirname "$0")/.."
LLM_ROOT=$(pwd)
PROJS=$(dirname "$LLM_ROOT")
SYS=$(dirname "$PROJS")/system
KUDA="$PROJS/kuda"
if [ ! -f "$KUDA/cubin/ops.cubin" ]; then
    echo "llm host server: $KUDA/cubin/ops.cubin absent" >&2
    exit 1
fi
cc -x c -std=c99 -Wall -Wextra -O2 -DKUDA_SIM -DLLM_HOST -DLLM_SERVER_STANDALONE \
   -Itests/host/shim \
   -Iinclude -I"$KUDA/include" -I"$KUDA/libs/kublas/include" -I"$KUDA/libs/kuda/src" -I"$KUDA/libs/kuda/ops" \
   -I"$SYS/basic/libs/tinyjson/include" \
   -I"$SYS/basic/libc/libewoksys/ewoksys/include" \
   bin/llm_server/llm_server.c libs/engine/src/llm.c libs/tok/src/tok.c \
   libs/gguf/src/gguf.c libs/gguf/src/dequant.c libs/gguf/src/quant.c \
   "$KUDA"/libs/kuda/src/*.c "$KUDA"/libs/kublas/src/*.c "$KUDA"/libs/kuda/ops/*.cu \
   "$KUDA"/libs/kuda/ops/sim_kernels.c "$KUDA"/libs/kuda/ops/sim_perf.c \
   "$SYS/basic/libs/tinyjson/src/tinyjson.c" \
   "$SYS/basic/libc/libewoksys/ewoksys/src/mstr.c" \
   tests/host/vfs_shim.c \
   -lm -lpthread -o tests/llm_server_host.bin
echo "built tests/llm_server_host.bin"