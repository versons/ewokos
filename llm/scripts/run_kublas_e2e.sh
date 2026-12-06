#!/bin/sh
# Build + run the libkublas / CUDA Graphs end-to-end integration test against
# the KUDA CPU sim backend.  Self-contained: needs no model file and no GPU, so
# it runs on any host.  Exercises the two contracts wired into the engine:
#   * cublasSgemv == the gemv kernel on LLM-shaped FP32 projections
#   * a captured CUDA graph replay of a decode sub-layer == sequential launches
set -e
cd "$(dirname "$0")/.."
LLM_ROOT=$(pwd)
PROJS=$(dirname "$LLM_ROOT")
KUDA="$PROJS/kuda"
CC=${CC:-cc}

$CC -x c -std=c99 -Wall -Wextra -O2 -DKUDA_SIM \
    -Iinclude -I"$KUDA/include" -I"$KUDA/libs/kublas/include" \
    -I"$KUDA/libs/kuda/src" -I"$KUDA/libs/kuda/ops" \
    tests/host/test_kublas_e2e.c \
    "$KUDA"/libs/kuda/src/*.c "$KUDA"/libs/kublas/src/*.c \
    "$KUDA"/libs/kuda/ops/*.cu \
    "$KUDA"/libs/kuda/ops/sim_kernels.c "$KUDA"/libs/kuda/ops/sim_perf.c \
    -lm -lpthread -o tests/host/test_kublas_e2e

exec tests/host/test_kublas_e2e
