# Makefile - host-side build of the KUDA core self-test (kudatest).
#
# Compiles the machine-independent core, the CPU sim backend and the whole
# single-source operator set (cc -x c -DKUDA_SIM) directly with the host
# compiler.  No EwokOS cross toolchain, GPU or QEMU required.
#
#   make          build tests/host/kudatest
#   make check    build and run
#   make clean

KUDA   := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
SYS    := $(abspath $(KUDA)/../../system)
CC     ?= cc
CFLAGS ?= -std=c99 -O2 -Wall -Wextra
DEFINES = -DKUDA_SIM
KUBLAS := $(KUDA)/libs/kublas
INCLUDES = -I$(KUDA)/include -I$(KUDA)/libs/kuda/src -I$(KUDA)/libs/kuda/ops \
           -I$(KUBLAS)/include

KUDA_SRC  := $(wildcard $(KUDA)/libs/kuda/src/*.c)
KUBLAS_SRC := $(wildcard $(KUBLAS)/src/*.c)
OPS_CU    := $(wildcard $(KUDA)/libs/kuda/ops/*.cu)
OPS_SIM   := $(KUDA)/libs/kuda/ops/sim_kernels.c $(KUDA)/libs/kuda/ops/sim_perf.c
OUT       := $(CURDIR)/host/kudatest

all: $(OUT)

$(OUT): kudatest.c $(KUDA_SRC) $(KUBLAS_SRC) $(OPS_CU) $(OPS_SIM)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEFINES) $(INCLUDES) -x c \
		kudatest.c $(KUDA_SRC) $(KUBLAS_SRC) $(OPS_CU) $(OPS_SIM) \
		-lm -o $@
	@echo "built $@"

check: $(OUT)
	@$(OUT)

clean:
	@rm -rf $(CURDIR)/host

.PHONY: all check clean
