include ../../../make.inc
SYS_DIR = $(ewokos)/system

BUILD_DIR = $(SYS_DIR)/build_$(ARCH)/$(HW)
TARGET_DIR = $(BUILD_DIR)

CFLAGS += -Iinclude -I $(TARGET_DIR)/include

OBJS = $(patsubst src/%.c,$(ARCH)/src/%.o,$(wildcard src/*.c))

LIB = $(TARGET_DIR)/lib/libkublas.a

all: $(LIB)

$(LIB): $(OBJS)
	mkdir -p $(TARGET_DIR)/lib $(TARGET_DIR)/include
	rm -f $(LIB)
	$(AR) rcs $(LIB) $(OBJS)
	cp include/cublas_v2.h $(TARGET_DIR)/include/

$(ARCH)/src/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(ARCH)
	rm -f $(LIB)

.PHONY: all clean
