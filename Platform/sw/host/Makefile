# Host (x86) golden model. Builds the SAME TFLM sources + tflm_patches as the
# board firmware, with the same source fix-ups, into build/host.
#
#   make            build build/host/host_golden
#   make run        public cases, per-node trace -> build/host/host_trace.log
#   make random     public + 10 random cases, emits hidden-like headers
#   make dump       public cases, dump every node output -> build/host/dump
#   make clean

SHELL := /bin/bash
SW_DIR    ?= $(abspath ..)
TFLM_ROOT ?= $(abspath ../../../tflite-micro)
BUILD_DIR ?= $(abspath ../../build/host)
MODEL     ?= $(SW_DIR)/models/bert_medium_int8.tflite

SRC := $(BUILD_DIR)/src
OBJ := $(BUILD_DIR)/obj
BIN := $(BUILD_DIR)/host_golden
PATCH_DIR := $(SW_DIR)/tflm_patches
PATCH_FILES := $(shell find $(PATCH_DIR) -type f 2>/dev/null)
SRC_STAMP := $(BUILD_DIR)/src.stamp

HOST_CXX ?= g++
HOST_CC  ?= gcc
# -ffp-contract=off: no FMA fusion, so float results match the soft-float board.
COMMON := -O2 -g -ffp-contract=off -w -MMD -MP \
          -ffunction-sections -fdata-sections \
          -DTFLM_MODEL_ENABLED=1 -DTENSOR_ARENA_SIZE=8000000
CXXFLAGS := $(COMMON) -std=c++11 -fno-rtti -fno-exceptions -fpermissive
CFLAGS   := $(COMMON) -std=c11
INCLUDES := -I$(SW_DIR)/app -I$(SW_DIR)/project -I$(SW_DIR)/models -I$(SRC) \
            -I$(SRC)/third_party/flatbuffers/include \
            -I$(SRC)/third_party/gemmlowp -I$(SRC)/third_party/ruy

# Same file selection as sw/Makefile.
TFLM_SRCS := $(shell find $(SRC) -name "*.cc" -o -name "*.c" 2>/dev/null | \
               grep -vE "_test.cc|_benchmark.cc|arc_mli|ethosu|/tools/|/examples/|fft2d|debug_log.cc")
TFLM_SRCS += $(SRC)/third_party/fft2d/fft4g.c
TFLM_OBJS := $(patsubst $(SRC)/%.cc,$(OBJ)/tflm/%.o,$(filter %.cc,$(TFLM_SRCS)))
TFLM_OBJS += $(patsubst $(SRC)/%.c,$(OBJ)/tflm/%.o,$(filter %.c,$(TFLM_SRCS)))

APP_SRCS := $(SW_DIR)/host/host_main.cc $(SW_DIR)/project/tflm_ops.cc \
            $(SW_DIR)/project/op_tracer.cc
APP_OBJS := $(patsubst $(SW_DIR)/%.cc,$(OBJ)/app/%.o,$(APP_SRCS))

.DEFAULT_GOAL := all
.PHONY: all link run random dump clean

# Two passes: the source list only exists after the tree has been prepared.
all: $(SRC_STAMP)
	@$(MAKE) --no-print-directory link

link: $(BIN)

$(SRC_STAMP): $(PATCH_FILES)
	@mkdir -p $(SRC)
	@echo ">> [HOST] Preparing TFLM source tree..."
	@rm -rf $(SRC)/tensorflow $(SRC)/third_party
	@cp -r $(TFLM_ROOT)/tensorflow $(TFLM_ROOT)/third_party $(SRC)/
	@cp -r $(PATCH_DIR)/. $(SRC)/
	@find $(SRC) -type f \( -name "*.h" -o -name "*.cc" -o -name "*.c" \) -exec perl -pi -e 's/std::fmax/fmax/g; s/std::fmin/fmin/g; s/std::round/round/g; s/std::expm1/expm1/g; s/std::isnan/isnan/g; s/std::isinf/isinf/g' {} +
	@perl -pi -e 's/TF_LITE_GLOBAL_STD_PREFIX std/TF_LITE_GLOBAL_STD_PREFIX/g' $(SRC)/tensorflow/lite/kernels/internal/cppmath.h
	@perl -pi -e 's/AddEthosU/ \/\/ AddEthosU/g; s/AddAudio_Spectrogram/ \/\/ AddAudio_Spectrogram/g; s/AddMFCC/ \/\/ AddMFCC/g' $(SRC)/tensorflow/lite/micro/all_ops_resolver.cc
	@touch $@

$(BIN): $(APP_OBJS) $(TFLM_OBJS)
	@echo ">> [HOST] Linking $@"
	@$(HOST_CXX) -Wl,--gc-sections -o $@ $^ -lm

$(OBJ)/tflm/%.o: $(SRC)/%.cc $(SRC_STAMP)
	@mkdir -p $(dir $@)
	@$(HOST_CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

$(OBJ)/tflm/%.o: $(SRC)/%.c $(SRC_STAMP)
	@mkdir -p $(dir $@)
	@$(HOST_CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(OBJ)/app/%.o: $(SW_DIR)/%.cc $(SRC_STAMP)
	@mkdir -p $(dir $@)
	@$(HOST_CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

run: all
	$(BIN) $(MODEL) | tee $(BUILD_DIR)/host_trace.log

random: all
	$(BIN) $(MODEL) --random 10 --emit-header $(BUILD_DIR)/random_testbench \
	    | tee $(BUILD_DIR)/host_random.log

dump: all
	$(BIN) $(MODEL) --no-trace --dump $(BUILD_DIR)/dump

clean:
	rm -rf $(BUILD_DIR)

-include $(APP_OBJS:.o=.d) $(TFLM_OBJS:.o=.d)
