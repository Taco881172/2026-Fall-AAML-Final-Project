# Host (x86) builds of the SAME TFLM sources + tflm_patches as the board.
#
#   FLAVOR=golden (default)  pure reference: no NPU, no graph shortcuts
#   FLAVOR=opt               graph shortcuts on, NPU off (fast, software only)
#   FLAVOR=cosim             graph shortcuts + NPU kernels + Verilated NPU.v
#
#   make                 build build/host/host_golden
#   make run             public cases, per-node trace -> host_trace.log
#   make random          public + 10 random cases, emits hidden-like headers
#   make dump            public cases, dump every node output -> build/host/dump
#   make opt-check       golden vs opt on public + 30 random cases, node by node
#   make cosim           build build/host/host_cosim
#   make cosim-selftest  random jobs of every kind the NPU does, RTL vs C
#                        (FC incl. column sums / head-split /
#                        transposed output, element-wise incl. row sums,
#                        BATCH_MATMUL, attention heads, LayerNorm tails; with
#                        and without AXI stalls)
#   make cosim-quick     sample 0 up to node 35 (4 FC + 2 BMM), diff vs golden
#   make cosim-full      all public cases through the RTL, diff vs golden
#   make clean

SHELL := /bin/bash
SW_DIR    ?= $(abspath ..)
HW_SRCS   ?= $(abspath ../../hw/srcs)
TFLM_ROOT ?= $(abspath ../../../tflite-micro)
BUILD_DIR ?= $(abspath ../../build/host)
TOOLS_DIR ?= $(abspath ../../tools)
MODEL     ?= $(SW_DIR)/models/bert_medium_int8.tflite
FLAVOR    ?= golden

SRC := $(BUILD_DIR)/src
OBJ := $(BUILD_DIR)/obj_$(FLAVOR)
BIN := $(BUILD_DIR)/host_$(FLAVOR)
PATCH_DIR := $(SW_DIR)/tflm_patches
PATCH_FILES := $(shell find $(PATCH_DIR) -type f 2>/dev/null)
SRC_STAMP := $(BUILD_DIR)/src.stamp

HOST_CXX ?= g++
HOST_CC  ?= gcc
# -ffp-contract=off: no FMA fusion, so float results match the soft-float board.
# -fno-pie/-no-pie: static data below 4 GB, addressable by the simulated NPU.
COMMON := -O2 -g -ffp-contract=off -w -MMD -MP -fno-pie \
          -ffunction-sections -fdata-sections \
          -DTFLM_MODEL_ENABLED=1 -DTENSOR_ARENA_SIZE=8000000
INCLUDES := -I$(SW_DIR)/app -I$(SW_DIR)/project -I$(SW_DIR)/models -I$(SRC) \
            -I$(SRC)/third_party/flatbuffers/include \
            -I$(SRC)/third_party/gemmlowp -I$(SRC)/third_party/ruy
APP_SRCS := $(SW_DIR)/host/host_main.cc $(SW_DIR)/project/tflm_ops.cc \
            $(SW_DIR)/project/op_tracer.cc $(SW_DIR)/project/graph_plan.cc \
            $(SW_DIR)/project/attn_chain.cc $(SW_DIR)/project/fast_node.cc \
            $(SW_DIR)/project/npu_seq.cc
EXTRA_OBJS :=
EXTRA_LIBS :=

ifeq ($(FLAVOR),cosim)
VERILATOR_ROOT ?= $(shell verilator --getenv VERILATOR_ROOT)
VDIR   := $(BUILD_DIR)/vnpu
VLIB   := $(VDIR)/libVNPU.a
RTL    := $(wildcard $(HW_SRCS)/*.v) $(wildcard $(HW_SRCS)/*.sv)
COMMON += -DNPU_ENABLE=1 -DGRAPH_OPT_ENABLE=1 -DHOST_COSIM=1
# NPU_REV=1: software for the previous RTL (point HW_SRCS at it), see npu_api.h
ifneq ($(NPU_REV),)
COMMON += -DNPU_REV=$(NPU_REV)
endif
EXTRA_OBJS := $(OBJ)/npu_cosim.o
EXTRA_LIBS := $(VLIB) $(VDIR)/libverilated.a -lpthread
else ifeq ($(FLAVOR),opt)
# FAST_OPS_SELFCHECK: every fast binary op is compared against the reference
# kernel for all 65536 input pairs the first time its node runs.
COMMON += -DNPU_ENABLE=0 -DGRAPH_OPT_ENABLE=1 -DFAST_OPS_SELFCHECK=1
else
COMMON += -DNPU_ENABLE=0 -DGRAPH_OPT_ENABLE=0
endif

CXXFLAGS := $(COMMON) -std=c++11 -fno-rtti -fno-exceptions -fpermissive
CFLAGS   := $(COMMON) -std=c11

# Same file selection as sw/Makefile.
TFLM_SRCS := $(shell find $(SRC) -name "*.cc" -o -name "*.c" 2>/dev/null | \
               grep -vE "_test.cc|_benchmark.cc|arc_mli|ethosu|/tools/|/examples/|fft2d|debug_log.cc")
TFLM_SRCS += $(SRC)/third_party/fft2d/fft4g.c
TFLM_OBJS := $(patsubst $(SRC)/%.cc,$(OBJ)/tflm/%.o,$(filter %.cc,$(TFLM_SRCS)))
TFLM_OBJS += $(patsubst $(SRC)/%.c,$(OBJ)/tflm/%.o,$(filter %.c,$(TFLM_SRCS)))
APP_OBJS := $(patsubst $(SW_DIR)/%.cc,$(OBJ)/app/%.o,$(APP_SRCS))

.DEFAULT_GOAL := all
.PHONY: all link run random dump clean opt-check cosim cosim-selftest cosim-quick cosim-full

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

$(BIN): $(APP_OBJS) $(EXTRA_OBJS) $(TFLM_OBJS)
	@echo ">> [HOST] Linking $@"
	@$(HOST_CXX) -no-pie -Wl,--gc-sections -o $@ $^ $(EXTRA_LIBS) -lm

$(OBJ)/tflm/%.o: $(SRC)/%.cc $(SRC_STAMP)
	@mkdir -p $(dir $@)
	@$(HOST_CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

$(OBJ)/tflm/%.o: $(SRC)/%.c $(SRC_STAMP)
	@mkdir -p $(dir $@)
	@$(HOST_CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(OBJ)/app/%.o: $(SW_DIR)/%.cc $(SRC_STAMP)
	@mkdir -p $(dir $@)
	@$(HOST_CXX) $(CXXFLAGS) $(INCLUDES) -I$(SW_DIR)/host -c $< -o $@

ifeq ($(FLAVOR),cosim)
# Verilate the NPU (every .v/.sv directly under hw/srcs) into a static library.
$(VLIB): $(RTL)
	@echo ">> [HOST] Verilating $(notdir $(RTL))"
	@verilator --cc --build -j 0 -O3 --x-assign fast --x-initial fast \
	    -Wno-fatal -Wno-lint -Wno-style -Wno-WIDTH -Wno-TIMESCALEMOD \
	    -CFLAGS "-O2 -fno-pie" --top-module NPU --Mdir $(VDIR) $(RTL) \
	    > $(BUILD_DIR)/verilator.log 2>&1 || { cat $(BUILD_DIR)/verilator.log; exit 1; }

$(OBJ)/npu_cosim.o: $(SW_DIR)/host/npu_cosim.cc $(SW_DIR)/host/npu_cosim.h $(VLIB)
	@mkdir -p $(dir $@)
	@$(HOST_CXX) -O2 -g -std=c++17 -fno-pie -w -I$(VDIR) \
	    -I$(VERILATOR_ROOT)/include -I$(VERILATOR_ROOT)/include/vltstd \
	    -I$(SW_DIR)/app -I$(SW_DIR)/host -c $< -o $@
endif

run: all
	$(BIN) $(MODEL) | tee $(BUILD_DIR)/host_trace.log

random: all
	$(BIN) $(MODEL) --random 10 --emit-header $(BUILD_DIR)/random_testbench \
	    | tee $(BUILD_DIR)/host_random.log

dump: all
	$(BIN) $(MODEL) --no-trace --dump $(BUILD_DIR)/dump

# ---- graph shortcuts against the pure reference, software only ----
opt-check: all
	@$(MAKE) --no-print-directory FLAVOR=opt all
	$(BUILD_DIR)/host_golden $(MODEL) --random 30 --seed 3 > $(BUILD_DIR)/golden_random.log
	$(BUILD_DIR)/host_opt $(MODEL) --random 30 --seed 3 > $(BUILD_DIR)/opt_random.log 2> $(BUILD_DIR)/opt_selfcheck.log
	@grep -c "pairs ok" $(BUILD_DIR)/opt_selfcheck.log | sed "s/^/selfcheck: nodes verified on all 65536 pairs: /"
	@grep -c "MISMATCH" $(BUILD_DIR)/opt_selfcheck.log | sed "s/^/selfcheck: mismatches: /"
	@grep -h "golden check" $(BUILD_DIR)/golden_random.log $(BUILD_DIR)/opt_random.log
	python3 $(TOOLS_DIR)/trace_diff.py $(BUILD_DIR)/golden_random.log $(BUILD_DIR)/opt_random.log

# ---- co-simulation shortcuts (re-enter with FLAVOR=cosim) ----
GOLDEN_TRACE := $(BUILD_DIR)/host_trace.log
COSIM_BIN    := $(BUILD_DIR)/host_cosim

cosim:
	@$(MAKE) --no-print-directory FLAVOR=cosim all

cosim-selftest: cosim
	$(COSIM_BIN) $(MODEL) --selftest-fc 40
	$(COSIM_BIN) $(MODEL) --selftest-fc 40 --seed 11 --axi-stall 30 --dc-dirty 20
	$(COSIM_BIN) $(MODEL) --selftest-ew 150
	$(COSIM_BIN) $(MODEL) --selftest-ew 150 --seed 13 --axi-stall 30 --dc-dirty 20
	$(COSIM_BIN) $(MODEL) --selftest-mat 60
	$(COSIM_BIN) $(MODEL) --selftest-mat 60 --seed 17 --axi-stall 30 --dc-dirty 20
	$(COSIM_BIN) $(MODEL) --selftest-attn 40
	$(COSIM_BIN) $(MODEL) --selftest-attn 40 --seed 19 --axi-stall 30 --dc-dirty 20
	$(COSIM_BIN) $(MODEL) --selftest-ln 60
	$(COSIM_BIN) $(MODEL) --selftest-ln 60 --seed 23 --axi-stall 30 --dc-dirty 20
	$(COSIM_BIN) $(MODEL) --selftest-ln1p 60
	$(COSIM_BIN) $(MODEL) --selftest-ln1p 60 --seed 31 --axi-stall 30 --dc-dirty 20
	$(COSIM_BIN) $(MODEL) --selftest-copy 60
	$(COSIM_BIN) $(MODEL) --selftest-copy 60 --seed 29 --axi-stall 30 --dc-dirty 20

cosim-quick: cosim
	@test -f $(GOLDEN_TRACE) || { echo "run 'make run' first (golden trace missing)"; exit 1; }
	$(COSIM_BIN) $(MODEL) --until-node 35 > $(BUILD_DIR)/cosim_quick.log
	@tail -3 $(BUILD_DIR)/cosim_quick.log
	python3 $(TOOLS_DIR)/trace_diff.py $(GOLDEN_TRACE) $(BUILD_DIR)/cosim_quick.log

cosim-full: cosim
	@test -f $(GOLDEN_TRACE) || { echo "run 'make run' first (golden trace missing)"; exit 1; }
	$(COSIM_BIN) $(MODEL) > $(BUILD_DIR)/cosim_full.log
	@grep -E "Output\[|cosim\]|golden check" $(BUILD_DIR)/cosim_full.log
	python3 $(TOOLS_DIR)/trace_diff.py $(GOLDEN_TRACE) $(BUILD_DIR)/cosim_full.log

clean:
	rm -rf $(BUILD_DIR)

-include $(APP_OBJS:.o=.d) $(TFLM_OBJS:.o=.d)
