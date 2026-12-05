#ifndef PLATFORM_SW_PROJECT_NPU_API_H_
#define PLATFORM_SW_PROJECT_NPU_API_H_

// Software side of the NPU (hw/srcs/NPU.v):
//   - npu_dot():    AXI-burst dot product          (hw/srcs/npu_dot.v)
//   - npu_fc_run(): whole FULLY_CONNECTED blocks   (hw/srcs/npu_fc.v)
// Header-only on purpose: the TFLM kernels that include it are compiled
// without APP_DEFINES and we want the custom instructions inlined.

#include <stddef.h>
#include <stdint.h>

#include "cbo.h"
#include "cfu.h"

// Set to 0 to build the plain reference kernels (host golden model, or an
// A/B run on the board). The host golden Makefile passes -DNPU_ENABLE=0.
#ifndef NPU_ENABLE
#define NPU_ENABLE 1
#endif

#define NPU_MAX_N 2048        // bytes per dot product (a[] buffer in the NPU)
#define NPU_OFFSET_MIN (-256) // offset is a signed 9-bit field
#define NPU_OFFSET_MAX 255
#define NPU_CACHE_LINE 32u

#define NPU_FUNCT3_SET_PTR 3
#define NPU_FUNCT3_RUN 4
#define NPU_FUNCT3_FC_CFG 5
#define NPU_FUNCT3_FC_START 6

// Matrix engine limits (npu_fc.v).
#define NPU_FC_MAX_ROWS 125    // token lanes
#define NPU_FC_MAX_ACCUM 2048  // bytes per weight row (X store depth)
#define NPU_FC_MAX_OUTC 512    // output channels per START (bias RAM, Y store)

// npu_fc.v configuration register indices.
enum {
  NPU_FC_X_PTR = 0,
  NPU_FC_W_PTR = 1,
  NPU_FC_B_PTR = 2,
  NPU_FC_Y_PTR = 3,
  NPU_FC_ROWS = 4,
  NPU_FC_ACCUM = 5,
  NPU_FC_OUTC = 6,
  NPU_FC_YSTRIDE = 7,
  NPU_FC_IN_OFF = 8,
  NPU_FC_MULT = 9,
  NPU_FC_RSHIFT = 10,
  NPU_FC_OUT_OFF = 11,
  NPU_FC_ACT_MIN = 12,
  NPU_FC_ACT_MAX = 13,
  NPU_FC_X_BEATS = 14,
  NPU_FC_W_BEATS = 15,
};

// The NPU reads DDR directly, behind the D-cache. Anything the CPU wrote and
// the NPU is about to read has to be written back first.
// (Model weights never need this: the CPU never writes them.)
static inline void npu_clean_range(const void* ptr, size_t bytes) {
  if (bytes == 0) return;
  uintptr_t a = (uintptr_t)ptr & ~(uintptr_t)(NPU_CACHE_LINE - 1);
  const uintptr_t end = (uintptr_t)ptr + bytes;
  for (; a < end; a += NPU_CACHE_LINE) {
    cbo_clean((const void*)a);
  }
}

static inline bool npu_offset_ok(int32_t offset) {
  return offset >= NPU_OFFSET_MIN && offset <= NPU_OFFSET_MAX;
}

// sum_{k<n} (a[k] + a_offset) * b[k], 1 <= n <= NPU_MAX_N.
// reuse_a: a[] (same pointer, same n) is still in the NPU from the previous
// call, so only b[] is read from memory.
static inline int32_t npu_dot(const int8_t* a, const int8_t* b,
                              int32_t a_offset, uint32_t n, bool reuse_a) {
  cfu_op3(0, a, b);
  if (reuse_a) {
    return (int32_t)cfu_op4(1, n, a_offset);
  }
  return (int32_t)cfu_op4(0, n, a_offset);
}

// The NPU is about to WRITE [ptr, ptr+bytes) directly in DDR. Any copy of
// those lines in the D-cache must go, or it would hide the new data (clean
// copy) or overwrite it later (dirty copy). The first and last line can be
// shared with a neighbouring tensor, so those are written back first.
static inline void npu_prepare_output(const void* ptr, size_t bytes) {
  if (bytes == 0) return;
  const uintptr_t first = (uintptr_t)ptr & ~(uintptr_t)(NPU_CACHE_LINE - 1);
  const uintptr_t last =
      ((uintptr_t)ptr + bytes - 1) & ~(uintptr_t)(NPU_CACHE_LINE - 1);
  cbo_clean((const void*)first);
  cbo_clean((const void*)last);
  for (uintptr_t a = first; a <= last; a += NPU_CACHE_LINE) {
    cbo_invalidate((const void*)a);
  }
}

// One int8 FULLY_CONNECTED, in the terms of the TFLM reference kernel:
//   output[r][c] = clamp(MultiplyByQuantizedMultiplier(
//       bias[c] + sum_d filter[c][d] * (input[r][d] + input_offset),
//       output_multiplier, output_shift) + output_offset)
struct NpuFcJob {
  const int8_t* input;     // rows x accum_depth
  const int8_t* filter;    // out_depth x accum_depth
  const int32_t* bias;     // out_depth, or nullptr
  int8_t* output;          // rows x out_depth
  int rows;
  int accum_depth;
  int out_depth;
  int32_t input_offset;
  int32_t output_multiplier;
  int output_shift;        // TFLM convention: <= 0 is a right shift
  int32_t output_offset;
  int32_t activation_min;
  int32_t activation_max;
};

static inline const int32_t* npu_zero_bias(void) {
  static const int32_t zeros[NPU_FC_MAX_OUTC] = {0};
  return zeros;
}

// Can npu_fc.v do this job exactly? (Otherwise use the dot-product path.)
static inline bool npu_fc_supported(const NpuFcJob& j) {
  return j.rows >= 1 && j.rows <= NPU_FC_MAX_ROWS && j.accum_depth >= 4 &&
         j.accum_depth <= NPU_FC_MAX_ACCUM && (j.accum_depth & 3) == 0 &&
         j.out_depth >= 4 && (j.out_depth & 3) == 0 &&
         (((uintptr_t)j.input | (uintptr_t)j.filter | (uintptr_t)j.bias |
           (uintptr_t)j.output) & 3u) == 0 &&
         npu_offset_ok(j.input_offset) && j.output_multiplier >= 0 &&
         j.output_shift <= 0 && j.output_shift >= -31 &&
         j.output_offset >= -256 && j.output_offset <= 255 &&
         j.activation_min >= -128 && j.activation_max <= 127 &&
         j.activation_min <= j.activation_max;
}

// Runs the job on the matrix engine, including the cache handling on both
// sides. The output is in DDR (not in the cache) when this returns.
static inline void npu_fc_run(const NpuFcJob& j) {
  const int32_t* bias = j.bias != nullptr ? j.bias : npu_zero_bias();
  npu_clean_range(j.input, (size_t)j.rows * j.accum_depth);
  if (j.bias == nullptr) {
    npu_clean_range(bias, sizeof(int32_t) * NPU_FC_MAX_OUTC);
  }
  npu_prepare_output(j.output, (size_t)j.rows * j.out_depth);

  cfu_op5(0, NPU_FC_X_PTR, j.input);
  cfu_op5(0, NPU_FC_ROWS, j.rows);
  cfu_op5(0, NPU_FC_ACCUM, j.accum_depth);
  cfu_op5(0, NPU_FC_YSTRIDE, j.out_depth);
  cfu_op5(0, NPU_FC_IN_OFF, j.input_offset);
  cfu_op5(0, NPU_FC_MULT, j.output_multiplier);
  cfu_op5(0, NPU_FC_RSHIFT, -j.output_shift);
  cfu_op5(0, NPU_FC_OUT_OFF, j.output_offset);
  cfu_op5(0, NPU_FC_ACT_MIN, j.activation_min);
  cfu_op5(0, NPU_FC_ACT_MAX, j.activation_max);
  cfu_op5(0, NPU_FC_X_BEATS, (uint32_t)(j.rows * j.accum_depth) / 4u);

  // At most NPU_FC_MAX_OUTC output channels per START; x is read once.
  for (int c0 = 0; c0 < j.out_depth; c0 += NPU_FC_MAX_OUTC) {
    const int outc = j.out_depth - c0 < NPU_FC_MAX_OUTC ? j.out_depth - c0
                                                        : NPU_FC_MAX_OUTC;
    cfu_op5(0, NPU_FC_W_PTR, j.filter + (size_t)c0 * j.accum_depth);
    cfu_op5(0, NPU_FC_B_PTR, bias + (j.bias != nullptr ? c0 : 0));
    cfu_op5(0, NPU_FC_Y_PTR, j.output + c0);
    cfu_op5(0, NPU_FC_OUTC, outc);
    cfu_op5(0, NPU_FC_W_BEATS, (uint32_t)(outc * j.accum_depth) / 4u);
    cfu_op6(0, c0 == 0 ? 1 : 0, 0);
  }
}

#endif  // PLATFORM_SW_PROJECT_NPU_API_H_
