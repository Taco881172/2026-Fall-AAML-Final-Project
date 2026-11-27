#ifndef PLATFORM_SW_PROJECT_NPU_API_H_
#define PLATFORM_SW_PROJECT_NPU_API_H_

// Software side of the stage-1 NPU (hw/srcs/NPU.v): AXI-burst dot product.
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

#endif  // PLATFORM_SW_PROJECT_NPU_API_H_
