#ifndef PLATFORM_SW_PROJECT_NPU_API_H_
#define PLATFORM_SW_PROJECT_NPU_API_H_

// Software side of the NPU (hw/srcs/NPU.v):
//   - npu_dot():    AXI-burst dot product          (hw/srcs/npu_dot.v)
//   - npu_fc_run(): whole FULLY_CONNECTED blocks   (hw/srcs/npu_fc.v)
//   - npu_mat_run(): one BATCH_MATMUL matrix on the same engine
//   - npu_ew_run(): element-wise ADD/SUB/SQDIFF/MUL on rows x cols tensors
//   - npu_rowsum(): per-row sums (for MEAN)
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

// 1: the NPU walks the D-cache itself (CACHE instruction, hardware cache
//    coherence). 0: the CPU does it line by line with cbo.clean / cbo.inval.
#ifndef NPU_HW_CACHE
#define NPU_HW_CACHE 1
#endif

#define NPU_FUNCT3_CACHE 1
#define NPU_FUNCT3_SET_PTR 3
#define NPU_FUNCT3_RUN 4
#define NPU_FUNCT3_FC_CFG 5
#define NPU_FUNCT3_FC_START 6
#define NPU_FUNCT3_VEC 7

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
  NPU_FC_OP_MODE = 16,
  NPU_FC_SEL_A = 17,
  NPU_FC_SEL_B = 18,
  NPU_FC_MUL_OFF1 = 19,
  NPU_FC_MUL_OFF2 = 20,
  NPU_FC_W_OFF = 21,
  NPU_FC_X_SKIP = 22,
  NPU_FC_FLAGS = 23,   // attention only (npu_attn.h); 0 for everything else
};

// OP_MODE values.
enum {
  NPU_OP_FC = 0,
  NPU_OP_ADD = 1,
  NPU_OP_SUB = 2,
  NPU_OP_SQDIFF = 3,
  NPU_OP_MUL = 4,
  NPU_OP_ROWSUM = 5,
};
// Where an element-wise operand comes from (SEL_A / SEL_B).
enum {
  NPU_SRC_STREAM = 0,  // full tensor, read from memory while computing
  NPU_SRC_STORE = 1,   // full tensor, loaded into the X store first
  NPU_SRC_ROW = 2,     // one value per row
  NPU_SRC_COL = 3,     // one value per column
};
// Small memories written with the VEC instruction.
enum { NPU_VEC_ROW = 0, NPU_VEC_COL = 1, NPU_VEC_TAB1 = 2, NPU_VEC_TAB2 = 3 };

#define NPU_EW_MAX_ROWS 125
#define NPU_EW_MAX_COLS 512

// The NPU reads DDR directly, behind the D-cache. Anything the CPU wrote and
// the NPU is about to read has to be written back first.
// (Model weights never need this: the CPU never writes them.)
static inline void npu_clean_range(const void* ptr, size_t bytes) {
  if (bytes == 0) return;
#if NPU_HW_CACHE
  cfu_op1(0, ptr, bytes);
  return;
#endif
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
#if NPU_HW_CACHE
  cfu_op1(1, ptr, bytes);
  return;
#endif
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

  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_FC);
  cfu_op5(0, NPU_FC_FLAGS, 0);
  cfu_op5(0, NPU_FC_W_OFF, 0);
  cfu_op5(0, NPU_FC_X_SKIP, 0);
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

// ---------------------------------------------------------------------------
// BATCH_MATMUL (one matrix of the batch)
// ---------------------------------------------------------------------------
//   out[r][c] = clamp(MultiplyByQuantizedMultiplier(
//       sum_d (w[c][d] + w_offset) * (x[r][d] + x_offset),
//       output_multiplier, output_shift) + output_offset)
// x: rows x depth, any address. w: w_rows x depth, word aligned.
// out: rows x w_rows, row-major, any address.
struct NpuMatJob {
  const int8_t* x;
  int rows;
  const int8_t* w;
  int w_rows;
  int depth;
  int8_t* out;
  int32_t x_offset;
  int32_t w_offset;
  int32_t output_multiplier;
  int output_shift;
  int32_t output_offset;
  int32_t activation_min;
  int32_t activation_max;
};

// Rows are written 4 bytes at a time. When a row of the real output is not a
// whole number of aligned words, the NPU writes padded rows here and the CPU
// copies the useful part of each row.
#define NPU_MAT_SCRATCH_BYTES (NPU_FC_MAX_ROWS * NPU_FC_MAX_OUTC)
static inline int8_t* npu_mat_scratch(void) {
  static int8_t scratch[NPU_MAT_SCRATCH_BYTES] __attribute__((aligned(32)));
  return scratch;
}

static inline bool npu_mat_supported(const NpuMatJob& j) {
  const int padded = (j.w_rows + 3) & ~3;
  return j.rows >= 1 && j.rows <= NPU_FC_MAX_ROWS && j.depth >= 4 &&
         j.depth <= NPU_FC_MAX_ACCUM && j.w_rows >= 1 &&
         padded <= NPU_FC_MAX_OUTC && ((j.w_rows * j.depth) & 3) == 0 &&
         ((uintptr_t)j.w & 3u) == 0 && npu_offset_ok(j.x_offset) &&
         npu_offset_ok(j.w_offset) && j.output_multiplier >= 0 &&
         j.output_shift <= 0 && j.output_shift >= -31 &&
         j.output_offset >= -256 && j.output_offset <= 255 &&
         j.activation_min >= -128 && j.activation_max <= 127 &&
         j.activation_min <= j.activation_max;
}

// The caller has already written x and w back to DDR (npu_clean_range).
static inline void npu_mat_run(const NpuMatJob& j) {
  const int padded = (j.w_rows + 3) & ~3;
  const bool direct = padded == j.w_rows && ((uintptr_t)j.out & 3u) == 0;
  int8_t* y = direct ? j.out : npu_mat_scratch();
  const uint32_t skip = (uint32_t)((uintptr_t)j.x & 3u);
  const int32_t* zeros = npu_zero_bias();

  npu_clean_range(zeros, sizeof(int32_t) * NPU_FC_MAX_OUTC);
  npu_prepare_output(y, (size_t)j.rows * padded);

  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_FC);
  cfu_op5(0, NPU_FC_FLAGS, 0);
  cfu_op5(0, NPU_FC_X_PTR, (uintptr_t)j.x & ~(uintptr_t)3u);
  cfu_op5(0, NPU_FC_X_SKIP, skip);
  cfu_op5(0, NPU_FC_ROWS, j.rows);
  cfu_op5(0, NPU_FC_ACCUM, j.depth);
  cfu_op5(0, NPU_FC_X_BEATS, (skip + (uint32_t)(j.rows * j.depth) + 3u) / 4u);
  cfu_op5(0, NPU_FC_W_PTR, j.w);
  cfu_op5(0, NPU_FC_W_OFF, j.w_offset);
  cfu_op5(0, NPU_FC_W_BEATS, (uint32_t)(j.w_rows * j.depth) / 4u);
  cfu_op5(0, NPU_FC_B_PTR, zeros);
  cfu_op5(0, NPU_FC_OUTC, padded);
  cfu_op5(0, NPU_FC_Y_PTR, y);
  cfu_op5(0, NPU_FC_YSTRIDE, padded);
  cfu_op5(0, NPU_FC_IN_OFF, j.x_offset);
  cfu_op5(0, NPU_FC_MULT, j.output_multiplier);
  cfu_op5(0, NPU_FC_RSHIFT, -j.output_shift);
  cfu_op5(0, NPU_FC_OUT_OFF, j.output_offset);
  cfu_op5(0, NPU_FC_ACT_MIN, j.activation_min);
  cfu_op5(0, NPU_FC_ACT_MAX, j.activation_max);
  cfu_op6(0, 1, 0);

  if (!direct) {
    for (int r = 0; r < j.rows; ++r) {
      const int8_t* src = y + (size_t)r * padded;
      int8_t* dst = j.out + (size_t)r * j.w_rows;
      for (int c = 0; c < j.w_rows; ++c) dst[c] = src[c];
    }
  }
}

// ---------------------------------------------------------------------------
// Element-wise operations
// ---------------------------------------------------------------------------
static inline void npu_vec_write(uint32_t which, uint32_t index, uint32_t data) {
  cfu_op7(0, (which << 10) | index, data);
}

// Packs `count` int8 values, four per word, into one of the small memories.
static inline void npu_vec_load_bytes(uint32_t which, const int8_t* values,
                                      int count) {
  for (int i = 0; i < count; i += 4) {
    uint32_t word = 0;
    const int n = count - i < 4 ? count - i : 4;
    for (int k = 0; k < n; ++k) {
      word |= (uint32_t)(uint8_t)values[i + k] << (8 * k);
    }
    npu_vec_write(which, (uint32_t)i >> 2, word);
  }
}

// kind: 1 = full rows x cols tensor, 2 = one value per row, 3 = per column
// (the values of fastops::Kind).
struct NpuEwJob {
  int op;                  // NPU_OP_ADD / SUB / SQDIFF / MUL
  const int8_t* in1;
  int kind1;
  const int8_t* in2;
  int kind2;
  int8_t* out;             // rows x cols
  int rows;                // rows to compute
  int cols;
  const int32_t* table1;   // ADD/SUB/SQDIFF: 256 entries, index (uint8_t)x
  const int32_t* table2;
  int32_t mul_off1;        // MUL: (in1 + off1) * (in2 + off2)
  int32_t mul_off2;
  int32_t output_multiplier;
  int output_shift;        // <= 0
  int32_t output_offset;
  int32_t activation_min;
  int32_t activation_max;
};

static inline bool npu_ew_supported(const NpuEwJob& j) {
  const bool full1 = j.kind1 == 1, full2 = j.kind2 == 1;
  if (j.kind1 < 1 || j.kind1 > 3 || j.kind2 < 1 || j.kind2 > 3) return false;
  if (!full1 && !full2 && j.kind1 == j.kind2) return false;  // row x row etc.
  if (full1 && ((uintptr_t)j.in1 & 3u)) return false;
  if (full2 && ((uintptr_t)j.in2 & 3u)) return false;
  return j.rows >= 1 && j.rows <= NPU_EW_MAX_ROWS && j.cols >= 4 &&
         j.cols <= NPU_EW_MAX_COLS && (j.cols & 3) == 0 &&
         ((uintptr_t)j.out & 3u) == 0 && j.output_multiplier >= 0 &&
         j.output_shift <= 0 && j.output_shift >= -31 &&
         j.output_offset >= -256 && j.output_offset <= 255 &&
         j.mul_off1 >= -256 && j.mul_off1 <= 255 && j.mul_off2 >= -256 &&
         j.mul_off2 <= 255 && j.activation_min >= -128 &&
         j.activation_max <= 127 && j.activation_min <= j.activation_max;
}

static inline void npu_ew_run(const NpuEwJob& j) {
  const size_t bytes = (size_t)j.rows * j.cols;
  const uint32_t beats = (uint32_t)bytes / 4u;
  const bool full1 = j.kind1 == 1, full2 = j.kind2 == 1;
  int sel[2];
  bool load_store = false;

  cfu_op5(0, NPU_FC_OP_MODE, j.op);
  cfu_op5(0, NPU_FC_X_SKIP, 0);
  cfu_op5(0, NPU_FC_ROWS, j.rows);
  cfu_op5(0, NPU_FC_OUTC, j.cols);
  cfu_op5(0, NPU_FC_YSTRIDE, j.cols);
  cfu_op5(0, NPU_FC_Y_PTR, j.out);
  cfu_op5(0, NPU_FC_MULT, j.output_multiplier);
  cfu_op5(0, NPU_FC_RSHIFT, -j.output_shift);
  cfu_op5(0, NPU_FC_OUT_OFF, j.output_offset);
  cfu_op5(0, NPU_FC_ACT_MIN, j.activation_min);
  cfu_op5(0, NPU_FC_ACT_MAX, j.activation_max);
  cfu_op5(0, NPU_FC_MUL_OFF1, j.mul_off1);
  cfu_op5(0, NPU_FC_MUL_OFF2, j.mul_off2);

  // Operands. Two full tensors: the first goes through the X store, the
  // second is streamed. One full tensor: it is streamed.
  const int8_t* in[2] = {j.in1, j.in2};
  const int kind[2] = {j.kind1, j.kind2};
  for (int i = 0; i < 2; ++i) {
    if (kind[i] == 1) {
      npu_clean_range(in[i], bytes);
      if (i == 0 && full1 && full2) {
        sel[i] = NPU_SRC_STORE;
        load_store = true;
        cfu_op5(0, NPU_FC_X_PTR, in[i]);
        cfu_op5(0, NPU_FC_X_BEATS, beats);
        cfu_op5(0, NPU_FC_ACCUM, j.cols);
      } else {
        sel[i] = NPU_SRC_STREAM;
        cfu_op5(0, NPU_FC_W_PTR, in[i]);
        cfu_op5(0, NPU_FC_W_BEATS, beats);
      }
    } else if (kind[i] == 2) {
      sel[i] = NPU_SRC_ROW;
      npu_vec_load_bytes(NPU_VEC_ROW, in[i], j.rows);
    } else {
      sel[i] = NPU_SRC_COL;
      npu_vec_load_bytes(NPU_VEC_COL, in[i], j.cols);
    }
  }
  cfu_op5(0, NPU_FC_SEL_A, sel[0]);
  cfu_op5(0, NPU_FC_SEL_B, sel[1]);

  if (j.op != NPU_OP_MUL) {
    for (uint32_t v = 0; v < 256; ++v) {
      npu_vec_write(NPU_VEC_TAB1, v, (uint32_t)j.table1[v]);
      npu_vec_write(NPU_VEC_TAB2, v, (uint32_t)j.table2[v]);
    }
  }

  npu_prepare_output(j.out, bytes);
  cfu_op6(0, load_store ? 1 : 0, 0);
}

static inline bool npu_rowsum_supported(const int8_t* in, int rows, int cols) {
  return rows >= 1 && rows <= NPU_EW_MAX_ROWS && cols >= 4 &&
         cols <= NPU_EW_MAX_COLS && (cols & 3) == 0 && ((uintptr_t)in & 3u) == 0;
}

// sums[r] = sum over the cols int8 values of row r.
static inline void npu_rowsum(const int8_t* in, int rows, int cols,
                              int32_t* sums) {
  npu_clean_range(in, (size_t)rows * cols);
  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_ROWSUM);
  cfu_op5(0, NPU_FC_ROWS, rows);
  cfu_op5(0, NPU_FC_OUTC, cols);
  cfu_op5(0, NPU_FC_W_PTR, in);
  cfu_op5(0, NPU_FC_W_BEATS, (uint32_t)(rows * cols) / 4u);
  cfu_op6(0, 0, 0);
  for (int r = 0; r < rows; ++r) {
    sums[r] = (int32_t)cfu_op7(1, r, 0);
  }
}

#endif  // PLATFORM_SW_PROJECT_NPU_API_H_
