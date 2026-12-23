#ifndef PLATFORM_SW_PROJECT_NPU_ATTN_H_
#define PLATFORM_SW_PROJECT_NPU_ATTN_H_

// One attention head computed entirely inside the NPU (hw/srcs/npu_fc.v):
//
//   scores  = requant(Q . K^T)                    BATCH_MATMUL
//   t       = post_lut[scores]                    MUL, ADD, ADD of the graph
//   p       = softmax(t) along each row           SOFTMAX
//   context = requant(P . V)                      BATCH_MATMUL
//
// Only the context is written back to memory. The softmax is the reference
// algorithm, split so that the NPU does the per-element work and the CPU does
// the one reciprocal per row with the TFLM routine:
//   pass 1 (NPU)  row sums of exp(), from a table indexed by (max - value)
//   CPU           GetReciprocal() of each row sum
//   pass 2 (NPU)  exp() * reciprocal, rounding shift, offset, clamp

#include <stdint.h>

#include "fixedpoint/fixedpoint.h"
#include "npu_api.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

enum { NPU_OP_SMSUM = 6, NPU_OP_SMOUT = 7, NPU_OP_SMDEG = 11 };
enum { NPU_VEC_RMULT = 4, NPU_VEC_RSHIFT = 5, NPU_VEC_POSTLUT = 6 };

// exp() of the int8 softmax, tabulated by d = (row maximum - value) = 0..255.
// Same calls, in the same order, as tflite::reference_ops::Softmax.
//   exp_acc[d]: the term added to the row sum      (Q12.19)
//   exp_0[d]:   the term used for the output       (Q0.31)
// Values the reference skips (difference below diff_min) are 0 in both, which
// gives the same sum and the same output (the minimum).
inline void NpuSoftmaxTables(const tflite::SoftmaxParams& params,
                             int32_t* exp_acc, int32_t* exp_0) {
  static const int kScaledDiffIntegerBits = 5;
  static const int kAccumulationIntegerBits = 12;
  using FixedPointScaledDiff =
      gemmlowp::FixedPoint<int32_t, kScaledDiffIntegerBits>;
  using FixedPoint0 = gemmlowp::FixedPoint<int32_t, 0>;
  for (int d = 0; d < 256; ++d) {
    const int32_t input_diff = -d;
    exp_acc[d] = 0;
    exp_0[d] = 0;
    if (input_diff >= params.diff_min) {
      const int32_t input_diff_rescaled =
          tflite::MultiplyByQuantizedMultiplierGreaterThanOne(
              input_diff, params.input_multiplier, params.input_left_shift);
      const FixedPointScaledDiff scaled_diff_f8 =
          FixedPointScaledDiff::FromRaw(input_diff_rescaled);
      const FixedPoint0 exp_in_0 = exp_on_negative_values(scaled_diff_f8);
      exp_0[d] = exp_in_0.raw();
      exp_acc[d] =
          gemmlowp::Rescale<kAccumulationIntegerBits>(exp_in_0).raw();
    }
  }
}

// Degenerate softmax (rev 6). When exp() is 0 for every d >= 1 (both tables),
// a row's sum is count * exp_acc[0], count = the number of elements equal to
// the row maximum, and each output is either P(count) (at the maximum) or
// the minimum: P(count) = clamp(RoundingDivideByPOT(exp_0[0] * reciprocal of
// that sum) - 128), exactly the reference's expression for that element. The
// NPU counts the ties while it tracks the maximum and writes a whole word of
// probabilities per cycle (OP_SMDEG) from the table built here:
//   table[n] = {sum of the row's probabilities [18:0], P(n) [7:0]}, n < 128
// (the row sum, over `keys` elements, is the X store row sum the P.V pass
// needs). keys <= 127 (count must fit the table).
inline bool NpuSoftmaxDegenerate(const int32_t* exp_acc, const int32_t* exp_0) {
  for (int d = 1; d < 256; ++d) {
    if (exp_acc[d] != 0 || exp_0[d] != 0) return false;
  }
  return exp_acc[0] > 0;
}
inline void NpuSoftmaxDegenerateTable(const int32_t* exp_acc,
                                      const int32_t* exp_0, int keys,
                                      uint32_t* table) {
  using FixedPoint0 = gemmlowp::FixedPoint<int32_t, 0>;
  table[0] = 0;
  for (int n = 1; n < 128; ++n) {
    int32_t p = -128;
    if (n <= keys) {
      const int32_t sum_of_exps = n * exp_acc[0];
      int num_bits_over_unit;
      const FixedPoint0 shifted_scale = FixedPoint0::FromRaw(
          tflite::GetReciprocal(sum_of_exps, 12, &num_bits_over_unit));
      const FixedPoint0 exp_in_0 = FixedPoint0::FromRaw(exp_0[0]);
      const int32_t unsat_output = gemmlowp::RoundingDivideByPOT(
          (shifted_scale * exp_in_0).raw(), num_bits_over_unit + 31 - 8);
      p = unsat_output - 128;
      if (p < -128) p = -128;
      if (p > 127) p = 127;
    }
    const int32_t row_sum = n <= keys ? n * p - 128 * (keys - n) : 0;
    table[n] = ((uint32_t)row_sum & 0x7FFFFu) << 8 | (uint32_t)(uint8_t)p;
  }
}
inline bool NpuSoftmaxDegenerateOk(int keys) {
  return NPU_REV >= 6 && keys >= 1 && keys <= 127;
}

struct NpuAttnJob {
  // scores[r][c] = requant(sum_d (k[c][d] + k_offset) * (q[r][d] + q_offset))
  const int8_t* q;       // rows x depth, any address
  const int8_t* k;       // keys x depth, word aligned
  int rows;
  int keys;
  int depth;
  int32_t q_offset;
  int32_t k_offset;
  int32_t score_multiplier;
  int score_shift;
  int32_t score_offset;
  int32_t score_min;
  int32_t score_max;
  const int8_t* post_lut;   // 256 entries, index (uint8_t)score
  const int32_t* exp_acc;   // NpuSoftmaxTables()
  const int32_t* exp_0;
  // NpuSoftmaxDegenerateTable() for this `keys`, word aligned, or nullptr
  // (the two-pass softmax)
  const uint32_t* degenerate = nullptr;
  // out[r][j] = requant(sum_c (vt[j][c] + v_offset) * (p[r][c] + p_offset))
  const int8_t* vt;      // v_rows x keys, word aligned (V transposed)
  int v_rows;
  int32_t p_offset;
  int32_t v_offset;
  int32_t out_multiplier;
  int out_shift;
  int32_t out_offset;
  int32_t out_min;
  int32_t out_max;
  int8_t* out;           // rows x v_rows, row-major, any address
  // Bytes between two output rows; 0 = v_rows (rows back to back). A larger
  // stride leaves room for the other heads: out = base + head * v_rows with
  // stride heads * v_rows gives [row][head][j].
  int out_stride = 0;
  // The caller already did npu_prepare_output() on the whole output.
  bool output_prepared = false;
  // rev 15: >= 0 writes context directly into the X store at this word offset
  // (0 DDR write bursts; v_rows must be a multiple of 4).
  int to_x_base = -1;
  // rev 22: >= 0: the column sums of V (sum over the keys, for each of the
  // v_rows channels of this head) are in the NPU from this index on. A head
  // whose rows of scores are each one value repeated then skips the softmax
  // and the product: every row of the context is the same.
  int v_sums_base = -1;
};

// Can the sums stand in for P.V? Every p is table[keys]'s P then, so
//   sum_c (v + v_offset) * (p + p_offset) = (p + p_offset) * (S + keys * v_offset)
inline bool NpuAttnUniformOk(const NpuAttnJob& j) {
  if (NPU_REV < 22 || j.v_sums_base < 0 || j.to_x_base < 0 ||
      j.degenerate == nullptr || (j.v_rows & 3) != 0 ||
      (j.v_rows & (j.v_rows - 1)) != 0 || j.v_sums_base % j.v_rows != 0 ||
      j.v_sums_base + j.v_rows > NPU_FC_MAX_OUTC) {
    return false;
  }
  const int32_t p_term =
      (int32_t)(int8_t)(uint8_t)j.degenerate[j.keys] + j.p_offset;
  const int32_t v_term = j.keys * j.v_offset;
  return p_term >= -512 && p_term <= 511 && v_term >= -524288 &&
         v_term <= 524287;
}

inline bool NpuAttnSupported(const NpuAttnJob& j) {
  const int padded = (j.v_rows + 3) & ~3;
  const int padded_keys = (j.keys + 3) & ~3;
  // rev 21: the NPU has the degenerate softmax only
  if (NPU_REV >= 21 &&
      (j.degenerate == nullptr || !NpuSoftmaxDegenerateOk(j.keys))) {
    return false;
  }
  if (j.to_x_base >= 0 &&
      (NPU_REV < 15 || padded != j.v_rows || j.to_x_base < padded_keys / 4 ||
       j.to_x_base + padded / 4 > NPU_FC_MAX_ACCUM / 4)) {
    return false;
  }
  return j.rows >= 1 && j.rows <= NPU_FC_MAX_ROWS && j.keys >= 4 &&
         j.keys <= 255 && j.keys <= NPU_FC_MAX_OUTC && j.depth >= 4 &&
         j.depth <= NPU_FC_MAX_ACCUM && j.v_rows >= 1 &&
         padded <= NPU_FC_MAX_OUTC && ((j.keys * j.depth) & 3) == 0 &&
         ((j.v_rows * j.keys) & 3) == 0 && ((uintptr_t)j.k & 3u) == 0 &&
         ((uintptr_t)j.vt & 3u) == 0 && npu_offset_ok(j.q_offset) &&
         npu_weight_offset_ok(j.k_offset) && npu_offset_ok(j.p_offset) &&
         npu_weight_offset_ok(j.v_offset) && j.score_multiplier >= 0 &&
         j.score_shift <= 0 && j.score_shift >= -31 &&
         j.score_offset >= -256 && j.score_offset <= 255 &&
         j.score_min >= -128 && j.score_max <= 127 &&
         j.score_min <= j.score_max && j.out_multiplier >= 0 &&
         j.out_shift <= 0 && j.out_shift >= -31 && j.out_offset >= -256 &&
         j.out_offset <= 255 && j.out_min >= -128 && j.out_max <= 127 &&
         j.out_min <= j.out_max;
}

// GetReciprocal() of a row sum, remembered. It depends on nothing but the sum,
// and the rows of a layer share few distinct sums, so most rows find theirs
// here instead of running the routine again. An entry is only used for
// exactly the sum it was computed from.
inline void NpuRowReciprocal(int32_t sum_of_exps, int32_t* shifted_scale,
                             int* num_bits_over_unit) {
  enum { kSlots = 512 };  // 2^9, see the shift below
  struct Entry {
    int32_t sum;
    int32_t scale;
    int16_t bits;
    int16_t valid;
  };
  static Entry memo[kSlots];
  Entry& e = memo[((uint32_t)sum_of_exps * 2654435761u) >> 23];
  if (!e.valid || e.sum != sum_of_exps) {
    int bits = 0;
    e.scale = tflite::GetReciprocal(sum_of_exps, 12, &bits);
    e.bits = (int16_t)bits;
    e.sum = sum_of_exps;
    e.valid = 1;
  }
  *shifted_scale = e.scale;
  *num_bits_over_unit = e.bits;
}

// The caller has written q, k and vt back to DDR (npu_clean_range).
// tables_loaded: tab1/tab2/postlut in the NPU already hold this job's tables
// (they are the same for every head of a layer).
inline void NpuAttnRun(const NpuAttnJob& j, bool tables_loaded) {
  const int padded_keys = (j.keys + 3) & ~3;
  const int padded_out = (j.v_rows + 3) & ~3;
  const bool to_x = NPU_REV >= 15 && j.to_x_base >= 0;
  const int stride = j.out_stride > 0 ? j.out_stride : j.v_rows;
  const bool direct = to_x || (padded_out == j.v_rows && (stride & 3) == 0 &&
                               ((uintptr_t)j.out & 3u) == 0);
  int8_t* y = direct ? j.out : npu_mat_scratch();
  const int y_stride = direct ? stride : padded_out;
  const uint32_t skip = (uint32_t)((uintptr_t)j.q & 3u);
  const int32_t* zeros = NPU_REV >= 24 ? nullptr : npu_zero_bias();

  if (zeros != nullptr) {
    npu_clean_range(zeros, sizeof(int32_t) * NPU_FC_MAX_OUTC);
  }
  if (!to_x && (!direct || !j.output_prepared)) {
    npu_prepare_output(y, (size_t)(j.rows - 1) * y_stride + padded_out);
  }

  const bool deg = j.degenerate != nullptr && NpuSoftmaxDegenerateOk(j.keys);
  if (!tables_loaded) {
    if (deg) {
      npu_vec_load_words(NPU_VEC_RMULT, j.degenerate, 128);
    } else {
      npu_vec_load_words(NPU_VEC_TAB1, j.exp_acc, 256);
      npu_vec_load_words(NPU_VEC_TAB2, j.exp_0, 256);
    }
    npu_vec_load_bytes(NPU_VEC_POSTLUT, j.post_lut, 256);
  }

  // 1. scores -> postlut -> Y store, row maxima tracked
  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_FC);
  cfu_op5(0, NPU_FC_FLAGS,
          NPU_FLAG_POSTLUT | NPU_FLAG_MAXTRACK | NPU_FLAG_KEEP_Y);
  cfu_op5(0, NPU_FC_X_PTR, (uintptr_t)j.q & ~(uintptr_t)3u);
  cfu_op5(0, NPU_FC_X_SKIP, skip);
  cfu_op5(0, NPU_FC_ROWS, j.rows);
  cfu_op5(0, NPU_FC_ACCUM, j.depth);
  cfu_op5(0, NPU_FC_X_BEATS, (skip + (uint32_t)(j.rows * j.depth) + 3u) / 4u);
  cfu_op5(0, NPU_FC_W_PTR, j.k);
  cfu_op5(0, NPU_FC_W_OFF, j.k_offset);
  cfu_op5(0, NPU_FC_W_BEATS, (uint32_t)(j.keys * j.depth) / 4u);
  cfu_op5(0, NPU_FC_B_PTR, zeros);
  cfu_op5(0, NPU_FC_OUTC, padded_keys);
  cfu_op5(0, NPU_FC_IN_OFF, j.q_offset);
  cfu_op5(0, NPU_FC_MULT, j.score_multiplier);
  cfu_op5(0, NPU_FC_RSHIFT, -j.score_shift);
  cfu_op5(0, NPU_FC_OUT_OFF, j.score_offset);
  cfu_op5(0, NPU_FC_ACT_MIN, j.score_min);
  cfu_op5(0, NPU_FC_ACT_MAX, j.score_max);
  npu_go(1);

  const bool may_be_uniform = deg && NpuAttnUniformOk(j);
  if (may_be_uniform) {
    const bool uniform =
        !npu_seq_decide(NPU_SEQ_NOT_UNIFORM, 0,
                        (npu_read_act_info() & (1u << 13)) == 0u);
    if (uniform) {
      cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_CSREQ);
      cfu_op5(0, NPU_FC_FLAGS, NPU_FLAG_TO_X | NPU_FLAG_KEEP_Y);
      cfu_op5(0, NPU_FC_XW_BASE, (uint32_t)j.to_x_base);
      cfu_op5(0, NPU_FC_CS_BASE, (uint32_t)j.v_sums_base);
      cfu_op5(0, NPU_FC_ROWS, 1);
      cfu_op5(0, NPU_FC_OUTC, j.v_rows);
      cfu_op5(0, NPU_FC_CS_VTERM, (uint32_t)(j.keys * j.v_offset));
      cfu_op5(0, NPU_FC_CS_PTERM,
              (uint32_t)((int32_t)(int8_t)(uint8_t)j.degenerate[j.keys] +
                         j.p_offset));
      cfu_op5(0, NPU_FC_MULT, j.out_multiplier);
      cfu_op5(0, NPU_FC_RSHIFT, -j.out_shift);
      cfu_op5(0, NPU_FC_OUT_OFF, j.out_offset);
      cfu_op5(0, NPU_FC_ACT_MIN, j.out_min);
      cfu_op5(0, NPU_FC_ACT_MAX, j.out_max);
      npu_go(0);
      cfu_op5(0, NPU_FC_FLAGS, 0);
      cfu_op5(0, NPU_FC_XW_BASE, 0);
      cfu_op5(0, NPU_FC_CS_BASE, 0);
      npu_seq_join();
      return;
    }
  }

  if (deg) {
    // 2-4. the whole softmax in one pass over the scores
    cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_SMDEG);
    cfu_op5(0, NPU_FC_OUTC, j.keys);
    npu_go(0);
  } else {
    // 2. softmax, first pass: row sums of exp()
    cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_SMSUM);
    cfu_op5(0, NPU_FC_OUTC, j.keys);
    npu_go(0);

    // 3. one reciprocal per row, exactly as the reference does it
    for (int r = 0; r < j.rows; ++r) {
      const int32_t sum_of_exps = (int32_t)cfu_op7(1, r, 0);
      int num_bits_over_unit;
      int32_t shifted_scale;
      NpuRowReciprocal(sum_of_exps, &shifted_scale, &num_bits_over_unit);
      npu_vec_write(NPU_VEC_RMULT, (uint32_t)r, (uint32_t)shifted_scale);
      npu_vec_write(NPU_VEC_RSHIFT, (uint32_t)r,
                    (uint32_t)(num_bits_over_unit + 31 - 8));
    }

    // 4. softmax, second pass: probabilities into the X store
    cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_SMOUT);
    cfu_op5(0, NPU_FC_OUT_OFF, -128);
    cfu_op5(0, NPU_FC_ACT_MIN, -128);
    cfu_op5(0, NPU_FC_ACT_MAX, 127);
    npu_go(0);
  }

  // 5. context = P . V, with P already in the X store
  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_FC);
  cfu_op5(0, NPU_FC_FLAGS, to_x ? NPU_FLAG_TO_X : 0);
  if (to_x) cfu_op5(0, NPU_FC_XW_BASE, (uint32_t)j.to_x_base);
  cfu_op5(0, NPU_FC_ACCUM, j.keys);
  cfu_op5(0, NPU_FC_W_PTR, j.vt);
  cfu_op5(0, NPU_FC_W_OFF, j.v_offset);
  cfu_op5(0, NPU_FC_W_BEATS, (uint32_t)(j.v_rows * j.keys) / 4u);
  cfu_op5(0, NPU_FC_OUTC, padded_out);
  cfu_op5(0, NPU_FC_Y_PTR, y);
  cfu_op5(0, NPU_FC_YSTRIDE, y_stride);
  cfu_op5(0, NPU_FC_IN_OFF, j.p_offset);
  cfu_op5(0, NPU_FC_MULT, j.out_multiplier);
  cfu_op5(0, NPU_FC_RSHIFT, -j.out_shift);
  cfu_op5(0, NPU_FC_OUT_OFF, j.out_offset);
  cfu_op5(0, NPU_FC_ACT_MIN, j.out_min);
  cfu_op5(0, NPU_FC_ACT_MAX, j.out_max);
  npu_go(0);
  if (to_x) {
    cfu_op5(0, NPU_FC_FLAGS, 0);
    cfu_op5(0, NPU_FC_XW_BASE, 0);
  }
  if (may_be_uniform) npu_seq_join();

  if (!direct) {
    npu_seq_cpu_data();
    for (int r = 0; r < j.rows; ++r) {
      const int8_t* src = y + (size_t)r * padded_out;
      int8_t* dst = j.out + (size_t)r * stride;
      for (int c = 0; c < j.v_rows; ++c) dst[c] = src[c];
    }
  }
}

#endif  // PLATFORM_SW_PROJECT_NPU_ATTN_H_
