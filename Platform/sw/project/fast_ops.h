#ifndef PLATFORM_SW_PROJECT_FAST_OPS_H_
#define PLATFORM_SW_PROJECT_FAST_OPS_H_

// Fast, bit-exact int8 binary operators (ADD, SUB, SQUARED_DIFFERENCE, MUL)
// for the tensor layouts this model uses.
//
// The reference kernels spend most of their time on generic N-d broadcast
// indexing. Here the output is treated as rows x cols and each operand is one
// of: a full tensor, one value per row, one value per column, or a scalar.
//
// Exactness:
//  - ADD / SUB / SQUARED_DIFFERENCE all have the form
//        finish(combine(scale1(x), scale2(y)))
//    scale1/scale2 depend on a single int8, so they are tabulated (256 entries
//    each) with the same TFLM fixed-point routine the reference calls;
//    finish() calls that routine directly. Nothing is re-derived.
//  - MUL calls the same routine on the same product.
//  - A scalar operand turns the whole op into one 256-entry lookup table.
//  - Host builds with FAST_OPS_SELFCHECK compare every node against the
//    reference kernel for all 65536 input pairs.

#include <stddef.h>
#include <stdint.h>

#include <algorithm>

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace fastops {

enum Kind { kUnsupported = 0, kFull, kRow, kCol, kScalar };

struct Geometry {
  int rows;
  int cols;
  Kind kind1;
  Kind kind2;
};

// How `dims` (rank n) broadcasts against the output `od` (rank on).
inline Kind ClassifyOperand(const int* dims, int n, const int* od, int on) {
  if (n > on) return kUnsupported;
  const int cols = on > 0 ? od[on - 1] : 1;
  bool all_equal = true, all_one = true, lead_one = true, lead_equal = true;
  int last = 1;
  for (int i = 0; i < on; ++i) {
    const int di = (i >= on - n) ? dims[i - (on - n)] : 1;
    const int oi = od[i];
    if (di != oi && di != 1) return kUnsupported;
    if (di != oi) all_equal = false;
    if (di != 1) all_one = false;
    if (i == on - 1) {
      last = di;
    } else {
      if (di != 1) lead_one = false;
      if (di != oi) lead_equal = false;
    }
  }
  if (all_equal) return kFull;
  if (all_one) return kScalar;
  if (last == cols && lead_one) return kCol;
  if (last == 1 && lead_equal) return kRow;
  return kUnsupported;
}

inline bool Classify(const int* d1, int n1, const int* d2, int n2,
                     const int* od, int on, Geometry* g) {
  g->cols = on > 0 ? od[on - 1] : 1;
  int total = 1;
  for (int i = 0; i < on; ++i) total *= od[i];
  if (g->cols <= 0 || total <= 0) return false;
  g->rows = total / g->cols;
  g->kind1 = ClassifyOperand(d1, n1, od, on);
  g->kind2 = ClassifyOperand(d2, n2, od, on);
  return g->kind1 != kUnsupported && g->kind2 != kUnsupported;
}

inline int8_t Clamp(int32_t v, const tflite::ArithmeticParams& p) {
  return static_cast<int8_t>(std::min(p.quantized_activation_max,
                                      std::max(p.quantized_activation_min, v)));
}

// ---- ADD / SUB / SQUARED_DIFFERENCE --------------------------------------
enum Combine { kAdd, kSub, kSquaredDifference };

struct ScaleTables {
  int32_t t1[256];       // indexed by (uint8_t)x
  int32_t t2[256];
  int32_t t1_after[256]; // copy of t1 immediately following t2 for swapped-order 512-word VLOAD
};

inline void BuildScaleTables(const tflite::ArithmeticParams& p,
                             ScaleTables* t) {
  for (int v = -128; v < 128; ++v) {
    const int32_t s1 = (p.input1_offset + v) * (1 << p.left_shift);
    const int32_t s2 = (p.input2_offset + v) * (1 << p.left_shift);
    const int32_t v1 =
        tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
            s1, p.input1_multiplier, p.input1_shift);
    t->t1[static_cast<uint8_t>(v)] = v1;
    t->t1_after[static_cast<uint8_t>(v)] = v1;
    t->t2[static_cast<uint8_t>(v)] =
        tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
            s2, p.input2_multiplier, p.input2_shift);
  }
}

struct AddLike {
  const tflite::ArithmeticParams& p;
  const ScaleTables& t;
  Combine combine;
  inline int8_t operator()(int8_t x, int8_t y) const {
    const int32_t a = t.t1[static_cast<uint8_t>(x)];
    const int32_t b = t.t2[static_cast<uint8_t>(y)];
    int32_t c;
    if (combine == kAdd) {
      c = a + b;
    } else if (combine == kSub) {
      c = a - b;
    } else {
      const int32_t d = a - b;
      c = d * d;
    }
    return Clamp(tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
                     c, p.output_multiplier, p.output_shift) +
                     p.output_offset,
                 p);
  }
};

// ---- MUL ------------------------------------------------------------------
struct MulOp {
  const tflite::ArithmeticParams& p;
  inline int8_t operator()(int8_t x, int8_t y) const {
    const int32_t a = p.input1_offset + x;
    const int32_t b = p.input2_offset + y;
    return Clamp(p.output_offset +
                     tflite::MultiplyByQuantizedMultiplier(
                         a * b, p.output_multiplier, p.output_shift),
                 p);
  }
};

// ---- tables for "one operand is a single value" ----------------------------
// lut[(uint8_t)v] = f(v, scalar), or f(scalar, v) when the scalar comes first.
// Building it takes 256 evaluations of f, far more than a 125-element node
// needs afterwards, so the tables are kept: one set per op type (F), found by
// the output address and the scalar, and confirmed by every parameter f uses.
inline int ScalarLutKind(const AddLike& f) { return static_cast<int>(f.combine); }
inline int ScalarLutKind(const MulOp&) { return 0; }

struct ScalarLutEntry {
  const int8_t* out;
  int kind;                // which function of the op type (AddLike: combine)
  int8_t scalar;
  bool scalar_first;
  bool used;
  int32_t params[12];
  int8_t lut[256];
};

template <typename F>
inline const int8_t* ScalarLut(const F& f, const int8_t* out, int8_t scalar,
                               bool scalar_first) {
  enum { kEntries = 32 };
  static ScalarLutEntry entries[kEntries];
  static int next = 0;
  const tflite::ArithmeticParams& p = f.p;
  const int kind = ScalarLutKind(f);
  const int32_t params[12] = {
      p.input1_offset,       p.input2_offset,     p.output_offset,
      p.output_multiplier,   p.output_shift,      p.left_shift,
      p.input1_multiplier,   p.input1_shift,      p.input2_multiplier,
      p.input2_shift,        p.quantized_activation_min,
      p.quantized_activation_max};
  for (int i = 0; i < kEntries; ++i) {
    ScalarLutEntry& e = entries[i];
    if (!e.used || e.out != out || e.kind != kind || e.scalar != scalar ||
        e.scalar_first != scalar_first) {
      continue;
    }
    bool same = true;
    for (int k = 0; k < 12; ++k) same = same && e.params[k] == params[k];
    if (same) return e.lut;
  }
  ScalarLutEntry& e = entries[next];
  next = (next + 1) % kEntries;
  e.used = true;
  e.out = out;
  e.kind = kind;
  e.scalar = scalar;
  e.scalar_first = scalar_first;
  for (int k = 0; k < 12; ++k) e.params[k] = params[k];
  for (int v = -128; v < 128; ++v) {
    e.lut[static_cast<uint8_t>(v)] =
        scalar_first ? f(scalar, static_cast<int8_t>(v))
                     : f(static_cast<int8_t>(v), scalar);
  }
  return e.lut;
}

// ---- driver ---------------------------------------------------------------
// Computes the first `rows` rows of the output (rows <= g.rows).
// uniform1/uniform2: the operand is known to hold one repeated value, so it
// can be treated as a scalar whatever its shape.
template <typename F>
inline void Run(const Geometry& g, int rows, const int8_t* in1, bool uniform1,
                const int8_t* in2, bool uniform2, int8_t* out, const F& f) {
  const Kind k1 = uniform1 ? kScalar : g.kind1;
  const Kind k2 = uniform2 ? kScalar : g.kind2;
  const int cols = g.cols;

  // One operand is a single value: the op is a function of one int8, kept
  // as a 256-entry table from one call to the next (ScalarLut).
  if (k1 == kFull && k2 == kScalar) {
    const int8_t* lut = ScalarLut(f, out, in2[0], false);
    const int n = rows * cols;
    for (int i = 0; i < n; ++i) out[i] = lut[static_cast<uint8_t>(in1[i])];
    return;
  }
  if (k1 == kScalar && k2 == kFull) {
    const int8_t* lut = ScalarLut(f, out, in1[0], true);
    const int n = rows * cols;
    for (int i = 0; i < n; ++i) out[i] = lut[static_cast<uint8_t>(in2[i])];
    return;
  }

  // General case: walk row by row with a pointer and a 0/1 step per operand.
  const int step1 = (k1 == kFull || k1 == kCol) ? 1 : 0;
  const int step2 = (k2 == kFull || k2 == kCol) ? 1 : 0;
  for (int r = 0; r < rows; ++r) {
    const int8_t* p1 =
        k1 == kFull ? in1 + r * cols : (k1 == kRow ? in1 + r : in1);
    const int8_t* p2 =
        k2 == kFull ? in2 + r * cols : (k2 == kRow ? in2 + r : in2);
    int8_t* po = out + r * cols;
    for (int c = 0; c < cols; ++c) {
      po[c] = f(*p1, *p2);
      p1 += step1;
      p2 += step2;
    }
  }
}

// Rows that have to be computed when only the first `prefix_bytes` of the
// output are needed (0 = everything).
inline int RowsForPrefix(const Geometry& g, uint32_t prefix_bytes) {
  if (prefix_bytes == 0) return g.rows;
  const int rows = static_cast<int>((prefix_bytes + g.cols - 1) / g.cols);
  return rows < g.rows ? rows : g.rows;
}

}  // namespace fastops

#endif  // PLATFORM_SW_PROJECT_FAST_OPS_H_
