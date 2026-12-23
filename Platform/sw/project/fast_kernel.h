#ifndef PLATFORM_SW_PROJECT_FAST_KERNEL_H_
#define PLATFORM_SW_PROJECT_FAST_KERNEL_H_

// Glue between the TFLM micro kernels, fast_ops.h and graph_plan.h.
// Only used when GRAPH_OPT_ENABLE is 1.

#include <string.h>
#ifdef HOST_COSIM
#include <stdlib.h>
#endif

#include "fast_node.h"
#include "fast_ops.h"
#include "graph_plan.h"
#include "npu_api.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/micro/micro_context.h"

#ifndef FAST_OPS_SELFCHECK
#define FAST_OPS_SELFCHECK 0
#endif

#if FAST_OPS_SELFCHECK
#include <stdio.h>
#include <stdlib.h>
#endif

namespace fastkernel {

inline bool Geometry(const TfLiteIntArray* d1, const TfLiteIntArray* d2,
                     const TfLiteIntArray* od, fastops::Geometry* g) {
  return fastops::Classify(d1->data, d1->size, d2->data, d2->size, od->data,
                           od->size, g);
}

// Prepare: an int8 binary op in a supported layout is row-local. Declaring it
// lets the plan ask for only the first rows; RunBinary() below honours that.
inline void DeclareBinary(TfLiteContext* context, TfLiteNode* node) {
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  TfLiteTensor* in1 = mc->AllocateTempInputTensor(node, 0);
  TfLiteTensor* in2 = mc->AllocateTempInputTensor(node, 1);
  TfLiteTensor* out = mc->AllocateTempOutputTensor(node, 0);
  fastops::Geometry g;
  if (in1 != nullptr && in2 != nullptr && out != nullptr &&
      in1->type == kTfLiteInt8 && in2->type == kTfLiteInt8 &&
      out->type == kTfLiteInt8 &&
      Geometry(in1->dims, in2->dims, out->dims, &g)) {
    const int out_index = node->outputs->data[0];
    const fastops::Kind kinds[2] = {g.kind1, g.kind2};
    for (int i = 0; i < 2; ++i) {
      if (kinds[i] == fastops::kFull) {
        gplan::DeclareRowLocal(out_index, g.cols, node->inputs->data[i], g.cols);
      } else if (kinds[i] == fastops::kRow) {
        gplan::DeclareRowLocal(out_index, g.cols, node->inputs->data[i], 1);
      }
    }
  }
  if (in1 != nullptr) mc->DeallocateTempTfLiteTensor(in1);
  if (in2 != nullptr) mc->DeallocateTempTfLiteTensor(in2);
  if (out != nullptr) mc->DeallocateTempTfLiteTensor(out);
}

inline bool BinarySupported(const TfLiteEvalTensor* in1,
                            const TfLiteEvalTensor* in2,
                            const TfLiteEvalTensor* out, fastops::Geometry* g) {
  return in1->type == kTfLiteInt8 && in2->type == kTfLiteInt8 &&
         out->type == kTfLiteInt8 &&
         Geometry(in1->dims, in2->dims, out->dims, g);
}

// The scale tables of ADD / SUB / SQUARED_DIFFERENCE depend only on the
// node's quantization parameters, so they are built once per node (at
// Prepare, see WarmScaleTables) and kept. `scratch` is used when the pool is
// full. The parameters are compared on every use, so a table can never be
// used with other parameters than the ones it was built from.
struct alignas(32) ScaleTableEntry {
  alignas(32) fastops::ScaleTables tables;
  int tensor;
  int32_t key[7];
};

inline const fastops::ScaleTables& ScaleTablesFor(
    int out_index, const tflite::ArithmeticParams& p,
    fastops::ScaleTables* scratch) {
  static const int kPool = 128;
  static const int kMaxTensors = 1024;
  static ScaleTableEntry pool[kPool];
  static int16_t slot_plus1[kMaxTensors];
  static int used = 0;
  const int32_t key[7] = {p.input1_offset,     p.input2_offset,
                          p.left_shift,        p.input1_multiplier,
                          p.input1_shift,      p.input2_multiplier,
                          p.input2_shift};
  ScaleTableEntry* e = nullptr;
  if (out_index >= 0 && out_index < kMaxTensors) {
    if (slot_plus1[out_index] != 0) {
      e = &pool[slot_plus1[out_index] - 1];
      if (e->tensor == out_index && memcmp(e->key, key, sizeof(key)) == 0) {
        return e->tables;
      }
    } else if (used < kPool) {
      e = &pool[used++];
      slot_plus1[out_index] = static_cast<int16_t>(used);
    }
  }
  if (e == nullptr) {
    fastops::BuildScaleTables(p, scratch);
    return *scratch;
  }
  e->tensor = out_index;
  memcpy(e->key, key, sizeof(key));
  fastops::BuildScaleTables(p, &e->tables);
#if NPU_ENABLE
  npu_clean_range_force(&e->tables, sizeof(e->tables));
  npu_register_kept_range(&pool[0], &pool[kPool]);
#endif
  return e->tables;
}

inline void WarmScaleTables(int out_index, const tflite::ArithmeticParams& p) {
  fastops::ScaleTables scratch;
  ScaleTablesFor(out_index, p, &scratch);
}

// An op with one operand that is a single value is a function of one int8:
// its 256 results are tabulated once per node and kept. The entry remembers
// what it was built from (parameters, which operand, the value) and is
// rebuilt when any of that differs.
inline int OpKind(const fastops::AddLike& f) { return static_cast<int>(f.combine); }
inline int OpKind(const fastops::MulOp&) { return 100; }
// The ADD kernel (fast_node.h repeats its single-value path).
inline bool IsAdd(const fastops::AddLike& f) { return f.combine == fastops::kAdd; }
inline bool IsAdd(const fastops::MulOp&) { return false; }

struct ScalarLutEntry {
  int tensor;
  int32_t key[14];
  int8_t lut[256];   // indexed by (uint8_t) of the varying operand
};

template <typename F>
inline const int8_t* ScalarLutFor(int out_index, const F& f, int8_t value,
                                  bool value_is_second, int8_t* scratch) {
  static const int kPool = 64;
  static const int kMaxTensors = 1024;
  static ScalarLutEntry pool[kPool];
  static int16_t slot_plus1[kMaxTensors];
  static int used = 0;
  const tflite::ArithmeticParams& p = f.p;
  const int32_t key[14] = {OpKind(f),           value_is_second ? 1 : 0,
                           value,               p.input1_offset,
                           p.input2_offset,     p.left_shift,
                           p.input1_multiplier, p.input1_shift,
                           p.input2_multiplier, p.input2_shift,
                           p.output_offset,     p.output_multiplier,
                           p.output_shift,
                           (p.quantized_activation_min & 0xFFFF) |
                               (p.quantized_activation_max << 16)};
  ScalarLutEntry* e = nullptr;
  if (out_index >= 0 && out_index < kMaxTensors) {
    if (slot_plus1[out_index] != 0) {
      e = &pool[slot_plus1[out_index] - 1];
      if (e->tensor == out_index && memcmp(e->key, key, sizeof(key)) == 0) {
        return e->lut;
      }
    } else if (used < kPool) {
      e = &pool[used++];
      slot_plus1[out_index] = static_cast<int16_t>(used);
    }
  }
  int8_t* lut = e != nullptr ? e->lut : scratch;
  for (int v = -128; v < 128; ++v) {
    lut[static_cast<uint8_t>(v)] =
        value_is_second ? f(static_cast<int8_t>(v), value)
                        : f(value, static_cast<int8_t>(v));
  }
  if (e != nullptr) {
    e->tensor = out_index;
    memcpy(e->key, key, sizeof(key));
  }
  return lut;
}

#if NPU_ENABLE
// Element-wise work below this many elements is not worth the fixed cost of
// setting the NPU up (tables, cache handling). One row of 512 is: on the CPU
// it takes about 60000 cycles, on the NPU a tenth of that.
const int kNpuMinElements = 512;

inline void FillNpuJob(const fastops::AddLike& f, NpuEwJob* job) {
  job->op = f.combine == fastops::kAdd
                ? NPU_OP_ADD
                : (f.combine == fastops::kSub ? NPU_OP_SUB : NPU_OP_SQDIFF);
  job->table1 = f.t.t1;
  job->table2 = f.t.t2;
  job->mul_off1 = 0;
  job->mul_off2 = 0;
}
inline void FillNpuJob(const fastops::MulOp& f, NpuEwJob* job) {
  job->op = NPU_OP_MUL;
  job->table1 = nullptr;
  job->table2 = nullptr;
  job->mul_off1 = f.p.input1_offset;
  job->mul_off2 = f.p.input2_offset;
}

// Hands the operation to the NPU when it fits; the result is identical to
// fastops::Run() (checked by the co-simulation self-test and trace).
// mean_use (graph_plan.h, MeanUse): 1 = also fetch the row sums the NPU made
// on the side, 2 = fetch them and do not write the tensor at all.
template <typename F>
// store_operand (1 or 2): that operand is in the NPU's Y store (graph_plan.h).
// store_writeback (rev 12): the store operand has other readers; only a
// SQUARED_DIFFERENCE of which the row sums alone are wanted is done, the
// store is left as it is and the NPU writes that operand to `out`, its own
// memory, during the pass.
inline bool TryNpuBinary(const fastops::Geometry& g, int rows,
                         const int8_t* in1, const int8_t* in2, int8_t* out,
                         const F& f, int out_index, int mean_use,
                         int store_operand = 0, bool store_writeback = false,
                         NpuEwJob* ran = nullptr) {
  if (rows * g.cols < kNpuMinElements) return false;
  NpuEwJob job;
  FillNpuJob(f, &job);
  job.in1 = in1;
  job.kind1 = static_cast<int>(g.kind1);
  job.in2 = in2;
  job.kind2 = static_cast<int>(g.kind2);
  job.out = out;
  job.rows = rows;
  job.cols = g.cols;
  job.output_multiplier = f.p.output_multiplier;
  job.output_shift = f.p.output_shift;
  job.output_offset = f.p.output_offset;
  job.activation_min = f.p.quantized_activation_min;
  job.activation_max = f.p.quantized_activation_max;
  job.store_operand = store_operand;
  if (g.kind1 == fastops::kScalar || g.kind2 == fastops::kScalar ||
      !npu_ew_supported(job)) {
    return false;
  }
  const bool sums = NPU_REV >= 2 && mean_use != 0 && rows <= gplan::kMaxRowSums;
  job.sums_only = sums && mean_use == 2;
  if (store_writeback) {
    if (NPU_REV < 12 || !job.sums_only || job.op != NPU_OP_SQDIFF ||
        store_operand == 0 || rows > g.rows ||
        (store_operand == 1 ? g.kind2 : g.kind1) != fastops::kRow) {
      return false;
    }
    job.store_writeback = true;
  }
  npu_ew_run(job);
  if (ran != nullptr) *ran = job;
  if (sums) {
    // left in the NPU: a MEAN right after uses them there (graph_plan.h)
    gplan::SetRowSumsInNpu(out_index, rows, g.cols);
    if (job.sums_only) gplan::SetVirtual(out_index);
  }
  return true;
}

// Host co-simulation test hook (env NPU_FORCE_RESADD_FALLBACK): 1 = the
// fused FC + residual ADD gives up (the layer runs into the Y store first),
// 2 = the Y store path is not taken at all (the layer runs into its tensor).
inline int ForcedResAddFallback() {
#ifdef HOST_COSIM
  static int v = -1;
  if (v < 0) {
    const char* e = getenv("NPU_FORCE_RESADD_FALLBACK");
    v = e != nullptr ? atoi(e) : 0;
  }
  return v;
#else
  return 0;
#endif
}

// The FULLY_CONNECTED that produces one operand was deferred (graph_plan.h,
// SetYStoreDeferred) and the other operand is the residual, a full tensor:
// the NPU runs the layer with this ADD in its epilogue (npu_fc_run_resadd).
// False = nothing was done.
inline bool TryNpuFcResAdd(const fastops::MulOp&, const NpuFcJob&, bool, bool,
                           bool, const int8_t*, int8_t*, int, int, int, int,
                           int, bool, int = 0) {
  return false;
}
inline bool TryNpuFcResAdd(const fastops::AddLike& f, const NpuFcJob& fc,
                           bool x_in_store, bool input_in_ddr, bool fc_first,
                           const int8_t* res, int8_t* out, int rows, int cols,
                           int out_index, int mean_use, int res_index,
                           bool keep_candidate, int x_base = 0) {
  if (ForcedResAddFallback() != 0) return false;
  if (f.combine != fastops::kAdd || fc.rows != rows ||
      fc.out_depth != cols || !npu_fc_resadd_supported(fc, res, out)) {
    return false;
  }
  NpuStage add;
  add.multiplier = f.p.output_multiplier;
  add.shift = f.p.output_shift;
  add.output_offset = f.p.output_offset;
  add.activation_min = f.p.quantized_activation_min;
  add.activation_max = f.p.quantized_activation_max;
  add.off_a = 0;
  add.off_b = 0;
  if (!npu_stage_ok(add)) return false;
  const bool sums = mean_use != 0 && rows <= gplan::kMaxRowSums;
  const bool sums_only = sums && mean_use == 2;
  // rev 12: a LayerNorm reads the result next (MEAN from the row sums, then
  // the SQUARED_DIFFERENCE): it stays in the Y store, not written back here.
  const bool keep_y = NPU_REV >= 12 && sums && !sums_only && keep_candidate;
  NpuPromiseScope promises;
  if (input_in_ddr && !x_in_store) npu_promise_in_ddr(fc.input);
  // the residual is often the LayerNorm output the NPU still has (rev 11)
  const bool res_in_store = gplan::ResCopy(res_index, rows, cols);
  npu_fc_run_resadd(fc, x_in_store, res, fc_first ? f.t.t1 : f.t.t2,
                    fc_first ? f.t.t2 : f.t.t1_after, add, out,
                    sums_only || keep_y, res_in_store, x_base);
  if (!res_in_store) gplan::SetResCopy(res_index, rows, cols);  // just loaded
  if (sums) gplan::SetRowSumsInNpu(out_index, rows, cols);
  if (sums_only) gplan::SetVirtual(out_index);
  if (keep_y) {
    // in the Y store only: the SQUARED_DIFFERENCE of the LayerNorm that
    // follows has it written to memory (RunBinary below)
    gplan::SetVirtual(out_index);
    gplan::SetYStoreShared(out_index, rows, cols);
  }
  return true;
}

// The gathered ADD below (the embedding sum) for the rows that gather table
// row 0 ([PAD] in this model's vocabulary): with a constant other operand
// those rows do not depend on the input, so all of them are computed once at
// Prepare, with the node's own element function, and kept in DDR. An Invoke
// whose index list ends in a run of zeros loads them into the Y store instead
// of computing that run (which was one element per cycle). Used only when
// table, operand, shape and parameters are the ones the rows were made from.
struct GatheredPad {   // (no initializers: it must stay in .bss, 64 KB)
  bool valid;
  int out;
  const int8_t* table;
  const int8_t* other;
  const fastops::ScaleTables* tables;
  int32_t out_params[5];
  int rows, cols;
  bool gathered_first;
  int32_t sums[NPU_EW_MAX_ROWS];
  alignas(64) int8_t rows_data[NPU_EW_MAX_ROWS * NPU_EW_MAX_COLS];
};
inline GatheredPad& GatheredPadState() {
  static GatheredPad state;
  return state;
}
// Row sums of the kept rows for the tensor (all `*rows` of them), or nullptr.
inline const int32_t* GatheredPadSums(int out_tensor, int* rows) {
  const GatheredPad& s = GatheredPadState();
  if (!s.valid || s.out != out_tensor) return nullptr;
  *rows = s.rows;
  return s.sums;
}
// Prepare of an ADD: in1 / in2 / out are the node's tensors.
inline void PlanGatheredAdd(const TfLiteNode* node, const TfLiteTensor* in1,
                            const TfLiteTensor* in2, const TfLiteTensor* out,
                            const tflite::ArithmeticParams& p) {
#if NPU_ENABLE
  const int t1 = node->inputs->data[0], t2 = node->inputs->data[1];
  const int out_index = node->outputs->data[0];
  const int8_t* table = nullptr;
  int table_rows = 0, table_cols = 0;
  const bool g1 = gplan::GatherTableOf(t1, &table, &table_rows, &table_cols);
  const bool g2 = !g1 && gplan::GatherTableOf(t2, &table, &table_rows, &table_cols);
  if (!g1 && !g2) return;
  const TfLiteTensor* other = g1 ? in2 : in1;
  fastops::Geometry g;
  if (in1->type != kTfLiteInt8 || in2->type != kTfLiteInt8 ||
      out->type != kTfLiteInt8 || !tflite::IsConstantTensor(other) ||
      other->data.int8 == nullptr || table == nullptr || table_rows < 1 ||
      !Geometry(in1->dims, in2->dims, out->dims, &g) ||
      g.kind1 != fastops::kFull || g.kind2 != fastops::kFull ||
      g.cols != table_cols || g.rows < 2 || g.rows > NPU_EW_MAX_ROWS ||
      g.cols > NPU_EW_MAX_COLS || (g.cols & 3) != 0) {
    return;
  }
  fastops::ScaleTables scratch;
  const fastops::ScaleTables& tables = ScaleTablesFor(out_index, p, &scratch);
  if (&tables == &scratch) return;
  GatheredPad& s = GatheredPadState();
  s.valid = false;
  const fastops::AddLike f = {p, tables, fastops::kAdd};
  const int8_t* o = other->data.int8;
  for (int r = 0; r < g.rows; ++r) {
    int32_t sum = 0;
    for (int c = 0; c < g.cols; ++c) {
      const int8_t a = table[c], b = o[r * g.cols + c];
      const int8_t y = g1 ? f(a, b) : f(b, a);
      s.rows_data[r * g.cols + c] = y;
      sum += y;
    }
    s.sums[r] = sum;
  }
  npu_clean_range_force(s.rows_data, static_cast<size_t>(g.rows) * g.cols);
  s.out = out_index;
  s.table = table;
  s.other = o;
  s.tables = &tables;
  s.out_params[0] = p.output_multiplier;
  s.out_params[1] = p.output_shift;
  s.out_params[2] = p.output_offset;
  s.out_params[3] = p.quantized_activation_min;
  s.out_params[4] = p.quantized_activation_max;
  s.rows = g.rows;
  s.cols = g.cols;
  s.gathered_first = g1;
  s.valid = true;
#else
  (void)node, (void)in1, (void)in2, (void)out, (void)p;
#endif
}
#if NPU_ENABLE
inline bool GatheredPadFits(const fastops::AddLike& f, int out_index,
                            const int8_t* table, const int8_t* other, int rows,
                            int cols, bool gathered_first) {
  const GatheredPad& s = GatheredPadState();
  return s.valid && f.combine == fastops::kAdd && s.out == out_index &&
         s.table == table && s.other == other && s.rows == rows &&
         s.cols == cols && s.gathered_first == gathered_first &&
         s.tables == &f.t && s.out_params[0] == f.p.output_multiplier &&
         s.out_params[1] == f.p.output_shift &&
         s.out_params[2] == f.p.output_offset &&
         s.out_params[3] == f.p.quantized_activation_min &&
         s.out_params[4] == f.p.quantized_activation_max;
}
inline bool GatheredPadFits(const fastops::MulOp&, int, const int8_t*,
                            const int8_t*, int, int, bool) {
  return false;
}
inline int& ForcedNoGatheredPad() {   // host tests
  static int forced = 0;
  return forced;
}
#endif

// One operand is not in memory as a tensor: its rows are rows of a constant
// table (graph_plan.h, RowSource; what GATHER leaves for an ADD). The NPU does
// the operation row by row, reading each row from the table itself, so the
// gathered tensor is never built. The other operand is a full tensor or one
// value per column. False = nothing was done (the caller asks for the data,
// which copies the rows, and carries on as usual).
template <typename F>
inline bool TryNpuGathered(const fastops::Geometry& g, int rows, int t1, int t2,
                           const TfLiteEvalTensor* in1,
                           const TfLiteEvalTensor* in2, int8_t* out, const F& f,
                           int out_index, int mean_use,
                           bool keep_candidate = false) {
  const gplan::RowSource* s1 = gplan::RowSourceOf(t1);
  const gplan::RowSource* s2 = gplan::RowSourceOf(t2);
  if ((s1 == nullptr) == (s2 == nullptr)) return false;  // none, or both
  const gplan::RowSource* src = s1 != nullptr ? s1 : s2;
  const fastops::Kind gathered_kind = s1 != nullptr ? g.kind1 : g.kind2;
  const fastops::Kind other_kind = s1 != nullptr ? g.kind2 : g.kind1;
  if (gathered_kind != fastops::kFull || src->cols != g.cols ||
      src->count != g.rows || rows < 1 || rows > g.rows ||
      rows * g.cols < kNpuMinElements || mean_use == 2 ||
      (other_kind != fastops::kFull && other_kind != fastops::kCol)) {
    return false;
  }
  const size_t cols = static_cast<size_t>(g.cols);
  const int t_other = s1 != nullptr ? t2 : t1;
  const TfLiteEvalTensor* e_other = s1 != nullptr ? in2 : in1;
  const bool other_full = other_kind == fastops::kFull;
  const int8_t* other = other_full ? gplan::FullDataOf(t_other, e_other)
                                   : gplan::PrefixOf(t_other, e_other, cols);
  const int8_t* row0 = src->table + static_cast<size_t>(src->index[0]) * cols;
  NpuEwJob job;
  FillNpuJob(f, &job);
  job.in1 = s1 != nullptr ? row0 : other;
  job.kind1 = static_cast<int>(g.kind1);
  job.in2 = s1 != nullptr ? other : row0;
  job.kind2 = static_cast<int>(g.kind2);
  job.out = out;
  job.rows = 1;
  job.cols = g.cols;
  job.output_multiplier = f.p.output_multiplier;
  job.output_shift = f.p.output_shift;
  job.output_offset = f.p.output_offset;
  job.activation_min = f.p.quantized_activation_min;
  job.activation_max = f.p.quantized_activation_max;
  // (cols is a multiple of four, so every row is aligned when the first is)
  if (!npu_ew_supported(job) ||
      (reinterpret_cast<uintptr_t>(src->table) & 3u) != 0) {
    return false;
  }
  const bool sums = NPU_REV >= 2 && mean_use != 0 && rows <= gplan::kMaxRowSums;
  const bool keep_y = NPU_REV >= 16 && sums && rows <= NPU_EW_MAX_ROWS &&
                      keep_candidate && ForcedResAddFallback() != 2;
  job.sums_only = keep_y;
  int32_t* row_sums = gplan::RowSumBuffer();
  // The run of table row 0 at the end, when its rows are kept (see above) and
  // loading them is the cheaper way: rows live.. are not computed.
  int live = rows;
  if (keep_y && other_full && rows > 1 && ForcedNoGatheredPad() == 0 &&
      GatheredPadFits(f, out_index, src->table, other, rows, g.cols,
                      s1 != nullptr)) {
    int first = rows;
    while (first > 0 && src->index[first - 1] == 0) --first;
#if NPU_REV >= 25
    if (rows - first >= 2) live = first;
#else
    // a kept row costs nothing more; each computed row before it a second load
    if (rows - first >= 2 && (rows - first) * 4 > first) live = first;
#endif
  }
  const size_t other_read_bytes =
      cols * static_cast<size_t>((NPU_REV >= 25 && live < rows) ? live : rows);
  // The cache, once for everything the NPU will read and write. (The table
  // is model data: the CPU never writes it.)
  if (other_full && other_read_bytes > 0 &&
      !gplan::InDdrPrefix(t_other, other_read_bytes)) {
    npu_clean_range(other, other_read_bytes);
  }
  if (!keep_y) npu_prepare_output(out, cols * static_cast<size_t>(rows));
  NpuPromiseScope promises;
  if (other_full && other_read_bytes > 0 &&
      gplan::InDdrPrefix(t_other, other_read_bytes)) {
    npu_promise_in_ddr(other);
  }
  npu_promise_in_ddr(row0);
  if (keep_y && other_full && rows > 1) {
    cfu_op5(0, NPU_FC_EW_RBASE, 0);
    cfu_op5(0, NPU_FC_X_SKIP, 0);
    cfu_op5(0, NPU_FC_ROWS, rows);
    cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_YLOAD);
    cfu_op5(0, NPU_FC_FLAGS, 0);
    cfu_op5(0, NPU_FC_ACCUM, g.cols);
    if (live < rows) {
#if NPU_REV >= 25
      cfu_op5(0, NPU_FC_EW_RBASE, static_cast<uint32_t>(live));
      cfu_op5(0, NPU_FC_ROWS, rows - live);
      cfu_op5(0, NPU_FC_X_PTR,
              GatheredPadState().rows_data + static_cast<size_t>(live) * cols);
      cfu_op5(0, NPU_FC_X_BEATS,
              static_cast<uint32_t>(cols * static_cast<size_t>(rows - live)) / 4u);
      npu_go(1);
      cfu_op5(0, NPU_FC_EW_RBASE, 0);
      if (live > 0) {
        cfu_op5(0, NPU_FC_ROWS, live);
        cfu_op5(0, NPU_FC_X_PTR, other);
        cfu_op5(0, NPU_FC_X_BEATS,
                static_cast<uint32_t>(cols * static_cast<size_t>(live)) / 4u);
        npu_go(1);
      }
#else
      // every row from the kept results, then the other operand's rows over
      // the ones still to be computed
      cfu_op5(0, NPU_FC_X_PTR, GatheredPadState().rows_data);
      cfu_op5(0, NPU_FC_X_BEATS,
              static_cast<uint32_t>(cols * static_cast<size_t>(rows)) / 4u);
      npu_go(1);
      if (live > 0) {
        cfu_op5(0, NPU_FC_ROWS, live);
        cfu_op5(0, NPU_FC_X_PTR, other);
        cfu_op5(0, NPU_FC_X_BEATS,
                static_cast<uint32_t>(cols * static_cast<size_t>(live)) / 4u);
        npu_go(1);
      }
#endif
      gplan::SetResCopy(-1, 0, 0);   // the residual store holds a mix now
    } else {
      cfu_op5(0, NPU_FC_X_PTR, other);
      cfu_op5(0, NPU_FC_X_BEATS,
              static_cast<uint32_t>(cols * static_cast<size_t>(rows)) / 4u);
      npu_go(1);
      gplan::SetResCopy(t_other, rows, g.cols);
    }
    job.store_operand = s1 != nullptr ? 2 : 1;

#if NPU_REV >= 24
    if (live > 0 && job.op == NPU_OP_ADD && (g.cols & 3) == 0 &&
        live <= 256 && NPU_VEC_FROM_DDR) {
      alignas(32) static uint32_t gather_ptrs[NPU_EW_MAX_ROWS];
      for (int r = 0; r < live; ++r) {
        gather_ptrs[r] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(
            src->table + static_cast<size_t>(src->index[r]) * cols));
      }
      if (npu_can_read(gather_ptrs, static_cast<size_t>(live) * sizeof(uint32_t))) {
        npu_clear_promises();
        npu_vec_load_words(NPU_VEC_TAB3, gather_ptrs, live);
        job.rows = live;
        job.in1 = nullptr;
        job.in2 = nullptr;
        job.kind1 = 1;
        job.kind2 = 1;
        job.out = out;
        job.gather_tab3 = true;
        cfu_op5(0, NPU_FC_EW_RBASE, 0);
        npu_ew_run(job);
        cfu_op5(0, NPU_FC_FLAGS, 0);
        cfu_op5(0, NPU_FC_EW_RBASE, 0);
        live = -live;  // mark completed via hardware gather stream
      }
    }
    if (live < 0) {
      live = -live;
    } else
#endif
    {
    int cur_rows = 0;
    bool cur_col = false;
    for (int r = 0; r < live;) {
      int run = 1;
      while (r + run < live && src->index[r + run] == src->index[r]) ++run;
      const int8_t* row =
          src->table + static_cast<size_t>(src->index[r]) * cols;
      const bool want_col = run > 1;
      if (r == 0) {
        job.rows = run;
        job.in1 = s1 != nullptr ? row : other;
        job.in2 = s1 != nullptr ? other : row;
        job.kind1 = s1 != nullptr ? (want_col ? 3 : 1) : 1;
        job.kind2 = s1 != nullptr ? 1 : (want_col ? 3 : 1);
        job.out = out;
        cfu_op5(0, NPU_FC_EW_RBASE, 0);
        npu_ew_run(job);
        cur_rows = run;
        cur_col = want_col;
        if (run < live) {
          cfu_op5(0, NPU_FC_FLAGS,
                  NPU_FLAG_KEEP_Y |
                      ((NPU_REV >= 24 && job.op == NPU_OP_ADD &&
                        (g.cols & 3) == 0)
                           ? NPU_FLAG_TWO
                           : 0u));
          cfu_op5(0, NPU_FC_W_BEATS, static_cast<uint32_t>(cols / 4u));
        }
      } else {
        if (want_col) {
          npu_clear_promises();
          npu_promise_in_ddr(row);
          npu_vec_load_bytes(NPU_VEC_COL, row, g.cols);
        }
        cfu_op5(0, NPU_FC_EW_RBASE, static_cast<uint32_t>(r));
        if (run != cur_rows) {
          cfu_op5(0, NPU_FC_ROWS, static_cast<uint32_t>(run));
          cur_rows = run;
        }
        if (want_col != cur_col) {
          cfu_op5(0, s1 != nullptr ? NPU_FC_SEL_A : NPU_FC_SEL_B,
                  want_col ? NPU_SRC_COL : NPU_SRC_STREAM);
          cur_col = want_col;
        }
        if (!want_col) cfu_op5(0, NPU_FC_W_PTR, row);
        npu_go(0);
      }
      r += run;
    }
    cfu_op5(0, NPU_FC_FLAGS, 0);
    cfu_op5(0, NPU_FC_EW_RBASE, 0);
    }
  } else {
    for (int r = 0; r < rows; ++r) {
      const int8_t* row =
          src->table + static_cast<size_t>(src->index[r]) * cols;
      const int8_t* other_row =
          other_full ? other + static_cast<size_t>(r) * cols : other;
      job.in1 = s1 != nullptr ? row : other_row;
      job.in2 = s1 != nullptr ? other_row : row;
      job.out = out + static_cast<size_t>(r) * cols;
      if (r == 0) {
        if (keep_y) cfu_op5(0, NPU_FC_EW_RBASE, 0);
        npu_ew_run(job);
        if (keep_y && rows > 1) cfu_op5(0, NPU_FC_FLAGS, NPU_FLAG_KEEP_Y);
      } else {
        if (keep_y) cfu_op5(0, NPU_FC_EW_RBASE, (uint32_t)r);
        npu_ew_rerun(job);
      }
      if (sums && !keep_y) npu_read_rowsums(1, row_sums + r);
    }
    if (keep_y) {
      if (rows > 1) cfu_op5(0, NPU_FC_FLAGS, 0);
      cfu_op5(0, NPU_FC_EW_RBASE, 0);
    }
  }
  if (keep_y) {
    gplan::SetRowSumsInNpu(out_index, rows, g.cols);
    if (live < rows) {
      gplan::SetRowSumsKept(out_index, live, GatheredPadState().sums);
    }
    gplan::SetVirtual(out_index);
    gplan::SetYStoreShared(out_index, rows, g.cols);
  } else if (sums) {
    gplan::SetRowSums(out_index, rows, g.cols);
  }
  return true;
}
#endif  // NPU_ENABLE

// Eval: must take exactly the same decision as DeclareBinary().
template <typename F>
inline bool RunBinary(TfLiteContext* context, const TfLiteNode* node,
                      const TfLiteEvalTensor* in1, const TfLiteEvalTensor* in2,
                      TfLiteEvalTensor* out, const F& f) {
  fastops::Geometry g;
  if (!BinarySupported(in1, in2, out, &g)) return false;
  const int rows =
      fastops::RowsForPrefix(g, gplan::NeededPrefix(context, node));
  const int out_index = node->outputs->data[0];
  gplan::ResetForm(out_index);
  gplan::ClearRowSums(out_index);
  const int t1 = node->inputs->data[0], t2 = node->inputs->data[1];
  const bool uniform1 = gplan::Period(t1) == 1;
  const bool uniform2 = gplan::Period(t2) == 1;
  // A full operand whose rows are all the same row is a per-column operand.
  const uint32_t cols = static_cast<uint32_t>(g.cols);
  if (g.kind1 == fastops::kFull && g.rows > 1 && cols > 1 &&
      gplan::Period(t1) == cols) {
    g.kind1 = fastops::kCol;
  }
  if (g.kind2 == fastops::kFull && g.rows > 1 && cols > 1 &&
      gplan::Period(t2) == cols) {
    g.kind2 = fastops::kCol;
  }
#if NPU_ENABLE
  // An operand that is rows of a constant table (GATHER): read in place.
  if (!uniform1 && !uniform2 &&
      (gplan::RowSourceOf(t1) != nullptr || gplan::RowSourceOf(t2) != nullptr) &&
      TryNpuGathered(g, rows, t1, t2, in1, in2, out->data.int8, f, out_index,
                     gplan::MeanUse(context, out_index),
                     gplan::YStoreKeepCandidate(context, out_index))) {
    if (!gplan::IsVirtual(out_index)) {
      if (rows == g.rows) {
        gplan::SetInDdr(out_index);
      } else {
        gplan::SetInDdrPrefix(out_index, static_cast<uint32_t>(rows) * cols);
      }
    }
    return true;
  }
#endif
#if NPU_ENABLE
  // An operand a FULLY_CONNECTED left in the NPU (graph_plan.h, Y store):
  // read it there. (Should the NPU not take this job after all, the operand
  // is written out by the calls below and everything goes on as usual.)
  {
    const int ys = gplan::YStoreTensor();
    const bool s1 = ys >= 0 && t1 == ys, s2 = ys >= 0 && t2 == ys;
    int ys_rows = 0, ys_cols = 0;
    gplan::YStoreShape(&ys_rows, &ys_cols);
    if (s1 != s2 && !uniform1 && !uniform2 && ForcedResAddFallback() != 2 &&
        (s1 ? g.kind1 : g.kind2) == fastops::kFull && ys_cols == g.cols &&
        ys_rows == rows && rows <= g.rows) {
      const int t_other = s1 ? t2 : t1;
      const TfLiteEvalTensor* e_other = s1 ? in2 : in1;
      const fastops::Kind other_kind = s1 ? g.kind2 : g.kind1;
      const size_t other_bytes =
          other_kind == fastops::kCol
              ? cols
              : (other_kind == fastops::kRow
                     ? static_cast<size_t>(rows)
                     : static_cast<size_t>(rows) * cols);
      const int8_t* other = gplan::PrefixOf(t_other, e_other, other_bytes);
      // The layer has not run yet (deferred): with the residual in memory,
      // run it with this ADD in its epilogue. Otherwise it runs now, into
      // the Y store, and the ADD reads it there as before.
      bool x_in_store = false, input_in_ddr = false;
      int x_base = 0;
      const NpuFcJob* fc =
          gplan::YStoreTensor() == ys
              ? gplan::YStoreDeferred(&x_in_store, &input_in_ddr, &x_base)
              : nullptr;
      if (fc != nullptr && other_kind == fastops::kFull && rows <= g.rows) {
        NpuPromiseScope promises;
        if (gplan::InDdrPrefix(t_other, other_bytes)) npu_promise_in_ddr(other);
        if (TryNpuFcResAdd(f, *fc, x_in_store, input_in_ddr, s1, other,
                           out->data.int8, rows, g.cols, out_index,
                           gplan::MeanUse(context, out_index), t_other,
                           gplan::YStoreKeepCandidate(context, out_index),
                           x_base)) {
          // (with keep_y the result is the Y store tensor now: ys is gone)
          if (gplan::YStoreTensor() == ys) gplan::ConsumeYStore(ys);
          if (!gplan::IsVirtual(out_index)) {
            if (rows == g.rows) {
              gplan::SetInDdr(out_index);
            } else {
              gplan::SetInDdrPrefix(out_index,
                                    static_cast<uint32_t>(rows) * cols);
            }
          }
          return true;
        }
      }
      if (fc != nullptr) gplan::RunYStoreDeferred();
      NpuPromiseScope promises;
      if (gplan::InDdrPrefix(t_other, other_bytes)) {
        npu_promise_in_ddr(other);
      }
      if (gplan::YStoreTensor() == ys && gplan::YStoreShared()) {
        // rev 12: the tensor has other readers. A SQUARED_DIFFERENCE that
        // only feeds a MEAN reads it in the store while the NPU writes it to
        // its own memory; anything else falls through, and the calls below
        // have it written out first.
        const TfLiteEvalTensor* e_store = s1 ? in1 : in2;
        NpuEwJob ran;
        if (TryNpuBinary(g, rows, s1 ? nullptr : other, s1 ? other : nullptr,
                         e_store->data.int8, f, out_index,
                         gplan::MeanUse(context, out_index), s1 ? 1 : 2,
                         /*store_writeback=*/true, &ran)) {
          gplan::YStoreWritten(ys);
          // (the LayerNorm group, fast_node.h: what this node did)
          fastnode::GroupSq(ys, t_other, out_index, ran);
          return true;
        }
      } else
      // (the other operand went through PrefixOf / FullDataOf: never ys)
      if (gplan::YStoreTensor() == ys &&
          TryNpuBinary(g, rows, s1 ? nullptr : other, s1 ? other : nullptr,
                       out->data.int8, f, out_index,
                       gplan::MeanUse(context, out_index), s1 ? 1 : 2)) {
        gplan::ConsumeYStore(ys);
        if (!gplan::IsVirtual(out_index)) {
          if (rows == g.rows) {
            gplan::SetInDdr(out_index);
          } else {
            gplan::SetInDdrPrefix(out_index,
                                  static_cast<uint32_t>(rows) * cols);
          }
        }
        return true;
      }
    }
  }
#endif
  // The inputs may be compact or aliased (graph_plan.h, forms): take what
  // this operand kind reads, and make sure it is there.
  const size_t b1 =
      uniform1 ? 1
               : (g.kind1 == fastops::kCol
                      ? cols
                      : (g.kind1 == fastops::kRow
                             ? static_cast<size_t>(rows)
                             : static_cast<size_t>(rows) * cols));
  const size_t b2 =
      uniform2 ? 1
               : (g.kind2 == fastops::kCol
                      ? cols
                      : (g.kind2 == fastops::kRow
                             ? static_cast<size_t>(rows)
                             : static_cast<size_t>(rows) * cols));
  const int8_t* d1 = gplan::PrefixOf(t1, in1, b1);
  const int8_t* d2 = gplan::PrefixOf(t2, in2, b2);
#if NPU_ENABLE
  if (!uniform1 && !uniform2) {
    // Operands the NPU wrote itself need no write-back walk; a result the
    // NPU writes in full is in DDR for its own readers.
    NpuPromiseScope promises;
    if (gplan::InDdrPrefix(t1, b1)) npu_promise_in_ddr(d1);
    if (gplan::InDdrPrefix(t2, b2)) npu_promise_in_ddr(d2);
    if (TryNpuBinary(g, rows, d1, d2, out->data.int8, f, out_index,
                     gplan::MeanUse(context, out_index))) {
      if (!gplan::IsVirtual(out_index)) {
        if (rows == g.rows) {
          gplan::SetInDdr(out_index);
        } else {
          gplan::SetInDdrPrefix(out_index, static_cast<uint32_t>(rows) * cols);
        }
      }
      return true;
    }
  }
#endif
  // One operand is a single value: one table lookup per element.
  const fastops::Kind k1 = uniform1 ? fastops::kScalar : g.kind1;
  const fastops::Kind k2 = uniform2 ? fastops::kScalar : g.kind2;
  if ((k1 == fastops::kFull && k2 == fastops::kScalar) ||
      (k1 == fastops::kScalar && k2 == fastops::kFull)) {
    const bool second = k2 == fastops::kScalar;
    int8_t scratch_lut[256];
    const int8_t* lut = ScalarLutFor(out_index, f, second ? d2[0] : d1[0],
                                     second, scratch_lut);
    const int8_t* in = second ? d1 : d2;
    int8_t* o = out->data.int8;
    const int n = rows * g.cols;
    for (int i = 0; i < n; ++i) o[i] = lut[static_cast<uint8_t>(in[i])];
#if GRAPH_OPT_ENABLE
    // ADD: the same again next time, unless something below changes
    // (a LUT of the pool, both inputs plain tensors read in place).
    const int t_var = second ? t1 : t2, t_scalar = second ? t2 : t1;
    const int8_t* d_scalar = second ? d2 : d1;
    if (IsAdd(f) && lut != scratch_lut && gplan::PlainTensor(t_var) &&
        gplan::PlainTensor(t_scalar) &&
        in == (second ? in1 : in2)->data.int8 &&
        d_scalar == (second ? in2 : in1)->data.int8) {
      fastnode::RecordScalarLut(out_index, t_var, second ? in1 : in2,
                                t_scalar, second ? in2 : in1, out, n, lut);
    }
#endif
    return true;
  }
  fastops::Run(g, rows, d1, uniform1, d2, uniform2, out->data.int8, f);
  return true;
}

#if FAST_OPS_SELFCHECK
// Host only: compare f against the reference kernel for all 65536 pairs,
// once per node. `reference(a, b, out, n)` must run the real kernel code.
template <typename F, typename Ref>
inline void SelfCheck(const char* name, int out_index, const F& f,
                      const Ref& reference) {
  static uint8_t done[4096];
  if (out_index < 0 || out_index >= 4096 || done[out_index]) return;
  done[out_index] = 1;
  static int8_t a[65536], b[65536], want[65536];
  for (int i = 0; i < 65536; ++i) {
    a[i] = static_cast<int8_t>(i >> 8);
    b[i] = static_cast<int8_t>(i & 255);
  }
  reference(a, b, want, 65536);
  for (int i = 0; i < 65536; ++i) {
    const int8_t got = f(a[i], b[i]);
    if (got != want[i]) {
      fprintf(stderr,
              "[selfcheck] %s tensor %d MISMATCH x=%d y=%d want=%d got=%d\n",
              name, out_index, a[i], b[i], want[i], got);
      abort();
    }
  }
  fprintf(stderr, "[selfcheck] %s tensor %d: 65536 pairs ok\n", name,
          out_index);
}
#endif  // FAST_OPS_SELFCHECK

}  // namespace fastkernel

#endif  // PLATFORM_SW_PROJECT_FAST_KERNEL_H_
