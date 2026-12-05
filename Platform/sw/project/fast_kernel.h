#ifndef PLATFORM_SW_PROJECT_FAST_KERNEL_H_
#define PLATFORM_SW_PROJECT_FAST_KERNEL_H_

// Glue between the TFLM micro kernels, fast_ops.h and graph_plan.h.
// Only used when GRAPH_OPT_ENABLE is 1.

#include "fast_ops.h"
#include "graph_plan.h"
#include "npu_api.h"
#include "tensorflow/lite/c/common.h"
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

#if NPU_ENABLE
// Element-wise work below this many elements is not worth the fixed cost of
// setting the NPU up (tables, cache handling).
const int kNpuMinElements = 4096;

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
template <typename F>
inline bool TryNpuBinary(const fastops::Geometry& g, int rows,
                         const int8_t* in1, const int8_t* in2, int8_t* out,
                         const F& f) {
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
  if (g.kind1 == fastops::kScalar || g.kind2 == fastops::kScalar ||
      !npu_ew_supported(job)) {
    return false;
  }
  npu_ew_run(job);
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
  const bool uniform1 = gplan::Period(node->inputs->data[0]) == 1;
  const bool uniform2 = gplan::Period(node->inputs->data[1]) == 1;
#if NPU_ENABLE
  if (!uniform1 && !uniform2 &&
      TryNpuBinary(g, rows, in1->data.int8, in2->data.int8, out->data.int8,
                   f)) {
    return true;
  }
#endif
  fastops::Run(g, rows, in1->data.int8, uniform1, in2->data.int8, uniform2,
               out->data.int8, f);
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
