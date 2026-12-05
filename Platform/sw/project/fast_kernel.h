#ifndef PLATFORM_SW_PROJECT_FAST_KERNEL_H_
#define PLATFORM_SW_PROJECT_FAST_KERNEL_H_

// Glue between the TFLM micro kernels, fast_ops.h and graph_plan.h.
// Only used when GRAPH_OPT_ENABLE is 1.

#include "fast_ops.h"
#include "graph_plan.h"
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

// Eval: must take exactly the same decision as DeclareBinary().
template <typename F>
inline bool RunBinary(TfLiteContext* context, const TfLiteNode* node,
                      const TfLiteEvalTensor* in1, const TfLiteEvalTensor* in2,
                      TfLiteEvalTensor* out, const F& f) {
  fastops::Geometry g;
  if (!BinarySupported(in1, in2, out, &g)) return false;
  const int rows =
      fastops::RowsForPrefix(g, gplan::NeededPrefix(context, node));
  fastops::Run(g, rows, in1->data.int8,
               gplan::Period(node->inputs->data[0]) == 1, in2->data.int8,
               gplan::Period(node->inputs->data[1]) == 1, out->data.int8, f);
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
