/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <string.h>

#include <limits>
#if defined(FAST_OPS_SELFCHECK) && FAST_OPS_SELFCHECK
#include <stdio.h>
#include <stdlib.h>
#endif

#include "fast_node.h"
#include "graph_plan.h"
#include "npu_api.h"
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mean.h"
#include "tensorflow/lite/kernels/internal/reference/reduce.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_utils.h"

namespace tflite {

const int kMaxNumberOfAxis = 5;
const int kMaxNumberOfReducedAxis = 2;

TfLiteStatus PrepareSimple(TfLiteContext* context, TfLiteNode* node,
                           int32_t* multiplier, int* shift) {
  MicroContext* micro_context = GetMicroContext(context);

  // Inputs Tensor (dtype depends on quantization):
  // [0] = Input
  // [1] = Axis
  TfLiteTensor* input = micro_context->AllocateTempInputTensor(node, 0);

  // Outputs Tensor (dtype depends on quantization):
  // [0] = Output

  // Validate number of inputs and outputs
  TF_LITE_ENSURE_EQ(context, node->inputs->size, 2);
  TF_LITE_ENSURE_EQ(context, node->outputs->size, 1);

  // Validate axis type
  TfLiteTensor* axis = micro_context->AllocateTempInputTensor(node, 1);
  TF_LITE_ENSURE(context, axis != nullptr);
  TF_LITE_ENSURE_TYPES_EQ(context, axis->type, kTfLiteInt32);

  if (input->type == kTfLiteInt8) {
    TfLiteTensor* output = micro_context->AllocateTempOutputTensor(node, 0);
    const double real_multiplier = static_cast<double>(input->params.scale) /
                                   static_cast<double>(output->params.scale);
    QuantizeMultiplier(real_multiplier, multiplier, shift);
    micro_context->DeallocateTempTfLiteTensor(output);
  }
  micro_context->DeallocateTempTfLiteTensor(axis);
  micro_context->DeallocateTempTfLiteTensor(input);
  return kTfLiteOk;
}

TfLiteStatus PrepareMaxHelper(TfLiteContext* context, TfLiteNode* node,
                              OpDataReduce* op_data) {
  TF_LITE_ENSURE_OK(context, PrepareSimple(context, node, &op_data->multiplier,
                                           &op_data->shift));

  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* input = micro_context->AllocateTempInputTensor(node, 0);
  TfLiteTensor* output = micro_context->AllocateTempOutputTensor(node, 0);
  TfLiteTensor* axis = micro_context->AllocateTempInputTensor(node, 1);

  op_data->input_scale = input->params.scale;
  op_data->output_scale = output->params.scale;
  op_data->num_output_elements = NumElements(output);

  context->RequestScratchBufferInArena(context, sizeof(int) * input->dims->size,
                                       &op_data->temp_buffer_idx);
  context->RequestScratchBufferInArena(
      context, sizeof(int) * static_cast<int>(ElementCount(*axis->dims)),
      &op_data->resolved_axis_idx);

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(output);
  micro_context->DeallocateTempTfLiteTensor(axis);
  return kTfLiteOk;
}

#if GRAPH_OPT_ENABLE
namespace {
// int8 reduction over the last axis only: every output is one input row.
// Used by both Prepare (declaration) and Eval (fast path) so they agree.
bool ReducesLastAxis(TfLiteType in_type, TfLiteType out_type,
                     TfLiteType axis_type, const TfLiteIntArray* in_dims,
                     const int* axis_data, int num_axis,
                     const TfLiteIntArray* out_dims, int* rows, int* cols) {
  if (in_type != kTfLiteInt8 || out_type != kTfLiteInt8 ||
      axis_type != kTfLiteInt32 || num_axis != 1 || in_dims->size < 1) {
    return false;
  }
  int axis = axis_data[0];
  if (axis < 0) axis += in_dims->size;
  if (axis != in_dims->size - 1) return false;
  const int c = in_dims->data[in_dims->size - 1];
  if (c <= 0) return false;
  int total = 1;
  for (int i = 0; i < in_dims->size; ++i) total *= in_dims->data[i];
  int out_total = 1;
  for (int i = 0; i < out_dims->size; ++i) out_total *= out_dims->data[i];
  if (total <= 0 || out_total != total / c) return false;
  *rows = total / c;
  *cols = c;
  return true;
}

// The float finish of a quantized mean over `n` int8 values: exactly the
// expressions of reference_ops::QuantizedMeanOrSum.
inline int8_t MeanFinish(int32_t sum, size_t n, float scale, float bias,
                         int32_t output_zero_point) {
  float float_mean = static_cast<float>(sum) / static_cast<float>(n);
  float result =
      TfLiteMin(TfLiteRound(float_mean * scale + bias) + output_zero_point,
                static_cast<float>(std::numeric_limits<int8_t>::max()));
  result =
      TfLiteMax(result, static_cast<float>(std::numeric_limits<int8_t>::min()));
  return static_cast<int8_t>(result);
}

// MeanFinish() is a non-decreasing function of the row sum (every float
// operation in it is monotonic in its one varying operand, the scale being
// positive), so it is a staircase with at most 255 steps over the possible
// sums [-128 n, 127 n]. The steps are located at Prepare by calling
// MeanFinish() itself; Eval then finds the step by comparing integers.
//   threshold[i] = smallest sum with MeanFinish(sum) >= -127 + i
// The parameters are kept as bit patterns: a table is only ever used with
// exactly the values it was built from.
const int kMeanBuckets = 1024;
struct MeanTable {
  int tensor;
  int32_t cols;
  int32_t input_zp;
  int32_t output_zp;
  uint32_t input_scale_bits;
  uint32_t output_scale_bits;
  int32_t first_sum;   // the smallest threshold (INT32_MAX when there is none)
  int32_t last_sum;    // the largest threshold that a sum can reach
  int32_t steps_all;   // number of thresholds up to last_sum
  int32_t shift;       // bucket of a sum: (sum - first_sum) >> shift
  int32_t threshold[255];
  // first[b] = number of thresholds below the first sum of bucket b, so the
  // answer for any sum of bucket b lies in [first[b], first[b + 1]].
  uint8_t first[kMeanBuckets + 1];
  // threshold[] has been written back to DDR since it was built (the NPU
  // reads it there, npu_mean_run); the CPU never writes it again.
  bool in_ddr;
  // EvalMeanHelper 走過「NPU 收尾」那條路之後記下的列數與輸出位置
  // （fast_rows 0 = 還沒有紀錄），下次由 MeanFast 直接重做。
  int fast_rows;
  int8_t* fast_out;
  const TfLiteNode* plan_node;
  const TfLiteEvalTensor* plan_out;
  int total_rows;
};

inline uint32_t FloatBits(float f) {
  uint32_t u;
  memcpy(&u, &f, sizeof(u));
  return u;
}

// Number of steps at or below `sum`, i.e. MeanFinish(sum) + 128: the number
// of thresholds <= sum, looked for among threshold[lo..hi). The thresholds
// never decrease (several can be equal when the output moves more than one
// step per unit of the sum, and the ones past the top of the range are
// INT32_MAX), so a binary search finds it whatever the spacing.
inline int MeanStepsBetween(const MeanTable* t, int32_t sum, int lo, int hi) {
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (t->threshold[mid] <= sum) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}
// The same for any sum. Searching all 255 thresholds takes eight unpredictable
// comparisons per row, so the sums between the first and the last threshold
// are cut into at most kMeanBuckets equal buckets and first[] says where the
// thresholds of each bucket start. Only that stretch: the output of these
// MEANs moves a step every few units of the sum, so all the thresholds sit
// within about a thousand consecutive sums out of 130,000 (buckets over the
// whole range left 5 to 7 comparisons per row). With one sum per bucket
// (shift 0) first[b + 1] is the answer and the loop does not run.
inline int MeanSteps(const MeanTable* t, int32_t sum) {
  if (sum < t->first_sum) return 0;
  if (sum > t->last_sum) return t->steps_all;
  const uint32_t b = static_cast<uint32_t>(sum - t->first_sum) >> t->shift;
  return MeanStepsBetween(t, sum, t->first[b], t->first[b + 1]);
}
const int kMeanPool = 64;
const int kMeanMaxTensors = 1024;
MeanTable mean_pool[kMeanPool];
int16_t mean_slot_plus1[kMeanMaxTensors];
int mean_used = 0;

const MeanTable* FindMeanTable(int out_tensor, const OpDataReduce* op,
                               int cols) {
  if (out_tensor < 0 || out_tensor >= kMeanMaxTensors ||
      mean_slot_plus1[out_tensor] == 0) {
    return nullptr;
  }
  const MeanTable* t = &mean_pool[mean_slot_plus1[out_tensor] - 1];
  if (t->tensor != out_tensor || t->cols != cols ||
      t->input_zp != op->input_zp || t->output_zp != op->output_zp ||
      t->input_scale_bits != FloatBits(op->input_scale) ||
      t->output_scale_bits != FloatBits(op->output_scale)) {
    return nullptr;
  }
  return t;
}

#if NPU_ENABLE
// EvalMeanHelper 一開始：這個 MEAN 上次走了 NPU 收尾的路，而輸入的列總和
// 這次也還在 NPU（同樣的列數）時，照紀錄再做一次。表格只在 Prepare 重建
// （會清掉紀錄），列數、輸出位置、npu_mean_supported 的結果都不會變。
bool MeanFast(TfLiteContext* context, const TfLiteNode* node) {
  const int out_tensor = node->outputs->data[0];
  if (out_tensor < 0 || out_tensor >= kMeanMaxTensors ||
      mean_slot_plus1[out_tensor] == 0) {
    return false;
  }
  MeanTable* t = &mean_pool[mean_slot_plus1[out_tensor] - 1];
  if (t->fast_rows == 0 && t->plan_out != nullptr && t->plan_node == node &&
      t->tensor == out_tensor) {
    int r = t->total_rows;
    const uint32_t prefix = gplan::NeededPrefix(context, node);
    if (prefix != 0 && prefix < static_cast<uint32_t>(r)) {
      r = static_cast<int>(prefix);
    }
    if (npu_mean_supported(r, t->threshold, t->plan_out->data.int8)) {
      t->fast_rows = r;
      t->fast_out = t->plan_out->data.int8;
    } else {
      t->plan_out = nullptr;
    }
  }
  if (t->fast_rows == 0 || t->tensor != out_tensor ||
      !gplan::RowSumsInNpu(node->inputs->data[0], t->fast_rows, t->cols)) {
    return false;
  }
  NpuPromiseScope promises;
  npu_promise_in_ddr(t->threshold);
  npu_mean_run(t->threshold, t->fast_rows, t->fast_out);
  gplan::SetPeriod(out_tensor, 0);
  fastnode::GroupMean(context, node->inputs->data[0], out_tensor, t->threshold,
                      t->fast_rows, t->cols, t->fast_out);
  return true;
}
#endif

void BuildMeanTable(int out_tensor, const OpDataReduce* op, int cols) {
  if (out_tensor < 0 || out_tensor >= kMeanMaxTensors || cols <= 0 ||
      cols > 65536) {
    return;
  }
  const float scale = op->input_scale / op->output_scale;
  if (!(scale > 0.0f)) return;
  const float bias = -op->input_zp * scale;
  if (mean_slot_plus1[out_tensor] == 0) {
    if (mean_used >= kMeanPool) return;
    mean_slot_plus1[out_tensor] = static_cast<int16_t>(++mean_used);
  }
  MeanTable* t = &mean_pool[mean_slot_plus1[out_tensor] - 1];
  t->tensor = -1;  // not usable until complete
  t->fast_rows = 0;
  t->plan_node = nullptr;
  t->plan_out = nullptr;
  t->total_rows = 0;
  const size_t n = static_cast<size_t>(cols);
  const int32_t lo = -128 * cols, hi = 127 * cols;
  const int32_t out_zp = op->output_zp;
  const int top = MeanFinish(hi, n, scale, bias, out_zp);
  int32_t s = lo;       // the previous threshold
  int32_t width = 0;    // distance between the last two thresholds
  for (int i = 0; i < 255; ++i) {
    const int v = -127 + i;
    if (v > top) {
      t->threshold[i] = std::numeric_limits<int32_t>::max();
      continue;
    }
    if (MeanFinish(s, n, scale, bias, out_zp) >= v) {
      t->threshold[i] = s;
      continue;
    }
    // a: finish(a) < v.   b: finish(b) >= v.   The steps are evenly spaced,
    // so first try to land just below the next one.
    int32_t a = s;
    if (width > 1 && s + width - 1 < hi &&
        MeanFinish(s + width - 1, n, scale, bias, out_zp) < v) {
      a = s + width - 1;
    }
    int32_t b = hi;
    for (int32_t step = 1;; step *= 2) {
      if (step >= hi - a) break;  // b stays hi (finish(hi) = top >= v)
      if (MeanFinish(a + step, n, scale, bias, out_zp) >= v) {
        b = a + step;
        break;
      }
      a += step;
    }
    while (b - a > 1) {
      const int32_t mid = a + (b - a) / 2;
      if (MeanFinish(mid, n, scale, bias, out_zp) >= v) {
        b = mid;
      } else {
        a = mid;
      }
    }
    t->threshold[i] = b;
    width = b - s;
    s = b;
  }
  // Buckets over [first threshold, last threshold a sum can reach]: the
  // smallest shift that leaves at most kMeanBuckets of them.
  t->steps_all = MeanStepsBetween(t, hi, 0, 255);
  t->shift = 0;
  if (t->steps_all == 0) {
    t->first_sum = std::numeric_limits<int32_t>::max();  // every sum: 0 steps
    t->last_sum = std::numeric_limits<int32_t>::max();
    memset(t->first, 0, sizeof(t->first));
  } else {
    t->first_sum = t->threshold[0];
    t->last_sum = t->threshold[t->steps_all - 1];
    while ((static_cast<uint32_t>(t->last_sum - t->first_sum) >> t->shift) >=
           kMeanBuckets) {
      ++t->shift;
    }
    for (int b = 0; b <= kMeanBuckets; ++b) {
      // thresholds below the first sum of bucket b = thresholds <= that - 1
      const int32_t before =
          t->first_sum +
          static_cast<int32_t>(static_cast<uint32_t>(b) << t->shift) - 1;
      t->first[b] = static_cast<uint8_t>(MeanStepsBetween(t, before, 0, 255));
    }
  }
#if FAST_OPS_SELFCHECK
  // Host only: every possible sum against the float expression.
  for (int32_t sum = lo; sum <= hi; ++sum) {
    const int count = MeanSteps(t, sum);
    if (static_cast<int8_t>(count - 128) !=
        MeanFinish(sum, n, scale, bias, out_zp)) {
      fprintf(stderr, "[selfcheck] MEAN tensor %d MISMATCH at sum %d\n",
              out_tensor, static_cast<int>(sum));
      abort();
    }
  }
  fprintf(stderr, "[selfcheck] MEAN tensor %d: %d sums ok\n", out_tensor,
          static_cast<int>(hi - lo + 1));
#endif
  t->cols = cols;
  t->input_zp = op->input_zp;
  t->output_zp = op->output_zp;
  t->input_scale_bits = FloatBits(op->input_scale);
  t->output_scale_bits = FloatBits(op->output_scale);
  t->in_ddr = false;
#if NPU_ENABLE
  npu_clean_range(t->threshold, sizeof(t->threshold));
  t->in_ddr = true;
#endif
  t->tensor = out_tensor;
}
}  // namespace
#endif  // GRAPH_OPT_ENABLE

TfLiteStatus PrepareMeanOrSumHelper(TfLiteContext* context, TfLiteNode* node,
                                    OpDataReduce* op_data) {
  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* input = micro_context->AllocateTempInputTensor(node, 0);
  TfLiteTensor* output = micro_context->AllocateTempOutputTensor(node, 0);
  TfLiteTensor* axis = micro_context->AllocateTempInputTensor(node, 1);
  if (input->type == kTfLiteInt8 || input->type == kTfLiteInt16) {
    const double real_multiplier = static_cast<double>(input->params.scale) /
                                   static_cast<double>(output->params.scale);
    QuantizeMultiplier(real_multiplier, &op_data->multiplier, &op_data->shift);
  }

  int output_size = NumElements(output);
  op_data->num_axis = NumElements(axis);

  if (input->type == kTfLiteInt8 || input->type == kTfLiteInt16) {
    context->RequestScratchBufferInArena(context, output_size * sizeof(int32_t),
                                         &op_data->temp_buffer_idx);
    op_data->input_zp = input->params.zero_point;
    op_data->input_scale = input->params.scale;
    op_data->output_zp = output->params.zero_point;
    op_data->output_scale = output->params.scale;
  }

  TF_LITE_ENSURE_OK(
      context,
      PrepareSimple(context, node, &(op_data->multiplier), &(op_data->shift)));
#if GRAPH_OPT_ENABLE
  {
    int rows = 0, cols = 0;
    if (ReducesLastAxis(input->type, output->type, axis->type, input->dims,
                        axis->data.i32, static_cast<int>(NumElements(axis)),
                        output->dims, &rows, &cols)) {
      // Output element r only depends on input row r.
      gplan::DeclareRowLocal(node->outputs->data[0], 1, node->inputs->data[0],
                             static_cast<uint32_t>(cols));
      // Locate the steps of the float finish now, outside Invoke.
      if (!(op_data->input_zp == op_data->output_zp &&
            op_data->input_scale == op_data->output_scale)) {
        const int out_tensor = node->outputs->data[0];
        BuildMeanTable(out_tensor, op_data, cols);
        if (out_tensor >= 0 && out_tensor < kMeanMaxTensors &&
            mean_slot_plus1[out_tensor] != 0) {
          MeanTable* t = &mean_pool[mean_slot_plus1[out_tensor] - 1];
          if (t->tensor == out_tensor) {
            t->plan_node = node;
            t->plan_out = context->GetEvalTensor(context, out_tensor);
            t->total_rows = rows;
            fastnode::PlanMean(context, node, t->threshold, rows, cols);
          }
        }
      }
    }
  }
#endif  // GRAPH_OPT_ENABLE
  // TODO(b/144955155): Support uint8_t(b/144955155) and int8_t(b/144955018)
  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(output);
  micro_context->DeallocateTempTfLiteTensor(axis);
  return kTfLiteOk;
}

void ResolveAxis(const int* axis_data, int axis_count,
                 tflite::MeanParams* op_params) {
  int i = 0;
  for (; i < axis_count; ++i) {
    op_params->axis[i] = static_cast<int16_t>(axis_data[i]);
  }
  for (; i < 4; ++i) {
    op_params->axis[i] = 1;
  }
  op_params->axis_count = axis_count;
}

template <typename T>
TfLiteStatus QuantizedMeanOrSum(TfLiteContext* context, TfLiteNode* node,
                                int* temp_index, int* resolved_axis,
                                int32_t* temp_sum, OpDataReduce* op_data,
                                bool compute_sum) {
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  const TfLiteEvalTensor* axis = tflite::micro::GetEvalInput(context, node, 1);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  TfLiteReducerParams* params =
      static_cast<TfLiteReducerParams*>(node->builtin_data);

  bool result = reference_ops::QuantizedMeanOrSumExtraArgs<T, int32_t>(
      tflite::micro::GetTensorData<T>(input), op_data->input_zp,
      op_data->input_scale, &input->dims->data[0], input->dims->size,
      tflite::micro::GetTensorData<T>(output), op_data->output_scale,
      op_data->multiplier, op_data->shift, op_data->output_zp,
      &output->dims->data[0], output->dims->size,
      tflite::micro::GetTensorData<int>(axis), op_data->num_axis,
      params->keep_dims, temp_index, resolved_axis, temp_sum, compute_sum);
  TF_LITE_ENSURE(context, result);

  return kTfLiteOk;
}

template <typename T, typename U>
TfLiteStatus Mean(TfLiteContext* context, TfLiteNode* node,
                  OpDataReduce* op_data, int* temp_index, int* resolved_axis,
                  U* temp_sum) {
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  const TfLiteEvalTensor* axis = tflite::micro::GetEvalInput(context, node, 1);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  TfLiteReducerParams* params =
      static_cast<TfLiteReducerParams*>(node->builtin_data);

  reference_ops::Mean<T, U>(
      tflite::micro::GetTensorData<T>(input), &input->dims->data[0],
      input->dims->size, tflite::micro::GetTensorData<T>(output),
      &output->dims->data[0], output->dims->size,
      tflite::micro::GetTensorData<int>(axis), op_data->num_axis,
      params->keep_dims, temp_index, resolved_axis, temp_sum);

  return kTfLiteOk;
}

template <typename integer_type>
TfLiteStatus EvalIntegerMean(TfLiteContext* context, TfLiteNode* node,
                             int num_axis, OpDataReduce* op_data,
                             int* temp_index, int* resolved_axis) {
  int32_t* temp_sum = static_cast<int32_t*>(
      context->GetScratchBuffer(context, op_data->temp_buffer_idx));

  if (op_data->input_zp == op_data->output_zp &&
      op_data->input_scale == op_data->output_scale) {
    Mean<integer_type, int32_t>(context, node, op_data, temp_index,
                                resolved_axis, temp_sum);
  } else {
    QuantizedMeanOrSum<integer_type>(context, node, temp_index, resolved_axis,
                                     temp_sum, op_data, /*compute_sum=*/false);
  }
  return kTfLiteOk;
}

TfLiteStatus EvalMeanHelper(TfLiteContext* context, TfLiteNode* node,
                            OpDataReduce* op_data) {
#if GRAPH_OPT_ENABLE && NPU_ENABLE
  // a LayerNorm as a whole (fast_node.h): done already, or done here
  if (fastnode::Absorbed(node)) return kTfLiteOk;
  if (fastnode::GroupRun(node)) return kTfLiteOk;
  if (MeanFast(context, node)) return kTfLiteOk;  // 上次的 NPU 收尾，照紀錄再做
#endif
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  const TfLiteEvalTensor* axis = tflite::micro::GetEvalInput(context, node, 1);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  TfLiteReducerParams* params =
      reinterpret_cast<TfLiteReducerParams*>(node->builtin_data);

  int num_axis = static_cast<int>(ElementCount(*axis->dims));
  int temp_index[kMaxNumberOfAxis];
  int resolved_axis[kMaxNumberOfReducedAxis];

  switch (input->type) {
    case kTfLiteFloat32: {
      tflite::MeanParams op_params;
      ResolveAxis(tflite::micro::GetTensorData<int>(axis), num_axis,
                  &op_params);

      // Special case mean implementation exists for 4D mean across axes 1
      // and 2.
      bool special_case_4d_axes_1_and_2 =
          input->dims->size == 4 && op_params.axis_count == 2 &&
          ((op_params.axis[0] == 1 && op_params.axis[1] == 2) ||
           (op_params.axis[0] == 2 && op_params.axis[1] == 1));

      // Defer to specialized implementation for 4D Mean across axes 1 & 2.
      if (params->keep_dims && special_case_4d_axes_1_and_2) {
        reference_ops::Mean(op_params, tflite::micro::GetTensorShape(input),
                            tflite::micro::GetTensorData<float>(input),
                            tflite::micro::GetTensorShape(output),
                            tflite::micro::GetTensorData<float>(output));
      } else {
        TF_LITE_ENSURE(
            context,
            reference_ops::Mean(
                tflite::micro::GetTensorData<float>(input), input->dims->data,
                input->dims->size, tflite::micro::GetTensorData<float>(output),
                output->dims->data, output->dims->size,
                tflite::micro::GetTensorData<int>(axis), num_axis,
                params->keep_dims, temp_index, resolved_axis,
                tflite::micro::GetTensorData<float>(output)));
      }
    } break;
    case kTfLiteInt8: {
#if GRAPH_OPT_ENABLE
      {
        // Mean over the last axis: sum each row directly instead of going
        // through the generic N-d reducer, then finish each sum with the
        // exact expressions of reference_ops::Mean / QuantizedMeanOrSum.
        int rows = 0, cols = 0;
        if (ReducesLastAxis(input->type, output->type, axis->type, input->dims,
                            tflite::micro::GetTensorData<int>(axis), num_axis,
                            output->dims, &rows, &cols)) {
          const uint32_t prefix = gplan::NeededPrefix(context, node);
          if (prefix != 0 && prefix < static_cast<uint32_t>(rows)) {
            rows = static_cast<int>(prefix);
          }
          const int8_t* in = tflite::micro::GetTensorData<int8_t>(input);
          int8_t* out = tflite::micro::GetTensorData<int8_t>(output);
          const size_t num_elements_in_axis = static_cast<size_t>(cols);
          // A table is only built (at Prepare) when the two quantizations
          // differ, and only found when every parameter has the bits it was
          // built from: with one, same_quantization is false. Looking for it
          // first keeps the float comparisons out of the usual path.
          const MeanTable* table =
              FindMeanTable(node->outputs->data[0], op_data, cols);
          const bool same_quantization =
              table == nullptr && op_data->input_zp == op_data->output_zp &&
              op_data->input_scale == op_data->output_scale;
          const int32_t sum_lo = -128 * cols, sum_hi = 127 * cols;
          // Row sums: on the NPU for big tensors, otherwise right here.
          static int32_t own_sums[NPU_EW_MAX_ROWS];
          const int32_t* npu_sums = own_sums;
          bool sums_from_npu = false;
#if NPU_ENABLE
          // The row sums are still in the NPU (the producer was the last
          // job): the NPU finishes the MEAN there and writes the result.
          if (table != nullptr &&
              gplan::RowSumsInNpu(node->inputs->data[0], rows, cols) &&
              npu_mean_supported(rows, table->threshold, out)) {
            MeanTable* t = const_cast<MeanTable*>(table);
            if (!t->in_ddr) {
              npu_clean_range(t->threshold, sizeof(t->threshold));
              t->in_ddr = true;
            }
            NpuPromiseScope promises;
            npu_promise_in_ddr(t->threshold);
            npu_mean_run(t->threshold, rows, out);
            gplan::SetPeriod(node->outputs->data[0], 0);
            t->fast_rows = rows;  // 下次給 MeanFast
            t->fast_out = out;
            fastnode::GroupMean(context, node->inputs->data[0],
                                node->outputs->data[0], t->threshold, rows,
                                cols, out);
            break;
          }
          {
            // The producer may have delivered the row sums with (or instead
            // of) the tensor: graph_plan.h, row sums.
            const int in_index = node->inputs->data[0];
            const int32_t* given = gplan::RowSums(in_index, rows, cols);
            if (given != nullptr) {
              npu_sums = given;
              sums_from_npu = true;
            } else {
              // a tensor that was not written must have come with its sums
              TF_LITE_ENSURE(context, !gplan::IsVirtual(in_index));
              if (rows * cols >= 4096 && rows <= NPU_EW_MAX_ROWS &&
                  npu_rowsum_supported(in, rows, cols)) {
                npu_rowsum(in, rows, cols, own_sums);
                sums_from_npu = true;
              }
            }
          }
#endif
          for (int r = 0; r < rows; ++r) {
            int32_t sum = 0;
            if (sums_from_npu) {
              sum = npu_sums[r];
            } else {
              for (int c = 0; c < cols; ++c) sum += in[c];
              in += cols;
            }
            if (table != nullptr && sum >= sum_lo && sum <= sum_hi) {
              // number of steps at or below this sum (see MeanTable)
              out[r] = static_cast<int8_t>(MeanSteps(table, sum) - 128);
            } else if (same_quantization) {
              out[r] = static_cast<int8_t>(
                  sum / static_cast<int32_t>(num_elements_in_axis));
            } else {
              const float scale = op_data->input_scale / op_data->output_scale;
              const float bias = -op_data->input_zp * scale;
              out[r] = MeanFinish(sum, num_elements_in_axis, scale, bias,
                                  op_data->output_zp);
            }
          }
          gplan::SetPeriod(node->outputs->data[0], 0);
          break;
        }
      }
#endif  // GRAPH_OPT_ENABLE
      TF_LITE_ENSURE_OK(
          context, EvalIntegerMean<int8_t>(context, node, num_axis, op_data,
                                           temp_index, resolved_axis));
    } break;
    case kTfLiteInt16: {
      TF_LITE_ENSURE_OK(
          context, EvalIntegerMean<int16_t>(context, node, num_axis, op_data,
                                            temp_index, resolved_axis));
    } break;
    default:
      TF_LITE_ENSURE_MSG(context, false,
                         "Currently, only float32, int8 or int16 input type "
                         "is supported.");
  }
  return kTfLiteOk;
}

TfLiteStatus EvalMaxHelper(TfLiteContext* context, TfLiteNode* node,
                           OpDataReduce* op_data) {
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  const TfLiteEvalTensor* axis = tflite::micro::GetEvalInput(context, node, 1);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  TF_LITE_ENSURE_TYPES_EQ(context, input->type, output->type);
  TfLiteReducerParams* params =
      static_cast<TfLiteReducerParams*>(node->builtin_data);

  // Interpret an axis tensor with null dimensions as a scalar
  int num_axis = static_cast<int>(ElementCount(*axis->dims));
  int* temp_buffer = static_cast<int*>(
      context->GetScratchBuffer(context, op_data->temp_buffer_idx));
  int* resolved_axis = static_cast<int*>(
      context->GetScratchBuffer(context, op_data->resolved_axis_idx));
  switch (input->type) {
    case kTfLiteFloat32:
      TF_LITE_ENSURE(
          context,
          reference_ops::ReduceGeneric<float>(
              tflite::micro::GetTensorData<float>(input), input->dims->data,
              input->dims->size, tflite::micro::GetTensorData<float>(output),
              output->dims->data, output->dims->size,
              tflite::micro::GetTensorData<int>(axis), num_axis,
              params->keep_dims, temp_buffer, resolved_axis,
              std::numeric_limits<float>::lowest(),
              [](const float current, const float in) -> float {
                return (in > current) ? in : current;
              }));
      break;
    case kTfLiteInt8:
      TF_LITE_ENSURE_EQ(context, static_cast<double>(op_data->input_scale),
                        static_cast<double>(op_data->output_scale));
      TF_LITE_ENSURE_EQ(context, op_data->input_zp, op_data->output_zp);
      TF_LITE_ENSURE(
          context,
          reference_ops::ReduceGeneric<int8_t>(
              tflite::micro::GetTensorData<int8_t>(input), input->dims->data,
              input->dims->size, tflite::micro::GetTensorData<int8_t>(output),
              output->dims->data, output->dims->size,
              tflite::micro::GetTensorData<int>(axis), num_axis,
              params->keep_dims, temp_buffer, resolved_axis,
              std::numeric_limits<int8_t>::lowest(),
              [](const int8_t current, const int8_t in) -> int8_t {
                return (in > current) ? in : current;
              }));
      break;
    default:
      MicroPrintf("Only float32 and int8 types are supported.");
      return kTfLiteError;
  }
  return kTfLiteOk;
}

TfLiteStatus EvalSumHelper(TfLiteContext* context, TfLiteNode* node,
                           OpDataReduce* op_data) {
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  const TfLiteEvalTensor* axis = tflite::micro::GetEvalInput(context, node, 1);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  TF_LITE_ENSURE_TYPES_EQ(context, input->type, output->type);
  TfLiteReducerParams* params =
      static_cast<TfLiteReducerParams*>(node->builtin_data);

  // Interpret an axis tensor with null dimensions as a scalar.
  int num_axis = static_cast<int>(ElementCount(*axis->dims));
  int temp_index[kMaxNumberOfAxis];
  int resolved_axis[kMaxNumberOfReducedAxis];

  switch (input->type) {
    case kTfLiteFloat32: {
      TF_LITE_ENSURE(
          context,
          reference_ops::ReduceGeneric<float>(
              tflite::micro::GetTensorData<float>(input), input->dims->data,
              input->dims->size, tflite::micro::GetTensorData<float>(output),
              output->dims->data, output->dims->size,
              tflite::micro::GetTensorData<int>(axis), num_axis,
              params->keep_dims, temp_index, resolved_axis, /*init_value=*/0.f,
              [](const float current, const float in) -> float {
                return in + current;
              }));
    } break;
    case kTfLiteInt8: {
      int32_t* temp_sum = static_cast<int32_t*>(
          context->GetScratchBuffer(context, op_data->temp_buffer_idx));
      QuantizedMeanOrSum<int8_t>(context, node, temp_index, resolved_axis,
                                 temp_sum, op_data, /*compute_sum=*/true);
    } break;
    case kTfLiteInt16: {
      int32_t* temp_sum = static_cast<int32_t*>(
          context->GetScratchBuffer(context, op_data->temp_buffer_idx));
      QuantizedMeanOrSum<int16_t>(context, node, temp_index, resolved_axis,
                                  temp_sum, op_data, /*compute_sum=*/true);
    } break;
    default:
      MicroPrintf("Only float32, int8, and int16 types are supported.");
      return kTfLiteError;
  }
  return kTfLiteOk;
}

}  // namespace tflite
