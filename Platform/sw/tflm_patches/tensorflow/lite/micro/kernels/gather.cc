/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.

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

#include <stdlib.h>
#include <string.h>

#include "graph_plan.h"
#include "npu_api.h"
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_utils.h"

namespace tflite {
namespace {

constexpr int kInputTensor = 0;
constexpr int kInputPositions = 1;
constexpr int kOutputTensor = 0;

template <typename InputT, typename CoordsT = int32_t>
TfLiteStatus Gather(const TfLiteGatherParams* params,
                    const TfLiteEvalTensor* input,
                    const TfLiteEvalTensor* coords, TfLiteEvalTensor* output) {
  const InputT* input_data = tflite::micro::GetTensorData<InputT>(input);
  const CoordsT* coords_data = tflite::micro::GetTensorData<CoordsT>(coords);
  InputT* output_data = tflite::micro::GetTensorData<InputT>(output);
  const TfLiteIntArray* input_dims = input->dims;
  const int input_dims_size = input_dims->size;
  int axis = params->axis;
  if (axis < 0) {
    axis += input_dims_size;
  }
  TFLITE_DCHECK_GE(axis, 0);
  TFLITE_DCHECK_LT(axis, input_dims_size);

  int batch_dims = params->batch_dims;
  // batch_dims should be in range: [-rank(coords), rank(coords)].
  // Negative batch_dims is added with rank of coords.
  const TfLiteIntArray* coords_dims = coords->dims;
  const int coords_dims_size = coords_dims->size;
  if (batch_dims < 0) {
    batch_dims += coords_dims_size;
  }
  TFLITE_DCHECK_GE(batch_dims, 0);
  TFLITE_DCHECK_LT(batch_dims, input_dims_size);
  TFLITE_DCHECK_LE(batch_dims, coords_dims_size);
  TFLITE_DCHECK_GE(axis, batch_dims);
  for (int i = 0; i < batch_dims; ++i) {
    TFLITE_DCHECK_EQ(input_dims->data[i], coords_dims->data[i]);
  }

  const int axis_size = input_dims->data[axis];

  int batch_size = 1;
  for (int i = 0; i < batch_dims; ++i) {
    batch_size *= input_dims->data[i];
  }
  int outer_size = 1;
  for (int i = batch_dims; i < axis; ++i) {
    outer_size *= input_dims->data[i];
  }
  int inner_size = 1;
  for (int i = axis + 1; i < input_dims_size; ++i) {
    inner_size *= input_dims->data[i];
  }
  int coord_size = 1;
  for (int i = batch_dims; i < coords_dims_size; ++i) {
    coord_size *= coords_dims->data[i];
  }

  for (int batch = 0; batch < batch_size; ++batch) {
    for (int outer = 0; outer < outer_size; ++outer) {
      for (int coord = 0; coord < coord_size; ++coord) {
        TFLITE_DCHECK_GE(coords_data[coord], 0);
        TFLITE_DCHECK_LT(coords_data[coord], axis_size);
        std::memcpy(output_data +
                        (((batch * outer_size) + outer) * coord_size + coord) *
                            inner_size,
                    input_data + (((batch * outer_size) + outer) * axis_size +
                                  coords_data[batch * coord_size + coord]) *
                                     inner_size,
                    sizeof(InputT) * inner_size);
      }
    }
  }
  return kTfLiteOk;
}

#if GRAPH_OPT_ENABLE && NPU_ENABLE
// The usual embedding lookup: int8 rows of a constant 2-D table, picked by a
// list of row numbers. On the CPU every cache line of it costs a read miss
// and a write miss (260,000 cycles for 125 rows of 512). Instead:
//  - when only ADD nodes read the result, nothing is copied: the ADD has the
//    NPU read each row from the table (graph_plan.h, RowSource);
//  - otherwise the NPU copies each row from the table (which is in DDR: the
//    CPU never writes the model) to the output, past the D-cache.
// False = not that case, nothing was done.
bool GatherRowsOnNpu(TfLiteContext* context, int out_index,
                     const TfLiteGatherParams* params,
                     const TfLiteEvalTensor* input,
                     const TfLiteEvalTensor* coords,
                     TfLiteEvalTensor* output, bool input_is_constant) {
  const TfLiteIntArray* in_dims = input->dims;
  const TfLiteIntArray* co_dims = coords->dims;
  int axis = params->axis;
  if (axis < 0) axis += in_dims->size;
  int batch_dims = params->batch_dims;
  if (batch_dims < 0) batch_dims += co_dims->size;
  if (!input_is_constant || input->type != kTfLiteInt8 ||
      coords->type != kTfLiteInt32 || in_dims->size != 2 || axis != 0 ||
      batch_dims != 0) {
    return false;
  }
  const int table_rows = in_dims->data[0];
  const int cols = in_dims->data[1];
  int count = 1;
  for (int i = 0; i < co_dims->size; ++i) count *= co_dims->data[i];
  const int8_t* table = tflite::micro::GetTensorData<int8_t>(input);
  const int32_t* rows = tflite::micro::GetTensorData<int32_t>(coords);
  int8_t* out = tflite::micro::GetTensorData<int8_t>(output);
  if (count < 1 || table_rows < 1 || !npu_copy_supported(cols, out) ||
      !npu_copy_source_ok(table)) {
    return false;
  }
  // A row number outside the table is left to the reference code.
  for (int i = 0; i < count; ++i) {
    if (rows[i] < 0 || rows[i] >= table_rows) return false;
  }
  if (count <= gplan::kMaxRowSourceRows &&
      gplan::ConsumersAllAdd(context, out_index)) {
    gplan::SetRowSource(out_index, table, rows, count, cols);
    gplan::SetVirtual(out_index);
    return true;
  }
  const size_t row_bytes = static_cast<size_t>(cols);
  npu_copy_begin(cols, out, row_bytes * static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    npu_copy_row(table + static_cast<size_t>(rows[i]) * row_bytes,
                 out + static_cast<size_t>(i) * row_bytes);
  }
#if defined(HOST_COSIM) && HOST_COSIM
  // Co-simulation only: the NPU against memcpy.
  for (int i = 0; i < count; ++i) {
    if (memcmp(out + static_cast<size_t>(i) * row_bytes,
               table + static_cast<size_t>(rows[i]) * row_bytes,
               row_bytes) != 0) {
      MicroPrintf("GATHER: NPU copy differs in row %d", i);
      abort();
    }
  }
#endif
  gplan::SetInDdr(out_index);
  return true;
}
#endif  // GRAPH_OPT_ENABLE && NPU_ENABLE

// Whether the table is a constant of the model, per node (found at Prepare).
struct GatherData {
  bool input_is_constant;
};

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(GatherData));
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  const auto* params =
      reinterpret_cast<const TfLiteGatherParams*>(node->builtin_data);
  TfLiteTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  TF_LITE_ENSURE(context, input != nullptr);
  TfLiteTensor* coords =
      micro_context->AllocateTempInputTensor(node, kInputPositions);
  TF_LITE_ENSURE(context, coords != nullptr);
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  TF_LITE_ENSURE(context, output != nullptr);

  switch (coords->type) {
    case kTfLiteInt32:
      break;
    default:
      MicroPrintf("Positions of type '%s' are not supported by gather.",
                  TfLiteTypeGetName(coords->type));
      return kTfLiteError;
      break;
  }

  // Assign to output the input type.
  output->type = input->type;
  if (node->user_data != nullptr) {
    static_cast<GatherData*>(node->user_data)->input_is_constant =
        IsConstantTensor(input);
  }
#if GRAPH_OPT_ENABLE && NPU_ENABLE
  // The table of an embedding lookup, for the ADD that reads the result
  // (fast_kernel.h, PlanGatheredAdd).
  if (IsConstantTensor(input) && input->type == kTfLiteInt8 &&
      input->dims->size == 2 && input->data.int8 != nullptr) {
    gplan::DeclareGatherTable(node->outputs->data[kOutputTensor],
                              input->data.int8, input->dims->data[0],
                              input->dims->data[1]);
  }
#endif

  // Check conditions for different types.
  switch (input->type) {
    case kTfLiteFloat32:
    case kTfLiteInt8:
      break;
    default:
      MicroPrintf("Type '%s' is not supported by gather.",
                  TfLiteTypeGetName(input->type));
      return kTfLiteError;
      break;
  }

  int axis = params->axis;
  if (axis < 0) {
    axis += NumDimensions(input);
  }
  TF_LITE_ENSURE(context, 0 <= axis && axis < NumDimensions(input));

  int batch_dims = params->batch_dims;
  // batch_dims should be in range: [-rank(coords), rank(coords)].
  // Negative batch_dims is added with rank of coords.
  if (batch_dims < 0) {
    batch_dims += NumDimensions(coords);
  }
  TF_LITE_ENSURE(context, batch_dims <= axis);
  TF_LITE_ENSURE(context, 0 <= batch_dims && batch_dims < NumDimensions(input));
  TF_LITE_ENSURE(context, batch_dims <= NumDimensions(coords));
  for (int i = 0; i < batch_dims; ++i) {
    TF_LITE_ENSURE_EQ(context, input->dims->data[i], coords->dims->data[i]);
  }

  // GATHER updates the output tensor dimensions, but TfLiteTensor in the
  // MicroInterpreter is a temporary allocation. We must therefore relocate the
  // dims from the FlatBuffer to the persistant storage arena.
  TfLiteEvalTensor* output_eval =
      tflite::micro::GetEvalOutput(context, node, kOutputTensor);
  TF_LITE_ENSURE_OK(context, tflite::micro::CreateWritableTensorDimsWithCopy(
                                 context, output, output_eval));

  TfLiteIntArray* output_shape = output->dims;
  output_shape->size =
      NumDimensions(input) + NumDimensions(coords) - 1 - batch_dims;
  int output_index = 0;
  for (int i = 0; i < axis; ++i) {
    output_shape->data[output_index++] = input->dims->data[i];
  }
  for (int i = batch_dims; i < coords->dims->size; ++i) {
    output_shape->data[output_index++] = coords->dims->data[i];
  }
  for (int i = axis + 1; i < input->dims->size; ++i) {
    output_shape->data[output_index++] = input->dims->data[i];
  }

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(coords);
  micro_context->DeallocateTempTfLiteTensor(output);

  return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  const auto* params =
      reinterpret_cast<const TfLiteGatherParams*>(node->builtin_data);
  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kInputTensor);
  const TfLiteEvalTensor* coords =
      tflite::micro::GetEvalInput(context, node, kInputPositions);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kOutputTensor);

#if GRAPH_OPT_ENABLE
  // Whatever writes this tensor says afresh how it left it (graph_plan.h).
  gplan::ResetForm(node->outputs->data[kOutputTensor]);
#if NPU_ENABLE
  gplan::SetPeriod(node->outputs->data[kOutputTensor], 0);
  if (node->user_data != nullptr &&
      GatherRowsOnNpu(
          context, node->outputs->data[kOutputTensor], params, input, coords,
          output,
          static_cast<const GatherData*>(node->user_data)->input_is_constant)) {
    return kTfLiteOk;
  }
#endif
#endif  // GRAPH_OPT_ENABLE
  if (coords->type == kTfLiteInt32) {
    switch (input->type) {
      case kTfLiteFloat32:
        return Gather<float, int32_t>(params, input, coords, output);
        break;
      case kTfLiteInt8:
        return Gather<int8_t, int32_t>(params, input, coords, output);
        break;
      default:
        MicroPrintf("Type '%s' is not supported by gather.",
                    TfLiteTypeGetName(input->type));
        return kTfLiteError;
        break;
    }
  }
  return kTfLiteOk;
}
}  // namespace

TfLiteRegistration Register_GATHER() {
  return tflite::micro::RegisterOp(Init, Prepare, Eval);
}

}  // namespace tflite
