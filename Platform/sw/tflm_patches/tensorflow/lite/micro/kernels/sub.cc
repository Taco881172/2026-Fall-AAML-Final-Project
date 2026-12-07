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

#include "tensorflow/lite/micro/kernels/sub.h"

#include "fast_kernel.h"
#include "fast_node.h"
#include "ln_chain.h"
#include "graph_plan.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/add.h"
#include "tensorflow/lite/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/kernels/op_macros.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {

void* SubInit(TfLiteContext* context, const char* buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(OpDataSub));
}

void EvalSub(TfLiteContext* context, TfLiteNode* node, TfLiteSubParams* params,
             const OpDataSub* data, const TfLiteEvalTensor* input1,
             const TfLiteEvalTensor* input2, TfLiteEvalTensor* output) {
  float output_activation_min, output_activation_max;
  CalculateActivationRange(params->activation, &output_activation_min,
                           &output_activation_max);
  tflite::ArithmeticParams op_params;
  SetActivationParams(output_activation_min, output_activation_max, &op_params);
  if (data->requires_broadcast) {
    tflite::reference_ops::BroadcastSubSlow(
        op_params, tflite::micro::GetTensorShape(input1),
        tflite::micro::GetTensorData<float>(input1),
        tflite::micro::GetTensorShape(input2),
        tflite::micro::GetTensorData<float>(input2),
        tflite::micro::GetTensorShape(output),
        tflite::micro::GetTensorData<float>(output));
  } else {
    tflite::reference_ops::SubWithActivation(
        op_params, tflite::micro::GetTensorShape(input1),
        tflite::micro::GetTensorData<float>(input1),
        tflite::micro::GetTensorShape(input2),
        tflite::micro::GetTensorData<float>(input2),
        tflite::micro::GetTensorShape(output),
        tflite::micro::GetTensorData<float>(output));
  }
}

// The quantized parameters of the node, as the reference kernel sets them.
void FillSubParams(const OpDataSub* data, tflite::ArithmeticParams* op_params) {
  op_params->left_shift = data->left_shift;
  op_params->input1_offset = data->input1_offset;
  op_params->input1_multiplier = data->input1_multiplier;
  op_params->input1_shift = data->input1_shift;
  op_params->input2_offset = data->input2_offset;
  op_params->input2_multiplier = data->input2_multiplier;
  op_params->input2_shift = data->input2_shift;
  op_params->output_offset = data->output_offset;
  op_params->output_multiplier = data->output_multiplier;
  op_params->output_shift = data->output_shift;
  SetActivationParams(data->output_activation_min, data->output_activation_max,
                      op_params);
}

TfLiteStatus EvalSubQuantized(TfLiteContext* context, TfLiteNode* node,
                              TfLiteSubParams* params, const OpDataSub* data,
                              const TfLiteEvalTensor* input1,
                              const TfLiteEvalTensor* input2,
                              TfLiteEvalTensor* output) {
  tflite::ArithmeticParams op_params;
  FillSubParams(data, &op_params);
  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      tflite::micro::GetTensorShape(input1),
      tflite::micro::GetTensorShape(input2), &op_params);

#if GRAPH_OPT_ENABLE
  gplan::ResetForm(node->outputs->data[kSubOutputTensor]);
#endif

#if GRAPH_OPT_ENABLE && NPU_ENABLE && NPU_REV >= 3
  {
    // The SUB of a LayerNorm tail (ln_chain.h): only record it.
    const int out_index = node->outputs->data[kSubOutputTensor];
    gplan::LnChain chain;
    if (output->type == kTfLiteInt8 &&
        gplan::LnRoleOf(context, out_index, &chain) == 4 &&
        lnchain::Defer(4, chain, op_params, input1, input2)) {
      gplan::SetPeriod(out_index, 0);
      gplan::SetVirtual(out_index);
      fastnode::RecordLn(out_index, 4, chain, op_params, input1, input2);
      return kTfLiteOk;
    }
  }
#endif

#if GRAPH_OPT_ENABLE
  {
    const int out_index = node->outputs->data[kSubOutputTensor];
    gplan::SetPeriod(out_index, 0);
    fastops::Geometry geometry;
    if (fastkernel::BinarySupported(input1, input2, output, &geometry)) {
      fastops::ScaleTables scratch_tables;
      const fastops::ScaleTables& tables =
          fastkernel::ScaleTablesFor(out_index, op_params, &scratch_tables);
      const fastops::AddLike f = {op_params, tables, fastops::kSub};
#if FAST_OPS_SELFCHECK
      fastkernel::SelfCheck(
          "SUB", out_index, f,
          [&](const int8_t* a, const int8_t* b, int8_t* o, int n) {
            const int32_t d[1] = {n};
            const RuntimeShape s(1, d);
            tflite::reference_ops::Sub(op_params, s, a, s, b, s, o);
          });
#endif
      fastkernel::RunBinary(context, node, input1, input2, output, f);
      return kTfLiteOk;
    }
  }
#endif  // GRAPH_OPT_ENABLE

  switch (output->type) {
    case kTfLiteInt8: {
      if (need_broadcast) {
        tflite::reference_ops::BroadcastQuantSubSlow(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int8_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int8_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int8_t>(output));
      } else {
        tflite::reference_ops::Sub(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int8_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int8_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int8_t>(output));
      }
      break;
    }
    case kTfLiteInt16: {
      if (need_broadcast) {
        tflite::reference_ops::BroadcastQuantSubSlow(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int16_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int16_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int16_t>(output));
      } else {
        tflite::reference_ops::Sub(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int16_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int16_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int16_t>(output));
      }
      break;
    }
    default:
      MicroPrintf("Quantized type %s not currently supported.",
                  TfLiteTypeGetName(output->type));
      return kTfLiteError;
  }
  return kTfLiteOk;
}

TfLiteStatus SubEval(TfLiteContext* context, TfLiteNode* node) {
#if GRAPH_OPT_ENABLE
  // the same as last time, from a recording (fast_node.h)
  if (fastnode::Run(node)) return kTfLiteOk;
#endif
  auto* params = reinterpret_cast<TfLiteSubParams*>(node->builtin_data);
#if GRAPH_OPT_ENABLE
  if (gplan::IsDead(context, node)) return kTfLiteOk;  // nobody reads it
#endif

  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kSubInputTensor1);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kSubInputTensor2);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kSubOutputTensor);

  TFLITE_DCHECK(node->user_data != nullptr);
  const OpDataSub& data = *(static_cast<const OpDataSub*>(node->user_data));

  if (output->type == kTfLiteFloat32) {
    EvalSub(context, node, params, &data, input1, input2, output);
  } else if (output->type == kTfLiteInt8 || output->type == kTfLiteInt16) {
    TF_LITE_ENSURE_OK(context, EvalSubQuantized(context, node, params, &data,
                                                input1, input2, output));
  } else {
    MicroPrintf("Type %s (%d) not supported.", TfLiteTypeGetName(output->type),
                output->type);
    return kTfLiteError;
  }

  return kTfLiteOk;
}

TfLiteStatus SubPrepareWithPlan(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_STATUS(SubPrepare(context, node));
#if GRAPH_OPT_ENABLE
  fastkernel::DeclareBinary(context, node);
  if (node->user_data != nullptr) {
    // Build this node's scale tables now, outside Invoke.
    tflite::ArithmeticParams op_params;
    FillSubParams(static_cast<const OpDataSub*>(node->user_data), &op_params);
    fastkernel::WarmScaleTables(node->outputs->data[kSubOutputTensor],
                                op_params);
    // May be n4 of a LayerNorm tail (fast_node.h): its parameters as
    // EvalSubQuantized builds them; the role is known once the plan is.
    const TfLiteEvalTensor* e1 =
        context->GetEvalTensor(context, node->inputs->data[kSubInputTensor1]);
    const TfLiteEvalTensor* e2 =
        context->GetEvalTensor(context, node->inputs->data[kSubInputTensor2]);
    const TfLiteEvalTensor* eo =
        context->GetEvalTensor(context, node->outputs->data[kSubOutputTensor]);
    if (e1 != nullptr && e2 != nullptr && eo != nullptr &&
        eo->type == kTfLiteInt8) {
      reference_ops::ProcessBroadcastShapes(tflite::micro::GetTensorShape(e1),
                                            tflite::micro::GetTensorShape(e2),
                                            &op_params);
      fastnode::PlanLn(context, node, true, op_params);
    }
  }
#endif
  return kTfLiteOk;
}

TfLiteRegistration Register_SUB() {
  return tflite::micro::RegisterOp(SubInit, SubPrepareWithPlan, SubEval);
}

}  // namespace tflite
