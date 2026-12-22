/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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

#include "fast_node.h"
#include "graph_plan.h"

#include "tensorflow/lite/kernels/internal/reference/integer_ops/tanh.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/tanh.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/kernels/op_macros.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_utils.h"

namespace tflite {
namespace ops {
namespace micro {
namespace activations {
namespace {
constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

struct OpData {
  int32_t input_zero_point;
  int32_t input_range_radius;
  int32_t input_multiplier;
  int input_left_shift;
#if GRAPH_OPT_ENABLE
  // int8: the output for every possible input byte, filled at Prepare by the
  // reference routine itself (index: the input as uint8_t). The routine costs
  // about 800 cycles per element on the board.
  bool has_lut;
  int8_t lut[256];
  // The same table for the NPU's ADD (rev 22): 64 * lut[v]. With a second
  // operand of zero, multiplier 2^30 and shift 5, the requantization
  // gives back lut[v] exactly.
  alignas(4) int32_t npu_table[256];
#endif
};

void* TanhInit(TfLiteContext* context, const char* buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

TfLiteStatus CalculateArithmeticOpData(TfLiteContext* context, TfLiteNode* node,
                                       OpData* data) {
  MicroContext* micro_context = GetMicroContext(context);
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 1);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);
  TfLiteTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  TF_LITE_ENSURE(context, input != nullptr);
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  TF_LITE_ENSURE(context, output != nullptr);

  TF_LITE_ENSURE_TYPES_EQ(context, input->type, output->type);

  if (input->type == kTfLiteInt8) {
    static constexpr int kInputIntegerBits = 4;
    const double input_real_multiplier =
        static_cast<double>(input->params.scale) *
        static_cast<double>(1 << (31 - kInputIntegerBits));

    const double q = std::frexp(input_real_multiplier, &data->input_left_shift);
    data->input_multiplier = static_cast<int32_t>(TfLiteRound(q * (1ll << 31)));

    data->input_range_radius =
        CalculateInputRadius(kInputIntegerBits, data->input_left_shift, 31);
  }

  if (input->type == kTfLiteInt16) {
    static constexpr int kInputIntegerBits = 3;
    static constexpr int kOutputFractionalBits = 15;

    // These operators are implemented in fixed-point arithmetic,
    // which intrinsically wants symmetric ranges (zero_point==0)
    // and power-of-two scales (power-of-two is abbreviated below as POT).
    // While more general support would be possible by means of rescaling,
    // that would add some overhead and some loss of accuracy and wouldn't
    // be used at the moment as current quantized LSTM applications are
    // happy with symmetric, power-of-two-scales quantization. So we just
    // implement that narrow case only for now.

    TF_LITE_ENSURE_EQ(context, input->params.zero_point, 0);
    TF_LITE_ENSURE_EQ(context, output->params.zero_point, 0);

    int input_scale_log2_rounded;
    bool param_scale_pot =
        CheckedLog2(input->params.scale, &input_scale_log2_rounded);

    data->input_left_shift =
        (15 - kInputIntegerBits) + input_scale_log2_rounded;
    param_scale_pot &=
        (data->input_left_shift == 0 || data->input_left_shift == 1);

    if (param_scale_pot) {
      data->input_multiplier = 0;
    } else {
      // Calculate multiplier to change input scale to 1/(3*4096)
      // as required by the table lookup.
      // The number 3.0 in the multiplier comes from here,
      // because the interval is [-10.7, 10.7] instead of [-8, 8].
      // So, in this scaling +/-2^17 represents +/-10.7.

      double multiplier =
          static_cast<double>(input->params.scale) * 4096.0 * 3.0;
      data->input_left_shift = 0;

      while (multiplier <= 32767.0 / 2.0 && data->input_left_shift <= 30) {
        data->input_left_shift++;
        multiplier = multiplier * 2.0;
      }

      data->input_multiplier = static_cast<int32_t>(multiplier);
    }

    int output_scale_log2_rounded;
    TF_LITE_ENSURE(
        context, CheckedLog2(output->params.scale, &output_scale_log2_rounded));
    TF_LITE_ENSURE_EQ(context, output_scale_log2_rounded,
                      -kOutputFractionalBits);
  }

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

TfLiteStatus TanhPrepare(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->user_data != nullptr);

  OpData* data = static_cast<OpData*>(node->user_data);

  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  TF_LITE_ENSURE(context, input != nullptr);
  data->input_zero_point = input->params.zero_point;
  TF_LITE_ENSURE_OK(context, CalculateArithmeticOpData(context, node, data));

#if GRAPH_OPT_ENABLE
  data->has_lut = false;
  {
    TfLiteTensor* output =
        micro_context->AllocateTempOutputTensor(node, kOutputTensor);
    if (output != nullptr && input->type == kTfLiteInt8 &&
        output->type == kTfLiteInt8) {
      int8_t all_inputs[256];
      for (int v = 0; v < 256; ++v) {
        all_inputs[v] = static_cast<int8_t>(static_cast<uint8_t>(v));
      }
      const int32_t dims[1] = {256};
      const RuntimeShape shape(1, dims);
      reference_integer_ops::Tanh(
          data->input_zero_point, data->input_range_radius,
          data->input_multiplier, data->input_left_shift, shape, all_inputs,
          shape, data->lut);
      data->has_lut = true;
      for (int v = 0; v < 256; ++v) data->npu_table[v] = 64 * data->lut[v];
      fastnode::PlanRsqrt(context, node, data->lut, -128);
    }
    if (output != nullptr) micro_context->DeallocateTempTfLiteTensor(output);
  }
#endif

  micro_context->DeallocateTempTfLiteTensor(input);
  return kTfLiteOk;
}

}  // namespace

#if GRAPH_OPT_ENABLE
// int8, whole rows of at most 512 values: one element-wise job of the NPU
// (rev 22: this node can then be part of the command list, npu_seq.h).
bool OnNpu(TfLiteContext* context, TfLiteNode* node) {
#if NPU_ENABLE && NPU_REV >= 22
  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kInputTensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kOutputTensor);
  const OpData& data = *(static_cast<const OpData*>(node->user_data));
  if (input->type != kTfLiteInt8 || output->type != kTfLiteInt8 ||
      !data.has_lut) {
    return false;
  }
  const int in_index = node->inputs->data[kInputTensor];
  const int out_index = node->outputs->data[kOutputTensor];
  const int n = MatchingFlatSize(tflite::micro::GetTensorShape(input),
                                 tflite::micro::GetTensorShape(output));
  if (n > NPU_EW_MAX_COLS || !gplan::PlainTensor(in_index)) return false;
  NpuEwJob job = {};
  job.op = NPU_OP_ADD;
  job.in1 = input->data.int8;
  job.kind1 = 1;
  job.in2 = reinterpret_cast<const int8_t*>(npu_zero_bias());
  job.kind2 = 3;
  job.out = output->data.int8;
  job.rows = 1;
  job.cols = n;
  job.table1 = data.npu_table;
  job.table2 = npu_zero_bias();
  job.output_multiplier = 1 << 30;
  job.output_shift = -5;
  job.output_offset = 0;
  job.activation_min = -128;
  job.activation_max = 127;
  if (!npu_ew_supported(job)) return false;
  gplan::FreshOutput(out_index, false);
  {
    NpuPromiseScope promises;
    if (gplan::InDdrPrefix(in_index, static_cast<size_t>(n))) {
      npu_promise_in_ddr(job.in1);
    }
    npu_ew_run(job);
  }
  gplan::SetInDdr(out_index);
  return true;
#else
  (void)context;
  (void)node;
  return false;
#endif
}
#endif  // GRAPH_OPT_ENABLE

TfLiteStatus TanhEval(TfLiteContext* context, TfLiteNode* node) {
#if GRAPH_OPT_ENABLE
  if (gplan::IsDead(context, node)) return kTfLiteOk;
  if (OnNpu(context, node)) return kTfLiteOk;
  if (fastnode::Run(node)) return kTfLiteOk;
#endif
  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kInputTensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kOutputTensor);

  TFLITE_DCHECK(node->user_data != nullptr);
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  switch (input->type) {
    case kTfLiteFloat32: {
      reference_ops::Tanh(tflite::micro::GetTensorShape(input),
                          tflite::micro::GetTensorData<float>(input),
                          tflite::micro::GetTensorShape(output),
                          tflite::micro::GetTensorData<float>(output));
      return kTfLiteOk;
    } break;
    case kTfLiteInt16: {
      reference_integer_ops::Tanh(
          data.input_multiplier, data.input_left_shift,
          tflite::micro::GetTensorShape(input),
          tflite::micro::GetTensorData<int16_t>(input),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<int16_t>(output));
      return kTfLiteOk;
    } break;
    case kTfLiteInt8: {
#if GRAPH_OPT_ENABLE
      if (data.has_lut && output->type == kTfLiteInt8) {
        const int8_t* in = tflite::micro::GetTensorData<int8_t>(input);
        int8_t* out = tflite::micro::GetTensorData<int8_t>(output);
        const int n = MatchingFlatSize(tflite::micro::GetTensorShape(input),
                                       tflite::micro::GetTensorShape(output));
        for (int i = 0; i < n; ++i) {
          out[i] = data.lut[static_cast<uint8_t>(in[i])];
        }
        return kTfLiteOk;
      }
#endif
      reference_integer_ops::Tanh(
          data.input_zero_point, data.input_range_radius, data.input_multiplier,
          data.input_left_shift, tflite::micro::GetTensorShape(input),
          tflite::micro::GetTensorData<int8_t>(input),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<int8_t>(output));
      return kTfLiteOk;
    } break;
    default:
      MicroPrintf("Input %s, output %s not supported.",
                  TfLiteTypeGetName(input->type),
                  TfLiteTypeGetName(output->type), context);
      return kTfLiteError;
  }
}

}  // namespace activations

TfLiteRegistration Register_TANH() {
  return tflite::micro::RegisterOp(
      activations::TanhInit, activations::TanhPrepare, activations::TanhEval);
}
}  // namespace micro
}  // namespace ops
}  // namespace tflite
