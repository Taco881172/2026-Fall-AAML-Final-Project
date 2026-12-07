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

#include "tensorflow/lite/micro/kernels/mul.h"

#include <string.h>

#include "attn_chain.h"
#include "fast_kernel.h"
#include "fast_node.h"
#include "ln_chain.h"
#include "graph_plan.h"

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/mul.h"
#include "tensorflow/lite/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {

#if GRAPH_OPT_ENABLE
namespace {

// Prepare-time check for "int8 MUL by a constant scalar that maps every
// possible input to the same output". It is decided by running the real
// kernel (same function, same OpData) on all 256 int8 values, so it cannot
// disagree with what Eval would have produced.
void AnalyzeUniformOutput(TfLiteContext* context, TfLiteNode* node) {
  const OpDataMul* data = static_cast<const OpDataMul*>(node->user_data);
  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* input1 =
      micro_context->AllocateTempInputTensor(node, kMulInput1Tensor);
  TfLiteTensor* input2 =
      micro_context->AllocateTempInputTensor(node, kMulInput2Tensor);
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kMulOutputTensor);

  if (input1 != nullptr && input2 != nullptr && output != nullptr &&
      output->type == kTfLiteInt8 && input1->type == kTfLiteInt8 &&
      input2->type == kTfLiteInt8) {
    const bool const1 = input1->allocation_type == kTfLiteMmapRo &&
                        gplan::NumElements(input1->dims) == 1;
    const bool const2 = input2->allocation_type == kTfLiteMmapRo &&
                        gplan::NumElements(input2->dims) == 1;
    if (const1 != const2) {
      TfLiteTensor* constant = const1 ? input1 : input2;
      static int8_t all_values[256];
      static int8_t result[256];
      for (int i = 0; i < 256; ++i) all_values[i] = static_cast<int8_t>(i - 128);
      struct {
        int size;
        int data[1];
      } dims256 = {1, {256}};  // same layout as TfLiteIntArray

      TfLiteEvalTensor variable = {};
      variable.data.int8 = all_values;
      variable.dims = reinterpret_cast<TfLiteIntArray*>(&dims256);
      variable.type = kTfLiteInt8;
      TfLiteEvalTensor scalar = {};
      scalar.data = constant->data;
      scalar.dims = constant->dims;
      scalar.type = constant->type;
      TfLiteEvalTensor out = {};
      out.data.int8 = result;
      out.dims = reinterpret_cast<TfLiteIntArray*>(&dims256);
      out.type = kTfLiteInt8;

      EvalMulQuantizedReference(context, node, data,
                                const1 ? &scalar : &variable,
                                const1 ? &variable : &scalar, &out);
      bool uniform = true;
      for (int i = 1; i < 256; ++i) uniform = uniform && result[i] == result[0];
      if (uniform) {
        gplan::MarkUniformOutput(node->outputs->data[kMulOutputTensor],
                                 node->inputs->data[const1 ? kMulInput2Tensor
                                                           : kMulInput1Tensor],
                                 result[0]);
      }
    }
  }

  if (input1 != nullptr) micro_context->DeallocateTempTfLiteTensor(input1);
  if (input2 != nullptr) micro_context->DeallocateTempTfLiteTensor(input2);
  if (output != nullptr) micro_context->DeallocateTempTfLiteTensor(output);
}

}  // namespace
#endif  // GRAPH_OPT_ENABLE

#if GRAPH_OPT_ENABLE
namespace {
// Same fields EvalMulQuantizedReference() fills in.
void FillMulParams(const OpDataMul* data, tflite::ArithmeticParams* op_params) {
  *op_params = tflite::ArithmeticParams();
  op_params->quantized_activation_min = data->output_activation_min;
  op_params->quantized_activation_max = data->output_activation_max;
  op_params->input1_offset = -data->input1_zero_point;
  op_params->input2_offset = -data->input2_zero_point;
  op_params->output_offset = data->output_zero_point;
  op_params->output_multiplier = data->output_multiplier;
  op_params->output_shift = data->output_shift;
}
}  // namespace
#endif  // GRAPH_OPT_ENABLE

#if GRAPH_OPT_ENABLE
namespace {
// What MulEval will do, worked out now where the model alone tells
// (fast_node.h): a uniform output, a link of an attention chain, or a
// LayerNorm tail node (its role is known once the plan is finished).
void PlanFastMul(TfLiteContext* context, TfLiteNode* node) {
  const OpDataMul* data = static_cast<const OpDataMul*>(node->user_data);
  if (data == nullptr || node->inputs->size != 2) return;
  const int out = node->outputs->data[kMulOutputTensor];
  const TfLiteEvalTensor* e_in[2] = {
      context->GetEvalTensor(context, node->inputs->data[0]),
      context->GetEvalTensor(context, node->inputs->data[1])};
  const TfLiteEvalTensor* e_out = context->GetEvalTensor(context, out);
  if (e_in[0] == nullptr || e_in[1] == nullptr || e_out == nullptr ||
      e_out->type != kTfLiteInt8 || e_in[0]->type != kTfLiteInt8 ||
      e_in[1]->type != kTfLiteInt8) {
    return;
  }
  int8_t value = 0;
  if (gplan::UniformOutput(out, &value)) {
    fastnode::PlanUniform(context, node, fastnode::kUniformMul, 0, nullptr,
                          nullptr, nullptr, nullptr, value);
    return;
  }
#if NPU_ENABLE
  for (int x = 0; x < 2; ++x) {
    const int8_t* source;
    uint32_t source_id;
    if (!fastnode::PlannedTable(node->inputs->data[x], &source, &source_id)) {
      continue;
    }
    // the other input must be one value, known now: a constant
    MicroContext* mc = GetMicroContext(context);
    TfLiteTensor* t_other = mc->AllocateTempInputTensor(node, 1 - x);
    const bool known = t_other != nullptr &&
                       t_other->allocation_type == kTfLiteMmapRo &&
                       gplan::NumElements(t_other->dims) == 1;
    if (t_other != nullptr) mc->DeallocateTempTfLiteTensor(t_other);
    if (!known) return;
    // the same call as MulEval's chain path, on the planned table
    const TfLiteEvalTensor* other = e_in[1 - x];
    struct {
      int size;
      int data[1];
    } dims256 = {1, {256}};
    int8_t table_in[256], table_out[256];
    memcpy(table_in, source, 256);
    TfLiteEvalTensor t_in = {}, t_out = {};
    t_in.data.int8 = table_in;
    t_out.data.int8 = table_out;
    t_in.dims = t_out.dims = reinterpret_cast<TfLiteIntArray*>(&dims256);
    t_in.type = t_out.type = kTfLiteInt8;
    EvalMulQuantizedReference(context, node, data, x == 0 ? &t_in : other,
                              x == 0 ? other : &t_in, &t_out);
    fastnode::PlanAttnStep(context, node, x, true, other->data.int8[0],
                           table_out, true);
    return;
  }
#endif
  tflite::ArithmeticParams op_params;
  FillMulParams(data, &op_params);
  fastnode::PlanLn(context, node, false, op_params);
}
}  // namespace
#endif  // GRAPH_OPT_ENABLE

TfLiteStatus MulPrepareWithPlan(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_STATUS(MulPrepare(context, node));
#if GRAPH_OPT_ENABLE
  AnalyzeUniformOutput(context, node);
  fastkernel::DeclareBinary(context, node);
  PlanFastMul(context, node);
#endif
  return kTfLiteOk;
}

TfLiteStatus MulEval(TfLiteContext* context, TfLiteNode* node) {
#if GRAPH_OPT_ENABLE
  // the same as last time, from a recording (fast_node.h)
  if (fastnode::Run(node)) return kTfLiteOk;
#endif
  TFLITE_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<TfLiteMulParams*>(node->builtin_data);

  TFLITE_DCHECK(node->user_data != nullptr);
  const OpDataMul* data = static_cast<const OpDataMul*>(node->user_data);

  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kMulInput1Tensor);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kMulInput2Tensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kMulOutputTensor);

#if GRAPH_OPT_ENABLE
  gplan::ResetForm(node->outputs->data[kMulOutputTensor]);
#endif

#if GRAPH_OPT_ENABLE && NPU_ENABLE && NPU_REV >= 3
  {
    // One of the three MULs of a LayerNorm tail (ln_chain.h): only record
    // it, the ADD that ends the tail computes everything in one pass.
    const int out_index = node->outputs->data[kMulOutputTensor];
    gplan::LnChain chain;
    const int role = gplan::LnRoleOf(context, out_index, &chain);
    if (role >= 1 && role <= 3 && output->type == kTfLiteInt8) {
      tflite::ArithmeticParams op_params;
      FillMulParams(data, &op_params);
      if (lnchain::Defer(role, chain, op_params, input1, input2)) {
        gplan::SetPeriod(out_index, 0);
        gplan::SetVirtual(out_index);
        fastnode::RecordLn(out_index, role, chain, op_params, input1, input2);
        return kTfLiteOk;
      }
    }
  }
#endif

#if GRAPH_OPT_ENABLE && NPU_ENABLE
  {
    // Attention chain: this MUL's input is "scores through a table" that has
    // not been computed. If the other operand is a single value, the MUL is
    // an int8 -> int8 function: apply the real kernel to the 256 table values
    // and pass the new table on.
    const int out_index = node->outputs->data[kMulOutputTensor];
    attn::MarkVirtual(out_index, false);
    for (int x = 0; x < 2; ++x) {
      if (!attn::Pending(node->inputs->data[x])) continue;
      const TfLiteEvalTensor* pending = x == 0 ? input1 : input2;
      const TfLiteEvalTensor* other = x == 0 ? input2 : input1;
      if (output->type == kTfLiteInt8 && other->type == kTfLiteInt8 &&
          gplan::NumElements(other->dims) == 1 &&
          attn::ForcedFallback() != 1) {
        struct {
          int size;
          int data[1];
        } dims256 = {1, {256}};
        int8_t table_in[256], table_out[256];
        memcpy(table_in, attn::Table(), 256);
        const uint32_t source_id = attn::TableId();
        // Same table, same value, same parameters as last time: same result.
        const int32_t step_key[attn::kStepKeyInts] = {
            x,
            other->data.int8[0],
            data->input1_zero_point,
            data->input2_zero_point,
            data->output_zero_point,
            data->output_multiplier,
            data->output_shift,
            data->output_activation_min,
            data->output_activation_max};
        const int8_t* kept = attn::CachedStep(out_index, step_key, table_in);
        if (kept != nullptr) {
          attn::SetTable(kept, out_index);
          attn::MarkVirtual(out_index, true);
          gplan::SetPeriod(out_index, 0);
          fastnode::RecordAttnStep(out_index, node->inputs->data[x],
                                   node->inputs->data[1 - x], true, other,
                                   other->data.int8[0], true, source_id);
          return kTfLiteOk;
        }
        TfLiteEvalTensor t_in = {}, t_out = {};
        t_in.data.int8 = table_in;
        t_out.data.int8 = table_out;
        t_in.dims = t_out.dims = reinterpret_cast<TfLiteIntArray*>(&dims256);
        t_in.type = t_out.type = kTfLiteInt8;
        EvalMulQuantizedReference(context, node, data, x == 0 ? &t_in : other,
                                  x == 0 ? other : &t_in, &t_out);
        attn::StoreStep(out_index, step_key, table_in, table_out);
        attn::SetTable(table_out, out_index);
        attn::MarkVirtual(out_index, true);
        gplan::SetPeriod(out_index, 0);
        fastnode::RecordAttnStep(out_index, node->inputs->data[x],
                                 node->inputs->data[1 - x], true, other,
                                 other->data.int8[0], true, source_id);
        return kTfLiteOk;
      }
      // cannot continue the chain: compute this input for real
      attn::MaterializeTable(pending->data.int8,
                             gplan::NumElements(pending->dims));
    }
  }
#endif  // GRAPH_OPT_ENABLE && NPU_ENABLE

#if GRAPH_OPT_ENABLE
  {
    const int out_index = node->outputs->data[kMulOutputTensor];
    int8_t value = 0;
    if (output->type == kTfLiteInt8 && gplan::UniformOutput(out_index, &value)) {
      const bool aware = gplan::ConsumersAware(context, out_index);
      const uint32_t total =
          static_cast<uint32_t>(gplan::NumElements(output->dims));
      if (aware) {
        output->data.int8[0] = value;      // one value says it all
        gplan::SetCompact(out_index, 1);
      } else {
        memset(output->data.int8, value, total);
        gplan::SetPeriod(out_index, 1);
      }
      fastnode::RecordUniform(out_index, node, 0, nullptr, nullptr, output,
                              value, aware, total);
      return kTfLiteOk;
    }
    gplan::SetPeriod(out_index, 0);

    fastops::Geometry geometry;
    if (fastkernel::BinarySupported(input1, input2, output, &geometry)) {
      tflite::ArithmeticParams op_params;
      FillMulParams(data, &op_params);
      const fastops::MulOp f = {op_params};
#if FAST_OPS_SELFCHECK
      // The reference here is the kernel's own entry point, so a mistake in
      // the parameter copy above would be caught too.
      fastkernel::SelfCheck(
          "MUL", out_index, f,
          [&](const int8_t* a, const int8_t* b, int8_t* o, int n) {
            struct {
              int size;
              int data[1];
            } dims = {1, {n}};
            TfLiteEvalTensor ta = {}, tb = {}, to = {};
            ta.data.int8 = const_cast<int8_t*>(a);
            tb.data.int8 = const_cast<int8_t*>(b);
            to.data.int8 = o;
            ta.dims = tb.dims = to.dims =
                reinterpret_cast<TfLiteIntArray*>(&dims);
            ta.type = tb.type = to.type = kTfLiteInt8;
            EvalMulQuantizedReference(context, node, data, &ta, &tb, &to);
          });
#endif
      fastkernel::RunBinary(context, node, input1, input2, output, f);
      return kTfLiteOk;
    }
    gplan::MaterializeInputs(context, node);
  }
#endif  // GRAPH_OPT_ENABLE

  switch (input1->type) {
    case kTfLiteInt8:
    case kTfLiteInt16:
    case kTfLiteInt32:
      EvalMulQuantizedReference(context, node, data, input1, input2, output);
      break;
    case kTfLiteFloat32:
      EvalMulFloatReference(context, node, params, data, input1, input2,
                            output);
      break;
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  TfLiteTypeGetName(input1->type), input1->type);
      return kTfLiteError;
  }

  return kTfLiteOk;
}

TfLiteRegistration Register_MUL() {
  return tflite::micro::RegisterOp(MulInit, MulPrepareWithPlan, MulEval);
}

}  // namespace tflite
