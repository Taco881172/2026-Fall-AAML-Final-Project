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

#include "tensorflow/lite/kernels/internal/reference/add.h"

#include "attn_chain.h"
#include "fast_kernel.h"
#include "graph_plan.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/kernels/op_macros.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {

void EvalAdd(TfLiteContext* context, TfLiteNode* node, TfLiteAddParams* params,
             const OpDataAdd* data, const TfLiteEvalTensor* input1,
             const TfLiteEvalTensor* input2, TfLiteEvalTensor* output) {
  tflite::ArithmeticParams op_params;
  SetActivationParams(data->output_activation_min_f32,
                      data->output_activation_max_f32, &op_params);
  if (data->requires_broadcast) {
    reference_ops::BroadcastAdd4DSlow(
        op_params, tflite::micro::GetTensorShape(input1),
        tflite::micro::GetTensorData<float>(input1),
        tflite::micro::GetTensorShape(input2),
        tflite::micro::GetTensorData<float>(input2),
        tflite::micro::GetTensorShape(output),
        tflite::micro::GetTensorData<float>(output));
  } else {
    reference_ops::Add(op_params, tflite::micro::GetTensorShape(input1),
                       tflite::micro::GetTensorData<float>(input1),
                       tflite::micro::GetTensorShape(input2),
                       tflite::micro::GetTensorData<float>(input2),
                       tflite::micro::GetTensorShape(output),
                       tflite::micro::GetTensorData<float>(output));
  }
}

#if GRAPH_OPT_ENABLE
// int8 ADD of a tensor that repeats every `p` bytes with an operand that is
// only broadcast along leading dimensions (a per-column vector or a scalar):
// the result repeats every lcm(p, m) bytes, so compute that block with the
// same function the normal path uses and replicate it.
bool TryPeriodicAdd(const TfLiteNode* node,
                    const tflite::ArithmeticParams& op_params,
                    const TfLiteEvalTensor* input1,
                    const TfLiteEvalTensor* input2, TfLiteEvalTensor* output) {
  const size_t total = gplan::NumElements(output->dims);
  for (int x = 0; x < 2; ++x) {  // x: which input is the repeating one
    const TfLiteEvalTensor* a = x == 0 ? input1 : input2;
    const TfLiteEvalTensor* b = x == 0 ? input2 : input1;
    const uint32_t p = gplan::Period(node->inputs->data[x]);
    if (p == 0 || gplan::NumElements(a->dims) != total) continue;

    // b's shape, minus leading 1s, must be the trailing dims of the output.
    const TfLiteIntArray* bd = b->dims;
    const TfLiteIntArray* od = output->dims;
    int skip = 0;
    while (skip < bd->size && bd->data[skip] == 1) ++skip;
    const int b_rank = bd->size - skip;
    if (b_rank > od->size || b_rank + 1 > 4) continue;
    bool trailing = true;
    size_t m = 1;
    for (int i = 0; i < b_rank; ++i) {
      if (bd->data[skip + i] != od->data[od->size - b_rank + i]) trailing = false;
      m *= static_cast<size_t>(bd->data[skip + i]);
    }
    if (!trailing) continue;

    size_t g = p, r = m;  // gcd
    while (r != 0) {
      const size_t t = g % r;
      g = r;
      r = t;
    }
    const size_t block = (p / g) * m;  // lcm(p, m)
    if (block >= total || total % block != 0) continue;

    int32_t dims[4];
    dims[0] = static_cast<int32_t>(block / m);
    for (int i = 0; i < b_rank; ++i) dims[1 + i] = bd->data[skip + i];
    const RuntimeShape block_shape(b_rank + 1, dims);
    const RuntimeShape b_shape = tflite::micro::GetTensorShape(b);
    int8_t* out = tflite::micro::GetTensorData<int8_t>(output);
    if (x == 0) {
      reference_integer_ops::BroadcastAdd4DSlow(
          op_params, block_shape, tflite::micro::GetTensorData<int8_t>(a),
          b_shape, tflite::micro::GetTensorData<int8_t>(b), block_shape, out);
    } else {
      reference_integer_ops::BroadcastAdd4DSlow(
          op_params, b_shape, tflite::micro::GetTensorData<int8_t>(b),
          block_shape, tflite::micro::GetTensorData<int8_t>(a), block_shape,
          out);
    }
    gplan::Replicate(out, block, total);
    gplan::SetPeriod(node->outputs->data[kAddOutputTensor],
                     static_cast<uint32_t>(block));
    return true;
  }
  return false;
}
#endif  // GRAPH_OPT_ENABLE

TfLiteStatus EvalAddQuantized(TfLiteContext* context, TfLiteNode* node,
                              TfLiteAddParams* params, const OpDataAdd* data,
                              const TfLiteEvalTensor* input1,
                              const TfLiteEvalTensor* input2,
                              TfLiteEvalTensor* output) {
  tflite::ArithmeticParams op_params;
  op_params.left_shift = data->left_shift;
  op_params.input1_offset = data->input1_offset;
  op_params.input1_multiplier = data->input1_multiplier;
  op_params.input1_shift = data->input1_shift;
  op_params.input2_offset = data->input2_offset;
  op_params.input2_multiplier = data->input2_multiplier;
  op_params.input2_shift = data->input2_shift;
  op_params.output_offset = data->output_offset;
  op_params.output_multiplier = data->output_multiplier;
  op_params.output_shift = data->output_shift;
  SetActivationParams(data->output_activation_min, data->output_activation_max,
                      &op_params);
  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      tflite::micro::GetTensorShape(input1),
      tflite::micro::GetTensorShape(input2), &op_params);

#if GRAPH_OPT_ENABLE && NPU_ENABLE
  {
    // Attention chain: see the note in mul.cc. Here the other operand counts
    // as a single value when it has one element or is known to be uniform.
    const int out_index = node->outputs->data[kAddOutputTensor];
    attn::MarkVirtual(out_index, false);
    for (int x = 0; x < 2; ++x) {
      if (!attn::Pending(node->inputs->data[x])) continue;
      const TfLiteEvalTensor* pending = x == 0 ? input1 : input2;
      const TfLiteEvalTensor* other = x == 0 ? input2 : input1;
      const int other_index = node->inputs->data[1 - x];
      if (output->type == kTfLiteInt8 && other->type == kTfLiteInt8 &&
          (gplan::NumElements(other->dims) == 1 ||
           gplan::Period(other_index) == 1)) {
        const int32_t d256[1] = {256};
        const int32_t d1[1] = {1};
        const RuntimeShape s256(1, d256);
        const RuntimeShape s1(1, d1);
        const int8_t value = other->data.int8[0];
        int8_t table_out[256];
        if (x == 0) {
          reference_integer_ops::BroadcastAdd4DSlow(
              op_params, s256, attn::Table(), s1, &value, s256, table_out);
        } else {
          reference_integer_ops::BroadcastAdd4DSlow(
              op_params, s1, &value, s256, attn::Table(), s256, table_out);
        }
        attn::SetTable(table_out, out_index);
        attn::MarkVirtual(out_index, true);
        gplan::SetPeriod(out_index, 0);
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
    const int out_index = node->outputs->data[kAddOutputTensor];
    const bool partial = gplan::NeededPrefix(context, node) != 0;
    if (output->type == kTfLiteInt8 && need_broadcast && !partial &&
        TryPeriodicAdd(node, op_params, input1, input2, output)) {
      return kTfLiteOk;
    }
    gplan::SetPeriod(out_index, 0);
    fastops::Geometry geometry;
    if (fastkernel::BinarySupported(input1, input2, output, &geometry)) {
      fastops::ScaleTables tables;
      fastops::BuildScaleTables(op_params, &tables);
      const fastops::AddLike f = {op_params, tables, fastops::kAdd};
#if FAST_OPS_SELFCHECK
      fastkernel::SelfCheck(
          "ADD", out_index, f,
          [&](const int8_t* a, const int8_t* b, int8_t* o, int n) {
            const int32_t d[1] = {n};
            const RuntimeShape s(1, d);
            reference_integer_ops::Add(op_params, s, a, s, b, s, o);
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
        reference_integer_ops::BroadcastAdd4DSlow(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int8_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int8_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int8_t>(output));
      } else {
        reference_integer_ops::Add(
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
        reference_ops::BroadcastAdd4DSlow(
            op_params, tflite::micro::GetTensorShape(input1),
            tflite::micro::GetTensorData<int16_t>(input1),
            tflite::micro::GetTensorShape(input2),
            tflite::micro::GetTensorData<int16_t>(input2),
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int16_t>(output));
      } else {
        reference_ops::Add(op_params, tflite::micro::GetTensorShape(input1),
                           tflite::micro::GetTensorData<int16_t>(input1),
                           tflite::micro::GetTensorShape(input2),
                           tflite::micro::GetTensorData<int16_t>(input2),
                           tflite::micro::GetTensorShape(output),
                           tflite::micro::GetTensorData<int16_t>(output),
                           false);
      }
      break;
    }
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  TfLiteTypeGetName(output->type), output->type);
      return kTfLiteError;
  }

  return kTfLiteOk;
}

void* AddInit(TfLiteContext* context, const char* buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(OpDataAdd));
}

TfLiteStatus AddEval(TfLiteContext* context, TfLiteNode* node) {
  auto* params = reinterpret_cast<TfLiteAddParams*>(node->builtin_data);

  TFLITE_DCHECK(node->user_data != nullptr);
  const OpDataAdd* data = static_cast<const OpDataAdd*>(node->user_data);

  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kAddInputTensor1);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kAddInputTensor2);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kAddOutputTensor);

  if (output->type == kTfLiteFloat32) {
    EvalAdd(context, node, params, data, input1, input2, output);
  } else if (output->type == kTfLiteInt8 || output->type == kTfLiteInt16) {
    TF_LITE_ENSURE_OK(context, EvalAddQuantized(context, node, params, data,
                                                input1, input2, output));
  } else {
    MicroPrintf("Type %s (%d) not supported.", TfLiteTypeGetName(output->type),
                output->type);
    return kTfLiteError;
  }

  return kTfLiteOk;
}

TfLiteStatus AddPrepareWithPlan(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_STATUS(AddPrepare(context, node));
#if GRAPH_OPT_ENABLE
  fastkernel::DeclareBinary(context, node);
#endif
  return kTfLiteOk;
}

TfLiteRegistration Register_ADD() {
  return tflite::micro::RegisterOp(AddInit, AddPrepareWithPlan, AddEval);
}

}  // namespace tflite
