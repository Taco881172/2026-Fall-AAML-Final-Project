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

#include "tensorflow/lite/micro/kernels/softmax.h"

#include <stdio.h>
#include <string.h>

#include "attn_chain.h"
#include "fast_node.h"
#include "graph_plan.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/kernels/op_macros.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {
namespace {

void SoftmaxQuantized(const TfLiteEvalTensor* input, TfLiteEvalTensor* output,
                      const SoftmaxParams& op_data) {
  if (input->type == kTfLiteInt8) {
    if (output->type == kTfLiteInt16) {
      tflite::reference_ops::Softmax(
          op_data, tflite::micro::GetTensorShape(input),
          tflite::micro::GetTensorData<int8_t>(input),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<int16_t>(output));
    } else {
      tflite::reference_ops::Softmax(
          op_data, tflite::micro::GetTensorShape(input),
          tflite::micro::GetTensorData<int8_t>(input),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<int8_t>(output));
    }
  } else {
    tflite::reference_ops::SoftmaxInt16(
        op_data, tflite::micro::GetTensorShape(input),
        tflite::micro::GetTensorData<int16_t>(input),
        tflite::micro::GetTensorShape(output),
        tflite::micro::GetTensorData<int16_t>(output));
  }
}

#if GRAPH_OPT_ENABLE
// Softmax of a row whose `depth` inputs are all equal. reference_ops::Softmax
// only uses the differences to the row maximum (all 0 here), so the result
// does not depend on the value: it is computed once, at Prepare, by running
// the real routine on such a row. (At Eval that cost 129,000 cycles per node
// on the board, six nodes per inference.)
struct UniformRow {
  int tensor;       // output tensor of the node
  int depth;
  bool all_equal;   // every output of the row is the same value
  int8_t value;
};
const int kUniformPool = 32;
UniformRow uniform_pool[kUniformPool];
int uniform_used = 0;

void ComputeUniformRow(const SoftmaxParams& op_data, int depth,
                       int8_t in_value, UniformRow* row) {
  static int8_t one_row_in[1024], one_row_out[1024];
  memset(one_row_in, in_value, static_cast<size_t>(depth));
  const int32_t row_dims[2] = {1, depth};
  const RuntimeShape row_shape(2, row_dims);
  tflite::reference_ops::Softmax(op_data, row_shape, one_row_in, row_shape,
                                 one_row_out);
  row->depth = depth;
  row->value = one_row_out[0];
  row->all_equal = true;
  for (int c = 1; c < depth; ++c) {
    row->all_equal = row->all_equal && one_row_out[c] == one_row_out[0];
  }
}

void WarmUniformRow(const SoftmaxParams& op_data, int tensor, int depth) {
  if (depth < 2 || depth > 1024) return;
  UniformRow* row = nullptr;
  for (int i = 0; i < uniform_used; ++i) {
    if (uniform_pool[i].tensor == tensor) row = &uniform_pool[i];
  }
  if (row == nullptr) {
    if (uniform_used >= kUniformPool) return;
    row = &uniform_pool[uniform_used++];
  }
  row->tensor = -1;  // not usable until complete
  ComputeUniformRow(op_data, depth, 0, row);
  row->tensor = tensor;
}

const UniformRow* FindUniformRow(int tensor, int depth) {
  for (int i = 0; i < uniform_used; ++i) {
    if (uniform_pool[i].tensor == tensor && uniform_pool[i].depth == depth) {
      return &uniform_pool[i];
    }
  }
  return nullptr;
}
#endif  // GRAPH_OPT_ENABLE

TfLiteStatus SoftmaxEval(TfLiteContext* context, TfLiteNode* node) {
#if GRAPH_OPT_ENABLE
  // the same as last time, from a recording (fast_node.h)
  if (fastnode::Run(node)) return kTfLiteOk;
#endif
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);

  TFLITE_DCHECK(node->user_data != nullptr);
  SoftmaxParams op_data = *static_cast<SoftmaxParams*>(node->user_data);

#if GRAPH_OPT_ENABLE
  gplan::ResetForm(node->outputs->data[0]);
#endif

#if GRAPH_OPT_ENABLE && NPU_ENABLE
  {
    // Attention chain: the input is still pending. Record this softmax (its
    // exp() tables); the following BATCH_MATMUL runs it on the NPU.
    const int out_index = node->outputs->data[0];
    attn::MarkVirtual(out_index, false);
    if (attn::Pending(node->inputs->data[0])) {
      if (input->type == kTfLiteInt8 && output->type == kTfLiteInt8 &&
          gplan::RoleOf(context, out_index) == gplan::kChainProbs) {
        attn::SetSoftmax(op_data, out_index);
        attn::MarkVirtual(out_index, true);
        gplan::SetPeriod(out_index, 0);
        fastnode::RecordAttnSoftmax(out_index, node->inputs->data[0], op_data);
        return kTfLiteOk;
      }
      attn::MaterializeTable(
          tflite::micro::GetTensorData<int8_t>(
              const_cast<TfLiteEvalTensor*>(input)),
          gplan::NumElements(input->dims));
    }
  }
#endif  // GRAPH_OPT_ENABLE && NPU_ENABLE

#if GRAPH_OPT_ENABLE
  {
    // Softmax is computed row by row over the last dimension. If the input
    // repeats every `p` bytes (a whole number of rows), so does the output.
    const int out_index = node->outputs->data[0];
    const TfLiteIntArray* dims = input->dims;
    if (input->type == kTfLiteInt8 && output->type == kTfLiteInt8 &&
        dims->size >= 1) {
      const size_t depth = static_cast<size_t>(dims->data[dims->size - 1]);
      const size_t total = gplan::NumElements(dims);
      const int in_index = node->inputs->data[0];
      const size_t p = gplan::Period(in_index);
      const bool aware = gplan::ConsumersAware(context, out_index);
      // The whole input is one value: every row is the same row of `depth`
      // equal values, and so every output element is the same value. Run the
      // real routine on one such row.
      if (p == 1 && depth > 1 && depth <= 1024) {
        const int8_t* in_data = gplan::PrefixOf(in_index, input, 1);
        const int8_t value = in_data[0];
        UniformRow fresh;
        const UniformRow* row =
            FindUniformRow(out_index, static_cast<int>(depth));
#if FAST_OPS_SELFCHECK
        // Host only: the row prepared with input 0 against the real input.
        ComputeUniformRow(op_data, static_cast<int>(depth), value, &fresh);
        if (row != nullptr && (row->all_equal != fresh.all_equal ||
                               row->value != fresh.value)) {
          fprintf(stderr, "[selfcheck] SOFTMAX tensor %d uniform row MISMATCH\n",
                  out_index);
        } else if (row != nullptr) {
          fprintf(stderr, "[selfcheck] SOFTMAX tensor %d uniform row ok\n",
                  out_index);
        }
#endif
        if (row == nullptr) {
          ComputeUniformRow(op_data, static_cast<int>(depth), value, &fresh);
          row = &fresh;
        }
        if (row->all_equal) {
          int8_t* out = tflite::micro::GetTensorData<int8_t>(output);
          if (aware) {
            out[0] = row->value;
            gplan::SetCompact(out_index, 1);
          } else {
            memset(out, row->value, total);
            gplan::SetPeriod(out_index, 1);
          }
          if (in_data == input->data.int8) {
            fastnode::RecordUniform(out_index, node, 1, &in_index, &input,
                                    output, row->value, aware,
                                    static_cast<uint32_t>(total));
          }
          return kTfLiteOk;
        }
      }
      if (p > 0 && depth > 0 && p % depth == 0 && p < total && total % p == 0) {
        const int32_t block_dims[2] = {static_cast<int32_t>(p / depth),
                                       static_cast<int32_t>(depth)};
        const RuntimeShape block_shape(2, block_dims);
        tflite::reference_ops::Softmax(
            op_data, block_shape, gplan::PrefixOf(in_index, input, p),
            block_shape, tflite::micro::GetTensorData<int8_t>(output));
        if (aware) {
          gplan::SetCompact(out_index, static_cast<uint32_t>(p));
        } else {
          gplan::Replicate(tflite::micro::GetTensorData<int8_t>(output), p,
                           total);
          gplan::SetPeriod(out_index, static_cast<uint32_t>(p));
        }
        return kTfLiteOk;
      }
      gplan::MaterializeInputs(context, node);

      // Rows with the same input have the same output: remember each distinct
      // row (hash + full compare) and copy its result instead of recomputing.
      const size_t rows = depth > 0 ? total / depth : 0;
      static uint16_t last_row_with_hash[1024];  // row index + 1
      if (rows > 1 && rows < 65535) {
        memset(last_row_with_hash, 0, sizeof(last_row_with_hash));
        const int8_t* in = tflite::micro::GetTensorData<int8_t>(input);
        int8_t* out = tflite::micro::GetTensorData<int8_t>(output);
        const int32_t row_dims[2] = {1, static_cast<int32_t>(depth)};
        const RuntimeShape row_shape(2, row_dims);
        for (size_t r = 0; r < rows; ++r) {
          const int8_t* in_row = in + r * depth;
          uint32_t h = 2166136261u;
          for (size_t c = 0; c < depth; ++c) {
            h = (h ^ static_cast<uint8_t>(in_row[c])) * 16777619u;
          }
          uint16_t* slot = &last_row_with_hash[(h ^ (h >> 10) ^ (h >> 20)) & 1023];
          const size_t prev = *slot;
          if (prev != 0 && memcmp(in + (prev - 1) * depth, in_row, depth) == 0) {
            memcpy(out + r * depth, out + (prev - 1) * depth, depth);
          } else {
            tflite::reference_ops::Softmax(op_data, row_shape, in_row, row_shape,
                                           out + r * depth);
            *slot = static_cast<uint16_t>(r + 1);
          }
        }
        gplan::SetPeriod(out_index, 0);
        return kTfLiteOk;
      }
    }
    gplan::SetPeriod(out_index, 0);
    gplan::MaterializeInputs(context, node);
  }
#endif  // GRAPH_OPT_ENABLE

  switch (input->type) {
    case kTfLiteFloat32: {
      tflite::reference_ops::Softmax(
          op_data, tflite::micro::GetTensorShape(input),
          tflite::micro::GetTensorData<float>(input),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<float>(output));
      return kTfLiteOk;
    }
    case kTfLiteInt8:
    case kTfLiteInt16: {
      SoftmaxQuantized(input, output, op_data);
      return kTfLiteOk;
    }
    default:
      MicroPrintf("Type %s (%d) not supported.", TfLiteTypeGetName(input->type),
                  input->type);
      return kTfLiteError;
  }
}
}  // namespace

#if GRAPH_OPT_ENABLE
namespace {

// Everything Invoke would otherwise compute from the parameters alone is
// built here, at Prepare: the result of a row of equal inputs, and (with the
// NPU) the exp() tables an attention chain needs (attn_chain.h).
TfLiteStatus SoftmaxPrepareWithTables(TfLiteContext* context,
                                      TfLiteNode* node) {
  TF_LITE_ENSURE_STATUS(SoftmaxPrepare(context, node));
  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* input = micro_context->AllocateTempInputTensor(node, 0);
  TfLiteTensor* output = micro_context->AllocateTempOutputTensor(node, 0);
  if (input != nullptr && output != nullptr && input->type == kTfLiteInt8 &&
      output->type == kTfLiteInt8 && node->user_data != nullptr) {
    const SoftmaxParams& params =
        *static_cast<SoftmaxParams*>(node->user_data);
    if (input->dims != nullptr && input->dims->size >= 1) {
      WarmUniformRow(params, node->outputs->data[0],
                     input->dims->data[input->dims->size - 1]);
    }
#if NPU_ENABLE
    attn::WarmSoftmax(params, input->dims != nullptr && input->dims->size >= 1
                                  ? input->dims->data[input->dims->size - 1]
                                  : 0);
#endif
    // What SoftmaxEval will do, where the model alone tells (fast_node.h):
    // record the tables of an attention chain, or (an input expected to be
    // one value repeated) write the row of equal outputs.
    const int in_index = node->inputs->data[0];
    const int8_t* source;
    uint32_t source_id;
    int8_t expected = 0;
#if NPU_ENABLE
    const bool chain = fastnode::PlannedTable(in_index, &source, &source_id);
#else
    const bool chain = false;
    (void)source, (void)source_id;
#endif
    if (chain) {
      fastnode::PlanAttnSoftmax(context, node, params);
    } else if (input->dims != nullptr && input->dims->size >= 1 &&
               fastnode::ExpectedUniform(in_index, &expected)) {
      const int depth = input->dims->data[input->dims->size - 1];
      const UniformRow* row = FindUniformRow(node->outputs->data[0], depth);
      if (depth > 1 && depth <= 1024 && row != nullptr && row->all_equal) {
        // (the row does not depend on the value: not checked)
        const int deps[1] = {0};
        const uint32_t periods[1] = {1};
        const int8_t values[1] = {expected};
        const bool check[1] = {false};
        fastnode::PlanUniform(context, node, fastnode::kUniformSoftmax, 1, deps,
                              periods, values, check, row->value);
      }
    }
  }
  if (input != nullptr) micro_context->DeallocateTempTfLiteTensor(input);
  if (output != nullptr) micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration Register_SOFTMAX() {
  return tflite::micro::RegisterOp(SoftmaxInit, SoftmaxPrepareWithTables,
                                   SoftmaxEval);
}
#else
TfLiteRegistration Register_SOFTMAX() {
  return tflite::micro::RegisterOp(SoftmaxInit, SoftmaxPrepare, SoftmaxEval);
}
#endif  // GRAPH_OPT_ENABLE

}  // namespace tflite
