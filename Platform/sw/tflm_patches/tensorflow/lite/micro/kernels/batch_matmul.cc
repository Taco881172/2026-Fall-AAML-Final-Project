/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/lite/kernels/internal/reference/batch_matmul.h"

#include <stdlib.h>
#include <string.h>

#include "attn_chain.h"
#include "fast_node.h"
#include "graph_plan.h"
#include "npu_api.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/transpose.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {
namespace {

constexpr int kInputLhsTensor = 0;
constexpr int kInputRhsTensor = 1;
constexpr int kOutputTensor = 0;

struct QuantizationOpData {
  // The scaling factor from input to output (aka the 'real multiplier') can
  // be represented as a fixed point multiplier plus a left shift.
  int32_t output_multiplier;
  int output_shift;  // exponent

  // The range of the fused activation layer. For example for kNone and
  // int8_t these would be -128 and 127.
  int32_t output_activation_min;
  int32_t output_activation_max;

  int32_t lhs_zero_point;
  int32_t rhs_zero_point;
  int32_t output_zero_point;
};

struct OpData {
  QuantizationOpData* quantization;

  // Transpose tensors and state
  TfLiteEvalTensor* lhs_transposed_tensor;
  TfLiteEvalTensor* rhs_transposed_tensor;
  bool rhs_is_transposed;
  bool lhs_is_constant_tensor;
  bool rhs_is_constant_tensor;
};

struct OpContext {
  OpContext(TfLiteContext* context, TfLiteNode* node)
      : params(static_cast<TfLiteBatchMatMulParams*>(node->builtin_data)),
        op_data(static_cast<OpData*>(node->user_data)) {}

  TfLiteBatchMatMulParams* params;
  OpData* op_data;
};

struct PrepareOpContext : OpContext {
  PrepareOpContext(TfLiteContext* context, TfLiteNode* node)
      : OpContext(context, node),
        micro_context_(GetMicroContext(context)),
        lhs(micro_context_->AllocateTempInputTensor(node, kInputLhsTensor)),
        rhs(micro_context_->AllocateTempInputTensor(node, kInputRhsTensor)),
        output(micro_context_->AllocateTempOutputTensor(node, kOutputTensor)) {}

  ~PrepareOpContext() {
    if (lhs != nullptr) {
      micro_context_->DeallocateTempTfLiteTensor(lhs);
    }
    if (rhs != nullptr) {
      micro_context_->DeallocateTempTfLiteTensor(rhs);
    }
    if (output != nullptr) {
      micro_context_->DeallocateTempTfLiteTensor(output);
    }
  }

 private:
  MicroContext* micro_context_;

 public:
  TfLiteTensor* lhs;
  TfLiteTensor* rhs;
  TfLiteTensor* output;
};

struct EvalOpContext : OpContext {
  EvalOpContext(TfLiteContext* context, TfLiteNode* node)
      : OpContext(context, node),
        lhs(tflite::micro::GetEvalInput(context, node, kInputLhsTensor)),
        rhs(tflite::micro::GetEvalInput(context, node, kInputRhsTensor)),
        output(tflite::micro::GetEvalOutput(context, node, kOutputTensor)) {}

  const TfLiteEvalTensor* lhs;
  const TfLiteEvalTensor* rhs;
  TfLiteEvalTensor* output;
};

TfLiteStatus ReshapeOutputTensor(TfLiteContext* context, TfLiteNode* node,
                                 const RuntimeShape& extended_lhs_shape,
                                 const RuntimeShape& extended_rhs_shape,
                                 bool adj_x, bool adj_y, int output_rank,
                                 TfLiteTensor* output) {
  int64_t orig_size = NumElements(output);

  // make sure the new output dims rank does not exceed the original rank
  TF_LITE_ENSURE(context, output_rank <= NumDimensions(output));

  // make sure output tensor dims are not in the FlatBuffer
  TfLiteEvalTensor* output_eval =
      tflite::micro::GetEvalOutput(context, node, kOutputTensor);
  TF_LITE_ENSURE_OK(context, tflite::micro::CreateWritableTensorDimsWithCopy(
                                 context, output, output_eval));

  // Fill in any broadcast dimensions.
  for (int i = 0; i < output_rank - 2; ++i) {
    const int lhs_dim = extended_lhs_shape.Dims(i);
    const int rhs_dim = extended_rhs_shape.Dims(i);
    int broadcast_dim = lhs_dim;
    if ((lhs_dim != rhs_dim) && (lhs_dim == 1)) {
      broadcast_dim = rhs_dim;
    }
    output->dims->data[i] = broadcast_dim;
  }
  // Fill in the matmul dimensions.
  int lhs_rows_index = adj_x ? output_rank - 1 : output_rank - 2;
  int rhs_cols_index = adj_y ? output_rank - 2 : output_rank - 1;

  output->dims->data[output_rank - 2] = extended_lhs_shape.Dims(lhs_rows_index);
  output->dims->data[output_rank - 1] = extended_rhs_shape.Dims(rhs_cols_index);
  output->dims->size = output_rank;

  // Check that output tensor has not been resized
  // since TFLM doesn't support tensor resizing.
  TF_LITE_ENSURE_EQ(context, orig_size, NumElements(output));

  return kTfLiteOk;
}

TfLiteEvalTensor* AllocInitTransposeTensorFromTfLiteTensor(
    TfLiteContext* context, const TfLiteTensor& tensor) {
  MicroContext* micro_context = GetMicroContext(context);
  TfLiteEvalTensor* eval_tensor = static_cast<TfLiteEvalTensor*>(
      micro_context->AllocatePersistentBuffer(sizeof(TfLiteEvalTensor)));
  if (eval_tensor == nullptr) {
    return nullptr;
  }

  eval_tensor->type = tensor.type;

  const int tensor_rank = NumDimensions(&tensor);
  const size_t eval_dims_size = TfLiteIntArrayGetSizeInBytes(tensor_rank);
  eval_tensor->dims = static_cast<TfLiteIntArray*>(
      micro_context->AllocatePersistentBuffer(eval_dims_size));
  if (eval_tensor->dims == nullptr) {
    return nullptr;
  }
  eval_tensor->dims->size = tensor_rank;
  for (int i = 0; i < tensor_rank - 2; ++i) {
    eval_tensor->dims->data[i] = tensor.dims->data[i];
  }
  // Swap last two dimensions.
  eval_tensor->dims->data[tensor_rank - 2] = tensor.dims->data[tensor_rank - 1];
  eval_tensor->dims->data[tensor_rank - 1] = tensor.dims->data[tensor_rank - 2];

  const size_t eval_data_size = static_cast<size_t>(NumElements(&tensor)) *
                                TfLiteTypeGetSize(tensor.type);
  eval_tensor->data.data =
      micro_context->AllocatePersistentBuffer(eval_data_size);
  if (eval_tensor->data.data == nullptr) {
    return nullptr;
  }

  return eval_tensor;
}

// Initializes tensors to store transposed operands.
// Allocate storage for hybrid quantization if needed.
// Allocate normal quantization data if needed.
TfLiteStatus InitializeTemporaries(TfLiteContext* context, TfLiteNode* node,
                                   const PrepareOpContext& op_context) {
  OpData* op_data = op_context.op_data;
  const TfLiteTensor* lhs = op_context.lhs;
  const TfLiteTensor* rhs = op_context.rhs;
  MicroContext* micro_context = GetMicroContext(context);

  op_data->quantization = nullptr;
  op_data->lhs_transposed_tensor = nullptr;
  op_data->rhs_transposed_tensor = nullptr;

  if (lhs->type == kTfLiteInt8 || lhs->type == kTfLiteInt16) {
    op_data->quantization = static_cast<decltype(op_data->quantization)>(
        micro_context->AllocatePersistentBuffer(
            sizeof(*op_data->quantization)));
    TF_LITE_ENSURE(context, op_data->quantization != nullptr);
  }

  // tensor for Transposed LHS;
  if (op_context.params->adj_x) {
    op_data->lhs_transposed_tensor =
        AllocInitTransposeTensorFromTfLiteTensor(context, *lhs);
    TF_LITE_ENSURE(context, op_data->lhs_transposed_tensor != nullptr);
  }

  // We need a buffer for the RHS if we need to transpose the RHS. We
  // transpose by default, so that the two inputs (LHS and RHS) are in a proper
  // layout for our fast matrix multiplication routines. If the transpose flag
  // is set by the caller, the data is already in the desired layout.
  if (!op_context.params->adj_y) {
    op_data->rhs_transposed_tensor =
        AllocInitTransposeTensorFromTfLiteTensor(context, *rhs);
    TF_LITE_ENSURE(context, op_data->rhs_transposed_tensor != nullptr);
  }

  return kTfLiteOk;
}

template <typename Scalar>
void TransposeRowsColumnsImpl(const TfLiteEvalTensor& tensor_in,
                              TfLiteEvalTensor* tensor_out) {
  const Scalar* input = tflite::micro::GetTensorData<Scalar>(&tensor_in);
  Scalar* output = tflite::micro::GetTensorData<Scalar>(tensor_out);
  RuntimeShape transposed_shape(tflite::micro::GetTensorShape(&tensor_in));
  RuntimeShape shape(transposed_shape);
  TransposeParams params;
  const int rank = shape.DimensionsCount();
  params.perm_count = rank;
  for (int i = 0; i < rank - 2; ++i) {
    params.perm[i] = i;
  }
  // Transpose the last two dimensions.
  params.perm[rank - 2] = rank - 1;
  params.perm[rank - 1] = rank - 2;
  transposed_shape.SetDim(rank - 1, shape.Dims(rank - 2));
  transposed_shape.SetDim(rank - 2, shape.Dims(rank - 1));
  reference_ops::Transpose(params, shape, input, transposed_shape, output);
}

TfLiteStatus TransposeRowsColumns(const TfLiteEvalTensor& tensor_in,
                                  TfLiteEvalTensor* tensor_out) {
  if (tensor_in.type == kTfLiteFloat32) {
    TransposeRowsColumnsImpl<float>(tensor_in, tensor_out);
    return kTfLiteOk;
  } else if (tensor_in.type == kTfLiteInt8) {
    TransposeRowsColumnsImpl<int8_t>(tensor_in, tensor_out);
    return kTfLiteOk;
  } else if (tensor_in.type == kTfLiteInt16) {
    TransposeRowsColumnsImpl<int16_t>(tensor_in, tensor_out);
    return kTfLiteOk;
  } else {
    MicroPrintf(
        "BATCH_MATMUL can only transpose tensors with FLOAT32, INT8, INT16 "
        "type.");
  }
  return kTfLiteError;
}

RuntimeShape SwapRowColumnDims(const RuntimeShape& shape) {
  RuntimeShape swapped_shape(shape);
  const int32_t dims = shape.DimensionsCount();
  swapped_shape.SetDim(dims - 2, shape.Dims(dims - 1));
  swapped_shape.SetDim(dims - 1, shape.Dims(dims - 2));
  return swapped_shape;
}

void* BatchMatMulInit(TfLiteContext* context, const char* buffer,
                      size_t length) {
  // This is a builtin op, so we don't use the contents in 'buffer', if any.
  // Instead, we allocate a new object to carry information from Prepare() to
  // Eval().
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  MicroContext* micro_context = GetMicroContext(context);
  return micro_context->AllocatePersistentBuffer(sizeof(OpData));
}

TfLiteStatus BatchMatMulPrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  PrepareOpContext op_context(context, node);
  const TfLiteTensor* lhs_data = op_context.lhs;
  TF_LITE_ENSURE(context, lhs_data != nullptr);
  const TfLiteTensor* rhs_data = op_context.rhs;
  TF_LITE_ENSURE(context, rhs_data != nullptr);
  TfLiteTensor* output = op_context.output;
  TF_LITE_ENSURE(context, output != nullptr);

  TF_LITE_ENSURE(context, lhs_data->type == kTfLiteFloat32 ||
                              lhs_data->type == kTfLiteInt8 ||
                              lhs_data->type == kTfLiteInt16);
  TF_LITE_ENSURE(context, rhs_data->type == kTfLiteFloat32 ||
                              rhs_data->type == kTfLiteInt8 ||
                              rhs_data->type == kTfLiteInt16);
  // Both inputs should be of the same type.
  // Hybrid input (FLOAT32 LHS, INT8 RHS) is not supported.
  TF_LITE_ENSURE(context, lhs_data->type == rhs_data->type);
  // LHS input must match output type.  INT32 output not supported.
  TF_LITE_ENSURE(context, lhs_data->type == output->type);

  const int lhs_rank = NumDimensions(lhs_data);
  const int rhs_rank = NumDimensions(rhs_data);
  // Support dimensions between 2 and 5, inclusive.
  TF_LITE_ENSURE(context, lhs_rank >= 2);
  TF_LITE_ENSURE(context, lhs_rank <= 5);
  TF_LITE_ENSURE(context, rhs_rank >= 2);
  TF_LITE_ENSURE(context, rhs_rank <= 5);

  TF_LITE_ENSURE_OK(context, InitializeTemporaries(context, node, op_context));

  OpData* op_data = op_context.op_data;
  // If the RHS is constant, we only transpose once.
  op_data->rhs_is_transposed = false;
  op_data->lhs_is_constant_tensor = IsConstantTensor(lhs_data);
  op_data->rhs_is_constant_tensor = IsConstantTensor(rhs_data);

  // Note that quantized inference requires that all tensors have their
  // parameters set. This is usually done during quantized training.
  if (lhs_data->type == kTfLiteInt8 || lhs_data->type == kTfLiteInt16) {
    TF_LITE_ENSURE(context, op_data->quantization != nullptr);
    double real_multiplier = 0.0;
    TF_LITE_ENSURE_STATUS(GetQuantizedConvolutionMultipler(
        context, lhs_data, rhs_data, output, &real_multiplier));
    QuantizeMultiplier(real_multiplier,
                       &op_data->quantization->output_multiplier,
                       &op_data->quantization->output_shift);
    // BatchMatMul has no fused activation functions. Therefore, set
    // output activation min and max to min and max of int8_t or int16_t type.
    if (lhs_data->type == kTfLiteInt8) {
      op_data->quantization->output_activation_min =
          std::numeric_limits<int8_t>::min();
      op_data->quantization->output_activation_max =
          std::numeric_limits<int8_t>::max();
    } else {
      op_data->quantization->output_activation_min =
          std::numeric_limits<int16_t>::min();
      op_data->quantization->output_activation_max =
          std::numeric_limits<int16_t>::max();

      TF_LITE_ENSURE_EQ(context, lhs_data->params.zero_point, 0);
      TF_LITE_ENSURE_EQ(context, rhs_data->params.zero_point, 0);
      TF_LITE_ENSURE_EQ(context, output->params.zero_point, 0);
    }

    op_data->quantization->lhs_zero_point = lhs_data->params.zero_point;
    op_data->quantization->rhs_zero_point = rhs_data->params.zero_point;
    op_data->quantization->output_zero_point = output->params.zero_point;
  }

  const int output_rank = std::max(lhs_rank, rhs_rank);
  const RuntimeShape extended_lhs_shape =
      RuntimeShape::ExtendedShape(output_rank, GetTensorShape(lhs_data));
  const RuntimeShape extended_rhs_shape =
      RuntimeShape::ExtendedShape(output_rank, GetTensorShape(rhs_data));

  // Ensure any batch dimensions obey broacasting rules.
  for (int i = 0; i < output_rank - 2; ++i) {
    const int lhs_dim = extended_lhs_shape.Dims(i);
    const int rhs_dim = extended_rhs_shape.Dims(i);
    if (lhs_dim != rhs_dim) {
      if (lhs_dim != 1) {
        TF_LITE_ENSURE_EQ(context, rhs_dim, 1);
      }
    }
  }
  bool adj_x = op_context.params->adj_x;
  bool adj_y = op_context.params->adj_y;
  // Ensure other dimensions work for matrix multiplication.
  int accum_dim_lhs = adj_x ? extended_lhs_shape.Dims(output_rank - 2)
                            : extended_lhs_shape.Dims(output_rank - 1);
  int accum_dim_rhs = adj_y ? extended_rhs_shape.Dims(output_rank - 1)
                            : extended_rhs_shape.Dims(output_rank - 2);

  TF_LITE_ENSURE_EQ(context, accum_dim_lhs, accum_dim_rhs);
  TfLiteStatus status =
      ReshapeOutputTensor(context, node, extended_lhs_shape, extended_rhs_shape,
                          adj_x, adj_y, output_rank, output);
#if GRAPH_OPT_ENABLE
  // Let the producer of the rhs fill the transposed copy directly.
  if (status == kTfLiteOk && !adj_y && rhs_data->type == kTfLiteInt8 &&
      op_data->rhs_transposed_tensor != nullptr &&
      !op_data->rhs_is_constant_tensor) {
    gplan::SetTransposedBuffer(node->inputs->data[kInputRhsTensor],
                               op_data->rhs_transposed_tensor->data.data,
                               static_cast<size_t>(NumElements(rhs_data)));
  }
#if NPU_ENABLE
  // The output may start an attention chain (fast_node.h): the nodes after
  // it can work out their tables now.
  if (status == kTfLiteOk && output->type == kTfLiteInt8) {
    fastnode::PlanChainStart(node->outputs->data[0]);
  }
#endif
#endif  // GRAPH_OPT_ENABLE
  return status;
}

TfLiteStatus EvalInt8(TfLiteContext* context, const OpData& data,
                      const RuntimeShape& lhs_shape,
                      const TfLiteEvalTensor& lhs,
                      const RuntimeShape& rhs_shape,
                      const TfLiteEvalTensor& rhs,
                      const RuntimeShape& output_shape,
                      TfLiteEvalTensor* output) {
  TF_LITE_ENSURE(context, data.quantization != nullptr);
  // Reuse params struct from FullyConnected Op.
  FullyConnectedParams op_params;
  op_params.input_offset = -data.quantization->lhs_zero_point;
  op_params.weights_offset =
      -data.quantization->rhs_zero_point;  // filter offset
  op_params.output_offset = data.quantization->output_zero_point;
  op_params.output_multiplier = data.quantization->output_multiplier;
  op_params.output_shift = data.quantization->output_shift;
  op_params.quantized_activation_min = data.quantization->output_activation_min;
  op_params.quantized_activation_max = data.quantization->output_activation_max;
  op_params.lhs_cacheable = data.lhs_is_constant_tensor;
  op_params.rhs_cacheable = data.rhs_is_constant_tensor;

  // Note we pass RHS args first, LHS args second. See note for Eval.
  reference_ops::BatchMatMul<int8_t, int32_t>(
      op_params, rhs_shape, tflite::micro::GetTensorData<int8_t>(&rhs),
      lhs_shape, tflite::micro::GetTensorData<int8_t>(&lhs), output_shape,
      tflite::micro::GetTensorData<int8_t>(output));

  return kTfLiteOk;
}

TfLiteStatus EvalInt16(TfLiteContext* context, const OpData& data,
                       const RuntimeShape& lhs_shape,
                       const TfLiteEvalTensor& lhs,
                       const RuntimeShape& rhs_shape,
                       const TfLiteEvalTensor& rhs,
                       const RuntimeShape& output_shape,
                       TfLiteEvalTensor* output) {
  TF_LITE_ENSURE(context, data.quantization != nullptr);
  // Reuse params struct from FullyConnected Op.
  FullyConnectedParams op_params;
  op_params.input_offset = -data.quantization->lhs_zero_point;
  op_params.weights_offset =
      -data.quantization->rhs_zero_point;  // filter offset
  op_params.output_offset = data.quantization->output_zero_point;
  op_params.output_multiplier = data.quantization->output_multiplier;
  op_params.output_shift = data.quantization->output_shift;
  op_params.quantized_activation_min = data.quantization->output_activation_min;
  op_params.quantized_activation_max = data.quantization->output_activation_max;
  op_params.lhs_cacheable = data.lhs_is_constant_tensor;
  op_params.rhs_cacheable = data.rhs_is_constant_tensor;

  // Note we pass RHS args first, LHS args second. See note for Eval.
  reference_ops::BatchMatMul<int16_t, int64_t>(
      op_params, rhs_shape, tflite::micro::GetTensorData<int16_t>(&rhs),
      lhs_shape, tflite::micro::GetTensorData<int16_t>(&lhs), output_shape,
      tflite::micro::GetTensorData<int16_t>(output));

  return kTfLiteOk;
}

#if GRAPH_OPT_ENABLE
// What BATCH_MATMUL makes of one accumulated product.
inline int8_t RequantProduct(int32_t acc, const QuantizationOpData& q) {
  int32_t v = MultiplyByQuantizedMultiplier(acc, q.output_multiplier,
                                            q.output_shift) +
              q.output_zero_point;
  v = std::max(v, q.output_activation_min);
  v = std::min(v, q.output_activation_max);
  return static_cast<int8_t>(v);
}

// block[i] = RequantProduct(p_term * (sums[i] + v_term)) for i < count, with
// the requantization done by the NPU: its matrix engine computes
//   clamp(MultiplyByQuantizedMultiplier(bias[c] + sum_d w[c][d] * (x[d] + 0),
//         multiplier, shift) + offset)
// so one row with all-zero weights and bias[c] = the product is exactly that.
// (On the CPU each of these takes about 85 cycles, 512 of them per node.)
// The products are written over the column sums, which `sums` must be; they
// are dropped. False = nothing was done, the caller computes the block.
bool RequantProductsOnNpu(int rhs_index, const int32_t* sums, bool sums_in_npu,
                          int count, int32_t p_term, int32_t v_term,
                          const QuantizationOpData& q, int8_t* block) {
#if NPU_ENABLE
  int32_t* products = gplan::ColumnSumBuffer();
#if NPU_REV >= 16
  if (sums_in_npu &&
      npu_csreq_supported(count, p_term, v_term, q.output_multiplier,
                          q.output_shift, q.output_zero_point,
                          q.output_activation_min, q.output_activation_max,
                          block)) {
#if defined(HOST_COSIM) && HOST_COSIM
    for (int i = 0; i < count; ++i) {
      products[i] = p_term * (npu_read_colsum(i) + v_term);
    }
#endif
    gplan::DropColumnSums(rhs_index);
    npu_csreq_run(count, p_term, v_term, q.output_multiplier, q.output_shift,
                  q.output_zero_point, q.output_activation_min,
                  q.output_activation_max, block);
#if defined(HOST_COSIM) && HOST_COSIM
    for (int i = 0; i < count; ++i) {
      if (block[i] != RequantProduct(products[i], q)) {
        MicroPrintf("BATCH_MATMUL: NPU csreq differs at %d", i);
        abort();
      }
    }
#endif
    return true;
  }
#endif  // NPU_REV >= 16
  const int8_t* zeros = reinterpret_cast<const int8_t*>(npu_zero_bias());
  NpuFcJob job;
  job.input = zeros;            // one row of four bytes
  job.filter = zeros;           // count rows of four zero weights
  job.bias = products;
  job.output = block;
  job.rows = 1;
  job.accum_depth = 4;
  job.out_depth = count;
  job.input_offset = 0;
  job.output_multiplier = q.output_multiplier;
  job.output_shift = q.output_shift;
  job.output_offset = q.output_zero_point;
  job.activation_min = q.output_activation_min;
  job.activation_max = q.output_activation_max;
  // the zeros are NPU_FC_MAX_OUTC words: enough weights for that many rows
  if ((!sums_in_npu && products != sums) || count > NPU_FC_MAX_OUTC ||
      !npu_fc_supported(job)) {
    return false;
  }
  if (sums_in_npu) {
    for (int i = 0; i < count; ++i) {
      products[i] = p_term * (npu_read_colsum(i) + v_term);
    }
  } else {
    for (int i = 0; i < count; ++i) products[i] = p_term * (sums[i] + v_term);
  }
  gplan::DropColumnSums(rhs_index);
  npu_clean_range(products, sizeof(int32_t) * static_cast<size_t>(count));
  npu_clean_range(zeros, sizeof(int32_t) * NPU_FC_MAX_OUTC);
  npu_fc_run(job);
#if defined(HOST_COSIM) && HOST_COSIM
  // Co-simulation only: the NPU against the kernel's own arithmetic.
  for (int i = 0; i < count; ++i) {
    if (block[i] != RequantProduct(products[i], q)) {
      MicroPrintf("BATCH_MATMUL: NPU requant differs at %d", i);
      abort();
    }
  }
#endif
  return true;
#else
  (void)rhs_index; (void)sums; (void)sums_in_npu; (void)count;
  (void)p_term; (void)v_term; (void)q; (void)block;
  return false;
#endif  // NPU_ENABLE
}
#endif  // GRAPH_OPT_ENABLE

// Perform a batch matrix multiply on
// LHS <..., A, B>  X  RHS<..., B, C>
// where the leading dimensions of LHS and RHS obey broadcasting rules
// (this Op will apply broadcasting rules).
// We assume that LHS and RHS are both row oriented (adjacent values in memory
// are in the same row) and will output in the same memory layout. However,
// our fast GEMM libraries assume RCC layout (LHS row oriented,
// RHS column oriented, output column oriented). Therefore, we perform
// RHS <..., C, B> X LHS <..., B, A>
// where output is a C X A column-oriented, which is equivalent to
// A X C row-oriented.
TfLiteStatus BatchMatMulEval(TfLiteContext* context, TfLiteNode* node) {
#if GRAPH_OPT_ENABLE
  if (gplan::IsDead(context, node)) return kTfLiteOk;  // nobody reads it
#endif  // GRAPH_OPT_ENABLE
  EvalOpContext op_context(context, node);
  OpData* op_data = op_context.op_data;
  TfLiteEvalTensor* output = op_context.output;
  bool adj_y = op_context.params->adj_y;
  bool adj_x = op_context.params->adj_x;
#if GRAPH_OPT_ENABLE
  // The operands may be compact or live in an alias buffer (graph_plan.h,
  // forms): work on copies of the tensor headers that point at the data.
  TfLiteEvalTensor lhs_view = *op_context.lhs;
  TfLiteEvalTensor rhs_view = *op_context.rhs;
  int merge_end = -1;  // end of the transpose/reshape chain after this node
  {
    const int out_index = node->outputs->data[kOutputTensor];
    const int lhs_index = node->inputs->data[kInputLhsTensor];
    const int rhs_index = node->inputs->data[kInputRhsTensor];
    gplan::ResetForm(out_index);
    if (lhs_view.type == kTfLiteInt8) {
      merge_end = gplan::MergeEndOf(context, out_index);
      if (merge_end >= 0) {
        gplan::ResetForm(merge_end);
        gplan::SetPeriod(merge_end, 0);
      }
      // The lhs is one repeated value p and the producer of the rhs handed
      // over its column sums S instead of the tensor:
      //   out[h][r][j] = requant((p + p_off) * (S[h][j] + C * v_off))
      // for every row r. The 125 identical rows of every head, transposed
      // and reshaped, are one block of H*D bytes repeated: deliver that.
      int count = 0;
      const bool sums_in_npu = gplan::ColumnSumsInNpu(rhs_index, &count);
      const int32_t* sums =
          sums_in_npu ? nullptr : gplan::ColumnSums(rhs_index, &count);
      if (sums_in_npu || sums != nullptr) {
        const TfLiteIntArray* rd = rhs_view.dims;
        int8_t* block = gplan::SlotBuffer(gplan::kMergeSlot, count);
        TF_LITE_ENSURE(context, merge_end >= 0 && block != nullptr &&
                                    !adj_x && !adj_y && rd->size >= 2 &&
                                    gplan::Period(lhs_index) == 1 &&
                                    op_data->quantization != nullptr);
        const QuantizationOpData& q = *op_data->quantization;
        const int32_t keys = rd->data[rd->size - 2];
        const int32_t p_term =
            gplan::PrefixOf(lhs_index, &lhs_view, 1)[0] - q.lhs_zero_point;
        const int32_t v_term = -keys * q.rhs_zero_point;
        const bool on_npu = RequantProductsOnNpu(
            rhs_index, sums, sums_in_npu, count, p_term, v_term, q, block);
        if (!on_npu) {
          if (sums == nullptr) sums = gplan::ColumnSums(rhs_index, &count);
          for (int i = 0; i < count; ++i) {
            block[i] = RequantProduct(p_term * (sums[i] + v_term), q);
          }
        }
        gplan::SetAlias(merge_end, block);
        gplan::SetCompact(merge_end, static_cast<uint32_t>(count));
        if (on_npu) {
          gplan::SetInDdrPrefix(merge_end, static_cast<uint32_t>(count));
        }
        gplan::SetProvided(merge_end);
        gplan::SetVirtual(out_index);
        return kTfLiteOk;
      }
      lhs_view.data.int8 = const_cast<int8_t*>(
          gplan::FullDataOf(lhs_index, op_context.lhs));
      rhs_view.data.int8 = const_cast<int8_t*>(
          gplan::FullDataOf(rhs_index, op_context.rhs));
    }
  }
  const TfLiteEvalTensor* lhs = &lhs_view;
  const TfLiteEvalTensor* rhs = &rhs_view;
#else
  const TfLiteEvalTensor* lhs = op_context.lhs;
  const TfLiteEvalTensor* rhs = op_context.rhs;
#endif  // GRAPH_OPT_ENABLE
  RuntimeShape orig_lhs_shape = tflite::micro::GetTensorShape(lhs);
  RuntimeShape orig_rhs_shape = tflite::micro::GetTensorShape(rhs);

  // Compress BatchMatMul when third from last RHS dimension is one.
  int32_t rhs_dims_count = orig_rhs_shape.DimensionsCount();
  int32_t lhs_dims_count = orig_lhs_shape.DimensionsCount();
  // Compress ops where rhs shape is [..., 1, X, Y] and lhs shape is
  // [..., Q, R, S] which is equivalent to rhs: [..., X, Y] and
  // lhs: [..., Q * R, S].
  if (rhs_dims_count > 2 && lhs_dims_count > 2) {
    int rhs_one = orig_rhs_shape.DimsData()[rhs_dims_count - 3];
    if (rhs_one == 1) {
      int32_t* lhs_dims = orig_lhs_shape.DimsData();
      int32_t* rhs_dims = orig_rhs_shape.DimsData();
      RuntimeShape tmp_l(lhs_dims_count - 1, lhs_dims);
      tmp_l.SetDim(lhs_dims_count - 3,
                   lhs_dims[lhs_dims_count - 3] * lhs_dims[lhs_dims_count - 2]);
      tmp_l.SetDim(lhs_dims_count - 2, lhs_dims[lhs_dims_count - 1]);
      orig_lhs_shape.ReplaceWith(tmp_l.DimensionsCount(), tmp_l.DimsData());
      RuntimeShape tmp_r(rhs_dims_count - 1, orig_rhs_shape.DimsData());
      tmp_r.SetDim(rhs_dims_count - 3, rhs_dims[rhs_dims_count - 2]);
      tmp_r.SetDim(rhs_dims_count - 2, rhs_dims[rhs_dims_count - 1]);
      orig_rhs_shape.ReplaceWith(tmp_r.DimensionsCount(), tmp_r.DimsData());
      rhs_dims_count = orig_rhs_shape.DimensionsCount();
      lhs_dims_count = orig_lhs_shape.DimensionsCount();
    }
  }

  TfLiteEvalTensor* rhs_tensor = adj_y ? const_cast<TfLiteEvalTensor*>(rhs)
                                       : op_data->rhs_transposed_tensor;
  TfLiteEvalTensor* lhs_tensor = adj_x ? op_data->lhs_transposed_tensor
                                       : const_cast<TfLiteEvalTensor*>(lhs);
  TF_LITE_ENSURE(context, rhs_tensor != nullptr);
  TF_LITE_ENSURE(context, lhs_tensor != nullptr);
#if GRAPH_OPT_ENABLE
  bool rhs_in_ddr = false;
  bool lhs_in_ddr = false;
#endif
  if (!adj_y) {
#if GRAPH_OPT_ENABLE
    // The producer of the rhs wrote the transposed copy itself (graph_plan.h).
    const bool ready =
        gplan::TransposedReady(node->inputs->data[kInputRhsTensor]);
    rhs_in_ddr = ready;
#else
    const bool ready = false;
#endif
    // TODO(b/154760341): Constant tensors should already be transposed, but
    // we transpose once if necessary for now.
    if (!ready &&
        !(op_data->rhs_is_constant_tensor && op_data->rhs_is_transposed)) {
      TransposeRowsColumns(*rhs, rhs_tensor);
      op_data->rhs_is_transposed = true;
    }
  }
#if GRAPH_OPT_ENABLE
  else {
    rhs_in_ddr = gplan::InDdrPrefix(
        node->inputs->data[kInputRhsTensor],
        static_cast<size_t>(orig_rhs_shape.FlatSize()));
  }
#endif
  if (adj_x) {
    TransposeRowsColumns(*lhs, lhs_tensor);
  }
#if GRAPH_OPT_ENABLE
  else {
    lhs_in_ddr = gplan::InDdrPrefix(
        node->inputs->data[kInputLhsTensor],
        static_cast<size_t>(orig_lhs_shape.FlatSize()));
  }
#endif
  RuntimeShape rhs_shape =
      adj_y ? orig_rhs_shape : SwapRowColumnDims(orig_rhs_shape);
  RuntimeShape lhs_shape =
      adj_x ? orig_lhs_shape : SwapRowColumnDims(orig_lhs_shape);

  switch (lhs->type) {
    case kTfLiteFloat32:
      // Note we pass RHS args first, LHS args second. See note above.
      reference_ops::BatchMatMul(
          rhs_shape, tflite::micro::GetTensorData<float>(rhs_tensor), lhs_shape,
          tflite::micro::GetTensorData<float>(lhs_tensor),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<float>(output));
      break;
    case kTfLiteInt8: {
#if GRAPH_OPT_ENABLE && NPU_ENABLE
      {
        const int chain_out = node->outputs->data[kOutputTensor];
        const int chain_in = node->inputs->data[kInputLhsTensor];
        attn::MarkVirtual(chain_out, false);
        // First BATCH_MATMUL of an attention block: hand the scores on.
        if (!adj_x &&
            gplan::RoleOf(context, chain_out) == gplan::kChainScores) {
          attn::BeginCapture();
          {
            NpuPromiseScope promises;
            if (lhs_in_ddr) {
              npu_promise_in_ddr(
                  tflite::micro::GetTensorData<int8_t>(lhs_tensor));
            }
            if (rhs_in_ddr) {
              npu_promise_in_ddr(
                  tflite::micro::GetTensorData<int8_t>(rhs_tensor));
            }
            TF_LITE_ENSURE_OK(
                context, EvalInt8(context, *op_data, lhs_shape, *lhs_tensor,
                                  rhs_shape, *rhs_tensor,
                                  tflite::micro::GetTensorShape(output), output));
          }
          // In the reference call the operands are swapped: see EvalInt8.
          const int8_t* q = tflite::micro::GetTensorData<int8_t>(lhs_tensor);
          const int8_t* k = tflite::micro::GetTensorData<int8_t>(rhs_tensor);
          const size_t q_bytes = static_cast<size_t>(lhs_shape.FlatSize());
          const size_t k_bytes = static_cast<size_t>(rhs_shape.FlatSize());
          if (attn::EndCapture(chain_out, q, q_bytes, k, k_bytes)) {
            // The scores are computed by the last BATCH_MATMUL: keep a copy
            // of an operand that some node in between writes over.
            if (gplan::ChainOverwrites(context, chain_out, q, q_bytes)) {
              attn::Keep(0);
            }
            if (gplan::ChainOverwrites(context, chain_out, k, k_bytes)) {
              attn::Keep(1);
            }
            attn::MarkVirtual(chain_out, true);
            gplan::SetPeriod(chain_out, 0);
            gplan::SetGroupRep(chain_out, 0, 0);
            return kTfLiteOk;
          }
          // could not be captured: evaluated normally below
        }
        // Last BATCH_MATMUL: its lhs is the pending softmax output.
        if (attn::PendingProbs(chain_in)) {
          if (!adj_x) {
            // With a transpose/reshape chain behind this node, the NPU writes
            // the end of that chain ([row][head][d]) into an alias buffer.
            const RuntimeShape os = tflite::micro::GetTensorShape(output);
            int8_t* merged = nullptr;
            bool to_x_store = false;
            if (merge_end >= 0 && os.DimensionsCount() == 4 &&
                os.Dims(0) == 1) {
              merged = gplan::SlotBuffer(gplan::kMergeSlot,
                                         static_cast<size_t>(os.FlatSize()));
              to_x_store = (NPU_REV >= 15) && merged != nullptr &&
                           gplan::XStoreTensor() < 0 &&
                           gplan::MergeToXStoreCandidate(context, merge_end);
            }
            attn::BeginExec(merged, os.DimensionsCount() == 4
                                        ? os.Dims(1) * os.Dims(3)
                                        : 0,
                            static_cast<size_t>(os.FlatSize()), to_x_store);
            {
              NpuPromiseScope promises;
              if (rhs_in_ddr) {
                npu_promise_in_ddr(
                    tflite::micro::GetTensorData<int8_t>(rhs_tensor));
              }
              TF_LITE_ENSURE_OK(
                  context,
                  EvalInt8(context, *op_data, lhs_shape, *lhs_tensor, rhs_shape,
                           *rhs_tensor, tflite::micro::GetTensorShape(output),
                           output));
            }
            if (attn::EndExec()) {
              gplan::SetPeriod(chain_out, 0);
              gplan::SetGroupRep(chain_out, 0, 0);
              if (attn::ExecInXStore()) {
                gplan::SetVirtual(merge_end);
                gplan::SetXCopy(merge_end, os.Dims(2), os.Dims(1) * os.Dims(3),
                                attn::kAttnXStoreBase);
                gplan::SetProvided(merge_end);
                gplan::SetVirtual(chain_out);
              } else if (attn::ExecWasMerged()) {
                gplan::SetAlias(merge_end, merged);
                gplan::SetInDdrPrefix(merge_end,
                                      static_cast<uint32_t>(os.FlatSize()));
                gplan::SetProvided(merge_end);
                gplan::SetVirtual(chain_out);
              }
              return kTfLiteOk;
            }
          }
          // the NPU could not take it: compute the probabilities for real
          attn::MaterializeProbs(
              tflite::micro::GetTensorData<int8_t>(lhs_tensor),
              static_cast<size_t>(lhs_shape.FlatSize()));
          lhs_in_ddr = false;
        }
      }
#endif  // GRAPH_OPT_ENABLE && NPU_ENABLE
#if GRAPH_OPT_ENABLE
      const int out_index = node->outputs->data[kOutputTensor];
      gplan::SetPeriod(out_index, 0);
      gplan::SetGroupRep(out_index, 0, 0);
      if (!adj_x) {
        // LHS is row-major [..., A, B]; lhs_shape is its swapped view
        // [..., B, A]. If the LHS repeats with a period that divides B, all
        // A rows of each matrix are the same row, so every output row of a
        // matrix is the same too: compute one row per matrix and fan it out.
        static int8_t one_row[4096];
        const int rank = lhs_shape.DimensionsCount();
        const int rows_a = lhs_shape.Dims(rank - 1);
        const int cols_b = lhs_shape.Dims(rank - 2);
        const RuntimeShape out_shape = tflite::micro::GetTensorShape(output);
        const int out_rank = out_shape.DimensionsCount();
        const int cols_c = out_shape.Dims(out_rank - 1);
        const size_t out_total = static_cast<size_t>(out_shape.FlatSize());
        const uint32_t p = gplan::Period(node->inputs->data[kInputLhsTensor]);
        if (p > 0 && cols_b % static_cast<int>(p) == 0 && rows_a > 1 &&
            out_shape.Dims(out_rank - 2) == rows_a &&
            out_total / rows_a <= sizeof(one_row)) {
          RuntimeShape lhs_one(lhs_shape);
          lhs_one.SetDim(rank - 1, 1);
          RuntimeShape out_one(out_shape);
          out_one.SetDim(out_rank - 2, 1);
          TfLiteEvalTensor out_tensor = *output;
          out_tensor.data.int8 = one_row;
          {
#if NPU_ENABLE
            NpuPromiseScope promises;
            if (lhs_in_ddr) {
              npu_promise_in_ddr(
                  tflite::micro::GetTensorData<int8_t>(lhs_tensor));
            }
            if (rhs_in_ddr) {
              npu_promise_in_ddr(
                  tflite::micro::GetTensorData<int8_t>(rhs_tensor));
            }
#endif
            TF_LITE_ENSURE_OK(
                context, EvalInt8(context, *op_data, lhs_one, *lhs_tensor,
                                  rhs_shape, *rhs_tensor, out_one, &out_tensor));
          }
          int8_t* out = tflite::micro::GetTensorData<int8_t>(output);
          const size_t matrices = out_total / rows_a / cols_c;
          for (size_t m = 0; m < matrices; ++m) {
            for (int a = 0; a < rows_a; ++a) {
              memcpy(out + (m * rows_a + a) * cols_c, one_row + m * cols_c,
                     static_cast<size_t>(cols_c));
            }
          }
          gplan::SetGroupRep(out_index, static_cast<uint32_t>(cols_c),
                             static_cast<uint32_t>(rows_a));
          return kTfLiteOk;
        }
      }
#endif  // GRAPH_OPT_ENABLE
#if GRAPH_OPT_ENABLE && NPU_ENABLE
      NpuPromiseScope promises;
      if (lhs_in_ddr) {
        npu_promise_in_ddr(tflite::micro::GetTensorData<int8_t>(lhs_tensor));
      }
      if (rhs_in_ddr) {
        npu_promise_in_ddr(tflite::micro::GetTensorData<int8_t>(rhs_tensor));
      }
#endif
      return EvalInt8(context, *op_data, lhs_shape, *lhs_tensor, rhs_shape,
                      *rhs_tensor, tflite::micro::GetTensorShape(output),
                      output);
    }
    case kTfLiteInt16:
      return EvalInt16(context, *op_data, lhs_shape, *lhs_tensor, rhs_shape,
                       *rhs_tensor, tflite::micro::GetTensorShape(output),
                       output);
    default:
      MicroPrintf("BATCH_MATMUL doesn't support input type %s",
                  TfLiteTypeGetName(lhs->type));
      return kTfLiteError;
  }
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration Register_BATCH_MATMUL() {
  return tflite::micro::RegisterOp(BatchMatMulInit, BatchMatMulPrepare,
                                   BatchMatMulEval);
}

}  // namespace tflite
