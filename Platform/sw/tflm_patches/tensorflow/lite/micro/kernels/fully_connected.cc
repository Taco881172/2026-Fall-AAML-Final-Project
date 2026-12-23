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

#include "tensorflow/lite/micro/kernels/fully_connected.h"

#include "graph_plan.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/reference/fully_connected.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {
namespace {

#if GRAPH_OPT_ENABLE && NPU_ENABLE && NPU_REV >= 22
// A layer with fewer than four outputs (the classifier) on the NPU, whose
// jobs have a multiple of four: kept at Prepare with its weights and bias
// filled up with zeros to four outputs. The extra results land in the
// padding of the output tensor's buffer (the arena rounds sizes up to 16).
struct PaddedLayer {
  const int8_t* filter;   // the model's weights: the key
  const int8_t* weights;  // 4 x accum_depth
  const int32_t* bias;    // 4
};
PaddedLayer padded_layers[4];
int padded_next = 0;

const PaddedLayer* PaddedFor(const int8_t* filter) {
  for (const PaddedLayer& p : padded_layers) {
    if (p.filter == filter && filter != nullptr) return &p;
  }
  return nullptr;
}
void PlanPadded(TfLiteContext* context, const int8_t* filter,
                const int32_t* bias, int out_depth, int accum_depth) {
  if (out_depth >= 4 || out_depth < 1 || (accum_depth & 3) != 0) return;
  const size_t w_bytes = static_cast<size_t>(4) * accum_depth;
  int8_t* w = static_cast<int8_t*>(
      context->AllocatePersistentBuffer(context, w_bytes + 4 * sizeof(int32_t)));
  if (w == nullptr) return;
  int32_t* b = reinterpret_cast<int32_t*>(w + w_bytes);
  memset(w, 0, w_bytes);
  memcpy(w, filter, static_cast<size_t>(out_depth) * accum_depth);
  for (int i = 0; i < 4; ++i) {
    b[i] = (bias != nullptr && i < out_depth) ? bias[i] : 0;
  }
  PaddedLayer* p = nullptr;
  for (PaddedLayer& q : padded_layers) {
    if (q.filter == filter) p = &q;   // (the same model set up again)
  }
  if (p == nullptr) {
    p = &padded_layers[padded_next];
    padded_next = (padded_next + 1) % 4;
  }
  p->filter = filter;
  p->weights = w;
  p->bias = b;
}
#endif

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context,
                                           sizeof(OpDataFullyConnected));
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  TFLITE_DCHECK(node->user_data != nullptr);
  TFLITE_DCHECK(node->builtin_data != nullptr);

  auto* data = static_cast<OpDataFullyConnected*>(node->user_data);
  const auto params =
      static_cast<const TfLiteFullyConnectedParams*>(node->builtin_data);

  TfLiteTensor* input =
      micro_context->AllocateTempInputTensor(node, kFullyConnectedInputTensor);
  TF_LITE_ENSURE(context, input != nullptr);
  TfLiteTensor* filter = micro_context->AllocateTempInputTensor(
      node, kFullyConnectedWeightsTensor);
  TF_LITE_ENSURE(context, filter != nullptr);
  TfLiteTensor* bias =
      micro_context->AllocateTempInputTensor(node, kFullyConnectedBiasTensor);
  TfLiteTensor* output = micro_context->AllocateTempOutputTensor(
      node, kFullyConnectedOutputTensor);
  TF_LITE_ENSURE(context, output != nullptr);
  TF_LITE_ENSURE_TYPES_EQ(context, input->type, output->type);

  if (filter->type == kTfLiteInt4) {
    int filter_size =
        RuntimeShape(filter->dims->size,
                     reinterpret_cast<const int32_t*>(filter->dims->data))
            .FlatSize();
    context->RequestScratchBufferInArena(context, filter_size,
                                         &data->filter_buffer_index);
  }

  TF_LITE_ENSURE_OK(context, CalculateOpDataFullyConnected(
                                 context, params->activation, input->type,
                                 input, filter, bias, output, data));

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(filter);
  if (bias != nullptr) {
    micro_context->DeallocateTempTfLiteTensor(bias);
  }
  micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
#if GRAPH_OPT_ENABLE
  if (gplan::IsDead(context, node)) return kTfLiteOk;  // nobody reads it
#endif  // GRAPH_OPT_ENABLE
  TFLITE_DCHECK(node->builtin_data != nullptr);
  const auto* params =
      static_cast<const TfLiteFullyConnectedParams*>(node->builtin_data);

  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kFullyConnectedInputTensor);
  const TfLiteEvalTensor* filter =
      tflite::micro::GetEvalInput(context, node, kFullyConnectedWeightsTensor);
  const TfLiteEvalTensor* bias =
      tflite::micro::GetEvalInput(context, node, kFullyConnectedBiasTensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kFullyConnectedOutputTensor);

  TFLITE_DCHECK(node->user_data != nullptr);

  const auto& data =
      *(static_cast<const OpDataFullyConnected*>(node->user_data));

  // Checks in Prepare ensure input, output and filter types are all the same.
  switch (input->type) {
    case kTfLiteFloat32: {
      tflite::reference_ops::FullyConnected(
          FullyConnectedParamsFloat(params->activation),
          tflite::micro::GetTensorShape(input),
          tflite::micro::GetTensorData<float>(input),
          tflite::micro::GetTensorShape(filter),
          tflite::micro::GetTensorData<float>(filter),
          tflite::micro::GetTensorShape(bias),
          tflite::micro::GetOptionalTensorData<float>(bias),
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<float>(output));
      break;
    }

    case kTfLiteInt8: {
      switch (filter->type) {
        case kTfLiteInt8: {
          const FullyConnectedParams op_params =
              FullyConnectedParamsQuantized(data);
          const int8_t* filter_data =
              tflite::micro::GetTensorData<int8_t>(filter);
          const int32_t* bias_data =
              tflite::micro::GetOptionalTensorData<int32_t>(bias);
          int8_t* out_data = tflite::micro::GetTensorData<int8_t>(output);
          const int8_t* in_data = tflite::micro::GetTensorData<int8_t>(input);
#if GRAPH_OPT_ENABLE
          {
            const int out_index = node->outputs->data[kFullyConnectedOutputTensor];
            const int in_index = node->inputs->data[kFullyConnectedInputTensor];
            gplan::ResetForm(out_index);
            // Head of a reshape/transpose chain into a BATCH_MATMUL?
            gplan::SplitRole split;
            const bool has_split =
                gplan::SplitRoleOf(context, out_index, &split);
            if (has_split) {
              gplan::ResetForm(split.end_tensor);
              gplan::SetPeriod(split.end_tensor, 0);
            }

            const RuntimeShape filter_shape = tflite::micro::GetTensorShape(filter);
            const RuntimeShape out_shape = tflite::micro::GetTensorShape(output);
            const int accum_depth =
                filter_shape.Dims(filter_shape.DimensionsCount() - 1);
            const int out_depth = out_shape.Dims(out_shape.DimensionsCount() - 1);
            const int batches = out_shape.FlatSize() / out_depth;
            const uint32_t p = gplan::Period(in_index);
            // Rows that anything will read (see Prepare's declaration).
            const uint32_t prefix = gplan::NeededPrefix(context, node);
            int rows = batches;
            if (prefix != 0) {
              const int needed_rows =
                  static_cast<int>((prefix + out_depth - 1) / out_depth);
              if (needed_rows < rows) rows = needed_rows;
            }
            // Every batch row of the input is the same row?
            const bool one_row =
                p > 0 && accum_depth % static_cast<int>(p) == 0 && rows > 1;
            if (one_row) {
#if NPU_ENABLE
              // rev 8: the only reader is the residual ADD right after this
              // node: leave the layer to it, with the one input row loaded
              // into every lane (npu_api.h, x_broadcast), so the ADD runs
              // in the layer's epilogue (fast_kernel.h, TryNpuFcResAdd).
              if (NPU_REV >= 8 && rows == batches &&
                  op_params.weights_offset == 0 &&
                  batches <= NPU_EW_MAX_ROWS &&
                  out_depth <= NPU_FC_MAX_OUTC &&
                  out_depth <= NPU_EW_MAX_COLS &&
                  gplan::YStoreCandidate(context, out_index)) {
                NpuFcJob job;
                job.input = gplan::PrefixOf(in_index, input,
                                            static_cast<size_t>(accum_depth));
                job.filter = filter_data;
                job.bias = bias_data;
                job.output = out_data;
                job.rows = batches;
                job.accum_depth = accum_depth;
                job.out_depth = out_depth;
                job.input_offset = op_params.input_offset;
                job.output_multiplier = op_params.output_multiplier;
                job.output_shift = op_params.output_shift;
                job.output_offset = op_params.output_offset;
                job.activation_min = op_params.quantized_activation_min;
                job.activation_max = op_params.quantized_activation_max;
                job.x_broadcast = true;
                if (npu_fc_supported(job)) {
                  gplan::SetPeriod(out_index, 0);
                  gplan::SetVirtual(out_index);
                  gplan::SetYStoreDeferred(
                      out_index, job, /*x_in_store=*/false,
                      gplan::InDdrPrefix(in_index,
                                         static_cast<size_t>(accum_depth)));
                  break;
                }
              }
#endif  // NPU_ENABLE
              // Compute one output row with the normal routine; the others
              // are copies of it.
              const int32_t in_dims[2] = {1, accum_depth};
              const int32_t out_dims[2] = {1, out_depth};
              in_data = gplan::PrefixOf(in_index, input,
                                        static_cast<size_t>(accum_depth));
              tflite::reference_integer_ops::FullyConnected(
                  op_params, RuntimeShape(2, in_dims), in_data, filter_shape,
                  filter_data, tflite::micro::GetTensorShape(bias), bias_data,
                  RuntimeShape(2, out_dims), out_data);
              if (rows == batches &&
                  gplan::ConsumersAware(context, out_index)) {
                gplan::SetCompact(out_index, static_cast<uint32_t>(out_depth));
              } else {
                gplan::Replicate(out_data, static_cast<size_t>(out_depth),
                                 static_cast<size_t>(rows) * out_depth);
                gplan::SetPeriod(out_index,
                                 rows == batches
                                     ? static_cast<uint32_t>(out_depth)
                                     : 0);
              }
              break;
            }
            gplan::SetPeriod(out_index, 0);
#if NPU_ENABLE
            // x is still in the NPU: the layer before left it there
            // (graph_plan.h, X store).
            if (gplan::XStoreTensor() == in_index && in_index >= 0 &&
                rows >= 1 && rows <= batches && !has_split &&
                op_params.weights_offset == 0) {
              int x_rows = 0, x_cols = 0;
              gplan::XStoreShape(&x_rows, &x_cols);
              NpuFcJob job;
              job.input = nullptr;
              job.filter = filter_data;
              job.bias = bias_data;
              job.output = out_data;
              job.rows = rows;
              job.accum_depth = accum_depth;
              job.out_depth = out_depth;
              job.input_offset = op_params.input_offset;
              job.output_multiplier = op_params.output_multiplier;
              job.output_shift = op_params.output_shift;
              job.output_offset = op_params.output_offset;
              job.activation_min = op_params.quantized_activation_min;
              job.activation_max = op_params.quantized_activation_max;
              job.x_compacted = gplan::XStoreCompacted();
              if (gplan::XStorePermuted()) gplan::UseFfnOrder(&job);
              if (x_rows == rows && x_cols == accum_depth &&
                  npu_fc_supported(job)) {
                // also read only by the ADD after it? (Y store, below)
                const bool keep_y = rows <= NPU_EW_MAX_ROWS &&
                                    out_depth <= NPU_FC_MAX_OUTC &&
                                    out_depth <= NPU_EW_MAX_COLS &&
                                    gplan::YStoreCandidate(context, out_index);
                if (keep_y && NPU_REV >= 6) {
                  // the ADD after this runs both (graph_plan.h, deferred)
                  gplan::ConsumeXStore(in_index);
                  gplan::SetVirtual(out_index);
                  gplan::SetYStoreDeferred(out_index, job, /*x_in_store=*/true,
                                           /*input_in_ddr=*/false);
                  break;
                }
                npu_fc_run(job, keep_y, /*x_in_store=*/true);
                gplan::ConsumeXStore(in_index);
                if (keep_y) {
                  gplan::SetVirtual(out_index);
                  gplan::SetYStore(out_index, rows, out_depth);
                } else if (rows == batches) {
                  gplan::SetInDdr(out_index);
                } else {
                  gplan::SetInDdrPrefix(
                      out_index,
                      static_cast<uint32_t>(rows) *
                          static_cast<uint32_t>(out_depth));
                }
                break;
              }
            }
#endif  // NPU_ENABLE
            const size_t x_bytes =
                static_cast<size_t>(rows) * static_cast<size_t>(accum_depth);
            in_data = rows == batches
                          ? gplan::FullDataOf(in_index, input)
                          : gplan::PrefixOf(in_index, input, x_bytes);
#if NPU_ENABLE
            // An input the NPU wrote itself needs no write-back walk.
            NpuPromiseScope promises;
            if (gplan::InDdrPrefix(in_index, x_bytes)) {
              npu_promise_in_ddr(in_data);
            }
            *npu_last_fc_output() = nullptr;
            // x is already in the X store (the LayerNorm tail put it there):
            // the word it starts at, else -1
            int x_base = -1;
            if (NPU_REV >= 7 && rows >= 1 && rows <= batches &&
                op_params.weights_offset == 0) {
              int base = 0;
              if (gplan::XCopy(in_index, rows, accum_depth, &base)) {
                x_base = base;
              }
            }
#endif

            if (has_split && rows == batches &&
                split.heads * split.depth == out_depth) {
              // The BATCH_MATMUL's other operand is one repeated value: it
              // only needs the column sums of this output (graph_plan.h).
              if (split.bmm_operand == 1 && !split.bmm_adj_x &&
                  !split.bmm_adj_y && gplan::Period(split.bmm_lhs) == 1 &&
                  gplan::MergeEndOf(context, split.bmm_out) >= 0 &&
                  out_depth <= gplan::kMaxColumnSums && batches <= 257) {
#if NPU_ENABLE
                // The NPU sums every output channel on the side: run the
                // layer there without writing the output at all.
                NpuFcJob sum_job;
                sum_job.input = in_data;
                sum_job.filter = filter_data;
                sum_job.bias = bias_data;
                sum_job.output = out_data;
                sum_job.rows = batches;
                sum_job.accum_depth = accum_depth;
                sum_job.out_depth = out_depth;
                sum_job.input_offset = op_params.input_offset;
                sum_job.output_multiplier = op_params.output_multiplier;
                sum_job.output_shift = op_params.output_shift;
                sum_job.output_offset = op_params.output_offset;
                sum_job.activation_min = op_params.quantized_activation_min;
                sum_job.activation_max = op_params.quantized_activation_max;
                if (NPU_REV >= 2 && op_params.weights_offset == 0 &&
                    npu_fc_supported(sum_job) &&
                    npu_fc_colsums_supported(sum_job)) {
                  npu_fc_run_colsums(sum_job, nullptr, x_base,
                                     /*read_out=*/false);
                  if (x_base >= 0) gplan::KeepXCopy();
                  gplan::SetColumnSumsInNpu(split.end_tensor, out_depth);
                  gplan::SetProvided(split.end_tensor);
                  gplan::SetVirtual(out_index);
                  break;
                }
#endif  // NPU_ENABLE
                const int32_t in_dims[2] = {batches, accum_depth};
                const int32_t out_dims[2] = {batches, out_depth};
                tflite::reference_integer_ops::FullyConnected(
                    op_params, RuntimeShape(2, in_dims), in_data, filter_shape,
                    filter_data, tflite::micro::GetTensorShape(bias),
                    bias_data, RuntimeShape(2, out_dims), out_data);
                gplan::SumColumns(out_data, batches, out_depth,
                                  gplan::ColumnSumBuffer());
                gplan::SetColumnSums(split.end_tensor, out_depth);
                gplan::SetProvided(split.end_tensor);
                break;
              }
#if NPU_ENABLE
              // Write what the nodes after this one would make of the output,
              // straight from the NPU:
              //  - rhs of a BATCH_MATMUL that transposes it: RESHAPE +
              //    TRANSPOSE + that transposition, into the BATCH_MATMUL's
              //    own buffer;
              //  - otherwise RESHAPE + TRANSPOSE, into an alias buffer.
              const size_t out_bytes = static_cast<size_t>(batches) * out_depth;
              int8_t* transposed =
                  (NPU_REV >= 2 && split.bmm_operand == 1 && !split.bmm_adj_y)
                      ? gplan::TransposedBuffer(split.end_tensor, out_bytes)
                      : nullptr;
              int8_t* dst = transposed != nullptr
                                ? transposed
                                : gplan::SlotBuffer(split.slot, out_bytes);
              NpuFcJob job;
              job.input = in_data;
              job.filter = filter_data;
              job.bias = bias_data;
              job.output = dst;
              job.rows = batches;
              job.accum_depth = accum_depth;
              job.out_depth = out_depth;
              job.input_offset = op_params.input_offset;
              job.output_multiplier = op_params.output_multiplier;
              job.output_shift = op_params.output_shift;
              job.output_offset = op_params.output_offset;
              job.activation_min = op_params.quantized_activation_min;
              job.activation_max = op_params.quantized_activation_max;
              if (dst != nullptr && op_params.weights_offset == 0 &&
                  npu_fc_supported(job) &&
                  npu_fc_split_supported(job, split.heads, split.depth, dst)) {
                npu_fc_run_split(job, split.heads, split.depth, dst,
                                 transposed != nullptr, x_base);
                if (x_base >= 0) gplan::KeepXCopy();
                if (transposed != nullptr) {
                  gplan::SetTransposedReady(split.end_tensor);
                } else {
                  gplan::SetAlias(split.end_tensor, dst);
                  gplan::SetInDdrPrefix(split.end_tensor,
                                        static_cast<uint32_t>(out_bytes));
                }
                gplan::SetProvided(split.end_tensor);
                gplan::SetVirtual(out_index);
                break;
              }
#endif  // NPU_ENABLE
            }
#if NPU_ENABLE
            // Only the x of the FULLY_CONNECTED right after this node: leave
            // it in the NPU's X store, where that layer reads it (graph_plan.h).
            if (rows >= 1 && rows <= batches && !has_split &&
                op_params.weights_offset == 0 &&
                gplan::XStoreTensor() < 0 &&
                gplan::XStoreCandidate(context, out_index)) {
              NpuFcJob job;
              job.input = in_data;
              job.filter = filter_data;
              job.bias = bias_data;
              job.output = out_data;
              job.rows = rows;
              job.accum_depth = accum_depth;
              job.out_depth = out_depth;
              job.input_offset = op_params.input_offset;
              job.output_multiplier = op_params.output_multiplier;
              job.output_shift = op_params.output_shift;
              job.output_offset = op_params.output_offset;
              job.activation_min = op_params.quantized_activation_min;
              job.activation_max = op_params.quantized_activation_max;
              if (npu_fc_supported(job) && npu_fc_to_x_supported(job)) {
                int8_t zval = -128;
                const bool want_compact =
                    gplan::XStoreCompactInfo(context, out_index, &zval);
                // the same layer with its output channels in another order
                // (graph_plan.h, UseFfnOrder); `job` stays the plain one
                NpuFcJob run_job = job;
                const bool permuted =
                    want_compact && gplan::UseFfnOrder(&run_job);
                const bool did_compact = npu_fc_run_to_x(
                    run_job, x_base >= 0 && x_base == npu_fc_to_x_base(job),
                    want_compact, zval);
                gplan::SetVirtual(out_index);
                gplan::SetXStore(out_index, job, did_compact);
                gplan::SetXStorePermuted(permuted);
                break;
              }
            }
            // Read only by the ADD right after this node (a residual
            // connection): leave the result in the NPU, where that ADD reads
            // it (graph_plan.h, Y store).
            if (rows >= 1 && rows <= batches && !has_split &&
                op_params.weights_offset == 0 &&
                rows <= NPU_EW_MAX_ROWS && out_depth <= NPU_FC_MAX_OUTC &&
                out_depth <= NPU_EW_MAX_COLS &&
                gplan::YStoreCandidate(context, out_index)) {
              NpuFcJob job;
              job.input = in_data;
              job.filter = filter_data;
              job.bias = bias_data;
              job.output = out_data;
              job.rows = rows;
              job.accum_depth = accum_depth;
              job.out_depth = out_depth;
              job.input_offset = op_params.input_offset;
              job.output_multiplier = op_params.output_multiplier;
              job.output_shift = op_params.output_shift;
              job.output_offset = op_params.output_offset;
              job.activation_min = op_params.quantized_activation_min;
              job.activation_max = op_params.quantized_activation_max;
              if (npu_fc_supported(job)) {
                gplan::SetVirtual(out_index);
                if (NPU_REV >= 6) {
                  // the ADD after this runs both (graph_plan.h, deferred)
                  gplan::SetYStoreDeferred(
                      out_index, job,
                      /*x_in_store=*/x_base >= 0,
                      x_base < 0 && gplan::InDdrPrefix(in_index, x_bytes),
                      x_base >= 0 ? x_base : 0);
                  break;
                }
                npu_fc_run(job, /*keep_y=*/true);
                gplan::SetYStore(out_index, rows, out_depth);
                break;
              }
            }
#endif  // NPU_ENABLE
            // Plain output (whole layer or needed leading rows).
#if NPU_ENABLE
            if (x_base >= 0 && rows >= 1 && rows <= batches && !has_split &&
                op_params.weights_offset == 0) {
              NpuFcJob job;
              job.input = in_data;
              job.filter = filter_data;
              job.bias = bias_data;
              job.output = out_data;
              job.rows = rows;
              job.accum_depth = accum_depth;
              job.out_depth = out_depth;
              job.input_offset = op_params.input_offset;
              job.output_multiplier = op_params.output_multiplier;
              job.output_shift = op_params.output_shift;
              job.output_offset = op_params.output_offset;
              job.activation_min = op_params.quantized_activation_min;
              job.activation_max = op_params.quantized_activation_max;
              if (npu_fc_supported(job)) {
                npu_fc_run(job, /*keep_y=*/false, /*x_in_store=*/true, x_base);
                gplan::KeepXCopy();
                if (rows == batches) {
                  gplan::SetInDdr(out_index);
                } else {
                  gplan::SetInDdrPrefix(
                      out_index,
                      static_cast<uint32_t>(rows) *
                          static_cast<uint32_t>(out_depth));
                }
                break;
              }
            }
#endif
#if NPU_ENABLE && NPU_REV >= 22
            if (rows == 1 && batches == 1 && !has_split && out_depth < 4 &&
                op_params.weights_offset == 0) {
              const PaddedLayer* p4 = PaddedFor(filter_data);
              if (p4 != nullptr) {
                NpuFcJob job;
                job.input = in_data;
                job.filter = p4->weights;
                job.bias = p4->bias;
                job.output = out_data;
                job.rows = 1;
                job.accum_depth = accum_depth;
                job.out_depth = 4;
                job.input_offset = op_params.input_offset;
                job.output_multiplier = op_params.output_multiplier;
                job.output_shift = op_params.output_shift;
                job.output_offset = op_params.output_offset;
                job.activation_min = op_params.quantized_activation_min;
                job.activation_max = op_params.quantized_activation_max;
                if (npu_fc_supported(job)) {
                  npu_clean_range(p4->weights,
                                  static_cast<size_t>(4) * accum_depth + 16);
                  npu_clean_range(p4->bias, 16);
                  npu_fc_run(job);
                  gplan::SetInDdr(out_index);
                  break;
                }
              }
            }
#endif
            if (rows < batches) {
              const int32_t in_dims[2] = {rows, accum_depth};
              const int32_t out_dims[2] = {rows, out_depth};
              tflite::reference_integer_ops::FullyConnected(
                  op_params, RuntimeShape(2, in_dims), in_data, filter_shape,
                  filter_data, tflite::micro::GetTensorShape(bias), bias_data,
                  RuntimeShape(2, out_dims), out_data);
            } else {
              tflite::reference_integer_ops::FullyConnected(
                  op_params, tflite::micro::GetTensorShape(input), in_data,
                  tflite::micro::GetTensorShape(filter), filter_data,
                  tflite::micro::GetTensorShape(bias), bias_data,
                  tflite::micro::GetTensorShape(output), out_data);
            }
#if NPU_ENABLE
            // (the matrix engine wrote it straight to DDR)
            if (*npu_last_fc_output() == out_data) {
              if (rows == batches) {
                gplan::SetInDdr(out_index);
              } else {
                gplan::SetInDdrPrefix(
                    out_index,
                    static_cast<uint32_t>(rows) *
                        static_cast<uint32_t>(out_depth));
              }
            }
#endif
            break;
          }
#endif  // GRAPH_OPT_ENABLE
          tflite::reference_integer_ops::FullyConnected(
              op_params, tflite::micro::GetTensorShape(input), in_data,
              tflite::micro::GetTensorShape(filter), filter_data,
              tflite::micro::GetTensorShape(bias), bias_data,
              tflite::micro::GetTensorShape(output),
              tflite::micro::GetTensorData<int8_t>(output));
          break;
        }
        case kTfLiteInt4: {
          int8_t* unpacked_filter_data = static_cast<int8_t*>(
              context->GetScratchBuffer(context, data.filter_buffer_index));
          tflite::reference_integer_ops::FullyConnectedWithPackedInt4Weights(
              FullyConnectedParamsQuantized(data),
              tflite::micro::GetTensorShape(input),
              tflite::micro::GetTensorData<int8_t>(input),
              tflite::micro::GetTensorShape(filter),
              tflite::micro::GetTensorData<int8_t>(filter),
              unpacked_filter_data, tflite::micro::GetTensorShape(bias),
              tflite::micro::GetOptionalTensorData<int32_t>(bias),
              tflite::micro::GetTensorShape(output),
              tflite::micro::GetTensorData<int8_t>(output));
          break;
        }
        default: {
          MicroPrintf("Filter type %s (%d) not supported.",
                      TfLiteTypeGetName(filter->type), input->type);
          return kTfLiteError;
        }
      }
      break;
    }

    case kTfLiteInt16: {
      switch (filter->type) {
        case kTfLiteInt8: {
          tflite::reference_integer_ops::FullyConnected(
              FullyConnectedParamsQuantized(data),
              tflite::micro::GetTensorShape(input),
              tflite::micro::GetTensorData<int16_t>(input),
              tflite::micro::GetTensorShape(filter),
              tflite::micro::GetTensorData<int8_t>(filter),
              tflite::micro::GetTensorShape(bias),
              tflite::micro::GetOptionalTensorData<int64_t>(bias),
              tflite::micro::GetTensorShape(output),
              tflite::micro::GetTensorData<int16_t>(output));
          break;
        }
        default: {
          MicroPrintf("Filter type %s (%d) not supported.",
                      TfLiteTypeGetName(filter->type), input->type);
          return kTfLiteError;
        }
      }
      break;
    }

    default: {
      MicroPrintf("Input type %s (%d) not supported.",
                  TfLiteTypeGetName(input->type), input->type);
      return kTfLiteError;
    }
  }
  return kTfLiteOk;
}

TfLiteStatus PrepareWithPlan(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_STATUS(Prepare(context, node));
#if GRAPH_OPT_ENABLE
  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* input =
      micro_context->AllocateTempInputTensor(node, kFullyConnectedInputTensor);
  TfLiteTensor* filter = micro_context->AllocateTempInputTensor(
      node, kFullyConnectedWeightsTensor);
  TfLiteTensor* output = micro_context->AllocateTempOutputTensor(
      node, kFullyConnectedOutputTensor);
  const auto* data = static_cast<const OpDataFullyConnected*>(node->user_data);
  if (input != nullptr && filter != nullptr && output != nullptr &&
      input->type == kTfLiteInt8 && filter->type == kTfLiteInt8 &&
      output->type == kTfLiteInt8 && filter->dims->size >= 1 &&
      output->dims->size >= 1) {
    // Each output row (one batch entry) only depends on the same input row,
    // and Eval stops after the rows that are needed.
    const int out_index = node->outputs->data[kFullyConnectedOutputTensor];
    const int out_depth = output->dims->data[output->dims->size - 1];
    const int accum_depth = filter->dims->data[filter->dims->size - 1];
    gplan::DeclareRowLocal(
        out_index, static_cast<uint32_t>(out_depth),
        node->inputs->data[kFullyConnectedInputTensor],
        static_cast<uint32_t>(accum_depth));
    if (filter->allocation_type == kTfLiteMmapRo && data != nullptr &&
        data->filter_zero_point == 0 && filter->data.int8 != nullptr) {
      TfLiteTensor* bias = micro_context->AllocateTempInputTensor(
          node, kFullyConnectedBiasTensor);
      gplan::RegisterFcWeights(out_index, filter->data.int8, out_depth,
                               accum_depth,
                               bias != nullptr ? bias->data.i32 : nullptr);
#if NPU_ENABLE && NPU_REV >= 22
      PlanPadded(context, filter->data.int8,
                 bias != nullptr ? bias->data.i32 : nullptr, out_depth,
                 accum_depth);
#endif
      if (bias != nullptr) micro_context->DeallocateTempTfLiteTensor(bias);
    }
  }
  if (input != nullptr) micro_context->DeallocateTempTfLiteTensor(input);
  if (filter != nullptr) micro_context->DeallocateTempTfLiteTensor(filter);
  if (output != nullptr) micro_context->DeallocateTempTfLiteTensor(output);
  // The last node of this model that declares anything is a FULLY_CONNECTED.
  gplan::PrepareDone(context, node);
#endif  // GRAPH_OPT_ENABLE
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration Register_FULLY_CONNECTED() {
  return tflite::micro::RegisterOp(Init, PrepareWithPlan, Eval);
}

}  // namespace tflite
