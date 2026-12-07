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
#include "fast_node.h"
#include "ln_chain.h"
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
//
// PlanPeriodicAdd decides how, from the shapes and the periods p1 / p2 the
// two inputs have (0 = none known): which input repeats (x), the block, and
// the shapes the block is computed with. False: the shortcut does not apply.
// (Prepare asks it too, with the periods the inputs are expected to have.)
struct PeriodicAddPlan {
  int x;
  size_t block;
  bool b_uniform;
  int block_rank;
  int32_t block_dims[4];
};

bool PlanPeriodicAdd(const TfLiteEvalTensor* input1,
                     const TfLiteEvalTensor* input2,
                     const TfLiteEvalTensor* output, uint32_t p1, uint32_t p2,
                     PeriodicAddPlan* plan) {
  const size_t total = gplan::NumElements(output->dims);
  for (int x = 0; x < 2; ++x) {  // x: which input is the repeating one
    const TfLiteEvalTensor* a = x == 0 ? input1 : input2;
    const TfLiteEvalTensor* b = x == 0 ? input2 : input1;
    const uint32_t p = x == 0 ? p1 : p2;
    if (p == 0 || gplan::NumElements(a->dims) != total) continue;

    // b's shape, minus leading 1s, must be the trailing dims of the output.
    // A b that holds one repeated value counts as a scalar.
    const TfLiteIntArray* bd = b->dims;
    const TfLiteIntArray* od = output->dims;
    const bool b_uniform = (x == 0 ? p2 : p1) == 1;
    int skip = 0;
    while (skip < bd->size && (bd->data[skip] == 1 || b_uniform)) ++skip;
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

    plan->x = x;
    plan->block = block;
    plan->b_uniform = b_uniform;
    plan->block_rank = b_rank + 1;
    plan->block_dims[0] = static_cast<int32_t>(block / m);
    for (int i = 0; i < b_rank; ++i) plan->block_dims[1 + i] = bd->data[skip + i];
    return true;
  }
  return false;
}

// The first block of the result, from the first block of a and from b (one
// value when it is uniform). `b` is the non-repeating input.
void PeriodicAddBlock(const tflite::ArithmeticParams& op_params,
                      const PeriodicAddPlan& plan, const TfLiteEvalTensor* b,
                      const int8_t* a_data, const int8_t* b_data,
                      int8_t* out) {
  const RuntimeShape block_shape(plan.block_rank, plan.block_dims);
  const int32_t one[1] = {1};
  const RuntimeShape b_shape =
      plan.b_uniform ? RuntimeShape(1, one) : tflite::micro::GetTensorShape(b);
  if (plan.x == 0) {
    reference_integer_ops::BroadcastAdd4DSlow(
        op_params, block_shape, a_data, b_shape, b_data, block_shape, out);
  } else {
    reference_integer_ops::BroadcastAdd4DSlow(
        op_params, b_shape, b_data, block_shape, a_data, block_shape, out);
  }
}

bool TryPeriodicAdd(TfLiteContext* context, const TfLiteNode* node,
                    const tflite::ArithmeticParams& op_params,
                    const TfLiteEvalTensor* input1,
                    const TfLiteEvalTensor* input2, TfLiteEvalTensor* output) {
  const size_t total = gplan::NumElements(output->dims);
  PeriodicAddPlan plan;
  if (!PlanPeriodicAdd(input1, input2, output,
                       gplan::Period(node->inputs->data[0]),
                       gplan::Period(node->inputs->data[1]), &plan)) {
    return false;
  }
  const int x = plan.x;
  const TfLiteEvalTensor* a = x == 0 ? input1 : input2;
  const TfLiteEvalTensor* b = x == 0 ? input2 : input1;
  const int a_index = node->inputs->data[x];
  const int b_index = node->inputs->data[1 - x];
  const size_t block = plan.block;
  // Only the first block of a, and b (one value when it is uniform), are
  // read; the inputs may be compact (graph_plan.h, forms).
  const int8_t* a_data = gplan::PrefixOf(a_index, a, block);
  const int8_t* b_data = plan.b_uniform ? gplan::PrefixOf(b_index, b, 1)
                                        : gplan::FullDataOf(b_index, b);
  int8_t* out = tflite::micro::GetTensorData<int8_t>(output);
  PeriodicAddBlock(op_params, plan, b, a_data, b_data, out);
  const int out_index = node->outputs->data[kAddOutputTensor];
  const bool aware = gplan::ConsumersAware(context, out_index);
  if (aware) {
    gplan::SetCompact(out_index, static_cast<uint32_t>(block));
  } else {
    gplan::Replicate(out, block, total);
    gplan::SetPeriod(out_index, static_cast<uint32_t>(block));
  }
  if (block == 1 && a_data == a->data.int8 && b_data == b->data.int8) {
    // one value from one value of each input: the same next time when
    // those are (fast_node.h)
    const int deps[2] = {a_index, b_index};
    const TfLiteEvalTensor* e_deps[2] = {a, b};
    fastnode::RecordUniform(out_index, node, 2, deps, e_deps, output, out[0],
                            aware, static_cast<uint32_t>(total));
  }
  return true;
}
#endif  // GRAPH_OPT_ENABLE

// The quantized parameters of the node, as the reference kernel sets them.
void FillAddParams(const OpDataAdd* data, tflite::ArithmeticParams* op_params) {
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

TfLiteStatus EvalAddQuantized(TfLiteContext* context, TfLiteNode* node,
                              TfLiteAddParams* params, const OpDataAdd* data,
                              const TfLiteEvalTensor* input1,
                              const TfLiteEvalTensor* input2,
                              TfLiteEvalTensor* output) {
  tflite::ArithmeticParams op_params;
  FillAddParams(data, &op_params);
  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      tflite::micro::GetTensorShape(input1),
      tflite::micro::GetTensorShape(input2), &op_params);

#if GRAPH_OPT_ENABLE
  gplan::ResetForm(node->outputs->data[kAddOutputTensor]);
#endif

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
        int8_t table_in[256], table_out[256];
        memcpy(table_in, attn::Table(), 256);
        const uint32_t source_id = attn::TableId();
        const bool single = gplan::NumElements(other->dims) == 1;
        // Same table, same value, same parameters as last time: same result
        // (attn_chain.h, CachedStep).
        const int32_t step_key[attn::kStepKeyInts] = {
            x,
            value,
            op_params.input1_offset,
            op_params.input2_offset,
            op_params.output_offset,
            op_params.output_multiplier,
            op_params.output_shift,
            op_params.left_shift,
            op_params.input1_multiplier,
            op_params.input1_shift,
            op_params.input2_multiplier,
            op_params.input2_shift,
            op_params.quantized_activation_min,
            op_params.quantized_activation_max};
        const int8_t* kept = attn::CachedStep(out_index, step_key, table_in);
        if (kept != nullptr) {
          attn::SetTable(kept, out_index);
          attn::MarkVirtual(out_index, true);
          gplan::SetPeriod(out_index, 0);
          fastnode::RecordAttnStep(out_index, node->inputs->data[x],
                                   other_index, single, other, value, false,
                                   source_id);
          return kTfLiteOk;
        }
        if (x == 0) {
          reference_integer_ops::BroadcastAdd4DSlow(
              op_params, s256, table_in, s1, &value, s256, table_out);
        } else {
          reference_integer_ops::BroadcastAdd4DSlow(
              op_params, s1, &value, s256, table_in, s256, table_out);
        }
        attn::StoreStep(out_index, step_key, table_in, table_out);
        attn::SetTable(table_out, out_index);
        attn::MarkVirtual(out_index, true);
        gplan::SetPeriod(out_index, 0);
        fastnode::RecordAttnStep(out_index, node->inputs->data[x],
                                 other_index, single, other, value, false,
                                 source_id);
        return kTfLiteOk;
      }
      // cannot continue the chain: compute this input for real
      attn::MaterializeTable(pending->data.int8,
                             gplan::NumElements(pending->dims));
    }
  }
#endif  // GRAPH_OPT_ENABLE && NPU_ENABLE

#if GRAPH_OPT_ENABLE && NPU_ENABLE && NPU_REV >= 3
  {
    // The ADD that ends a LayerNorm tail whose other four nodes were only
    // recorded (ln_chain.h): compute the whole tail here, in one pass.
    const int out_index = node->outputs->data[kAddOutputTensor];
    gplan::LnChain chain;
    fastops::Geometry g;
    if (output->type == kTfLiteInt8 &&
        gplan::LnRoleOf(context, out_index, &chain) == 5 &&
        lnchain::Pending(chain)) {
      // (the four deferred nodes exist, so this cannot fail)
      TF_LITE_ENSURE(context,
                     fastkernel::BinarySupported(input1, input2, output, &g) &&
                         g.cols == chain.cols && g.rows == chain.rows);
      const int rows =
          fastops::RowsForPrefix(g, gplan::NeededPrefix(context, node));
      gplan::ClearRowSums(out_index);
      gplan::SetPeriod(out_index, 0);
      NpuPromiseScope promises;
      if (gplan::InDdr(chain.x)) npu_promise_in_ddr(lnchain::RecordedX());
      // Y also into the X store, for the FULLY_CONNECTED layers that read
      // it, unless the store holds something still to be used.
      bool x_unused = false;
      const bool x_free = gplan::XStoreTensor() < 0 &&
                          gplan::YStoreDeferred(&x_unused, &x_unused) == nullptr;
      bool to_x = x_free;
      if (lnchain::Run(chain, rows, op_params, output->data.int8, &to_x)) {
        if (rows == g.rows) gplan::SetInDdr(out_index);
        if (to_x) gplan::SetXCopy(out_index, rows, g.cols, NPU_LN_X_BASE);
        if (gplan::MeanUse(context, out_index) != 0 &&
            rows <= gplan::kMaxRowSums) {
          // the NPU summed every output row on the side
          gplan::SetRowSumsInNpu(out_index, rows, g.cols);
        }
      }
      return kTfLiteOk;
    }
  }
#endif

#if GRAPH_OPT_ENABLE
  {
    const int out_index = node->outputs->data[kAddOutputTensor];
    const bool partial = gplan::NeededPrefix(context, node) != 0;
    if (output->type == kTfLiteInt8 && need_broadcast && !partial &&
        TryPeriodicAdd(context, node, op_params, input1, input2, output)) {
      return kTfLiteOk;
    }
    gplan::SetPeriod(out_index, 0);
    fastops::Geometry geometry;
    if (fastkernel::BinarySupported(input1, input2, output, &geometry)) {
      fastops::ScaleTables scratch_tables;
      const fastops::ScaleTables& tables =
          fastkernel::ScaleTablesFor(out_index, op_params, &scratch_tables);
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
    gplan::MaterializeInputs(context, node);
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
#if GRAPH_OPT_ENABLE
  // the same as last time, from a recording (fast_node.h)
  if (fastnode::Run(node)) return kTfLiteOk;
#endif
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

#if GRAPH_OPT_ENABLE
namespace {
// What AddEval will do, worked out now where the model alone tells
// (fast_node.h): a link of an attention chain, a uniform output, or the
// table lookup of a constant-scalar ADD. const1 / const2: that input is a
// constant with one element; lut: that ADD's table (fast_kernel.h,
// ScalarLutFor) or nullptr.
void PlanFastAdd(TfLiteContext* context, TfLiteNode* node, bool const1,
                 bool const2, const int8_t* lut) {
  const OpDataAdd* data = static_cast<const OpDataAdd*>(node->user_data);
  const TfLiteEvalTensor* e[2] = {
      context->GetEvalTensor(context, node->inputs->data[0]),
      context->GetEvalTensor(context, node->inputs->data[1])};
  const TfLiteEvalTensor* e_out =
      context->GetEvalTensor(context, node->outputs->data[0]);
  if (data == nullptr || e[0] == nullptr || e[1] == nullptr ||
      e_out == nullptr) {
    return;
  }
  // the parameters as EvalAddQuantized builds them
  tflite::ArithmeticParams op_params;
  FillAddParams(data, &op_params);
  const bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      tflite::micro::GetTensorShape(e[0]), tflite::micro::GetTensorShape(e[1]),
      &op_params);
  // What is known of each input now: a constant single value (no period),
  // or one value repeated (period 1).
  const bool is_const[2] = {const1, const2};
  bool known[2];
  uint32_t period[2];
  int8_t value[2];
  for (int i = 0; i < 2; ++i) {
    known[i] = true;
    period[i] = 0;
    value[i] = 0;
    if (is_const[i]) {
      value[i] = e[i]->data.int8[0];
    } else if (fastnode::ExpectedUniform(node->inputs->data[i], &value[i])) {
      period[i] = 1;
    } else {
      known[i] = false;
    }
  }
#if NPU_ENABLE
  for (int x = 0; x < 2; ++x) {
    const int8_t* source;
    uint32_t source_id;
    if (!fastnode::PlannedTable(node->inputs->data[x], &source, &source_id)) {
      continue;
    }
    if (!known[1 - x]) return;
    // the same call as the chain path of EvalAddQuantized
    const int32_t d256[1] = {256};
    const int32_t d1[1] = {1};
    const RuntimeShape s256(1, d256);
    const RuntimeShape s1(1, d1);
    const int8_t v = value[1 - x];
    int8_t table_in[256], table_out[256];
    memcpy(table_in, source, 256);
    if (x == 0) {
      reference_integer_ops::BroadcastAdd4DSlow(op_params, s256, table_in, s1,
                                                &v, s256, table_out);
    } else {
      reference_integer_ops::BroadcastAdd4DSlow(op_params, s1, &v, s256,
                                                table_in, s256, table_out);
    }
    fastnode::PlanAttnStep(context, node, x,
                           gplan::NumElements(e[1 - x]->dims) == 1, v,
                           table_out, false);
    return;
  }
#endif
  if (known[0] && known[1] && need_broadcast) {
    PeriodicAddPlan plan;
    if (PlanPeriodicAdd(e[0], e[1], e_out, period[0], period[1], &plan) &&
        plan.block == 1) {
      const int a = plan.x, b = 1 - plan.x;
      int8_t result = 0;
      PeriodicAddBlock(op_params, plan, e[b], &value[a], &value[b], &result);
      const int deps[2] = {0, 1};
      const bool check[2] = {true, true};
      fastnode::PlanUniform(context, node, fastnode::kUniformAdd, 2, deps,
                            period, value, check, result);
      return;
    }
  }
  if (lut != nullptr) {
    fastops::Geometry g;
    if (fastkernel::BinarySupported(e[0], e[1], e_out, &g)) {
      if (const2 && g.kind1 == fastops::kFull && g.kind2 == fastops::kScalar) {
        fastnode::PlanScalarLut(context, node, 0, lut, g.rows, g.cols);
      } else if (const1 && g.kind1 == fastops::kScalar &&
                 g.kind2 == fastops::kFull) {
        fastnode::PlanScalarLut(context, node, 1, lut, g.rows, g.cols);
      }
    }
  }
}
}  // namespace
#endif  // GRAPH_OPT_ENABLE

TfLiteStatus AddPrepareWithPlan(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_STATUS(AddPrepare(context, node));
#if GRAPH_OPT_ENABLE
  fastkernel::DeclareBinary(context, node);
  if (node->user_data != nullptr) {
    // Build this node's scale tables now, outside Invoke.
    tflite::ArithmeticParams op_params;
    FillAddParams(static_cast<const OpDataAdd*>(node->user_data), &op_params);
    const int out_index = node->outputs->data[kAddOutputTensor];
    fastkernel::WarmScaleTables(out_index, op_params);
    // One operand a constant scalar: the node is a function of one int8,
    // tabulate it now as well (fast_kernel.h, ScalarLutFor).
    MicroContext* mc = GetMicroContext(context);
    TfLiteTensor* in1 = mc->AllocateTempInputTensor(node, kAddInputTensor1);
    TfLiteTensor* in2 = mc->AllocateTempInputTensor(node, kAddInputTensor2);
    TfLiteTensor* out = mc->AllocateTempOutputTensor(node, kAddOutputTensor);
    if (in1 != nullptr && in2 != nullptr && out != nullptr &&
        in1->type == kTfLiteInt8 && in2->type == kTfLiteInt8 &&
        out->type == kTfLiteInt8) {
      const bool scalar1 = IsConstantTensor(in1) && NumElements(in1) == 1;
      const bool scalar2 = IsConstantTensor(in2) && NumElements(in2) == 1;
      const int8_t* lut = nullptr;
      if (scalar1 != scalar2) {
        fastops::ScaleTables scratch_tables;
        const fastops::ScaleTables& tables =
            fastkernel::ScaleTablesFor(out_index, op_params, &scratch_tables);
        const fastops::AddLike f = {op_params, tables, fastops::kAdd};
#if FAST_OPS_SELFCHECK
        // Host only: Eval may never take its normal path now (fast_node.h),
        // so check this node's element function here.
        fastkernel::SelfCheck(
            "ADD", out_index, f,
            [&](const int8_t* a, const int8_t* b, int8_t* o, int n) {
              const int32_t d[1] = {n};
              const RuntimeShape shape(1, d);
              reference_integer_ops::Add(op_params, shape, a, shape, b, shape,
                                         o);
            });
#endif
        int8_t scratch_lut[256];
        lut = fastkernel::ScalarLutFor(
            out_index, f, scalar2 ? in2->data.int8[0] : in1->data.int8[0],
            scalar2, scratch_lut);
        if (lut == scratch_lut) lut = nullptr;  // not kept: no recording
      }
      PlanFastAdd(context, node, scalar1, scalar2, lut);
    }
    if (in1 != nullptr) mc->DeallocateTempTfLiteTensor(in1);
    if (in2 != nullptr) mc->DeallocateTempTfLiteTensor(in2);
    if (out != nullptr) mc->DeallocateTempTfLiteTensor(out);
  }
#endif
  return kTfLiteOk;
}

TfLiteRegistration Register_ADD() {
  return tflite::micro::RegisterOp(AddInit, AddPrepareWithPlan, AddEval);
}

}  // namespace tflite
