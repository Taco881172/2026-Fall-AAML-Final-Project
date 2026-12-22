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

#include "tensorflow/lite/micro/micro_graph.h"

#include "fast_node.h"
#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "graph_plan.h"
#include "npu_seq.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/compatibility.h"
#include "tensorflow/lite/micro/flatbuffer_utils.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_profiler.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace tflite {
namespace {

const char* OpNameFromRegistration(const TfLiteRegistration* registration) {
  if (registration->builtin_code == BuiltinOperator_CUSTOM) {
    return registration->custom_name;
  } else {
    return EnumNameBuiltinOperator(BuiltinOperator(registration->builtin_code));
  }
}

}  // namespace

MicroGraph::MicroGraph(TfLiteContext* context, const Model* model,
                       MicroAllocator* allocator,
                       MicroResourceVariables* resource_variables)
    : context_(context),
      model_(model),
      allocator_(allocator),
      current_subgraph_index_(0),
      resource_variables_(resource_variables) {
  if (model != nullptr) {
    subgraphs_ = model->subgraphs();
  }
}

MicroGraph::~MicroGraph() {}

TfLiteStatus MicroGraph::InitSubgraphs() {
  int previous_subgraph_idx = current_subgraph_index_;

  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    current_subgraph_index_ = subgraph_idx;
    uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
    for (size_t i = 0; i < operators_size; ++i) {
      TfLiteNode* node =
          &(subgraph_allocations_[subgraph_idx].node_and_registrations[i].node);
      const TfLiteRegistration* registration =
          subgraph_allocations_[subgraph_idx]
              .node_and_registrations[i]
              .registration;
      size_t init_data_size;
      const char* init_data;
      if (registration->builtin_code == BuiltinOperator_CUSTOM) {
        init_data = reinterpret_cast<const char*>(node->custom_initial_data);
        init_data_size = node->custom_initial_data_size;
      } else {
        init_data = reinterpret_cast<const char*>(node->builtin_data);
        init_data_size = 0;
      }
      if (registration->init) {
        node->user_data =
            registration->init(context_, init_data, init_data_size);
      }
    }
  }
  current_subgraph_index_ = previous_subgraph_idx;

  return kTfLiteOk;
}

TfLiteStatus MicroGraph::PrepareSubgraphs() {
  int previous_subgraph_idx = current_subgraph_index_;

  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    current_subgraph_index_ = subgraph_idx;
    uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
    for (size_t i = 0; i < operators_size; ++i) {
      TfLiteNode* node =
          &(subgraph_allocations_[subgraph_idx].node_and_registrations[i].node);
      const TfLiteRegistration* registration =
          subgraph_allocations_[subgraph_idx]
              .node_and_registrations[i]
              .registration;
      if (registration->prepare != nullptr) {
        TfLiteStatus prepare_status = registration->prepare(context_, node);
        if (prepare_status != kTfLiteOk) {
          MicroPrintf("Node %s (number %df) failed to prepare with status %d",
                      OpNameFromRegistration(registration), i, prepare_status);
          return kTfLiteError;
        }
      }
      allocator_->FinishPrepareNodeAllocations(/*node_id=*/i);
    }
  }
  current_subgraph_index_ = previous_subgraph_idx;

  return kTfLiteOk;
}

TfLiteStatus MicroGraph::FreeSubgraphs() {
  int previous_subgraph_idx = current_subgraph_index_;

  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    current_subgraph_index_ = subgraph_idx;
    uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
    for (size_t i = 0; i < operators_size; ++i) {
      TfLiteNode* node =
          &(subgraph_allocations_[subgraph_idx].node_and_registrations[i].node);
      const TfLiteRegistration* registration =
          subgraph_allocations_[subgraph_idx]
              .node_and_registrations[i]
              .registration;
      // registration is allocated outside the interpreter, so double check to
      // make sure it's not nullptr;
      if (registration != nullptr && registration->free != nullptr) {
        registration->free(context_, node->user_data);
      }
    }
  }
  current_subgraph_index_ = previous_subgraph_idx;

  return kTfLiteOk;
}

TfLiteStatus MicroGraph::InvokeSubgraph(int subgraph_idx) {
  int previous_subgraph_idx = current_subgraph_index_;
  current_subgraph_index_ = subgraph_idx;

  if (static_cast<size_t>(subgraph_idx) >= subgraphs_->size()) {
    MicroPrintf("Accessing subgraph %d but only %d subgraphs found",
                subgraph_idx, subgraphs_->size());
    return kTfLiteError;
  }
  uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
  NodeAndRegistration* nar =
      subgraph_allocations_[subgraph_idx].node_and_registrations;
#if GRAPH_OPT_ENABLE
  if (context_->profiler == nullptr && subgraph_idx == 0) {
    // Most nodes are skipped (dead, or done by an earlier node's NPU job).
    // What the skip test needs of a node, its single output tensor and
    // whether it is a RESHAPE / TRANSPOSE, never changes: it is kept in two
    // small arrays, so a skipped node costs no read of the node (arena) nor
    // of its output list (model data), each a cache miss.
    enum { kSkipNodes = 512 };
    static int16_t skip_out[kSkipNodes];   // -1: no or several outputs
    static uint8_t skip_rt[kSkipNodes];
    static const NodeAndRegistration* skip_for = nullptr;
    static uint32_t skip_count = 0;
    if (skip_for != nar || skip_count != operators_size) {
      for (size_t i = 0; i < operators_size && i < kSkipNodes; ++i) {
        const TfLiteNode* n = &nar[i].node;
        const int code = nar[i].registration->builtin_code;
        const bool one = n->outputs != nullptr && n->outputs->size == 1 &&
                         n->outputs->data[0] >= 0 && n->outputs->data[0] < 32768;
        skip_out[i] = one ? static_cast<int16_t>(n->outputs->data[0]) : -1;
        skip_rt[i] = code == BuiltinOperator_RESHAPE ||
                     code == BuiltinOperator_TRANSPOSE;
      }
      skip_for = nar;
      skip_count = operators_size;
    }
    gplan::SetNodesChecked(true);
#if NPU_ENABLE && NPU_REV >= 22
    // Nodes seq_first .. seq_last are one NPU command list (npu_seq.h).
    const int seq_first = npuseq::First();
    const int seq_last = npuseq::Last();
#endif
    for (size_t i = 0; i < operators_size; ++i) {
#if NPU_ENABLE && NPU_REV >= 22
      if (static_cast<int>(i) == seq_first && npuseq::Enter()) {
        i = static_cast<size_t>(seq_last);
        continue;
      }
      if (static_cast<int>(i) == seq_last + 1) npuseq::Leave();
#endif
      if (i < kSkipNodes && skip_out[i] >= 0) {
        if (fastnode::SkipOutput(context_, skip_out[i], skip_rt[i] != 0)) {
          continue;
        }
      } else if (fastnode::SkipNode(context_, &nar[i].node,
                                    nar[i].registration->builtin_code)) {
        continue;
      }
      TfLiteNode* node = &nar[i].node;
      const TfLiteRegistration* registration = nar[i].registration;
      TFLITE_DCHECK(registration->invoke);
      TfLiteStatus invoke_status = registration->invoke(context_, node);
      allocator_->ResetTempAllocations();
      if (invoke_status != kTfLiteOk) {
        gplan::SetNodesChecked(false);
        if (invoke_status == kTfLiteError) {
          MicroPrintf("Node %s (number %d) failed to invoke with status %d",
                      OpNameFromRegistration(registration), i, invoke_status);
        }
        return invoke_status;
      }
    }
    gplan::SetNodesChecked(false);
    current_subgraph_index_ = previous_subgraph_idx;
    return kTfLiteOk;
  }
#endif
  for (size_t i = 0; i < operators_size; ++i) {
    TfLiteNode* node = &nar[i].node;
    const TfLiteRegistration* registration = nar[i].registration;

// This ifdef is needed (even though ScopedMicroProfiler itself is a no-op with
// -DTF_LITE_STRIP_ERROR_STRINGS) because the function OpNameFromRegistration is
// only defined for builds with the error strings.
#if !defined(TF_LITE_STRIP_ERROR_STRINGS)
    ScopedMicroProfiler scoped_profiler(
        OpNameFromRegistration(registration),
        reinterpret_cast<MicroProfilerInterface*>(context_->profiler));
#endif

    TFLITE_DCHECK(registration->invoke);
    TfLiteStatus invoke_status = registration->invoke(context_, node);

    // All TfLiteTensor structs used in the kernel are allocated from temp
    // memory in the allocator. This creates a chain of allocations in the
    // temp section. The call below resets the chain of allocations to
    // prepare for the next call.
    allocator_->ResetTempAllocations();

    if (invoke_status == kTfLiteError) {
      MicroPrintf("Node %s (number %d) failed to invoke with status %d",
                  OpNameFromRegistration(registration), i, invoke_status);
      return kTfLiteError;
    } else if (invoke_status != kTfLiteOk) {
      return invoke_status;
    }
  }
  current_subgraph_index_ = previous_subgraph_idx;
  return kTfLiteOk;
}

TfLiteStatus MicroGraph::ResetVariableTensors() {
  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    const SubGraph* subgraph = (*subgraphs_)[subgraph_idx];
    for (size_t i = 0; i < subgraph->tensors()->size(); ++i) {
      auto* tensor = subgraph->tensors()->Get(i);
      if (tensor->is_variable()) {
        size_t buffer_size;
        TF_LITE_ENSURE_STATUS(TfLiteEvalTensorByteLength(
            &subgraph_allocations_[subgraph_idx].tensors[i], &buffer_size));

        int value = 0;
        if (tensor->type() == tflite::TensorType_INT8) {
          value = tensor->quantization()->zero_point()->Get(0);
        }
        memset(subgraph_allocations_[subgraph_idx].tensors[i].data.raw, value,
               buffer_size);
      }
    }
  }
  if (resource_variables_ != nullptr) {
    resource_variables_->ResetAll();
  }
#if GRAPH_OPT_ENABLE && NPU_ENABLE && NPU_REV >= 22
  // The last step of AllocateTensors(): record the encoder's NPU command list
  // (npu_seq.h), once per plan. The nodes: after the first LayerNorm (the
  // embeddings, which depend on the token ids) up to the classifier, or to the
  // first LayerNorm that needs the CPU, if there is one.
  if (context_->profiler == nullptr && subgraphs_->size() == 1) {
    const SubGraph* graph = (*subgraphs_)[0];
    const int nodes = static_cast<int>(NumSubgraphOperators(model_, 0));
    if (npuseq::WantRecord()) {
      for (size_t i = 0; i < graph->inputs()->size(); ++i) {
        size_t bytes = 0;
        TfLiteEvalTensor* t = GetSubgraphInput(0, i);
        TF_LITE_ENSURE_STATUS(TfLiteEvalTensorByteLength(t, &bytes));
        memset(t->data.raw, 0, bytes);
      }
      // Once without recording: everything built on first use is there then,
      // and it is known which LayerNorms the NPU does alone.
      TF_LITE_ENSURE_STATUS(InvokeSubgraph(0));
      {
        int first = -1, last = -1, last_y = -1;
        for (int n = 0; n < nodes && last < 0; ++n) {
          const auto* outs = graph->operators()->Get(n)->outputs();
          if (outs == nullptr || outs->size() != 1) continue;
          int mean, y;
          bool one_pass;
          for (int k = 0; fastnode::GroupInfo(k, &mean, &y, &one_pass); ++k) {
            if (first < 0 && y == outs->Get(0)) first = n + 1;
            if (y == outs->Get(0)) last_y = n;
            if (first >= 0 && mean == outs->Get(0) && !one_pass) last = n - 1;
          }
        }
        if (first >= 0 && last < 0 && last_y >= first) {
          // All of them: go on through the pooler and the classifier.
          last = last_y;
          while (last + 1 < nodes) {
            const int code = subgraph_allocations_[0]
                                 .node_and_registrations[last + 1]
                                 .registration->builtin_code;
            if (code != BuiltinOperator_STRIDED_SLICE &&
                code != BuiltinOperator_FULLY_CONNECTED &&
                code != BuiltinOperator_TANH) {
              break;
            }
            ++last;
          }
        }
        if (first >= 0 && last > first) gplan::SetSeqRange(first, last);
      }
      const int passes = npuseq::First() >= 0 ? npuseq::kPasses : 0;
      for (int pass = 0; pass < passes; ++pass) {
        npuseq::BeginPass(pass);
        const TfLiteStatus status = InvokeSubgraph(0);
        npuseq::EndPass();
        TF_LITE_ENSURE_STATUS(status);
      }
      if (!npuseq::Assemble()) {
        MicroPrintf("NPU command list not available, using the kernels");
      }
    }
  }
#endif

  return kTfLiteOk;
}

int MicroGraph::NumSubgraphs() { return model_->subgraphs()->size(); }

void MicroGraph::SetSubgraphAllocations(
    SubgraphAllocations* subgraph_allocations) {
  subgraph_allocations_ = subgraph_allocations;
}

size_t MicroGraph::NumSubgraphInputs(int subgraph_idx) {
  return model_->subgraphs()->Get(subgraph_idx)->inputs()->size();
}

TfLiteEvalTensor* MicroGraph::GetSubgraphInput(int subgraph_idx,
                                               int input_idx) {
  int tensor_idx =
      model_->subgraphs()->Get(subgraph_idx)->inputs()->Get(input_idx);
  return &subgraph_allocations_[subgraph_idx].tensors[tensor_idx];
}

size_t MicroGraph::NumSubgraphOutputs(int subgraph_idx) {
  return model_->subgraphs()->Get(subgraph_idx)->outputs()->size();
}

TfLiteEvalTensor* MicroGraph::GetSubgraphOutput(int subgraph_idx,
                                                int output_idx) {
  int tensor_idx =
      model_->subgraphs()->Get(subgraph_idx)->outputs()->Get(output_idx);
  return &subgraph_allocations_[subgraph_idx].tensors[tensor_idx];
}

}  // namespace tflite
