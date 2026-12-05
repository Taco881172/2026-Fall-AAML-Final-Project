#ifdef TFLM_MODEL_ENABLED

#include "graph_plan.h"

#if GRAPH_OPT_ENABLE

#ifdef GPLAN_TRACE
#include <stdio.h>
#endif

#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

// MicroContext keeps the flatbuffer model in a private member and offers no
// getter. Explicit template instantiation may name private members, which
// gives access without touching anything under tflite-micro.
template <typename Tag, typename Tag::type Member>
struct PrivateAccess {
  friend typename Tag::type Get(Tag) { return Member; }
};
struct ModelMember {
  typedef const tflite::Model* tflite::MicroContext::*type;
  friend type Get(ModelMember);
};
template struct PrivateAccess<ModelMember, &tflite::MicroContext::model_>;

const int kMaxTensors = 1024;

bool finalized = false;
bool usable = false;                 // false: model too big, nothing is dead
uint8_t uniform_set[kMaxTensors];    // indexed by output tensor
int8_t uniform_value[kMaxTensors];
int16_t ignored_plus1[kMaxTensors];  // input the producer never reads, +1
uint8_t dead[kMaxTensors];
// Needed bytes per tensor: 0 = none (dead), kAll = everything, else a prefix.
const uint32_t kAll = 0xFFFFFFFFu;
uint32_t needed[kMaxTensors];
// Declarations, indexed by output tensor.
int16_t prefix_in_plus1[kMaxTensors];
uint32_t prefix_bytes[kMaxTensors];
uint32_t local_out_cols[kMaxTensors];
int16_t local_in_plus1[kMaxTensors][2];
uint32_t local_in_cols[kMaxTensors][2];
uint32_t period[kMaxTensors];
uint32_t group_row[kMaxTensors];
uint32_t group_reps[kMaxTensors];

bool InRange(int tensor) { return tensor >= 0 && tensor < kMaxTensors; }

void Reset() {
  finalized = false;
  usable = false;
  memset(uniform_set, 0, sizeof(uniform_set));
  memset(ignored_plus1, 0, sizeof(ignored_plus1));
  memset(dead, 0, sizeof(dead));
  memset(needed, 0, sizeof(needed));
  memset(prefix_in_plus1, 0, sizeof(prefix_in_plus1));
  memset(prefix_bytes, 0, sizeof(prefix_bytes));
  memset(local_out_cols, 0, sizeof(local_out_cols));
  memset(local_in_plus1, 0, sizeof(local_in_plus1));
  memset(local_in_cols, 0, sizeof(local_in_cols));
  memset(period, 0, sizeof(period));
  memset(group_row, 0, sizeof(group_row));
  memset(group_reps, 0, sizeof(group_reps));
}

// A Prepare-time call after a finished plan means a new interpreter is being
// set up (the menu entry was run again): start over.
void BeginDeclaration() {
  if (finalized) Reset();
}

// Liveness, one backward pass (a consumer always comes after its producer).
void Finalize(TfLiteContext* context) {
  finalized = true;
  usable = false;
  memset(dead, 0, sizeof(dead));

  const tflite::Model* model =
      tflite::GetMicroContext(context)->*Get(ModelMember());
  if (model == nullptr || model->subgraphs() == nullptr ||
      model->subgraphs()->size() != 1) {
    return;
  }
  const tflite::SubGraph* graph = model->subgraphs()->Get(0);
  if (graph->tensors() == nullptr || graph->operators() == nullptr ||
      graph->tensors()->size() > static_cast<uint32_t>(kMaxTensors)) {
    return;
  }

  memset(needed, 0, sizeof(needed));
  if (graph->outputs() != nullptr) {
    for (uint32_t i = 0; i < graph->outputs()->size(); ++i) {
      const int t = graph->outputs()->Get(i);
      if (InRange(t)) needed[t] = kAll;
    }
  }

  const auto* ops = graph->operators();
  for (int n = static_cast<int>(ops->size()) - 1; n >= 0; --n) {
    const tflite::Operator* op = ops->Get(n);
    bool live = op->outputs() == nullptr || op->outputs()->size() == 0;
    int out0 = -1;
    uint32_t need_out = kAll;  // how much of this node's first output is used
    if (op->outputs() != nullptr) {
      for (uint32_t i = 0; i < op->outputs()->size(); ++i) {
        const int t = op->outputs()->Get(i);
        if (!InRange(t)) continue;
        if (needed[t]) live = true;
        if (i == 0) {
          out0 = t;
          need_out = needed[t];
        } else if (needed[t]) {
          need_out = kAll;  // multi-output nodes are never partial
        }
      }
    }
    if (!live || op->inputs() == nullptr) continue;
    const int never_read =
        (out0 >= 0 && uniform_set[out0]) ? ignored_plus1[out0] - 1 : -1;
    for (uint32_t i = 0; i < op->inputs()->size(); ++i) {
      const int t = op->inputs()->Get(i);
      if (!InRange(t) || t == never_read) continue;
      uint32_t req = kAll;
      if (out0 >= 0 && prefix_in_plus1[out0] - 1 == t) {
        req = prefix_bytes[out0];
      } else if (out0 >= 0 && need_out != kAll && local_out_cols[out0] != 0) {
        for (int k = 0; k < 2; ++k) {
          if (local_in_plus1[out0][k] - 1 == t) {
            const uint32_t rows =
                (need_out + local_out_cols[out0] - 1) / local_out_cols[out0];
            req = rows * local_in_cols[out0][k];
          }
        }
      }
      if (req > needed[t]) needed[t] = req;
    }
  }

  for (uint32_t n = 0; n < ops->size(); ++n) {
    const tflite::Operator* op = ops->Get(n);
    if (op->outputs() == nullptr) continue;
    for (uint32_t i = 0; i < op->outputs()->size(); ++i) {
      const int t = op->outputs()->Get(i);
      if (InRange(t)) dead[t] = needed[t] != 0 ? 0 : 1;
    }
  }
  usable = true;
}

}  // namespace

namespace gplan {

void MarkUniformOutput(int output_tensor, int ignored_input_tensor,
                       int8_t value) {
  BeginDeclaration();
  if (!InRange(output_tensor) || !InRange(ignored_input_tensor)) return;
  uniform_set[output_tensor] = 1;
  uniform_value[output_tensor] = value;
  ignored_plus1[output_tensor] = static_cast<int16_t>(ignored_input_tensor + 1);
}

void DeclareReadsPrefix(int output_tensor, int input_tensor, uint32_t bytes) {
  BeginDeclaration();
  if (!InRange(output_tensor) || !InRange(input_tensor) || bytes == 0) return;
  prefix_in_plus1[output_tensor] = static_cast<int16_t>(input_tensor + 1);
  prefix_bytes[output_tensor] = bytes;
}

void DeclareRowLocal(int output_tensor, uint32_t out_cols, int input_tensor,
                     uint32_t in_cols) {
  BeginDeclaration();
  if (!InRange(output_tensor) || !InRange(input_tensor) || out_cols == 0 ||
      in_cols == 0) {
    return;
  }
  if (local_out_cols[output_tensor] != 0 &&
      local_out_cols[output_tensor] != out_cols) {
    return;
  }
  for (int k = 0; k < 2; ++k) {
    if (local_in_plus1[output_tensor][k] == 0) {
      local_out_cols[output_tensor] = out_cols;
      local_in_plus1[output_tensor][k] = static_cast<int16_t>(input_tensor + 1);
      local_in_cols[output_tensor][k] = in_cols;
      return;
    }
  }
}

uint32_t NeededPrefixOfTensor(int tensor) {
  if (!finalized || !usable || !InRange(tensor)) return 0;
  return needed[tensor] == kAll ? 0 : needed[tensor];
}

uint32_t NeededPrefix(TfLiteContext* context, const TfLiteNode* node) {
  if (!finalized) Finalize(context);
  if (node->outputs == nullptr || node->outputs->size < 1) return 0;
  return NeededPrefixOfTensor(node->outputs->data[0]);
}

bool UniformOutput(int output_tensor, int8_t* value) {
  if (!InRange(output_tensor) || !uniform_set[output_tensor]) return false;
  *value = uniform_value[output_tensor];
  return true;
}

bool IsDead(TfLiteContext* context, const TfLiteNode* node) {
  if (!finalized) Finalize(context);
  if (!usable || node->outputs == nullptr || node->outputs->size < 1) {
    return false;
  }
  const int t = node->outputs->data[0];
  return InRange(t) && dead[t] != 0;
}

bool IsDeadTensor(int tensor) {
  return finalized && usable && InRange(tensor) && dead[tensor] != 0;
}

uint32_t Period(int tensor) { return InRange(tensor) ? period[tensor] : 0; }

void SetPeriod(int tensor, uint32_t bytes) {
#ifdef GPLAN_TRACE
  if (bytes != 0) fprintf(stderr, "[gplan] tensor %d period %u\n", tensor, (unsigned)bytes);
#endif
  if (InRange(tensor)) period[tensor] = bytes;
}

void SetGroupRep(int tensor, uint32_t row_bytes, uint32_t reps) {
  if (!InRange(tensor)) return;
#ifdef GPLAN_TRACE
  if (row_bytes != 0) fprintf(stderr, "[gplan] tensor %d rows of %u x%u\n", tensor, (unsigned)row_bytes, (unsigned)reps);
#endif
  group_row[tensor] = row_bytes;
  group_reps[tensor] = reps;
}

bool GroupRep(int tensor, uint32_t* row_bytes, uint32_t* reps) {
  if (!InRange(tensor) || group_row[tensor] == 0) return false;
  *row_bytes = group_row[tensor];
  *reps = group_reps[tensor];
  return true;
}

}  // namespace gplan

#endif  // GRAPH_OPT_ENABLE
#endif  // TFLM_MODEL_ENABLED
