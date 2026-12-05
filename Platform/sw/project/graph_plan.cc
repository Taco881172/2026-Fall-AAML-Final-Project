#ifdef TFLM_MODEL_ENABLED

#include "graph_plan.h"

#if GRAPH_OPT_ENABLE

#ifdef GPLAN_TRACE
#include <stdio.h>
#endif

#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/schema/schema_utils.h"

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
uint8_t chain_role[kMaxTensors];
int16_t chain_first[kMaxTensors];  // by scores tensor: node of the first ...
int16_t chain_last[kMaxTensors];   // ... and of the last BATCH_MATMUL
const tflite::SubGraph* plan_graph = nullptr;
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
  memset(chain_role, 0, sizeof(chain_role));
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
  // Attention chains. consumers[t] counts the nodes that read tensor t;
  // only_consumer[t] is that node when there is exactly one.
  static uint16_t consumers[kMaxTensors];
  static int16_t only_consumer[kMaxTensors];
  memset(consumers, 0, sizeof(consumers));
  memset(chain_role, 0, sizeof(chain_role));
  for (uint32_t n = 0; n < ops->size(); ++n) {
    const tflite::Operator* op = ops->Get(n);
    if (op->inputs() == nullptr) continue;
    for (uint32_t i = 0; i < op->inputs()->size(); ++i) {
      const int t = op->inputs()->Get(i);
      if (!InRange(t)) continue;
      ++consumers[t];
      only_consumer[t] = static_cast<int16_t>(n);
    }
  }
  if (graph->outputs() != nullptr) {
    for (uint32_t i = 0; i < graph->outputs()->size(); ++i) {
      const int t = graph->outputs()->Get(i);
      if (InRange(t)) consumers[t] = 0xFFFF;  // graph outputs are never deferred
    }
  }
  const auto* codes = model->operator_codes();
  static const tflite::BuiltinOperator kLinks[] = {
      tflite::BuiltinOperator_MUL, tflite::BuiltinOperator_ADD,
      tflite::BuiltinOperator_ADD, tflite::BuiltinOperator_SOFTMAX,
      tflite::BuiltinOperator_BATCH_MATMUL};
  for (uint32_t n = 0; n < ops->size(); ++n) {
    const tflite::Operator* first = ops->Get(n);
    if (tflite::GetBuiltinCode(codes->Get(first->opcode_index())) !=
            tflite::BuiltinOperator_BATCH_MATMUL ||
        first->outputs() == nullptr || first->outputs()->size() != 1) {
      continue;
    }
    int link[5];  // output tensor of each link, link[0] = the scores
    int last_node = -1;
    int t = first->outputs()->Get(0);
    bool ok = InRange(t) && !dead[t];
    for (int k = 0; ok && k < 5; ++k) {
      if (consumers[t] != 1) { ok = false; break; }
      const tflite::Operator* next = ops->Get(only_consumer[t]);
      last_node = only_consumer[t];
      if (tflite::GetBuiltinCode(codes->Get(next->opcode_index())) !=
              kLinks[k] ||
          next->outputs() == nullptr || next->outputs()->size() != 1) {
        ok = false;
        break;
      }
      // the last BATCH_MATMUL must take the probabilities as its first input
      if (k == 4 && next->inputs()->Get(0) != t) { ok = false; break; }
      link[k] = t;
      t = next->outputs()->Get(0);
      if (!InRange(t)) { ok = false; break; }
      // a constant MUL means the scores are never needed: not a chain
      if (k == 0 && uniform_set[t]) { ok = false; break; }
    }
    if (!ok) continue;
    chain_role[link[0]] = gplan::kChainScores;
    chain_first[link[0]] = static_cast<int16_t>(n);
    chain_last[link[0]] = static_cast<int16_t>(last_node);
    chain_role[link[1]] = gplan::kChainTable;   // MUL output
    chain_role[link[2]] = gplan::kChainTable;   // ADD output
    chain_role[link[3]] = gplan::kChainTable;   // ADD output
    chain_role[link[4]] = gplan::kChainProbs;   // SOFTMAX output
  }
  plan_graph = graph;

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

ChainRole RoleOf(TfLiteContext* context, int tensor) {
  if (!finalized) Finalize(context);
  if (!usable || !InRange(tensor)) return kChainNone;
  return static_cast<ChainRole>(chain_role[tensor]);
}

bool ChainOverwrites(TfLiteContext* context, int scores_tensor,
                     const void* data, size_t bytes) {
  if (!finalized || !usable || plan_graph == nullptr ||
      !InRange(scores_tensor) || chain_role[scores_tensor] != kChainScores) {
    return true;
  }
  const auto* ops = plan_graph->operators();
  const uintptr_t lo = reinterpret_cast<uintptr_t>(data);
  const uintptr_t hi = lo + bytes;
  for (int n = chain_first[scores_tensor] + 1; n <= chain_last[scores_tensor];
       ++n) {
    const tflite::Operator* op = ops->Get(n);
    if (op->outputs() == nullptr) continue;
    for (uint32_t i = 0; i < op->outputs()->size(); ++i) {
      const int t = op->outputs()->Get(i);
      if (t < 0) continue;
      if (!InRange(t)) return true;
      if (chain_role[t] != kChainNone) continue;  // deferred, not written
      const TfLiteEvalTensor* e = context->GetEvalTensor(context, t);
      size_t len = 0;
      if (e == nullptr || e->data.data == nullptr ||
          tflite::TfLiteEvalTensorByteLength(e, &len) != kTfLiteOk) {
        return true;
      }
      const uintptr_t a = reinterpret_cast<uintptr_t>(e->data.data);
      if (a < hi && lo < a + len) return true;
    }
  }
  return false;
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
