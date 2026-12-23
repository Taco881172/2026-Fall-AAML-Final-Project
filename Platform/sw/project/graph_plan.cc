#ifdef TFLM_MODEL_ENABLED

#include "graph_plan.h"

#include "npu_api.h"  // (also sets NPU_ENABLE when the build does not)

#if GRAPH_OPT_ENABLE

#include "fast_node.h"
#include "npu_seq.h"

#ifdef GPLAN_TRACE
#include <stdio.h>
#endif

#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/schema/schema_utils.h"
#include "ffn_order.h"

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
// (period, valid_bytes, alias_ptr, in_ddr_bytes: in `form` below)
uint32_t group_row[kMaxTensors];
uint32_t group_reps[kMaxTensors];
// Forms: what the producer left behind this Invoke.
// What a tensor's memory holds right now, by tensor. One 16-byte record (two
// tensors per D-cache line) and one byte of flags instead of seven arrays: a
// ResetForm() or FreshOutput() then touches two cache lines, not seven (the
// SoC simulation's profile had 150 cycles per call, all of it cache misses).
struct TensorForm {
  uint32_t period;        // SetPeriod
  uint32_t valid_bytes;   // 0 = all, else the leading bytes
  const void* alias_ptr;
  uint32_t in_ddr_bytes;
};
struct TensorBits {
  uint8_t virtual_now : 1;
  uint8_t provided : 1;
  uint8_t transposed_ready : 1;
};
alignas(32) TensorForm form[kMaxTensors];
TensorBits bits[kMaxTensors];
uint8_t const_in_ddr[kMaxTensors];
// Static, from the graph.
uint8_t consumers_aware[kMaxTensors];
uint8_t consumers_all_add[kMaxTensors];
uint8_t ystore_ok[kMaxTensors];        // FC output read only by the next ADD
uint8_t ystore_keep_ok[kMaxTensors];   // ADD output followed by MEAN, SQDIFF (rev 12)
uint8_t xstore_ok[kMaxTensors];        // FC output only the next FC's x
uint8_t xstore_compact_ok[kMaxTensors];
int8_t xstore_zero[kMaxTensors];
int16_t xstore_next_fc_plus1[kMaxTensors];
uint8_t xstore_consumer_fc[kMaxTensors];
int16_t skip_end_plus1[kMaxTensors];   // RESHAPE/TRANSPOSE output -> chain end
int16_t merge_end_plus1[kMaxTensors];  // BATCH_MATMUL output -> chain end
uint8_t merge_to_x_ok[kMaxTensors];    // MergeToXStoreCandidate, by merge_end
struct Split {
  int16_t end_plus1;
  int16_t bmm_lhs;
  int16_t bmm_out;
  uint16_t heads;
  uint16_t depth;
  uint8_t slot;
  uint8_t bmm_operand;
  uint8_t bmm_adj_x;
  uint8_t bmm_adj_y;
};
Split split_role[kMaxTensors];         // by FULLY_CONNECTED output

const size_t kSlotBytes = 65536;
alignas(64) int8_t slot_buffer[4][kSlotBytes];
gplan::RowSource row_source;
int32_t row_source_index[gplan::kMaxRowSourceRows];
int row_source_tensor = -1;
int ystore_tensor = -1;
int xstore_tensor = -1;
bool xstore_compacted = false;
NpuFcJob xstore_job;                   // to compute it again (fallback)
int xcopy_tensor = -1;                 // SetXCopy
int xcopy_rows = 0;
int xcopy_cols = 0;
int xcopy_base = 0;
uint32_t xcopy_job = 0;                // npu_job_counter() it is good for
int rescopy_tensor = -1;               // SetResCopy
int rescopy_rows = 0;
int rescopy_cols = 0;
int ystore_rows = 0;
int ystore_cols = 0;
bool ystore_deferred = false;          // SetYStoreDeferred: not run yet
bool ystore_shared = false;            // SetYStoreShared: must reach memory
NpuFcJob ystore_job;
bool ystore_x_in_store = false;
bool ystore_input_in_ddr = false;
int ystore_x_base = 0;
int32_t column_sums[gplan::kMaxColumnSums];
int column_sums_tensor = -1;
int column_sums_count = 0;
bool column_sums_in_npu = false;
uint32_t column_sums_job = 0;
int32_t row_sums[gplan::kMaxRowSums];
int row_sums_tensor = -1;
// SetRowSumsKept: rows from here on take their sums from kept_sums
int kept_from = -1;
const int32_t* kept_sums = nullptr;
// DeclareGatherTable
const int kGatherTables = 4;
int gather_out[kGatherTables] = {-1, -1, -1, -1};
const int8_t* gather_table[kGatherTables];
int gather_rows[kGatherTables], gather_cols[kGatherTables];
int row_sums_rows = 0;
int row_sums_cols = 0;
bool row_sums_in_npu = false;           // not read out yet (SetRowSumsInNpu)
uint32_t row_sums_job = 0;              // npu_job_counter() when they were made
uint8_t mean_use[kMaxTensors];
const int kMaxLnChains = 32;
gplan::LnChain ln_chain[kMaxLnChains];
int ln_chains = 0;
uint8_t ln_role[kMaxTensors];          // 0, or 1..5
uint8_t ln_index[kMaxTensors];         // which chain
uint8_t ln_group_ok[kMaxTensors];      // LnGroupStart, by the first MEAN's output
uint8_t ln_x_local_ok[kMaxTensors];    // LnXOnlyInGroup, by the first MEAN's output
uint8_t ln_y_onchip_ok[kMaxTensors];   // LnYOnChipOnly, by the tail's output Y
void* transposed_ptr[kMaxTensors];
uint32_t transposed_bytes[kMaxTensors];

struct FcWeightCand {
  int out_tensor;
  const int8_t* filter;
  int out_depth;
  int accum_depth;
  const int32_t* bias;
};
const int kMaxFcCands = 96;
FcWeightCand fc_cands[kMaxFcCands];
int n_fc_cands = 0;

// Weights copied in the channel order of ffn_order.h (graph_plan.h, UseFfnOrder)
struct FfnOrderSlot {
  const int8_t* filter;   // of the model
  const int8_t* copy;
  const int32_t* bias;    // of the first layer, reordered; nullptr: the second
};
const int kMaxFfnOrderSlots = 32;
FfnOrderSlot ffn_order_slots[kMaxFfnOrderSlots];
int n_ffn_order_slots = 0;
bool xstore_permuted = false;
const FfnOrderSlot* FindFfnOrder(const int8_t* filter) {
  for (int i = 0; i < n_ffn_order_slots; ++i) {
    if (ffn_order_slots[i].filter == filter) return &ffn_order_slots[i];
  }
  return nullptr;
}

#if NPU_ENABLE && NPU_REV >= 17
const uint32_t kWcompPoolWords = 6815744u;  // 26 MB (.noinit NOLOAD on RISC-V)
#if defined(__riscv)
// 4 KB aligned: the transposed FFN down-projection weights are read in runs of
// 128 bytes per active channel, and the NPU splits a read burst at every
// 4 KB boundary. With the pool at an arbitrary address one row in eight
// crossed such a boundary (a second burst and its latency); where the pool
// landed depended on the size of everything linked before it.
__attribute__((section(".noinit"), aligned(4096))) uint32_t wcomp_pool[kWcompPoolWords];
#else
alignas(4096) uint32_t wcomp_pool[kWcompPoolWords];
#endif
#endif

bool InRange(int tensor) { return tensor >= 0 && tensor < kMaxTensors; }

size_t BytesOf(const TfLiteEvalTensor* eval) {
  size_t bytes = 0;
  if (eval == nullptr ||
      tflite::TfLiteEvalTensorByteLength(eval, &bytes) != kTfLiteOk) {
    return 0;
  }
  return bytes;
}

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
  memset(form, 0, sizeof(form));
  memset(bits, 0, sizeof(bits));
  memset(group_row, 0, sizeof(group_row));
  memset(group_reps, 0, sizeof(group_reps));
  memset(const_in_ddr, 0, sizeof(const_in_ddr));
  memset(consumers_aware, 0, sizeof(consumers_aware));
  memset(consumers_all_add, 0, sizeof(consumers_all_add));
  memset(ystore_ok, 0, sizeof(ystore_ok));
  memset(ystore_keep_ok, 0, sizeof(ystore_keep_ok));
  memset(xstore_ok, 0, sizeof(xstore_ok));
  memset(xstore_compact_ok, 0, sizeof(xstore_compact_ok));
  memset(xstore_zero, 0, sizeof(xstore_zero));
  memset(xstore_next_fc_plus1, 0, sizeof(xstore_next_fc_plus1));
  memset(xstore_consumer_fc, 0, sizeof(xstore_consumer_fc));
  memset(skip_end_plus1, 0, sizeof(skip_end_plus1));
  memset(merge_end_plus1, 0, sizeof(merge_end_plus1));
  memset(merge_to_x_ok, 0, sizeof(merge_to_x_ok));
  memset(split_role, 0, sizeof(split_role));
  memset(mean_use, 0, sizeof(mean_use));
  memset(ln_role, 0, sizeof(ln_role));
  memset(ln_group_ok, 0, sizeof(ln_group_ok));
  memset(ln_x_local_ok, 0, sizeof(ln_x_local_ok));
  memset(ln_y_onchip_ok, 0, sizeof(ln_y_onchip_ok));
  ln_chains = 0;
  memset(transposed_ptr, 0, sizeof(transposed_ptr));
  memset(transposed_bytes, 0, sizeof(transposed_bytes));
  column_sums_tensor = -1;
  column_sums_in_npu = false;
  row_sums_tensor = -1;
  kept_from = -1;
  for (int i = 0; i < kGatherTables; ++i) gather_out[i] = -1;
  row_source_tensor = -1;
  ystore_tensor = -1;
  xstore_tensor = -1;
  xstore_compacted = false;
  xcopy_tensor = -1;
  rescopy_tensor = -1;
  n_fc_cands = 0;
#if NPU_ENABLE
  npu_wcomp_reset();
  npu_outer_reset();
#if NPU_REV >= 22
  npuseq::Reset();
#endif
#endif
  fastnode::Reset();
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

  // ---- forms: which tensors only have aware consumers ----------------------
  auto code_of = [&](const tflite::Operator* op) {
    return tflite::GetBuiltinCode(codes->Get(op->opcode_index()));
  };
  static int16_t producer_plus1[kMaxTensors];
  memset(producer_plus1, 0, sizeof(producer_plus1));
  for (int t = 0; t < kMaxTensors; ++t) {
    consumers_aware[t] = consumers[t] != 0xFFFF;
    consumers_all_add[t] = consumers[t] != 0xFFFF && consumers[t] != 0;
  }
  for (uint32_t n = 0; n < ops->size(); ++n) {
    const tflite::Operator* op = ops->Get(n);
    if (op->outputs() != nullptr) {
      for (uint32_t i = 0; i < op->outputs()->size(); ++i) {
        const int t = op->outputs()->Get(i);
        if (InRange(t)) producer_plus1[t] = static_cast<int16_t>(n + 1);
      }
    }
    const tflite::BuiltinOperator code = code_of(op);
    const bool aware = code == tflite::BuiltinOperator_ADD ||
                       code == tflite::BuiltinOperator_MUL ||
                       code == tflite::BuiltinOperator_SOFTMAX ||
                       code == tflite::BuiltinOperator_BATCH_MATMUL ||
                       code == tflite::BuiltinOperator_TRANSPOSE ||
                       code == tflite::BuiltinOperator_RESHAPE ||
                       code == tflite::BuiltinOperator_FULLY_CONNECTED;
    if (op->inputs() == nullptr) continue;
    if (code != tflite::BuiltinOperator_ADD) {
      for (uint32_t i = 0; i < op->inputs()->size(); ++i) {
        const int t = op->inputs()->Get(i);
        if (InRange(t)) consumers_all_add[t] = 0;
      }
    }
    if (aware) continue;
    for (uint32_t i = 0; i < op->inputs()->size(); ++i) {
      const int t = op->inputs()->Get(i);
      if (InRange(t)) consumers_aware[t] = 0;
    }
  }

  // ---- tensors read by a MEAN over the last axis ---------------------------
  for (uint32_t n = 0; n < ops->size(); ++n) {
    const tflite::Operator* op = ops->Get(n);
    if (code_of(op) != tflite::BuiltinOperator_MEAN || op->inputs() == nullptr ||
        op->inputs()->size() != 2 || op->outputs() == nullptr ||
        op->outputs()->size() != 1) {
      continue;
    }
    const int in = op->inputs()->Get(0), axis = op->inputs()->Get(1);
    const int out = op->outputs()->Get(0);
    if (!InRange(in) || !InRange(axis) || !InRange(out)) continue;
    const tflite::Tensor* in_tensor = graph->tensors()->Get(in);
    const tflite::Tensor* axis_tensor = graph->tensors()->Get(axis);
    if (in_tensor->type() != tflite::TensorType_INT8 ||
        graph->tensors()->Get(out)->type() != tflite::TensorType_INT8 ||
        in_tensor->shape() == nullptr || model->buffers() == nullptr ||
        axis_tensor->buffer() >= model->buffers()->size()) {
      continue;
    }
    const tflite::Buffer* buffer = model->buffers()->Get(axis_tensor->buffer());
    if (buffer == nullptr || buffer->data() == nullptr ||
        buffer->data()->size() != sizeof(int32_t)) {
      continue;
    }
    int32_t a;
    memcpy(&a, buffer->data()->data(), sizeof(a));
    const int rank = static_cast<int>(in_tensor->shape()->size());
    if (a < 0) a += rank;
    if (rank < 1 || a != rank - 1) continue;
    const int producer = producer_plus1[in] - 1;
    mean_use[in] = (consumers[in] == 1 && producer >= 0 &&
                    static_cast<uint32_t>(producer) + 1 == n)
                       ? 2
                       : 1;
  }

  // ---- LayerNorm tails -------------------------------------------------------
  auto is_int8 = [&](int t) {
    return InRange(t) &&
           graph->tensors()->Get(t)->type() == tflite::TensorType_INT8;
  };
  auto is_const = [&](int t) {
    if (!InRange(t) || model->buffers() == nullptr) return false;
    const uint32_t b = graph->tensors()->Get(t)->buffer();
    if (b == 0 || b >= model->buffers()->size()) return false;
    const tflite::Buffer* buffer = model->buffers()->Get(b);
    return buffer != nullptr && buffer->data() != nullptr &&
           buffer->data()->size() != 0;
  };
  const int num_tensors = static_cast<int>(graph->tensors()->size());
  for (int t = 0; t < num_tensors; ++t) {
    const_in_ddr[t] = is_const(t) ? 1 : 0;
  }
  // total = number of elements, last = size of the last dimension
  auto shape_of = [&](int t, int* total, int* last) -> bool {
    const tflite::Tensor* tensor = graph->tensors()->Get(t);
    if (tensor->shape() == nullptr) return false;
    *total = 1;
    *last = 1;
    for (uint32_t i = 0; i < tensor->shape()->size(); ++i) {
      *last = tensor->shape()->Get(i);
      if (*last <= 0) return false;
      *total *= *last;
    }
    return true;
  };
  for (uint32_t n = 0; n + 4 < ops->size() && ln_chains < kMaxLnChains; ++n) {
    const tflite::Operator* o[5];
    bool ok = true;
    static const tflite::BuiltinOperator kCodes[5] = {
        tflite::BuiltinOperator_MUL, tflite::BuiltinOperator_MUL,
        tflite::BuiltinOperator_MUL, tflite::BuiltinOperator_SUB,
        tflite::BuiltinOperator_ADD};
    int out[5];
    for (int k = 0; k < 5 && ok; ++k) {
      o[k] = ops->Get(n + k);
      ok = code_of(o[k]) == kCodes[k] && o[k]->inputs() != nullptr &&
           o[k]->inputs()->size() == 2 && o[k]->outputs() != nullptr &&
           o[k]->outputs()->size() == 1;
      if (ok) {
        out[k] = o[k]->outputs()->Get(0);
        ok = is_int8(out[k]) && !dead[out[k]] && is_int8(o[k]->inputs()->Get(0)) &&
             is_int8(o[k]->inputs()->Get(1));
      }
    }
    if (!ok) continue;
    gplan::LnChain c;
    c.s = out[0]; c.a = out[1]; c.m = out[2]; c.d = out[3]; c.y = out[4];
    const int i10 = o[0]->inputs()->Get(0), i11 = o[0]->inputs()->Get(1);
    const int i20 = o[1]->inputs()->Get(0), i21 = o[1]->inputs()->Get(1);
    const int i30 = o[2]->inputs()->Get(0), i31 = o[2]->inputs()->Get(1);
    const int i40 = o[3]->inputs()->Get(0), i41 = o[3]->inputs()->Get(1);
    const int i50 = o[4]->inputs()->Get(0), i51 = o[4]->inputs()->Get(1);
    // n1: one constant operand (G), one computed (R)
    if (is_const(i10) == is_const(i11)) continue;
    c.r_first = is_const(i11);
    c.r = c.r_first ? i10 : i11;
    c.g = c.r_first ? i11 : i10;
    // n2, n3: S and something else
    if ((i20 == c.s) == (i21 == c.s) || (i30 == c.s) == (i31 == c.s)) continue;
    c.x_first = i21 == c.s;
    c.x = c.x_first ? i20 : i21;
    c.mean_first = i31 == c.s;
    c.mean = c.mean_first ? i30 : i31;
    // n4: constant B minus M;  n5: A and D
    if (i41 != c.m || !is_const(i40)) continue;
    c.b = i40;
    if (!((i50 == c.a && i51 == c.d) || (i50 == c.d && i51 == c.a))) continue;
    c.a_first = i50 == c.a;
    // nothing else reads the intermediate tensors
    if (consumers[c.s] != 2 || consumers[c.a] != 1 || consumers[c.m] != 1 ||
        consumers[c.d] != 1 || is_const(c.x) || is_const(c.mean)) {
      continue;
    }
    // shapes: R, Mean one per row; G, B one per column; the rest rows x cols
    int total, last, rows_r, cols_g, t2, l2;
    if (!shape_of(c.y, &total, &last) || last < 1) continue;
    c.cols = last;
    c.rows = total / last;
    if (!shape_of(c.r, &rows_r, &l2) || rows_r != c.rows || l2 != 1) continue;
    if (!shape_of(c.mean, &t2, &l2) || t2 != c.rows || l2 != 1) continue;
    if (!shape_of(c.g, &cols_g, &l2) || cols_g != c.cols || l2 != c.cols) continue;
    if (!shape_of(c.b, &t2, &l2) || t2 != c.cols || l2 != c.cols) continue;
    bool full = true;
    const int fulls[5] = {c.x, c.s, c.a, c.m, c.d};
    for (int k = 0; k < 5; ++k) {
      full = full && shape_of(fulls[k], &t2, &l2) && t2 == total && l2 == last;
    }
    if (!full || c.rows < 2 || c.cols < 2) continue;
    ln_chain[ln_chains] = c;
    for (int k = 0; k < 5; ++k) {
      ln_role[out[k]] = static_cast<uint8_t>(k + 1);
      ln_index[out[k]] = static_cast<uint8_t>(ln_chains);
    }
    ++ln_chains;
  }

  // ---- FULLY_CONNECTED results an ADD reads from the NPU ---------------------
  // The output t of FULLY_CONNECTED node n qualifies when its only reader is
  // node n + 1, an int8 ADD of t and another tensor, of the same number of
  // elements as t, that is not part of a LayerNorm tail or attention chain.
  for (uint32_t n = 0; n + 1 < ops->size(); ++n) {
    const tflite::Operator* fc = ops->Get(n);
    const tflite::Operator* add = ops->Get(n + 1);
    if (code_of(fc) != tflite::BuiltinOperator_FULLY_CONNECTED ||
        code_of(add) != tflite::BuiltinOperator_ADD ||
        fc->outputs() == nullptr || fc->outputs()->size() != 1 ||
        add->inputs() == nullptr || add->inputs()->size() != 2 ||
        add->outputs() == nullptr || add->outputs()->size() != 1) {
      continue;
    }
    const int t = fc->outputs()->Get(0);
    const int a0 = add->inputs()->Get(0), a1 = add->inputs()->Get(1);
    const int y = add->outputs()->Get(0);
    if (!InRange(t) || !InRange(y) || dead[t] || consumers[t] != 1 ||
        only_consumer[t] != static_cast<int16_t>(n + 1) ||
        (a0 == t) == (a1 == t) || !is_int8(t) || !is_int8(a0) ||
        !is_int8(a1) || !is_int8(y) || ln_role[y] != 0 ||
        chain_role[t] != 0 || chain_role[y] != 0) {
      continue;
    }
    int total_t, last_t, total_y, last_y;
    if (!shape_of(t, &total_t, &last_t) || !shape_of(y, &total_y, &last_y) ||
        total_t != total_y || last_t != last_y) {
      continue;
    }
    ystore_ok[t] = 1;
  }

  // ---- whole LayerNorm groups (ten consecutive nodes) -------------------------
  for (uint32_t n = 0; n + 9 < ops->size(); ++n) {
    const tflite::Operator* o[10];
    bool shaped = true;
    for (int k = 0; k < 10; ++k) {
      o[k] = ops->Get(n + k);
      if (o[k]->inputs() == nullptr || o[k]->outputs() == nullptr ||
          o[k]->outputs()->size() != 1) {
        shaped = false;
      }
    }
    if (!shaped || code_of(o[0]) != tflite::BuiltinOperator_MEAN ||
        code_of(o[1]) != tflite::BuiltinOperator_SQUARED_DIFFERENCE ||
        code_of(o[2]) != tflite::BuiltinOperator_MEAN ||
        code_of(o[3]) != tflite::BuiltinOperator_ADD ||
        code_of(o[4]) != tflite::BuiltinOperator_RSQRT ||
        o[0]->inputs()->size() != 2 || o[1]->inputs()->size() != 2 ||
        o[2]->inputs()->size() != 2 || o[3]->inputs()->size() != 2 ||
        o[4]->inputs()->size() != 1) {
      continue;
    }
    const int x = o[0]->inputs()->Get(0);
    const int mean = o[0]->outputs()->Get(0);
    const int sq = o[1]->outputs()->Get(0);
    const int var = o[2]->outputs()->Get(0);
    const int ve = o[3]->outputs()->Get(0);
    const int r = o[4]->outputs()->Get(0);
    const int q0 = o[1]->inputs()->Get(0), q1 = o[1]->inputs()->Get(1);
    const int e0 = o[3]->inputs()->Get(0), e1 = o[3]->inputs()->Get(1);
    if (!InRange(x) || !InRange(mean) || !InRange(sq) || !InRange(var) ||
        !InRange(ve) || !InRange(r) ||
        !((q0 == x && q1 == mean) || (q0 == mean && q1 == x)) ||
        o[2]->inputs()->Get(0) != sq || (e0 == var) == (e1 == var) ||
        o[4]->inputs()->Get(0) != ve || consumers[mean] != 2 ||
        consumers[sq] != 1 || consumers[var] != 1 || consumers[ve] != 1 ||
        consumers[r] != 1) {
      continue;
    }
    // the five nodes after them: the tail n1..n5 of one chain, in order
    bool tail = true;
    int chain_index = -1;
    for (int k = 0; k < 5 && tail; ++k) {
      const int t = o[5 + k]->outputs()->Get(0);
      if (!InRange(t) || ln_role[t] != k + 1) { tail = false; break; }
      if (k == 0) chain_index = ln_index[t];
      else if (ln_index[t] != chain_index) tail = false;
      // S, A, M, D are read only inside the tail (that is what makes it one)
    }
    if (!tail) continue;
    const gplan::LnChain& ch = ln_chain[chain_index];
    if (ch.r != r || ch.mean != mean || ch.x != x) continue;
    ln_group_ok[mean] = 1;
    if (consumers[x] == 3) ln_x_local_ok[mean] = 1;
  }

  // ---- ADD results a LayerNorm reads from the NPU (rev 12) --------------------
  // The output y of ADD node n qualifies when node n + 1 is the MEAN over the
  // last axis of y and node n + 2 the SQUARED_DIFFERENCE of y and that mean:
  // no other node runs between the ADD and the pass that writes y to memory.
  for (uint32_t n = 0; n + 2 < ops->size(); ++n) {
    const tflite::Operator* add = ops->Get(n);
    const tflite::Operator* mean = ops->Get(n + 1);
    const tflite::Operator* sq = ops->Get(n + 2);
    if (code_of(add) != tflite::BuiltinOperator_ADD ||
        code_of(mean) != tflite::BuiltinOperator_MEAN ||
        code_of(sq) != tflite::BuiltinOperator_SQUARED_DIFFERENCE ||
        add->outputs() == nullptr || add->outputs()->size() != 1 ||
        mean->inputs() == nullptr || mean->inputs()->size() != 2 ||
        mean->outputs() == nullptr || mean->outputs()->size() != 1 ||
        sq->inputs() == nullptr || sq->inputs()->size() != 2) {
      continue;
    }
    const int y = add->outputs()->Get(0);
    const int m = mean->outputs()->Get(0);
    const int s0 = sq->inputs()->Get(0), s1 = sq->inputs()->Get(1);
    if (!InRange(y) || !InRange(m) || dead[y] || !is_int8(y) || !is_int8(m) ||
        mean->inputs()->Get(0) != y || mean_use[y] != 1 ||
        !((s0 == y && s1 == m) || (s0 == m && s1 == y))) {
      continue;
    }
    ystore_keep_ok[y] = 1;
  }

  // ---- reshape / transpose chains around BATCH_MATMUL ----------------------
  auto dims_of = [&](int t, int* dims) -> int {
    const tflite::Tensor* tensor = graph->tensors()->Get(t);
    if (tensor->shape() == nullptr || tensor->shape()->size() > 4) return -1;
    const int rank = static_cast<int>(tensor->shape()->size());
    for (int i = 0; i < rank; ++i) dims[i] = tensor->shape()->Get(i);
    return rank;
  };
  // the single consumer of t, if it has opcode `code` and reads t as input 0
  auto next_op = [&](int t, tflite::BuiltinOperator code)
      -> const tflite::Operator* {
    if (!InRange(t) || consumers[t] != 1) return nullptr;
    const tflite::Operator* op = ops->Get(only_consumer[t]);
    if (code_of(op) != code || op->inputs() == nullptr ||
        op->inputs()->size() < 1 || op->outputs() == nullptr ||
        op->outputs()->size() != 1 || !InRange(op->outputs()->Get(0))) {
      return nullptr;
    }
    if (code != tflite::BuiltinOperator_BATCH_MATMUL &&
        op->inputs()->Get(0) != t) {
      return nullptr;
    }
    return op;
  };
  auto swaps_middle = [&](const tflite::Operator* op) -> bool {
    if (op->inputs()->size() < 2 || !InRange(op->inputs()->Get(1))) return false;
    const tflite::Tensor* perm = graph->tensors()->Get(op->inputs()->Get(1));
    if (model->buffers() == nullptr || perm->buffer() >= model->buffers()->size()) {
      return false;
    }
    const tflite::Buffer* buffer = model->buffers()->Get(perm->buffer());
    if (buffer == nullptr || buffer->data() == nullptr ||
        buffer->data()->size() != 4 * sizeof(int32_t)) {
      return false;
    }
    int32_t p[4];
    memcpy(p, buffer->data()->data(), sizeof(p));
    return p[0] == 0 && p[1] == 2 && p[2] == 1 && p[3] == 3;
  };
  for (uint32_t n = 0; n < ops->size(); ++n) {
    const tflite::Operator* op = ops->Get(n);
    if (op->outputs() == nullptr || op->outputs()->size() != 1) continue;
    const int t0 = op->outputs()->Get(0);
    if (!InRange(t0) || dead[t0]) continue;
    int d1[4], d2[4], d0[4];
    if (code_of(op) == tflite::BuiltinOperator_FULLY_CONNECTED) {
      const tflite::Operator* reshape =
          next_op(t0, tflite::BuiltinOperator_RESHAPE);
      if (reshape == nullptr) continue;
      const int t1 = reshape->outputs()->Get(0);
      const tflite::Operator* transpose =
          next_op(t1, tflite::BuiltinOperator_TRANSPOSE);
      if (transpose == nullptr || !swaps_middle(transpose)) continue;
      const int t2 = transpose->outputs()->Get(0);
      const tflite::Operator* bmm =
          next_op(t2, tflite::BuiltinOperator_BATCH_MATMUL);
      if (bmm == nullptr || bmm->inputs()->size() != 2) continue;
      const int lhs = bmm->inputs()->Get(0), rhs = bmm->inputs()->Get(1);
      if ((lhs == t2) == (rhs == t2) || !InRange(lhs)) continue;
      const int rank0 = dims_of(t0, d0);
      if (rank0 < 1 || dims_of(t1, d1) != 4 || dims_of(t2, d2) != 4) continue;
      int total0 = 1;
      for (int i = 0; i < rank0; ++i) total0 *= d0[i];
      const int tokens = d1[1], heads = d1[2], depth = d1[3];
      if (d1[0] != 1 || d2[0] != 1 || d2[1] != heads || d2[2] != tokens ||
          d2[3] != depth || heads < 1 || heads > 255 || depth < 1 ||
          d0[rank0 - 1] != heads * depth || total0 != tokens * heads * depth) {
        continue;
      }
      const auto* options = bmm->builtin_options_as_BatchMatMulOptions();
      const int lhs_producer = producer_plus1[lhs] - 1;
      const bool after_softmax =
          lhs_producer >= 0 && code_of(ops->Get(lhs_producer)) ==
                                   tflite::BuiltinOperator_SOFTMAX;
      Split& s = split_role[t0];
      s.end_plus1 = static_cast<int16_t>(t2 + 1);
      s.bmm_lhs = static_cast<int16_t>(lhs);
      s.bmm_out = static_cast<int16_t>(bmm->outputs()->Get(0));
      s.heads = static_cast<uint16_t>(heads);
      s.depth = static_cast<uint16_t>(depth);
      s.bmm_operand = rhs == t2 ? 1 : 0;
      s.slot = static_cast<uint8_t>(s.bmm_operand + (after_softmax ? 2 : 0));
      s.bmm_adj_x = options != nullptr && options->adj_x();
      s.bmm_adj_y = options != nullptr && options->adj_y();
      skip_end_plus1[t1] = static_cast<int16_t>(t2 + 1);
      skip_end_plus1[t2] = static_cast<int16_t>(t2 + 1);
    } else if (code_of(op) == tflite::BuiltinOperator_BATCH_MATMUL) {
      const tflite::Operator* transpose =
          next_op(t0, tflite::BuiltinOperator_TRANSPOSE);
      if (transpose == nullptr || !swaps_middle(transpose)) continue;
      const int t4 = transpose->outputs()->Get(0);
      const tflite::Operator* reshape =
          next_op(t4, tflite::BuiltinOperator_RESHAPE);
      if (reshape == nullptr) continue;
      const int t5 = reshape->outputs()->Get(0);
      if (!consumers_aware[t5] || dead[t5]) continue;
      const int rank5 = dims_of(t5, d2);
      if (dims_of(t0, d0) != 4 || dims_of(t4, d1) != 4 || rank5 < 1) continue;
      int total5 = 1;
      for (int i = 0; i < rank5; ++i) total5 *= d2[i];
      const int heads = d0[1], tokens = d0[2], depth = d0[3];
      if (d0[0] != 1 || d1[0] != 1 || d1[1] != tokens || d1[2] != heads ||
          d1[3] != depth || d2[rank5 - 1] != heads * depth ||
          total5 != tokens * heads * depth) {
        continue;
      }
      merge_end_plus1[t0] = static_cast<int16_t>(t5 + 1);
      skip_end_plus1[t4] = static_cast<int16_t>(t5 + 1);
      skip_end_plus1[t5] = static_cast<int16_t>(t5 + 1);
    }
  }

  auto weights_zp_zero = [&](int w) -> bool {
    if (!is_const(w) || !is_int8(w)) return false;
    const auto* q = graph->tensors()->Get(w)->quantization();
    if (q == nullptr || q->zero_point() == nullptr ||
        q->zero_point()->size() == 0) {
      return false;
    }
    for (uint32_t i = 0; i < q->zero_point()->size(); ++i) {
      if (q->zero_point()->Get(i) != 0) return false;
    }
    return true;
  };

  // ---- FULLY_CONNECTED -> FULLY_CONNECTED kept in the NPU ------------------
  // The output t of FULLY_CONNECTED node n is the input (x) of node n + 1, a
  // FULLY_CONNECTED, and nothing else reads it; every row of both outputs is
  // needed and node n + 1 is not the head of a reshape/transpose chain.
  for (uint32_t n = 0; n + 1 < ops->size(); ++n) {
    const tflite::Operator* fc1 = ops->Get(n);
    const tflite::Operator* fc2 = ops->Get(n + 1);
    if (code_of(fc1) != tflite::BuiltinOperator_FULLY_CONNECTED ||
        code_of(fc2) != tflite::BuiltinOperator_FULLY_CONNECTED ||
        fc1->outputs() == nullptr || fc1->outputs()->size() != 1 ||
        fc2->inputs() == nullptr || fc2->inputs()->size() < 2 ||
        fc2->outputs() == nullptr || fc2->outputs()->size() != 1) {
      continue;
    }
    const int t = fc1->outputs()->Get(0);
    const int y = fc2->outputs()->Get(0);
    if (!InRange(t) || !InRange(y) || dead[t] || dead[y] ||
        consumers[t] != 1 || fc2->inputs()->Get(0) != t ||
        !is_int8(t) || !is_int8(y) || split_role[y].end_plus1 != 0 ||
        split_role[t].end_plus1 != 0) {
      continue;
    }
    int total_t = 0, last_t = 0, total_y = 0, last_y = 0;
    if (!shape_of(t, &total_t, &last_t) || !shape_of(y, &total_y, &last_y) ||
        last_t < 1 || last_y < 1 || total_t / last_t != total_y / last_y) {
      continue;
    }
    const int batches_fc = total_t / last_t;
    const int rows_t =
        needed[t] == kAll
            ? batches_fc
            : static_cast<int>((needed[t] + last_t - 1) / last_t);
    const int rows_y =
        needed[y] == kAll
            ? batches_fc
            : static_cast<int>((needed[y] + last_y - 1) / last_y);
    if (rows_t < 1 || rows_t != rows_y) continue;
    xstore_ok[t] = 1;
    const auto* qt = graph->tensors()->Get(t)->quantization();
    if (qt != nullptr && qt->zero_point() != nullptr &&
        qt->zero_point()->size() == 1) {
      const int64_t zp = qt->zero_point()->Get(0);
      if (zp >= -128 && zp <= 127 && last_t <= NPU_FC_MAX_ACCUM &&
          (last_t & 3) == 0 &&
          ((last_t + NPU_FC_MAX_OUTC - 1) / NPU_FC_MAX_OUTC) >= 4 &&
          last_y >= 4 && last_y <= NPU_FC_MAX_OUTC && (last_y & 3) == 0 &&
          weights_zp_zero(fc2->inputs()->Get(1))) {
        xstore_compact_ok[t] = 1;
        xstore_zero[t] = static_cast<int8_t>(zp);
        xstore_next_fc_plus1[t] = static_cast<int16_t>(y + 1);
        xstore_consumer_fc[y] = 1;
      }
    }
  }

  // ---- LayerNorm outputs Y whose live consumers all read XCopy / ResCopy ----
  auto op_is_dead = [&](uint32_t idx) -> bool {
    const tflite::Operator* op = ops->Get(idx);
    if (op->outputs() == nullptr || op->outputs()->size() == 0) return false;
    for (uint32_t i = 0; i < op->outputs()->size(); ++i) {
      const int t = op->outputs()->Get(i);
      if (!InRange(t) || dead[t] == 0) return false;
    }
    return true;
  };
  for (uint32_t n = 0; n < ops->size(); ++n) {
    const tflite::Operator* bmm = ops->Get(n);
    if (code_of(bmm) != tflite::BuiltinOperator_BATCH_MATMUL ||
        bmm->outputs() == nullptr || bmm->outputs()->size() != 1) {
      continue;
    }
    const int t0 = bmm->outputs()->Get(0);
    if (!InRange(t0) || merge_end_plus1[t0] <= 0) continue;
    const int t5 = merge_end_plus1[t0] - 1;
    if (!InRange(t5) || dead[t5] || consumers[t5] != 1 ||
        only_consumer[t5] <= static_cast<int>(n)) {
      continue;
    }
    const uint32_t m_fc = static_cast<uint32_t>(only_consumer[t5]);
    bool intervening_ok = true;
    for (uint32_t k = n + 1; k < m_fc; ++k) {
      if (op_is_dead(k)) continue;
      const tflite::Operator* kop = ops->Get(k);
      if (kop->outputs() == nullptr || kop->outputs()->size() != 1) {
        intervening_ok = false;
        break;
      }
      const int kt = kop->outputs()->Get(0);
      if (!InRange(kt) || skip_end_plus1[kt] != t5 + 1) {
        intervening_ok = false;
        break;
      }
    }
    if (!intervening_ok) continue;
    const tflite::Operator* fc = ops->Get(m_fc);
    if (code_of(fc) != tflite::BuiltinOperator_FULLY_CONNECTED ||
        fc->inputs() == nullptr || fc->inputs()->size() < 2 ||
        fc->outputs() == nullptr || fc->outputs()->size() != 1 ||
        fc->inputs()->Get(0) != t5) {
      continue;
    }
    bool other_reads_t5 = false;
    for (uint32_t i = 1; i < fc->inputs()->size(); ++i) {
      if (fc->inputs()->Get(i) == t5) other_reads_t5 = true;
    }
    if (other_reads_t5) continue;
    const int w_fc = fc->inputs()->Get(1);
    const int out_fc = fc->outputs()->Get(0);
    int tot5 = 0, cols5 = 0, tot_w = 0, accum_d = 0, tot_o = 0, out_d = 0;
    if (!InRange(out_fc) || dead[out_fc] || !is_int8(t5) || !is_int8(out_fc) ||
        xstore_ok[out_fc] != 0 || split_role[out_fc].end_plus1 != 0 ||
        !weights_zp_zero(w_fc) || !shape_of(t5, &tot5, &cols5) ||
        cols5 < 4 || (cols5 & 3) != 0 || cols5 > NPU_FC_MAX_OUTC ||
        !shape_of(w_fc, &tot_w, &accum_d) || accum_d != cols5 ||
        !shape_of(out_fc, &tot_o, &out_d) || out_d < 4 || (out_d & 3) != 0 ||
        out_d > NPU_FC_MAX_ACCUM) {
      continue;
    }
    const int rows5 = tot5 / cols5;
    const int batches_o = tot_o / out_d;
    const int rows_o =
        needed[out_fc] == kAll
            ? batches_o
            : static_cast<int>((needed[out_fc] + out_d - 1) / out_d);
    if (rows5 < 1 || rows5 > NPU_FC_MAX_ROWS || rows_o < 1 || rows_o > rows5) {
      continue;
    }
    merge_to_x_ok[t5] = 1;
  }

  for (int ci = 0; ci < ln_chains; ++ci) {
    const int y = ln_chain[ci].y;
    if (!InRange(y) || dead[y] || consumers[y] == 0xFFFF ||
        producer_plus1[y] <= 0) {
      continue;
    }
    const uint32_t n_ln = static_cast<uint32_t>(producer_plus1[y] - 1);
    int total_y = 0, cols_y = 0;
    if (!shape_of(y, &total_y, &cols_y) || cols_y < 4 || (cols_y & 3) != 0 ||
        cols_y > NPU_FC_MAX_OUTC || cols_y > NPU_EW_MAX_COLS) {
      continue;
    }
    const int batches_y = total_y / cols_y;
    const int rows_y =
        needed[y] == kAll
            ? batches_y
            : static_cast<int>((needed[y] + cols_y - 1) / cols_y);
    if (rows_y < 1 || rows_y > NPU_FC_MAX_ROWS) continue;

    auto is_kind_x = [&](uint32_t m, bool* keeps_xcopy) -> bool {
      *keeps_xcopy = false;
      const tflite::Operator* op = ops->Get(m);
      if (code_of(op) != tflite::BuiltinOperator_FULLY_CONNECTED ||
          op->inputs() == nullptr || op->inputs()->size() < 2 ||
          op->outputs() == nullptr || op->outputs()->size() != 1) {
        return false;
      }
      if (op->inputs()->Get(0) != y) return false;
      for (uint32_t i = 1; i < op->inputs()->size(); ++i) {
        if (op->inputs()->Get(i) == y) return false;
      }
      const int w = op->inputs()->Get(1);
      const int out = op->outputs()->Get(0);
      if (!InRange(out) || !is_int8(out) || !weights_zp_zero(w)) return false;
      int total_w = 0, accum_d = 0, total_o = 0, out_d = 0;
      if (!shape_of(w, &total_w, &accum_d) ||
          !shape_of(out, &total_o, &out_d) || accum_d != cols_y || out_d < 4 ||
          (out_d & 3) != 0 || out_d > NPU_FC_MAX_ACCUM) {
        return false;
      }
      const int batches_o = total_o / out_d;
      const int rows_o =
          needed[out] == kAll
              ? batches_o
              : static_cast<int>((needed[out] + out_d - 1) / out_d);
      if (rows_o < 1 || rows_o > rows_y) return false;
      if (split_role[out].end_plus1 != 0) {
        const Split& sp = split_role[out];
        if (rows_o != batches_o || sp.heads * sp.depth != out_d ||
            sp.depth < 4 || (sp.depth & 3) != 0 ||
            sp.depth > NPU_FC_MAX_OUTC || ((batches_o * sp.depth) & 3) != 0) {
          return false;
        }
        *keeps_xcopy = true;
        return true;
      }
      if (xstore_ok[out]) {
        const int blocks = (out_d + NPU_FC_MAX_OUTC - 1) / NPU_FC_MAX_OUTC;
        return blocks - 1 == NPU_LN_X_BLOCK;
      }
      if (ystore_ok[out]) {
        return false;  // SetYStoreDeferred expects x at word 0, not X_BASE
      }
      *keeps_xcopy = true;
      return true;
    };

    bool all_ok = true;
    int live_readers = 0;
    for (uint32_t m = 0; m < ops->size() && all_ok; ++m) {
      if (op_is_dead(m)) continue;
      const tflite::Operator* op = ops->Get(m);
      if (op->inputs() == nullptr) continue;
      bool reads_y = false;
      for (uint32_t i = 0; i < op->inputs()->size(); ++i) {
        if (op->inputs()->Get(i) == y) reads_y = true;
      }
      if (!reads_y) continue;
      if (m <= n_ln) {
        all_ok = false;
        break;
      }
      ++live_readers;
      bool keeps_dummy = false;
      if (is_kind_x(m, &keeps_dummy)) {
        // Every live op in (n_ln, m) must leave XCopy valid.
        for (uint32_t k = n_ln + 1; k < m && all_ok; ++k) {
          if (op_is_dead(k)) continue;
          bool keeps = false;
          if (is_kind_x(k, &keeps) && keeps) continue;
          const tflite::Operator* ok_op = ops->Get(k);
          if (ok_op->outputs() == nullptr || ok_op->outputs()->size() != 1) {
            all_ok = false;
            break;
          }
          const int kt = ok_op->outputs()->Get(0);
          if (!InRange(kt)) {
            all_ok = false;
            break;
          }
          if (skip_end_plus1[kt] != 0 ||
              chain_role[kt] != gplan::kChainNone ||
              uniform_set[kt] != 0 ||
              code_of(ok_op) == tflite::BuiltinOperator_SOFTMAX) {
            continue;
          }
          const tflite::BuiltinOperator kc = code_of(ok_op);
          bool ew_never_npu = false;
          if ((kc == tflite::BuiltinOperator_ADD ||
               kc == tflite::BuiltinOperator_SUB ||
               kc == tflite::BuiltinOperator_MUL ||
               kc == tflite::BuiltinOperator_SQUARED_DIFFERENCE) &&
              ln_role[kt] != 5 && ok_op->inputs() != nullptr &&
              ok_op->inputs()->size() == 2) {
            const int i0 = ok_op->inputs()->Get(0);
            const int i1 = ok_op->inputs()->Get(1);
            const bool resadd_cand =
                kc == tflite::BuiltinOperator_ADD &&
                ((InRange(i0) && ystore_ok[i0] != 0) ||
                 (InRange(i1) && ystore_ok[i1] != 0));
            int tot_k = 0, cols_k = 0, t0 = 0, c0 = 0, t1 = 0, c1 = 0;
            if (!resadd_cand && shape_of(kt, &tot_k, &cols_k) &&
                ((cols_k & 3) != 0 || cols_k < 4 ||
                 cols_k > NPU_EW_MAX_COLS ||
                 (tot_k / cols_k) > NPU_EW_MAX_ROWS ||
                 (shape_of(i0, &t0, &c0) && t0 == 1) ||
                 (shape_of(i1, &t1, &c1) && t1 == 1))) {
              ew_never_npu = true;
            }
          }
          if (!ew_never_npu) {
            all_ok = false;
          }
        }
        continue;
      }
      // Kind R: residual ADD immediately following a ystore_ok FC.
      if (code_of(op) == tflite::BuiltinOperator_ADD && m > n_ln + 1 &&
          op->inputs()->size() == 2 && op->outputs() != nullptr &&
          op->outputs()->size() == 1) {
        const int a0 = op->inputs()->Get(0), a1 = op->inputs()->Get(1);
        const int out_add = op->outputs()->Get(0);
        const int fc_t = (a0 == y) ? a1 : a0;
        const tflite::Operator* prev_fc = ops->Get(m - 1);
        int tot_add = 0, cols_add = 0;
        if ((a0 == y) != (a1 == y) && InRange(fc_t) && InRange(out_add) &&
            ystore_ok[fc_t] != 0 &&
            code_of(prev_fc) == tflite::BuiltinOperator_FULLY_CONNECTED &&
            prev_fc->outputs() != nullptr && prev_fc->outputs()->size() == 1 &&
            prev_fc->outputs()->Get(0) == fc_t &&
            prev_fc->inputs() != nullptr && prev_fc->inputs()->size() >= 2 &&
            weights_zp_zero(prev_fc->inputs()->Get(1)) &&
            shape_of(out_add, &tot_add, &cols_add) && cols_add == cols_y) {
          int tot_fw = 0, acc_fw = 0;
          const int batches_add = tot_add / cols_add;
          const int rows_add =
              needed[out_add] == kAll
                  ? batches_add
                  : static_cast<int>((needed[out_add] + cols_add - 1) /
                                     cols_add);
          if (shape_of(prev_fc->inputs()->Get(1), &tot_fw, &acc_fw) &&
              acc_fw >= 4 && (acc_fw & 3) == 0 && acc_fw <= NPU_FC_MAX_ACCUM &&
              rows_add >= 1 && rows_add <= rows_y) {
            // No live op in (n_ln, m) may write rmem (OP_LNTAIL or OP_YLOAD).
            for (uint32_t k = n_ln + 1; k < m && all_ok; ++k) {
              if (op_is_dead(k)) continue;
              const tflite::Operator* ok_op = ops->Get(k);
              if (ok_op->outputs() == nullptr ||
                  ok_op->outputs()->size() != 1) {
                all_ok = false;
                break;
              }
              const int kt = ok_op->outputs()->Get(0);
              bool maybe_yload = false;
              if (code_of(ok_op) == tflite::BuiltinOperator_ADD &&
                  ok_op->inputs() != nullptr && ok_op->inputs()->size() == 2) {
                const int i0 = ok_op->inputs()->Get(0);
                const int i1 = ok_op->inputs()->Get(1);
                maybe_yload = (InRange(i0) && ystore_ok[i0] != 0) ||
                              (InRange(i1) && ystore_ok[i1] != 0);
              }
              if (!InRange(kt) || ln_role[kt] == 5 || maybe_yload) {
                all_ok = false;
              }
            }
            continue;
          }
        }
      }
      all_ok = false;
    }
    if (all_ok && live_readers > 0) ln_y_onchip_ok[y] = 1;
  }

  usable = true;
#if NPU_ENABLE && NPU_REV >= 17
  {
    npu_wcomp_reset();
    npu_outer_reset();
    uint32_t pool_used = 0;
    n_ffn_order_slots = 0;
#if NPU_REV >= 23
    // The feed-forward pairs, first layer first: both layers' weights in the
    // channel order of ffn_order.h.
    auto cand_of = [&](int out_tensor) -> const FcWeightCand* {
      for (int i = 0; i < n_fc_cands; ++i) {
        if (fc_cands[i].out_tensor == out_tensor) return &fc_cands[i];
      }
      return nullptr;
    };
    int pair = 0;
    for (int t = 0; t < kMaxTensors && pair < kFfnOrderLayers; ++t) {
      if (xstore_compact_ok[t] == 0) continue;
      const FcWeightCand* c1 = cand_of(t);
      const FcWeightCand* c2 = cand_of(xstore_next_fc_plus1[t] - 1);
      if (c1 == nullptr || c2 == nullptr || dead[t] != 0 ||
          c1->out_depth != kFfnOrderChannels ||
          c2->accum_depth != kFfnOrderChannels || c1->bias == nullptr ||
          FindFfnOrder(c1->filter) != nullptr ||
          FindFfnOrder(c2->filter) != nullptr ||
          n_ffn_order_slots + 2 > kMaxFfnOrderSlots) {
        continue;
      }
      const uint16_t* order = kFfnOrder[pair++];
      const uint32_t words1 =
          static_cast<uint32_t>(c1->out_depth * c1->accum_depth) >> 2;
      const uint32_t words2 =
          static_cast<uint32_t>(c2->out_depth * c2->accum_depth) >> 2;
      uint32_t at = (pool_used + 1023u) & ~1023u;   // 4 KB
      if (at + words1 + kFfnOrderChannels + words2 > kWcompPoolWords) break;
      int8_t* w1 = reinterpret_cast<int8_t*>(wcomp_pool + at);
      int8_t* w2 = reinterpret_cast<int8_t*>(wcomp_pool + at + words1);
      int32_t* b1 =
          reinterpret_cast<int32_t*>(wcomp_pool + at + words1 + words2);
      const int ad1 = c1->accum_depth;
      for (int c = 0; c < kFfnOrderChannels; ++c) {
        memcpy(w1 + static_cast<size_t>(c) * ad1,
               c1->filter + static_cast<size_t>(order[c]) * ad1,
               static_cast<size_t>(ad1));
        b1[c] = c1->bias[order[c]];
      }
      for (int oc = 0; oc < c2->out_depth; ++oc) {
        const int8_t* src =
            c2->filter + static_cast<size_t>(oc) * kFfnOrderChannels;
        int8_t* dst = w2 + static_cast<size_t>(oc) * kFfnOrderChannels;
        for (int c = 0; c < kFfnOrderChannels; ++c) dst[c] = src[order[c]];
      }
      ffn_order_slots[n_ffn_order_slots++] = {c1->filter, w1, b1};
      ffn_order_slots[n_ffn_order_slots++] = {c2->filter, w2, nullptr};
      pool_used = at + words1 + words2 + kFfnOrderChannels;
    }
#endif
    struct Slice {
      const int8_t* ptr;
      uint32_t bytes;
    };
    const int kMaxSlices = 240;
    Slice slices[kMaxSlices];
    int n_slices = 0;
    auto add_slice = [&](const int8_t* p, uint32_t b) {
      if (b < 4 || (b & 3u) != 0 || ((uintptr_t)p & 3u) != 0) return;
      for (int i = 0; i < n_slices; ++i) {
        if (slices[i].ptr == p && slices[i].bytes == b) return;
      }
      if (n_slices < kMaxSlices) {
        slices[n_slices].ptr = p;
        slices[n_slices].bytes = b;
        ++n_slices;
      }
    };
    for (int i = 0; i < n_fc_cands; ++i) {
      const FcWeightCand& c = fc_cands[i];
      if (!InRange(c.out_tensor) || dead[c.out_tensor] != 0) continue;
      if (c.out_depth < 4 || (c.out_depth & 3) != 0 || c.accum_depth < 4 ||
          c.accum_depth > NPU_FC_MAX_ACCUM || (c.accum_depth & 3) != 0 ||
          ((uintptr_t)c.filter & 3u) != 0) {
        continue;
      }
#if NPU_REV >= 18
      if (xstore_consumer_fc[c.out_tensor] != 0 &&
          c.out_depth <= NPU_FC_MAX_OUTC) {
        const uint32_t aligned_used = (pool_used + 1023u) & ~1023u;
        const uint32_t wt_words =
            static_cast<uint32_t>(npu_outer_bytes(c.out_depth, c.accum_depth)) >> 2;
        if (aligned_used + wt_words <= kWcompPoolWords) {
          uint32_t* dst_w = wcomp_pool + aligned_used;
          const FfnOrderSlot* ordered = FindFfnOrder(c.filter);
          const int8_t* src_w = ordered != nullptr ? ordered->copy : c.filter;
          const int od = c.out_depth;
          const int ad = c.accum_depth;
          // 32x32 byte 2D tiling (1 KB src + 1 KB dst per tile) eliminates
          // D-cache set thrashing on both 2048-B src rows and 512-B dst rows.
          for (int oc0 = 0; oc0 < od; oc0 += 32) {
            const int oc_lim = (oc0 + 32 < od) ? (oc0 + 32) : od;
            for (int d0 = 0; d0 < ad; d0 += 32) {
              const int d_lim = (d0 + 32 < ad) ? (d0 + 32) : ad;
              for (int oc = oc0; oc < oc_lim; oc += 4) {
                // word of (oc, d = 0); the next d is one 128-byte slot further
                const size_t at = npu_outer_offset(oc, 0, ad) >> 2;
                const int od_w = NPU_OUTER_TILE >> 2;
                for (int d = d0; d < d_lim; d += 4) {
                  const uint32_t r0 =
                      *reinterpret_cast<const uint32_t*>(src_w + (oc + 0) * ad + d);
                  const uint32_t r1 =
                      *reinterpret_cast<const uint32_t*>(src_w + (oc + 1) * ad + d);
                  const uint32_t r2 =
                      *reinterpret_cast<const uint32_t*>(src_w + (oc + 2) * ad + d);
                  const uint32_t r3 =
                      *reinterpret_cast<const uint32_t*>(src_w + (oc + 3) * ad + d);
                  dst_w[at + (d + 0) * od_w] =
                      (r0 & 0xFFu) | ((r1 & 0xFFu) << 8) | ((r2 & 0xFFu) << 16) |
                      ((r3 & 0xFFu) << 24);
                  dst_w[at + (d + 1) * od_w] =
                      ((r0 >> 8) & 0xFFu) | (((r1 >> 8) & 0xFFu) << 8) |
                      (((r2 >> 8) & 0xFFu) << 16) | (((r3 >> 8) & 0xFFu) << 24);
                  dst_w[at + (d + 2) * od_w] =
                      ((r0 >> 16) & 0xFFu) | (((r1 >> 16) & 0xFFu) << 8) |
                      (((r2 >> 16) & 0xFFu) << 16) | (((r3 >> 16) & 0xFFu) << 24);
                  dst_w[at + (d + 3) * od_w] =
                      (r0 >> 24) | ((r1 >> 24) << 8) | ((r2 >> 24) << 16) |
                      ((r3 >> 24) << 24);
                }
              }
            }
          }
          if (npu_outer_add(src_w, od, ad,
                            reinterpret_cast<const int8_t*>(dst_w))) {
            pool_used = aligned_used + wt_words;
            continue;
          }
        }
      }
#endif
      const Split& sp = split_role[c.out_tensor];
      const bool has_split =
          sp.end_plus1 > 0 &&
          static_cast<int>(sp.heads) * static_cast<int>(sp.depth) ==
              c.out_depth &&
          sp.depth >= 4 && (sp.depth & 3u) == 0 &&
          sp.depth <= NPU_FC_MAX_OUTC;
      const bool is_colsum =
          has_split && sp.bmm_operand == 1 && !sp.bmm_adj_x && !sp.bmm_adj_y &&
          InRange(sp.bmm_lhs) && uniform_set[sp.bmm_lhs] != 0 &&
          InRange(sp.bmm_out) && merge_end_plus1[sp.bmm_out] > 0 &&
          c.out_depth <= gplan::kMaxColumnSums;
      const int end_t = sp.end_plus1 - 1;
      const bool is_flat_one =
          has_split && !is_colsum && NPU_REV >= 2 && sp.bmm_operand == 1 &&
          !sp.bmm_adj_y && c.out_depth <= NPU_FC_MAX_OUTC && InRange(end_t) &&
          transposed_ptr[end_t] != nullptr;
      if (has_split && !is_colsum && !is_flat_one) {
        const uint32_t sb =
            static_cast<uint32_t>(sp.depth) * static_cast<uint32_t>(c.accum_depth);
        for (uint16_t h = 0; h < sp.heads; ++h) {
          add_slice(c.filter + static_cast<size_t>(h) * sb, sb);
        }
      } else {
        for (int c0 = 0; c0 < c.out_depth; c0 += NPU_FC_MAX_OUTC) {
          const int outc = c.out_depth - c0 < NPU_FC_MAX_OUTC
                               ? c.out_depth - c0
                               : NPU_FC_MAX_OUTC;
          add_slice(c.filter + static_cast<size_t>(c0) * c.accum_depth,
                    static_cast<uint32_t>(outc * c.accum_depth));
        }
      }
    }
    int encoded = 0;
    if (NPU_WCOMP_ENABLE && n_slices > 0) {
      uint32_t hist[256] = {};
      for (int i = 0; i < n_slices; ++i) {
        const uint32_t* w = reinterpret_cast<const uint32_t*>(slices[i].ptr);
        const uint32_t nw = slices[i].bytes >> 2;
        const uint32_t step = nw >= 1024u ? 16u : 1u;
        for (uint32_t k = 0; k < nw; k += step) {
          const uint32_t v = w[k];
          ++hist[v & 0xFFu];
          ++hist[(v >> 8) & 0xFFu];
          ++hist[(v >> 16) & 0xFFu];
          ++hist[v >> 24];
        }
      }
      uint32_t hw_words[75];
      uint16_t pack_lut[256];
      npu_wcomp_build_codebook(hist, hw_words, pack_lut);
      for (int i = 0; i < 75; ++i) {
        npu_vec_write(NPU_VEC_WCOMP, static_cast<uint32_t>(i), hw_words[i]);
      }
      for (int i = 0; i < n_slices; ++i) {
#ifdef NPU_WCOMP_MAX_SLICES
        if (encoded >= (NPU_WCOMP_MAX_SLICES)) break;
#endif
        if (pool_used >= kWcompPoolWords) break;
        const uint32_t raw_words = slices[i].bytes >> 2;
        const uint32_t beats = npu_wcomp_encode_slice(
            slices[i].ptr, slices[i].bytes, pack_lut,
            wcomp_pool + pool_used, kWcompPoolWords - pool_used);
        if (beats > 0 && beats < raw_words) {
          if (npu_wcomp_add(slices[i].ptr, slices[i].bytes,
                            wcomp_pool + pool_used, beats)) {
            pool_used += beats;
            ++encoded;
          }
        }
      }
      if (encoded > 0) {
        *npu_wcomp_enabled() = true;
      }
    }
    if (pool_used > 0) {
      const uint32_t kStep = 1u << 20;   // words; 4 MB per instruction
      for (uint32_t at = 0; at < pool_used; at += kStep) {
        const uint32_t n = pool_used - at < kStep ? pool_used - at : kStep;
        npu_clean_range_force(wcomp_pool + at,
                              static_cast<size_t>(n) * sizeof(uint32_t));
      }
    }
  }
#endif
  // the recordings made at Prepare can be completed now (fast_node.h)
  fastnode::PlanFinished(context);
}

}  // namespace

namespace gplan {

void NotePrepare() { BeginDeclaration(); }

void RegisterFcWeights(int output_tensor, const int8_t* filter, int out_depth,
                       int accum_depth, const int32_t* bias) {
  BeginDeclaration();
  if (!InRange(output_tensor) || filter == nullptr) return;
  for (int i = 0; i < n_fc_cands; ++i) {
    if (fc_cands[i].out_tensor == output_tensor) {
      fc_cands[i].filter = filter;
      fc_cands[i].out_depth = out_depth;
      fc_cands[i].accum_depth = accum_depth;
      fc_cands[i].bias = bias;
      return;
    }
  }
  if (n_fc_cands < kMaxFcCands) {
    fc_cands[n_fc_cands].out_tensor = output_tensor;
    fc_cands[n_fc_cands].filter = filter;
    fc_cands[n_fc_cands].out_depth = out_depth;
    fc_cands[n_fc_cands].accum_depth = accum_depth;
    fc_cands[n_fc_cands].bias = bias;
    ++n_fc_cands;
  }
}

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

// Called at the end of a kernel's Prepare. When no node after this one can
// still declare anything (only kernels that never call the functions above
// follow), the plan is worked out now, so the first Invoke does not pay for
// it. If this guess were ever wrong, the late declaration starts a new plan
// (BeginDeclaration) and the first Eval works it out, as before.
void PrepareDone(TfLiteContext* context, const TfLiteNode* node) {
  if (finalized || node->outputs == nullptr || node->outputs->size < 1) return;
  const tflite::Model* model =
      tflite::GetMicroContext(context)->*Get(ModelMember());
  if (model == nullptr || model->subgraphs() == nullptr ||
      model->subgraphs()->size() != 1 || model->operator_codes() == nullptr) {
    return;
  }
  const tflite::SubGraph* graph = model->subgraphs()->Get(0);
  if (graph->operators() == nullptr) return;
  const auto* ops = graph->operators();
  const auto* codes = model->operator_codes();
  const int out0 = node->outputs->data[0];
  int self = -1;
  for (uint32_t n = 0; n < ops->size(); ++n) {
    const tflite::Operator* op = ops->Get(n);
    if (op->outputs() != nullptr && op->outputs()->size() > 0 &&
        op->outputs()->Get(0) == out0) {
      self = static_cast<int>(n);
      break;
    }
  }
  if (self < 0) return;
  for (uint32_t n = static_cast<uint32_t>(self) + 1; n < ops->size(); ++n) {
    const tflite::BuiltinOperator code =
        tflite::GetBuiltinCode(codes->Get(ops->Get(n)->opcode_index()));
    if (code != tflite::BuiltinOperator_DEQUANTIZE &&
        code != tflite::BuiltinOperator_QUANTIZE &&
        code != tflite::BuiltinOperator_CAST &&
        code != tflite::BuiltinOperator_GATHER) {
      return;  // a kernel that may still declare something comes later
    }
  }
  Finalize(context);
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

bool nodes_checked = false;   // SetNodesChecked
void SetNodesChecked(bool checked) { nodes_checked = checked; }

bool IsDead(TfLiteContext* context, const TfLiteNode* node) {
  if (nodes_checked) return false;
  if (!finalized) Finalize(context);
  if (!usable || node->outputs == nullptr || node->outputs->size < 1) {
    return false;
  }
  for (int i = 0; i < node->outputs->size; ++i) {
    const int t = node->outputs->data[i];
    if (!InRange(t) || dead[t] == 0) return false;
  }
  return true;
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

uint32_t Period(int tensor) { return InRange(tensor) ? form[tensor].period : 0; }

void SetPeriod(int tensor, uint32_t bytes) {
#ifdef GPLAN_TRACE
  if (bytes != 0) fprintf(stderr, "[gplan] tensor %d period %u\n", tensor, (unsigned)bytes);
#endif
  if (InRange(tensor)) form[tensor].period = bytes;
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

// ---- forms -----------------------------------------------------------------
void ResetForm(int tensor) {
  if (!InRange(tensor)) return;
  form[tensor].valid_bytes = 0;
  form[tensor].alias_ptr = nullptr;
  bits[tensor].virtual_now = 0;
  bits[tensor].provided = 0;
  form[tensor].in_ddr_bytes = 0;
  bits[tensor].transposed_ready = 0;
  if (column_sums_tensor == tensor) column_sums_tensor = -1;
  if (row_sums_tensor == tensor) row_sums_tensor = -1;
  if (row_source_tensor == tensor) row_source_tensor = -1;
  if (ystore_tensor == tensor) ystore_tensor = -1;
  if (xstore_tensor == tensor) xstore_tensor = -1;
  if (xcopy_tensor == tensor) xcopy_tensor = -1;
  if (rescopy_tensor == tensor) rescopy_tensor = -1;
}

void FreshOutput(int tensor, bool is_virtual) {
  ResetForm(tensor);
  if (!InRange(tensor)) return;
  form[tensor].period = 0;
  if (is_virtual) bits[tensor].virtual_now = 1;
}

bool PlainTensor(int tensor) {
  return InRange(tensor) && form[tensor].period == 0 && form[tensor].valid_bytes == 0 &&
         form[tensor].alias_ptr == nullptr && bits[tensor].virtual_now == 0 &&
         tensor != row_source_tensor && tensor != ystore_tensor &&
         tensor != xstore_tensor;
}

bool Unformed(int tensor) {
  return InRange(tensor) && form[tensor].alias_ptr == nullptr &&
         bits[tensor].virtual_now == 0 && tensor != row_source_tensor &&
         tensor != ystore_tensor && tensor != xstore_tensor;
}

bool ConsumersAllAdd(TfLiteContext* context, int tensor) {
  if (!finalized) Finalize(context);
  return usable && InRange(tensor) && consumers_all_add[tensor] != 0;
}

void SetRowSource(int tensor, const int8_t* table, const int32_t* index,
                  int count, int cols) {
  if (!InRange(tensor) || count < 1 || count > kMaxRowSourceRows) return;
  memcpy(row_source_index, index, sizeof(int32_t) * static_cast<size_t>(count));
  row_source.table = table;
  row_source.index = row_source_index;
  row_source.count = count;
  row_source.cols = cols;
  row_source_tensor = tensor;
}

bool YStoreCandidate(TfLiteContext* context, int fc_output) {
  if (!finalized) Finalize(context);
  return usable && InRange(fc_output) && ystore_ok[fc_output] != 0;
}
void SetYStore(int tensor, int rows, int cols) {
  ystore_tensor = tensor;
  ystore_rows = rows;
  ystore_cols = cols;
  ystore_deferred = false;
  ystore_shared = false;
}
bool YStoreKeepCandidate(TfLiteContext* context, int add_output) {
  if (!finalized) Finalize(context);
  return usable && InRange(add_output) && ystore_keep_ok[add_output] != 0;
}
void SetYStoreShared(int tensor, int rows, int cols) {
  SetYStore(tensor, rows, cols);
  ystore_shared = true;
}
bool YStoreShared() { return ystore_tensor >= 0 && ystore_shared; }
void YStoreWritten(int tensor) {
  if (!InRange(tensor) || ystore_tensor != tensor) return;
  const uint32_t written =
      static_cast<uint32_t>(ystore_rows) * static_cast<uint32_t>(ystore_cols);
  ystore_tensor = -1;
  bits[tensor].virtual_now = 0;
  form[tensor].in_ddr_bytes = written;
}
void SetYStoreDeferred(int tensor, const NpuFcJob& job, bool x_in_store,
                       bool input_in_ddr, int x_base) {
  SetYStore(tensor, job.rows, job.out_depth);
  ystore_deferred = true;
  ystore_job = job;
  ystore_x_in_store = x_in_store;
  ystore_input_in_ddr = input_in_ddr;
  ystore_x_base = x_in_store ? x_base : 0;
}
const NpuFcJob* YStoreDeferred(bool* x_in_store, bool* input_in_ddr,
                               int* x_base) {
  if (ystore_tensor < 0 || !ystore_deferred) return nullptr;
  *x_in_store = ystore_x_in_store;
  *input_in_ddr = ystore_input_in_ddr;
  if (x_base != nullptr) *x_base = ystore_x_base;
  return &ystore_job;
}
void RunYStoreDeferred() {
  if (ystore_tensor < 0 || !ystore_deferred) return;
  ystore_deferred = false;
#if NPU_ENABLE
  NpuPromiseScope promises;
  if (ystore_input_in_ddr && !ystore_x_in_store) {
    npu_promise_in_ddr(ystore_job.input);
  }
  npu_fc_run(ystore_job, /*keep_y=*/true, ystore_x_in_store, ystore_x_base);
#endif
}
int YStoreTensor() { return ystore_tensor; }
void YStoreShape(int* rows, int* cols) {
  *rows = ystore_rows;
  *cols = ystore_cols;
}
void ConsumeYStore(int tensor) {
  if (ystore_tensor == tensor) ystore_tensor = -1;
}

bool XStoreCandidate(TfLiteContext* context, int fc_output) {
  if (!finalized) Finalize(context);
  return usable && InRange(fc_output) && xstore_ok[fc_output] != 0;
}
bool XStoreCompactInfo(TfLiteContext* context, int fc_output,
                       int8_t* zero_val) {
  if (!finalized) Finalize(context);
  if (!usable || !InRange(fc_output) || xstore_compact_ok[fc_output] == 0) {
    return false;
  }
#if NPU_ENABLE && NPU_REV >= 18
  const int next_y = xstore_next_fc_plus1[fc_output] - 1;
  if (!InRange(next_y)) return false;
  bool has_wt = false;
  for (int i = 0; i < n_fc_cands; ++i) {
    if (fc_cands[i].out_tensor == next_y) {
      const FfnOrderSlot* ordered = FindFfnOrder(fc_cands[i].filter);
      has_wt = npu_outer_lookup(ordered != nullptr ? ordered->copy
                                                   : fc_cands[i].filter,
                                fc_cands[i].out_depth,
                                fc_cands[i].accum_depth) != nullptr;
      break;
    }
  }
  if (!has_wt) return false;
  if (zero_val != nullptr) *zero_val = xstore_zero[fc_output];
  return true;
#else
  (void)zero_val;
  return false;
#endif
}
void SetXStore(int tensor, const NpuFcJob& job, bool compacted) {
  xstore_tensor = tensor;
  xstore_job = job;
  xstore_compacted = compacted;
}
int XStoreTensor() { return xstore_tensor; }
bool XStoreCompacted() { return xstore_tensor >= 0 && xstore_compacted; }
bool UseFfnOrder(NpuFcJob* job) {
  const FfnOrderSlot* s = FindFfnOrder(job->filter);
  if (s == nullptr) return false;
  job->filter = s->copy;
  job->dense_at = kFfnOrderDenseAt;
  if (s->bias != nullptr) job->bias = s->bias;
  return true;
}
void SetXStorePermuted(bool permuted) { xstore_permuted = permuted; }
bool XStorePermuted() { return xstore_tensor >= 0 && xstore_permuted; }
void XStoreShape(int* rows, int* cols) {
  *rows = xstore_job.rows;
  *cols = xstore_job.out_depth;
}
void ConsumeXStore(int tensor) {
  if (xstore_tensor == tensor) {
    xstore_tensor = -1;
    xstore_compacted = false;
  }
}

void SetXCopy(int tensor, int rows, int cols, int base) {
  if (!InRange(tensor)) return;
  xcopy_tensor = tensor;
  xcopy_rows = rows;
  xcopy_cols = cols;
  xcopy_base = base;
#if NPU_ENABLE
  xcopy_job = *npu_job_counter();
#endif
}
bool XCopy(int tensor, int rows, int cols, int* base) {
#if NPU_ENABLE
  if (tensor < 0 || tensor != xcopy_tensor || rows < 1 || rows > xcopy_rows ||
      cols != xcopy_cols || *npu_job_counter() != xcopy_job) {
    return false;
  }
  *base = xcopy_base;
  return true;
#else
  (void)tensor; (void)rows; (void)cols; (void)base;
  return false;
#endif
}
bool XCopyState(int tensor, int* rows, int* cols, int* base) {
#if NPU_ENABLE
  if (tensor < 0 || tensor != xcopy_tensor ||
      *npu_job_counter() != xcopy_job) {
    return false;
  }
  *rows = xcopy_rows;
  *cols = xcopy_cols;
  *base = xcopy_base;
  return true;
#else
  (void)tensor; (void)rows; (void)cols; (void)base;
  return false;
#endif
}
void KeepXCopy() {
#if NPU_ENABLE
  if (xcopy_tensor >= 0) xcopy_job = *npu_job_counter();
#endif
}

void SetResCopy(int tensor, int rows, int cols) {
  rescopy_tensor = InRange(tensor) ? tensor : -1;
  rescopy_rows = rows;
  rescopy_cols = cols;
}
bool ResCopy(int tensor, int rows, int cols) {
  return tensor >= 0 && tensor == rescopy_tensor && rows <= rescopy_rows &&
         cols == rescopy_cols;
}

const RowSource* RowSourceOf(int tensor) {
  return tensor >= 0 && tensor == row_source_tensor ? &row_source : nullptr;
}

namespace {
// Copies the rows standing in for `tensor` into its own memory: from here on
// it is a normal tensor (what the reference GATHER would have written).
void CopyRowSource(int tensor, const TfLiteEvalTensor* eval) {
  if (tensor < 0 || tensor != row_source_tensor) return;
  row_source_tensor = -1;
  bits[tensor].virtual_now = 0;
  form[tensor].in_ddr_bytes = 0;  // the CPU writes into it
  int8_t* out = eval->data.int8;
  const size_t cols = static_cast<size_t>(row_source.cols);
  for (int r = 0; r < row_source.count; ++r) {
    memcpy(out + static_cast<size_t>(r) * cols,
           row_source.table + static_cast<size_t>(row_source.index[r]) * cols,
           cols);
  }
}
// Has the NPU write the result it kept for `tensor` into the tensor's own
// memory: from here on it is a normal tensor, in DDR.
void FlushYStore(int tensor, const TfLiteEvalTensor* eval) {
  if (tensor < 0 || tensor != ystore_tensor) return;
  ystore_tensor = -1;
#if NPU_ENABLE
  if (ystore_deferred) {
    // the layer has not run: run it now, into the tensor
    ystore_deferred = false;
    NpuFcJob job = ystore_job;
    job.output = eval->data.int8;
    NpuPromiseScope promises;
    if (ystore_input_in_ddr && !ystore_x_in_store) {
      npu_promise_in_ddr(job.input);
    }
    npu_fc_run(job, /*keep_y=*/false, ystore_x_in_store, ystore_x_base);
    bits[tensor].virtual_now = 0;
    form[tensor].in_ddr_bytes =
        static_cast<uint32_t>(job.rows) * static_cast<uint32_t>(job.out_depth);
    return;
  }
  npu_ystore_flush(eval->data.int8, ystore_rows, ystore_cols);
  bits[tensor].virtual_now = 0;
  form[tensor].in_ddr_bytes =
      static_cast<uint32_t>(ystore_rows) * static_cast<uint32_t>(ystore_cols);
#else
  (void)eval;
#endif
}
// The NPU kept `tensor` as the next layer's x, where it cannot be read
// back: compute it again, into the tensor's own memory. (Its input has not
// changed: nothing has run since, and this layer wrote nothing.)
void FlushXStore(int tensor, const TfLiteEvalTensor* eval) {
  if (tensor < 0 || tensor != xstore_tensor) return;
  xstore_tensor = -1;
  xstore_compacted = false;
#if NPU_ENABLE
  NpuFcJob job = xstore_job;
  job.output = eval->data.int8;
  npu_fc_run(job);
  bits[tensor].virtual_now = 0;
  form[tensor].in_ddr_bytes =
      static_cast<uint32_t>(job.rows) * static_cast<uint32_t>(job.out_depth);
#else
  (void)eval;
#endif
}
}  // namespace

bool ConsumersAware(TfLiteContext* context, int tensor) {
  if (!finalized) Finalize(context);
  return usable && InRange(tensor) && consumers_aware[tensor] != 0;
}

void SetCompact(int tensor, uint32_t bytes) {
  if (!InRange(tensor)) return;
  form[tensor].period = bytes;
  form[tensor].valid_bytes = bytes;
}

void SetAlias(int tensor, const void* data) {
  if (InRange(tensor)) form[tensor].alias_ptr = data;
}

void SetVirtual(int tensor) {
  if (InRange(tensor)) bits[tensor].virtual_now = 1;
}
bool IsVirtual(int tensor) {
  return InRange(tensor) && bits[tensor].virtual_now != 0;
}

void SetInDdr(int tensor) {
  if (InRange(tensor)) form[tensor].in_ddr_bytes = kAll;
}
void SetInDdrPrefix(int tensor, uint32_t bytes) {
  if (InRange(tensor)) form[tensor].in_ddr_bytes = bytes;
}
bool InDdr(int tensor) {
  return InRange(tensor) &&
         (const_in_ddr[tensor] != 0 || form[tensor].in_ddr_bytes == kAll) &&
         form[tensor].alias_ptr == nullptr && form[tensor].valid_bytes == 0;
}
bool InDdrPrefix(int tensor, size_t bytes) {
  return InRange(tensor) &&
         (const_in_ddr[tensor] != 0 ||
          (bytes > 0 && form[tensor].in_ddr_bytes >= bytes)) &&
         (form[tensor].valid_bytes == 0 || bytes <= form[tensor].valid_bytes);
}

uint32_t ValidBytes(int tensor) {
  return InRange(tensor) ? form[tensor].valid_bytes : 0;
}
const void* Alias(int tensor) {
  return InRange(tensor) ? form[tensor].alias_ptr : nullptr;
}

const int8_t* DataOf(int tensor, const TfLiteEvalTensor* eval) {
  CopyRowSource(tensor, eval);
  FlushYStore(tensor, eval);
  FlushXStore(tensor, eval);
  if (InRange(tensor) && form[tensor].alias_ptr != nullptr) {
    return static_cast<const int8_t*>(form[tensor].alias_ptr);
  }
  return eval->data.int8;
}

const int8_t* PrefixOf(int tensor, const TfLiteEvalTensor* eval, size_t bytes) {
  int8_t* data = const_cast<int8_t*>(DataOf(tensor, eval));
  if (!InRange(tensor) || form[tensor].valid_bytes == 0 ||
      bytes <= form[tensor].valid_bytes) {
    return data;
  }
  // Extend the written part, in whole periods, to cover `bytes`.
  const size_t total = BytesOf(eval);
  const size_t p = form[tensor].period != 0 ? form[tensor].period : 1;
  size_t need = ((bytes + p - 1) / p) * p;
  if (need > total) need = total;
  form[tensor].in_ddr_bytes = 0;  // the CPU writes into it
  Replicate(data, form[tensor].valid_bytes, need);
  form[tensor].valid_bytes = need >= total ? 0 : static_cast<uint32_t>(need);
  return data;
}

const int8_t* FullDataOf(int tensor, const TfLiteEvalTensor* eval) {
  if (InRange(tensor) && form[tensor].valid_bytes != 0) {
    return PrefixOf(tensor, eval, BytesOf(eval));
  }
  return DataOf(tensor, eval);
}

void MaterializeInputs(TfLiteContext* context, const TfLiteNode* node) {
  if (node->inputs == nullptr) return;
  for (int i = 0; i < node->inputs->size; ++i) {
    const int t = node->inputs->data[i];
    if (t >= 0 && t == row_source_tensor) {
      TfLiteEvalTensor* own = context->GetEvalTensor(context, t);
      if (own != nullptr && own->data.data != nullptr) CopyRowSource(t, own);
    }
    if (t >= 0 && t == ystore_tensor) {
      TfLiteEvalTensor* own = context->GetEvalTensor(context, t);
      if (own != nullptr && own->data.data != nullptr) FlushYStore(t, own);
    }
    if (t >= 0 && t == xstore_tensor) {
      TfLiteEvalTensor* own = context->GetEvalTensor(context, t);
      if (own != nullptr && own->data.data != nullptr) FlushXStore(t, own);
    }
    if (!InRange(t) || (form[t].alias_ptr == nullptr && form[t].valid_bytes == 0)) {
      continue;
    }
    TfLiteEvalTensor* eval = context->GetEvalTensor(context, t);
    if (eval == nullptr || eval->data.data == nullptr) continue;
    const size_t total = BytesOf(eval);
    form[t].in_ddr_bytes = 0;  // the CPU writes into it
    if (form[t].alias_ptr != nullptr) {
      const size_t have = form[t].valid_bytes != 0 ? form[t].valid_bytes : total;
      memcpy(eval->data.data, form[t].alias_ptr, have);
      form[t].alias_ptr = nullptr;
    }
    if (form[t].valid_bytes != 0) {
      Replicate(eval->data.data, form[t].valid_bytes, total);
      form[t].valid_bytes = 0;
    }
  }
}

// ---- reshape / transpose chains ---------------------------------------------
bool SplitRoleOf(TfLiteContext* context, int fc_output, SplitRole* role) {
  if (!finalized) Finalize(context);
  if (!usable || !InRange(fc_output) ||
      split_role[fc_output].end_plus1 == 0) {
    return false;
  }
  const Split& s = split_role[fc_output];
  role->end_tensor = s.end_plus1 - 1;
  role->heads = s.heads;
  role->depth = s.depth;
  role->slot = s.slot;
  role->bmm_operand = s.bmm_operand;
  role->bmm_lhs = s.bmm_lhs;
  role->bmm_out = s.bmm_out;
  role->bmm_adj_x = s.bmm_adj_x != 0;
  role->bmm_adj_y = s.bmm_adj_y != 0;
  return true;
}

int MergeEndOf(TfLiteContext* context, int bmm_output) {
  if (!finalized) Finalize(context);
  if (!usable || !InRange(bmm_output)) return -1;
  return merge_end_plus1[bmm_output] - 1;
}

bool MergeToXStoreCandidate(TfLiteContext* context, int merge_end) {
  if (!finalized) Finalize(context);
  return usable && InRange(merge_end) && merge_to_x_ok[merge_end] != 0;
}

int ChainEndOf(TfLiteContext* context, int tensor) {
  if (!finalized) Finalize(context);
  if (!usable || !InRange(tensor)) return -1;
  return skip_end_plus1[tensor] - 1;
}

void SetProvided(int tensor) {
  if (InRange(tensor)) bits[tensor].provided = 1;
}
bool Provided(int tensor) {
  return InRange(tensor) && bits[tensor].provided != 0;
}

int8_t* SlotBuffer(int slot, size_t bytes) {
  if (slot < 0 || slot > 3 || bytes > kSlotBytes) return nullptr;
  return slot_buffer[slot];
}

bool LnGroupStart(TfLiteContext* context, int mean_tensor) {
  if (!finalized) Finalize(context);
  return usable && InRange(mean_tensor) && ln_group_ok[mean_tensor] != 0;
}

bool LnXOnlyInGroup(TfLiteContext* context, int mean_tensor) {
  if (!finalized) Finalize(context);
  return usable && InRange(mean_tensor) && ln_x_local_ok[mean_tensor] != 0;
}

bool LnYOnChipOnly(TfLiteContext* context, int y_tensor) {
  if (!finalized) Finalize(context);
  return usable && InRange(y_tensor) && ln_y_onchip_ok[y_tensor] != 0;
}

int LnRoleOf(TfLiteContext* context, int tensor, LnChain* chain) {
  if (!finalized) Finalize(context);
  if (!usable || !InRange(tensor) || ln_role[tensor] == 0) return 0;
  *chain = ln_chain[ln_index[tensor]];
  return ln_role[tensor];
}

void SetTransposedBuffer(int rhs_tensor, void* data, size_t bytes) {
  BeginDeclaration();
  if (!InRange(rhs_tensor)) return;
  transposed_ptr[rhs_tensor] = data;
  transposed_bytes[rhs_tensor] = static_cast<uint32_t>(bytes);
}
int8_t* TransposedBuffer(int rhs_tensor, size_t bytes) {
  if (!InRange(rhs_tensor) || transposed_ptr[rhs_tensor] == nullptr ||
      transposed_bytes[rhs_tensor] != bytes) {
    return nullptr;
  }
  return static_cast<int8_t*>(transposed_ptr[rhs_tensor]);
}
void SetTransposedReady(int rhs_tensor) {
  if (InRange(rhs_tensor)) bits[rhs_tensor].transposed_ready = 1;
}
bool TransposedReady(int rhs_tensor) {
  return InRange(rhs_tensor) && bits[rhs_tensor].transposed_ready != 0;
}

int MeanUse(TfLiteContext* context, int tensor) {
  if (!finalized) Finalize(context);
  return (usable && InRange(tensor)) ? mean_use[tensor] : 0;
}
int32_t* RowSumBuffer() { return row_sums; }
void SetRowSums(int tensor, int rows, int cols) {
  row_sums_tensor = tensor;
  row_sums_rows = rows;
  row_sums_cols = cols;
  row_sums_in_npu = false;
  kept_from = -1;
}
void SetRowSumsKept(int tensor, int first_row, const int32_t* sums) {
  if (tensor >= 0 && tensor == row_sums_tensor && row_sums_in_npu &&
      sums != nullptr && first_row >= 0 && first_row < row_sums_rows) {
    kept_from = first_row;
    kept_sums = sums;
  }
}
void DeclareGatherTable(int out_tensor, const int8_t* table, int table_rows,
                        int cols) {
  BeginDeclaration();
  int slot = -1;
  for (int i = 0; i < kGatherTables; ++i) {
    if (gather_out[i] == out_tensor) slot = i;
  }
  for (int i = 0; i < kGatherTables && slot < 0; ++i) {
    if (gather_out[i] < 0) slot = i;
  }
  if (slot < 0 || !InRange(out_tensor)) return;
  gather_out[slot] = out_tensor;
  gather_table[slot] = table;
  gather_rows[slot] = table_rows;
  gather_cols[slot] = cols;
}
bool GatherTableOf(int tensor, const int8_t** table, int* table_rows,
                   int* cols) {
  for (int i = 0; i < kGatherTables; ++i) {
    if (tensor >= 0 && gather_out[i] == tensor) {
      *table = gather_table[i];
      *table_rows = gather_rows[i];
      *cols = gather_cols[i];
      return true;
    }
  }
  return false;
}
void SetRowSumsInNpu(int tensor, int rows, int cols) {
#if NPU_ENABLE
  SetRowSums(tensor, rows, cols);
  row_sums_in_npu = true;
  row_sums_job = *npu_job_counter();
#else
  (void)tensor;
  (void)rows;
  (void)cols;
#endif
}
bool RowSumsInNpuFrom(int tensor, int rows, int cols, int* first_kept_row) {
#if NPU_ENABLE
  if (tensor >= 0 && row_sums_tensor == tensor && row_sums_cols == cols &&
      row_sums_rows >= rows && row_sums_in_npu &&
      row_sums_job == *npu_job_counter()) {
    *first_kept_row = (kept_from >= 0 && kept_from < rows) ? kept_from : rows;
    return true;
  }
#else
  (void)tensor;
  (void)rows;
  (void)cols;
  (void)first_kept_row;
#endif
  return false;
}
bool RowSumsInNpu(int tensor, int rows, int cols) {
#if NPU_ENABLE
  return tensor >= 0 && row_sums_tensor == tensor && row_sums_cols == cols &&
         row_sums_rows >= rows && row_sums_in_npu && kept_from < 0 &&
         row_sums_job == *npu_job_counter();
#else
  (void)tensor;
  (void)rows;
  (void)cols;
  return false;
#endif
}
const int32_t* RowSums(int tensor, int rows, int cols) {
  if (tensor < 0 || row_sums_tensor != tensor || row_sums_cols != cols ||
      row_sums_rows < rows) {
    return nullptr;
  }
#if NPU_ENABLE
  if (row_sums_in_npu) {
    if (row_sums_job != *npu_job_counter()) {  // another job has run since
      row_sums_tensor = -1;
      return nullptr;
    }
    npu_read_rowsums(row_sums_rows, row_sums);
    row_sums_in_npu = false;
    if (kept_from >= 0) {
      for (int r = kept_from; r < row_sums_rows; ++r) row_sums[r] = kept_sums[r];
      kept_from = -1;
    }
  }
#endif
  return row_sums;
}
void ClearRowSums(int tensor) {
  if (row_sums_tensor == tensor) row_sums_tensor = -1;
}

int32_t* ColumnSumBuffer() { return column_sums; }
void SetColumnSums(int tensor, int count) {
  column_sums_tensor = tensor;
  column_sums_count = count;
  column_sums_in_npu = false;
}
void SetColumnSumsInNpu(int tensor, int count) {
#if NPU_ENABLE
  SetColumnSums(tensor, count);
  column_sums_in_npu = true;
  column_sums_job = *npu_job_counter();
#else
  (void)tensor;
  (void)count;
#endif
}
bool ColumnSumsInNpu(int tensor, int* count) {
#if NPU_ENABLE
  if (tensor < 0 || column_sums_tensor != tensor || !column_sums_in_npu ||
      column_sums_job != *npu_job_counter()) {
    return false;
  }
  *count = column_sums_count;
  return true;
#else
  (void)tensor;
  (void)count;
  return false;
#endif
}
const int32_t* ColumnSums(int tensor, int* count) {
  if (tensor < 0 || column_sums_tensor != tensor) return nullptr;
#if NPU_ENABLE
  if (column_sums_in_npu) {
    if (column_sums_job != *npu_job_counter()) {
      column_sums_tensor = -1;
      column_sums_in_npu = false;
      return nullptr;
    }
    npu_read_colsums(column_sums_count, column_sums);
    column_sums_in_npu = false;
  }
#endif
  *count = column_sums_count;
  return column_sums;
}
void DropColumnSums(int tensor) {
  if (column_sums_tensor == tensor) {
    column_sums_tensor = -1;
    column_sums_in_npu = false;
  }
}

#if NPU_ENABLE && NPU_REV >= 22
namespace {
struct NpuState {
  int xstore_tensor;
  bool xstore_compacted;
  NpuFcJob xstore_job;
  int xcopy_tensor, xcopy_rows, xcopy_cols, xcopy_base;
  uint32_t xcopy_job;
  int rescopy_tensor, rescopy_rows, rescopy_cols;
  int ystore_tensor, ystore_rows, ystore_cols;
  bool ystore_deferred, ystore_shared;
  NpuFcJob ystore_job;
  bool ystore_x_in_store, ystore_input_in_ddr;
  int ystore_x_base;
  int column_sums_tensor, column_sums_count;
  bool column_sums_in_npu;
  uint32_t column_sums_job;
  int row_sums_tensor, kept_from;
  const int32_t* kept_sums;
  int row_sums_rows, row_sums_cols;
  bool row_sums_in_npu;
  uint32_t row_sums_job;
  uint32_t jobs;   // npu_job_counter()
};
NpuState npu_state[2];
// Tensors written by the nodes of the list and read after them.
const int kSeqTensors = 16;
int seq_tensors = 0;
int16_t seq_tensor[kSeqTensors];
TensorForm seq_form[kSeqTensors];
TensorBits seq_bits[kSeqTensors];
uint32_t seq_group[kSeqTensors][2];
}  // namespace

void SetSeqRange(int first_node, int last_node) {
  seq_tensors = 0;
  if (plan_graph == nullptr) return;
  const auto* ops = plan_graph->operators();
  int kept = 0;
  bool fits = true;
  for (int n = first_node; n <= last_node; ++n) {
    const auto* outs = ops->Get(n)->outputs();
    for (uint32_t i = 0; outs != nullptr && i < outs->size(); ++i) {
      const int t = outs->Get(i);
      bool read = false;
      for (uint32_t m = last_node + 1; m < ops->size() && !read; ++m) {
        const auto* ins = ops->Get(m)->inputs();
        for (uint32_t k = 0; ins != nullptr && k < ins->size(); ++k) {
          read = read || ins->Get(k) == t;
        }
      }
      if (!read) continue;
      if (kept >= kSeqTensors || !InRange(t)) {
        fits = false;
      } else {
        seq_tensor[kept++] = static_cast<int16_t>(t);
      }
    }
  }
  seq_tensors = kept;
  if (fits && kept > 0) npuseq::SetRange(first_node, last_node);
}

void SaveNpuState(int slot) {
  npu_state[slot] = NpuState{
      xstore_tensor, xstore_compacted, xstore_job,
      xcopy_tensor, xcopy_rows, xcopy_cols, xcopy_base, xcopy_job,
      rescopy_tensor, rescopy_rows, rescopy_cols,
      ystore_tensor, ystore_rows, ystore_cols, ystore_deferred, ystore_shared,
      ystore_job, ystore_x_in_store, ystore_input_in_ddr, ystore_x_base,
      column_sums_tensor, column_sums_count, column_sums_in_npu,
      column_sums_job,
      row_sums_tensor, kept_from, kept_sums, row_sums_rows, row_sums_cols,
      row_sums_in_npu, row_sums_job, *npu_job_counter()};
  if (slot != 1) return;
  for (int k = 0; k < seq_tensors; ++k) {
    const int t = seq_tensor[k];
    seq_form[k] = form[t];
    seq_bits[k] = bits[t];
    seq_group[k][0] = group_row[t];
    seq_group[k][1] = group_reps[t];
  }
}

// The list starts with layers that take x from the X store and the residual
// from the residual store, both left by the LayerNorm before it.
bool NpuStateIs(int slot) {
  const NpuState& s = npu_state[slot];
  return xstore_tensor == s.xstore_tensor && ystore_tensor == s.ystore_tensor &&
         xcopy_tensor == s.xcopy_tensor && xcopy_rows == s.xcopy_rows &&
         xcopy_cols == s.xcopy_cols && xcopy_base == s.xcopy_base &&
         (xcopy_job == *npu_job_counter()) == (s.xcopy_job == s.jobs) &&
         rescopy_tensor == s.rescopy_tensor && rescopy_rows == s.rescopy_rows &&
         rescopy_cols == s.rescopy_cols;
}

void RestoreNpuState(int slot) {
  const NpuState& s = npu_state[slot];
  xstore_tensor = s.xstore_tensor;
  xstore_compacted = s.xstore_compacted;
  xstore_job = s.xstore_job;
  xcopy_tensor = s.xcopy_tensor;
  xcopy_rows = s.xcopy_rows;
  xcopy_cols = s.xcopy_cols;
  xcopy_base = s.xcopy_base;
  xcopy_job = s.xcopy_job;
  rescopy_tensor = s.rescopy_tensor;
  rescopy_rows = s.rescopy_rows;
  rescopy_cols = s.rescopy_cols;
  ystore_tensor = s.ystore_tensor;
  ystore_rows = s.ystore_rows;
  ystore_cols = s.ystore_cols;
  ystore_deferred = s.ystore_deferred;
  ystore_shared = s.ystore_shared;
  ystore_job = s.ystore_job;
  ystore_x_in_store = s.ystore_x_in_store;
  ystore_input_in_ddr = s.ystore_input_in_ddr;
  ystore_x_base = s.ystore_x_base;
  column_sums_tensor = s.column_sums_tensor;
  column_sums_count = s.column_sums_count;
  column_sums_in_npu = s.column_sums_in_npu;
  column_sums_job = s.column_sums_job;
  row_sums_tensor = s.row_sums_tensor;
  kept_from = s.kept_from;
  kept_sums = s.kept_sums;
  row_sums_rows = s.row_sums_rows;
  row_sums_cols = s.row_sums_cols;
  row_sums_in_npu = s.row_sums_in_npu;
  row_sums_job = s.row_sums_job;
  *npu_job_counter() = s.jobs;
  for (int k = 0; k < seq_tensors; ++k) {
    const int t = seq_tensor[k];
    form[t] = seq_form[k];
    bits[t] = seq_bits[k];
    group_row[t] = seq_group[k][0];
    group_reps[t] = seq_group[k][1];
  }
}
#endif  // NPU_REV >= 22

}  // namespace gplan

#endif  // GRAPH_OPT_ENABLE
#endif  // TFLM_MODEL_ENABLED
