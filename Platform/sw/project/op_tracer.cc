#ifdef TFLM_MODEL_ENABLED

#include "op_tracer.h"

#include <stdio.h>
#include <string.h>

#include "attn_chain.h"
#include "graph_plan.h"
#include "perf.h"

#if defined(__riscv)
static inline uint64_t TraceNow() { return perf_get_mcycle64(); }
#else
// Host builds: 0 for the golden model, simulated NPU cycles for the co-sim.
uint64_t host_mcycle64(void);
static inline uint64_t TraceNow() { return host_mcycle64(); }
#endif

namespace {

// MicroInterpreter::context() is protected; reach it through a derived class
// instead of patching TFLM.
struct ContextPeek : public tflite::MicroInterpreter {
  static const TfLiteContext& Get(const tflite::MicroInterpreter& interp) {
    return (interp.*(&ContextPeek::context))();
  }
};

size_t ElementSize(TfLiteType type) {
  switch (type) {
    case kTfLiteInt16:
      return 2;
    case kTfLiteInt32:
    case kTfLiteFloat32:
      return 4;
    case kTfLiteInt64:
      return 8;
    default:
      return 1;  // int8 / uint8 / bool
  }
}

size_t TensorBytes(const TfLiteEvalTensor* t) {
  size_t n = ElementSize(t->type);
  for (int i = 0; i < t->dims->size; ++i) n *= (size_t)t->dims->data[i];
  return n;
}

// `valid` != 0: only the first `valid` bytes are stored and the tensor is that
// block repeated (graph_plan.h, forms). The checksum is of the whole tensor.
uint32_t Fnv1a(const uint8_t* p, size_t n, size_t valid) {
  uint32_t h = 2166136261u;
  if (valid == 0 || valid >= n) {
    for (size_t i = 0; i < n; ++i) {
      h ^= p[i];
      h *= 16777619u;
    }
    return h;
  }
  size_t k = 0;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[k];
    h *= 16777619u;
    if (++k == valid) k = 0;
  }
  return h;
}

// Bare-metal printf has no reliable %llu.
void PrintU64(uint64_t v) {
  if (v > 4294967295ULL) {
    printf("%u%09u", (unsigned)(v / 1000000000ULL),
           (unsigned)(v % 1000000000ULL));
  } else {
    printf("%u", (unsigned)v);
  }
}

}  // namespace

void OpTracer::Attach(const tflite::Model* model,
                      const tflite::MicroInterpreter* interpreter) {
  subgraph_ = model->subgraphs()->Get(0);
  context_ = &ContextPeek::Get(*interpreter);
}

void OpTracer::BeginInvoke() {
  next_node_ = 0;
  memset(cycles_, 0, sizeof(cycles_));
  memset(sum_, 0, sizeof(sum_));
  memset(bytes_, 0, sizeof(bytes_));
  memset(dead_, 0, sizeof(dead_));
}

uint32_t OpTracer::BeginEvent(const char* tag) {
  int node = next_node_++;
  if (node < kMaxNodes) tag_[node] = tag;
  start_ = TraceNow();
  return (uint32_t)node;
}

void OpTracer::EndEvent(uint32_t event_handle) {
  const uint64_t end = TraceNow();  // first: keep our own work out
  const int node = (int)event_handle;
  if (node >= kMaxNodes) return;
  cycles_[node] = end - start_;

  if ((!checksum_ && hook_ == nullptr) || subgraph_ == nullptr) return;
  const tflite::Operator* op = subgraph_->operators()->Get(node);
  if (op->outputs() == nullptr || op->outputs()->size() == 0) return;
  const TfLiteEvalTensor* out =
      context_->GetEvalTensor(context_, op->outputs()->Get(0));
  if (out == nullptr || out->data.data == nullptr) return;
  const size_t bytes = TensorBytes(out);
  bytes_[node] = (uint32_t)bytes;
  // A node the graph plan skipped leaves stale bytes behind: mark it so the
  // trace comparison ignores it.
  // 1 = skipped, 2 = only a leading part of it was computed.
  const int out_tensor = op->outputs()->Get(0);
  const uint32_t prefix = gplan::NeededPrefixOfTensor(out_tensor);
  dead_[node] = gplan::IsDeadTensor(out_tensor)
                    ? 1
                    : ((prefix != 0 && prefix < bytes) ? 2 : 0);
#if NPU_ENABLE
  // attention chain: this node passed its work on instead of computing
  if (attn::IsVirtual(out_tensor)) dead_[node] = 1;
#endif
  // a node inside a reshape/transpose chain whose result went straight to
  // the end of the chain
  if (gplan::IsVirtual(out_tensor)) dead_[node] = 1;
  if (checksum_ && !dead_[node]) {
    const void* alias = gplan::Alias(out_tensor);
    const uint8_t* data =
        alias != nullptr ? static_cast<const uint8_t*>(alias) : out->data.uint8;
    sum_[node] = Fnv1a(data, bytes, gplan::ValidBytes(out_tensor));
  }
  if (hook_ != nullptr) hook_(hook_user_, node, tag_[node], out, bytes);
}

void OpTracer::Report(const char* label, bool per_node) const {
  const int n = next_node_ < kMaxNodes ? next_node_ : kMaxNodes;

  uint64_t total = 0;
  for (int i = 0; i < n; ++i) total += cycles_[i];

  // Group by op name. Tags are static strings from the schema, so pointer
  // equality is enough.
  const int kMaxKinds = 32;
  const char* kind[kMaxKinds];
  uint64_t kind_cycles[kMaxKinds];
  int kind_count[kMaxKinds];
  int kinds = 0;
  for (int i = 0; i < n; ++i) {
    int k = 0;
    while (k < kinds && kind[k] != tag_[i]) ++k;
    if (k == kinds) {
      if (kinds == kMaxKinds) continue;
      kind[k] = tag_[i];
      kind_cycles[k] = 0;
      kind_count[k] = 0;
      ++kinds;
    }
    kind_cycles[k] += cycles_[i];
    kind_count[k] += 1;
  }

  if (total != 0) {  // the host has no cycle counter: skip the empty table
    printf("\n--- op profile: %s (%d nodes) ---\n", label, n);
    printf("%-20s %5s %16s %7s\n", "op", "count", "cycles", "share");
    for (int k = 0; k < kinds; ++k) {
      const unsigned permille = (unsigned)((kind_cycles[k] * 1000ULL) / total);
      printf("%-20s %5d ", kind[k], kind_count[k]);
      PrintU64(kind_cycles[k]);
      printf("  %u.%u%%\n", permille / 10u, permille % 10u);
    }
    printf("%-20s %5d ", "TOTAL(nodes)", n);
    PrintU64(total);
    printf("\n");
  }

  if (per_node) {
    // Machine-readable: @N <label> <node> <op> <cycles> <fnv1a> <bytes>
    for (int i = 0; i < n; ++i) {
      printf("@N %s %d %s ", label, i, tag_[i]);
      PrintU64(cycles_[i]);
      if (dead_[i]) {
        printf(" %s %u\n", dead_[i] == 1 ? "--------" : "~~~~~~~~",
               (unsigned)bytes_[i]);
      } else {
        printf(" %08x %u\n", (unsigned)sum_[i], (unsigned)bytes_[i]);
      }
    }
  }
}

#endif  // TFLM_MODEL_ENABLED
