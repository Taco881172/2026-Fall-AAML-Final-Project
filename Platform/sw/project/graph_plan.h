#ifndef PLATFORM_SW_PROJECT_GRAPH_PLAN_H_
#define PLATFORM_SW_PROJECT_GRAPH_PLAN_H_

// Exact graph-level shortcuts, decided from the model itself (quantization
// parameters and graph structure), never from the input data:
//
//  1. Uniform outputs. An int8 MUL by a constant scalar whose quantized
//     result is the same for all 256 possible inputs (found at Prepare by
//     running the real kernel on all 256 values) does not read its input.
//  2. Dead nodes. A node whose output is only consumed by nodes that do not
//     read it (or by other dead nodes) is skipped.
//  3. Repetition. When a tensor is known to be N copies of its first `period`
//     bytes, row-local kernels compute the first block with their normal
//     code and replicate it. Every tensor is still fully written, so each
//     live node stays bit-identical to the reference.
//  4. Needed prefix. A kernel may declare at Prepare that it only reads the
//     first bytes of an input (STRIDED_SLICE taking row 0), or that it is
//     row-local (output row r only depends on input row r). Liveness then
//     flows backwards as "only the first P bytes of this tensor are needed"
//     and row-local kernels stop after the rows that are needed.
//
// Set GRAPH_OPT_ENABLE to 0 to get the plain reference behaviour (the host
// golden model is built that way).

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "tensorflow/lite/c/common.h"

#ifndef GRAPH_OPT_ENABLE
#define GRAPH_OPT_ENABLE 1
#endif

namespace gplan {

#if GRAPH_OPT_ENABLE

// ---- Prepare time ---------------------------------------------------------
// The node producing `output_tensor` always writes `value` everywhere and
// never reads `ignored_input_tensor`.
void MarkUniformOutput(int output_tensor, int ignored_input_tensor,
                       int8_t value);

// The node producing `output_tensor` reads only the first `bytes` bytes of
// `input_tensor`, however much of its own output is needed.
void DeclareReadsPrefix(int output_tensor, int input_tensor, uint32_t bytes);
// Row-local node: the first k rows (out_cols bytes each) of `output_tensor`
// depend only on the first k rows (in_cols bytes each) of `input_tensor`,
// and its Eval honours NeededPrefix(). Up to two inputs per output.
void DeclareRowLocal(int output_tensor, uint32_t out_cols, int input_tensor,
                     uint32_t in_cols);

// ---- Eval time ------------------------------------------------------------
bool UniformOutput(int output_tensor, int8_t* value);
// True when nothing that is actually evaluated reads this node's output.
bool IsDead(TfLiteContext* context, const TfLiteNode* node);
bool IsDeadTensor(int tensor);  // valid once IsDead() has been called
// Bytes of this node's output that anything will read: 0 = all of it,
// otherwise only the first N bytes (the rest may be left untouched).
uint32_t NeededPrefix(TfLiteContext* context, const TfLiteNode* node);
uint32_t NeededPrefixOfTensor(int tensor);  // valid once finalized

// Attention chain (attn_chain.h), found from the graph:
//   BATCH_MATMUL -> MUL -> ADD -> ADD -> SOFTMAX -> BATCH_MATMUL
// where every link has exactly one consumer and the MUL is not constant.
enum ChainRole { kChainNone = 0, kChainScores, kChainTable, kChainProbs };
ChainRole RoleOf(TfLiteContext* context, int tensor);
// The scores of a chain are computed late, by its last node, so their
// operands must still be in memory then. True when some node between the
// first and the last one of the chain (the last included, the deferred links
// excluded) writes its output over [data, data + bytes), or when that cannot
// be told.
bool ChainOverwrites(TfLiteContext* context, int scores_tensor,
                     const void* data, size_t bytes);

// Flat repetition: the tensor data is copies of its first `bytes` bytes.
// 0 = nothing known. Set by the producer on every Invoke.
uint32_t Period(int tensor);
void SetPeriod(int tensor, uint32_t bytes);
// Grouped repetition: the data is groups of (`row_bytes` repeated `reps`x).
void SetGroupRep(int tensor, uint32_t row_bytes, uint32_t reps);
bool GroupRep(int tensor, uint32_t* row_bytes, uint32_t* reps);

#else  // !GRAPH_OPT_ENABLE

inline void MarkUniformOutput(int, int, int8_t) {}
inline bool UniformOutput(int, int8_t*) { return false; }
inline bool IsDead(TfLiteContext*, const TfLiteNode*) { return false; }
inline bool IsDeadTensor(int) { return false; }
inline void DeclareReadsPrefix(int, int, uint32_t) {}
inline void DeclareRowLocal(int, uint32_t, int, uint32_t) {}
inline uint32_t NeededPrefix(TfLiteContext*, const TfLiteNode*) { return 0; }
inline uint32_t NeededPrefixOfTensor(int) { return 0; }
enum ChainRole { kChainNone = 0, kChainScores, kChainTable, kChainProbs };
inline ChainRole RoleOf(TfLiteContext*, int) { return kChainNone; }
inline bool ChainOverwrites(TfLiteContext*, int, const void*, size_t) {
  return true;
}
inline uint32_t Period(int) { return 0; }
inline void SetPeriod(int, uint32_t) {}
inline void SetGroupRep(int, uint32_t, uint32_t) {}
inline bool GroupRep(int, uint32_t*, uint32_t*) { return false; }

#endif  // GRAPH_OPT_ENABLE

// Fill data[block..total) with copies of data[0..block).
inline void Replicate(void* data, size_t block, size_t total) {
  uint8_t* p = static_cast<uint8_t*>(data);
  size_t filled = block;
  while (filled < total) {
    const size_t n = filled < total - filled ? filled : total - filled;
    memcpy(p + filled, p, n);
    filled += n;
  }
}

inline size_t NumElements(const TfLiteIntArray* dims) {
  size_t n = 1;
  for (int i = 0; i < dims->size; ++i) n *= static_cast<size_t>(dims->data[i]);
  return n;
}

}  // namespace gplan

#endif  // PLATFORM_SW_PROJECT_GRAPH_PLAN_H_
