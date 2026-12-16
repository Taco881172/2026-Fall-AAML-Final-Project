#ifndef PLATFORM_SW_PROJECT_ATTN_CHAIN_H_
#define PLATFORM_SW_PROJECT_ATTN_CHAIN_H_

// Joins the six graph nodes of one attention block into a single pass
// through the NPU (npu_attn.h):
//
//   BATCH_MATMUL (Q.K^T) -> MUL -> ADD -> ADD -> SOFTMAX -> BATCH_MATMUL (P.V)
//
// The interpreter still calls every node in order. The first five do not
// compute; they hand a description of their work to the next one:
//   - the first BATCH_MATMUL records its matrices (one NpuMatJob per head),
//   - MUL / ADD / ADD each turn the current 256-entry table into a new one by
//     running their real kernel on the 256 table values (an int8 -> int8
//     function when the other operand is a single value),
//   - SOFTMAX records its parameters as exp() tables,
// and the last BATCH_MATMUL runs everything on the NPU, one head at a time.
//
// Which nodes may do this is decided from the graph (graph_plan). If at run
// time a node finds it cannot continue (operand not a single value, shapes the
// NPU does not take), the pending value is computed for real (Materialize*)
// and the node carries on normally, so the result is right either way.
//
// The scores are computed late (by the last node), from operands whose
// tensors the memory planner considers free after the first node. An operand
// that something would write over in the meantime is copied aside first
// (Keep); graph_plan's ChainOverwrites() tells which.

#include <stdint.h>

#include "npu_api.h"

#if NPU_ENABLE

#include "npu_attn.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace attn {

const int kMaxHeads = 16;

// ---- state of the pending chain value --------------------------------------
// True when tensor `index` has not been computed: it is "scores through the
// current table" (or, after SOFTMAX, "softmax of that").
bool Pending(int tensor);
bool PendingProbs(int tensor);

// A node that deferred its output this Invoke (for the tracer).
void MarkVirtual(int tensor, bool is_virtual);
bool IsVirtual(int tensor);

// ---- first BATCH_MATMUL: capture instead of compute -------------------------
void BeginCapture();
bool Capturing();
void CaptureJob(const NpuMatJob& job, bool supported);
// True when every matrix was captured; the value of `tensor` is then pending.
// operand0 / operand1: the whole memory of the two operands (all heads).
bool EndCapture(int tensor, const int8_t* operand0, size_t bytes0,
                const int8_t* operand1, size_t bytes1);
// Copy operand `which` (0 or 1) aside and use the copy from now on.
void Keep(int which);

// ---- MUL / ADD / ADD ---------------------------------------------------------
// The current table, as 256 int8 values indexed by (uint8_t)score.
const int8_t* Table();
// Replace the table and move the pending value to `tensor`.
void SetTable(const int8_t* table, int tensor);

// ---- repeating a link from the previous Invoke (fast_node.h) ---------------
// Every table the chain holds has an id that names its contents (TableId(),
// 0 = not known). A MUL / ADD link that turned table `id` into table T last
// time turns it into T again: same node, same parameters, same single value.
uint32_t TableId();
uint32_t NewTableId();
// The current table is now `table` (which must stay where it is until the
// chain ends), with contents named `id`.
void AdoptTable(const int8_t* table, uint32_t id);
// The pending value stands for `tensor` and its table is `table_id` (not 0).
bool ChainAt(int tensor, uint32_t table_id);
// The link: the pending value moves to `tensor` (virtual) through `table`.
void Step(int tensor, const int8_t* table, uint32_t id);
// SOFTMAX: SetSoftmax() with tables found by an earlier one (still valid
// for `params` is checked), provided the value pending is `in`.
const void* SoftmaxTablesNow();
const void* SoftmaxTablesFor(const tflite::SoftmaxParams& params);
bool FastSoftmax(int in, int out, const tflite::SoftmaxParams& params,
                 const void* tables);

// The table a MUL / ADD of the chain makes depends only on the table it
// starts from, the single value of its other operand and the node's own
// parameters. `key` holds those last two (kStepKeyInts values, unused ones
// 0). The result is kept per node and handed back as long as the key and the
// starting table are byte for byte the ones it was made from; otherwise
// CachedStep() returns nullptr and the node runs its kernel as before.
const int kStepKeyInts = 16;
const int8_t* CachedStep(int tensor, const int32_t* key,
                         const int8_t* table_in);
void StoreStep(int tensor, const int32_t* key, const int8_t* table_in,
               const int8_t* table_out);

// ---- SOFTMAX -----------------------------------------------------------------
void SetSoftmax(const tflite::SoftmaxParams& params, int tensor);
// Build the exp() tables of this softmax now, and the degenerate-softmax
// table for rows of `keys` elements (called at Prepare, so that Invoke only
// looks them up).
void WarmSoftmax(const tflite::SoftmaxParams& params, int keys);

// ---- last BATCH_MATMUL -------------------------------------------------------
// Word offset in X store where to_x_store places the merged [row][head][j]
// output (block 1, words 128..255; clear of Q/P in words 0..63).
const int kAttnXStoreBase = 128;
// merged != nullptr: write the heads interleaved into `merged`
// ([row][head][j], `merged_stride` bytes per row, `merged_bytes` in all)
// instead of each head's own `out`. to_x_store: leave the merged output
// directly in the X store at kAttnXStoreBase without writing DDR.
void BeginExec(int8_t* merged, int merged_stride, size_t merged_bytes,
               bool to_x_store = false);
bool Executing();
// After a successful EndExec(): did the output go to `merged` (or X store)?
bool ExecWasMerged();
bool ExecInXStore();
// One head. vt: v_rows x keys (the transposed V of this head).
// Returns false when this head cannot run on the NPU.
bool ExecHead(const int8_t* vt, int v_rows, int keys, int rows,
              int32_t p_offset, int32_t v_offset, int32_t out_multiplier,
              int out_shift, int32_t out_offset, int32_t out_min,
              int32_t out_max, int8_t* out);
// True when all heads ran; the chain is finished.
bool EndExec();

// ---- fallbacks ---------------------------------------------------------------
// Compute the pending value for real into `dst` (`bytes` long, the memory of
// the tensor it stands for, same layout as the scores) and end the chain.
void MaterializeTable(int8_t* dst, size_t bytes);
void MaterializeProbs(int8_t* dst, size_t bytes);

// Host test hook: 1 = MUL gives up, 2 = the last BATCH_MATMUL gives up.
void SetForcedFallback(int which);
int ForcedFallback();

}  // namespace attn

#endif  // NPU_ENABLE
#endif  // PLATFORM_SW_PROJECT_ATTN_CHAIN_H_
