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
//  5. Forms. Between kernels that all know about it ("aware" kernels: ADD,
//     MUL, SOFTMAX, BATCH_MATMUL, TRANSPOSE, RESHAPE, FULLY_CONNECTED) a
//     tensor does not have to be a full copy in its own memory:
//       compact  only its first period is written (the rest is repetition)
//       alias    its bytes live in another buffer (same layout)
//       virtual  it is not computed at all: a later node gets the result
//                straight from an earlier one (reshape / transpose chains
//                around BATCH_MATMUL)
//     A producer only does this when every consumer is an aware kernel; an
//     aware kernel that has no shortcut for the form it receives calls
//     MaterializeInputs() and carries on with normal tensors.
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

struct NpuFcJob;  // npu_api.h

namespace gplan {

#if GRAPH_OPT_ENABLE

// ---- Prepare time ---------------------------------------------------------
// Something is being recorded at Prepare (fast_node.h): if the plan was
// finished, a new interpreter is being set up, so start over (as every
// declaration below does).
void NotePrepare();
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
// Registers a constant int8 FULLY_CONNECTED weight tensor (filter_zero_point == 0)
// for Prepare-time lossless 4-lane Canonical Huffman compression (rev 17).
void RegisterFcWeights(int output_tensor, const int8_t* filter, int out_depth,
                       int accum_depth,
                       const int32_t* bias = nullptr);

// Call at the end of Prepare: works the plan out as soon as every node that
// can declare something has done so (otherwise the first Invoke does it).
void PrepareDone(TfLiteContext* context, const TfLiteNode* node);

// ---- Eval time ------------------------------------------------------------
bool UniformOutput(int output_tensor, int8_t* value);
// True when nothing that is actually evaluated reads this node's output.
bool IsDead(TfLiteContext* context, const TfLiteNode* node);
bool IsDeadTensor(int tensor);  // valid once IsDead() has been called
// The interpreter's fast loop (micro_graph.cc) has already left out the dead
// nodes: while this is set, IsDead() at the top of a kernel's Eval says no
// without looking the node up again (158 cycles per call in the profile).
void SetNodesChecked(bool checked);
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

// ---- forms (see 5. above) --------------------------------------------------
// Producer side. Every kernel that can leave something other than a plain
// tensor behind (a form, column sums, row sums) calls ResetForm() on its
// output first, whichever path it then takes: nothing from the previous
// Invoke survives.
void ResetForm(int tensor);
// True when every consumer of `tensor` is an aware kernel (and it is not a
// graph output): only then may the tensor be left compact / aliased.
bool ConsumersAware(TfLiteContext* context, int tensor);
// Only the first `period` bytes are (or will be) written.
void SetCompact(int tensor, uint32_t period);
// The bytes of the tensor are at `data`, not in its own memory.
void SetAlias(int tensor, const void* data);
// The tensor is not computed this Invoke.
void SetVirtual(int tensor);
bool IsVirtual(int tensor);
// The whole tensor, in its own memory, was written directly to DDR by the
// NPU and the CPU has not written it since: the NPU can read it again
// without a write-back walk (npu_api.h, npu_promise_in_ddr). Set by the
// producer after ResetForm(); cleared by ResetForm() and by anything here
// that writes into the tensor.
void SetInDdr(int tensor);
void SetInDdrPrefix(int tensor, uint32_t bytes);
bool InDdr(int tensor);
bool InDdrPrefix(int tensor, size_t bytes);
// ResetForm(), then no period, then (is_virtual) SetVirtual(): what a
// producer that leaves a plain or a virtual tensor does, in one call
// (fast_node.h).
void FreshOutput(int tensor, bool is_virtual);
// Consumer side.
// A normal tensor in its own memory with nothing known or standing in for
// it (no period, no form, no row source, not in the NPU): DataOf() and the
// like would return its own memory and change nothing.
bool PlainTensor(int tensor);
// The same, except that a period or a written prefix (compact) is allowed.
bool Unformed(int tensor);
uint32_t ValidBytes(int tensor);   // 0 = all of it, else the leading bytes
const void* Alias(int tensor);     // nullptr = the tensor's own memory
// Where the bytes of input `tensor` are (alias or own memory).
const int8_t* DataOf(int tensor, const TfLiteEvalTensor* eval);
// Same, after making sure the first `bytes` bytes are really there.
const int8_t* PrefixOf(int tensor, const TfLiteEvalTensor* eval, size_t bytes);
// Same, with the whole tensor there (expands a compact tensor in place).
const int8_t* FullDataOf(int tensor, const TfLiteEvalTensor* eval);
// Turn every input of `node` into a normal tensor in its own memory.
void MaterializeInputs(TfLiteContext* context, const TfLiteNode* node);

// ---- rows standing in for a tensor (GATHER) ---------------------------------
// Row r of the tensor is the `cols` bytes at table + index[r] * cols, for
// r < count; `table` is constant model data. The tensor's own memory is not
// written. An ADD reads the rows where they are (fast_kernel.h); anything
// else that asks for the data (DataOf, PrefixOf, FullDataOf,
// MaterializeInputs) gets them copied into the tensor first. Only for a
// tensor whose consumers are all ADD nodes: every path of that kernel goes
// through those calls. One at a time; the row numbers are copied (the tensor
// they come from may be gone by the time the rows are read).
struct RowSource {
  const int8_t* table;
  const int32_t* index;
  int count;
  int cols;
};
const int kMaxRowSourceRows = 512;
bool ConsumersAllAdd(TfLiteContext* context, int tensor);
void SetRowSource(int tensor, const int8_t* table, const int32_t* index,
                  int count, int cols);
const RowSource* RowSourceOf(int tensor);  // nullptr = a normal tensor

// ---- a FULLY_CONNECTED result left in the NPU (Y store) ---------------------
// A FULLY_CONNECTED whose only reader is the ADD right after it (a residual
// connection) may leave its result in the NPU's Y store instead of writing
// it to memory (npu_api.h, npu_fc_run with keep_y); the tensor is then
// virtual. That ADD reads it there (fast_kernel.h, RunBinary). Anything else
// that asks for the data (DataOf, PrefixOf, FullDataOf, MaterializeInputs)
// first gets it written into the tensor by the NPU. One at a time; nothing
// may use the NPU between the two nodes.
bool YStoreCandidate(TfLiteContext* context, int fc_output);
void SetYStore(int tensor, int rows, int cols);
int YStoreTensor();                        // -1 = none
void YStoreShape(int* rows, int* cols);
void ConsumeYStore(int tensor);            // the ADD has overwritten the store
// rev 12: the result of an ADD (a FULLY_CONNECTED with its residual ADD in
// one pass) that a LayerNorm reads next may stay in the Y store as well,
// although it has several readers: the MEAN right after it works from the row
// sums, the SQUARED_DIFFERENCE after that reads the tensor in the store and
// has the NPU write it to memory during that pass (fast_kernel.h), and the
// LayerNorm tail then finds it in memory. YStoreKeepCandidate: the graph has
// exactly that shape after this ADD. SetYStoreShared: as SetYStore, and the
// store must not be consumed without the tensor reaching memory
// (YStoreShared). YStoreWritten: the NPU has written the tensor to its own
// memory; it is a normal tensor again.
bool YStoreKeepCandidate(TfLiteContext* context, int add_output);
void SetYStoreShared(int tensor, int rows, int cols);
bool YStoreShared();
void YStoreWritten(int tensor);
// rev 6: the FULLY_CONNECTED does not even run; it leaves its job here and the
// ADD runs both in one pass (npu_api.h, npu_fc_run_resadd). x_in_store: x is
// in the X store (graph_plan X store, already consumed); input_in_ddr: the
// job's input needs no write-back walk. Anything else that asks for the data
// gets the layer computed into the tensor (as for SetYStore). The tensor
// counts as YStoreTensor() with the shape of the job.
void SetYStoreDeferred(int tensor, const ::NpuFcJob& job, bool x_in_store,
                       bool input_in_ddr, int x_base = 0);
// The deferred job of YStoreTensor(), or nullptr (the store holds the result).
const ::NpuFcJob* YStoreDeferred(bool* x_in_store, bool* input_in_ddr,
                                 int* x_base = nullptr);
// Run the deferred job now, leaving its result in the Y store (then the store
// holds the result as after SetYStore).
void RunYStoreDeferred();

// ---- a FULLY_CONNECTED result left in the NPU as the next one's x ------------
// A FULLY_CONNECTED whose output is only the input of the FULLY_CONNECTED
// right after it may leave that output in the NPU's X store, where the next
// layer finds its x (npu_api.h, npu_fc_run_to_x / x_in_store); the tensor
// is then virtual. The store cannot be read back: anything else that asks
// for the data (DataOf, ..., MaterializeInputs) gets the first layer
// computed again, normally, from the job kept here. One at a time; nothing
// may use the NPU between the two nodes.
bool XStoreCandidate(TfLiteContext* context, int fc_output);
bool XStoreCompactInfo(TfLiteContext* context, int fc_output, int8_t* zero_val);
void SetXStore(int tensor, const ::NpuFcJob& job, bool compacted = false);
int XStoreTensor();                        // -1 = none
bool XStoreCompacted();
// The hidden channels of a feed-forward pair (FULLY_CONNECTED -> X store ->
// FULLY_CONNECTED) may be numbered in any order as long as both layers use the
// same one. Prepare makes copies of the weights in the order of ffn_order.h, in
// which channels that are often active are neighbours: the NPU reads the
// weights of neighbouring active channels in one burst. The result is the same
// for every order. UseFfnOrder() puts the copy into the job of either layer
// (false: there is none); XStorePermuted() tells the second layer that the X
// store holds the first one's output in that order.
bool UseFfnOrder(::NpuFcJob* job);
void SetXStorePermuted(bool permuted);
bool XStorePermuted();
void XStoreShape(int* rows, int* cols);    // rows x cols bytes of x
void ConsumeXStore(int tensor);            // the next layer has used it

// ---- a tensor that is also in the X store (rev 7) -----------------------------
// The LayerNorm tail writes its output to memory as usual and the same bytes
// into the X store (npu_api.h, npu_lntail_run with to_x), rows x cols from
// word `base`. A FULLY_CONNECTED that reads the tensor as its x uses them
// there instead of loading x. The copy is good as long as no NPU job has run
// since it was made (npu_job_counter) other than such FULLY_CONNECTED layers,
// which only read the X store and say so with KeepXCopy() after their jobs.
// The tensor stays a normal tensor in every other respect.
void SetXCopy(int tensor, int rows, int cols, int base);
bool XCopy(int tensor, int rows, int cols, int* base);
bool XCopyState(int tensor, int* rows, int* cols, int* base);
void KeepXCopy();

// ---- a tensor that is also in the residual store (rev 11) -------------------
// The LayerNorm tail writes its output into the NPU's residual store as well,
// and so does the load of a residual (npu_fc_run_resadd): the first `rows`
// rows of the tensor, `cols` wide. A FULLY_CONNECTED with its residual ADD
// whose residual is that tensor skips the load. Only those two jobs write
// the store, so the copy is good until the next of them, or until the tensor
// is produced again (ResetForm).
void SetResCopy(int tensor, int rows, int cols);
bool ResCopy(int tensor, int rows, int cols);

// ---- the command list (npu_seq.h) ---------------------------------------------
// What the NPU holds (Y store, X store, residual store, row and column sums)
// as the plan knows it, at two points of an Invoke: slot 0 before the first
// node the list replaces, slot 1 after the last. NpuStateIs: is what matters
// to the list now as it was when slot `slot` was saved? RestoreNpuState: the
// list has run, so everything is as it was then; also what the producers of
// the tensors read after the list left (forms).
void SetSeqRange(int first_node, int last_node);
void SaveNpuState(int slot);
bool NpuStateIs(int slot);
void RestoreNpuState(int slot);

// ---- reshape / transpose chains around BATCH_MATMUL -------------------------
// Split:  FULLY_CONNECTED [N, H*D] -> RESHAPE [1,N,H,D] -> TRANSPOSE(0,2,1,3)
//         [1,H,N,D] -> BATCH_MATMUL operand.   The FULLY_CONNECTED may write
//         the last tensor directly (to an alias buffer) and the two nodes in
//         between do nothing.
// Merge:  BATCH_MATMUL [1,H,N,D] -> TRANSPOSE(0,2,1,3) -> RESHAPE [N, H*D]
//         -> aware consumers.               Same, written by the BATCH_MATMUL.
struct SplitRole {
  int end_tensor;    // the TRANSPOSE output
  int heads;         // H
  int depth;         // D
  int slot;          // which alias buffer
  int bmm_operand;   // 0 = lhs, 1 = rhs of the BATCH_MATMUL
  int bmm_lhs;       // the BATCH_MATMUL's lhs tensor
  int bmm_out;       // the BATCH_MATMUL's output tensor
  bool bmm_adj_x;
  bool bmm_adj_y;
};
bool SplitRoleOf(TfLiteContext* context, int fc_output, SplitRole* role);
// The tensor at the end of the merge chain starting at `bmm_output`, or -1.
int MergeEndOf(TfLiteContext* context, int bmm_output);
// rev 15: `merge_end` is read only by the next FULLY_CONNECTED, which can
// consume it straight from the X store (attn::kAttnXStoreBase) without DDR.
bool MergeToXStoreCandidate(TfLiteContext* context, int merge_end);
// For the output of a RESHAPE / TRANSPOSE inside such a chain: the tensor at
// the end of the chain, or -1. When that tensor has been provided by the
// head of the chain this Invoke, the node has nothing to do.
int ChainEndOf(TfLiteContext* context, int tensor);
void SetProvided(int tensor);
bool Provided(int tensor);
// Static buffers for aliases (slot 0..3), nullptr when `bytes` do not fit.
int8_t* SlotBuffer(int slot, size_t bytes);
const int kMergeSlot = 2;

// Column sums standing in for a tensor: when the lhs of a BATCH_MATMUL is one
// repeated value p, the product only needs the column sums of the rhs,
//   sum_c (v[c][j] + v_off) * (p + p_off) = (p + p_off) * (S[j] + C * v_off),
// so the FULLY_CONNECTED producing the rhs hands over S (one sum per output
// channel, over all rows) instead of the tensor. One set at a time.
const int kMaxColumnSums = 1024;
int32_t* ColumnSumBuffer();
void SetColumnSums(int tensor, int count);          // sums are in the buffer
void SetColumnSumsInNpu(int tensor, int count);     // sums are still in NPU
bool ColumnSumsInNpu(int tensor, int* count);
const int32_t* ColumnSums(int tensor, int* count);  // nullptr = none
// The consumer has used the buffer for something else: no sums any more.
void DropColumnSums(int tensor);

// ---- LayerNorm tail (ln_chain.h) --------------------------------------------
// Five consecutive nodes
//   n1  S = MUL(R, G)     R one value per row, G constant, one per column
//   n2  A = MUL(X, S)     X a full tensor
//   n3  M = MUL(Mean, S)  Mean one value per row
//   n4  D = SUB(B, M)     B constant, one per column (first operand)
//   n5  Y = ADD(A, D)
// where S only feeds n2 and n3, and A, M, D only feed the next node shown.
struct LnChain {
  int s, a, m, d, y;            // output tensors of n1..n5
  int r, g, x, mean, b;         // the other operands
  bool r_first;                 // n1: R is input 0
  bool x_first;                 // n2: X is input 0
  bool mean_first;              // n3: Mean is input 0
  bool a_first;                 // n5: A is input 0
  int rows, cols;
};
// 0 = `tensor` is not the output of such a node, else 1..5 (n1..n5).
int LnRoleOf(TfLiteContext* context, int tensor, LnChain* chain);
// A whole layer normalisation as ten consecutive nodes (fast_node.h, the
// LayerNorm group): true when `mean_tensor` is the output of node n and
//   n    MEAN(X)              n+1  SQUARED_DIFFERENCE(X, mean)
//   n+2  MEAN(of n+1)         n+3  ADD(n+2, a constant)
//   n+4  RSQRT(n+3)           n+5 .. n+9  the tail n1..n5 with this R, Mean, X
// and the tensors in between are read by nothing outside these nodes.
bool LnGroupStart(TfLiteContext* context, int mean_tensor);
// rev 14: true when a LayerNorm group's input X has no readers outside the
// group itself (so X need not be written out of the Y store to DDR).
bool LnXOnlyInGroup(TfLiteContext* context, int mean_tensor);
// rev 14: true when every live consumer of LayerNorm output `y_tensor` reads
// it strictly from the NPU's X store (XCopy) or residual store (ResCopy), so
// Y need not be written out to DDR.
bool LnYOnChipOnly(TfLiteContext* context, int y_tensor);

// The transposed copy of its rhs that a BATCH_MATMUL keeps (registered at
// Prepare). The FULLY_CONNECTED at the head of the split chain may fill it
// directly; SetTransposedReady() then tells the BATCH_MATMUL not to transpose.
void SetTransposedBuffer(int rhs_tensor, void* data, size_t bytes);
int8_t* TransposedBuffer(int rhs_tensor, size_t bytes);
void SetTransposedReady(int rhs_tensor);
bool TransposedReady(int rhs_tensor);

// Row sums standing in for (or coming with) a tensor: the NPU sums every
// output row of an element-wise job on the side, which is all a following
// MEAN over the last axis needs. One set at a time.
//   0  no MEAN reads this tensor
//   1  a MEAN over the last axis reads it (and so may others)
//   2  its only reader is such a MEAN, and that is the very next node: the
//      tensor itself need not be written at all
int MeanUse(TfLiteContext* context, int tensor);
int32_t* RowSumBuffer();
void SetRowSums(int tensor, int rows, int cols);  // sums are in the buffer
// The sums are still in the NPU (the job that made them was the last one):
// they are read from there when asked for, as long as no other NPU job has
// run in between (npu_api.h, npu_go). A MEAN can also use them where they are
// (RowSumsInNpu, npu_mean_run).
void SetRowSumsInNpu(int tensor, int rows, int cols);
bool RowSumsInNpu(int tensor, int rows, int cols);
const int32_t* RowSums(int tensor, int rows, int cols);  // nullptr = none
void ClearRowSums(int tensor);
const int kMaxRowSums = 256;
// Rows first_row.. of the tensor whose sums are in the NPU were not computed
// by the job that left those sums (fast_kernel.h, the gathered ADD's rows of
// table row 0, loaded from the results kept since Prepare): their sums are
// `sums[row]` instead. Call right after SetRowSumsInNpu(). RowSumsInNpu() then
// says no (a reader that does not know about this takes RowSums(), which
// gives the right values); RowSumsInNpuFrom() says yes and tells the row.
void SetRowSumsKept(int tensor, int first_row, const int32_t* sums);
bool RowSumsInNpuFrom(int tensor, int rows, int cols, int* first_kept_row);
// The constant table a GATHER node reads (declared at its Prepare).
void DeclareGatherTable(int out_tensor, const int8_t* table, int table_rows,
                        int cols);
bool GatherTableOf(int tensor, const int8_t** table, int* table_rows, int* cols);

#else  // !GRAPH_OPT_ENABLE

inline void MarkUniformOutput(int, int, int8_t) {}
inline bool UniformOutput(int, int8_t*) { return false; }
inline void NotePrepare() {}
inline bool IsDead(TfLiteContext*, const TfLiteNode*) { return false; }
inline void SetNodesChecked(bool) {}
inline bool IsDeadTensor(int) { return false; }
inline void DeclareReadsPrefix(int, int, uint32_t) {}
inline void DeclareRowLocal(int, uint32_t, int, uint32_t) {}
inline void RegisterFcWeights(int, const int8_t*, int, int,
                              const int32_t* = nullptr) {}
inline void PrepareDone(TfLiteContext*, const TfLiteNode*) {}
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
inline bool IsVirtual(int) { return false; }
inline uint32_t ValidBytes(int) { return 0; }
inline const void* Alias(int) { return nullptr; }
inline const int8_t* DataOf(int, const TfLiteEvalTensor* eval) {
  return eval->data.int8;
}
inline const int8_t* PrefixOf(int, const TfLiteEvalTensor* eval, size_t) {
  return eval->data.int8;
}
inline const int8_t* FullDataOf(int, const TfLiteEvalTensor* eval) {
  return eval->data.int8;
}
inline void ResetForm(int) {}
inline void FreshOutput(int, bool) {}
inline bool PlainTensor(int) { return true; }
inline bool Unformed(int) { return true; }
inline void SetVirtual(int) {}
inline void SetInDdr(int) {}
inline void SetInDdrPrefix(int, uint32_t) {}
inline bool InDdr(int) { return false; }
inline bool InDdrPrefix(int, size_t) { return false; }
struct LnChain {};
inline int LnRoleOf(TfLiteContext*, int, LnChain*) { return 0; }
inline bool LnGroupStart(TfLiteContext*, int) { return false; }
inline bool LnXOnlyInGroup(TfLiteContext*, int) { return false; }
inline bool LnYOnChipOnly(TfLiteContext*, int) { return false; }
inline int MeanUse(TfLiteContext*, int) { return 0; }
inline int32_t* RowSumBuffer() { return nullptr; }
inline void SetRowSums(int, int, int) {}
inline void SetRowSumsInNpu(int, int, int) {}
inline bool RowSumsInNpu(int, int, int) { return false; }
inline void SetRowSumsKept(int, int, const int32_t*) {}
inline bool RowSumsInNpuFrom(int, int, int, int*) { return false; }
inline void DeclareGatherTable(int, const int8_t*, int, int) {}
inline bool GatherTableOf(int, const int8_t**, int*, int*) { return false; }
inline void ClearRowSums(int) {}
const int kMaxRowSums = 0;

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

// sums[c] = sum over the `rows` rows of data[r][c] (int8, row-major).
inline void SumColumns(const int8_t* data, int rows, int cols, int32_t* sums) {
  // Four columns at a time: bias every byte to 0..255 and keep two 16-bit
  // running sums in each of two words (rows * 255 must fit in 16 bits).
  static uint32_t even[256], odd[256];
  typedef uint32_t __attribute__((may_alias)) Word;
  if ((reinterpret_cast<uintptr_t>(data) & 3u) == 0 && (cols & 3) == 0 &&
      rows <= 257 && cols <= 1024) {
    const int words = cols / 4;
    memset(even, 0, sizeof(uint32_t) * words);
    memset(odd, 0, sizeof(uint32_t) * words);
    const Word* w = reinterpret_cast<const Word*>(data);
    for (int r = 0; r < rows; ++r) {
      for (int k = 0; k < words; ++k) {
        const uint32_t v = *w++ ^ 0x80808080u;
        even[k] += v & 0x00FF00FFu;
        odd[k] += (v >> 8) & 0x00FF00FFu;
      }
    }
    const int32_t bias = 128 * rows;
    for (int k = 0; k < words; ++k) {
      sums[4 * k] = static_cast<int32_t>(even[k] & 0xFFFFu) - bias;
      sums[4 * k + 1] = static_cast<int32_t>(odd[k] & 0xFFFFu) - bias;
      sums[4 * k + 2] = static_cast<int32_t>(even[k] >> 16) - bias;
      sums[4 * k + 3] = static_cast<int32_t>(odd[k] >> 16) - bias;
    }
    return;
  }
  for (int c = 0; c < cols; ++c) sums[c] = 0;
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) sums[c] += data[r * cols + c];
  }
}

inline size_t NumElements(const TfLiteIntArray* dims) {
  size_t n = 1;
  for (int i = 0; i < dims->size; ++i) n *= static_cast<size_t>(dims->data[i]);
  return n;
}

}  // namespace gplan

#endif  // PLATFORM_SW_PROJECT_GRAPH_PLAN_H_
