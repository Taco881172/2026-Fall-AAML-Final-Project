#ifndef PLATFORM_SW_PROJECT_FAST_NODE_H_
#define PLATFORM_SW_PROJECT_FAST_NODE_H_

// Small nodes done in a few instructions, from a recording.
//
// On the board a small node costs far more than its instructions: by the
// time it runs again (once per layer) its code and data have left the caches,
// and a miss costs about 50 cycles. A node that only records a few values
// took 3,000 to 16,000 cycles that way, and the first Invoke more (it builds
// tables). The nodes below have a recording of what their normal path does;
// the first lines of their Eval (Run) check every condition that path depends
// on at run time and, when they hold, do the same thing:
//   kLn          MUL n1..n3 / SUB n4 of a LayerNorm tail, which only record
//                their operands (ln_chain.h, Defer),
//   kAttnStep    MUL / ADD / ADD of an attention chain, which turn one
//                256-entry table into the next (attn_chain.h),
//   kAttnSoftmax SOFTMAX of an attention chain (its exp() tables),
//   kScalarLut   int8 ADD of a tensor and a single value: one table lookup
//                per element (fast_kernel.h, RunBinary),
//   kUniform     MUL / ADD / SOFTMAX whose output is one value repeated (the
//                attention of the layers where it is uniform),
//   kRsqrt       int8 RSQRT: one table lookup per element,
//   kLnTail      ADD n5 of a LayerNorm tail: the whole tail on the NPU
//                (ln_chain.h, Finish) without the rest of EvalAddQuantized.
//
// Most recordings are made at Prepare, from the model alone (Plan*): the
// tables with the same routines the normal path uses, the values each node
// is expected to see. What only the finished graph plan tells (LayerNorm
// roles, needed prefixes, consumers) is added when the plan is finished,
// still inside AllocateTensors (PlanFinished). So even the first Invoke takes
// these paths. A normal path that runs anyway (a check failed, or no
// recording could be made at Prepare) records what it did (Record*).
//
// Checked on every use: the state of the attention chain, the forms and
// periods of the inputs (graph_plan.h) and the values the result depends on.
// Taken from the recording: what cannot change between Invokes (quantization
// parameters, shapes, the graph). Tensor data are read through the tensors'
// TfLiteEvalTensor (allocated before Prepare, filled in by AllocateTensors).

#include <stdint.h>

#include "graph_plan.h"
#include "npu_api.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

#if GRAPH_OPT_ENABLE

namespace fastnode {

// First thing in the Eval of MUL, ADD, SUB, SOFTMAX and RSQRT. True: the
// node is done (return kTfLiteOk); false: run the normal code.
bool Run(const TfLiteNode* node);

// ---- graph_plan ------------------------------------------------------------
// The plan is finished (end of Finalize): complete and turn on the
// recordings made at Prepare.
void PlanFinished(TfLiteContext* context);
// SkipNode() for a node with one output, given that output: nothing of the
// node itself is read (micro_graph.cc keeps the outputs of all nodes in one
// small array).
bool SkipOutput(TfLiteContext* context, int out, bool reshape_or_transpose);
// The plan starts over (a new interpreter): forget everything.
void Reset();

// ---- the LayerNorm group -----------------------------------------------------
// A layer normalisation is ten consecutive nodes (graph_plan.h, LnGroupStart):
//   MEAN, SQUARED_DIFFERENCE, MEAN, ADD(eps), RSQRT, and the tail n1..n5.
// Each of them already does little: the NPU finishes the two MEANs from row
// sums it holds, it does the SQUARED_DIFFERENCE and the tail, the ADD and the
// RSQRT are table lookups over one value per row, n1..n4 only record. What is
// left is the cost of ten kernels finding that out again on every Invoke.
// The first Invoke records what each of the ten did (the Group* calls below,
// from the paths just named); from the second Invoke on, the first MEAN does
// all of it in one go (GroupRun) and the other nine nodes return at once
// (Absorbed). GroupRun starts only in the state the recording started in, and
// it stops before the ADD or the RSQRT when their own conditions do not hold:
// the nodes from there on then run as usual. Recorded jobs point only to data
// that is kept (model data, cached tables, the tensors' own memory).
//
// GroupMean: the MEAN `out` of `in` was finished by the NPU from its row sums.
void GroupMean(TfLiteContext* context, int in, int out,
               const int32_t* thresholds, int rows, int cols, int8_t* out_data);
// GroupSq: the SQUARED_DIFFERENCE `out` of x (in the Y store, written to
// memory by this job) and one value per row was this NPU job. GroupSqKept:
// whether its tables are kept ones (told by the kernel afterwards).
void GroupSq(int x, int row_operand, int out, const NpuEwJob& job);
void GroupSqKept(int out, bool kept);
// GroupTail: n5 of `chain` was this NPU job (rows == 0: not one that can be
// run again), with what its Eval looked up.
void GroupTail(TfLiteContext* context, const gplan::LnChain& chain,
               const NpuLnTailJob& job, int out, bool full, bool mean_use);
// At a MEAN: true = the whole group was done (or its first part, see above).
bool GroupRun(const TfLiteNode* node);
// At any node of a group: true = GroupRun has done it already.
bool Absorbed(const TfLiteNode* node);
// LayerNorm group k (in no particular order), for finding the nodes a command
// list can replace (npu_seq.h): its first MEAN's and its last ADD's output,
// and whether it ran in one pass last time (then the CPU computed nothing).
// False: no such group.
bool GroupInfo(int k, int* mean, int* y, bool* one_pass);
// Fast InvokeSubgraph check (when no per-node profiler is attached): skips
// dead nodes, absorbed LayerNorm nodes, and RESHAPE / TRANSPOSE chain tails
// whose end tensor was already provided.
bool SkipNode(TfLiteContext* context, const TfLiteNode* node, int builtin_code);

// ---- Prepare: recordings from the model ------------------------------------
// The expected contents of a tensor, as far as Prepare can tell:
//   one value repeated (a uniform MUL, or a node planned below), or
//   for an attention chain, the table standing for it and its id.
bool ExpectedUniform(int tensor, int8_t* value);
bool PlannedTable(int tensor, const int8_t** table, uint32_t* id);
// A BATCH_MATMUL output: may become the start of an attention chain
// (identity table, id 1).
void PlanChainStart(int tensor);
// MUL / ADD link: input x is the chain, the other input is a single value
// `value` (single: it has one element; otherwise it is expected uniform);
// `table` = the link applied to PlannedTable(input x).
void PlanAttnStep(TfLiteContext* context, const TfLiteNode* node, int x,
                  bool single, int8_t value, const int8_t* table,
                  bool is_mul);
// SOFTMAX whose input has a planned table.
void PlanAttnSoftmax(TfLiteContext* context, const TfLiteNode* node,
                     const tflite::SoftmaxParams& params);
// MUL / SUB that may be n1..n4 of a LayerNorm tail, with its parameters as
// its Eval would build them.
void PlanLn(TfLiteContext* context, const TfLiteNode* node, bool is_sub,
            const tflite::ArithmeticParams& params);
// ADD with two full operands, with its parameters as its Eval would build
// them: if the finished plan makes it n5 of a LayerNorm tail, kLnTail.
void PlanLnTail(const TfLiteNode* node, const tflite::ArithmeticParams& params);
// ADD of input `x_var` (full, expected plain) and a constant single value:
// out = lut[var] over rows x cols, rows cut to the needed prefix later.
void PlanScalarLut(TfLiteContext* context, const TfLiteNode* node, int x_var,
                   const int8_t* lut, int rows, int cols);
// MUL / ADD / SOFTMAX expected to write the single value `value` (compact or
// repeated, as the consumers require), given that each of the n_deps inputs
// x of `deps` has period `periods[k]` and (check[k]) first byte values[k].
enum UniformKernel { kUniformMul = 0, kUniformAdd, kUniformSoftmax };
void PlanUniform(TfLiteContext* context, const TfLiteNode* node,
                 UniformKernel kernel, int n_deps, const int* deps,
                 const uint32_t* periods, const int8_t* values,
                 const bool* check, int8_t value);
// RSQRT: out = lut[in] over the elements needed, every in >= min_in.
void PlanRsqrt(TfLiteContext* context, const TfLiteNode* node,
               const int8_t* lut, int32_t min_in);
// MEAN over the last axis with a threshold table, and SQUARED_DIFFERENCE:
// collected at Prepare so PlanFinished can assemble LayerNorm groups before
// the first Invoke.
void PlanMean(TfLiteContext* context, const TfLiteNode* node,
              const int32_t* thresholds, int rows, int cols);
void PlanSqDiff(const TfLiteNode* node, const tflite::ArithmeticParams& params);

// ---- Invoke: recordings made by the normal paths ----------------------------
// LayerNorm tail, n1..n4: lnchain::DeferData(role, chain, params, ...) has
// just been done with the data of e1 / e2.
void RecordLn(int out, int role, const gplan::LnChain& chain,
              const tflite::ArithmeticParams& params,
              const TfLiteEvalTensor* e1, const TfLiteEvalTensor* e2);
// Attention chain, MUL / ADD link from tensor `in` to `out`. `other` is the
// node's other input (single: it has one element; otherwise it was found to
// be uniform), `value` its first byte. source_id: attn::TableId() before the
// link; the new table is attn::Table() now.
void RecordAttnStep(int out, int in, int other, bool single,
                    const TfLiteEvalTensor* e_other, int8_t value,
                    bool is_mul, uint32_t source_id);
// Attention chain, SOFTMAX from `in` to `out` (attn::SetSoftmax just done).
void RecordAttnSoftmax(int out, int in, const tflite::SoftmaxParams& params);
// out[k] = lut[(uint8_t)var[k]] for k < count; var and scalar are plain
// tensors now, the value is the scalar's first byte.
void RecordScalarLut(int out, int var, const TfLiteEvalTensor* e_var,
                     int scalar, const TfLiteEvalTensor* e_scalar,
                     const TfLiteEvalTensor* e_out, int count,
                     const int8_t* lut);
// The node wrote `value` as its whole output: out[0] and SetCompact(1) when
// compact, else all `total` bytes and SetPeriod(1). It depended on nothing
// but: no input of `node` pending in an attention chain, and for each of the
// n_deps tensors in deps (whose data the node read through e_deps): Unformed,
// the period it has now and the first byte it has now.
void RecordUniform(int out, const TfLiteNode* node, int n_deps,
                   const int* deps, const TfLiteEvalTensor* const* e_deps,
                   const TfLiteEvalTensor* e_out, int8_t value, bool compact,
                   uint32_t total);
// RSQRT: out[k] = lut[in[k]] for k < count, every in[k] >= min_in
// (otherwise the kernel's own path runs and reports it).
void RecordRsqrt(int out, const TfLiteEvalTensor* e_in,
                 const TfLiteEvalTensor* e_out, int count, const int8_t* lut,
                 int32_t min_in);

}  // namespace fastnode

#endif  // GRAPH_OPT_ENABLE
#endif  // PLATFORM_SW_PROJECT_FAST_NODE_H_
