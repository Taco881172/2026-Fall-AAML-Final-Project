#ifdef TFLM_MODEL_ENABLED

#include "fast_node.h"  // (graph_plan.h and npu_api.h set the defaults)

#if GRAPH_OPT_ENABLE

#include <string.h>

#include "fast_ops.h"

#if NPU_ENABLE
#include "attn_chain.h"
#if NPU_REV >= 3
#include "ln_chain.h"
#define FAST_NODE_LN 1
#endif
#endif
#ifndef FAST_NODE_LN
#define FAST_NODE_LN 0
#endif

// Host builds count how often each recording is made and used; the
// environment variable FAST_NODE_STATS prints the counts at exit.
#if !defined(__riscv)
#define FAST_NODE_STATS 1
#include <stdio.h>
#include <stdlib.h>
#endif

namespace fastnode {
namespace {

const int kMaxTensors = 1024;
enum Kind : uint8_t {
  kNone = 0,
  kLn,
  kAttnStep,
  kAttnSoftmax,
  kScalarLut,
  kUniform,
  kRsqrt,
  kLnTail,
  kKinds
};

struct LnRec {
  int role;
  bool is_sub;
  gplan::LnChain chain;
  tflite::ArithmeticParams params;
  const TfLiteEvalTensor* e1;
  const TfLiteEvalTensor* e2;
  const TfLiteNode* node;
};

struct StepRec {
  alignas(32) int8_t table[256];  // the table after the link (read by the NPU)
  int in;
  int other;
  const TfLiteEvalTensor* e_other;
  uint32_t source_id;
  uint32_t id;
  int8_t value;
  bool single;
  bool is_mul;
};

struct SoftmaxRec {
  int in;
  tflite::SoftmaxParams params;
  const void* tables;
};

struct LutRec {
  int var;
  int scalar;
  const TfLiteEvalTensor* e_var;
  const TfLiteEvalTensor* e_scalar;
  const TfLiteEvalTensor* e_out;
  const int8_t* lut;
  int count;
  int rows;
  int cols;
  int8_t value;
  const TfLiteNode* node;
};

struct UniformRec {
  int in[2];
  int n_in;
  int dep[2];
  uint32_t dep_period[2];
  const TfLiteEvalTensor* e_dep[2];
  int8_t dep_value[2];
  bool check_value[2];
  int n_dep;
  const TfLiteEvalTensor* e_out;
  uint32_t total;
  int8_t value;
  bool compact;
  int kernel;
  const TfLiteNode* node;
};

struct RsqrtRec {
  const TfLiteEvalTensor* e_in;
  const TfLiteEvalTensor* e_out;
  const int8_t* lut;
  int count;
  int32_t min_in;
  const TfLiteNode* node;
};

// kLnTail：rows / full / mean_use 是 add.cc 在 LayerNorm 路徑上用 context
// 查的值，計畫完成後就不會變，所以在 PlanFinished 一次算好。
struct LnTailRec {
  gplan::LnChain chain;
  tflite::ArithmeticParams params;
  const TfLiteNode* node;
  const TfLiteEvalTensor* e_out;
  int rows;
  bool full;
  bool mean_use;
};
// PlanLnTail 收的候選（Prepare 時還不知道誰是 n5）
struct LnTailCand {
  const TfLiteNode* node;
  tflite::ArithmeticParams params;
};

const int kLnTailPool = 32;
const int kLnTailCands = 96;
LnTailRec ln_tail_pool[kLnTailPool];
LnTailCand ln_tail_cand[kLnTailCands];
int ln_tail_used = 0, ln_tail_cands = 0;

const int kLnPool = 128;
const int kStepPool = 64;
const int kSoftmaxPool = 32;
const int kLutPool = 64;
const int kUniformPool = 64;
const int kRsqrtPool = 32;
LnRec ln_pool[kLnPool];
StepRec step_pool[kStepPool];
SoftmaxRec softmax_pool[kSoftmaxPool];
LutRec lut_pool[kLutPool];
UniformRec uniform_pool[kUniformPool];
RsqrtRec rsqrt_pool[kRsqrtPool];
int ln_used = 0, step_used = 0, softmax_used = 0, lut_used = 0;
int uniform_used = 0, rsqrt_used = 0;

// By output tensor: the recording in use (kind_of), the pool slot that
// belongs to it (slot_kind / slot_of), and whether it was made at Prepare
// and waits for PlanFinished (planned).
uint8_t kind_of[kMaxTensors];
uint8_t slot_kind[kMaxTensors];
uint8_t slot_of[kMaxTensors];
uint8_t planned[kMaxTensors];
// Prepare-time expectations.
uint8_t chain_start[kMaxTensors];
uint8_t expect_uniform[kMaxTensors];
int8_t expect_value[kMaxTensors];
int8_t identity_table[256];

#ifdef FAST_NODE_STATS
unsigned long hits[kKinds], records[kKinds], plans[kKinds], turned_on[kKinds];
struct Report {
  ~Report() {
    if (getenv("FAST_NODE_STATS") == nullptr) return;
    static const char* const names[kKinds] = {"-",       "ln",  "step",
                                              "softmax", "lut", "uniform",
                                              "rsqrt",   "lntail"};
    fprintf(stderr, "[fastnode] kind: planned/on, recorded at Invoke, used\n");
    for (int k = 1; k < kKinds; ++k) {
      fprintf(stderr, "[fastnode] %-8s %3lu/%3lu %4lu %6lu\n", names[k],
              plans[k], turned_on[k], records[k], hits[k]);
    }
  }
} report;
#define FAST_NODE_COUNT(array, kind) (++array[kind])
#else
#define FAST_NODE_COUNT(array, kind) ((void)0)
#endif

bool InRange(int tensor) { return tensor >= 0 && tensor < kMaxTensors; }

// The pool slot for a recording of this kind for `out`: its own one again,
// or a new one (nullptr when the pool is full: the node is then not
// repeated). Whatever `out` had is off until the new recording is complete.
template <typename T>
T* Slot(int out, Kind kind, T* pool, int pool_size, int* used) {
  if (!InRange(out)) return nullptr;
  kind_of[out] = kNone;
  planned[out] = 0;
  if (slot_kind[out] == kind) return &pool[slot_of[out]];
  if (*used >= pool_size) return nullptr;
  slot_kind[out] = kind;
  slot_of[out] = static_cast<uint8_t>(*used);
  return &pool[(*used)++];
}

// A recording made at Invoke is complete: use it from now on.
void TurnOn(int out, Kind kind) {
  kind_of[out] = kind;
  FAST_NODE_COUNT(records, kind);
}
// A recording made at Prepare: complete it when the plan is finished.
void Planned(int out, Kind kind) {
  planned[out] = 1;
  FAST_NODE_COUNT(plans, kind);
}

const TfLiteEvalTensor* Eval(TfLiteContext* context, int tensor) {
  return context->GetEvalTensor(context, tensor);
}

#if FAST_NODE_LN
int LnRole(TfLiteContext* context, int tensor) {
  gplan::LnChain chain;
  return gplan::LnRoleOf(context, tensor, &chain);
}
#endif

}  // namespace

// o[k] = lut[(uint8_t)in[k]] for k < count, four bytes per load and store
// when both pointers are word aligned. min_in: stop (false) at the first
// in[k] < min_in, with o[] partly written (the caller then runs the node
// normally, which writes all of it again).
inline bool LutBytes(const int8_t* in, int8_t* o, const int8_t* lut, int count,
                     int min_in) {
  typedef uint32_t __attribute__((may_alias)) Word;
  int k = 0;
  if (((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(o)) &
       3u) == 0) {
    const Word* wi = reinterpret_cast<const Word*>(in);
    Word* wo = reinterpret_cast<Word*>(o);
    for (; k + 4 <= count; k += 4) {
      const uint32_t w = *wi++;
      const uint32_t b0 = w & 0xFFu, b1 = (w >> 8) & 0xFFu,
                     b2 = (w >> 16) & 0xFFu, b3 = w >> 24;
      if (static_cast<int8_t>(b0) < min_in || static_cast<int8_t>(b1) < min_in ||
          static_cast<int8_t>(b2) < min_in || static_cast<int8_t>(b3) < min_in) {
        return false;
      }
      *wo++ = static_cast<uint8_t>(lut[b0]) |
              (static_cast<uint32_t>(static_cast<uint8_t>(lut[b1])) << 8) |
              (static_cast<uint32_t>(static_cast<uint8_t>(lut[b2])) << 16) |
              (static_cast<uint32_t>(static_cast<uint8_t>(lut[b3])) << 24);
    }
  }
  for (; k < count; ++k) {
    if (in[k] < min_in) return false;
    o[k] = lut[static_cast<uint8_t>(in[k])];
  }
  return true;
}

bool Run(const TfLiteNode* node) {
  const int out = node->outputs->data[0];
  if (!InRange(out)) return false;
  const int slot = slot_of[out];
  switch (kind_of[out]) {
#if FAST_NODE_LN
    case kLn: {
      const LnRec& r = ln_pool[slot];
      if (!lnchain::CanDefer(r.role, r.chain)) return false;
      gplan::FreshOutput(out, true);
      lnchain::DeferData(r.role, r.chain, r.params, r.e1->data.int8,
                         r.e2->data.int8);
      FAST_NODE_COUNT(hits, kLn);
      return true;
    }
    case kLnTail: {
      const LnTailRec& r = ln_tail_pool[slot];
      if (!lnchain::Pending(r.chain) ||
          attn::Pending(r.node->inputs->data[0]) ||
          attn::Pending(r.node->inputs->data[1])) {
        return false;
      }
      // what EvalAddQuantized does before its LayerNorm path
      gplan::ResetForm(out);
      attn::MarkVirtual(out, false);
      lnchain::Finish(r.chain, r.rows, r.full, r.mean_use, r.params, out,
                      r.e_out->data.int8);
      FAST_NODE_COUNT(hits, kLnTail);
      return true;
    }
#endif
#if NPU_ENABLE
    case kAttnStep: {
      const StepRec& r = step_pool[slot];
      if (!attn::ChainAt(r.in, r.source_id) ||
          (r.is_mul && attn::ForcedFallback() == 1) ||
          (!r.single && gplan::Period(r.other) != 1) ||
          r.e_other->data.int8[0] != r.value) {
        return false;
      }
      gplan::FreshOutput(out, false);
      attn::Step(out, r.table, r.id);
      FAST_NODE_COUNT(hits, kAttnStep);
      return true;
    }
    case kAttnSoftmax: {
      const SoftmaxRec& r = softmax_pool[slot];
      if (!attn::FastSoftmax(r.in, out, r.params, r.tables)) return false;
      gplan::FreshOutput(out, false);
      FAST_NODE_COUNT(hits, kAttnSoftmax);
      return true;
    }
#endif
    case kScalarLut: {
      const LutRec& r = lut_pool[slot];
      if (!gplan::PlainTensor(r.var) || !gplan::PlainTensor(r.scalar) ||
          r.e_scalar->data.int8[0] != r.value) {
        return false;
      }
#if NPU_ENABLE
      if (attn::Pending(r.var) || attn::Pending(r.scalar)) return false;
      attn::MarkVirtual(out, false);
#endif
      gplan::FreshOutput(out, false);
      LutBytes(r.e_var->data.int8, r.e_out->data.int8, r.lut, r.count, -128);
      FAST_NODE_COUNT(hits, kScalarLut);
      return true;
    }
    case kUniform: {
      const UniformRec& r = uniform_pool[slot];
#if NPU_ENABLE
      for (int i = 0; i < r.n_in; ++i) {
        if (attn::Pending(r.in[i])) return false;
      }
#endif
      for (int k = 0; k < r.n_dep; ++k) {
        const int t = r.dep[k];
        // period 0: read in full, as it is; otherwise only its first byte
        if (r.dep_period[k] == 0 ? !gplan::PlainTensor(t)
                                 : (!gplan::Unformed(t) ||
                                    gplan::Period(t) != r.dep_period[k])) {
          return false;
        }
        if (r.check_value[k] && r.e_dep[k]->data.int8[0] != r.dep_value[k]) {
          return false;
        }
      }
#if NPU_ENABLE
      attn::MarkVirtual(out, false);
#endif
      gplan::FreshOutput(out, false);
      int8_t* o = r.e_out->data.int8;
      if (r.compact) {
        o[0] = r.value;
        gplan::SetCompact(out, 1);
      } else {
        memset(o, r.value, r.total);
        gplan::SetPeriod(out, 1);
      }
      FAST_NODE_COUNT(hits, kUniform);
      return true;
    }
    case kRsqrt: {
      const RsqrtRec& r = rsqrt_pool[slot];
      if (!LutBytes(r.e_in->data.int8, r.e_out->data.int8, r.lut, r.count,
                    r.min_in)) {
        return false;
      }
      FAST_NODE_COUNT(hits, kRsqrt);
      return true;
    }
    default:
      return false;
  }
}

// ---- graph_plan -------------------------------------------------------------

void PlanFinished(TfLiteContext* context) {
  for (int t = 0; t < kMaxTensors; ++t) {
    if (!planned[t]) continue;
    planned[t] = 0;
    const int slot = slot_of[t];
    bool ok = false;
    switch (slot_kind[t]) {
#if FAST_NODE_LN
      case kLn: {
        // the normal path defers only a node with this role
        LnRec& r = ln_pool[slot];
        gplan::LnChain chain;
        const int role = gplan::LnRoleOf(context, t, &chain);
        ok = r.is_sub ? (role == 4 && !gplan::IsDeadTensor(t))
                      : (role >= 1 && role <= 3);
        r.role = role;
        r.chain = chain;
        // the per-column operand the tail will need (n4's beta)
        if (ok && r.is_sub && r.e1 != nullptr) {
          lnchain::WarmBeta(chain, r.params, r.e1->data.int8);
        }
        break;
      }
#endif
#if NPU_ENABLE
      case kAttnStep: {
        // a MUL that is part of a LayerNorm tail takes that path first
#if FAST_NODE_LN
        const int role = step_pool[slot].is_mul ? LnRole(context, t) : 0;
        ok = !(role >= 1 && role <= 3);
#else
        ok = true;
#endif
        break;
      }
      case kAttnSoftmax:
        ok = gplan::RoleOf(context, t) == gplan::kChainProbs;
        break;
#endif
      case kScalarLut: {
        LutRec& r = lut_pool[slot];
#if FAST_NODE_LN
        ok = LnRole(context, t) != 5;  // the end of a tail takes that path
#else
        ok = true;
#endif
        fastops::Geometry g;
        g.rows = r.rows;
        g.cols = r.cols;
        g.kind1 = g.kind2 = fastops::kFull;
        r.count =
            fastops::RowsForPrefix(g, gplan::NeededPrefix(context, r.node)) *
            r.cols;
        break;
      }
      case kUniform: {
        UniformRec& r = uniform_pool[slot];
#if FAST_NODE_LN
        const int role = LnRole(context, t);
#else
        const int role = 0;
#endif
        if (r.kernel == kUniformMul) {
          ok = !(role >= 1 && role <= 3);
        } else if (r.kernel == kUniformAdd) {
          // the end of a tail takes that path; the repetition is only
          // used when all of the output is needed
          ok = role != 5 && gplan::NeededPrefix(context, r.node) == 0;
        } else {
          ok = true;
        }
        r.compact = gplan::ConsumersAware(context, t);
        break;
      }
      case kRsqrt: {
        RsqrtRec& r = rsqrt_pool[slot];
        size_t n = gplan::NumElements(r.e_in->dims);
        const size_t needed = gplan::NeededPrefix(context, r.node);
        if (needed != 0 && needed < n) n = needed;
        r.count = static_cast<int>(n);
        ok = true;
        break;
      }
      default:
        break;
    }
    if (ok) {
      kind_of[t] = slot_kind[t];
      FAST_NODE_COUNT(turned_on, slot_kind[t]);
    }
  }

#if FAST_NODE_LN
  // LayerNorm 尾巴的 n5：候選裡輸出被計畫判成 role 5、形狀也跟 add.cc 的
  // 檢查一致的，換成 kLnTail（蓋掉 Prepare 時的其他紀錄：那些紀錄碰到
  // role 5 本來就不會被打開）。
  for (int i = 0; i < ln_tail_cands; ++i) {
    const TfLiteNode* node = ln_tail_cand[i].node;
    const int t = node->outputs->data[0];
    gplan::LnChain chain;
    if (!InRange(t) || gplan::LnRoleOf(context, t, &chain) != 5) continue;
    const TfLiteEvalTensor* e_out = Eval(context, t);
    fastops::Geometry g;
    if (e_out->type != kTfLiteInt8 ||
        !fastkernel::BinarySupported(Eval(context, node->inputs->data[0]),
                                     Eval(context, node->inputs->data[1]),
                                     e_out, &g) ||
        g.cols != chain.cols || g.rows != chain.rows) {
      continue;
    }
    LnTailRec* r = Slot(t, kLnTail, ln_tail_pool, kLnTailPool, &ln_tail_used);
    if (r == nullptr) break;
    r->chain = chain;
    r->params = ln_tail_cand[i].params;
    r->node = node;
    r->e_out = e_out;
    r->rows = fastops::RowsForPrefix(g, gplan::NeededPrefix(context, node));
    r->full = r->rows == g.rows;
    r->mean_use = gplan::MeanUse(context, t) != 0;
    kind_of[t] = kLnTail;
    FAST_NODE_COUNT(turned_on, kLnTail);
  }
  ln_tail_cands = 0;
#endif
}

void Reset() {
  memset(kind_of, 0, sizeof(kind_of));
  memset(slot_kind, 0, sizeof(slot_kind));
  memset(slot_of, 0, sizeof(slot_of));
  memset(planned, 0, sizeof(planned));
  memset(chain_start, 0, sizeof(chain_start));
  memset(expect_uniform, 0, sizeof(expect_uniform));
  ln_used = step_used = softmax_used = lut_used = 0;
  uniform_used = rsqrt_used = 0;
  ln_tail_used = ln_tail_cands = 0;
}

// ---- Prepare ------------------------------------------------------------------

bool ExpectedUniform(int tensor, int8_t* value) {
  if (InRange(tensor) && expect_uniform[tensor]) {
    *value = expect_value[tensor];
    return true;
  }
  return gplan::UniformOutput(tensor, value);
}

bool PlannedTable(int tensor, const int8_t** table, uint32_t* id) {
  if (!InRange(tensor)) return false;
  if (chain_start[tensor]) {
    *table = identity_table;
    *id = 1;
    return true;
  }
  if (planned[tensor] && slot_kind[tensor] == kAttnStep) {
    const StepRec& r = step_pool[slot_of[tensor]];
    *table = r.table;
    *id = r.id;
    return true;
  }
  return false;
}

void PlanChainStart(int tensor) {
#if NPU_ENABLE
  gplan::NotePrepare();
  if (!InRange(tensor)) return;
  for (int i = 0; i < 256; ++i) identity_table[i] = static_cast<int8_t>(i);
  chain_start[tensor] = 1;
#else
  (void)tensor;
#endif
}

void PlanAttnStep(TfLiteContext* context, const TfLiteNode* node, int x,
                  bool single, int8_t value, const int8_t* table,
                  bool is_mul) {
#if NPU_ENABLE
  gplan::NotePrepare();
  const int out = node->outputs->data[0];
  const int in = node->inputs->data[x];
  const int other = node->inputs->data[1 - x];
  const int8_t* source;
  uint32_t source_id;
  if (!PlannedTable(in, &source, &source_id)) return;
  StepRec* r = Slot(out, kAttnStep, step_pool, kStepPool, &step_used);
  if (r == nullptr) return;
  memcpy(r->table, table, 256);
  r->in = in;
  r->other = other;
  r->e_other = Eval(context, other);
  r->value = value;
  r->single = single;
  r->is_mul = is_mul;
  r->source_id = source_id;
  r->id = attn::NewTableId();
  Planned(out, kAttnStep);
#else
  (void)context, (void)node, (void)x, (void)single, (void)value, (void)table;
  (void)is_mul;
#endif
}

void PlanAttnSoftmax(TfLiteContext* context, const TfLiteNode* node,
                     const tflite::SoftmaxParams& params) {
#if NPU_ENABLE
  (void)context;
  gplan::NotePrepare();
  const int out = node->outputs->data[0];
  const int in = node->inputs->data[0];
  const int8_t* table;
  uint32_t id;
  if (!PlannedTable(in, &table, &id)) return;
  SoftmaxRec* r =
      Slot(out, kAttnSoftmax, softmax_pool, kSoftmaxPool, &softmax_used);
  if (r == nullptr) return;
  r->in = in;
  r->params = params;
  r->tables = attn::SoftmaxTablesFor(params);
  Planned(out, kAttnSoftmax);
#else
  (void)context, (void)node, (void)params;
#endif
}

void PlanLn(TfLiteContext* context, const TfLiteNode* node, bool is_sub,
            const tflite::ArithmeticParams& params) {
#if FAST_NODE_LN
  gplan::NotePrepare();
  const int out = node->outputs->data[0];
  LnRec* r = Slot(out, kLn, ln_pool, kLnPool, &ln_used);
  if (r == nullptr) return;
  r->role = 0;
  r->is_sub = is_sub;
  r->params = params;
  r->e1 = Eval(context, node->inputs->data[0]);
  r->e2 = Eval(context, node->inputs->data[1]);
  r->node = node;
  Planned(out, kLn);
#else
  (void)context, (void)node, (void)is_sub, (void)params;
#endif
}

void PlanLnTail(const TfLiteNode* node,
                const tflite::ArithmeticParams& params) {
#if FAST_NODE_LN
  gplan::NotePrepare();
  if (ln_tail_cands >= kLnTailCands) return;
  ln_tail_cand[ln_tail_cands].node = node;
  ln_tail_cand[ln_tail_cands].params = params;
  ++ln_tail_cands;
#else
  (void)node, (void)params;
#endif
}

void PlanScalarLut(TfLiteContext* context, const TfLiteNode* node, int x_var,
                   const int8_t* lut, int rows, int cols) {
  gplan::NotePrepare();
  const int out = node->outputs->data[0];
  LutRec* r = Slot(out, kScalarLut, lut_pool, kLutPool, &lut_used);
  if (r == nullptr) return;
  r->var = node->inputs->data[x_var];
  r->scalar = node->inputs->data[1 - x_var];
  r->e_var = Eval(context, r->var);
  r->e_scalar = Eval(context, r->scalar);
  r->e_out = Eval(context, out);
  r->value = r->e_scalar->data.int8[0];  // a constant: there already
  r->lut = lut;
  r->rows = rows;
  r->cols = cols;
  r->count = 0;
  r->node = node;
  Planned(out, kScalarLut);
}

void PlanUniform(TfLiteContext* context, const TfLiteNode* node,
                 UniformKernel kernel, int n_deps, const int* deps,
                 const uint32_t* periods, const int8_t* values,
                 const bool* check, int8_t value) {
  gplan::NotePrepare();
  const int out = node->outputs->data[0];
  if (node->inputs->size > 2 || n_deps > 2) return;
  UniformRec* r =
      Slot(out, kUniform, uniform_pool, kUniformPool, &uniform_used);
  if (r == nullptr) return;
  r->n_in = node->inputs->size;
  for (int i = 0; i < r->n_in; ++i) r->in[i] = node->inputs->data[i];
  r->n_dep = n_deps;
  for (int k = 0; k < n_deps; ++k) {
    r->dep[k] = node->inputs->data[deps[k]];
    r->e_dep[k] = Eval(context, r->dep[k]);
    r->dep_period[k] = periods[k];
    r->dep_value[k] = values[k];
    r->check_value[k] = check[k];
  }
  r->e_out = Eval(context, out);
  r->total = static_cast<uint32_t>(gplan::NumElements(r->e_out->dims));
  r->value = value;
  r->compact = false;
  r->kernel = kernel;
  r->node = node;
  Planned(out, kUniform);
  if (InRange(out)) {
    expect_uniform[out] = 1;
    expect_value[out] = value;
  }
}

void PlanRsqrt(TfLiteContext* context, const TfLiteNode* node,
               const int8_t* lut, int32_t min_in) {
  gplan::NotePrepare();
  const int out = node->outputs->data[0];
  RsqrtRec* r = Slot(out, kRsqrt, rsqrt_pool, kRsqrtPool, &rsqrt_used);
  if (r == nullptr) return;
  r->e_in = Eval(context, node->inputs->data[0]);
  r->e_out = Eval(context, out);
  r->lut = lut;
  r->min_in = min_in;
  r->count = 0;
  r->node = node;
  Planned(out, kRsqrt);
}

// ---- Invoke --------------------------------------------------------------------

void RecordLn(int out, int role, const gplan::LnChain& chain,
              const tflite::ArithmeticParams& params,
              const TfLiteEvalTensor* e1, const TfLiteEvalTensor* e2) {
#if FAST_NODE_LN
  LnRec* r = Slot(out, kLn, ln_pool, kLnPool, &ln_used);
  if (r == nullptr) return;
  r->role = role;
  r->chain = chain;
  r->params = params;
  r->e1 = e1;
  r->e2 = e2;
  TurnOn(out, kLn);
#else
  (void)out, (void)role, (void)chain, (void)params, (void)e1, (void)e2;
#endif
}

void RecordAttnStep(int out, int in, int other, bool single,
                    const TfLiteEvalTensor* e_other, int8_t value,
                    bool is_mul, uint32_t source_id) {
#if NPU_ENABLE
  if (source_id == 0) return;
  StepRec* r = Slot(out, kAttnStep, step_pool, kStepPool, &step_used);
  if (r == nullptr) return;
  memcpy(r->table, attn::Table(), 256);
  r->in = in;
  r->other = other;
  r->e_other = e_other;
  r->value = value;
  r->single = single;
  r->is_mul = is_mul;
  r->source_id = source_id;
  r->id = attn::NewTableId();
  // The chain goes on with the recorded copy, under its new name.
  attn::AdoptTable(r->table, r->id);
  TurnOn(out, kAttnStep);
#else
  (void)out, (void)in, (void)other, (void)single, (void)e_other;
  (void)value, (void)is_mul, (void)source_id;
#endif
}

void RecordAttnSoftmax(int out, int in, const tflite::SoftmaxParams& params) {
#if NPU_ENABLE
  SoftmaxRec* r =
      Slot(out, kAttnSoftmax, softmax_pool, kSoftmaxPool, &softmax_used);
  if (r == nullptr) return;
  r->in = in;
  r->params = params;
  r->tables = attn::SoftmaxTablesNow();
  TurnOn(out, kAttnSoftmax);
#else
  (void)out, (void)in, (void)params;
#endif
}

void RecordScalarLut(int out, int var, const TfLiteEvalTensor* e_var,
                     int scalar, const TfLiteEvalTensor* e_scalar,
                     const TfLiteEvalTensor* e_out, int count,
                     const int8_t* lut) {
  LutRec* r = Slot(out, kScalarLut, lut_pool, kLutPool, &lut_used);
  if (r == nullptr) return;
  r->var = var;
  r->scalar = scalar;
  r->e_var = e_var;
  r->e_scalar = e_scalar;
  r->e_out = e_out;
  r->value = e_scalar->data.int8[0];
  r->lut = lut;
  r->count = count;
  r->node = nullptr;
  TurnOn(out, kScalarLut);
}

void RecordUniform(int out, const TfLiteNode* node, int n_deps,
                   const int* deps, const TfLiteEvalTensor* const* e_deps,
                   const TfLiteEvalTensor* e_out, int8_t value, bool compact,
                   uint32_t total) {
  if (node->inputs == nullptr || node->inputs->size > 2 || n_deps > 2) return;
  for (int k = 0; k < n_deps; ++k) {
    // a period-0 input is read in full, as it is: only a plain one
    if (gplan::Period(deps[k]) == 0 ? !gplan::PlainTensor(deps[k])
                                    : !gplan::Unformed(deps[k])) {
      return;
    }
  }
  UniformRec* r =
      Slot(out, kUniform, uniform_pool, kUniformPool, &uniform_used);
  if (r == nullptr) return;
  r->n_in = node->inputs->size;
  for (int i = 0; i < r->n_in; ++i) r->in[i] = node->inputs->data[i];
  r->n_dep = n_deps;
  for (int k = 0; k < n_deps; ++k) {
    r->dep[k] = deps[k];
    r->dep_period[k] = gplan::Period(deps[k]);
    r->e_dep[k] = e_deps[k];
    r->dep_value[k] = e_deps[k]->data.int8[0];
    r->check_value[k] = true;
  }
  r->e_out = e_out;
  r->value = value;
  r->compact = compact;
  r->total = total;
  r->kernel = -1;
  r->node = node;
  TurnOn(out, kUniform);
}

void RecordRsqrt(int out, const TfLiteEvalTensor* e_in,
                 const TfLiteEvalTensor* e_out, int count, const int8_t* lut,
                 int32_t min_in) {
  RsqrtRec* r = Slot(out, kRsqrt, rsqrt_pool, kRsqrtPool, &rsqrt_used);
  if (r == nullptr) return;
  r->e_in = e_in;
  r->e_out = e_out;
  r->lut = lut;
  r->count = count;
  r->min_in = min_in;
  r->node = nullptr;
  TurnOn(out, kRsqrt);
}

}  // namespace fastnode

#endif  // GRAPH_OPT_ENABLE
#endif  // TFLM_MODEL_ENABLED
