#ifdef TFLM_MODEL_ENABLED

#include "fast_node.h"  // (graph_plan.h and npu_api.h set the defaults)

#if GRAPH_OPT_ENABLE

#include <string.h>

#include "fast_ops.h"
#include "tensorflow/lite/schema/schema_generated.h"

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
  int in;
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

// ---- the LayerNorm group (fast_node.h) ---------------------------------------
#define FAST_NODE_GROUP (FAST_NODE_LN && NPU_ENABLE && NPU_REV >= 12)
uint8_t absorbed[kMaxTensors];   // by output tensor: GroupRun did this node
#if FAST_NODE_GROUP
struct LnGroup {
  uint8_t stage;     // 0 nothing, 1 first MEAN, 2 + SQDIFF, 3 + second MEAN,
                     // 4 complete: GroupRun may use it
  bool sq_kept;
  bool bound;
  bool sq_x_first;
  int x, mean, sq, var, ve, r, y;
  int cols;
  const int32_t* thr1;
  const int32_t* thr2;
  int8_t* out1;
  int8_t* out2;
  const TfLiteEvalTensor *e_x, *e_mean, *e_var, *e_r, *e_y;
  int rows1, rows2;
  NpuEwJob sqjob;
  int eps_slot, rsqrt_slot;
  gplan::LnChain chain;
  NpuLnTailJob tail;
  bool full, mean_use;
  bool x_local, y_onchip;
  bool ran_one_pass;       // how GroupRun last did it (GroupInfo)
  NpuLnOnePass one_pass;   // rev 20; tab == nullptr: not available
  // The first MEAN's result for rows whose sums are not in the NPU
  // (graph_plan.h, SetRowSumsKept), computed at Prepare from the kept sums.
  bool kept_ok;
  alignas(4) int8_t kept_mean[NPU_EW_MAX_ROWS + 3];
};
struct MeanCand {
  const TfLiteNode* node;
  const int32_t* thr;
  const TfLiteEvalTensor* e_out;
  int rows, cols;
};
struct SqCand {
  const TfLiteNode* node;
  tflite::ArithmeticParams params;
};
const int kGroupPool = 24;
const int kMeanCands = 64;
const int kSqCands = 32;
LnGroup group_pool[kGroupPool];
MeanCand mean_cand[kMeanCands];
SqCand sq_cand[kSqCands];
int group_used = 0, mean_cands = 0, sq_cands = 0;
uint8_t group_of[kMaxTensors];   // by the first MEAN's output: slot + 1
int group_open = -1;             // the group being recorded

#if NPU_REV >= 20
// ---- the one-pass LayerNorm (npu_api.h, rev 20) ------------------------------
// Built at Prepare from what the group's own nodes compute, so the pass gives
// exactly their results:
//   tab[(uint8_t)mean][(uint8_t)x]  the SQUARED_DIFFERENCE node's result
//   seg / r0   row sum of those -> r: the second MEAN (pos = number of its
//              thresholds <= sum, output pos - 128), the eps ADD's table and the
//              RSQRT's table, as one step function of the sum
// Not built (the two-pass path stays) when the RSQRT is undefined for some
// variance code or the step function has more than 128 steps.
const int kOnePassTabs = 24;
struct OnePassKey {
  fastops::ScaleTables tables;
  int32_t out[5];
  bool x_first;
};
alignas(4096) uint8_t one_pass_tab[kOnePassTabs][65536];
alignas(64) uint32_t one_pass_seg[kGroupPool][NPU_LN1P_SEGS];
alignas(4096) uint32_t one_pass_consts[kGroupPool][1536];
OnePassKey one_pass_key[kOnePassTabs];
int one_pass_tabs = 0;

void BuildOnePass(LnGroup* g, int slot, const fastops::ScaleTables& t_sq,
                  const tflite::ArithmeticParams& sq_params, bool x_first) {
  g->one_pass = NpuLnOnePass();
  if (lnchain::ForcedTwoPass() != 0 || !npu_lntail_one_pass_supported(g->tail) ||
      g->thr2 == nullptr || slot < 0 || slot >= kGroupPool) {
    return;
  }
  const LutRec& e = lut_pool[g->eps_slot];
  const RsqrtRec& q = rsqrt_pool[g->rsqrt_slot];
  if (e.lut == nullptr || q.lut == nullptr) return;
  int8_t r_of[256];
  for (int pos = 0; pos < 256; ++pos) {
    const int8_t ve = e.lut[static_cast<uint8_t>(pos ^ 0x80)];
    if (ve < q.min_in) return;
    r_of[pos] = q.lut[static_cast<uint8_t>(ve)];
  }
  uint32_t* seg = one_pass_seg[slot];
  int n = 0;
  for (int i = 1; i < 256; ++i) {
    if (r_of[i] == r_of[i - 1]) continue;
    if (n >= NPU_LN1P_SEGS - 1) return;
    int32_t t = g->thr2[i - 1];
    if (t > NPU_LN1P_THR_MAX) t = NPU_LN1P_THR_MAX;
    if (t < NPU_LN1P_THR_MIN) t = NPU_LN1P_THR_MIN;
    seg[n++] = (static_cast<uint32_t>(static_cast<uint8_t>(r_of[i])) << 18) |
               (static_cast<uint32_t>(t) & 0x3FFFFu);
  }
  for (; n < NPU_LN1P_SEGS; ++n) seg[n] = static_cast<uint32_t>(NPU_LN1P_THR_MAX);

  OnePassKey key;
  memset(&key, 0, sizeof(key));
  key.tables = t_sq;
  key.out[0] = sq_params.output_multiplier;
  key.out[1] = sq_params.output_shift;
  key.out[2] = sq_params.output_offset;
  key.out[3] = sq_params.quantized_activation_min;
  key.out[4] = sq_params.quantized_activation_max;
  key.x_first = x_first;
  int k = 0;
  for (; k < one_pass_tabs; ++k) {
    const OnePassKey& o = one_pass_key[k];
    if (memcmp(&o.tables, &key.tables, sizeof(key.tables)) == 0 &&
        memcmp(o.out, key.out, sizeof(key.out)) == 0 &&
        o.x_first == key.x_first) {
      break;
    }
  }
  if (k == one_pass_tabs) {
    if (one_pass_tabs >= kOnePassTabs) return;
    const fastops::AddLike f = {sq_params, t_sq, fastops::kSquaredDifference};
    uint8_t* tab = one_pass_tab[k];
    for (int m = 0; m < 256; ++m) {
      const int8_t mean = static_cast<int8_t>(static_cast<uint8_t>(m));
      for (int v = 0; v < 256; ++v) {
        const int8_t x = static_cast<int8_t>(static_cast<uint8_t>(v));
        tab[m * 256 + v] =
            static_cast<uint8_t>(x_first ? f(x, mean) : f(mean, x));
      }
    }
    npu_clean_range_force(tab, 65536);   // the NPU reads it from DDR
    one_pass_key[k] = key;
    ++one_pass_tabs;
  }
  npu_clean_range_force(seg, sizeof(uint32_t) * NPU_LN1P_SEGS);
  g->one_pass.tab = one_pass_tab[k];
  g->one_pass.seg = seg;
  g->one_pass.r0 = r_of[0];
#if NPU_REV >= 24
  if (g->cols == 512 && g->tail.beta_scaled != nullptr &&
      g->tail.sub_table2 != nullptr && g->tail.add_table_a != nullptr &&
      g->tail.add_table_d != nullptr && g->tail.gamma != nullptr) {
    uint32_t* pc = one_pass_consts[slot];
    memcpy(pc + 0, g->tail.beta_scaled, 512 * sizeof(uint32_t));
    memcpy(pc + 512, g->tail.sub_table2, 256 * sizeof(uint32_t));
    memcpy(pc + 768, g->tail.add_table_a, 256 * sizeof(uint32_t));
    memcpy(pc + 1024, g->tail.add_table_d, 256 * sizeof(uint32_t));
    memcpy(pc + 1280, seg, 128 * sizeof(uint32_t));
    memcpy(pc + 1408, g->tail.gamma, 512);
    npu_clean_range_force(pc, 1536 * sizeof(uint32_t));
    g->one_pass.packed_consts = pc;
  }
#endif
}
#endif  // NPU_REV >= 20
#endif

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
#if NPU_ENABLE
  npu_seq_cpu_data();
#endif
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
  if (absorbed[out]) {      // the LayerNorm group did this node already
    absorbed[out] = 0;
    return true;
  }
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
      NpuLnTailJob captured;
      lnchain::Finish(r.chain, r.rows, r.full, r.mean_use, r.params, out,
                      r.e_out->data.int8, &captured);
      GroupTail(nullptr, r.chain, captured, out, r.full, r.mean_use);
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
      if (r.in >= 0 && !gplan::PlainTensor(r.in)) return false;
      if (!LutBytes(r.e_in->data.int8, r.e_out->data.int8, r.lut, r.count,
                    r.min_in)) {
        return false;
      }
      gplan::FreshOutput(out, false);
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
#if FAST_NODE_GROUP
  // Assemble complete LayerNorm groups at Prepare so even the first Invoke
  // runs the fused group without per-node recording overhead or layout skew.
  for (int i = 0; i < ln_tail_used; ++i) {
    const LnTailRec& tr = ln_tail_pool[i];
    const gplan::LnChain& ch = tr.chain;
    const int out = tr.node->outputs->data[0];
    if (!InRange(out) || !InRange(ch.mean) || !InRange(ch.x) ||
        !InRange(ch.r) || !InRange(ch.s) || !InRange(ch.a) ||
        !InRange(ch.m) || !InRange(ch.d) ||
        !gplan::LnGroupStart(context, ch.mean) || group_of[ch.mean] != 0 ||
        group_used >= kGroupPool) {
      continue;
    }
    if (kind_of[ch.r] != kRsqrt || kind_of[out] != kLnTail ||
        kind_of[ch.s] != kLn || kind_of[ch.a] != kLn ||
        kind_of[ch.m] != kLn || kind_of[ch.d] != kLn) {
      continue;
    }
    const MeanCand* m1 = nullptr;
    for (int j = 0; j < mean_cands; ++j) {
      if (mean_cand[j].node->outputs->data[0] == ch.mean &&
          mean_cand[j].node->inputs->data[0] == ch.x &&
          mean_cand[j].cols == ch.cols) {
        m1 = &mean_cand[j];
        break;
      }
    }
    if (m1 == nullptr || m1->e_out == nullptr) continue;
    int rows1 = m1->rows;
    const uint32_t p1 = gplan::NeededPrefix(context, m1->node);
    if (p1 != 0 && p1 < static_cast<uint32_t>(rows1)) {
      rows1 = static_cast<int>(p1);
    }

    const SqCand* sc = nullptr;
    bool s1 = false;
    int sq = -1;
    for (int j = 0; j < sq_cands; ++j) {
      const int q0 = sq_cand[j].node->inputs->data[0];
      const int q1 = sq_cand[j].node->inputs->data[1];
      if ((q0 == ch.x && q1 == ch.mean) || (q0 == ch.mean && q1 == ch.x)) {
        sc = &sq_cand[j];
        s1 = (q0 == ch.x);
        sq = sc->node->outputs->data[0];
        break;
      }
    }
    if (sc == nullptr || !InRange(sq)) continue;
    fastops::Geometry sg;
    if (!fastkernel::BinarySupported(Eval(context, sc->node->inputs->data[0]),
                                     Eval(context, sc->node->inputs->data[1]),
                                     Eval(context, sq), &sg)) {
      continue;
    }
    const int sq_rows =
        fastops::RowsForPrefix(sg, gplan::NeededPrefix(context, sc->node));
    if (gplan::MeanUse(context, sq) != 2 || sg.cols != ch.cols ||
        sq_rows > sg.rows || sq_rows != rows1 ||
        sq_rows * sg.cols < fastkernel::kNpuMinElements ||
        sq_rows > gplan::kMaxRowSums ||
        (s1 ? sg.kind1 : sg.kind2) != fastops::kFull ||
        (s1 ? sg.kind2 : sg.kind1) != fastops::kRow) {
      continue;
    }
    fastops::ScaleTables scratch_sq;
    const fastops::ScaleTables& t_sq =
        fastkernel::ScaleTablesFor(sq, sc->params, &scratch_sq);
    if (&t_sq == &scratch_sq) continue;

    const MeanCand* m2 = nullptr;
    for (int j = 0; j < mean_cands; ++j) {
      if (mean_cand[j].node->inputs->data[0] == sq &&
          mean_cand[j].cols == ch.cols) {
        m2 = &mean_cand[j];
        break;
      }
    }
    if (m2 == nullptr || m2->e_out == nullptr) continue;
    const int var = m2->node->outputs->data[0];
    int rows2 = m2->rows;
    const uint32_t p2 = gplan::NeededPrefix(context, m2->node);
    if (p2 != 0 && p2 < static_cast<uint32_t>(rows2)) {
      rows2 = static_cast<int>(p2);
    }
    if (!InRange(var) || rows2 != sq_rows || rows1 < 1 ||
        rows1 > NPU_EW_MAX_ROWS ||
        (((reinterpret_cast<uintptr_t>(m1->thr) |
           reinterpret_cast<uintptr_t>(m2->thr)) &
          3u) != 0)) {
      continue;
    }

    const RsqrtRec& q = rsqrt_pool[slot_of[ch.r]];
    int ve = -1;
    for (int j = 0; j < lut_used; ++j) {
      const LutRec& e = lut_pool[j];
      if (e.var != var || e.e_out != q.e_in || e.node == nullptr) continue;
      const int t = e.node->outputs->data[0];
      if (InRange(t) && kind_of[t] == kScalarLut && slot_of[t] == j) ve = t;
      break;
    }
    if (ve < 0) continue;

    const LnRec& r1 = ln_pool[slot_of[ch.s]];
    const LnRec& r2 = ln_pool[slot_of[ch.a]];
    const LnRec& r3 = ln_pool[slot_of[ch.m]];
    const LnRec& r4 = ln_pool[slot_of[ch.d]];
    if (r1.role != 1 || r2.role != 2 || r3.role != 3 || r4.role != 4) continue;
    const TfLiteEvalTensor* e_gamma = ch.r_first ? r1.e2 : r1.e1;
    const TfLiteEvalTensor* e_beta = r4.e1;
    if (e_gamma == nullptr || e_beta == nullptr) continue;
    const tflite::ArithmeticParams p[5] = {r1.params, r2.params, r3.params,
                                           r4.params, tr.params};
    NpuLnTailJob tail_job;
    if (!lnchain::BuildJob(ch, tr.rows, p, e_gamma->data.int8,
                           e_beta->data.int8, &tail_job)) {
      continue;
    }

    NpuEwJob sq_job = {};
    sq_job.op = NPU_OP_SQDIFF;
    sq_job.kind1 = static_cast<int>(sg.kind1);
    sq_job.kind2 = static_cast<int>(sg.kind2);
    sq_job.rows = sq_rows;
    sq_job.cols = sg.cols;
    sq_job.table1 = t_sq.t1;
    sq_job.table2 = t_sq.t2;
    sq_job.output_multiplier = sc->params.output_multiplier;
    sq_job.output_shift = sc->params.output_shift;
    sq_job.output_offset = sc->params.output_offset;
    sq_job.activation_min = sc->params.quantized_activation_min;
    sq_job.activation_max = sc->params.quantized_activation_max;
    sq_job.sums_only = true;
    sq_job.store_operand = s1 ? 1 : 2;
    sq_job.store_writeback = true;

    LnGroup& g = group_pool[group_used];
    group_of[ch.mean] = static_cast<uint8_t>(++group_used);
    g.stage = 4;
    g.sq_kept = true;
    g.bound = false;
    g.sq_x_first = s1;
    g.x = ch.x;
    g.mean = ch.mean;
    g.sq = sq;
    g.var = var;
    g.ve = ve;
    g.r = ch.r;
    g.y = out;
    g.cols = ch.cols;
    g.thr1 = m1->thr;
    g.thr2 = m2->thr;
    g.out1 = nullptr;
    g.out2 = nullptr;
    g.e_x = Eval(context, ch.x);
    g.e_mean = m1->e_out;
    g.e_var = m2->e_out;
    g.e_r = Eval(context, ch.r);
    g.e_y = tr.e_out;
    g.rows1 = rows1;
    g.rows2 = rows2;
    g.sqjob = sq_job;
    g.eps_slot = slot_of[ve];
    g.rsqrt_slot = slot_of[ch.r];
    g.chain = ch;
    g.tail = tail_job;
    g.full = tr.full;
    g.mean_use = tr.mean_use;
    g.x_local = gplan::LnXOnlyInGroup(context, ch.mean);
    g.y_onchip = gplan::LnYOnChipOnly(context, out);
#if NPU_REV >= 20
    BuildOnePass(&g, group_used - 1, t_sq, sc->params, s1);
#endif
    g.kept_ok = false;
    int kept_rows = 0;
    const int32_t* kept = fastkernel::GatheredPadSums(ch.x, &kept_rows);
    if (kept != nullptr && kept_rows >= rows1) {
      for (int r = 0; r < rows1; ++r) {
        int pos = 0;
        for (int step = 128; step > 0; step >>= 1) {
          if (g.thr1[pos + step - 1] <= kept[r]) pos += step;
        }
        g.kept_mean[r] = static_cast<int8_t>(pos - 128);
      }
      for (int r = rows1; r < NPU_EW_MAX_ROWS + 3; ++r) g.kept_mean[r] = 0;
      npu_clean_range_force(g.kept_mean, static_cast<size_t>((rows1 + 3) & ~3));
      g.kept_ok = true;
    }
  }
  mean_cands = sq_cands = 0;
#endif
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
  memset(absorbed, 0, sizeof(absorbed));
#if FAST_NODE_GROUP
  memset(group_of, 0, sizeof(group_of));
  for (int i = 0; i < kGroupPool; ++i) group_pool[i].stage = 0;
  group_used = 0;
  mean_cands = sq_cands = 0;
  group_open = -1;
#endif
}

// ---- the LayerNorm group -----------------------------------------------------
#if FAST_NODE_GROUP
void GroupMean(TfLiteContext* context, int in, int out,
               const int32_t* thresholds, int rows, int cols,
               int8_t* out_data) {
  // the second MEAN of the group being recorded?
  if (group_open >= 0) {
    LnGroup& g = group_pool[group_open];
    if (g.stage == 2 && g.sq == in && cols == g.cols) {
      g.var = out;
      g.thr2 = thresholds;
      g.rows2 = rows;
      g.out2 = out_data;
      g.stage = 3;
      return;
    }
    if (g.stage != 4) g.stage = 0;   // not the order of a group
  }
  group_open = -1;
  if (!InRange(out) || !gplan::LnGroupStart(context, out)) return;
  if (group_of[out] == 0) {
    if (group_used >= kGroupPool) return;
    group_pool[group_used].stage = 0;
    group_of[out] = static_cast<uint8_t>(++group_used);
  }
  LnGroup& g = group_pool[group_of[out] - 1];
  if (g.stage == 4) return;   // complete (GroupRun did not start this time)
  g.stage = 1;
  g.sq_kept = false;
  g.var = -1;
  g.x = in;
  g.mean = out;
  g.cols = cols;
  g.thr1 = thresholds;
  g.rows1 = rows;
  g.out1 = out_data;
  g.x_local = gplan::LnXOnlyInGroup(context, out);
  g.y_onchip = false;
  g.one_pass = NpuLnOnePass();   // only groups assembled at Prepare have it
  g.kept_ok = false;
  group_open = group_of[out] - 1;
}

void GroupSq(int x, int row_operand, int out, const NpuEwJob& job) {
  if (group_open < 0) return;
  LnGroup& g = group_pool[group_open];
  if (g.stage != 1 || g.x != x || g.mean != row_operand ||
      job.cols != g.cols || !job.store_writeback) {
    g.stage = 0;
    group_open = -1;
    return;
  }
  g.sq = out;
  g.sqjob = job;
  g.stage = 2;
}

void GroupSqKept(int out, bool kept) {
  if (group_open < 0) return;
  LnGroup& g = group_pool[group_open];
  if (g.stage == 2 && g.sq == out) g.sq_kept = kept;
}

void GroupTail(TfLiteContext* context, const gplan::LnChain& chain,
               const NpuLnTailJob& job, int out, bool full, bool mean_use) {
  if (group_open < 0) return;
  LnGroup& g = group_pool[group_open];
  group_open = -1;
  if (g.stage == 4) return;
  g.stage = 0;
  if (!g.sq_kept || job.rows == 0 || g.var < 0 || chain.mean != g.mean ||
      chain.x != g.x || chain.cols != g.cols || !InRange(out) ||
      !InRange(chain.r) || !InRange(chain.s) || !InRange(chain.a) ||
      !InRange(chain.m) || !InRange(chain.d)) {
    return;
  }
  // The recordings the nodes in between use: RSQRT (its output is R), the
  // ADD before it (its output is the RSQRT's input, its input the second
  // MEAN), n1..n4 as records only, n5 as the tail.
  if (kind_of[chain.r] != kRsqrt || kind_of[out] != kLnTail ||
      kind_of[chain.s] != kLn || kind_of[chain.a] != kLn ||
      kind_of[chain.m] != kLn || kind_of[chain.d] != kLn) {
    return;
  }
  const RsqrtRec& q = rsqrt_pool[slot_of[chain.r]];
  int ve = -1;
  for (int i = 0; i < lut_used; ++i) {
    const LutRec& e = lut_pool[i];
    if (e.var != g.var || e.e_out != q.e_in || e.node == nullptr) continue;
    const int t = e.node->outputs->data[0];
    if (InRange(t) && kind_of[t] == kScalarLut && slot_of[t] == i) ve = t;
    break;
  }
  if (ve < 0) return;
  g.ve = ve;
  g.r = chain.r;
  g.y = out;
  g.eps_slot = slot_of[ve];
  g.rsqrt_slot = slot_of[chain.r];
  g.chain = chain;
  g.tail = job;
  g.full = full;
  g.mean_use = mean_use;
  if (context != nullptr) g.y_onchip = gplan::LnYOnChipOnly(context, out);
  g.bound = true;
  g.stage = 4;
}

bool GroupRun(const TfLiteNode* node) {
  if (lnchain::ForcedCpu() != 0) return false;
  const int mean = node->outputs->data[0];
  if (!InRange(mean) || group_of[mean] == 0) return false;
  LnGroup& g = group_pool[group_of[mean] - 1];
  if (g.stage != 4 || node->inputs->data[0] != g.x) return false;
  if (!g.bound) {
    if (g.e_x == nullptr || g.e_mean == nullptr || g.e_var == nullptr ||
        g.e_r == nullptr || g.e_y == nullptr) {
      g.stage = 0;
      return false;
    }
    g.out1 = g.e_mean->data.int8;
    g.out2 = g.e_var->data.int8;
    if (g.sq_x_first) {
      g.sqjob.in1 = nullptr;
      g.sqjob.in2 = g.e_mean->data.int8;
    } else {
      g.sqjob.in1 = g.e_mean->data.int8;
      g.sqjob.in2 = nullptr;
    }
    g.sqjob.out = g.e_x->data.int8;
    g.tail.x = g.e_x->data.int8;
    g.tail.r = g.e_r->data.int8;
    g.tail.mean = g.e_mean->data.int8;
    g.tail.out = g.e_y->data.int8;
    if (!npu_mean_supported(g.rows1, g.thr1, g.out1) ||
        !npu_mean_supported(g.rows2, g.thr2, g.out2) ||
        (g.one_pass.tab == nullptr && !npu_ew_supported(g.sqjob)) ||
        !npu_lntail_supported(g.tail)) {
      g.stage = 0;
      return false;
    }
    g.bound = true;
  }
  // Two entry states:
  //   (a) X in the Y store (YStoreShared) with row sums in the NPU, or
  //   (b) X already a plain tensor in DDR with row sums ready (e.g. after
  //       gathered embedding ADD).
  int ys_rows = 0, ys_cols = 0;
  gplan::YStoreShape(&ys_rows, &ys_cols);
  // (kept_from < rows1: the sums of those rows are not in the NPU; the MEAN
  // job's bytes for them are replaced by the values computed at Prepare)
  int kept_from = g.rows1;
  const bool from_ystore =
      gplan::RowSumsInNpuFrom(g.x, g.rows1, g.cols, &kept_from) &&
      gplan::YStoreTensor() == g.x && gplan::YStoreShared() &&
      ys_rows == g.sqjob.rows && ys_cols == g.cols;
  if (from_ystore && kept_from < g.rows1 && !g.kept_ok) return false;
  const bool mean_patched = from_ystore && kept_from < g.rows1;
  const int32_t* cpu_sums = nullptr;
  if (!from_ystore) {
    const size_t x_bytes =
        static_cast<size_t>(g.sqjob.rows) * static_cast<size_t>(g.cols);
    if (gplan::YStoreTensor() == g.x || !gplan::PlainTensor(g.x) ||
        !gplan::InDdrPrefix(g.x, x_bytes)) {
      return false;
    }
    cpu_sums = gplan::RowSums(g.x, g.rows1, g.cols);
    if (cpu_sums == nullptr) return false;
  }
  group_open = -1;
  g.ran_one_pass = false;

  const bool keep_x_onchip = (NPU_REV >= 14) && from_ystore && g.x_local;
#if NPU_REV >= 20
  // rev 20: the whole group in one pass. The SQUARED_DIFFERENCE, its MEAN,
  // the eps ADD and the RSQRT are inside the tail job (their tensors have no
  // reader outside the group: graph_plan.cc checks that for LnGroupStart), so
  // this is decided before any of them would run. Needs X only in the Y
  // store, Y staying on-chip, and the eps ADD's constant as it was planned.
  if (g.one_pass.tab != nullptr && keep_x_onchip &&
      lnchain::ForcedTwoPass() == 0) {
    const LutRec& e = lut_pool[g.eps_slot];
    const bool keep_y_onchip =
        g.y_onchip && fastkernel::ForcedResAddFallback() == 0 &&
        attn::ForcedFallback() == 0;
    if (e.var == g.var && gplan::PlainTensor(e.scalar) &&
        !attn::Pending(e.scalar) && e.e_scalar->data.int8[0] == e.value &&
        // (rev 22: when Y is wanted in memory, the job leaves it in the Y
        // store all the same and a copy job writes it out)
        lnchain::WouldKeepOut(g.tail, keep_y_onchip || NPU_REV >= 22)) {
#if NPU_REV >= 25
      {
        NpuPromiseScope promises;
        npu_promise_in_ddr(g.thr1);
        if (mean_patched) {
          npu_seq_cpu_data();
          npu_promise_in_ddr(g.kept_mean);
          npu_vec_load_bytes(NPU_VEC_ROW2, g.kept_mean, g.rows1);
          if (kept_from > 0) {
            npu_mean_run(g.thr1, kept_from, g.out1, /*keep_onchip=*/true);
          }
        } else {
          npu_mean_run(g.thr1, g.rows1, g.out1, /*keep_onchip=*/true);
        }
        gplan::FreshOutput(g.mean, true);
      }
#else
      {
        NpuPromiseScope promises;
        npu_promise_in_ddr(g.thr1);
        npu_mean_run(g.thr1, g.rows1, g.out1);
        gplan::ResetForm(g.mean);
        gplan::SetPeriod(g.mean, 0);
        if (mean_patched) {
          // (written by the CPU: the tail's load of the means walks the cache)
          npu_seq_cpu_data();
          memcpy(g.out1 + kept_from, g.kept_mean + kept_from,
                 static_cast<size_t>(g.rows1 - kept_from));
        } else {
          gplan::SetInDdrPrefix(g.mean, static_cast<uint32_t>(g.rows1));
        }
      }
#endif
      gplan::FreshOutput(g.sq, true);
      gplan::FreshOutput(g.var, true);
      gplan::FreshOutput(g.ve, true);
      gplan::FreshOutput(g.r, true);
      gplan::FreshOutput(g.chain.s, true);
      gplan::FreshOutput(g.chain.a, true);
      gplan::FreshOutput(g.chain.m, true);
      gplan::FreshOutput(g.chain.d, true);
      absorbed[g.sq] = 1;
      absorbed[g.var] = 1;
      absorbed[g.ve] = 1;
      absorbed[g.r] = 1;
      absorbed[g.chain.s] = 1;
      absorbed[g.chain.a] = 1;
      absorbed[g.chain.m] = 1;
      absorbed[g.chain.d] = 1;
      gplan::ResetForm(g.y);
      attn::MarkVirtual(g.y, false);
      gplan::ConsumeYStore(g.x);
      lnchain::FinishJob(g.chain, g.tail, g.full, g.mean_use, g.y,
                         /*x_in_ystore=*/true, /*keep_y_out=*/true,
                         &g.one_pass, /*mean_in_npu=*/(NPU_REV >= 25));
      if (!keep_y_onchip) {
        npu_ystore_flush(g.tail.out, g.tail.rows, g.cols);
        gplan::FreshOutput(g.y, false);
        if (g.full) {
          gplan::SetInDdr(g.y);
        } else {
          gplan::SetInDdrPrefix(g.y, static_cast<uint32_t>(g.tail.rows) *
                                         static_cast<uint32_t>(g.cols));
        }
      }
      absorbed[g.y] = 1;
      g.ran_one_pass = !mean_patched;
      FAST_NODE_COUNT(hits, kLnTail);
      return true;
    }
  }
#endif
  if (!NPU_SQD_ENABLE) {
    return false;  // two-pass SQDIFF disabled in RTL; run individual nodes cleanly
  }
  npu_seq_cpu_data();  // (steps 4 and 5 below are the CPU's)
  if (from_ystore) {
    // 1. MEAN(X): the NPU, from the row sums (reduce_common.cc, MeanFast)
    {
      NpuPromiseScope promises;
      npu_promise_in_ddr(g.thr1);
      npu_mean_run(g.thr1, g.rows1, g.out1);
      gplan::ResetForm(g.mean);
      gplan::SetPeriod(g.mean, 0);
      if (mean_patched) {
        memcpy(g.out1 + kept_from, g.kept_mean + kept_from,
               static_cast<size_t>(g.rows1 - kept_from));
      } else {
        gplan::SetInDdrPrefix(g.mean, static_cast<uint32_t>(g.rows1));
      }
    }
    // 2. SQUARED_DIFFERENCE(X, mean): X in the Y store; rev 14 sums it on-chip
    //    without writing X to DDR when X has no readers outside this group.
    gplan::ResetForm(g.sq);
    gplan::SetPeriod(g.sq, 0);
    if (keep_x_onchip) {
      NpuEwJob sq = g.sqjob;
      sq.store_writeback = false;
      sq.store_keep = true;
      NpuPromiseScope promises;
      if (!mean_patched) npu_promise_in_ddr(g.out1);
      npu_ew_run(sq);
    } else {
      NpuPromiseScope promises;
      if (!mean_patched) npu_promise_in_ddr(g.out1);
      npu_ew_run(g.sqjob);
      gplan::YStoreWritten(g.x);
    }
    gplan::SetRowSumsInNpu(g.sq, g.sqjob.rows, g.cols);
    gplan::SetVirtual(g.sq);
    absorbed[g.sq] = 1;
  } else {
    // 1. MEAN(X) from the CPU row-sum buffer (exact 8-step binary search).
    for (int r = 0; r < g.rows1; ++r) {
      const int32_t s = cpu_sums[r];
      int pos = 0;
      for (int step = 128; step > 0; step >>= 1) {
        if (g.thr1[pos + step - 1] <= s) pos += step;
      }
      g.out1[r] = static_cast<int8_t>(pos - 128);
    }
    gplan::ResetForm(g.mean);
    gplan::SetPeriod(g.mean, 0);
    // 2. SQUARED_DIFFERENCE(X, mean): stream X from DDR, clean g.out1 once.
    NpuEwJob sq = g.sqjob;
    sq.store_operand = 0;
    sq.store_writeback = false;
    if (g.sq_x_first) {
      sq.in1 = g.tail.x;
    } else {
      sq.in2 = g.tail.x;
    }
    gplan::ResetForm(g.sq);
    gplan::SetPeriod(g.sq, 0);
    {
      NpuPromiseScope promises;
      npu_promise_in_ddr(g.tail.x);
      npu_ew_run(sq);
    }
    gplan::SetInDdrPrefix(g.mean, static_cast<uint32_t>(g.rows1));
    gplan::SetRowSumsInNpu(g.sq, g.sqjob.rows, g.cols);
    gplan::SetVirtual(g.sq);
    absorbed[g.sq] = 1;
  }
  // 3. MEAN of it
  {
    NpuPromiseScope promises;
    npu_promise_in_ddr(g.thr2);
    npu_mean_run(g.thr2, g.rows2, g.out2);
    gplan::ResetForm(g.var);
    gplan::SetPeriod(g.var, 0);
  }
  absorbed[g.var] = 1;
  // 4. ADD(eps): a table over one value per row (Run, kScalarLut). When its
  //    conditions do not hold, the nodes from here on run as usual.
  const LutRec& e = lut_pool[g.eps_slot];
  if (!gplan::PlainTensor(e.var) || !gplan::PlainTensor(e.scalar) ||
      e.e_scalar->data.int8[0] != e.value || attn::Pending(e.var) ||
      attn::Pending(e.scalar)) {
    return true;
  }
  attn::MarkVirtual(g.ve, false);
  gplan::FreshOutput(g.ve, false);
  LutBytes(e.e_var->data.int8, e.e_out->data.int8, e.lut, e.count, -128);
  absorbed[g.ve] = 1;
  // 5. RSQRT: a table again (kRsqrt); a value it is not defined for leaves
  //    the node to its kernel
  const RsqrtRec& q = rsqrt_pool[g.rsqrt_slot];
  if (!LutBytes(q.e_in->data.int8, q.e_out->data.int8, q.lut, q.count,
                q.min_in)) {
    return true;
  }
  absorbed[g.r] = 1;
  // 6. n1..n4 write nothing (kLn), n5 is the tail on the NPU (kLnTail)
  gplan::FreshOutput(g.chain.s, true);
  gplan::FreshOutput(g.chain.a, true);
  gplan::FreshOutput(g.chain.m, true);
  gplan::FreshOutput(g.chain.d, true);
  absorbed[g.chain.s] = 1;
  absorbed[g.chain.a] = 1;
  absorbed[g.chain.m] = 1;
  absorbed[g.chain.d] = 1;
  gplan::ResetForm(g.y);
  attn::MarkVirtual(g.y, false);
  if (keep_x_onchip) {
    gplan::ConsumeYStore(g.x);
  }
  const bool keep_y_onchip =
      (NPU_REV >= 14) && g.y_onchip &&
      fastkernel::ForcedResAddFallback() == 0 &&
      attn::ForcedFallback() == 0;
  lnchain::FinishJob(g.chain, g.tail, g.full, g.mean_use, g.y, keep_x_onchip,
                     keep_y_onchip);
  absorbed[g.y] = 1;
  FAST_NODE_COUNT(hits, kLnTail);
  return true;
}
#else
void GroupMean(TfLiteContext*, int, int, const int32_t*, int, int, int8_t*) {}
void GroupSq(int, int, int, const NpuEwJob&) {}
void GroupSqKept(int, bool) {}
void GroupTail(TfLiteContext*, const gplan::LnChain&, const NpuLnTailJob&, int,
               bool, bool) {}
bool GroupRun(const TfLiteNode*) { return false; }
#endif

#if NPU_ENABLE && NPU_REV >= 20
bool GroupInfo(int k, int* mean, int* y, bool* one_pass) {
  if (k < 0 || k >= group_used) return false;
  const LnGroup& g = group_pool[k];
  *mean = g.stage == 4 ? g.mean : -1;
  *y = g.stage == 4 ? g.y : -1;
  *one_pass = g.stage == 4 && g.ran_one_pass;
  return true;
}
#else
bool GroupInfo(int, int*, int*, bool*) { return false; }
#endif

bool Absorbed(const TfLiteNode* node) {
  const int out = node->outputs->data[0];
  if (!InRange(out) || !absorbed[out]) return false;
  absorbed[out] = 0;
  return true;
}

bool SkipOutput(TfLiteContext* context, int out, bool reshape_or_transpose) {
  if (gplan::IsDeadTensor(out)) return true;
  if (InRange(out) && absorbed[out]) {
    absorbed[out] = 0;
    return true;
  }
  if (reshape_or_transpose) {
    const int end = gplan::ChainEndOf(context, out);
    if (end >= 0 && gplan::Provided(end)) {
      if (out != end) {
        gplan::ResetForm(out);
        gplan::SetVirtual(out);
      } else if (gplan::Alias(end) == nullptr) {
        gplan::SetVirtual(out);
      }
      return true;
    }
  }
  return false;
}

bool SkipNode(TfLiteContext* context, const TfLiteNode* node,
              int builtin_code) {
  if (node->outputs == nullptr || node->outputs->size < 1) return false;
  if (node->outputs->size == 1) {
    return SkipOutput(context, node->outputs->data[0],
                      builtin_code == tflite::BuiltinOperator_RESHAPE ||
                          builtin_code == tflite::BuiltinOperator_TRANSPOSE);
  }
  for (int i = 0; i < node->outputs->size; ++i) {
    if (!gplan::IsDeadTensor(node->outputs->data[i])) return false;
  }
  return true;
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
  r->in = node->inputs->data[0];
  r->e_in = Eval(context, r->in);
  r->e_out = Eval(context, out);
  r->lut = lut;
  r->min_in = min_in;
  r->count = 0;
  r->node = node;
  Planned(out, kRsqrt);
}

void PlanMean(TfLiteContext* context, const TfLiteNode* node,
              const int32_t* thresholds, int rows, int cols) {
#if FAST_NODE_GROUP
  gplan::NotePrepare();
  if (mean_cands >= kMeanCands) return;
  mean_cand[mean_cands].node = node;
  mean_cand[mean_cands].thr = thresholds;
  mean_cand[mean_cands].e_out = Eval(context, node->outputs->data[0]);
  mean_cand[mean_cands].rows = rows;
  mean_cand[mean_cands].cols = cols;
  ++mean_cands;
#else
  (void)context, (void)node, (void)thresholds, (void)rows, (void)cols;
#endif
}

void PlanSqDiff(const TfLiteNode* node,
                const tflite::ArithmeticParams& params) {
#if FAST_NODE_GROUP
  gplan::NotePrepare();
  if (sq_cands >= kSqCands) return;
  sq_cand[sq_cands].node = node;
  sq_cand[sq_cands].params = params;
  ++sq_cands;
#else
  (void)node, (void)params;
#endif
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
  r->in = -1;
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
