#ifndef PLATFORM_SW_PROJECT_LN_CHAIN_H_
#define PLATFORM_SW_PROJECT_LN_CHAIN_H_

// Joins the five nodes that end a layer normalisation into one pass through
// the NPU (npu_api.h, npu_lntail_run):
//
//   n1  S = MUL(R, G)        n2  A = MUL(X, S)       n3  M = MUL(Mean, S)
//   n4  D = SUB(B, M)        n5  Y = ADD(A, D)
//
// Which nodes form such a group is decided from the graph (graph_plan.h,
// LnRoleOf). At run time n1..n4 only record their parameters and operands;
// n5 computes Y from X in one go. The NPU runs every stage with the node's
// own parameters, so Y is the same as when the five kernels run one after the
// other. When the NPU cannot take the job, n5 computes the same thing on the
// CPU with the element functions of fast_ops.h.
//
// Header-only: the state is shared between mul.cc, sub.cc and add.cc through
// the function-local static of State().

#include <stdint.h>
#include <string.h>

#include "fast_kernel.h"
#include "fast_ops.h"
#include "graph_plan.h"
#include "npu_api.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

// 1: diagnostic build. Every tail is computed three times (NPU as usual, NPU
// again from / to buffers of its own, CPU), the differences are printed and
// the CPU result is used.
#ifndef LN_CHAIN_VERIFY
#define LN_CHAIN_VERIFY 0
#endif
#if LN_CHAIN_VERIFY
#include "tensorflow/lite/micro/micro_log.h"
#endif

#if GRAPH_OPT_ENABLE && NPU_ENABLE && NPU_REV >= 3

namespace lnchain {

const int kMaxRows = NPU_EW_MAX_ROWS;
const int kMaxBytes = 65536;

struct LnState {
  int key;      // the S tensor of the group being recorded, -1 = none
  int have;     // bit k: stage k + 1 recorded
  tflite::ArithmeticParams p[5];
  // R and Mean where n1 and n3 found them: nothing writes there before n5
  // (n2..n4 are deferred and write nothing; if one of them is not, the group
  // is given up and n5 runs on its own)
  const int8_t* r;
  const int8_t* mean;
  const int8_t* gamma;
  const int8_t* beta;
  const int8_t* x;
};

inline LnState& State() {
  static LnState s = {-1, 0, {}, nullptr, nullptr, nullptr, nullptr, nullptr};
  return s;
}

// Host test hook: 1 = n5 uses the CPU instead of the NPU.
inline int& ForcedCpu() {
  static int forced = 0;
  return forced;
}
// Host tests (--ln-two-pass): the LayerNorm group without the one-pass job of
// rev 20, i.e. the SQUARED_DIFFERENCE / MEAN / tail jobs of rev 14.
inline int& ForcedTwoPass() {
  static int forced = 0;
  return forced;
}

// n1..n4, in two steps (fast_node.cc repeats them from a recording).
// CanDefer: may the node with this role be deferred now? (Role 1 starts a
// group; a later role only follows the earlier roles of the same group.)
inline bool CanDefer(int role, const gplan::LnChain& c) {
  if (role == 1) return c.rows <= kMaxRows && c.rows * c.cols <= kMaxBytes;
  const LnState& st = State();
  return st.key == c.s && st.have == (1 << (role - 1)) - 1;
}
// DeferData: record it. d1 / d2 are the data of the node's two inputs.
inline void DeferData(int role, const gplan::LnChain& c,
                      const tflite::ArithmeticParams& params,
                      const int8_t* d1, const int8_t* d2) {
  LnState& st = State();
  if (role == 1) {
    st.r = c.r_first ? d1 : d2;
    st.gamma = c.r_first ? d2 : d1;
    st.p[0] = params;
    st.key = c.s;
    st.have = 1;
    return;
  }
  if (role == 2) {
    st.x = c.x_first ? d1 : d2;
  } else if (role == 3) {
    st.mean = c.mean_first ? d1 : d2;
  } else {
    st.beta = d1;
  }
  st.p[role - 1] = params;
  st.have |= 1 << (role - 1);
}

// n1..n4. `role` is 1..4. Returns true when the node is deferred (its output
// is then not computed); false means: run the node normally.
inline bool Defer(int role, const gplan::LnChain& c,
                  const tflite::ArithmeticParams& params,
                  const TfLiteEvalTensor* input1,
                  const TfLiteEvalTensor* input2) {
  if (role == 1) State().key = -1;
  if (!CanDefer(role, c)) return false;
  DeferData(role, c, params, input1->data.int8, input2->data.int8);
  return true;
}

// The X operand recorded by n2 (for the caller's write-back promise).
inline const int8_t* RecordedX() { return State().x; }

// n5. True when all four earlier nodes of this group were deferred, i.e. Y
// has to be computed here.
inline bool Pending(const gplan::LnChain& c) {
  const LnState& st = State();
  return st.key == c.s && st.have == 15;
}

// The tail on the CPU: rows x cols from `x` to `y`. `mid` (optional) receives
// the intermediate values s, a, m, d of every element, four bytes each.
inline void CpuTail(const gplan::LnChain& c, int rows, const LnState& st,
                    const int8_t* x_base, const fastops::ScaleTables& t_sub,
                    const fastops::ScaleTables& t_add, int8_t* y_base,
                    int8_t* mid) {
  const fastops::MulOp f1 = {st.p[0]}, f2 = {st.p[1]}, f3 = {st.p[2]};
  const fastops::AddLike f4 = {st.p[3], t_sub, fastops::kSub};
  const fastops::AddLike f5 = {st.p[4], t_add, fastops::kAdd};
  for (int row = 0; row < rows; ++row) {
    const int8_t* x = x_base + static_cast<size_t>(row) * c.cols;
    int8_t* y = y_base + static_cast<size_t>(row) * c.cols;
    for (int col = 0; col < c.cols; ++col) {
      const int8_t s = c.r_first ? f1(st.r[row], st.gamma[col])
                                 : f1(st.gamma[col], st.r[row]);
      const int8_t a = c.x_first ? f2(x[col], s) : f2(s, x[col]);
      const int8_t m = c.mean_first ? f3(st.mean[row], s) : f3(s, st.mean[row]);
      const int8_t d = f4(st.beta[col], m);
      y[col] = c.a_first ? f5(a, d) : f5(d, a);
      if (mid != nullptr) {
        int8_t* q = mid + 4 * (static_cast<size_t>(row) * c.cols + col);
        q[0] = s; q[1] = a; q[2] = m; q[3] = d;
      }
    }
  }
}

#if LN_CHAIN_VERIFY
// Diagnostic: y1 = the NPU exactly as in the normal flow (X where it is, Y to
// `out`), y2 = the NPU from a copy of X to a buffer of its own (both written /
// flushed here, no promise), ref = the CPU. Prints what differs; `out` ends
// up holding ref.
inline void Verify(const gplan::LnChain& c, int rows, const LnState& st,
                   NpuLnTailJob job, const fastops::ScaleTables& t_sub,
                   const fastops::ScaleTables& t_add, int8_t* out) {
  alignas(8) static int8_t vx[kMaxBytes];
  alignas(8) static int8_t vy2[kMaxBytes];
  static int8_t vy1[kMaxBytes];
  static int8_t ref[kMaxBytes];
  static int8_t mid[4 * kMaxBytes];
  static int calls = 0, printed = 0;
  const int n = rows * c.cols;
  const int call = calls++;

  memcpy(vx, st.x, static_cast<size_t>(n));
  npu_lntail_run(job);                       // 1: the normal flow
  memcpy(vy1, out, static_cast<size_t>(n));
  npu_clear_promises();
  job.x = vx;
  job.out = vy2;
  npu_lntail_run(job);                       // 2: buffers of its own
  CpuTail(c, rows, st, vx, t_sub, t_add, ref, mid);

  int bad1 = 0, bad2 = 0, d12 = 0, first = -1, last = -1;
  int by_lane[4] = {0, 0, 0, 0}, m_neg = 0, a_neg = 0, d_neg = 0, bad_rows = 0;
  int prev_row = -1;
  for (int i = 0; i < n; ++i) {
    const bool b1 = vy1[i] != ref[i], b2 = vy2[i] != ref[i];
    bad1 += b1;
    bad2 += b2;
    d12 += vy1[i] != vy2[i];
    if (b1 || b2) {
      if (first < 0) first = i;
      last = i;
      ++by_lane[(i % c.cols) & 3];
      m_neg += mid[4 * i + 2] < 0;
      a_neg += mid[4 * i + 1] < 0;
      d_neg += mid[4 * i + 3] < 0;
      if (i / c.cols != prev_row) {
        prev_row = i / c.cols;
        ++bad_rows;
      }
    }
  }
  MicroPrintf("LNV call=%d rows=%d cols=%d x=%x out=%x bad1=%d bad2=%d d12=%d",
              call, rows, c.cols, (unsigned)(uintptr_t)st.x,
              (unsigned)(uintptr_t)out, bad1, bad2, d12);
  if (bad1 + bad2 != 0) {
    MicroPrintf("LNS first=%d last=%d rows=%d lane=%d/%d/%d/%d mneg=%d aneg=%d dneg=%d",
                first, last, bad_rows, by_lane[0], by_lane[1], by_lane[2],
                by_lane[3], m_neg, a_neg, d_neg);
  }
  if (bad1 + bad2 != 0 && printed < 3) {
    ++printed;
    for (int k = 0; k < 5; ++k) {
      MicroPrintf("LNP stage=%d mult=%d shift=%d off=%d min=%d max=%d offa=%d offb=%d",
                  k + 1, (int)job.stage[k].multiplier, job.stage[k].shift,
                  (int)job.stage[k].output_offset,
                  (int)job.stage[k].activation_min,
                  (int)job.stage[k].activation_max, (int)job.stage[k].off_a,
                  (int)job.stage[k].off_b);
    }
    MicroPrintf("LNP order r_first=%d x_first=%d mean_first=%d a_first=%d",
                (int)c.r_first, (int)c.x_first, (int)c.mean_first,
                (int)c.a_first);
    int shown = 0;
    for (int i = 0; i < n && shown < 24; ++i) {
      if (vy1[i] == ref[i] && vy2[i] == ref[i]) continue;
      // the first 12, then every 97th, to see more than one spot
      if (shown >= 12 && (i % 97) != 0) continue;
      ++shown;
      const int row = i / c.cols, col = i % c.cols;
      MicroPrintf("LNE row=%d col=%d x=%d r=%d mean=%d g=%d b=%d bs=%d s=%d a=%d m=%d d=%d ref=%d y1=%d y2=%d",
                  row, col, vx[i], st.r[row], st.mean[row], st.gamma[col],
                  st.beta[col], (int)job.beta_scaled[col], mid[4 * i],
                  mid[4 * i + 1], mid[4 * i + 2], mid[4 * i + 3], ref[i],
                  vy1[i], vy2[i]);
    }
    // the elements next to the first wrong one, right or wrong
    for (int i = first > 2 ? first - 2 : 0; i < n && i < first + 6; ++i) {
      MicroPrintf("LNN i=%d ref=%d y1=%d y2=%d", i, ref[i], vy1[i], vy2[i]);
    }
  }
  memcpy(out, ref, static_cast<size_t>(n));
}
#endif  // LN_CHAIN_VERIFY

// The SUB's first scale table at beta[c], for every column: what the NPU
// takes as the per-column operand of stage 4. It only depends on beta
// (constant model data) and the SUB's table, so it is worked out once per
// group and kept; the entry is used again only for the same table object
// built from the same parameters (fastkernel::ScaleTablesFor keeps one per
// node and rebuilds it when they change), the same beta and width.
// *in_ddr: the kept values have been written back to DDR since they were
// computed (the NPU reads them there).
struct BetaEntry {
  const fastops::ScaleTables* table;
  int32_t key[7];
  const int8_t* beta;
  int cols;
  bool in_ddr;
  int32_t values[NPU_EW_MAX_COLS] __attribute__((aligned(32)));
};
inline int32_t* BetaScaled(const fastops::ScaleTables& t_sub,
                           const tflite::ArithmeticParams& p,
                           const int8_t* beta, int cols, bool** in_ddr) {
  static BetaEntry pool[24];
  static int used = 0;
  const int32_t key[7] = {p.input1_offset,     p.input2_offset,
                          p.left_shift,        p.input1_multiplier,
                          p.input1_shift,      p.input2_multiplier,
                          p.input2_shift};
  for (int i = 0; i < used; ++i) {
    BetaEntry& e = pool[i];
    if (e.table == &t_sub && e.beta == beta && e.cols == cols &&
        memcmp(e.key, key, sizeof(key)) == 0) {
      *in_ddr = &e.in_ddr;
      return e.values;
    }
  }
  // not kept yet (or a new interpreter): take a free entry, else the first
  BetaEntry& e = pool[used < 24 ? used++ : 0];
  e.table = &t_sub;
  memcpy(e.key, key, sizeof(key));
  e.beta = beta;
  e.cols = cols;
  e.in_ddr = false;
  for (int col = 0; col < cols; ++col) {
    e.values[col] = t_sub.t1[static_cast<uint8_t>(beta[col])];
  }
  *in_ddr = &e.in_ddr;
  return e.values;
}

// Prepare time (fast_node.cc, the recording of n4): computes the kept values
// for this group and writes them back now, so the first Invoke finds them
// ready. `params` are n4's (the SUB), `beta` its first operand.
inline void WarmBeta(const gplan::LnChain& c,
                     const tflite::ArithmeticParams& params,
                     const int8_t* beta) {
  if (beta == nullptr || c.cols < 1 || c.cols > NPU_EW_MAX_COLS) return;
  fastops::ScaleTables scratch;
  const fastops::ScaleTables& t_sub =
      fastkernel::ScaleTablesFor(c.d, params, &scratch);
  if (&t_sub == &scratch) return;   // not kept: nothing to warm
  bool* in_ddr = nullptr;
  int32_t* values = BetaScaled(t_sub, params, beta, c.cols, &in_ddr);
  if (!*in_ddr) {
    npu_clean_range(values, sizeof(int32_t) * c.cols);
    *in_ddr = true;
  }
}

// Prepare time (fast_node.cc, PlanFinished): builds the NPU job for n5 from
// the parameters and constant operands recorded by PlanLn / PlanLnTail. The
// arena pointers (x, r, mean, out) are filled in on first use, after
// AllocateTensors has placed the tensors.
inline bool BuildJob(const gplan::LnChain& c, int rows,
                     const tflite::ArithmeticParams p[5], const int8_t* gamma,
                     const int8_t* beta, NpuLnTailJob* job) {
#if LN_CHAIN_VERIFY
  (void)c, (void)rows, (void)p, (void)gamma, (void)beta, (void)job;
  return false;
#else
  if (c.rows > kMaxRows || c.rows * c.cols > kMaxBytes || c.cols < 4 ||
      c.cols > NPU_EW_MAX_COLS || (c.cols & 3) != 0 || rows < 1 ||
      rows > NPU_EW_MAX_ROWS || gamma == nullptr || beta == nullptr ||
      ForcedCpu() != 0) {
    return false;
  }
  fastops::ScaleTables scratch_sub, scratch_add;
  const fastops::ScaleTables& t_sub =
      fastkernel::ScaleTablesFor(c.d, p[3], &scratch_sub);
  const fastops::ScaleTables& t_add =
      fastkernel::ScaleTablesFor(c.y, p[4], &scratch_add);
  if (&t_sub == &scratch_sub || &t_add == &scratch_add) return false;

  const int32_t off_a[3] = {
      c.r_first ? p[0].input1_offset : p[0].input2_offset,
      c.x_first ? p[1].input1_offset : p[1].input2_offset,
      c.mean_first ? p[2].input1_offset : p[2].input2_offset};
  const int32_t off_b[3] = {
      c.r_first ? p[0].input2_offset : p[0].input1_offset,
      c.x_first ? p[1].input2_offset : p[1].input1_offset,
      c.mean_first ? p[2].input2_offset : p[2].input1_offset};

  NpuLnTailJob j = {};
  j.rows = rows;
  j.cols = c.cols;
  j.gamma = gamma;
  j.sub_table2 = t_sub.t2;
  j.add_table_a = c.a_first ? t_add.t1 : t_add.t2;
  j.add_table_d = c.a_first ? t_add.t2 : t_add.t1;
  for (int k = 0; k < 5; ++k) {
    j.stage[k].multiplier = p[k].output_multiplier;
    j.stage[k].shift = p[k].output_shift;
    j.stage[k].output_offset = p[k].output_offset;
    j.stage[k].activation_min = p[k].quantized_activation_min;
    j.stage[k].activation_max = p[k].quantized_activation_max;
    j.stage[k].off_a = k < 3 ? off_a[k] : 0;
    j.stage[k].off_b = k < 3 ? off_b[k] : 0;
    if (!npu_stage_ok(j.stage[k])) return false;
  }
  bool* beta_in_ddr = nullptr;
  int32_t* beta_scaled = BetaScaled(t_sub, p[3], beta, c.cols, &beta_in_ddr);
  if (!*beta_in_ddr) {
    npu_clean_range(beta_scaled, sizeof(int32_t) * c.cols);
    *beta_in_ddr = true;
  }
  j.beta_scaled = beta_scaled;
  *job = j;
  return true;
#endif
}

// n5: computes the first `rows` rows of Y. `add_params` are n5's own.
// Returns true when the NPU did it (its row sums of Y are then available).
// *to_x: in, Y may also go into the X store (npu_lntail_run, to_x); out,
// it went there.
// captured (optional): the job the NPU ran, when everything it points to is
// kept (tables and the scaled beta from the caches, not from the stack), so
// that the same job can be run again without this function (fast_node.h, the
// LayerNorm group); captured->rows == 0 otherwise.
inline bool Run(const gplan::LnChain& c, int rows,
                const tflite::ArithmeticParams& add_params, int8_t* out,
                bool* to_x, NpuLnTailJob* captured = nullptr) {
  if (captured != nullptr) captured->rows = 0;
  const bool want_x = *to_x;
  *to_x = false;
  (void)want_x;
  LnState& st = State();
  st.p[4] = add_params;
  st.key = -1;  // consumed
  fastops::ScaleTables scratch_sub, scratch_add;
  const fastops::ScaleTables& t_sub =
      fastkernel::ScaleTablesFor(c.d, st.p[3], &scratch_sub);
  const fastops::ScaleTables& t_add =
      fastkernel::ScaleTablesFor(c.y, st.p[4], &scratch_add);

  // offsets of the first / second operand as the NPU orders them
  const int32_t off_a[3] = {
      c.r_first ? st.p[0].input1_offset : st.p[0].input2_offset,
      c.x_first ? st.p[1].input1_offset : st.p[1].input2_offset,
      c.mean_first ? st.p[2].input1_offset : st.p[2].input2_offset};
  const int32_t off_b[3] = {
      c.r_first ? st.p[0].input2_offset : st.p[0].input1_offset,
      c.x_first ? st.p[1].input2_offset : st.p[1].input1_offset,
      c.mean_first ? st.p[2].input2_offset : st.p[2].input1_offset};

  NpuLnTailJob job;
  job.x = st.x;
  job.rows = rows;
  job.cols = c.cols;
  job.r = st.r;
  job.mean = st.mean;
  job.gamma = st.gamma;
  job.sub_table2 = t_sub.t2;
  job.add_table_a = c.a_first ? t_add.t1 : t_add.t2;
  job.add_table_d = c.a_first ? t_add.t2 : t_add.t1;
  for (int k = 0; k < 5; ++k) {
    job.stage[k].multiplier = st.p[k].output_multiplier;
    job.stage[k].shift = st.p[k].output_shift;
    job.stage[k].output_offset = st.p[k].output_offset;
    job.stage[k].activation_min = st.p[k].quantized_activation_min;
    job.stage[k].activation_max = st.p[k].quantized_activation_max;
    job.stage[k].off_a = k < 3 ? off_a[k] : 0;
    job.stage[k].off_b = k < 3 ? off_b[k] : 0;
  }
  job.out = out;
  if (c.cols <= NPU_EW_MAX_COLS && npu_lntail_supported(job) &&
      ForcedCpu() == 0) {
    // (the scratch tables live on the stack: those values are not kept)
    static int32_t beta_scratch[NPU_EW_MAX_COLS];
    bool scratch_in_ddr = false;
    bool* beta_in_ddr = &scratch_in_ddr;
    int32_t* beta_scaled = beta_scratch;
    if (&t_sub != &scratch_sub) {
      beta_scaled = BetaScaled(t_sub, st.p[3], st.beta, c.cols, &beta_in_ddr);
    } else {
      for (int col = 0; col < c.cols; ++col) {
        beta_scaled[col] = t_sub.t1[static_cast<uint8_t>(st.beta[col])];
      }
    }
    // written back once; the CPU does not write the kept values again
    if (*beta_in_ddr) {
      npu_promise_in_ddr(beta_scaled);
    } else if (&t_sub != &scratch_sub) {
      npu_clean_range(beta_scaled, sizeof(int32_t) * c.cols);
      *beta_in_ddr = true;
      npu_promise_in_ddr(beta_scaled);
    }
    job.beta_scaled = beta_scaled;
#if LN_CHAIN_VERIFY
    Verify(c, rows, st, job, t_sub, t_add, out);
    return false;
#else
    *to_x = want_x && npu_lntail_to_x_supported(job);
    npu_lntail_run(job, *to_x);
    if (captured != nullptr && &t_sub != &scratch_sub &&
        &t_add != &scratch_add && *beta_in_ddr) {
      *captured = job;
    }
    return true;
#endif
  }

  // CPU: the same five element functions the stand-alone kernels use. Y may
  // share memory with X (X is dead once n2 has run), so the result goes
  // through a buffer of its own.
  static int8_t result[kMaxBytes];
  CpuTail(c, rows, st, st.x, t_sub, t_add, result, nullptr);
  memcpy(out, result, static_cast<size_t>(rows) * c.cols);
  return false;
}

// n5 的整段（add.cc 的正常路徑與 fast_node.cc 的 kLnTail 紀錄共用）：
// 算 Y 的前 rows 列到 out，並登記 Y 現在在哪裡（DDR、X store、NPU 的列總和）。
// full：rows 是全部的列；mean_use：Y 之後有 MEAN 要用列總和。
// What follows the job in Finish(): where Y is now.
inline void Finished(const gplan::LnChain& c, int rows, bool full,
                     bool mean_use, bool to_x, int out_index,
                     bool keep_y_out = false) {
  if (keep_y_out) {
    gplan::SetVirtual(out_index);
  } else if (full) {
    gplan::SetInDdr(out_index);
  } else {
    gplan::SetInDdrPrefix(
        out_index,
        static_cast<uint32_t>(rows) * static_cast<uint32_t>(c.cols));
  }
  if (to_x) gplan::SetXCopy(out_index, rows, c.cols, NPU_LN_X_BASE);
  // (rev 11) and into the residual store, for the FC + ADD it is the
  // residual of
  if (NPU_REV >= 11) gplan::SetResCopy(out_index, rows, c.cols);
  if (mean_use && rows <= gplan::kMaxRowSums) {
    // the NPU summed every output row on the side
    gplan::SetRowSumsInNpu(out_index, rows, c.cols);
  }
}

// Finish() with a job captured from an earlier Run() of the same node
// (fast_node.h, the LayerNorm group): the same job, the same bookkeeping,
// without n1..n4 having recorded anything this time.
// Whether FinishJob() would leave Y on-chip only (the one-pass LayerNorm needs
// that): the same decision, asked before the group starts.
inline bool WouldKeepOut(const NpuLnTailJob& job, bool keep_y_out) {
  bool x_unused = false;
  return (NPU_REV >= 14) && keep_y_out && gplan::XStoreTensor() < 0 &&
         gplan::YStoreDeferred(&x_unused, &x_unused) == nullptr &&
         npu_lntail_to_x_supported(job);
}

inline void FinishJob(const gplan::LnChain& c, const NpuLnTailJob& job,
                      bool full, bool mean_use, int out_index,
                      bool x_in_ystore = false, bool keep_y_out = false,
                      const NpuLnOnePass* one_pass = nullptr,
                      bool mean_in_npu = false) {
  gplan::ClearRowSums(out_index);
  gplan::SetPeriod(out_index, 0);
  NpuPromiseScope promises;
  const size_t x_bytes =
      static_cast<size_t>(job.rows) * static_cast<size_t>(job.cols);
  if (!x_in_ystore && gplan::InDdrPrefix(c.x, x_bytes)) {
    npu_promise_in_ddr(job.x);
  }
  if (!mean_in_npu && gplan::InDdrPrefix(c.mean, static_cast<size_t>(job.rows))) {
    npu_promise_in_ddr(job.mean);
  }
  npu_promise_in_ddr(job.gamma);         // constant model data
  npu_promise_in_ddr(job.beta_scaled);   // written back before the capture
  bool x_unused = false;
  const bool to_x = gplan::XStoreTensor() < 0 &&
                    gplan::YStoreDeferred(&x_unused, &x_unused) == nullptr &&
                    npu_lntail_to_x_supported(job);
  const bool keep_out = (NPU_REV >= 14) && keep_y_out && to_x;
  if (one_pass != nullptr) {
    npu_promise_in_ddr(one_pass->seg);  // written back at Prepare
    if (one_pass->packed_consts != nullptr) {
      npu_promise_in_ddr(one_pass->packed_consts);
    }
  }
  npu_lntail_run(job, to_x, (NPU_REV >= 14) && x_in_ystore, keep_out, one_pass,
                 mean_in_npu);
  Finished(c, job.rows, full, mean_use, to_x, out_index, keep_out);
}

inline void Finish(const gplan::LnChain& c, int rows, bool full, bool mean_use,
                   const tflite::ArithmeticParams& add_params, int out_index,
                   int8_t* out, NpuLnTailJob* captured = nullptr) {
  gplan::ClearRowSums(out_index);
  gplan::SetPeriod(out_index, 0);
  NpuPromiseScope promises;
  const size_t x_bytes =
      static_cast<size_t>(rows) * static_cast<size_t>(c.cols);
  if (gplan::InDdrPrefix(c.x, x_bytes)) npu_promise_in_ddr(RecordedX());
  if (gplan::InDdrPrefix(c.mean, static_cast<size_t>(rows))) {
    npu_promise_in_ddr(State().mean);
  }
  npu_promise_in_ddr(State().gamma);     // constant model data
  // Y also into the X store, for the FULLY_CONNECTED layers that read it,
  // unless the store holds something still to be used.
  bool x_unused = false;
  bool to_x = gplan::XStoreTensor() < 0 &&
              gplan::YStoreDeferred(&x_unused, &x_unused) == nullptr;
  if (Run(c, rows, add_params, out, &to_x, captured)) {
    Finished(c, rows, full, mean_use, to_x, out_index);
  }
}

}  // namespace lnchain

#endif  // GRAPH_OPT_ENABLE && NPU_ENABLE && NPU_REV >= 3
#endif  // PLATFORM_SW_PROJECT_LN_CHAIN_H_
