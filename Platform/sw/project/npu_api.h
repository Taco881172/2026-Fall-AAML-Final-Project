#ifndef PLATFORM_SW_PROJECT_NPU_API_H_
#define PLATFORM_SW_PROJECT_NPU_API_H_

// Software side of the NPU (hw/srcs/NPU.v):
//   - npu_fc_run(): whole FULLY_CONNECTED blocks   (hw/srcs/npu_fc.v)
//   - npu_mat_run(): one BATCH_MATMUL matrix on the same engine
//   - npu_ew_run(): element-wise ADD/SUB/SQDIFF/MUL on rows x cols tensors
//   - npu_rowsum(): per-row sums (for MEAN)
// Header-only on purpose: the TFLM kernels that include it are compiled
// without APP_DEFINES and we want the custom instructions inlined.

#include <stddef.h>
#include <stdint.h>

#include "cbo.h"
#include "cfu.h"

// Set to 0 to build the plain reference kernels (host golden model, or an
// A/B run on the board). The host golden Makefile passes -DNPU_ENABLE=0.
#ifndef NPU_ENABLE
#define NPU_ENABLE 1
#endif

// Which NPU.v / npu_fc.v the software talks to. The default is the RTL in
// hw/srcs; a lower number makes the kernels avoid the newer features, so the
// same sources run on an older bitstream (useful to bisect a board problem).
//   1  matrix engine + attention (FLAGS postlut / maxtrack / keep_y)
//   2  + column sums and row sums on the side, keep_y for element-wise jobs,
//        FLAGS.flat (transposed write-back)
//   3  + LayerNorm tail in one pass (OP_LNTAIL)
//   4  + small memories filled by the NPU from DDR (npu_vec_load_words),
//        read-ahead on the bus (npu_set_read_ahead); the dot-product engine
//        is gone (npu_dot is a loop on the CPU)
//   5  + FC results into the X store (FLAGS.to_x / xblk, X_BASE, OP_YTOX):
//        a layer's output stays in the NPU as the next layer's x
//   6  + element-wise write-back overlapped with the pass (FLAGS.wb_overlap),
//        residual ADD in the FC epilogue (FLAGS.res_add, OP_YLOAD), MEAN from
//        the row sums (OP_MEAN), degenerate softmax (OP_SMDEG, npu_attn.h)
//   7  + LayerNorm tail output also into the X store (OP_LNTAIL with
//        FLAGS.to_x): the FULLY_CONNECTED layers reading it skip their x load
//   8  + x of one row loaded into every lane (FLAGS.x_bcast): a layer whose
//        input rows are all the same runs with its residual ADD in one pass
//   9  + SQDIFF that only feeds a MEAN (the variance of a LayerNorm) takes two
//        elements per cycle (FLAGS.two)
//   10 + OP_LNTAIL also takes two elements per cycle (FLAGS.two): a second
//        copy of its stages, and the second lane's last requantize uses the
//        main parameters (so the SQDIFF no longer sets L4 for it)
//   11 + residual store: what OP_LNTAIL writes (and what OP_YLOAD loads) is
//        kept in a RAM of its own, where the res_add epilogue reads the
//        residual; a LayerNorm output is the residual of the next FC + ADD,
//        so that one needs no OP_YLOAD (npu_fc_run_resadd, res_in_store)
//   12 + a SQDIFF that only feeds a MEAN reads its full operand in the Y
//        store without overwriting it, and that operand is written to memory
//        during the pass (FLAGS.ysrc): the FC + ADD before a LayerNorm leaves
//        its result in the store instead of writing it back first
//   13 + that SQDIFF builds, per row, a table of its 256 possible results
//        (the other operand is one value per row) and sums the row by
//        looking the bytes up as they are written back (FLAGS.tbl): 256
//        requantizations per row instead of one per element
//   14 + LayerNorm on-chip closed loop: SQDIFF with YSRC and KEEP_Y sums the
//        Y store on-chip (table or direct) without writing X to DDR; OP_LNTAIL
//        with YSRC reads X straight from the Y store, and with KEEP_Y leaves Y
//        solely in the X store + residual store without writing Y to DDR
//   15 + 2-token/cycle FC drain reusing u_rq5 + parity-swizzled Y store, and
//        XW_BASE word offset for FLAGS.to_x so multi-head P.V writes directly
//        into X store block 1 (words 128..255) for AttnOut + ResAdd
//   16 + EW_RBASE row offset so gathered Embedding ADD accumulates all rows
//        directly into Y store + rsum (feeding Emb-LN on-chip), and OP_CSREQ
//        on-chip (colsum[c] + v_term) * p_term requantization for uniform BMM
//   17 + 4-lane parallel Canonical Huffman lossless FC weight stream decoder
//        (FLAGS.wcomp, VEC 10 codebook, 64-word elastic read FIFO)
//   18 + FFN1 non-zero channel compaction (FLAGS.outer + to_x, CFG_X_ZERO) and
//        FFN2 d-major outer-product dynamic zero-channel skipping (FLAGS.outer)
//   19   the Huffman weight decoder is switched off (NPU_WCOMP_ENABLE 0)
//   20 + one-pass LayerNorm (OP_LNTAIL with FLAGS.ln1p): the variance pass
//        and the tail run together. The per-row table of the 256 possible
//        SQUARED_DIFFERENCE results depends only on the row's mean code, so
//        all 256 tables are computed at Prepare and the NPU loads the row's
//        table from memory (64 beats); it sums the row from the Y store while
//        it keeps the words in a two-row delay buffer, turns the row sum into
//        r with a 7-step search over at most 127 thresholds (the second MEAN,
//        the eps ADD and the RSQRT folded into one step function), and the
//        tail reads the row from the delay buffer
//   21 - the two-pass softmax (OP_SMSUM / OP_SMOUT) is gone from the RTL
//        (SM_EN = 0): only the degenerate softmax (OP_SMDEG, rev 6) runs on
//        the NPU, any other one takes the CPU path (npu_attn.h). Timing fixes
//        for 105 MHz that the software does not see.
//   22 + command lists (LIST, npu_seq.h): the NPU fetches its own instructions,
//        with conditional jumps on what it found; OP_CSREQ into the X store of
//        every lane (FLAGS.to_x, CS_BASE) and the "every row of the scores is
//        one value" flag, for attention heads that are uniform; the column
//        sums survive the attention jobs; FC with FLAGS.wb_overlap writes its
//        output, split into heads or transposed, while the weights stream in
//   23 + FFN outer products: 128 outputs at a time in two banks, neighbouring
//        active channels in one read (weights stored accordingly:
//        npu_outer_offset), channel order chosen at Prepare (ffn_order.h)
// (Four weights per cycle, the read FIFO and the streaming write-back are not
// visible to the software.)
//
// History: the first RTL with 3 computed OP_LNTAIL wrongly on the board although
// the co-simulation was right. Vivado had packed the pipeline registers of the
// 20-bit npu_requant instances into two cascaded DSP48E1s and left the second
// one without its A registers. npu_requant now keeps those registers out of the
// DSPs; tools/netlist_replay/run.sh checks the synthesized netlist against the
// RTL before a bitstream goes to the board.
// rev 19：Huffman 權重壓縮關閉（硬體解碼器已移除；它不省 cycle）
#ifndef NPU_WCOMP_ENABLE
#define NPU_WCOMP_ENABLE 0
#endif
#ifndef NPU_SQD_ENABLE
#define NPU_SQD_ENABLE 0
#endif
#ifndef NPU_SUB_ENABLE
#define NPU_SUB_ENABLE 0
#endif
#ifndef NPU_ROWSUM_ENABLE
#define NPU_ROWSUM_ENABLE 0
#endif
#ifndef NPU_MUL_ENABLE
#define NPU_MUL_ENABLE 0
#endif
#ifndef NPU_REV
#define NPU_REV 25
#endif

// ---- recording the instructions (npu_seq.h) ------------------------------------
// While hooks are set, every instruction sent below is also reported, and the
// three questions the software asks the NPU are answered by the recorder.
enum { NPU_SEQ_DENSE = 1, NPU_SEQ_OVERFLOW = 2, NPU_SEQ_NOT_UNIFORM = 3 };
struct NpuSeqHooks {
  void (*insn)(uint32_t f3, uint32_t f7, uint32_t rs1, uint32_t rs2);
  bool (*decide)(int question, uint32_t threshold, bool actual);
  void (*join)(void);
  void (*cpu_data)(void);
};
// inline, not static inline: one pointer for the whole program.
inline const NpuSeqHooks** npu_seq_hooks(void) {
  static const NpuSeqHooks* hooks = nullptr;
  return &hooks;
}
// `actual`: the answer from the NPU's own data; from here to npu_seq_join()
// the instructions depend on it.
static inline bool npu_seq_decide(int question, uint32_t threshold,
                                  bool actual) {
  const NpuSeqHooks* h = *npu_seq_hooks();
  return h != nullptr ? h->decide(question, threshold, actual) : actual;
}
static inline void npu_seq_join(void) {
  const NpuSeqHooks* h = *npu_seq_hooks();
  if (h != nullptr) h->join();
}
// The CPU itself moves or computes tensor data here (no list can do that).
static inline void npu_seq_cpu_data(void) {
  const NpuSeqHooks* h = *npu_seq_hooks();
  if (h != nullptr) h->cpu_data();
}
#define NPU_INSN(funct3, funct7, rs1, rs2)                                  \
  ({                                                                        \
    const CfuWord insn_a = (CfuWord)(rs1);                                  \
    const CfuWord insn_b = (CfuWord)(rs2);                                  \
    const uint32_t insn_r = cfu_raw_op(funct3, funct7, insn_a, insn_b);     \
    const NpuSeqHooks* insn_h = *npu_seq_hooks();                           \
    if (__builtin_expect(insn_h != nullptr, 0)) {                           \
      insn_h->insn(funct3, funct7, (uint32_t)insn_a, (uint32_t)insn_b);     \
    }                                                                       \
    insn_r;                                                                 \
  })
#undef cfu_op1
#undef cfu_op5
#undef cfu_op6
#undef cfu_op7
#define cfu_op1(funct7, rs1, rs2) NPU_INSN(1, funct7, rs1, rs2)
#define cfu_op5(funct7, rs1, rs2) NPU_INSN(5, funct7, rs1, rs2)
#define cfu_op6(funct7, rs1, rs2) NPU_INSN(6, funct7, rs1, rs2)
#define cfu_op7(funct7, rs1, rs2) NPU_INSN(7, funct7, rs1, rs2)

#define NPU_MAX_N 2048        // bytes per dot product (npu_dot)
#define NPU_OFFSET_MIN (-256) // offset is a signed 9-bit field
#define NPU_OFFSET_MAX 255
#define NPU_CACHE_LINE 32u

// 1: the NPU walks the D-cache itself (CACHE instruction, hardware cache
//    coherence). 0: the CPU does it line by line with cbo.clean / cbo.inval.
#ifndef NPU_HW_CACHE
#define NPU_HW_CACHE 1
#endif

#define NPU_FUNCT3_CACHE 1
#define NPU_FUNCT3_SET_PTR 3
#define NPU_FUNCT3_RUN 4
#define NPU_FUNCT3_FC_CFG 5
#define NPU_FUNCT3_FC_START 6
#define NPU_FUNCT3_VEC 7

// Matrix engine limits (npu_fc.v).
#define NPU_FC_MAX_ROWS 125    // token lanes
#define NPU_FC_MAX_ACCUM 2048  // bytes per weight row (X store depth)
#define NPU_FC_MAX_OUTC 512    // output channels per START (bias RAM, Y store)

// npu_fc.v configuration register indices.
enum {
  NPU_FC_X_PTR = 0,
  NPU_FC_W_PTR = 1,
  NPU_FC_B_PTR = 2,
  NPU_FC_Y_PTR = 3,
  NPU_FC_ROWS = 4,
  NPU_FC_ACCUM = 5,
  NPU_FC_OUTC = 6,
  NPU_FC_YSTRIDE = 7,
  NPU_FC_IN_OFF = 8,
  NPU_FC_MULT = 9,
  NPU_FC_RSHIFT = 10,
  NPU_FC_OUT_OFF = 11,
  NPU_FC_ACT_MIN = 12,
  NPU_FC_ACT_MAX = 13,
  NPU_FC_X_BEATS = 14,
  NPU_FC_W_BEATS = 15,
  NPU_FC_OP_MODE = 16,
  NPU_FC_SEL_A = 17,
  NPU_FC_SEL_B = 18,
  NPU_FC_MUL_OFF1 = 19,
  NPU_FC_MUL_OFF2 = 20,
  NPU_FC_W_OFF = 21,
  NPU_FC_X_SKIP = 22,
  NPU_FC_FLAGS = 23,   // attention only (npu_attn.h); 0 for everything else
};

// Read mode of the matrix engine: with bit 0 set it asks for the next read
// burst while the previous one is still arriving. Off after reset; switched
// on once at start-up (tflm_ops.cc) unless NPU_READ_AHEAD is 0.
#ifndef NPU_READ_AHEAD
#define NPU_READ_AHEAD (NPU_REV >= 4)
#endif
#define NPU_FC_RD_MODE 36
#define NPU_FC_X_BASE 37   // word offset of x in the X store (rev 5; 0 = normal)
#define NPU_FC_XW_BASE 38  // word offset when FLAGS.to_x writes X store (rev 15)
#define NPU_FC_EW_RBASE 39 // row offset in Y store / rsum for EW jobs (rev 16)
#define NPU_FC_CS_VTERM 40 // signed 20-bit v_term for OP_CSREQ (rev 16)
#define NPU_FC_CS_PTERM 41 // signed 10-bit p_term for OP_CSREQ (rev 16)
#define NPU_FC_CS_BASE 43  // OP_CSREQ: first column sum used (rev 22)
#define NPU_FC_X_ZERO 42   // zero-value byte (-next_in_off) for compact_x (rev 18)
static inline void npu_set_read_ahead(bool on) {
  cfu_op5(0, NPU_FC_RD_MODE, on ? 1u : 0u);
}

// FLAGS bits.
#define NPU_FLAG_POSTLUT 1u   // FC: results go through postlut (attention)
#define NPU_FLAG_MAXTRACK 2u  // FC: keep the maximum of every row (attention)
#define NPU_FLAG_KEEP_Y 4u    // leave the result in the Y store, no write-back
#define NPU_FLAG_FLAT 8u      // FC: write back channel by channel (transposed)
#define NPU_FLAG_TO_X 16u     // FC: results into the X store, block FLAGS[6:5]
#define NPU_FLAG_XBLK(b) ((uint32_t)(b) << 5)
#define NPU_FLAG_WB_OVERLAP 128u  // write back during the pass: element-wise rows; FC heads / flat (rev 22)
#define NPU_FLAG_RES_ADD 256u     // FC: residual ADD in the epilogue (rev 6)
#define NPU_FLAG_X_BCAST 512u     // FC: x is one row, for every lane (rev 8)
#define NPU_FLAG_TWO 1024u        // SQDIFF (row sums only, rev 9) / LNTAIL (rev 10): two elements per cycle
#define NPU_FLAG_YSRC 2048u       // SQDIFF (row sums only, rev 12): keep the STORE operand, write it back
#define NPU_FLAG_TBL 4096u        // with YSRC and TWO (rev 13): per-row result table, rows summed at write-back
#define NPU_FLAG_EW_GATHER 4096u  // ADD (rev 24): per-row source addresses in tab3[0..rows-1]
#define NPU_FLAG_WCOMP 8192u      // FC (rev 17): 4-lane Canonical Huffman compressed weight stream
#define NPU_FLAG_LN1P 8192u       // LNTAIL (rev 20): one-pass LayerNorm (the same bit; WCOMP is FC only)
#define NPU_FLAG_OUTER 16384u     // FC (rev 18): with TO_X = compact_x; without TO_X = d-major outer-product
#define NPU_FLAG_ACT_RST 32768u   // FC (rev 18): reset active-channel compaction counter at block 0

// OP_MODE values.
enum {
  NPU_OP_FC = 0,
  NPU_OP_ADD = 1,
  NPU_OP_SUB = 2,
  NPU_OP_SQDIFF = 3,
  NPU_OP_MUL = 4,
  NPU_OP_ROWSUM = 5,
  NPU_OP_YTOX = 9,    // Y store -> X store (rev 5)
  NPU_OP_YLOAD = 10,  // rows x cols bytes from X_PTR into the Y store (rev 6)
  NPU_OP_MEAN = 12,   // thresholds (tab3) over the row sums (rev 6)
  NPU_OP_CSREQ = 13,  // requantize (colsum[c] + v_term) * p_term (rev 16)
};
// Where an element-wise operand comes from (SEL_A / SEL_B).
enum {
  NPU_SRC_STREAM = 0,  // full tensor, read from memory while computing
  NPU_SRC_STORE = 1,   // full tensor, loaded into the X store first
  NPU_SRC_ROW = 2,     // one value per row
  NPU_SRC_COL = 3,     // one value per column
};
// Small memories written with the VEC instruction.
enum {
  NPU_VEC_ROW = 0,
  NPU_VEC_COL = 1,
  NPU_VEC_TAB1 = 2,
  NPU_VEC_TAB2 = 3,
  NPU_VEC_WCOMP = 10,
  NPU_VEC_ATTN = 13,
  NPU_VEC_TAB12 = 14,
  NPU_VEC_LN1P = 15,
};

#define NPU_EW_MAX_ROWS 125
#define NPU_EW_MAX_COLS 512

// 1: a kernel may promise that an input is already in DDR (it was written
//    there by the NPU and the CPU has not written it since; graph_plan.h,
//    InDdr), and the write-back walk over that input is skipped.
// 0: every input is walked.
#ifndef NPU_TRUST_DDR
#define NPU_TRUST_DDR 1
#endif

// Promises are made right before an NPU job and withdrawn right after it:
// npu_promise_in_ddr(start of the tensor) ... job ... npu_clear_promises().
// inline, not static inline: one array for the whole program. With static
// inline every file had its own, and a promise made in one file was not seen
// by an npu_clean_range() the linker took from another (the walk was done).
enum { NPU_MAX_PROMISES = 8 };
inline const void** npu_promises(void) {
  static const void* promised[NPU_MAX_PROMISES];
  return promised;
}
inline int* npu_promise_count(void) {
  static int count = 0;
  return &count;
}
static inline void npu_promise_in_ddr(const void* ptr) {
#if NPU_TRUST_DDR
  if (ptr == nullptr) return;
  int* n = npu_promise_count();
  if (*n < NPU_MAX_PROMISES) npu_promises()[(*n)++] = ptr;
#else
  (void)ptr;
#endif
}
static inline void npu_clear_promises(void) {
  *npu_promise_count() = 0;
}
// Withdraws the promises at the end of a scope, whichever way it is left.
struct NpuPromiseScope {
  ~NpuPromiseScope() { npu_clear_promises(); }
};

// Static table pools that write their entries back immediately when built.
inline const void** npu_kept_ranges(void) {
  static const void* ranges[4] = {nullptr, nullptr, nullptr, nullptr};
  return ranges;
}
static inline void npu_register_kept_range(const void* lo, const void* hi) {
  const void** r = npu_kept_ranges();
  if (r[0] == nullptr || r[0] == lo) {
    r[0] = lo;
    r[1] = hi;
  } else {
    r[2] = lo;
    r[3] = hi;
  }
}

// The output of the last npu_fc_run(), for a caller that cannot see whether
// the job it handed down really ran on the matrix engine.
// inline, not static inline: one variable for the whole program (as above).
inline const void** npu_last_fc_output(void) {
  static const void* last = nullptr;
  return &last;
}

inline const int32_t* npu_zero_bias(void) {
  static const int32_t zeros[NPU_FC_MAX_OUTC] = {0};
  return zeros;
}

static inline void npu_clean_range_force(const void* ptr, size_t bytes) {
  if (bytes == 0) return;
#if NPU_HW_CACHE
  cfu_op1(0, ptr, bytes);
  return;
#endif
  uintptr_t a = (uintptr_t)ptr & ~(uintptr_t)(NPU_CACHE_LINE - 1);
  const uintptr_t end = (uintptr_t)ptr + bytes;
  for (; a < end; a += NPU_CACHE_LINE) {
    cbo_clean((const void*)a);
  }
}

// The NPU reads DDR directly, behind the D-cache. Anything the CPU wrote and
// the NPU is about to read has to be written back first.
// (Model weights never need this: the CPU never writes them.)
static inline void npu_clean_range(const void* ptr, size_t bytes) {
  if (bytes == 0) return;
#if NPU_TRUST_DDR
  if (ptr == npu_zero_bias()) return;
  const void** kr = npu_kept_ranges();
  const uintptr_t u = (uintptr_t)ptr;
  if ((u >= (uintptr_t)kr[0] && u < (uintptr_t)kr[1]) ||
      (u >= (uintptr_t)kr[2] && u < (uintptr_t)kr[3])) {
    return;
  }
  const int n = *npu_promise_count();
  const void** p = npu_promises();
  for (int i = 0; i < n; ++i) {
    if (ptr == p[i]) return;
  }
#endif
  npu_clean_range_force(ptr, bytes);
}

// Every START of a job goes through npu_go(). The count tells whether the
// row sums a job left in the NPU are still there (graph_plan.h, row sums):
// a later job may overwrite them. (A small-memory load or OP_MEAN does not.)
// inline, not static inline: one counter for the whole program.
inline uint32_t* npu_job_counter(void) {
  static uint32_t jobs = 0;
  return &jobs;
}
static inline void npu_go(uint32_t load_x) {
  ++*npu_job_counter();
  cfu_op6(0, load_x, 0);
}

static inline bool npu_offset_ok(int32_t offset) {
  return offset >= NPU_OFFSET_MIN && offset <= NPU_OFFSET_MAX;
}
// Offset added to every streamed weight byte: weight + offset must stay
// within +-255 (npu_mac_pair in npu_fc.v relies on it).
static inline bool npu_weight_offset_ok(int32_t offset) {
  return offset >= -127 && offset <= 128;
}

// sum_{k<n} (a[k] + a_offset) * b[k], 1 <= n <= NPU_MAX_N.
// reuse_a: a[] (same pointer, same n) is still in the NPU from the previous
// call, so only b[] is read from memory.
// NPU_HAS_DOT 0: the NPU has no dot-product engine any more (its DSP48E1s
// went to the matrix engine); the few callers left get a plain loop.
#ifndef NPU_HAS_DOT
#define NPU_HAS_DOT (NPU_REV < 4)
#endif
static inline int32_t npu_dot(const int8_t* a, const int8_t* b,
                              int32_t a_offset, uint32_t n, bool reuse_a) {
#if !NPU_HAS_DOT
  (void)reuse_a;
  int32_t acc = 0;
  for (uint32_t k = 0; k < n; ++k) acc += ((int32_t)a[k] + a_offset) * b[k];
  return acc;
#endif
  cfu_op3(0, a, b);
  if (reuse_a) {
    return (int32_t)cfu_op4(1, n, a_offset);
  }
  return (int32_t)cfu_op4(0, n, a_offset);
}

// The NPU is about to WRITE [ptr, ptr+bytes) directly in DDR. Any copy of
// those lines in the D-cache must go, or it would hide the new data (clean
// copy) or overwrite it later (dirty copy). The first and last line can be
// shared with a neighbouring tensor, so those are written back first.
static inline void npu_prepare_output(const void* ptr, size_t bytes) {
  if (bytes == 0) return;
#if NPU_HW_CACHE
  cfu_op1(1, ptr, bytes);
  return;
#endif
  const uintptr_t first = (uintptr_t)ptr & ~(uintptr_t)(NPU_CACHE_LINE - 1);
  const uintptr_t last =
      ((uintptr_t)ptr + bytes - 1) & ~(uintptr_t)(NPU_CACHE_LINE - 1);
  cbo_clean((const void*)first);
  cbo_clean((const void*)last);
  for (uintptr_t a = first; a <= last; a += NPU_CACHE_LINE) {
    cbo_invalidate((const void*)a);
  }
}

// ---------------------------------------------------------------------------
// Lossless 4-lane Canonical Huffman FC weight slice registry (rev 17)
// ---------------------------------------------------------------------------
struct NpuWcompSlot {
  const int8_t* raw_ptr;
  uint32_t raw_bytes;
  const uint32_t* comp_ptr;
  uint32_t comp_beats;
};
enum { NPU_WCOMP_SLOTS = 256 };  // power of 2

inline NpuWcompSlot* npu_wcomp_slots(void) {
  static NpuWcompSlot slots[NPU_WCOMP_SLOTS] = {};
  return slots;
}
inline bool* npu_wcomp_enabled(void) {
  static bool en = false;
  return &en;
}
static inline uint32_t npu_wcomp_hash(const int8_t* p, uint32_t bytes) {
  uintptr_t u = (uintptr_t)p;
  uint32_t h = (uint32_t)((u >> 4) ^ (u >> 13) ^ (u >> 21)) ^ (bytes >> 2);
  return (h * 2654435761u) & (NPU_WCOMP_SLOTS - 1);
}
static inline void npu_wcomp_reset(void) {
  NpuWcompSlot* s = npu_wcomp_slots();
  for (int i = 0; i < NPU_WCOMP_SLOTS; ++i) s[i].raw_ptr = nullptr;
  *npu_wcomp_enabled() = false;
}
static inline bool npu_wcomp_add(const int8_t* raw_ptr, uint32_t raw_bytes,
                                 const uint32_t* comp_ptr,
                                 uint32_t comp_beats) {
  NpuWcompSlot* s = npu_wcomp_slots();
  uint32_t idx = npu_wcomp_hash(raw_ptr, raw_bytes);
  for (int step = 0; step < NPU_WCOMP_SLOTS; ++step) {
    NpuWcompSlot& e = s[(idx + (uint32_t)step) & (NPU_WCOMP_SLOTS - 1)];
    if (e.raw_ptr == nullptr ||
        (e.raw_ptr == raw_ptr && e.raw_bytes == raw_bytes)) {
      e.raw_ptr = raw_ptr;
      e.raw_bytes = raw_bytes;
      e.comp_ptr = comp_ptr;
      e.comp_beats = comp_beats;
      return true;
    }
  }
  return false;
}
static inline bool npu_wcomp_lookup(const int8_t* raw_ptr, uint32_t raw_bytes,
                                    const void** w_ptr, uint32_t* w_beats) {
#if NPU_REV >= 17
  if (*npu_wcomp_enabled()) {
    const NpuWcompSlot* s = npu_wcomp_slots();
    uint32_t idx = npu_wcomp_hash(raw_ptr, raw_bytes);
    for (int step = 0; step < NPU_WCOMP_SLOTS; ++step) {
      const NpuWcompSlot& e = s[(idx + (uint32_t)step) & (NPU_WCOMP_SLOTS - 1)];
      if (e.raw_ptr == nullptr) break;
      if (e.raw_ptr == raw_ptr && e.raw_bytes == raw_bytes) {
        *w_ptr = e.comp_ptr;
        *w_beats = e.comp_beats;
        return true;
      }
    }
  }
#endif
  *w_ptr = raw_ptr;
  *w_beats = raw_bytes / 4u;
  return false;
}

// ---------------------------------------------------------------------------
// Transposed d-major FFN2 weight registry for outer-product skipping (rev 18)
// ---------------------------------------------------------------------------
struct NpuOuterSlot {
  const int8_t* raw_ptr;
  int out_depth;
  int accum_depth;
  const int8_t* wt_ptr;
};
enum { NPU_OUTER_SLOTS = 32 };

inline NpuOuterSlot* npu_outer_slots(void) {
  static NpuOuterSlot slots[NPU_OUTER_SLOTS] = {};
  return slots;
}
static inline void npu_outer_reset(void) {
  NpuOuterSlot* s = npu_outer_slots();
  for (int i = 0; i < NPU_OUTER_SLOTS; ++i) s[i].raw_ptr = nullptr;
}
static inline bool npu_outer_add(const int8_t* raw_ptr, int out_depth,
                                 int accum_depth, const int8_t* wt_ptr) {
  NpuOuterSlot* s = npu_outer_slots();
  for (int i = 0; i < NPU_OUTER_SLOTS; ++i) {
    if (s[i].raw_ptr == nullptr ||
        (s[i].raw_ptr == raw_ptr && s[i].out_depth == out_depth &&
         s[i].accum_depth == accum_depth)) {
      s[i].raw_ptr = raw_ptr;
      s[i].out_depth = out_depth;
      s[i].accum_depth = accum_depth;
      s[i].wt_ptr = wt_ptr;
      return true;
    }
  }
  return false;
}
static inline const int8_t* npu_outer_lookup(const int8_t* raw_ptr,
                                             int out_depth, int accum_depth) {
#if NPU_REV >= 18
  const NpuOuterSlot* s = npu_outer_slots();
  for (int i = 0; i < NPU_OUTER_SLOTS; ++i) {
    if (s[i].raw_ptr == nullptr) break;
    if (s[i].raw_ptr == raw_ptr && s[i].out_depth == out_depth &&
        s[i].accum_depth == accum_depth) {
      return s[i].wt_ptr;
    }
  }
#else
  (void)raw_ptr, (void)out_depth, (void)accum_depth;
#endif
  return nullptr;
}
// rev 23: the NPU computes 128 output channels at a time and reads neighbouring
// active channels in one burst. The weights are stored accordingly, one tile of
// 128 outputs after the other, every channel d with 128 bytes in each tile:
//   w[oc][d] at (oc / 128) * accum * 128 + d * 128 + oc % 128
enum { NPU_OUTER_TILE = 128 };
static inline size_t npu_outer_offset(int oc, int d, int accum) {
  return ((size_t)(oc / NPU_OUTER_TILE) * accum + d) * NPU_OUTER_TILE +
         oc % NPU_OUTER_TILE;
}
static inline size_t npu_outer_bytes(int out_depth, int accum) {
  return (size_t)((out_depth + NPU_OUTER_TILE - 1) / NPU_OUTER_TILE) *
         NPU_OUTER_TILE * accum;
}
static inline uint32_t npu_read_act_info(void) {
  return cfu_op7(1, 127, 0);
}

// Builds a complete max-11-bit Canonical Huffman codebook (Kraft sum == 2048)
// from a 256-entry byte histogram:
//   hw_words[0..63] : 256-byte sym_lut packed 4 bytes/word (little-endian)
//   hw_words[64..74]: {8'd0, sym_bias[k], 4'd0, first_code[k][11:0]} for k=1..11
//   pack_lut[s]     : (code_bits << 4) | code_len  for s = 0..255
static inline void npu_wcomp_build_codebook(const uint32_t hist[256],
                                            uint32_t hw_words[75],
                                            uint16_t pack_lut[256]) {
  uint64_t freq[511];
  int16_t parent[511];
  uint8_t active[511];
  for (int i = 0; i < 256; ++i) {
    freq[i] = hist[i] != 0u ? (uint64_t)hist[i] : 1ull;
    parent[i] = -1;
    active[i] = 1;
  }
  int n_nodes = 256;
  for (int step = 0; step < 255; ++step) {
    int m1 = -1, m2 = -1;
    for (int i = 0; i < n_nodes; ++i) {
      if (!active[i]) continue;
      if (m1 < 0 || freq[i] < freq[m1]) {
        m2 = m1;
        m1 = i;
      } else if (m2 < 0 || freq[i] < freq[m2]) {
        m2 = i;
      }
    }
    active[m1] = 0;
    active[m2] = 0;
    parent[m1] = (int16_t)n_nodes;
    parent[m2] = (int16_t)n_nodes;
    freq[n_nodes] = freq[m1] + freq[m2];
    parent[n_nodes] = -1;
    active[n_nodes] = 1;
    ++n_nodes;
  }
  uint8_t lens[256];
  uint32_t kraft = 0;
  for (int s = 0; s < 256; ++s) {
    int d = 0, cur = s;
    while (parent[cur] >= 0) {
      ++d;
      cur = parent[cur];
    }
    if (d < 1) d = 1;
    if (d > 11) d = 11;
    lens[s] = (uint8_t)d;
    kraft += 1u << (11 - d);
  }
  // Order symbols by (freq[s] ascending, lens[s] descending) for Kraft repair.
  uint8_t ord[256];
  for (int i = 0; i < 256; ++i) ord[i] = (uint8_t)i;
  for (int i = 1; i < 256; ++i) {
    uint8_t key = ord[i];
    int j = i - 1;
    while (j >= 0 && (freq[ord[j]] > freq[key] ||
                      (freq[ord[j]] == freq[key] && lens[ord[j]] < lens[key]))) {
      ord[j + 1] = ord[j];
      --j;
    }
    ord[j + 1] = key;
  }
  while (kraft > 2048u) {
    for (int i = 0; i < 256; ++i) {
      uint8_t s = ord[i];
      if (lens[s] < 11) {
        uint8_t l = lens[s];
        kraft -= (1u << (11 - l)) - (1u << (10 - l));
        lens[s] = l + 1;
        if (kraft <= 2048u) break;
      }
    }
  }
  while (kraft < 2048u) {
    bool changed = false;
    for (int i = 255; i >= 0; --i) {
      uint8_t s = ord[i];
      uint8_t l = lens[s];
      if (l > 1) {
        uint32_t need = (1u << (12 - l)) - (1u << (11 - l));
        if (kraft + need <= 2048u) {
          lens[s] = l - 1;
          kraft += need;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }

  // Canonical symbol table sorted by (lens[s], s).
  uint8_t sym_lut[256];
  uint32_t counts[12] = {};
  for (int s = 0; s < 256; ++s) ++counts[lens[s]];
  uint32_t offsets[12] = {};
  uint32_t pos = 0;
  for (int k = 1; k <= 11; ++k) {
    offsets[k] = pos;
    pos += counts[k];
  }
  uint32_t cur_off[12];
  for (int k = 1; k <= 11; ++k) cur_off[k] = offsets[k];
  for (int s = 0; s < 256; ++s) {
    sym_lut[cur_off[lens[s]]++] = (uint8_t)s;
  }
  for (int i = 0; i < 64; ++i) {
    hw_words[i] = (uint32_t)sym_lut[4 * i] |
                  ((uint32_t)sym_lut[4 * i + 1] << 8) |
                  ((uint32_t)sym_lut[4 * i + 2] << 16) |
                  ((uint32_t)sym_lut[4 * i + 3] << 24);
  }
  uint32_t first_code[12] = {};
  uint32_t code = 0;
  for (int k = 1; k <= 11; ++k) {
    first_code[k] = code;
    uint32_t bias_k = (offsets[k] - (code >> (11 - k))) & 0xFFu;
    hw_words[63 + k] = (code & 0xFFFu) | (bias_k << 16);
    code += counts[k] << (11 - k);
  }
  for (uint32_t idx = 0; idx < 256; ++idx) {
    uint8_t s = sym_lut[idx];
    uint8_t k = lens[s];
    uint32_t c = (first_code[k] >> (11 - k)) + (idx - offsets[k]);
    pack_lut[s] = (uint16_t)((c << 4) | k);
  }
}

// Single-pass 32-bit MSB-first 4-lane streaming encoder matching npu_fc.v's
// exact 2-word-prefill (credit = 64) request FIFO schedule. Returns the number
// of 32-bit words written to `dst`, or 0 if `dst_cap_words` is insufficient.
static __attribute__((noinline, unused)) uint32_t npu_wcomp_encode_slice(
    const int8_t* raw, uint32_t raw_bytes, const uint16_t pack_lut[256],
    uint32_t* dst, uint32_t dst_cap_words) {
  if (raw_bytes < 4 || (raw_bytes & 3u) != 0 || ((uintptr_t)raw & 3u) != 0) {
    return 0;
  }
  const uint32_t n_tup = raw_bytes >> 2;
  const uint32_t* src = (const uint32_t*)raw;
  if (n_tup == 1u) {
    if (dst_cap_words < 8u) return 0;
    const uint32_t w4 = src[0];
    for (int L = 0; L < 4; ++L) {
      const uint32_t e = pack_lut[(w4 >> (8 * L)) & 0xFFu];
      dst[L] = (e >> 4) << (32 - (int)(e & 15u));
      dst[4 + L] = 0u;
    }
    return 8u;
  }
  if (dst_cap_words < 12u) return 0;

  // Direct destination-slot scheduling: each lane starts with 3 pre-assigned
  // word slots (2 prefill words + 1 requested at t = 0) and claims `r_tl++`
  // each time a 32-bit word fills up during t = 1 .. n_tup - 2.
  uint32_t s[12] = {0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11};
  uint32_t r_tl = 12u;
  const uint32_t w0 = src[0];
  const uint32_t i0 = pack_lut[w0 & 0xFFu], i1 = pack_lut[(w0 >> 8) & 0xFFu],
                 i2 = pack_lut[(w0 >> 16) & 0xFFu], i3 = pack_lut[w0 >> 24];
  int fb0 = 32 - (int)(i0 & 15u), fb1 = 32 - (int)(i1 & 15u),
      fb2 = 32 - (int)(i2 & 15u), fb3 = 32 - (int)(i3 & 15u);
  uint32_t acc0 = (i0 >> 4) << fb0, acc1 = (i1 >> 4) << fb1,
           acc2 = (i2 >> 4) << fb2, acc3 = (i3 >> 4) << fb3;

#define NPU_WC_FPACK(BASE, ACC, FB, E)                           \
  do {                                                           \
    int _k = (int)((E) & 15u);                                   \
    uint32_t _c = (uint32_t)((E) >> 4);                          \
    if (__builtin_expect(_k < (FB), 1)) {                        \
      (FB) -= _k;                                                \
      (ACC) |= _c << (FB);                                       \
    } else {                                                     \
      if (__builtin_expect(r_tl >= dst_cap_words, 0)) return 0;  \
      int _rem = _k - (FB);                                      \
      dst[s[BASE]] = (ACC) | (_c >> _rem);                       \
      s[BASE] = s[(BASE) + 1];                                   \
      s[(BASE) + 1] = s[(BASE) + 2];                             \
      s[(BASE) + 2] = r_tl++;                                    \
      (FB) = 32 - _rem;                                          \
      (ACC) = _rem ? (_c << (FB)) : 0u;                          \
    }                                                            \
  } while (0)

  const uint32_t n_mid = n_tup - 1u;
  for (uint32_t t = 1u; t < n_mid; ++t) {
    const uint32_t w4 = src[t];
    NPU_WC_FPACK(0, acc0, fb0, pack_lut[w4 & 0xFFu]);
    NPU_WC_FPACK(3, acc1, fb1, pack_lut[(w4 >> 8) & 0xFFu]);
    NPU_WC_FPACK(6, acc2, fb2, pack_lut[(w4 >> 16) & 0xFFu]);
    NPU_WC_FPACK(9, acc3, fb3, pack_lut[w4 >> 24]);
  }
#undef NPU_WC_FPACK

  const uint32_t wl = src[n_mid];
  const uint32_t el[4] = {pack_lut[wl & 0xFFu], pack_lut[(wl >> 8) & 0xFFu],
                          pack_lut[(wl >> 16) & 0xFFu], pack_lut[wl >> 24]};
  uint32_t acc[4] = {acc0, acc1, acc2, acc3};
  int fb[4] = {fb0, fb1, fb2, fb3};
  for (int L = 0; L < 4; ++L) {
    const int b = 3 * L;
    const int k = (int)(el[L] & 15u);
    const uint32_t c = el[L] >> 4;
    if (k < fb[L]) {
      fb[L] -= k;
      acc[L] |= c << fb[L];
    } else {
      const int rem = k - fb[L];
      dst[s[b]] = acc[L] | (c >> rem);
      s[b] = s[b + 1];
      s[b + 1] = s[b + 2];
      s[b + 2] = ~0u;
      fb[L] = 32 - rem;
      acc[L] = rem ? (c << fb[L]) : 0u;
    }
    int p = 0;
    if (fb[L] < 32) dst[s[b + p++]] = acc[L];
    for (; p < 3; ++p) {
      if (s[b + p] != ~0u) dst[s[b + p]] = 0u;
    }
  }
  return r_tl;
}

// One int8 FULLY_CONNECTED, in the terms of the TFLM reference kernel:
//   output[r][c] = clamp(MultiplyByQuantizedMultiplier(
//       bias[c] + sum_d filter[c][d] * (input[r][d] + input_offset),
//       output_multiplier, output_shift) + output_offset)
struct NpuFcJob {
  const int8_t* input;     // rows x accum_depth
  const int8_t* filter;    // out_depth x accum_depth
  const int32_t* bias;     // out_depth, or nullptr
  int8_t* output;          // rows x out_depth
  int rows;
  int accum_depth;
  int out_depth;
  int32_t input_offset;
  int32_t output_multiplier;
  int output_shift;        // TFLM convention: <= 0 is a right shift
  int32_t output_offset;
  int32_t activation_min;
  int32_t activation_max;
  // rev 8: every input row is the same; `input` holds only the first
  // (accum_depth bytes), which the NPU puts into every lane (FLAGS.x_bcast).
  // Only npu_fc_run() and npu_fc_run_resadd() take such a job.
  bool x_broadcast = false;
  // rev 18: X store holds compacted active channels from npu_fc_run_to_x().
  bool x_compacted = false;
  // compact_x: more active channels than this in the first block of 512 means
  // that the whole layer will not fit (> 1536) and is computed densely at once.
  // 368: the channels are numbered as in the model, the block is a sample.
  uint32_t dense_at = 368u;
};

// Bytes of x the NPU reads from memory, and the FLAGS bit that goes with it.
static inline size_t npu_fc_x_bytes(const NpuFcJob& j) {
  return (size_t)(j.x_broadcast ? 1 : j.rows) * (size_t)j.accum_depth;
}
static inline uint32_t npu_fc_x_flags(const NpuFcJob& j) {
  return j.x_broadcast ? NPU_FLAG_X_BCAST : 0u;
}

// Can npu_fc.v do this job exactly? (Otherwise use the dot-product path.)
static inline bool npu_fc_supported(const NpuFcJob& j) {
  return j.rows >= 1 && j.rows <= NPU_FC_MAX_ROWS && j.accum_depth >= 4 &&
         j.accum_depth <= NPU_FC_MAX_ACCUM && (j.accum_depth & 3) == 0 &&
         j.out_depth >= 4 && (j.out_depth & 3) == 0 &&
         (((uintptr_t)j.input | (uintptr_t)j.filter | (uintptr_t)j.bias |
           (uintptr_t)j.output) & 3u) == 0 &&
         npu_offset_ok(j.input_offset) && j.output_multiplier >= 0 &&
         j.output_shift <= 0 && j.output_shift >= -31 &&
         j.output_offset >= -256 && j.output_offset <= 255 &&
         j.activation_min >= -128 && j.activation_max <= 127 &&
         j.activation_min <= j.activation_max;
}

// Runs the job on the matrix engine, including the cache handling on both
// sides. The output is in DDR (not in the cache) when this returns.
// keep_y: the result stays in the NPU's Y store and is not written at all
// (out_depth <= NPU_FC_MAX_OUTC: one block); an element-wise job reads it
// there (NpuEwJob.store_operand) or npu_ystore_flush() writes it out.
// x_in_store: x is already in the X store, put there by npu_fc_run_to_x()
// (rows x accum_depth, from word x_base); j.input is not read.
static inline void npu_fc_run(const NpuFcJob& j, bool keep_y = false,
                              bool x_in_store = false, int x_base = 0) {
  const int32_t* bias =
      j.bias != nullptr ? j.bias : (NPU_REV >= 24 ? nullptr : npu_zero_bias());
  if (!x_in_store) npu_clean_range(j.input, npu_fc_x_bytes(j));
  if (j.bias == nullptr && bias != nullptr) {
    npu_clean_range(bias, sizeof(int32_t) * NPU_FC_MAX_OUTC);
  }
  if (!keep_y) npu_prepare_output(j.output, (size_t)j.rows * j.out_depth);

  const uint32_t base_flags =
      (keep_y ? NPU_FLAG_KEEP_Y : 0u) | npu_fc_x_flags(j);
  uint32_t cur_flags = base_flags;
  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_FC);
  cfu_op5(0, NPU_FC_FLAGS, cur_flags);
  cfu_op5(0, NPU_FC_W_OFF, 0);
  cfu_op5(0, NPU_FC_X_SKIP, 0);
  cfu_op5(0, NPU_FC_X_PTR, j.input);
  cfu_op5(0, NPU_FC_ROWS, j.rows);
  cfu_op5(0, NPU_FC_ACCUM, j.accum_depth);
  cfu_op5(0, NPU_FC_YSTRIDE, j.out_depth);
  cfu_op5(0, NPU_FC_IN_OFF, j.input_offset);
  cfu_op5(0, NPU_FC_MULT, j.output_multiplier);
  cfu_op5(0, NPU_FC_RSHIFT, -j.output_shift);
  cfu_op5(0, NPU_FC_OUT_OFF, j.output_offset);
  cfu_op5(0, NPU_FC_ACT_MIN, j.activation_min);
  cfu_op5(0, NPU_FC_ACT_MAX, j.activation_max);
  cfu_op5(0, NPU_FC_X_BEATS, (uint32_t)npu_fc_x_bytes(j) / 4u);

  // At most NPU_FC_MAX_OUTC output channels per START; x is read once.
  for (int c0 = 0; c0 < j.out_depth; c0 += NPU_FC_MAX_OUTC) {
    const int outc = j.out_depth - c0 < NPU_FC_MAX_OUTC ? j.out_depth - c0
                                                        : NPU_FC_MAX_OUTC;
    const int8_t* raw_w = j.filter + (size_t)c0 * j.accum_depth;
    const int8_t* wt =
        (x_in_store && j.x_compacted && j.out_depth <= NPU_FC_MAX_OUTC)
            ? npu_outer_lookup(j.filter, j.out_depth, j.accum_depth)
            : nullptr;
    const void* w_ptr = nullptr;
    uint32_t w_beats = 0;
    uint32_t want_flags = base_flags;
    if (wt != nullptr) {
      w_ptr = wt;
      w_beats = (uint32_t)(outc * j.accum_depth) / 4u;
      want_flags |= NPU_FLAG_OUTER;
    } else {
      const bool wc = npu_wcomp_lookup(
          raw_w, (uint32_t)(outc * j.accum_depth), &w_ptr, &w_beats);
      if (wc) want_flags |= NPU_FLAG_WCOMP;
    }
    if (want_flags != cur_flags) {
      cfu_op5(0, NPU_FC_FLAGS, want_flags);
      cur_flags = want_flags;
    }
    cfu_op5(0, NPU_FC_W_PTR, w_ptr);
    cfu_op5(0, NPU_FC_B_PTR,
            bias != nullptr ? (bias + (j.bias != nullptr ? c0 : 0)) : nullptr);
    cfu_op5(0, NPU_FC_Y_PTR, j.output + c0);
    cfu_op5(0, NPU_FC_OUTC, outc);
    cfu_op5(0, NPU_FC_W_BEATS, w_beats);
    if (c0 == 0 && x_base != 0) cfu_op5(0, NPU_FC_X_BASE, (uint32_t)x_base);
    npu_go((c0 == 0 && !x_in_store) ? 1 : 0);
  }
  if (cur_flags != 0u) cfu_op5(0, NPU_FC_FLAGS, 0);
  if (x_base != 0) cfu_op5(0, NPU_FC_X_BASE, 0);
  *npu_last_fc_output() = keep_y ? nullptr : j.output;
}

// Word of the X store where npu_lntail_run(..., to_x) leaves its output
// (block 3 of every lane): there it is also the x of npu_fc_run_to_x() for a
// four-block output, whose first three blocks go to words 0..383.
#define NPU_LN_X_BLOCK 3
#define NPU_LN_X_BASE (NPU_LN_X_BLOCK * (NPU_FC_MAX_OUTC / 4))

// The output of this layer is the x of the next one and goes nowhere else:
// leave it in the X store (npu_fc.v, to_x), rows x out_depth from word 0,
// for npu_fc_run(..., x_in_store = true). Nothing is written to memory.
// This layer's own x is loaded where the last block of the output will go;
// the earlier blocks go straight into the store, the last one waits in the
// Y store until x is no longer needed and is then copied (OP_YTOX).
static inline bool npu_fc_to_x_supported(const NpuFcJob& j) {
  return NPU_REV >= 5 && j.accum_depth <= NPU_FC_MAX_OUTC &&
         j.out_depth <= NPU_FC_MAX_ACCUM;
}
// x_in_store: x is already where this layer loads it, at word
// npu_fc_to_x_base(j) (npu_lntail_run with to_x put it there).
static inline int npu_fc_to_x_base(const NpuFcJob& j) {
  return ((j.out_depth + NPU_FC_MAX_OUTC - 1) / NPU_FC_MAX_OUTC - 1) *
         (NPU_FC_MAX_OUTC / 4);
}
static inline bool npu_fc_run_to_x(const NpuFcJob& j, bool x_in_store = false,
                                   bool compact_x = false,
                                   int8_t zero_val = -128) {
  if (NPU_REV < 18 || ((j.out_depth + NPU_FC_MAX_OUTC - 1) / NPU_FC_MAX_OUTC) < 4) {
    compact_x = false;
  }
  const int32_t* bias =
      j.bias != nullptr ? j.bias : (NPU_REV >= 24 ? nullptr : npu_zero_bias());
  const int blocks = (j.out_depth + NPU_FC_MAX_OUTC - 1) / NPU_FC_MAX_OUTC;
  if (!x_in_store) npu_clean_range(j.input, (size_t)j.rows * j.accum_depth);
  if (j.bias == nullptr && bias != nullptr) {
    npu_clean_range(bias, sizeof(int32_t) * NPU_FC_MAX_OUTC);
  }
  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_FC);
  cfu_op5(0, NPU_FC_W_OFF, 0);
  cfu_op5(0, NPU_FC_X_SKIP, 0);
  cfu_op5(0, NPU_FC_X_PTR, j.input);
  cfu_op5(0, NPU_FC_ROWS, j.rows);
  cfu_op5(0, NPU_FC_ACCUM, j.accum_depth);
  cfu_op5(0, NPU_FC_YSTRIDE, j.out_depth);
  cfu_op5(0, NPU_FC_IN_OFF, j.input_offset);
  cfu_op5(0, NPU_FC_MULT, j.output_multiplier);
  cfu_op5(0, NPU_FC_RSHIFT, -j.output_shift);
  cfu_op5(0, NPU_FC_OUT_OFF, j.output_offset);
  cfu_op5(0, NPU_FC_ACT_MIN, j.activation_min);
  cfu_op5(0, NPU_FC_ACT_MAX, j.activation_max);
  cfu_op5(0, NPU_FC_X_BEATS, (uint32_t)(j.rows * j.accum_depth) / 4u);
  cfu_op5(0, NPU_FC_X_BASE, (uint32_t)(blocks - 1) * (NPU_FC_MAX_OUTC / 4));
  if (compact_x) {
    cfu_op5(0, NPU_FC_X_ZERO, (uint32_t)(uint8_t)zero_val);
  }
  int last_outc = 0;
  for (int b = 0; b < blocks; ++b) {
    const int c0 = b * NPU_FC_MAX_OUTC;
    const int outc = j.out_depth - c0 < NPU_FC_MAX_OUTC ? j.out_depth - c0
                                                        : NPU_FC_MAX_OUTC;
    const int8_t* raw_w = j.filter + (size_t)c0 * j.accum_depth;
    const void* w_ptr = nullptr;
    uint32_t w_beats = 0;
    const bool wc = npu_wcomp_lookup(
        raw_w, (uint32_t)(outc * j.accum_depth), &w_ptr, &w_beats);
    uint32_t fl = (wc ? NPU_FLAG_WCOMP : 0u);
    if (compact_x) {
      fl |= NPU_FLAG_TO_X | NPU_FLAG_OUTER | (b == 0 ? NPU_FLAG_ACT_RST : 0u);
    } else {
      fl |= (b + 1 < blocks ? NPU_FLAG_TO_X | NPU_FLAG_XBLK(b)
                            : NPU_FLAG_KEEP_Y);
    }
    cfu_op5(0, NPU_FC_FLAGS, fl);
    cfu_op5(0, NPU_FC_W_PTR, w_ptr);
    cfu_op5(0, NPU_FC_B_PTR,
            bias != nullptr ? (bias + (j.bias != nullptr ? c0 : 0)) : nullptr);
    cfu_op5(0, NPU_FC_Y_PTR, j.output + c0);   // (not written)
    cfu_op5(0, NPU_FC_OUTC, outc);
    cfu_op5(0, NPU_FC_W_BEATS, w_beats);
    npu_go(b == 0 && !x_in_store ? 1 : 0);
    last_outc = outc;
    if (compact_x && b == 0 &&
        npu_seq_decide(NPU_SEQ_DENSE, j.dense_at,
                       (npu_read_act_info() & 0xFFFu) > j.dense_at)) {
      // Block 0 is >71.9% active (projected >1472 channels): block 0's dense
      // result is already in the Y store, so copy it to X store block 0 and
      // run blocks 1..blocks-1 densely without re-running block 0.
      cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_YTOX);
      cfu_op5(0, NPU_FC_FLAGS, NPU_FLAG_XBLK(0));
      cfu_op5(0, NPU_FC_OUTC, outc);
      npu_go(0);
      cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_FC);
      compact_x = false;
    }
  }
  if (compact_x) {
    cfu_op5(0, NPU_FC_FLAGS, 0);
    cfu_op5(0, NPU_FC_X_BASE, 0);
    *npu_last_fc_output() = nullptr;
    const uint32_t info = npu_read_act_info();
    if (npu_seq_decide(NPU_SEQ_OVERFLOW, 0, (info & (1u << 12)) != 0u)) {
      // > 1536 active channels: X_in is still intact in block 3, re-run dense.
      return npu_fc_run_to_x(j, /*x_in_store=*/true, /*compact_x=*/false);
    }
    return true;
  }
  // the last block, from the Y store to its place (x is not needed any more)
  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_YTOX);
  cfu_op5(0, NPU_FC_FLAGS, NPU_FLAG_XBLK(blocks - 1));
  cfu_op5(0, NPU_FC_OUTC, last_outc);
  npu_go(0);
  cfu_op5(0, NPU_FC_FLAGS, 0);
  cfu_op5(0, NPU_FC_X_BASE, 0);
  *npu_last_fc_output() = nullptr;
  return false;
}

// Sums the NPU computes on the side (npu_fc.v): the sum of every output row
// of the last element-wise job, the sum of every output channel (over the
// rows) of the last FC job.
static inline void npu_read_rowsums(int rows, int32_t* sums) {
  for (int r = 0; r < rows; ++r) sums[r] = (int32_t)cfu_op7(1, r, 0);
}
static inline int32_t npu_read_colsum(int c) {
  return (int32_t)cfu_op7(1, (1u << 10) | (uint32_t)c, 0);
}
static inline void npu_read_colsums(int count, int32_t* sums) {
  for (int c = 0; c < count; ++c) {
    sums[c] = npu_read_colsum(c);
  }
}

// rev 16: out[c] = clamp(MultiplyByQuantizedMultiplier(
//   (colsum[c] + v_term) * p_term, mult, shift) + offset), for c < count,
// computed directly from the column sums still in the NPU.
static inline bool npu_csreq_supported(int count, int32_t p_term,
                                       int32_t v_term,
                                       int32_t output_multiplier,
                                       int output_shift, int32_t output_offset,
                                       int32_t activation_min,
                                       int32_t activation_max,
                                       const void* out) {
  return NPU_REV >= 16 && count >= 4 && count <= NPU_FC_MAX_OUTC &&
         (count & 3) == 0 && ((uintptr_t)out & 3u) == 0 && p_term >= -512 &&
         p_term <= 511 && v_term >= -524288 && v_term <= 524287 &&
         output_multiplier >= 0 && output_shift <= 0 && output_shift >= -31 &&
         output_offset >= -256 && output_offset <= 255 &&
         activation_min >= -128 && activation_max <= 127 &&
         activation_min <= activation_max;
}
static inline void npu_csreq_run(int count, int32_t p_term, int32_t v_term,
                                 int32_t output_multiplier, int output_shift,
                                 int32_t output_offset, int32_t activation_min,
                                 int32_t activation_max, int8_t* out) {
  npu_prepare_output(out, (size_t)count);
  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_CSREQ);
  cfu_op5(0, NPU_FC_FLAGS, 0);
  cfu_op5(0, NPU_FC_ROWS, 1);
  cfu_op5(0, NPU_FC_OUTC, count);
  cfu_op5(0, NPU_FC_YSTRIDE, count);
  cfu_op5(0, NPU_FC_Y_PTR, out);
  cfu_op5(0, NPU_FC_CS_VTERM, (uint32_t)v_term);
  cfu_op5(0, NPU_FC_CS_PTERM, (uint32_t)p_term);
  cfu_op5(0, NPU_FC_MULT, output_multiplier);
  cfu_op5(0, NPU_FC_RSHIFT, -output_shift);
  cfu_op5(0, NPU_FC_OUT_OFF, output_offset);
  cfu_op5(0, NPU_FC_ACT_MIN, activation_min);
  cfu_op5(0, NPU_FC_ACT_MAX, activation_max);
  npu_go(0);
}

// The same FULLY_CONNECTED, but only sums[c] = sum over the rows of
// output[r][c] is wanted: the output itself is not written anywhere.
// j.output is not used (npu_fc_supported() wants any aligned pointer).
static inline bool npu_fc_colsums_supported(const NpuFcJob& j) {
  return j.out_depth <= NPU_FC_MAX_OUTC;
}

// x_base >= 0: x is already in the X store from that word (not loaded).
static inline void npu_fc_run_colsums(const NpuFcJob& j, int32_t* sums,
                                      int x_base = -1, bool read_out = true) {
  const int32_t* bias =
      j.bias != nullptr ? j.bias : (NPU_REV >= 24 ? nullptr : npu_zero_bias());
  if (x_base < 0) npu_clean_range(j.input, (size_t)j.rows * j.accum_depth);
  if (j.bias == nullptr && bias != nullptr) {
    npu_clean_range(bias, sizeof(int32_t) * NPU_FC_MAX_OUTC);
  }
  const void* w_ptr = nullptr;
  uint32_t w_beats = 0;
  const bool wc = npu_wcomp_lookup(
      j.filter, (uint32_t)(j.out_depth * j.accum_depth), &w_ptr, &w_beats);
  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_FC);
  cfu_op5(0, NPU_FC_FLAGS, NPU_FLAG_KEEP_Y | (wc ? NPU_FLAG_WCOMP : 0u));
  cfu_op5(0, NPU_FC_W_OFF, 0);
  cfu_op5(0, NPU_FC_X_SKIP, 0);
  cfu_op5(0, NPU_FC_X_PTR, j.input);
  cfu_op5(0, NPU_FC_ROWS, j.rows);
  cfu_op5(0, NPU_FC_ACCUM, j.accum_depth);
  cfu_op5(0, NPU_FC_IN_OFF, j.input_offset);
  cfu_op5(0, NPU_FC_MULT, j.output_multiplier);
  cfu_op5(0, NPU_FC_RSHIFT, -j.output_shift);
  cfu_op5(0, NPU_FC_OUT_OFF, j.output_offset);
  cfu_op5(0, NPU_FC_ACT_MIN, j.activation_min);
  cfu_op5(0, NPU_FC_ACT_MAX, j.activation_max);
  cfu_op5(0, NPU_FC_X_BEATS, (uint32_t)(j.rows * j.accum_depth) / 4u);
  cfu_op5(0, NPU_FC_W_PTR, w_ptr);
  cfu_op5(0, NPU_FC_B_PTR, bias);
  cfu_op5(0, NPU_FC_OUTC, j.out_depth);
  cfu_op5(0, NPU_FC_W_BEATS, w_beats);
  if (x_base > 0) cfu_op5(0, NPU_FC_X_BASE, (uint32_t)x_base);
  npu_go(x_base < 0 ? 1 : 0);
  cfu_op5(0, NPU_FC_FLAGS, 0);
  if (x_base > 0) cfu_op5(0, NPU_FC_X_BASE, 0);
  if (read_out) npu_read_colsums(j.out_depth, sums);
}

// The column sums left by the last transposed npu_fc_run_split(): sum over the
// rows of channel c, for the V written to `vt`, as long as no other job than
// the attention's own has run since (`job`).
struct NpuAttnSums {
  const int8_t* vt;
  uint32_t job;
};
inline NpuAttnSums* npu_attn_sums(void) {
  static NpuAttnSums sums = {nullptr, 0};
  return &sums;
}

// The same FULLY_CONNECTED, with the output written head by head:
//   transposed == false:  dst[h][r][d] = output[r][h * depth + d]
//     what RESHAPE [rows, heads, depth] + TRANSPOSE (heads first) make of it
//   transposed == true:   dst[h][d][r] = output[r][h * depth + d]
//     the same with the last two dimensions swapped (FLAGS.flat)
// One START per head; x is read once.
static inline bool npu_fc_split_supported(const NpuFcJob& j, int heads,
                                          int depth, const int8_t* dst) {
  return heads >= 1 && depth >= 4 && (depth & 3) == 0 &&
         depth <= NPU_FC_MAX_OUTC && heads * depth == j.out_depth &&
         ((j.rows * depth) & 3) == 0 && ((uintptr_t)dst & 3u) == 0;
}

// x_base >= 0: x is already in the X store from that word (not loaded).
static inline void npu_fc_run_split(const NpuFcJob& j, int heads, int depth,
                                    int8_t* dst, bool transposed,
                                    int x_base = -1) {
  const int32_t* bias =
      j.bias != nullptr ? j.bias : (NPU_REV >= 24 ? nullptr : npu_zero_bias());
  if (x_base < 0) npu_clean_range(j.input, (size_t)j.rows * j.accum_depth);
  if (j.bias == nullptr && bias != nullptr) {
    npu_clean_range(bias, sizeof(int32_t) * NPU_FC_MAX_OUTC);
  }
  npu_prepare_output(dst, (size_t)j.rows * j.out_depth);

  // rev 22: all heads in one START, written while the weights stream in
  const bool one_start = NPU_REV >= 22 && j.out_depth <= NPU_FC_MAX_OUTC;
  const uint32_t base_flags = (transposed ? NPU_FLAG_FLAT : 0u) |
                              (one_start ? NPU_FLAG_WB_OVERLAP : 0u);
  uint32_t cur_flags = base_flags;
  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_FC);
  cfu_op5(0, NPU_FC_FLAGS, cur_flags);
  cfu_op5(0, NPU_FC_W_OFF, 0);
  cfu_op5(0, NPU_FC_X_SKIP, 0);
  cfu_op5(0, NPU_FC_X_PTR, j.input);
  cfu_op5(0, NPU_FC_ROWS, j.rows);
  cfu_op5(0, NPU_FC_ACCUM, j.accum_depth);
  cfu_op5(0, NPU_FC_YSTRIDE, depth);
  cfu_op5(0, NPU_FC_IN_OFF, j.input_offset);
  cfu_op5(0, NPU_FC_MULT, j.output_multiplier);
  cfu_op5(0, NPU_FC_RSHIFT, -j.output_shift);
  cfu_op5(0, NPU_FC_OUT_OFF, j.output_offset);
  cfu_op5(0, NPU_FC_ACT_MIN, j.activation_min);
  cfu_op5(0, NPU_FC_ACT_MAX, j.activation_max);
  cfu_op5(0, NPU_FC_X_BEATS, (uint32_t)(j.rows * j.accum_depth) / 4u);
  cfu_op5(0, NPU_FC_OUTC, depth);
  if (x_base > 0) cfu_op5(0, NPU_FC_X_BASE, (uint32_t)x_base);
  if ((transposed || one_start) && j.out_depth <= NPU_FC_MAX_OUTC) {
    const void* w_ptr = nullptr;
    uint32_t w_beats = 0;
    const bool wc = npu_wcomp_lookup(
        j.filter, (uint32_t)(j.out_depth * j.accum_depth), &w_ptr, &w_beats);
    const uint32_t want_flags = base_flags | (wc ? NPU_FLAG_WCOMP : 0u);
    if (want_flags != cur_flags) {
      cfu_op5(0, NPU_FC_FLAGS, want_flags);
      cur_flags = want_flags;
    }
    cfu_op5(0, NPU_FC_OUTC, j.out_depth);
    cfu_op5(0, NPU_FC_W_PTR, w_ptr);
    cfu_op5(0, NPU_FC_W_BEATS, w_beats);
    cfu_op5(0, NPU_FC_B_PTR, bias);
    cfu_op5(0, NPU_FC_Y_PTR, dst);
    npu_go(x_base < 0 ? 1 : 0);
    // rev 22: the column sums of all channels stay in the NPU through the
    // attention jobs that follow (npu_attn.h)
    npu_attn_sums()->vt = transposed ? dst : nullptr;
    npu_attn_sums()->job = *npu_job_counter();
  } else {
    for (int h = 0; h < heads; ++h) {
      const int8_t* raw_w = j.filter + (size_t)h * depth * j.accum_depth;
      const void* w_ptr = nullptr;
      uint32_t w_beats = 0;
      const bool wc = npu_wcomp_lookup(
          raw_w, (uint32_t)(depth * j.accum_depth), &w_ptr, &w_beats);
      const uint32_t want_flags = base_flags | (wc ? NPU_FLAG_WCOMP : 0u);
      if (want_flags != cur_flags) {
        cfu_op5(0, NPU_FC_FLAGS, want_flags);
        cur_flags = want_flags;
      }
      cfu_op5(0, NPU_FC_W_PTR, w_ptr);
      cfu_op5(0, NPU_FC_W_BEATS, w_beats);
      cfu_op5(0, NPU_FC_B_PTR,
              bias != nullptr ? (bias + (j.bias != nullptr ? h * depth : 0))
                              : nullptr);
      cfu_op5(0, NPU_FC_Y_PTR, dst + (size_t)h * j.rows * depth);
      npu_go(h == 0 && x_base < 0 ? 1 : 0);
    }
  }
  if (cur_flags != 0u) cfu_op5(0, NPU_FC_FLAGS, 0);
  if (x_base > 0) cfu_op5(0, NPU_FC_X_BASE, 0);
}

// ---------------------------------------------------------------------------
// BATCH_MATMUL (one matrix of the batch)
// ---------------------------------------------------------------------------
//   out[r][c] = clamp(MultiplyByQuantizedMultiplier(
//       sum_d (w[c][d] + w_offset) * (x[r][d] + x_offset),
//       output_multiplier, output_shift) + output_offset)
// x: rows x depth, any address. w: w_rows x depth, word aligned.
// out: rows x w_rows, row-major, any address.
struct NpuMatJob {
  const int8_t* x;
  int rows;
  const int8_t* w;
  int w_rows;
  int depth;
  int8_t* out;
  int32_t x_offset;
  int32_t w_offset;
  int32_t output_multiplier;
  int output_shift;
  int32_t output_offset;
  int32_t activation_min;
  int32_t activation_max;
};

// Rows are written 4 bytes at a time. When a row of the real output is not a
// whole number of aligned words, the NPU writes padded rows here and the CPU
// copies the useful part of each row.
#define NPU_MAT_SCRATCH_BYTES (NPU_FC_MAX_ROWS * NPU_FC_MAX_OUTC)
static inline int8_t* npu_mat_scratch(void) {
  static int8_t scratch[NPU_MAT_SCRATCH_BYTES] __attribute__((aligned(32)));
  return scratch;
}

static inline bool npu_mat_supported(const NpuMatJob& j) {
  const int padded = (j.w_rows + 3) & ~3;
  return j.rows >= 1 && j.rows <= NPU_FC_MAX_ROWS && j.depth >= 4 &&
         j.depth <= NPU_FC_MAX_ACCUM && j.w_rows >= 1 &&
         padded <= NPU_FC_MAX_OUTC && ((j.w_rows * j.depth) & 3) == 0 &&
         ((uintptr_t)j.w & 3u) == 0 && npu_offset_ok(j.x_offset) &&
         npu_weight_offset_ok(j.w_offset) && j.output_multiplier >= 0 &&
         j.output_shift <= 0 && j.output_shift >= -31 &&
         j.output_offset >= -256 && j.output_offset <= 255 &&
         j.activation_min >= -128 && j.activation_max <= 127 &&
         j.activation_min <= j.activation_max;
}

// The caller has already written x and w back to DDR (npu_clean_range).
static inline void npu_mat_run(const NpuMatJob& j) {
  const int padded = (j.w_rows + 3) & ~3;
  const bool direct = padded == j.w_rows && ((uintptr_t)j.out & 3u) == 0;
  int8_t* y = direct ? j.out : npu_mat_scratch();
  const uint32_t skip = (uint32_t)((uintptr_t)j.x & 3u);
  const int32_t* zeros = NPU_REV >= 24 ? nullptr : npu_zero_bias();

  if (zeros != nullptr) {
    npu_clean_range(zeros, sizeof(int32_t) * NPU_FC_MAX_OUTC);
  }
  npu_prepare_output(y, (size_t)j.rows * padded);

  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_FC);
  cfu_op5(0, NPU_FC_FLAGS, 0);
  cfu_op5(0, NPU_FC_X_PTR, (uintptr_t)j.x & ~(uintptr_t)3u);
  cfu_op5(0, NPU_FC_X_SKIP, skip);
  cfu_op5(0, NPU_FC_ROWS, j.rows);
  cfu_op5(0, NPU_FC_ACCUM, j.depth);
  cfu_op5(0, NPU_FC_X_BEATS, (skip + (uint32_t)(j.rows * j.depth) + 3u) / 4u);
  cfu_op5(0, NPU_FC_W_PTR, j.w);
  cfu_op5(0, NPU_FC_W_OFF, j.w_offset);
  cfu_op5(0, NPU_FC_W_BEATS, (uint32_t)(j.w_rows * j.depth) / 4u);
  cfu_op5(0, NPU_FC_B_PTR, zeros);
  cfu_op5(0, NPU_FC_OUTC, padded);
  cfu_op5(0, NPU_FC_Y_PTR, y);
  cfu_op5(0, NPU_FC_YSTRIDE, padded);
  cfu_op5(0, NPU_FC_IN_OFF, j.x_offset);
  cfu_op5(0, NPU_FC_MULT, j.output_multiplier);
  cfu_op5(0, NPU_FC_RSHIFT, -j.output_shift);
  cfu_op5(0, NPU_FC_OUT_OFF, j.output_offset);
  cfu_op5(0, NPU_FC_ACT_MIN, j.activation_min);
  cfu_op5(0, NPU_FC_ACT_MAX, j.activation_max);
  npu_go(1);

  if (!direct) {
    for (int r = 0; r < j.rows; ++r) {
      const int8_t* src = y + (size_t)r * padded;
      int8_t* dst = j.out + (size_t)r * j.w_rows;
      for (int c = 0; c < j.w_rows; ++c) dst[c] = src[c];
    }
  }
}

// ---------------------------------------------------------------------------
// Element-wise operations
// ---------------------------------------------------------------------------
static inline void npu_vec_write(uint32_t which, uint32_t index, uint32_t data) {
  cfu_op7(0, (which << 10) | index, data);
}

// Can the NPU read this address itself? Always on the board. In the host
// co-simulation only the static image is visible to the simulated NPU (not
// the stack or the heap), so those loads go through the CPU instead.
#ifdef HOST_COSIM
extern char __executable_start;
extern char _end;
static inline bool npu_can_read(const void* ptr, size_t bytes) {
  return (uintptr_t)ptr >= (uintptr_t)&__executable_start &&
         (uintptr_t)ptr + bytes <= (uintptr_t)&_end;
}
#else
static inline bool npu_can_read(const void*, size_t) { return true; }
#endif

// 1: the small memories are filled by the NPU straight from DDR (one burst)
// instead of one custom instruction per word.
#ifndef NPU_VEC_FROM_DDR
#define NPU_VEC_FROM_DDR (NPU_REV >= 4)
#endif

// Fills a small memory from `words` 32-bit words at ptr (word aligned).
static inline void npu_vec_load_words(uint32_t which, const void* ptr,
                                      int words) {
  if (NPU_VEC_FROM_DDR && ((uintptr_t)ptr & 3u) == 0 && words >= 1 &&
      npu_can_read(ptr, (size_t)words * 4)) {
    npu_clean_range(ptr, (size_t)words * 4);
    cfu_op6(1, (which << 12) | (uint32_t)words, ptr);
    return;
  }
  const uint32_t* w = (const uint32_t*)ptr;
  for (int i = 0; i < words; ++i) npu_vec_write(which, (uint32_t)i, w[i]);
}

// Packs `count` int8 values, four per word, into one of the small memories.
static inline void npu_vec_load_bytes(uint32_t which, const int8_t* values,
                                      int count) {
  // The bytes are already packed that way in memory. (Up to three bytes past
  // the end are read along; the memory only uses `count` of them.)
  if (NPU_VEC_FROM_DDR && ((uintptr_t)values & 3u) == 0 &&
      npu_can_read(values, (size_t)((count + 3) & ~3))) {
    npu_vec_load_words(which, values, (count + 3) / 4);
    return;
  }
  for (int i = 0; i < count; i += 4) {
    uint32_t word = 0;
    const int n = count - i < 4 ? count - i : 4;
    for (int k = 0; k < n; ++k) {
      word |= (uint32_t)(uint8_t)values[i + k] << (8 * k);
    }
    npu_vec_write(which, (uint32_t)i >> 2, word);
  }
}

// kind: 1 = full rows x cols tensor, 2 = one value per row, 3 = per column
// (the values of fastops::Kind).
struct NpuEwJob {
  int op;                  // NPU_OP_ADD / SUB / SQDIFF / MUL
  const int8_t* in1;
  int kind1;
  const int8_t* in2;
  int kind2;
  int8_t* out;             // rows x cols
  int rows;                // rows to compute
  int cols;
  const int32_t* table1;   // ADD/SUB/SQDIFF: 256 entries, index (uint8_t)x
  const int32_t* table2;
  int32_t mul_off1;        // MUL: (in1 + off1) * (in2 + off2)
  int32_t mul_off2;
  int32_t output_multiplier;
  int output_shift;        // <= 0
  int32_t output_offset;
  int32_t activation_min;
  int32_t activation_max;
  // Only the row sums are wanted (npu_read_rowsums): do not write `out`.
  bool sums_only = false;
  // 1 or 2: that operand (a full tensor) is already in the Y store, left
  // there by npu_fc_run(keep_y) with the same rows x cols layout; its
  // pointer is not used. 0: none.
  int store_operand = 0;
  // rev 12, with sums_only and store_operand, SQDIFF only: the store operand
  // is not overwritten, and the NPU writes it to `out` (its own tensor)
  // while it computes.
  bool store_writeback = false;
  // rev 14, with sums_only and store_operand, SQDIFF only: keep the store
  // operand untouched in the Y store and do not write it to DDR at all.
  bool store_keep = false;
  bool force_tbl = false;
  bool gather_tab3 = false;
};

static inline bool npu_ew_supported(const NpuEwJob& j) {
  if (!NPU_SQD_ENABLE && j.op == NPU_OP_SQDIFF) return false;
  if (!NPU_SUB_ENABLE && j.op == NPU_OP_SUB) return false;
  if (!NPU_ROWSUM_ENABLE && j.op == NPU_OP_ROWSUM) return false;
  if (!NPU_MUL_ENABLE && j.op == NPU_OP_MUL) return false;
  const bool full1 = j.kind1 == 1, full2 = j.kind2 == 1;
  if (j.kind1 < 1 || j.kind1 > 3 || j.kind2 < 1 || j.kind2 > 3) return false;
  if (!full1 && !full2 && j.kind1 == j.kind2) return false;  // row x row etc.
  if (full1 && !j.gather_tab3 && ((uintptr_t)j.in1 & 3u)) return false;
  if (full2 && !j.gather_tab3 && ((uintptr_t)j.in2 & 3u)) return false;
  return j.rows >= 1 && j.rows <= NPU_EW_MAX_ROWS && j.cols >= 4 &&
         j.cols <= NPU_EW_MAX_COLS && (j.cols & 3) == 0 &&
         ((uintptr_t)j.out & 3u) == 0 && j.output_multiplier >= 0 &&
         j.output_shift <= 0 && j.output_shift >= -31 &&
         j.output_offset >= -256 && j.output_offset <= 255 &&
         j.mul_off1 >= -256 && j.mul_off1 <= 255 && j.mul_off2 >= -256 &&
         j.mul_off2 <= 255 && j.activation_min >= -128 &&
         j.activation_max <= 127 && j.activation_min <= j.activation_max;
}

// FLAGS.wb_overlap (rev 6): output row r is written back while later rows
// are still being computed, so it must not land on input the stream has not
// read yet. Rows are written in order and only after the stream has passed
// them, so this holds when the output starts at or before the input (in place
// included) or does not overlap it.
#ifndef NPU_WB_OVERLAP
#define NPU_WB_OVERLAP (NPU_REV >= 6)
#endif
static inline bool npu_wb_overlap_ok(const void* out, const void* in,
                                     size_t bytes) {
  const uintptr_t o = (uintptr_t)out, i = (uintptr_t)in;
  return NPU_WB_OVERLAP && (o <= i || o >= i + bytes);
}

static inline void npu_ew_run(const NpuEwJob& j) {
  const size_t bytes = (size_t)j.rows * j.cols;
  const uint32_t beats = (uint32_t)bytes / 4u;
  const bool full1 = j.kind1 == 1, full2 = j.kind2 == 1;
  int sel[2];
  bool load_store = false;

  bool overlap = !j.sums_only && NPU_WB_OVERLAP;
  cfu_op5(0, NPU_FC_OP_MODE, j.op);
  cfu_op5(0, NPU_FC_X_SKIP, 0);
  cfu_op5(0, NPU_FC_ROWS, j.rows);
  cfu_op5(0, NPU_FC_OUTC, j.cols);
  cfu_op5(0, NPU_FC_YSTRIDE, j.cols);
  cfu_op5(0, NPU_FC_Y_PTR, j.out);
  cfu_op5(0, NPU_FC_MULT, j.output_multiplier);
  cfu_op5(0, NPU_FC_RSHIFT, -j.output_shift);
  cfu_op5(0, NPU_FC_OUT_OFF, j.output_offset);
  cfu_op5(0, NPU_FC_ACT_MIN, j.activation_min);
  cfu_op5(0, NPU_FC_ACT_MAX, j.activation_max);
  cfu_op5(0, NPU_FC_MUL_OFF1, j.mul_off1);
  cfu_op5(0, NPU_FC_MUL_OFF2, j.mul_off2);

  // Operands. Two full tensors: the first goes through the X store, the
  // second is streamed. One full tensor: it is streamed.
  const int8_t* in[2] = {j.in1, j.in2};
  const int kind[2] = {j.kind1, j.kind2};
  for (int i = 0; i < 2; ++i) {
    if (kind[i] == 1 && j.store_operand == i + 1) {
      sel[i] = NPU_SRC_STORE;              // read where it is, nothing to load
    } else if (kind[i] == 1) {
      if (j.gather_tab3) {
        sel[i] = NPU_SRC_STREAM;
        overlap = false;
      } else {
        npu_clean_range(in[i], bytes);
        if (i == 0 && full1 && full2 && j.store_operand == 0) {
          sel[i] = NPU_SRC_STORE;
          load_store = true;
          cfu_op5(0, NPU_FC_X_PTR, in[i]);
          cfu_op5(0, NPU_FC_X_BEATS, beats);
          cfu_op5(0, NPU_FC_ACCUM, j.cols);
        } else {
          sel[i] = NPU_SRC_STREAM;
          cfu_op5(0, NPU_FC_W_PTR, in[i]);
          cfu_op5(0, NPU_FC_W_BEATS, beats);
          overlap = overlap && npu_wb_overlap_ok(j.out, in[i], bytes);
        }
      }
    } else if (kind[i] == 2) {
      sel[i] = NPU_SRC_ROW;
      npu_vec_load_bytes(NPU_VEC_ROW, in[i], j.rows);
    } else {
      sel[i] = NPU_SRC_COL;
      npu_vec_load_bytes(NPU_VEC_COL, in[i], j.cols);
    }
  }
  cfu_op5(0, NPU_FC_SEL_A, sel[0]);
  cfu_op5(0, NPU_FC_SEL_B, sel[1]);

  // rev 9: the variance SQDIFF of a LayerNorm (row sums only, one operand
  // streamed, the other one value per row) takes two elements per cycle.
  // rev 12: the same with the tensor in the Y store (store_writeback).
  // rev 14: store_keep leaves the tensor in the Y store without writing DDR.
  const bool ykeep = NPU_REV >= 14 && j.store_keep && !j.store_writeback &&
                     j.sums_only && j.op == NPU_OP_SQDIFF &&
                     j.store_operand != 0;
  const bool ysrc = ((NPU_REV >= 12 && j.store_writeback) || ykeep) &&
                    j.sums_only && j.op == NPU_OP_SQDIFF &&
                    j.store_operand != 0;
  const bool two = NPU_REV >= 9 && j.op == NPU_OP_SQDIFF && j.sums_only &&
                   j.cols % 2 == 0 &&
                   ((sel[0] == NPU_SRC_STREAM && sel[1] == NPU_SRC_ROW) ||
                    (sel[0] == NPU_SRC_ROW && sel[1] == NPU_SRC_STREAM) ||
                    (ysrc && ((sel[0] == NPU_SRC_STORE && sel[1] == NPU_SRC_ROW) ||
                              (sel[0] == NPU_SRC_ROW && sel[1] == NPU_SRC_STORE))));
  // rev 13: worth it when a row has more elements than the table has entries
  const bool tbl = NPU_REV >= 13 && ysrc && two && (j.cols > 256 || j.force_tbl);
  const bool add4 = NPU_REV >= 24 && j.op == NPU_OP_ADD && (j.cols & 3) == 0 &&
                    sel[0] != NPU_SRC_ROW && sel[1] != NPU_SRC_ROW;
  if (add4 && (sel[0] == NPU_SRC_STORE || sel[1] == NPU_SRC_STORE)) {
    overlap = false;
  }
  const uint32_t add_flags =
      (add4 ? NPU_FLAG_TWO : 0u) |
      (j.gather_tab3 ? NPU_FLAG_EW_GATHER : 0u);
  const uint32_t flags =
      (ykeep ? (NPU_FLAG_YSRC | NPU_FLAG_KEEP_Y | (two ? NPU_FLAG_TWO : 0) |
                (tbl ? NPU_FLAG_TBL : 0))
       : ysrc ? (NPU_FLAG_YSRC | NPU_FLAG_WB_OVERLAP | (two ? NPU_FLAG_TWO : 0) |
                 (tbl ? NPU_FLAG_TBL : 0))
       : j.sums_only ? (NPU_FLAG_KEEP_Y | (two ? NPU_FLAG_TWO : 0))
       : overlap     ? NPU_FLAG_WB_OVERLAP : 0u) |
      add_flags;
  cfu_op5(0, NPU_FC_FLAGS, flags);

  if (j.op != NPU_OP_MUL) {
    if (NPU_REV >= 24 && j.table2 == j.table1 + 256 && NPU_VEC_FROM_DDR &&
        ((uintptr_t)j.table1 & 3u) == 0 &&
        npu_can_read(j.table1, 512 * sizeof(int32_t))) {
      npu_vec_load_words(NPU_VEC_TAB12, j.table1, 512);
    } else {
      npu_vec_load_words(NPU_VEC_TAB1, j.table1, 256);
      npu_vec_load_words(NPU_VEC_TAB2, j.table2, 256);
    }
  }

  if ((!j.sums_only || ysrc) && !ykeep) npu_prepare_output(j.out, bytes);
  npu_go(load_store ? 1 : 0);
  if (flags != 0u) cfu_op5(0, NPU_FC_FLAGS, 0);
}

// The job npu_ew_run() has just done, again on other data: only the addresses
// of the full operands and of the output change (everything else is still set
// in the NPU, the small memories included). The caller has dealt with the
// cache for all of it; not for a sums_only job.
static inline void npu_ew_rerun(const NpuEwJob& j) {
  const bool full1 = j.kind1 == 1, full2 = j.kind2 == 1;
  // (FLAGS is 0 after npu_ew_run: no overlap for the reruns, which are
  // single rows)
  if (full1 && full2 && j.store_operand == 0) {
    cfu_op5(0, NPU_FC_X_PTR, j.in1);
    cfu_op5(0, NPU_FC_W_PTR, j.in2);
  } else if (j.store_operand != 0) {
    cfu_op5(0, NPU_FC_W_PTR, j.store_operand == 1 ? j.in2 : j.in1);
  } else {
    cfu_op5(0, NPU_FC_W_PTR, full1 ? j.in1 : j.in2);
  }
  cfu_op5(0, NPU_FC_Y_PTR, j.out);
  npu_go(full1 && full2 && j.store_operand == 0 ? 1 : 0);
}

// ---------------------------------------------------------------------------
// Row copies (GATHER)
// ---------------------------------------------------------------------------
// The NPU has no copy operation, but an element-wise MUL by 64 requantized
// with multiplier 2^30 and a right shift of 5 is one: for every int8 x,
//   MultiplyByQuantizedMultiplier(64 x, 2^30, -5) = (64 x / 2) / 32 = x
// with nothing to round at either step. Copying through the NPU keeps the
// data out of the D-cache: a row the CPU copies costs a read miss and a
// write miss per cache line.
#define NPU_COPY_MAX_COLS NPU_EW_MAX_COLS
static inline const int32_t* npu_copy_tab12(void) {
  static int32_t tab12[512] __attribute__((aligned(32)));
  static bool inited = false;
  if (!inited) {
    for (int u = 0; u < 256; ++u) {
      tab12[u] = (int32_t)(int8_t)u * 64;
      tab12[256 + u] = 0;
    }
    npu_clean_range_force(tab12, sizeof(tab12));
    inited = true;
  }
  return tab12;
}
static inline void npu_copy_load_tabs(void) {
  const int32_t* tab12 = npu_copy_tab12();
  NpuPromiseScope promises;
  npu_promise_in_ddr(tab12);
  if (NPU_REV >= 24 && NPU_VEC_FROM_DDR &&
      npu_can_read(tab12, 512 * sizeof(int32_t))) {
    npu_vec_load_words(NPU_VEC_TAB12, tab12, 512);
  } else {
    npu_vec_load_words(NPU_VEC_TAB1, tab12, 256);
    npu_vec_load_words(NPU_VEC_TAB2, tab12 + 256, 256);
  }
}
static inline bool npu_copy_supported(int cols, const int8_t* dst) {
  return cols >= 4 && cols <= NPU_COPY_MAX_COLS && (cols & 3) == 0 &&
         ((uintptr_t)dst & 3u) == 0;
}
static inline bool npu_copy_source_ok(const int8_t* src) {
  return ((uintptr_t)src & 3u) == 0;
}
// Sets the NPU up for rows of `cols` bytes; all of them go to
// [dst, dst + total_bytes), which the NPU writes directly in DDR.
static inline void npu_copy_begin(int cols, int8_t* dst, size_t total_bytes) {
  const uint32_t flags = (NPU_REV >= 24 && (cols & 3) == 0) ? NPU_FLAG_TWO : 0u;
  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_ADD);
  cfu_op5(0, NPU_FC_FLAGS, flags);
  cfu_op5(0, NPU_FC_X_SKIP, 0);
  cfu_op5(0, NPU_FC_ROWS, 1);
  cfu_op5(0, NPU_FC_OUTC, cols);
  cfu_op5(0, NPU_FC_YSTRIDE, cols);
  cfu_op5(0, NPU_FC_MULT, 1u << 30);
  cfu_op5(0, NPU_FC_RSHIFT, 5);
  cfu_op5(0, NPU_FC_OUT_OFF, 0);
  cfu_op5(0, NPU_FC_ACT_MIN, -128);
  cfu_op5(0, NPU_FC_ACT_MAX, 127);
  cfu_op5(0, NPU_FC_W_BEATS, (uint32_t)cols / 4u);
  npu_copy_load_tabs();
  cfu_op5(0, NPU_FC_SEL_A, NPU_SRC_STREAM);
  cfu_op5(0, NPU_FC_SEL_B, NPU_SRC_STREAM);
  npu_prepare_output(dst, total_bytes);
}
// The rows x cols result npu_fc_run(keep_y) left in the Y store, written to
// dst (word aligned): the copy above with the store as its source.
static inline void npu_ystore_flush(int8_t* dst, int rows, int cols) {
  const bool add4 = NPU_REV >= 24 && (cols & 3) == 0;
  const uint32_t flags =
      add4 ? NPU_FLAG_TWO : (NPU_WB_OVERLAP ? NPU_FLAG_WB_OVERLAP : 0u);
  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_ADD);
  cfu_op5(0, NPU_FC_FLAGS, 0);
  cfu_op5(0, NPU_FC_X_SKIP, 0);
  cfu_op5(0, NPU_FC_ROWS, rows);
  cfu_op5(0, NPU_FC_OUTC, cols);
  cfu_op5(0, NPU_FC_YSTRIDE, cols);
  cfu_op5(0, NPU_FC_Y_PTR, dst);
  cfu_op5(0, NPU_FC_MULT, 1u << 30);
  cfu_op5(0, NPU_FC_RSHIFT, 5);
  cfu_op5(0, NPU_FC_OUT_OFF, 0);
  cfu_op5(0, NPU_FC_ACT_MIN, -128);
  cfu_op5(0, NPU_FC_ACT_MAX, 127);
  npu_copy_load_tabs();
  cfu_op5(0, NPU_FC_SEL_A, NPU_SRC_STORE);
  cfu_op5(0, NPU_FC_SEL_B, NPU_SRC_STORE);
  npu_prepare_output(dst, (size_t)rows * cols);
  if (flags != 0u) cfu_op5(0, NPU_FC_FLAGS, flags);
  npu_go(0);
  if (flags != 0u) cfu_op5(0, NPU_FC_FLAGS, 0);
}

// One row; src is word aligned and already in DDR (the CPU has not written
// it), dst is inside the range given to npu_copy_begin().
static inline void npu_copy_row(const int8_t* src, int8_t* dst) {
  cfu_op5(0, NPU_FC_W_PTR, src);
  cfu_op5(0, NPU_FC_Y_PTR, dst);
  npu_go(0);
}

// ---------------------------------------------------------------------------
// LayerNorm tail: five element-wise nodes in one pass (npu_fc.v, OP_LNTAIL)
// ---------------------------------------------------------------------------
//   s = MUL(r[row], gamma[col])       stage 1
//   a = MUL(x, s)                     stage 2
//   m = MUL(mean[row], s)             stage 3
//   d = SUB(beta[col], m)             stage 4
//   y = ADD(a, d)                     stage 5
// Each stage has the parameters of its own node. off_a / off_b are the
// offsets of the first / second operand as written above (MUL only).
enum { NPU_OP_LNTAIL = 8 };
enum { NPU_VEC_ROW2 = 7, NPU_VEC_COLW = 8, NPU_VEC_TAB3 = 9 };
enum { NPU_FC_L1 = 24, NPU_FC_L2 = 27, NPU_FC_L3 = 30, NPU_FC_L4 = 33 };

struct NpuStage {
  int32_t multiplier;
  int shift;             // <= 0
  int32_t output_offset;
  int32_t activation_min;
  int32_t activation_max;
  int32_t off_a;
  int32_t off_b;
};

struct NpuLnTailJob {
  const int8_t* x;             // rows x cols, word aligned
  int rows;
  int cols;
  const int8_t* r;             // one value per row
  const int8_t* mean;          // one value per row
  const int8_t* gamma;         // one value per column
  const int32_t* beta_scaled;  // per column: the SUB's first table at beta[c]
  const int32_t* sub_table2;   // 256 entries: the SUB's second table (for m)
  const int32_t* add_table_a;  // 256 entries: the ADD's table for a
  const int32_t* add_table_d;  // 256 entries: the ADD's table for d
  NpuStage stage[5];
  int8_t* out;                 // rows x cols, word aligned
};

static inline bool npu_stage_ok(const NpuStage& s) {
  return s.multiplier >= 0 && s.shift <= 0 && s.shift >= -31 &&
         s.output_offset >= -256 && s.output_offset <= 255 &&
         s.activation_min >= -128 && s.activation_max <= 127 &&
         s.activation_min <= s.activation_max && s.off_a >= -256 &&
         s.off_a <= 255 && s.off_b >= -256 && s.off_b <= 255;
}

static inline bool npu_lntail_supported(const NpuLnTailJob& j) {
  for (int i = 0; i < 5; ++i) {
    if (!npu_stage_ok(j.stage[i])) return false;
  }
  return j.rows >= 1 && j.rows <= NPU_EW_MAX_ROWS && j.cols >= 4 &&
         j.cols <= NPU_EW_MAX_COLS && (j.cols & 3) == 0 &&
         (((uintptr_t)j.x | (uintptr_t)j.out) & 3u) == 0;
}

static inline void npu_stage_cfg(uint32_t base, const NpuStage& s) {
  cfu_op5(0, base, s.multiplier);
  cfu_op5(0, base + 1,
          ((uint32_t)(s.activation_max & 0xFF) << 22) |
              ((uint32_t)(s.activation_min & 0xFF) << 14) |
              ((uint32_t)(s.output_offset & 0x1FF) << 5) |
              (uint32_t)(-s.shift));
  cfu_op5(0, base + 2,
          ((uint32_t)(s.off_b & 0x1FF) << 9) | (uint32_t)(s.off_a & 0x1FF));
}

// to_x (rev 7): y also goes into the X store, row r's lane, from word
// NPU_LN_X_BASE (byte NPU_LN_X_BLOCK * 512 + column), where a following
// FULLY_CONNECTED finds it as its x (x_base NPU_LN_X_BASE).
static inline bool npu_lntail_to_x_supported(const NpuLnTailJob& j) {
  return NPU_REV >= 7 && j.cols <= NPU_FC_MAX_OUTC;
}
// One-pass LayerNorm (rev 20), what npu_lntail_run() takes besides the job:
//   tab   256 tables of 256 bytes, tab[(uint8_t)mean * 256 + (uint8_t)x] =
//         SQUARED_DIFFERENCE(x, mean) of the group; 256-byte aligned, in DDR
//   seg   128 words {r [25:18], threshold [17:0] signed}, thresholds
//         non-decreasing, unused entries +131071: r of a row is the r of the
//         last entry whose threshold is <= the row's sum of table values, or
//         r0 when there is none
// Only with x in the Y store, y kept on-chip and cols a multiple of four.
struct NpuLnOnePass {
  const uint8_t* tab = nullptr;
  const uint32_t* seg = nullptr;
  const uint32_t* packed_consts = nullptr;
  int8_t r0 = 0;
};
enum { NPU_LN1P_SEGS = 128, NPU_LN1P_THR_MAX = 131071, NPU_LN1P_THR_MIN = -131072 };
static inline bool npu_lntail_one_pass_supported(const NpuLnTailJob& j) {
  return NPU_REV >= 20 && (j.cols & 3) == 0 && j.cols <= NPU_EW_MAX_COLS;
}
static inline void npu_lntail_run(const NpuLnTailJob& j, bool to_x = false,
                                  bool x_in_ystore = false,
                                  bool keep_y_out = false,
                                  const NpuLnOnePass* one_pass = nullptr,
                                  bool mean_in_npu = false) {
  if (NPU_REV < 14) {
    x_in_ystore = false;
    keep_y_out = false;
  }
  if (NPU_REV < 20 || !x_in_ystore || !keep_y_out ||
      (one_pass != nullptr && one_pass->tab == nullptr)) {
    one_pass = nullptr;
  }
  const size_t bytes = (size_t)j.rows * j.cols;
  if (!x_in_ystore) npu_clean_range(j.x, bytes);
  const bool overlap =
      !keep_y_out &&
      (x_in_ystore ? NPU_WB_OVERLAP : npu_wb_overlap_ok(j.out, j.x, bytes));
  const bool two = NPU_REV >= 10 && j.cols % 2 == 0;   // rev 10: two elements per cycle
  const uint32_t flags =
      (overlap ? NPU_FLAG_WB_OVERLAP : 0) |
      (keep_y_out ? NPU_FLAG_KEEP_Y : 0) |
      (x_in_ystore ? NPU_FLAG_YSRC : 0) | (two ? NPU_FLAG_TWO : 0) |
      (one_pass != nullptr ? NPU_FLAG_LN1P : 0) |
      (to_x ? NPU_FLAG_TO_X | NPU_FLAG_XBLK(NPU_LN_X_BLOCK) : 0);
  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_LNTAIL);
  cfu_op5(0, NPU_FC_FLAGS, flags);
  cfu_op5(0, NPU_FC_X_SKIP, 0);
  cfu_op5(0, NPU_FC_ROWS, j.rows);
  cfu_op5(0, NPU_FC_OUTC, j.cols);
  cfu_op5(0, NPU_FC_YSTRIDE, j.cols);
  cfu_op5(0, NPU_FC_Y_PTR, j.out);
  cfu_op5(0, NPU_FC_W_PTR, one_pass != nullptr ? (const void*)one_pass->tab
                                               : (const void*)j.x);
  cfu_op5(0, NPU_FC_W_BEATS, (uint32_t)bytes / 4u);
  npu_stage_cfg(NPU_FC_L1, j.stage[0]);
  npu_stage_cfg(NPU_FC_L2, j.stage[1]);
  npu_stage_cfg(NPU_FC_L3, j.stage[2]);
  npu_stage_cfg(NPU_FC_L4, j.stage[3]);
  cfu_op5(0, NPU_FC_MULT, j.stage[4].multiplier);
  cfu_op5(0, NPU_FC_RSHIFT, -j.stage[4].shift);
  cfu_op5(0, NPU_FC_OUT_OFF, j.stage[4].output_offset);
  cfu_op5(0, NPU_FC_ACT_MIN, j.stage[4].activation_min);
  cfu_op5(0, NPU_FC_ACT_MAX, j.stage[4].activation_max);
  if (NPU_REV >= 24 && one_pass != nullptr &&
      one_pass->packed_consts != nullptr && j.cols == 512 &&
      NPU_VEC_FROM_DDR &&
      npu_can_read(one_pass->packed_consts, 1536 * sizeof(uint32_t))) {
    cfu_op5(0, NPU_FC_CS_PTERM, (uint32_t)(uint8_t)one_pass->r0);
    if (!mean_in_npu) npu_vec_load_bytes(NPU_VEC_ROW2, j.mean, j.rows);
    npu_vec_load_words(NPU_VEC_LN1P, one_pass->packed_consts, 1536);
  } else {
    if (one_pass != nullptr) {
      // r comes out of the pass itself
      npu_vec_load_words(4 /* rmult */, one_pass->seg, NPU_LN1P_SEGS);
      cfu_op5(0, NPU_FC_CS_PTERM, (uint32_t)(uint8_t)one_pass->r0);
    } else {
      npu_vec_load_bytes(NPU_VEC_ROW, j.r, j.rows);
    }
    if (!mean_in_npu) npu_vec_load_bytes(NPU_VEC_ROW2, j.mean, j.rows);
    npu_vec_load_bytes(NPU_VEC_COL, j.gamma, j.cols);
    npu_vec_load_words(NPU_VEC_COLW, j.beta_scaled, j.cols);
    npu_vec_load_words(NPU_VEC_TAB3, j.sub_table2, 256);
    npu_vec_load_words(NPU_VEC_TAB1, j.add_table_a, 256);
    npu_vec_load_words(NPU_VEC_TAB2, j.add_table_d, 256);
  }
  if (!keep_y_out) npu_prepare_output(j.out, bytes);
  npu_go(0);
  if (flags != 0u) cfu_op5(0, NPU_FC_FLAGS, 0);
}

static inline bool npu_rowsum_supported(const int8_t* in, int rows, int cols) {
  if (!NPU_ROWSUM_ENABLE) return false;
  return rows >= 1 && rows <= NPU_EW_MAX_ROWS && cols >= 4 &&
         cols <= NPU_EW_MAX_COLS && (cols & 3) == 0 && ((uintptr_t)in & 3u) == 0;
}

// sums[r] = sum over the cols int8 values of row r.
static inline void npu_rowsum(const int8_t* in, int rows, int cols,
                              int32_t* sums) {
  npu_clean_range(in, (size_t)rows * cols);
  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_ROWSUM);
  cfu_op5(0, NPU_FC_ROWS, rows);
  cfu_op5(0, NPU_FC_OUTC, cols);
  cfu_op5(0, NPU_FC_W_PTR, in);
  cfu_op5(0, NPU_FC_W_BEATS, (uint32_t)(rows * cols) / 4u);
  npu_go(0);
  for (int r = 0; r < rows; ++r) {
    sums[r] = (int32_t)cfu_op7(1, r, 0);
  }
}


// ---------------------------------------------------------------------------
// FULLY_CONNECTED followed by its residual ADD, in one pass (rev 6)
// ---------------------------------------------------------------------------
//   y = FC(x)                       (the job, exactly as npu_fc_run does it)
//   z = requant_add(t_y[y] + t_res[res])
// The residual (rows x out_depth, word aligned) is loaded into the residual
// store first (OP_YLOAD; the Y store up to rev 10), unless it is there
// already (res_in_store: the last OP_LNTAIL wrote exactly these rows, or the
// last OP_YLOAD loaded them, rev 11); the FC epilogue adds it
// (FLAGS.res_add): t_y / t_res are
// the ADD's scale tables of the operand that is the FC output / the residual,
// `add` the ADD's own requantisation (only multiplier, shift, offset and
// activation range are used). z goes to `out`, unless sums_only; the NPU
// sums every z row on the side either way (npu_read_rowsums).
static inline bool npu_fc_resadd_supported(const NpuFcJob& j, const void* res,
                                           const void* out) {
  return NPU_REV >= 6 && j.out_depth <= NPU_FC_MAX_OUTC &&
         j.out_depth <= NPU_EW_MAX_COLS && j.rows <= NPU_EW_MAX_ROWS &&
         (((uintptr_t)res | (uintptr_t)out) & 3u) == 0;
}
static inline void npu_fc_run_resadd(const NpuFcJob& j, bool x_in_store,
                                     const int8_t* res, const int32_t* t_y,
                                     const int32_t* t_res, const NpuStage& add,
                                     int8_t* out, bool sums_only,
                                     bool res_in_store = false,
                                     int x_base = 0) {
  if (NPU_REV < 11) res_in_store = false;
  const int32_t* bias =
      j.bias != nullptr ? j.bias : (NPU_REV >= 24 ? nullptr : npu_zero_bias());
  const size_t out_bytes = (size_t)j.rows * j.out_depth;
  // x before anything is dropped from the cache (out may lie over it)
  if (!x_in_store) npu_clean_range(j.input, npu_fc_x_bytes(j));
  if (j.bias == nullptr && bias != nullptr) {
    npu_clean_range(bias, sizeof(int32_t) * NPU_FC_MAX_OUTC);
  }
  if (!res_in_store) npu_clean_range(res, out_bytes);
  if (!sums_only) npu_prepare_output(out, out_bytes);

  // 1. the residual into the residual store
  cfu_op5(0, NPU_FC_X_SKIP, 0);
  cfu_op5(0, NPU_FC_ROWS, j.rows);
  if (!res_in_store) {
    cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_YLOAD);
    cfu_op5(0, NPU_FC_FLAGS, 0);
    cfu_op5(0, NPU_FC_ACCUM, j.out_depth);
    cfu_op5(0, NPU_FC_X_PTR, res);
    cfu_op5(0, NPU_FC_X_BEATS, (uint32_t)out_bytes / 4u);
    npu_go(1);
  }

  // 2. the ADD's tables and requantisation
  if (NPU_REV >= 24 && t_res == t_y + 256 && NPU_VEC_FROM_DDR &&
      ((uintptr_t)t_y & 3u) == 0 &&
      npu_can_read(t_y, 512 * sizeof(int32_t))) {
    npu_vec_load_words(NPU_VEC_TAB12, t_y, 512);
  } else {
    npu_vec_load_words(NPU_VEC_TAB1, t_y, 256);
    npu_vec_load_words(NPU_VEC_TAB2, t_res, 256);
  }
  npu_stage_cfg(NPU_FC_L4, add);

  // 3. the FC, with the ADD in its epilogue
  const int8_t* wt =
      (x_in_store && j.x_compacted && j.out_depth <= NPU_FC_MAX_OUTC)
          ? npu_outer_lookup(j.filter, j.out_depth, j.accum_depth)
          : nullptr;
  const void* w_ptr = nullptr;
  uint32_t w_beats = 0;
  bool wc = false;
  if (wt != nullptr) {
    w_ptr = wt;
    w_beats = (uint32_t)(j.out_depth * j.accum_depth) / 4u;
  } else {
    wc = npu_wcomp_lookup(j.filter, (uint32_t)(j.out_depth * j.accum_depth),
                          &w_ptr, &w_beats);
  }
  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_FC);
  cfu_op5(0, NPU_FC_FLAGS, NPU_FLAG_RES_ADD |
                               (sums_only ? NPU_FLAG_KEEP_Y : 0) |
                               (wt != nullptr ? NPU_FLAG_OUTER : 0u) |
                               (wc ? NPU_FLAG_WCOMP : 0u) |
                               npu_fc_x_flags(j));
  cfu_op5(0, NPU_FC_W_OFF, 0);
  cfu_op5(0, NPU_FC_X_PTR, j.input);
  cfu_op5(0, NPU_FC_ACCUM, j.accum_depth);
  cfu_op5(0, NPU_FC_YSTRIDE, j.out_depth);
  cfu_op5(0, NPU_FC_IN_OFF, j.input_offset);
  cfu_op5(0, NPU_FC_MULT, j.output_multiplier);
  cfu_op5(0, NPU_FC_RSHIFT, -j.output_shift);
  cfu_op5(0, NPU_FC_OUT_OFF, j.output_offset);
  cfu_op5(0, NPU_FC_ACT_MIN, j.activation_min);
  cfu_op5(0, NPU_FC_ACT_MAX, j.activation_max);
  cfu_op5(0, NPU_FC_X_BEATS, (uint32_t)npu_fc_x_bytes(j) / 4u);
  cfu_op5(0, NPU_FC_W_PTR, w_ptr);
  cfu_op5(0, NPU_FC_B_PTR, bias);
  cfu_op5(0, NPU_FC_Y_PTR, out);
  cfu_op5(0, NPU_FC_OUTC, j.out_depth);
  cfu_op5(0, NPU_FC_W_BEATS, w_beats);
  if (x_in_store && x_base != 0) cfu_op5(0, NPU_FC_X_BASE, (uint32_t)x_base);
  npu_go(x_in_store ? 0 : 1);
  cfu_op5(0, NPU_FC_FLAGS, 0);
  if (x_in_store && x_base != 0) cfu_op5(0, NPU_FC_X_BASE, 0);
  *npu_last_fc_output() = nullptr;
  // (the dense / overflow alternatives of npu_fc_run_to_x end here)
  npu_seq_join();
}

// ---------------------------------------------------------------------------
// MEAN over the last axis from the row sums still in the NPU (rev 6)
// ---------------------------------------------------------------------------
// out[r] = (number of thresholds <= sum[r]) - 128 for r < rows, where sum[r]
// are the row sums the last job left (npu_read_rowsums would return them):
// what reduce_common.cc's MeanTable computes. thresholds: 255 non-decreasing
// int32, word aligned, in DDR. The NPU writes ceil(rows / 4) whole words at
// out (word aligned): up to three bytes past rows, inside the tensor's
// arena buffer (its size is rounded up to 16 bytes). Leaves the row sums
// where they are (not counted as a job).
static inline bool npu_mean_supported(int rows, const void* thresholds,
                                      const void* out) {
  return NPU_REV >= 6 && rows >= 1 && rows <= NPU_EW_MAX_ROWS &&
         (((uintptr_t)thresholds | (uintptr_t)out) & 3u) == 0;
}
static inline void npu_mean_run(const int32_t* thresholds, int rows,
                                int8_t* out, bool keep_onchip = false) {
  npu_vec_load_words(NPU_VEC_TAB3, thresholds, 255);
  if (!keep_onchip) {
    npu_prepare_output(out, (size_t)((rows + 3) & ~3));
  }
  cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_MEAN);
  cfu_op5(0, NPU_FC_FLAGS, keep_onchip ? NPU_FLAG_KEEP_Y : 0);
  cfu_op5(0, NPU_FC_ROWS, rows);
  if (!keep_onchip) cfu_op5(0, NPU_FC_Y_PTR, out);
  cfu_op6(0, 0, 0);   // not npu_go(): the row sums stay valid
  if (keep_onchip) cfu_op5(0, NPU_FC_FLAGS, 0);
}

#endif  // PLATFORM_SW_PROJECT_NPU_API_H_
