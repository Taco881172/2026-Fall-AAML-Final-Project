#ifdef TFLM_MODEL_ENABLED

#include "npu_seq.h"

#include <string.h>

#include "graph_plan.h"
#include "tensorflow/lite/micro/micro_log.h"

#if GRAPH_OPT_ENABLE && NPU_ENABLE && NPU_REV >= 22

namespace npuseq {
namespace {

// One recorded instruction, already in the format of the list (NPU.v):
//   hdr = {op[31:28], f7[27], imm[26:0]}, data
// plus two marks that never reach the NPU:
//   kMarkDecide  hdr[7:4] = question, hdr[0] = the answer of this pass,
//                data = the threshold (dense)
//   kMarkJoin    end of the alternatives
struct Entry {
  uint32_t hdr;
  uint32_t data;
};
enum { kOpEnd = 0, kOpCache = 1, kOpJump = 2, kOpCfg = 5, kOpStart = 6, kOpVec = 7,
       kMarkDecide = 13, kMarkJoin = 14 };
inline uint32_t Op(const Entry& e) { return e.hdr >> 28; }

const int kMaxTokens = 4096;
const int kMaxEntries = 4096;
#if defined(__riscv)
#define SEQ_NOINIT __attribute__((section(".noinit")))
#else
#define SEQ_NOINIT
#endif
SEQ_NOINIT Entry tokens[kPasses][kMaxTokens];
int token_count[kPasses];
// (+ 128: the NPU reads 128 entries at a time and may read past the end)
SEQ_NOINIT alignas(1024) Entry list[kMaxEntries + 128];
int entries = 0;

int first_node = -1;
int last_node = -1;
bool recorded = false;    // the recording was made (or given up)
bool ready = false;       // `list` can be used
int pass_now = -1;        // -1: not recording
bool in_range = false;
bool open_section = false;
bool failed = false;
uint32_t runs = 0;

void Note(uint32_t hdr, uint32_t data) {
  if (token_count[pass_now] >= kMaxTokens) {
    failed = true;
    return;
  }
  Entry& e = tokens[pass_now][token_count[pass_now]++];
  e.hdr = hdr;
  e.data = data;
}

// ---- hooks (npu_api.h) -------------------------------------------------------
void OnInsn(uint32_t f3, uint32_t f7, uint32_t rs1, uint32_t rs2) {
  if (!in_range) return;
  switch (f3) {
    case 1:
      if (rs2 >= (1u << 27)) failed = true;
      Note((uint32_t)kOpCache << 28 | (f7 & 1u) << 27 | rs2, rs1);
      break;
    case 5:
      Note((uint32_t)kOpCfg << 28 | (rs1 & 63u), rs2);
      break;
    case 6:
      Note((uint32_t)kOpStart << 28 | (f7 & 1u) << 27 | (rs1 & 0xFFFFu), rs2);
      break;
    case 7:
      if ((f7 & 1u) == 0) {
        Note((uint32_t)kOpVec << 28 | (rs1 & 0x3FFFu), rs2);
      } else if (rs1 != 127u) {
        // The CPU wants a result: that cannot be in a list. (127: what the
        // questions below are answered from.)
#if !(defined(HOST_COSIM) && HOST_COSIM)  // (the co-sim's own checks read sums)
        failed = true;
#endif
      }
      break;
    default:
      failed = true;
  }
}
bool OnDecide(int question, uint32_t threshold, bool actual) {
  if (!in_range) return actual;
  if (question != NPU_SEQ_OVERFLOW && open_section) failed = true;
  const bool answer = (question == NPU_SEQ_DENSE)      ? pass_now == 1
                      : (question == NPU_SEQ_OVERFLOW) ? pass_now == 2
                                                       : pass_now == 0;
  Note((uint32_t)kMarkDecide << 28 | (uint32_t)question << 4 | (answer ? 1u : 0u),
       threshold);
  open_section = true;
  return answer;
}
void OnJoin() {
  if (!in_range || !open_section) return;
  Note((uint32_t)kMarkJoin << 28, 0);
  open_section = false;
}
void OnCpuData() {
  if (in_range) failed = true;
}
const NpuSeqHooks hooks = {OnInsn, OnDecide, OnJoin, OnCpuData};

// ---- putting the list together --------------------------------------------------
// Configuration registers along one path: what the NPU holds (hw, where
// known) and what the software has set since (want, where dirty). A write is
// only put in the list when a job starts and the value is new.
struct Regs {
  uint32_t hw[64];
  uint32_t want[64];
  uint64_t known;
  uint64_t dirty;
};

struct Out {
  bool write;   // false: only follow the registers
  bool ok;
};

void Put(Out* o, uint32_t hdr, uint32_t data) {
  if (!o->write) return;
  if (entries >= kMaxEntries) {
    o->ok = false;
    return;
  }
  list[entries].hdr = hdr;
  list[entries].data = data;
  ++entries;
}
void Flush(Out* o, Regs* r) {
  for (int i = 0; i < 64; ++i) {
    const uint64_t bit = (uint64_t)1 << i;
    if ((r->dirty & bit) == 0) continue;
    Put(o, (uint32_t)kOpCfg << 28 | (uint32_t)i, r->want[i]);
    r->hw[i] = r->want[i];
    r->known |= bit;
  }
  r->dirty = 0;
}
void Insn(Out* o, Regs* r, const Entry& e) {
  if (Op(e) == kOpCfg) {
    const int i = (int)(e.hdr & 63u);
    const uint64_t bit = (uint64_t)1 << i;
    r->want[i] = e.data;
    if ((r->known & bit) != 0 && r->hw[i] == e.data) {
      r->dirty &= ~bit;
    } else {
      r->dirty |= bit;
    }
    return;
  }
  // A table load (START with f7) takes everything it needs with it.
  if (Op(e) == kOpStart && (e.hdr & (1u << 27)) == 0) Flush(o, r);
  Put(o, e.hdr, e.data);
}
// What is known after a join: what both paths agree on.
void Merge(Regs* a, const Regs& b) {
  for (int i = 0; i < 64; ++i) {
    const uint64_t bit = (uint64_t)1 << i;
    if ((b.known & bit) == 0 || a->hw[i] != b.hw[i]) a->known &= ~bit;
  }
}

// The way not taken by the straight path: tokens [from, to) of one pass, put
// after the end of the straight path, entered by the jump at `patch` with the
// registers `regs`, and left for entry `join`.
struct Side {
  int pass, from, to;
  int patch, join;
  Regs regs;
};
const int kMaxSides = 64;
Side sides[kMaxSides];
int side_count = 0;

bool Same(const Entry& a, const Entry& b) {
  return a.hdr == b.hdr && a.data == b.data;
}
bool IsMark(const Entry& e, uint32_t op) { return Op(e) == op; }
uint32_t Question(const Entry& e) { return (e.hdr >> 4) & 15u; }
uint32_t AddressOf(int entry) { return (uint32_t)(uintptr_t)&list[entry]; }

void Walk(Out* o, Regs* r, int pass, int from, int to) {
  for (int i = from; i < to; ++i) Insn(o, r, tokens[pass][i]);
  Flush(o, r);
}
int FindJoin(int pass, int from) {
  int i = from;
  while (i < token_count[pass] && !IsMark(tokens[pass][i], kMarkJoin)) {
    if (IsMark(tokens[pass][i], kMarkDecide)) return -1;
    ++i;
  }
  return i < token_count[pass] ? i : -1;
}
// Adds a side path; returns its registers at the join in *end.
bool AddSide(int pass, int from, uint32_t cond, uint32_t threshold,
             const Regs& regs, Regs* end, int* next, Out* o) {
  const int to = FindJoin(pass, from);
  if (to < 0 || side_count >= kMaxSides) return false;
  Side& s = sides[side_count++];
  s.pass = pass;
  s.from = from;
  s.to = to;
  s.patch = entries;
  s.regs = regs;
  Put(o, (uint32_t)kOpJump << 28 | cond << 12 | threshold, 0);
  *end = regs;
  Out follow = {false, true};
  Walk(&follow, end, pass, from, to);
  *next = to + 1;
  return true;
}

bool Build() {
  static Regs r, e1, e2;   // (static: 0.5 KB each)
  memset(&r, 0, sizeof(r));
  entries = 0;
  side_count = 0;
  Out o = {true, true};
  int at[kPasses] = {0, 0, 0};
  while (o.ok) {
    const bool end0 = at[0] >= token_count[0];
    if (end0 || at[1] >= token_count[1] || at[2] >= token_count[2]) {
      if (!end0 || at[1] < token_count[1] || at[2] < token_count[2]) return false;
      break;
    }
    const Entry& t0 = tokens[0][at[0]];
    const Entry& t1 = tokens[1][at[1]];
    const Entry& t2 = tokens[2][at[2]];
    if (!IsMark(t0, kMarkDecide)) {
      if (IsMark(t0, kMarkJoin) || !Same(t0, t1) || !Same(t0, t2)) return false;
      Insn(&o, &r, t0);
      ++at[0]; ++at[1]; ++at[2];
      continue;
    }
    if (!IsMark(t1, kMarkDecide) || !IsMark(t2, kMarkDecide) ||
        Question(t0) != Question(t1) || Question(t0) != Question(t2)) {
      return false;
    }
    const int first_side = side_count;
    if (Question(t0) == NPU_SEQ_NOT_UNIFORM) {
      // straight on: uniform (passes 1 and 2); side: the products (pass 0)
      if (!AddSide(0, at[0] + 1, 3, 0, r, &e1, &at[0], &o)) return false;
      const int to1 = FindJoin(1, at[1] + 1), to2 = FindJoin(2, at[2] + 1);
      if (to1 < 0 || to2 < 0 || to1 - at[1] != to2 - at[2]) return false;
      for (int k = 1; at[1] + k < to1; ++k) {
        if (!Same(tokens[1][at[1] + k], tokens[2][at[2] + k])) return false;
      }
      Walk(&o, &r, 1, at[1] + 1, to1);
      at[1] = to1 + 1;
      at[2] = to2 + 1;
      Merge(&r, e1);
    } else if (Question(t0) == NPU_SEQ_DENSE) {
      // straight on: few channels (pass 0); sides: dense from the second
      // block on (pass 1), overflow found at the end (pass 2)
      if (t0.data > 0xFFFu) return false;
      if (!AddSide(1, at[1] + 1, 1, t0.data, r, &e1, &at[1], &o)) return false;
      ++at[0];
      ++at[2];
      while (at[0] < token_count[0] && at[2] < token_count[2] &&
             !IsMark(tokens[0][at[0]], kMarkDecide)) {
        if (IsMark(tokens[0][at[0]], kMarkJoin) ||
            !Same(tokens[0][at[0]], tokens[2][at[2]])) {
          return false;
        }
        Insn(&o, &r, tokens[0][at[0]]);
        ++at[0];
        ++at[2];
      }
      if (at[0] >= token_count[0] || at[2] >= token_count[2] ||
          !IsMark(tokens[2][at[2]], kMarkDecide) ||
          Question(tokens[0][at[0]]) != NPU_SEQ_OVERFLOW ||
          Question(tokens[2][at[2]]) != NPU_SEQ_OVERFLOW) {
        return false;
      }
      if (!AddSide(2, at[2] + 1, 2, 0, r, &e2, &at[2], &o)) return false;
      const int to = FindJoin(0, at[0] + 1);
      if (to < 0) return false;
      Walk(&o, &r, 0, at[0] + 1, to);
      at[0] = to + 1;
      Merge(&r, e1);
      Merge(&r, e2);
    } else {
      return false;
    }
    if (first_side < side_count) {
      const int skip_patch = entries;
      Put(&o, (uint32_t)kOpJump << 28, 0);
      int join_patches[4];
      for (int k = first_side; k < side_count && o.ok; ++k) {
        Side& s = sides[k];
        list[s.patch].data = AddressOf(entries);
        Walk(&o, &s.regs, s.pass, s.from, s.to);
        if (k + 1 < side_count) {
          join_patches[k - first_side] = entries;
          Put(&o, (uint32_t)kOpJump << 28, 0);
        }
      }
      const uint32_t join_addr = AddressOf(entries);
      list[skip_patch].data = join_addr;
      for (int k = first_side; k + 1 < side_count; ++k) {
        list[join_patches[k - first_side]].data = join_addr;
      }
      side_count = first_side;
    }
  }
  Flush(&o, &r);
  Put(&o, (uint32_t)kOpEnd << 28, 0);
  if (!o.ok) return false;
  memset(&list[entries], 0, sizeof(Entry) * 128);
  return true;
}

}  // namespace

void Reset() {
  recorded = false;
  ready = false;
  first_node = last_node = -1;
  pass_now = -1;
  in_range = false;
  *npu_seq_hooks() = nullptr;
}
void SetRange(int first, int last) {
  first_node = first;
  last_node = last;
}
int First() { return first_node; }
int Last() { return last_node; }
bool WantRecord() { return !recorded; }

void BeginPass(int pass) {
  if (pass == 0) failed = false;
  pass_now = pass;
  in_range = false;
  open_section = false;
  token_count[pass] = 0;
}
void EndPass() {
  if (in_range || open_section || token_count[pass_now] == 0) {
    failed = true;
  }
  in_range = false;
  *npu_seq_hooks() = nullptr;
  pass_now = -1;
}

bool Assemble() {
  recorded = true;
  ready = first_node >= 0 && !failed && Build();
  if (ready) {
    npu_clean_range_force(list, sizeof(Entry) * (size_t)(entries + 128));
  }
  return ready;
}

#if defined(HOST_COSIM) && HOST_COSIM
bool test_off = false;
#endif

bool Enter() {
#if defined(HOST_COSIM) && HOST_COSIM
  if (test_off) return false;
#endif
  if (pass_now >= 0) {
    if (pass_now == 0) {
      gplan::SaveNpuState(0);
    } else if (!gplan::NpuStateIs(0)) {
      failed = true;
    }
    in_range = true;
    *npu_seq_hooks() = &hooks;
    return false;
  }
  if (!ready || pass_now >= 0 || !gplan::NpuStateIs(0)) return false;
  cfu_raw_op(2, 0, (uintptr_t)list, 0);
  gplan::RestoreNpuState(1);
  ++runs;
  return true;
}
void Leave() {
  if (pass_now < 0) return;
  *npu_seq_hooks() = nullptr;
  in_range = false;
  gplan::SaveNpuState(1);
}

uint32_t Runs() { return runs; }
int Entries() { return ready ? entries : 0; }

}  // namespace npuseq

#endif
#endif  // TFLM_MODEL_ENABLED
