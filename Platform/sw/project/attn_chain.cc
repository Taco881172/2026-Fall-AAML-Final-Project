#ifdef TFLM_MODEL_ENABLED

#include "attn_chain.h"

#if NPU_ENABLE

#include <string.h>

#include "tensorflow/lite/kernels/internal/reference/softmax.h"

namespace attn {
namespace {

const int kMaxTensors = 1024;
const size_t kKeepBytes = 65536;  // 8 heads x 125 rows x 64
const int kTableSets = 16;

// exp() tables of one softmax (NpuSoftmaxTables); they depend only on these
// three parameters.
struct SoftmaxTables {
  bool valid;
  int32_t input_multiplier;
  int32_t input_left_shift;
  int32_t diff_min;
  int32_t exp_acc[256];
  int32_t exp_0[256];
  // exp() is 0 below the row maximum (npu_attn.h, degenerate softmax); the
  // NPU's table for `deg_keys` keys (0 = not built yet)
  bool degenerate;
  mutable int deg_keys;
  alignas(4) mutable uint32_t deg_table[128];
};

struct State {
  bool pending;        // a value is waiting to be computed
  bool probs;          // ... and it already includes the softmax
  int tensor;          // the tensor that value stands for
  int heads;
  NpuMatJob jobs[kMaxHeads];
  const int8_t* scores_base;   // out of the first job: the scores tensor
  const int8_t* operand[2];    // memory of the two operands, all heads
  size_t operand_bytes[2];
  bool kept[2];
  // The current table: table_store, or a table that stays where it is
  // (fast_node.cc keeps them). table_id names its contents: 1 = identity,
  // 0 = not known, others from NewTableId(); one id is never given to two
  // different contents.
  const int8_t* table;
  uint32_t table_id;
  int8_t table_store[256];
  tflite::SoftmaxParams softmax;
  const SoftmaxTables* tables;
  // capture / exec bookkeeping
  bool capturing;
  bool capture_ok;
  bool executing;
  bool exec_ok;
  int exec_head;
  int8_t* merged;
  int merged_stride;
  size_t merged_bytes;
  bool to_x_store;
  const int8_t* sums_vt;   // first head's V whose column sums the NPU has
};

State st = {};
uint8_t virtual_now[kMaxTensors];
uint32_t last_table_id = 1;
alignas(64) int8_t keep_buffer[2][kKeepBytes + 64];
SoftmaxTables table_sets[kTableSets];
int table_next = 0;

const SoftmaxTables* TablesFor(const tflite::SoftmaxParams& params) {
  for (int i = 0; i < kTableSets; ++i) {
    const SoftmaxTables& t = table_sets[i];
    if (t.valid && t.input_multiplier == params.input_multiplier &&
        t.input_left_shift == params.input_left_shift &&
        t.diff_min == params.diff_min) {
      return &t;
    }
  }
  SoftmaxTables& t = table_sets[table_next];
  table_next = (table_next + 1) % kTableSets;
  t.valid = true;
  t.input_multiplier = params.input_multiplier;
  t.input_left_shift = params.input_left_shift;
  t.diff_min = params.diff_min;
  NpuSoftmaxTables(params, t.exp_acc, t.exp_0);
  t.degenerate = NpuSoftmaxDegenerate(t.exp_acc, t.exp_0);
  t.deg_keys = 0;
  return &t;
}

// The degenerate-softmax table for `keys` keys, or nullptr (not degenerate,
// or keys the NPU cannot count).
const uint32_t* DegenerateTable(const SoftmaxTables* t, int keys) {
  if (t == nullptr || !t->degenerate || !NpuSoftmaxDegenerateOk(keys)) {
    return nullptr;
  }
  if (t->deg_keys != keys) {
    NpuSoftmaxDegenerateTable(t->exp_acc, t->exp_0, keys, t->deg_table);
    t->deg_keys = keys;
  }
  return t->deg_table;
}
int forced_fallback = 0;
bool last_exec_merged = false;
bool last_exec_xstore = false;

// CachedStep / StoreStep (attn_chain.h).
struct StepEntry {
  int tensor;
  int32_t key[kStepKeyInts];
  int8_t table_in[256];
  int8_t table_out[256];
};
const int kStepPool = 48;
StepEntry step_pool[kStepPool];
int8_t step_slot_plus1[kMaxTensors];
int step_used = 0;

void Reset() {
  st.pending = false;
  st.probs = false;
  st.tensor = -1;
  st.heads = 0;
  st.capturing = false;
  st.executing = false;
}

}  // namespace

const int8_t* CachedStep(int tensor, const int32_t* key,
                         const int8_t* table_in) {
  if (tensor < 0 || tensor >= kMaxTensors || step_slot_plus1[tensor] == 0) {
    return nullptr;
  }
  const StepEntry& e = step_pool[step_slot_plus1[tensor] - 1];
  if (e.tensor != tensor || memcmp(e.key, key, sizeof(e.key)) != 0 ||
      memcmp(e.table_in, table_in, 256) != 0) {
    return nullptr;
  }
  return e.table_out;
}

void StoreStep(int tensor, const int32_t* key, const int8_t* table_in,
               const int8_t* table_out) {
  if (tensor < 0 || tensor >= kMaxTensors) return;
  if (step_slot_plus1[tensor] == 0) {
    if (step_used >= kStepPool) return;  // pool full: this node is not kept
    step_slot_plus1[tensor] = static_cast<int8_t>(++step_used);
  }
  StepEntry& e = step_pool[step_slot_plus1[tensor] - 1];
  e.tensor = tensor;
  memcpy(e.key, key, sizeof(e.key));
  memcpy(e.table_in, table_in, 256);
  memcpy(e.table_out, table_out, 256);
}

bool Pending(int tensor) { return st.pending && st.tensor == tensor; }
bool PendingProbs(int tensor) { return Pending(tensor) && st.probs; }

void MarkVirtual(int tensor, bool is_virtual) {
  if (tensor >= 0 && tensor < kMaxTensors) virtual_now[tensor] = is_virtual;
}
bool IsVirtual(int tensor) {
  return tensor >= 0 && tensor < kMaxTensors && virtual_now[tensor] != 0;
}

void BeginCapture() {
  Reset();
  st.capturing = true;
  st.capture_ok = true;
}
bool Capturing() { return st.capturing; }

void CaptureJob(const NpuMatJob& job, bool supported) {
  if (!supported || st.heads >= kMaxHeads) {
    st.capture_ok = false;
    return;
  }
  st.jobs[st.heads++] = job;
}

bool EndCapture(int tensor, const int8_t* operand0, size_t bytes0,
                const int8_t* operand1, size_t bytes1) {
  st.capturing = false;
  if (!st.capture_ok || st.heads == 0 || bytes0 > kKeepBytes ||
      bytes1 > kKeepBytes) {
    Reset();
    return false;
  }
  st.scores_base = st.jobs[0].out;
  st.operand[0] = operand0;
  st.operand_bytes[0] = bytes0;
  st.operand[1] = operand1;
  st.operand_bytes[1] = bytes1;
  st.kept[0] = st.kept[1] = false;
  // Start with the identity table: the pending value is the scores.
  for (int i = 0; i < 256; ++i) st.table_store[i] = static_cast<int8_t>(i);
  st.table = st.table_store;
  st.table_id = 1;
  st.pending = true;
  st.probs = false;
  st.tensor = tensor;
  return true;
}

void Keep(int which) {
  if (which < 0 || which > 1 || st.kept[which]) return;
  npu_seq_cpu_data();
  const int8_t* src = st.operand[which];
  const size_t bytes = st.operand_bytes[which];
  // Same position within a cache line (so same word alignment) as the source.
  int8_t* dst = keep_buffer[which] + (reinterpret_cast<uintptr_t>(src) & 63u);
  memcpy(dst, src, bytes);
  npu_clean_range(dst, bytes);  // the NPU reads it from DDR
  for (int h = 0; h < st.heads; ++h) {
    NpuMatJob& job = st.jobs[h];
    if (job.x >= src && job.x < src + bytes) job.x = dst + (job.x - src);
    if (job.w >= src && job.w < src + bytes) job.w = dst + (job.w - src);
  }
  st.operand[which] = dst;
  st.kept[which] = true;
}

const int8_t* Table() { return st.table; }

void SetTable(const int8_t* table, int tensor) {
  if (table != st.table_store) memcpy(st.table_store, table, 256);
  st.table = st.table_store;
  st.table_id = 0;
  st.tensor = tensor;
}

uint32_t TableId() { return st.pending ? st.table_id : 0; }
uint32_t NewTableId() { return ++last_table_id; }
void AdoptTable(const int8_t* table, uint32_t id) {
  st.table = table;
  st.table_id = id;
}

bool ChainAt(int tensor, uint32_t table_id) {
  return st.pending && st.tensor == tensor && table_id != 0 &&
         st.table_id == table_id;
}

void Step(int tensor, const int8_t* table, uint32_t id) {
  st.table = table;
  st.table_id = id;
  st.tensor = tensor;
  if (tensor >= 0 && tensor < kMaxTensors) virtual_now[tensor] = 1;
}

const void* SoftmaxTablesNow() { return st.tables; }
const void* SoftmaxTablesFor(const tflite::SoftmaxParams& params) {
  return TablesFor(params);
}

bool FastSoftmax(int in, int out, const tflite::SoftmaxParams& params,
                 const void* tables) {
  if (!st.pending || st.tensor != in || tables == nullptr) return false;
  const SoftmaxTables* t = static_cast<const SoftmaxTables*>(tables);
  if (!t->valid || t->input_multiplier != params.input_multiplier ||
      t->input_left_shift != params.input_left_shift ||
      t->diff_min != params.diff_min) {
    return false;  // the slot has been given to other parameters
  }
  st.softmax = params;
  st.tables = t;
  st.probs = true;
  st.tensor = out;
  if (out >= 0 && out < kMaxTensors) virtual_now[out] = 1;
  return true;
}

void SetSoftmax(const tflite::SoftmaxParams& params, int tensor) {
  st.softmax = params;
  st.tables = TablesFor(params);
  st.probs = true;
  st.tensor = tensor;
}

void WarmSoftmax(const tflite::SoftmaxParams& params, int keys) {
  DegenerateTable(TablesFor(params), keys);
}

void BeginExec(int8_t* merged, int merged_stride, size_t merged_bytes,
               bool to_x_store) {
  st.executing = true;
  st.exec_ok = true;
  st.exec_head = 0;
  st.merged = merged;
  st.merged_stride = merged_stride;
  st.merged_bytes = merged_bytes;
  st.to_x_store = (NPU_REV >= 15) && to_x_store && (merged != nullptr);
  last_exec_merged = false;
  last_exec_xstore = false;
  // The NPU writes it directly: the D-cache must not hold any of it.
  if (merged != nullptr && !st.to_x_store) {
    npu_prepare_output(merged, merged_bytes);
  }
}
bool Executing() { return st.executing; }
bool ExecWasMerged() { return last_exec_merged; }
bool ExecInXStore() { return last_exec_xstore; }

bool ExecHead(const int8_t* vt, int v_rows, int keys, int rows,
              int32_t p_offset, int32_t v_offset, int32_t out_multiplier,
              int out_shift, int32_t out_offset, int32_t out_min,
              int32_t out_max, int8_t* out) {
  if (!st.exec_ok) return false;
  if (st.exec_head >= st.heads || forced_fallback == 2) {
    st.exec_ok = false;
    return false;
  }
  const NpuMatJob& m = st.jobs[st.exec_head];
  NpuAttnJob j;
  j.q = m.x;
  j.k = m.w;
  j.rows = m.rows;
  j.keys = m.w_rows;
  j.depth = m.depth;
  j.q_offset = m.x_offset;
  j.k_offset = m.w_offset;
  j.score_multiplier = m.output_multiplier;
  j.score_shift = m.output_shift;
  j.score_offset = m.output_offset;
  j.score_min = m.activation_min;
  j.score_max = m.activation_max;
  j.post_lut = st.table;
  j.exp_acc = st.tables->exp_acc;
  j.exp_0 = st.tables->exp_0;
  j.degenerate = DegenerateTable(st.tables, j.keys);
  j.vt = vt;
  j.v_rows = v_rows;
  j.p_offset = p_offset;
  j.v_offset = v_offset;
  j.out_multiplier = out_multiplier;
  j.out_shift = out_shift;
  j.out_offset = out_offset;
  j.out_min = out_min;
  j.out_max = out_max;
  j.out = out;
  if (st.exec_head == 0 && st.merged != nullptr &&
      ((v_rows & 3) != 0 || st.heads * v_rows != st.merged_stride)) {
    if (st.to_x_store) st.to_x_store = false;
    st.merged = nullptr;  // shapes the interleaved layout does not cover
  }
  if (st.exec_head == 0 && st.to_x_store) {
    const int padded_keys = (keys + 3) & ~3;
    if (kAttnXStoreBase < padded_keys / 4 ||
        kAttnXStoreBase + st.merged_stride / 4 > NPU_FC_MAX_ACCUM / 4) {
      st.to_x_store = false;
      npu_prepare_output(st.merged, st.merged_bytes);
    }
  }
  if (st.merged != nullptr) {
    j.out = st.merged + st.exec_head * v_rows;
    j.out_stride = st.merged_stride;
    j.output_prepared = true;
    if (st.to_x_store) {
      j.to_x_base = kAttnXStoreBase + st.exec_head * (v_rows / 4);
    }
  }
  if (st.exec_head == 0) {
    // Are the column sums of this V (all heads) still in the NPU? The jobs of
    // the heads themselves leave them alone.
    st.sums_vt = (NPU_REV >= 22 && npu_attn_sums()->vt == vt &&
                  npu_attn_sums()->job == *npu_job_counter() && rows == keys)
                     ? vt : nullptr;
  }
  if (st.sums_vt != nullptr &&
      vt == st.sums_vt + static_cast<size_t>(st.exec_head) * v_rows * keys) {
    j.v_sums_base = st.exec_head * v_rows;
  }
  if (m.rows != rows || m.w_rows != keys || !NpuAttnSupported(j)) {
    st.exec_ok = false;
    return false;
  }
  // The tables are the same for every head of this block.
  NpuAttnRun(j, st.exec_head > 0);
  ++st.exec_head;
  return true;
}

bool EndExec() {
  st.executing = false;
  const bool ok = st.exec_ok && st.exec_head == st.heads;
  last_exec_merged = ok && st.merged != nullptr;
  last_exec_xstore = last_exec_merged && st.to_x_store;
  if (ok) Reset();
  return ok;
}

void MaterializeTable(int8_t* dst, size_t bytes) {
  npu_seq_cpu_data();
  // dst is being written head by head while later heads still read their
  // operands: an operand that lies under dst is copied aside first.
  for (int i = 0; i < 2; ++i) {
    if (!st.kept[i] && st.operand[i] < dst + bytes &&
        dst < st.operand[i] + st.operand_bytes[i]) {
      Keep(i);
    }
  }
  for (int h = 0; h < st.heads; ++h) {
    NpuMatJob job = st.jobs[h];
    const size_t n = static_cast<size_t>(job.rows) * job.w_rows;
    job.out = dst + (st.jobs[h].out - st.scores_base);
    npu_mat_run(job);
    for (size_t i = 0; i < n; ++i) {
      job.out[i] = st.table[static_cast<uint8_t>(job.out[i])];
    }
  }
  Reset();
}

void MaterializeProbs(int8_t* dst, size_t bytes) {
  const int keys = st.heads > 0 ? st.jobs[0].w_rows : 0;
  const tflite::SoftmaxParams params = st.softmax;
  MaterializeTable(dst, bytes);
  if (keys == 0) return;
  // In place is fine: each row is read (max, sum) before it is written, and
  // each element is read just before it is overwritten.
  const int32_t dims[2] = {static_cast<int32_t>(bytes) / keys, keys};
  const tflite::RuntimeShape shape(2, dims);
  tflite::reference_ops::Softmax(params, shape, dst, shape, dst);
}

void SetForcedFallback(int which) { forced_fallback = which; }
int ForcedFallback() { return forced_fallback; }

}  // namespace attn

#endif  // NPU_ENABLE
#endif  // TFLM_MODEL_ENABLED
