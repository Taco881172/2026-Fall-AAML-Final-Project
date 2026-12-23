// Host-side golden model: the same TFLM sources + tflm_patches as the board,
// compiled for x86. Used to
//   1. reproduce the public golden outputs,
//   2. produce a per-node checksum trace to diff against the board,
//   3. generate hidden-like random test cases with golden outputs,
//   4. dump every node's output tensor for RTL testbenches.
//
// Usage:
//   host_golden <model.tflite> [--random N] [--seed S] [--dump DIR]
//               [--emit-header PREFIX] [--no-trace] [--until-node N]
//
// Built a second time as host_cosim (-DHOST_COSIM): the NPU kernels are
// enabled and every custom instruction runs on the Verilated hw/srcs/NPU.v.
//   host_cosim <model.tflite> [...] [--selftest N] [--selftest-fc N]
//              [--selftest-ew N] [--selftest-mat N] [--selftest-attn N]
//              [--selftest-ln N] [--selftest-copy N]
//              [--axi-latency C] [--axi-stall PERCENT]
//              [--attn-fallback 1|2] [--ln-cpu] [--loose-ddr]

#include <algorithm>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <functional>
#include <math.h>
#include <sys/stat.h>

#include <string>
#include <vector>

#include "op_tracer.h"
#include "public_testbench.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"

#ifdef HOST_COSIM
#include "fast_ops.h"
#include "npu_api.h"
#include "attn_chain.h"
#include "ln_chain.h"
#include "npu_seq.h"
#include "npu_attn.h"
#include "npu_cosim.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
uint64_t host_mcycle64(void) { return npu_cosim_cycles(); }
#else
uint64_t host_mcycle64(void) { return 0; }
#endif

#ifndef TENSOR_ARENA_SIZE
#define TENSOR_ARENA_SIZE 8000000
#endif

extern "C" void DebugLog(const char* s) { fputs(s, stderr); }

namespace {

const int kSeqLen = 125;
const int kVocab = 30522;
const float kTolerance = 1e-4f;

alignas(16) uint8_t tensor_arena[TENSOR_ARENA_SIZE];
// Static (not malloc'ed) so that, in the non-PIE host binary, the weights sit
// below 4 GB and the simulated NPU can address them with 32 bits.
alignas(16) uint8_t model_buf[48 * 1024 * 1024];

struct Sample {
  std::string name;
  int32_t ids[kSeqLen];
  int32_t mask[kSeqLen];
  bool has_golden;
  float golden[2];
  float actual[2];
};

// xorshift32: deterministic across machines, unlike rand().
uint32_t rng_state = 1;
uint32_t Rng() {
  uint32_t x = rng_state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return rng_state = x;
}

// NPU_SELFTEST_SMALL=1: short jobs (a few thousand NPU cycles each), for
// replaying against a gate-level netlist, where a simulated cycle is slow.
static bool SmallJobs() {
  static const bool small = getenv("NPU_SELFTEST_SMALL") != nullptr;
  return small;
}
// NPU_SELFTEST_FC_PART splits --selftest-fc into parts that can run at the same
// time (netlist replay): "jobs" = the random jobs, "1" / "2" / "5" = that outer
// product case. Unset: everything.
static bool FcPart(int outer_case) {   // -1: the random jobs
  const char* p = getenv("NPU_SELFTEST_FC_PART");
  if (p == nullptr) return true;
  return outer_case < 0 ? strcmp(p, "jobs") == 0 : atoi(p) == outer_case && p[0] != 'j';
}
// 1..9 rows, or all 125 (then `*wide` is cleared: keep the other sizes tiny)
static int SmallRows(bool* wide) {
  if ((Rng() % 3u) == 0) {
    *wide = false;
    return 125;
  }
  *wide = true;
  return 1 + (int)(Rng() % 19u);
}

// [CLS] tokens... [SEP] then padding, like the public cases.
Sample MakeRandomSample(int index) {
  Sample s;
  char name[32];
  snprintf(name, sizeof(name), "random_%d", index);
  s.name = name;
  s.has_golden = false;
  // First one is the worst case (no padding), second the shortest legal one.
  int len;
  if (index == 0) {
    len = kSeqLen;
  } else if (index == 1) {
    len = 2;
  } else {
    len = 2 + (int)(Rng() % (kSeqLen - 1));
  }
  for (int i = 0; i < kSeqLen; ++i) {
    s.mask[i] = i < len ? 1 : 0;
    if (i == 0) {
      s.ids[i] = 101;
    } else if (i == len - 1) {
      s.ids[i] = 102;
    } else if (i < len) {
      s.ids[i] = 1000 + (int32_t)(Rng() % (kVocab - 1000));
    } else {
      s.ids[i] = 0;
    }
  }
  return s;
}

struct DumpCtx {
  std::string dir;  // empty = off
  int until_node = -1;  // stop the run right after this node
  OpTracer* tracer = nullptr;
  const char* label = "";
};

void PrintCosimStats() {
#ifdef HOST_COSIM
  printf("\n[cosim] %llu custom instructions, %llu AXI read beats, "
         "%llu AXI write beats, %llu NPU cycles\n",
         (unsigned long long)npu_cosim_instructions(),
         (unsigned long long)npu_cosim_beats(),
         (unsigned long long)npu_cosim_write_beats(),
         (unsigned long long)npu_cosim_cycles());
  npu_cosim_finish();
#endif
}

void WriteFile(const std::string& path, const void* data, size_t bytes) {
  FILE* f = fopen(path.c_str(), "wb");
  if (f == nullptr) {
    fprintf(stderr, "cannot write %s\n", path.c_str());
    exit(1);
  }
  fwrite(data, 1, bytes, f);
  fclose(f);
}

void DumpHook(void* user, int node, const char* op, const TfLiteEvalTensor* out,
              size_t bytes) {
  DumpCtx* ctx = static_cast<DumpCtx*>(user);
  if (!ctx->dir.empty()) {
    char name[96];
    snprintf(name, sizeof(name), "/n%03d_%s.bin", node, op);
    WriteFile(ctx->dir + name, out->data.data, bytes);
  }
  if (node == ctx->until_node) {
    // Invoke() cannot be interrupted, so report what we have and leave.
    ctx->tracer->Report(ctx->label, true);
    PrintCosimStats();
    printf("\nstopped after node %d (%s)\n", node, op);
    fflush(stdout);
    exit(0);
  }
}

void EmitHeader(const std::string& path, const std::vector<Sample>& all,
                size_t first) {
  FILE* f = fopen(path.c_str(), "w");
  if (f == nullptr) {
    fprintf(stderr, "cannot write %s\n", path.c_str());
    exit(1);
  }
  fprintf(f, "// Generated by host_golden. Same layout as public_testbench.h.\n");
  fprintf(f, "#ifndef PUBLIC_TESTBENCH_H\n#define PUBLIC_TESTBENCH_H\n\n");
  fprintf(f, "#include <stdint.h>\n\n#define PUBLIC_TEST_COUNT 5\n\n");
  for (int which = 0; which < 2; ++which) {
    fprintf(f, "const int32_t %s[5][125] = {\n",
            which == 0 ? "public_input_ids" : "public_attention_mask");
    for (size_t k = 0; k < 5; ++k) {
      const Sample& s = all[first + k];
      fprintf(f, "    {  // %s", s.name.c_str());
      for (int i = 0; i < kSeqLen; ++i) {
        if (i % 16 == 0) fprintf(f, "\n       ");
        fprintf(f, " %d,", (int)(which == 0 ? s.ids[i] : s.mask[i]));
      }
      fprintf(f, "\n    },\n");
    }
    fprintf(f, "};\n\n");
  }
  fprintf(f, "const float public_golden_output[5][2] = {\n");
  for (size_t k = 0; k < 5; ++k) {
    const Sample& s = all[first + k];
    fprintf(f, "    {\n        %.9gf, %.9gf,\n    },\n", s.actual[0],
            s.actual[1]);
  }
  fprintf(f, "};\n\n#endif // PUBLIC_TESTBENCH_H\n");
  fclose(f);
  printf("wrote %s\n", path.c_str());
}

#ifdef HOST_COSIM
// Random dot products against a plain C loop: every length, alignment and
// offset the kernels can produce, with and without reuse of a[].
int NpuSelfTest(int count) {
  static int8_t pool_a[3 * 4096 + 64];
  static int8_t pool_b[3 * 4096 + 64];
  for (size_t i = 0; i < sizeof(pool_a); ++i) {
    pool_a[i] = (int8_t)Rng();
    pool_b[i] = (int8_t)Rng();
  }
  int fail = 0;
  for (int t = 0; t < count && fail < 10; ++t) {
    // Bias towards the interesting lengths, otherwise uniform in 1..2048.
    static const uint32_t kSpecial[] = {1, 2, 3, 4, 5, 63, 64, 65, 125,
                                        511, 512, 513, 1023, 1024, 1025,
                                        2045, 2046, 2047, 2048};
    uint32_t n = (Rng() & 3u) == 0
                     ? kSpecial[Rng() % (sizeof(kSpecial) / sizeof(kSpecial[0]))]
                     : 1 + Rng() % NPU_MAX_N;
    const int8_t* a = pool_a + Rng() % (sizeof(pool_a) - NPU_MAX_N);
    const int32_t offset = (int32_t)(Rng() % 512u) - 256;
    // One fresh call, then a few reusing a[] against different b[].
    const int reuse_calls = (int)(Rng() % 4u);
    for (int r = 0; r <= reuse_calls; ++r) {
      const int8_t* b = pool_b + Rng() % (sizeof(pool_b) - NPU_MAX_N);
      int32_t want = 0;
      for (uint32_t k = 0; k < n; ++k) want += ((int32_t)a[k] + offset) * b[k];
      const int32_t got = npu_dot(a, b, offset, n, r != 0);
      if (got != want) {
        ++fail;
        printf("selftest FAIL: n=%u a%%4=%u b%%4=%u offset=%d reuse=%d "
               "want=%d got=%d\n",
               n, (unsigned)((uintptr_t)a & 3), (unsigned)((uintptr_t)b & 3),
               (int)offset, r, (int)want, (int)got);
      }
    }
  }
  printf("[cosim] selftest: %d cases, %s (%llu instructions, %llu cycles)\n",
         count, fail == 0 ? "ALL PASS" : "FAIL",
         (unsigned long long)npu_cosim_instructions(),
         (unsigned long long)npu_cosim_cycles());
  npu_cosim_finish();
  return fail == 0 ? 0 : 1;
}
// Random FULLY_CONNECTED jobs on the matrix engine against the plain formula:
// every row count, odd weight-row lengths, more than one 512-channel block,
// with and without bias, pointers that straddle 4 KB boundaries.
int NpuFcSelfTest(int count) {
  static int8_t pool_x[125 * 2048 + 8192];
  static int8_t pool_w[640 * 512 + 8192];
  static int32_t pool_b[640 + 2048];
  static int8_t pool_y[125 * 640 + 8192];
  static int8_t want[125 * 640];
  const int kGuard = 96;
  int fail = 0;
  for (int t = 0; t < (FcPart(-1) ? count : 0) && fail < 5; ++t) {
    static const int kAccum[] = {4, 8, 12, 36, 64, 72, 124, 128, 256, 508, 512};
    NpuFcJob j;
    j.rows = (Rng() & 7u) == 0 ? 125 : 1 + (int)(Rng() % 125u);
    j.accum_depth = kAccum[Rng() % (sizeof(kAccum) / sizeof(kAccum[0]))];
    // Keep the weight matrix inside pool_w and the run time reasonable.
    const int max_out = (640 * 512 / j.accum_depth) & ~3;
    j.out_depth = 4 * (1 + (int)(Rng() % 160u));
    if (j.out_depth > max_out) j.out_depth = max_out;
    if (SmallJobs()) {
      bool wide;
      j.rows = SmallRows(&wide);
      static const int kSmallAccum[] = {4, 8, 12, 36, 64, 72};
      j.accum_depth = kSmallAccum[Rng() % (wide ? 6u : 4u)];
      j.out_depth = 4 * (1 + (int)(Rng() % (wide ? 6u : 3u)));
    } else if (t == 0) {  // the largest shape the model uses, 2048-byte rows
      j.rows = 125;
      j.accum_depth = 2048;
      j.out_depth = 16;
    }
    if (t == 1) {  // two blocks of output channels
      j.rows = 7;
      j.accum_depth = 64;
      j.out_depth = 640;
    }
    if (t == 2) {  // SmallJobs: > 256 and <= 512 so rev 13 FLAGS.tbl runs too
      j.rows = SmallJobs() ? 5 : 13;
      j.accum_depth = 16;
      j.out_depth = SmallJobs() ? 280 : 2048;
    }
    if (t == 3 && !SmallJobs()) {  // three blocks, the last one partial
      j.rows = 60;   // (rows x out_depth must fit want[] and pool_y)
      j.accum_depth = 12;
      j.out_depth = 1100;
    }
    int8_t* x = pool_x + 4 * (Rng() % 1024u);
    int8_t* w = pool_w + 4 * (Rng() % 1024u);
    int32_t* b = pool_b + (Rng() % 1024u);
    int8_t* y = pool_y + kGuard + 4 * (Rng() % 1000u);
    for (int i = 0; i < j.rows * j.accum_depth; ++i) x[i] = (int8_t)Rng();
    // rev 8: a quarter of the multi-row jobs have identical input rows and
    // also run with x_broadcast (only row 0 read, into every lane)
    const bool bcast = NPU_REV >= 8 && j.rows > 1 && (Rng() & 3u) == 0;
    if (bcast) {
      for (int r = 1; r < j.rows; ++r) {
        memcpy(x + r * j.accum_depth, x, (size_t)j.accum_depth);
      }
    }
    for (int i = 0; i < j.out_depth * j.accum_depth; ++i) {
      if ((t & 3) == 1) {
        // Skewed small-magnitude weights (~5.2 bits/weight)
        w[i] = (int8_t)((int32_t)(Rng() & 15u) +
                        (int32_t)((Rng() >> 4) & 15u) - 15);
      } else {
        w[i] = (int8_t)Rng();
      }
    }
    for (int i = 0; i < j.out_depth; ++i) {
      b[i] = (int32_t)(Rng() % 2000001u) - 1000000;
    }
    memset(pool_y, 0x5A, sizeof(pool_y));
    j.input = x;
    j.filter = w;
    j.bias = (Rng() & 3u) == 0 ? nullptr : b;
    j.output = y;
#if NPU_REV >= 17
    npu_wcomp_reset();
    if (NPU_WCOMP_ENABLE && (t & 1) == 1) {
      alignas(32) static uint32_t pool_wc[256 * 1024];
      const uint32_t total_wb = (uint32_t)(j.out_depth * j.accum_depth);
      uint32_t hist[256] = {};
      for (uint32_t i = 0; i < total_wb; ++i) ++hist[(uint8_t)w[i]];
      uint32_t hw_words[75];
      uint16_t pack_lut[256];
      npu_wcomp_build_codebook(hist, hw_words, pack_lut);
      for (int i = 0; i < 75; ++i) {
        npu_vec_write(NPU_VEC_WCOMP, (uint32_t)i, hw_words[i]);
      }
      uint32_t wc_used = 0;
      auto reg_slice = [&](const int8_t* sp, uint32_t sb) {
        const void* dummy_p = nullptr;
        uint32_t dummy_b = 0;
        *npu_wcomp_enabled() = true;
        if (npu_wcomp_lookup(sp, sb, &dummy_p, &dummy_b)) return;
        const uint32_t beats = npu_wcomp_encode_slice(
            sp, sb, pack_lut, pool_wc + wc_used,
            (uint32_t)(sizeof(pool_wc) / sizeof(pool_wc[0])) - wc_used);
        if (beats > 0 &&
            npu_wcomp_add(sp, sb, pool_wc + wc_used, beats)) {
          wc_used += beats;
        }
      };
      for (int c0 = 0; c0 < j.out_depth; c0 += NPU_FC_MAX_OUTC) {
        const int outc = j.out_depth - c0 < NPU_FC_MAX_OUTC
                             ? j.out_depth - c0
                             : NPU_FC_MAX_OUTC;
        reg_slice(w + (size_t)c0 * j.accum_depth,
                  (uint32_t)(outc * j.accum_depth));
      }
      static const int kSplitH[] = {8, 4, 2, 1};
      for (int k = 0; k < 4; ++k) {
        const int heads = kSplitH[(k + t) & 3];
        const int depth = j.out_depth / heads;
        if (j.out_depth % heads != 0 ||
            !npu_fc_split_supported(j, heads, depth, y)) {
          continue;
        }
        const uint32_t sb = (uint32_t)(depth * j.accum_depth);
        for (int h = 0; h < heads; ++h) {
          reg_slice(w + (size_t)h * sb, sb);
        }
        break;
      }
      if (wc_used > 0) {
        npu_clean_range_force(pool_wc, (size_t)wc_used * sizeof(uint32_t));
        *npu_wcomp_enabled() = true;
      } else {
        npu_wcomp_reset();
      }
    }
#endif
    j.input_offset = (int32_t)(Rng() % 257u) - 128;
    j.output_multiplier = (Rng() & 1u) ? (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu)
                                       : (int32_t)(Rng() % 0x7FFFFFFFu);
    j.output_shift = -(int)(Rng() % 14u);
    j.output_offset = (int32_t)(Rng() % 256u) - 128;
    j.activation_min = -128;
    j.activation_max = 127;
    if ((Rng() & 3u) == 0) {
      j.activation_min = -128 + (int32_t)(Rng() % 100u);
      j.activation_max = 127 - (int32_t)(Rng() % 100u);
    }
    if (!npu_fc_supported(j)) {
      printf("selftest-fc: generated an unsupported job\n");
      return 1;
    }
    for (int r = 0; r < j.rows; ++r) {
      for (int c = 0; c < j.out_depth; ++c) {
        int32_t acc = 0;
        for (int d = 0; d < j.accum_depth; ++d) {
          acc += w[c * j.accum_depth + d] *
                 (x[r * j.accum_depth + d] + j.input_offset);
        }
        if (j.bias != nullptr) acc += j.bias[c];
        acc = tflite::MultiplyByQuantizedMultiplier(acc, j.output_multiplier,
                                                    j.output_shift);
        acc += j.output_offset;
        if (acc < j.activation_min) acc = j.activation_min;
        if (acc > j.activation_max) acc = j.activation_max;
        want[r * j.out_depth + c] = (int8_t)acc;
      }
    }
    // With x_broadcast the rows after the first are overwritten while the
    // job runs: the NPU must not read them (nor did the CPU write them back).
    static int8_t x_keep[125 * 2048];
    auto run_bcast = [&](const std::function<void()>& job_fn) {
      if (!bcast) { job_fn(); return; }
      const size_t rest = (size_t)(j.rows - 1) * j.accum_depth;
      memcpy(x_keep, x + j.accum_depth, rest);
      for (size_t i = 0; i < rest; ++i) x[j.accum_depth + i] = (int8_t)Rng();
      j.x_broadcast = true;
      job_fn();
      j.x_broadcast = false;
      memcpy(x + j.accum_depth, x_keep, rest);
    };
    run_bcast([&] { npu_fc_run(j); });
    const int n = j.rows * j.out_depth;
    int bad = memcmp(y, want, (size_t)n) != 0;
    for (int8_t* p = pool_y; p < pool_y + sizeof(pool_y); ++p) {
      if ((p < y || p >= y + n) && *p != 0x5A) bad = 2;
    }
    if (bad) {
      ++fail;
      int first = 0;
      while (first < n && y[first] == want[first]) ++first;
      printf("selftest-fc FAIL (%s): rows=%d accum=%d out=%d bias=%d in_off=%d "
             "mult=%d shift=%d out_off=%d act=[%d,%d] first bad index %d "
             "(row %d, channel %d) want=%d got=%d\n",
             bad == 2 ? "wrote outside the output" : "wrong value", j.rows,
             j.accum_depth, j.out_depth, j.bias != nullptr, (int)j.input_offset,
             (int)j.output_multiplier, j.output_shift, (int)j.output_offset,
             (int)j.activation_min, (int)j.activation_max, first,
             first / j.out_depth, first % j.out_depth,
             first < n ? want[first] : 0, first < n ? y[first] : 0);
    }
#if NPU_REV >= 2
    // By-products and output options of the same job.
    static int32_t col_sums[NPU_FC_MAX_OUTC];
    const char* what = nullptr;
    if (j.out_depth <= NPU_FC_MAX_OUTC) {
      // column sums left behind by the run above
      npu_read_colsums(j.out_depth, col_sums);
      for (int c = 0; c < j.out_depth && what == nullptr; ++c) {
        int32_t s = 0;
        for (int r = 0; r < j.rows; ++r) s += want[r * j.out_depth + c];
        if (s != col_sums[c]) what = "column sums";
      }
      // column sums only: nothing may be written
      memset(pool_y, 0x5A, sizeof(pool_y));
      memset(col_sums, 0, sizeof(col_sums));
      npu_fc_run_colsums(j, col_sums);
      for (int c = 0; c < j.out_depth && what == nullptr; ++c) {
        int32_t s = 0;
        for (int r = 0; r < j.rows; ++r) s += want[r * j.out_depth + c];
        if (s != col_sums[c]) what = "column sums (sums only)";
      }
      for (int8_t* p = pool_y; p < pool_y + sizeof(pool_y); ++p) {
        if (*p != 0x5A && what == nullptr) what = "sums-only run wrote memory";
      }
#if NPU_REV >= 16
      if (what == nullptr) {
        const int32_t p_term = (int32_t)(Rng() % 511u) - 255;
        const int32_t v_term = (int32_t)(Rng() % 65535u) - 32767;
        const int32_t cmult = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
        const int cshift = -(int)(Rng() % 20u);
        const int32_t coff = (int32_t)(Rng() % 256u) - 128;
        if (npu_csreq_supported(j.out_depth, p_term, v_term, cmult, cshift,
                                coff, -128, 127, y)) {
          memset(pool_y, 0x5A, sizeof(pool_y));
          npu_csreq_run(j.out_depth, p_term, v_term, cmult, cshift, coff, -128,
                        127, y);
          for (int c = 0; c < j.out_depth && what == nullptr; ++c) {
            int32_t prod = (col_sums[c] + v_term) * p_term;
            int32_t qv =
                tflite::MultiplyByQuantizedMultiplier(prod, cmult, cshift) +
                coff;
            if (qv < -128) qv = -128;
            if (qv > 127) qv = 127;
            if (y[c] != (int8_t)qv) what = "OP_CSREQ output";
          }
          for (int8_t* p = pool_y; p < pool_y + sizeof(pool_y); ++p) {
            if ((p < y || p >= y + j.out_depth) && *p != 0x5A &&
                what == nullptr) {
              what = "OP_CSREQ wrote outside output";
            }
          }
        }
      }
#endif
    }
    // head by head, plain and transposed
    static const int kHeads[] = {8, 4, 2, 1};
    for (int k = 0; k < 4 && what == nullptr; ++k) {
      const int heads = kHeads[(k + t) & 3];
      const int depth = j.out_depth / heads;
      if (j.out_depth % heads != 0 ||
          !npu_fc_split_supported(j, heads, depth, y)) {
        continue;
      }
      for (int transposed = 0; transposed < 2 && what == nullptr; ++transposed) {
        memset(pool_y, 0x5A, sizeof(pool_y));
        npu_fc_run_split(j, heads, depth, y, transposed != 0);
        for (int h = 0; h < heads && what == nullptr; ++h) {
          for (int r = 0; r < j.rows && what == nullptr; ++r) {
            for (int d = 0; d < depth; ++d) {
              const int8_t got =
                  transposed ? y[(h * depth + d) * j.rows + r]
                             : y[(h * j.rows + r) * depth + d];
              if (got != want[r * j.out_depth + h * depth + d]) {
                what = transposed ? "transposed head-split output"
                                  : "head-split output";
                break;
              }
            }
          }
        }
        for (int8_t* p = pool_y; p < pool_y + sizeof(pool_y); ++p) {
          if ((p < y || p >= y + n) && *p != 0x5A && what == nullptr) {
            what = "head-split run wrote outside the output";
          }
        }
      }
      break;  // one factorisation per job is enough
    }
#if NPU_REV >= 5
    // The output as the x of a second layer, kept in the X store
    // (npu_fc_run_to_x, then npu_fc_run with x_in_store); that layer's
    // result written out, or kept in the Y store and written by
    // npu_ystore_flush().
    if (what == nullptr && npu_fc_to_x_supported(j)) {
      static int8_t pool_w2[16 * 2048 + 64];
      static int32_t pool_b2[16];
      static int8_t want2[125 * 16];
      NpuFcJob j2 = j;
      j2.input = nullptr;
      j2.accum_depth = j.out_depth;
      j2.out_depth = 4 * (1 + (int)(Rng() % 4u));
      j2.filter = pool_w2 + 4 * (Rng() % 16u);
      int8_t* w2 = const_cast<int8_t*>(j2.filter);
      for (int i = 0; i < j2.out_depth * j2.accum_depth; ++i) w2[i] = (int8_t)Rng();
      for (int i = 0; i < j2.out_depth; ++i) {
        pool_b2[i] = (int32_t)(Rng() % 2000001u) - 1000000;
      }
      j2.bias = (Rng() & 3u) == 0 ? nullptr : pool_b2;
      j2.input_offset = (int32_t)(Rng() % 257u) - 128;
      j2.output_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
      j2.output_shift = -(int)(Rng() % 14u);
      j2.output_offset = (int32_t)(Rng() % 256u) - 128;
      j2.activation_min = -128;
      j2.activation_max = 127;
      j2.output = y;
      for (int r = 0; r < j.rows; ++r) {
        for (int c = 0; c < j2.out_depth; ++c) {
          int32_t acc = 0;
          for (int d = 0; d < j2.accum_depth; ++d) {
            acc += w2[c * j2.accum_depth + d] *
                   (want[r * j.out_depth + d] + j2.input_offset);
          }
          if (j2.bias != nullptr) acc += j2.bias[c];
          acc = tflite::MultiplyByQuantizedMultiplier(
              acc, j2.output_multiplier, j2.output_shift);
          acc += j2.output_offset;
          if (acc < -128) acc = -128;
          if (acc > 127) acc = 127;
          want2[r * j2.out_depth + c] = (int8_t)acc;
        }
      }
      const int n2 = j.rows * j2.out_depth;
      for (int keep = 0; keep < 2 && what == nullptr; ++keep) {
        memset(pool_y, 0x5A, sizeof(pool_y));
        npu_fc_run_to_x(j);
        for (int8_t* p = pool_y; p < pool_y + sizeof(pool_y); ++p) {
          if (*p != 0x5A && what == nullptr) what = "to_x run wrote memory";
        }
        if (keep) {
          npu_fc_run(j2, /*keep_y=*/true, /*x_in_store=*/true);
          for (int8_t* p = pool_y; p < pool_y + sizeof(pool_y); ++p) {
            if (*p != 0x5A && what == nullptr) what = "keep_y run wrote memory";
          }
          npu_ystore_flush(y, j.rows, j2.out_depth);
        } else {
          npu_fc_run(j2, false, /*x_in_store=*/true);
        }
        if (what == nullptr && memcmp(y, want2, (size_t)n2) != 0) {
          what = keep ? "x from the X store, Y store flushed"
                      : "x from the X store";
        }
        for (int8_t* p = pool_y; p < pool_y + sizeof(pool_y); ++p) {
          if ((p < y || p >= y + n2) && *p != 0x5A && what == nullptr) {
            what = "X store chain wrote outside the output";
          }
        }
      }
    }
#endif  // NPU_REV >= 5
#if NPU_REV >= 6
    // The same layer with a residual ADD in its epilogue (npu_fc_run_resadd):
    // z = requant(t_y[y] + t_res[res]) with random tables and parameters, the
    // row sums of z, and the sums-only form (nothing written).
    {
      static int8_t pool_r[125 * 512 + 64] __attribute__((aligned(32)));
      static int32_t t_y[256] __attribute__((aligned(32)));
      static int32_t t_res[256] __attribute__((aligned(32)));
      static int8_t want_z[125 * 512];
      int8_t* res = pool_r + 4 * (Rng() % 16u);
      if (what == nullptr && npu_fc_resadd_supported(j, res, y)) {
        for (int i = 0; i < n; ++i) res[i] = (int8_t)Rng();
        const int32_t range = 1 << (10 + Rng() % 12u);
        for (int i = 0; i < 256; ++i) {
          t_y[i] = (int32_t)(Rng() % (uint32_t)(2 * range)) - range;
          t_res[i] = (int32_t)(Rng() % (uint32_t)(2 * range)) - range;
        }
        NpuStage add;
        add.multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
        add.shift = -(int)(Rng() % 20u);
        add.output_offset = (int32_t)(Rng() % 256u) - 128;
        add.activation_min = -128;
        add.activation_max = 127;
        if ((Rng() & 3u) == 0) {
          add.activation_min = -128 + (int32_t)(Rng() % 100u);
          add.activation_max = 127 - (int32_t)(Rng() % 100u);
        }
        add.off_a = add.off_b = 0;
        static int32_t want_rs[125];
        for (int r = 0; r < j.rows; ++r) {
          want_rs[r] = 0;
          for (int c = 0; c < j.out_depth; ++c) {
            const int i = r * j.out_depth + c;
            int32_t v = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
                            t_y[(uint8_t)want[i]] + t_res[(uint8_t)res[i]],
                            add.multiplier, add.shift) +
                        add.output_offset;
            if (v < add.activation_min) v = add.activation_min;
            if (v > add.activation_max) v = add.activation_max;
            want_z[i] = (int8_t)v;
            want_rs[r] += v;
          }
        }
        static int32_t rs[125];
        // Passes 2 and 3 (rev 11): the residual is taken from the residual
        // store, where the first pass loaded it; its bytes in memory are
        // overwritten first, to see that they are not read again.
        const int passes = NPU_REV >= 11 ? 4 : 2;
        for (int pass = 0; pass < passes && what == nullptr; ++pass) {
          const int only = pass & 1;
          const bool in_store = pass >= 2;
          if (pass == 2) {
            for (int i = 0; i < n; ++i) res[i] = (int8_t)Rng();
          }
          memset(pool_y, 0x5A, sizeof(pool_y));
          run_bcast([&] {
            npu_fc_run_resadd(j, false, res, t_y, t_res, add, y, only != 0,
                              in_store);
          });
          if (!only && memcmp(y, want_z, (size_t)n) != 0) {
            what = in_store ? "residual ADD, residual from its store"
                            : "residual ADD";
          }
          for (int8_t* p = pool_y; p < pool_y + sizeof(pool_y); ++p) {
            if ((only || p < y || p >= y + n) && *p != 0x5A && what == nullptr) {
              what = "residual ADD wrote outside the output";
            }
          }
          npu_read_rowsums(j.rows, rs);
          if (what == nullptr && memcmp(rs, want_rs, sizeof(int32_t) * j.rows) != 0) {
            what = only ? "residual ADD row sums (sums only)"
                        : "residual ADD row sums";
          }
        }
#if NPU_REV >= 12
        // rev 12: z is kept in the Y store (nothing written), then a
        // SQUARED_DIFFERENCE of z and one value per row, row sums only, reads
        // it there (store_writeback): the NPU writes z to memory during that
        // pass, the sums are those of the squares, and z is still in the
        // store afterwards.
        if (what == nullptr) {
          static int8_t rowv[125 + 3] __attribute__((aligned(32)));
          static int8_t want_sq[125 * 512];
          static fastops::ScaleTables sq_tables;
          for (int r = 0; r < j.rows; ++r) rowv[r] = (int8_t)Rng();
          tflite::ArithmeticParams sp = {};
          sp.input1_offset = (int32_t)(Rng() % 257u) - 128;
          sp.input2_offset = (int32_t)(Rng() % 257u) - 128;
          sp.output_offset = (int32_t)(Rng() % 256u) - 128;
          sp.quantized_activation_min = -128;
          sp.quantized_activation_max = 127;
          sp.output_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
          sp.left_shift = 7;
          sp.input1_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
          sp.input2_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
          sp.input1_shift = -(int)(Rng() % 3u);
          sp.input2_shift = -(int)(Rng() % 3u);
          sp.output_shift = -(int)(Rng() % 20u);
          fastops::BuildScaleTables(sp, &sq_tables);
          const bool z_first = (Rng() & 1u) != 0;
          fastops::Geometry sg;
          sg.rows = j.rows;
          sg.cols = j.out_depth;
          sg.kind1 = z_first ? fastops::kFull : fastops::kRow;
          sg.kind2 = z_first ? fastops::kRow : fastops::kFull;
          const fastops::AddLike sf = {sp, sq_tables, fastops::kSquaredDifference};
          fastops::Run(sg, j.rows, z_first ? want_z : rowv, false,
                       z_first ? rowv : want_z, false, want_sq, sf);
          NpuEwJob e;
          e.op = NPU_OP_SQDIFF;
          e.in1 = z_first ? nullptr : rowv;
          e.kind1 = static_cast<int>(sg.kind1);
          e.in2 = z_first ? rowv : nullptr;
          e.kind2 = static_cast<int>(sg.kind2);
          e.out = y;
          e.rows = j.rows;
          e.cols = j.out_depth;
          e.table1 = sq_tables.t1;
          e.table2 = sq_tables.t2;
          e.mul_off1 = 0;
          e.mul_off2 = 0;
          e.output_multiplier = sp.output_multiplier;
          e.output_shift = sp.output_shift;
          e.output_offset = sp.output_offset;
          e.activation_min = -128;
          e.activation_max = 127;
          e.sums_only = true;
          e.store_operand = z_first ? 1 : 2;
          e.store_writeback = true;
          if (npu_ew_supported(e)) {
            memset(pool_y, 0x5A, sizeof(pool_y));
            run_bcast([&] {
              npu_fc_run_resadd(j, false, res, t_y, t_res, add, y, true,
                                /*res_in_store=*/true);
            });
            for (int8_t* p = pool_y; p < pool_y + sizeof(pool_y); ++p) {
              if (*p != 0x5A && what == nullptr) what = "kept z, yet memory written";
            }
            npu_ew_run(e);
            if (what == nullptr && memcmp(y, want_z, (size_t)n) != 0) {
              what = "z written during the SQDIFF pass";
            }
            for (int8_t* p = pool_y; p < pool_y + sizeof(pool_y); ++p) {
              if ((p < y || p >= y + n) && *p != 0x5A && what == nullptr) {
                what = "SQDIFF from the store wrote outside z";
              }
            }
            npu_read_rowsums(j.rows, rs);
            for (int r = 0; r < j.rows && what == nullptr; ++r) {
              int32_t sum = 0;
              for (int c = 0; c < j.out_depth; ++c) sum += want_sq[r * j.out_depth + c];
              if (sum != rs[r]) what = "SQDIFF from the store, row sums";
            }
            // z must still be in the store
            memset(pool_y, 0x5A, sizeof(pool_y));
            npu_ystore_flush(y, j.rows, j.out_depth);
            if (what == nullptr && memcmp(y, want_z, (size_t)n) != 0) {
              what = "SQDIFF from the store changed the store";
            }
          }
        }
#endif
      }
    }
#endif  // NPU_REV >= 6
    if (what != nullptr) {
      ++fail;
      printf("selftest-fc FAIL (%s): rows=%d accum=%d out=%d\n", what, j.rows,
             j.accum_depth, j.out_depth);
    }
#endif  // NPU_REV >= 2
  }
#if NPU_REV >= 18
  // rev 18: FFN1 active-channel compaction (compact_x) + FFN2 outer-product
  // zero-channel skipping (f_outer), covering K == 0, K % 4 != 0, K <= 1024,
  // 1024 < K <= 1536, and K > 1536 (overflow fallback), with npu_fc_run and
  // npu_fc_run_resadd.
  if (fail == 0) {
    alignas(32) static int8_t outer_x[125 * 512];
    alignas(32) static int8_t outer_w1[2048 * 512];
    alignas(32) static int32_t outer_b1[2048];
    alignas(32) static int8_t outer_h[125 * 2048];
    alignas(32) static int8_t outer_w2[512 * 2048];
    alignas(32) static int8_t outer_wt2[2048 * 512];
    alignas(32) static int32_t outer_b2[512];
    alignas(32) static int8_t outer_res[125 * 512];
    alignas(32) static int32_t outer_ty[256];
    alignas(32) static int32_t outer_tr[256];
    static int8_t outer_want[125 * 512];
    static int8_t outer_want_z[125 * 512];
    static int32_t outer_want_rs[125];
    static int32_t outer_rs[125];
    static const int kRowsTab[8] = {1, 2, 17, 64, 125, 124, 125, 125};
    static const int kOut1Tab[8] = {1540, 2048, 2048, 1800, 2048, 2048, 2048, 2048};
    static const int kOut2Tab[8] = {512, 260, 512, 388, 512, 132, 512, 512};
    // Thresholds controlling active channel fraction (~0%, tiny, ~35%, ~62%, ~90%)
    static const int kTargetActive[8] = {0, 3, 7, 500, 1024, 1325, 1536, 1900};

    npu_wcomp_reset();
    for (int oc = 0; oc < 8 && fail < 5; ++oc) {
      npu_outer_reset();
      // NPU_SELFTEST_SMALL (netlist replay, where a simulated cycle is slow):
      // only the cases with K tiny, ~35 % and > 1536 (overflow fallback),
      // with d_mid kept (the overflow needs it) but few rows, a short x row
      // and a narrow output. (K == 1536 exactly, case 6, runs in the full
      // co-simulation self-test.)
      if (SmallJobs() && oc != 1 && oc != 2 && oc != 5) continue;
      if (!FcPart(oc)) continue;
      const int rows = SmallJobs() && kRowsTab[oc] > 3 ? 3 : kRowsTab[oc];
      const int d_in = SmallJobs() ? 4 * (1 + (int)(Rng() % 4u))
                                   : 4 * (1 + (int)(Rng() % 128u));
      const int d_mid = kOut1Tab[oc];
      // (small, case 2: three tiles of 128 outputs, the last one partial, and
      // active channels in groups, for the merged reads and the two banks)
      const int d_out = SmallJobs() && kOut2Tab[oc] > 36 ? (oc == 2 ? 260 : 36)
                                                         : kOut2Tab[oc];
      const int8_t zval = (oc == 1) ? 0 : (oc == 2 ? 42 : -128);

      for (int i = 0; i < rows * d_in; ++i) outer_x[i] = (int8_t)Rng();
      for (int i = 0; i < d_mid * d_in; ++i) {
        outer_w1[i] = (int8_t)((int32_t)(Rng() & 15u) - 8);
      }
      npu_wcomp_reset();
      if (NPU_WCOMP_ENABLE && (oc & 1) == 1) {
        alignas(32) static uint32_t outer_wc_pool[512 * 1024];
        uint32_t hist[256] = {};
        const uint32_t total_b = (uint32_t)(d_mid * d_in);
        for (uint32_t i = 0; i < total_b; ++i) ++hist[(uint8_t)outer_w1[i]];
        uint32_t hw_words[75];
        uint16_t pack_lut[256];
        npu_wcomp_build_codebook(hist, hw_words, pack_lut);
        for (int i = 0; i < 75; ++i) {
          npu_vec_write(NPU_VEC_WCOMP, (uint32_t)i, hw_words[i]);
        }
        uint32_t used = 0;
        for (int c0 = 0; c0 < d_mid; c0 += NPU_FC_MAX_OUTC) {
          const int outc = d_mid - c0 < NPU_FC_MAX_OUTC ? d_mid - c0 : NPU_FC_MAX_OUTC;
          const uint32_t sb = (uint32_t)(outc * d_in);
          const uint32_t beats = npu_wcomp_encode_slice(
              outer_w1 + (size_t)c0 * d_in, sb, pack_lut,
              outer_wc_pool + used,
              (uint32_t)(sizeof(outer_wc_pool) / sizeof(outer_wc_pool[0])) - used);
          if (beats > 0 && beats < (sb >> 2) &&
              npu_wcomp_add(outer_w1 + (size_t)c0 * d_in, sb,
                            outer_wc_pool + used, beats)) {
            used += beats;
          }
        }
        if (used > 0) {
          npu_clean_range_force(outer_wc_pool, (size_t)used * sizeof(uint32_t));
          *npu_wcomp_enabled() = true;
        }
      }
      // Control active channels via bias of layer 1 + activation clamp at zval.
      // Case 6 tests K=1536 in S_OUTER (block 0 <= 368, blocks 1..3 dense);
      // Case 7 tests b=0 early dense switch (>368 in block 0);
      // Case 5 tests b=3 act_overflow fallback (block 0 sparse, blocks 1..3 all active -> >1536).
      const int target_k = kTargetActive[oc];
      for (int c = 0; c < d_mid; ++c) {
        bool keep = (c * target_k) / d_mid != ((c + 1) * target_k) / d_mid;
        if (SmallJobs() && oc == 2) {
          keep = (c % 211) < 7;
        } else if (oc == 5) {
          keep = (c < 512) ? (c < 200) : (c < 1900);  // 200 + 1388 = 1588 > 1536 (b=3 overflow)
        } else if (oc == 6) {
          keep = (c < 512) ? (c < 360) : (c < 512 + 1176);  // 360 + 1176 = 1536 in S_OUTER
        }
        outer_b1[c] = keep ? 50000 : -500000;
      }

      NpuFcJob j1;
      j1.input = outer_x;
      j1.filter = outer_w1;
      j1.bias = outer_b1;
      j1.output = outer_h;
      j1.rows = rows;
      j1.accum_depth = d_in;
      j1.out_depth = d_mid;
      j1.input_offset = (int32_t)(Rng() % 257u) - 128;
      j1.output_multiplier = 0x40000000;
      j1.output_shift = -8;
      j1.output_offset = zval;
      j1.activation_min = zval;
      j1.activation_max = 127;

      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < d_mid; ++c) {
          int32_t acc = outer_b1[c];
          for (int d = 0; d < d_in; ++d) {
            acc += outer_w1[c * d_in + d] *
                   (outer_x[r * d_in + d] + j1.input_offset);
          }
          acc = tflite::MultiplyByQuantizedMultiplier(
              acc, j1.output_multiplier, j1.output_shift);
          acc += j1.output_offset;
          if (acc < j1.activation_min) acc = j1.activation_min;
          if (acc > j1.activation_max) acc = j1.activation_max;
          outer_h[r * d_mid + c] = (int8_t)acc;
        }
      }

      for (int c = 0; c < d_out; ++c) {
        outer_b2[c] = (int32_t)(Rng() % 200001u) - 100000;
        for (int d = 0; d < d_mid; ++d) {
          const int8_t wv = (int8_t)Rng();
          outer_w2[c * d_mid + d] = wv;
          outer_wt2[npu_outer_offset(c, d, d_mid)] = wv;
        }
      }
      npu_clean_range_force(outer_wt2, npu_outer_bytes(d_out, d_mid));
      npu_outer_add(outer_w2, d_out, d_mid, outer_wt2);

      int8_t* y_out = pool_y + kGuard;
      NpuFcJob j2;
      j2.input = nullptr;
      j2.filter = outer_w2;
      j2.bias = (oc & 1) ? outer_b2 : nullptr;
      j2.output = y_out;
      j2.rows = rows;
      j2.accum_depth = d_mid;
      j2.out_depth = d_out;
      j2.input_offset = -(int32_t)zval;
      j2.output_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
      j2.output_shift = -(int)(Rng() % 12u);
      j2.output_offset = (int32_t)(Rng() % 256u) - 128;
      j2.activation_min = -128;
      j2.activation_max = 127;

      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < d_out; ++c) {
          int32_t acc = j2.bias ? j2.bias[c] : 0;
          for (int d = 0; d < d_mid; ++d) {
            acc += outer_w2[c * d_mid + d] *
                   (outer_h[r * d_mid + d] + j2.input_offset);
          }
          acc = tflite::MultiplyByQuantizedMultiplier(
              acc, j2.output_multiplier, j2.output_shift);
          acc += j2.output_offset;
          if (acc < -128) acc = -128;
          if (acc > 127) acc = 127;
          outer_want[r * d_out + c] = (int8_t)acc;
        }
      }

      // 1) Test compact_x -> npu_fc_run(f_outer)
      memset(pool_y, 0x5A, sizeof(pool_y));
      const bool did_c1 = npu_fc_run_to_x(j1, /*x_in_store=*/false,
                                          /*compact_x=*/true, zval);
      j2.x_compacted = did_c1;
      npu_fc_run(j2, /*keep_y=*/false, /*x_in_store=*/true);
      if (memcmp(y_out, outer_want, (size_t)(rows * d_out)) != 0) {
        ++fail;
        int idx = 0;
        while (idx < rows * d_out && y_out[idx] == outer_want[idx]) ++idx;
        printf("selftest-fc FAIL (outer fc_run): case=%d rows=%d mid=%d out=%d "
               "compacted=%d idx=%d want=%d got=%d\n",
               oc, rows, d_mid, d_out, (int)did_c1, idx,
               (int)outer_want[idx], (int)y_out[idx]);
      }

      // 2) Test compact_x -> npu_fc_run_resadd(f_outer)
      for (int i = 0; i < rows * d_out; ++i) outer_res[i] = (int8_t)Rng();
      for (int i = 0; i < 256; ++i) {
        outer_ty[i] = (int32_t)(Rng() % 65536u) - 32768;
        outer_tr[i] = (int32_t)(Rng() % 65536u) - 32768;
      }
      NpuStage add_s;
      add_s.multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
      add_s.shift = -(int)(Rng() % 12u);
      add_s.output_offset = (int32_t)(Rng() % 256u) - 128;
      add_s.activation_min = -128;
      add_s.activation_max = 127;
      add_s.off_a = add_s.off_b = 0;
      for (int r = 0; r < rows; ++r) {
        outer_want_rs[r] = 0;
        for (int c = 0; c < d_out; ++c) {
          const int i = r * d_out + c;
          int32_t v = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
                          outer_ty[(uint8_t)outer_want[i]] +
                              outer_tr[(uint8_t)outer_res[i]],
                          add_s.multiplier, add_s.shift) +
                      add_s.output_offset;
          if (v < -128) v = -128;
          if (v > 127) v = 127;
          outer_want_z[i] = (int8_t)v;
          outer_want_rs[r] += v;
        }
      }
      memset(pool_y, 0x5A, sizeof(pool_y));
      const bool did_c2 = npu_fc_run_to_x(j1, /*x_in_store=*/false,
                                          /*compact_x=*/true, zval);
      j2.x_compacted = did_c2;
      npu_fc_run_resadd(j2, /*x_in_store=*/true, outer_res, outer_ty, outer_tr,
                        add_s, y_out, /*sums_only=*/false,
                        /*res_in_store=*/false);
      npu_read_rowsums(rows, outer_rs);
      if (memcmp(y_out, outer_want_z, (size_t)(rows * d_out)) != 0 ||
          memcmp(outer_rs, outer_want_rs, sizeof(int32_t) * rows) != 0) {
        ++fail;
        printf("selftest-fc FAIL (outer resadd): case=%d rows=%d mid=%d out=%d "
               "compacted=%d\n",
               oc, rows, d_mid, d_out, (int)did_c2);
      }
    }
    npu_outer_reset();
  }
#endif
#if NPU_REV >= 17
  npu_wcomp_reset();
#endif
  printf("[cosim] selftest-fc: %d jobs, %s (%llu NPU cycles, %llu write beats)\n",
         count, fail == 0 ? "ALL PASS" : "FAIL",
         (unsigned long long)npu_cosim_cycles(),
         (unsigned long long)npu_cosim_write_beats());
  npu_cosim_finish();
  return fail == 0 ? 0 : 1;
}
// The two uses of the NPU that the kernels make outside the job types above:
//  - row copies (GATHER, npu_copy_*): every byte value, every row length, rows
//    picked anywhere in a table;
//  - requantization of ready-made 32-bit products (BATCH_MATMUL with a uniform
//    lhs): one row, four zero weights per channel, the products as bias.
int NpuCopySelfTest(int count) {
  static int8_t table[64 * 512 + 64];
  static int8_t pool_y[16 * 512 + 8192];
  static int32_t products[NPU_FC_MAX_OUTC + 64];
  static int8_t want[16 * 512];
  const int kGuard = 96;
  int fail = 0;
  for (int t = 0; t < count && fail < 5; ++t) {
    // ---- copies ----
    const int cols = t == 0 ? 512 : 4 * (1 + (int)(Rng() % 128u));
    const int rows = 1 + (int)(Rng() % 16u);
    const int table_rows = (int)(sizeof(table) - 64) / cols;
    int8_t* base = table + 4 * (Rng() % 16u);
    for (int i = 0; i < table_rows * cols; ++i) {
      // the first test holds every byte value in every row, twice
      base[i] = t == 0 ? (int8_t)(i & 255) : (int8_t)Rng();
    }
    int8_t* y = pool_y + kGuard + 4 * (Rng() % 1000u);
    memset(pool_y, 0x5A, sizeof(pool_y));
    if (!npu_copy_supported(cols, y) || !npu_copy_source_ok(base)) {
      printf("selftest-copy: generated an unsupported copy\n");
      return 1;
    }
    npu_copy_begin(cols, y, (size_t)rows * cols);
    for (int r = 0; r < rows; ++r) {
      const int pick = (int)(Rng() % (uint32_t)table_rows);
      memcpy(want + r * cols, base + pick * cols, (size_t)cols);
      npu_copy_row(base + pick * cols, y + r * cols);
    }
    const int n = rows * cols;
    int bad = memcmp(y, want, (size_t)n) != 0;
    for (int8_t* p = pool_y; p < pool_y + sizeof(pool_y); ++p) {
      if ((p < y || p >= y + n) && *p != 0x5A) bad = 2;
    }
    if (bad) {
      ++fail;
      int first = 0;
      while (first < n && y[first] == want[first]) ++first;
      printf("selftest-copy FAIL (%s): rows=%d cols=%d first bad index %d "
             "want=%d got=%d\n",
             bad == 2 ? "wrote outside the output" : "wrong value", rows, cols,
             first, first < n ? want[first] : 0, first < n ? y[first] : 0);
    }

    // ---- requantization of products ----
    NpuFcJob j;
    const int8_t* zeros = reinterpret_cast<const int8_t*>(npu_zero_bias());
    int32_t* b = products + (Rng() % 64u);
    j.input = zeros;
    j.filter = zeros;
    j.bias = b;
    j.rows = 1;
    j.accum_depth = 4;
    j.out_depth = t == 1 ? NPU_FC_MAX_OUTC : 4 * (1 + (int)(Rng() % 128u));
    j.input_offset = 0;
    j.output_multiplier =
        (Rng() & 1u) ? (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu)
                     : (int32_t)(Rng() % 0x7FFFFFFFu);
    j.output_shift = -(int)(Rng() % 20u);
    j.output_offset = (int32_t)(Rng() % 256u) - 128;
    j.activation_min = -128;
    j.activation_max = 127;
    y = pool_y + kGuard + 4 * (Rng() % 1000u);
    j.output = y;
    memset(pool_y, 0x5A, sizeof(pool_y));
    // products of every size: a few bits up to the whole int32 range
    const int bits = 8 + (int)(Rng() % 25u);
    for (int i = 0; i < j.out_depth; ++i) {
      const uint32_t v = bits >= 32 ? Rng() : (Rng() & ((1u << bits) - 1u));
      b[i] = (int32_t)(v - (bits >= 32 ? 0u : (1u << (bits - 1))));
      int32_t acc = tflite::MultiplyByQuantizedMultiplier(
          b[i], j.output_multiplier, j.output_shift);
      acc += j.output_offset;
      if (acc < j.activation_min) acc = j.activation_min;
      if (acc > j.activation_max) acc = j.activation_max;
      want[i] = (int8_t)acc;
    }
    if (!npu_fc_supported(j)) {
      printf("selftest-copy: generated an unsupported requant job\n");
      return 1;
    }
    npu_clean_range(b, sizeof(int32_t) * (size_t)j.out_depth);
    npu_clean_range(zeros, sizeof(int32_t) * NPU_FC_MAX_OUTC);
    npu_fc_run(j);
    bad = memcmp(y, want, (size_t)j.out_depth) != 0;
    for (int8_t* p = pool_y; p < pool_y + sizeof(pool_y); ++p) {
      if ((p < y || p >= y + j.out_depth) && *p != 0x5A) bad = 2;
    }
    if (bad) {
      ++fail;
      int first = 0;
      while (first < j.out_depth && y[first] == want[first]) ++first;
      printf("selftest-copy FAIL (requant, %s): out=%d mult=%d shift=%d "
             "out_off=%d bits=%d first bad index %d product=%d want=%d got=%d\n",
             bad == 2 ? "wrote outside the output" : "wrong value", j.out_depth,
             (int)j.output_multiplier, j.output_shift, (int)j.output_offset,
             bits, first, first < j.out_depth ? (int)b[first] : 0,
             first < j.out_depth ? want[first] : 0,
             first < j.out_depth ? y[first] : 0);
    }
  }
  printf("[cosim] selftest-copy: %d rounds, %s (%llu NPU cycles, %llu write "
         "beats)\n",
         count, fail == 0 ? "ALL PASS" : "FAIL",
         (unsigned long long)npu_cosim_cycles(),
         (unsigned long long)npu_cosim_write_beats());
  npu_cosim_finish();
  return fail == 0 ? 0 : 1;
}
// A whole attention head inside the NPU against the software chain:
// scores by the plain formula, a random 256-entry table, the REFERENCE
// tflite::reference_ops::Softmax, and the context by the plain formula.
int NpuAttnSelfTest(int count) {
  static int8_t pool_q[125 * 128 + 8192];
  static int8_t pool_k[125 * 128 + 8192];
  static int8_t pool_v[128 * 128 + 8192];
  static int8_t pool_y[125 * 128 + 8192];
  static int8_t scores[125 * 125], probs[125 * 125], want[125 * 128];
  static int8_t lut[256];
  static int32_t exp_acc[256], exp_0[256];
  static int8_t fcopy_out[125 * 512] __attribute__((aligned(32)));
  int uniform_heads = 0, sums_heads = 0;
  const int kGuard = 96;
  int fail = 0;
  for (int t = 0; t < count && fail < 5; ++t) {
    NpuAttnJob j;
    j.rows = (Rng() & 3u) == 0 ? 125 : 1 + (int)(Rng() % 125u);
    j.keys = 4 + (int)(Rng() % 122u);
    j.depth = 4 * (1 + (int)(Rng() % 32u));
    j.v_rows = 4 * (1 + (int)(Rng() % 32u));
    if ((Rng() & 3u) == 0) j.v_rows = 1 + (int)(Rng() % 100u);  // padded rows
    while ((j.v_rows * j.keys) & 3) ++j.v_rows;
    if (NPU_REV >= 22 && t % 3 != 1) j.v_rows = 4 << (Rng() % 6u);
    if (t == 0) { j.rows = 125; j.keys = 125; j.depth = 64; j.v_rows = 64; }
    if (SmallJobs()) {
      bool wide;
      j.rows = SmallRows(&wide);
      j.keys = 4 + (int)(Rng() % 8u);
      j.depth = 4 * (1 + (int)(Rng() % 2u));
      j.v_rows = 4 * (1 + (int)(Rng() % 2u));
      while ((j.v_rows * j.keys) & 3) ++j.v_rows;
    }
    int8_t* q = pool_q + (Rng() % 4096u);
    int8_t* k = pool_k + 4 * (Rng() % 1024u);
    int8_t* vt = pool_v + 4 * (Rng() % 1024u);
    int8_t* y = pool_y + kGuard + (Rng() % 4000u);
    for (int i = 0; i < j.rows * j.depth; ++i) q[i] = (int8_t)Rng();
    for (int i = 0; i < j.keys * j.depth; ++i) k[i] = (int8_t)Rng();
    for (int i = 0; i < j.v_rows * j.keys; ++i) vt[i] = (int8_t)Rng();
    // Tables: either anything, or (like the model) only a few distinct values.
    const bool few = (Rng() & 1u) != 0;
    for (int i = 0; i < 256; ++i) {
      lut[i] = few ? (int8_t)(120 + (int)(Rng() % 4u)) : (int8_t)Rng();
    }
    // rev 22: heads whose scores are all one value after the table, and heads
    // where a few scores of a few rows are not (jobs with the sums of V).
    const bool sums_job = NPU_REV >= 22 && t % 3 != 1;
    if (sums_job) {
      const int8_t v = (int8_t)Rng();
      memset(lut, (uint8_t)v, sizeof(lut));
      const int others = t % 3 == 0 ? 0 : 1 + (int)(Rng() % 2u);
      for (int i = 0; i < others; ++i) {
        lut[Rng() % 256u] = (int8_t)(v + ((Rng() & 1u) ? 1 : -1));
      }
    }
    memset(pool_y, 0x5A, sizeof(pool_y));

    // Softmax parameters the way SoftmaxPrepare derives them.
    tflite::SoftmaxParams sp = {};
    const double beta = 0.25 + (double)(Rng() % 1000u) / 500.0;
    const double in_scale = 0.01 + (double)(Rng() % 1000u) / 4000.0;
    int left_shift = 0;
    tflite::PreprocessSoftmaxScaling(beta, in_scale, 5, &sp.input_multiplier,
                                     &left_shift);
    sp.input_left_shift = left_shift;
    sp.diff_min = -1 * tflite::CalculateInputRadius(5, left_shift);
    // Half of the heads: the model's softmax, where exp() is 0 below the row
    // maximum (rev 6 does those in one pass, OP_SMDEG).
    // (rev 21: only that kind is left on the NPU)
    const bool degenerate =
        NPU_REV >= 6 && ((Rng() & 1u) != 0 || NPU_REV >= 21);
    if (degenerate) {
      sp.input_multiplier = 2147483647;
      sp.input_left_shift = 31;
      sp.diff_min = 0;
    }
    NpuSoftmaxTables(sp, exp_acc, exp_0);
    static uint32_t deg_table[128] __attribute__((aligned(32)));
    if (degenerate) {
      if (!NpuSoftmaxDegenerate(exp_acc, exp_0)) {
        printf("selftest-attn: degenerate parameters gave other tables\n");
        return 1;
      }
      NpuSoftmaxDegenerateTable(exp_acc, exp_0, j.keys, deg_table);
      j.degenerate = deg_table;
    }

    j.q = q;
    j.k = k;
    j.vt = vt;
    j.out = y;
    j.post_lut = lut;
    j.exp_acc = exp_acc;
    j.exp_0 = exp_0;
    j.q_offset = (int32_t)(Rng() % 257u) - 128;
    j.k_offset = (int32_t)(Rng() % 256u) - 127;
    j.score_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
    j.score_shift = -(int)(4 + Rng() % 12u);
    j.score_offset = (int32_t)(Rng() % 256u) - 128;
    j.score_min = -128;
    j.score_max = 127;
    j.p_offset = 128;
    j.v_offset = (int32_t)(Rng() % 256u) - 127;
    j.out_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
    j.out_shift = -(int)(4 + Rng() % 12u);
    j.out_offset = (int32_t)(Rng() % 256u) - 128;
    j.out_min = -128;
    j.out_max = 127;
    if (!NpuAttnSupported(j)) {
      printf("selftest-attn: generated an unsupported job\n");
      return 1;
    }

    for (int r = 0; r < j.rows; ++r) {
      for (int c = 0; c < j.keys; ++c) {
        int32_t acc = 0;
        for (int d = 0; d < j.depth; ++d) {
          acc += (k[c * j.depth + d] + j.k_offset) *
                 (q[r * j.depth + d] + j.q_offset);
        }
        acc = tflite::MultiplyByQuantizedMultiplier(acc, j.score_multiplier,
                                                    j.score_shift) +
              j.score_offset;
        if (acc < -128) acc = -128;
        if (acc > 127) acc = 127;
        scores[r * j.keys + c] = lut[(uint8_t)(int8_t)acc];
      }
    }
    const int32_t dims[2] = {j.rows, j.keys};
    const tflite::RuntimeShape shape(2, dims);
    tflite::reference_ops::Softmax(sp, shape, scores, shape, probs);
    for (int r = 0; r < j.rows; ++r) {
      for (int c = 0; c < j.v_rows; ++c) {
        int32_t acc = 0;
        for (int d = 0; d < j.keys; ++d) {
          acc += (vt[c * j.keys + d] + j.v_offset) *
                 (probs[r * j.keys + d] + j.p_offset);
        }
        acc = tflite::MultiplyByQuantizedMultiplier(acc, j.out_multiplier,
                                                    j.out_shift) +
              j.out_offset;
        if (acc < -128) acc = -128;
        if (acc > 127) acc = 127;
        want[r * j.v_rows + c] = (int8_t)acc;
      }
    }

    NpuAttnRun(j, false);
    const int n = j.rows * j.v_rows;
    int bad = memcmp(y, want, (size_t)n) != 0;
    for (int8_t* p = pool_y; p < pool_y + sizeof(pool_y); ++p) {
      if ((p < y || p >= y + n) && *p != 0x5A) bad = 2;
    }
    if (bad) {
      ++fail;
      int first = 0;
      while (first < n && y[first] == want[first]) ++first;
      printf("selftest-attn FAIL (%s): rows=%d keys=%d depth=%d v_rows=%d "
             "few=%d deg=%d first bad index %d (row %d, col %d) want=%d got=%d\n",
             bad == 2 ? "wrote outside the output" : "wrong value", j.rows,
             j.keys, j.depth, j.v_rows, (int)few, (int)degenerate, first, first / j.v_rows,
             first % j.v_rows, first < n ? want[first] : 0,
             first < n ? y[first] : 0);
    }
#if NPU_REV >= 15
    // Direct P.V into X store at to_x_base (0 DDR writes), verified by a
    // downstream FULLY_CONNECTED reading x from X_BASE = to_x_base.
    if (!bad && (j.v_rows & 3) == 0 && ((t & 1) == 0 || sums_job)) {
      NpuAttnJob jx = j;
      jx.to_x_base = 128 + 4 * (int)(Rng() % 16u);
      if (sums_job && (j.v_rows & (j.v_rows - 1)) == 0) {
        // The column sums of V, from a layer that copies it: output channel
        // head * v_rows + c = V's channel c, for the head under test; the
        // other heads get its negative, so a wrong CS_BASE shows.
        static int8_t cp_x[125 * 128] __attribute__((aligned(32)));
        static int8_t cp_w[512 * 128] __attribute__((aligned(32)));
        const int heads = 1 + (int)(Rng() % (uint32_t)(NPU_FC_MAX_OUTC / j.v_rows));
        const int head = (int)(Rng() % (uint32_t)heads);
        for (int d = 0; d < j.keys; ++d) {
          for (int c = 0; c < j.v_rows; ++c) {
            cp_x[d * j.v_rows + c] = vt[c * j.keys + d];
          }
        }
        memset(cp_w, 0, sizeof(cp_w));
        for (int o = 0; o < heads * j.v_rows; ++o) {
          cp_w[o * j.v_rows + o % j.v_rows] = o / j.v_rows == head ? 64 : -64;
        }
        NpuFcJob cj;
        cj.input = cp_x;
        cj.filter = cp_w;
        cj.bias = nullptr;
        cj.output = fcopy_out;
        cj.rows = j.keys;
        cj.accum_depth = j.v_rows;
        cj.out_depth = heads * j.v_rows;
        cj.input_offset = 0;
        cj.output_multiplier = 1 << 30;
        cj.output_shift = -5;
        cj.output_offset = 0;
        cj.activation_min = -128;
        cj.activation_max = 127;
        npu_clean_range(cp_x, sizeof(cp_x));
        npu_clean_range(cp_w, sizeof(cp_w));
        npu_fc_run_colsums(cj, nullptr, -1, /*read_out=*/false);
        jx.v_sums_base = head * j.v_rows;
        uniform_heads += NpuAttnUniformOk(jx) &&
                         std::all_of(scores, scores + j.rows * j.keys,
                                     [&](int8_t v) { return v == scores[0]; });
        ++sums_heads;
      }
      if (NpuAttnSupported(jx)) {
        memset(pool_y, 0x5A, sizeof(pool_y));
        NpuAttnRun(jx, false);
        for (int8_t* p = pool_y; p < pool_y + sizeof(pool_y); ++p) {
          if (*p != 0x5A) bad = 3;
        }
        static int8_t fc_w[16 * 128] __attribute__((aligned(32)));
        static int32_t fc_b[16] __attribute__((aligned(32)));
        static int8_t fc_y[125 * 16] __attribute__((aligned(32)));
        const int outc = 8;
        for (int i = 0; i < outc * j.v_rows; ++i) fc_w[i] = (int8_t)Rng();
        for (int i = 0; i < outc; ++i) fc_b[i] = (int32_t)(Rng() % 4096u) - 2048;
        NpuFcJob fj;
        fj.input = want;
        fj.filter = fc_w;
        fj.bias = fc_b;
        fj.output = fc_y;
        fj.rows = j.rows;
        fj.accum_depth = j.v_rows;
        fj.out_depth = outc;
        fj.input_offset = (int32_t)(Rng() % 257u) - 128;
        fj.output_multiplier = 0x40000000;
        fj.output_shift = -7;
        fj.output_offset = (int32_t)(Rng() % 257u) - 128;
        fj.activation_min = -128;
        fj.activation_max = 127;
        npu_clean_range(fc_w, (size_t)outc * j.v_rows);
        npu_clean_range(fc_b, sizeof(int32_t) * outc);
        npu_fc_run(fj, /*keep_y=*/false, /*x_in_store=*/true, jx.to_x_base);
        for (int r = 0; r < j.rows && !bad; ++r) {
          for (int c = 0; c < outc; ++c) {
            int32_t acc = fc_b[c];
            for (int d = 0; d < j.v_rows; ++d) {
              acc += fc_w[c * j.v_rows + d] *
                     ((int32_t)want[r * j.v_rows + d] + fj.input_offset);
            }
            int32_t v = tflite::MultiplyByQuantizedMultiplier(
                            acc, fj.output_multiplier, fj.output_shift) +
                        fj.output_offset;
            if (v < -128) v = -128;
            if (v > 127) v = 127;
            if (fc_y[r * outc + c] != (int8_t)v) bad = 4;
          }
        }
        if (bad) {
          ++fail;
          printf("selftest-attn to_x_base FAIL (%d): rows=%d keys=%d v_rows=%d "
                 "base=%d\n",
                 bad, j.rows, j.keys, j.v_rows, jx.to_x_base);
        }
      }
    }
#endif
  }
  printf("selftest-attn: %d heads with the sums of V, %d of them uniform\n",
         sums_heads, uniform_heads);
  printf("[cosim] selftest-attn: %d heads, %s (%llu NPU cycles, %llu "
         "instructions)\n",
         count, fail == 0 ? "ALL PASS" : "FAIL",
         (unsigned long long)npu_cosim_cycles(),
         (unsigned long long)npu_cosim_instructions());
  npu_cosim_finish();
  return fail == 0 ? 0 : 1;
}

#if NPU_REV >= 3
// The LayerNorm tail in one pass against the five operators run one after
// the other in software (fast_ops.h, themselves checked against the
// reference kernels).
int NpuLnTailSelfTest(int count) {
  static int8_t pool_x[125 * 512 + 8192];
  static int8_t pool_y[125 * 512 + 8192];
  static int8_t want[125 * 512];
  static int8_t r[125], mean[125], gamma[512], beta[512];
  static int32_t beta_scaled[512], sums[125];
  const int kGuard = 96;
  int fail = 0;
  for (int t = 0; t < count && fail < 5; ++t) {
    int rows = (Rng() & 3u) == 0 ? 125 : 1 + (int)(Rng() % 125u);
    int cols = (Rng() & 3u) == 0 ? 512 : 4 * (1 + (int)(Rng() % 128u));
    if (SmallJobs()) {
      bool wide;
      rows = SmallRows(&wide);
      cols = 4 * (1 + (int)(Rng() % (wide ? 12u : 3u)));
    }
    int8_t* x = pool_x + 4 * (Rng() % 1024u);
    int8_t* y = pool_y + kGuard + 4 * (Rng() % 1000u);
    for (int i = 0; i < rows * cols; ++i) x[i] = (int8_t)Rng();
    for (int i = 0; i < rows; ++i) {
      r[i] = (int8_t)Rng();
      mean[i] = (int8_t)Rng();
    }
    for (int i = 0; i < cols; ++i) {
      gamma[i] = (int8_t)Rng();
      beta[i] = (int8_t)Rng();
    }
    // Five nodes' parameters: three MULs, a SUB, an ADD.
    tflite::ArithmeticParams p[5];
    for (int k = 0; k < 5; ++k) {
      p[k] = tflite::ArithmeticParams();
      p[k].input1_offset = (int32_t)(Rng() % 257u) - 128;
      p[k].input2_offset = (int32_t)(Rng() % 257u) - 128;
      p[k].output_offset = (int32_t)(Rng() % 256u) - 128;
      p[k].quantized_activation_min = -128;
      p[k].quantized_activation_max = 127;
      if ((Rng() & 3u) == 0) {
        p[k].quantized_activation_min = -128 + (int32_t)(Rng() % 100u);
        p[k].quantized_activation_max = 127 - (int32_t)(Rng() % 100u);
      }
      p[k].output_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
      if (k < 3) {
        p[k].output_shift = -(int)(Rng() % 12u);
      } else {
        p[k].left_shift = 20;
        p[k].input1_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
        p[k].input2_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
        p[k].input1_shift = -(int)(Rng() % 3u);
        p[k].input2_shift = -(int)(Rng() % 3u);
        p[k].output_shift = -(14 + (int)(Rng() % 8u));
      }
    }
    static fastops::ScaleTables t_sub, t_add;
    fastops::BuildScaleTables(p[3], &t_sub);
    fastops::BuildScaleTables(p[4], &t_add);
    const fastops::MulOp f1 = {p[0]}, f2 = {p[1]}, f3 = {p[2]};
    const fastops::AddLike f4 = {p[3], t_sub, fastops::kSub};
    const fastops::AddLike f5 = {p[4], t_add, fastops::kAdd};
    for (int i = 0; i < rows; ++i) {
      for (int c = 0; c < cols; ++c) {
        const int8_t s = f1(r[i], gamma[c]);
        const int8_t a = f2(x[i * cols + c], s);
        const int8_t m = f3(mean[i], s);
        const int8_t d = f4(beta[c], m);
        want[i * cols + c] = f5(a, d);
      }
    }
    NpuLnTailJob j;
    j.x = x;
    j.rows = rows;
    j.cols = cols;
    j.r = r;
    j.mean = mean;
    j.gamma = gamma;
    for (int c = 0; c < cols; ++c) {
      beta_scaled[c] = t_sub.t1[static_cast<uint8_t>(beta[c])];
    }
    j.beta_scaled = beta_scaled;
    j.sub_table2 = t_sub.t2;
    j.add_table_a = t_add.t1;
    j.add_table_d = t_add.t2;
    for (int k = 0; k < 5; ++k) {
      j.stage[k].multiplier = p[k].output_multiplier;
      j.stage[k].shift = p[k].output_shift;
      j.stage[k].output_offset = p[k].output_offset;
      j.stage[k].activation_min = p[k].quantized_activation_min;
      j.stage[k].activation_max = p[k].quantized_activation_max;
      j.stage[k].off_a = k < 3 ? p[k].input1_offset : 0;
      j.stage[k].off_b = k < 3 ? p[k].input2_offset : 0;
    }
    j.out = y;
    if (!npu_lntail_supported(j)) {
      printf("selftest-ln: generated an unsupported job\n");
      return 1;
    }
    // rev 7: half the jobs also leave y in the X store (block 3); an FC then
    // reads it there. Before that, a quarter of them load another x into
    // block 0 with a plain FC, to see that the tail leaves it alone.
    const bool to_x = NPU_REV >= 7 && (Rng() & 1u) != 0;
    const int fc_out = 4 * (1 + (int)(Rng() % 8u));
    const int fc_kind = (int)(Rng() % 3u);   // run / split / column sums
    const bool pre_x = to_x && (Rng() & 1u) != 0 && cols <= 512;
    static int8_t fw[32 * 512] __attribute__((aligned(32)));
    static int8_t px[125 * 512] __attribute__((aligned(32)));
    static int8_t pre_want[125 * 32];
    static int8_t fy[125 * 32 + 64] __attribute__((aligned(32)));
    static int32_t fb[32], fsums[32];
    NpuFcJob fj;
    fj.filter = fw;
    fj.bias = fb;
    fj.rows = rows;
    fj.accum_depth = cols;
    fj.out_depth = fc_out;
    fj.input_offset = (int32_t)(Rng() % 257u) - 128;
    fj.output_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
    fj.output_shift = -(int)(8 + Rng() % 8u);
    fj.output_offset = (int32_t)(Rng() % 256u) - 128;
    fj.activation_min = -128;
    fj.activation_max = 127;
    for (int i = 0; i < fc_out * cols; ++i) fw[i] = (int8_t)Rng();
    for (int i = 0; i < fc_out; ++i) fb[i] = (int32_t)(Rng() % 200001u) - 100000;
    auto fc_ref = [&](const int8_t* xin, int8_t* out) {
      for (int rr = 0; rr < rows; ++rr) {
        for (int c = 0; c < fc_out; ++c) {
          int32_t acc = fb[c];
          for (int d = 0; d < cols; ++d) {
            acc += fw[c * cols + d] * (xin[rr * cols + d] + fj.input_offset);
          }
          acc = tflite::MultiplyByQuantizedMultiplier(acc, fj.output_multiplier,
                                                      fj.output_shift);
          acc += fj.output_offset;
          acc = acc < -128 ? -128 : acc > 127 ? 127 : acc;
          out[rr * fc_out + c] = (int8_t)acc;
        }
      }
    };
    if (pre_x) {
      for (int i = 0; i < rows * cols; ++i) px[i] = (int8_t)Rng();
      fj.input = px;
      fj.output = fy;
      npu_fc_run(fj);                 // loads px into words 0.. of the store
      fc_ref(px, pre_want);
    }
    memset(pool_y, 0x5A, sizeof(pool_y));
    npu_lntail_run(j, to_x);
    const int n = rows * cols;
    const char* what = memcmp(y, want, (size_t)n) != 0 ? "wrong value" : nullptr;
    for (int8_t* q = pool_y; q < pool_y + sizeof(pool_y); ++q) {
      if ((q < y || q >= y + n) && *q != 0x5A && what == nullptr) {
        what = "wrote outside the output";
      }
    }
    npu_read_rowsums(rows, sums);
    for (int i = 0; i < rows && what == nullptr; ++i) {
      int32_t s = 0;
      for (int c = 0; c < cols; ++c) s += want[i * cols + c];
      if (s != sums[i]) what = "row sums";
    }
    if (to_x && what == nullptr) {
      static int8_t fwant[125 * 32];
      fc_ref(want, fwant);
      fj.input = nullptr;
      fj.output = fy;
      memset(fy, 0x5A, sizeof(fy));
      if (fc_kind == 0) {
        npu_fc_run(fj, false, true, NPU_LN_X_BASE);
        if (memcmp(fy, fwant, (size_t)rows * fc_out) != 0) what = "FC from X store";
      } else if (fc_kind == 1 && npu_fc_split_supported(fj, fc_out / 4, 4, fy)) {
        // heads of depth 4: fy[h][r][d] = out[r][4h + d]
        npu_fc_run_split(fj, fc_out / 4, 4, fy, false, NPU_LN_X_BASE);
        for (int h = 0; h < fc_out / 4 && what == nullptr; ++h) {
          for (int rr = 0; rr < rows; ++rr) {
            for (int d = 0; d < 4; ++d) {
              if (fy[(h * rows + rr) * 4 + d] != fwant[rr * fc_out + 4 * h + d]) {
                what = "split FC from X store";
              }
            }
          }
        }
      } else {
        npu_fc_run_colsums(fj, fsums, NPU_LN_X_BASE);
        for (int c = 0; c < fc_out && what == nullptr; ++c) {
          int32_t s = 0;
          for (int rr = 0; rr < rows; ++rr) s += fwant[rr * fc_out + c];
          if (s != fsums[c]) what = "column sums from X store";
        }
      }
      if (pre_x && what == nullptr) {
        memset(fy, 0x5A, sizeof(fy));
        npu_fc_run(fj, false, true, 0);   // the x loaded before the tail
        if (memcmp(fy, pre_want, (size_t)rows * fc_out) != 0) {
          what = "tail overwrote X store block 0";
        }
      }
    }
#if NPU_REV >= 11
    // The tail's output is also in the residual store: a FULLY_CONNECTED with
    // its residual ADD finds the residual there (res_in_store). The pointer
    // it is given for the residual is to other bytes, which must not be read.
    if (what == nullptr) {
      static int8_t rw[512 * 8] __attribute__((aligned(32)));
      static int8_t rx[125 * 8 + 32] __attribute__((aligned(32)));
      static int8_t rz[125 * 512 + 64] __attribute__((aligned(32)));
      static int8_t rbad[125 * 512 + 64] __attribute__((aligned(32)));
      static int32_t rt_y[256] __attribute__((aligned(32)));
      static int32_t rt_res[256] __attribute__((aligned(32)));
      static int32_t rb[512] __attribute__((aligned(32)));
      NpuFcJob rj;
      rj.input = rx;
      rj.filter = rw;
      rj.bias = rb;
      rj.output = rz;
      rj.rows = rows;
      rj.accum_depth = 8;
      rj.out_depth = cols;
      rj.input_offset = (int32_t)(Rng() % 257u) - 128;
      rj.output_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
      rj.output_shift = -(int)(4 + Rng() % 8u);
      rj.output_offset = (int32_t)(Rng() % 256u) - 128;
      rj.activation_min = -128;
      rj.activation_max = 127;
      if (npu_fc_supported(rj) && npu_fc_resadd_supported(rj, rbad, rz)) {
        for (int i = 0; i < cols * 8; ++i) rw[i] = (int8_t)Rng();
        for (int i = 0; i < rows * 8; ++i) rx[i] = (int8_t)Rng();
        for (int i = 0; i < cols; ++i) rb[i] = (int32_t)(Rng() % 20001u) - 10000;
        for (int i = 0; i < n; ++i) rbad[i] = (int8_t)Rng();
        const int32_t range = 1 << (10 + Rng() % 12u);
        for (int i = 0; i < 256; ++i) {
          rt_y[i] = (int32_t)(Rng() % (uint32_t)(2 * range)) - range;
          rt_res[i] = (int32_t)(Rng() % (uint32_t)(2 * range)) - range;
        }
        NpuStage radd;
        radd.multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
        radd.shift = -(int)(Rng() % 20u);
        radd.output_offset = (int32_t)(Rng() % 256u) - 128;
        radd.activation_min = -128;
        radd.activation_max = 127;
        radd.off_a = radd.off_b = 0;
        memset(rz, 0x5A, sizeof(rz));
        npu_fc_run_resadd(rj, false, rbad, rt_y, rt_res, radd, rz, false,
                          /*res_in_store=*/true);
        for (int rr = 0; rr < rows && what == nullptr; ++rr) {
          for (int c = 0; c < cols; ++c) {
            int32_t acc = 0;
            for (int d = 0; d < 8; ++d) {
              acc += rw[c * 8 + d] * (rx[rr * 8 + d] + rj.input_offset);
            }
            acc += rb[c];
            acc = tflite::MultiplyByQuantizedMultiplier(
                acc, rj.output_multiplier, rj.output_shift);
            acc += rj.output_offset;
            acc = acc < -128 ? -128 : acc > 127 ? 127 : acc;
            int32_t v = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
                            rt_y[(uint8_t)acc] +
                                rt_res[(uint8_t)want[rr * cols + c]],
                            radd.multiplier, radd.shift) +
                        radd.output_offset;
            v = v < -128 ? -128 : v > 127 ? 127 : v;
            if (rz[rr * cols + c] != (int8_t)v) {
              what = "residual ADD after the tail (residual store)";
              break;
            }
          }
        }
        for (int q = n; q < (int)sizeof(rz) && what == nullptr; ++q) {
          if (rz[q] != 0x5A) what = "residual ADD after the tail wrote too far";
        }
      }
    }
#endif
#if NPU_REV >= 14
    // rev 14 closed-loop LayerNorm test: load x into Y store, run SQDIFF with
    // store_keep (half forcing f_tbl even when cols <= 256 so SmallJobs /
    // netlist_replay exercises f_tbl_keep), then run OP_LNTAIL with
    // x_in_ystore=true (and half with keep_y_out=true) while j.x points to
    // poisoned bytes.
    if (what == nullptr && cols <= NPU_FC_MAX_OUTC) {
      static int8_t poison_x[125 * 512 + 64] __attribute__((aligned(32)));
      static int32_t sq_t1[256] __attribute__((aligned(32)));
      static int32_t sq_t2[256] __attribute__((aligned(32)));
      for (int i = 0; i < n; ++i) poison_x[i] = (int8_t)(x[i] ^ 0x7F);
      // 1) Load x into Y store (via identity element-wise ADD):
      static int32_t id_t1[256] __attribute__((aligned(32)));
      static int32_t id_t2[256] __attribute__((aligned(32)));
      for (int u = 0; u < 256; ++u) { id_t1[u] = (int32_t)(int8_t)u * 64; id_t2[u] = 0; }
      NpuEwJob ld = {};
      static int8_t c64[NPU_EW_MAX_COLS] __attribute__((aligned(32)));
      for (int c = 0; c < cols; ++c) c64[c] = 0;
      ld.op = NPU_OP_ADD;
      ld.table1 = id_t1;
      ld.table2 = id_t2;
      ld.in1 = x;
      ld.kind1 = 1;
      ld.in2 = c64;
      ld.kind2 = 3;
      ld.out = y;
      ld.rows = rows;
      ld.cols = cols;
      ld.output_multiplier = 1 << 30;
      ld.output_shift = -5;
      ld.activation_min = -128;
      ld.activation_max = 127;
      ld.sums_only = true;
      npu_ew_run(ld);

#if NPU_SQD_ENABLE
      // 2) SQDIFF with store_keep (must NOT touch pool_y, must leave x in Y store):
      tflite::ArithmeticParams sqp = {};
      sqp.left_shift = 7;
      sqp.input1_offset = (int32_t)(Rng() % 257u) - 128;
      sqp.input2_offset = (int32_t)(Rng() % 257u) - 128;
      sqp.input1_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
      sqp.input2_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
      sqp.input1_shift = -(int)(Rng() % 3u);
      sqp.input2_shift = -(int)(Rng() % 3u);
      sqp.output_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
      sqp.output_shift = -(int)(Rng() % 18u);
      sqp.output_offset = (int32_t)(Rng() % 256u) - 128;
      sqp.quantized_activation_min = -128;
      sqp.quantized_activation_max = 127;
      fastops::ScaleTables sq_tabs;
      fastops::BuildScaleTables(sqp, &sq_tabs);
      memcpy(sq_t1, sq_tabs.t1, sizeof(sq_t1));
      memcpy(sq_t2, sq_tabs.t2, sizeof(sq_t2));
      const fastops::AddLike sq_fn = {sqp, sq_tabs, fastops::kSquaredDifference};

      NpuEwJob sqj = {};
      sqj.op = NPU_OP_SQDIFF;
      sqj.in1 = nullptr;
      sqj.kind1 = 1;
      sqj.in2 = mean;
      sqj.kind2 = 2;
      sqj.out = y;
      sqj.rows = rows;
      sqj.cols = cols;
      sqj.table1 = sq_t1;
      sqj.table2 = sq_t2;
      sqj.output_multiplier = sqp.output_multiplier;
      sqj.output_shift = sqp.output_shift;
      sqj.output_offset = sqp.output_offset;
      sqj.activation_min = -128;
      sqj.activation_max = 127;
      sqj.sums_only = true;
      sqj.store_operand = 1;
      sqj.store_keep = true;
      sqj.force_tbl = (Rng() & 1u) != 0;
      memset(pool_y, 0x5A, sizeof(pool_y));
      npu_ew_run(sqj);
      for (int8_t* q = pool_y; q < pool_y + sizeof(pool_y) && what == nullptr; ++q) {
        if (*q != 0x5A) what = "rev14 store_keep SQDIFF wrote DDR";
      }
      int32_t sq_sums[125] = {0};
      npu_read_rowsums(rows, sq_sums);
      for (int rr = 0; rr < rows && what == nullptr; ++rr) {
        int32_t ws = 0;
        for (int c = 0; c < cols; ++c) {
          ws += sq_fn(x[rr * cols + c], mean[rr]);
        }
        if (ws != sq_sums[rr]) what = "rev14 store_keep SQDIFF row sums";
      }
#endif

      // 3) OP_LNTAIL reading x straight from Y store, half with keep_y_out:
      if (what == nullptr) {
        const bool keep_out = (Rng() & 1u) != 0;
        NpuLnTailJob j14 = j;
        j14.x = poison_x;
        memset(pool_y, 0x5A, sizeof(pool_y));
        npu_lntail_run(j14, /*to_x=*/true, /*x_in_ystore=*/true, keep_out);
        if (keep_out) {
          for (int8_t* q = pool_y; q < pool_y + sizeof(pool_y) && what == nullptr; ++q) {
            if (*q != 0x5A) what = "rev14 keep_y_out LNTAIL wrote DDR";
          }
        } else {
          if (memcmp(y, want, (size_t)n) != 0) what = "rev14 x_in_ystore LNTAIL wrong value";
        }
        if (what == nullptr) {
          static int8_t fwant14[125 * 32];
          fc_ref(want, fwant14);
          fj.input = nullptr;
          fj.output = fy;
          memset(fy, 0x5A, sizeof(fy));
          npu_fc_run(fj, false, true, NPU_LN_X_BASE);
          if (memcmp(fy, fwant14, (size_t)rows * fc_out) != 0) {
            what = "rev14 FC from X store after on-chip LNTAIL";
          }
        }
      }
    }
#endif
    if (what != nullptr) {
      ++fail;
      int first = 0;
      while (first < n && y[first] == want[first]) ++first;
      printf("selftest-ln FAIL (%s): rows=%d cols=%d first bad index %d (row "
             "%d, col %d) want=%d got=%d\n",
             what, rows, cols, first, first / cols, first % cols,
             first < n ? want[first] : 0, first < n ? y[first] : 0);
    }
  }
  printf("[cosim] selftest-ln: %d jobs, %s (%llu NPU cycles, %llu write beats)\n",
         count, fail == 0 ? "ALL PASS" : "FAIL",
         (unsigned long long)npu_cosim_cycles(),
         (unsigned long long)npu_cosim_write_beats());
  npu_cosim_finish();
  return fail == 0 ? 0 : 1;
}
#endif  // NPU_REV >= 3

// Random BATCH_MATMUL matrices on the matrix engine against the plain
// formula: both operands with an offset, row lengths that are not a multiple
// of four, x and the output starting at any address.
#if NPU_REV >= 20
// The one-pass LayerNorm job (rev 20) against a model written from its
// definition (npu_api.h, NpuLnOnePass): random tables, thresholds, mean codes
// and tail parameters. x is put into the Y store with OP_YLOAD, the result,
// which stays on-chip, is read back with a copy job (MUL by 64, >> 6).
int NpuLnOnePassSelfTest(int count) {
  static int8_t pool_x[125 * 512 + 8192] __attribute__((aligned(32)));
  static int8_t got[125 * 512 + 64] __attribute__((aligned(32)));
  static int8_t want[125 * 512];
  static uint8_t tab[65536] __attribute__((aligned(4096)));
  static uint32_t seg[NPU_LN1P_SEGS] __attribute__((aligned(32)));
  static int8_t mean[128] __attribute__((aligned(32)));
  static int8_t gamma[512] __attribute__((aligned(32)));
  static int8_t r_unused[128] __attribute__((aligned(32)));
  static int8_t factor[512] __attribute__((aligned(32)));
  static int32_t beta_scaled[512] __attribute__((aligned(32)));
  static int8_t beta[512], r_row[125];
  static int32_t sums[125];
  for (int i = 0; i < 512; ++i) factor[i] = 64;
  int fail = 0;
  for (int t = 0; t < count && fail < 5; ++t) {
    int rows = (Rng() & 3u) == 0 ? 125 : 1 + (int)(Rng() % 125u);
    int cols = (Rng() & 3u) == 0 ? 512 : 4 * (1 + (int)(Rng() % 128u));
    if (SmallJobs()) {
      bool wide;
      rows = SmallRows(&wide);
      cols = 4 * (1 + (int)(Rng() % (wide ? 12u : 3u)));
      // every other job: rows of 24 words or more (the scan of the next row
      // then runs while r is still being searched), a few rows only
      if ((t & 1) != 0) {
        rows = 2 + (int)(Rng() % 4u);
        cols = 96 + 4 * (int)(Rng() % 9u);
      }
    }
    int8_t* x = pool_x + 4 * (Rng() % 1024u);
    for (int i = 0; i < rows * cols; ++i) x[i] = (int8_t)Rng();
    // mean codes: all different, or a few values (the same table again)
    const bool few = (Rng() & 1u) != 0;
    int8_t codes[4];
    for (int k = 0; k < 4; ++k) codes[k] = (int8_t)Rng();
    for (int i = 0; i < rows; ++i) {
      mean[i] = few ? codes[Rng() & 3u] : (int8_t)Rng();
    }
    // tables: random bytes, in a random range so that the sums are spread
    const uint32_t span = 1u + Rng() % 256u;
    const int32_t base = (int32_t)(Rng() % (257u - span)) - 128;
    for (int i = 0; i < 65536; ++i) {
      tab[i] = (uint8_t)(int8_t)(base + (int32_t)(Rng() % span));
    }
    for (int i = 0; i < cols; ++i) {
      gamma[i] = (int8_t)Rng();
      beta[i] = (int8_t)Rng();
    }
    // the step function sum -> r
    const int n_seg = (Rng() & 7u) == 0 ? NPU_LN1P_SEGS - 1
                                        : (int)(Rng() % (uint32_t)NPU_LN1P_SEGS);
    static int32_t thr[NPU_LN1P_SEGS];
    static int8_t val[NPU_LN1P_SEGS];
    const int32_t lim = cols * 130;
    for (int i = 0; i < n_seg; ++i) {
      thr[i] = (Rng() & 15u) == 0 && i > 0
                   ? thr[i - 1]
                   : (int32_t)(Rng() % (uint32_t)(2 * lim + 1)) - lim;
      val[i] = (int8_t)Rng();
    }
    std::sort(thr, thr + n_seg);
    const int8_t r0 = (int8_t)Rng();
    for (int i = 0; i < NPU_LN1P_SEGS; ++i) {
      int32_t tv = i < n_seg ? thr[i] : NPU_LN1P_THR_MAX;
      if (tv > NPU_LN1P_THR_MAX) tv = NPU_LN1P_THR_MAX;
      if (tv < NPU_LN1P_THR_MIN) tv = NPU_LN1P_THR_MIN;
      seg[i] = (i < n_seg ? (uint32_t)(uint8_t)val[i] << 18 : 0u) |
               ((uint32_t)tv & 0x3FFFFu);
    }
    for (int i = 0; i < rows; ++i) {
      int32_t sum = 0;
      for (int c = 0; c < cols; ++c) {
        sum += (int8_t)tab[(uint8_t)mean[i] * 256 + (uint8_t)x[i * cols + c]];
      }
      int k = 0;
      while (k < n_seg && thr[k] <= sum) ++k;
      r_row[i] = k == 0 ? r0 : val[k - 1];
    }
    // the tail, as in NpuLnTailSelfTest
    tflite::ArithmeticParams p[5];
    for (int k = 0; k < 5; ++k) {
      p[k] = tflite::ArithmeticParams();
      p[k].input1_offset = (int32_t)(Rng() % 257u) - 128;
      p[k].input2_offset = (int32_t)(Rng() % 257u) - 128;
      p[k].output_offset = (int32_t)(Rng() % 256u) - 128;
      p[k].quantized_activation_min = -128;
      p[k].quantized_activation_max = 127;
      if ((Rng() & 3u) == 0) {
        p[k].quantized_activation_min = -128 + (int32_t)(Rng() % 100u);
        p[k].quantized_activation_max = 127 - (int32_t)(Rng() % 100u);
      }
      p[k].output_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
      if (k < 3) {
        p[k].output_shift = -(int)(Rng() % 12u);
      } else {
        p[k].left_shift = 20;
        p[k].input1_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
        p[k].input2_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
        p[k].input1_shift = -(int)(Rng() % 3u);
        p[k].input2_shift = -(int)(Rng() % 3u);
        p[k].output_shift = -(14 + (int)(Rng() % 8u));
      }
    }
    static fastops::ScaleTables t_sub, t_add;
    fastops::BuildScaleTables(p[3], &t_sub);
    fastops::BuildScaleTables(p[4], &t_add);
    const fastops::MulOp f1 = {p[0]}, f2 = {p[1]}, f3 = {p[2]};
    const fastops::AddLike f4 = {p[3], t_sub, fastops::kSub};
    const fastops::AddLike f5 = {p[4], t_add, fastops::kAdd};
    for (int i = 0; i < rows; ++i) {
      for (int c = 0; c < cols; ++c) {
        const int8_t sv = f1(r_row[i], gamma[c]);
        const int8_t a = f2(x[i * cols + c], sv);
        const int8_t m = f3(mean[i], sv);
        const int8_t d = f4(beta[c], m);
        want[i * cols + c] = f5(a, d);
      }
    }
    NpuLnTailJob j;
    j.x = x;
    j.rows = rows;
    j.cols = cols;
    j.r = r_unused;
    j.mean = mean;
    j.gamma = gamma;
    for (int c = 0; c < cols; ++c) {
      beta_scaled[c] = t_sub.t1[static_cast<uint8_t>(beta[c])];
    }
    j.beta_scaled = beta_scaled;
    j.sub_table2 = t_sub.t2;
    j.add_table_a = t_add.t1;
    j.add_table_d = t_add.t2;
    for (int k = 0; k < 5; ++k) {
      j.stage[k].multiplier = p[k].output_multiplier;
      j.stage[k].shift = p[k].output_shift;
      j.stage[k].output_offset = p[k].output_offset;
      j.stage[k].activation_min = p[k].quantized_activation_min;
      j.stage[k].activation_max = p[k].quantized_activation_max;
      j.stage[k].off_a = k < 3 ? p[k].input1_offset : 0;
      j.stage[k].off_b = k < 3 ? p[k].input2_offset : 0;
    }
    j.out = got;
    if (!npu_lntail_supported(j) || !npu_lntail_one_pass_supported(j)) {
      printf("selftest-ln1p: generated an unsupported job\n");
      return 1;
    }
    const bool to_x = (Rng() & 1u) != 0;
    const bool use_onchip_mean = NPU_REV >= 25 && (t & 1) != 0;
    if (use_onchip_mean) {
      static int8_t m_src[125 * 4] __attribute__((aligned(32)));
      static int32_t m_thr[256] __attribute__((aligned(32)));
      for (int i = 0; i < 255; ++i) m_thr[i] = -127 + i;
      m_thr[255] = INT32_MAX;
      memset(m_src, 0, sizeof(m_src));
      for (int i = 0; i < rows; ++i) m_src[i * 4] = mean[i];
      static int32_t id_t1[256] __attribute__((aligned(32)));
      static int32_t id_t2[256] __attribute__((aligned(32)));
      for (int u = 0; u < 256; ++u) { id_t1[u] = (int32_t)(int8_t)u * 64; id_t2[u] = 0; }
      NpuEwJob mj = {};
      mj.op = NPU_OP_ADD;
      mj.table1 = id_t1;
      mj.table2 = id_t2;
      mj.in1 = m_src;
      mj.kind1 = 1;
      mj.in2 = factor;
      mj.kind2 = 3;
      mj.out = got;
      mj.rows = rows;
      mj.cols = 4;
      mj.output_multiplier = 1 << 30;
      mj.output_shift = -5;
      mj.activation_min = -128;
      mj.activation_max = 127;
      mj.sums_only = true;
      npu_ew_run(mj);
      npu_clean_range(m_thr, sizeof(m_thr));
      npu_mean_run(m_thr, rows, r_unused, /*keep_onchip=*/true);
      j.mean = r_unused;
    }
    // x into the Y store
    npu_clean_range(x, (size_t)rows * cols);
    cfu_op5(0, NPU_FC_X_SKIP, 0);
    cfu_op5(0, NPU_FC_ROWS, rows);
    cfu_op5(0, NPU_FC_OP_MODE, NPU_OP_YLOAD);
    cfu_op5(0, NPU_FC_FLAGS, 0);
    cfu_op5(0, NPU_FC_ACCUM, cols);
    cfu_op5(0, NPU_FC_X_PTR, x);
    cfu_op5(0, NPU_FC_X_BEATS, (uint32_t)(rows * cols) / 4u);
    npu_go(1);
    NpuLnOnePass op;
    op.tab = tab;
    op.seg = seg;
    op.r0 = r0;
    npu_clean_range(tab, sizeof(tab));
    npu_lntail_run(j, to_x, /*x_in_ystore=*/true, /*keep_y_out=*/true, &op,
                   use_onchip_mean);
    const char* what = nullptr;
    npu_read_rowsums(rows, sums);
    for (int i = 0; i < rows && what == nullptr; ++i) {
      int32_t sv = 0;
      for (int c = 0; c < cols; ++c) sv += want[i * cols + c];
      if (sv != sums[i]) what = "row sums";
    }
    // the result, from the Y store
    static int32_t id_t1c[256] __attribute__((aligned(32)));
    static int32_t id_t2c[256] __attribute__((aligned(32)));
    for (int u = 0; u < 256; ++u) { id_t1c[u] = (int32_t)(int8_t)u * 64; id_t2c[u] = 0; }
    NpuEwJob cj = {};
    cj.op = NPU_OP_ADD;
    cj.table1 = id_t1c;
    cj.table2 = id_t2c;
    cj.in1 = x;                 // (not read: store_operand)
    cj.kind1 = 1;
    cj.in2 = factor;
    cj.kind2 = 3;
    cj.out = got;
    cj.rows = rows;
    cj.cols = cols;
    cj.output_multiplier = 1 << 30;
    cj.output_shift = -5;
    cj.activation_min = -128;
    cj.activation_max = 127;
    cj.store_operand = 1;
    memset(got, 0x5A, sizeof(got));
    npu_ew_run(cj);
    const int n = rows * cols;
    if (what == nullptr && memcmp(got, want, (size_t)n) != 0) what = "wrong value";
    if (to_x && what == nullptr) {
      static int8_t fw[32 * 512] __attribute__((aligned(32)));
      static int8_t fy[125 * 32 + 64] __attribute__((aligned(32)));
      static int8_t fwant[125 * 32];
      static int32_t fb[32];
      const int fc_out = 4 * (1 + (int)(Rng() % 8u));
      NpuFcJob fj;
      fj.filter = fw;
      fj.bias = fb;
      fj.rows = rows;
      fj.accum_depth = cols;
      fj.out_depth = fc_out;
      fj.input_offset = (int32_t)(Rng() % 257u) - 128;
      fj.output_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
      fj.output_shift = -(int)(8 + Rng() % 8u);
      fj.output_offset = (int32_t)(Rng() % 256u) - 128;
      fj.activation_min = -128;
      fj.activation_max = 127;
      for (int i = 0; i < fc_out * cols; ++i) fw[i] = (int8_t)Rng();
      for (int i = 0; i < fc_out; ++i) fb[i] = (int32_t)(Rng() % 200001u) - 100000;
      for (int rr = 0; rr < rows; ++rr) {
        for (int c = 0; c < fc_out; ++c) {
          int32_t acc = fb[c];
          for (int d = 0; d < cols; ++d) {
            acc += fw[c * cols + d] * (want[rr * cols + d] + fj.input_offset);
          }
          acc = tflite::MultiplyByQuantizedMultiplier(acc, fj.output_multiplier,
                                                      fj.output_shift);
          acc += fj.output_offset;
          acc = acc < -128 ? -128 : acc > 127 ? 127 : acc;
          fwant[rr * fc_out + c] = (int8_t)acc;
        }
      }
      fj.input = nullptr;
      fj.output = fy;
      memset(fy, 0x5A, sizeof(fy));
      npu_fc_run(fj, false, true, NPU_LN_X_BASE);
      if (memcmp(fy, fwant, (size_t)rows * fc_out) != 0) what = "FC from X store";
    }
    if (what != nullptr) {
      ++fail;
      printf("selftest-ln1p %d FAIL (%s): rows=%d cols=%d segs=%d few=%d to_x=%d\n",
             t, what, rows, cols, n_seg, (int)few, (int)to_x);
      if (strcmp(what, "wrong value") == 0) {
        for (int i = 0, shown = 0; i < n && shown < 4; ++i) {
          if (got[i] != want[i]) {
            printf("  [%d][%d] got %d want %d (r %d, mean %d)\n", i / cols,
                   i % cols, got[i], want[i], r_row[i / cols], mean[i / cols]);
            ++shown;
          }
        }
      }
    }
  }
  printf("[cosim] selftest-ln1p: %d jobs, %s (%llu NPU cycles)\n", count,
         fail == 0 ? "ALL PASS" : "FAIL",
         (unsigned long long)npu_cosim_cycles());
  npu_cosim_finish();
  return fail == 0 ? 0 : 1;
}
#endif  // NPU_REV >= 20

int NpuMatSelfTest(int count) {
  static int8_t pool_x[125 * 320 + 8192];
  static int8_t pool_w[512 * 320 + 8192];
  static int8_t pool_y[125 * 512 + 8192];
  static int8_t want[125 * 512];
  const int kGuard = 96;
  int fail = 0;
  for (int t = 0; t < count && fail < 5; ++t) {
    NpuMatJob j;
    j.rows = (Rng() & 3u) == 0 ? 125 : 1 + (int)(Rng() % 125u);
    j.depth = 4 + (int)(Rng() % 300u);
    j.w_rows = 1 + (int)(Rng() % 200u);
    if ((Rng() & 3u) == 0) j.w_rows = 4 * (1 + (int)(Rng() % 128u));
    // the weight stream must be a whole number of words
    while ((j.w_rows * j.depth) & 3) ++j.w_rows;
    if (t == 0) { j.rows = 125; j.depth = 64;  j.w_rows = 125; }  // Q.K^T
    if (t == 1) { j.rows = 125; j.depth = 125; j.w_rows = 64; }   // P.V
    if (SmallJobs()) {
      bool wide;
      j.rows = SmallRows(&wide);
      j.depth = 4 + (int)(Rng() % (wide ? 28u : 8u));
      j.w_rows = 1 + (int)(Rng() % 8u);
      while ((j.w_rows * j.depth) & 3) ++j.w_rows;
    }
    int8_t* x = pool_x + (Rng() % 4096u);            // any alignment
    int8_t* w = pool_w + 4 * (Rng() % 1024u);
    int8_t* y = pool_y + kGuard + (Rng() % 4000u);   // any alignment
    for (int i = 0; i < j.rows * j.depth; ++i) x[i] = (int8_t)Rng();
    for (int i = 0; i < j.w_rows * j.depth; ++i) w[i] = (int8_t)Rng();
    memset(pool_y, 0x5A, sizeof(pool_y));
    j.x = x;
    j.w = w;
    j.out = y;
    j.x_offset = (int32_t)(Rng() % 257u) - 128;
    j.w_offset = (int32_t)(Rng() % 256u) - 127;
    j.output_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
    j.output_shift = -(int)(Rng() % 16u);
    j.output_offset = (int32_t)(Rng() % 256u) - 128;
    j.activation_min = -128;
    j.activation_max = 127;
    if (!npu_mat_supported(j)) {
      printf("selftest-mat: generated an unsupported job\n");
      return 1;
    }
    for (int r = 0; r < j.rows; ++r) {
      for (int c = 0; c < j.w_rows; ++c) {
        int32_t acc = 0;
        for (int d = 0; d < j.depth; ++d) {
          acc += (w[c * j.depth + d] + j.w_offset) *
                 (x[r * j.depth + d] + j.x_offset);
        }
        acc = tflite::MultiplyByQuantizedMultiplier(acc, j.output_multiplier,
                                                    j.output_shift);
        acc += j.output_offset;
        if (acc < j.activation_min) acc = j.activation_min;
        if (acc > j.activation_max) acc = j.activation_max;
        want[r * j.w_rows + c] = (int8_t)acc;
      }
    }
    npu_mat_run(j);
    const int n = j.rows * j.w_rows;
    int bad = memcmp(y, want, (size_t)n) != 0;
    for (int8_t* q = pool_y; q < pool_y + sizeof(pool_y); ++q) {
      if ((q < y || q >= y + n) && *q != 0x5A) bad = 2;
    }
    if (bad) {
      ++fail;
      int first = 0;
      while (first < n && y[first] == want[first]) ++first;
      printf("selftest-mat FAIL (%s): rows=%d depth=%d w_rows=%d x%%4=%u "
             "out%%4=%u x_off=%d w_off=%d first bad index %d (row %d, col %d) "
             "want=%d got=%d\n",
             bad == 2 ? "wrote outside the output" : "wrong value", j.rows,
             j.depth, j.w_rows, (unsigned)((uintptr_t)x & 3),
             (unsigned)((uintptr_t)y & 3), (int)j.x_offset, (int)j.w_offset,
             first, first / j.w_rows, first % j.w_rows,
             first < n ? want[first] : 0, first < n ? y[first] : 0);
    }
  }
  printf("[cosim] selftest-mat: %d jobs, %s (%llu NPU cycles, %llu write beats)\n",
         count, fail == 0 ? "ALL PASS" : "FAIL",
         (unsigned long long)npu_cosim_cycles(),
         (unsigned long long)npu_cosim_write_beats());
  npu_cosim_finish();
  return fail == 0 ? 0 : 1;
}

// Random element-wise jobs (ADD / SUB / SQUARED_DIFFERENCE / MUL with every
// operand layout, and ROWSUM) against the software fast path, which is itself
// checked against the reference kernels for all 65536 input pairs.
int NpuEwSelfTest(int count) {
  static int8_t pool_1[125 * 512 + 8192];
  static int8_t pool_2[125 * 512 + 8192];
  static int8_t pool_y[125 * 512 + 8192];
  static int8_t want[125 * 512];
  static int32_t sums[125];
  const int kGuard = 96;
  static const char* kNames[] = {"", "ADD", "SUB", "SQDIFF", "MUL", "ROWSUM"};
  int fail = 0;
  for (int t = 0; t < count && fail < 5; ++t) {
    int op = 1 + (int)(Rng() % 5u);
    if ((!NPU_SQD_ENABLE && op == NPU_OP_SQDIFF) ||
        (!NPU_SUB_ENABLE && op == NPU_OP_SUB) ||
        (!NPU_ROWSUM_ENABLE && op == NPU_OP_ROWSUM) ||
        (!NPU_MUL_ENABLE && op == NPU_OP_MUL)) {
      op = (!NPU_MUL_ENABLE || (Rng() & 1u)) ? NPU_OP_ADD : NPU_OP_MUL;
    }
    int rows = (Rng() & 7u) == 0 ? 125 : 1 + (int)(Rng() % 125u);
    int cols = (Rng() & 7u) == 0 ? 512 : 4 * (1 + (int)(Rng() % 128u));
    if (SmallJobs()) {
      bool wide;
      rows = SmallRows(&wide);
      cols = 4 * (1 + (int)(Rng() % (wide ? 12u : 3u)));
    }
    int8_t* a = pool_1 + 4 * (Rng() % 1024u);
    int8_t* b = pool_2 + 4 * (Rng() % 1024u);
    int8_t* y = pool_y + kGuard + 4 * (Rng() % 1000u);
    for (int i = 0; i < rows * cols; ++i) {
      a[i] = (int8_t)Rng();
      b[i] = (int8_t)Rng();
    }

    if (op == NPU_OP_ROWSUM) {
      npu_rowsum(a, rows, cols, sums);
      for (int r = 0; r < rows; ++r) {
        int32_t s = 0;
        for (int c = 0; c < cols; ++c) s += a[r * cols + c];
        if (s != sums[r]) {
          ++fail;
          printf("selftest-ew FAIL ROWSUM rows=%d cols=%d row %d want=%d "
                 "got=%d\n", rows, cols, r, (int)s, (int)sums[r]);
          break;
        }
      }
      continue;
    }

    // Operand layouts: 1 full, 2 per row, 3 per column.
    static const int kKinds[7][2] = {{1, 1}, {1, 1}, {1, 2}, {1, 3},
                                     {2, 1}, {3, 1}, {2, 3}};
    const int* kinds = kKinds[Rng() % 7u];

    tflite::ArithmeticParams p = {};
    p.input1_offset = (int32_t)(Rng() % 257u) - 128;
    p.input2_offset = (int32_t)(Rng() % 257u) - 128;
    p.output_offset = (int32_t)(Rng() % 256u) - 128;
    p.quantized_activation_min = -128;
    p.quantized_activation_max = 127;
    if ((Rng() & 3u) == 0) {
      p.quantized_activation_min = -128 + (int32_t)(Rng() % 100u);
      p.quantized_activation_max = 127 - (int32_t)(Rng() % 100u);
    }
    p.output_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
    if (op == NPU_OP_MUL) {
      p.output_shift = -(int)(Rng() % 12u);
    } else {
      p.left_shift = op == NPU_OP_SQDIFF ? 7 : 20;
      p.input1_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
      p.input2_multiplier = (int32_t)(0x40000000u + Rng() % 0x3FFFFFFFu);
      p.input1_shift = -(int)(Rng() % 3u);
      p.input2_shift = -(int)(Rng() % 3u);
      p.output_shift = op == NPU_OP_SQDIFF ? -(int)(Rng() % 20u)
                                           : -(14 + (int)(Rng() % 8u));
    }

    fastops::Geometry g;
    g.rows = rows;
    g.cols = cols;
    g.kind1 = static_cast<fastops::Kind>(kinds[0]);
    g.kind2 = static_cast<fastops::Kind>(kinds[1]);

    NpuEwJob j;
    j.op = op;
    j.in1 = a;
    j.kind1 = kinds[0];
    j.in2 = b;
    j.kind2 = kinds[1];
    j.out = y;
    j.rows = rows;
    j.cols = cols;
    j.table1 = nullptr;
    j.table2 = nullptr;
    j.mul_off1 = 0;
    j.mul_off2 = 0;
    j.output_multiplier = p.output_multiplier;
    j.output_shift = p.output_shift;
    j.output_offset = p.output_offset;
    j.activation_min = p.quantized_activation_min;
    j.activation_max = p.quantized_activation_max;

    fastops::ScaleTables tables;
    if (op == NPU_OP_MUL) {
      const fastops::MulOp f = {p};
      fastops::Run(g, rows, a, false, b, false, want, f);
      j.mul_off1 = p.input1_offset;
      j.mul_off2 = p.input2_offset;
    } else {
      fastops::BuildScaleTables(p, &tables);
      const fastops::AddLike f = {
          p, tables,
          op == NPU_OP_ADD ? fastops::kAdd
                           : (op == NPU_OP_SUB ? fastops::kSub
                                               : fastops::kSquaredDifference)};
      fastops::Run(g, rows, a, false, b, false, want, f);
      j.table1 = tables.t1;
      j.table2 = tables.t2;
    }
    if (!npu_ew_supported(j)) {
      printf("selftest-ew: generated an unsupported job\n");
      return 1;
    }
    memset(pool_y, 0x5A, sizeof(pool_y));
    npu_ew_run(j);

    const int n = rows * cols;
    int bad = memcmp(y, want, (size_t)n) != 0;
    for (int8_t* q = pool_y; q < pool_y + sizeof(pool_y); ++q) {
      if ((q < y || q >= y + n) && *q != 0x5A) bad = 2;
    }
    if (bad) {
      ++fail;
      int first = 0;
      while (first < n && y[first] == want[first]) ++first;
      printf("selftest-ew FAIL (%s): %s rows=%d cols=%d kinds=%d,%d first bad "
             "index %d (row %d, col %d) want=%d got=%d\n",
             bad == 2 ? "wrote outside the output" : "wrong value", kNames[op],
             rows, cols, kinds[0], kinds[1], first, first / cols, first % cols,
             first < n ? want[first] : 0, first < n ? y[first] : 0);
    }
#if NPU_REV >= 2
    // Row sums of the result, left behind by the run above; then the same
    // job asking for the sums only, which must not write anything.
    const char* what = nullptr;
    for (int pass = 0; pass < 2 && what == nullptr; ++pass) {
      if (pass == 1) {
        memset(pool_y, 0x5A, sizeof(pool_y));
        j.sums_only = true;
        npu_ew_run(j);
        for (int8_t* q = pool_y; q < pool_y + sizeof(pool_y); ++q) {
          if (*q != 0x5A && what == nullptr) what = "sums-only run wrote memory";
        }
      }
      memset(sums, 0, sizeof(sums));
      npu_read_rowsums(rows, sums);
      for (int r = 0; r < rows && what == nullptr; ++r) {
        int32_t s = 0;
        for (int c = 0; c < cols; ++c) s += want[r * cols + c];
        if (s != sums[r]) what = pass ? "row sums (sums only)" : "row sums";
      }
    }
#if NPU_REV >= 16
    if (what == nullptr && kinds[0] == 1 && kinds[1] == 1 && rows <= 16) {
      NpuEwJob jr = j;
      jr.rows = 1;
      jr.sums_only = true;
      memset(pool_y, 0x5A, sizeof(pool_y));
      for (int r = 0; r < rows; ++r) {
        jr.in1 = a + (size_t)r * cols;
        jr.in2 = b + (size_t)r * cols;
        jr.out = y + (size_t)r * cols;
        if (r == 0) {
          cfu_op5(0, NPU_FC_EW_RBASE, 0);
          npu_ew_run(jr);
          if (rows > 1) cfu_op5(0, NPU_FC_FLAGS, NPU_FLAG_KEEP_Y);
        } else {
          cfu_op5(0, NPU_FC_EW_RBASE, (uint32_t)r);
          npu_ew_rerun(jr);
        }
      }
      if (rows > 1) cfu_op5(0, NPU_FC_FLAGS, 0);
      cfu_op5(0, NPU_FC_EW_RBASE, 0);
      for (int8_t* q = pool_y; q < pool_y + sizeof(pool_y); ++q) {
        if (*q != 0x5A && what == nullptr) what = "EW_RBASE keep_y wrote DDR";
      }
      memset(sums, 0, sizeof(sums));
      npu_read_rowsums(rows, sums);
      for (int r = 0; r < rows && what == nullptr; ++r) {
        int32_t s = 0;
        for (int c = 0; c < cols; ++c) s += want[r * cols + c];
        if (s != sums[r]) what = "EW_RBASE row sums";
      }
      npu_ystore_flush(y, rows, cols);
      if (what == nullptr && memcmp(y, want, (size_t)n) != 0) {
        what = "EW_RBASE Y store contents";
      }
    }
#endif
#if NPU_REV >= 6
    // OP_MEAN on the row sums still in the NPU: random non-decreasing
    // thresholds around the actual sums (some equal, the top ones INT32_MAX),
    // the count of thresholds <= sum as the result, minus 128.
    if (what == nullptr) {
      static int32_t th[256] __attribute__((aligned(32)));
      static int8_t mean_out[NPU_EW_MAX_ROWS + 16] __attribute__((aligned(32)));
      int32_t lo = sums[0], hi = sums[0];
      for (int r = 1; r < rows; ++r) {
        if (sums[r] < lo) lo = sums[r];
        if (sums[r] > hi) hi = sums[r];
      }
      const int top = 1 + (int)(Rng() % 255u);   // thresholds below INT32_MAX
      int32_t v = lo - 1 - (int32_t)(Rng() % 8u);
      const int32_t span = hi - lo + 3;
      for (int i = 0; i < 255; ++i) {
        if (i >= top) { th[i] = INT32_MAX; continue; }
        v += (int32_t)(Rng() % (uint32_t)(2 * span / top + 2));
        th[i] = v;
      }
      th[255] = 0x7EADBEEF;   // never read
      memset(mean_out, 0x5A, sizeof(mean_out));
      if (npu_mean_supported(rows, th, mean_out)) {
        npu_mean_run(th, rows, mean_out);
        for (int r = 0; r < rows && what == nullptr; ++r) {
          int count = 0;
          while (count < 255 && th[count] <= sums[r]) ++count;
          if ((int8_t)(count - 128) != mean_out[r]) {
            what = "MEAN";
            printf("  MEAN row %d sum=%d want=%d got=%d\n", r, sums[r],
                   count - 128, mean_out[r]);
          }
        }
        for (int r = (rows + 3) & ~3; r < (int)sizeof(mean_out) && what == nullptr; ++r) {
          if (mean_out[r] != 0x5A) what = "MEAN wrote past its words";
        }
        // the sums must still be there
        int32_t again[NPU_EW_MAX_ROWS];
        npu_read_rowsums(rows, again);
        if (what == nullptr && memcmp(again, sums, sizeof(int32_t) * rows) != 0) {
          what = "MEAN changed the row sums";
        }
      }
    }
#endif  // NPU_REV >= 6
    if (what != nullptr) {
      ++fail;
      printf("selftest-ew FAIL (%s): %s rows=%d cols=%d kinds=%d,%d\n", what,
             kNames[op], rows, cols, kinds[0], kinds[1]);
    }
#endif  // NPU_REV >= 2
    // The same result one row at a time: the first row as a job of its own,
    // the others by re-running it on other addresses (npu_ew_rerun; what an
    // ADD does with the rows of a GATHER), with the row sum read after each.
    if (kinds[0] != 2 && kinds[1] != 2) {
      memset(pool_y, 0x5A, sizeof(pool_y));
      NpuEwJob row = j;
      row.rows = 1;
      row.sums_only = false;
      bool rows_ok = npu_ew_supported(row);
      for (int r = 0; r < rows && rows_ok; ++r) {
        row.in1 = kinds[0] == 1 ? a + r * cols : a;
        row.in2 = kinds[1] == 1 ? b + r * cols : b;
        row.out = y + r * cols;
        if (r == 0) {
          npu_ew_run(row);
        } else {
          npu_ew_rerun(row);
        }
        int32_t sum = 0, want_sum = 0;
        npu_read_rowsums(1, &sum);
        for (int c = 0; c < cols; ++c) want_sum += want[r * cols + c];
        if (sum != want_sum) rows_ok = false;
      }
      if (memcmp(y, want, (size_t)n) != 0) rows_ok = false;
      for (int8_t* q = pool_y; q < pool_y + sizeof(pool_y); ++q) {
        if ((q < y || q >= y + n) && *q != 0x5A) rows_ok = false;
      }
      if (!rows_ok) {
        ++fail;
        printf("selftest-ew FAIL (row by row): %s rows=%d cols=%d kinds=%d,%d\n",
               kNames[op], rows, cols, kinds[0], kinds[1]);
      }
    }
  }
  printf("[cosim] selftest-ew: %d jobs, %s (%llu NPU cycles, %llu write beats)\n",
         count, fail == 0 ? "ALL PASS" : "FAIL",
         (unsigned long long)npu_cosim_cycles(),
         (unsigned long long)npu_cosim_write_beats());
  npu_cosim_finish();
  return fail == 0 ? 0 : 1;
}
#endif  // HOST_COSIM

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr,
            "usage: %s <model.tflite> [--random N] [--seed S] [--dump DIR] "
            "[--emit-header PREFIX] [--no-trace] [--until-node N]\n"
            "       co-sim only: [--selftest N] [--axi-latency C] "
            "[--axi-stall PERCENT] [--dc-dirty PERCENT]\n",
            argv[0]);
    return 2;
  }
  int n_random = 0;
  int until_node = -1;
  int selftest = 0;
  int selftest_fc = 0;
  int selftest_ew = 0;
  int selftest_mat = 0;
  int selftest_attn = 0;
  int selftest_ln = 0;
  int selftest_ln1p = 0;
  int selftest_copy = 0;
  bool loose_ddr = false;
  bool read_ahead = true;
  bool trace = true;
#ifdef HOST_COSIM
  NpuCosimConfig cosim_cfg;
#endif
  std::string dump_dir, header_prefix;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--random" && i + 1 < argc) {
      n_random = atoi(argv[++i]);
    } else if (a == "--seed" && i + 1 < argc) {
      rng_state = (uint32_t)strtoul(argv[++i], nullptr, 0);
      if (rng_state == 0) rng_state = 1;
    } else if (a == "--dump" && i + 1 < argc) {
      dump_dir = argv[++i];
    } else if (a == "--emit-header" && i + 1 < argc) {
      header_prefix = argv[++i];
    } else if (a == "--no-trace") {
      trace = false;
    } else if (a == "--until-node" && i + 1 < argc) {
      until_node = atoi(argv[++i]);
#ifdef HOST_COSIM
    } else if (a == "--selftest" && i + 1 < argc) {
      selftest = atoi(argv[++i]);
    } else if (a == "--selftest-fc" && i + 1 < argc) {
      selftest_fc = atoi(argv[++i]);
    } else if (a == "--selftest-ew" && i + 1 < argc) {
      selftest_ew = atoi(argv[++i]);
    } else if (a == "--selftest-mat" && i + 1 < argc) {
      selftest_mat = atoi(argv[++i]);
    } else if (a == "--selftest-attn" && i + 1 < argc) {
      selftest_attn = atoi(argv[++i]);
    } else if (a == "--selftest-ln" && i + 1 < argc) {
      selftest_ln = atoi(argv[++i]);
    } else if (a == "--selftest-copy" && i + 1 < argc) {
      selftest_copy = atoi(argv[++i]);
    } else if (a == "--loose-ddr") {
      loose_ddr = true;  // no strict DDR model (npu_cosim.h)
    } else if (a == "--axi-latency" && i + 1 < argc) {
      cosim_cfg.ar_latency = atoi(argv[++i]);
    } else if (a == "--attn-fallback" && i + 1 < argc) {
      // 1: the MUL of an attention chain gives up, 2: its last BATCH_MATMUL
      attn::SetForcedFallback(atoi(argv[++i]));
#if NPU_REV >= 3
    } else if (a == "--ln-cpu") {
      // LayerNorm tails computed on the CPU instead of the NPU (ln_chain.h)
      lnchain::ForcedCpu() = 1;
    } else if (a == "--no-pad-rows") {
      // the gathered ADD without the rows kept since Prepare (fast_kernel.h)
      fastkernel::ForcedNoGatheredPad() = 1;
    } else if (a == "--ln-two-pass") {
      // LayerNorm groups without the one-pass job of rev 20
      lnchain::ForcedTwoPass() = 1;
    } else if (a == "--selftest-ln1p" && i + 1 < argc) {
      selftest_ln1p = atoi(argv[++i]);
#endif
    } else if (a == "--axi-stall" && i + 1 < argc) {
      cosim_cfg.stall_percent = atoi(argv[++i]);
    } else if (a == "--dc-dirty" && i + 1 < argc) {
      cosim_cfg.dirty_percent = atoi(argv[++i]);
    } else if (a == "--axi-serial") {
      cosim_cfg.overlap = false;  // burst latencies one after the other
    } else if (a == "--no-read-ahead") {
      read_ahead = false;         // one outstanding read burst at a time
#endif
    } else {
      fprintf(stderr, "unknown argument: %s\n", a.c_str());
      return 2;
    }
  }

#ifdef HOST_COSIM
  cosim_cfg.seed = rng_state;
  npu_cosim_configure(cosim_cfg);
  npu_set_read_ahead(read_ahead);
  if (selftest > 0) return NpuSelfTest(selftest);
  if (selftest_fc > 0) return NpuFcSelfTest(selftest_fc);
  if (selftest_ew > 0) return NpuEwSelfTest(selftest_ew);
  if (selftest_mat > 0) return NpuMatSelfTest(selftest_mat);
  if (selftest_attn > 0) return NpuAttnSelfTest(selftest_attn);
  if (selftest_copy > 0) return NpuCopySelfTest(selftest_copy);
#if NPU_REV >= 3
  if (selftest_ln > 0) return NpuLnTailSelfTest(selftest_ln);
#if NPU_REV >= 20
  if (selftest_ln1p > 0) return NpuLnOnePassSelfTest(selftest_ln1p);
#endif
#endif
#endif

  // Load the flatbuffer (16-byte aligned, like g_model on the board).
  FILE* f = fopen(argv[1], "rb");
  if (f == nullptr) {
    fprintf(stderr, "cannot open %s\n", argv[1]);
    return 1;
  }
  fseek(f, 0, SEEK_END);
  const long model_len = ftell(f);
  fseek(f, 0, SEEK_SET);
  if ((size_t)model_len > sizeof(model_buf)) {
    fprintf(stderr, "model is larger than model_buf\n");
    return 1;
  }
  if (fread(model_buf, 1, (size_t)model_len, f) != (size_t)model_len) {
    fprintf(stderr, "short read on %s\n", argv[1]);
    return 1;
  }
  fclose(f);

#if defined(HOST_COSIM) && NPU_HW_CACHE
  // From here on the co-simulation checks that the NPU never reads memory
  // the CPU wrote without writing it back (npu_cosim.h). The model itself is
  // part of the image on the board, so it counts as already in DDR.
  if (!loose_ddr) npu_cosim_snapshot_ddr();
#endif

  const tflite::Model* model = tflite::GetModel(model_buf);
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);

  static OpTracer tracer;
  const bool no_profiler = getenv("HOST_NO_PROFILER") != nullptr;
  tflite::MicroInterpreter interpreter(
      model, resolver, tensor_arena, sizeof(tensor_arena), nullptr,
      no_profiler ? nullptr : &tracer);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    fprintf(stderr, "AllocateTensors failed\n");
    return 1;
  }
  printf("Model: %s (%ld bytes), arena used: %u bytes\n", argv[1], model_len,
         (unsigned)interpreter.arena_used_bytes());

  DumpCtx dump_ctx;
  if (!no_profiler) {
    tracer.Attach(model, &interpreter);
    tracer.set_checksum(true);
    tracer.set_hook(DumpHook, &dump_ctx);
  }
  dump_ctx.until_node = until_node;
  dump_ctx.tracer = no_profiler ? nullptr : &tracer;

  // Same binding as the board profile: input(0) = attention mask,
  // input(1) = input ids. Verified below by the public golden outputs.
  TfLiteTensor* in_mask = interpreter.input(0);
  TfLiteTensor* in_ids = interpreter.input(1);
  TfLiteTensor* output = interpreter.output(0);
  if (in_mask->bytes != kSeqLen * 4 || in_ids->bytes != kSeqLen * 4 ||
      output->type != kTfLiteFloat32 || output->bytes != 8) {
    fprintf(stderr, "unexpected model I/O layout\n");
    return 1;
  }

  std::vector<Sample> samples;
  for (int k = 0; k < PUBLIC_TEST_COUNT; ++k) {
    Sample s;
    char name[32];
    snprintf(name, sizeof(name), "public_test_%d", k);
    s.name = name;
    memcpy(s.ids, public_input_ids[k], sizeof(s.ids));
    memcpy(s.mask, public_attention_mask[k], sizeof(s.mask));
    s.has_golden = true;
    s.golden[0] = public_golden_output[k][0];
    s.golden[1] = public_golden_output[k][1];
    samples.push_back(s);
  }
  for (int k = 0; k < n_random; ++k) samples.push_back(MakeRandomSample(k));

  if (!dump_dir.empty()) mkdir(dump_dir.c_str(), 0755);

  int fail = 0;
  // HOST_ONLY=<k>: run sample k alone (samples can then run in parallel).
  const char* only = getenv("HOST_ONLY");
  for (size_t k = 0; k < samples.size(); ++k) {
    if (only != nullptr && static_cast<size_t>(atoi(only)) != k) continue;
    Sample& s = samples[k];
    memcpy(in_mask->data.i32, s.mask, sizeof(s.mask));
    memcpy(in_ids->data.i32, s.ids, sizeof(s.ids));

    char label[16];
    snprintf(label, sizeof(label), "s%u", (unsigned)k);
    if (!dump_dir.empty()) {
      dump_ctx.dir = dump_dir + "/" + label;
      mkdir(dump_ctx.dir.c_str(), 0755);
      WriteFile(dump_ctx.dir + "/input_ids.bin", s.ids, sizeof(s.ids));
      WriteFile(dump_ctx.dir + "/attention_mask.bin", s.mask, sizeof(s.mask));
    }

    dump_ctx.label = label;
    if (!no_profiler) tracer.BeginInvoke();
#if defined(HOST_COSIM) && HOST_COSIM && NPU_REV >= 22
    // HOST_SEQ=0: without the command list. The hash below must not change.
    npuseq::test_off = getenv("HOST_SEQ") != nullptr && atoi(getenv("HOST_SEQ")) == 0;
    npu_cosim_write_hash(true);
    const uint64_t cycles0 = npu_cosim_cycles(), beats0 = npu_cosim_write_beats();
#endif
    if (interpreter.Invoke() != kTfLiteOk) {
      fprintf(stderr, "Invoke failed on %s\n", s.name.c_str());
      return 1;
    }
    memcpy(s.actual, output->data.data, sizeof(s.actual));
#if defined(HOST_COSIM) && HOST_COSIM && NPU_REV >= 22
    printf("[ddr] %s NPU wrote %llu words, hash %016llx, %llu NPU cycles\n", label,
           (unsigned long long)(npu_cosim_write_beats() - beats0),
           (unsigned long long)npu_cosim_write_hash(false),
           (unsigned long long)(npu_cosim_cycles() - cycles0));
#endif

    int valid = 0;
    for (int i = 0; i < kSeqLen; ++i) valid += s.mask[i];
    printf("\n========== %s (%s, %d valid tokens) ==========\n", label,
           s.name.c_str(), valid);
    for (int i = 0; i < 2; ++i) {
      if (s.has_golden) {
        const bool ok = fabsf(s.actual[i] - s.golden[i]) <= kTolerance;
        if (!ok) ++fail;
        printf("Output[%d]: Actual=%.6f, Golden=%.6f [%s]\n", i, s.actual[i],
               s.golden[i], ok ? "PASS" : "FAIL");
      } else {
        printf("Output[%d]: Actual=%.6f (%.9g)\n", i, s.actual[i], s.actual[i]);
      }
    }
    if (trace && !no_profiler) tracer.Report(label, true);
  }

  PrintCosimStats();
#if NPU_ENABLE && NPU_REV >= 22 && GRAPH_OPT_ENABLE
  printf("command list: nodes %d..%d, %d entries, ran %u times\n",
         npuseq::First(), npuseq::Last(), npuseq::Entries(),
         (unsigned)npuseq::Runs());
#endif

  if (!header_prefix.empty()) {
    // Groups of 5 random samples, each a drop-in for public_testbench.h.
    for (size_t first = PUBLIC_TEST_COUNT, g = 0; first + 5 <= samples.size();
         first += 5, ++g) {
      char suffix[32];
      snprintf(suffix, sizeof(suffix), "_%u.h", (unsigned)g);
      EmitHeader(header_prefix + suffix, samples, first);
    }
  }

  printf("\npublic golden check: %s\n", fail == 0 ? "ALL PASS" : "FAIL");
  return fail == 0 ? 0 : 1;
}
