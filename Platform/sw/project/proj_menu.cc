#include "proj_menu.h"

#include "platform_test.h"
#include "menu.h"

#include <stdint.h>
#include <stdio.h>

#include "npu_api.h"
#include "perf.h"

// Temporary: checks that newlib float formatting works (.sbss cleared).
void do_float_test(void) {
  volatile float a = 0.076653f;
  volatile float b = 0.204408f;
  printf("float: %.6f %.6f\n", a, b);
}

// What one cache miss costs on this board, in cycles. Not part of the
// inference: it tells how much of a kernel's time is spent fetching its own
// code and data from DDR (I-cache 16 KB, D-cache 32 KB, 32-byte lines).
//   data:  256 KB walked one access per line (every access misses), against
//          the same number of accesses to one line
//   code:  2048 lines holding one `ret` each, called one after the other
//          (four times the I-cache), against calls to a single one
namespace {
const uint32_t kProbeLines = 8192;                  // 256 KB of data
const uint32_t kCodeLines = 2048;                   // 64 KB of code
alignas(32) volatile uint8_t probe_data[kProbeLines * 32];
alignas(32) uint32_t probe_code[kCodeLines * 8];
}  // namespace

void do_cache_probe(void) {
#if defined(__riscv)
  typedef void (*Fn)(void);
  uint32_t sink = 0;

  uint64_t t0 = perf_get_mcycle64();
  for (uint32_t i = 0; i < kProbeLines; ++i) sink += probe_data[i * 32];
  uint64_t t1 = perf_get_mcycle64();
  for (uint32_t i = 0; i < kProbeLines; ++i) sink += probe_data[(i & 1) * 4];
  uint64_t t2 = perf_get_mcycle64();
  const uint32_t rd_cold = (uint32_t)(t1 - t0), rd_warm = (uint32_t)(t2 - t1);

  t0 = perf_get_mcycle64();
  for (uint32_t i = 0; i < kProbeLines; ++i) probe_data[i * 32] = (uint8_t)i;
  t1 = perf_get_mcycle64();
  for (uint32_t i = 0; i < kProbeLines; ++i) probe_data[(i & 1) * 4] = (uint8_t)i;
  t2 = perf_get_mcycle64();
  const uint32_t wr_cold = (uint32_t)(t1 - t0), wr_warm = (uint32_t)(t2 - t1);

  for (uint32_t i = 0; i < kCodeLines; ++i) probe_code[i * 8] = 0x00008067u;  // ret
  npu_clean_range(probe_code, sizeof(probe_code));  // the I-cache reads DDR
  t0 = perf_get_mcycle64();
  for (uint32_t i = 0; i < kCodeLines; ++i) ((Fn)&probe_code[i * 8])();
  t1 = perf_get_mcycle64();
  for (uint32_t i = 0; i < kCodeLines; ++i) ((Fn)&probe_code[(i & 1) * 8])();
  t2 = perf_get_mcycle64();
  const uint32_t ex_cold = (uint32_t)(t1 - t0), ex_warm = (uint32_t)(t2 - t1);

  printf("cache probe (cycles per access, miss / hit / difference):\n");
  printf("  data read : %u / %u / %u\n", (unsigned)(rd_cold / kProbeLines),
         (unsigned)(rd_warm / kProbeLines),
         (unsigned)((rd_cold - rd_warm) / kProbeLines));
  printf("  data write: %u / %u / %u\n", (unsigned)(wr_cold / kProbeLines),
         (unsigned)(wr_warm / kProbeLines),
         (unsigned)((wr_cold - wr_warm) / kProbeLines));
  printf("  code      : %u / %u / %u\n", (unsigned)(ex_cold / kCodeLines),
         (unsigned)(ex_warm / kCodeLines),
         (unsigned)((ex_cold - ex_warm) / kCodeLines));
  printf("  (sink %u)\n", (unsigned)sink);
#else
  printf("cache probe: board only\n");
#endif
}

namespace {

const MenuItem kLabItems[] = {
    MENU_ITEM('a', "Basic platform tests", platform_test),
    MENU_ITEM('f', "float printf test", do_float_test),
    MENU_ITEM('c', "cache miss cost", do_cache_probe),
    MENU_END,
};

const Menu kLabMenu = {
    "Lab 0: Basic Platform Tests",
    "lab0",
    kLabItems,
};

}  // namespace

void lab_menu_run(void) { menu_run(&kLabMenu); }
