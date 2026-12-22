#ifndef PLATFORM_SW_HOST_NPU_COSIM_H_
#define PLATFORM_SW_HOST_NPU_COSIM_H_

#include <stdint.h>

// Verilator co-simulation of hw/srcs/NPU.v. The kernels' custom instructions
// (cfu_op*) land in software_cfu_raw(), which clocks the RTL until NPU_done;
// the RTL's AXI master reads host memory directly (the host binary is linked
// non-PIE so every static object sits below 4 GB).

struct NpuCosimConfig {
  // Cycles from AR handshake to the first R beat. The board measured about
  // 51 cycles per read burst including the NPU's own two FSM cycles.
  int ar_latency = 49;
  int stall_percent = 0;   // random ARREADY / RVALID stalls, for robustness
  // true: the latency of a second outstanding burst runs while the first one
  // is still delivering data (a pipelined slave). false: it starts only when
  // the first burst is finished.
  bool overlap = true;
  uint32_t seed = 1;
  // Share (percent) of D-cache write-back / flush requests that take the
  // dirty-line path although the line is clean (tests the walker's replay).
  int dirty_percent = 0;
};

void npu_cosim_configure(const NpuCosimConfig& config);
uint64_t npu_cosim_cycles(void);        // NPU clock cycles simulated so far
uint64_t npu_cosim_instructions(void);  // custom instructions executed
uint64_t npu_cosim_beats(void);         // AXI read beats transferred
uint64_t npu_cosim_write_beats(void);
// Hash of the addresses and data of all words written since the last restart.
uint64_t npu_cosim_write_hash(bool restart);   // AXI write beats transferred
void npu_cosim_finish(void);

// Strict DDR model. The host has one memory; the board has two views of it:
// what the CPU sees through its D-cache, and what is in DDR, which is what
// the NPU reads and writes. After this call the co-simulation keeps the DDR
// view separately:
//   - it starts as a copy of the host image as it is now (call it once the
//     model is loaded, before the interpreter writes anything),
//   - a D-cache write-back request copies that 32-byte line into it,
//   - an NPU write goes to both views,
//   - a D-cache invalidate request copies the line back from DDR: whatever
//     the CPU had in its cache for that line is gone, as on the board,
//   - an NPU read of bytes that differ between the two views stops the run:
//     the CPU wrote them and nothing wrote them back, so on the board the
//     NPU would have read old data.
//   - an NPU write to a 32-byte line stops the run unless that line was
//     dropped from the D-cache (invalidate or flush request) since the
//     software last announced an output (npu_prepare_output): a copy left in
//     the cache would hide the new data or overwrite it later.
// (What cannot be seen here is the CPU touching such a line between the
// drop and the NPU's write: host code reads and writes memory directly.)
void npu_cosim_snapshot_ddr(void);
uint64_t npu_cosim_cache_requests(void);  // D-cache line requests so far
uint64_t npu_cosim_cache_ignored(void);   // ... that arrived while it was busy
uint64_t npu_cosim_cache_dirty(void);     // ... that wrote a dirty line back

#endif  // PLATFORM_SW_HOST_NPU_COSIM_H_
