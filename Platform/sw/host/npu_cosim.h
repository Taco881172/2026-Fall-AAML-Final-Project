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
  uint32_t seed = 1;
};

void npu_cosim_configure(const NpuCosimConfig& config);
uint64_t npu_cosim_cycles(void);        // NPU clock cycles simulated so far
uint64_t npu_cosim_instructions(void);  // custom instructions executed
uint64_t npu_cosim_beats(void);         // AXI read beats transferred
uint64_t npu_cosim_write_beats(void);   // AXI write beats transferred
void npu_cosim_finish(void);

#endif  // PLATFORM_SW_HOST_NPU_COSIM_H_
