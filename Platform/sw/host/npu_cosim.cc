#include "npu_cosim.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <deque>

#include "VNPU.h"
#include "cfu.h"
#include "verilated.h"

// Bounds of the (non-PIE) host image, provided by the linker.
extern char __executable_start;
extern char _end;

namespace {

struct ReadBurst {
  uint32_t addr;
  int beats;
  int wait;
};

NpuCosimConfig cfg;
VNPU* top = nullptr;
std::deque<ReadBurst> bursts;
uint64_t cycles = 0;
uint64_t instructions = 0;
uint64_t beats_done = 0;
uint64_t write_beats_done = 0;
uint32_t rng = 1;

// Write channel state: one burst at a time (AW, then its W beats, then B).
bool w_active = false;     // a burst has been accepted and expects data
uint32_t w_addr = 0;
int w_beats_left = 0;
int b_wait = -1;           // >= 0: cycles until BVALID; -1: nothing to answer

// D-cache request interface: there is no cache on the host, so this only
// plays the handshake (idle, then done a few cycles after each request).
int dc_wait = -1;          // >= 0: cycles until dcache_done_i
uint64_t dc_requests = 0;

[[noreturn]] void Fail(const char* what, uint32_t value) {
  fprintf(stderr, "\n[cosim] FATAL: %s (0x%08x) at NPU cycle %llu\n", what,
          value, (unsigned long long)cycles);
  exit(3);
}

bool Stall() {
  if (cfg.stall_percent <= 0) return false;
  rng ^= rng << 13;
  rng ^= rng >> 17;
  rng ^= rng << 5;
  return (int)(rng % 100u) < cfg.stall_percent;
}

void CheckAddress(uint32_t addr, const char* what) {
  const uintptr_t lo = (uintptr_t)&__executable_start;
  const uintptr_t hi = (uintptr_t)&_end;
  if (addr < lo || (uintptr_t)addr + 4 > hi) Fail(what, addr);
}

uint32_t ReadWord(uint32_t addr) {
  CheckAddress(addr,
               "NPU read outside the host image - was a stack/heap pointer "
               "passed to the NPU?");
  uint32_t word;
  memcpy(&word, (const void*)(uintptr_t)addr, 4);
  return word;
}

void WriteWord(uint32_t addr, uint32_t word) {
  CheckAddress(addr, "NPU write outside the host image");
  memcpy((void*)(uintptr_t)addr, &word, 4);
}

void Init() {
  if (top != nullptr) return;
  top = new VNPU;
  rng = cfg.seed ? cfg.seed : 1;
  top->clk = 0;
  top->rst_n = 0;
  top->NPU_start = 0;
  top->rs1_i = 0;
  top->rs2_i = 0;
  top->funct3_i = 0;
  top->funct7_i = 0;
  top->M_AXI_AWREADY = 0;
  top->M_AXI_WREADY = 0;
  top->M_AXI_BVALID = 0;
  top->M_AXI_BRESP = 0;
  top->M_AXI_ARREADY = 0;
  top->M_AXI_RVALID = 0;
  top->M_AXI_RDATA = 0;
  top->M_AXI_RRESP = 0;
  top->M_AXI_RLAST = 0;
  top->M_AXI_RID = 0;
  top->dcache_idle_i = 1;
  top->dcache_done_i = 0;
  top->eval();
  top->clk = 1;
  top->eval();
  top->clk = 0;
  top->rst_n = 1;
  top->eval();
}

// One clock cycle. The AXI slave is a small behavioural model of
// SmartConnect + MIG: up to two outstanding reads, answered in order.
void Tick() {
  // Slave outputs for this cycle.
  const bool ar_ready = bursts.size() < 2 && !Stall();
  top->M_AXI_ARREADY = ar_ready;
  bool r_valid = false;
  if (!bursts.empty() && bursts.front().wait == 0 && !Stall()) {
    r_valid = true;
    top->M_AXI_RDATA = ReadWord(bursts.front().addr);
    top->M_AXI_RLAST = bursts.front().beats == 1;
  } else {
    top->M_AXI_RDATA = 0xDEADBEEFu;  // must never be sampled
    top->M_AXI_RLAST = 0;
  }
  top->M_AXI_RVALID = r_valid;

  // Write side: accept an address when idle, then data, then respond.
  const bool aw_ready = !w_active && b_wait < 0 && !Stall();
  const bool w_ready = w_active && !Stall();
  const bool b_valid = b_wait == 0;
  top->M_AXI_AWREADY = aw_ready;
  top->M_AXI_WREADY = w_ready;
  top->M_AXI_BVALID = b_valid;
  top->M_AXI_BRESP = 0;
  top->dcache_idle_i = dc_wait < 0 && !Stall();
  top->dcache_done_i = dc_wait == 0;
  top->eval();
  const bool dc_req = top->dcache_wb_o || top->dcache_invalidate_o ||
                      top->dcache_flush_o;
  if (dc_req && dc_wait >= 0) Fail("D-cache request while one is in flight", 0);

  // Handshakes seen at the coming clock edge.
  const bool ar_fire = top->M_AXI_ARVALID && ar_ready;
  const bool r_fire = r_valid && top->M_AXI_RREADY;
  const bool aw_fire = top->M_AXI_AWVALID && aw_ready;
  const bool w_fire = top->M_AXI_WVALID && w_ready;
  const bool b_fire = b_valid && top->M_AXI_BREADY;
  if (top->M_AXI_WVALID && !w_active && !aw_fire) {
    // Data before its address is legal AXI, but this NPU never does it.
    Fail("W beat offered before the AW handshake", 0);
  }
  uint32_t aw_addr = 0;
  int aw_beats = 0;
  if (aw_fire) {
    aw_addr = top->M_AXI_AWADDR;
    aw_beats = (int)top->M_AXI_AWLEN + 1;
    if (top->M_AXI_AWSIZE != 2 || top->M_AXI_AWBURST != 1) {
      Fail("unsupported AWSIZE/AWBURST", top->M_AXI_AWSIZE);
    }
    if (aw_addr & 3u) Fail("unaligned AWADDR", aw_addr);
    if ((aw_addr & 0xFFFu) + (uint32_t)aw_beats * 4u > 0x1000u) {
      Fail("write burst crosses a 4 KB boundary", aw_addr);
    }
  }
  uint32_t w_data = 0;
  bool w_last = false;
  if (w_fire) {
    if (top->M_AXI_WSTRB != 0xF) Fail("partial WSTRB", top->M_AXI_WSTRB);
    w_data = top->M_AXI_WDATA;
    w_last = top->M_AXI_WLAST;
  }
  ReadBurst incoming = {0, 0, 0};
  if (ar_fire) {
    const uint32_t addr = top->M_AXI_ARADDR;
    const int beats = (int)top->M_AXI_ARLEN + 1;
    if (top->M_AXI_ARSIZE != 2 || top->M_AXI_ARBURST != 1) {
      Fail("unsupported ARSIZE/ARBURST", top->M_AXI_ARSIZE);
    }
    if (addr & 3u) Fail("unaligned ARADDR", addr);
    if ((addr & 0xFFFu) + (uint32_t)beats * 4u > 0x1000u) {
      Fail("read burst crosses a 4 KB boundary", addr);
    }
    incoming.addr = addr;
    incoming.beats = beats;
    incoming.wait = cfg.ar_latency;
  }

  top->clk = 1;
  top->eval();
  top->clk = 0;
  top->eval();
  ++cycles;

  if (!bursts.empty() && bursts.front().wait > 0) --bursts.front().wait;
  if (r_fire) {
    ++beats_done;
    bursts.front().addr += 4;
    if (--bursts.front().beats == 0) bursts.pop_front();
  }
  if (ar_fire) bursts.push_back(incoming);

  if (dc_wait == 0) dc_wait = -1;
  else if (dc_wait > 0) --dc_wait;
  if (dc_req) {
    ++dc_requests;
    dc_wait = 2;
  }

  if (b_wait > 0) --b_wait;
  if (b_fire) b_wait = -1;
  if (w_fire) {
    WriteWord(w_addr, w_data);
    ++write_beats_done;
    w_addr += 4;
    --w_beats_left;
    if (w_last != (w_beats_left == 0)) Fail("WLAST on the wrong beat", w_addr);
    if (w_beats_left == 0) {
      w_active = false;
      b_wait = 2;  // response a couple of cycles after the last beat
    }
  }
  if (aw_fire) {
    w_active = true;
    w_addr = aw_addr;
    w_beats_left = aw_beats;
  }
}

}  // namespace

void npu_cosim_configure(const NpuCosimConfig& config) { cfg = config; }
uint64_t npu_cosim_cycles(void) { return cycles; }
uint64_t npu_cosim_instructions(void) { return instructions; }
uint64_t npu_cosim_beats(void) { return beats_done; }
uint64_t npu_cosim_write_beats(void) { return write_beats_done; }

void npu_cosim_finish(void) {
  if (top != nullptr) {
    top->final();
    delete top;
    top = nullptr;
  }
}

// Every cfu_op*() in a host build ends up here (see cfu.h).
uint32_t software_cfu_raw(uint32_t funct3, uint32_t funct7, CfuWord rs1,
                          CfuWord rs2) {
  Init();
  // Backend_top registers the operands and keeps them stable until the next
  // custom instruction; NPU_start is a one-cycle pulse.
  top->rs1_i = (uint32_t)rs1;
  top->rs2_i = (uint32_t)rs2;
  top->funct3_i = funct3 & 7u;
  top->funct7_i = funct7 & 0x7Fu;
  top->NPU_start = 1;
  Tick();
  top->NPU_start = 0;
  ++instructions;

  int guard = 0;
  while (!top->NPU_done) {
    Tick();
    if (++guard > 40000000) Fail("NPU_done never came, funct3", funct3);
  }
  const uint32_t result = top->NPU_out;
  Tick();  // the CPU needs at least a cycle before the next instruction
  if (!bursts.empty()) Fail("NPU finished with reads still outstanding", 0);
  if (w_active || b_wait >= 0) {
    Fail("NPU finished with a write still in flight", 0);
  }
  return result;
}
