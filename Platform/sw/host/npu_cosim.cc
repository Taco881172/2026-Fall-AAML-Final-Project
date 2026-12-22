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
uint64_t write_hash = 1469598103934665603ull;  // of every word written to DDR
uint32_t rng = 1;

// Write channel state: one burst at a time (AW, then its W beats, then B).
bool w_active = false;     // a burst has been accepted and expects data
uint32_t w_addr = 0;
int w_beats_left = 0;
int b_wait = -1;           // >= 0: cycles until BVALID; -1: nothing to answer

// D-cache request interface: the handshake (idle, then done a few cycles
// after each request), and with the strict DDR model also its effect.
// The D-cache side, as dcache_pro.v and Backend_top.v behave: the NPU's
// request is registered once (Backend_top) and handled by the D-cache in the
// next cycle, if it is in IDLE then (otherwise it is ignored). Invalidate,
// and write-back / flush of a line that is not dirty, finish in that cycle;
// a dirty write-back / flush goes through WM / WMEND for some cycles and
// finishes at the end; requests arriving meanwhile are ignored. The done
// output (dcache_data_vld_o) is a register: it shows one cycle after the
// cycle that finished the request, i.e. two cycles after the NPU sent it.
struct DcReq {
  bool valid;
  uint32_t addr;
  bool wb;
  bool inv;
};
DcReq dc_reg = {false, 0, false, false};   // Backend_top's register
int dc_busy = 0;                            // > 0: writing a dirty line back
DcReq dc_busy_req = {false, 0, false, false};
uint64_t dc_ignored = 0;                    // requests that arrived while busy
uint64_t dc_dirty = 0;                      // dirty write-backs
bool dc_done_reg = false;                   // dcache_data_vld_o
uint64_t dc_requests = 0;

// Strict DDR model (npu_cosim.h): the DDR view of [ddr_lo, ddr_hi).
uint8_t* ddr = nullptr;
uintptr_t ddr_lo = 0, ddr_hi = 0;
// Per 32-byte line: dropped from the D-cache and not yet "used up". A line
// the NPU has written is used up when the next output is announced.
uint8_t* dropped = nullptr;
std::deque<uint32_t> written_lines;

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
  if (ddr != nullptr) {
    uint32_t in_ddr;
    memcpy(&in_ddr, ddr + (addr - ddr_lo), 4);
    if (in_ddr != word) {
      Fail("NPU read of memory the CPU wrote and never wrote back to DDR "
           "(missing npu_clean_range?)", addr);
    }
  }
  return word;
}

void WriteWord(uint32_t addr, uint32_t word) {
  CheckAddress(addr, "NPU write outside the host image");
  memcpy((void*)(uintptr_t)addr, &word, 4);
  if (ddr != nullptr) {
    memcpy(ddr + (addr - ddr_lo), &word, 4);
    const uint32_t line = (uint32_t)((addr - ddr_lo) >> 5);
    if (!dropped[line]) {
      Fail("NPU write to a line that was not dropped from the D-cache first "
           "(missing or short npu_prepare_output?)", addr);
    }
    if (written_lines.empty() || written_lines.back() != line) {
      written_lines.push_back(line);
    }
  }
}

// One D-cache line request from the NPU's walker.
void CacheLineRequest(uint32_t addr, bool write_back, bool invalidate) {
  if (ddr == nullptr) return;
  const uintptr_t line = (uintptr_t)addr & ~(uintptr_t)31;
  if (line < ddr_lo || line + 32 > ddr_hi) return;  // not ours (stack, heap)
  if (write_back) memcpy(ddr + (line - ddr_lo), (const void*)line, 32);
  // dropped without (or after) the write-back: the CPU sees DDR again
  if (invalidate) {
    memcpy((void*)line, ddr + (line - ddr_lo), 32);
    dropped[(line - ddr_lo) >> 5] = 1;
  }
}

// Is the line dirty in the CPU's D-cache? With the strict DDR model: the CPU
// view differs from DDR. Plus, for testing, a random share of the others
// (NpuCosimConfig.dirty_percent): their write-back changes nothing, but it
// takes the slow path and the requests behind it are ignored.
uint32_t dirty_rng = 0x9E3779B9u;
uint32_t DirtyRand() {
  dirty_rng ^= dirty_rng << 13;
  dirty_rng ^= dirty_rng >> 17;
  dirty_rng ^= dirty_rng << 5;
  return dirty_rng;
}
bool LineDirty(uint32_t addr) {
  const uintptr_t line = (uintptr_t)addr & ~(uintptr_t)31;
  if (ddr != nullptr && line >= ddr_lo && line + 32 <= ddr_hi &&
      memcmp(ddr + (line - ddr_lo), (const void*)line, 32) != 0) {
    return true;
  }
  return cfg.dirty_percent > 0 && (int)(DirtyRand() % 100u) < cfg.dirty_percent;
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
  // The NPU leaves reset one cycle after rst_n (NPU.v, n_rst_n); the CPU's
  // first custom instruction comes thousands of cycles later.
  for (int i = 0; i < 4; ++i) {
    top->clk = 1;
    top->eval();
    top->clk = 0;
    top->eval();
  }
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
  bool dc_done = false;
  const bool dc_in_idle = dc_busy == 0;
  if (dc_busy > 0) {
    if (--dc_busy == 0) {          // WMEND completes
      CacheLineRequest(dc_busy_req.addr, dc_busy_req.wb, dc_busy_req.inv);
      dc_done = true;
    }
    if (dc_reg.valid) ++dc_ignored;
  } else if (dc_reg.valid) {
    if (dc_reg.wb && LineDirty(dc_reg.addr)) {
      ++dc_dirty;
      dc_busy = 10 + (int)(DirtyRand() % 21u);
      dc_busy_req = dc_reg;
    } else {
      CacheLineRequest(dc_reg.addr, dc_reg.wb, dc_reg.inv);
      dc_done = true;
    }
  }
  top->dcache_idle_i = dc_in_idle && !Stall();
  top->dcache_done_i = dc_done_reg;
  dc_done_reg = dc_done;
  top->eval();
  // NPU_VEC_DUMP=<file>: one line per clock cycle, the inputs before the
  // edge and the outputs after it (for replaying against a synthesized
  // netlist, tools/netlist_replay).
  static FILE* vec = nullptr;
  static bool vec_checked = false;
  if (!vec_checked) {
    vec_checked = true;
    const char* path = getenv("NPU_VEC_DUMP");
    if (path != nullptr && path[0] != 0) vec = fopen(path, "w");
  }
  if (vec != nullptr) {
    const unsigned in_flags =
        (unsigned)top->NPU_start | (unsigned)aw_ready << 1 |
        (unsigned)w_ready << 2 | (unsigned)b_valid << 3 |
        (unsigned)ar_ready << 4 | (unsigned)r_valid << 5 |
        (unsigned)top->M_AXI_RLAST << 6 | (unsigned)top->dcache_idle_i << 7 |
        (unsigned)top->dcache_done_i << 8;
    fprintf(vec, "%x %x %x %x %x %x ", in_flags, (unsigned)top->funct3_i,
            (unsigned)top->funct7_i, (unsigned)top->rs1_i,
            (unsigned)top->rs2_i, (unsigned)top->M_AXI_RDATA);
  }
  const bool dc_req = top->dcache_wb_o || top->dcache_invalidate_o ||
                      top->dcache_flush_o;
  // wb: write back, keep.  flush: write back, then drop.  invalidate: drop.
  const DcReq dc_next = {dc_req, top->dcache_addr_o,
                         top->dcache_wb_o || top->dcache_flush_o,
                         top->dcache_invalidate_o || top->dcache_flush_o};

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
  if (vec != nullptr) {
    const unsigned out_flags =
        (unsigned)top->NPU_done | (unsigned)top->M_AXI_AWVALID << 1 |
        (unsigned)top->M_AXI_WVALID << 2 | (unsigned)top->M_AXI_WLAST << 3 |
        (unsigned)top->M_AXI_BREADY << 4 | (unsigned)top->M_AXI_ARVALID << 5 |
        (unsigned)top->M_AXI_RREADY << 6 | (unsigned)top->dcache_wb_o << 7 |
        (unsigned)top->dcache_invalidate_o << 8 |
        (unsigned)top->dcache_flush_o << 9;
    fprintf(vec, "%x %x %x %x %x %x %x %x\n", out_flags,
            (unsigned)top->NPU_out, (unsigned)top->M_AXI_AWADDR,
            (unsigned)top->M_AXI_AWLEN, (unsigned)top->M_AXI_WDATA,
            (unsigned)top->M_AXI_ARADDR, (unsigned)top->M_AXI_ARLEN,
            (unsigned)top->dcache_addr_o);
  }

  for (size_t i = 0; i < bursts.size(); ++i) {
    if (bursts[i].wait > 0) --bursts[i].wait;
    if (!cfg.overlap) break;
  }
  if (r_fire) {
    ++beats_done;
    bursts.front().addr += 4;
    if (--bursts.front().beats == 0) bursts.pop_front();
  }
  if (ar_fire) bursts.push_back(incoming);

  dc_reg = dc_next;
  if (dc_req) ++dc_requests;

  if (b_wait > 0) --b_wait;
  if (b_fire) b_wait = -1;
  if (w_fire) {
    WriteWord(w_addr, w_data);
    write_hash = (write_hash ^ w_addr) * 1099511628211ull;
    write_hash = (write_hash ^ w_data) * 1099511628211ull;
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
uint64_t npu_cosim_write_hash(bool restart) {
  const uint64_t h = write_hash;
  if (restart) write_hash = 1469598103934665603ull;
  return h;
}

uint64_t npu_cosim_cache_requests(void) { return dc_requests; }
uint64_t npu_cosim_cache_ignored(void) { return dc_ignored; }
uint64_t npu_cosim_cache_dirty(void) { return dc_dirty; }

void npu_cosim_snapshot_ddr(void) {
  ddr_lo = (uintptr_t)&__executable_start;
  ddr_hi = (uintptr_t)&_end;
  if (ddr == nullptr) ddr = (uint8_t*)malloc(ddr_hi - ddr_lo);
  if (dropped == nullptr) dropped = (uint8_t*)calloc(((ddr_hi - ddr_lo) >> 5) + 1, 1);
  if (ddr == nullptr || dropped == nullptr) Fail("no memory for the DDR model", 0);
  memcpy(ddr, (const void*)ddr_lo, ddr_hi - ddr_lo);
}

void npu_cosim_finish(void) {
  if (dc_requests > 0) {
    printf("[cosim] D-cache: %llu line requests, %llu dirty, %llu ignored\n",
           (unsigned long long)dc_requests, (unsigned long long)dc_dirty,
           (unsigned long long)dc_ignored);
  }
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
  // A new output is being announced (CACHE with funct7[0] = 1,
  // npu_prepare_output): lines written for earlier outputs are used up.
  if ((funct3 & 7u) == 1 && (funct7 & 1u) != 0 && dropped != nullptr) {
    for (uint32_t line : written_lines) dropped[line] = 0;
    written_lines.clear();
  }
  // Backend_top registers the operands and keeps them stable until the next
  // custom instruction; NPU_start is a one-cycle pulse.
  top->rs1_i = (uint32_t)rs1;
  top->rs2_i = (uint32_t)rs2;
  top->funct3_i = funct3 & 7u;
  top->funct7_i = funct7 & 0x7Fu;
  static const bool job_log = getenv("NPU_JOB_LOG") != nullptr;
  static uint32_t log_op = 0, log_flags = 0, log_rows = 0, log_outc = 0;
  if ((funct3 & 7u) == 5) {
    const uint32_t idx = (uint32_t)rs1 & 63u;
    if (idx == 16) log_op = (uint32_t)rs2;
    if (idx == 23) log_flags = (uint32_t)rs2;
    if (idx == 4) log_rows = (uint32_t)rs2;
    if (idx == 6) log_outc = (uint32_t)rs2;
  }
  // NPU_INSN_LOG=<file>: every instruction, as the CPU sent it
  static FILE* insn_log = nullptr;
  static bool insn_checked = false;
  if (!insn_checked) {
    insn_checked = true;
    const char* path = getenv("NPU_INSN_LOG");
    if (path != nullptr && path[0] != 0) insn_log = fopen(path, "w");
  }
  const uint64_t log_c0 = cycles;
  top->NPU_start = 1;
  Tick();
  top->NPU_start = 0;
  ++instructions;

  int guard = 0;
  while (!top->NPU_done) {
    Tick();
    if (++guard > 8000000) Fail("NPU_done never came, funct3", funct3);
  }
  const uint32_t result = top->NPU_out;
  if (job_log && ((funct3 & 7u) == 6 || cycles - log_c0 > 8)) {
    fprintf(stderr, "@J f3=%u rs1=%u op=%u flags=0x%04x rows=%u outc=%u cycles=%llu\n",
            funct3 & 7u, (unsigned)((uint32_t)rs1 & 0xFFFFu), log_op, log_flags,
            log_rows, log_outc, (unsigned long long)(cycles - log_c0));
  }
  if (insn_log != nullptr) {
    fprintf(insn_log, "I %u %u %x %x r=%x c=%llu\n", funct3 & 7u, funct7 & 0x7Fu,
            (uint32_t)rs1, (uint32_t)rs2, result,
            (unsigned long long)(cycles - log_c0));
    fflush(insn_log);
  }
  Tick();  // the CPU needs at least a cycle before the next instruction
  if (!bursts.empty()) Fail("NPU finished with reads still outstanding", 0);
  if (w_active || b_wait >= 0) {
    Fail("NPU finished with a write still in flight", 0);
  }
  if (dc_busy > 0 || dc_reg.valid) {
    Fail("NPU finished with a D-cache request still being handled", 0);
  }
  return result;
}
