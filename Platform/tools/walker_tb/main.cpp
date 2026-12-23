// Drives tb_top (NPU walker + real dcache_pro). A reference model holds what
// the CPU must see (cpu_view) next to DDR (mem). Every CPU read is checked;
// after an NPU "clean" every line of the range must be in DDR as the CPU
// sees it; after a "prepare" the edge lines must be in DDR, and once the NPU
// has written the range, the CPU must read the NPU's data everywhere in it.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <array>
#include "Vtb_top.h"
#include "verilated.h"

static Vtb_top* t;
static uint64_t cyc = 0;
static uint32_t rng = 12345;
static uint32_t R() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }

typedef std::array<uint32_t, 8> Line;
static std::unordered_map<uint32_t, Line> mem;       // DDR, by line address
static std::unordered_map<uint32_t, uint32_t> view;  // what the CPU must read, by word address
static uint32_t Init(uint32_t a) { return a * 2654435761u ^ 0xA5A5A5A5u; }
static Line& MemLine(uint32_t la) {
  auto it = mem.find(la);
  if (it == mem.end()) { Line l; for (int i = 0; i < 8; ++i) l[i] = Init(la + 4 * i); it = mem.emplace(la, l).first; }
  return it->second;
}
static uint32_t MemWord(uint32_t a) { return MemLine(a & ~31u)[(a >> 2) & 7]; }
static uint32_t View(uint32_t a) { auto it = view.find(a); return it == view.end() ? MemWord(a) : it->second; }

// memory bus model
static int rphase = 0, rcnt = 0; static uint32_t raddr = 0;
static int wphase = 0, wcnt = 0; static uint32_t waddr = 0; static Line wdata;
static uint64_t wm_count = 0;

static void Bus() {
  t->rm_rdy = 0; t->rm_complete = 0; t->wm_rdy = 0; t->wm_complete = 0;
  t->eval();
  if (rphase == 0 && t->rm_vld) { rphase = 1; raddr = t->mem_addr; rcnt = R() % 6; }
  if (rphase == 1) { if (rcnt-- <= 0) { t->rm_rdy = 1; rphase = 2; rcnt = 2 + R() % 10; } }
  else if (rphase == 2) {
    if (rcnt-- <= 0) {
      Line& l = MemLine(raddr);
      for (int i = 0; i < 8; ++i) t->rm_data[i] = l[i];
      t->rm_complete = 1; rphase = 0;
    }
  }
  if (wphase == 0 && t->wm_vld) { wphase = 1; waddr = t->mem_addr; wcnt = R() % 6; }
  if (wphase == 1) {
    if (wcnt-- <= 0) {
      for (int i = 0; i < 8; ++i) wdata[i] = t->wm_data[i];
      waddr = t->mem_addr; t->wm_rdy = 1; wphase = 2; wcnt = 4 + R() % 20;
    }
  } else if (wphase == 2) {
    if (wcnt-- <= 0) { MemLine(waddr) = wdata; ++wm_count; t->wm_complete = 1; wphase = 0; }
  }
  t->eval();
}
static void Tick() {
  Bus();
  t->clk = 1; t->eval(); t->clk = 0; t->eval();
  ++cyc;
}
static void Fail(const char* what, uint32_t a, uint32_t want, uint32_t got) {
  printf("FAIL %s addr=%08x want=%08x got=%08x cycle=%llu\n", what, a, want, got, (unsigned long long)cyc);
  exit(1);
}
static uint32_t Cpu(bool wr, uint32_t a, uint32_t d) {
  int g = 0;
  while (!t->dc_rdy) { Tick(); if (++g > 10000) Fail("cache never ready", a, 0, 0); }
  // the D-cache keeps its set index in registers: it is told one cycle ahead
  t->cpu_idx_n = (a >> 5) & 511; t->cpu_ofs_n = (a >> 2) & 7; Tick();
  t->cpu_addr = a; t->cpu_data = d; t->cpu_rd = !wr; t->cpu_wr = wr;
  Tick();
  t->cpu_rd = 0; t->cpu_wr = 0;
  g = 0;
  while (true) {
    t->eval();
    if (t->dc_vld) break;
    Tick(); if (++g > 10000) Fail("cpu access never done", a, 0, 0);
  }
  Tick(); t->eval();   // the data comes one cycle after the strobe
  const uint32_t q = t->cpu_q;
  return q;
}
// A store, then on the very cycle it completes (a hit: the cache is ready
// again) a second access to the same line: the store reaches the data RAM
// one cycle late (dcache_pro st_*), so this read needs the RAM's bypass.
static uint64_t b2b_hits = 0;
static void CpuBackToBack(uint32_t a, uint32_t d, uint32_t a2, bool wr2, uint32_t d2) {
  int g = 0;
  while (!t->dc_rdy) { Tick(); if (++g > 10000) Fail("cache never ready", a, 0, 0); }
  t->cpu_idx_n = (a >> 5) & 511; t->cpu_ofs_n = (a >> 2) & 7; Tick();
  t->cpu_addr = a; t->cpu_data = d; t->cpu_rd = 0; t->cpu_wr = 1;
  t->cpu_idx_n = (a2 >> 5) & 511; t->cpu_ofs_n = (a2 >> 2) & 7;   // the second access follows at once
  Tick();
  t->cpu_rd = 0; t->cpu_wr = 0;
  g = 0;
  while (true) { t->eval(); if (t->dc_vld) break; Tick(); if (++g > 10000) Fail("store never done", a, 0, 0); }
  view[a] = d;
  t->eval();
  if (t->dc_rdy) ++b2b_hits;   // the second access goes in right now
  while (!t->dc_rdy) { Tick(); t->eval(); }
  t->cpu_addr = a2; t->cpu_data = d2; t->cpu_rd = !wr2; t->cpu_wr = wr2;
  Tick();
  t->cpu_rd = 0; t->cpu_wr = 0;
  g = 0;
  while (true) { t->eval(); if (t->dc_vld) break; Tick(); if (++g > 10000) Fail("second access never done", a2, 0, 0); }
  Tick(); t->eval();
  const uint32_t q = t->cpu_q;
  Tick();
  if (wr2) view[a2] = d2;
  else if (q != View(a2)) Fail("read right after a store", a2, View(a2), q);
}
int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  int rounds = argc > 1 ? atoi(argv[1]) : 300;
  if (argc > 2) rng = (uint32_t)atoi(argv[2]);
  t = new Vtb_top;
  t->clk = 0; t->rst_n = 0; t->npu_start = 0; t->cpu_rd = 0; t->cpu_wr = 0;
  t->eval(); Tick(); Tick(); t->rst_n = 1; Tick();
  const uint32_t base = 0x00100000u, span = 96 * 1024;   // 3x the cache
  uint64_t lines_total = 0, npu_cycles = 0;
  for (int r = 0; r < rounds; ++r) {
    // CPU traffic: reads checked, writes make lines dirty
    const int ops = 50 + R() % 400;
    for (int k = 0; k < ops; ++k) {
      const uint32_t a = base + 4 * (R() % (span / 4));
      if (R() % 4 == 0) {
        // same word, another word of the line, or a store to the same word
        const int kind = R() % 3;
        const uint32_t a2 = kind == 0 ? a : (a & ~31u) + 4 * (R() % 8);
        CpuBackToBack(a, R(), a2, kind == 2, R());
        if (R() % 2) { const uint32_t q = Cpu(false, a2, 0); if (q != View(a2)) Fail("read after back-to-back", a2, View(a2), q); }
        continue;
      }
      if (R() % 3 == 0) { const uint32_t d = R(); Cpu(true, a, d); view[a] = d; }
      else { const uint32_t q = Cpu(false, a, 0); if (q != View(a)) Fail("cpu read", a, View(a), q); }
    }
    // NPU range
    const bool prep = R() & 1;
    const uint32_t start = base + (R() % (span - 16384));
    const uint32_t len = 1 + R() % ((R() & 3) == 0 ? 16384 : 2048);
    const uint32_t first = start & ~31u, last = (start + len - 1) & ~31u;
    t->rs1 = start; t->rs2 = len; t->prepare = prep; t->npu_start = 1;
    Tick(); t->npu_start = 0;
    const uint64_t c0 = cyc; int g = 0;
    while (true) { t->eval(); if (t->npu_done) break; Tick(); if (++g > 2000000) Fail("NPU never done", start, len, 0); }
    Tick();
    npu_cycles += cyc - c0; lines_total += (last - first) / 32 + 1;
    for (uint32_t la = first; la <= last; la += 32) {
      const bool edge = la == first || la == last;
      if (!prep || edge) {   // must be in DDR as the CPU sees it
        for (int i = 0; i < 8; ++i) {
          const uint32_t a = la + 4 * i;
          if (MemWord(a) != View(a)) Fail(prep ? "flush did not write back" : "clean did not write back", a, View(a), MemWord(a));
        }
      }
    }
    if (prep) {
      // the NPU writes the range; the CPU must see exactly DDR on these lines
      for (uint32_t a = start & ~3u; a < start + len; a += 4) MemLine(a & ~31u)[(a >> 2) & 7] = R();
      for (uint32_t la = first; la <= last; la += 32)
        for (int i = 0; i < 8; ++i) view[la + 4 * i] = MemWord(la + 4 * i);
      // read some of it back right away
      for (int k = 0; k < 20; ++k) {
        const uint32_t a = first + 4 * (R() % ((last - first + 32) / 4));
        const uint32_t q = Cpu(false, a, 0);
        if (q != View(a)) Fail("stale line after prepare", a, View(a), q);
      }
    }
  }
  // finally every word of the window
  for (uint32_t a = base; a < base + span; a += 4) {
    const uint32_t q = Cpu(false, a, 0);
    if (q != View(a)) Fail("final read", a, View(a), q);
  }
  printf("back-to-back accesses right after a store hit: %llu\n", (unsigned long long)b2b_hits);
  printf("PASS rounds=%d lines=%llu npu_cycles=%llu (%.2f per line) dirty write-backs=%llu\n", rounds,
         (unsigned long long)lines_total, (unsigned long long)npu_cycles,
         (double)npu_cycles / lines_total, (unsigned long long)wm_count);
  delete t;
  return 0;
}
