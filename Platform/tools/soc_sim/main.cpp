// Whole-SoC simulation: the real CPU, NPU and cache bridges (tb_soc.v) running
// the real firmware image, with DDR and the UART modelled here.
//   Vtb_soc <main.bin> [max cycles] [read latency]
// The UART input script: 'D' once the bootloader says SYNC (jump to DDR),
// 't' at the first menu prompt; the run ends at the next prompt.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <string>
#include "Vtb_soc.h"
#include "verilated.h"

static Vtb_soc* t;
static const uint32_t kDdrBase = 0x60000000u, kDdrSize = 256u << 20;
static uint8_t* ddr;
static uint64_t cyc = 0;
static int lat = 40;

static uint32_t* W(uint32_t a) {
  if (a < kDdrBase || a - kDdrBase + 4 > kDdrSize) {
    fprintf(stderr, "\n[soc] access outside DDR: %08x at cycle %llu\n", a, (unsigned long long)cyc);
    exit(3);
  }
  return (uint32_t*)(ddr + (a - kDdrBase));
}

struct Req { uint32_t addr; int beats; int wait; };
// 256-bit single-beat read slave (cache bridges)
struct LineRead { std::deque<Req> q; };
static LineRead ird, drd;
// D-cache write: AW then one W beat, then B
static bool dw_aw = false, dw_have_w = false; static uint32_t dw_addr = 0; static int dw_b = -1;
// NPU: bursts
static std::deque<Req> nrd;
static bool nw_active = false; static uint32_t nw_addr = 0; static int nw_left = 0, nw_b = -1;
// UART
static std::deque<char> rx;
static std::string out;
static bool l_r_pending = false; static uint32_t l_r_data = 0; static bool l_b_pending = false;
static bool l_aw_seen = false, l_w_seen = false; static uint32_t l_awaddr = 0, l_wdata = 0;

static void Drive() {
  // read slaves: data of the oldest request once its latency has passed
  t->i_arready = ird.q.size() < 2;
  t->i_rvalid = !ird.q.empty() && ird.q.front().wait <= 0;
  t->i_rlast = t->i_rvalid;
  if (t->i_rvalid) for (int i = 0; i < 8; ++i) t->i_rdata[i] = *W(ird.q.front().addr + 4 * i);
  t->d_arready = drd.q.size() < 2;
  t->d_rvalid = !drd.q.empty() && drd.q.front().wait <= 0;
  t->d_rlast = t->d_rvalid;
  if (t->d_rvalid) for (int i = 0; i < 8; ++i) t->d_rdata[i] = *W(drd.q.front().addr + 4 * i);
  t->d_awready = !dw_aw && dw_b < 0;
  t->d_wready = dw_aw && !dw_have_w;
  t->d_bvalid = dw_b == 0;
  t->n_arready = nrd.size() < 2;
  t->n_rvalid = !nrd.empty() && nrd.front().wait <= 0;
  t->n_rlast = t->n_rvalid && nrd.front().beats == 1;
  t->n_rdata = t->n_rvalid ? *W(nrd.front().addr) : 0xDEADBEEFu;
  t->n_awready = !nw_active && nw_b < 0;
  t->n_wready = nw_active;
  t->n_bvalid = nw_b == 0;
  // AXI-lite UART
  t->l_awready = !l_aw_seen && !l_b_pending;
  t->l_wready = !l_w_seen && !l_b_pending;
  t->l_bvalid = l_b_pending;
  t->l_arready = !l_r_pending;
  t->l_rvalid = l_r_pending;
  t->l_rdata = l_r_data;
}

static void Tick() {
  Drive();
  t->eval();
  const bool i_ar = t->i_arvalid && t->i_arready, i_r = t->i_rvalid && t->i_rready;
  const bool d_ar = t->d_arvalid && t->d_arready, d_r = t->d_rvalid && t->d_rready;
  const bool d_aw = t->d_awvalid && t->d_awready, d_w = t->d_wvalid && t->d_wready;
  const bool d_b = t->d_bvalid && t->d_bready;
  const bool n_ar = t->n_arvalid && t->n_arready, n_r = t->n_rvalid && t->n_rready;
  const bool n_aw = t->n_awvalid && t->n_awready, n_w = t->n_wvalid && t->n_wready;
  const bool n_b = t->n_bvalid && t->n_bready;
  const bool l_aw = t->l_awvalid && t->l_awready, l_w = t->l_wvalid && t->l_wready;
  const bool l_b = t->l_bvalid && t->l_bready;
  const bool l_ar = t->l_arvalid && t->l_arready, l_r = t->l_rvalid && t->l_rready;
  Req ni = {t->i_araddr & ~31u, 1, lat}, nd = {t->d_araddr & ~31u, 1, lat};
  Req nn = {t->n_araddr, (int)t->n_arlen + 1, lat};
  uint32_t dwa = t->d_awaddr & ~31u, dwd[8];
  for (int i = 0; i < 8; ++i) dwd[i] = t->d_wdata[i];
  const uint32_t nwa = t->n_awaddr, nwd = t->n_wdata; const int nwb = (int)t->n_awlen + 1;
  const bool nwl = t->n_wlast;
  const uint32_t law = t->l_awaddr, lwd = t->l_wdata, lar = t->l_araddr;
  t->clk = 1; t->eval(); t->clk = 0; t->eval();
  ++cyc;
  // slave state after the edge
  for (auto& r : ird.q) --r.wait;
  for (auto& r : drd.q) --r.wait;
  for (size_t k = 0; k < nrd.size(); ++k) { if (nrd[k].wait > 0) --nrd[k].wait; }
  if (i_r) ird.q.pop_front();
  if (i_ar) ird.q.push_back(ni);
  if (d_r) drd.q.pop_front();
  if (d_ar) drd.q.push_back(nd);
  if (d_aw) { dw_aw = true; dw_addr = dwa; }
  if (d_w) { for (int i = 0; i < 8; ++i) *W(dw_addr + 4 * i) = dwd[i]; dw_have_w = true; }
  if (dw_aw && dw_have_w && dw_b < 0) { dw_aw = false; dw_have_w = false; dw_b = 3; }
  else if (dw_b > 0) --dw_b;
  if (d_b) dw_b = -1;
  if (n_r) { nrd.front().addr += 4; if (--nrd.front().beats == 0) nrd.pop_front(); }
  if (n_ar) nrd.push_back(nn);
  if (n_aw) { nw_active = true; nw_addr = nwa; nw_left = nwb; }
  if (n_w) {
    *W(nw_addr) = nwd; nw_addr += 4;
    if (--nw_left == 0) { if (!nwl) { fprintf(stderr, "[soc] NPU WLAST wrong\n"); exit(3); } nw_active = false; nw_b = 3; }
  } else if (nw_b > 0) --nw_b;
  if (n_b) nw_b = -1;
  if (l_aw) { l_aw_seen = true; l_awaddr = law; }
  if (l_w) { l_w_seen = true; l_wdata = lwd; }
  if (l_aw_seen && l_w_seen && !l_b_pending) {
    if ((l_awaddr & 0xFFF) == 0x4) {
      const char c = (char)(l_wdata & 0xFF);
      out.push_back(c); fputc(c, stdout);
      if (c == '\n') fflush(stdout);
    }
    l_aw_seen = l_w_seen = false; l_b_pending = true;
  } else if (l_b) l_b_pending = false;
  if (l_ar) {
    const uint32_t off = lar & 0xFFF;
    if (off == 0x8) l_r_data = rx.empty() ? 0u : 1u;
    else if (off == 0x0) { l_r_data = rx.empty() ? 0u : (uint8_t)rx.front(); if (!rx.empty()) rx.pop_front(); }
    else l_r_data = 0;
    l_r_pending = true;
  } else if (l_r) l_r_pending = false;
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  if (argc < 2) { fprintf(stderr, "usage: %s main.bin [max cycles] [latency]\n", argv[0]); return 2; }
  const uint64_t max_cycles = argc > 2 ? strtoull(argv[2], 0, 10) : 400000000ull;
  if (argc > 3) lat = atoi(argv[3]);
  ddr = (uint8_t*)calloc(kDdrSize, 1);
  FILE* f = fopen(argv[1], "rb");
  if (!f) { perror(argv[1]); return 2; }
  const size_t n = fread(ddr, 1, kDdrSize, f); fclose(f);
  fprintf(stderr, "[soc] %zu bytes of firmware at %08x, read latency %d\n", n, kDdrBase, lat);
  t = new Vtb_soc;
  t->clk = 0; t->rst_n = 0; t->eval();
  for (int i = 0; i < 10; ++i) Tick();
  t->rst_n = 1;
  // SOC_SAMPLES=N: stop once N samples are done (trace included)
  const char* ns = getenv("SOC_SAMPLES");
  const int stop_samples = ns != nullptr ? atoi(ns) : 0;
  // SOC_PROF=<file>: cycles per (sample, node, pc) inside the nodes, using the
  // entry addresses of OpTracer::BeginInvoke / BeginEvent / EndEvent given in
  // SOC_PROF_SYMS="invoke begin end" (hex). Only sample SOC_PROF_SAMPLE (1).
  const char* prof_file = getenv("SOC_PROF");
  uint32_t a_inv = 0, a_beg = 0, a_end = 0;
  const int prof_sample = getenv("SOC_PROF_SAMPLE") ? atoi(getenv("SOC_PROF_SAMPLE")) : 1;
  if (prof_file != nullptr) {
    const char* syms = getenv("SOC_PROF_SYMS");
    if (syms == nullptr || sscanf(syms, "%x %x %x", &a_inv, &a_beg, &a_end) != 3) {
      fprintf(stderr, "SOC_PROF needs SOC_PROF_SYMS\n"); return 2;
    }
  }
  const bool prof_all = getenv("SOC_PROF_ALL") != nullptr;  // debugging: every cycle
  std::map<uint64_t, uint32_t> prof;   // (node << 32 | pc) -> cycles
  int p_sample = -1, p_node = -1;
  bool p_in = false;
  size_t p_seen = 0, p_case_at = std::string::npos;
  uint32_t p_last = 0;
  int stage = 0;   // 0: wait SYNC, 1: wait first prompt, 2: wait prompt after the test
  size_t prompts_seen = 0;
  while (cyc < max_cycles) {
    Tick();
    // SOC_PROGRESS=1: cycle count and pc every 10M cycles
    static const bool progress = getenv("SOC_PROGRESS") != nullptr;
    if (progress && cyc % 10000000 == 0) {
      fprintf(stderr, "[soc] %lluM cycles, pc %08x\n",
              (unsigned long long)(cyc / 1000000), (unsigned)t->prof_pc);
    }
    if (prof_file != nullptr) {
      // the sample: from the runner's "Running Test Case N" line (UART)
      if (!out.empty() && out.back() == '\n' && out.size() != p_seen) {
        p_seen = out.size();
        const size_t k = out.rfind("Running Test Case ");
        if (k != std::string::npos && k != p_case_at) {
          p_case_at = k;
          p_sample = atoi(out.c_str() + k + 18);
          p_node = -1;
          p_in = false;
        }
      }
      const uint32_t pc = t->prof_pc;
      if (pc != p_last) {
        if (pc == a_beg) { ++p_node; p_in = true; }
        else if (pc == a_end) { p_in = false; }
        p_last = pc;
      }
      if ((p_in && p_sample == prof_sample) || prof_all) ++prof[((uint64_t)p_node << 32) | pc];
    }
    if (stage == 0 && out.find("SYNC") != std::string::npos) { rx.push_back('D'); stage = 1; out.clear(); }
    else if (stage >= 1) {
      size_t p = 0, cnt = 0;
      if ((cyc & 1023) == 0) {
        while ((p = out.find("> ", p)) != std::string::npos) { ++cnt; p += 2; }
        if (stop_samples > 0) {
          // the trace of sample N-1 is complete once sample N starts
          const std::string next = "Running Test Case " + std::to_string(stop_samples);
          if (out.find(next) != std::string::npos) break;
        }
        if (cnt > prompts_seen) {
          prompts_seen = cnt;
          if (stage == 1) { rx.push_back('t'); stage = 2; }
          else break;
        }
      }
    }
  }
  fflush(stdout);
  if (prof_file != nullptr) {
    FILE* pf = fopen(prof_file, "w");
    for (const auto& e : prof) {
      fprintf(pf, "%u %08x %u\n", (unsigned)(e.first >> 32), (unsigned)e.first, e.second);
    }
    fclose(pf);
  }
  fprintf(stderr, "\n[soc] stopped after %llu cycles (%s)\n", (unsigned long long)cyc,
          cyc >= max_cycles ? "cycle limit" : "menu prompt after the test");
  delete t;
  return cyc >= max_cycles ? 1 : 0;
}
