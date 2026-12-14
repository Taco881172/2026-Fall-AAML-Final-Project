// breakdown.h：SoC 模擬中，把每個 node 的每個 cycle 歸到一類（CPU / 記憶體 / NPU）。
// 由 run_breakdown.sh 插進 tools/soc_sim/main.cpp（在 Tick() 之後呼叫 bd_observe()），
// 所以可以直接用 main.cpp 的 static 變數（t、cyc、out、nrd、ird、drd、nw_*、dw_*）。
//
// 結構：
//   1. 每個 cycle 的分類規則（互斥，依優先順序）
//   2. node 邊界：PC 碰到 OpTracer::BeginEvent / EndEvent 的入口（同 SOC_PROF）
//   3. 每個 node 結束時寫一列 CSV
// 環境變數：BD_FILE=<csv>、BD_SYMS="begin end"（hex）

#include <cstring>

// ---- 1. 分類 ---------------------------------------------------------------
// NPU 指令進行中（npu_start 到 npu_done 之間，CPU 停在這道指令上）：
//   coherence    CACHE 指令：D-cache 寫回/作廢
//   npu_xfer     NPU AXI 這個 cycle 有一個 beat（讀或寫）
//   npu_backpr   有資料可讀但 NPU 不收（rvalid && !rready）：NPU 自己算不完
//   npu_ddr_wait NPU 有未完成的讀/寫，但資料還沒到（DDR latency）
//   npu_compute  NPU 在跑（state != IDLE），沒有任何 AXI 活動
//   npu_ctrl     指令進行中但引擎閒置（FC_CFG、VEC 寫小記憶體等）
// 沒有 NPU 指令：
//   cpu_mem      I-/D-cache 有未完成的 DDR 存取（cache miss，近似為 CPU 在等）
//   cpu_exec     其餘：CPU 自己在執行
enum { BD_CPU_EXEC, BD_CPU_MEM, BD_NPU_CTRL, BD_COHERENCE, BD_NPU_XFER, BD_NPU_BACKPR,
       BD_NPU_DDR_WAIT, BD_NPU_COMPUTE, BD_KINDS };
static const char* kBdName[BD_KINDS] = {"cpu_exec", "cpu_mem", "npu_ctrl", "coherence",
                                        "npu_xfer", "npu_backpr", "npu_ddr_wait", "npu_compute"};

static FILE* bd_out = nullptr;
static uint32_t bd_beg = 0, bd_end = 0, bd_last_pc = 0;
static int bd_sample = -1, bd_node = -1;
static bool bd_in = false, bd_cmd = false, bd_cache = false;
static size_t bd_seen = 0, bd_case_at = std::string::npos;
static uint64_t bd_kind[BD_KINDS], bd_state[16], bd_rbeat, bd_wbeat;

static void bd_write_row() {
  fprintf(bd_out, "%d,%d", bd_sample, bd_node);
  uint64_t total = 0;
  for (int k = 0; k < BD_KINDS; ++k) total += bd_kind[k];
  fprintf(bd_out, ",%llu", (unsigned long long)total);
  for (int k = 0; k < BD_KINDS; ++k) fprintf(bd_out, ",%llu", (unsigned long long)bd_kind[k]);
  fprintf(bd_out, ",%llu,%llu", (unsigned long long)bd_rbeat, (unsigned long long)bd_wbeat);
  for (int s = 1; s <= 10; ++s) fprintf(bd_out, ",%llu", (unsigned long long)bd_state[s]);
  fprintf(bd_out, "\n");
}

static void bd_observe() {
  if (bd_out == nullptr) {                      // 第一次呼叫：開檔、讀符號位址
    const char* f = getenv("BD_FILE");
    const char* s = getenv("BD_SYMS");
    if (f == nullptr || s == nullptr || sscanf(s, "%x %x", &bd_beg, &bd_end) != 2) return;
    bd_out = fopen(f, "w");
    fprintf(bd_out, "sample,node,total");
    for (int k = 0; k < BD_KINDS; ++k) fprintf(bd_out, ",%s", kBdName[k]);
    fprintf(bd_out, ",rbeats,wbeats,st_bias,st_xload,st_wstream,st_wfin,st_ywrite,st_done,st_ew,st_vload,st_ytox,st_mean\n");
  }

  // ---- 2. node 邊界與樣本編號 ------------------------------------------------
  if (!out.empty() && out.back() == '\n' && out.size() != bd_seen) {
    bd_seen = out.size();
    const size_t k = out.rfind("Running Test Case ");
    if (k != std::string::npos && k != bd_case_at) {
      bd_case_at = k; bd_sample = atoi(out.c_str() + k + 18); bd_node = -1; bd_in = false;
    }
  }
  const uint32_t pc = t->prof_pc;
  if (pc != bd_last_pc) {
    if (pc == bd_beg && !bd_in) {               // 已在 node 內又碰到入口：pipeline 重送，不算新 node
      ++bd_node; bd_in = true;
      memset(bd_kind, 0, sizeof bd_kind); memset(bd_state, 0, sizeof bd_state); bd_rbeat = bd_wbeat = 0;
    } else if (pc == bd_end && bd_in) {
      bd_in = false;
      bd_write_row();                           // ---- 3. node 結束：寫一列
    }
    bd_last_pc = pc;
  }

  // NPU 指令的開始/結束（脈衝）；CACHE 指令在 start 那一拍判斷
  if (t->p_npu_start) { bd_cmd = true; bd_cache = t->p_is_cache; }
  if (bd_in && bd_sample >= 0) {
    const bool rbeat = t->n_rvalid && t->n_rready, wbeat = t->n_wvalid && t->n_wready;
    const bool npu_pending = !nrd.empty() || nw_active || nw_b >= 0;
    const bool cpu_pending = !ird.q.empty() || !drd.q.empty() || dw_aw || dw_b >= 0;
    int k;
    if (bd_cmd) {
      k = bd_cache ? BD_COHERENCE
        : (rbeat || wbeat) ? BD_NPU_XFER
        : (t->n_rvalid && !t->n_rready) ? BD_NPU_BACKPR
        : npu_pending ? BD_NPU_DDR_WAIT
        : t->p_fc_state != 0 ? BD_NPU_COMPUTE : BD_NPU_CTRL;
    } else {
      k = cpu_pending ? BD_CPU_MEM : BD_CPU_EXEC;
    }
    ++bd_kind[k];
    ++bd_state[t->p_fc_state & 15];
    bd_rbeat += rbeat; bd_wbeat += wbeat;
  }
  if (t->p_npu_done) bd_cmd = false;
}
