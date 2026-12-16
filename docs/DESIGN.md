# 設計：第 25–35 步改了什麼

**目標｜在第 24 步（137 ms）之上，再快 29%（97 ms）。**

profiling 的完整數字與圖見 [PROFILING.md](PROFILING.md)；每步的板上數字見 [HISTORY.md](../HISTORY.md)。

## 總覽

| 步 | 看到的問題 | 改什麼 | 效果 |
|---|---|---|---|
| 25 | FC 已把 AXI 頻寬用完，只能靠頻率；85 MHz 失敗的終點幾乎都在 CPU | 修 CPU 四類路徑，80 → 85 MHz | 頻率 +6.25% |
| 26 | CPU 等快取（10.3%）比 CPU 執行（7.2%）還多；程式 51 KB > 32 KB I-cache | I-cache 32 → 64 KB | −4.3% cycles |
| 27 | LN 有 42% 時間「資料到了卻收不下」；SQDIFF 只要列總和、有一個 requant 閒著 | SQDIFF 一拍 2 個元素 | −0.47 M |
| 28 | 25–27 合在一起要重新收斂時序 | 合併、換 Vivado 策略 | 板上 122 ms |
| 29 | 收不下的時間一半在 LN 尾段，要 5 個新 requant，DSP 已滿 | 4 組 MAC 改用 LUT 讓出 DSP，LN 尾段一拍 2 個元素 | −0.49 M |
| 30 | 第 29 步後 WNS −0.127，最差在 CPU forwarding | forwarding 選擇訊號提前一拍 | 修回時序，板上 116 ms |
| 31 | 64 KB 還在 miss：程式放得下，但 220 組分到 3–5 行 | 用 profile 排熱函式在 I-cache 的位置 | 板上 114.8 ms |
| 32 | LN 佔 CPU 43%，大多是 TFLM 每次重做的參數準備 | LN 尾段 ADD、MEAN 照紀錄重做 | 板上 113.8 ms |
| 33 | `build_SoC.tcl` 不能改；換回範本後 85、80 MHz 都不過，最差在 D-cache | D-cache index 提前一拍存進暫存器；除法器改迭代式 | 85 MHz，WNS +0.155，板上 113.6 ms |
| 34 | D-cache 剩下的長路徑是 tag 比對 → 下一拍的 index | index 不等比對結果，miss 時多等兩拍 | 90 MHz，WNS +0.088，板上 107 ms |
| 35 | FC + residual 的結果先寫回 DDR、LN 再讀回來；residual 每次從 DDR 載入 | residual store；LN 的 SQDIFF 直接讀 Y store、同時寫回 | 95 MHz，WNS +0.041，板上 97 ms |

## 第 25 步：85 MHz

把 CPU 的四類長路徑切短。代價是每個 load 多 1 拍（+0.93% cycles），換 +6.25% 頻率。

| 路徑 | 改法 | 檔案 |
|---|---|---|
| load-use 判斷 → RAS | RAS 每拍都寫（寫錯會被下一次蓋掉） | `RAS.v` |
| 位址比較 → D-cache | 判斷提前到 EX，存進 EX_MEM | `Exec.v`、`EX_MEM_Reg.v`、`MEM.v` |
| 分支比較 → 指令佇列 | redirect 那拍照常取指令，之後沖掉 | `PipelineCtrl.v` |
| D-cache 命中 → 寫回 | 資料先存一拍再對齊 | `MEM.v` |

另外 `SRTDivider.v` 的運算元先存一拍，`platform_config.h` 改成 85 MHz。

## 第 26 步：64 KB I-cache

- 2-way 不變，組數 512 → 1024。
- `icache_plus.v`、`icache_way_32Bx1024.v`、`fifo_block1bx1024.v`。

## 第 27 步：SQDIFF 兩條 lane（NPU rev 9）

- SQDIFF 只用來算列總和、結果不寫回；這個模式下 L4 requant 閒著。
- 新旗標 `sq2`：第二個元素走一份複製的查表和平方器，借 L4 requant，只累加列總和。**不用新 DSP**。
- `npu_fc.v`；韌體判斷何時打開：`npu_api.h`。

## 第 28 步：合併與 Vivado 策略

- 合併第 25–27 步；`build_SoC.tcl` 的 `impl_1` 改用 `Performance_ExplorePostRoutePhysOpt`，WNS +0.128。

## 第 29 步：LN 尾段兩條 lane（NPU rev 10）

- 尾段（MUL×3、SUB、ADD）整套 stage 複製一份給奇數 column，要多 5 個 requant。
- DSP 已滿：`LUT_PAIRS` 8 → 12，把 4 組 MAC 改用 LUT，讓出 DSP。LUT 76% → 86%。
- 韌體在 column 數為偶數時打開 `NPU_FLAG_TWO`。
- **踩到的 bug**：FC 寫 X store 時也走到雙 lane 寫入，奇數 byte 被蓋掉。FC cosim 抓到，已修。
- `npu_fc.v`、`npu_api.h`。

## 第 30 步：forwarding 提前一拍

- 第 29 步後 WNS −0.127，最差路徑：MEM_WB.rd → forwarding 比較 → ALU。
- 改用 pipeline 暫存器「下一拍的值」比較，選擇訊號先存起來，EX 只剩 mux。
- 模擬時每拍和舊算法對照，不一致就停（`ForwardUnit.v` 內）。
- 策略改 `Performance_NetDelay_high`，WNS +0.013。
- `ForwardUnit.v`、`Exec.v`、`Backend_top.v`、`build_SoC.tcl`。

## 第 31 步：熱函式排 I-cache 位置

- 64 KB 放得下推論用到的程式，但照預設連結順序，有些組分到 3–5 行，互相踢掉。
- `tools/hot_text.py` 讀模擬的 PC profile，從最熱的函式開始，選讓衝突最少的起點，輸出 `sw/runtime/hot_text.ld`。
- `linker.ld` 引入它，`sw/Makefile` 加上相依。
- 超出 2 way 的行 315 → 28。
- **注意**：改了韌體，函式位置就會變，要重跑 profile 和 `hot_text.py`。

## 第 32 步：LN 尾段 ADD、MEAN 照紀錄重做

- 這兩種節點每次都重做結果相同的參數準備和形狀檢查。
- LN 尾段：`fast_node` 新增 `kLnTail`，計畫完成時認出 LN 尾段，之後直接呼叫 `lnchain::Finish`（從 `add.cc` 抽出的共用函式）。
- MEAN：第一次走 NPU 後記下列數和輸出位置（`MeanFast`），之後列總和還在 NPU 就直接做。
- 條件不成立（例如輸入還沒算好）就走原本的路徑。
- `fast_node.cc/.h`、`ln_chain.h`、`tflm_patches/.../add.cc`、`reduce_common.cc`、`hot_text.ld`。

## 第 33 步：換回範本的 build_SoC.tcl，85 MHz

- 助教規定 `build_SoC.tcl` 不能改，所以第 28、30 步的實作策略不能用。換回範本後，第 32 步的設計在 85 MHz 是 WNS −0.231、80 MHz 是 −0.208。
- 失敗的都是 D-cache：位址來源選擇 → index mux → tag LUT-RAM → 比對 → 寫入致能，全在一拍內。光是「選擇 → index → RAM 位址腳」就用掉 4.1 ns。
- **index 改成暫存器**：下一拍的 index 在這一拍就算好（`Backend_top.v` 的 `d_cache_daddr_n`，用各暫存器這一拍的輸入），`dcache_pro.v` 的五份 index 都直接從暫存器出來。
- `MEM.v` 的位址來源選擇也改成暫存器（`sel_mmu`）。
- 模擬時每拍和原本的組合邏輯算法對照，不一致就停（`dcache_pro.v`、`MEM.v` 內）。
- **除法器**：原本是 22 級展開的 SRT 除法器（4.1 k LUT、3.4 k FF），一次推論只除約 90 次。改成每拍 2 bit 的迭代式（`Divider.v`，19 拍，比原本的 23 拍還快）。LUT 86% → 80%。
- `Backend_top.v`、`MEM.v`、`dcache_pro.v`、`Divider.v`、`MUL_DIV_top.v`；`tools/walker_tb`、`tools/div_tb`。

## 第 34 步：90 MHz

- 第 33 步後 D-cache 最長的路徑變成 tag 比對 → hit → 下一個狀態 → 下一拍的 index。
- 在 IDLE 時 index 一律換成下一個位址，不看這一拍的比對結果；miss（或要寫回）時多兩個狀態（`MW1`、`MW2`）把 index 換回來、讓資料 RAM 多讀一拍。
- 代價：每次 miss 多 2 拍，一次推論多約 9 k cycles（+0.09%）。
- `dcache_pro.v`。

## 第 35 步：NPU rev 11、rev 12，95 MHz

**看到的**（逐節點的時間分解）：每個「FC + residual ADD」花 16 k cycles 把 residual 從 DDR 載入 Y store、再花 17.5 k 把結果寫回 DDR；接著 LayerNorm 的 SQDIFF 又從 DDR 把同一份資料讀回來。

- **rev 11，residual store**：LN 尾段的輸出就是下一個 FC + residual ADD 的 residual。多一塊 64 KB 的 RAM（`rmem`），LN 尾段寫 Y store 時同時寫一份（`OP_YLOAD` 也寫這裡）；FC 收尾時從 `rmem` 讀 residual。軟體用 `gplan::SetResCopy / ResCopy` 記住 `rmem` 裡是哪個 tensor，是的話就不載入。一次推論少 14 次載入。
- **rev 12，SQDIFF 讀 Y store**（`FLAGS.ysrc`）：FC + residual ADD 的結果留在 Y store 不寫回。LN 的 MEAN 用 NPU 裡的列總和；SQDIFF（只要列總和）直接讀 Y store、結果不寫進 store，同一趟由寫回器把這個 tensor 寫到 DDR；LN 尾段照常從 DDR 讀。計畫在 Prepare 時確認圖的形狀是 ADD → MEAN → SQUARED_DIFFERENCE（`YStoreKeepCandidate`）；其他讀這個 tensor 的路徑會先叫 NPU 寫回（`FlushYStore`）。一次推論少 14 次寫回。
- 模擬：每筆 9.47 M → 9.07 M cycles（含重新產生的 `hot_text.ld`）。
- **時序**：加了 16 塊 BRAM 之後 95 MHz 差 1.4 ns。修了四處：
  - `ALU.v`：減法是 `A + ~B + 1` 一個加法器（原本先算 `-B` 再加，兩條進位鏈）；位移量直接取 `InB`。
  - `ForwardUnit.v`：`redirect_flush`（分支比較的結果，很晚才到）只用來在兩個算好的選擇之間挑一個。
  - `npu_fc.v`：requant 每列的右移量和捨入遮罩提前一級查好；`rsum` 晚一拍從暫存器寫入（同一列連續寫入時旁路）。
- `npu_fc.v`、`npu_api.h`、`graph_plan.cc/.h`、`fast_kernel.h`、`ln_chain.h`、`ALU.v`、`ForwardUnit.v`、`Backend_top.v`、`hot_text.ld`；selftest 在 `sw/host/host_main.cc`（各有一個故意改壞 RTL 的檢查確認測得到）。

## 驗證

每個改動都跑：

| 層級 | 做什麼 |
|---|---|
| NPU cosim | ln、ew、fc、mat、attn、copy 六組，和 C 模型逐位元比對 |
| 單元測試 | D-cache walker（`tools/walker_tb`）、除法器對 C 參考 300 萬筆（`tools/div_tb`） |
| 網表回放 | 合成後的網表重跑 cosim |
| SoC 模擬 | 兩筆完整推論，比對輸出 |
| 板上 | 5 筆 public test；每個節點的輸出 checksum 和 host 參考比對 |
| 乾淨 clone | 從 GitHub clone，`make prog && make run` |
