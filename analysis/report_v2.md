# BERT-Medium NPU：Profiling 與瓶頸分析 v2（85 MHz 版）

對象：branch `opt/85mhz-timing` 的 RTL（85 MHz 改動，見 B）。舊版（80 MHz、板上 trace）的分析在 `report.md`，本文的「舊」都指那一份。
這版還沒上板，所以 A–D 全部來自 **SoC 模擬**（Verilator，真的 CPU/NPU/cache RTL 跑真的韌體），DDR 讀取延遲設 **74 cycles**。

| 項目 | 怎麼來 |
|---|---|
| 為什麼延遲 74 | 舊版校正：80 MHz 下延遲 40 比板上快 4.4%、延遲 80 慢 1.4%，板上約等於 70 cycles。同樣的 ns 在 85 MHz 是 70 × 85/80 ≈ 74 |
| 檢查 | 這次模擬整體是舊板上 trace 的 1.013 倍；舊 RTL 在延遲 60/80 的模擬是 11.05 / 11.39 M，內插到 70 也和板上一致，延遲設定合理 |
| 重跑 | 模擬：`prof85.sh`（`SOC_PROF` + `BD_FILE`，2 筆樣本，2/2 PASS）；整理：`analyze.py out/v2/sim85_lat74.trace out/v2`、`breakdown_report.py <csv> out/v2`、`cpu_profile.py <elf> <prof>` |
| 輸出 | `analysis/out/v2/`（A_*.csv、C_roofline.csv、D_breakdown.csv 與圖） |

## 0. 結論摘要

| 項目 | 數值 |
|---|---|
| 目前 | 每筆 11.25 M cycles（node 加總；整個 Invoke 11.39 M）、85 MHz → **約 134 ms**。同一套模擬算舊版（80 MHz）約 140 ms，**快約 4.4%**（要上板確認） |
| 現有硬體的理論下限 | encoder 10.72 M → 8.08 M（目前 75%） |
| 拿掉「requant 一次一個」限制 | 6.35 M（目前 59%）：差距幾乎全在 **LN 和 attention 的逐元素/requant** |
| 最大瓶頸 | ① **LN1+LN2 佔 25%**，NPU 每 cycle 只吃 1 個元素（42% 的時間資料到了卻收不下）；② **CPU 佔 17.4%（1.96 M）**，其中 **cache miss 就佔 10.3%**，比 CPU 真的在算還多；③ FC 已經把 AXI 讀頻寬用到 88–91%，只剩頻率能救 |
| 頻率 | 85 MHz slack 只剩 +0.022 ns；90 MHz 要修 554 個終點，最差兩類都有明確解法（見 E） |

## 1. A：模型架構與 SW profiling

**架構**（與舊版相同）：embedding（GATHER + ADD + LN）→ 8 層 encoder（hidden 512、8 heads × 64、FFN 2048、seq 125）→ pooler（CLS 那一列 FC + TANH）→ classifier（FC 2）。
共 358 個 node，dense MAC 3.27 G。8 層裡有 6 層（0, 2, 3, 5, 6, 7）attention 是均勻的，軟體在 Prepare 就略過 Q/K 投影和 QK^T，只有第 1、4 層真的算。

### 1.1 照 op 類型（trace 原樣，ADD 含延後執行的 FC，僅供對照）

| op | 次數 | 主要 shape | cycles | 佔比 |
|---|---:|---|---:|---:|
| ADD | 67 | [1,125,512]+[1,125,512] ×26 | 4,764k | 42.3%（含 FFN2、AttnOut 的 FC） |
| FULLY_CONNECTED | 50 | [1,125,512]×[512,512] ×24；×[2048,512] ×8；×[512,2048] ×8 | 3,977k | 35.3% |
| SQUARED_DIFFERENCE | 17 | [1,125,512]−[1,125,1] | 1,240k | 11.0% |
| BATCH_MATMUL | 16 | [1,8,125,64]×[1,8,125,64] ×8；[1,8,125,125]×[1,8,125,64] ×8 | 789k | 7.0%（含整條 attention） |
| MEAN | 34 | [1,125,512]→[1,125,1] | 156k | 1.4% |
| MUL / RSQRT / SUB | 60 / 17 / 18 | | 218k | 1.9% |
| RESHAPE / TRANSPOSE / 其他 8 種 | 33 / 32 / 14 | | 110k | 1.0% |

完整版：`out/v2/A_ops.csv`。

### 1.2 照工作群組（fusion 歸屬修正後，**以這個為準**）

![groups](out/v2/A_groups.png)

| 群組 | cycles | 佔比 | 和舊版（80 MHz 板上）比 |
|---|---:|---:|---:|
| FFN2+Res | 2,531k | 22.5% | ×1.01 |
| FFN1 | 2,316k | 20.6% | ×1.01 |
| LN1 | 1,415k | 12.6% | ×1.07 |
| LN2 | 1,394k | 12.4% | ×1.07 |
| AttnOut_FC+Res | 1,025k | 9.1% | ×1.03 |
| Attn_core | 859k | 7.6% | ×0.98 |
| V_proj | 728k | 6.5% | ×1.03 |
| QK_proj | 450k | 4.0% | ×0.80（模擬的 DDR 寫入沒有延遲，見 3.2） |
| Embedding+LN | 394k | 3.5% | ×1.07 |
| Head | 140k | 1.2% | ×1.13 |

- FC 類幾乎不變（×1.01）：瓶頸是 AXI 每 cycle 4 B，跟 CPU 改動無關。
- LN、Embedding、Head 多了 6–13%：這幾段 CPU 比例高，load 多一拍、DDR 延遲換算成更多 cycle 都打在這裡。

## 2. B：做過哪些優化

隊友的 24 步（step 1–24，60 → 80 MHz，203 → 138 ms）見 `report.md` 第 3 節與 `out/B_steps.png`。這次加上的是第 25 步：

| 改動 | 檔案 | 解掉的 timing 路徑（舊 85 MHz 試跑的失敗終點） | 效能影響 |
|---|---|---|---|
| RAS 的 stack 每個 cycle 都寫 | `RAS.v` | load-use 判斷 → RAS（115 個） | 無 |
| fast-path 判斷提前到 EX，存在 EX_MEM | `Exec.v`、`EX_MEM_Reg.v`、`MEM.v` | 位址比較 → D-cache 請求 | 無 |
| redirect 那一拍照常從指令佇列取指令（被沖掉就好） | `PipelineCtrl.v` | 分支比較 → 指令佇列 | +0.1% cycles |
| D-cache 回來的資料先存一拍再對齊、寫回 | `MEM.v` | D-cache 命中 → WB（28 個，最差的一類） | 每個 load +1 cycle，總共 +0.93% |
| `PLATFORM_CLOCK_HZ` 80 → 85 MHz | `platform_config.h` | — | — |

結果：Vivado 預設策略 WNS −0.643 → **+0.022 ns**、WHS +0.009 ns；資源不變（LUT 76.4%、BRAM 101、DSP 239）。

## 3. C：Roofline 與各部分的潛力

NPU 的四條上限（`npu_fc.v`）：MAC 500/cycle（125 lanes × 4 權重）、AXI 讀、寫各 4 B/cycle（**AXI 介面不可改**）、requant / 逐元素 **每 cycle 1 個輸出**。FC(512→512) 的 MAC 和 AXI 剛好平衡（ridge 125 MAC/B = 125 tokens 的重複使用率）。

![roofline](out/v2/C_roofline.png)

### 3.1 各群組（8 層合計，依「現有硬體下可省」排序）

| 群組 | 實測 | 現有 HW 下限 | 效率 | 拿掉 requant 限制 | 效率 | 卡在 | 可省（現有 HW / 拿掉限制） |
|---|---:|---:|---:|---:|---:|---|---:|
| LN1 + LN2 | 2,809k | 1,794k | 64% | 448k | **16%** | requant（1 元素/cycle） | 1,015k / **2,361k（21%）** |
| AttnOut_FC+Res | 1,025k | 652k | 64% | 652k | 64% | AXI 讀（residual + 權重） | 373k |
| FFN2+Res | 2,531k | 2,209k | 87% | 2,209k | 87% | AXI 讀 | 322k |
| Attn_core（第 1、4 層） | 688k | 440k | 64% | 64k | 9% | requant（QK^T 分數） | 247k / 624k |
| FFN1 | 2,316k | 2,097k | 91% | 2,097k | 91% | MAC = AXI | 219k |
| V_proj | 728k | 524k | 72% | 524k | 72% | MAC = AXI | 204k |
| QK_proj（第 1、4 層） | 429k | 262k | 61% | 262k | 61% | MAC = AXI | 166k |
| Attn_core（均勻層） | 171k | 96k | 56% | 96k | 56% | AXI 讀（V） | 75k |
| **encoder 合計** | **10,720k** | **8,076k** | **75%** | **6,354k** | **59%** | | 2.6 M / 4.4 M |

下限假設完美重疊，「可省」是上限。逐層明細：`out/v2/C_roofline.csv`。

### 3.2 記憶體頻寬用到多少

| | AXI 讀使用率 | AXI 寫使用率 | 判斷 |
|---|---:|---:|---|
| FFN1 / FFN2 | 91% / 88% | 0% / 4% | **頻寬到頂**，只剩頻率 |
| AttnOut / V_proj | 67% / 73% | 11% / 4% | 讀、寫沒重疊；AttnOut 還要先讀 residual |
| QK_proj | 59% | 14% | 一個 head 一個 head 寫回，burst 短 |
| LN1 / LN2 | 17% / 18% | 8% | 頻寬很閒，**被 NPU 計算卡住** |
| Attn_core | 12% | 4% | 被 requant 卡住 |
| **整體** | **58%** | **5%** | |

QK_proj 在模擬裡比舊板上快 20%，其他群組差 0–13%。模擬的 DDR 寫入沒有延遲，所以「零散寫入在板上比較慢」的推測仍然成立，要上板才能確認。

## 4. D：各部分在等 memory / CPU / NPU 的比例

方法同 `report.md` 4.3：每個 cycle 歸到一類（`analysis/sim/breakdown.h`）。

![breakdown](out/v2/D_breakdown.png)

| 群組 | CPU 執行 | CPU 等 cache miss | coherence | NPU AXI beat | NPU 算不完 | 等 DDR | NPU 純計算 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FFN1 | 1.0% | 2.4% | 0% | 91.3% | 0% | 0.2% | 5.0% |
| FFN2+Res | 2.5% | 4.2% | 0.6% | 92.1% | 0% | 0.4% | 0.2% |
| LN1 | 11.9% | **20.0%** | 1.2% | 23.4% | **41.5%** | 0.6% | 1.4% |
| LN2 | 12.1% | **18.7%** | 1.2% | 23.7% | **42.2%** | 0.6% | 1.4% |
| AttnOut_FC+Res | 5.8% | 12.4% | 1.9% | 78.2% | 0% | 1.2% | 0.5% |
| Attn_core | 17.1% | 12.5% | 2.6% | 16.2% | **37.7%** | 2.8% | 11.1% |
| V_proj | 9.3% | 10.6% | 0.6% | 77.1% | 0% | 0.6% | 0.6% |
| QK_proj | 6.3% | 6.6% | 1.8% | 73.0% | 0% | 8.3% | 3.9% |
| Embedding+LN | 13.2% | 19.5% | 1.7% | 24.2% | 25.4% | 5.4% | 10.3% |
| Head | 28.0% | 23.9% | 0.3% | 47.6% | 0% | 0.2% | 0% |
| **全部** | **7.2%** | **10.3%** | 1.0% | **63.1%** | **14.2%** | 1.2% | 2.9% |

### 4.1 CPU 時間在做什麼（PC profile，樣本 1）

CPU 共 **1.96 M cycles（17.4%）**，其餘 9.28 M 停在 NPU 指令上等 NPU。

| 依群組 | CPU cycles | | 依函式（前幾名） | CPU cycles | 佔 CPU |
|---|---:|---|---|---:|---:|
| LN1 | 491k | | `fastnode::Run`（錄製好的小 node） | 244k | 12.5% |
| LN2 | 427k | | `EvalAddQuantized`（ADD） | 170k | 8.7% |
| Attn_core | 242k | | 匿名 `Eval`（MUL/RSQRT 等） | 159k | 8.1% |
| AttnOut_FC+Res | 170k | | `SquaredDifferenceEval` | 151k | 7.7% |
| FFN2+Res | 158k | | `lnchain::Run`（LN tail） | 104k | 5.3% |
| V_proj | 139k | | `RunBinary<AddLike>` | 91k | 4.7% |
| Embedding+LN | 125k | | `BatchMatMulEval` | 78k | 4.0% |
| 其餘 | 204k | | TFLM 框架（InvokeSubgraph、GetTensorShape、ResetTempAllocations、gplan 查表…） | 約 300k | 約 15% |

### 4.2 解讀

1. **FC 是頻寬瓶頸，已經到頂**：FFN 有 91–92% 的 cycle 都在傳 AXI beat，CPU 只佔 3–7%。只能靠頻率改善。
2. **LN 是 NPU 計算瓶頸**：42% 的時間「資料到了，NPU 收不下」，AXI 只用了 17%。逐元素一次只處理 1 個元素，和舊版結論相同。
3. **CPU 開銷變大，而且主要在等 cache miss**：
   - 舊版用延遲 40 量是 12.8%，這次用接近板上的延遲 74 量是 **17.4%**，其中 cache miss 10.3%，CPU 真的在執行只有 7.2%。
   - LN1+LN2 就佔了 CPU 時間的 47%（0.92 M）：每個 LN 有 10 個 node，每個 node 都要跑一次 TFLM dispatch、kernel 設定，碰到的程式碼和資料又容易 cache miss。
   - 前十名函式加起來只有 6 成，**沒有單一熱點**：要省就要讓 CPU 少跑幾個 node，而不是加速某一個函式。
4. **讀、寫沒重疊**：AttnOut 讀 67% + 寫 11% ≈ AXI beat 78%，寫回是在權重串流結束後才做。

## 5. E：Critical path（85 MHz 的餘裕、到 90 MHz 還差多少）

來源：`~/projects/aaml/hw-work/rtl5_85/`（Vivado 2024.1、預設策略、`clk_out2` 11.765 ns）。`paths.csv` 是 slack < 1.6 ns 的全部終點；最差路徑明細：`path_worst.rpt`、`path_npu.rpt`。

| | setup WNS | hold WHS | 低於 0.654 ns（90 MHz 會失敗） | 低於 1.239 ns（95 MHz 會失敗） |
|---|---:|---:|---:|---:|
| 85 MHz | **+0.022** | +0.009 | 554 個終點 | 2,862 個終點 |

### 5.1 最差的兩條

| | 路徑 | 邏輯級數 | 延遲（logic / route） | 原因 | 解法 |
|---|---|---:|---|---|---|
| **CPU**，+0.022 | `WB_Reg/r_reg_wr_en` → forwarding 選擇（fo 33/35）→ EX 運算元 → 除法器 `abs_divisor`（8 級 CARRY4）→ `SRTDivider/m_DIV_0_Reg` | 17 | 11.77（3.47 / 8.30） | 除法器在 forwarding 之後同一個 cycle 就取絕對值 | 運算元先存一拍再取絕對值：除法本來就是多 cycle，只多 1 cycle，模型裡除法也很少 |
| **NPU**，+0.235 | `u_fc/q8_y[6]` → `xw_data[6]_rep__20`（X store 寫入資料） | 1 | 11.21（0.72 / **10.49**） | 一條 net 扇出 166，要拉到散在全晶片的 125 個 lane | 依 lane 群組複製或加一級暫存（和舊版 `xw_we` 同一類問題） |

### 5.2 到 90 MHz 要修哪些（slack < 0.654 ns 的家族）

| 最差 slack | 終點數 | 邏輯級數 | 起點 → 終點 |
|---:|---:|---:|---|
| 0.022 | 92 | 17 | CPU WB → 乘除法器（上表） |
| 0.065 | 8 | 14 | CPU WB → EX_MEM result（forwarding → ALU） |
| 0.075 | 32 | 12 | CPU ibus → ibus（I-cache） |
| 0.160 | 75 | 12 | CPU WB → BTB |
| 0.164 | 18 | 14 | CPU EX_MEM → EX_MEM |
| 0.235–0.36 | 約 15 | 0–1 | NPU `q8_y` / `hold` / `cp2_word` → `xw_data`、`p0_w`（廣播扇出） |
| 0.251 | 19 | 14 | CPU WB → EX |
| 0.312–0.35 | 3 | 0 | CPU `npu_rs2_r` → NPU 設定暫存器 |
| 0.324 | 70 | 15 | CPU EX_MEM → BTB |
| 0.329 | 32 | 13 | CPU WB → ID |
| 0.342 | 8 | 14 | CPU D-cache → D-cache |

- **CPU 都是 forwarding 網路**：WB/EX_MEM 的結果經 forwarding 送進 ALU、除法器、分支比較（→ BTB）。要上 90 MHz，大概要把 forwarding 拆一級，或讓分支比較晚一拍，這會改到 CPU 的 IPC，工作量和風險都比 85 MHz 大。
- **NPU 只有扇出問題**，解法明確，風險低。
- 結論：90 MHz（約 −8 ms）**做得到但不划算**，除非其他項目都做完了。

## 6. 優化潛力總表（依「省多少 / 風險」排序）

| 項目 | 可省（cycles） | 約 ms（85 MHz） | 改哪裡 | 風險 | 依據 |
|---|---:|---:|---|---|---|
| **CPU 開銷：LN 的 10 個 node 收成一次** | 0.4–0.7 M（LN 的 CPU 0.92 M 的一半以上） | −5～8 | 只改軟體 | **低**：不碰 bitstream | 4.1：LN 佔 CPU 47%，cache miss 佔一半以上 |
| **FC 寫回和讀取重疊**（AttnOut、FFN2、V、QK） | 約 0.4 M | 約 −5 | NPU RTL（Y store 雙緩衝） | 中：要重跑 Vivado，CPU 只剩 22 ps，placement 一動就可能掉 | 3.1、4.2 第 4 點 |
| 除法器運算元先存一拍 | < 0.01 M | 0 | CPU RTL | 低 | 把 85 MHz 的餘裕從 22 ps 拉到約 0.06 ns（下一條是 WB → EX_MEM） |
| 逐元素加寬 2 倍 | 約 1.0 M | 約 −12 | NPU RTL | **高**：DSP 只剩 1 顆 | 3.1 LN |
| 90 MHz | cycles +0.7% | 約 −8 | CPU forwarding 網路 | 高 | 5.2 |

**建議順序**：先做 CPU 開銷（零 timing 風險）→ 除法器先存一拍，順便多爭取一點 85 MHz 的餘裕 → 再做 FC 讀寫重疊，每輪都重跑 Vivado。

## 7. 還沒做

- 這版的數字全部來自模擬（DDR 延遲固定 74、寫入沒有延遲）。上板後，用 `tools/op_trace.patch` 重量一次 trace，可以直接用 `analyze.py <trace> out/v2` 重算 A、C。
- QK_proj 在板上比模擬慢的原因（推測是零散寫入），一樣要上板才能確認。
