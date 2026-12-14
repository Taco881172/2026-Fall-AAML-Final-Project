# BERT-Medium NPU：Profiling 與優化潛力分析

資料：板上 per-node trace `Platform/tools/profiles/24_80mhz.trace`（step 24，80 MHz，5 筆樣本取平均）、
`bert_medium_int8.tflite`、`npu_fc.v`。重跑：`~/projects/aaml/.venv-analysis/bin/python analysis/analyze.py`，
所有數字與圖在 `analysis/out/`。

## 0. 結論摘要

| 項目 | 數值 |
|---|---|
| 目前 | 11.07 M cycles / 筆（node 加總），80 MHz → 138 ms（無 tracer 版 11.03 M、137 ms） |
| 現有硬體的理論下限 | ≈ 8.6 M cycles（目前達到約 77%）：排程、overlap 還能擠約 2.5 M |
| 拿掉「requant 一次一個」限制後的下限 | ≈ 6.85 M cycles（86 ms）。requant 寬度是 NPU 內部設計（`npu_fc.v`），**可以改**。這個下限裡有 5.5 M 是 FC 權重經 32-bit AXI 串流，這部分**改不了**（AXI 介面不能改），只能靠提高頻率 |
| 最大的單一機會 | LayerNorm 的兩趟逐元素運算（每層 SQDIFF + LN tail）：佔 23.7%，只用到 AXI 頻寬的 17%，卡在每 cycle 1 個元素 |

## 1. 量測方式檢查

**trace 本身（`OpTracer`，MicroProfiler 介面）可信。**
- 在 TFLM 每個 node 的 Eval 前後讀 `mcycle`，checksum 在 EndEvent 讀時間之後才算，不會汙染。
- node 加總 11.07 M 與無 tracer 的 Invoke 總時間 11.03 M 只差 0.4%，node 之間的 interpreter 開銷可忽略。
- 5 筆樣本差 < 0.2%（s0 暖機多 1.5 萬 cycles），平均即可。

**`profiling/` 舊腳本的問題（結論要修正）：**

| 腳本 | 判斷 | 問題 |
|---|---|---|
| `model_analysis.py` | 對 | dense MAC 與 shape 正確。但沒考慮「均勻 attention 層」Q/K 根本不算 |
| `software_profile.py` | **歸屬錯** | 照 node 歸類。隊友的軟體會把 FC **延後**到下一個 ADD 一起跑（`SetYStoreDeferred` → `npu_fc_run_resadd`），attention 也是整條鏈在 attn·V 那個 BATCH_MATMUL 才執行。所以 FFN2（≈2.5 M）被算進 Residual+LN，FC 只剩 4 千 cycles。照 op 分類會得到「ADD 佔 41.6%」這種誤導結果 |
| `roofline_analysis.py` | 單位對、少一條上限 | 500 MAC/cycle、4 B/cycle 正確。但沒有 requant 每 cycle 一個輸出的上限，所以 attention、LayerNorm 看起來離上限很遠，實際上它們是被 requant 卡住 |
| `hardware/counters.h` + `soc_probe.patch` | 方法可以 | Verilator 整顆 SoC，DDR 延遲是假設值（20/40/80），要拿板上 trace 校正（舊腳本有做）。結果檔已經不在了，要重跑 |

本報告改用「**工作群組**」歸屬：每層 42 個 node 依位置分 8 段，延後執行的工作留在同一段內：

| 群組 | 每層 node（j） | 內容 |
|---|---|---|
| QK_proj | 0–5 | K、Q 投影 FC + reshape/transpose |
| Attn_core | 6–10, 14–16 | QK^T、scale/mask、softmax、P·V（整條在 j=14 執行） |
| V_proj | 11–13 | V 投影 FC |
| AttnOut_FC+Res | 17–18 | attention output FC + residual ADD（FC 延後到 ADD 一起跑） |
| LN1 / LN2 | 19–28 / 32–41 | MEAN、SQDIFF、MEAN、eps、RSQRT、LN tail |
| FFN1 | 29 | 512→2048 FC（輸出留在 X store） |
| FFN2+Res | 30–31 | 2048→512 FC + residual ADD |

## 2. A：模型架構與 SW profiling

**架構**：embedding（GATHER + ADD + LN）→ 8 層 encoder（hidden 512、8 heads × 64、FFN 2048、seq 125）→ pooler（CLS 那一列 FC 512 + TANH）→ classifier（FC 2）。
共 358 個 node。dense MAC 合計 3.27 G（FC 3.15 G、BMM 0.13 G）。

**特別**：8 層裡有 6 層（0, 2, 3, 5, 6, 7）softmax 輸出是均勻的（量化後 scores 全一樣），
隊友在 Prepare 就判斷出來，**Q/K 投影和 QK^T 整段略過**，P·V 只要 V 的行總和。
只有第 1、4 層是真的算 attention。

### 2.1 照 op 類型（trace 原樣，**有歸屬偏差**，僅供對照）

| op | 次數 | 主要 shape | cycles | 佔比 |
|---|---:|---|---:|---:|
| ADD | 67 | [1,125,512]+[1,125,512] ×26 | 4,604,905 | 41.6%（含延後執行的 FC） |
| FULLY_CONNECTED | 50 | [1,125,512]×[512,512] ×24；×[2048,512] ×8；×[512,2048] ×8 | 4,043,625 | 36.5% |
| SQUARED_DIFFERENCE | 17 | [1,125,512]−[1,125,1] | 1,171,883 | 10.6% |
| BATCH_MATMUL | 16 | [1,8,125,64]×[1,8,125,64] ×8；[1,8,125,125]×[1,8,125,64] ×8 | 824,692 | 7.5%（含整條 attention） |
| MEAN | 34 | [1,125,512]→[1,125,1] | 157,609 | 1.4% |
| MUL | 60 | 多種 | 97,273 | 0.9% |
| RSQRT / SUB / RESHAPE / TRANSPOSE | 17/18/33/32 | | 126,077 | 1.1% |
| 其他（SOFTMAX、STRIDED_SLICE、TANH、GATHER、DEQUANTIZE、CAST、QUANTIZE） | 14 | | 43,537 | 0.4% |

完整版：`out/A_ops.csv`。

### 2.2 照工作群組（fusion 歸屬修正後，**以這個為準**）

![groups](out/A_groups.png)

| 群組 | cycles | 佔比 |
|---|---:|---:|
| FFN2+Res | 2,509,348 | 22.7% |
| FFN1 | 2,299,569 | 20.8% |
| LN1 | 1,317,268 | 11.9% |
| LN2 | 1,307,171 | 11.8% |
| AttnOut_FC+Res | 991,578 | 9.0% |
| Attn_core | 880,404 | 8.0% |
| V_proj | 709,357 | 6.4% |
| QK_proj | 563,625 | 5.1% |
| Embedding+LN | 367,904 | 3.3% |
| Head | 123,377 | 1.1% |

每層（`out/A_layers.csv`）：均勻層 ≈ 1.21 M，真 attention 層（1、4）≈ 1.85 M，最後一層 0.84 M（attention 之後只需要 CLS 那一列）。

## 3. B：隊友優化了哪些部分

![steps](out/B_steps.png)（`out/B_steps.csv`：每步各群組 cycles）

| 階段（step） | 做了什麼 | 主要受益群組 |
|---|---|---|
| 1–3 | FC/BMM 上 NPU → 125-lane 矩陣引擎 | FFN1+FFN2 31.3 G → 68 M |
| 4–5 | 逐元素（LN、residual）、BMM 上 NPU | LN 514 M → 33 M；Attn_core 145 M → 90 M |
| 7–8 | attention 整條鏈在 NPU；輸出直接寫成最終 layout；2 權重/cycle | 127.5 M → 37 M |
| 9–10 | LN tail 單趟、MEAN/SOFTMAX/TANH 查表 | LN2 6.5 → 2.4 M |
| 11 | 4 權重/cycle（= AXI 32 bit 滿載） | FFN1 5.3 → 3.1 M |
| 12–17 | Prepare 時規劃、FC+ADD 融合、FFN 中間結果留在 X store、小 node 用錄製結果 | FFN2 3.8 → 2.9 M |
| 18 | 單趟 softmax、寫回與運算重疊、residual 進 FC epilogue、MEAN 上 NPU | Attn_core 1.46 → 0.93 M |
| 20–24 | CPU critical path 改善，60 → 80 MHz；LN 輸出直接進 X store；均勻層 attn-out 單趟 | 時間 203 → 138 ms |

step 23→24 cycles 反而多 0.6%：可能是頻率提高後，DDR 延遲換算成 cycle 變多（未驗證）。

## 4. C：Roofline 與各部分的潛力

### 4.1 NPU 的四條上限（`npu_fc.v` 檔頭）

| 上限 | 值 | 說明 |
|---|---|---|
| MAC | 500 MAC/cycle | 125 lanes × 4 權重 |
| AXI 讀 / 寫 | 各 4 B/cycle | 32-bit，80 MHz = 320 MB/s，**AXI 介面不可改** |
| requant / 逐元素 | **1 輸出/cycle** | FC 每列權重結束時 125 個結果「每 cycle 做一個 requantize」；逐元素模式「每 cycle 一個元素」 |

FC(512→512) 每列權重 128 cycles、requant 125 個：剛好平衡。所以 FC 是 MAC 與 AXI 同時滿載（ridge point = 125 MAC/B，剛好等於 125 tokens 的重複使用率）。
但 **QK^T（每列只有 64 個權重、16 cycles，卻要 requant 125 個）和逐元素運算都被 requant 卡住**，AXI 頻寬只用到 9–18%。

![roofline](out/C_roofline.png)

圖中的 % 是相對於 MAC 峰值。最後一層 attention 之後只算 1 列，有效 MAC 很少，但權重照樣要讀完，所以 FFN 的點會偏低。各群組離自己上限多遠，請看 4.2 的表。

### 4.2 各群組（8 層合計）

| 群組 | 實測 | 現有 HW 下限 | 效率 | 拿掉 requant 限制下限 | 效率 | 卡在 | 可省（佔全部） |
|---|---:|---:|---:|---:|---:|---|---:|
| LN1 + LN2 | 2.62 M | 1.79 M | 68% | 0.45 M | 17% | requant（1 元素/cycle） | 0.83 M（7.5%）/ **2.18 M（19.7%）** |
| AttnOut_FC+Res | 0.99 M | 0.65 M | 66% | 0.65 M | 66% | AXI 讀（residual 先載入 + 權重） | 0.34 M（3.1%） |
| FFN2+Res | 2.51 M | 2.21 M | 88% | 2.21 M | 88% | AXI 讀 | 0.30 M（2.7%） |
| QK_proj（第 1、4 層） | 0.55 M | 0.26 M | **48%** | 0.26 M | 48% | MAC/AXI | 0.28 M（2.6%） |
| Attn_core（第 1、4 層） | 0.72 M | 0.44 M | 61% | 0.06 M | 9% | requant（QK^T 分數） | 0.28 M（2.5%）/ 0.66 M（5.9%） |
| FFN1 | 2.30 M | 2.10 M | 91% | 2.10 M | 91% | MAC = AXI | 0.20 M（1.8%） |
| V_proj | 0.71 M | 0.52 M | 74% | 0.52 M | 74% | MAC = AXI | 0.19 M（1.7%） |
| Attn_core（均勻層） | 0.16 M | 0.10 M | 61% | 0.10 M | 61% | AXI 讀（V） | 0.06 M |
| **encoder 合計** | **10.58 M** | **8.08 M** | **76%** | **6.35 M** | **60%** | | |

逐層明細：`out/C_roofline.csv`。下限假設完美重疊，所以「可省」是上限，不是一定做得到。

### 4.3 D：各部分在等 memory / CPU / NPU 的比例（SoC 模擬）

**方法**：用 Verilator 模擬整顆 SoC（隊友的 `tools/soc_sim`：真的 CPU、NPU、cache bridge RTL，跑真的韌體）。
每個 cycle 歸到下面其中一類（`analysis/sim/breakdown.h`）。node 的邊界和板上 tracer 一樣，用 `OpTracer::BeginEvent/EndEvent` 判斷。

| 類別 | 意思 |
|---|---|
| CPU executing | 沒有 NPU 指令，CPU 在跑（TFLM、kernel 準備、小 node） |
| CPU waiting cache miss | 沒有 NPU 指令，I/D-cache 有未完成的 DDR 存取 |
| D-cache coherence | NPU 的 CACHE 指令：在 NPU 讀寫前，把 D-cache 寫回或作廢 |
| NPU AXI beat | NPU 指令進行中，這個 cycle 有一個 AXI beat（傳輸頻寬在用） |
| NPU busy, AXI data waiting | DDR 資料已經送到，NPU 卻收不下（rvalid && !rready），表示 **NPU 自己算不完** |
| NPU waiting DDR latency | 有未完成的請求，但資料還沒到 |
| NPU compute, no AXI | NPU 在算，完全沒有 AXI 活動 |

跑法：`analysis/sim/run_breakdown.sh 40 2`（在副本 `~/projects/aaml/sim-work` 上執行，原 repo 不動），整理：`python analysis/breakdown_report.py <csv>`。
**正確性**：模擬跑了 2 筆樣本，2/2 PASS。樣本 1 的 node 加總是 10.58 M，板上是 11.07 M，**模擬比板上快 4.4%**（DDR 延遲固定 40 cycles、寫入沒有延遲、編譯器是 GCC 10.1）。

![breakdown](out/D_breakdown.png)

| 群組 | 模擬/板上 | CPU（執行+cache miss） | coherence | NPU AXI beat | NPU 算不完 | 等 DDR | NPU 純計算 | AXI 讀 / 寫使用率 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| FFN1 | 0.99 | 2.3% | 0% | 92.5% | 0% | 0.1% | 5.1% | 92% / 0% |
| FFN2+Res | 0.99 | 4.7% | 0.6% | 94.1% | 0% | 0.4% | 0.2% | 90% / 5% |
| LN1 / LN2 | 0.96 | **24%** | 1.3% | 26% | **46–47%** | 0.4% | 1.6% | 20% / 9% |
| AttnOut_FC+Res | 0.95 | 12.8% | 2.0% | 83.6% | 0% | 1.0% | 0.5% | 72% / 12% |
| Attn_core | 0.89 | 23.7% | 2.8% | 17.6% | **41%** | 2.6% | 12.1% | 13% / 4% |
| V_proj | 0.96 | 15.1% | 0.6% | 81.9% | 0% | 0.4% | 0.6% | 77% / 5% |
| QK_proj | **0.76** | 9.7% | 1.9% | 76.2% | 0% | 8.1% | 4.0% | 61% / 15% |
| Embedding+LN | 0.93 | 25.7% | 1.9% | 27.6% | 29% | 3.5% | 11.8% | 19% / 9% |
| Head | 0.97 | 43.9% | 0.3% | 55.6% | 0% | 0.1% | 0% | 55% / 0% |
| **全部** | **0.96** | **12.8%（1.36 M）** | 1.0% | 66.9% | 15.1%（1.59 M） | 1.0% | 3.0% | 62% / 6% |

**解讀**
1. **FC 是記憶體頻寬瓶頸，而且已經接近上限**：FFN1/FFN2 有 92–94% 的 cycle 都在傳 AXI beat，CPU 只佔 2–5%。在 AXI 介面不能改的前提下，只能靠提高頻率改善。
2. **LN 和 attention 是 NPU 計算瓶頸**：LN 有 46% 的時間是「資料已經到了，NPU 收不下」。這證實了 C 的推論：逐元素 pipeline 每 cycle 只處理 1 個元素、requant 也是 1 個/cycle。把它加寬是第一優先。
3. **CPU 開銷佔 12.8%（約 1.36 M cycles，17 ms）**：
   - 集中在 LN1/LN2（每段約 30 萬）、Attn_core（19 萬）、AttnOut（12 萬）、FFN2（12 萬）、V_proj（10 萬）。
   - 也就是 NPU 指令之間 CPU 在跑的 TFLM、kernel 設定、小 node（MEAN、RSQRT 等），其中將近一半是在等 cache miss。
   - 把多個 NPU 工作合併成一次下指令，或讓小 node 也在 NPU 上一起做，都能減少這一塊。
4. **讀和寫沒有重疊**：AttnOut 的 AXI 讀取使用率 72%，加上寫入 12% ≈ 84% ≈ beat 的佔比。這表示寫回（YWRITE）是在權重串流（WSTREAM）結束後才開始，沒有同時進行。讓兩者重疊，最多可以再省寫入那 12%。
5. **QK_proj 在板上比模擬慢 24%**，其他群組只差 1–7%。
   - Q/K 是一個 head 一個 head 寫回（`npu_fc_run_split`，K 還是 transpose 的 `FLAGS.flat`），每段 burst 很短。它的 AXI 寫入使用率是 15%，在所有群組中最高，而且等 DDR 的比例（8.1%）也最高。
   - 模擬裡的 DDR 寫入沒有延遲，真正的 DDR 遇到短而零散的寫入會比較慢。
   - **推測**這就是 C 裡 Q/K 只跑到 48% 的主因，要上板才能確認。DDR 延遲改成 80 的模擬結果見下方。

**對 DDR 延遲的敏感度**（`run_breakdown.sh 80 2`，2/2 PASS；`out/D_breakdown_lat80.csv`）

| | 延遲 40 | 延遲 80 |
|---|---:|---:|
| 模擬/板上（全部） | 0.956 | 1.014 |
| CPU（執行+cache miss） | 12.8% | 17.5%（cache miss 從 5.9% 變成 11.0%） |
| FFN1 / FFN2 的 AXI beat | 92.5% / 94.1% | 91.2% / 91.9% |
| LN 的「NPU 算不完」 | 46–47% | 41–42% |
| QK_proj 模擬/板上 | 0.76 | 0.80 |

- 板上的實際延遲大約落在兩者之間（約 60–70 cycles）。
- **結論不會因此改變**：FC 卡在 AXI、LN 卡在 NPU 計算，兩種延遲下都一樣。
- 會變的是 CPU 開銷：介於 12.8% 和 17.5% 之間，大約 1.4–1.9 M cycles。延遲越大，cache miss 越貴。
- QK_proj 即使讀取延遲加倍，模擬還是比板上快 20%。所以差距不是讀取延遲造成的，比較支持「寫入零散」的推測（模擬的寫入沒有延遲）。

## 5. 優化候選（初估，依 roofline 上限排序；實際評估見第 7 節）

1. **逐元素引擎加寬到每 cycle 4 個元素**（LN 的 SQDIFF 和 LN tail、embedding 的 ADD）：上限可省 ≈ 2.2 M（20%），NPU 的 requant/表格要複製 4 份，面積 LUT 會增加，也可能影響時序。
2. **QK^T 的 requant 加寬**，或 QK^T 改成每列處理多個 head：第 1、4 層可省 ≈ 0.4–0.6 M。
3. **第 1、4 層的 Q/K 投影只跑到 48%**：要查清楚為什麼一個 FC 要 13.6 萬 cycles（理論 6.6 萬）。可能是 x 重新載入，或輸出是 transpose 寫回，需要模擬確認。
4. **AttnOut_FC+Res 66%**：residual 的 YLOAD 和 FC 權重串流是先後進行的，可以重疊。
5. **頻率**：FC 權重串流的 5.5 M cycles 是硬底線，只有提高頻率能縮短。每多 5 MHz ≈ −8 ms。需要 timing report 看 critical path。
6. **NPU 指令之間的 CPU 時間佔 12.8–17.5%（約 1.4–1.9 M，見 4.3）**。其中 LN1、LN2 各約 0.3 M，將近一半是 cache miss。把更多工作合併成一次 NPU 指令，可以減少這一塊。
7. **寫回和讀取重疊**（AttnOut、FFN2+Res、V_proj）：寫入目前佔 5–12% 的時間，沒有和讀取重疊。

## 6. E：Critical path（能不能再提高頻率）

來源：`Platform/build/reports/post_route_timing_summary.rpt`（12/14 18:48 產生，WNS +0.134 ns，與 README 一致）。
CPU/NPU 時脈是 `clk_out2`，12.5 ns（80 MHz）。DDR 那一側（MIG `ui_clk`）是 81.25 MHz，中間經 SmartConnect 跨時脈。
重跑：`python analysis/timing.py` → `out/E_paths.csv`。

| slack | logic levels | 延遲（logic / route） | 起點 → 終點 |
|---:|---:|---|---|
| 0.134 | 0 | 11.68（0.46 / **11.23**） | `NPU u_fc/xw_we_reg[1]_rep` → `lane[83].u_xram/mem_reg`（X store 的 BRAM） |
| 0.149 | 16 | 12.15（2.82 / 9.33） | `CPU EX_MEM/r_rd` → `m_RAS/stack_reg`（return address stack） |
| 0.157 | 18 | 12.25（3.79 / 8.45） | `CPU EX_MEM/r_mem_ctrl` → `WB_Reg/r_result`（load 結果對齊） |
| 0.178 | 16 | 12.13 | `CPU EX_MEM/r_rd` → `m_RAS/stack_reg`（其他 bit） |
| 0.195 | 0 | 11.61 | `NPU xw_we_reg[1]_rep` → `lane[81].u_xram` |

**解讀**
- **NPU**：X store 的 byte write-enable（`xw_we`，`npu_fc.v:749`）要扇出到 125 塊 BRAM，這些 BRAM 散在整顆晶片上。這條路徑沒有邏輯，延遲幾乎全是繞線。
  - 解法：多加一級 pipeline 暫存，或依 lane 群組複製 `xw_we`，每組一份 `(* max_fanout *)`，讓每份只驅動附近的 BRAM。
  - 這樣 X store 的寫入會晚一拍，要確認讀寫順序沒有衝突。
- **CPU**：EX/MEM 的 `rd` 經 16 級邏輯才到 RAS（猜測是 forwarding、比較、push/pop 判斷串在一起）。load 對齊到 WB 也有 18 級。
  - 隊友 step 23、24 已經處理過同一類路徑，再往下修要進 Backend 原始碼看。
- **要上 85 MHz（11.76 ns）**：上面每條都要再省約 0.6 ns。報告只列了每個 clock group 最差的 10 條，不知道 0.134 到 0.9 ns 之間還有多少條。
  - 需要用 Vivado 打開 routed checkpoint，跑 `report_timing -max_paths 1000 -nworst 1 -group clk_out2_MMIO_clk_wiz_0_1` 才知道全貌。WSL 裡找不到 `vivado`。
- **划算嗎**：+5 MHz ≈ −8 ms（約 6%）。修這兩條的工作量，和 4.2 表裡的 LN 加寬差不多。但提高頻率是對整體都有效，LN 加寬只改善一部分，所以兩者可以一起規劃。

## 7. 優化評估：每一項能快多少（取代第 5 節的初估）

第 5 節的數字是 roofline 上限。這一節改用 SoC 模擬的狀態 cycles、完整 timing path 分布和資源報告重新估算。
腳本：`estimate.py`（NPU 改動）、`timing_paths.tcl` + `timing.py`（頻率）、`cpu_profile.py`（CPU 開銷）。

| 項目 | 能省（cycles） | 能省（ms） | 代價 / 風險 | 依據 |
|---|---:|---:|---|---|
| **85 MHz** | cycles +0.6% | **約 −7 ms（5%）** | 中：493 個終點，約 7 類路徑（CPU RAS 256、inst_buf 71、WB 30、EX_MEM 15、dcache 16；NPU MAC pipeline 50、X store 18），最差只差 0.4–0.6 ns | Vivado 打開 routed dcp，抓 slack < 1.6 ns 的全部終點（2394 個） |
| 90 MHz | cycles +1.3% | 約 −13 ms | **高**：1458 個終點，散在 register file、BTB、乘除法器、ibus 等十幾個模組 | 同上 |
| **FC 寫回和讀取重疊** | 0.44 M（4%） | 約 −5.5 ms | 中：Y store 要雙緩衝（BRAM 剩 25%） | 模擬：FC 的 S_YWRITE 都在權重串流之後；AttnOut 123k、FFN2 123k、QK 108k、Attn 55k |
| **CPU 開銷** | 實際約 0.3–0.6 M（3–5%） | 約 −4～8 ms | 中：只改軟體，要維持 bit-exact | PC profile（延遲 60）：CPU 1.65 M（15.2%），**沒有單一熱點**。分散在 358 個 node，平均每個約 4.6k cycles。最大的是 `fastnode::Run` 207k、ADD Eval 144k、SQDIFF Eval 127k、`lnchain::Run` 88k。以群組看，LN1/LN2 各約 0.37 M 最多：每個 LN 有 10 個 node，每個都要付一次 TFLM 的 dispatch 開銷和 cache miss |
| 逐元素加寬 2 倍 | 1.0 M（9%） | 約 −12 ms | **高**：約多 15 顆 DSP，要把 4 對 MAC 改用 LUT 做，LUT 用量從 76% 升到約 80%，還要改逐元素 pipeline、查表埠、Y store 寫入 | 模擬：S_EW 時間換成 max(EW/2, 讀 beat, 寫 beat) |
| 逐元素加寬 4 倍 | 1.45 M（13%） | 約 −18 ms | **很高**：約多 45 顆 DSP，11–12 對 MAC 改用 LUT 做，LUT 用量約 89% | 同上 |
| Q/K 投影（第 1、4 層） | 最多 0.28 M（2.6%） | 約 −3.5 ms | 原因還沒確認（推測是零散寫入），**要上板** | C、D |

資源現況（`post_route_utilization_*.rpt`）：LUT 48.3k/63.4k（76%）、BRAM 101/135（75%）、**DSP 239/240**。
NPU 的 DSP 分配：MAC 55 對 × 4 = 220 顆，requant 等約 15 顆；另外 8 對 MAC 已經用 LUT 實作（每對 410 LUT，用 DSP 做的每對只要 91 LUT）。

**執行順序**（10 天，以「每單位工作量省最多、而且不用上板也能驗證」排序）：
1. **85 MHz**：修 NPU `xw_we` 扇出、MAC pipeline、CPU 的 RAS/WB/inst_buf。每一輪都用 Verilator 確認 PASS，再跑 Vivado 確認 timing。約 −7 ms。
2. **FC 寫回和讀取重疊**：約 −5.5 ms。Vivado 跑實作的時候可以同時做。
3. **CPU 開銷**：把每個 LN 的 10 個 node 收成一次處理（其餘 node 直接略過），約 −4～8 ms。
4. 時間夠才做逐元素加寬 2 倍，約 −12 ms。

1 到 3 做完的估計：約 **138 → 120–123 ms**；加上第 4 項約 **108–111 ms**。各項會互相影響，例如頻率提高後 cycles 也會變多，所以不能直接相加。這是估計值，實際要做完才知道。

## 8. 還沒做

- 4.3 的模擬用固定 DDR 延遲、寫入不計延遲，和板上差 4–5%（QK_proj 差 24%）。要用 CPU/NPU 拆分來下最後決定前，最好上板確認一次。
- A–C 的數字都來自 step 24 的 trace，最終版與它相差 < 0.5%。要報告用最新數字的話，用 `tools/op_trace.patch` 上板重測。
- FC 權重串流「只能靠頻率」的前提是權重格式和資料流不變。無損壓縮權重理論上可以減少搬運量（int8 約 10–15%），但要加解壓縮硬體，10 天內不划算；權重總共約 25 MB，晶片上的 BRAM 只有約 600 KB，也放不下。
