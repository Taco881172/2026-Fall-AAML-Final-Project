# 設計：第 25–41 步改了什麼

**目標｜在第 24 步（137 ms）之上，一路推進到 105 MHz、全晶片內資料閉環與無損硬體權重熵編碼（板上 5 筆全數穩定 76 ms，合計 382 ms / `40,156,195` cycles）。**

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
| 36 | LN 變異數計算與寫回搶 Y store；首次推論 LN 錄製較慢 | NPU rev 13 寫回順便查表加總（`FLAGS.tbl`）；`Prepare` 完成時預組 `LnGroup` | 95 MHz，板上 94 ms（5 筆 470 ms） |
| 37 | 3 個非 Y store 的 LN 沒融合；最後一層單列運算與死節點進 kernel 開銷大 | 17/17 LN 全部融合、單列 NPU FC/LN、零拷貝 `STRIDED_SLICE`、`InvokeSubgraph` 快速跳過 | 95 MHz，板上 93 ms（5 筆 465 ms） |
| 38 | I-cache LUT 壅塞卡住 100 MHz；多列寫回每列重發 AXI burst | I-cache tag/valid 進 BRAM；NPU `y_contig` 合併連續寫回；DDR residency 免掃 D-cache | 100 MHz，WNS +0.136，板上 86 ms（5 筆 434 ms） |
| 39 | 105 MHz 卡在分支 flush、D-cache 位址 mux、DSP 乘法器與 barrel shifter | 複製單 LUT6 `redirect_flush`、提前暫存 D-cache 位址、原生 `DSP48E1` 管線、radix-4 shifter | 105 MHz，WNS +0.054，板上 82–83 ms（5 筆 414 ms） |
| 40 | LN、Attention `Q·K^T`/`P·V`、Uniform `BMM` 與 Embedding 仍有晶片外往返與單列 drain 瓶頸 | NPU rev 16：16 個全寬 LN 晶片內閉環、FC 每拍 2 token drain、`P·V` 直寫 `X store`、`OP_CSREQ` 與 `CFG_EW_RBASE` | 105 MHz，WNS +0.140，板上 76–77 ms（5 筆 382 ms） |
| 41 | FC 權重仍以原始 8-bit 讀取 DDR3（約 21.2 MB/筆）；Embedding 重複 `[PAD]` 列逐列重讀 DDR3 | NPU rev 17：`.noinit` 4 路並行 Canonical Huffman 硬體串流解碼（`FLAGS.wcomp`、`VEC 10`）、Embedding `OP_YLOAD` + `NPU_VEC_COL` 批次化、轉置 `K` 單趟 `START` | 105 MHz，WNS +0.002，DDR3 讀 −10.39 MB/筆，板上 **5 筆全 76 ms**（合計 **382 ms** / `40,156,195` cycles） |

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

## 第 36 步：NPU rev 13 與 Prepare 期 LN 群組融合，95 MHz

- **NPU rev 13（`FLAGS.tbl`）**：LN 的 `SQUARED_DIFFERENCE` 每列先對 256 種輸入值建結果表，寫回器把 Y store 寫回 DDR 時順便查表累加列總和，省去分開掃描的等待（每筆約 −21 萬 cycles）。同時將 BTB 更新延後一拍、walker 位址選擇改單一暫存器。
- **Prepare 期預組 `LnGroup`**：在 `AllocateTensors()` 結束（`PlanFinished`）時就根據靜態圖與量化參數組好十節點 LayerNorm 群組描述符（`GroupRun`），讓第 1 筆 `Invoke()` 也直接走融合路徑，不再有首次錄製落差。
- 板上 5 筆 470 ms（`44,722,089` cycles，`27_95mhz_rev13.trace`）。

## 第 37 步：全圖 17 個 LN 融合、單列 NPU 路徑與快速派發，95 MHz

- **17/17 LayerNorm 全部融合**：將 `LnGroup` 擴展到輸入不在 Y store 的 3 個 LayerNorm（embedding 與最後區段），全圖 17 個 LN 皆由第一個 `MEAN` 一次跑完。
- **單列與零拷貝路徑**：最後一層 `[CLS]` 單列 `FULLY_CONNECTED` / LayerNorm 直接走 NPU；`STRIDED_SLICE` 符合前綴條件時改用零拷貝 alias；uniform-head attention 的 `V` 投影由 `NpuFcColsumDirect` 直接在 NPU 算好 column sums；`InvokeSubgraph` 在無 profiler 時直接跳過死節點與已被吸收的節點（`SkipNode`，並修正多輸出節點的 `IsDead` 檢查）。
- 板上 5 筆 465 ms（`44,253,288` cycles，`28_95mhz_step4.trace`）。

## 第 38 步：100 MHz、NPU `y_contig` 連續寫回與 DDR 快取承諾

- **100 MHz 時序收斂**：把 64 KB I-cache 的 tag 與 valid 陣列移進 BRAM（`icache_plus.v`，省約 3.3 k LUT 並消除分散式 RAM 長走線），搭配 `ForwardUnit.v` / `MEM.v` / `npu_fc.v` 扇出與管線切分，在不改 `build_SoC.tcl` 下於 100 MHz 收斂至 WNS +0.136 ns。
- **NPU `y_contig` 連續寫回合併**：當輸出寬度等於單列 stride（512 bytes）或只有單列（`rows == 1`）時，寫回器跨列合併成連續的長 AXI burst（單是 64 KB FC 就省約 15.9 萬 cycles/筆）。
- **DDR residency 快取掃描省略**：由 NPU 直接寫入 DDR 且 CPU 未曾覆寫的 `SlotBuffer` 與 split/merge 輸出標記 `SetInDdrPrefix`，下游 `BATCH_MATMUL` 以 `npu_promise_in_ddr` 略過多餘的 D-cache write-back walk（每筆少約 8 萬次 cache line 檢查）。
- 板上 5 筆 434 ms（`43,465,710` cycles，每筆 86–87 ms，`29_100mhz_ycontig.trace`、`30_100mhz_step4b.trace`）。

## 第 39 步：105 MHz 結構性時序收斂（板上 82–83 ms）

把 105 MHz（週期 `9.524 ns`）所有違規路徑逐一從結構上切開，全程維持範本 `build_SoC.tcl` 與 `.xdc` 不變：

| 區塊 | 改法 | 檔案 |
|---|---|---|
| 分支 flush 與目標位址 | `BranchUnit` 輸出 `(lt_o, eq_o)`，以 Shannon 展開複製三組單 `LUT6` 的 `redirect_flush*`；分支／`JALR` 目標改走獨立加法器，脫離 `ALU_out` | `BranchUnit.v`、`Backend_top.v`、`PipelineCtrl.v` |
| 指令解碼扇出 | `ID_Reg` 拆開 `payload_en` 並拿掉 `reg_inst[31:0]` 的同步 `clear`，改由 `Decode` 以 `ID_pc_valid_out` 遮罩控制訊號，從 `redirect_flush` 扇出移除 97 個 FF | `ID_Reg.v`、`Decode.v` |
| D-cache 位址與 clean | 在 `Backend_top` 提前一拍暫存完整 32-bit `d_cache_daddr_r`（拿掉 tag 比對前的兩層 32-bit mux）；`clean_all_i` 加一拍 `CL_PREP` 並讓 `idx_n` 只看已暫存的 `cs` | `Backend_top.v`、`dcache_pro.v`、`mmu_cache_ctrl.v`、`RAS.v` |
| 乘法器 | 輸入運算元先暫存一拍並拿掉乘積非同步 reset，讓 Vivado 原生收進 `DSP48E1` 內部管線暫存器（每筆僅 +4.9 k cycles = +0.06%，消除 49 個 >4 ns 的 DSP 違規終點） | `DSP_Multiplier.v` |
| Forwarding 與 Shifter | `ForwardUnit` 為 ALU、shifter、branch 各自複製 2-bit 選擇暫存器；獨立 5-bit `shamt_w`（扇出 83 → 4）；barrel shifter 改寫成 3 級 `LUT6` 的 radix-4 架構 | `ForwardUnit.v`、`Exec.v`、`ALU_top.v`、`ALU.v`、`ALU_barrel_shifter.v` |
| NPU 微幅修整 | walker 提前暫存 `c_is_head / c_is_last` 取代 32-bit 比較；簡化 `npu_fc.v` 的 `tbl_room_n` 判斷 | `NPU.v`、`npu_fc.v` |

- **結果**：105 MHz 時序一次全過（**WNS +0.054 ns、WHS +0.012 ns、WPWS +0.206 ns**，47.7 k LUT / 49.3 k FF / 129 BRAM / 240 DSP）。
- **板上實測**：5 / 5 PASS，5 筆合計 **414 ms**（`43,517,982` cycles；第 0 筆 **83 ms**，第 1–4 筆穩定 **82 ms**，逐節點 checksum `31_105mhz_final.trace` 與 host 參考 0 mismatch）。

## 第 40 步：NPU rev 16 晶片內資料閉環與 2-Token FC Drain（板上 76–77 ms）

- **16/16 全寬 LayerNorm 晶片內閉環（rev 14）**：修正 `graph_plan.cc` 的 `ln_y_onchip_ok` 危害檢查（精確識別 0-NPU-job `SOFTMAX`、非 4 倍數／純量 `EW` 與 `rmem` 使用者），讓全部 16 個 64 KB LayerNorm 的輸入與輸出皆留在晶片內，單筆 DDR 寫入降至僅約 392 KB（`249 / 358` 個節點免寫回 DDR）。
- **FC 每拍 2-Token Drain 與 `P·V` 直寫 `X store`（rev 15）**：`OP_FC`（非 flat、非 resadd）重用閒置的 `u_rq5`（0 新增 DSP）、奇偶交錯 `ymem`（`logical_b ^ addr[7]`）與雙 bank `rowmax`/`rowcnt`，以每拍 2 個 token 排空累加器；並新增 `CFG_XW_BASE`（`128` words），讓 Layer 1 & 4 多頭 `P·V` 直接拼入 `X store` block 1 供下游 `AttnOut + ResAdd` 免 `XLOAD` 讀取（`BATCH_MATMUL` 總耗時砍半，省 43.0 萬 cycles/筆）。
- **Uniform `BMM` `OP_CSREQ` 與 Embedding `CFG_EW_RBASE`（rev 16）**：新增 `OP_CSREQ` 在晶片內直接把 `colsum` 重新量化廣播至 `Y store` / `X store`，並新增 `CFG_EW_RBASE` 讓兩段式 gathered embedding `ADD` 直接在 `Y store` 累加並計算列總和餵進 `Emb-LN`。
- **結果**：105 MHz 時序一次全過（**WNS +0.140 ns、WHS +0.007 ns、WPWS +0.206 ns**，48.1 k LUT / 48.1 k FF / 129.5 BRAM / 240 DSP），合成網表回放 5 組全數 `mismatching_cycles=0`。
- **板上實測**：5 / 5 PASS，5 筆合計 **382 ms**（`40,212,586` cycles；第 0 筆 **77 ms**，第 1–4 筆穩定 **76 ms**，逐節點 checksum `32_105mhz_rev16.trace` 與 host 參考 0 mismatch）。

## 第 41 步：NPU rev 17 無損 4 路 Canonical Huffman 權重熵編碼與 Embedding 批次化（板上全 76 ms）

- **硬體 4 路並行 Canonical Huffman 權重串流解碼器（rev 17）**：在不更動 `bert_medium_int8.tflite`、不增加 `main.bin` 任何一個 byte 的前提下，於 `linker.ld` 新增 `.noinit (NOLOAD)` 區段（20.5 MB），在 `AllocateTensors()` 結束（`Finalize`）時掃描 55 個活的 FC 權重 slice（共 21.23 MB，跳過 16 個死節點 Q/K FC），建立單一最大 11-bit（Kraft sum = 2048）Canonical Huffman 碼表寫入 `VEC 10`（`NPU_VEC_WCOMP`，75 words），並以直接目標槽排程編碼成 4 路交錯 MSB-first 32-bit 位元流。`npu_fc.v` 透過 2-word 預填（`credit = 64`）之 16 項 `wc_req_mem` 請求佇列、雙級管線共用 32-to-96 位移補充器、單調溫度計碼長解碼與 3 項輸出緩衝佇列，每拍無損還原 4 個 INT8 權重（單筆 DDR3 讀取減少 `2.60 M` AXI beats / `10.39 MB`）。
- **Embedding 重複 Token 批次化與轉置 `K` 單趟 `START`**：`TryNpuGathered` 先以單發 `OP_YLOAD` 預載 `other` 至 `Y store`，再把連續相同 token ID（如尾端約 100 列 `[PAD]`）改用單次 `NPU_VEC_COL` + `CFG_EW_RBASE` 多列批次完成（`node 6 + 7` 省 3.56 萬 cycles/筆）；Layer 1 & 4 轉置 `K` 投影（`FC 59 & 185`）合併為單趟 `OUTC=512` `FLAGS.flat` 壓縮權重執行，並重新產生零衝突 `hot_text.ld`。
- **結果**：105 MHz 時序一次收斂（**WNS +0.002 ns、WHS +0.006 ns、WPWS +0.206 ns**，51.5 k LUT / 49.7 k FF / 129 BRAM / 240 DSP），門級網表回放 5 組全數 `mismatching_cycles=0`。
- **板上實測**：5 / 5 PASS，5 筆合計 **382 ms**（`40,156,195` cycles；`public_test_0` 至 `public_test_4` **全部 5 筆皆穩定 76 ms**，單筆純節點總和降至 `7.99 M` cycles，逐節點 checksum `33_105mhz_rev17_wcomp.trace` 與 host 參考 0 mismatch）。

## 第 44 步：NPU rev 20，LayerNorm 一趟完成、`[PAD]` embedding 列預算與 CPU 簿記（100 MHz，板上 5 筆 314 ms）

第 42、43 步（FFN2 動態跳零、4-lane LN 尾段、關掉 Huffman 解碼器）見 `HISTORY.md`。

- **問題**：一個全寬 LayerNorm 要對 Y store 掃兩趟：變異數一趟（每列先用兩條 lane 算出 256 項的查表，再查表加總）17.4k cycles，尾段一趟 16.1k，加上兩次 MEAN 與各張表的載入，共 39.1k NPU cycles。尾段要用的 `r`（變異數的倒數平方根）必須等該列整列加總完才知道，所以兩趟無法直接合併。
- **LayerNorm 一趟完成**（`npu_fc.v` 的 `f_ln1p`，`FLAGS` bit 13；軟體在 `fast_node.cc` 的 `BuildOnePass`、`GroupRun`，`npu_api.h` 的 `npu_lntail_run`）：
  - 每列的查表只由該列的 mean 代碼決定，所以每個 LayerNorm 的 256 張表（256 x 256 byte）在 `Prepare` 用該群組 `SQUARED_DIFFERENCE` 節點自己的元素函式算好、寫回 DDR。NPU 每列用 64 個 beat 把該列的表載入 `gt0..3`（提前兩列發出讀取請求，資料在讀取 FIFO 裡等）。
  - 掃描 Y store 加總的同時，把讀到的 word 存進兩列深的延遲緩衝（`xdly`，LUT RAM）。
  - 第二個 MEAN 的 255 個門檻、epsilon ADD 的查表和 RSQRT 的查表在 `Prepare` 折成一個「列總和 -> r」的階梯函式（最多 127 階，放在 `rmult`）；一列掃完後用 7 步二分搜尋（約 15 cycles）得到 r。
  - 尾段（4 lane）從延遲緩衝讀同一列的 x，落後掃描一列多一點。穩態每列 128 cycles，一個 LayerNorm 19.8k NPU cycles。
  - 不能用一趟的情況（RSQRT 對某個變異數代碼無定義、階梯超過 127 階、輸出要寫回 DDR、最後一層只算第 0 列的兩個 LayerNorm）照舊走兩趟。
- **`[PAD]` embedding 列**（`fast_kernel.h` 的 `PlanGatheredAdd`、`TryNpuGathered`）：embedding 的 `ADD` 一個運算元是 GATHER 的常數表、另一個是常數，所以表的第 0 列（`[PAD]`）對每個位置的結果與輸入無關。`Prepare` 把 125 列全算好（連同列總和，以及後面 LayerNorm 第一個 MEAN 對這些列的結果）；推論時如果 token 序列結尾是一串 0，就用 `OP_YLOAD` 載入這些列，只計算前面真正的 token。sample 1（2 個真實 token）的 embedding `ADD` 從 81.2k 降到 18.3k NPU cycles；125 個真實 token 的輸入不受影響。
- **CPU 端的簿記**：整顆 SoC 模擬的 PC 剖析顯示一筆推論 5.70M cycles 中有 0.72M 不在等 NPU，分布很平，幾乎都是 cache miss（一次簿記呼叫約 150 cycles）。做了四件事：`graph_plan.cc` 把每個 tensor 的七個狀態陣列併成一筆 16-byte 紀錄（`TensorForm`）加一個旗標 byte；`micro_graph.cc` 的快速迴圈把每個節點的輸出 tensor 記在小陣列裡，被跳過的節點不再讀節點本身（`fastnode::SkipOutput`）；kernel 開頭的死節點檢查在快速迴圈內不重做（`gplan::SetNodesChecked`）；FFN down-projection 轉置權重池對齊 4 KB（原本每 8 個 512-byte 列有 1 列跨 4 KB 邊界，NPU 要多發一個讀取 burst；池子落在哪個位址取決於前面連結了多少東西）。
- **驗證**：新的 `--selftest-ln1p`（隨機查表、門檻、mean 代碼與尾段參數，含 AXI 停頓與 dirty 寫回注入）、cosim-full 與 10 筆隨機輸入逐節點 bit-exact、快速迴圈（`HOST_NO_PROFILER=1`）、強制走兩趟路徑（`--ln-two-pass`）、不用預算列（`--no-pad-rows`）、`--ln-cpu` 也 bit-exact、opt-check 35 筆、7 個突變中 6 個被測試抓到（剩下一個是在現有時序下不會成為限制條件的保護閘，另有模擬斷言）、網表回放（加入 ln1p 一組）全數 0 mismatch、整顆 SoC 模擬。
- **結果**：100 MHz，WNS +0.112 ns、WHS +0.008 ns，55.3 k LUT（合成後 +367）。板上 5 / 5 PASS，5 筆合計 **314 ms**（`31,499,578` cycles，每筆 58–66 ms），逐節點 checksum（`36_100mhz_ln_one_pass.trace`）與 host 參考 0 mismatch。

## 第 45 步：NPU rev 21，105 MHz 時序收斂與熱程式碼重新擺放（板上 5 筆 296 ms）

- **現象**：第 44 步的邏輯在 105 MHz 連跑數次，每次失敗的路徑家族都不同（元件已滿：LUT 87 %、slice 99 %），WNS 依序為 -0.235、-0.265、-0.248、-0.447、-0.063、-0.074 ns。
- **做法**：出現一組就修一組，全部在 `npu_fc.v`，CPU RTL 沒有動：
  - 一趟 LayerNorm 的查表載入 strobe `lt_fire` 改由暫存器直接算（原本經過 serializer 的 ready 鏈，是一條 11 層的假路徑）。
  - 列擷取訊號 `p6_cap`（推 125 x 28 個 shadow 暫存器的 CE）提早兩拍算好，經兩級暫存器分送（`p4_cap`、`p5_cap`）：複本的 D 是暫存器直接輸出，可以放在負載旁邊。
  - MAC 各 lane 的 x 鎖存致能 `p1_x_en` 的複本改由單一暫存器 `x_en_m` 驅動。外積模式下 x 因此晚一拍鎖存（`O_MAC` 的第一拍而不是 `O_XLAT2`），此時 X store 的讀出還是同一個 word，第一個乘積也還要三拍才用到 x。
  - 一趟完成的旗標 `f_ln1p` 改用暫存器（它進到列總和寫入資料與 x 來源的多工器選擇端）。
  - 拿掉一般型兩趟 softmax（`SM_EN = 0`，`OP_SMSUM` / `OP_SMOUT`）：本模型的 softmax 全是退化型（`OP_SMDEG`），X store 寫入位址／資料與 requantize 的每列 multiplier 等多工器少一個分支。軟體 `NPU_REV 21`：`NpuAttnSupported` 要求退化型，其餘情況走 CPU 路徑。
  - 每項修改都附 `ifndef SYNTHESIS` 斷言比對新舊訊號。
- **驗證**：cosim 全套自測、cosim-full、10 筆隨機輸入、快速迴圈、各退回路徑皆 bit-exact；網表回放 6 組全數 0 mismatch；乾淨 clone 重建得到相同的 WNS。
- **熱程式碼重新擺放**：`sw/runtime/hot_text.ld` 改用「交件版韌體」的剖析重新產生。整顆 SoC 模擬的 PC 剖析原本靠 OpTracer 的符號劃分節點，所以只能剖析帶追蹤的韌體，熱點分布和交件版不同（第 43 步用那種剖析重排反而變慢）；把 `SOC_PROF_SYMS` 設成 `MicroInterpreter::Invoke`（兩次）與 `perf_print_cycles` 的位址就能直接剖析交件版。原擺放有 175 條執行到的程式碼行超出所屬 I-cache 組的 2 way，新擺放剩 38 條；板上每筆少約 7.8 萬 cycles。
- **結果**：105 MHz，WNS +0.024 ns、WHS +0.010 ns、WPWS +0.206 ns，55.0 k LUT。板上 5 / 5 PASS，5 筆合計 **296 ms**（`31,183,254` cycles，每筆 54–62 ms；只升頻、不重排時是 300 ms），逐節點 checksum（`37_105mhz_timing.trace`）與 host 參考 0 mismatch。

## 第 46 步：NPU rev 22，命令表、均勻 head 捷徑、邊算邊寫（110 MHz，板上 5 筆 240 ms）

- **問題**：一筆推論有 0.66 M cycles 花在 CPU（設定 NPU、簿記、cache miss），這段時間 NPU 和 AXI 都在等。把 8 筆輸入送給 NPU 的指令逐條比對，從第 0 層到分類器只有 FFN 的 dense / 外積選擇會隨輸入改變，其餘逐字相同。
- **命令表**（`NPU.v` 的執行器，`sw/project/npu_seq.cc`）：每條 8 byte，一次讀 32 條進緩衝，用的是既有的小記憶體載入路徑。條件跳轉的條件由 NPU 自己提供（`act_cnt`、`act_overflow`、`all_tied`）。`Prepare` 結束時用全 0 的 token 跑三次錄製，兩種答案都錄到，再合併；暫存器寫入只留下值真的改變的。CPU 端（`micro_graph.cc`）送出一道 `LIST` 指令，回來後從 node 357 繼續；簿記狀態用錄製時存下的那一份（`gplan::RestoreNpuState`）。
- **防呆**：錄製期間 CPU 只要自己讀寫 tensor 資料（`npu_seq_cpu_data`），或三次錄製在共同段落不一致，就不產生命令表，全部走原本的 kernel。
- **均勻 head**：分數經過查表後每列都是同一個值時（`all_tied`），softmax 是均分，`P·V` 每列相同，直接由 `V` 的欄總和算出，寫進每條 lane 的 X store（`OP_CSREQ` 搭配 `FLAGS.to_x`、`CS_BASE`）。attention 的兩個 FC 工作不再覆寫 `colsum`。
- **邊算邊寫**：`Q`、`K`、`V` 一次 START 算完全部 head，寫回器跟在已完成的 head（或 flat 的 word）後面寫。
- **時序**：NPU 的啟動晚一拍，模式旗標全部先解碼進暫存器；主 requantize 的 32 x 32 乘積拆成四個部分乘積；reset 在 NPU 內打一拍。CPU 拿掉 BTB、暫存器檔改 LUTRAM、forwarding 與 D-cache 位址改成晚到的訊號最後才選、I-cache 的 way 選擇移到暫存器之後。每項都有模擬斷言和舊算法逐拍比對。
- **驗證**：NPU 自測 14 組、含隨機均勻 head 的 attention 自測、4 個突變全部被抓到；有無命令表時 NPU 寫回 DDR 的位址與資料雜湊相同；8 筆輸入逐節點與 host 參考相同；整顆 SoC 模擬；板上 5 / 5 PASS。
- **結果**：110 MHz，WNS +0.019 ns、WHS +0.008 ns、WPWS +0.206 ns，54.3 k LUT。板上 5 筆合計 **240 ms**（`26,486,763` cycles，每筆 43–51 ms）。

## 第 47 步：NPU rev 23，FFN2 合併讀取與通道重排（115 MHz，板上 5 筆 222 ms）

- **量測**：用板上數字反推，DDR 讀取延遲約 70 個 NPU cycle，不是模擬用的 40。改成 70 後（`--axi-latency 70`、`tools/soc_sim/run.sh <max> 70`），整顆 SoC 模擬和板上只差 0.04%。同時只能有兩個 burst 在途，所以一次讀取的成本約是 `max(長度, (延遲 + 4 + 長度) / 2)`：64 beat 以下的讀取都在等延遲。FFN2 外積模式每個啟用通道讀一次，啟用通道超過 1024 個時一次只有 32 beat，比不跳過還慢。
- **合併讀取**（`npu_fc.v` 的 `OAR_*`、`rn_*`）：權重改成每 128 個輸出通道一塊，塊內每個中間通道 128 byte，相鄰的啟用通道在記憶體裡也相鄰，最多四個合成一次讀取。位址只剩移位，少了一個 LUT 乘法器。
- **邊算邊輸出**：累加值分兩塊（X store word 256–383、384–511），一塊輸出時 MAC 算下一批；輸出引擎每個通道只向 pipeline 要一個空格 (`od_req`)。啟用通道超過 1024 個時 x 佔去一塊，退回算完再輸出。
- **通道重排**（`graph_plan.cc` 的 `UseFfnOrder`、`ffn_order.h`）：FFN 中間 2048 個通道怎麼編號都不影響結果，`Prepare` 依固定的表把兩層的權重一起換順序，讓常啟用的通道相鄰。少啟用的排在最前面：前 512 個通道裡超過 150 個啟用，就表示整層放不下（> 1536），直接走完整計算（profile 中放不下的層至少 204 個，其他最多 106 個）。猜錯只影響時間。
- **時序**：CPU 在 EX 先把運算元存一拍再計算；D-cache 的 tag 比對放在 bypass 選擇之前，valid / dirty / LRU 晚一拍寫入並附 bypass；`MEAN` 門檻搜尋的加法改成 OR；residual 的列總和多一級暫存器。
- **驗證**：NPU 自測 14 組；5 筆樣本寫回 DDR 的每一筆資料與改動前相同，用完全隨機的通道順序也相同；13 筆輸入（5 筆公開、8 筆隨機）逐節點與未修改的 TFLM 相同；D-cache 走訪測試；整顆 SoC 模擬；網表回放；板上 5 / 5 PASS。
- **結果**：115 MHz，WNS +0.037 ns、WHS +0.016 ns，53.5 k LUT。板上 5 筆合計 **222 ms**（`25,632,492` cycles，每筆 40–48 ms）。

## 第 48 步：120 MHz 時序收斂（板上 5 筆 214 ms）

- **CPU 與 NPU 管線切分**：CPU `Exec.v` 將 ALU 多工器輸出提前鎖存（`alu_a_q`、`alu_b_q`），記憶體位址加法與分支比較多切一拍進暫存器（`mem_addr_q`、`br_*_q`）；`dcache_pro.v` 與 `MEM.v` 將兩路讀出資料先存一拍再做 way mux，並把寫回完成訊號暫存輸出（`wb_valid_q`）；`NPU.v` 將小記憶體讀回（`cs_data` / `rs_data`）打一拍（`vec_rd_q`），`npu_fc.v` 將 4-lane 列總和單拍步進先存進 `rw_step_q` 再累加。
- **結果**：120 MHz 時序全過（WNS +0.072 ns），板上 5 / 5 PASS，5 筆合計 **214 ms**（`25,697,614` cycles）。

## 第 49 步：NPU rev 24 無損減 Cycle 優化與 125 MHz 無擁塞時序收斂（板上 5 筆 203 ms）

- **零公開測資依賴之 FFN 通道分群重排（`ffn_order.h`）**：完全移除對公開測資統計的依賴，僅用模型常數權重／bias 與 160 組純隨機合成 token 輸入，以 Co-Activation + Jaccard + 權重餘弦相似度貪婪分群搭配 400k 步模擬退火直接最小化 32-channel 4 KB 頁面跨頁懲罰，在未見測資上比舊表再多省約 `28 k` cycles。
- **`NPU_REV 24` 減 Cycle 優化**：
  - `S_OUTER` 權重緩衝 `wbuf0..3` 擴充為 8 個 4-channel group（`{rx_chan[4:2], rx_word[4:0]}`，0 新增 BRAM），搭配 `.noinit` 轉置權重區塊 4 KB 對齊，一次 AXI burst 最多合併 **8 個相鄰啟用通道（256 beats）**，並拿掉每組交接的 `O_XLAT2` 閒置拍（每組省 1 cycle）。
  - 新增 **4-Lane `OP_ADD`**（複用 `tab1b..d`、`tab2b..d`、`u_rq5/5c/5d` 與共享 MAC DSP）及 **Gathered Embedding `ADD` 單工作連續串流**（`FLAGS.ew_gather`，各列位址預載於 `tab3[0..rows-1]`，開啟 `rd_two` 雙在途 burst 連續讀取）。
  - `B_PTR == 0` 硬體自動跳過 `S_BIAS` DDR 讀取（省去 16 個 Attention head 與無 bias 矩陣乘法的空讀，每筆少讀約 `11.9 k` beats）。
  - 多表打包單次 `S_VLOAD`（`vl_sel = 13, 14, 15`）：`Prepare` 將 `LN1P` 六張常數表（`1,536` words）與 `ADD` 兩張縮放表（`512` words）連續打包，執行期單一 `VLOAD` 管線載入，命令表由 `2,797` 條縮減至 `2,685` 條。Cosim（`lat=70`）5 筆總 NPU cycles 降至 `25,022,401`（再省 `-266 k` cycles），`488,175 / 488,175` 筆 DDR 寫入 100% bit-identical。
- **125 MHz 面積去擁塞與時序收斂**：補上 `LN1P` 二分搜尋 `ls_ent`、`oc_last` 與 `rs_q_*` 管線暫存；關閉未使用的 `SQD_EN = 0`、`SUB_EN = 0`、`ROWSUM_EN = 0`（皆保留 CPU bit-exact fallback），直接消除全晶片最緊的 `tb_q -> e5_sub` 路徑並釋放 2 顆 `DSP48E1`，再將 `wsx2`（`19x9`）與 `cs_e5_prod`（`21x10`）搬入該 2 顆 `DSP48E1`，合成 LUT 減少 `622` 顆，徹底避開 `[Route 35-447]` 繞線擁塞。
- **驗證與結果**：**125.0 MHz** 時序一次全過（**WNS +0.012 ns、WHS +0.010 ns、WPWS +0.206 ns**，54.0 k LUT / 50.7 k FF / 134.5 BRAM / 240 DSP）；門級網表回放 9 組全數 `mismatching_cycles=0`；板上 5 / 5 PASS，5 筆合計 **203 ms**（`25,430,728` cycles；`public_test_0..4` 依序為 **39、37、40、42、43 ms**）。

## 第 50 步：NPU rev 25 衝破 200 ms 大關 — 4-Token `Q·K^T` 排空、單拍 `OAR` 掃描與全晶片內 `OP_MEAN`（板上 5 筆 199 ms）

- **`NPU_REV 25` 核心減 Cycle 優化（板上再砍 `-510,260` cycles）**：
  - **`Q·K^T` 每拍 4-Token 排空（`f_fc4`）**：第 0 個輸出通道以 2-tok/cycle 排空並將 `t[3]==1` 之 `{wsx2_b, wsx2}` 快取於 `wsx_b_mem`（32×56 LUTRAM）；通道 `1..124` 借用閒置 `u_rq4` / `u_rq4b` 與 `postlut` 同拍排空 4 個 token（`t, t+1, t+8, t+9`），搭配 4-bank `rowmax`/`rowcnt` 與 `oc[1] ^ row[3]` 零衝突 4-BRAM `ymem0..3` 交錯讀寫。
  - **64 項原生 `RAM64M` 命令表與單拍同頁跳轉**：`NPU.v` 命令表緩衝由 32 項擴為 64 項（`512 B` = 128 beats，吃滿 `RAM64M` 原生深度、零額外 `MUXF7`），`npu_seq.cc` 改為在每個 join 點將條件側分支內聯展開，使跳轉成為極短前向跳轉並在落在同一 `512 B` 頁時 1 拍完成（命令表縮減至 `2,645` 項）。
  - **`S_OUTER` 與匯流排去氣泡**：移除 `O_XLAT1`（`O_GRP_WAIT -> O_MAC` 零等待切換）；將 `OAR` 通道合併掃描由每通道 3 拍改為每通道 1 拍管線（`OAR_FILL1 -> OAR_FILL2 -> OAR_SCAN`）；`R_CALC` 提前一拍發起 `m_arvalid`；`S_WFIN` 以精確的 `wfin_busy` 取代固定 24 拍等待。
  - **全 17 個 LayerNorm 晶片內 `OP_MEAN -> rowvec2` 與 Head/Tail 壓縮**：`rowvec2` 拆為 4 個 byte-lane 分散式 RAM `rowvec2_0..3`，`OP_MEAN`（`keep_y`）直接寫入晶片內 `rowvec2`（省去 17 次 DDR 寫回／讀回／快取掃描，`Emb-LN` 預載 `kept_mean` 後只補算有效列）；`TryNpuGathered` 改為不重疊載入 `[PAD]` 尾段與有效列；`npu_copy_begin` 與 `npu_ystore_flush` 升級為 4-lane `OP_ADD`。
- **125.0 MHz 面積精簡與結構性時序收斂**：
  - `colsum` 合併為單一讀取埠（`RAM64M` 減半 `96 -> 48`，省 ~290 LUTs），關閉未使用的 `MUL_EN = 0`（省 ~202 LUTs，保留 CPU fallback）。
  - `u_rq4` / `u_rq4b` 的靜態量化參數預先暫存為一組共用 `rq4_*`（消除組合多工，讓 `npu_requant` 恢復吸收 DSP 內部暫存器，單此項即回收 `309` LUTs 與 `90` FFs）；為跨晶片的 `CFG_L1..L4` 與 `tab1/2/3/colw` 加上區域第二級寫入管線暫存器（`cfg_ln_*`、`vw_a/b/cd_*`），分離 `p6_cap_ctrl`，並於 `Exec.v` 的 `mem_req_q` 加上 `max_fanout = 4`。
- **驗證與結果**：**125.0 MHz** 一次無擁塞完全收斂（**WNS +0.045 ns、WHS +0.005 ns、WPWS +0.206 ns**，53.6 k LUT = 84.5% / 51.4 k FF / 134.5 BRAM / 240 DSP）；門級網表回放 9 組全數 `mismatching_cycles=0`；5 公開 + 5 隨機隱藏測資共 10 筆與 `host_golden` 100% bit-exact；板上 5 / 5 PASS，5 筆合計 **199 ms**（`24,920,468` cycles；`public_test_0..4` 依序為 **38、36、39、41、42 ms**）。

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
