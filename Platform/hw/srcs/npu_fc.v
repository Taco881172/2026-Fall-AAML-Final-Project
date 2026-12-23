`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// npu_fc：FULLY_CONNECTED 用的矩陣引擎。
//
//   y[t][oc] = clamp( requant( bias[oc] + sum_d w[oc][d] * (x[t][d] + in_off) )
//                     + out_off )           t < rows (<=125), oc < outc (<=512)
//
// 一次 START 會處理一整個 block 的輸出通道：
//   1. BIAS    讀 bias[0..outc)              -> bias RAM
//   2. XLOAD   讀 x[rows][accum]             -> X store（若 store 裡已經是
//              （可選）                          這份 x 則略過）
//   3. WSTREAM 把 w[outc][accum] 讀過一遍，每個 cycle 四個權重 byte。這些
//              權重同時與所有 token 對應的 x byte 相乘（125 條 MAC lane；
//              一顆 DSP48 為兩條 lane 處理一個權重，見 npu_mac_pair；元件上
//              只有 240 顆 DSP48E1，所以最後 LUT_PAIRS 對 lane 改用一般邏輯
//              做的乘法器，見 npu_mac_pair_lut）。
//      每一列權重結束時，125 個總和被複製出來，每個 cycle 做一個 requantize
//      （bias、offset 修正、定點數乘法、帶捨入的右移、clamp），寫進 Y store；
//      同時下一列已經開始累加。
//   4. YWRITE  把 y 寫回記憶體，每個 token 列一串 AXI burst。
//
// X store：125 塊 block RAM（每個 token 一塊）x 512 個 4-byte word，
// 一次讀四個 column，每個 cycle 載入一個 word。
// 兩個 offset 都移到 lane 之外處理，lane 只做純 byte 相乘：
//   sum (w+woff)*(x+off) = sum w*x + woff * sum x + off * sum (w+woff)
// （寫入 X store 時順便記錄每個 token 的 sum x；sum w 則是每列權重各一個。）
// 讀取端會在前一個 burst 還在傳的時候就請求下一個 burst（CFG RD_MODE），
// 所以一列權重不會卡在 burst 與 burst 之間。
//
// 所有指標都必須 4-byte 對齊，accum 與 outc 必須是 4 的倍數。
//
// 同一個引擎也處理 BATCH_MATMUL，此時「權重」也是 activation：
//   - W_OFF 是權重的 offset（在 lane 之外處理，見上）；
//   - X_SKIP 丟掉 x stream 開頭 0..3 個 byte，所以 x 本身可以從任意位址
//     開始（125 byte 的列不是 word 對齊）；
//   - 列長 (accum) 可以是任意 byte 數，只要整個權重 stream 是整數個 word。
//
// 逐元素模式 (OP_MODE != 0)，每個 cycle 一個元素，rows x cols：
//   ADD / SUB / SQDIFF   y = requant( f( tab1[a], tab2[b] ) )
//   MUL                  y = requant( (a + off1) * (b + off2) )
//   ROWSUM               rsum[r] = sum_c a[r][c]          （不產生 y）
// requantize、Y store 與寫回都沿用 FC 的那一套。
// 每個運算元可以來自四個地方之一：
//   STREAM  完整的 rows x cols tensor，在計算時從記憶體讀入
//   STORE   完整的 tensor，先載入 Y store：運算時從那裡讀，結果再覆寫
//           回原處
//   ROW     每列一個值，由 CPU 寫入 rowvec
//   COL     每行一個值，由 CPU 寫入 colvec
// tab1/tab2（256 x 32 bit）存放 ADD/SUB/SQDIFF 每個運算元的定點縮放，
// 由 CPU 用 TFLM 的函式算好。跟其他小記憶體一樣，它們可由 CPU 逐 word
// 寫入 (VEC)，或由 NPU 一次 burst 從記憶體讀入（帶 start_vload 的 start）。
//
// 完全不離開 NPU 的 attention（一次一個 head）：
//   1. FC 模式 (Q.K^T) 加上 FLAGS：每個 requantize 後的分數都經過 `postlut`
//      （把圖中的 scale-MUL / mask-ADD / const-ADD 合併成一張 256 項的表），
//      每列的即時最大值記在 `rowmax`，結果留在 Y store（不寫回）。
//   2. SMSUM：rsum[r] = sum_c tab1[rowmax[r] - y[r][c]]（softmax 第一趟；
//      tab1 存的是累加格式的 exp()）。CPU 讀出各列總和，取倒數後寫進
//      rmult/rshift。
//   3. SMOUT：p[r][c] = requant(tab2[rowmax[r] - y[r][c]])，使用該列自己的
//      multiplier 與 shift（softmax 第二趟），寫入 X store。
//   4. FC 模式 (P.V)，x 運算元已經在 X store 裡。
// 對 Y store 掃兩趟、而不是「online」單趟，可讓定點結果與參考 softmax
// 逐 bit 相同。
// 當所有小於該列最大值的元素其 exp() 都是 0 時（本模型的 softmax：輸入
// scale 大到 diff_min 為 0），步驟 2 和 3 可以合併：步驟 1 同時計算等於
// 最大值的元素個數 (rowcnt)，OP_SMDEG 每個 cycle 寫一整個 word 到 X store，
// 分數等於最大值處寫 P[count]，其餘寫 -128；P[] 與列總和來自 rmult
// （由 CPU 填入，見 npu_attn.h）。
//
// 一趟完成 LayerNorm 尾段 (OP_LNTAIL)。結束一個 layer normalization 的
// 五個節點，
//   s = MUL(r[row], g[col])   a = MUL(x, s)   m = MUL(mean[row], s)
//   d = SUB(b[col], m)        y = ADD(a, d)
// 在同一條 pipeline 裡逐元素計算：x 只串流讀一次，只有 y 會寫回。每個
// stage 的算術都與單獨的 MUL / SUB / ADD 相同（各自的 offset、multiplier、
// shift、clamp），所以 y 與逐一執行五個節點的結果逐 bit 相同。
//   r, mean   每列一個值      (rowvec, rowvec2)
//   g         每行一個值      (colvec)
//   b         每行一個值，已經過 SUB 的第一張 scale 表 (colw)
//   tab3      SUB 的第二張 scale 表；tab1 / tab2 則是 ADD 的
// FLAGS.two（rev 10）：每個 cycle 取兩個元素，第二個走 lane 2（outc 須為偶數）。
//
// FC 輸出直接寫進 X store（FLAGS.to_x、FLAGS.xblk；CFG X_BASE）：一層的
// 輸出就是下一層的 x。開啟 to_x 時，block 的結果不寫進 Y store 或記憶體，
// 而是寫進 X store 中 token t 的 lane，位置為 byte xblk*512 + oc。
// X_BASE（以 word 計）是這個 block 自己的 x 載入與讀取的位置，所以 x 可以
// 放在最後一個 block 才會填入的區域。最後那個 block 把結果留在 Y store
// (FLAGS.keep_y)，接著 OP_YTOX 把 rows x outc 個 byte 從 Y store 複製到
// 每條 lane 的 byte xblk*512，每個 cycle 一個 word。下一層開始時就不必
// 再載入 x。（這兩條路徑都不會保留非零 W_OFF 所需的 X store 列總和。）
// OP_LNTAIL 搭配 to_x（rev 7）也用同樣方式寫 y：寫到第 r 列 lane 的
// byte xblk*512 + column，同時照常寫回記憶體：讀取 LayerNorm 輸出的
// 那幾層就可以略過載入 x。
//
// FLAGS.x_bcast（FC，rev 8）：x 只有一列 accum 個 byte，資料一到就寫入每條
// lane，用於輸入各列完全相同的層（attention 是均勻分布時該層的 attention
// 輸出）；搭配 res_add，該層與其 residual ADD 可一趟處理完所有列。
//
// FC 收尾 (epilogue) 中的 residual ADD（FLAGS.res_add，rev 6）。OP_YLOAD 先把
// residual（rows x outc 個 byte）載入 Y store；接著 FC 把每個結果 y 送過
// tab1、對應的 residual byte 送過 tab2，再用 u_rq4（L4 暫存器，FC 模式下
// 閒置）對兩者之和做 requantize。和 z 覆寫 residual，store 照常寫回，
// rsum[t] 累加每一列的 z（給後面的 MEAN 用）。
//
// Residual store（rev 11）：OP_LNTAIL 寫進 Y store 的結果、OP_YLOAD 載入的
// residual，同時也寫進另一塊同樣大小的 RAM（rmem）。res_add 的收尾從 rmem
// 讀 residual，不再讀 Y store：LayerNorm 的輸出就是下一個 FC + residual ADD
// 的 residual，所以那次 OP_YLOAD（從 DDR 讀 rows x outc 個 byte）可以省掉。
// rmem 只有這兩種工作會寫，內容一直留到下一次 OP_LNTAIL / OP_YLOAD。
//
// OP_MEAN（rev 6）：out[r] = （<= rsum[r] 的門檻個數）- 128，255 個門檻放在
// tab3，每列做八步二分搜尋；結果 byte 放到 Y store 沒用到的第 127 列，
// 再以 ceil(rows / 4) 個 word 寫回。rsum 保持不變。
//
// FLAGS.wb_overlap（逐元素，rev 6）：寫回與運算同時開始，第 r 列的最後一個
// 元素一進 Y store 就把該列寫回，與 pipeline 共用 store 的讀取埠
// （pipeline 每四個 column 才讀一次 STORE 運算元的 word）。
//
// 副產品與輸出選項：
//   - FC 模式：colsum[oc] = 所有 token 列的 y[t][oc] 總和。由 CPU 讀取；
//     搭配 FLAGS.keep_y 則完全不寫回（另一個運算元只是單一重複值的
//     BATCH_MATMUL 只需要這些總和）。
//   - 逐元素模式：rsum[r] = 所有 column 的 y[r][c] 總和（後面的 MEAN
//     只需要這個；搭配 FLAGS.keep_y 則 tensor 本身不寫回）。
//   - FLAGS.flat（FC 模式）：y 依產生順序寫回，也就是 y[oc][t]，同一通道
//     的各 token 相鄰，即轉置後的結果。
//   - 寫回時每個 cycle 送一個 beat（透過 4 項 FIFO 從 Y store 預先讀取）。
//////////////////////////////////////////////////////////////////////////////////

// 每個 word 四個 byte，可整個寫或逐 byte 寫。`en` 選擇 lane，`we`
// （所有 lane 共用）選擇 byte。
module npu_xram (
    input             clk,
    input             en,
    input      [3:0]  we,
    input      [8:0]  waddr,
    input      [31:0] wdata,
    input      [8:0]  raddr,
    output reg [31:0] rdata
);
    (* ram_style = "block" *) reg [31:0] mem [0:511];
    always @(posedge clk) begin
        if (en) begin
            if (we[0]) mem[waddr][7:0]   <= wdata[7:0];
            if (we[1]) mem[waddr][15:8]  <= wdata[15:8];
            if (we[2]) mem[waddr][23:16] <= wdata[23:16];
            if (we[3]) mem[waddr][31:24] <= wdata[31:24];
        end
        rdata <= mem[raddr];
    end
endmodule

// 兩條 lane（lo、hi）的乘加，每個 cycle 四個權重，用四顆 DSP48E1。
// 一個乘法器同時為兩條 lane 處理一個權重：
//     (hi * 2^17 + lo') * w  =  (hi * w) * 2^17 + (lo' * w)
// 一對 DSP 中第二顆的 post-adder 把兩個這樣的乘積相加（權重 0+1 與 2+3）。
// lo' = lo + 128 是把 lane lo 的 byte 當成無號數（呼叫端會再扣回
// 128 * sum(w)）：這樣 hi * 2^17 + lo' 一定放得進 25-bit 的乘法器輸入，
// 而且 |w| <= 128 時兩個 lo' * w 的和落在 +-65280 內，是有號 17-bit 數。
// 因此這對 DSP 的和，低 17 bit 是 lane lo 的部分，高位元則是 lane hi 的
// 部分，但在低位部分為負時會少 1（其符號位元借了位）；把該位元加回去
// 就能得到正確值。
// 整列的累加和放在一般暫存器裡（DSP 的 post-adder 無法把兩個和分開保存）。
module npu_mac_pair (
    input                    clk,
    input                    x_en,    // 1：更新 x 暫存器（S_OUTER O_MAC 期間為 0 以鎖住 4 個 x 通道）
    input             [31:0] xlo,     // lane lo：權重 0..3 對應的 x byte
    input             [31:0] xhi,     // lane hi 的 x byte
    input      signed [7:0]  w0,      // 權重（0 = 未使用）
    input      signed [7:0]  w1,
    input      signed [7:0]  w2,
    input      signed [7:0]  w3,
    input                    v,       // x/w 有效
    input                    first,   // 一列的第一個元素：重新開始累加
    input                    use_ext_acc,
    input      signed [27:0] ext_acc_lo,
    input      signed [27:0] ext_acc_hi,
    output     signed [27:0] acc_lo,  // w * (lo + 128) 的總和
    output     signed [27:0] acc_hi   // w * hi 的總和
);
    // |sum| <= 2048 * 255 * 128 < 2^26：28 bit 放得下
    (* use_dsp = "no" *) reg signed [27:0] a_lo, a_hi;
    assign acc_lo = a_lo;
    assign acc_hi = a_hi;
    reg signed [24:0] ad0, ad1, ad2, ad3;
    reg signed [7:0]  b0, b1, b2, b3;
    (* use_dsp = "yes" *) reg signed [32:0] m0, m1, m2, m3;
    (* use_dsp = "yes" *) reg signed [33:0] q01, q23;
    (* use_dsp = "no" *)  reg signed [18:0] s_lo, s_hi;
    // 每一對都保有自己一份控制位元：它們要致能旁邊的 accumulator bit。
    (* dont_touch = "true" *) reg v1, v2, v3, v4, f1, f2, f3, f4, ext_r;
    reg q23_c;
    wire signed [16:0] l01 = q01[16:0];
    wire signed [16:0] l23 = q23[16:0];
    wire signed [16:0] h01 = q01[33:17];
    wire signed [16:0] h23 = q23[33:17];
    wire signed [18:0] s_lo_w = l01 + l23;
    wire signed [18:0] s_hi_w = h01 + h23 + $signed({18'd0, q01[16]});
    wire signed [27:0] base_lo = f4 ? 28'sd0 : (ext_r ? ext_acc_lo : a_lo);
    wire signed [27:0] base_hi = f4 ? 28'sd0 : (ext_r ? ext_acc_hi : a_hi);
    always @(posedge clk) begin
        if (x_en) begin
            ad0 <= {xhi[7:0],   9'd0, ~xlo[7],  xlo[6:0]};
            ad1 <= {xhi[15:8],  9'd0, ~xlo[15], xlo[14:8]};
            ad2 <= {xhi[23:16], 9'd0, ~xlo[23], xlo[22:16]};
            ad3 <= {xhi[31:24], 9'd0, ~xlo[31], xlo[30:24]};
        end
        b0  <= w0;  b1 <= w1;  b2 <= w2;  b3 <= w3;
        m0  <= ad0 * b0;  m1 <= ad1 * b1;  m2 <= ad2 * b2;  m3 <= ad3 * b3;
        q01 <= m0 + m1;
        q23 <= m2 + m3;
        s_lo  <= s_lo_w;
        s_hi  <= s_hi_w;
        q23_c <= q23[16];
        ext_r <= use_ext_acc;
        v1 <= v;   v2 <= v1;  v3 <= v2;  v4 <= v3;
        f1 <= first;  f2 <= f1;  f3 <= f2;  f4 <= f3;
        if (v4) begin
            a_lo <= base_lo + {{9{s_lo[18]}}, s_lo};
            a_hi <= base_hi + {{9{s_hi[18]}}, s_hi} + $signed({27'd0, q23_c});
        end
    end
endmodule

// 與 npu_mac_pair 相同，但 B 埠放寬至有號 18-bit 且 q01/q23 改用一般加法器，
// 讓 4 顆 DSP48E1 在 OP_LNTAIL（MAC 完全閒置）期間可分時借給 4-lane LayerNorm 的
// 定點 requantize 乘法器使用（不增加任何額外 DSP48E1）。
module npu_mac_pair_shared (
    input                    clk,
    input                    x_en,
    input             [31:0] xlo,
    input             [31:0] xhi,
    input      signed [7:0]  w0,
    input      signed [7:0]  w1,
    input      signed [7:0]  w2,
    input      signed [7:0]  w3,
    input                    v,
    input                    first,
    input                    use_ext_acc,
    input      signed [27:0] ext_acc_lo,
    input      signed [27:0] ext_acc_hi,
    input                    ext_mode,
    input      signed [24:0] ext_a0,
    input      signed [24:0] ext_a1,
    input      signed [24:0] ext_a2,
    input      signed [24:0] ext_a3,
    input      signed [17:0] ext_b0,
    input      signed [17:0] ext_b1,
    input      signed [17:0] ext_b2,
    input      signed [17:0] ext_b3,
    output     signed [42:0] ext_p0,
    output     signed [42:0] ext_p1,
    output     signed [42:0] ext_p2,
    output     signed [42:0] ext_p3,
    output     signed [27:0] acc_lo,
    output     signed [27:0] acc_hi
);
    (* use_dsp = "no" *) reg signed [27:0] a_lo, a_hi;
    assign acc_lo = a_lo;
    assign acc_hi = a_hi;
    reg signed [24:0] ad0, ad1, ad2, ad3;
    reg signed [17:0] b0, b1, b2, b3;
    (* use_dsp = "yes" *) reg signed [42:0] m0, m1, m2, m3;
    (* use_dsp = "no" *)  reg signed [33:0] q01, q23;
    (* use_dsp = "no" *)  reg signed [18:0] s_lo, s_hi;
    assign ext_p0 = m0;
    assign ext_p1 = m1;
    assign ext_p2 = m2;
    assign ext_p3 = m3;
    (* dont_touch = "true" *) reg v1, v2, v3, v4, f1, f2, f3, f4, ext_r;
    reg q23_c;
    wire signed [16:0] l01 = q01[16:0];
    wire signed [16:0] l23 = q23[16:0];
    wire signed [16:0] h01 = q01[33:17];
    wire signed [16:0] h23 = q23[33:17];
    wire signed [18:0] s_lo_w = l01 + l23;
    wire signed [18:0] s_hi_w = h01 + h23 + $signed({18'd0, q01[16]});
    wire signed [27:0] base_lo = f4 ? 28'sd0 : (ext_r ? ext_acc_lo : a_lo);
    wire signed [27:0] base_hi = f4 ? 28'sd0 : (ext_r ? ext_acc_hi : a_hi);
    always @(posedge clk) begin
        if (ext_mode || x_en) begin
            ad0 <= ext_mode ? ext_a0 : $signed({xhi[7:0],   9'd0, ~xlo[7],  xlo[6:0]});
            ad1 <= ext_mode ? ext_a1 : $signed({xhi[15:8],  9'd0, ~xlo[15], xlo[14:8]});
            ad2 <= ext_mode ? ext_a2 : $signed({xhi[23:16], 9'd0, ~xlo[23], xlo[22:16]});
            ad3 <= ext_mode ? ext_a3 : $signed({xhi[31:24], 9'd0, ~xlo[31], xlo[30:24]});
        end
        b0  <= ext_mode ? ext_b0 : {{10{w0[7]}}, w0};
        b1  <= ext_mode ? ext_b1 : {{10{w1[7]}}, w1};
        b2  <= ext_mode ? ext_b2 : {{10{w2[7]}}, w2};
        b3  <= ext_mode ? ext_b3 : {{10{w3[7]}}, w3};
        m0  <= ad0 * b0;  m1 <= ad1 * b1;  m2 <= ad2 * b2;  m3 <= ad3 * b3;
        q01 <= m0[33:0] + m1[33:0];
        q23 <= m2[33:0] + m3[33:0];
        s_lo  <= s_lo_w;
        s_hi  <= s_hi_w;
        q23_c <= q23[16];
        ext_r <= use_ext_acc;
        v1 <= v;   v2 <= v1;  v3 <= v2;  v4 <= v3;
        f1 <= first;  f2 <= f1;  f3 <= f2;  f4 <= f3;
        if (v4) begin
            a_lo <= base_lo + {{9{s_lo[18]}}, s_lo};
            a_hi <= base_hi + {{9{s_hi[18]}}, s_hi} + $signed({27'd0, q23_c});
        end
    end
endmodule

// 不用 DSP48E1 的兩條 lane（DSP 不夠每一對都用）：八個用一般邏輯做的
// 小乘法器，時序相同。這裡兩條 lane 都是一般數值：acc_lo = w * lo 的總和。
module npu_mac_pair_lut (
    input                    clk,
    input                    x_en,
    input             [31:0] xlo,
    input             [31:0] xhi,
    input      signed [7:0]  w0,
    input      signed [7:0]  w1,
    input      signed [7:0]  w2,
    input      signed [7:0]  w3,
    input                    v,
    input                    first,
    input                    use_ext_acc,
    input      signed [27:0] ext_acc_lo,
    input      signed [27:0] ext_acc_hi,
    output     signed [27:0] acc_lo,
    output     signed [27:0] acc_hi
);
    (* use_dsp = "no" *) reg signed [27:0] a_lo, a_hi;
    assign acc_lo = a_lo;
    assign acc_hi = a_hi;
    reg signed [7:0]  xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
    reg signed [7:0]  b0, b1, b2, b3;
    (* use_dsp = "no" *) reg signed [15:0] ml0, ml1, ml2, ml3, mh0, mh1, mh2, mh3;
    (* use_dsp = "no" *) reg signed [16:0] ql01, ql23, qh01, qh23;
    (* use_dsp = "no" *) reg signed [17:0] s_lo, s_hi;
    (* dont_touch = "true" *) reg v1, v2, v3, v4, f1, f2, f3, f4, ext_r;
    wire signed [17:0] s_lo_w = ql01 + ql23;
    wire signed [17:0] s_hi_w = qh01 + qh23;
    wire signed [27:0] base_lo = f4 ? 28'sd0 : (ext_r ? ext_acc_lo : a_lo);
    wire signed [27:0] base_hi = f4 ? 28'sd0 : (ext_r ? ext_acc_hi : a_hi);
    always @(posedge clk) begin
        if (x_en) begin
            xl0 <= xlo[7:0];  xl1 <= xlo[15:8];  xl2 <= xlo[23:16];  xl3 <= xlo[31:24];
            xh0 <= xhi[7:0];  xh1 <= xhi[15:8];  xh2 <= xhi[23:16];  xh3 <= xhi[31:24];
        end
        b0  <= w0;  b1 <= w1;  b2 <= w2;  b3 <= w3;
        ml0 <= xl0 * b0;  ml1 <= xl1 * b1;  ml2 <= xl2 * b2;  ml3 <= xl3 * b3;
        mh0 <= xh0 * b0;  mh1 <= xh1 * b1;  mh2 <= xh2 * b2;  mh3 <= xh3 * b3;
        ql01 <= ml0 + ml1;  ql23 <= ml2 + ml3;
        qh01 <= mh0 + mh1;  qh23 <= mh2 + mh3;
        s_lo  <= s_lo_w;
        s_hi  <= s_hi_w;
        ext_r <= use_ext_acc;
        v1 <= v;   v2 <= v1;  v3 <= v2;  v4 <= v3;
        f1 <= first;  f2 <= f1;  f3 <= f2;  f4 <= f3;
        if (v4) begin
            a_lo <= base_lo + {{10{s_lo[17]}}, s_lo};
            a_hi <= base_hi + {{10{s_hi[17]}}, s_hi};
        end
    end
endmodule

// 固定延遲 N 個 clock cycle（N >= 1）。
module npu_delay #(
    parameter W = 8,
    parameter N = 4
) (
    input          clk,
    input  [W-1:0] d,
    output [W-1:0] q
);
    genvar g;
    generate
        for (g = 0; g < N; g = g + 1) begin : st
            reg [W-1:0] r;
            if (g == 0) begin : first
                always @(posedge clk) r <= d;
            end else begin : rest
                always @(posedge clk) r <= st[g - 1].r;
            end
        end
    endgenerate
    assign q = st[N - 1].r;
endmodule

// npu_fc 主 pipeline 的 TFLM requantize，獨立成一個模組：
//   y = clamp(RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(x, mult),
//                                 rshift) + out_off)
// y 在 x 之後 8 個 clock cycle 有效。
module npu_requant #(
    parameter XW = 32                    // x 中帶有資訊的 bit 數
) (
    input                    clk,
    input      signed [XW-1:0] x,
    input             [31:0] mult,       // 0 .. 2^31-1
    input             [4:0]  rshift,
    input             [31:0] rd_mask,
    input      signed [8:0]  out_off,
    input      signed [7:0]  act_min,
    input      signed [7:0]  act_max,
    output reg signed [7:0]  y
);
    wire signed [32:0] mult_s = {1'b0, mult};
    wire signed [63:0] r3_w;             // x * mult，在 x 之後四個 cycle
    generate
        if (XW <= 25) begin : narrow
            // x 放得進一顆 DSP48E1 的 A 埠，所以 Vivado 用兩顆經由 ACIN
            // cascade 共用 A 的 DSP 來組成乘積。若任由它把下面的暫存器併進
            // DSP，它（只有在完整設計中）會產生一顆沒有 A 暫存器的 DSP：
            // 於是高位部分乘積比低位的早了兩個 cycle。RTL 模擬看不出這個
            // 問題，板子上才看得到。dont_touch 讓這些暫存器保持為一般
            // flip-flop，DSP 則維持純組合邏輯。
            (* dont_touch = "true" *) reg signed [XW-1:0] r0_x;
            (* use_dsp = "yes", dont_touch = "true" *) reg signed [XW+32:0] r1_p;
            (* dont_touch = "true" *) reg signed [XW+32:0] r2_p, r3_p;
            always @(posedge clk) begin
                r0_x <= x;
                r1_p <= r0_x * mult_s;
                r2_p <= r1_p;
                r3_p <= r2_p;
            end
            assign r3_w = r3_p;          // 符號延伸到 64 bit
        end else begin : wide
            reg signed [XW-1:0] r0_x;
            (* use_dsp = "yes" *) reg signed [XW+32:0] r1_p;
            reg signed [63:0] r2_p, r3_p;
            wire signed [63:0] r1_ext = r1_p;   // 符號延伸（或剛好）到 64 bit
            always @(posedge clk) begin
                r0_x <= x;
                r1_p <= r0_x * mult_s;
                r2_p <= r1_ext;
                r3_p <= r2_p;
            end
            assign r3_w = r3_p;
        end
    endgenerate

    reg signed [63:0] r4_n;
    reg signed [31:0] r5_h, r6_r;
    wire signed [63:0] nudge     = r3_w[63] ? -64'sd1073741823 : 64'sd1073741824;
    wire        [31:0] rd_rem    = r5_h & rd_mask;
    wire        [31:0] rd_thr    = (rd_mask >> 1) + {31'd0, r5_h[31]};
    wire signed [31:0] rd_shift  = r5_h >>> rshift;
    wire signed [31:0] r6_off    = r6_r + {{23{out_off[8]}}, out_off};
    wire signed [31:0] act_min_x = {{24{act_min[7]}}, act_min};
    wire signed [31:0] act_max_x = {{24{act_max[7]}}, act_max};
    always @(posedge clk) begin
        r4_n <= r3_w + nudge;
        r5_h <= r4_n[62:31] + {31'd0, (r4_n[63] & (|r4_n[30:0]))};
        r6_r <= rd_shift + ((rd_rem > rd_thr) ? 32'sd1 : 32'sd0);
        y    <= (r6_off < act_min_x) ? act_min
              : (r6_off > act_max_x) ? act_max
              : r6_off[7:0];
    end
endmodule

// 借用 npu_mac_pair_shared 兩顆 DSP48E1 的 20-bit x 32-bit requantize（8-cycle 延遲與 npu_requant 完全一致）
module npu_requant_narrow_ext (
    input                     clk,
    input      signed [19:0]  x,
    input             [31:0]  mult,
    input             [4:0]   rshift,
    input             [31:0]  rd_mask,
    input      signed [8:0]   out_off,
    input      signed [7:0]   act_min,
    input      signed [7:0]   act_max,
    output     signed [24:0]  dsp_a0,
    output     signed [24:0]  dsp_a1,
    output     signed [17:0]  dsp_b0,
    output     signed [17:0]  dsp_b1,
    input      signed [42:0]  dsp_p0,
    input      signed [42:0]  dsp_p1,
    output reg signed [7:0]   y
);
    assign dsp_a0 = {{5{x[19]}}, x};
    assign dsp_a1 = {{5{x[19]}}, x};
    assign dsp_b0 = {2'b00, mult[15:0]};
    assign dsp_b1 = {2'b00, mult[31:16]};

    reg signed [35:0] p0_q, p1_q;
    reg signed [52:0] r3_p, r4_n;
    reg signed [21:0] r5_h, r6_r;
    wire signed [52:0] nudge      = r3_p[52] ? -53'sd1073741823 : 53'sd1073741824;
    wire signed [31:0] r5_h_ext   = {{10{r5_h[21]}}, r5_h};
    wire        [31:0] rd_rem     = r5_h_ext & rd_mask;
    wire        [31:0] rd_thr     = (rd_mask >> 1) + {31'd0, r5_h[21]};
    wire signed [31:0] rd_shift_w = r5_h_ext >>> rshift;
    wire signed [21:0] rd_shift   = rd_shift_w[21:0];
    wire signed [22:0] r6_off     = {r6_r[21], r6_r} + {{14{out_off[8]}}, out_off};
    wire signed [22:0] act_min_x  = {{15{act_min[7]}}, act_min};
    wire signed [22:0] act_max_x  = {{15{act_max[7]}}, act_max};
    always @(posedge clk) begin
        p0_q <= dsp_p0[35:0];
        p1_q <= dsp_p1[35:0];
        r3_p <= $signed({p1_q[35], p1_q, 16'd0}) + $signed({{17{p0_q[35]}}, p0_q});
        r4_n <= r3_p + nudge;
        r5_h <= r4_n[52:31] + {21'd0, (r4_n[52] & (|r4_n[30:0]))};
        r6_r <= rd_shift + ((rd_rem > rd_thr) ? 22'sd1 : 22'sd0);
        y    <= (r6_off < act_min_x) ? act_min
              : (r6_off > act_max_x) ? act_max
              : r6_off[7:0];
    end
endmodule

// 借用 npu_mac_pair_shared 四顆 DSP48E1 的 32-bit x 32-bit requantize（8-cycle 延遲與 npu_requant 完全一致）
module npu_requant_wide_ext (
    input                     clk,
    input      signed [31:0]  x,
    input             [31:0]  mult,
    input             [4:0]   rshift,
    input             [31:0]  rd_mask,
    input      signed [8:0]   out_off,
    input      signed [7:0]   act_min,
    input      signed [7:0]   act_max,
    output     signed [24:0]  dsp_a0,
    output     signed [24:0]  dsp_a1,
    output     signed [24:0]  dsp_a2,
    output     signed [24:0]  dsp_a3,
    output     signed [17:0]  dsp_b0,
    output     signed [17:0]  dsp_b1,
    output     signed [17:0]  dsp_b2,
    output     signed [17:0]  dsp_b3,
    input      signed [42:0]  dsp_p0,
    input      signed [42:0]  dsp_p1,
    input      signed [42:0]  dsp_p2,
    input      signed [42:0]  dsp_p3,
    output reg signed [7:0]   y
);
    assign dsp_a0 = {9'd0, x[15:0]};
    assign dsp_a1 = {9'd0, x[15:0]};
    assign dsp_a2 = {{9{x[31]}}, x[31:16]};
    assign dsp_a3 = {{9{x[31]}}, x[31:16]};
    assign dsp_b0 = {2'b00, mult[15:0]};
    assign dsp_b1 = {2'b00, mult[31:16]};
    assign dsp_b2 = {2'b00, mult[15:0]};
    assign dsp_b3 = {2'b00, mult[31:16]};

    reg        [31:0] p0_q, p3_q;
    reg signed [34:0] pmid_q;
    reg signed [63:0] r3_p, r4_n;
    reg signed [31:0] r5_h, r6_r;
    wire signed [63:0] nudge     = r3_p[63] ? -64'sd1073741823 : 64'sd1073741824;
    wire        [31:0] rd_rem    = r5_h & rd_mask;
    wire        [31:0] rd_thr    = (rd_mask >> 1) + {31'd0, r5_h[31]};
    wire signed [31:0] rd_shift  = r5_h >>> rshift;
    wire signed [31:0] r6_off    = r6_r + {{23{out_off[8]}}, out_off};
    wire signed [31:0] act_min_x = {{24{act_min[7]}}, act_min};
    wire signed [31:0] act_max_x = {{24{act_max[7]}}, act_max};
    always @(posedge clk) begin
        p0_q   <= dsp_p0[31:0];
        pmid_q <= $signed(dsp_p1[34:0]) + $signed(dsp_p2[34:0]);
        p3_q   <= dsp_p3[31:0];
        r3_p   <= $signed({p3_q, p0_q}) + $signed({{13{pmid_q[34]}}, pmid_q, 16'd0});
        r4_n   <= r3_p + nudge;
        r5_h   <= r4_n[62:31] + {31'd0, (r4_n[63] & (|r4_n[30:0]))};
        r6_r   <= rd_shift + ((rd_rem > rd_thr) ? 32'sd1 : 32'sd0);
        y      <= (r6_off < act_min_x) ? act_min
                : (r6_off > act_max_x) ? act_max
                : r6_off[7:0];
    end
endmodule

module npu_fc #(
    parameter LUT_PAIRS = 9              // 沒有 DSP48E1 的 MAC pair 數（u_rq1..3/1b..3b 亦分時共用 MAC DSP）
) (
    input             clk,
    input             rst_n,

    // 設定暫存器（每道自訂指令寫一個）
    input             cfg_we_i,
    input      [5:0]  cfg_idx_i,
    input      [31:0] cfg_data_i,
    // CPU 寫入的小記憶體：0 rowvec, 1 colvec, 2 tab1, 3 tab2,
    // 4 rmult, 5 rshift, 6 postlut, 7 rowvec2, 8 colw, 9 tab3
    // （或由帶 start_vload 的 start 從記憶體填入，見下）
    input             vec_we,
    input      [3:0]  vec_sel,
    input      [9:0]  vec_idx,
    input      [31:0] vec_data,
    // 列總和（ROWSUM、SMSUM、逐元素）與行總和（FC）
    input      [6:0]  rs_idx,
    output     [31:0] rs_data,
    input      [8:0]  cs_idx,
    output     [31:0] cs_data,
    // 啟動一個 block；load_x = 1 時先把 x 讀進 X store
    input             start_i,
    input             start_load_x_i,
    // start_vload = 1：不執行 block，而是從 vl_ptr 讀 vl_cnt 個 word，
    // 從索引 0 開始寫入小記憶體 vl_sel
    input             start_vload_i,
    input      [3:0]  vl_sel_i,
    input      [10:0] vl_cnt_i,
    input      [31:0] vl_ptr_i,
    output            busy,
    output reg        done,

    // rev 22：命令表執行器（NPU.v）用。跳轉條件，以及小記憶體編號 11
    // （命令表緩衝，在 NPU.v）的寫入埠，全部來自暫存器。
    output     [11:0] act_cnt_o,         // FFN1 非零通道數
    output            act_ovf_o,         // 超過 X store 容量
    output            tied_o,            // 上一個 maxtrack 工作每一列的值都相同
    output            lw_we,
    output     [7:0]  lw_idx,
    output     [31:0] lw_data,

    // AXI 讀取
    output reg [31:0] m_araddr,
    output reg [7:0]  m_arlen,
    output reg        m_arvalid,
    input             m_arready,
    input      [31:0] m_rdata,
    input             m_rvalid,
    input             m_rlast,
    output            m_rready,

    // AXI 寫入
    output reg [31:0] m_awaddr,
    output reg [7:0]  m_awlen,
    output reg        m_awvalid,
    input             m_awready,
    output reg [31:0] m_wdata,
    output reg        m_wvalid,
    output reg        m_wlast,
    input             m_wready,
    input             m_bvalid,
    output            m_bready
);
    localparam LANES = 125;

    // 啟動訊號打一拍（110 MHz）：讓下面由 op_mode / flags 解碼出來的模式旗標
    // 有時間先進暫存器，job 期間的邏輯就不必從設定暫存器一路解碼過來。
    reg         start, start_load_x, start_vload;
    reg  [3:0]  vl_sel;
    reg  [10:0] vl_cnt;
    reg  [31:0] vl_ptr;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) start <= 1'b0;
        else        start <= start_i;
    end
    always @(posedge clk) begin
        start_load_x <= start_load_x_i;
        start_vload  <= start_vload_i;
        vl_sel       <= vl_sel_i;
        vl_cnt       <= vl_cnt_i;
        vl_ptr       <= vl_ptr_i;
    end

    // ------------------------------------------------------------------
    // 設定
    // ------------------------------------------------------------------
    localparam CFG_X_PTR = 6'd0,  CFG_W_PTR = 6'd1,   CFG_B_PTR = 6'd2,
               CFG_Y_PTR = 6'd3,  CFG_ROWS = 6'd4,    CFG_ACCUM = 6'd5,
               CFG_OUTC = 6'd6,   CFG_YSTRIDE = 6'd7, CFG_IN_OFF = 6'd8,
               CFG_MULT = 6'd9,   CFG_RSHIFT = 6'd10, CFG_OUT_OFF = 6'd11,
               CFG_ACT_MIN = 6'd12, CFG_ACT_MAX = 6'd13,
               CFG_X_BEATS = 6'd14, CFG_W_BEATS = 6'd15,
               CFG_OP_MODE = 6'd16, CFG_SEL_A = 6'd17, CFG_SEL_B = 6'd18,
               CFG_MUL_OFF1 = 6'd19, CFG_MUL_OFF2 = 6'd20,
               CFG_W_OFF = 6'd21, CFG_X_SKIP = 6'd22, CFG_FLAGS = 6'd23;

    localparam OP_FC = 4'd0, OP_ADD = 4'd1, OP_SUB = 4'd2, OP_SQDIFF = 4'd3,
               OP_MUL = 4'd4, OP_ROWSUM = 4'd5, OP_SMSUM = 4'd6,
               OP_SMOUT = 4'd7, OP_LNTAIL = 4'd8, OP_YTOX = 4'd9,
               OP_YLOAD = 4'd10, OP_SMDEG = 4'd11, OP_MEAN = 4'd12,
               OP_CSREQ = 4'd13;
    // LayerNorm 尾段：前四個 stage 每個各有三個暫存器
    //   +0 multiplier   +1 {act_max, act_min, out_off[8:0], rshift[4:0]}
    //   +2 {第二個運算元的 offset [8:0], 第一個的 [8:0]}
    localparam CFG_L1 = 6'd24, CFG_L2 = 6'd27, CFG_L3 = 6'd30, CFG_L4 = 6'd33;
    // RD_MODE bit 0：前一個讀取 burst 還在傳時就請求下一個
    // （同時兩個未完成的 burst）。reset 後為 0。
    localparam CFG_RD_MODE = 6'd36;
    // X_BASE：x 在 X store 中的 word offset（FC 模式；reset 後為 0）
    localparam CFG_X_BASE = 6'd37;
    // XW_BASE：to_x 寫入 X store 時的 word offset（rev 15；reset 後為 0）
    localparam CFG_XW_BASE = 6'd38;
    // EW_RBASE：逐元素模式寫入 Y store / rsum 的起始列 offset（rev 16；reset 後為 0）
    localparam CFG_EW_RBASE = 6'd39;
    // OP_CSREQ：(colsum[c] + cs_vterm) * cs_pterm 晶片內 requantize（rev 16）
    localparam CFG_CS_VTERM = 6'd40, CFG_CS_PTERM = 6'd41;
    // rev 18：FFN1 動態零通道壓縮的零值 byte（= -next_in_off）
    localparam CFG_X_ZERO = 6'd42;
    // rev 22：OP_CSREQ 從 colsum[CS_BASE] 開始（須為 outc 進位到 2 的次方的倍數）
    localparam CFG_CS_BASE = 6'd43;
    localparam SEL_STREAM = 2'd0, SEL_STORE = 2'd1, SEL_ROW = 2'd2,
               SEL_COL = 2'd3;

    reg [31:0] x_ptr, w_ptr, b_ptr, y_ptr;
    reg [7:0]  rows;                 // 1..125
    reg [11:0] accum;                // 每列權重的 byte 數，4 的倍數，<= 2048
    reg [11:0] accum_m1;             // accum - 1，先暫存起來給 stream 比較用
    reg [9:0]  outc;                 // 此 block 的輸出通道數，4 的倍數，<= 512
    reg [9:0]  outc_m1;              // （逐元素模式：outc 為 column 數）
    (* max_fanout = 32 *) reg [3:0] op_mode;
    reg [1:0]  sel_a, sel_b;
    reg signed [8:0] mul_off1, mul_off2;
    reg signed [8:0] w_off;          // 加到每個串流進來的權重 byte 上
    reg [1:0]  x_skip;               // x stream 開頭要丟掉的 byte 數
    (* max_fanout = 24 *) reg [15:0] flags;                // {act_rst, outer/compact_x, wcomp, tbl, ysrc, sq2, x_bcast, res_add,
                                     //  wb_overlap, xblk[1:0], to_x, flat, keep_y, maxtrack, postlut}
    wire       f_postlut  = flags[0];
    wire       f_maxtrack = flags[1];
    wire       f_keep_y   = flags[2];
    wire       f_flat_c = flags[3] && (op_mode == OP_FC);
    (* max_fanout = 32 *) reg f_flat;
    always @(posedge clk) f_flat <= f_flat_c;
    wire       f_tox_c = flags[4] && (op_mode == OP_FC);
    (* max_fanout = 32 *) reg f_tox;
    always @(posedge clk) f_tox <= f_tox_c;
    // LayerNorm 尾段搭配 to_x（rev 7）：y 也寫進 X store，作為讀取它的
    // FULLY_CONNECTED 層的 x，同時照常寫回記憶體
    wire       f_lnx_c = flags[4] && (op_mode == OP_LNTAIL);
    reg f_lnx;
    always @(posedge clk) f_lnx <= f_lnx_c;
    wire [1:0] f_xblk     = flags[6:5];
    // rev 22：OP_CSREQ 搭配 to_x：結果（一列）寫進每一條 lane 的 X store，
    // 從 word XW_BASE 開始，不寫 Y store。用於 attention 中所有 query 都把
    // 機率平均分給每個 key 的 head：P.V 的每一列都是同一組值。
    wire       f_csx_c = flags[4] && (op_mode == OP_CSREQ);
    reg f_csx;
    always @(posedge clk) f_csx <= f_csx_c;
    // 逐元素模式：每個輸出列一完成就立刻寫回
    wire       f_wbov     = flags[7];
    // FC：收尾時做 residual ADD，z = rq4(tab1[y] + tab2[res])，residual
    // 事先已在 Y store（OP_YLOAD），z 直接覆寫上去
    wire       f_resadd_c = flags[8] && (op_mode == OP_FC);
    reg f_resadd;
    always @(posedge clk) f_resadd <= f_resadd_c;
    // FC（rev 8）：x 只有一列，同時載入每條 lane（X_BEATS = accum / 4）：
    // 所有 `rows` 個輸出都是這一列的結果，相當於各列完全相同的 tensor
    wire       f_bcast_c = flags[9] && (op_mode == OP_FC);
    reg f_bcast;
    always @(posedge clk) f_bcast <= f_bcast_c;
    // 兩條 lane（rev 9 SQDIFF 只要列總和時；rev 10 加上 LNTAIL；rev 24 加上 4-lane ADD）：
    localparam SQD_EN    = 1'b0;
    localparam SUB_EN    = 1'b0;
    localparam ROWSUM_EN = 1'b0;
    localparam MUL_EN    = 1'b0;
    wire       no_bias_c = (b_ptr == 32'd0);
    reg        no_bias;
    always @(posedge clk) no_bias <= no_bias_c;
    wire       add4_c = (op_mode == OP_ADD) && flags[10] && (outc[1:0] == 2'd0);
    wire       f_2x_c = (flags[10] && ((SQD_EN && op_mode == OP_SQDIFF) || op_mode == OP_LNTAIL)) || add4_c;
    (* max_fanout = 32 *) reg f_2x;
    always @(posedge clk) f_2x <= f_2x_c;
    // rev 18/24：4-lane LayerNorm 尾段與 4-lane ADD（當 outc 為 4 的倍數時每拍並行處理 4 個元素，借用閒置 MAC DSP）
    wire       f_4x_c = ((op_mode == OP_LNTAIL) && flags[10] && (outc[1:0] == 2'd0)) || add4_c;
    (* max_fanout = 32 *) reg f_4x;
    always @(posedge clk) f_4x <= f_4x_c;
    // rev 12：只要列總和的 SQDIFF，STORE 運算元留在 Y store 不被結果覆寫，
    // 並在同一趟把它寫回記憶體（搭配 wb_overlap；每一列一開始就能寫回）
    // rev 14：搭配 keep_y 時不寫回 DDR，改在晶片內直接掃描 Y store 查表加總；
    // OP_LNTAIL 搭配 flags[11] (f_ln_ysrc) 則直接從 Y store 讀取 x，省去 DDR 往返。
    wire       f_ysrc_c = SQD_EN && flags[11] && (op_mode == OP_SQDIFF);
    reg f_ysrc;
    always @(posedge clk) f_ysrc <= f_ysrc_c;
    wire       f_ln_ysrc_c = flags[11] && (op_mode == OP_LNTAIL);
    reg f_ln_ysrc;
    always @(posedge clk) f_ln_ysrc <= f_ln_ysrc_c;
    // rev 22：FC 搭配 wb_overlap：運算（讀權重）的同時就把已完成的部分寫回，
    // AXI 的寫通道在串流權重時本來是閒的。兩種輸出排列：
    //   flat       y[oc][t] 依產生順序，湊滿一個 burst 就寫
    //   其他       分 head：dst[h][t][d] = y[t][h * depth + d]，Y_STRIDE = depth
    //              （byte），一個 head 的所有通道都完成後寫該 head
    // 整層只用一次 START（一次 bias 載入），不必每個 head 一次。
    wire       f_fcov_c = flags[7] && (op_mode == OP_FC) && !flags[4] && !flags[2] && !flags[8];
    reg f_fcov;
    always @(posedge clk) f_fcov <= f_fcov_c;
    wire       f_fcsp_c = f_fcov_c && !flags[3];
    reg f_fcsp;
    always @(posedge clk) f_fcsp <= f_fcsp_c;
    // rev 13：ysrc 的 SQDIFF 另一個運算元是「每列一個值」，所以同一列裡
    // 每個元素的結果只由它自己的值決定。每一列先用兩條 lane 把 256 個值的
    // 結果算成一張表（128 個 cycle），STORE 運算元寫回（或 rev 14 內部掃描）時
    // 每個 word 經過查表、加總成列總和：一列 cols 個元素只做 256 次 requantize，
    // Y store 的讀取埠整個留給寫回／掃描。兩張表輪流用（列號的奇偶）。
    wire       f_tbl_c = SQD_EN && flags[12] && f_ysrc_c && f_2x_c;
    reg f_tbl;
    always @(posedge clk) f_tbl <= f_tbl_c;
    wire       f_tbl_keep_c = SQD_EN && f_tbl_c && f_keep_y;
    reg f_tbl_keep;
    always @(posedge clk) f_tbl_keep <= f_tbl_keep_c;
    // rev 24：Gathered Embedding ADD，每列位址預載於 tab3[0..rows-1]，單一 S_EW 連續讀取
    wire       f_ew_gather_c = flags[12] && (op_mode == OP_ADD);
    reg f_ew_gather;
    always @(posedge clk) f_ew_gather <= f_ew_gather_c;
    // rev 20：一趟完成的 LayerNorm（OP_LNTAIL + flags[13]；須同時 ysrc、4 lane、keep_y）。
    // 變異數的每列查表（256 項，只由該列的 mean 代碼決定）已由 CPU 在 Prepare 算好放在
    // 記憶體（W_PTR + mean_u8 * 256），每列用 64 個 beat 載入 gt0..3；Y store 的 x 一邊
    // 掃描查表加總、一邊存進兩列深的延遲緩衝 (xdly)；一列掃完後以 7 步二分搜尋
    // （rmult：{r[25:18], 門檻[17:0]}，第 0 段的 r 在 CS_PTERM）得到該列的 r，尾段再從
    // xdly 讀同一列的 x。穩態每列 outc/4 個 cycle。
    // 用暫存器：這個旗標進到列總和寫入資料、x 來源等多工器的選擇端（105 MHz）。
    // 設定暫存器在工作期間不變，最後一筆設定寫入與 start 之間至少隔一拍，而
    // start 之後一拍才進 S_EW，所以 S_EW 期間它一定等於組合值（下方有斷言）。
    wire       f_ln1p_c   = flags[13] && (op_mode == OP_LNTAIL) && flags[11] &&
                            flags[10] && (outc[1:0] == 2'd0) && flags[2];
    (* max_fanout = 32 *) reg f_ln1p;
    always @(posedge clk) f_ln1p <= f_ln1p_c;
    // rev 15/18：一般 FC（非 flat，包含 res_add）一次排空兩個 token
    wire       f_fc2_c = (op_mode == OP_FC) && !f_flat_c;
    (* max_fanout = 32 *) reg f_fc2;
    always @(posedge clk) f_fc2 <= f_fc2_c;
    // rev 18：搭配 to_x 為 FFN1 非零通道壓縮；不搭配 to_x 為 FFN2 外積式動態跳零
    wire       f_compact_x_c = flags[14] && f_tox_c;
    reg f_compact_x;
    always @(posedge clk) f_compact_x <= f_compact_x_c;
    wire       f_outer_c = flags[14] && (op_mode == OP_FC) && !f_tox_c;
    (* max_fanout = 32 *) reg f_outer;
    always @(posedge clk) f_outer <= f_outer_c;
    // rev 25：attention 分數 (Q.K^T) 在 oc >= 1 時每拍排空 4 個 token，借用閒置 u_rq4/u_rq4b
    wire       f_fc4_c = (op_mode == OP_FC) && f_maxtrack && f_keep_y &&
                         !f_flat_c && !f_resadd_c && !f_tox_c && !f_outer_c;
    (* max_fanout = 32 *) reg f_fc4;
    reg f_fc4_rq;
    always @(posedge clk) begin
        f_fc4    <= f_fc4_c;
        f_fc4_rq <= f_fc4_c;
    end
    wire       f_act_rst   = flags[15];
    // rev 17：四路並行 Canonical Huffman 無損權重串流解碼（僅外積模式停用，f_compact_x 仍照常解碼）
    // rev 19：Huffman 權重解碼器停用（MAC 每拍只吃 4 個權重 = AXI 速率，壓縮不省 cycle，
    // 卻占約 3k LUT）。WCOMP_EN = 0 時 f_wcomp 恆為 0，解碼器邏輯由合成器整個刪掉。
    localparam WCOMP_EN = 1'b0;
    wire       f_wcomp     = WCOMP_EN && flags[13] && (op_mode == OP_FC) && !f_outer;
    reg  [7:0] x_zero_val;
    reg  [8:0] x_base;
    reg  [8:0] xw_base;
    reg  [6:0] ew_rbase;
    reg  [8:0] cs_base;
    reg signed [19:0] cs_vterm;
    reg signed [9:0]  cs_pterm;
    // rev 21：兩趟的一般 softmax（OP_SMSUM / OP_SMOUT）關閉。本模型每一個 softmax
    // 都是退化型（低於列最大值的 exp() 全為 0，由量化參數在 Prepare 判定），走
    // OP_SMDEG；不是退化型的 softmax 軟體改用 CPU 的參考路徑。SM_EN = 0 時下面
    // 兩個訊號恆為 0，X store 寫入位址／資料、requantize 的每列 multiplier 等
    // 多工器裡的 softmax 分支由合成器刪掉。
    localparam SM_EN = 1'b0;
    wire       sm_mode    = SM_EN && ((op_mode == OP_SMSUM) || (op_mode == OP_SMOUT));
    wire       sm_out     = SM_EN && (op_mode == OP_SMOUT);
    reg [31:0] y_stride;             // 相鄰兩個 y 列之間的 byte 數
    reg signed [8:0]  in_off;
    reg [31:0] out_mult;             // 0 .. 2^31-1
    reg [4:0]  out_rshift;
    reg [31:0] out_mask;
    reg signed [8:0]  out_off;
    reg signed [7:0]  act_min, act_max;
    reg [19:0] x_beats, w_beats;     // rows*accum/4, outc*accum/4
    // LayerNorm 尾段，stage 1..4（stage 5 使用上面的暫存器）
    reg [31:0] l1_mult, l2_mult, l3_mult, l4_mult;
    reg [29:0] l1_misc, l2_misc, l3_misc, l4_misc;
    reg [31:0] l1_mask, l2_mask, l3_mask, l4_mask;
    // l4_mask / out_mask 的 pipeline 副本：u_rq4* 在 r6 才用到（靜態設定，晚一拍無妨；105/125 MHz 長線）
    reg [31:0] l4_mask_p, out_mask_p;
    reg [31:0]        rq4_mult, rq4_mask;
    reg [4:0]         rq4_rshift;
    reg signed [8:0]  rq4_off;
    reg signed [7:0]  rq4_min, rq4_max;
    wire [7:0] rows_m1_w = rows - 8'd1;
    reg  [4:0] fc4_last_idx;
    always @(posedge clk) begin
        l4_mask_p    <= l4_mask;
        out_mask_p   <= out_mask;
        rq4_mult     <= f_fc4 ? out_mult   : l4_mult;
        rq4_rshift   <= f_fc4 ? out_rshift : l4_misc[4:0];
        rq4_mask     <= f_fc4 ? out_mask_p : l4_mask_p;
        rq4_off      <= f_fc4 ? out_off    : l4_misc[13:5];
        rq4_min      <= f_fc4 ? act_min    : l4_misc[21:14];
        rq4_max      <= f_fc4 ? act_max    : l4_misc[29:22];
        fc4_last_idx <= {rows_m1_w[6:4], (rows_m1_w[3] ? 2'd3 : rows_m1_w[2:1])};
    end
    reg [17:0] l1_offs, l2_offs, l3_offs;
    wire       lntail_c = (op_mode == OP_LNTAIL);
    (* max_fanout = 32 *) reg lntail;
    always @(posedge clk) lntail <= lntail_c;
    reg        rd_two;               // 允許同時兩個未完成的讀取 burst
    // CPU 的 rs2 暫存器到這裡的設定暫存器要橫跨整顆晶片（100/105 MHz 的長線），
    // 所以設定寫入先在 NPU 內打一拍。每道 NPU 指令都要等 NPU_done（暫存，
    // 在 NPU_start 之後一拍）才結束，下一道指令最早在兩拍後到達，此時寫入已生效。
    reg        cfg_we;
    reg [5:0]  cfg_idx;
    reg [31:0] cfg_data;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) cfg_we <= 1'b0;
        else        cfg_we <= cfg_we_i;
    end
    always @(posedge clk) begin
        cfg_idx  <= cfg_idx_i;
        cfg_data <= cfg_data_i;
    end
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_n && cfg_we && (start || vec_we)) begin
            $display("npu_fc: start/vec_we in the cycle a delayed cfg write lands at %0t", $time);
            $fatal;
        end
    end
`endif
    wire [31:0] cfg_shift_mask = (32'd1 << cfg_data[4:0]) - 32'd1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x_base   <= 9'd0;
            xw_base  <= 9'd0;
            ew_rbase <= 7'd0;
        end else if (cfg_we) begin
            if (cfg_idx == CFG_X_BASE)   x_base   <= cfg_data[8:0];
            if (cfg_idx == CFG_XW_BASE)  xw_base  <= cfg_data[8:0];
            if (cfg_idx == CFG_EW_RBASE) ew_rbase <= cfg_data[6:0];
        end
    end

    always @(posedge clk) begin
        if (cfg_we) begin
            case (cfg_idx)
                CFG_X_PTR:   x_ptr      <= cfg_data;
                CFG_W_PTR:   w_ptr      <= cfg_data;
                CFG_B_PTR:   b_ptr      <= cfg_data;
                CFG_Y_PTR:   y_ptr      <= cfg_data;
                CFG_ROWS:    rows       <= cfg_data[7:0];
                CFG_ACCUM: begin
                    accum    <= cfg_data[11:0];
                    accum_m1 <= cfg_data[11:0] - 12'd1;
                end
                CFG_OUTC: begin
                    outc    <= cfg_data[9:0];
                    outc_m1 <= cfg_data[9:0] - 10'd1;
                end
                CFG_OP_MODE:  op_mode  <= cfg_data[3:0];
                CFG_SEL_A:    sel_a    <= cfg_data[1:0];
                CFG_SEL_B:    sel_b    <= cfg_data[1:0];
                CFG_MUL_OFF1: mul_off1 <= cfg_data[8:0];
                CFG_MUL_OFF2: mul_off2 <= cfg_data[8:0];
                CFG_W_OFF:    w_off    <= cfg_data[8:0];
                CFG_X_SKIP:   x_skip   <= cfg_data[1:0];
                CFG_FLAGS:    flags    <= cfg_data[15:0];
                CFG_X_ZERO:   x_zero_val <= cfg_data[7:0];
                CFG_YSTRIDE: y_stride   <= cfg_data;
                CFG_IN_OFF:  in_off     <= cfg_data[8:0];
                CFG_MULT:    out_mult   <= cfg_data;
                CFG_RSHIFT: begin
                    out_rshift <= cfg_data[4:0];
                    out_mask   <= cfg_shift_mask;
                end
                CFG_OUT_OFF: out_off    <= cfg_data[8:0];
                CFG_ACT_MIN: act_min    <= cfg_data[7:0];
                CFG_ACT_MAX: act_max    <= cfg_data[7:0];
                CFG_X_BEATS: x_beats    <= cfg_data[19:0];
                CFG_W_BEATS: w_beats    <= cfg_data[19:0];
                CFG_RD_MODE:   rd_two   <= cfg_data[0];
                CFG_CS_VTERM:  cs_vterm <= cfg_data[19:0];
                CFG_CS_PTERM:  cs_pterm <= cfg_data[9:0];
                CFG_CS_BASE:   cs_base  <= cfg_data[8:0];
                default: ;
            endcase
        end
    end

    // LayerNorm 設定暫存器獨立第二級 pipeline（跨晶片長線 cfg_data -> l1..l4 切半，且預先算好 shift_mask）
    reg        cfg_ln_we;
    reg [3:0]  cfg_ln_off;
    reg [31:0] cfg_ln_data;
    reg [31:0] cfg_ln_mask;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) cfg_ln_we <= 1'b0;
        else        cfg_ln_we <= cfg_we && (cfg_idx >= CFG_L1) && (cfg_idx <= CFG_L4 + 6'd1);
    end
    always @(posedge clk) begin
        cfg_ln_off  <= cfg_idx[3:0] - 4'd8; // CFG_L1 = 24 -> {1'b1, 3'b000}，24..34 對應 0..10
        cfg_ln_data <= cfg_data;
        cfg_ln_mask <= cfg_shift_mask;
        if (cfg_ln_we) begin
            case (cfg_ln_off)
                4'd0:  l1_mult <= cfg_ln_data;
                4'd1:  begin l1_misc <= cfg_ln_data[29:0]; l1_mask <= cfg_ln_mask; end
                4'd2:  l1_offs <= cfg_ln_data[17:0];
                4'd3:  l2_mult <= cfg_ln_data;
                4'd4:  begin l2_misc <= cfg_ln_data[29:0]; l2_mask <= cfg_ln_mask; end
                4'd5:  l2_offs <= cfg_ln_data[17:0];
                4'd6:  l3_mult <= cfg_ln_data;
                4'd7:  begin l3_misc <= cfg_ln_data[29:0]; l3_mask <= cfg_ln_mask; end
                4'd8:  l3_offs <= cfg_ln_data[17:0];
                4'd9:  l4_mult <= cfg_ln_data;
                4'd10: begin l4_misc <= cfg_ln_data[29:0]; l4_mask <= cfg_ln_mask; end
                default: ;
            endcase
        end
    end

    // ------------------------------------------------------------------
    // 主控序列器 (main sequencer)
    // ------------------------------------------------------------------
    localparam S_IDLE = 4'd0, S_BIAS = 4'd1, S_XLOAD = 4'd2, S_WSTREAM = 4'd3,
               S_WFIN = 4'd4, S_YWRITE = 4'd5, S_DONE = 4'd6, S_EW = 4'd7,
               S_VLOAD = 4'd8, S_YTOX = 4'd9, S_MEAN = 4'd10, S_OUTER = 4'd11;
    reg [3:0] state;
    reg       load_x_r;
    assign busy = (state != S_IDLE);

    // ------------------------------------------------------------------
    // AXI 讀取器：從 `rd_base` 開始讀 `rd_total` 個 beat，切成每次最多
    // 256 個 beat、且不跨 4 KB 邊界的 burst。開啟 RD_MODE.0 時，前一個
    // burst 還在傳就請求下一個，因此 burst 之間不必再付一次 slave 的 latency。
    // ------------------------------------------------------------------
    localparam R_IDLE = 2'd0, R_CALC = 2'd1, R_AR = 2'd2;
    reg  [1:0]  r_state;
    reg  [31:0] r_addr;
    reg  [19:0] r_left;       // 尚待請求的 beat 數
    reg  [8:0]  r_beats;      // 正在請求的 burst 的 beat 數（1..256）
    reg  [2:0]  r_out;        // 已請求但尚未完全收到的 burst 數
    reg         rd_go;        // 來自序列器、長度一個 cycle 的請求
    reg  [31:0] rd_base;
    reg  [19:0] rd_total;

    wire [10:0] r_to_4k   = 11'd1024 - {1'b0, r_addr[11:2]};
    wire [10:0] r_cap     = (r_to_4k > 11'd256) ? 11'd256 : r_to_4k;
    wire [8:0]  r_beats_n = (r_left < {9'd0, r_cap}) ? r_left[8:0] : r_cap[8:0];

    // 匯流排與使用端之間的讀取 FIFO。
    (* ram_style = "distributed" *) reg [31:0] rf_mem [0:63];
    reg  [5:0]  rf_wr, rf_rd;
    reg  [6:0]  rf_cnt;                               // 0..64
    wire        rf_valid = (rf_cnt != 7'd0);
    wire [31:0] rf_data  = rf_mem[rf_rd];
    assign m_rready = (r_out != 3'd0) && !rf_cnt[6];
    wire axi_fire   = m_rready && m_rvalid;           // 匯流排 -> FIFO
    wire ar_fire    = m_arvalid && m_arready;
    wire last_fire  = axi_fire && m_rlast;
    wire beat_ready;                                  // 使用端可以接收一個 beat
    wire beat_fire  = rf_valid && beat_ready;         // FIFO -> 使用端
    // 沒有請求、沒有在途資料、也沒有緩衝資料
    wire        oar_rd_go;
    wire [31:0] oar_base;
    wire [19:0] oar_total;
    reg         lt_rd_go;                             // rev 20：LN1P 的查表載入
    reg  [31:0] lt_base;
    reg         lt_ok;
    reg         eg_rd_go;                             // rev 24：f_ew_gather 逐列位址請求
    reg  [31:0] eg_base;
    reg  [7:0]  eg_row;
    reg         eg_ph;
    wire        rd_go_any    = rd_go || oar_rd_go || lt_rd_go || eg_rd_go;
    wire [31:0] rd_base_any  = oar_rd_go ? oar_base  : lt_rd_go ? lt_base : eg_rd_go ? eg_base : rd_base;
    wire [19:0] rd_total_any = oar_rd_go ? oar_total : lt_rd_go ? 20'd64  : eg_rd_go ? {12'd0, outc[9:2]} : rd_total;
    wire        rd_idle      = (r_state == R_IDLE) && !rd_go_any && (r_out == 3'd0) && !rf_valid;

    always @(posedge clk) begin
        if (axi_fire) rf_mem[rf_wr] <= m_rdata;
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rf_wr  <= 6'd0;
            rf_rd  <= 6'd0;
            rf_cnt <= 7'd0;
        end else begin
            if (axi_fire)  rf_wr <= rf_wr + 6'd1;
            if (beat_fire) rf_rd <= rf_rd + 6'd1;
            rf_cnt <= rf_cnt + {6'd0, axi_fire} - {6'd0, beat_fire};
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_state   <= R_IDLE;
            r_out     <= 3'd0;
            m_arvalid <= 1'b0;
        end else begin
            r_out <= r_out + {2'd0, ar_fire} - {2'd0, last_fire};
            case (r_state)
                R_IDLE: if (rd_go_any) begin
                    r_addr  <= rd_base_any;
                    r_left  <= rd_total_any;
                    r_state <= R_CALC;
                end
                R_CALC: if (r_out == 3'd0 || ((rd_two || state == S_OUTER) && r_out < 3'd3)) begin
                    r_beats   <= r_beats_n;
                    m_araddr  <= r_addr;
                    m_arlen   <= r_beats_n[7:0] - 8'd1;
                    m_arvalid <= 1'b1;
                    r_state   <= R_AR;
                end
                R_AR: if (m_arready) begin
                    m_arvalid <= 1'b0;
                    r_addr    <= r_addr + {21'd0, r_beats, 2'b00};
                    r_left    <= r_left - {11'd0, r_beats};
                    r_state   <= (r_left == {11'd0, r_beats}) ? R_IDLE : R_CALC;
                end
                default: r_state <= R_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------------
    // byte 序列化器：輸入匯流排 beat（四個 byte），每個 cycle 最多輸出
    // 四個 byte。最多暫存八個 byte，下一個 byte 位於 hold[7:0]；只要收下後
    // 剩餘不超過四個，就接收新的 beat。
    // ------------------------------------------------------------------
    reg  [63:0] hold;                 // 超過 bcnt 的 byte 都是 0
    reg  [3:0]  bcnt;                 // `hold` 中的 byte 數
    wire        bs_valid  = (bcnt != 4'd0);
    wire [7:0]  bs_data   = hold[7:0];
    wire [2:0]  bs_n;                 // 目前使用端要取的 byte 數（0..4）
    wire        wc_phase  = (state == S_WSTREAM) && f_wcomp;
    reg  [5:0]  wc_req_cnt;
    wire        ser_phase = (state == S_XLOAD) ||
                            ((state == S_WSTREAM) && !f_wcomp) ||
                            ((state == S_EW) && !f_ln1p);
    wire [3:0]  bcnt_after = bcnt - {1'b0, bs_n};
    wire [63:0] hold_after = (bs_n == 3'd0) ? hold
                           : (bs_n == 3'd1) ? {8'd0,  hold[63:8]}
                           : (bs_n == 3'd2) ? {16'd0, hold[63:16]}
                           : (bs_n == 3'd3) ? {24'd0, hold[63:24]}
                           :                  {32'd0, hold[63:32]};
    wire [63:0] beat_placed = (bcnt_after == 4'd0) ? {32'd0, rf_data}
                            : (bcnt_after == 4'd1) ? {24'd0, rf_data, 8'd0}
                            : (bcnt_after == 4'd2) ? {16'd0, rf_data, 16'd0}
                            : (bcnt_after == 4'd3) ? {8'd0, rf_data, 24'd0}
                            :                        {rf_data, 32'd0};
    assign beat_ready = (state == S_BIAS || state == S_VLOAD || state == S_OUTER) ? 1'b1
                      : wc_phase  ? (wc_req_cnt != 6'd0)
                      : ser_phase ? (bcnt_after <= 4'd4)
                      : (f_ln1p && state == S_EW) ? lt_ok
                      : 1'b0;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bcnt <= 4'd0;
            hold <= 64'd0;
        end else if (!ser_phase) begin
            bcnt <= 4'd0;
            hold <= 64'd0;
        end else if (beat_fire) begin
            hold <= hold_after | beat_placed;
            bcnt <= bcnt_after + 4'd4;
        end else begin
            hold <= hold_after;
            bcnt <= bcnt_after;
        end
    end

    // ------------------------------------------------------------------
    // bias RAM（每個輸出通道的 bias）
    // ------------------------------------------------------------------
    (* ram_style = "block" *) reg [31:0] bias_mem [0:511];
    reg  [8:0]  bias_wi;
    wire        bias_we = (state == S_BIAS) && rf_valid;
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_n && (state == S_BIAS || state == S_VLOAD || state == S_OUTER) &&
            (beat_fire !== rf_valid)) begin
            $display("npu_fc: beat_fire differs from rf_valid at %0t", $time);
            $fatal;
        end
    end
`endif
    reg  [8:0]  bias_raddr;
    reg  [31:0] bias_q;
    always @(posedge clk) begin
        // (S_BIAS、S_VLOAD、S_OUTER 時 beat_ready 恆為 1，所以 beat_fire 就是 rf_valid；
        // 直接用它，寫入致能不必經過序列化器的 ready 鏈，那是條假路徑。110 MHz)
        if (bias_we) bias_mem[bias_wi] <= rf_data;
        bias_q <= bias_mem[bias_raddr];
    end
    always @(posedge clk) begin
        if (state == S_IDLE) bias_wi <= 9'd0;
        else if (bias_we) bias_wi <= bias_wi + 9'd1;
    end

    // ------------------------------------------------------------------
    // X store：載入（row-major 串流 -> 每個 token 一塊 RAM）
    // ------------------------------------------------------------------
    // requantize 的輸出 stage（宣告在這裡：它也會寫入 X store）
    reg               q8_v;
    reg  [6:0]        q8_t;
    (* max_fanout = 64 *) reg [8:0] q8_oc;
    reg               q8_oc_z;          // q8_oc == 0（在 q7 先算好，105 MHz）
    reg               q8_oc_l;          // q8_oc == oc_last（同上；oc_last 在工作期間不變）
    reg  [7:0]        q8_y;
    reg  signed [7:0] q8_y2;            // lane 2 的結果（f_2x，column q8_oc + 1）
    reg  signed [7:0] q8_y3;            // lane 3 的結果（f_4x，column q8_oc + 2）
    reg  signed [7:0] q8_y4;            // lane 4 的結果（f_4x，column q8_oc + 3）
    // 每個 cycle 寫一整個 word（四個 byte），以下例外：開頭要丟掉的 byte、
    // 長度不是 4 的倍數的列的最後一個 word，以及最後一列之後的資料
    // （補齊到整個匯流排 word 的 padding）。
    // 每一列在自己的 lane 中都從新的 word 開始。
    reg  [1:0]       xskip_cnt;          // 開頭尚待丟掉的 byte 數
    reg  [10:0]      xd;                 // 正在寫入的 column（4 的倍數）
    reg  [11:0]      x_rem;              // 該列剩餘的 byte 數
    reg  [7:0]       xr;                 // 目前已存入的列數
    reg              x_all_q;            // xr == rows（提前一拍算好，105 MHz）
    reg              x_last_q;           // x_rem <= 4（提前一拍算好，105 MHz）
    reg  [LANES-1:0] xt_onehot;          // 正在寫入的 token
    wire             x_skipb  = (xskip_cnt != 2'd0);
    wire             x_all    = x_all_q;
    wire             x_single = x_skipb || x_all;
    wire             x_last   = x_last_q;
    wire [2:0]       x_n      = x_single ? 3'd1 : x_last ? x_rem[2:0] : 3'd4;
    wire             x_take   = (state == S_XLOAD) && (bcnt >= {1'b0, x_n});
    wire             x_store  = x_take && !x_single;
    reg              xw_en;              // 正在存入一個 word 或 byte
    (* max_fanout = 32 *) reg [3:0] xw_we;  // 推 125 塊 BRAM 的 WE，和 xw_addr 一樣要複製（85 MHz）
    reg  [LANES-1:0] xw_lane;            // 寫入的 X store lane（沒有則全為 0）
    reg              yl_we;              // 這個 word 改寫進 Y store
    reg  [6:0]       xw_t;
    (* max_fanout = 32 *) reg [8:0]  xw_addr;
    reg  [31:0]      xw_data;
    reg  [31:0]      xw_data_odd;
    (* dont_touch = "true" *) reg [31:0] xw_data_g     [0:3];
    (* dont_touch = "true" *) reg [31:0] xw_data_odd_g [0:3];
    (* dont_touch = "true" *) reg [31:0] outer_wb_g;
    reg              q8_has_odd;        // f_fc2：q8_t + 1 < rows（奇數 token 有效）
    reg              q8_last_t;         // 此 cycle 為該輸出通道最後一批 token
    wire       ew_mode_x_c = (op_mode != OP_FC);
    reg ew_mode_x;
    always @(posedge clk) ew_mode_x <= ew_mode_x_c;   // （ew_mode，宣告在下方）

    // OP_YTOX：在 cycle k 讀出的 Y store word (cp_v) 於 k+1 出現在 yq* (cp1_v)，
    // 寫往 X store 時（OP_SMDEG：轉換成機率）於 k+2 出現在 cp2_word (cp2_v)。
    // 多加這一級，是為了讓 X store 的寫入資料不必等 store 的讀取與比較：
    // cp2_v 選擇每一份 xw_data 複本的資料
    // （max_fanout：會被複製）。
    reg              cp_v, cp1_v;
    (* max_fanout = 24 *) reg cp2_v;
    reg  [6:0]       cp_t, cp1_t, cp2_t;
    reg  [6:0]       cp_w, cp1_w, cp2_w;
    reg  [31:0]      cp2_word;
    reg              cp_end;             // 所有 word 都已發出
    // ------------------------------------------------------------------
    // rev 18：FFN1 非零通道壓縮追蹤與 FFN2 外積模式 (S_OUTER) 緩衝狀態
    // ------------------------------------------------------------------
    (* ram_style = "block" *) reg [10:0] act_idx_mem [0:2047];
    reg  [11:0] act_cnt;
    reg  [10:0] d_global;
    reg         act_overflow;
    reg         col_nz;
    (* max_fanout = 32 *) reg act_full;
    wire        pair_nz    = (q8_y != x_zero_val) || (q8_has_odd && (q8_y2 != x_zero_val));
    wire        cur_col_nz = ((q8_t == 7'd0) ? 1'b0 : col_nz) || pair_nz;
    wire        act_idx_we = q8_v && f_compact_x && q8_last_t && cur_col_nz && !act_full;

    reg  [11:0] oar_idx;
    reg  [11:0] oar_raddr;
    wire        oar_adv;
    reg  [10:0] act_idx_q;
    always @(posedge clk) begin
        if (act_idx_we) act_idx_mem[act_cnt[10:0]] <= d_global;
        if (oar_adv)    act_idx_q <= act_idx_mem[oar_raddr[10:0]];
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            act_cnt      <= 12'd0;
            d_global     <= 11'd0;
            act_overflow <= 1'b0;
            act_full     <= 1'b0;
            col_nz       <= 1'b0;
        end else if (state == S_IDLE && start && !start_vload && f_compact_x && f_act_rst) begin
            act_cnt      <= 12'd0;
            d_global     <= 11'd0;
            act_overflow <= 1'b0;
            act_full     <= 1'b0;
            col_nz       <= 1'b0;
        end else if (q8_v && f_compact_x) begin
            if (q8_last_t) begin
                col_nz   <= 1'b0;
                d_global <= d_global + 11'd1;
                if (cur_col_nz) begin
                    if (!act_full) begin
                        act_cnt <= act_cnt + 12'd1;
                        if (act_cnt == 12'd1535) act_full <= 1'b1;
                    end else begin
                        act_overflow <= 1'b1;
                    end
                end
            end else begin
                col_nz <= cur_col_nz;
            end
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_n && (act_full !== (act_cnt >= 12'd1536))) begin
            $display("npu_fc: act_full mismatch at %0t", $time);
            $fatal;
        end
    end
`endif

    // S_OUTER 狀態與管線訊號（提前宣告供 xw_* 與 MAC 共用）
    localparam O_INIT = 3'd0, O_PASS_SETUP = 3'd1, O_GRP_WAIT = 3'd2,
               O_XLAT1 = 3'd3, O_XLAT2 = 3'd4, O_MAC = 3'd5,
               O_MAC_FLUSH = 3'd6, O_DRAIN = 3'd7;
    reg  [2:0]  o_st;
    // rev 23：一批 128 個輸出通道的累加值放在 X store word 256..383 或 384..511
    // （acc_hi）。啟用通道 <= 1024 時兩塊輪流用 (o_dbl)：一塊在輸出 (dr_*)，
    // MAC 已經在算下一批；超過 1024 時 x 佔到 word 383，只剩一塊。
    reg         acc_hi, o_dbl;
    reg         dr_active, dr_hi;
    reg  [9:0]  dr_tile, dr_off;
    reg         od_req;               // 輸出引擎要一個 pipeline 空格（MAC 停一拍）
    reg  signed [20:0] od_sw;         // 該通道的權重總和
    reg  [9:0]  oc_off;
    reg  [9:0]  tile_oc;
    reg  [7:0]  tile_beats;
    reg  [9:0]  rd_grp_idx;
    reg  [9:0]  dk;
    reg         o_pass_start;
    (* max_fanout = 32 *) reg om1_v;      // 推 p1_r*/p1_first 的多工器，要複製
    reg         om2_v, om3_v, om4_v, om5_v, om6_v;
    reg         outer_wb_v;
    reg  [9:0]  om_k, om1_k, om2_k, om3_k, om4_k, om5_k, om6_k;
    reg  [3:0]  om_cur_vmask;
    (* max_fanout = 32 *) reg [3:0] om1_vmask;
    reg         om_first_grp, om1_first, om2_first, om3_first, om4_first, om5_first;
    reg         od0_v, od1_v, od2_v, od3_v, od4_v;
    reg  [8:0]  od_k_r;
    reg  [9:0]  od_oc_r;

    wire             q8x = q8_v && (f_tox || f_lnx || f_csx);  // 結果寫入 X store
    wire             q8x_en = q8x && (!f_compact_x || !act_full);
    wire       [7:0] q8x_odd = f_2x ? q8_y2 : q8_y;   // 奇數 byte：兩條 lane 時是 lane 2
    wire      [31:0] q8_w_ev = f_4x ? {q8_y4, q8_y3, q8_y2, q8_y}
                                    : {q8x_odd, q8_y, q8x_odd, q8_y};
    wire      [31:0] q8_w_od = (f_tox && f_fc2) ? {4{q8_y2}} : q8_w_ev;
    wire       [8:0] q8x_base = {f_xblk, 7'd0} | xw_base;
    wire             xw_use_sh = sm_out ? q8_v : (q8x_en || cp2_v);
    wire       [6:0] xw_sh_amt = (!sm_out && !q8x_en && cp2_v) ? cp2_t : q8_t;
    wire             xw_sh_odd = !sm_out && q8x_en && f_fc2 && q8_has_odd;
    wire [LANES-1:0] xw_sh_dec = {{(LANES-2){1'b0}}, xw_sh_odd, 1'b1} << xw_sh_amt;
    wire      [31:0] xw_d_ev_n = (state == S_OUTER) ? 32'd0
                               : sm_out ? {4{q8_y}}
                               : q8x_en ? q8_w_ev
                               : cp2_v  ? cp2_word : hold[31:0];
    wire      [31:0] xw_d_od_n = (state == S_OUTER) ? 32'd0
                               : sm_out ? {4{q8_y}}
                               : q8x_en ? q8_w_od
                               : cp2_v  ? cp2_word : hold[31:0];
    integer xgk;
    always @(posedge clk) begin
        // FC：x stream 寫入 X store。逐元素模式：STORE 運算元寫入 Y store，
        // 運算時從那裡讀，並把結果覆寫上去。SMOUT 把 requantize 的輸出
        // （softmax 結果）逐 byte 寫進 X store；FC 搭配 to_x 時也同樣處理
        // 它的結果。OP_YTOX 則複製 Y store 的 word。S_OUTER 把累加和寫回 X store。
        outer_wb_v <= (state == S_OUTER) && om6_v;
        outer_wb_g <= {32{(state == S_OUTER) && om6_v}};
        xw_en     <= (state == S_OUTER) ? om6_v
                   : sm_out ? q8_v : (q8x_en || x_store || cp2_v);
        xw_lane   <= (state == S_OUTER) ? (om6_v ? {LANES{1'b1}} : {LANES{1'b0}})
                   : (q8x_en && f_csx) ? {LANES{1'b1}}
                   : xw_use_sh ? xw_sh_dec
                   : (!sm_out && x_store && !ew_mode_x) ? (f_bcast ? {LANES{1'b1}} : xt_onehot)
                   : {LANES{1'b0}};
        yl_we     <= x_store && ew_mode_x && !sm_out;
        xw_t      <= xr[6:0] + ew_rbase;
        xw_addr   <= (state == S_OUTER) ? {1'b1, acc_hi, om6_k[6:0]}
                   : sm_out ? {2'b00, q8_oc[8:2]}
                   : q8x_en ? (f_compact_x ? act_cnt[10:2] : (q8x_base + {2'b00, q8_oc[8:2]}))
                   : cp2_v  ? {f_xblk, cp2_w}
                   : ew_mode_x ? xd[10:2] : xd[10:2] + x_base;
        xw_data     <= xw_d_ev_n;
        xw_data_odd <= xw_d_od_n;
        for (xgk = 0; xgk < 4; xgk = xgk + 1) begin
            xw_data_g[xgk]     <= xw_d_ev_n;
            xw_data_odd_g[xgk] <= xw_d_od_n;
        end
        xw_we     <= (state == S_OUTER) ? 4'b1111
                   : sm_out ? (4'b0001 << q8_oc[1:0])
                   : q8x_en ? (f_compact_x ? (4'b0001 << act_cnt[1:0])
                                           : f_4x ? 4'b1111
                                           : ((f_2x ? 4'b0011 : 4'b0001) << q8_oc[1:0]))
                   : 4'b1111;
        if (state != S_XLOAD)        xskip_cnt <= x_skip;
        else if (x_take && x_skipb)  xskip_cnt <= xskip_cnt - 2'd1;
        if (state != S_XLOAD) begin
            xd        <= 11'd0;
            x_rem     <= accum;
            x_last_q  <= (accum <= 12'd4);
            xr        <= 8'd0;
            x_all_q   <= (rows == 8'd0);
            xt_onehot <= {{(LANES-1){1'b0}}, 1'b1};
        end else if (x_store) begin
            if (x_last) begin
                xd        <= 11'd0;
                x_rem     <= accum;
                x_last_q  <= (accum <= 12'd4);
                xr        <= xr + 8'd1;
                x_all_q   <= (xr + 8'd1 == rows);
                xt_onehot <= {xt_onehot[LANES-2:0], 1'b0};
            end else begin
                xd       <= xd + 11'd4;
                x_rem    <= x_rem - 12'd4;
                x_last_q <= (x_rem <= 12'd8);
            end
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_n && state == S_XLOAD &&
            (x_all_q !== (xr == rows) || x_last_q !== (x_rem <= 12'd4))) begin
            $display("npu_fc: x_all_q/x_last_q mismatch at %0t", $time);
            $fatal;
        end
    end
`endif

    // X store 中每一列的總和（權重 offset 在 lane 之外處理：
    // sum (w + w_off) * x = sum w * x + w_off * sum x）。
    // SMOUT 寫入的列在後面另外加總 (rw_acc)。
    wire signed [9:0] x_b0 = {{2{hold[7]}},  hold[7:0]};
    wire signed [9:0] x_b1 = (x_n >= 3'd2) ? {{2{hold[15]}}, hold[15:8]}  : 10'sd0;
    wire signed [9:0] x_b2 = (x_n >= 3'd3) ? {{2{hold[23]}}, hold[23:16]} : 10'sd0;
    wire signed [9:0] x_b3 = (x_n >= 3'd4) ? {{2{hold[31]}}, hold[31:24]} : 10'sd0;
    reg               xs_v, xs_first, xs_last;
    reg  [6:0]        xs_t;
    reg  signed [9:0] xs_part;
    reg  signed [18:0] xs_acc;
    wire signed [18:0] xs_next = (xs_first ? 19'sd0 : xs_acc) + {{9{xs_part[9]}}, xs_part};
    always @(posedge clk) begin
        xs_v     <= x_store && !ew_mode_x;
        xs_first <= (xd == 11'd0);
        xs_last  <= x_last;
        xs_t     <= xr[6:0];
        xs_part  <= (x_b0 + x_b1) + (x_b2 + x_b3);
        if (xs_v) xs_acc <= xs_next;
    end

    // ------------------------------------------------------------------
    // 權重串流 -> MAC lane
    // ------------------------------------------------------------------
    reg  [10:0] wd;                       // 下一個權重 byte 的 column（4 的倍數）
    reg  [11:0] w_rem;                    // 該列剩餘的權重 byte 數
    wire        w_last = (w_rem <= 12'd4);                  // 這次取完該列就結束
    wire [2:0]  w_n    = w_last ? w_rem[2:0] : 3'd4;
    // ------------------------------------------------------------------
    // rev 17/18：四路並行 Canonical Huffman 無損權重串流解碼器（32 項深請求佇列消除突發停頓）
    //   R1 -> R2：單一共享 32->96 右移器填入選中的 lane（切斷 rf_mem -> wc_buf）
    //   D1 -> D2：thermometer 長度解碼 + D2 更新 credit / req_fifo 與查表輸出
    // ------------------------------------------------------------------
    (* ram_style = "distributed" *) reg [31:0] wc_sym0 [0:63];
    (* ram_style = "distributed" *) reg [31:0] wc_sym1 [0:63];
    (* ram_style = "distributed" *) reg [31:0] wc_sym2 [0:63];
    (* ram_style = "distributed" *) reg [31:0] wc_sym3 [0:63];
    reg  [11:0] wc_first  [1:11];
    reg  [7:0]  wc_bias   [1:11];
    reg  [95:0] wc_buf    [0:3];
    reg  [6:0]  wc_cnt    [0:3];
    reg  [3:0]  wc_has11;
    reg  [6:0]  wc_credit [0:3];
    reg  [1:0]  wc_req_mem [0:31];
    reg  [4:0]  wc_req_rd, wc_req_wr;
    reg         wc_r1_v;
    reg  [1:0]  wc_r1_lane;
    reg  [31:0] wc_r1_data;
    (* max_fanout = 16 *) reg [6:0] wc_r1_sh;
    reg  [11:0] wc_d_rem;
    reg  [9:0]  wc_oc;
    reg         wc_done;
    reg         wc_d1_v;
    reg         wc_d1_more;
    reg  [7:0]  wc_d1_i0, wc_d1_i1, wc_d1_i2, wc_d1_i3;
    reg  [3:0]  wc_d1_l [0:3];
    reg  [31:0] wc_ob0, wc_ob1, wc_ob2;
    reg  [1:0]  wc_ocnt;

    wire wc_beat_fire = wc_phase && rf_valid && (wc_req_cnt != 6'd0);
    wire [1:0]  wc_ref_lane   = wc_req_mem[wc_req_rd];
    wire [3:0]  wc_len        [0:3];
    wire [7:0]  wc_sidx       [0:3];
    wire [95:0] wc_next_buf   [0:3];
    wire [6:0]  wc_cnt_next   [0:3];
    wire [6:0]  wc_cred_sub   [0:3];
    wire        wc_dec_fire   = wc_phase && !wc_done && (&wc_has11) &&
                                !wc_ocnt[1] && (wc_req_cnt <= 6'd24);
    wire        wc_d_last     = (wc_d_rem <= 12'd4);
    wire        wc_slice_last = wc_d_last && (wc_oc == outc_m1);

    // 單一共享 32->96 右移器（R2：輸入皆為已暫存 FF wc_r1_data 與低扇出 wc_r1_sh）
    wire [34:0] wc_rsh1 = wc_r1_sh[1]
                        ? (wc_r1_sh[0] ? {3'd0, wc_r1_data}       : {2'd0, wc_r1_data, 1'b0})
                        : (wc_r1_sh[0] ? {1'b0, wc_r1_data, 2'd0} : {wc_r1_data, 3'd0});
    wire [46:0] wc_rsh2 = wc_r1_sh[3]
                        ? (wc_r1_sh[2] ? {12'd0, wc_rsh1}       : {8'd0, wc_rsh1, 4'd0})
                        : (wc_r1_sh[2] ? {4'd0, wc_rsh1, 8'd0}  : {wc_rsh1, 12'd0});
    wire [95:0] wc_r1_shifted = wc_r1_sh[6] ? {64'd0, wc_rsh2[46:15]}
                              : (wc_r1_sh[5:4] == 2'd3) ? {48'd0, wc_rsh2, 1'b0}
                              : (wc_r1_sh[5:4] == 2'd2) ? {32'd0, wc_rsh2, 17'd0}
                              : (wc_r1_sh[5:4] == 2'd1) ? {16'd0, wc_rsh2, 33'd0}
                              :                           {wc_rsh2, 49'd0};

    genvar wgi;
    generate
        for (wgi = 0; wgi < 4; wgi = wgi + 1) begin : wc_ln
            wire [10:0] top11 = wc_buf[wgi][95:85];
            wire ge2  = ({1'b0, top11} >= wc_first[2]);
            wire ge3  = ({1'b0, top11} >= wc_first[3]);
            wire ge4  = ({1'b0, top11} >= wc_first[4]);
            wire ge5  = ({1'b0, top11} >= wc_first[5]);
            wire ge6  = ({1'b0, top11} >= wc_first[6]);
            wire ge7  = ({1'b0, top11} >= wc_first[7]);
            wire ge8  = ({1'b0, top11} >= wc_first[8]);
            wire ge9  = ({1'b0, top11} >= wc_first[9]);
            wire ge10 = ({1'b0, top11} >= wc_first[10]);
            wire ge11 = ({1'b0, top11} >= wc_first[11]);
            // Canonical Huffman 單調性：ge2 >= ge3 >= ... >= ge11（thermometer 編碼）
            wire kl3 = ge8;
            wire kl2 = ge4 && !ge8;
            wire kl1 = (ge2 && !ge4) || (ge6 && !ge8) || ge10;
            wire kl0 = (!ge2) || (ge3 && !ge4) || (ge5 && !ge6) ||
                       (ge7 && !ge8) || (ge9 && !ge10) || ge11;
            wire [3:0] kl = {kl3, kl2, kl1, kl0};
            wire [3:0] ulen_a = wc_dec_fire ? kl : 4'd0;
            wire [3:0] ulen_b = wc_dec_fire ? kl : 4'd0;
            wire [3:0] ulen_c = wc_dec_fire ? kl : 4'd0;
            wire [3:0] ulen_d = wc_dec_fire ? kl : 4'd0;
            wire [7:0] tsh = (kl == 4'd11) ? top11[7:0]
                           : (kl == 4'd10) ? top11[8:1]
                           : (kl == 4'd9)  ? top11[9:2]
                           : (kl == 4'd8)  ? top11[10:3]
                           : (kl == 4'd7)  ? {1'b0, top11[10:4]}
                           : (kl == 4'd6)  ? {2'd0, top11[10:5]}
                           : (kl == 4'd5)  ? {3'd0, top11[10:6]}
                           : (kl == 4'd4)  ? {4'd0, top11[10:7]}
                           : (kl == 4'd3)  ? {5'd0, top11[10:8]}
                           : (kl == 4'd2)  ? {6'd0, top11[10:9]}
                           :                 {7'd0, top11[10]};
            assign wc_len[wgi]      = kl;
            assign wc_sidx[wgi]     = tsh + wc_bias[kl];
            assign wc_cred_sub[wgi] = wc_credit[wgi] - {3'd0, wc_d1_l[wgi]};

            wire r2_hit = wc_r1_v && (wc_r1_lane == wgi[1:0]);
            wire [95:0] merged = r2_hit ? (wc_buf[wgi] | wc_r1_shifted) : wc_buf[wgi];
            wire [95:0] m_s0 = merged;
            wire [95:0] m_s1 = {merged[94:0], 1'b0};
            wire [95:0] m_s2 = {merged[93:0], 2'd0};
            wire [95:0] m_s3 = {merged[92:0], 3'd0};
            wire [95:0] sh1;
            assign sh1[23:0]  = ulen_a[1] ? (ulen_a[0] ? m_s3[23:0]  : m_s2[23:0])
                                          : (ulen_a[0] ? m_s1[23:0]  : m_s0[23:0]);
            assign sh1[47:24] = ulen_b[1] ? (ulen_b[0] ? m_s3[47:24] : m_s2[47:24])
                                          : (ulen_b[0] ? m_s1[47:24] : m_s0[47:24]);
            assign sh1[71:48] = ulen_c[1] ? (ulen_c[0] ? m_s3[71:48] : m_s2[71:48])
                                          : (ulen_c[0] ? m_s1[71:48] : m_s0[71:48]);
            assign sh1[95:72] = ulen_d[1] ? (ulen_d[0] ? m_s3[95:72] : m_s2[95:72])
                                          : (ulen_d[0] ? m_s1[95:72] : m_s0[95:72]);
            wire [95:0] h_s4 = {sh1[91:0], 4'd0};
            wire [95:0] h_s8 = {sh1[87:0], 8'd0};
            assign wc_next_buf[wgi][23:0]  = ulen_a[3] ? h_s8[23:0]  : ulen_a[2] ? h_s4[23:0]  : sh1[23:0];
            assign wc_next_buf[wgi][47:24] = ulen_b[3] ? h_s8[47:24] : ulen_b[2] ? h_s4[47:24] : sh1[47:24];
            assign wc_next_buf[wgi][71:48] = ulen_c[3] ? h_s8[71:48] : ulen_c[2] ? h_s4[71:48] : sh1[71:48];
            assign wc_next_buf[wgi][95:72] = ulen_d[3] ? h_s8[95:72] : ulen_d[2] ? h_s4[95:72] : sh1[95:72];

            assign wc_cnt_next[wgi] = wc_cnt[wgi] - {3'd0, ulen_a} + (r2_hit ? 7'd32 : 7'd0);
        end
    endgenerate

    wire [3:0] wc_need = wc_d1_more
                       ? {(wc_cred_sub[3] <= 7'd64), (wc_cred_sub[2] <= 7'd64),
                          (wc_cred_sub[1] <= 7'd64), (wc_cred_sub[0] <= 7'd64)}
                       : 4'b0000;
    wire [2:0] wc_n_push = {2'd0, wc_need[0]} + {2'd0, wc_need[1]} +
                           {2'd0, wc_need[2]} + {2'd0, wc_need[3]};
    wire [1:0] wc_p0 = wc_need[0] ? 2'd0 : wc_need[1] ? 2'd1 : wc_need[2] ? 2'd2 : 2'd3;
    wire [1:0] wc_p1 = (wc_need[0] && wc_need[1]) ? 2'd1
                     : ((wc_need[0] || wc_need[1]) && wc_need[2]) ? 2'd2 : 2'd3;
    wire [1:0] wc_p2 = (wc_need[0] && wc_need[1] && wc_need[2]) ? 2'd2 : 2'd3;
    wire [4:0] wc_wr1 = wc_req_wr + 5'd1;
    wire [4:0] wc_wr2 = wc_req_wr + 5'd2;
    wire [4:0] wc_wr3 = wc_req_wr + 5'd3;

    wire [31:0] wc_sw0 = wc_sym0[wc_d1_i0[7:2]];
    wire [31:0] wc_sw1 = wc_sym1[wc_d1_i1[7:2]];
    wire [31:0] wc_sw2 = wc_sym2[wc_d1_i2[7:2]];
    wire [31:0] wc_sw3 = wc_sym3[wc_d1_i3[7:2]];
    wire [31:0] wc_d2_word = {wc_sw3[8 * wc_d1_i3[1:0] +: 8],
                              wc_sw2[8 * wc_d1_i2[1:0] +: 8],
                              wc_sw1[8 * wc_d1_i1[1:0] +: 8],
                              wc_sw0[8 * wc_d1_i0[1:0] +: 8]};

    // 等待 requantize 的列（其總和）數：0、1，或（短暫地）2。
    // 只有在前一列的總和會在這些 byte 抵達之前離開 shadow 暫存器時，
    // 才可以取這一列的最後幾個 byte。
    reg  [1:0]  fin_cnt;
    reg         ser_near_end;             // 最多只剩六拍待序列化
    wire        fin_pending = (fin_cnt != 2'd0);
    wire        w_fin_ok = (fin_cnt == 2'd0) || (fin_cnt == 2'd1 && ser_near_end);
    wire        w_src_ok = f_wcomp ? (wc_ocnt != 2'd0) : (bcnt >= {1'b0, w_n});
    wire        w_take = (state == S_WSTREAM) && w_src_ok &&
                         !(w_last && !w_fin_ok);
    wire        wc_pop = w_take && f_wcomp;

    integer wk;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wc_req_cnt <= 6'd0;
            wc_r1_v    <= 1'b0;
            wc_done    <= 1'b0;
            wc_d1_v    <= 1'b0;
            wc_d1_more <= 1'b0;
            wc_ocnt    <= 2'd0;
        end else if (!wc_phase) begin
            wc_req_cnt <= 6'd8;
            wc_r1_v    <= 1'b0;
            wc_done    <= 1'b0;
            wc_d1_v    <= 1'b0;
            wc_d1_more <= 1'b0;
            wc_ocnt    <= 2'd0;
        end else begin
            wc_req_cnt <= wc_req_cnt + {3'd0, wc_n_push} - {5'd0, wc_beat_fire};
            wc_r1_v    <= wc_beat_fire;
            if (wc_dec_fire && wc_slice_last) wc_done <= 1'b1;
            wc_d1_v    <= wc_dec_fire;
            wc_d1_more <= wc_dec_fire && !wc_slice_last;
            wc_ocnt    <= wc_ocnt + {1'b0, wc_d1_v} - {1'b0, wc_pop};
        end
    end

    always @(posedge clk) begin
        if (!wc_phase) begin
            wc_req_rd <= 5'd0;
            wc_req_wr <= 5'd8;
            wc_d_rem  <= accum;
            wc_oc     <= 10'd0;
            wc_has11  <= 4'b0000;
            wc_r1_sh  <= 7'd0;
            for (wk = 0; wk < 4; wk = wk + 1) begin
                wc_buf[wk]       <= 96'd0;
                wc_cnt[wk]       <= 7'd0;
                wc_credit[wk]    <= 7'd64;
                wc_req_mem[wk]   <= wk[1:0];
                wc_req_mem[wk+4] <= wk[1:0];
            end
        end else begin
            if (wc_beat_fire) begin
                wc_req_rd  <= wc_req_rd + 5'd1;
                wc_r1_lane <= wc_ref_lane;
                wc_r1_data <= rf_data;
                wc_r1_sh   <= wc_cnt_next[wc_ref_lane];
            end
            if (wc_n_push >= 3'd1) wc_req_mem[wc_req_wr] <= wc_p0;
            if (wc_n_push >= 3'd2) wc_req_mem[wc_wr1]    <= wc_p1;
            if (wc_n_push >= 3'd3) wc_req_mem[wc_wr2]    <= wc_p2;
            if (wc_n_push == 3'd4) wc_req_mem[wc_wr3]    <= 2'd3;
            wc_req_wr <= wc_req_wr + {2'd0, wc_n_push};

            for (wk = 0; wk < 4; wk = wk + 1) begin
                wc_buf[wk]   <= wc_next_buf[wk];
                wc_cnt[wk]   <= wc_cnt_next[wk];
                wc_has11[wk] <= (wc_cnt_next[wk] >= 7'd11);
                if (wc_d1_more) begin
                    wc_credit[wk] <= (wc_cred_sub[wk] <= 7'd64)
                                   ? (wc_cred_sub[wk] + 7'd32) : wc_cred_sub[wk];
                end
            end

            if (wc_dec_fire) begin
                wc_d1_i0   <= wc_sidx[0];
                wc_d1_i1   <= wc_sidx[1];
                wc_d1_i2   <= wc_sidx[2];
                wc_d1_i3   <= wc_sidx[3];
                wc_d1_l[0] <= wc_len[0];
                wc_d1_l[1] <= wc_len[1];
                wc_d1_l[2] <= wc_len[2];
                wc_d1_l[3] <= wc_len[3];
                if (!wc_slice_last) begin
                    if (wc_d_last) begin
                        wc_d_rem <= accum;
                        wc_oc    <= wc_oc + 10'd1;
                    end else begin
                        wc_d_rem <= wc_d_rem - 12'd4;
                    end
                end
            end

            if (wc_d1_v && !wc_pop) begin
                if (wc_ocnt == 2'd0) wc_ob0 <= wc_d2_word;
                if (wc_ocnt == 2'd1) wc_ob1 <= wc_d2_word;
                if (wc_ocnt == 2'd2) wc_ob2 <= wc_d2_word;
            end else if (!wc_d1_v && wc_pop) begin
                wc_ob0 <= wc_ob1;
                wc_ob1 <= wc_ob2;
            end else if (wc_d1_v && wc_pop) begin
                wc_ob0 <= (wc_ocnt == 2'd1) ? wc_d2_word : wc_ob1;
                wc_ob1 <= (wc_ocnt == 2'd2) ? wc_d2_word : wc_ob2;
            end
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_n && wc_phase) begin
            if (wc_r1_v && (wc_r1_sh !== wc_cnt[wc_r1_lane] || wc_r1_sh > 7'd64)) begin
                $display("npu_fc: wc_r1_sh mismatch/overflow lane %0d (sh=%0d cnt=%0d)",
                         wc_r1_lane, wc_r1_sh, wc_cnt[wc_r1_lane]);
                $fatal;
            end
            if (wc_req_cnt > 6'd32) begin
                $display("npu_fc: wc_req_cnt overflow (%0d)", wc_req_cnt);
                $fatal;
            end
        end
    end
`endif
    // 逐元素模式的發送（在此宣告，定義在下方）
    wire       ew_mode_c = (op_mode != OP_FC);
    (* max_fanout = 32 *) reg ew_mode;
    always @(posedge clk) ew_mode <= ew_mode_c;
    // （尾段不看 SEL_A / SEL_B：rev 20 之前它前面一定是設過 SEL 的 SQDIFF，
    // 一趟完成的 LayerNorm 則沒有，暫存器裡可能還留著別的工作的 STREAM）
    wire       ew_stream_c = !sm_mode && (op_mode != OP_CSREQ) &&
                            ((op_mode == OP_LNTAIL) ? !f_ln_ysrc_c
                                    : ((ROWSUM_EN && op_mode == OP_ROWSUM) || (sel_a == SEL_STREAM) ||
                                       (sel_b == SEL_STREAM)));
    reg ew_stream;
    always @(posedge clk) ew_stream <= ew_stream_c;
    reg         e_active;
    // 表格模式：第 r 列的表要等第 r-2 列（同一張表）查完才能開始算
    reg  [7:0]  tap_rows;                // 已經查表加總完的列數
    wire [6:0]  er_q;                    // = er（宣告在後面）
    wire [8:0]  ec_q;                    // = ec
    reg  [31:0] dg_ent;                  // rmult 的讀出（SMDEG；rev 20 的 r 搜尋也用）
    // 用暫存器（95 MHz）：下一拍的列號對這一拍的 tap_rows 比較，tap_rows
    // 這一拍若剛好加一，只是晚一拍放行。
    reg         tbl_room;
    reg         ln_room;                 // rev 20：這一列的 r 已經算好（LN1P）
    wire [2:0]  ew_step = f_4x ? 3'd4 : f_2x ? 3'd2 : 3'd1;
    wire        e_take  = (state == S_EW) && e_active && tbl_room && ln_room &&
                          (!ew_stream || (bcnt >= {1'b0, ew_step}));
    assign bs_n = x_take ? x_n : (w_take && !f_wcomp) ? w_n
                : (e_take && ew_stream) ? ew_step : 3'd0;

    // p0：已取 byte；p1：X store 輸出有效，權重加上 offset；
    // p2..p5：lane (npu_mac_pair) 運算中；p6_cap：其總和已確定
    reg        p0_v, p0_first, p0_last;
    reg [2:0]  p0_n;
    // p0_n >= 2, 3, 4（先比好再複製，110 MHz）
    (* max_fanout = 16 *) reg p0_ge2, p0_ge3, p0_ge4;
    // 外積模式（靜態旗標；此模式下只有 S_OUTER 會用到 p1_r*）：選 p1_r* 的來源
    (* max_fanout = 16 *) reg f_outer_w;
    always @(posedge clk) f_outer_w <= f_outer;
    // p1_r* 被複製到各 lane 附近，p0_w* 也要複製，否則一份 p0_w 要繞到全晶片（85 MHz）
    (* max_fanout = 4 *) reg [7:0] p0_w0, p0_w1, p0_w2, p0_w3;
    (* max_fanout = 32 *) reg [8:0] p0_d;          // 四個 column 組成的 word
    (* max_fanout = 32 *) reg       p1_x_en;       // 控制各 lane MAC 的 x 暫存器鎖存
    // 複本的 D 改由一個暫存器直接給（原本共用一顆 LUT 的輸出，105 MHz 時那條線
    // 繞 9 ns）。x 的鎖存因此晚一拍：外積模式下是 O_MAC 的第一拍而不是 O_XLAT2，
    // 此時 X store 的讀出還是同一個 word（p0_d 要到 om4_v 才換），第一個乘積
    // 也還要三拍才用到 x；其他模式 x_en 恆為 1。
    reg                             x_en_m;
    reg        p1_v, p1_first, p1_last;
    // 給 lane 的權重，該列沒有 byte 的位置為 0
    (* max_fanout = 32 *) reg signed [7:0] p1_r0;
    (* max_fanout = 32 *) reg signed [7:0] p1_r1;
    (* max_fanout = 32 *) reg signed [7:0] p1_r2;
    (* max_fanout = 32 *) reg signed [7:0] p1_r3;
    reg [2:0]  p1_n;
    reg        p2_v, p2_first, p2_last;
    reg        p3_v, p3_first, p3_last;
    reg        p4_v, p4_first, p4_last;
    reg        p5_v, p5_first, p5_last;
    reg signed [10:0] p2_ws, p3_ws, p4_ws, p5_ws;  // 四個權重的和
    reg signed [12:0] p2_wo;              // W_OFF 乘以權重個數
    reg signed [10:0] p3_wr, p4_wr, p5_wr; // 四個權重的和，不含 W_OFF
    (* max_fanout = 28 *) reg p6_cap;     // lane 的總和已確定（一列）；專推 125x28 個 shadow CE
    (* dont_touch = "true" *) reg p6_cap_ctrl; // 序列器專用副本，避免把 p6_cap 複本拉離 shadow 暫存器
    // p6_cap 的 125 份複本原本共用同一顆 LUT (p5_v && p5_last) 的輸出，複本被
    // 那條線拉住、離自己的 28 個 CE 很遠（105 MHz：0 層邏輯、繞線 8.9 ns）。
    // p3..p5 是單純的移位，所以提早兩拍算好，經兩級暫存器分送：複本的 D 是
    // 暫存器直接輸出，可以放在負載旁邊。
    reg p4_cap;
    (* max_fanout = 24 *) reg p5_cap;
    reg signed [20:0] sum_w;              // 權重的總和
    reg signed [20:0] sum_wo;             // 權重總和 + W_OFF
    wire signed [12:0] w_off_x = {{4{w_off[8]}}, w_off};

    // ------------------------------------------------------------------
    // rev 18：S_OUTER 外積權重佇列（8 組 x 4 通道 x 32 words）、AR 預取器與控制器
    // ------------------------------------------------------------------
    (* ram_style = "block" *) reg [31:0] wbuf0 [0:255];
    (* ram_style = "block" *) reg [31:0] wbuf1 [0:255];
    (* ram_style = "block" *) reg [31:0] wbuf2 [0:255];
    (* ram_style = "block" *) reg [31:0] wbuf3 [0:255];
    reg  [31:0] wb0_q, wb1_q, wb2_q, wb3_q;
    (* ram_style = "distributed" *) reg signed [20:0] w_acc_mem [0:255];
    reg  [7:0]  w_acc_raddr;
    reg  signed [20:0] w_acc_q;
    reg  signed [10:0] om4_ws, om5_ws;

    // 權重在 DDR 依 128 個輸出一塊存放：第 t 塊的通道 d 位於
    // w_ptr + t * accum * 128 + d * 128，所以相鄰的啟用通道在記憶體裡也相鄰，
    // 最多四個合併成一次讀取（rn_*）。板子的讀取延遲約 70 個 cycle，同時只能
    // 有兩個 burst 在途，一次 32 beat 蓋不住延遲（rev 23）。
    localparam OAR_IDLE = 3'd0, OAR_FILL1 = 3'd1, OAR_FILL2 = 3'd2, OAR_SCAN = 3'd3,
               OAR_ADR = 3'd4, OAR_WAIT = 3'd5;
    reg         rn_v, rn_fin;          // 有一段；是最後一段
    reg  [1:0]  rn_grps;               // 這一段跨過的 4-channel group 起點數 (0..2)
    reg  [10:0] rn_c, rn_end;          // 第一個通道；下一個可以併入的通道
    reg  [3:0]  rn_n;                  // 通道數 1..8
    reg         oar_last;              // 正在看的是最後一個啟用通道
    reg  [31:0] oar_tbase;             // 這一塊的起點
    reg  [8:0]  oar_tot_q;
    wire        tile_full = (tile_beats == 8'd32);
    reg  [2:0]  oar_st;
    reg  [10:0] act_idx_q2;       // block RAM 輸出再存一拍才進乘法（115 MHz）
    reg  [31:0] oar_addr_q;
    reg  [3:0]  ar_grp_cnt;
    reg  [3:0]  grp_rdy_cnt;
    reg  [11:0] rx_chan;
    reg  [7:0]  rx_word;
    reg  [3:0]  grp_vmask [0:7];
    wire        oar_can_merge = !rn_v || (act_idx_q2 == rn_end && !rn_n[3] && tile_full);
    assign      oar_adv       = (oar_st == OAR_FILL1) || (oar_st == OAR_FILL2) ||
                                (oar_st == OAR_SCAN && oar_can_merge);

    wire        om_v         = (state == S_OUTER) && (o_st == O_MAC) && !od_req;
    wire        om_pipe_busy = om1_v || om2_v || om3_v || om4_v || om5_v || om6_v || outer_wb_v;
    // 還會用到 X store 讀取位址 (p0_d) 的 stage；之後的 stage 不擋下一組 x
    wire        om_addr_busy = om1_v || om2_v || om3_v || om4_v || od0_v || od1_v || od2_v || od3_v;
    reg         od5_v;                // = p5_v && p5_last（p5_v 本身在 MAC 運算時一直是 1）
    always @(posedge clk) od5_v <= od4_v && (state == S_OUTER);
    wire        od_pipe_busy = od0_v || od1_v || od2_v || od3_v || od4_v || od5_v || p6_cap_ctrl;
    wire        om_xlat_go   = (state == S_OUTER) && (o_st == O_GRP_WAIT) &&
                               (grp_rdy_cnt != 4'd0) && !om_addr_busy && !od_req;
    wire        om_grp_done  = om_v && (om_k + 10'd1 == tile_oc);
    wire        od_can_iss   = !od_pipe_busy && w_fin_ok;
    wire        od_issue     = od_req;
    wire        dr_done      = dr_active && (dk == dr_tile) && !od_req && !od_pipe_busy && !ser_active;
    reg         o_last_pass;              // 存一拍；PASS_SETUP 之後第二拍起有效
    reg         o_ps_q;
    always @(posedge clk) begin
        o_last_pass <= (oc_off + tile_oc >= outc);
        o_ps_q      <= (o_st == O_PASS_SETUP);
    end
    wire        o_next_pass  = !o_last_pass &&
                               ((o_st == O_MAC_FLUSH && !om_pipe_busy && !dr_active && !o_ps_q && o_dbl) ||
                                (o_st == O_DRAIN && !dr_active));
    wire        o_all_done   = (state == S_OUTER) && (o_st == O_DRAIN) && !dr_active && o_last_pass;

    wire        oar_can_go  = (state == S_OUTER) && (oar_st == OAR_WAIT) &&
                              (r_state == R_IDLE) && !rd_go &&
                              (ar_grp_cnt + {2'd0, rn_grps} <= 4'd8);
    assign oar_rd_go = oar_can_go;
    assign oar_base  = oar_addr_q;
    assign oar_total = {11'd0, oar_tot_q};

    wire [1:0]  ar_grp_inc   = oar_rd_go ? rn_grps : 2'd0;
    wire        rx_beat      = (state == S_OUTER) && rf_valid;
    wire        rx_last_word = rx_beat && (rx_word + 8'd1 == tile_beats);
    wire        rx_grp_done  = rx_last_word &&
                               ((rx_chan[1:0] == 2'd3) || (rx_chan + 12'd1 == act_cnt));
    wire [7:0]  wbuf_wa      = {rx_chan[4:2], rx_word[4:0]};
    wire [7:0]  wbuf_ra      = {rd_grp_idx[2:0], om_k[6:2]};

    always @(posedge clk) begin
        if (rx_beat && rx_chan[1:0] == 2'd0) wbuf0[wbuf_wa] <= rf_data;
        if (rx_beat && rx_chan[1:0] == 2'd1) wbuf1[wbuf_wa] <= rf_data;
        if (rx_beat && rx_chan[1:0] == 2'd2) wbuf2[wbuf_wa] <= rf_data;
        if (rx_beat && rx_chan[1:0] == 2'd3) wbuf3[wbuf_wa] <= rf_data;
        wb0_q <= wbuf0[wbuf_ra];
        wb1_q <= wbuf1[wbuf_ra];
        wb2_q <= wbuf2[wbuf_ra];
        wb3_q <= wbuf3[wbuf_ra];

        w_acc_raddr <= od2_v ? {dr_hi, od_k_r[6:0]} : {acc_hi, om3_k[6:0]};
        if (od4_v) od_sw <= w_acc_q;
        w_acc_q     <= w_acc_mem[w_acc_raddr];
        if ((state == S_OUTER) && om5_v) begin
            w_acc_mem[{acc_hi, om5_k[6:0]}] <= (om5_first ? 21'sd0 : w_acc_q) + {{10{om5_ws[10]}}, om5_ws};
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            o_st         <= O_INIT;
            o_pass_start <= 1'b0;
            oar_st       <= OAR_IDLE;
            ar_grp_cnt   <= 4'd0;
            grp_rdy_cnt  <= 4'd0;
            om1_v <= 1'b0; om2_v <= 1'b0; om3_v <= 1'b0;
            om4_v <= 1'b0; om5_v <= 1'b0; om6_v <= 1'b0;
            od0_v <= 1'b0; od1_v <= 1'b0; od2_v <= 1'b0;
            od3_v <= 1'b0; od4_v <= 1'b0;
            od_req <= 1'b0; dr_active <= 1'b0;
        end else if (state != S_OUTER) begin
            o_st         <= O_INIT;
            o_pass_start <= 1'b0;
            oar_st       <= OAR_IDLE;
            ar_grp_cnt   <= 4'd0;
            grp_rdy_cnt  <= 4'd0;
            om1_v <= 1'b0; om2_v <= 1'b0; om3_v <= 1'b0;
            om4_v <= 1'b0; om5_v <= 1'b0; om6_v <= 1'b0;
            od0_v <= 1'b0; od1_v <= 1'b0; od2_v <= 1'b0;
            od3_v <= 1'b0; od4_v <= 1'b0;
            od_req <= 1'b0; dr_active <= 1'b0;
        end else begin
            o_pass_start <= 1'b0;
            // 輸出引擎：前一列快選完時要一個空格，讀出一個通道的 125 個累加值
            od_req <= od_req ? !od_issue
                             : (dr_active && (dk < dr_tile) && od_can_iss);
            if (od_issue) dk <= dk + 10'd1;
            if (dr_done)  dr_active <= 1'b0;
            om1_v <= om_v;
            om2_v <= om1_v;
            om3_v <= om2_v;
            om4_v <= om3_v;
            om5_v <= om4_v;
            om6_v <= om5_v;
            od0_v <= od_issue;
            od1_v <= od0_v;
            od2_v <= od1_v;
            od3_v <= od2_v;
            od4_v <= od3_v;

            if (o_pass_start) begin
                ar_grp_cnt  <= 4'd0;
                grp_rdy_cnt <= 4'd0;
            end else begin
                ar_grp_cnt  <= ar_grp_cnt  + {2'd0, ar_grp_inc}  - {3'd0, om_grp_done};
                grp_rdy_cnt <= grp_rdy_cnt + {3'd0, rx_grp_done} - {3'd0, om_grp_done};
            end

            case (oar_st)
                OAR_IDLE: if (o_pass_start && act_cnt != 12'd0) begin
                    oar_idx   <= 12'd0;
                    oar_raddr <= 12'd0;
                    rn_v      <= 1'b0;
                    oar_st    <= OAR_FILL1;
                end
                OAR_FILL1: begin
                    oar_raddr <= 12'd1;
                    oar_last  <= (act_cnt == 12'd1);
                    oar_st    <= OAR_FILL2;
                end
                OAR_FILL2: begin
                    oar_raddr <= 12'd2;
                    oar_st    <= OAR_SCAN;
                end
                // act_idx_q2 = 第 oar_idx 個啟用通道（每拍掃描一個通道）
                OAR_SCAN: if (oar_can_merge) begin
                    rn_v    <= 1'b1;
                    rn_c    <= rn_v ? rn_c : act_idx_q2;
                    rn_n    <= rn_v ? rn_n + 4'd1 : 4'd1;
                    rn_end  <= act_idx_q2 + 11'd1;
                    rn_grps <= (rn_v ? rn_grps : 2'd0) + {1'b0, (oar_idx[1:0] == 2'd0)};
                    rn_fin  <= oar_last;
                    if (!oar_last) begin
                        oar_idx   <= oar_idx + 12'd1;
                        oar_raddr <= oar_raddr + 12'd1;
                        oar_last  <= (oar_idx + 12'd2 == act_cnt);
                    end
                    oar_st  <= oar_last ? OAR_ADR : OAR_SCAN;
                end else begin
                    oar_st  <= OAR_ADR;      // 不相鄰：先送出目前這一段，act_idx_q2 原地保留給下一段
                end
                OAR_ADR:  oar_st <= OAR_WAIT;
                OAR_WAIT: if (oar_can_go) begin
                    rn_v   <= 1'b0;
                    oar_st <= rn_fin ? OAR_IDLE : OAR_SCAN;
                end
                default: oar_st <= OAR_IDLE;
            endcase

            case (o_st)
                O_INIT: begin
                    o_dbl    <= (act_cnt <= 12'd1024);
                    acc_hi   <= (act_cnt >  12'd1024);
                    oc_off   <= 10'd0;
                    o_st     <= O_PASS_SETUP;
                end
                O_PASS_SETUP: begin
                    tile_oc    <= (outc - oc_off < 10'd128) ? (outc - oc_off) : 10'd128;
                    tile_beats <= ((outc - oc_off < 10'd128) ? (outc - oc_off) : 10'd128) >> 2;
                    rd_grp_idx <= 10'd0;
                    if (act_cnt == 12'd0) begin
                        o_st <= O_MAC_FLUSH;
                    end else begin
                        o_pass_start <= 1'b1;
                        o_st         <= O_GRP_WAIT;
                    end
                end
                O_GRP_WAIT: if (om_xlat_go) begin
                    om_k         <= 10'd0;
                    om_cur_vmask <= grp_vmask[rd_grp_idx[2:0]];
                    om_first_grp <= (rd_grp_idx == 10'd0);
                    o_st         <= O_MAC;
                end
                O_MAC: if (om_v) begin
                    om_k <= om_k + 10'd1;
                    if (om_k + 10'd1 == tile_oc) begin
                        if ({rd_grp_idx, 2'b00} + 12'd4 >= act_cnt) begin
                            o_st <= O_MAC_FLUSH;
                        end else begin
                            rd_grp_idx <= rd_grp_idx + 10'd1;
                            o_st       <= O_GRP_WAIT;
                        end
                    end
                end
                // 這一批的累加值都寫回、輸出引擎也空了：交給它
                O_MAC_FLUSH: if (!om_pipe_busy && !dr_active && !o_ps_q) begin
                    dr_active <= 1'b1;
                    dr_hi     <= acc_hi;
                    dr_tile   <= tile_oc;
                    dr_off    <= oc_off;
                    dk        <= 10'd0;
                    if (o_dbl && !o_last_pass) begin
                        oc_off <= oc_off + tile_oc;
                        acc_hi <= !acc_hi;
                        o_st   <= O_PASS_SETUP;
                    end else begin
                        o_st   <= O_DRAIN;
                    end
                end
                O_DRAIN: if (!dr_active && !o_last_pass) begin
                    oc_off <= oc_off + tile_oc;
                    o_st   <= O_PASS_SETUP;
                end
            endcase
        end
    end

    always @(posedge clk) begin
        if (oar_adv) act_idx_q2 <= act_idx_q;
        oar_addr_q <= oar_tbase + {14'd0, rn_c, 7'd0};
        oar_tot_q  <= tile_full ? {rn_n, 5'd0} : {1'b0, tile_beats};
        if (o_st == O_INIT)            oar_tbase <= w_ptr;
        else if (o_next_pass)          oar_tbase <= oar_tbase + {13'd0, accum, 7'd0};
        if (o_pass_start) begin
            rx_chan <= 12'd0;
            rx_word <= 8'd0;
        end else if (rx_beat) begin
            if (rx_last_word) begin
                rx_word <= 8'd0;
                rx_chan <= rx_chan + 12'd1;
                if (rx_grp_done) begin
                    grp_vmask[rx_chan[4:2]] <= (rx_chan[1:0] == 2'd0) ? 4'b0001
                                             : (rx_chan[1:0] == 2'd1) ? 4'b0011
                                             : (rx_chan[1:0] == 2'd2) ? 4'b0111
                                             :                          4'b1111;
                end
            end else begin
                rx_word <= rx_word + 8'd1;
            end
        end
        om1_k <= om_k;   om1_vmask <= om_cur_vmask; om1_first <= om_first_grp;
        om2_k <= om1_k;  om2_first <= om1_first;
        om3_k <= om2_k;  om3_first <= om2_first;
        om4_k <= om3_k;  om4_first <= om3_first;    om4_ws <= p2_ws;
        om5_k <= om4_k;  om5_first <= om4_first;    om5_ws <= om4_ws;
        om6_k <= om5_k;
        if (od_issue) begin
            od_k_r  <= dk[8:0];
            od_oc_r <= dr_off + dk;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            p0_v <= 1'b0; p1_v <= 1'b0; p2_v <= 1'b0; p3_v <= 1'b0;
            p4_v <= 1'b0; p5_v <= 1'b0; p6_cap <= 1'b0; p6_cap_ctrl <= 1'b0;
            p4_cap <= 1'b0; p5_cap <= 1'b0;
            p1_x_en <= 1'b1;
            x_en_m  <= 1'b1;
        end else begin
            p0_v    <= w_take;
            p1_v    <= (state == S_OUTER) ? (om1_v || od0_v) : p0_v;
            p2_v    <= p1_v;
            p3_v    <= p2_v;
            p4_v    <= p3_v;
            p5_v    <= p4_v;
            p4_cap  <= p3_v && p3_last;
            p5_cap  <= p4_cap;
            p6_cap  <= p5_cap;
            p6_cap_ctrl <= p5_cap;
            x_en_m  <= (state != S_OUTER) || om_xlat_go;
            p1_x_en <= x_en_m;
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_n && (p5_cap !== (p5_v && p5_last))) begin
            $display("npu_fc: p5_cap differs from p5_v && p5_last at %0t", $time);
            $fatal;
        end
    end
`endif
    wire [31:0] w_word = f_wcomp ? wc_ob0 : hold[31:0];
    wire signed [7:0] ow0 = om1_vmask[0] ? wb0_q[8 * om1_k[1:0] +: 8] : 8'sd0;
    wire signed [7:0] ow1 = om1_vmask[1] ? wb1_q[8 * om1_k[1:0] +: 8] : 8'sd0;
    wire signed [7:0] ow2 = om1_vmask[2] ? wb2_q[8 * om1_k[1:0] +: 8] : 8'sd0;
    wire signed [7:0] ow3 = om1_vmask[3] ? wb3_q[8 * om1_k[1:0] +: 8] : 8'sd0;
    always @(posedge clk) begin
        p0_w0 <= w_word[7:0];   p0_w1 <= w_word[15:8];
        p0_w2 <= w_word[23:16]; p0_w3 <= w_word[31:24];
        p0_n  <= w_n;
        p0_ge2 <= (w_n >= 3'd2);
        p0_ge3 <= (w_n >= 3'd3);
        p0_ge4 <= (w_n >= 3'd4);
        if (state == S_OUTER) begin
            if (om_xlat_go)    p0_d <= rd_grp_idx[8:0];
            else if (om4_v)    p0_d <= {1'b1, acc_hi, om4_k[6:0]};
            else if (od3_v)    p0_d <= {1'b1, dr_hi, od_k_r[6:0]};
        end else begin
            p0_d <= wd[10:2] + x_base;
        end
        p0_first <= (wd == 11'd0);
        p0_last  <= w_last;
        p1_r0 <= f_outer_w ? (om1_v ? ow0 : 8'sd0) : p0_w0;
        p1_r1 <= f_outer_w ? (om1_v ? ow1 : 8'sd0) : (p0_ge2 ? p0_w1 : 8'sd0);
        p1_r2 <= f_outer_w ? (om1_v ? ow2 : 8'sd0) : (p0_ge3 ? p0_w2 : 8'sd0);
        p1_r3 <= f_outer_w ? (om1_v ? ow3 : 8'sd0) : (p0_ge4 ? p0_w3 : 8'sd0);
        p1_n     <= (state == S_OUTER) ? 3'd4 : p0_n;
        p1_first <= (state == S_OUTER) ? (om1_v ? om1_first : (act_cnt == 12'd0)) : p0_first;
        p1_last  <= (state == S_OUTER) ? od0_v : p0_last;
        p2_ws <= ({{3{p1_r0[7]}}, p1_r0} + {{3{p1_r1[7]}}, p1_r1}) +
                 ({{3{p1_r2[7]}}, p1_r2} + {{3{p1_r3[7]}}, p1_r3});
        p2_wo <= (p1_n == 3'd1) ? w_off_x
               : (p1_n == 3'd2) ? (w_off_x <<< 1)
               : (p1_n == 3'd3) ? (w_off_x <<< 1) + w_off_x
               :                  (w_off_x <<< 2);
        p2_first <= p1_first;  p2_last <= p1_last;
        p3_ws <= p2_ws + $signed(p2_wo[10:0]);       // 權重 + W_OFF（放得下：4 * 255）
        p3_first <= p2_first;  p3_last <= p2_last;
        p3_wr <= p2_ws;
        p4_ws <= p3_ws;   p4_first <= p3_first;  p4_last <= p3_last;  p4_wr <= p3_wr;
        p5_ws <= p4_ws;   p5_first <= p4_first;  p5_last <= p4_last;  p5_wr <= p4_wr;
        if (p5_v) begin
            sum_wo <= (p5_first ? 21'sd0 : sum_wo) + {{10{p5_ws[10]}}, p5_ws};
            sum_w  <= (p5_first ? 21'sd0 : sum_w)  + {{10{p5_wr[10]}}, p5_wr};
        end
        if (state != S_WSTREAM) begin
            wd    <= 11'd0;
            w_rem <= accum;
        end else if (w_take) begin
            wd    <= w_last ? 11'd0 : wd + 11'd4;
            w_rem <= w_last ? accum : w_rem - 12'd4;
        end
    end

    wire [31:0]        xq  [0:LANES];        // [LANES] 是虛設的配對對象
    wire signed [27:0] acc [0:LANES];
    assign xq[LANES] = 32'd0;
    // X store 一次讀出一個含四個 column 的 word。
    // 最後 LUT_PAIRS 對不使用 DSP48E1（元件上只有 240 顆）。
    localparam PAIRS     = (LANES + 1) / 2;
    localparam DSP_LANES = 2 * (PAIRS - LUT_PAIRS);
    reg         lntail_dsp_r;
    reg         f_outer_r;
    always @(posedge clk) begin
        lntail_dsp_r <= lntail_c || add4_c;
        f_outer_r    <= f_outer;
    end
    wire signed [24:0] sh_a0 [0:9], sh_a1 [0:9], sh_a2 [0:9], sh_a3 [0:9];
    wire signed [17:0] sh_b0 [0:9], sh_b1 [0:9], sh_b2 [0:9], sh_b3 [0:9];
    wire signed [42:0] sh_p0 [0:9], sh_p1 [0:9], sh_p2 [0:9], sh_p3 [0:9];
    genvar gi;
    generate
        for (gi = 0; gi < LANES; gi = gi + 1) begin : lane
            wire [31:0] xw_src = (gi[0] == 1'b1) ? xw_data_odd_g[gi / 32] : xw_data_g[gi / 32];
            npu_xram u_xram (
                .clk(clk), .en(xw_lane[gi]), .we(xw_we), .waddr(xw_addr),
                .wdata({xw_src[31:28], (outer_wb_g[gi / 4] ? acc[gi] : xw_src[27:0])}),
                .raddr(p0_d), .rdata(xq[gi]));
        end
        for (gi = 0; gi < LANES; gi = gi + 2) begin : pair
            if (gi < 20) begin : ds
                npu_mac_pair_shared u_mac (
                    .clk(clk), .x_en(p1_x_en), .xlo(xq[gi]), .xhi(xq[gi + 1]),
                    .w0(p1_r0), .w1(p1_r1), .w2(p1_r2), .w3(p1_r3),
                    .v(p1_v), .first(p1_first),
                    .use_ext_acc(f_outer_r),
                    .ext_acc_lo($signed(xq[gi][27:0])), .ext_acc_hi($signed(xq[gi + 1][27:0])),
                    .ext_mode(lntail_dsp_r),
                    .ext_a0(sh_a0[gi / 2]), .ext_a1(sh_a1[gi / 2]),
                    .ext_a2(sh_a2[gi / 2]), .ext_a3(sh_a3[gi / 2]),
                    .ext_b0(sh_b0[gi / 2]), .ext_b1(sh_b1[gi / 2]),
                    .ext_b2(sh_b2[gi / 2]), .ext_b3(sh_b3[gi / 2]),
                    .ext_p0(sh_p0[gi / 2]), .ext_p1(sh_p1[gi / 2]),
                    .ext_p2(sh_p2[gi / 2]), .ext_p3(sh_p3[gi / 2]),
                    .acc_lo(acc[gi]), .acc_hi(acc[gi + 1]));
            end else if (gi < DSP_LANES) begin : d
                npu_mac_pair u_mac (
                    .clk(clk), .x_en(p1_x_en), .xlo(xq[gi]), .xhi(xq[gi + 1]),
                    .w0(p1_r0), .w1(p1_r1), .w2(p1_r2), .w3(p1_r3),
                    .v(p1_v), .first(p1_first),
                    .use_ext_acc(f_outer_r),
                    .ext_acc_lo($signed(xq[gi][27:0])), .ext_acc_hi($signed(xq[gi + 1][27:0])),
                    .acc_lo(acc[gi]), .acc_hi(acc[gi + 1]));
            end else begin : l
                npu_mac_pair_lut u_mac (
                    .clk(clk), .x_en(p1_x_en), .xlo(xq[gi]), .xhi(xq[gi + 1]),
                    .w0(p1_r0), .w1(p1_r1), .w2(p1_r2), .w3(p1_r3),
                    .v(p1_v), .first(p1_first),
                    .use_ext_acc(f_outer_r),
                    .ext_acc_lo($signed(xq[gi][27:0])), .ext_acc_hi($signed(xq[gi + 1][27:0])),
                    .acc_lo(acc[gi]), .acc_hi(acc[gi + 1]));
            end
        end
    endgenerate

    // ------------------------------------------------------------------
    // 每列的收尾：把總和複製出來，再每個 cycle requantize 一個。
    // 複本經由兩級多工器 (s1, s2) 讀取，所以 token 被選中後三個 cycle
    // 才會進入 requantize (q0)。
    // ------------------------------------------------------------------
    wire signed [27:0] shadow_w [0:127];
    reg  [9:0]  oc_cnt;                  // 正在累加的列（輸出通道）
    reg  [9:0]  cap_oc;
    reg signed [20:0] cap_sw;            // 該列權重的總和
    reg signed [20:0] cap_swo;           // ……每個權重都加上 W_OFF
    reg signed [31:0] cap_bias;
    reg         ser_active;
    (* max_fanout = 32 *) reg [7:0] ser_t;  // 正在被選取的 token（選 16 組 sg/sg_odd，要複製）
    reg signed [29:0] off_prod;
    reg signed [31:0] lo_base;
    reg signed [31:0] row_const;         // bias + in_off * sum (w + w_off)
    reg signed [31:0] row_const_lo;      // 同上再減 128 * sum w（DSP pair 中的 lane lo）

    generate
        for (gi = 0; gi < 128; gi = gi + 1) begin : shd
            if (gi < LANES) begin : r
                reg signed [27:0] sh;
                always @(posedge clk) begin
                    if (p6_cap) sh <= acc[gi];
                end
                assign shadow_w[gi] = sh;
            end else begin : z
                assign shadow_w[gi] = 28'sd0;
            end
        end
    endgenerate

    reg signed [27:0] sg [0:15];         // 第 1 級：八選一，共十六組
    reg signed [27:0] sg_odd [0:15];     // f_fc2：奇數 token（ser_t | 1）
    reg               s1_v, s2_v;
    reg  [6:0]        s1_t, s2_t;
    reg  [9:0]        s1_oc, s2_oc;
    reg               s2_lo, s2_lo_c;
    reg               ser_4x, s1_4x, s2_4x;
    reg               q0_4x, q1_4x, q2_4x, q3_4x, q4_4x, q5_4x, q6_4x, q7_4x, q8_4x;
    reg               q8_has_3, q8_has_4;
    reg signed [27:0] s2_x;              // 第 2 級：選中的總和
    reg signed [27:0] s2_x_b;            // 第 2 級：奇數 token 的總和
    reg signed [27:0] s2_x_c, s2_x_d;    // f_fc4：第 3、4 條 token（ser_t | 8, ser_t | 9）
    // X store 的列總和，以及 W_OFF 乘以選中的那個
    (* ram_style = "distributed" *) reg [18:0] sx_mem [0:127];
    (* ram_style = "distributed" *) reg [55:0] wsx_b_mem [0:31];
    reg        [55:0] wsx_b_s1;
    reg  signed [18:0] sx1, sx1_b;
    (* use_dsp = "yes" *) reg signed [27:0] wsx2;
    (* use_dsp = "no" *)  reg signed [27:0] wsx2_b;
    reg signed [27:0] wsx2_c, wsx2_d;
    wire [4:0] wsx_ra = {ser_t[6:4], ser_t[2:1]};
    wire [4:0] wsx_wa = {s2_t[6:4],  s2_t[2:1]};
    wire       wsx_we = s2_v && f_fc4 && !s2_4x && s2_t[3];
    integer gk;
    always @(posedge clk) begin
        for (gk = 0; gk < 16; gk = gk + 1) begin
            sg[gk]     <= shadow_w[gk * 8 + {ser_t[2:1], 1'b0}];
            sg_odd[gk] <= shadow_w[gk * 8 + {ser_t[2:1], 1'b1}];
        end
        s1_t    <= ser_t[6:0];
        s1_oc   <= cap_oc;
        s1_4x   <= ser_4x;
        sx1     <= sx_mem[ser_t[6:0]];
        sx1_b   <= sx_mem[ser_t[6:0] | 7'd1];
        if (wsx_we) wsx_b_mem[wsx_wa] <= {wsx2_b, wsx2};
        wsx_b_s1 <= (wsx_we && wsx_wa == wsx_ra) ? {wsx2_b, wsx2} : wsx_b_mem[wsx_ra];
        s2_x    <= s1_t[0] ? sg_odd[s1_t[6:3]] : sg[s1_t[6:3]];
        s2_x_b  <= sg_odd[s1_t[6:3]];
        s2_x_c  <= sg[{s1_t[6:4], 1'b1}];
        s2_x_d  <= sg_odd[{s1_t[6:4], 1'b1}];
        s2_t    <= s1_t;
        s2_oc   <= s1_oc;
        s2_4x   <= s1_4x;
        s2_lo   <= !s1_t[0] && ({1'b0, s1_t} < DSP_LANES);
        s2_lo_c <= ({1'b0, s1_t[6:4], 1'b1, s1_t[2:1], 1'b0} < DSP_LANES);
        wsx2    <= sx1 * w_off;
        wsx2_b  <= sx1_b * w_off;
        {wsx2_d, wsx2_c} <= wsx_b_s1;
    end
    (* use_dsp = "no", dont_touch = "true" *) wire signed [31:0] s2_part_c =
        {{4{s2_x_c[27]}}, s2_x_c} + {{4{wsx2_c[27]}}, wsx2_c};
    (* use_dsp = "no" *) wire signed [31:0] s2_sum_c =
        s2_part_c + (s2_lo_c ? row_const_lo : row_const);
    (* use_dsp = "no", dont_touch = "true" *) wire signed [31:0] s2_part_d =
        {{4{s2_x_d[27]}}, s2_x_d} + {{4{wsx2_d[27]}}, wsx2_d};
    (* use_dsp = "no" *) wire signed [31:0] s2_sum_d = s2_part_d + row_const;

    // ------------------------------------------------------------------
    // 逐元素模式 : 為等一下elementwise運算做好元素設定
    // ------------------------------------------------------------------
    // CPU 寫入的小記憶體
    reg [31:0] rowvec [0:31];        // 每個 word 存 4 個列值
    (* ram_style = "distributed" *) reg [7:0] rowvec2_0 [0:31];
    (* ram_style = "distributed" *) reg [7:0] rowvec2_1 [0:31];
    (* ram_style = "distributed" *) reg [7:0] rowvec2_2 [0:31];
    (* ram_style = "distributed" *) reg [7:0] rowvec2_3 [0:31];
    reg [31:0] colvec [0:127];       // 每個 word 存 4 個行值
    (* ram_style = "block" *) reg [31:0] tab1 [0:255];
    (* ram_style = "block" *) reg [31:0] tab2 [0:255];
    reg        all_tied;             // rev 22，見 rowmax 的更新
    reg [31:0] rsum_ev [0:63];
    reg [31:0] rsum_od [0:63];
    reg        rsum_ev_we_q, rsum_od_we_q;    // rsum's write, one cycle late (see rsum_rd)
    reg  [5:0] rsum_ev_wa_q, rsum_od_wa_q;
    reg [31:0] rsum_ev_wd_q, rsum_od_wd_q;
    wire       rsum_we_q = rsum_ev_we_q || rsum_od_we_q;
    wire [31:0] rs_ev_val = (rsum_ev_we_q && rsum_ev_wa_q == rs_idx[6:1]) ? rsum_ev_wd_q : rsum_ev[rs_idx[6:1]];
    wire [31:0] rs_od_val = (rsum_od_we_q && rsum_od_wa_q == rs_idx[6:1]) ? rsum_od_wd_q : rsum_od[rs_idx[6:1]];
    assign rs_data = (rs_idx == 7'd127) ? {18'd0, all_tied, act_overflow, act_cnt}
                   : rs_idx[0] ? rs_od_val : rs_ev_val;
    // attention 用（偶數／奇數列再依 row[3] 拆成兩組 32 項，供 f_fc4 同拍更新四列）
    reg [31:0] postlut    [0:63];     // 256 byte，每個 word 4 個
    reg [7:0]  rowmax_ev0 [0:31], rowmax_ev1 [0:31];
    reg [7:0]  rowmax_od0 [0:31], rowmax_od1 [0:31];
    reg [6:0]  rowcnt_ev0 [0:31], rowcnt_ev1 [0:31];
    reg [6:0]  rowcnt_od0 [0:31], rowcnt_od1 [0:31];
    reg [31:0] rmult      [0:127];    // 每列的 softmax multiplier（倒數）
    reg [4:0]  rshiftm    [0:127];    // 每列的 softmax shift
    reg [7:0]  ym0_q, ym1_q, ym2_q, ym3_q;
    reg        ym_fc4_fmt, y_rd7_q, y_rd10_q;
    wire [7:0] yq0_p = y_rd7_q ? ym1_q : ym0_q;
    wire [7:0] yq1_p = y_rd7_q ? ym0_q : ym1_q;
    wire [7:0] yq2_p = y_rd7_q ? ym3_q : ym2_q;
    wire [7:0] yq3_p = y_rd7_q ? ym2_q : ym3_q;
    wire [7:0] yq0   = y_rd10_q ? yq2_p : yq0_p;
    wire [7:0] yq1   = y_rd10_q ? yq3_p : yq1_p;
    wire [7:0] yq2   = y_rd10_q ? yq0_p : yq2_p;
    wire [7:0] yq3   = y_rd10_q ? yq1_p : yq3_p;
    reg  [7:0]  y_row;                // 寫回：目前的列（表格模式的查表也用）
    reg         ya_v, yd_v;           // 寫回的讀取 pipeline：位址已設定、資料在 yq*

    // 全部共用一個寫入埠：來源是 CPU（VEC 指令），或在從記憶體載入
    // 期間來自讀取 FIFO。打一拍再寫入各表（100 MHz：切斷 beat_fire -> 全晶片 WEBWE）。
    reg  [3:0]  vl_sel_r;
    reg  [10:0] vl_idx;
    wire        vl_fire   = (state == S_VLOAD) && rf_valid;
    wire [3:0]  vl_sel_15 = (vl_idx[10:9] == 2'b00)  ? 4'd8
                          : (vl_idx[10:8] == 3'b010) ? 4'd9
                          : (vl_idx[10:8] == 3'b011) ? 4'd2
                          : (vl_idx[10:8] == 3'b100) ? 4'd3
                          : (!vl_idx[7])             ? 4'd4 : 4'd1;
    wire [3:0]  vl_sel_m  = (vl_sel_r == 4'd13) ? (vl_idx[7] ? 4'd6 : 4'd4)
                          : (vl_sel_r == 4'd14) ? (vl_idx[8] ? 4'd3 : 4'd2)
                          : (vl_sel_r == 4'd15) ? vl_sel_15
                          : vl_sel_r;
    wire        vw_we_d   = vec_we || vl_fire;
    wire [3:0]  vw_sel_d  = vl_fire ? vl_sel_m    : vec_sel;
    wire [9:0]  vw_idx_d  = vl_fire ? vl_idx[9:0] : vec_idx;
    wire [31:0] vw_data_d = vl_fire ? rf_data     : vec_data;
    reg         vw_we;
    reg  [3:0]  vw_sel;
    (* max_fanout = 64 *) reg [9:0] vw_idx;
    reg  [31:0] vw_data;
    (* dont_touch = "true" *) reg        vw_a_we,   vw_b_we,   vw_cd_we;
    (* dont_touch = "true" *) reg [3:0]  vw_a_sel,  vw_b_sel,  vw_cd_sel;
    (* dont_touch = "true" *) reg [8:0]  vw_a_idx,  vw_b_idx,  vw_cd_idx;
    (* dont_touch = "true" *) reg [31:0] vw_a_data, vw_b_data, vw_cd_data;
    wire vw_is_tbl_a  = vw_we && (vw_sel == 4'd2 || vw_sel == 4'd3 || vw_sel == 4'd8 || vw_sel == 4'd9);
    wire vw_is_tbl_bc = vw_we && (vw_sel == 4'd2 || vw_sel == 4'd3 || vw_sel == 4'd9);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            vw_we    <= 1'b0;
            vw_a_we  <= 1'b0;
            vw_b_we  <= 1'b0;
            vw_cd_we <= 1'b0;
        end else begin
            vw_we    <= vw_we_d;
            vw_a_we  <= vw_is_tbl_a;
            vw_b_we  <= vw_is_tbl_bc;
            vw_cd_we <= vw_is_tbl_bc;
        end
    end
    always @(posedge clk) begin
        vw_sel  <= vw_sel_d;
        vw_idx  <= vw_idx_d;
        vw_data <= vw_data_d;
        vw_a_sel   <= vw_sel;  vw_a_idx   <= vw_idx[8:0];  vw_a_data  <= vw_data;
        vw_b_sel   <= vw_sel;  vw_b_idx   <= vw_idx[8:0];  vw_b_data  <= vw_data;
        vw_cd_sel  <= vw_sel;  vw_cd_idx  <= vw_idx[8:0];  vw_cd_data <= vw_data;
        if (state == S_IDLE) begin
            vl_idx   <= 11'd0;
            vl_sel_r <= vl_sel;
        end else if (vl_fire) begin
            vl_idx <= vl_idx + 11'd1;
        end
    end

    always @(posedge clk) begin
        if (vw_we && vw_sel == 4'd0) rowvec[vw_idx[4:0]] <= vw_data;
        if (vw_we && vw_sel == 4'd1) colvec[vw_idx[6:0]] <= vw_data;
        if (vw_we && vw_sel == 4'd4) rmult[vw_idx[6:0]]  <= vw_data;
        if (vw_we && vw_sel == 4'd5) rshiftm[vw_idx[6:0]] <= vw_data[4:0];
        if (vw_we && vw_sel == 4'd6) postlut[vw_idx[5:0]] <= vw_data;
        if (WCOMP_EN && vw_we && vw_sel == 4'd10) begin
            if (vw_idx[9:6] == 4'd0) begin
                wc_sym0[vw_idx[5:0]] <= vw_data;
                wc_sym1[vw_idx[5:0]] <= vw_data;
                wc_sym2[vw_idx[5:0]] <= vw_data;
                wc_sym3[vw_idx[5:0]] <= vw_data;
            end else if (vw_idx[9:6] == 4'd1 && vw_idx[3:0] <= 4'd10) begin
                wc_first[vw_idx[3:0] + 4'd1] <= vw_data[11:0];
                wc_bias[vw_idx[3:0] + 4'd1]  <= vw_data[23:16];
            end
        end
    end

    // ------------------------------------------------------------------
    // LayerNorm 尾段 (OP_LNTAIL)：stage 1..4，tN = 元素被取入後 N 個 cycle
    // 才看得到的值（e0 = t0）。Stage 5 就是逐元素 pipeline 一般的 ADD
    // 路徑，從 e3 進入。
    //   t1        讀取 r, mean, g, x, b'
    //   t2, t3    (r + off) * (g + off)                     -> requant  -> s   (t11)
    //   t12, t13  (x + off) * (s + off), (mean + off) * (s + off)
    //                                                       -> requant  -> a, m (t21)
    //   t22, t23  b' - tab3[m]                              -> requant  -> d   (t31)
    // ------------------------------------------------------------------
    (* ram_style = "distributed" *) reg [31:0] colw0 [0:127];
    (* ram_style = "distributed" *) reg [31:0] colw1 [0:127];
    (* ram_style = "block" *)       reg [31:0] colw2 [0:127];
    (* ram_style = "block" *)       reg [31:0] colw3 [0:127];
    (* ram_style = "block" *) reg [31:0] tab3 [0:255];
    reg  [31:1] t_v;
    reg  [31:0] cw0_t21, cw1_t21, cw2_t21, cw3_t21;
    reg  [31:0] tab3_q;
    reg  signed [7:0]  t1_r, t1_mean, t1_g, t1_x;
    reg  signed [9:0]  t2_ma, t2_mb;
    reg  signed [19:0] t3_p;
    wire signed [7:0]  t11_s, t11_x, t11_mean;
    reg  signed [9:0]  t12_ma2, t12_mb2, t12_ma3, t12_mb3;
    reg  signed [19:0] t13_p2, t13_p3;
    wire signed [7:0]  t21_a, t21_m;
    reg         [31:0] t22_b;
    reg  signed [31:0] t23_diff;
    wire signed [7:0]  t31_a, t31_d;
    wire        [6:0]  t31_r;
    wire        [8:0]  t31_c;

    // 元素計數器
    reg        e_start;              // 來自序列器、長度一個 cycle 的脈衝
    reg [6:0]  er;
    reg [8:0]  ec;
    assign er_q = er;
    assign ec_q = ec;
    wire [7:0] er_n     = (e_take && e_row_last) ? {1'b0, er} + 8'd1 : {1'b0, er};
    wire       tbl_lt1  = ({1'b0, er} < tap_rows + 8'd1);
    wire       tbl_lt2  = ({1'b0, er} < tap_rows + 8'd2);
    wire       tbl_step = e_take && (ec == 9'd254);
    wire       tbl_room_n = !f_tbl || (tbl_step ? tbl_lt1 : tbl_lt2);
    always @(posedge clk) begin
        if (e_start || state == S_IDLE) tbl_room <= 1'b1;
        else                            tbl_room <= tbl_room_n;
    end
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_n && !(e_start || state == S_IDLE) && (state == S_EW) &&
            (tbl_room_n !== (!f_tbl || (er_n < tap_rows + 8'd2)))) begin
            $display("npu_fc: tbl_room_n mismatch at %0t", $time);
            $fatal;
        end
    end
`endif
    wire [8:0] oc_last_w  = f_tbl ? 9'd254
                          : f_4x  ? outc_m1[8:0] - 9'd3
                          : f_2x  ? outc_m1[8:0] - 9'd1 : outc_m1[8:0];  // lane 1 的最後一個 column
    reg  [8:0] oc_last;                                  // 工作期間不變（120 MHz：先存起來）
    always @(posedge clk) oc_last <= oc_last_w;
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_n && (e_take || q7_v) && (oc_last !== oc_last_w)) begin
            $display("npu_fc: oc_last changed during a job at %0t", $time);
            $fatal;
        end
    end
`endif
    wire       e_row_last = (ec == oc_last);
    wire       e_last     = e_row_last && ({1'b0, er} + 8'd1 == rows);
    reg signed [31:0] rs_acc;
    wire signed [31:0] rs_next = rs_acc + {{24{bs_data[7]}}, bs_data};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            e_active <= 1'b0;
        end else if (e_start) begin
            e_active <= 1'b1;
        end else if (e_take && e_last) begin
            e_active <= 1'b0;
        end
    end
    always @(posedge clk) begin
        if (e_start) begin
            er     <= 7'd0;
            ec     <= 9'd0;
            rs_acc <= 32'sd0;
        end else if (e_take) begin
            if (e_row_last) begin
                ec <= 9'd0;
                er <= er + 7'd1;
            end else begin
                ec <= ec + (f_4x ? 9'd4 : f_2x ? 9'd2 : 9'd1);
            end
            if (ROWSUM_EN && op_mode == OP_ROWSUM) begin
                rs_acc <= e_row_last ? 32'sd0 : rs_next;
            end
        end
    end

    // e0：取入元素       e1：讀 X store / rowvec / colvec
    // e2：選出 store byte  e3：運算元 a, b
    // e4：查表           e5：合併            e6：送去 requant 的值
    reg        e0_v, e1_v, e2_v, e3_v, e4_v, e5_v, e6_v;
    reg [6:0]  e0_r, e1_r, e2_r, e3_r, e4_r, e5_r, e6_r;
    reg [8:0]  e0_c, e1_c, e2_c, e3_c, e4_c, e5_c, e6_c;
    reg [7:0]  e0_s, e1_s, e2_s;                 // 串流 byte
    reg [7:0]  e1_rowb, e2_rowb, e1_colb, e2_colb;
    reg [7:0]  e1_colb2, e2_colb2, e1_colb3, e2_colb3, e1_colb4, e2_colb4;
    reg [7:0]  e1_s3, e2_s3, e1_s4, e2_s4;
    reg [7:0]  e3_a, e3_b;
    // softmax 兩趟：Y store byte、列最大值、「該列最後一個元素」
    reg [7:0]  e2_yb, e2_yb2, e2_yb3, e2_yb4, e2_max; // e2_yb2..4：第 2..4 條 lane 的 Y store byte
    reg [31:0] e_ylat;
    reg        e0_rl, e1_rl, e2_rl, e3_rl, e4_rl;
    reg signed [31:0] e5_tb;
    reg signed [31:0] ta_q, tb_q;
    reg signed [9:0]  e4_ma, e4_mb;
    reg signed [31:0] e5_add, e5_sub;
    reg signed [19:0] e5_mul;
    reg  [8:0]        cs_ra;                       // colsum 的讀取位址（與 e2_c 同拍）
    reg signed [17:0] cs_e3;
    reg signed [20:0] cs_e4_sum;
    (* use_dsp = "yes" *) reg signed [30:0] cs_e5_prod;
    reg signed [31:0] e6_x;

    // rev 20 (LN1P)：尾段的 x 來自延遲緩衝，不讀 Y store
    (* ram_style = "distributed" *) reg [31:0] xdly [0:255];
    reg  [31:0] xd_q;
    wire [7:0]  xs0 = f_ln1p ? xd_q[7:0]   : yq0;
    wire [7:0]  xs1 = f_ln1p ? xd_q[15:8]  : yq1;
    wire [7:0]  xs2 = f_ln1p ? xd_q[23:16] : yq2;
    wire [7:0]  xs3 = f_ln1p ? xd_q[31:24] : yq3;
    reg  [7:0]  ln_r0, ln_r1;            // 偶數列 / 奇數列的 r
    wire [31:0] rowvec_w = rowvec[e0_r[6:2]];
    wire [31:0] colvec_w = colvec[e0_c[8:2]];
    wire [7:0]  sel_a_byte = (sel_a == SEL_STREAM) ? e2_s
                           : (sel_a == SEL_STORE)  ? e2_yb
                           : (sel_a == SEL_ROW)    ? e2_rowb : e2_colb;
    wire [7:0]  sel_b_byte = (sel_b == SEL_STREAM) ? e2_s
                           : (sel_b == SEL_STORE)  ? e2_yb
                           : (sel_b == SEL_ROW)    ? e2_rowb : e2_colb;
    wire signed [17:0] sq_in  = e5_sub[17:0];    // |tab1 - tab2| < 2^17
    wire signed [35:0] sq_out = SQD_EN ? (sq_in * sq_in) : 36'sd0;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            e0_v <= 1'b0; e1_v <= 1'b0; e2_v <= 1'b0; e3_v <= 1'b0;
            e4_v <= 1'b0; e5_v <= 1'b0; e6_v <= 1'b0;
        end else begin
            e0_v <= e_take && !(ROWSUM_EN && op_mode == OP_ROWSUM);
            e1_v <= e0_v; e2_v <= e1_v;
            e3_v <= lntail ? t_v[31] : e2_v;     // 尾段從 stage 3 加入
            e4_v <= e3_v; e5_v <= e4_v; e6_v <= e5_v;
        end
    end
    always @(posedge clk) begin
        e0_r <= er + ew_rbase;  e0_c <= ec;  e0_s <= bs_data;
        e0_rl <= e_row_last;

        e1_r <= e0_r;  e1_c <= e0_c;  e1_s <= e0_s;  e1_rl <= e0_rl;
        e1_rowb  <= rowvec_w[8 * e0_r[1:0] +: 8];
        e1_colb  <= colvec_w[8 * e0_c[1:0] +: 8];
        e1_colb2 <= colvec_w[8 * {e0_c[1], 1'b1} +: 8];
        e1_colb3 <= colvec_w[23:16];
        e1_colb4 <= colvec_w[31:24];

        e2_r <= e1_r;  e2_c <= e1_c;  e2_s <= e1_s;
        e2_rowb  <= e1_rowb;   e2_colb  <= e1_colb;
        e2_colb2 <= e1_colb2;  e2_colb3 <= e1_colb3;  e2_colb4 <= e1_colb4;
        e2_rl <= e1_rl;
        // Y store 只在一個 word 的第一個 column 時讀取（於 e0）；
        // 其餘三個 column 使用這裡保存的 word，讓中間的空檔把讀取埠
        // 留給寫回使用 (FLAGS.wb_overlap)。
        if (e1_v && e1_c[1:0] == 2'd0) e_ylat <= {xs3, xs2, xs1, xs0};
        // 表格模式：「元素」就是 0..255 這些值本身（column 計數器當作值）
        e2_yb <= f_tbl ? e1_c[7:0]
               : (e1_c[1:0] == 2'd0) ? xs0 : (e1_c[1:0] == 2'd1) ? e_ylat[15:8]
               : (e1_c[1:0] == 2'd2) ? e_ylat[23:16] : e_ylat[31:24];
        e2_yb2 <= f_tbl ? (e1_c[7:0] | 8'd1)
                : (e1_c[1:0] == 2'd0) ? xs1 : e_ylat[31:24];   // column 為偶數
        e2_yb3 <= xs2;
        e2_yb4 <= xs3;
        e2_max <= SM_EN ? (e1_r[3] ? (e1_r[0] ? rowmax_od1[{e1_r[6:4], e1_r[2:1]}] : rowmax_ev1[{e1_r[6:4], e1_r[2:1]}])
                                   : (e1_r[0] ? rowmax_od0[{e1_r[6:4], e1_r[2:1]}] : rowmax_ev0[{e1_r[6:4], e1_r[2:1]}]))
                        : 8'd0;

        e3_r <= lntail ? t31_r : e2_r;
        e3_c <= lntail ? t31_c : e2_c;
        e3_rl <= e2_rl;
        cs_ra <= e1_c | cs_base;
        // softmax：兩張表都以 (列最大值 - 值) 為索引，0..255
        // LayerNorm 尾段：最後一個 stage（ADD）的運算元
        e3_a <= sm_mode ? (e2_max - e2_yb) : lntail ? t31_a
              : f_resadd ? q8_y : sel_a_byte;
        e3_b <= sm_mode ? (e2_max - e2_yb) : lntail ? t31_d
              : f_resadd ? ra_res : sel_b_byte;

        if (vw_a_we && vw_a_sel == 4'd2) tab1[vw_a_idx[7:0]] <= vw_a_data;
        if (vw_a_we && vw_a_sel == 4'd3) tab2[vw_a_idx[7:0]] <= vw_a_data;
        ta_q  <= tab1[e3_a];
        tb_q  <= tab2[e3_b];
        e4_ma <= MUL_EN ? ({{2{e3_a[7]}}, e3_a} + {mul_off1[8], mul_off1}) : 10'sd0;
        e4_mb <= MUL_EN ? ({{2{e3_b[7]}}, e3_b} + {mul_off2[8], mul_off2}) : 10'sd0;
        cs_e4_sum <= {{3{cs_e3[17]}}, cs_e3} + {cs_vterm[19], cs_vterm};
        e4_r  <= e3_r;  e4_c <= e3_c;  e4_rl <= e3_rl;

        e5_add <= ta_q + tb_q;
        e5_sub <= (SUB_EN || SQD_EN) ? (ta_q - tb_q) : 32'sd0;
        e5_mul <= MUL_EN ? (e4_ma * e4_mb) : 20'sd0;
        cs_e5_prod <= cs_e4_sum * cs_pterm;
        e5_r   <= e4_r;  e5_c <= e4_c;
        e5_tb  <= tb_q;

        e6_x <= (op_mode == OP_CSREQ)  ? {cs_e5_prod[30], cs_e5_prod}
              : (SM_EN && op_mode == OP_SMOUT) ? e5_tb
              : (!MUL_EN || op_mode == OP_ADD || lntail) ? e5_add
              : (SUB_EN && op_mode == OP_SUB) ? e5_sub
              : (SQD_EN && op_mode == OP_SQDIFF) ? sq_out[31:0]
              : {{12{e5_mul[19]}}, e5_mul};
        e6_r <= e5_r;  e6_c <= e5_c;
    end
    // LayerNorm 尾段，stage 1..4（宣告在上方）
    wire [31:0] rowvec_t  = rowvec[e0_r[6:2]];
    wire [31:0] rowvec2_t = {rowvec2_3[e0_r[6:2]], rowvec2_2[e0_r[6:2]], rowvec2_1[e0_r[6:2]], rowvec2_0[e0_r[6:2]]};
    wire [31:0] colvec_t  = colvec[e0_c[8:2]];
    wire signed [8:0] l1_offa = l1_offs[8:0],  l1_offb = l1_offs[17:9];
    wire signed [8:0] l2_offa = l2_offs[8:0],  l2_offb = l2_offs[17:9];
    wire signed [8:0] l3_offa = l3_offs[8:0],  l3_offb = l3_offs[17:9];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) t_v <= 31'd0;
        else        t_v <= {t_v[30:1], e0_v && lntail};
    end
    // u_drc 拆成 20 + 1 + 10 級（總延遲仍為 31），讓 colw 在 t20 才讀
    wire [15:0] t20_rc;
    reg  [15:0] t21_rc;
    always @(posedge clk) t21_rc <= t20_rc;
    wire [8:0] t20_c    = t20_rc[8:0];
    wire [1:0] t21_c_lo = t21_rc[1:0];
    always @(posedge clk) begin
        if (vw_a_we && vw_a_sel == 4'd8) begin
            if (vw_a_idx[1:0] == 2'd0) colw0[vw_a_idx[8:2]] <= vw_a_data;
            if (vw_a_idx[1:0] == 2'd1) colw1[vw_a_idx[8:2]] <= vw_a_data;
            if (vw_a_idx[1:0] == 2'd2) colw2[vw_a_idx[8:2]] <= vw_a_data;
            if (vw_a_idx[1:0] == 2'd3) colw3[vw_a_idx[8:2]] <= vw_a_data;
        end
        if (vw_a_we && vw_a_sel == 4'd9) tab3[vw_a_idx[7:0]] <= vw_a_data;
        cw0_t21 <= colw0[t20_c[8:2]];
        cw1_t21 <= colw1[t20_c[8:2]];
        cw2_t21 <= colw2[t20_c[8:2]];
        cw3_t21 <= colw3[t20_c[8:2]];
        t22_b   <= (t21_c_lo == 2'd0) ? cw0_t21 : (t21_c_lo == 2'd1) ? cw1_t21
                 : (t21_c_lo == 2'd2) ? cw2_t21 : cw3_t21;
        tab3_q  <= tab3[lntail ? t21_m : f_ew_gather ? eg_row : mn_idx];

        t1_r    <= f_ln1p ? (e0_r[0] ? ln_r1 : ln_r0) : rowvec_t[8 * e0_r[1:0] +: 8];
        t1_mean <= rowvec2_t[8 * e0_r[1:0] +: 8];
        t1_g    <= colvec_t[8 * e0_c[1:0] +: 8];
        t1_x    <= e0_s;
        t2_ma   <= {{2{t1_r[7]}}, t1_r} + {l1_offa[8], l1_offa};
        t2_mb   <= {{2{t1_g[7]}}, t1_g} + {l1_offb[8], l1_offb};
        t3_p    <= t2_ma * t2_mb;

        t12_ma2 <= {{2{t11_x[7]}}, t11_x}       + {l2_offa[8], l2_offa};
        t12_mb2 <= {{2{t11_s[7]}}, t11_s}       + {l2_offb[8], l2_offb};
        t12_ma3 <= {{2{t11_mean[7]}}, t11_mean} + {l3_offa[8], l3_offa};
        t12_mb3 <= {{2{t11_s[7]}}, t11_s}       + {l3_offb[8], l3_offb};
        t13_p2  <= t12_ma2 * t12_mb2;
        t13_p3  <= t12_ma3 * t12_mb3;

        t23_diff <= $signed(t22_b) - $signed(tab3_q);
    end

    // Pair 7: u_rq1 + u_rq2；Pair 8 (前半): u_rq3（借用閒置 MAC DSP）
    npu_requant_narrow_ext u_rq1 (
        .clk(clk), .x(t3_p), .mult(l1_mult),
        .rshift(l1_misc[4:0]), .rd_mask(l1_mask), .out_off(l1_misc[13:5]),
        .act_min(l1_misc[21:14]), .act_max(l1_misc[29:22]),
        .dsp_a0(sh_a0[7]), .dsp_a1(sh_a1[7]), .dsp_b0(sh_b0[7]), .dsp_b1(sh_b1[7]),
        .dsp_p0(sh_p0[7]), .dsp_p1(sh_p1[7]), .y(t11_s));
    npu_requant_narrow_ext u_rq2 (
        .clk(clk), .x(t13_p2), .mult(l2_mult),
        .rshift(l2_misc[4:0]), .rd_mask(l2_mask), .out_off(l2_misc[13:5]),
        .act_min(l2_misc[21:14]), .act_max(l2_misc[29:22]),
        .dsp_a0(sh_a2[7]), .dsp_a1(sh_a3[7]), .dsp_b0(sh_b2[7]), .dsp_b1(sh_b3[7]),
        .dsp_p0(sh_p2[7]), .dsp_p1(sh_p3[7]), .y(t21_a));
    npu_requant_narrow_ext u_rq3 (
        .clk(clk), .x(t13_p3), .mult(l3_mult),
        .rshift(l3_misc[4:0]), .rd_mask(l3_mask), .out_off(l3_misc[13:5]),
        .act_min(l3_misc[21:14]), .act_max(l3_misc[29:22]),
        .dsp_a0(sh_a0[8]), .dsp_a1(sh_a1[8]), .dsp_b0(sh_b0[8]), .dsp_b1(sh_b1[8]),
        .dsp_p0(sh_p0[8]), .dsp_p1(sh_p1[8]), .y(t21_m));
    // ------------------------------------------------------------------
    // Lane 2（f_2x）：每個 cycle 的第二個元素（同一列的下一個 column）。
    //   LNTAIL  stage 1..4 各複製一份（r、mean 每列一個，兩條 lane 共用；
    //           g 與 lane 1 在同一個 colvec word 裡），表格用複本
    //   SQDIFF  e3 起與 lane 1 相同：tab1/tab2（複本）、相減、平方
    // 最後的 requantize (u_rq5) 用主 pipeline 的參數，stage 數相同，
    // 所以 q8_y2 與 q8_y 同時備妥（column q8_oc + 1）。
    // ------------------------------------------------------------------
    (* ram_style = "block" *) reg [31:0] tab3b [0:255];
    (* ram_style = "block" *) reg [31:0] tab1b [0:255];
    (* ram_style = "block" *) reg [31:0] tab2b [0:255];
    reg  [31:0] tab3_q2;
    reg  signed [7:0]  t1_g2, t1_x2;
    reg  signed [9:0]  t2_mb2, t12_ma2b, t12_mb2b, t12_mb3b;
    (* use_dsp = "no" *) reg signed [19:0] t3_p2, t13_p2b, t13_p3b;   // DSP 留給 requantize
    wire signed [7:0]  t11_s2, t11_x2, t21_a2, t21_m2, t31_a2, t31_d2;
    reg         [31:0] t22_b2;
    reg  signed [31:0] t23_diff2;
    reg  [7:0]  e0_s2, e1_s2, e2_s2, e3_a2, e3_b2;
    reg  signed [31:0] ta2_q, tb2_q, e5_add2, e5_sub2, e6_x2;
    wire signed [7:0]  y2_q7;
    wire signed [17:0] sq2_in  = e5_sub2[17:0];
    wire signed [35:0] sq2_out = SQD_EN ? (sq2_in * sq2_in) : 36'sd0;
    wire [7:0]  sel_a_byte2 = (sel_a == SEL_STREAM) ? e2_s2
                            : (sel_a == SEL_STORE)  ? e2_yb2
                            : (SQD_EN && sel_a == SEL_ROW) ? e2_rowb : e2_colb2;
    wire [7:0]  sel_b_byte2 = (sel_b == SEL_STREAM) ? e2_s2
                            : (sel_b == SEL_STORE)  ? e2_yb2
                            : (SQD_EN && sel_b == SEL_ROW) ? e2_rowb : e2_colb2;
    wire [31:0] post_word2 = postlut[y2_q7[7:2]];
    wire [7:0]  post_byte2 = post_word2[8 * y2_q7[1:0] +: 8];
    (* use_dsp = "no", dont_touch = "true" *) wire signed [31:0] s2_part_b =
        {{4{s2_x_b[27]}}, s2_x_b} + {{4{wsx2_b[27]}}, wsx2_b};
    (* use_dsp = "no" *) wire signed [31:0] s2_sum_b = s2_part_b + row_const;
    always @(posedge clk) begin
        if (vw_b_we && vw_b_sel == 4'd9) tab3b[vw_b_idx[7:0]] <= vw_b_data;
        if (vw_b_we && vw_b_sel == 4'd2) tab1b[vw_b_idx[7:0]] <= vw_b_data;
        if (vw_b_we && vw_b_sel == 4'd3) tab2b[vw_b_idx[7:0]] <= vw_b_data;
        // 尾段 stage 1..4（與 lane 1 同一個 cycle）
        t22_b2   <= t21_c_lo[1] ? cw3_t21 : cw1_t21;
        t1_g2    <= colvec_t[8 * {e0_c[1], 1'b1} +: 8];
        t1_x2    <= e0_s2;
        t2_mb2   <= {{2{t1_g2[7]}}, t1_g2} + {l1_offb[8], l1_offb};
        t3_p2    <= t2_ma * t2_mb2;
        t12_ma2b <= {{2{t11_x2[7]}}, t11_x2} + {l2_offa[8], l2_offa};
        t12_mb2b <= {{2{t11_s2[7]}}, t11_s2} + {l2_offb[8], l2_offb};
        t12_mb3b <= {{2{t11_s2[7]}}, t11_s2} + {l3_offb[8], l3_offb};
        t13_p2b  <= t12_ma2b * t12_mb2b;
        t13_p3b  <= t12_ma3 * t12_mb3b;
        tab3_q2  <= tab3b[t21_m2];
        t23_diff2 <= $signed(t22_b2) - $signed(tab3_q2);
        // e0..e6
        e0_s2 <= hold[15:8];                         // 與 e0_s 同時取的第二個 byte
        e1_s2 <= e0_s2;
        e2_s2 <= e1_s2;
        e3_a2 <= lntail ? t31_a2 : f_resadd ? q8_y2 : sel_a_byte2;
        e3_b2 <= lntail ? t31_d2 : f_resadd ? ra_res2 : sel_b_byte2;
        ta2_q <= tab1b[e3_a2];
        tb2_q <= tab2b[e3_b2];
        e5_add2 <= ta2_q + tb2_q;
        e5_sub2 <= SQD_EN ? (ta2_q - tb2_q) : 32'sd0;
        e6_x2 <= (!SQD_EN || lntail || op_mode == OP_ADD) ? e5_add2 : sq2_out[31:0];
        q8_y2 <= (f_postlut && !ew_mode) ? post_byte2 : y2_q7;   // u_rq5 輸出在 q7，再存一拍對齊 q8
    end
    // Pair 8 (後半): u_rq1b；Pair 9: u_rq2b + u_rq3b（借用閒置 MAC DSP）
    npu_requant_narrow_ext u_rq1b (
        .clk(clk), .x(t3_p2), .mult(l1_mult),
        .rshift(l1_misc[4:0]), .rd_mask(l1_mask), .out_off(l1_misc[13:5]),
        .act_min(l1_misc[21:14]), .act_max(l1_misc[29:22]),
        .dsp_a0(sh_a2[8]), .dsp_a1(sh_a3[8]), .dsp_b0(sh_b2[8]), .dsp_b1(sh_b3[8]),
        .dsp_p0(sh_p2[8]), .dsp_p1(sh_p3[8]), .y(t11_s2));
    npu_requant_narrow_ext u_rq2b (
        .clk(clk), .x(t13_p2b), .mult(l2_mult),
        .rshift(l2_misc[4:0]), .rd_mask(l2_mask), .out_off(l2_misc[13:5]),
        .act_min(l2_misc[21:14]), .act_max(l2_misc[29:22]),
        .dsp_a0(sh_a0[9]), .dsp_a1(sh_a1[9]), .dsp_b0(sh_b0[9]), .dsp_b1(sh_b1[9]),
        .dsp_p0(sh_p0[9]), .dsp_p1(sh_p1[9]), .y(t21_a2));
    npu_requant_narrow_ext u_rq3b (
        .clk(clk), .x(t13_p3b), .mult(l3_mult),
        .rshift(l3_misc[4:0]), .rd_mask(l3_mask), .out_off(l3_misc[13:5]),
        .act_min(l3_misc[21:14]), .act_max(l3_misc[29:22]),
        .dsp_a0(sh_a2[9]), .dsp_a1(sh_a3[9]), .dsp_b0(sh_b2[9]), .dsp_b1(sh_b3[9]),
        .dsp_p0(sh_p2[9]), .dsp_p1(sh_p3[9]), .y(t21_m2));
    npu_requant u_rq4b (
        .clk(clk), .x(f_fc4_rq ? s2_sum_d : (f_resadd ? e5_add2 : t23_diff2)),
        .mult(rq4_mult), .rshift(rq4_rshift), .rd_mask(rq4_mask),
        .out_off(rq4_off), .act_min(rq4_min), .act_max(rq4_max), .y(t31_d2));
    npu_requant u_rq5 (
        .clk(clk), .x(ew_mode ? e6_x2 : s2_sum_b), .mult(out_mult),
        .rshift(out_rshift), .rd_mask(out_mask), .out_off(out_off),
        .act_min(act_min), .act_max(act_max), .y(y2_q7));
    reg  signed [7:0]  t2_x_s, t2_x2_s;
    always @(posedge clk) begin
        t2_x_s  <= t1_x;
        t2_x2_s <= t1_x2;
    end
    wire signed [7:0]  t2_x_in  = f_ln_ysrc ? $signed(e2_yb)  : t2_x_s;
    wire signed [7:0]  t2_x2_in = f_ln_ysrc ? $signed(e2_yb2) : t2_x2_s;

    npu_delay #(.W(8),  .N(9))  u_dx2 (.clk(clk), .d(t2_x2_in), .q(t11_x2));
    npu_delay #(.W(8),  .N(10)) u_da2 (.clk(clk), .d(t21_a2),  .q(t31_a2));

    // ------------------------------------------------------------------
    // Lanes 3 & 4（f_4x）：OP_LNTAIL 每拍第 3、4 個元素（column +2, +3），
    // 分時借用 pair 0..6 的 28 顆閒置 MAC DSP48E1 完成全部 10 組 requantize。
    // ------------------------------------------------------------------
    (* ram_style = "block" *) reg [31:0] tab3c [0:255];
    (* ram_style = "block" *) reg [31:0] tab1c [0:255];
    (* ram_style = "block" *) reg [31:0] tab2c [0:255];
    (* ram_style = "block" *) reg [31:0] tab3d [0:255];
    (* ram_style = "block" *) reg [31:0] tab1d [0:255];
    (* ram_style = "block" *) reg [31:0] tab2d [0:255];
    reg  [31:0] tab3_q3, tab3_q4;
    reg  signed [7:0]  e0_s3, e0_s4, t1_g3, t1_g4, t1_x3, t1_x4, t2_x3_s, t2_x4_s;
    reg  signed [9:0]  t2_mb3, t2_mb4;
    reg  signed [9:0]  t12_ma2c, t12_mb2c, t12_mb3c;
    reg  signed [9:0]  t12_ma2d, t12_mb2d, t12_mb3d;
    (* use_dsp = "no" *) reg signed [19:0] t3_p3, t13_p2c, t13_p3c;
    (* use_dsp = "no" *) reg signed [19:0] t3_p4, t13_p2d, t13_p3d;
    wire signed [7:0]  t11_s3, t11_x3, t21_a3, t21_m3, t31_a3, t31_d3;
    wire signed [7:0]  t11_s4, t11_x4, t21_a4, t21_m4, t31_a4, t31_d4;
    reg         [31:0] t22_b3, t22_b4;
    reg  signed [31:0] t23_diff3, t23_diff4;
    reg         [7:0]  e3_a3, e3_b3, e3_a4, e3_b4;
    reg  signed [31:0] ta3_q, tb3_q, e5_add3, e6_x3;
    reg  signed [31:0] ta4_q, tb4_q, e5_add4, e6_x4;
    wire signed [7:0]  y3_q7, y4_q7;
    wire signed [7:0]  t2_x3_in = f_ln_ysrc ? $signed(e2_yb3) : t2_x3_s;
    wire signed [7:0]  t2_x4_in = f_ln_ysrc ? $signed(e2_yb4) : t2_x4_s;

    wire [7:0]  sel_a_byte3 = (sel_a == SEL_STREAM) ? e2_s3
                            : (sel_a == SEL_STORE)  ? e2_yb3 : e2_colb3;
    wire [7:0]  sel_b_byte3 = (sel_b == SEL_STREAM) ? e2_s3
                            : (sel_b == SEL_STORE)  ? e2_yb3 : e2_colb3;
    wire [7:0]  sel_a_byte4 = (sel_a == SEL_STREAM) ? e2_s4
                            : (sel_a == SEL_STORE)  ? e2_yb4 : e2_colb4;
    wire [7:0]  sel_b_byte4 = (sel_b == SEL_STREAM) ? e2_s4
                            : (sel_b == SEL_STORE)  ? e2_yb4 : e2_colb4;

    always @(posedge clk) begin
        if (vw_cd_we && vw_cd_sel == 4'd9) begin
            tab3c[vw_cd_idx[7:0]] <= vw_cd_data;
            tab3d[vw_cd_idx[7:0]] <= vw_cd_data;
        end
        if (vw_cd_we && vw_cd_sel == 4'd2) begin
            tab1c[vw_cd_idx[7:0]] <= vw_cd_data;
            tab1d[vw_cd_idx[7:0]] <= vw_cd_data;
        end
        if (vw_cd_we && vw_cd_sel == 4'd3) begin
            tab2c[vw_cd_idx[7:0]] <= vw_cd_data;
            tab2d[vw_cd_idx[7:0]] <= vw_cd_data;
        end
        e0_s3    <= hold[23:16];
        e0_s4    <= hold[31:24];
        e1_s3    <= e0_s3;
        e2_s3    <= e1_s3;
        e1_s4    <= e0_s4;
        e2_s4    <= e1_s4;
        t22_b3   <= cw2_t21;
        t22_b4   <= cw3_t21;
        t1_g3    <= colvec_t[23:16];
        t1_g4    <= colvec_t[31:24];
        t1_x3    <= e0_s3;
        t1_x4    <= e0_s4;
        t2_x3_s  <= t1_x3;
        t2_x4_s  <= t1_x4;
        t2_mb3   <= {{2{t1_g3[7]}}, t1_g3} + {l1_offb[8], l1_offb};
        t2_mb4   <= {{2{t1_g4[7]}}, t1_g4} + {l1_offb[8], l1_offb};
        t3_p3    <= t2_ma * t2_mb3;
        t3_p4    <= t2_ma * t2_mb4;

        t12_ma2c <= {{2{t11_x3[7]}}, t11_x3} + {l2_offa[8], l2_offa};
        t12_mb2c <= {{2{t11_s3[7]}}, t11_s3} + {l2_offb[8], l2_offb};
        t12_mb3c <= {{2{t11_s3[7]}}, t11_s3} + {l3_offb[8], l3_offb};
        t13_p2c  <= t12_ma2c * t12_mb2c;
        t13_p3c  <= t12_ma3  * t12_mb3c;

        t12_ma2d <= {{2{t11_x4[7]}}, t11_x4} + {l2_offa[8], l2_offa};
        t12_mb2d <= {{2{t11_s4[7]}}, t11_s4} + {l2_offb[8], l2_offb};
        t12_mb3d <= {{2{t11_s4[7]}}, t11_s4} + {l3_offb[8], l3_offb};
        t13_p2d  <= t12_ma2d * t12_mb2d;
        t13_p3d  <= t12_ma3  * t12_mb3d;

        tab3_q3   <= tab3c[t21_m3];
        tab3_q4   <= tab3d[t21_m4];
        t23_diff3 <= $signed(t22_b3) - $signed(tab3_q3);
        t23_diff4 <= $signed(t22_b4) - $signed(tab3_q4);

        e3_a3   <= lntail ? t31_a3 : sel_a_byte3;
        e3_b3   <= lntail ? t31_d3 : sel_b_byte3;
        e3_a4   <= lntail ? t31_a4 : sel_a_byte4;
        e3_b4   <= lntail ? t31_d4 : sel_b_byte4;
        ta3_q   <= tab1c[e3_a3];
        tb3_q   <= tab2c[e3_b3];
        ta4_q   <= tab1d[e3_a4];
        tb4_q   <= tab2d[e3_b4];
        e5_add3 <= ta3_q + tb3_q;
        e5_add4 <= ta4_q + tb4_q;
        e6_x3   <= e5_add3;
        e6_x4   <= e5_add4;
        q8_y3   <= y3_q7;
        q8_y4   <= y4_q7;
    end

    // Pair 0: u_rq1c + u_rq2c
    npu_requant_narrow_ext u_rq1c (
        .clk(clk), .x(t3_p3), .mult(l1_mult),
        .rshift(l1_misc[4:0]), .rd_mask(l1_mask), .out_off(l1_misc[13:5]),
        .act_min(l1_misc[21:14]), .act_max(l1_misc[29:22]),
        .dsp_a0(sh_a0[0]), .dsp_a1(sh_a1[0]), .dsp_b0(sh_b0[0]), .dsp_b1(sh_b1[0]),
        .dsp_p0(sh_p0[0]), .dsp_p1(sh_p1[0]), .y(t11_s3));
    npu_requant_narrow_ext u_rq2c (
        .clk(clk), .x(t13_p2c), .mult(l2_mult),
        .rshift(l2_misc[4:0]), .rd_mask(l2_mask), .out_off(l2_misc[13:5]),
        .act_min(l2_misc[21:14]), .act_max(l2_misc[29:22]),
        .dsp_a0(sh_a2[0]), .dsp_a1(sh_a3[0]), .dsp_b0(sh_b2[0]), .dsp_b1(sh_b3[0]),
        .dsp_p0(sh_p2[0]), .dsp_p1(sh_p3[0]), .y(t21_a3));
    // Pair 1: u_rq3c + u_rq1d
    npu_requant_narrow_ext u_rq3c (
        .clk(clk), .x(t13_p3c), .mult(l3_mult),
        .rshift(l3_misc[4:0]), .rd_mask(l3_mask), .out_off(l3_misc[13:5]),
        .act_min(l3_misc[21:14]), .act_max(l3_misc[29:22]),
        .dsp_a0(sh_a0[1]), .dsp_a1(sh_a1[1]), .dsp_b0(sh_b0[1]), .dsp_b1(sh_b1[1]),
        .dsp_p0(sh_p0[1]), .dsp_p1(sh_p1[1]), .y(t21_m3));
    npu_requant_narrow_ext u_rq1d (
        .clk(clk), .x(t3_p4), .mult(l1_mult),
        .rshift(l1_misc[4:0]), .rd_mask(l1_mask), .out_off(l1_misc[13:5]),
        .act_min(l1_misc[21:14]), .act_max(l1_misc[29:22]),
        .dsp_a0(sh_a2[1]), .dsp_a1(sh_a3[1]), .dsp_b0(sh_b2[1]), .dsp_b1(sh_b3[1]),
        .dsp_p0(sh_p2[1]), .dsp_p1(sh_p3[1]), .y(t11_s4));
    // Pair 2: u_rq2d + u_rq3d
    npu_requant_narrow_ext u_rq2d (
        .clk(clk), .x(t13_p2d), .mult(l2_mult),
        .rshift(l2_misc[4:0]), .rd_mask(l2_mask), .out_off(l2_misc[13:5]),
        .act_min(l2_misc[21:14]), .act_max(l2_misc[29:22]),
        .dsp_a0(sh_a0[2]), .dsp_a1(sh_a1[2]), .dsp_b0(sh_b0[2]), .dsp_b1(sh_b1[2]),
        .dsp_p0(sh_p0[2]), .dsp_p1(sh_p1[2]), .y(t21_a4));
    npu_requant_narrow_ext u_rq3d (
        .clk(clk), .x(t13_p3d), .mult(l3_mult),
        .rshift(l3_misc[4:0]), .rd_mask(l3_mask), .out_off(l3_misc[13:5]),
        .act_min(l3_misc[21:14]), .act_max(l3_misc[29:22]),
        .dsp_a0(sh_a2[2]), .dsp_a1(sh_a3[2]), .dsp_b0(sh_b2[2]), .dsp_b1(sh_b3[2]),
        .dsp_p0(sh_p2[2]), .dsp_p1(sh_p3[2]), .y(t21_m4));
    // Pair 3..6: u_rq4c, u_rq5c, u_rq4d, u_rq5d
    npu_requant_wide_ext u_rq4c (
        .clk(clk), .x(t23_diff3), .mult(l4_mult),
        .rshift(l4_misc[4:0]), .rd_mask(l4_mask_p), .out_off(l4_misc[13:5]),
        .act_min(l4_misc[21:14]), .act_max(l4_misc[29:22]),
        .dsp_a0(sh_a0[3]), .dsp_a1(sh_a1[3]), .dsp_a2(sh_a2[3]), .dsp_a3(sh_a3[3]),
        .dsp_b0(sh_b0[3]), .dsp_b1(sh_b1[3]), .dsp_b2(sh_b2[3]), .dsp_b3(sh_b3[3]),
        .dsp_p0(sh_p0[3]), .dsp_p1(sh_p1[3]), .dsp_p2(sh_p2[3]), .dsp_p3(sh_p3[3]),
        .y(t31_d3));
    npu_requant_wide_ext u_rq5c (
        .clk(clk), .x(e6_x3), .mult(out_mult),
        .rshift(out_rshift), .rd_mask(out_mask), .out_off(out_off),
        .act_min(act_min), .act_max(act_max),
        .dsp_a0(sh_a0[4]), .dsp_a1(sh_a1[4]), .dsp_a2(sh_a2[4]), .dsp_a3(sh_a3[4]),
        .dsp_b0(sh_b0[4]), .dsp_b1(sh_b1[4]), .dsp_b2(sh_b2[4]), .dsp_b3(sh_b3[4]),
        .dsp_p0(sh_p0[4]), .dsp_p1(sh_p1[4]), .dsp_p2(sh_p2[4]), .dsp_p3(sh_p3[4]),
        .y(y3_q7));
    npu_requant_wide_ext u_rq4d (
        .clk(clk), .x(t23_diff4), .mult(l4_mult),
        .rshift(l4_misc[4:0]), .rd_mask(l4_mask_p), .out_off(l4_misc[13:5]),
        .act_min(l4_misc[21:14]), .act_max(l4_misc[29:22]),
        .dsp_a0(sh_a0[5]), .dsp_a1(sh_a1[5]), .dsp_a2(sh_a2[5]), .dsp_a3(sh_a3[5]),
        .dsp_b0(sh_b0[5]), .dsp_b1(sh_b1[5]), .dsp_b2(sh_b2[5]), .dsp_b3(sh_b3[5]),
        .dsp_p0(sh_p0[5]), .dsp_p1(sh_p1[5]), .dsp_p2(sh_p2[5]), .dsp_p3(sh_p3[5]),
        .y(t31_d4));
    npu_requant_wide_ext u_rq5d (
        .clk(clk), .x(e6_x4), .mult(out_mult),
        .rshift(out_rshift), .rd_mask(out_mask), .out_off(out_off),
        .act_min(act_min), .act_max(act_max),
        .dsp_a0(sh_a0[6]), .dsp_a1(sh_a1[6]), .dsp_a2(sh_a2[6]), .dsp_a3(sh_a3[6]),
        .dsp_b0(sh_b0[6]), .dsp_b1(sh_b1[6]), .dsp_b2(sh_b2[6]), .dsp_b3(sh_b3[6]),
        .dsp_p0(sh_p0[6]), .dsp_p1(sh_p1[6]), .dsp_p2(sh_p2[6]), .dsp_p3(sh_p3[6]),
        .y(y4_q7));

    npu_delay #(.W(8),  .N(9))  u_dx3 (.clk(clk), .d(t2_x3_in), .q(t11_x3));
    npu_delay #(.W(8),  .N(10)) u_da3 (.clk(clk), .d(t21_a3),   .q(t31_a3));
    npu_delay #(.W(8),  .N(9))  u_dx4 (.clk(clk), .d(t2_x4_in), .q(t11_x4));
    npu_delay #(.W(8),  .N(10)) u_da4 (.clk(clk), .d(t21_a4),   .q(t31_a4));

    npu_requant u_rq4 (
        .clk(clk), .x(f_fc4_rq ? s2_sum_c : (f_resadd ? e5_add : t23_diff)),
        .mult(rq4_mult), .rshift(rq4_rshift), .rd_mask(rq4_mask),
        .out_off(rq4_off), .act_min(rq4_min), .act_max(rq4_max), .y(t31_d));
    wire [31:0] post_word3 = postlut[t31_d[7:2]];
    wire [7:0]  post_byte3 = post_word3[8 * t31_d[1:0] +: 8];
    wire [31:0] post_word4 = postlut[t31_d2[7:2]];
    wire [7:0]  post_byte4 = post_word4[8 * t31_d2[1:0] +: 8];
    reg  signed [7:0] q8_y3_fc, q8_y4_fc;
    always @(posedge clk) begin
        q8_y3_fc <= f_postlut ? post_byte3 : t31_d;
        q8_y4_fc <= f_postlut ? post_byte4 : t31_d2;
    end

    npu_delay #(.W(8),  .N(9))  u_dx  (.clk(clk), .d(t2_x_in),  .q(t11_x));
    npu_delay #(.W(8),  .N(10)) u_dm  (.clk(clk), .d(t1_mean), .q(t11_mean));
    npu_delay #(.W(8),  .N(10)) u_da  (.clk(clk), .d(t21_a),   .q(t31_a));
    npu_delay #(.W(16), .N(20)) u_drc  (.clk(clk), .d({e0_r, e0_c}), .q(t20_rc));
    npu_delay #(.W(16), .N(10)) u_drc2 (.clk(clk), .d(t21_rc), .q({t31_r, t31_c}));

    // ADD / SUB / SQDIFF / MUL 的副產品：每個輸出列的總和
    // （結果以 row-major 順序離開 requantize）。
    reg  signed [17:0] rw_acc;
    wire signed [17:0] q8_sx   = {{10{q8_y[7]}}, q8_y};
    // 靜態旗標先打一拍（110 MHz：op_mode -> lane 數 -> 三級加法 -> 列總和）
    reg         f_2x_q, f_4x_q;
    always @(posedge clk) begin
        f_2x_q <= f_2x;
        f_4x_q <= f_4x;
    end
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_n && q8_v && ew_mode && (f_2x_q !== f_2x || f_4x_q !== f_4x)) begin
            $display("npu_fc: registered lane flags differ at %0t", $time);
            $fatal;
        end
        if (rst_n && om1_v && !f_outer_w) begin
            $display("npu_fc: f_outer_w not set during S_OUTER at %0t", $time);
            $fatal;
        end
    end
`endif
    wire signed [17:0] y2_sx   = f_2x_q ? {{10{q8_y2[7]}}, q8_y2} : 18'sd0;   // lane 2
    wire signed [17:0] y34_sx  = f_4x_q ? ({{10{q8_y3[7]}}, q8_y3} + {{10{q8_y4[7]}}, q8_y4}) : 18'sd0;
    wire signed [17:0] rw_step = (q8_sx + y2_sx) + y34_sx;
    // 一拍的四個元素先加好存起來，下一拍才累加（125 MHz）
    reg  signed [17:0] rw_step_q;
    reg         rw_z_q, rw_en, rw_last;
    reg  [6:0]  rw_t_q;
    wire signed [17:0] rw_next = rw_z_q ? rw_step_q : (rw_acc + rw_step_q);
    // SMOUT：同樣的總和，針對它寫進 X store 的那一列。
    wire        rw_en_c = q8_v && ew_mode && (!sm_mode || sm_out);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rw_en   <= 1'b0;
            rw_last <= 1'b0;
        end else begin
            rw_en   <= rw_en_c;
            rw_last <= rw_en_c && q8_oc_l;
        end
    end
    always @(posedge clk) begin
        rw_step_q <= rw_step;
        rw_z_q    <= q8_oc_z;
        rw_t_q    <= q8_t;
    end
    wire        rw_wr = rw_last && !sm_out && !f_tbl;
    always @(posedge clk) begin
        if (rw_en) rw_acc <= rw_next;
        if (xs_v && xs_last)          sx_mem[xs_t] <= xs_next;
        else if (rw_last && sm_out)   sx_mem[rw_t_q] <= {rw_next[17], rw_next};
        else if (cp1_v && smdeg)      sx_mem[cp1_t] <= dg_ent[26:8];
    end
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_n && q8_v && ((q8_oc_z !== (q8_oc == 9'd0)) || (q8_oc_l !== (q8_oc == oc_last)))) begin
            $display("npu_fc: q8_oc_z/q8_oc_l mismatch at %0t", $time);
            $fatal;
        end
    end
`endif

    // ------------------------------------------------------------------
    // FC 搭配 FLAGS.res_add：(t, oc) 的 residual byte 在 q7 從 Y store 讀出
    // （q8 時在 yq），兩個運算元都經過 tab1 / tab2（e3、e4：ta_q、tb_q），
    // 兩者之和 (e5_add) 再以 L4 暫存器經過 u_rq4；z = t31_d 在 q8 之後
    // 11 個 cycle 備妥，並覆寫 residual。rsum[t] 累加每個 z 列的總和
    // （輸出是一個通道一個通道離開 pipeline 的，所以這是 read-modify-write）。
    // ------------------------------------------------------------------
    reg  [7:0]  rq0, rq1, rq2, rq3;              // residual store 的讀取資料
    wire [1:0]  ra_lane_ev = q8_oc[1:0] ^ {1'b0, f_fc2 ? 1'b0 : q8_t[0]};
    wire [1:0]  ra_lane_od = q8_oc[1:0] ^ 2'b01;
    wire [7:0]  ra_res  = (ra_lane_ev == 2'd0) ? rq0 : (ra_lane_ev == 2'd1) ? rq1
                        : (ra_lane_ev == 2'd2) ? rq2 : rq3;
    wire [7:0]  ra_res2 = (ra_lane_od == 2'd0) ? rq0 : (ra_lane_od == 2'd1) ? rq1
                        : (ra_lane_od == 2'd2) ? rq2 : rq3;
    reg  [10:0] ra_sr;
    wire        ra_we = ra_sr[10];
    wire        ra_has_odd;
    wire [6:0]  ra_t;
    wire [8:0]  ra_oc;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) ra_sr <= 11'd0;
        else        ra_sr <= {ra_sr[9:0], q8_v && f_resadd};
    end
    npu_delay #(.W(17), .N(11)) u_dra (
        .clk(clk), .d({q8_has_odd, q8_t, q8_oc}), .q({ra_has_odd, ra_t, ra_oc}));

    // ------------------------------------------------------------------
    // OP_MEAN：out[r] = （<= rsum[r] 的門檻個數）- 128，r < rows，
    // 255 個非遞減的門檻存在 tab3（索引 255 永遠不會被讀）。
    // 每列做八步二分搜尋。tab3 是同步讀取，輸出再存一拍，所以一步要三個
    // cycle（給位址、讀出、比較）；三個搜尋（各負責一列）輪流進行：
    // 每個 cycle 由 context mn_a 對 tab3 給位址，context mn_c 則比較它
    // 前兩個 cycle 要的那個 word。每列約 8 個 cycle。空閒的 context，
    // 或剛做完一列的 context，會在它的比較時段取下一列（列總和只有
    // 一個讀取埠：每個 cycle 只能載入一個）。結果 byte 放到 Y store 的
    // 第 127 列，之後在 Y_PTR 以 ceil(rows / 4) 個 word 寫回。
    // ------------------------------------------------------------------
    // 120 MHz：tab3 的輸出再存一拍 (mn_tab)，一步變三個 cycle，所以改成三個 context
    reg  [1:0]  mn_a;                 // 這個 cycle 對 tab3 給位址的 context
    reg  [2:0]  mn_busy;
    reg  signed [31:0] mn_tab;
    always @(posedge clk) mn_tab <= tab3_q;
    reg  [6:0]  mn_r;                 // 下一個要開始的列
    reg  [6:0]  mn_row [0:2];
    reg  [7:0]  mn_pos [0:2];
    reg  [2:0]  mn_bit [0:2];
    reg signed [31:0] mn_sum [0:2];
    reg         mn_we;
    reg  [6:0]  mn_wr;
    reg  [7:0]  mn_byte;
    reg         mn_done;
    wire [1:0]  mn_c    = (mn_a == 2'd2) ? 2'd0 : mn_a + 2'd1;  // 這個 cycle 做比較的 context
    // 二分搜尋由高位往低位決定：mn_pos 只有比 mn_bit 高的 bit 可能是 1，
    // 所以 pos + step = pos | step、pos + step - 1 = pos | (step - 1)，不需要進位鏈
    wire [7:0]  mn_idx  = mn_pos[mn_a] | ((8'd1 << mn_bit[mn_a]) - 8'd1);
    wire [7:0]  mn_cstep = 8'd1 << mn_bit[mn_c];
    wire        mn_le   = (mn_tab <= mn_sum[mn_c]);
    wire [7:0]  mn_next = mn_pos[mn_c] | (mn_le ? mn_cstep : 8'd0);
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (state == S_MEAN && mn_busy[mn_c] && (mn_pos[mn_c] & (mn_cstep | (mn_cstep - 8'd1))) != 8'd0) begin
            $display("npu_fc: MEAN search position %02x overlaps bit %0d", mn_pos[mn_c], mn_bit[mn_c]);
            $fatal;
        end
    end
`endif
    wire        mn_more = ({1'b0, mn_r} < rows);
    wire        mn_last = mn_busy[mn_c] && (mn_bit[mn_c] == 3'd0);
    wire        mn_load = mn_more && (!mn_busy[mn_c] || mn_last);
    // rsum is written one cycle late, from registers (100 MHz); a read of the
    // row being written gets the value on its way in (the residual ADD of a
    // one-row job adds to the same row every cycle).
    // 讀取位址看工作種類（start 前就固定），不看 state（115 MHz）
    (* keep = "true" *) reg rs_mean;
    always @(posedge clk) rs_mean <= (op_mode == OP_MEAN);
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_n && ((state == S_MEAN && !rs_mean) || (ra_we && rs_mean))) begin
            $display("npu_fc: rs_mean %b does not fit state %0d at %0t", rs_mean, state, $time);
            $fatal;
        end
    end
`endif
    wire [5:0]  rsum_ra_idx = rs_mean ? mn_r[6:1] : ra_t[6:1];
    wire [31:0] rsum_ev_rd  = (rsum_ev_we_q && rsum_ev_wa_q == rsum_ra_idx) ? rsum_ev_wd_q : rsum_ev[rsum_ra_idx];
    wire [31:0] rsum_od_rd  = (rsum_od_we_q && rsum_od_wa_q == rsum_ra_idx) ? rsum_od_wd_q : rsum_od[rsum_ra_idx];
    wire [31:0] rsum_rd     = (rs_mean ? mn_r[0] : ra_t[0]) ? rsum_od_rd : rsum_ev_rd;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mn_a    <= 2'd0;
            mn_busy <= 3'b000;
            mn_we   <= 1'b0;
            mn_done <= 1'b0;
        end else begin
            mn_we   <= 1'b0;
            mn_done <= 1'b0;
            if (state != S_MEAN) begin
                mn_a    <= 2'd2;      // 第一個 cycle：context 0 做比較（載入）
                mn_busy <= 3'b000;
                mn_r    <= 7'd0;
            end else begin
                mn_a <= mn_c;
                if (mn_busy[mn_c]) begin
                    mn_pos[mn_c] <= mn_next;
                    mn_bit[mn_c] <= mn_bit[mn_c] - 3'd1;
                end
                if (mn_last) begin
                    mn_we   <= 1'b1;
                    mn_wr   <= mn_row[mn_c];
                    mn_byte <= mn_next ^ 8'h80;
                    mn_busy[mn_c] <= 1'b0;
                end
                if (mn_load) begin
                    mn_sum[mn_c] <= rsum_rd;
                    mn_row[mn_c] <= mn_r;
                    mn_pos[mn_c] <= 8'd0;
                    mn_bit[mn_c] <= 3'd7;
                    mn_busy[mn_c] <= 1'b1;
                    mn_r <= mn_r + 7'd1;
                end
                // 每一列都已開始並完成，結果 byte 也已存好
                if (!mn_more && mn_busy == 3'b000 && !mn_we)
                    mn_done <= !mn_done;
            end
        end
    end
    wire       rv2_mn = mn_we && f_keep_y;
    wire [4:0] rv2_wa = rv2_mn ? mn_wr[6:2] : vw_idx[4:0];
    always @(posedge clk) begin
        if ((vw_we && vw_sel == 4'd7) || (rv2_mn && mn_wr[1:0] == 2'd0))
            rowvec2_0[rv2_wa] <= rv2_mn ? mn_byte : vw_data[7:0];
        if ((vw_we && vw_sel == 4'd7) || (rv2_mn && mn_wr[1:0] == 2'd1))
            rowvec2_1[rv2_wa] <= rv2_mn ? mn_byte : vw_data[15:8];
        if ((vw_we && vw_sel == 4'd7) || (rv2_mn && mn_wr[1:0] == 2'd2))
            rowvec2_2[rv2_wa] <= rv2_mn ? mn_byte : vw_data[23:16];
        if ((vw_we && vw_sel == 4'd7) || (rv2_mn && mn_wr[1:0] == 2'd3))
            rowvec2_3[rv2_wa] <= rv2_mn ? mn_byte : vw_data[31:24];
    end

    // 列總和。ROWSUM 加總一列的串流 byte；SMSUM（softmax 第一趟）在
    // stage e4 加總一列的 tab1[diff]；逐元素模式則加總自己的結果
    // （見上方）。全部都存進 rsum。
    // ------------------------------------------------------------------
    // rev 13：表格模式（f_tbl）。gte / gto：值為偶數 / 奇數時的結果，位址
    // {列號奇偶, 值[7:1]}，由兩條 lane 各寫一張。寫回讀出的每個 word
    // (yd_v) 晚一拍查四次表、加進 tp_acc；一列的最後一個 word 之後把總和
    // 寫進 rsum。
    // ------------------------------------------------------------------
    // rev 20：改成四張 128 項的表（值的低兩位元選表，位址 {列號奇偶, 值[7:2]}），
    // 讓 LN1P 可以一個 beat 寫入四項。舊的建表路徑一次寫 (0,1) 或 (2,3) 兩張。
    (* ram_style = "distributed" *) reg [7:0] gt0 [0:127];
    (* ram_style = "distributed" *) reg [7:0] gt1 [0:127];
    (* ram_style = "distributed" *) reg [7:0] gt2 [0:127];
    (* ram_style = "distributed" *) reg [7:0] gt3 [0:127];
    wire        f_tap = f_tbl || f_ln1p;
    reg  [7:0]  lt_ar_row;               // 下一個要請求查表的列
    reg  [7:0]  lt_w_row;                // 正在寫入查表的列（= 已寫完的列數）
    reg  [5:0]  lt_k;
    reg         lt_we_q;
    reg  [6:0]  lt_wa_q;
    reg  [31:0] lt_wd_q;
    reg  [6:0]  tp_idx;
    reg         ls_busy, ls_par;
    reg  [1:0]  ls_ph;                   // 0：給位址，1：讀出，2：比較（125 MHz：輸出多存一拍）
    reg  [25:0] ls_ent;                  // dg_ent 存一拍
    always @(posedge clk) ls_ent <= dg_ent[25:0];
    reg  [2:0]  ls_bit;
    reg  [6:0]  ls_pos;
    reg  [7:0]  ls_val;
    reg  signed [31:0] ls_sum;
    reg  [7:0]  ln_r_rows;               // r 已算好的列數
    wire [6:0]  ls_idx = ls_pos + (7'd1 << ls_bit) - 7'd1;
    reg         yt_done, yt_a_v, yt_d_v;
    reg  [6:0]  yt_row, yt_row_a, yt_row_d;
    reg  [6:0]  yt_k;
    reg  [13:0] yt_raddr;
    reg         tp_v, tp_last, tp_par;
    reg  [31:0] tp_w;
    reg  [6:0]  tp_row;
    reg  [7:0]  tp_cnt;
    reg         tp_s_v, tp_s_last;
    reg  [6:0]  tp_s_row;
    reg  signed [10:0] tp_sum4_q;
    reg  signed [31:0] tp_acc;
    wire [7:0]  tp_words_m1 = outc[9:2] - 8'd1;
    // LN1P：第 s 列的掃描要等它的查表寫完，且尾段已經開始讀第 s-2 列
    // （xdly 同一半邊的前一位使用者；尾段一旦開始一列就每拍讀一個 word）。
    wire [7:0]  yt_m2       = {1'b0, yt_row} - 8'd2;
    wire        ln_tail_ahead = (yt_row < 7'd2) || ({1'b0, er_q} > yt_m2) ||
                                (({1'b0, er_q} == yt_m2) && (ec_q != 9'd0));
    // r 的搜尋一次只能做一列（約 15 個 cycle）：一列少於 24 個 word 時，下一列的
    // 掃描要等前面各列的 r 都算完才開始；夠寬的列在搜尋結束前掃不完，不必等。
    wire        ln_wide     = (tp_words_m1 >= 8'd23);
    wire        ln_scan_ok  = (yt_k != 7'd0) ||
                              ((lt_w_row > {1'b0, yt_row}) && !lt_we_q && ln_tail_ahead &&
                               (ln_wide || (ln_r_rows == {1'b0, yt_row})));
    wire        yt_issue    = !yt_done &&
                              ((f_tbl_keep && (state == S_EW || state == S_WFIN) &&
                                (rows_done > {1'b0, yt_row})) ||
                               (f_ln1p && (state == S_EW) && !e_start && ln_scan_ok));
    wire        tap_word_v  = (yd_v || yt_d_v) && f_tap;
    wire [6:0]  tap_word_r  = yt_d_v ? yt_row_d : y_row[6:0];
    wire [6:0]  tga0 = {tp_par, tp_w[7:2]};
    wire [6:0]  tga1 = {tp_par, tp_w[15:10]};
    wire [6:0]  tga2 = {tp_par, tp_w[23:18]};
    wire [6:0]  tga3 = {tp_par, tp_w[31:26]};
    wire [7:0]  tg0 = tp_w[1]  ? (tp_w[0]  ? gt3[tga0] : gt2[tga0]) : (tp_w[0]  ? gt1[tga0] : gt0[tga0]);
    wire [7:0]  tg1 = tp_w[9]  ? (tp_w[8]  ? gt3[tga1] : gt2[tga1]) : (tp_w[8]  ? gt1[tga1] : gt0[tga1]);
    wire [7:0]  tg2 = tp_w[17] ? (tp_w[16] ? gt3[tga2] : gt2[tga2]) : (tp_w[16] ? gt1[tga2] : gt0[tga2]);
    wire [7:0]  tg3 = tp_w[25] ? (tp_w[24] ? gt3[tga3] : gt2[tga3]) : (tp_w[24] ? gt1[tga3] : gt0[tga3]);
    wire        tb_we   = q8_v && f_tbl;
    wire        gt_we01 = lt_we_q || (tb_we && !q8_oc[1]);
    wire        gt_we23 = lt_we_q || (tb_we &&  q8_oc[1]);
    wire [6:0]  gt_wa   = lt_we_q ? lt_wa_q : {q8_t[0], q8_oc[7:2]};
    wire [7:0]  gt_wd0  = lt_we_q ? lt_wd_q[7:0]   : q8_y;
    wire [7:0]  gt_wd1  = lt_we_q ? lt_wd_q[15:8]  : q8_y2;
    wire [7:0]  gt_wd2  = lt_we_q ? lt_wd_q[23:16] : q8_y;
    wire [7:0]  gt_wd3  = lt_we_q ? lt_wd_q[31:24] : q8_y2;
    wire signed [10:0] tp_sum4 = {{3{tg0[7]}}, tg0} + {{3{tg1[7]}}, tg1} +
                                 {{3{tg2[7]}}, tg2} + {{3{tg3[7]}}, tg3};
    wire signed [31:0] tp_next = tp_acc + {{21{tp_sum4_q[10]}}, tp_sum4_q};
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            yt_done <= 1'b0;
            yt_a_v  <= 1'b0;
            yt_d_v  <= 1'b0;
        end else if (state == S_IDLE || e_start) begin
            yt_done <= 1'b0;
            yt_a_v  <= 1'b0;
            yt_d_v  <= 1'b0;
        end else begin
            yt_a_v <= yt_issue;
            yt_d_v <= yt_a_v;
            if (yt_issue && (yt_k == tp_words_m1[6:0]) &&
                ({1'b0, yt_row} + 8'd1 == rows)) begin
                yt_done <= 1'b1;
            end
        end
    end
    always @(posedge clk) begin
        if (state == S_IDLE || e_start) begin
            yt_row <= 7'd0;
            yt_k   <= 7'd0;
        end else if (yt_issue) begin
            yt_raddr <= {yt_row, yt_k};
            yt_row_a <= yt_row;
            if (yt_k == tp_words_m1[6:0]) begin
                yt_k   <= 7'd0;
                yt_row <= yt_row + 7'd1;
            end else begin
                yt_k   <= yt_k + 7'd1;
            end
        end
        yt_row_d <= yt_row_a;
        if (gt_we01) begin
            gt0[gt_wa] <= gt_wd0;
            gt1[gt_wa] <= gt_wd1;
        end
        if (gt_we23) begin
            gt2[gt_wa] <= gt_wd2;
            gt3[gt_wa] <= gt_wd3;
        end
        tp_v <= tap_word_v;
        if (yd_v || yt_d_v) begin
            tp_w    <= {yq3, yq2, yq1, yq0};
            tp_par  <= tap_word_r[0];
            tp_row  <= tap_word_r;
            tp_last <= (tp_cnt == tp_words_m1);
            tp_idx  <= tp_cnt[6:0];
        end
        // LN1P：掃描讀到的 word 同時存進延遲緩衝，尾段稍後從這裡讀 x
        if (tp_v && f_ln1p) xdly[{tp_par, tp_idx}] <= tp_w;
        xd_q <= xdly[{e0_r[0], e0_c[8:2]}];
        if (tp_v) begin
            tp_sum4_q <= tp_sum4;
            tp_s_row  <= tp_row;
            tp_s_last <= tp_last;
        end
        if (state == S_IDLE || e_start) begin
            tp_cnt   <= 8'd0;
            tp_s_v   <= 1'b0;
            tp_acc   <= 32'sd0;
            tap_rows <= 8'd0;
        end else begin
            tp_s_v <= tp_v;
            if (tap_word_v) tp_cnt <= (tp_cnt == tp_words_m1) ? 8'd0 : tp_cnt + 8'd1;
            if (tp_v && tp_last) tap_rows <= tap_rows + 8'd1;
            if (tp_s_v) tp_acc <= tp_s_last ? 32'sd0 : tp_next;
        end
    end

    reg signed [31:0] sm_acc;
    wire signed [31:0] sm_next = sm_acc + ta_q;
    wire        rs_1_tp = tp_s_v && tp_s_last;

    // ------------------------------------------------------------------
    // rev 20 (LN1P)：查表載入、r 的二分搜尋、尾段放行
    // ------------------------------------------------------------------
    wire [31:0] rowvec2_l = {rowvec2_3[lt_ar_row[6:2]], rowvec2_2[lt_ar_row[6:2]],
                             rowvec2_1[lt_ar_row[6:2]], rowvec2_0[lt_ar_row[6:2]]};
    wire [7:0]  lt_code   = rowvec2_l[8 * lt_ar_row[1:0] +: 8];
    wire        lt_run    = f_ln1p && (state == S_EW) && !e_start;
    // 查表提前兩列請求（資料在讀取 FIFO 裡等），提前一列寫入：第 L 列的表
    // 覆寫第 L-2 列的，後者要等掃描查完 (tap_rows >= L-1) 才可以動。
    wire        lt_can_ar = lt_run && (lt_ar_row < rows) &&
                            (lt_ar_row <= tap_rows + 8'd2) &&
                            (r_state == R_IDLE) && !lt_rd_go;
    // (= beat_fire in this mode: beat_ready is lt_ok then. Written from the
    // registers so that lt_ok's next value does not hang on the serializer's
    // beat_ready chain, a false path that was 11 levels deep at 105 MHz.)
    wire        lt_fire    = rf_valid && lt_ok && f_ln1p && (state == S_EW);
    wire        lt_step    = lt_fire && (lt_k == 6'd63);
    wire [7:0]  lt_w_row_n = lt_step ? (lt_w_row + 8'd1) : lt_w_row;
    wire        lt_cur_ok  = (lt_w_row < rows) && (lt_w_row <= tap_rows + 8'd1);
    wire        lt_nxt_ok  = (lt_w_row + 8'd1 < rows) && (lt_w_row <= tap_rows);
    wire        ls_le     = ($signed(ls_ent[17:0]) <= ls_sum);
    wire [7:0]  er_p1     = {1'b0, er_q} + 8'd1;
    wire        ln_room_n = !f_ln1p ||
                            ((e_take && e_row_last) ? (er_p1 < ln_r_rows)
                                                    : ({1'b0, er_q} < ln_r_rows));
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lt_rd_go <= 1'b0;
            lt_ok    <= 1'b0;
            lt_we_q  <= 1'b0;
            ls_busy  <= 1'b0;
            ln_room  <= 1'b1;
        end else if (state == S_IDLE || e_start) begin
            lt_rd_go <= 1'b0;
            lt_ok    <= 1'b0;
            lt_we_q  <= 1'b0;
            ls_busy  <= 1'b0;
            ln_room  <= !f_ln1p;
        end else begin
            lt_rd_go <= lt_can_ar;
            lt_ok    <= f_ln1p && (lt_step ? lt_nxt_ok : lt_cur_ok);
            lt_we_q  <= lt_fire;
            ln_room  <= ln_room_n;
            if (rs_1_tp && f_ln1p)                       ls_busy <= 1'b1;
            else if (ls_busy && ls_ph[1] && ls_bit == 3'd0) ls_busy <= 1'b0;
        end
    end
    always @(posedge clk) begin
        if (state == S_IDLE || e_start) begin
            lt_ar_row <= 8'd0;
            lt_w_row  <= 8'd0;
            lt_k      <= 6'd0;
            ln_r_rows <= 8'd0;
        end else begin
            if (lt_can_ar) begin
                lt_base   <= w_ptr + {16'd0, lt_code, 8'd0};
                lt_ar_row <= lt_ar_row + 8'd1;
            end
            if (lt_fire) begin
                lt_k     <= lt_k + 6'd1;
                lt_w_row <= lt_w_row_n;
            end
            if (rs_1_tp && f_ln1p) begin
                ls_sum <= tp_next;
                ls_pos <= 7'd0;
                ls_bit <= 3'd6;
                ls_val <= cs_pterm[7:0];
                ls_par <= tp_s_row[0];
                ls_ph  <= 2'd0;
            end else if (ls_busy) begin
                ls_ph <= ls_ph[1] ? 2'd0 : ls_ph + 2'd1;
                if (ls_ph[1]) begin           // ls_ent = rmult[ls_idx]
                    if (ls_le) begin
                        ls_pos <= ls_idx + 7'd1;
                        ls_val <= ls_ent[25:18];
                    end
                    if (ls_bit == 3'd0) begin
                        if (ls_par) ln_r1 <= ls_le ? ls_ent[25:18] : ls_val;
                        else        ln_r0 <= ls_le ? ls_ent[25:18] : ls_val;
                        ln_r_rows <= ln_r_rows + 8'd1;
                    end else begin
                        ls_bit <= ls_bit - 3'd1;
                    end
                end
            end
        end
        lt_wa_q <= {lt_w_row[0], lt_k};
        lt_wd_q <= rf_data;
        if (state == S_EW && f_ew_gather && eg_ph && (r_state == R_IDLE) && !eg_rd_go && !rd_go) begin
            eg_base <= tab3_q;
        end
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            eg_rd_go <= 1'b0;
            eg_ph    <= 1'b0;
            eg_row   <= 8'd0;
        end else if (state != S_EW || !f_ew_gather) begin
            eg_rd_go <= 1'b0;
            eg_ph    <= 1'b0;
            eg_row   <= 8'd0;
        end else begin
            eg_rd_go <= 1'b0;
            if (!eg_ph) begin
                if (eg_row < rows) eg_ph <= 1'b1;
            end else if ((r_state == R_IDLE) && !eg_rd_go && !rd_go) begin
                eg_rd_go <= 1'b1;
                eg_row   <= eg_row + 8'd1;
                eg_ph    <= 1'b0;
            end
        end
    end
`ifndef SYNTHESIS
    // LN1P 的不變量：xdly 的每一格寫入前，前一筆一定已被尾段讀走；尾段只讀
    // 已寫入的格；查表在還有人要查時不會被覆寫；一次只有一個搜尋在進行。
    reg [255:0] xd_pend;
    reg  [7:0]  lt_wrow_q;
    always @(posedge clk) begin
        if (!rst_n || state == S_IDLE || e_start) begin
            xd_pend <= 256'd0;
            lt_wrow_q <= 8'd0;
        end else if (f_ln1p) begin
            lt_wrow_q <= lt_w_row;
            if (tp_v) begin
                if (xd_pend[{tp_par, tp_idx}]) begin
                    $display("npu_fc: LN1P delay buffer overwritten before it was read at %0t", $time);
                    $fatal;
                end
                xd_pend[{tp_par, tp_idx}] <= 1'b1;
            end
            if (e0_v) begin
                if (!xd_pend[{e0_r[0], e0_c[8:2]}] && !(tp_v && {tp_par, tp_idx} == {e0_r[0], e0_c[8:2]})) begin
                    $display("npu_fc: LN1P tail reads a delay buffer word that is not there at %0t", $time);
                    $fatal;
                end
                if (tp_v && {tp_par, tp_idx} == {e0_r[0], e0_c[8:2]}) begin
                    $display("npu_fc: LN1P delay buffer read and written in the same cycle at %0t", $time);
                    $fatal;
                end
                xd_pend[{e0_r[0], e0_c[8:2]}] <= 1'b0;
            end
            if (lt_we_q && lt_wrow_q >= 8'd2 && (tap_rows + 8'd1 < lt_wrow_q)) begin
                $display("npu_fc: LN1P table overwritten while its row is still being summed at %0t", $time);
                $fatal;
            end
            if (rs_1_tp && ls_busy) begin
                $display("npu_fc: LN1P row sum arrives while the previous search is running at %0t", $time);
                $fatal;
            end
        end
    end
    always @(posedge clk) begin
        if (rst_n && (lt_fire !== (beat_fire && f_ln1p && (state == S_EW)))) begin
            $display("npu_fc: lt_fire differs from beat_fire at %0t", $time);
            $fatal;
        end
    end
    always @(posedge clk) begin
        if (rst_n && (state == S_EW || e_start) && (f_ln1p !== f_ln1p_c)) begin
            $display("npu_fc: registered f_ln1p differs from the flags at %0t", $time);
            $fatal;
        end
    end
    // 一個 LN1P 工作卡住時印出各計數器（模擬用）
    reg [19:0] ln_wd;
    always @(posedge clk) begin
        if (!rst_n || !(f_ln1p && state == S_EW) || e_take || yt_issue || lt_fire) ln_wd <= 20'd0;
        else ln_wd <= ln_wd + 20'd1;
        if (ln_wd == 20'd200000) begin
            $display("npu_fc: LN1P stuck: rows=%0d outc=%0d lt_ar=%0d lt_w=%0d lt_k=%0d lt_ok=%0d yt_row=%0d yt_k=%0d yt_done=%0d tap_rows=%0d er=%0d ec=%0d e_active=%0d ln_room=%0d ln_r_rows=%0d ls_busy=%0d r_state=%0d r_out=%0d rf_cnt=%0d",
                     rows, outc, lt_ar_row, lt_w_row, lt_k, lt_ok, yt_row, yt_k, yt_done, tap_rows, er_q, ec_q, e_active, ln_room, ln_r_rows, ls_busy, r_state, r_out, rf_cnt);
            $fatal;
        end
    end
`endif
    wire        rs_1_rw = ROWSUM_EN && e_take && (op_mode == OP_ROWSUM) && e_row_last;
    wire        rs_1_sm = e4_v && (op_mode == OP_SMSUM) && e4_rl;
    // (LN1P：掃描的列總和只給 r 的搜尋用；rsum 留給尾段寫 y 的列總和)
    wire        rs_1_tw = rs_1_tp && !f_ln1p;
    wire        rs_1_v  = rs_1_tw || rs_1_rw || rs_1_sm || rw_wr;
    wire [6:0]  rs_1_r  = rs_1_tw ? tp_s_row
                        : rs_1_rw ? (er + ew_rbase)
                        : rs_1_sm ? e4_r : rw_t_q;
    wire [31:0] rs_1_d  = rs_1_tw ? tp_next
                        : rs_1_rw ? rs_next
                        : rs_1_sm ? sm_next : {{14{rw_next[17]}}, rw_next};
    // f_resadd 的列總和（115 MHz）：讀出、存一拍、再相加。同一列的下一次更新
    // 至少隔七個 cycle（一個通道的輸出間隔），所以不需要 bypass。
    reg               rs_q_v;
    reg        [6:0]  rs_q_r;
    reg        [31:0] rs_q_d;
    reg               rp_ev_we, rp_od_we;
    reg        [5:0]  rp_wa;
    reg        [31:0] rp_ev_b, rp_od_b;
    reg signed [7:0]  rp_ev_a, rp_od_a;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rp_ev_we <= 1'b0;
            rp_od_we <= 1'b0;
        end else begin
            rp_ev_we <= ra_we && (f_fc2 || !ra_t[0]);
            rp_od_we <= ra_we && (f_fc2 ? ra_has_odd : ra_t[0]);
        end
    end
    always @(posedge clk) begin
        rp_wa   <= ra_t[6:1];
        rp_ev_b <= (ra_oc == 9'd0) ? 32'd0 : rsum_ev_rd;
        rp_od_b <= (ra_oc == 9'd0) ? 32'd0 : rsum_od_rd;
        rp_ev_a <= t31_d;
        rp_od_a <= f_fc2 ? t31_d2 : t31_d;
    end
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_n && ((ra_we && (rp_ev_we || rp_od_we) && rp_wa == ra_t[6:1] && (f_fc2 || rp_ev_we == !ra_t[0])) ||
                      (rs_q_v && (rp_ev_we || rp_od_we)))) begin
            $display("npu_fc: row sum %0d updated again too early at %0t", ra_t, $time);
            $fatal;
        end
    end
`endif
    wire [31:0] ra_ev_d = rp_ev_b + {{24{rp_ev_a[7]}}, rp_ev_a};
    wire [31:0] ra_od_d = rp_od_b + {{24{rp_od_a[7]}}, rp_od_a};
    always @(posedge clk) begin
        if (e_start) begin
            sm_acc <= 32'sd0;
        end else if (e4_v && op_mode == OP_SMSUM) begin
            sm_acc <= e4_rl ? 32'sd0 : sm_next;
        end
        // rs_1_* 再存一拍（125 MHz）；讀 rsum 的都在這個工作排空之後
        rs_q_v <= rs_1_v;
        rs_q_r <= rs_1_r;
        rs_q_d <= rs_1_d;
        rsum_ev_we_q <= rs_q_v ? !rs_q_r[0] : rp_ev_we;
        rsum_od_we_q <= rs_q_v ?  rs_q_r[0] : rp_od_we;
        rsum_ev_wa_q <= rs_q_v ? rs_q_r[6:1] : rp_wa;
        rsum_od_wa_q <= rs_q_v ? rs_q_r[6:1] : rp_wa;
        rsum_ev_wd_q <= rs_q_v ? rs_q_d : ra_ev_d;
        rsum_od_wd_q <= rs_q_v ? rs_q_d : ra_od_d;
        if (rsum_ev_we_q) rsum_ev[rsum_ev_wa_q] <= rsum_ev_wd_q;
        if (rsum_od_we_q) rsum_od[rsum_od_wa_q] <= rsum_od_wd_q;
    end

    // FC 模式的副產品：每個輸出通道在所有 token 列上的總和
    // （結果是一個通道一個通道離開 requantize 的；rev 25 單一讀取埠將 RAM64M 減半）。
    (* ram_style = "distributed" *) reg [17:0] colsum [0:511];
    reg  signed [17:0] cs_acc;
    wire signed [17:0] cs_y2   = (f_fc2 && q8_has_odd) ? {{10{q8_y2[7]}}, q8_y2} : 18'sd0;
    wire signed [17:0] cs_pair = q8_sx + cs_y2;
    wire signed [17:0] cs_next = (q8_t == 7'd0) ? cs_pair : cs_acc + cs_pair;
    wire        cs_en = q8_v && !ew_mode;
    assign cs_data = {{14{cs_e3[17]}}, cs_e3};
    always @(posedge clk) begin
        if (cs_en) cs_acc <= cs_next;
        // rev 22：attention 的兩個 FC 工作（scores、P.V 進 X store）不動
        // colsum：V 投影留下的行總和在整個 attention 期間都可用。
        if (cs_en && q8_last_t && !f_maxtrack && !f_tox) colsum[q8_oc] <= cs_next;
        cs_e3 <= colsum[(state == S_IDLE) ? cs_idx : cs_ra];
    end

    wire ew_busy = e_active || e_start || e0_v || e1_v || e2_v || e3_v ||
                   e4_v || e5_v || e6_v || (|t_v) || tp_v || tp_s_v ||
                   (f_tbl_keep && (!yt_done || yt_a_v || yt_d_v)) ||
                   (f_ln1p && (!yt_done || yt_a_v || yt_d_v || ls_busy));

    // requantize 的 pipeline
    reg               q0_v;
    reg signed [31:0] q0_x;
    reg  [6:0]        q0_t;
    reg  [8:0]        q0_oc;
    reg               q1_v, q2_v, q3_v, q4_v, q5_v, q6_v, q7_v;
    reg  [6:0]        q1_t, q2_t, q3_t, q4_t, q5_t, q6_t, q7_t;
    reg  [8:0]        q1_oc, q2_oc, q3_oc, q4_oc, q5_oc, q6_oc, q7_oc;
    // 32 x 32 的乘積分成四個 17-bit 段的部分乘積，每個一顆 DSP48E1 加輸出暫存器，
    // 再分兩拍相加（110 MHz：原本由合成器組合，兩顆 DSP 串接後接 64-bit 進位鏈）。
    // 延遲和原來一樣：乘積在 x 之後三拍出現在 q3_p。
    (* use_dsp = "yes" *) reg signed [35:0] q1_ll, q1_lh, q1_hl;
    (* use_dsp = "yes" *) reg signed [35:0] q1_hh;
    (* use_dsp = "no" *)  reg signed [36:0] q2_mid;
    reg signed [35:0] q2_ll, q2_hh;
    reg signed [63:0] q3_p, q4_n;
    reg signed [31:0] q5_h, q6_r;
    reg signed [7:0]  q7_y;
`ifndef SYNTHESIS
    // 與原本的 64-bit 乘積比對
    reg signed [63:0] ck1, ck2, ck3;
    always @(posedge clk) begin
        ck1 <= q0_x * mult_s;
        ck2 <= ck1;
        ck3 <= ck2;
        if (rst_n && q3_v && (q3_p !== ck3)) begin
            $display("npu_fc: q3_p %h differs from the product %h at %0t", q3_p, ck3, $time);
            $fatal;
        end
    end
`endif

    wire        [31:0] mult_sel  = sm_out ? rmult[q0_t] : out_mult;
    wire signed [32:0] mult_s    = {1'b0, mult_sel};
    // The shift of the element in stage q5 and its rounding mask are looked
    // up one stage early (its token is q4_t then) and kept in registers
    // (100 MHz): row -> shift -> mask -> compare -> add was one stage.
    reg         [4:0]  rsh_sel;
    reg         [31:0] rd_mask;
    wire        [4:0]  rsh_q4    = sm_out ? rshiftm[q4_t] : out_rshift;
    always @(posedge clk) begin
        rsh_sel <= rsh_q4;
        rd_mask <= SM_EN ? ((32'd1 << rsh_q4) - 32'd1) : out_mask;
    end
    wire signed [63:0] nudge     = q3_p[63] ? -64'sd1073741823 : 64'sd1073741824;
    wire        [31:0] rd_rem    = q5_h & rd_mask;
    wire        [31:0] rd_thr    = (rd_mask >> 1) + {31'd0, q5_h[31]};
    wire signed [31:0] rd_shift  = q5_h >>> rsh_sel;
    wire signed [31:0] q6_off    = q6_r + {{23{out_off[8]}}, out_off};
    wire signed [31:0] act_min_x = {{24{act_min[7]}}, act_min};
    wire signed [31:0] act_max_x = {{24{act_max[7]}}, act_max};
    wire        [31:0] post_word = postlut[q7_y[7:2]];
    wire        [7:0]  post_byte = post_word[8 * q7_y[1:0] +: 8];
    (* max_fanout = 16 *) reg [4:0] q8_idx5;
    wire        [7:0]  rmax_ev0_q8 = rowmax_ev0[q8_idx5];
    wire        [7:0]  rmax_od0_q8 = rowmax_od0[q8_idx5];
    wire        [7:0]  rmax_ev1_q8 = rowmax_ev1[q8_idx5];
    wire        [7:0]  rmax_od1_q8 = rowmax_od1[q8_idx5];
    wire        [7:0]  rmax_ev_cur = q8_t[3] ? rmax_ev1_q8 : rmax_ev0_q8;
    wire        [7:0]  rmax_od_cur = q8_t[3] ? rmax_od1_q8 : rmax_od0_q8;
    wire        [4:0]  ser_4x_idx  = {ser_t[6:4], ser_t[2:1]};
    wire        [7:0]  ser_t_4n    = (ser_t[2:1] == 2'd3) ? {ser_t[7:4] + 4'd1, 4'b0000} : (ser_t + 8'd2);
    wire        [7:0]  ser_step    = f_fc2 ? 8'd2 : 8'd1;
    wire               ser_last    = ser_4x ? (ser_4x_idx == fc4_last_idx)
                                            : ({1'b0, ser_t} + {1'b0, ser_step} >= {1'b0, rows});

    wire [1:0] fin_inc = ((w_take && w_last) || od_issue) ? 2'd1 : 2'd0;
    wire [1:0] fin_dec = (ser_active && ser_last) ? 2'd1 : 2'd0;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fin_cnt      <= 2'd0;
            ser_near_end <= 1'b0;
            ser_active   <= 1'b0;
            ser_4x       <= 1'b0;
            s1_v <= 1'b0; s2_v <= 1'b0;
            oc_cnt      <= 10'd0;
            q0_v <= 1'b0; q1_v <= 1'b0; q2_v <= 1'b0; q3_v <= 1'b0;
            q4_v <= 1'b0; q5_v <= 1'b0; q6_v <= 1'b0; q7_v <= 1'b0;
        end else begin
            // 一列從它的最後一個 byte 被取入開始就處於「pending」，直到它的
            // 最後一個 token 從複本中被選出為止
            fin_cnt <= fin_cnt + fin_inc - fin_dec;
            // 下一個 cycle：仍在選取，最多剩七拍以內。此時下一列可以結束：
            // 它的總和會在最後幾個 byte 取入後七個 cycle 被複製，也就是
            // 這些 token 中最後一個被選出之後的一個 cycle。
            ser_near_end <= ser_active && !ser_last &&
                            (ser_4x ? ({1'b0, ser_4x_idx} + 6'd7 >= {1'b0, fc4_last_idx})
                                    : ({1'b0, ser_t} + (f_fc2 ? 9'd14 : 9'd7) >= {1'b0, rows}));
            if (state == S_IDLE) oc_cnt <= 10'd0;

            if (p6_cap_ctrl) begin
                cap_oc   <= (state == S_OUTER) ? od_oc_r : oc_cnt;
                cap_sw   <= (state == S_OUTER) ? ((act_cnt == 12'd0) ? 21'sd0 : od_sw) : sum_w;
                cap_swo  <= (state == S_OUTER) ? ((act_cnt == 12'd0) ? 21'sd0 : od_sw) : sum_wo;
                cap_bias <= no_bias ? 32'sd0 : bias_q; // 剛結束那一列的 bias（b_ptr==0 則略過載入直接為 0）
                if (state != S_OUTER) oc_cnt <= oc_cnt + 10'd1;
                ser_active <= 1'b1;                // 下個 cycle 選取 token 0
                ser_4x     <= f_fc4 && (oc_cnt != 10'd0) && (rows > 8'd8);
                ser_t      <= 8'd0;
            end else if (ser_active) begin
                if (ser_last) ser_active <= 1'b0;
                ser_t <= ser_4x ? ser_t_4n : (ser_t + ser_step);
            end
            s1_v <= ser_active;
            s2_v <= s1_v;

            q0_v <= ew_mode ? (e6_v && op_mode != OP_SMSUM) : s2_v;
            q8_v <= q7_v;

            q1_v <= q0_v; q2_v <= q1_v; q3_v <= q2_v; q4_v <= q3_v;
            q5_v <= q4_v; q6_v <= q5_v; q7_v <= q6_v;
        end
    end

    wire [4:0] q7_4x_idx = {q7_t[6:4], q7_t[2:1]};
    wire [7:0] q8_y_n    = (f_postlut && !ew_mode) ? post_byte  : q7_y;
    wire [7:0] q8_y2_n   = (f_postlut && !ew_mode) ? post_byte2 : y2_q7;
    wire [7:0] q8_y3_n   = f_postlut ? post_byte3 : t31_d;
    wire [7:0] q8_y4_n   = f_postlut ? post_byte4 : t31_d2;
    wire       q7_odd_w  = f_fc2 && ({1'b0, q7_t} + 8'd1 < rows);
    wire       q7_h3_w   = q7_4x && ({1'b0, q7_t} + 8'd8 < rows);
    wire       q7_h4_w   = q7_4x && ({1'b0, q7_t} + 8'd9 < rows);
    reg  [7:0] mx_v_ev0, mx_v_od0, mx_v_ev1, mx_v_od1;
    reg        mx_en_ev0, mx_en_od0, mx_en_ev1, mx_en_od1;
    always @(posedge clk) begin
        q0_4x <= !ew_mode && s2_4x;
        q1_4x <= q0_4x; q2_4x <= q1_4x; q3_4x <= q2_4x; q4_4x <= q3_4x;
        q5_4x <= q4_4x; q6_4x <= q5_4x; q7_4x <= q6_4x; q8_4x <= q7_4x;
        // 列常數。bias_q 跟著 oc_cnt（或 od_oc_r）走，所以在某列被擷取 (cap_bias) 時，
        // 它已經是正在擷取的那一列的 bias。
        bias_raddr   <= (state == S_OUTER) ? od_oc_r[8:0] : oc_cnt[8:0];
        off_prod     <= in_off * cap_swo;
        lo_base      <= cap_bias - {{4{cap_sw[20]}}, cap_sw, 7'd0};
        row_const    <= cap_bias + {{2{off_prod[29]}}, off_prod};
        row_const_lo <= lo_base  + {{2{off_prod[29]}}, off_prod};

        q0_x  <= ew_mode ? e6_x
               : ({{4{s2_x[27]}}, s2_x} + (s2_lo ? row_const_lo : row_const) +
                  {{4{wsx2[27]}}, wsx2});
        q0_t  <= ew_mode ? e6_r : s2_t;
        q0_oc <= ew_mode ? e6_c : s2_oc[8:0];

        // SaturatingRoundingDoublingHighMul(x, mult)，mult >= 0
        q1_ll <= $signed({1'b0, q0_x[16:0]}) * $signed({1'b0, mult_s[16:0]});
        q1_lh <= $signed({1'b0, q0_x[16:0]}) * $signed(mult_s[32:17]);
        q1_hl <= $signed(q0_x[31:17])        * $signed({1'b0, mult_s[16:0]});
        q1_hh <= $signed(q0_x[31:17])        * $signed(mult_s[32:17]);
        q1_t <= q0_t; q1_oc <= q0_oc;
        q2_mid <= q1_lh + q1_hl;
        q2_ll  <= q1_ll;
        q2_hh  <= q1_hh;
        q2_t <= q1_t; q2_oc <= q1_oc;
        q3_p <= $signed({q2_hh[29:0], q2_ll[33:0]}) + $signed({{10{q2_mid[36]}}, q2_mid, 17'd0});
        q3_t <= q2_t; q3_oc <= q2_oc;
        q4_n <= q3_p + nudge;         q4_t <= q3_t; q4_oc <= q3_oc;
        q5_h <= q4_n[62:31] + {31'd0, (q4_n[63] & (|q4_n[30:0]))};
        q5_t <= q4_t; q5_oc <= q4_oc;
        // RoundingDivideByPOT(x, rshift)
        q6_r <= rd_shift + ((rd_rem > rd_thr) ? 32'sd1 : 32'sd0);
        q6_t <= q5_t; q6_oc <= q5_oc;
        // + 輸出 offset，activation clamp
        q7_y <= (q6_off < act_min_x) ? act_min
              : (q6_off > act_max_x) ? act_max
              : q6_off[7:0];
        q7_t <= q6_t; q7_oc <= q6_oc;
        // 輸出 stage：可選的查表（attention）、即時列最大值
        q8_y       <= q8_y_n;
        q8_t       <= q7_t;
        q8_idx5    <= q7_4x_idx;
        q8_oc      <= q7_oc;
        q8_oc_z    <= (q7_oc == 9'd0);
        q8_oc_l    <= (q7_oc == oc_last);
        q8_has_odd <= q7_odd_w;
        q8_has_3   <= q7_h3_w;
        q8_has_4   <= q7_h4_w;
        mx_v_ev0   <= q8_y_n;
        mx_v_od0   <= f_fc2 ? q8_y2_n : q8_y_n;
        mx_v_ev1   <= q7_4x ? q8_y3_n : q8_y_n;
        mx_v_od1   <= q7_4x ? q8_y4_n : (f_fc2 ? q8_y2_n : q8_y_n);
        mx_en_ev0  <= q7_4x || (!q7_t[3] && !q7_t[0]);
        mx_en_od0  <= q7_4x ? q7_odd_w : (!q7_t[3] && (f_fc2 ? q7_odd_w : q7_t[0]));
        mx_en_ev1  <= q7_4x ? q7_h3_w  : ( q7_t[3] && !q7_t[0]);
        mx_en_od1  <= q7_4x ? q7_h4_w  : ( q7_t[3] && (f_fc2 ? q7_odd_w : q7_t[0]));
        q8_last_t  <= q7_4x ? (q7_4x_idx == fc4_last_idx)
                            : ({1'b0, q7_t} + (f_fc2 ? 8'd2 : 8'd1) >= rows);
        if (q8_v && f_maxtrack && !ew_mode) begin
            if (mx_en_ev0) begin
                if (q8_oc_z || $signed(mx_v_ev0) > $signed(rmax_ev0_q8)) begin
                    rowmax_ev0[q8_idx5] <= mx_v_ev0;
                    rowcnt_ev0[q8_idx5] <= 7'd1;
                end else if (mx_v_ev0 == rmax_ev0_q8) begin
                    rowcnt_ev0[q8_idx5] <= rowcnt_ev0[q8_idx5] + 7'd1;
                end
            end
            if (mx_en_od0) begin
                if (q8_oc_z || $signed(mx_v_od0) > $signed(rmax_od0_q8)) begin
                    rowmax_od0[q8_idx5] <= mx_v_od0;
                    rowcnt_od0[q8_idx5] <= 7'd1;
                end else if (mx_v_od0 == rmax_od0_q8) begin
                    rowcnt_od0[q8_idx5] <= rowcnt_od0[q8_idx5] + 7'd1;
                end
            end
            if (mx_en_ev1) begin
                if (q8_oc_z || $signed(mx_v_ev1) > $signed(rmax_ev1_q8)) begin
                    rowmax_ev1[q8_idx5] <= mx_v_ev1;
                    rowcnt_ev1[q8_idx5] <= 7'd1;
                end else if (mx_v_ev1 == rmax_ev1_q8) begin
                    rowcnt_ev1[q8_idx5] <= rowcnt_ev1[q8_idx5] + 7'd1;
                end
            end
            if (mx_en_od1) begin
                if (q8_oc_z || $signed(mx_v_od1) > $signed(rmax_od1_q8)) begin
                    rowmax_od1[q8_idx5] <= mx_v_od1;
                    rowcnt_od1[q8_idx5] <= 7'd1;
                end else if (mx_v_od1 == rmax_od1_q8) begin
                    rowcnt_od1[q8_idx5] <= rowcnt_od1[q8_idx5] + 7'd1;
                end
            end
        end
    end

    // rev 22：maxtrack 工作中，每一列的每個值是否都等於該列的第一個值。
    // 只要有一個值和「目前為止的列最大值」不同（且不是該列第一個），這一列就
    // 不是全部相同；反之全部相同時最大值從頭到尾就是那個值。
    // 打一拍再累積；S_WFIN 等 tie_v_q 結束，工作結束時旗標已經定下來。
    reg         tie_v_q, tie_ev_q, tie_od_q, tie_34_q;
    always @(posedge clk) begin
        tie_v_q  <= q8_v && f_maxtrack && !ew_mode && !q8_oc_z;
        tie_ev_q <= q8_4x ? (q8_y != rmax_ev0_q8)
                          : (!q8_t[0] && (q8_y != rmax_ev_cur));
        tie_od_q <= q8_4x ? (q8_has_odd && (q8_y2 != rmax_od0_q8))
                          : ((f_fc2 ? q8_has_odd : q8_t[0]) &&
                             ((f_fc2 ? q8_y2 : q8_y) != rmax_od_cur));
        tie_34_q <= q8_4x && ((q8_has_3 && (q8_y3_fc != rmax_ev1_q8)) ||
                              (q8_has_4 && (q8_y4_fc != rmax_od1_q8)));
        if (state == S_IDLE && start && !start_vload && f_maxtrack && !ew_mode) all_tied <= 1'b1;
        else if (tie_v_q && (tie_ev_q || tie_od_q || tie_34_q)) all_tied <= 1'b0;
    end
    assign act_cnt_o = act_cnt;
    assign act_ovf_o = act_overflow;
    assign tied_o    = all_tied;
    assign lw_we     = vw_we && (vw_sel == 4'd11);
    assign lw_idx    = vw_idx[7:0];
    assign lw_data   = vw_data;

    // ------------------------------------------------------------------
    // Y store：4 塊 byte-lane RAM，word 位址為 {token, oc/4}
    // ------------------------------------------------------------------
    (* ram_style = "block" *) reg [7:0] ymem0 [0:16383];
    (* ram_style = "block" *) reg [7:0] ymem1 [0:16383];
    (* ram_style = "block" *) reg [7:0] ymem2 [0:16383];
    (* ram_style = "block" *) reg [7:0] ymem3 [0:16383];
    // FLAGS.flat：byte 依抵達順序存放（一個通道接一個通道）
    reg  [16:0] flat_n;                          // 目前已存入的 byte 數
    wire [13:0] y_waddr = f_flat ? flat_n[15:2] : {q8_t, q8_oc[8:2]};
    wire [1:0]  y_wlane = f_flat ? flat_n[1:0] : q8_oc[1:0];
    // SMOUT、一般 to_x：改寫到 X store（f_compact_x 同步保留 dense block 於 Y store 供高密度時零重算切換）；res_add：z 在後面才寫入
    wire        y_we    = q8_v && !sm_out && (!f_tox || f_compact_x) && !f_csx && !f_resadd && !f_ysrc;
    // 只有一個讀取埠。寫回自己的讀取 (ya_v) 優先；逐元素 pipeline
    // 絕不會在同一個 cycle 要求讀取 (y_issue)。
    wire [13:0] y_rd    = ya_v              ? y_raddr
                        : yt_a_v            ? yt_raddr
                        : (state == S_EW)   ? {e0_r, e0_c[8:2]}
                        : (state == S_YTOX) ? {cp_t, cp_w}
                        : y_raddr;
    // OP_YTOX 位址計數器：token 列數 x outc/4 個 word
    always @(posedge clk) begin
        cp1_v <= cp_v;
        cp1_t <= cp_t;
        cp1_w <= cp_w;
        cp2_v <= cp1_v;
        cp2_t <= cp1_t;
        cp2_w <= cp1_w;
        cp2_word <= smdeg ? deg_word : {yq3, yq2, yq1, yq0};
        if (state != S_YTOX) begin
            cp_v   <= 1'b0;
            cp_t   <= 7'd0;
            cp_w   <= 7'd0;
            cp_end <= 1'b0;
        end else if (!cp_end) begin
            cp_v <= 1'b1;
            if (cp_v) begin
                if (cp_w == outc_m1[8:2]) begin
                    cp_w <= 7'd0;
                    cp_t <= cp_t + 7'd1;
                    if ({1'b0, cp_t} + 8'd1 == rows) begin
                        cp_v   <= 1'b0;
                        cp_end <= 1'b1;
                    end
                end else begin
                    cp_w <= cp_w + 7'd1;
                end
            end
        end
    end
    // OP_SMDEG（所有小於列最大值的元素其 exp() 皆為 0 的 softmax）：
    // 元素等於列最大值處 p = P[count]，其餘為 -128。
    // rmult[count] = {P 列的總和 [18:0], P[count] [7:0]}，
    // 由 CPU 依參考函式算出；count = rowcnt。
    wire       smdeg_c = (op_mode == OP_SMDEG);
    reg smdeg;
    always @(posedge clk) smdeg <= smdeg_c;
    reg  [7:0]  dg_max;
    wire [4:0]  cp_idx5 = {cp_t[6:4], cp_t[2:1]};
    wire [7:0]  cp_rmax = cp_t[3] ? (cp_t[0] ? rowmax_od1[cp_idx5] : rowmax_ev1[cp_idx5])
                                  : (cp_t[0] ? rowmax_od0[cp_idx5] : rowmax_ev0[cp_idx5]);
    wire [6:0]  cp_rcnt = cp_t[3] ? (cp_t[0] ? rowcnt_od1[cp_idx5] : rowcnt_ev1[cp_idx5])
                                  : (cp_t[0] ? rowcnt_od0[cp_idx5] : rowcnt_ev0[cp_idx5]);
    always @(posedge clk) begin
        dg_max <= cp_rmax;
        dg_ent <= rmult[f_ln1p ? ls_idx : cp_rcnt];
    end
    wire [7:0]  dg_b0 = (yq0 == dg_max) ? dg_ent[7:0] : 8'h80;
    wire [7:0]  dg_b1 = (yq1 == dg_max) ? dg_ent[7:0] : 8'h80;
    wire [7:0]  dg_b2 = (yq2 == dg_max) ? dg_ent[7:0] : 8'h80;
    wire [7:0]  dg_b3 = (yq3 == dg_max) ? dg_ent[7:0] : 8'h80;
    wire [31:0] deg_word = {dg_b3, dg_b2, dg_b1, dg_b0};
    // 寫入埠：STORE / YLOAD 運算元（一個 word）、requantize 的結果
    // （一個 byte；FC res_add：z，晚 11 個 cycle），或 MEAN 的結果
    // （store 的第 127 列，沒有任何工作會用到：rows <= 125；keep_y 時只寫 rowvec2）。
    wire        mn_y_we = mn_we && !f_keep_y;
    wire        y_wb    = y_we || ra_we || mn_y_we;
    wire [13:0] y_wa    = yl_we   ? {xw_t, xw_addr[6:0]}
                        : ra_we   ? {ra_t, ra_oc[8:2]}
                        : mn_y_we ? {7'd127, 2'b00, mn_wr[6:2]} : y_waddr;
    wire [1:0]  y_wl    = ra_we ? ra_oc[1:0] : mn_y_we ? mn_wr[1:0] : y_wlane;
    wire [7:0]  y_wd    = ra_we ? t31_d : mn_y_we ? mn_byte : q8_y;
    wire        y2_we   = y_we && f_2x;
    wire        y4_we   = y_we && f_4x;
    wire        yf4_we  = y_we && f_fc4;
    wire        yf2_we  = y_we && f_fc2;
    wire        raf2_we = ra_we && f_fc2;
    wire        ym_f2   = yf2_we || raf2_we;
    wire [6:0]  f2_t    = raf2_we ? ra_t  : q8_t;
    wire [8:0]  f2_oc   = raf2_we ? ra_oc : q8_oc;
    wire        f2_odd  = raf2_we ? ra_has_odd : q8_has_odd;
    wire [7:0]  f2_d0   = raf2_we ? t31_d  : q8_y;
    wire [7:0]  f2_d1   = raf2_we ? t31_d2 : q8_y2;
    wire        f4_swz  = q8_oc[1] ^ q8_t[3];
    wire        f4_b_ve = q8_4x && q8_has_3;
    wire        f4_b_vo = q8_4x && q8_has_4;
    wire        f4_lo_ve = f4_swz ? f4_b_ve  : 1'b1;
    wire        f4_lo_vo = f4_swz ? f4_b_vo  : q8_has_odd;
    wire [7:0]  f4_lo_d0 = f4_swz ? q8_y3_fc : q8_y;
    wire [7:0]  f4_lo_d1 = f4_swz ? q8_y4_fc : q8_y2;
    wire        f4_hi_ve = f4_swz ? 1'b1       : f4_b_ve;
    wire        f4_hi_vo = f4_swz ? q8_has_odd : f4_b_vo;
    wire [7:0]  f4_hi_d0 = f4_swz ? q8_y       : q8_y3_fc;
    wire [7:0]  f4_hi_d1 = f4_swz ? q8_y2      : q8_y4_fc;
    wire [1:0]  y_pl    = y_wl ^ {1'b0, y_wa[7]};
    wire        ym_we0  = yl_we || y4_we ||
                          (yf4_we ? (q8_oc[0] ? f4_lo_vo : f4_lo_ve)
                           : ym_f2 ? (f2_oc[1:0] == 2'd0 || (f2_oc[1:0] == 2'd1 && f2_odd))
                           : y2_we ? (y_wl == 2'd0)
                           : (y_wb && y_pl == 2'd0));
    wire        ym_we1  = yl_we || y4_we ||
                          (yf4_we ? (q8_oc[0] ? f4_lo_ve : f4_lo_vo)
                           : ym_f2 ? (f2_oc[1:0] == 2'd1 || (f2_oc[1:0] == 2'd0 && f2_odd))
                           : y2_we ? (y_wl == 2'd0)
                           : (y_wb && y_pl == 2'd1));
    wire        ym_we2  = yl_we || y4_we ||
                          (yf4_we ? (q8_oc[0] ? f4_hi_vo : f4_hi_ve)
                           : ym_f2 ? (f2_oc[1:0] == 2'd2 || (f2_oc[1:0] == 2'd3 && f2_odd))
                           : y2_we ? (y_wl == 2'd2)
                           : (y_wb && y_pl == 2'd2));
    wire        ym_we3  = yl_we || y4_we ||
                          (yf4_we ? (q8_oc[0] ? f4_hi_ve : f4_hi_vo)
                           : ym_f2 ? (f2_oc[1:0] == 2'd3 || (f2_oc[1:0] == 2'd2 && f2_odd))
                           : y2_we ? (y_wl == 2'd2)
                           : (y_wb && y_pl == 2'd3));
    wire [13:0] ym_wa_e = ym_f2 ? {f2_t[6:4], (yf4_we ?  f2_oc[1] : f2_t[3]), f2_t[2:1],  f2_oc[0], f2_oc[8:2]} : y_wa;
    wire [13:0] ym_wa_o = ym_f2 ? {f2_t[6:4], (yf4_we ?  f2_oc[1] : f2_t[3]), f2_t[2:1], ~f2_oc[0], f2_oc[8:2]} : y_wa;
    wire [13:0] ym_wa2  = ym_f2 ? {f2_t[6:4], (yf4_we ? ~f2_oc[1] : f2_t[3]), f2_t[2:1],  f2_oc[0], f2_oc[8:2]} : y_wa;
    wire [13:0] ym_wa3  = ym_f2 ? {f2_t[6:4], (yf4_we ? ~f2_oc[1] : f2_t[3]), f2_t[2:1], ~f2_oc[0], f2_oc[8:2]} : y_wa;
    wire [7:0]  ym_wd_e = yl_we  ? (y_wa[7] ? xw_data[15:8]  : xw_data[7:0])
                        : yf4_we ? (q8_oc[0] ? f4_lo_d1 : f4_lo_d0)
                        : ym_f2  ? (f2_oc[0] ? f2_d1 : f2_d0)
                        : y2_we  ? (y_wa[7] ? q8_y2 : q8_y) : y_wd;
    wire [7:0]  ym_wd_o = yl_we  ? (y_wa[7] ? xw_data[7:0]   : xw_data[15:8])
                        : yf4_we ? (q8_oc[0] ? f4_lo_d0 : f4_lo_d1)
                        : ym_f2  ? (f2_oc[0] ? f2_d0 : f2_d1)
                        : y2_we  ? (y_wa[7] ? q8_y  : q8_y2) : y_wd;
    wire [7:0]  ym_wd2  = yl_we  ? (y_wa[7] ? xw_data[31:24] : xw_data[23:16])
                        : yf4_we ? (q8_oc[0] ? f4_hi_d1 : f4_hi_d0)
                        : ym_f2  ? (f2_oc[0] ? f2_d1 : f2_d0)
                        : y4_we  ? (y_wa[7] ? q8_y4 : q8_y3)
                        : y2_we  ? (y_wa[7] ? q8_y2 : q8_y) : y_wd;
    wire [7:0]  ym_wd3  = yl_we  ? (y_wa[7] ? xw_data[23:16] : xw_data[31:24])
                        : yf4_we ? (q8_oc[0] ? f4_hi_d0 : f4_hi_d1)
                        : ym_f2  ? (f2_oc[0] ? f2_d0 : f2_d1)
                        : y4_we  ? (y_wa[7] ? q8_y3 : q8_y4)
                        : y2_we  ? (y_wa[7] ? q8_y  : q8_y2) : y_wd;
    reg  [13:0] y_raddr;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)                          ym_fc4_fmt <= 1'b0;
        else if (yf4_we)                     ym_fc4_fmt <= 1'b1;
        else if (yl_we || (y_we && !f_fc4) || ra_we) ym_fc4_fmt <= 1'b0;
    end
    always @(posedge clk) begin
        if (state == S_IDLE)       flat_n <= 17'd0;
        else if (y_we && f_flat)   flat_n <= flat_n + 17'd1;
    end
    always @(posedge clk) begin
        // 每個 word 依位址 bit 7 (= row[0]) 奇偶交換偶／奇 byte lane，
        // 使 f_fc2（同一拍寫同一通道的偶數列與奇數列）與 f_2x（同一拍寫同一列的兩個通道）
        // 都能無衝突地寫入不同的 byte-lane BRAM；f_fc4 再依 oc[1] ^ row[3] 交換高低對。
        if (ym_we0) ymem0[ym_wa_e] <= ym_wd_e;
        if (ym_we1) ymem1[ym_wa_o] <= ym_wd_o;
        if (ym_we2) ymem2[ym_wa2]  <= ym_wd2;
        if (ym_we3) ymem3[ym_wa3]  <= ym_wd3;
        ym0_q    <= ymem0[y_rd];
        ym1_q    <= ymem1[y_rd];
        ym2_q    <= ymem2[y_rd];
        ym3_q    <= ymem3[y_rd];
        y_rd7_q  <= y_rd[7];
        y_rd10_q <= ym_fc4_fmt && y_rd[10];
    end

    // ------------------------------------------------------------------
    // Residual store（rev 11）：與 Y store 同樣的 4 塊 byte-lane RAM。
    // 寫入：OP_YLOAD 的 word、OP_LNTAIL 的結果 byte（和寫 Y store 的是
    // 同一筆位址與資料）。讀取：res_add 收尾，位址 {token, oc/4}，早一個
    // cycle 送出（q7），資料在 q8 那拍。
    // ------------------------------------------------------------------
    (* ram_style = "block" *) reg [7:0] rmem0 [0:16383];
    (* ram_style = "block" *) reg [7:0] rmem1 [0:16383];
    (* ram_style = "block" *) reg [7:0] rmem2 [0:16383];
    (* ram_style = "block" *) reg [7:0] rmem3 [0:16383];
    wire        r_ld   = yl_we && (op_mode == OP_YLOAD);
    wire        r_we   = y_we && lntail;
    wire        r2_we  = y2_we && lntail;
    wire        r4_we  = y4_we && lntail;
    wire        rm_we0 = r_ld || r4_we || (r2_we ? (y_wl == 2'd0) : (r_we && y_pl == 2'd0));
    wire        rm_we1 = r_ld || r4_we || (r2_we ? (y_wl == 2'd0) : (r_we && y_pl == 2'd1));
    wire        rm_we2 = r_ld || r4_we || (r2_we ? (y_wl == 2'd2) : (r_we && y_pl == 2'd2));
    wire        rm_we3 = r_ld || r4_we || (r2_we ? (y_wl == 2'd2) : (r_we && y_pl == 2'd3));
    wire [13:0] rm_ra_e = {q7_t[6:1], f_fc2 ? q7_oc[0]  : q7_t[0], q7_oc[8:2]};
    wire [13:0] rm_ra_o = {q7_t[6:1], f_fc2 ? ~q7_oc[0] : q7_t[0], q7_oc[8:2]};
    always @(posedge clk) begin
        if (rm_we0) rmem0[y_wa] <= ym_wd_e;
        if (rm_we1) rmem1[y_wa] <= ym_wd_o;
        if (rm_we2) rmem2[y_wa] <= ym_wd2;
        if (rm_we3) rmem3[y_wa] <= ym_wd3;
        rq0 <= rmem0[rm_ra_e];
        rq1 <= rmem1[rm_ra_o];
        rq2 <= rmem2[rm_ra_e];
        rq3 <= rmem3[rm_ra_o];
    end

    // ------------------------------------------------------------------
    // Y 寫回。一般：每個 token 列寫 outc/4 個 beat 到 y_ptr + row*stride。
    // Flat：從 y_ptr 開始連續寫 (已存 byte 數)/4 個 beat。
    // burst 內透過 4 項 FIFO 預先讀取 Y store，所以只要 slave 準備好，
    // W 通道每個 cycle 都能拿到一個 beat。
    // ------------------------------------------------------------------
    localparam Y_IDLE = 3'd0, Y_ROW = 3'd1, Y_CALC = 3'd2, Y_AW = 3'd3,
               Y_SEND = 3'd4, Y_RESP = 3'd5;
    reg  [2:0]  y_state;
    reg  [31:0] y_row_addr;       // 目前這一列的位址
    reg  [31:0] y_addr;           // 下一個 burst 的位址
    reg  [14:0] y_left;           // 這一列剩餘的 beat 數
    reg  [8:0]  y_beats;          // 目前 burst 的 beat 數（1..256）
    reg  [8:0]  y_iss;            // 這個 burst 中尚待發出的 Y store 讀取數
    reg  [8:0]  y_sent;           // 尚待交給 W 通道的 beat 數
    reg  [13:0] y_k;              // 該列內的下一個 word
    reg  [31:0] yf [0:3];         // FIFO
    reg  [1:0]  yf_rd, yf_wr;
    reg  [2:0]  yf_cnt;
    reg         yw_go;
    reg         yw_done;
    reg         yw_fin;           // 自上次 yw_go 之後已看到 yw_done
    // wb_overlap：寫回器與運算同時開始，當 requantize 已存入第 r 列的
    // 最後一個元素 (rows_done > r) 時就處理該列。
    reg         ov_run;
    reg  [7:0]  rows_done;
    // 逐元素 pipeline 會在下一個 cycle 讀取 Y store
    wire        e_uses_y  = sm_mode || (f_ln_ysrc && !f_ln1p) ||
                            (!lntail && !f_tbl &&
                             (sel_a == SEL_STORE || sel_b == SEL_STORE));
    wire        e_rd_next = (state == S_EW) && e_take && e_uses_y && (ec[1:0] == 2'd0);
    wire       mean_wr_c = (op_mode == OP_MEAN);
    reg mean_wr;
    always @(posedge clk) mean_wr <= mean_wr_c;
    wire [8:0]  mean_words = ({1'b0, rows} + 9'd3) >> 2;
    reg  [14:0] y_contig_words;
    reg  [7:0]  y_wpr;                // 每列（或每個 head 的每列）的 word 數
    always @(posedge clk) begin
        y_wpr          <= f_fcsp ? y_stride[9:2] : outc[9:2];
        y_contig_words <= rows * y_wpr;
    end
    wire        y_contig  = !ov_run && !f_flat && !mean_wr && !ew_mode &&
                            (y_contig_words != 15'd0) &&
                            (y_stride == {22'd0, outc});
    reg  [6:0]  y_iss_r;
    // rev 22（f_fcov）：正在寫的 head 的第一個 word column，以及 flat 時
    // 「下一個 burst 需要的 word 都已存入 Y store」（打兩拍，y_wait 等它有效）
    reg  [6:0]  y_hcol;
    reg  [14:0] y_need;
    reg         y_av;
    reg  [2:0]  y_wait;
    reg  [8:0]  y_beats_q;            // y_beats_n，存一拍（見 y_calc2）
    // y_hcol / y_row 只在 Y_IDLE、Y_RESP 改變，到下一次 Y_RESP 至少隔四個
    // cycle（Y_ROW、Y_CALC、Y_AW、Y_SEND），所以比較結果可以先存一拍（115 MHz）
    reg         y_hlast, y_rlast;
    always @(posedge clk) begin
        y_hlast <= ({1'b0, y_hcol} + y_stride[9:2] == outc[9:2]);
        y_rlast <= (y_row + 8'd1 == rows);
    end
    always @(posedge clk) begin
        y_need <= {1'b0, y_k} + {6'd0, y_beats_q};
        y_av   <= (flat_n[16:2] >= y_need);
        y_wait <= (y_state != Y_CALC) ? 3'd0 : (y_wait == 3'd4) ? 3'd4 : y_wait + 3'd1;
    end
    wire        y_go_ok = !(f_fcov && !f_fcsp) || (y_av && y_wait == 3'd4);

    wire [10:0] y_to_4k   = 11'd1024 - {1'b0, y_addr[11:2]};
    wire [10:0] y_cap     = (y_to_4k > 11'd256) ? 11'd256 : y_to_4k;
    wire [8:0]  y_beats_n = (y_left < {4'd0, y_cap}) ? y_left[8:0] : y_cap[8:0];
    // 125 MHz：burst 長度先存一拍，Y_CALC 因此停兩個 cycle
    reg         y_calc2;
    always @(posedge clk) begin
        y_beats_q <= y_beats_n;
        y_calc2   <= (y_state == Y_CALC) && !y_calc2;
    end
    wire [2:0]  y_inflight = yf_cnt + {2'd0, ya_v} + {2'd0, yd_v};
    wire        y_issue   = (y_state == Y_SEND) && (y_iss != 9'd0) &&
                            (y_inflight < 3'd4) && !e_rd_next;
    wire        y_push    = yd_v;
    wire        y_pop     = (yf_cnt != 3'd0) && (!m_wvalid || m_wready);
    wire        y_last_ok = m_wvalid && m_wready && m_wlast;
    assign m_bready = 1'b1;

    always @(posedge clk) begin
        if (y_push) yf[yf_wr] <= {yq3, yq2, yq1, yq0};
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            y_state   <= Y_IDLE;
            m_awvalid <= 1'b0;
            m_wvalid  <= 1'b0;
            m_wlast   <= 1'b0;
            yw_done   <= 1'b0;
            yw_fin    <= 1'b0;
            ya_v      <= 1'b0;
            yd_v      <= 1'b0;
            yf_cnt    <= 3'd0;
            yf_rd     <= 2'd0;
            yf_wr     <= 2'd0;
        end else begin
            yw_done <= 1'b0;
            if (yw_go)        yw_fin <= 1'b0;
            else if (yw_done) yw_fin <= 1'b1;

            // 預讀 pipeline 與 FIFO（只在 Y_SEND 時動作）
            ya_v <= y_issue;
            yd_v <= ya_v;
            if (y_issue) begin
                y_raddr <= f_flat   ? y_k
                         : mean_wr  ? {7'd127, y_k[6:0]}
                         : f_fcsp   ? {y_iss_r, y_hcol + y_k[6:0]}
                         : y_contig ? {y_iss_r, y_k[6:0]}
                         :            {y_row[6:0], y_k[6:0]};
                if (y_contig || f_fcsp) begin
                    if ({1'b0, y_k[6:0]} + 8'd1 == (f_fcsp ? y_stride[9:2] : outc[9:2])) begin
                        y_k     <= 14'd0;
                        y_iss_r <= y_iss_r + 7'd1;
                    end else begin
                        y_k     <= y_k + 14'd1;
                    end
                end else begin
                    y_k <= y_k + 14'd1;
                end
                y_iss <= y_iss - 9'd1;
            end
            if (y_push) yf_wr <= yf_wr + 2'd1;
            if (y_pop) begin
                m_wdata  <= yf[yf_rd];
                m_wvalid <= 1'b1;
                m_wlast  <= (y_sent == 9'd1);
                yf_rd    <= yf_rd + 2'd1;
                y_sent   <= y_sent - 9'd1;
            end else if (m_wvalid && m_wready) begin
                m_wvalid <= 1'b0;
                m_wlast  <= 1'b0;
            end
            yf_cnt <= yf_cnt + {2'd0, y_push} - {2'd0, y_pop};

            case (y_state)
                Y_IDLE: if (yw_go) begin
                    y_row      <= 8'd0;
                    y_row_addr <= y_ptr;
                    y_hcol     <= 7'd0;
                    y_state    <= Y_ROW;
                end
                Y_ROW: if (!ov_run || rows_done > y_row || (f_ysrc && !f_tbl) ||
                           (f_fcov && !f_fcsp)) begin
                    y_addr  <= y_row_addr;
                    y_left  <= f_fcov   ? y_contig_words
                             : f_flat   ? flat_n[16:2]
                             : y_contig ? y_contig_words
                             : mean_wr  ? {6'd0, mean_words}
                             :            {7'd0, outc[9:2]};
                    y_k     <= 14'd0;
                    y_iss_r <= 7'd0;
                    y_state <= Y_CALC;
                end
                Y_CALC: if (y_go_ok && y_calc2) begin
                    y_beats   <= y_beats_q;
                    y_iss     <= y_beats_q;
                    y_sent    <= y_beats_q;
                    m_awaddr  <= y_addr;
                    m_awlen   <= y_beats_q[7:0] - 8'd1;
                    m_awvalid <= 1'b1;
                    y_state   <= Y_AW;
                end
                Y_AW: if (m_awready) begin
                    m_awvalid <= 1'b0;
                    y_state   <= Y_SEND;
                end
                Y_SEND: if (y_last_ok) begin
                    y_left  <= y_left - {6'd0, y_beats};
                    y_addr  <= y_addr + {21'd0, y_beats, 2'b00};
                    y_state <= Y_RESP;
                end
                Y_RESP: if (m_bvalid) begin
                    if (y_left != 15'd0) begin
                        y_state <= Y_CALC;            // 該列還沒結束
                    end else if (f_fcsp && !y_hlast) begin
                        y_row      <= y_row + 8'd1;     // 下一個 head，位址接著上一個
                        y_row_addr <= y_addr;
                        y_hcol     <= y_hcol + y_stride[8:2];
                        y_state    <= Y_ROW;
                    end else if (f_fcsp || f_flat || y_contig || mean_wr || y_rlast) begin
                        yw_done <= 1'b1;
                        y_state <= Y_IDLE;
                    end else begin
                        y_row      <= y_row + 8'd1;
                        y_row_addr <= y_row_addr + y_stride;
                        y_state    <= Y_ROW;
                    end
                end
                default: y_state <= Y_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------------
    // 序列器
    // ------------------------------------------------------------------
    reg [4:0] drain;      // 讓 requantize pipeline 排空
    // 與逐元素運算重疊進行的寫回 (FLAGS.wb_overlap)
    wire ov_en = f_wbov && !f_keep_y &&
                 (op_mode == OP_ADD || (SUB_EN && op_mode == OP_SUB) ||
                  (SQD_EN && op_mode == OP_SQDIFF) ||
                  op_mode == OP_MUL || lntail);
    // 最後一個元素已存入的列數（逐元素運算）
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)       rows_done <= 8'd0;
        else if (state == S_IDLE || e_start) rows_done <= 8'd0;
        else if (q8_v && ew_mode && q8_oc_l)
                          rows_done <= rows_done + 8'd1;
        else if (fc_head_done)                        // f_fcsp：已完成的 head 數
                          rows_done <= rows_done + 8'd1;
    end
    // f_fcsp：目前這個 head 的最後一個通道
    reg  [8:0] hd_last;
    wire       fc_head_done = q8_v && f_fcsp && q8_last_t && (q8_oc == hd_last);
    always @(posedge clk) begin
        if (state == S_IDLE)   hd_last <= y_stride[8:0] - 9'd1;
        else if (fc_head_done) hd_last <= hd_last + y_stride[8:0];
    end

    wire q_pipe_busy = q0_v || q1_v || q2_v || q3_v || q4_v || q5_v || q6_v || q7_v || q8_v ||
                       xw_en || rw_en || rw_last || rs_q_v || rp_ev_we || rp_od_we || rsum_we_q ||
                       tie_v_q;
    wire wfin_busy   = fin_pending || ser_active || s1_v || s2_v ||
                       p0_v || p1_v || p2_v || p3_v || p4_v || p5_v || p6_cap_ctrl ||
                       ew_busy || (|ra_sr) || q_pipe_busy;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state   <= S_IDLE;
            done    <= 1'b0;
            rd_go   <= 1'b0;
            yw_go   <= 1'b0;
            e_start <= 1'b0;
            ov_run  <= 1'b0;
        end else begin
            done    <= 1'b0;
            rd_go   <= 1'b0;
            yw_go   <= 1'b0;
            e_start <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    load_x_r <= start_load_x;
                    if (start_vload) begin              // 填入小記憶體
                        rd_base  <= vl_ptr;
                        rd_total <= {9'd0, vl_cnt};
                        rd_go    <= 1'b1;
                        state    <= S_VLOAD;
                    end else if (op_mode == OP_YTOX || op_mode == OP_SMDEG) begin
                        state    <= S_YTOX;             // Y store -> X store
                    end else if (op_mode == OP_MEAN) begin
                        state    <= S_MEAN;
                    end else if (!ew_mode) begin
                        if (no_bias) begin
                            if (start_load_x) begin
                                rd_base  <= x_ptr;
                                rd_total <= x_beats;
                                rd_go    <= 1'b1;
                                state    <= S_XLOAD;
                            end else if (f_outer) begin
                                state    <= S_OUTER;
                            end else begin
                                rd_base  <= w_ptr;
                                rd_total <= w_beats;
                                rd_go    <= 1'b1;
                                yw_go    <= f_fcov;
                                ov_run   <= f_fcov;
                                state    <= S_WSTREAM;
                            end
                        end else begin
                            rd_base  <= b_ptr;
                            rd_total <= {10'd0, outc};      // 每個通道一個 32-bit bias
                            rd_go    <= 1'b1;
                            state    <= S_BIAS;
                        end
                    end else if (start_load_x) begin    // 先載入 STORE 運算元
                        rd_base  <= x_ptr;
                        rd_total <= x_beats;
                        rd_go    <= 1'b1;
                        state    <= S_XLOAD;
                    end else begin
                        rd_base  <= w_ptr;              // STREAM 運算元（若有的話）
                        rd_total <= w_beats;
                        rd_go    <= ew_stream && !f_ew_gather;
                        e_start  <= 1'b1;
                        yw_go    <= ov_en;
                        ov_run   <= ov_en;
                        state    <= S_EW;
                    end
                end
                // rd_base / rd_total 每個 cycle 都載入（reader 只在 rd_go 那個
                // cycle 取值），所以它們的 enable 不必等 rd_idle（115 MHz）
                S_BIAS: begin
                  rd_base  <= load_x_r ? x_ptr   : w_ptr;
                  rd_total <= load_x_r ? x_beats : w_beats;
                  if (rd_idle) begin
                    if (load_x_r) begin
                        rd_go    <= 1'b1;
                        state    <= S_XLOAD;
                    end else if (f_outer) begin
                        state    <= S_OUTER;
                    end else begin
                        rd_go    <= 1'b1;
                        yw_go    <= f_fcov;
                        ov_run   <= f_fcov;
                        state    <= S_WSTREAM;
                    end
                  end
                end
                S_OUTER: if (o_all_done && rd_idle) begin
                    drain <= 5'd1;
                    state <= S_WFIN;
                end
                // reader 停下時最後一個 beat 還在拆解中，
                // 所以要等序列化器（以及寫入 pipeline）清空。
                S_XLOAD: begin
                  rd_base  <= w_ptr;
                  rd_total <= w_beats;
                  if (rd_idle && !bs_valid && !xw_en) begin
                    if (op_mode == OP_YLOAD) begin      // 只做 Y store 載入
                        state   <= S_DONE;
                    end else if (ew_mode) begin
                        rd_go   <= ew_stream && !f_ew_gather;
                        e_start <= 1'b1;
                        yw_go   <= ov_en;
                        ov_run  <= ov_en;
                        state   <= S_EW;
                    end else begin
                        rd_go  <= 1'b1;
                        yw_go  <= f_fcov;
                        ov_run <= f_fcov;
                        state  <= S_WSTREAM;
                    end
                  end
                end
                // 逐元素模式：所有元素都已發出，且串流資料已全部用完
                S_EW: if (!e_active && !e_start &&
                          (!f_ew_gather || (eg_row == rows && !eg_rd_go)) &&
                          rd_idle && !bs_valid) begin
                    drain <= 5'd1;
                    state <= S_WFIN;
                end
                S_WSTREAM: if (rd_idle && (f_wcomp ? (wc_done && !wc_r1_v && !wc_d1_v &&
                                                      !wc_d1_more && wc_ocnt == 2'd0)
                                                   : !bs_valid)) begin
                    drain <= 5'd1;
                    state <= S_WFIN;
                end
                S_WFIN: begin
                    // 當所有運算、requantize 與寫入暫存器皆已排空後即可完成
                    if (wfin_busy) begin
                        drain <= 5'd1;
                    end else if (drain != 5'd0) begin
                        drain <= drain - 5'd1;
                    end else if (ov_run) begin
                        state <= S_YWRITE;              // 已經在寫回中
                    end else if ((ROWSUM_EN && op_mode == OP_ROWSUM) || sm_mode || f_keep_y || f_tox) begin
                        state <= S_DONE;                // 沒有需要寫回的資料
                    end else begin
                        yw_go <= 1'b1;
                        state <= S_YWRITE;
                    end
                end
                S_YWRITE: if ((yw_done || (yw_fin && !yw_go)) && !tp_v && !tp_s_v && !rsum_we_q) begin
                    ov_run <= 1'b0;
                    state  <= S_DONE;
                end
                S_MEAN: if (mn_done) begin
                    if (f_keep_y) begin
                        state <= S_DONE;
                    end else begin
                        yw_go <= 1'b1;
                        state <= S_YWRITE;
                    end
                end
                S_VLOAD:  if (rd_idle && !vw_we) state <= S_DONE;
                // 最後一個 word 在發出後三個 cycle 寫入
                S_YTOX:   if (cp_end && !cp_v && !cp1_v && !cp2_v && !xw_en) state <= S_DONE;
                S_DONE: begin
                    done  <= 1'b1;
                    state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
`ifndef SYNTHESIS
    // 工作期間（含啟動那一拍）暫存的模式旗標必須等於即時解碼的值
    always @(posedge clk) begin
        if (rst_n && (state != S_IDLE || start) &&
            ((f_flat !== f_flat_c) ||
             (f_tox !== f_tox_c) ||
             (f_lnx !== f_lnx_c) ||
             (f_csx !== f_csx_c) ||
             (f_resadd !== f_resadd_c) ||
             (f_bcast !== f_bcast_c) ||
             (f_2x !== f_2x_c) ||
             (f_4x !== f_4x_c) ||
             (f_ysrc !== f_ysrc_c) ||
             (f_ln_ysrc !== f_ln_ysrc_c) ||
             (f_fcov !== f_fcov_c) ||
             (f_fcsp !== f_fcsp_c) ||
             (f_tbl !== f_tbl_c) ||
             (f_tbl_keep !== f_tbl_keep_c) ||
             (f_fc2 !== f_fc2_c) ||
             (f_fc4 !== f_fc4_c) ||
             (f_fc4_rq !== f_fc4_c) ||
             (f_compact_x !== f_compact_x_c) ||
             (f_outer !== f_outer_c) ||
             (lntail !== lntail_c) ||
             (ew_mode !== ew_mode_c) ||
             (ew_mode_x !== ew_mode_x_c) ||
             (ew_stream !== ew_stream_c) ||
             (no_bias !== no_bias_c) ||
             (f_ew_gather !== f_ew_gather_c) ||
             (smdeg !== smdeg_c) ||
             (mean_wr !== mean_wr_c))) begin
            $display("npu_fc: a registered mode flag differs from its decode at %0t", $time);
            $fatal;
        end
        if (rst_n && p6_cap_ctrl && ser_active) begin
            $display("npu_fc: p6_cap fired while ser_active is still high at %0t", $time);
            $fatal;
        end
        if (rst_n && (vw_a_we || cfg_ln_we) &&
            (state != S_IDLE && state != S_VLOAD && state != S_DONE)) begin
            $display("npu_fc: delayed table/ln cfg write overlapped active state %0d at %0t",
                     state, $time);
            $fatal;
        end
        if (rst_n && state == S_OUTER && oar_st == OAR_SCAN && (oar_last !== (oar_idx + 12'd1 == act_cnt))) begin
            $display("npu_fc: oar_last mismatch at %0t (oar_idx=%0d act_cnt=%0d oar_last=%b)",
                     $time, oar_idx, act_cnt, oar_last);
            $fatal;
        end
    end
`endif
endmodule
