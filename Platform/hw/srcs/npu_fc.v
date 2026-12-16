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
    input             [31:0] xlo,     // lane lo：權重 0..3 對應的 x byte
    input             [31:0] xhi,     // lane hi 的 x byte
    input      signed [7:0]  w0,      // 權重（0 = 未使用）
    input      signed [7:0]  w1,
    input      signed [7:0]  w2,
    input      signed [7:0]  w3,
    input                    v,       // x/w 有效
    input                    first,   // 一列的第一個元素：重新開始累加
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
    // 每一對都保有自己一份控制位元：它們要致能旁邊 56 個 accumulator
    // bit。（若合併成所有 pair 共用的一個暫存器，就必須在一個 cycle 內
    // 跨越整個陣列。）
    (* dont_touch = "true" *) reg v1, v2, v3, v4, f1, f2, f3, f4;
    wire signed [16:0] l01 = q01[16:0];
    wire signed [16:0] l23 = q23[16:0];
    wire signed [16:0] h01 = q01[33:17];
    wire signed [16:0] h23 = q23[33:17];
    always @(posedge clk) begin
        ad0 <= {xhi[7:0],   9'd0, ~xlo[7],  xlo[6:0]};
        ad1 <= {xhi[15:8],  9'd0, ~xlo[15], xlo[14:8]};
        ad2 <= {xhi[23:16], 9'd0, ~xlo[23], xlo[22:16]};
        ad3 <= {xhi[31:24], 9'd0, ~xlo[31], xlo[30:24]};
        b0  <= w0;  b1 <= w1;  b2 <= w2;  b3 <= w3;
        m0  <= ad0 * b0;  m1 <= ad1 * b1;  m2 <= ad2 * b2;  m3 <= ad3 * b3;
        q01 <= m0 + m1;
        q23 <= m2 + m3;
        s_lo <= l01 + l23;
        s_hi <= h01 + h23 + $signed({18'd0, q01[16]}) + $signed({18'd0, q23[16]});
        v1 <= v;   v2 <= v1;  v3 <= v2;  v4 <= v3;
        f1 <= first;  f2 <= f1;  f3 <= f2;  f4 <= f3;
        if (v4) begin
            a_lo <= f4 ? {{9{s_lo[18]}}, s_lo} : a_lo + {{9{s_lo[18]}}, s_lo};
            a_hi <= f4 ? {{9{s_hi[18]}}, s_hi} : a_hi + {{9{s_hi[18]}}, s_hi};
        end
    end
endmodule

// 不用 DSP48E1 的兩條 lane（DSP 不夠每一對都用）：八個用一般邏輯做的
// 小乘法器，時序相同。這裡兩條 lane 都是一般數值：
// acc_lo = w * lo 的總和。
module npu_mac_pair_lut (
    input                    clk,
    input             [31:0] xlo,
    input             [31:0] xhi,
    input      signed [7:0]  w0,
    input      signed [7:0]  w1,
    input      signed [7:0]  w2,
    input      signed [7:0]  w3,
    input                    v,
    input                    first,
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
    (* dont_touch = "true" *) reg v1, v2, v3, v4, f1, f2, f3, f4;
    always @(posedge clk) begin
        xl0 <= xlo[7:0];  xl1 <= xlo[15:8];  xl2 <= xlo[23:16];  xl3 <= xlo[31:24];
        xh0 <= xhi[7:0];  xh1 <= xhi[15:8];  xh2 <= xhi[23:16];  xh3 <= xhi[31:24];
        b0  <= w0;  b1 <= w1;  b2 <= w2;  b3 <= w3;
        ml0 <= xl0 * b0;  ml1 <= xl1 * b1;  ml2 <= xl2 * b2;  ml3 <= xl3 * b3;
        mh0 <= xh0 * b0;  mh1 <= xh1 * b1;  mh2 <= xh2 * b2;  mh3 <= xh3 * b3;
        ql01 <= ml0 + ml1;  ql23 <= ml2 + ml3;
        qh01 <= mh0 + mh1;  qh23 <= mh2 + mh3;
        s_lo <= ql01 + ql23;
        s_hi <= qh01 + qh23;
        v1 <= v;   v2 <= v1;  v3 <= v2;  v4 <= v3;
        f1 <= first;  f2 <= f1;  f3 <= f2;  f4 <= f3;
        if (v4) begin
            a_lo <= f4 ? {{10{s_lo[17]}}, s_lo} : a_lo + {{10{s_lo[17]}}, s_lo};
            a_hi <= f4 ? {{10{s_hi[17]}}, s_hi} : a_hi + {{10{s_hi[17]}}, s_hi};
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
    wire signed [63:0] r4_trunc  = r4_n[63] ? (r4_n + 64'sd2147483647) : r4_n;
    wire        [31:0] rd_mask   = (32'd1 << rshift) - 32'd1;
    wire        [31:0] rd_rem    = r5_h & rd_mask;
    wire        [31:0] rd_thr    = (rd_mask >> 1) + {31'd0, r5_h[31]};
    wire signed [31:0] rd_shift  = r5_h >>> rshift;
    wire signed [31:0] r6_off    = r6_r + {{23{out_off[8]}}, out_off};
    wire signed [31:0] act_min_x = {{24{act_min[7]}}, act_min};
    wire signed [31:0] act_max_x = {{24{act_max[7]}}, act_max};
    always @(posedge clk) begin
        r4_n <= r3_w + nudge;
        r5_h <= r4_trunc[62:31];
        r6_r <= rd_shift + ((rd_rem > rd_thr) ? 32'sd1 : 32'sd0);
        y    <= (r6_off < act_min_x) ? act_min
              : (r6_off > act_max_x) ? act_max
              : r6_off[7:0];
    end
endmodule

module npu_fc #(
    parameter LUT_PAIRS = 12             // 沒有 DSP48E1 的 MAC pair 數（rev 10：讓 DSP 給 lane 2）
) (
    input             clk,
    input             rst_n,

    // 設定暫存器（每道自訂指令寫一個）
    input             cfg_we,
    input      [5:0]  cfg_idx,
    input      [31:0] cfg_data,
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
    input             start,
    input             start_load_x,
    // start_vload = 1：不執行 block，而是從 vl_ptr 讀 vl_cnt 個 word，
    // 從索引 0 開始寫入小記憶體 vl_sel
    input             start_vload,
    input      [3:0]  vl_sel,
    input      [10:0] vl_cnt,
    input      [31:0] vl_ptr,
    output            busy,
    output reg        done,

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
    localparam SEL_STREAM = 2'd0, SEL_STORE = 2'd1, SEL_ROW = 2'd2,
               SEL_COL = 2'd3;

    reg [31:0] x_ptr, w_ptr, b_ptr, y_ptr;
    reg [7:0]  rows;                 // 1..125
    reg [11:0] accum;                // 每列權重的 byte 數，4 的倍數，<= 2048
    reg [11:0] accum_m1;             // accum - 1，先暫存起來給 stream 比較用
    reg [9:0]  outc;                 // 此 block 的輸出通道數，4 的倍數，<= 512
    reg [9:0]  outc_m1;              // （逐元素模式：outc 為 column 數）
    reg [3:0]  op_mode;
    reg [1:0]  sel_a, sel_b;
    reg signed [8:0] mul_off1, mul_off2;
    reg signed [8:0] w_off;          // 加到每個串流進來的權重 byte 上
    reg [1:0]  x_skip;               // x stream 開頭要丟掉的 byte 數
    reg [13:0] flags;                // {wcomp, tbl, ysrc, sq2, x_bcast, res_add, wb_overlap,
                                     //  xblk[1:0], to_x, flat, 結果留在 store, 追蹤列最大值, postlut}
    wire       f_postlut  = flags[0];
    wire       f_maxtrack = flags[1];
    wire       f_keep_y   = flags[2];
    wire       f_flat     = flags[3] && (op_mode == OP_FC);
    wire       f_tox      = flags[4] && (op_mode == OP_FC);
    // LayerNorm 尾段搭配 to_x（rev 7）：y 也寫進 X store，作為讀取它的
    // FULLY_CONNECTED 層的 x，同時照常寫回記憶體
    wire       f_lnx      = flags[4] && (op_mode == OP_LNTAIL);
    wire [1:0] f_xblk     = flags[6:5];
    // 逐元素模式：每個輸出列一完成就立刻寫回
    wire       f_wbov     = flags[7];
    // FC：收尾時做 residual ADD，z = rq4(tab1[y] + tab2[res])，residual
    // 事先已在 Y store（OP_YLOAD），z 直接覆寫上去
    wire       f_resadd   = flags[8] && (op_mode == OP_FC);
    // FC（rev 8）：x 只有一列，同時載入每條 lane（X_BEATS = accum / 4）：
    // 所有 `rows` 個輸出都是這一列的結果，相當於各列完全相同的 tensor
    wire       f_bcast    = flags[9] && (op_mode == OP_FC);
    // 兩條 lane（rev 9 SQDIFF 只要列總和時；rev 10 加上 LNTAIL）：每個 cycle
    // 取同一列的兩個 column，奇數 column 走 lane 2（見 lane 2 那一段）。
    // 需要 outc 為偶數。
    wire       f_2x       = flags[10] && (op_mode == OP_SQDIFF || op_mode == OP_LNTAIL);
    // rev 12：只要列總和的 SQDIFF，STORE 運算元留在 Y store 不被結果覆寫，
    // 並在同一趟把它寫回記憶體（搭配 wb_overlap；每一列一開始就能寫回）
    // rev 14：搭配 keep_y 時不寫回 DDR，改在晶片內直接掃描 Y store 查表加總；
    // OP_LNTAIL 搭配 flags[11] (f_ln_ysrc) 則直接從 Y store 讀取 x，省去 DDR 往返。
    wire       f_ysrc     = flags[11] && (op_mode == OP_SQDIFF);
    wire       f_ln_ysrc  = flags[11] && lntail;
    // rev 13：ysrc 的 SQDIFF 另一個運算元是「每列一個值」，所以同一列裡
    // 每個元素的結果只由它自己的值決定。每一列先用兩條 lane 把 256 個值的
    // 結果算成一張表（128 個 cycle），STORE 運算元寫回（或 rev 14 內部掃描）時
    // 每個 word 經過查表、加總成列總和：一列 cols 個元素只做 256 次 requantize，
    // Y store 的讀取埠整個留給寫回／掃描。兩張表輪流用（列號的奇偶）。
    wire       f_tbl      = flags[12] && f_ysrc && f_2x;
    wire       f_tbl_keep = f_tbl && f_keep_y;
    // rev 15：一般 FC（非 flat、非 res_add）一次排空兩個 token（偶數走主 requant，
    // 奇數走閒置的 u_rq5）
    wire       f_fc2      = (op_mode == OP_FC) && !f_flat && !f_resadd;
    // rev 17：四路並行 Canonical Huffman 無損權重串流解碼
    wire       f_wcomp    = flags[13] && (op_mode == OP_FC);
    reg  [8:0] x_base;
    reg  [8:0] xw_base;
    reg  [6:0] ew_rbase;
    reg signed [19:0] cs_vterm;
    reg signed [9:0]  cs_pterm;
    wire       sm_mode    = (op_mode == OP_SMSUM) || (op_mode == OP_SMOUT);
    wire       sm_out     = (op_mode == OP_SMOUT);
    reg [31:0] y_stride;             // 相鄰兩個 y 列之間的 byte 數
    reg signed [8:0]  in_off;
    reg [31:0] out_mult;             // 0 .. 2^31-1
    reg [4:0]  out_rshift;
    reg signed [8:0]  out_off;
    reg signed [7:0]  act_min, act_max;
    reg [19:0] x_beats, w_beats;     // rows*accum/4, outc*accum/4
    // LayerNorm 尾段，stage 1..4（stage 5 使用上面的暫存器）
    reg [31:0] l1_mult, l2_mult, l3_mult, l4_mult;
    reg [29:0] l1_misc, l2_misc, l3_misc, l4_misc;
    reg [17:0] l1_offs, l2_offs, l3_offs;
    wire       lntail = (op_mode == OP_LNTAIL);
    reg        rd_two;               // 允許同時兩個未完成的讀取 burst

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
                CFG_FLAGS:    flags    <= cfg_data[13:0];
                CFG_YSTRIDE: y_stride   <= cfg_data;
                CFG_IN_OFF:  in_off     <= cfg_data[8:0];
                CFG_MULT:    out_mult   <= cfg_data;
                CFG_RSHIFT:  out_rshift <= cfg_data[4:0];
                CFG_OUT_OFF: out_off    <= cfg_data[8:0];
                CFG_ACT_MIN: act_min    <= cfg_data[7:0];
                CFG_ACT_MAX: act_max    <= cfg_data[7:0];
                CFG_X_BEATS: x_beats    <= cfg_data[19:0];
                CFG_W_BEATS: w_beats    <= cfg_data[19:0];
                CFG_L1:        l1_mult <= cfg_data;
                CFG_L1 + 6'd1: l1_misc <= cfg_data[29:0];
                CFG_L1 + 6'd2: l1_offs <= cfg_data[17:0];
                CFG_L2:        l2_mult <= cfg_data;
                CFG_L2 + 6'd1: l2_misc <= cfg_data[29:0];
                CFG_L2 + 6'd2: l2_offs <= cfg_data[17:0];
                CFG_L3:        l3_mult <= cfg_data;
                CFG_L3 + 6'd1: l3_misc <= cfg_data[29:0];
                CFG_L3 + 6'd2: l3_offs <= cfg_data[17:0];
                CFG_L4:        l4_mult <= cfg_data;
                CFG_L4 + 6'd1: l4_misc  <= cfg_data[29:0];
                CFG_RD_MODE:   rd_two   <= cfg_data[0];
                CFG_CS_VTERM:  cs_vterm <= cfg_data[19:0];
                CFG_CS_PTERM:  cs_pterm <= cfg_data[9:0];
                default: ;
            endcase
        end
    end

    // ------------------------------------------------------------------
    // 主控序列器 (main sequencer)
    // ------------------------------------------------------------------
    localparam S_IDLE = 4'd0, S_BIAS = 4'd1, S_XLOAD = 4'd2, S_WSTREAM = 4'd3,
               S_WFIN = 4'd4, S_YWRITE = 4'd5, S_DONE = 4'd6, S_EW = 4'd7,
               S_VLOAD = 4'd8, S_YTOX = 4'd9, S_MEAN = 4'd10;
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
    reg  [1:0]  r_out;        // 已請求但尚未完全收到的 burst 數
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
    assign m_rready = (r_out != 2'd0) && !rf_cnt[6];
    wire axi_fire   = m_rready && m_rvalid;           // 匯流排 -> FIFO
    wire ar_fire    = m_arvalid && m_arready;
    wire last_fire  = axi_fire && m_rlast;
    wire beat_ready;                                  // 使用端可以接收一個 beat
    wire beat_fire  = rf_valid && beat_ready;         // FIFO -> 使用端
    // 沒有請求、沒有在途資料、也沒有緩衝資料
    wire rd_idle    = (r_state == R_IDLE) && !rd_go && (r_out == 2'd0) && !rf_valid;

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
            r_out     <= 2'd0;
            m_arvalid <= 1'b0;
        end else begin
            r_out <= r_out + {1'b0, ar_fire} - {1'b0, last_fire};
            case (r_state)
                R_IDLE: if (rd_go) begin
                    r_addr  <= rd_base;
                    r_left  <= rd_total;
                    r_state <= R_CALC;
                end
                R_CALC: if (r_out == 2'd0 || (rd_two && r_out == 2'd1)) begin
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
    reg  [4:0]  wc_req_cnt;
    wire        ser_phase = (state == S_XLOAD) ||
                            ((state == S_WSTREAM) && !f_wcomp) ||
                            (state == S_EW);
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
    assign beat_ready = (state == S_BIAS || state == S_VLOAD) ? 1'b1
                      : wc_phase  ? (wc_req_cnt != 5'd0)
                      : ser_phase ? (bcnt_after <= 4'd4)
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
    reg  [8:0]  bias_raddr;
    reg  [31:0] bias_q;
    always @(posedge clk) begin
        if (state == S_BIAS && beat_fire) bias_mem[bias_wi] <= rf_data;
        bias_q <= bias_mem[bias_raddr];
    end
    always @(posedge clk) begin
        if (state == S_IDLE) bias_wi <= 9'd0;
        else if (state == S_BIAS && beat_fire) bias_wi <= bias_wi + 9'd1;
    end

    // ------------------------------------------------------------------
    // X store：載入（row-major 串流 -> 每個 token 一塊 RAM）
    // ------------------------------------------------------------------
    // requantize 的輸出 stage（宣告在這裡：它也會寫入 X store）
    reg               q8_v;
    reg  [6:0]        q8_t;
    reg  [8:0]        q8_oc;
    reg  [7:0]        q8_y;
    reg  signed [7:0] q8_y2;            // lane 2 的結果（f_2x，column q8_oc + 1）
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
    (* max_fanout = 32 *) reg [31:0] xw_data;
    (* max_fanout = 32 *) reg [31:0] xw_data_odd;
    reg              q8_has_odd;        // f_fc2：q8_t + 1 < rows（奇數 token 有效）
    reg              q8_last_t;         // 此 cycle 為該輸出通道最後一批 token
    wire             ew_mode_x = (op_mode != OP_FC);   // （ew_mode，宣告在下方）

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
    wire             q8x = q8_v && (f_tox || f_lnx);  // 結果寫入 X store
    wire       [7:0] q8x_odd = f_2x ? q8_y2 : q8_y;   // 奇數 byte：兩條 lane 時是 lane 2
    wire      [31:0] q8_w_ev = {q8x_odd, q8_y, q8x_odd, q8_y};
    wire      [31:0] q8_w_od = (f_tox && f_fc2) ? {4{q8_y2}} : q8_w_ev;
    wire       [8:0] q8x_base = {f_xblk, 7'd0} | xw_base;
    always @(posedge clk) begin
        // FC：x stream 寫入 X store。逐元素模式：STORE 運算元寫入 Y store，
        // 運算時從那裡讀，並把結果覆寫上去。SMOUT 把 requantize 的輸出
        // （softmax 結果）逐 byte 寫進 X store；FC 搭配 to_x 時也同樣處理
        // 它的結果。OP_YTOX 則複製 Y store 的 word。
        xw_en     <= sm_out ? q8_v : (q8x || x_store || cp2_v);
        xw_lane   <= sm_out ? (q8_v ? ({{(LANES-1){1'b0}}, 1'b1} << q8_t) : {LANES{1'b0}})
                   : q8x   ? ({{(LANES-2){1'b0}}, (f_fc2 && q8_has_odd), 1'b1} << q8_t)
                   : cp2_v ? ({{(LANES-1){1'b0}}, 1'b1} << cp2_t)
                   : (x_store && !ew_mode_x) ? (f_bcast ? {LANES{1'b1}} : xt_onehot)
                   : {LANES{1'b0}};
        yl_we     <= x_store && ew_mode_x && !sm_out;
        xw_t      <= xr[6:0] + ew_rbase;
        xw_addr   <= sm_out ? {2'b00, q8_oc[8:2]}
                   : q8x   ? (q8x_base + {2'b00, q8_oc[8:2]})
                   : cp2_v ? {f_xblk, cp2_w}
                   : ew_mode_x ? xd[10:2] : xd[10:2] + x_base;
        xw_data   <= sm_out ? {4{q8_y}}
                   : q8x   ? q8_w_ev
                   : cp2_v ? cp2_word : hold[31:0];
        xw_data_odd <= sm_out ? {4{q8_y}}
                     : q8x   ? q8_w_od
                     : cp2_v ? cp2_word : hold[31:0];
        xw_we     <= sm_out ? (4'b0001 << q8_oc[1:0])
                   : q8x   ? ((f_2x ? 4'b0011 : 4'b0001) << q8_oc[1:0]) : 4'b1111;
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
    // rev 17：四路並行 Canonical Huffman 無損權重串流解碼器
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
    reg  [1:0]  wc_req_mem [0:15];
    reg  [3:0]  wc_req_rd, wc_req_wr;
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

    (* dont_touch = "true" *) wire wc_beat_fire = wc_phase && rf_valid && (wc_req_cnt != 5'd0);
    wire [1:0]  wc_ref_lane  = wc_req_mem[wc_req_rd];
    wire [3:0]  wc_len       [0:3];
    wire [7:0]  wc_sidx      [0:3];
    wire [95:0] wc_next_buf  [0:3];
    wire [6:0]  wc_cnt_next  [0:3];
    wire [6:0]  wc_cred_sub  [0:3];
    wire        wc_dec_fire  = wc_phase && !wc_done && (&wc_has11) &&
                               !wc_ocnt[1] && (wc_req_cnt <= 5'd8);
    wire        wc_d_last     = (wc_d_rem <= 12'd4);
    wire        wc_oc_last    = (wc_oc == outc_m1);
    wire        wc_slice_last = wc_d_last && wc_oc_last;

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
            (* dont_touch = "true" *) wire [3:0] ulen_a = wc_dec_fire ? kl : 4'd0;
            (* dont_touch = "true" *) wire [3:0] ulen_b = wc_dec_fire ? kl : 4'd0;
            (* dont_touch = "true" *) wire [3:0] ulen_c = wc_dec_fire ? kl : 4'd0;
            (* dont_touch = "true" *) wire [3:0] ulen_d = wc_dec_fire ? kl : 4'd0;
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
    wire [3:0] wc_wr1 = wc_req_wr + 4'd1;
    wire [3:0] wc_wr2 = wc_req_wr + 4'd2;
    wire [3:0] wc_wr3 = wc_req_wr + 4'd3;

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
    reg         ser_near_end;             // 最多只剩四個 token 待序列化
    wire        fin_pending = (fin_cnt != 2'd0);
    wire        w_fin_ok = (fin_cnt == 2'd0) || (fin_cnt == 2'd1 && ser_near_end);
    wire        w_src_ok = f_wcomp ? (wc_ocnt != 2'd0) : (bcnt >= {1'b0, w_n});
    wire        w_take = (state == S_WSTREAM) && w_src_ok &&
                         !(w_last && !w_fin_ok);
    wire        wc_pop = w_take && f_wcomp;

    integer wk;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wc_req_cnt <= 5'd0;
            wc_r1_v    <= 1'b0;
            wc_done    <= 1'b0;
            wc_d1_v    <= 1'b0;
            wc_d1_more <= 1'b0;
            wc_ocnt    <= 2'd0;
        end else if (!wc_phase) begin
            wc_req_cnt <= 5'd8;
            wc_r1_v    <= 1'b0;
            wc_done    <= 1'b0;
            wc_d1_v    <= 1'b0;
            wc_d1_more <= 1'b0;
            wc_ocnt    <= 2'd0;
        end else begin
            wc_req_cnt <= wc_req_cnt + {2'd0, wc_n_push} - {4'd0, wc_beat_fire};
            wc_r1_v    <= wc_beat_fire;
            if (wc_dec_fire && wc_slice_last) wc_done <= 1'b1;
            wc_d1_v    <= wc_dec_fire;
            wc_d1_more <= wc_dec_fire && !wc_slice_last;
            wc_ocnt    <= wc_ocnt + {1'b0, wc_d1_v} - {1'b0, wc_pop};
        end
    end

    always @(posedge clk) begin
        if (!wc_phase) begin
            wc_req_rd <= 4'd0;
            wc_req_wr <= 4'd8;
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
                wc_req_rd  <= wc_req_rd + 4'd1;
                wc_r1_lane <= wc_ref_lane;
                wc_r1_data <= rf_data;
                wc_r1_sh   <= wc_cnt_next[wc_ref_lane];
            end
            if (wc_n_push >= 3'd1) wc_req_mem[wc_req_wr] <= wc_p0;
            if (wc_n_push >= 3'd2) wc_req_mem[wc_wr1]    <= wc_p1;
            if (wc_n_push >= 3'd3) wc_req_mem[wc_wr2]    <= wc_p2;
            if (wc_n_push == 3'd4) wc_req_mem[wc_wr3]    <= 2'd3;
            wc_req_wr <= wc_req_wr + {1'b0, wc_n_push};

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
            if (wc_req_cnt > 5'd16) begin
                $display("npu_fc: wc_req_cnt overflow (%0d)", wc_req_cnt);
                $fatal;
            end
        end
    end
`endif
    // 逐元素模式的發送（在此宣告，定義在下方）
    wire        ew_mode   = (op_mode != OP_FC);
    wire        ew_stream = !sm_mode && (op_mode != OP_CSREQ) &&
                            ((op_mode == OP_ROWSUM) || (sel_a == SEL_STREAM) ||
                             (sel_b == SEL_STREAM) || (lntail && !f_ln_ysrc));
    reg         e_active;
    // 表格模式：第 r 列的表要等第 r-2 列（同一張表）查完才能開始算
    reg  [7:0]  tap_rows;                // 已經查表加總完的列數
    wire [6:0]  er_q;                    // = er（宣告在後面）
    // 用暫存器（95 MHz）：下一拍的列號對這一拍的 tap_rows 比較，tap_rows
    // 這一拍若剛好加一，只是晚一拍放行。
    reg         tbl_room;
    wire        e_take = (state == S_EW) && e_active && tbl_room &&
                         (!ew_stream || (f_2x ? bcnt >= 4'd2 : bs_valid));
    assign bs_n = x_take ? x_n : (w_take && !f_wcomp) ? w_n
                : (e_take && ew_stream) ? (f_2x ? 3'd2 : 3'd1) : 3'd0;

    // p0：已取 byte；p1：X store 輸出有效，權重加上 offset；
    // p2..p5：lane (npu_mac_pair) 運算中；p6_cap：其總和已確定
    reg        p0_v, p0_first, p0_last;
    reg [2:0]  p0_n;
    // p1_r* 被複製到各 lane 附近，p0_w* 也要複製，否則一份 p0_w 要繞到全晶片（85 MHz）
    (* max_fanout = 4 *) reg [7:0] p0_w0, p0_w1, p0_w2, p0_w3;
    (* max_fanout = 32 *) reg [8:0] p0_d;          // 四個 column 組成的 word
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
    reg        p6_cap;                    // lane 的總和已確定（一列）
    reg signed [20:0] sum_w;              // 該列權重的總和
    reg signed [20:0] sum_wo;             // 權重總和 + W_OFF
    wire signed [12:0] w_off_x = {{4{w_off[8]}}, w_off};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            p0_v <= 1'b0; p1_v <= 1'b0; p2_v <= 1'b0; p3_v <= 1'b0;
            p4_v <= 1'b0; p5_v <= 1'b0; p6_cap <= 1'b0;
        end else begin
            p0_v   <= w_take;
            p1_v   <= p0_v;
            p2_v   <= p1_v;
            p3_v   <= p2_v;
            p4_v   <= p3_v;
            p5_v   <= p4_v;
            p6_cap <= p5_v && p5_last;
        end
    end
    wire [31:0] w_word = f_wcomp ? wc_ob0 : hold[31:0];
    always @(posedge clk) begin
        p0_w0 <= w_word[7:0];   p0_w1 <= w_word[15:8];
        p0_w2 <= w_word[23:16]; p0_w3 <= w_word[31:24];
        p0_n  <= w_n;
        p0_d  <= wd[10:2] + x_base;  p0_first <= (wd == 11'd0);  p0_last <= w_last;
        p1_r0 <= p0_w0;
        p1_r1 <= (p0_n >= 3'd2) ? p0_w1 : 8'sd0;
        p1_r2 <= (p0_n >= 3'd3) ? p0_w2 : 8'sd0;
        p1_r3 <= (p0_n >= 3'd4) ? p0_w3 : 8'sd0;
        p1_n  <= p0_n;
        p1_first <= p0_first;  p1_last <= p0_last;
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
            sum_wo <= p5_first ? {{10{p5_ws[10]}}, p5_ws} : sum_wo + {{10{p5_ws[10]}}, p5_ws};
            sum_w  <= p5_first ? {{10{p5_wr[10]}}, p5_wr} : sum_w  + {{10{p5_wr[10]}}, p5_wr};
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
    genvar gi;
    generate
        for (gi = 0; gi < LANES; gi = gi + 1) begin : lane
            npu_xram u_xram (
                .clk(clk), .en(xw_lane[gi]), .we(xw_we), .waddr(xw_addr),
                .wdata((gi[0] == 1'b1) ? xw_data_odd : xw_data),
                .raddr(p0_d), .rdata(xq[gi]));
        end
        for (gi = 0; gi < LANES; gi = gi + 2) begin : pair
            if (gi < DSP_LANES) begin : d
                npu_mac_pair u_mac (
                    .clk(clk), .xlo(xq[gi]), .xhi(xq[gi + 1]),
                    .w0(p1_r0), .w1(p1_r1), .w2(p1_r2), .w3(p1_r3),
                    .v(p1_v), .first(p1_first),
                    .acc_lo(acc[gi]), .acc_hi(acc[gi + 1]));
            end else begin : l
                npu_mac_pair_lut u_mac (
                    .clk(clk), .xlo(xq[gi]), .xhi(xq[gi + 1]),
                    .w0(p1_r0), .w1(p1_r1), .w2(p1_r2), .w3(p1_r3),
                    .v(p1_v), .first(p1_first),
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
    reg  [7:0]  ser_t;                   // 正在被選取的 token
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
    reg               s2_lo;
    reg signed [27:0] s2_x;              // 第 2 級：選中的總和
    reg signed [27:0] s2_x_b;            // 第 2 級：奇數 token 的總和
    // X store 的列總和，以及 W_OFF 乘以選中的那個
    (* ram_style = "distributed" *) reg [18:0] sx_mem [0:127];
    reg  signed [18:0] sx1, sx1_b;
    (* use_dsp = "no" *) reg signed [27:0] wsx2, wsx2_b;
    integer gk;
    always @(posedge clk) begin
        for (gk = 0; gk < 16; gk = gk + 1) begin
            sg[gk]     <= shadow_w[gk * 8 + ser_t[2:0]];
            sg_odd[gk] <= shadow_w[gk * 8 + {ser_t[2:1], 1'b1}];
        end
        s1_t   <= ser_t[6:0];
        s1_oc  <= cap_oc;
        sx1    <= sx_mem[ser_t[6:0]];
        sx1_b  <= sx_mem[ser_t[6:0] | 7'd1];
        s2_x   <= sg[s1_t[6:3]];
        s2_x_b <= sg_odd[s1_t[6:3]];
        s2_t   <= s1_t;
        s2_oc  <= s1_oc;
        s2_lo  <= !s1_t[0] && ({1'b0, s1_t} < DSP_LANES);
        wsx2   <= sx1 * w_off;
        wsx2_b <= sx1_b * w_off;
    end

    // ------------------------------------------------------------------
    // 逐元素模式 : 為等一下elementwise運算做好元素設定
    // ------------------------------------------------------------------
    // CPU 寫入的小記憶體
    reg [31:0] rowvec [0:31];        // 每個 word 存 4 個列值
    reg [31:0] rowvec2 [0:31];       // 每列的第二個值（LayerNorm 尾段）
    reg [31:0] colvec [0:127];       // 每個 word 存 4 個行值
    (* ram_style = "block" *) reg [31:0] tab1 [0:255];
    (* ram_style = "block" *) reg [31:0] tab2 [0:255];
    reg [31:0] rsum [0:127];
    reg         rsum_we_q;               // rsum's write, one cycle late (see rsum_rd)
    reg  [6:0]  rsum_wa_q;
    reg  [31:0] rsum_wd_q;
    assign rs_data = (rsum_we_q && rsum_wa_q == rs_idx[6:0]) ? rsum_wd_q : rsum[rs_idx];
    // attention 用（偶數／奇數列拆成兩組 64 項，供 f_fc2 同拍更新兩列）
    reg [31:0] postlut   [0:63];     // 256 byte，每個 word 4 個
    reg [7:0]  rowmax_ev [0:63];     // 偶數列的即時最大值（有號）
    reg [7:0]  rowmax_od [0:63];     // 奇數列的即時最大值（有號）
    reg [6:0]  rowcnt_ev [0:63];     // 偶數列中等於最大值的元素個數
    reg [6:0]  rowcnt_od [0:63];     // 奇數列中等於最大值的元素個數
    reg [31:0] rmult     [0:127];    // 每列的 softmax multiplier（倒數）
    reg [4:0]  rshiftm   [0:127];    // 每列的 softmax shift
    reg [7:0]  ym0_q, ym1_q, ym2_q, ym3_q;
    reg        y_rd7_q;
    wire [7:0] yq0 = y_rd7_q ? ym1_q : ym0_q;
    wire [7:0] yq1 = y_rd7_q ? ym0_q : ym1_q;
    wire [7:0] yq2 = y_rd7_q ? ym3_q : ym2_q;
    wire [7:0] yq3 = y_rd7_q ? ym2_q : ym3_q;
    reg  [7:0]  y_row;                // 寫回：目前的列（表格模式的查表也用）
    reg         ya_v, yd_v;           // 寫回的讀取 pipeline：位址已設定、資料在 yq*

    // 全部共用一個寫入埠：來源是 CPU（VEC 指令），或在從記憶體載入
    // 期間來自讀取 FIFO。打一拍再寫入各表（100 MHz：切斷 beat_fire -> 全晶片 WEBWE）。
    reg  [3:0]  vl_sel_r;
    reg  [9:0]  vl_idx;
    wire        vl_fire   = (state == S_VLOAD) && beat_fire;
    wire        vw_we_d   = vec_we || vl_fire;
    wire [3:0]  vw_sel_d  = vl_fire ? vl_sel_r : vec_sel;
    wire [9:0]  vw_idx_d  = vl_fire ? vl_idx   : vec_idx;
    wire [31:0] vw_data_d = vl_fire ? rf_data  : vec_data;
    reg         vw_we;
    reg  [3:0]  vw_sel;
    reg  [9:0]  vw_idx;
    reg  [31:0] vw_data;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) vw_we <= 1'b0;
        else        vw_we <= vw_we_d;
    end
    always @(posedge clk) begin
        vw_sel  <= vw_sel_d;
        vw_idx  <= vw_idx_d;
        vw_data <= vw_data_d;
        if (state == S_IDLE) begin
            vl_idx   <= 10'd0;
            vl_sel_r <= vl_sel;
        end else if (vl_fire) begin
            vl_idx <= vl_idx + 10'd1;
        end
    end

    always @(posedge clk) begin
        if (vw_we && vw_sel == 4'd0) rowvec[vw_idx[4:0]] <= vw_data;
        if (vw_we && vw_sel == 4'd1) colvec[vw_idx[6:0]] <= vw_data;
        if (vw_we && vw_sel == 4'd4) rmult[vw_idx[6:0]]  <= vw_data;
        if (vw_we && vw_sel == 4'd5) rshiftm[vw_idx[6:0]] <= vw_data[4:0];
        if (vw_we && vw_sel == 4'd6) postlut[vw_idx[5:0]] <= vw_data;
        if (vw_we && vw_sel == 4'd7) rowvec2[vw_idx[4:0]] <= vw_data;
        if (vw_we && vw_sel == 4'd10) begin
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
    (* ram_style = "block" *) reg [31:0] colw [0:511];
    (* ram_style = "block" *) reg [31:0] tab3 [0:255];
    reg  [31:1] t_v;
    reg  [31:0] colw_q, tab3_q;
    reg  signed [7:0]  t1_r, t1_mean, t1_g, t1_x;
    reg  signed [9:0]  t2_ma, t2_mb;
    reg  signed [19:0] t3_p;
    wire signed [7:0]  t11_s, t11_x, t11_mean;
    reg  signed [9:0]  t12_ma2, t12_mb2, t12_ma3, t12_mb3;
    reg  signed [19:0] t13_p2, t13_p3;
    wire signed [7:0]  t21_a, t21_m;
    wire        [31:0] t22_b;
    reg  signed [31:0] t23_diff;
    wire signed [7:0]  t31_a, t31_d;
    wire        [6:0]  t31_r;
    wire        [8:0]  t31_c;

    // 元素計數器
    reg        e_start;              // 來自序列器、長度一個 cycle 的脈衝
    reg [6:0]  er;
    reg [8:0]  ec;
    assign er_q = er;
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
    wire [8:0] oc_last    = f_tbl ? 9'd254
                          : f_2x  ? outc_m1[8:0] - 9'd1 : outc_m1[8:0];  // lane 1 的最後一個 column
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
                ec <= ec + (f_2x ? 9'd2 : 9'd1);
            end
            if (op_mode == OP_ROWSUM) begin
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
    reg [7:0]  e3_a, e3_b;
    // softmax 兩趟：Y store byte、列最大值、「該列最後一個元素」
    reg [7:0]  e2_yb, e2_yb2, e2_max;         // e2_yb2：第二條 lane 的 Y store byte
    reg [31:0] e_ylat;
    reg        e0_rl, e1_rl, e2_rl, e3_rl, e4_rl;
    reg signed [31:0] e5_tb;
    reg signed [31:0] ta_q, tb_q;
    reg signed [9:0]  e4_ma, e4_mb;
    reg signed [31:0] e5_add, e5_sub;
    reg signed [19:0] e5_mul;
    reg signed [17:0] cs_e3;
    reg signed [20:0] cs_e4_sum;
    (* use_dsp = "no" *) reg signed [30:0] cs_e5_prod;
    reg signed [31:0] e6_x;

    wire [31:0] rowvec_w = rowvec[e0_r[6:2]];
    wire [31:0] colvec_w = colvec[e0_c[8:2]];
    wire [7:0]  sel_a_byte = (sel_a == SEL_STREAM) ? e2_s
                           : (sel_a == SEL_STORE)  ? e2_yb
                           : (sel_a == SEL_ROW)    ? e2_rowb : e2_colb;
    wire [7:0]  sel_b_byte = (sel_b == SEL_STREAM) ? e2_s
                           : (sel_b == SEL_STORE)  ? e2_yb
                           : (sel_b == SEL_ROW)    ? e2_rowb : e2_colb;
    wire signed [17:0] sq_in  = e5_sub[17:0];    // |tab1 - tab2| < 2^17
    wire signed [35:0] sq_out = sq_in * sq_in;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            e0_v <= 1'b0; e1_v <= 1'b0; e2_v <= 1'b0; e3_v <= 1'b0;
            e4_v <= 1'b0; e5_v <= 1'b0; e6_v <= 1'b0;
        end else begin
            e0_v <= e_take && (op_mode != OP_ROWSUM);
            e1_v <= e0_v; e2_v <= e1_v;
            e3_v <= lntail ? t_v[31] : e2_v;     // 尾段從 stage 3 加入
            e4_v <= e3_v; e5_v <= e4_v; e6_v <= e5_v;
        end
    end
    always @(posedge clk) begin
        e0_r <= er + ew_rbase;  e0_c <= ec;  e0_s <= bs_data;
        e0_rl <= e_row_last;

        e1_r <= e0_r;  e1_c <= e0_c;  e1_s <= e0_s;  e1_rl <= e0_rl;
        e1_rowb <= rowvec_w[8 * e0_r[1:0] +: 8];
        e1_colb <= colvec_w[8 * e0_c[1:0] +: 8];

        e2_r <= e1_r;  e2_c <= e1_c;  e2_s <= e1_s;
        e2_rowb <= e1_rowb;  e2_colb <= e1_colb;
        e2_rl <= e1_rl;
        // Y store 只在一個 word 的第一個 column 時讀取（於 e0）；
        // 其餘三個 column 使用這裡保存的 word，讓中間的空檔把讀取埠
        // 留給寫回使用 (FLAGS.wb_overlap)。
        if (e1_v && e1_c[1:0] == 2'd0) e_ylat <= {yq3, yq2, yq1, yq0};
        // 表格模式：「元素」就是 0..255 這些值本身（column 計數器當作值）
        e2_yb <= f_tbl ? e1_c[7:0]
               : (e1_c[1:0] == 2'd0) ? yq0 : (e1_c[1:0] == 2'd1) ? e_ylat[15:8]
               : (e1_c[1:0] == 2'd2) ? e_ylat[23:16] : e_ylat[31:24];
        e2_yb2 <= f_tbl ? (e1_c[7:0] | 8'd1)
                : (e1_c[1:0] == 2'd0) ? yq1 : e_ylat[31:24];   // column 為偶數
        e2_max <= e1_r[0] ? rowmax_od[e1_r[6:1]] : rowmax_ev[e1_r[6:1]];

        e3_r <= lntail ? t31_r : e2_r;
        e3_c <= lntail ? t31_c : e2_c;
        e3_rl <= e2_rl;
        cs_e3 <= colsum[e2_c];
        // softmax：兩張表都以 (列最大值 - 值) 為索引，0..255
        // LayerNorm 尾段：最後一個 stage（ADD）的運算元
        e3_a <= sm_mode ? (e2_max - e2_yb) : lntail ? t31_a
              : f_resadd ? q8_y : sel_a_byte;
        e3_b <= sm_mode ? (e2_max - e2_yb) : lntail ? t31_d
              : f_resadd ? ra_res : sel_b_byte;

        if (vw_we && vw_sel == 4'd2) tab1[vw_idx[7:0]] <= vw_data;
        if (vw_we && vw_sel == 4'd3) tab2[vw_idx[7:0]] <= vw_data;
        ta_q  <= tab1[e3_a];
        tb_q  <= tab2[e3_b];
        e4_ma <= {{2{e3_a[7]}}, e3_a} + {mul_off1[8], mul_off1};
        e4_mb <= {{2{e3_b[7]}}, e3_b} + {mul_off2[8], mul_off2};
        cs_e4_sum <= {{3{cs_e3[17]}}, cs_e3} + {cs_vterm[19], cs_vterm};
        e4_r  <= e3_r;  e4_c <= e3_c;  e4_rl <= e3_rl;

        e5_add <= ta_q + tb_q;
        e5_sub <= ta_q - tb_q;
        e5_mul <= e4_ma * e4_mb;
        cs_e5_prod <= cs_e4_sum * cs_pterm;
        e5_r   <= e4_r;  e5_c <= e4_c;
        e5_tb  <= tb_q;

        e6_x <= (op_mode == OP_CSREQ)  ? {cs_e5_prod[30], cs_e5_prod}
              : (op_mode == OP_SMOUT)  ? e5_tb
              : (op_mode == OP_ADD || lntail) ? e5_add
              : (op_mode == OP_SUB)    ? e5_sub
              : (op_mode == OP_SQDIFF) ? sq_out[31:0]
              : {{12{e5_mul[19]}}, e5_mul};
        e6_r <= e5_r;  e6_c <= e5_c;
    end
    // LayerNorm 尾段，stage 1..4（宣告在上方）
    wire [31:0] rowvec_t  = rowvec[e0_r[6:2]];
    wire [31:0] rowvec2_t = rowvec2[e0_r[6:2]];
    wire [31:0] colvec_t  = colvec[e0_c[8:2]];
    wire signed [8:0] l1_offa = l1_offs[8:0],  l1_offb = l1_offs[17:9];
    wire signed [8:0] l2_offa = l2_offs[8:0],  l2_offb = l2_offs[17:9];
    wire signed [8:0] l3_offa = l3_offs[8:0],  l3_offb = l3_offs[17:9];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) t_v <= 31'd0;
        else        t_v <= {t_v[30:1], e0_v && lntail};
    end
    always @(posedge clk) begin
        if (vw_we && vw_sel == 4'd8) colw[vw_idx[8:0]] <= vw_data;
        if (vw_we && vw_sel == 4'd9) tab3[vw_idx[7:0]] <= vw_data;
        colw_q <= colw[e0_c];
        tab3_q <= tab3[lntail ? t21_m : mn_idx];

        t1_r    <= rowvec_t[8 * e0_r[1:0] +: 8];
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

    npu_requant #(.XW(20)) u_rq1 (
        .clk(clk), .x(t3_p), .mult(l1_mult),
        .rshift(l1_misc[4:0]), .out_off(l1_misc[13:5]),
        .act_min(l1_misc[21:14]), .act_max(l1_misc[29:22]), .y(t11_s));
    npu_requant #(.XW(20)) u_rq2 (
        .clk(clk), .x(t13_p2), .mult(l2_mult),
        .rshift(l2_misc[4:0]), .out_off(l2_misc[13:5]),
        .act_min(l2_misc[21:14]), .act_max(l2_misc[29:22]), .y(t21_a));
    npu_requant #(.XW(20)) u_rq3 (
        .clk(clk), .x(t13_p3), .mult(l3_mult),
        .rshift(l3_misc[4:0]), .out_off(l3_misc[13:5]),
        .act_min(l3_misc[21:14]), .act_max(l3_misc[29:22]), .y(t21_m));
    // ------------------------------------------------------------------
    // Lane 2（f_2x）：每個 cycle 的第二個元素（同一列的下一個 column）。
    //   LNTAIL  stage 1..4 各複製一份（r、mean 每列一個，兩條 lane 共用；
    //           g 與 lane 1 在同一個 colvec word 裡），表格用複本
    //   SQDIFF  e3 起與 lane 1 相同：tab1/tab2（複本）、相減、平方
    // 最後的 requantize (u_rq5) 用主 pipeline 的參數，stage 數相同，
    // 所以 q8_y2 與 q8_y 同時備妥（column q8_oc + 1）。
    // ------------------------------------------------------------------
    (* ram_style = "block" *) reg [31:0] colwb [0:511];
    (* ram_style = "block" *) reg [31:0] tab3b [0:255];
    (* ram_style = "block" *) reg [31:0] tab1b [0:255];
    (* ram_style = "block" *) reg [31:0] tab2b [0:255];
    reg  [31:0] colw_q2, tab3_q2;
    reg  signed [7:0]  t1_g2, t1_x2;
    reg  signed [9:0]  t2_mb2, t12_ma2b, t12_mb2b, t12_mb3b;
    (* use_dsp = "no" *) reg signed [19:0] t3_p2, t13_p2b, t13_p3b;   // DSP 留給 requantize
    wire signed [7:0]  t11_s2, t11_x2, t21_a2, t21_m2, t31_a2, t31_d2;
    wire        [31:0] t22_b2;
    reg  signed [31:0] t23_diff2;
    reg  [7:0]  e0_s2, e1_s2, e2_s2, e3_a2, e3_b2;
    reg  signed [31:0] ta2_q, tb2_q, e5_add2, e5_sub2, e6_x2;
    wire signed [7:0]  y2_q7;
    wire signed [17:0] sq2_in  = e5_sub2[17:0];
    wire signed [35:0] sq2_out = sq2_in * sq2_in;
    wire [31:0] post_word2 = postlut[y2_q7[7:2]];
    wire [7:0]  post_byte2 = post_word2[8 * y2_q7[1:0] +: 8];
    (* use_dsp = "no", dont_touch = "true" *) wire signed [31:0] s2_part_b =
        {{4{s2_x_b[27]}}, s2_x_b} + {{4{wsx2_b[27]}}, wsx2_b};
    (* use_dsp = "no" *) wire signed [31:0] s2_sum_b = s2_part_b + row_const;
    always @(posedge clk) begin
        if (vw_we && vw_sel == 4'd8) colwb[vw_idx[8:0]] <= vw_data;
        if (vw_we && vw_sel == 4'd9) tab3b[vw_idx[7:0]] <= vw_data;
        if (vw_we && vw_sel == 4'd2) tab1b[vw_idx[7:0]] <= vw_data;
        if (vw_we && vw_sel == 4'd3) tab2b[vw_idx[7:0]] <= vw_data;
        // 尾段 stage 1..4（與 lane 1 同一個 cycle）
        colw_q2  <= colwb[e0_c | 9'd1];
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
        e3_a2 <= lntail ? t31_a2 : (sel_a == SEL_STREAM) ? e2_s2
               : (sel_a == SEL_STORE) ? e2_yb2 : sel_a_byte;   // ROW 運算元兩條 lane 相同
        e3_b2 <= lntail ? t31_d2 : (sel_b == SEL_STREAM) ? e2_s2
               : (sel_b == SEL_STORE) ? e2_yb2 : sel_b_byte;
        ta2_q <= tab1b[e3_a2];
        tb2_q <= tab2b[e3_b2];
        e5_add2 <= ta2_q + tb2_q;
        e5_sub2 <= ta2_q - tb2_q;
        e6_x2 <= lntail ? e5_add2 : sq2_out[31:0];
        q8_y2 <= (f_postlut && !ew_mode) ? post_byte2 : y2_q7;   // u_rq5 輸出在 q7，再存一拍對齊 q8
    end
    npu_requant #(.XW(20)) u_rq1b (
        .clk(clk), .x(t3_p2), .mult(l1_mult),
        .rshift(l1_misc[4:0]), .out_off(l1_misc[13:5]),
        .act_min(l1_misc[21:14]), .act_max(l1_misc[29:22]), .y(t11_s2));
    npu_requant #(.XW(20)) u_rq2b (
        .clk(clk), .x(t13_p2b), .mult(l2_mult),
        .rshift(l2_misc[4:0]), .out_off(l2_misc[13:5]),
        .act_min(l2_misc[21:14]), .act_max(l2_misc[29:22]), .y(t21_a2));
    npu_requant #(.XW(20)) u_rq3b (
        .clk(clk), .x(t13_p3b), .mult(l3_mult),
        .rshift(l3_misc[4:0]), .out_off(l3_misc[13:5]),
        .act_min(l3_misc[21:14]), .act_max(l3_misc[29:22]), .y(t21_m2));
    npu_requant u_rq4b (
        .clk(clk), .x(t23_diff2), .mult(l4_mult),
        .rshift(l4_misc[4:0]), .out_off(l4_misc[13:5]),
        .act_min(l4_misc[21:14]), .act_max(l4_misc[29:22]), .y(t31_d2));
    npu_requant u_rq5 (
        .clk(clk), .x(ew_mode ? e6_x2 : s2_sum_b), .mult(out_mult),
        .rshift(out_rshift), .out_off(out_off),
        .act_min(act_min), .act_max(act_max), .y(y2_q7));
    reg  signed [7:0]  t2_x_s, t2_x2_s;
    always @(posedge clk) begin
        t2_x_s  <= t1_x;
        t2_x2_s <= t1_x2;
    end
    wire signed [7:0]  t2_x_in  = f_ln_ysrc ? $signed(e2_yb)  : t2_x_s;
    wire signed [7:0]  t2_x2_in = f_ln_ysrc ? $signed(e2_yb2) : t2_x2_s;

    npu_delay #(.W(8),  .N(9))  u_dx2 (.clk(clk), .d(t2_x2_in), .q(t11_x2));
    npu_delay #(.W(32), .N(21)) u_db2 (.clk(clk), .d(colw_q2), .q(t22_b2));
    npu_delay #(.W(8),  .N(10)) u_da2 (.clk(clk), .d(t21_a2),  .q(t31_a2));

    npu_requant u_rq4 (
        .clk(clk), .x(f_resadd ? e5_add : t23_diff), .mult(l4_mult),
        .rshift(l4_misc[4:0]), .out_off(l4_misc[13:5]),
        .act_min(l4_misc[21:14]), .act_max(l4_misc[29:22]), .y(t31_d));

    npu_delay #(.W(8),  .N(9))  u_dx  (.clk(clk), .d(t2_x_in),  .q(t11_x));
    npu_delay #(.W(8),  .N(10)) u_dm  (.clk(clk), .d(t1_mean), .q(t11_mean));
    npu_delay #(.W(32), .N(21)) u_db  (.clk(clk), .d(colw_q),  .q(t22_b));
    npu_delay #(.W(8),  .N(10)) u_da  (.clk(clk), .d(t21_a),   .q(t31_a));
    npu_delay #(.W(16), .N(31)) u_drc (.clk(clk), .d({e0_r, e0_c}), .q({t31_r, t31_c}));

    // ADD / SUB / SQDIFF / MUL 的副產品：每個輸出列的總和
    // （結果以 row-major 順序離開 requantize）。
    reg  signed [17:0] rw_acc;
    wire signed [17:0] q8_sx   = {{10{q8_y[7]}}, q8_y};
    wire signed [17:0] y2_sx   = f_2x ? {{10{q8_y2[7]}}, q8_y2} : 18'sd0;   // lane 2
    wire signed [17:0] rw_next = ((q8_oc == 9'd0) ? q8_sx : rw_acc + q8_sx) + y2_sx;
    // SMOUT：同樣的總和，針對它寫進 X store 的那一列。
    wire        rw_en = q8_v && ew_mode && (!sm_mode || sm_out);
    wire        rw_last = rw_en && (q8_oc == oc_last);
    wire        rw_wr = rw_last && !sm_out && !f_tbl;
    always @(posedge clk) begin
        if (rw_en) rw_acc <= rw_next;
        if (xs_v && xs_last)          sx_mem[xs_t] <= xs_next;
        else if (rw_last && sm_out)   sx_mem[q8_t] <= {rw_next[17], rw_next};
        else if (cp1_v && smdeg)      sx_mem[cp1_t] <= dg_ent[26:8];
    end

    // ------------------------------------------------------------------
    // FC 搭配 FLAGS.res_add：(t, oc) 的 residual byte 在 q7 從 Y store 讀出
    // （q8 時在 yq），兩個運算元都經過 tab1 / tab2（e3、e4：ta_q、tb_q），
    // 兩者之和 (e5_add) 再以 L4 暫存器經過 u_rq4；z = t31_d 在 q8 之後
    // 11 個 cycle 備妥，並覆寫 residual。rsum[t] 累加每個 z 列的總和
    // （輸出是一個通道一個通道離開 pipeline 的，所以這是 read-modify-write）。
    // ------------------------------------------------------------------
    reg  [7:0]  rq0, rq1, rq2, rq3;              // residual store 的讀取資料
    wire [7:0]  ra_res = (q8_oc[1:0] == 2'd0) ? rq0 : (q8_oc[1:0] == 2'd1) ? rq1
                       : (q8_oc[1:0] == 2'd2) ? rq2 : rq3;
    reg  [10:0] ra_sr;
    wire        ra_we = ra_sr[10];
    wire [6:0]  ra_t;
    wire [8:0]  ra_oc;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) ra_sr <= 11'd0;
        else        ra_sr <= {ra_sr[9:0], q8_v && f_resadd};
    end
    npu_delay #(.W(16), .N(11)) u_dra (.clk(clk), .d({q8_t, q8_oc}), .q({ra_t, ra_oc}));

    // ------------------------------------------------------------------
    // OP_MEAN：out[r] = （<= rsum[r] 的門檻個數）- 128，r < rows，
    // 255 個非遞減的門檻存在 tab3（索引 255 永遠不會被讀）。
    // 每列做八步二分搜尋。tab3 是同步讀取，所以一步要兩個 cycle
    // （給位址、比較）；兩個搜尋（context 0 與 1，各負責一列）輪流進行：
    // 每個 cycle 由 context mn_a 對 tab3 給位址，context !mn_a 則比較它
    // 前一個 cycle 要的那個 word。每列約 8 個 cycle。空閒的 context，
    // 或剛做完一列的 context，會在它的比較時段取下一列（列總和只有
    // 一個讀取埠：每個 cycle 只能載入一個）。結果 byte 放到 Y store 的
    // 第 127 列，之後在 Y_PTR 以 ceil(rows / 4) 個 word 寫回。
    // ------------------------------------------------------------------
    reg         mn_a;                 // 這個 cycle 對 tab3 給位址的 context
    reg  [1:0]  mn_busy;
    reg  [6:0]  mn_r;                 // 下一個要開始的列
    reg  [6:0]  mn_row [0:1];
    reg  [7:0]  mn_pos [0:1];
    reg  [2:0]  mn_bit [0:1];
    reg signed [31:0] mn_sum [0:1];
    reg         mn_we;
    reg  [6:0]  mn_wr;
    reg  [7:0]  mn_byte;
    reg         mn_done;
    wire        mn_c    = !mn_a;      // 這個 cycle 做比較的 context
    wire [7:0]  mn_idx  = mn_pos[mn_a] + (8'd1 << mn_bit[mn_a]) - 8'd1;
    wire [7:0]  mn_cstep = 8'd1 << mn_bit[mn_c];
    wire        mn_le   = ($signed(tab3_q) <= mn_sum[mn_c]);
    wire [7:0]  mn_next = mn_pos[mn_c] + (mn_le ? mn_cstep : 8'd0);
    wire        mn_more = ({1'b0, mn_r} < rows);
    wire        mn_last = mn_busy[mn_c] && (mn_bit[mn_c] == 3'd0);
    wire        mn_load = mn_more && (!mn_busy[mn_c] || mn_last);
    // rsum is written one cycle late, from registers (100 MHz); a read of the
    // row being written gets the value on its way in (the residual ADD of a
    // one-row job adds to the same row every cycle).
    wire [6:0]  rsum_ra = (state == S_MEAN) ? mn_r : ra_t;
    wire [31:0] rsum_rd = (rsum_we_q && rsum_wa_q == rsum_ra) ? rsum_wd_q : rsum[rsum_ra];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mn_a    <= 1'b0;
            mn_busy <= 2'b00;
            mn_we   <= 1'b0;
            mn_done <= 1'b0;
        end else begin
            mn_we   <= 1'b0;
            mn_done <= 1'b0;
            if (state != S_MEAN) begin
                mn_a    <= 1'b1;      // 第一個 cycle：context 0 做比較（載入）
                mn_busy <= 2'b00;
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
                if (!mn_more && mn_busy == 2'b00 && !mn_we)
                    mn_done <= !mn_done;
            end
        end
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
    (* ram_style = "distributed" *) reg [7:0] gte [0:255];
    (* ram_style = "distributed" *) reg [7:0] gto [0:255];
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
    wire        yt_issue    = f_tbl_keep && (state == S_EW || state == S_WFIN) &&
                              !yt_done && (rows_done > {1'b0, yt_row});
    wire        tap_word_v  = (yd_v || yt_d_v) && f_tbl;
    wire [6:0]  tap_word_r  = yt_d_v ? yt_row_d : y_row[6:0];
    wire [7:0]  tg0 = tp_w[0]  ? gto[{tp_par, tp_w[7:1]}]   : gte[{tp_par, tp_w[7:1]}];
    wire [7:0]  tg1 = tp_w[8]  ? gto[{tp_par, tp_w[15:9]}]  : gte[{tp_par, tp_w[15:9]}];
    wire [7:0]  tg2 = tp_w[16] ? gto[{tp_par, tp_w[23:17]}] : gte[{tp_par, tp_w[23:17]}];
    wire [7:0]  tg3 = tp_w[24] ? gto[{tp_par, tp_w[31:25]}] : gte[{tp_par, tp_w[31:25]}];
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
        if (q8_v && f_tbl) begin
            gte[{q8_t[0], q8_oc[7:1]}] <= q8_y;
            gto[{q8_t[0], q8_oc[7:1]}] <= q8_y2;
        end
        tp_v <= tap_word_v;
        if (yd_v || yt_d_v) begin
            tp_w    <= {yq3, yq2, yq1, yq0};
            tp_par  <= tap_word_r[0];
            tp_row  <= tap_word_r;
            tp_last <= (tp_cnt == tp_words_m1);
        end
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
    always @(posedge clk) begin
        if (e_start) begin
            sm_acc <= 32'sd0;
        end else if (e4_v && op_mode == OP_SMSUM) begin
            sm_acc <= e4_rl ? 32'sd0 : sm_next;
        end
        rsum_we_q <= (e_take && op_mode == OP_ROWSUM && e_row_last) ||
                     (e4_v && op_mode == OP_SMSUM && e4_rl) || rw_wr || ra_we ||
                     (tp_s_v && tp_s_last);
        if (tp_s_v && tp_s_last) begin
            rsum_wa_q <= tp_s_row;  rsum_wd_q <= tp_next;
        end else if (e_take && op_mode == OP_ROWSUM && e_row_last) begin
            rsum_wa_q <= er + ew_rbase;    rsum_wd_q <= rs_next;
        end else if (e4_v && op_mode == OP_SMSUM && e4_rl) begin
            rsum_wa_q <= e4_r;  rsum_wd_q <= sm_next;
        end else if (rw_wr) begin
            rsum_wa_q <= q8_t;  rsum_wd_q <= {{14{rw_next[17]}}, rw_next};
        end else begin
            rsum_wa_q <= ra_t;
            rsum_wd_q <= ((ra_oc == 9'd0) ? 32'd0 : rsum_rd) + {{24{t31_d[7]}}, t31_d};
        end
        if (rsum_we_q) rsum[rsum_wa_q] <= rsum_wd_q;
    end

    // FC 模式的副產品：每個輸出通道在所有 token 列上的總和
    // （結果是一個通道一個通道離開 requantize 的）。
    (* ram_style = "distributed" *) reg [17:0] colsum [0:511];
    reg  signed [17:0] cs_acc;
    wire signed [17:0] cs_y2   = (f_fc2 && q8_has_odd) ? {{10{q8_y2[7]}}, q8_y2} : 18'sd0;
    wire signed [17:0] cs_pair = q8_sx + cs_y2;
    wire signed [17:0] cs_next = (q8_t == 7'd0) ? cs_pair : cs_acc + cs_pair;
    wire        cs_en = q8_v && !ew_mode;
    wire [17:0] cs_q  = colsum[cs_idx];
    assign cs_data = {{14{cs_q[17]}}, cs_q};
    always @(posedge clk) begin
        if (cs_en) begin
            cs_acc <= cs_next;
            if (q8_last_t) colsum[q8_oc] <= cs_next;
        end
    end

    wire ew_busy = e_active || e_start || e0_v || e1_v || e2_v || e3_v ||
                   e4_v || e5_v || e6_v || (|t_v) || tp_v || tp_s_v ||
                   (f_tbl_keep && (!yt_done || yt_a_v || yt_d_v));

    // requantize 的 pipeline
    reg               q0_v;
    reg signed [31:0] q0_x;
    reg  [6:0]        q0_t;
    reg  [8:0]        q0_oc;
    reg               q1_v, q2_v, q3_v, q4_v, q5_v, q6_v, q7_v;
    reg  [6:0]        q1_t, q2_t, q3_t, q4_t, q5_t, q6_t, q7_t;
    reg  [8:0]        q1_oc, q2_oc, q3_oc, q4_oc, q5_oc, q6_oc, q7_oc;
    (* use_dsp = "yes" *) reg signed [63:0] q1_p;
    reg signed [63:0] q2_p, q3_p, q4_n;
    reg signed [31:0] q5_h, q6_r;
    reg signed [7:0]  q7_y;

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
        rd_mask <= (32'd1 << rsh_q4) - 32'd1;
    end
    wire signed [63:0] nudge     = q3_p[63] ? -64'sd1073741823 : 64'sd1073741824;
    wire signed [63:0] q4_trunc  = q4_n[63] ? (q4_n + 64'sd2147483647) : q4_n;
    wire        [31:0] rd_rem    = q5_h & rd_mask;
    wire        [31:0] rd_thr    = (rd_mask >> 1) + {31'd0, q5_h[31]};
    wire signed [31:0] rd_shift  = q5_h >>> rsh_sel;
    wire signed [31:0] q6_off    = q6_r + {{23{out_off[8]}}, out_off};
    wire signed [31:0] act_min_x = {{24{act_min[7]}}, act_min};
    wire signed [31:0] act_max_x = {{24{act_max[7]}}, act_max};
    wire        [31:0] post_word = postlut[q7_y[7:2]];
    wire        [7:0]  post_byte = post_word[8 * q7_y[1:0] +: 8];
    wire        [7:0]  rmax_ev_q8 = rowmax_ev[q8_t[6:1]];
    wire        [7:0]  rmax_od_q8 = rowmax_od[q8_t[6:1]];
    wire        [7:0]  ser_step  = f_fc2 ? 8'd2 : 8'd1;
    wire               ser_last  = ({1'b0, ser_t} + {1'b0, ser_step} >= {1'b0, rows});

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fin_cnt      <= 2'd0;
            ser_near_end <= 1'b0;
            ser_active   <= 1'b0;
            s1_v <= 1'b0; s2_v <= 1'b0;
            oc_cnt      <= 10'd0;
            q0_v <= 1'b0; q1_v <= 1'b0; q2_v <= 1'b0; q3_v <= 1'b0;
            q4_v <= 1'b0; q5_v <= 1'b0; q6_v <= 1'b0; q7_v <= 1'b0;
        end else begin
            // 一列從它的最後一個 byte 被取入開始就處於「pending」，直到它的
            // 最後一個 token 從複本中被選出為止
            fin_cnt <= fin_cnt + {1'b0, w_take && w_last}
                               - {1'b0, ser_active && ser_last};
            // 下一個 cycle：仍在選取，最多剩六拍。此時下一列可以結束：
            // 它的總和會在最後幾個 byte 取入後七個 cycle 被複製，也就是
            // 這些 token 中最後一個被選出之後的一個 cycle。
            ser_near_end <= ser_active && !ser_last &&
                            ({1'b0, ser_t} + (f_fc2 ? 9'd14 : 9'd7) >= {1'b0, rows});
            if (state == S_IDLE) oc_cnt <= 10'd0;

            if (p6_cap) begin
                cap_oc   <= oc_cnt;
                cap_sw   <= sum_w;
                cap_swo  <= sum_wo;
                cap_bias <= bias_q;                // 剛結束那一列的 bias
                oc_cnt   <= oc_cnt + 10'd1;
                ser_active <= 1'b1;                // 下個 cycle 選取 token 0
                ser_t      <= 8'd0;
            end else if (ser_active) begin
                if (ser_last) ser_active <= 1'b0;
                ser_t <= ser_t + ser_step;
            end
            s1_v <= ser_active;
            s2_v <= s1_v;

            q0_v <= ew_mode ? (e6_v && op_mode != OP_SMSUM) : s2_v;
            q8_v <= q7_v;

            q1_v <= q0_v; q2_v <= q1_v; q3_v <= q2_v; q4_v <= q3_v;
            q5_v <= q4_v; q6_v <= q5_v; q7_v <= q6_v;
        end
    end

    always @(posedge clk) begin
        // 列常數。bias_q 跟著 oc_cnt 走，所以在某列被擷取 (cap_bias) 時，
        // 它已經是正在累加的那一列的 bias。
        // 列常數在複製後的兩個 cycle 內穩定；該列第一個 token 晚一個 cycle
        // 才需要它們，並且它們會保持不變直到下一列被複製。
        //
        //   sum (w + w_off) * (x + in_off)
        //     = sum w * x  +  w_off * sum x  +  in_off * sum (w + w_off)
        bias_raddr   <= oc_cnt[8:0];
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
        q1_p <= q0_x * mult_s;        q1_t <= q0_t; q1_oc <= q0_oc;
        q2_p <= q1_p;                 q2_t <= q1_t; q2_oc <= q1_oc;
        q3_p <= q2_p;                 q3_t <= q2_t; q3_oc <= q2_oc;
        q4_n <= q3_p + nudge;         q4_t <= q3_t; q4_oc <= q3_oc;
        q5_h <= q4_trunc[62:31];      q5_t <= q4_t; q5_oc <= q4_oc;
        // RoundingDivideByPOT(x, rshift)
        q6_r <= rd_shift + ((rd_rem > rd_thr) ? 32'sd1 : 32'sd0);
        q6_t <= q5_t; q6_oc <= q5_oc;
        // + 輸出 offset，activation clamp
        q7_y <= (q6_off < act_min_x) ? act_min
              : (q6_off > act_max_x) ? act_max
              : q6_off[7:0];
        q7_t <= q6_t; q7_oc <= q6_oc;
        // 輸出 stage：可選的查表（attention）、即時列最大值
        q8_y       <= (f_postlut && !ew_mode) ? post_byte : q7_y;
        q8_t       <= q7_t;
        q8_oc      <= q7_oc;
        q8_has_odd <= f_fc2 && ({1'b0, q7_t} + 8'd1 < rows);
        q8_last_t  <= ({1'b0, q7_t} + (f_fc2 ? 8'd2 : 8'd1) >= rows);
        if (q8_v && f_maxtrack && !ew_mode) begin
            if (!q8_t[0]) begin
                if (q8_oc == 9'd0 || $signed(q8_y) > $signed(rmax_ev_q8)) begin
                    rowmax_ev[q8_t[6:1]] <= q8_y;
                    rowcnt_ev[q8_t[6:1]] <= 7'd1;
                end else if (q8_y == rmax_ev_q8) begin
                    rowcnt_ev[q8_t[6:1]] <= rowcnt_ev[q8_t[6:1]] + 7'd1;
                end
            end
            if (f_fc2 ? q8_has_odd : q8_t[0]) begin
                if (q8_oc == 9'd0 || $signed(f_fc2 ? q8_y2 : q8_y) > $signed(rmax_od_q8)) begin
                    rowmax_od[q8_t[6:1]] <= f_fc2 ? q8_y2 : q8_y;
                    rowcnt_od[q8_t[6:1]] <= 7'd1;
                end else if ((f_fc2 ? q8_y2 : q8_y) == rmax_od_q8) begin
                    rowcnt_od[q8_t[6:1]] <= rowcnt_od[q8_t[6:1]] + 7'd1;
                end
            end
        end
    end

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
    // SMOUT、to_x：改寫到 X store；res_add：z 在後面才寫入
    wire        y_we    = q8_v && !sm_out && !f_tox && !f_resadd && !f_ysrc;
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
    wire        smdeg = (op_mode == OP_SMDEG);
    reg  [7:0]  dg_max;
    reg  [31:0] dg_ent;
    wire [7:0]  cp_rmax = cp_t[0] ? rowmax_od[cp_t[6:1]] : rowmax_ev[cp_t[6:1]];
    wire [6:0]  cp_rcnt = cp_t[0] ? rowcnt_od[cp_t[6:1]] : rowcnt_ev[cp_t[6:1]];
    always @(posedge clk) begin
        dg_max <= cp_rmax;
        dg_ent <= rmult[cp_rcnt];
    end
    wire [7:0]  dg_b0 = (yq0 == dg_max) ? dg_ent[7:0] : 8'h80;
    wire [7:0]  dg_b1 = (yq1 == dg_max) ? dg_ent[7:0] : 8'h80;
    wire [7:0]  dg_b2 = (yq2 == dg_max) ? dg_ent[7:0] : 8'h80;
    wire [7:0]  dg_b3 = (yq3 == dg_max) ? dg_ent[7:0] : 8'h80;
    wire [31:0] deg_word = {dg_b3, dg_b2, dg_b1, dg_b0};
    // 寫入埠：STORE / YLOAD 運算元（一個 word）、requantize 的結果
    // （一個 byte；FC res_add：z，晚 11 個 cycle），或 MEAN 的結果
    // （store 的第 127 列，沒有任何工作會用到：rows <= 125）。
    wire        y_wb    = y_we || ra_we || mn_we;
    wire [13:0] y_wa    = yl_we ? {xw_t, xw_addr[6:0]}
                        : ra_we ? {ra_t, ra_oc[8:2]}
                        : mn_we ? {7'd127, 2'b00, mn_wr[6:2]} : y_waddr;
    wire [1:0]  y_wl    = ra_we ? ra_oc[1:0] : mn_we ? mn_wr[1:0] : y_wlane;
    wire [7:0]  y_wd    = ra_we ? t31_d : mn_we ? mn_byte : q8_y;
    wire        y2_we   = y_we && f_2x;
    wire        yf2_we  = y_we && f_fc2;
    wire [1:0]  y_pl    = y_wl ^ {1'b0, y_wa[7]};
    wire        ym_we0  = yl_we ||
                          (yf2_we ? (q8_oc[1:0] == 2'd0 || (q8_oc[1:0] == 2'd1 && q8_has_odd))
                           : y2_we ? (y_wl == 2'd0)
                           : (y_wb && y_pl == 2'd0));
    wire        ym_we1  = yl_we ||
                          (yf2_we ? (q8_oc[1:0] == 2'd1 || (q8_oc[1:0] == 2'd0 && q8_has_odd))
                           : y2_we ? (y_wl == 2'd0)
                           : (y_wb && y_pl == 2'd1));
    wire        ym_we2  = yl_we ||
                          (yf2_we ? (q8_oc[1:0] == 2'd2 || (q8_oc[1:0] == 2'd3 && q8_has_odd))
                           : y2_we ? (y_wl == 2'd2)
                           : (y_wb && y_pl == 2'd2));
    wire        ym_we3  = yl_we ||
                          (yf2_we ? (q8_oc[1:0] == 2'd3 || (q8_oc[1:0] == 2'd2 && q8_has_odd))
                           : y2_we ? (y_wl == 2'd2)
                           : (y_wb && y_pl == 2'd3));
    wire [13:0] ym_wa_e = yf2_we ? {q8_t[6:1], q8_oc[0],  q8_oc[8:2]} : y_wa;
    wire [13:0] ym_wa_o = yf2_we ? {q8_t[6:1], ~q8_oc[0], q8_oc[8:2]} : y_wa;
    wire [7:0]  ym_wd_e = yl_we  ? (y_wa[7] ? xw_data[15:8]  : xw_data[7:0])
                        : yf2_we ? (q8_oc[0] ? q8_y2 : q8_y)
                        : y2_we  ? (y_wa[7] ? q8_y2 : q8_y) : y_wd;
    wire [7:0]  ym_wd_o = yl_we  ? (y_wa[7] ? xw_data[7:0]   : xw_data[15:8])
                        : yf2_we ? (q8_oc[0] ? q8_y  : q8_y2)
                        : y2_we  ? (y_wa[7] ? q8_y  : q8_y2) : y_wd;
    wire [7:0]  ym_wd2  = yl_we  ? (y_wa[7] ? xw_data[31:24] : xw_data[23:16])
                        : yf2_we ? (q8_oc[0] ? q8_y2 : q8_y)
                        : y2_we  ? (y_wa[7] ? q8_y2 : q8_y) : y_wd;
    wire [7:0]  ym_wd3  = yl_we  ? (y_wa[7] ? xw_data[23:16] : xw_data[31:24])
                        : yf2_we ? (q8_oc[0] ? q8_y  : q8_y2)
                        : y2_we  ? (y_wa[7] ? q8_y  : q8_y2) : y_wd;
    reg  [13:0] y_raddr;
    always @(posedge clk) begin
        if (state == S_IDLE)       flat_n <= 17'd0;
        else if (y_we && f_flat)   flat_n <= flat_n + 17'd1;
    end
    always @(posedge clk) begin
        // 每個 word 依位址 bit 7 (= row[0]) 奇偶交換偶／奇 byte lane，
        // 使 f_fc2（同一拍寫同一通道的偶數列與奇數列）與 f_2x（同一拍寫同一列的兩個通道）
        // 都能無衝突地寫入不同的 byte-lane BRAM。
        if (ym_we0) ymem0[ym_wa_e] <= ym_wd_e;
        if (ym_we1) ymem1[ym_wa_o] <= ym_wd_o;
        if (ym_we2) ymem2[ym_wa_e] <= ym_wd2;
        if (ym_we3) ymem3[ym_wa_o] <= ym_wd3;
        ym0_q   <= ymem0[y_rd];
        ym1_q   <= ymem1[y_rd];
        ym2_q   <= ymem2[y_rd];
        ym3_q   <= ymem3[y_rd];
        y_rd7_q <= y_rd[7];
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
    wire        r_ld  = yl_we && (op_mode == OP_YLOAD);
    wire        r_we  = y_we && lntail;
    wire        r2_we = y2_we && lntail;
    always @(posedge clk) begin
        if (r_ld || (r_we && y_wl == 2'd0)) rmem0[y_wa] <= r_ld ? xw_data[7:0]   : q8_y;
        if (r_ld || (r_we && y_wl == 2'd1) || r2_we && y_wl == 2'd0)
            rmem1[y_wa] <= r_ld ? xw_data[15:8] : r2_we ? q8_y2 : q8_y;
        if (r_ld || (r_we && y_wl == 2'd2)) rmem2[y_wa] <= r_ld ? xw_data[23:16] : q8_y;
        if (r_ld || (r_we && y_wl == 2'd3) || r2_we && y_wl == 2'd2)
            rmem3[y_wa] <= r_ld ? xw_data[31:24] : r2_we ? q8_y2 : q8_y;
        rq0 <= rmem0[{q7_t, q7_oc[8:2]}];
        rq1 <= rmem1[{q7_t, q7_oc[8:2]}];
        rq2 <= rmem2[{q7_t, q7_oc[8:2]}];
        rq3 <= rmem3[{q7_t, q7_oc[8:2]}];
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
    wire        e_uses_y  = sm_mode || f_ln_ysrc ||
                            (!lntail && !f_tbl &&
                             (sel_a == SEL_STORE || sel_b == SEL_STORE));
    wire        e_rd_next = (state == S_EW) && e_take && e_uses_y && (ec[1:0] == 2'd0);
    wire        mean_wr   = (op_mode == OP_MEAN);
    wire [8:0]  mean_words = ({1'b0, rows} + 9'd3) >> 2;
    reg  [14:0] y_contig_words;
    always @(posedge clk) begin
        y_contig_words <= rows * outc[9:2];
    end
    wire        y_contig  = !ov_run && !f_flat && !mean_wr && !ew_mode &&
                            (y_contig_words != 15'd0) &&
                            (y_stride == {22'd0, outc});
    reg  [6:0]  y_iss_r;

    wire [10:0] y_to_4k   = 11'd1024 - {1'b0, y_addr[11:2]};
    wire [10:0] y_cap     = (y_to_4k > 11'd256) ? 11'd256 : y_to_4k;
    wire [8:0]  y_beats_n = (y_left < {4'd0, y_cap}) ? y_left[8:0] : y_cap[8:0];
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
                         : y_contig ? {y_iss_r, y_k[6:0]}
                         :            {y_row[6:0], y_k[6:0]};
                if (y_contig) begin
                    if ({1'b0, y_k[6:0]} + 8'd1 == outc[9:2]) begin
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
                    y_state    <= Y_ROW;
                end
                Y_ROW: if (!ov_run || rows_done > y_row || (f_ysrc && !f_tbl)) begin
                    y_addr  <= y_row_addr;
                    y_left  <= f_flat   ? flat_n[16:2]
                             : y_contig ? y_contig_words
                             : mean_wr  ? {6'd0, mean_words}
                             :            {7'd0, outc[9:2]};
                    y_k     <= 14'd0;
                    y_iss_r <= 7'd0;
                    y_state <= Y_CALC;
                end
                Y_CALC: begin
                    y_beats   <= y_beats_n;
                    y_iss     <= y_beats_n;
                    y_sent    <= y_beats_n;
                    m_awaddr  <= y_addr;
                    m_awlen   <= y_beats_n[7:0] - 8'd1;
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
                    end else if (f_flat || y_contig || mean_wr || y_row + 8'd1 == rows) begin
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
                 (op_mode == OP_ADD || op_mode == OP_SUB || op_mode == OP_SQDIFF ||
                  op_mode == OP_MUL || lntail);
    // 最後一個元素已存入的列數（逐元素運算）
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)       rows_done <= 8'd0;
        else if (state == S_IDLE || e_start) rows_done <= 8'd0;
        else if (q8_v && ew_mode && q8_oc == oc_last)
                          rows_done <= rows_done + 8'd1;
    end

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
                        rd_base  <= b_ptr;
                        rd_total <= {10'd0, outc};      // 每個通道一個 32-bit bias
                        rd_go    <= 1'b1;
                        state    <= S_BIAS;
                    end else if (start_load_x) begin    // 先載入 STORE 運算元
                        rd_base  <= x_ptr;
                        rd_total <= x_beats;
                        rd_go    <= 1'b1;
                        state    <= S_XLOAD;
                    end else begin
                        rd_base  <= w_ptr;              // STREAM 運算元（若有的話）
                        rd_total <= w_beats;
                        rd_go    <= ew_stream;
                        e_start  <= 1'b1;
                        yw_go    <= ov_en;
                        ov_run   <= ov_en;
                        state    <= S_EW;
                    end
                end
                S_BIAS: if (rd_idle) begin
                    if (load_x_r) begin
                        rd_base  <= x_ptr;
                        rd_total <= x_beats;
                        rd_go    <= 1'b1;
                        state    <= S_XLOAD;
                    end else begin
                        rd_base  <= w_ptr;
                        rd_total <= w_beats;
                        rd_go    <= 1'b1;
                        state    <= S_WSTREAM;
                    end
                end
                // reader 停下時最後一個 beat 還在拆解中，
                // 所以要等序列化器（以及寫入 pipeline）清空。
                S_XLOAD: if (rd_idle && !bs_valid && !xw_en) begin
                    rd_base  <= w_ptr;
                    rd_total <= w_beats;
                    if (op_mode == OP_YLOAD) begin      // 只做 Y store 載入
                        state   <= S_DONE;
                    end else if (ew_mode) begin
                        rd_go   <= ew_stream;
                        e_start <= 1'b1;
                        yw_go   <= ov_en;
                        ov_run  <= ov_en;
                        state   <= S_EW;
                    end else begin
                        rd_go <= 1'b1;
                        state <= S_WSTREAM;
                    end
                end
                // 逐元素模式：所有元素都已發出，且串流資料已全部用完
                S_EW: if (!e_active && !e_start && rd_idle && !bs_valid) begin
                    drain <= 5'd24;
                    state <= S_WFIN;
                end
                S_WSTREAM: if (rd_idle && (f_wcomp ? (wc_done && !wc_r1_v && !wc_d1_v &&
                                                      !wc_d1_more && wc_ocnt == 2'd0)
                                                   : !bs_valid)) begin
                    drain <= 5'd24;
                    state <= S_WFIN;
                end
                S_WFIN: begin
                    // 當沒有 pending 的列、且 pipeline 有足夠時間排空後，
                    // 每一列都已被擷取並 requantize 完畢
                    if (fin_pending || ser_active || s1_v || s2_v ||
                        p0_v || p1_v || p2_v || p3_v || p4_v || p5_v || p6_cap ||
                        ew_busy || (|ra_sr)) begin
                        drain <= 5'd24;
                    end else if (drain != 5'd0) begin
                        drain <= drain - 5'd1;
                    end else if (ov_run) begin
                        state <= S_YWRITE;              // 已經在寫回中
                    end else if (op_mode == OP_ROWSUM || sm_mode || f_keep_y || f_tox) begin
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
endmodule
