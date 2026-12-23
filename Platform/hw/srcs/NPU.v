`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// NPU 頂層：指令解碼，以及兩個引擎之間共用 AXI。
//
//   funct3 = 1  CACHE         rs1 = 位址，rs2 = byte 數：讓 D-cache 與 NPU
//                             即將對記憶體 [address, address + count) 所做的
//                             操作保持一致
//                               funct7[0] = 0  NPU 將會「讀」這段：把所有 dirty
//                                              line 寫回（line 仍保持 valid）
//                               funct7[0] = 1  NPU 將會「寫」這段：丟掉所有 line；
//                                              第一條與最後一條 line 會先寫回
//                                              （可能與相鄰資料共用同一條 line）
//   funct3 = 3, 4             （早期階段的內積引擎；已移除，它的 DSP48E1 都給了
//                             矩陣引擎。兩者都立即回傳 0。）
//   funct3 = 5  FC_CFG        rs1 = 暫存器編號，rs2 = 值              (npu_fc.v)
//   funct3 = 6  FC_START      funct7[0] = 0：執行一個 block
//                               rs1[0] = 先把 x 載入 X store
//                               block 寫回完成後回傳 0
//                             funct7[0] = 1：從 DDR 填入一塊小記憶體
//                               rs1[15:12] = 哪一塊（編號同 VEC），
//                               rs1[10:0] = word 數，rs2 = 位址
//   funct3 = 7  VEC           funct7[0] = 0：寫入小記憶體，
//                               rs1[13:10] = 0 rowvec, 1 colvec, 2 tab1, 3 tab2,
//                                            4 rmult, 5 rshift, 6 postlut,
//                                            7 rowvec2, 8 colw, 9 tab3,
//                                            10 wcomp (Huffman codebook)
//                               rs1[9:0] = word 索引，rs2 = 資料
//                             funct7[0] = 1：回傳順帶算好的總和，
//                               rs1[10] = 0 列總和 rs1[6:0]
//                               rs1[10] = 1 行總和 rs1[8:0]
//
//   funct3 = 2  LIST          rs1 = 命令表位址（rev 22）：NPU 自己從 DDR 讀出命令
//                             逐條執行，到 END 才回應。格式見下方執行器。
//
// 同一時間只會有一個引擎在動（每道指令都會讓 CPU 停住直到 NPU_done），
// 所以 AXI master 訊號直接在兩者之間切換即可。
// AXI 埠列表與範本相同，沒有更動。
//////////////////////////////////////////////////////////////////////////////////


module NPU (
    input clk,
    input rst_n,

    // CPU 介面 //
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output reg [31:0] NPU_out,
    input             NPU_start,
    output reg        NPU_done,

    input [ 3:0] funct3_i,
    input [31:0] funct7_i,

    // AXI4 Master 介面 (M_AXI) //
    // AW Channel
    //output  [3:0] M_AXI_AWID,
    output [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output M_AXI_AWVALID,
    input M_AXI_AWREADY,
    // W Channel
    output [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output M_AXI_WLAST,
    output M_AXI_WVALID,
    input M_AXI_WREADY,

    // B Channel
    //input [3:0] M_AXI_BID,
    input [1:0] M_AXI_BRESP,
    //input [15:0] M_AXI_BUSER,
    input M_AXI_BVALID,
    output M_AXI_BREADY,

    // AR Channel
    //output  [3:0] M_AXI_ARID,
    output [31:0] M_AXI_ARADDR,
    output [7:0]  M_AXI_ARLEN,
    output [2:0]  M_AXI_ARSIZE,
    output [1:0]  M_AXI_ARBURST,
    output        M_AXI_ARLOCK,
    output [3:0]  M_AXI_ARCACHE,
    output [2:0]  M_AXI_ARPROT,
    output [3:0]  M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output        M_AXI_ARVALID,
    input M_AXI_ARREADY,

    // R Channel
    input [3:0] M_AXI_RID,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY,

    // D-cache 請求介面（硬體 cache coherence，同 Lab 5）
    output [31:0] dcache_addr_o,       // 要操作的 cache line 內的位址
    output        dcache_wb_o,         // 1 個 cycle 的脈衝：line 若為 dirty 則寫回，並保持 valid
    output        dcache_invalidate_o, // 1 個 cycle 的脈衝：使該 line 失效 (invalidate)
    output        dcache_flush_o,      // 1 個 cycle 的脈衝：line 若為 dirty 則寫回，然後 invalidate
    input         dcache_idle_i,       // 沒有進行中的 CPU 記憶體存取，且 D-cache 處於 IDLE
    input         dcache_done_i        // 1 個 cycle 的脈衝：請求的操作已完成
);
    localparam F_CACHE       = 3'd1;
    localparam F_LIST        = 3'd2;
    localparam F_FC_CFG      = 3'd5;
    localparam F_FC_START    = 3'd6;
    localparam F_VEC         = 3'd7;

    // NPU 自己的 reset：同時啟動，晚一拍解除，並由合成器複製到負載附近
    // （110 MHz：block design 來的 reset 要從晶片另一頭繞過來）。
    (* max_fanout = 200 *) reg n_rst_n;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) n_rst_n <= 1'b0;
        else        n_rst_n <= 1'b1;
    end
    // CPU 送來的指令先在 NPU 內打一拍（rs1/rs2 從 CPU 的 forwarding 過來要橫跨
    // 整顆晶片）。每道指令都等 NPU_done，所以只是每道指令多一個 cycle。
    reg         c_start;
    reg  [31:0] c_rs1, c_rs2;
    reg  [2:0]  c_f3;
    reg         c_f7;
    always @(posedge clk or negedge n_rst_n) begin
        if (!n_rst_n) c_start <= 1'b0;
        else        c_start <= NPU_start;
    end
    always @(posedge clk) begin
        c_rs1 <= rs1_i;
        c_rs2 <= rs2_i;
        c_f3  <= funct3_i[2:0];
        c_f7  <= funct7_i[0];
    end
    // 命令表執行器送出的指令（全部是暫存器）；q_active 期間 CPU 停在 LIST 指令上
    reg         q_active;
    reg         q_start;
    reg  [31:0] q_rs1, q_rs2;
    reg  [2:0]  q_f3;
    reg         q_f7;
    reg         list_done;

    // 真正執行的指令
    wire        x_start = q_active ? q_start : c_start;
    wire [31:0] x_rs1   = q_active ? q_rs1   : c_rs1;
    wire [31:0] x_rs2   = q_active ? q_rs2   : c_rs2;
    wire        x_f7    = q_active ? q_f7    : c_f7;
    wire [2:0] f3     = q_active ? q_f3 : c_f3;
    wire is_fc_cfg    = (f3 == F_FC_CFG);
    wire is_fc_start  = (f3 == F_FC_START);
    wire is_vec       = (f3 == F_VEC);
    wire is_cache     = (f3 == F_CACHE);
    wire [31:0] rs_data;
    wire [31:0] cs_data;

    wire is_list      = (f3 == F_LIST);
    wire [11:0] act_cnt;
    wire        act_ovf, all_tied;
    wire        lw_we;
    wire [7:0]  lw_idx;
    wire [31:0] lw_data;

    // 矩陣引擎的連線
    wire        fc_busy;
    wire        fc_done;
    wire [31:0] fc_araddr, fc_awaddr, fc_wdata;
    wire [7:0]  fc_arlen, fc_awlen;
    wire        fc_arvalid, fc_rready, fc_awvalid, fc_wvalid, fc_wlast, fc_bready;

    // ------------------------------------------------------------------
    // 矩陣引擎
    // ------------------------------------------------------------------
    npu_fc u_fc (
        .clk(clk), .rst_n(n_rst_n),
        .cfg_we_i(x_start && is_fc_cfg), .cfg_idx_i(x_rs1[5:0]), .cfg_data_i(x_rs2),
        .vec_we(x_start && is_vec && !x_f7), .vec_sel(x_rs1[13:10]),
        .vec_idx(x_rs1[9:0]), .vec_data(x_rs2),
        .rs_idx(x_rs1[6:0]), .rs_data(rs_data),
        .cs_idx(x_rs1[8:0]), .cs_data(cs_data),
        .start_i(x_start && is_fc_start), .start_load_x_i(x_rs1[0]),
        .start_vload_i(x_f7), .vl_sel_i(x_rs1[15:12]), .vl_cnt_i(x_rs1[10:0]),
        .vl_ptr_i(x_rs2),
        .act_cnt_o(act_cnt), .act_ovf_o(act_ovf), .tied_o(all_tied),
        .lw_we(lw_we), .lw_idx(lw_idx), .lw_data(lw_data),
        .busy(fc_busy), .done(fc_done),
        .m_araddr(fc_araddr), .m_arlen(fc_arlen), .m_arvalid(fc_arvalid),
        .m_arready(M_AXI_ARREADY),
        .m_rdata(M_AXI_RDATA), .m_rvalid(M_AXI_RVALID),
        .m_rlast(M_AXI_RLAST),
        .m_rready(fc_rready),
        .m_awaddr(fc_awaddr), .m_awlen(fc_awlen), .m_awvalid(fc_awvalid),
        .m_awready(M_AXI_AWREADY),
        .m_wdata(fc_wdata), .m_wvalid(fc_wvalid), .m_wlast(fc_wlast),
        .m_wready(M_AXI_WREADY),
        .m_bvalid(M_AXI_BVALID), .m_bready(fc_bready)
    );

    // ------------------------------------------------------------------
    // AXI master：兩組通道都屬於 npu_fc
    // ------------------------------------------------------------------
    assign M_AXI_ARADDR  = fc_araddr;
    assign M_AXI_ARLEN   = fc_arlen;
    assign M_AXI_ARVALID = fc_arvalid;
    assign M_AXI_RREADY  = fc_rready;
    assign M_AXI_ARSIZE  = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    assign M_AXI_AWADDR  = fc_awaddr;
    assign M_AXI_AWLEN   = fc_awlen;
    assign M_AXI_AWVALID = fc_awvalid;
    assign M_AXI_AWSIZE  = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;
    assign M_AXI_WDATA   = fc_wdata;
    assign M_AXI_WSTRB   = 4'b1111;
    assign M_AXI_WLAST   = fc_wlast;
    assign M_AXI_WVALID  = fc_wvalid;
    assign M_AXI_BREADY  = fc_bready;

    // ------------------------------------------------------------------
    // D-cache walker：每條 32-byte line 發一個請求，期間 CACHE 指令讓 CPU
    // 停在 EX 等待。
    //
    // Backend_top 會把請求暫存起來（cycle t），若 D-cache 在下一個 cycle
    // (t+1) 處於 IDLE 就會處理它；D-cache 的 done 輸出是暫存器，所以 done
    // 在 t+2 出現。invalidate，以及對非 dirty line 的 write-back / flush，
    // 會在 t+1 完成並讓 D-cache 留在 IDLE，因此 walker 每個 cycle 送出一條
    // line，並在 t+2 檢查 t 送出的那條是否已 done。dirty line 的 write-back
    // 會讓 D-cache 經過 WM / WMEND（只有最後才 done），在它之後送出的兩條
    // line 會被忽略：當某條 line 的 done 沒出現時，walker 會等到 IDLE，
    // 再從那條 line 重新開始。同一條 line 做兩次並無害處（已經寫回或丟掉了，
    // 沒事可做）。等待 IDLE 期間出現的 done，以及等待後送出的 line 尚未
    // 到期前出現的 done，都不予理會。
    // ------------------------------------------------------------------
    localparam C_IDLE = 3'd0, C_WAIT_IDLE = 3'd1, C_ISSUE = 3'd2,
               C_DRAIN = 3'd3, C_FIN = 3'd4;
    reg  [2:0]  c_state;
    reg  [31:0] c_addr;       // C_ISSUE 時請求的 line
    reg  [31:0] c_head;       // 範圍內的第一條 line
    reg  [31:0] c_last;       // 範圍內的最後一條 line
    reg  [31:0] c_h1, c_h2;   // 一個與兩個 cycle 前請求的 line
    reg         c_v1, c_v2;   // ……以及當時是否真的有請求
    reg         c_prepare;    // 1：這段範圍將被 NPU 寫入
    reg         c_is_head;    // c_addr == c_head（提前一拍算好，105 MHz）
    reg         c_is_last;    // c_addr == c_last（提前一拍算好，105 MHz）
    reg         cache_done;
    wire [31:0] c_end   = x_rs1 + x_rs2 - 32'd1;
    wire [31:0] c_next  = c_addr + 32'd32;
    wire        c_edge  = c_is_head || c_is_last;
    wire        c_req   = (c_state == C_ISSUE);
    wire        c_lost  = c_v2 && !dcache_done_i;   // c_h2 沒有及時完成

    always @(posedge clk or negedge n_rst_n) begin
        if (!n_rst_n) begin
            c_state    <= C_IDLE;
            c_v1       <= 1'b0;
            c_v2       <= 1'b0;
            c_is_head  <= 1'b0;
            c_is_last  <= 1'b0;
            cache_done <= 1'b0;
        end else begin
            cache_done <= 1'b0;
            case (c_state)
                C_IDLE: if (x_start && is_cache) begin
                    c_addr    <= {x_rs1[31:5], 5'd0};
                    c_head    <= {x_rs1[31:5], 5'd0};
                    c_last    <= {c_end[31:5], 5'd0};
                    c_is_head <= 1'b1;
                    c_is_last <= (x_rs1[31:5] == c_end[31:5]);
                    c_prepare <= x_f7;
                    c_v1      <= 1'b0;
                    c_v2      <= 1'b0;
                    c_state   <= (x_rs2 == 32'd0) ? C_FIN : C_WAIT_IDLE;
                end
                C_WAIT_IDLE: begin
                    c_v1 <= 1'b0;
                    c_v2 <= 1'b0;
                    if (dcache_idle_i) c_state <= C_ISSUE;
                end
                C_ISSUE, C_DRAIN: if (c_lost) begin
                    c_addr    <= c_h2;              // 從較慢的那條 line 重來
                    c_is_head <= (c_h2 == c_head);
                    c_is_last <= (c_h2 == c_last);
                    c_v1      <= 1'b0;
                    c_v2      <= 1'b0;
                    c_state   <= C_WAIT_IDLE;
                end else begin
                    c_h2 <= c_h1;
                    c_v2 <= c_v1;
                    c_h1 <= c_addr;
                    c_v1 <= (c_state == C_ISSUE);
                    if (c_state == C_ISSUE) begin
                        if (c_is_last) begin
                            c_state <= C_DRAIN;
                        end else begin
                            c_addr    <= c_next;
                            c_is_head <= 1'b0;
                            c_is_last <= (c_next == c_last);
                        end
                    end else if (!c_v1) begin
                        c_state <= C_FIN;         // 最後一條 line 已完成
                    end
                end
                C_FIN: begin
                    cache_done <= 1'b1;
                    c_state    <= C_IDLE;
                end
                default: c_state <= C_IDLE;
            endcase
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (n_rst_n && (c_state == C_ISSUE) &&
            ((c_is_head !== (c_addr == c_head)) || (c_is_last !== (c_addr == c_last)))) begin
            $display("NPU: c_is_head/c_is_last mismatch at %0t", $time);
            $fatal;
        end
    end
`endif
    assign dcache_addr_o       = c_addr;
    assign dcache_wb_o         = c_req && !c_prepare;
    assign dcache_flush_o      = c_req && c_prepare && c_edge;
    assign dcache_invalidate_o = c_req && c_prepare && !c_edge;

    // 命令表執行器（rev 22）
    //
    // 命令表是 Prepare 時錄下來的 NPU 指令流（sw/project/npu_seq.cc），每條 8 byte：
    //   word 0：{op[31:28], f7[27], imm[26:0]}    word 1：data
    //     op 0  END      結束，CPU 的 LIST 指令完成
    //     op 1  CACHE    rs1 = data（位址），rs2 = imm（byte 數）
    //     op 5  FC_CFG   rs1 = imm（暫存器），rs2 = data
    //     op 6  FC_START rs1 = imm，rs2 = data
    //     op 7  VEC 寫入 rs1 = imm，rs2 = data
    //     op 2  JUMP     條件成立就跳到位址 data；imm[13:12] = 條件：
    //                      0 一定跳   1 act_cnt > imm[11:0]
    //                      2 act_cnt 溢位   3 上一個 maxtrack 工作「不是」每列全同
    // 一次讀 32 條（64 beat）進緩衝，讀取用的是 npu_fc 既有的小記憶體載入路徑
    // （FC_START f7 = 1，小記憶體編號 11）。FC_CFG 兩個 cycle 一條；其餘等 done。
    // ------------------------------------------------------------------
    localparam Q_IDLE = 3'd0, Q_LOAD = 3'd1, Q_LWAIT = 3'd2, Q_RD = 3'd3,
               Q_EX = 3'd4, Q_WAIT = 3'd5;
    (* ram_style = "distributed" *) reg [31:0] lb_hdr [0:63];
    (* ram_style = "distributed" *) reg [31:0] lb_dat [0:63];
    reg  [2:0]  q_st;
    reg  [31:0] q_pc;          // 緩衝裡 512 B 對齊的第一條命令位址
    reg  [6:0]  q_idx;         // 下一條；64 = 緩衝用完
    reg  [5:0]  q_load_idx;    // Q_LOAD 完成後起始的條目索引
    reg  [31:0] q_hdr, q_dat;
    reg         q_step_done;   // fc_done / cache_done，打一拍
    wire [3:0]  q_op   = q_hdr[31:28];
    wire        q_cond = (q_hdr[13:12] == 2'd0) ||
                         (q_hdr[13:12] == 2'd1 && act_cnt > q_hdr[11:0]) ||
                         (q_hdr[13:12] == 2'd2 && act_ovf) ||
                         (q_hdr[13:12] == 2'd3 && !all_tied);
    always @(posedge clk) begin
        if (lw_we && !lw_idx[0]) lb_hdr[lw_idx[6:1]] <= lw_data;
        if (lw_we &&  lw_idx[0]) lb_dat[lw_idx[6:1]] <= lw_data;
        if (q_st == Q_RD) begin
            q_hdr <= lb_hdr[q_idx[5:0]];
            q_dat <= lb_dat[q_idx[5:0]];
        end
    end
    always @(posedge clk or negedge n_rst_n) begin
        if (!n_rst_n) begin
            q_st        <= Q_IDLE;
            q_active    <= 1'b0;
            q_start     <= 1'b0;
            list_done   <= 1'b0;
            q_step_done <= 1'b0;
            q_load_idx  <= 6'd0;
        end else begin
            q_start     <= 1'b0;
            list_done   <= 1'b0;
            q_step_done <= q_active && (fc_done || cache_done);
            case (q_st)
                Q_IDLE: if (c_start && is_list) begin
                    q_active   <= 1'b1;
                    q_pc       <= {c_rs1[31:9], 9'd0};
                    q_load_idx <= c_rs1[8:3];
                    q_st       <= Q_LOAD;
                end
                Q_LOAD: begin
                    q_start <= 1'b1;
                    q_f3    <= F_FC_START;
                    q_f7    <= 1'b1;
                    q_rs1   <= {16'd0, 4'd11, 1'b0, 11'd128};
                    q_rs2   <= q_pc;
                    q_idx   <= {1'b0, q_load_idx};
                    q_st    <= Q_LWAIT;
                end
                Q_LWAIT: if (q_step_done) q_st <= Q_RD;
                Q_RD: if (q_idx[6]) begin
                    q_pc       <= q_pc + 32'd512;
                    q_load_idx <= 6'd0;
                    q_st       <= Q_LOAD;
                end else begin
                    q_idx <= q_idx + 7'd1;
                    q_st  <= Q_EX;
                end
                Q_EX: begin
                    q_f3  <= q_op[2:0];
                    q_f7  <= q_hdr[27];
                    q_rs1 <= (q_op == 4'd1) ? q_dat : {5'd0, q_hdr[26:0]};
                    q_rs2 <= (q_op == 4'd1) ? {5'd0, q_hdr[26:0]} : q_dat;
                    case (q_op)
                        4'd5, 4'd7: begin
                            q_start <= 1'b1;
                            q_st    <= Q_RD;
                        end
                        4'd1, 4'd6: begin
                            q_start <= 1'b1;
                            q_st    <= Q_WAIT;
                        end
                        4'd2: if (q_cond) begin
                            if (q_dat[31:9] == q_pc[31:9]) begin
                                q_idx <= {1'b0, q_dat[8:3]};
                                q_st  <= Q_RD;
                            end else begin
                                q_pc       <= {q_dat[31:9], 9'd0};
                                q_load_idx <= q_dat[8:3];
                                q_st       <= Q_LOAD;
                            end
                        end else begin
                            q_st <= Q_RD;
                        end
                        default: begin              // END
                            list_done <= 1'b1;
                            q_active  <= 1'b0;
                            q_st      <= Q_IDLE;
                        end
                    endcase
                end
                Q_WAIT: if (q_step_done) q_st <= Q_RD;
                default: q_st <= Q_IDLE;
            endcase
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (n_rst_n && q_st == Q_EX && q_op != 4'd0 && q_op != 4'd1 && q_op != 4'd2 &&
            q_op != 4'd5 && q_op != 4'd6 && q_op != 4'd7) begin
            $display("NPU: bad list entry %h %h (pc %h, index %0d) at %0t", q_hdr, q_dat, q_pc, q_idx, $time);
            $fatal;
        end
    end
`endif

    // ------------------------------------------------------------------
    // 完成：每道指令產生一個暫存的 NPU_done 脈衝
    // ------------------------------------------------------------------
    // 立即完成的指令：FC_CFG、VEC 寫入，以及任何未知的 funct3。
    // VEC 讀取會晚一個 cycle 回應：c_rs1 在整道指令期間保持穩定，
    // 所以總和記憶體有完整的一個 cycle 可以讀取。
    // 命令表執行期間（q_active）只有 list_done 會回應 CPU。
    wire vec_read = is_vec && x_f7;
    wire quick    = c_start && !q_active && !is_fc_start && !is_cache && !is_list && !vec_read;
    reg  vec_rd_pending, vec_rd_p2;
    reg  [31:0] vec_rd_q;             // 小記憶體讀出後再存一拍（120 MHz）
    always @(posedge clk) vec_rd_q <= c_rs1[10] ? cs_data : rs_data;

    always @(posedge clk or negedge n_rst_n) begin
        if (!n_rst_n) begin
            NPU_done <= 1'b0;
            NPU_out  <= 32'd0;
            vec_rd_pending <= 1'b0;
            vec_rd_p2      <= 1'b0;
        end else begin
            vec_rd_pending <= c_start && !q_active && vec_read;
            vec_rd_p2      <= vec_rd_pending;
            NPU_done <= (!q_active && (fc_done || cache_done)) || list_done || quick || vec_rd_p2;
            if (vec_rd_p2) NPU_out <= vec_rd_q;
            else if (fc_done || quick || list_done) NPU_out <= 32'd0;
        end
    end
endmodule
