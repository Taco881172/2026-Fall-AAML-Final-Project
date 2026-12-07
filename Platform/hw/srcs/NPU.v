`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// NPU top level: instruction decode and AXI sharing between two engines.
//
//   funct3 = 1  CACHE         rs1 = address, rs2 = byte count: make the D-cache
//                             consistent with what the NPU is about to do to
//                             [address, address + count) in memory
//                               funct7[0] = 0  the NPU will READ it: write every
//                                              dirty line back (lines stay valid)
//                               funct7[0] = 1  the NPU will WRITE it: drop every
//                                              line; the first and last line are
//                                              written back first (a neighbour
//                                              may share them)
//   funct3 = 3, 4             (the dot-product engine of the first stages; it
//                             is gone, its DSP48E1s went to the matrix engine.
//                             Both return 0 at once.)
//   funct3 = 5  FC_CFG        rs1 = register index, rs2 = value      (npu_fc.v)
//   funct3 = 6  FC_START      funct7[0] = 0: run a block
//                               rs1[0] = load x into the X store first
//                               returns 0 when the block has been written back
//                             funct7[0] = 1: fill a small memory from DDR
//                               rs1[15:12] = which (as for VEC),
//                               rs1[10:0] = words, rs2 = address
//   funct3 = 7  VEC           funct7[0] = 0: write a small memory,
//                               rs1[13:10] = 0 rowvec, 1 colvec, 2 tab1, 3 tab2,
//                                            4 rmult, 5 rshift, 6 postlut,
//                                            7 rowvec2, 8 colw, 9 tab3
//                               rs1[9:0] = word index, rs2 = data
//                             funct7[0] = 1: returns a sum computed on the side,
//                               rs1[10] = 0 row sum rs1[6:0]
//                               rs1[10] = 1 column sum rs1[8:0]
//
// Only one engine is ever active (every instruction blocks the CPU until
// NPU_done), so the AXI master signals are simply switched between them.
// The AXI port list is unchanged from the template.
//////////////////////////////////////////////////////////////////////////////////


module NPU (
    input clk,
    input rst_n,

    // CPU Interface //
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output reg [31:0] NPU_out,
    input             NPU_start,
    output reg        NPU_done,

    input [ 3:0] funct3_i,
    input [31:0] funct7_i,

    // AXI4 Master Interface (M_AXI) //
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

    // D-cache request interface (hardware cache coherence, as in Lab 5)
    output [31:0] dcache_addr_o,       // address inside the cache line to operate on
    output        dcache_wb_o,         // 1-cycle pulse: write the line back if dirty, keep it valid
    output        dcache_invalidate_o, // 1-cycle pulse: invalidate the line
    output        dcache_flush_o,      // 1-cycle pulse: write the line back if dirty, then invalidate it
    input         dcache_idle_i,       // no CPU memory access in flight and the D-cache is in IDLE
    input         dcache_done_i        // 1-cycle pulse: the requested operation has finished
);
    localparam F_CACHE       = 3'd1;
    localparam F_FC_CFG      = 3'd5;
    localparam F_FC_START    = 3'd6;
    localparam F_VEC         = 3'd7;

    wire [2:0] f3     = funct3_i[2:0];
    wire is_fc_cfg    = (f3 == F_FC_CFG);
    wire is_fc_start  = (f3 == F_FC_START);
    wire is_vec       = (f3 == F_VEC);
    wire is_cache     = (f3 == F_CACHE);
    wire [31:0] rs_data;
    wire [31:0] cs_data;

    // matrix-engine wires
    wire        fc_busy;
    wire        fc_done;
    wire [31:0] fc_araddr, fc_awaddr, fc_wdata;
    wire [7:0]  fc_arlen, fc_awlen;
    wire        fc_arvalid, fc_rready, fc_awvalid, fc_wvalid, fc_wlast, fc_bready;

    // ------------------------------------------------------------------
    // matrix engine
    // ------------------------------------------------------------------
    npu_fc u_fc (
        .clk(clk), .rst_n(rst_n),
        .cfg_we(NPU_start && is_fc_cfg), .cfg_idx(rs1_i[5:0]), .cfg_data(rs2_i),
        .vec_we(NPU_start && is_vec && !funct7_i[0]), .vec_sel(rs1_i[13:10]),
        .vec_idx(rs1_i[9:0]), .vec_data(rs2_i),
        .rs_idx(rs1_i[6:0]), .rs_data(rs_data),
        .cs_idx(rs1_i[8:0]), .cs_data(cs_data),
        .start(NPU_start && is_fc_start), .start_load_x(rs1_i[0]),
        .start_vload(funct7_i[0]), .vl_sel(rs1_i[15:12]), .vl_cnt(rs1_i[10:0]),
        .vl_ptr(rs2_i),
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
    // AXI master: both channels are npu_fc's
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
    // D-cache walker: one request per 32-byte line, while the CACHE
    // instruction keeps the CPU waiting in EX.
    //
    // Backend_top registers a request (cycle t) and the D-cache handles it in
    // the next cycle (t+1) if it is in IDLE then; its done output is a
    // register, so done shows at t+2. An invalidate, and a write-back / flush
    // of a line that is not dirty, finish at t+1 and leave the D-cache in
    // IDLE, so the walker sends one line per cycle and checks at t+2 that the
    // line sent at t is done. A dirty write-back takes the D-cache through
    // WM / WMEND (done only at the end), and the two lines sent after it are
    // ignored: when a line's done is missing, the walker waits for IDLE and
    // starts again from that line. Doing a line twice is harmless (written
    // back or dropped already: nothing to do). Any done that shows while it
    // waits for IDLE, or before a line sent after the wait can be due, is
    // not looked at.
    // ------------------------------------------------------------------
    localparam C_IDLE = 3'd0, C_WAIT_IDLE = 3'd1, C_ISSUE = 3'd2,
               C_DRAIN = 3'd3, C_FIN = 3'd4;
    reg  [2:0]  c_state;
    reg  [31:0] c_addr;       // line requested in C_ISSUE
    reg  [31:0] c_head;       // first line of the range
    reg  [31:0] c_last;       // last line of the range
    reg  [31:0] c_h1, c_h2;   // lines requested one and two cycles ago
    reg         c_v1, c_v2;   // ... and whether they were
    reg         c_prepare;    // 1: range will be written by the NPU
    reg         cache_done;
    wire [31:0] c_end   = rs1_i + rs2_i - 32'd1;
    wire        c_edge  = (c_addr == c_head) || (c_addr == c_last);
    wire        c_req   = (c_state == C_ISSUE);
    wire        c_lost  = c_v2 && !dcache_done_i;   // c_h2 did not finish in time

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            c_state    <= C_IDLE;
            c_v1       <= 1'b0;
            c_v2       <= 1'b0;
            cache_done <= 1'b0;
        end else begin
            cache_done <= 1'b0;
            case (c_state)
                C_IDLE: if (NPU_start && is_cache) begin
                    c_addr    <= {rs1_i[31:5], 5'd0};
                    c_head    <= {rs1_i[31:5], 5'd0};
                    c_last    <= {c_end[31:5], 5'd0};
                    c_prepare <= funct7_i[0];
                    c_v1      <= 1'b0;
                    c_v2      <= 1'b0;
                    c_state   <= (rs2_i == 32'd0) ? C_FIN : C_WAIT_IDLE;
                end
                C_WAIT_IDLE: begin
                    c_v1 <= 1'b0;
                    c_v2 <= 1'b0;
                    if (dcache_idle_i) c_state <= C_ISSUE;
                end
                C_ISSUE, C_DRAIN: if (c_lost) begin
                    c_addr  <= c_h2;              // again from the slow line
                    c_v1    <= 1'b0;
                    c_v2    <= 1'b0;
                    c_state <= C_WAIT_IDLE;
                end else begin
                    c_h2 <= c_h1;
                    c_v2 <= c_v1;
                    c_h1 <= c_addr;
                    c_v1 <= (c_state == C_ISSUE);
                    if (c_state == C_ISSUE) begin
                        if (c_addr == c_last) c_state <= C_DRAIN;
                        else                  c_addr  <= c_addr + 32'd32;
                    end else if (!c_v1) begin
                        c_state <= C_FIN;         // the last line is done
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
    assign dcache_addr_o       = c_addr;
    assign dcache_wb_o         = c_req && !c_prepare;
    assign dcache_flush_o      = c_req && c_prepare && c_edge;
    assign dcache_invalidate_o = c_req && c_prepare && !c_edge;

    // ------------------------------------------------------------------
    // completion: one registered NPU_done pulse per instruction
    // ------------------------------------------------------------------
    // Instructions that finish at once: FC_CFG, VEC write and any unknown
    // funct3. A VEC read answers one cycle later: rs1/rs2 stay stable for the
    // whole instruction, so the sum memories get a full cycle to be read.
    wire vec_read = is_vec && funct7_i[0];
    wire quick    = NPU_start && !is_fc_start && !is_cache && !vec_read;
    reg  vec_rd_pending;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            NPU_done <= 1'b0;
            NPU_out  <= 32'd0;
            vec_rd_pending <= 1'b0;
        end else begin
            vec_rd_pending <= NPU_start && vec_read;
            NPU_done <= fc_done || cache_done || quick || vec_rd_pending;
            if (fc_done)             NPU_out <= 32'd0;
            else if (vec_rd_pending) NPU_out <= rs1_i[10] ? cs_data : rs_data;
            else if (quick)          NPU_out <= 32'd0;
        end
    end
endmodule
