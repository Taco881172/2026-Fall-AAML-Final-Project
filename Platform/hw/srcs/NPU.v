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
//   funct3 = 3  DOT_SET_PTR   rs1 = ptr_a, rs2 = ptr_b              (npu_dot.v)
//   funct3 = 4  DOT_RUN       rs1 = N, rs2 = offset, funct7[0] = reuse a[]
//                             returns the dot product
//   funct3 = 5  FC_CFG        rs1 = register index, rs2 = value      (npu_fc.v)
//   funct3 = 6  FC_START      rs1[0] = load x into the X store first
//                             returns 0 when the block has been written back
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
    localparam F_DOT_SET_PTR = 3'd3;
    localparam F_DOT_RUN     = 3'd4;
    localparam F_FC_CFG      = 3'd5;
    localparam F_FC_START    = 3'd6;
    localparam F_VEC         = 3'd7;

    wire [2:0] f3     = funct3_i[2:0];
    wire is_dot       = (f3 == F_DOT_SET_PTR) || (f3 == F_DOT_RUN);
    wire is_fc_cfg    = (f3 == F_FC_CFG);
    wire is_fc_start  = (f3 == F_FC_START);
    wire is_vec       = (f3 == F_VEC);
    wire is_cache     = (f3 == F_CACHE);
    wire [31:0] rs_data;
    wire [31:0] cs_data;

    // matrix-engine wires (declared first: fc_busy steers the AXI sharing)
    wire        fc_busy;
    wire        fc_done;
    wire [31:0] fc_araddr, fc_awaddr, fc_wdata;
    wire [7:0]  fc_arlen, fc_awlen;
    wire        fc_arvalid, fc_rready, fc_awvalid, fc_wvalid, fc_wlast, fc_bready;

    // ------------------------------------------------------------------
    // dot-product engine
    // ------------------------------------------------------------------
    wire [31:0] dot_out;
    wire        dot_done;
    wire [31:0] dot_araddr;
    wire [7:0]  dot_arlen;
    wire        dot_arvalid;
    wire        dot_rready;

    npu_dot u_dot (
        .clk(clk), .rst_n(rst_n),
        .rs1_i(rs1_i), .rs2_i(rs2_i),
        .NPU_out(dot_out), .NPU_start(NPU_start && is_dot), .NPU_done(dot_done),
        .funct3_i(funct3_i), .funct7_i(funct7_i),
        .M_AXI_AWADDR(), .M_AXI_AWLEN(), .M_AXI_AWSIZE(), .M_AXI_AWBURST(),
        .M_AXI_AWLOCK(), .M_AXI_AWCACHE(), .M_AXI_AWPROT(), .M_AXI_AWQOS(),
        .M_AXI_AWUSER(), .M_AXI_AWVALID(), .M_AXI_AWREADY(1'b0),
        .M_AXI_WDATA(), .M_AXI_WSTRB(), .M_AXI_WLAST(), .M_AXI_WVALID(),
        .M_AXI_WREADY(1'b0),
        .M_AXI_BRESP(2'b00), .M_AXI_BVALID(1'b0), .M_AXI_BREADY(),
        .M_AXI_ARADDR(dot_araddr), .M_AXI_ARLEN(dot_arlen), .M_AXI_ARSIZE(),
        .M_AXI_ARBURST(), .M_AXI_ARLOCK(), .M_AXI_ARCACHE(), .M_AXI_ARPROT(),
        .M_AXI_ARQOS(), .M_AXI_ARUSER(), .M_AXI_ARVALID(dot_arvalid),
        .M_AXI_ARREADY(M_AXI_ARREADY && !fc_busy),
        .M_AXI_RID(M_AXI_RID), .M_AXI_RDATA(M_AXI_RDATA),
        .M_AXI_RRESP(M_AXI_RRESP), .M_AXI_RLAST(M_AXI_RLAST),
        .M_AXI_RVALID(M_AXI_RVALID && !fc_busy), .M_AXI_RREADY(dot_rready)
    );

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
        .busy(fc_busy), .done(fc_done),
        .m_araddr(fc_araddr), .m_arlen(fc_arlen), .m_arvalid(fc_arvalid),
        .m_arready(M_AXI_ARREADY && fc_busy),
        .m_rdata(M_AXI_RDATA), .m_rvalid(M_AXI_RVALID && fc_busy),
        .m_rready(fc_rready),
        .m_awaddr(fc_awaddr), .m_awlen(fc_awlen), .m_awvalid(fc_awvalid),
        .m_awready(M_AXI_AWREADY),
        .m_wdata(fc_wdata), .m_wvalid(fc_wvalid), .m_wlast(fc_wlast),
        .m_wready(M_AXI_WREADY),
        .m_bvalid(M_AXI_BVALID), .m_bready(fc_bready)
    );

    // ------------------------------------------------------------------
    // AXI master: read channel switched by fc_busy, write channel is npu_fc's
    // ------------------------------------------------------------------
    assign M_AXI_ARADDR  = fc_busy ? fc_araddr  : dot_araddr;
    assign M_AXI_ARLEN   = fc_busy ? fc_arlen   : dot_arlen;
    assign M_AXI_ARVALID = fc_busy ? fc_arvalid : dot_arvalid;
    assign M_AXI_RREADY  = fc_busy ? fc_rready  : dot_rready;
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
    // instruction keeps the CPU waiting in EX
    // ------------------------------------------------------------------
    localparam C_IDLE = 3'd0, C_WAIT_IDLE = 3'd1, C_REQ = 3'd2,
               C_WAIT_DONE = 3'd3, C_FIN = 3'd4;
    reg  [2:0]  c_state;
    reg  [31:0] c_addr;       // current line
    reg  [31:0] c_last;       // last line of the range
    reg         c_prepare;    // 1: range will be written by the NPU
    reg         c_first;
    reg         cache_done;
    wire [31:0] c_end   = rs1_i + rs2_i - 32'd1;
    wire        c_edge  = c_first || (c_addr == c_last);
    wire        c_req   = (c_state == C_REQ);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            c_state    <= C_IDLE;
            cache_done <= 1'b0;
        end else begin
            cache_done <= 1'b0;
            case (c_state)
                C_IDLE: if (NPU_start && is_cache) begin
                    c_addr    <= {rs1_i[31:5], 5'd0};
                    c_last    <= {c_end[31:5], 5'd0};
                    c_prepare <= funct7_i[0];
                    c_first   <= 1'b1;
                    c_state   <= (rs2_i == 32'd0) ? C_FIN : C_WAIT_IDLE;
                end
                C_WAIT_IDLE: if (dcache_idle_i) c_state <= C_REQ;
                C_REQ: c_state <= C_WAIT_DONE;
                C_WAIT_DONE: if (dcache_done_i) begin
                    if (c_addr == c_last) begin
                        c_state <= C_FIN;
                    end else begin
                        c_addr  <= c_addr + 32'd32;
                        c_first <= 1'b0;
                        c_state <= C_WAIT_IDLE;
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
    wire quick    = NPU_start && !is_dot && !is_fc_start && !is_cache && !vec_read;
    reg  vec_rd_pending;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            NPU_done <= 1'b0;
            NPU_out  <= 32'd0;
            vec_rd_pending <= 1'b0;
        end else begin
            vec_rd_pending <= NPU_start && vec_read;
            NPU_done <= dot_done || fc_done || cache_done || quick || vec_rd_pending;
            if (dot_done)            NPU_out <= dot_out;
            else if (fc_done)        NPU_out <= 32'd0;
            else if (vec_rd_pending) NPU_out <= rs1_i[10] ? cs_data : rs_data;
            else if (quick)          NPU_out <= 32'd0;
        end
    end
endmodule
