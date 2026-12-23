`include "riscv_defs.v"
module Exec(
    input clk
    ,input rst_n
    
    ,input en
    ,input clear
    
    ,input is_impl_i
    ,input pc_valid_i
    ,input [31:0] pc_i
    ,input [31:0] pc_p4_i
    ,input [31:0] inst_i
    ,input  wire [31:0] reg_rd_data1_i
    ,input  wire [31:0] reg_rd_data2_i
    
    ,input  wire [31:0] imm_i
    
    ,input  wire [4:0]  rd_i
    ,input  wire [4:0]  rs1_i
    ,input  wire [4:0]  rs2_i
    ,input  wire [4:0]  rs3_i
    // reg
    ,input wire        reg_wr_en_i
    ,input wire [2:0]  reg_w_sel_i
    // mem
    ,input wire        mem_wr_en_i
    ,input wire        mem_rd_en_i
    ,input wire [3:0]  mem_ctrl_i
    // Br and Jump
    ,input wire        is_j_i
    ,input wire        is_br_i
    // RAS: whether ID's departing instruction had a speculative return
    // prediction, and what it was -- carried through so EX can compare
    // against the real ALU-computed target (see Backend_top.v's br_flush)
    ,input wire        ras_predicted_i
    ,input wire [31:0] ras_predicted_pc_i
    // ID-computed jalr target + whether it was safe to compute (no rs1
    // hazard) -- see Backend_top.v's id_jalr_target/id_rs1_hazard comment
    ,input wire        jalr_target_valid_i
    ,input wire [31:0] jalr_target_i
    // ALU
    ,input wire        ALU_sel1_i
    ,input wire        ALU_sel2_i
    ,input wire [3:0]  ALU_ctrl_i
    // cmp
    ,input wire [2:0]  cmp_op_i
    
    // MUL/DIV
    ,input wire is_MUL_DIV_i
    ,input wire [2:0] MUL_DIV_ctrl_i

    // csr
    ,input wire [11:0] csr_addr_i

    ,input wire is_csr_i

    // npu
    ,input wire is_npu_i

    // bypass
    ,input wire [1:0] bypass_sel_i
    // fence
    ,input wire fetch_invalid_i

    // forwarding
    ,input [1:0]  fwd_sel1_i        // registered select from ForwardUnit (Backend_top)
    ,input [1:0]  fwd_sel2_i
    ,input [1:0]  fwd_sel1_shf_i
    ,input [1:0]  fwd_sel2_shf_i
    ,input [1:0]  fwd_sel1_br_i
    ,input [1:0]  fwd_sel2_br_i
    ,input [31:0] MEM_fwd_data_i
    ,input [31:0] wb_data_i
//=================================
    // output
    // data
    ,output wire         is_impl_o
    ,output  wire        pc_valid_o
    ,output  wire [31:0] pc_o
    ,output  wire [31:0] pc_p4_o
    ,output wire [31:0] inst_o
    
    ,output wire [31:0] reg_fwd_data1_o
    ,output wire [31:0] reg_fwd_data2_o
    
    ,output wire [31:0] imm_o
    
    ,output wire [4:0]  rd_o
    ,output wire [4:0]  rs1_o
    ,output wire [4:0]  rs2_o
    ,output wire [4:0]  rs3_o
    
    // reg
    ,output wire        reg_wr_en_o
    ,output wire [2:0]  reg_w_sel_o
    // mem
    ,output wire        mem_wr_en_o
    ,output wire        mem_rd_en_o
    ,output wire [3:0]  mem_ctrl_o
    // Br and Jump
    ,output wire        is_j_o
    ,output wire        is_br_o
    ,output wire        ras_predicted_o
    ,output wire [31:0] ras_predicted_pc_o
    ,output wire        jalr_target_valid_o
    ,output wire [31:0] jalr_target_o
    // ALU
    ,output wire [3:0]  ALU_ctrl_o
    ,output wire [31:0] ALU_o
    // Branch
    ,output wire        br_taken_o
    ,output wire        br_lt_o
    ,output wire        br_eq_o
    ,output wire [2:0]  cmp_op_o

    // load/store address + mask + rotated store-data, computed here instead of lsu.v (Phase 1 roadmap)
    ,output wire [31:0] mem_addr_o
    ,output wire [ 3:0] mem_mask_o
    ,output wire [31:0] mem_data_wr_o
    // fast-path eligibility (plain aligned cacheable ld/st), held by EX_MEM_Reg for MEM.v
    ,output wire         mem_fast_o

    // MUL/DIV
    ,output wire is_MUL_DIV_o
    ,output wire [2:0] MUL_DIV_ctrl_o

    // csr
    ,output wire [31:0] csr_rd_data_o

    // npu
    ,output wire is_npu_o

    ,output wire [1:0] bypass_sel_o
    ,output wire [31:0] bypass_o

    ,output wire fetch_invalid_o
// EX control
    ,output wire EX_start_o
    ,output wire MUL_DIV_start_o
    ,output wire NPU_start_o
    ,output wire mem_req_o
    
    ,input wire MUL_done_i
    ,input wire DIV_done_i
    ,input wire NPU_done_i
    //,input wire SYS_done_i
    
    ,output wire EX_done_o
);
wire [31:0] reg_rd_data1_o;
wire [31:0] reg_rd_data2_o;

wire ALU_sel1_o;
wire ALU_sel2_o;

wire [11:0] csr_addr_o;
wire is_csr_o;
wire SYS_done;

// data (pure payload buses need no synchronous clear: control/valid bits define bubbles)
PipelineRegister #(.WIDTH( 1)) reg_is_impl   (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en), .data_i(is_impl_i),   .data_o(is_impl_o));
PipelineRegister #(.WIDTH( 1)) reg_pc_valid  (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en), .data_i(pc_valid_i),   .data_o(pc_valid_o));
PipelineRegister #(.WIDTH(32)) reg_inst      (.clk(clk), .rst_n(rst_n), .clear(1'b0),  .en(en),  .data_i(inst_i),     .data_o(inst_o));
PipelineRegister #(.WIDTH(32)) reg_pc        (.clk(clk), .rst_n(rst_n), .clear(1'b0),  .en(en),  .data_i(pc_i),      .data_o(pc_o));
PipelineRegister #(.WIDTH(32)) reg_pc_p4     (.clk(clk), .rst_n(rst_n), .clear(1'b0),  .en(en),  .data_i(pc_p4_i),   .data_o(pc_p4_o));

PipelineRegister #(.WIDTH(32)) reg_rd_data1  (.clk(clk), .rst_n(rst_n), .clear(1'b0),  .en(en),  .data_i(reg_rd_data1_i), .data_o(reg_rd_data1_o));
PipelineRegister #(.WIDTH(32)) reg_rd_data2  (.clk(clk), .rst_n(rst_n), .clear(1'b0),  .en(en),  .data_i(reg_rd_data2_i), .data_o(reg_rd_data2_o));

PipelineRegister #(.WIDTH(32)) reg_imm       (.clk(clk), .rst_n(rst_n), .clear(1'b0),  .en(en),  .data_i(imm_i),      .data_o(imm_o));
PipelineRegister #(.WIDTH(5))  reg_rd        (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(rd_i),       .data_o(rd_o));
PipelineRegister #(.WIDTH(5))  reg_rs1       (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(rs1_i),      .data_o(rs1_o));
PipelineRegister #(.WIDTH(5))  reg_rs2       (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(rs2_i),      .data_o(rs2_o));
PipelineRegister #(.WIDTH(5))  reg_rs3       (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(rs3_i),      .data_o(rs3_o));

// control
PipelineRegister #(.WIDTH(1))  reg_reg_wr_en (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(reg_wr_en_i), .data_o(reg_wr_en_o));
PipelineRegister #(.WIDTH(3))  reg_reg_w_sel (.clk(clk), .rst_n(rst_n), .clear(1'b0),  .en(en),  .data_i(reg_w_sel_i), .data_o(reg_w_sel_o));
// mem
PipelineRegister #(.WIDTH(1))  reg_mem_rd_en (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(mem_rd_en_i), .data_o(mem_rd_en_o));
PipelineRegister #(.WIDTH(1))  reg_mem_wr_en (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(mem_wr_en_i), .data_o(mem_wr_en_o));
PipelineRegister #(.WIDTH(4))  reg_mem_ctrl  (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(mem_ctrl_i), .data_o(mem_ctrl_o));
// Br and Jump
PipelineRegister #(.WIDTH(1))  reg_is_j      (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(is_j_i), .data_o(is_j_o));
PipelineRegister #(.WIDTH(1))  reg_is_br     (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(is_br_i), .data_o(is_br_o));
PipelineRegister #(.WIDTH(1))  reg_ras_predicted    (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(ras_predicted_i),    .data_o(ras_predicted_o));
PipelineRegister #(.WIDTH(32)) reg_ras_predicted_pc (.clk(clk), .rst_n(rst_n), .clear(1'b0),  .en(en),  .data_i(ras_predicted_pc_i), .data_o(ras_predicted_pc_o));
PipelineRegister #(.WIDTH(1))  reg_jalr_target_valid (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en), .data_i(jalr_target_valid_i), .data_o(jalr_target_valid_o));
PipelineRegister #(.WIDTH(32)) reg_jalr_target       (.clk(clk), .rst_n(rst_n), .clear(1'b0),  .en(en), .data_i(jalr_target_i),       .data_o(jalr_target_o));
// ALU
PipelineRegister #(.WIDTH(1))  reg_ALU_sel1  (.clk(clk), .rst_n(rst_n), .clear(1'b0),  .en(en),  .data_i(ALU_sel1_i), .data_o(ALU_sel1_o));
PipelineRegister #(.WIDTH(1))  reg_ALU_sel2  (.clk(clk), .rst_n(rst_n), .clear(1'b0),  .en(en),  .data_i(ALU_sel2_i), .data_o(ALU_sel2_o));
PipelineRegister #(.WIDTH(4))  reg_ALU_ctrl  (.clk(clk), .rst_n(rst_n), .clear(1'b0),  .en(en),  .data_i(ALU_ctrl_i), .data_o(ALU_ctrl_o));
// cmp
PipelineRegister #(.WIDTH(3))  reg_cmp_op    (.clk(clk), .rst_n(rst_n), .clear(1'b0),  .en(en),  .data_i(cmp_op_i), .data_o(cmp_op_o));
// MUL/DIV
wire is_mul_o, is_div_o;
PipelineRegister #(.WIDTH(1))  reg_is_MUL_DIV (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(is_MUL_DIV_i), .data_o(is_MUL_DIV_o));
PipelineRegister #(.WIDTH(1))  reg_is_mul     (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(is_MUL_DIV_i & ~MUL_DIV_ctrl_i[2]), .data_o(is_mul_o));
PipelineRegister #(.WIDTH(1))  reg_is_div     (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(is_MUL_DIV_i &  MUL_DIV_ctrl_i[2]), .data_o(is_div_o));
PipelineRegister #(.WIDTH(3))  reg_MUL_DIV_ctrl (.clk(clk), .rst_n(rst_n), .clear(1'b0),  .en(en),  .data_i(MUL_DIV_ctrl_i), .data_o(MUL_DIV_ctrl_o));
// csr
PipelineRegister #(.WIDTH(12)) reg_csr_addr  (.clk(clk), .rst_n(rst_n), .clear(1'b0),  .en(en),  .data_i(csr_addr_i), .data_o(csr_addr_o));
PipelineRegister #(.WIDTH(1))  reg_is_csr    (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(is_csr_i), .data_o(is_csr_o));

// vpu
PipelineRegister #(.WIDTH(1))  reg_is_npu    (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(is_npu_i), .data_o(is_npu_o));
// bypass
PipelineRegister #(.WIDTH(2))  reg_bypass_sel (.clk(clk), .rst_n(rst_n), .clear(1'b0),  .en(en),  .data_i(bypass_sel_i), .data_o(bypass_sel_o));
// Fence
PipelineRegister #(.WIDTH(1))  reg_fetch_invalid (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(fetch_invalid_i), .data_o(fetch_invalid_o));


// Forwarding
// select is computed a cycle early by ForwardUnit in Backend_top
wire [1:0] EX_fwd1_sel = fwd_sel1_i;
wire [1:0] EX_fwd2_sel = fwd_sel2_i;

wire [31:0] current_fwd_data1;
wire [31:0] current_fwd_data2;

// 0 = WB, 1 = register file, 2 = MEM (see ForwardUnit.v).
// Dedicated registered select copies in ForwardUnit keep fanout <= 8 and give
// independent LUT5 forward muxes without dont_touch blocking replication (105 MHz).
//
// Two cycles in EX (115 MHz). During an inference the NPU runs its own command
// list and the CPU waits, so CPU cycles hardly count, but forward mux -> ALU ->
// EX/MEM and forward mux -> address -> D-cache index were the critical paths of
// the SoC. An instruction now takes its forwarded operands into op1_q / op2_q
// on its first cycle in EX and starts its unit on the second one.
FwdMux32 u_fwd1_main (.sel(EX_fwd1_sel),    .wb(wb_data_i), .mem(MEM_fwd_data_i), .rf(reg_rd_data1_o), .y(current_fwd_data1));
FwdMux32 u_fwd2_main (.sel(EX_fwd2_sel),    .wb(wb_data_i), .mem(MEM_fwd_data_i), .rf(reg_rd_data2_o), .y(current_fwd_data2));

reg         opr_rdy;                  // op1_q / op2_q belong to the instruction in EX
reg  [31:0] op1_q, op2_q;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) opr_rdy <= 1'b0;
    else        opr_rdy <= !en && pc_valid_o && is_impl_o;
end
always @(posedge clk) begin
    if (!opr_rdy) begin
        op1_q <= current_fwd_data1;
        op2_q <= current_fwd_data2;
    end
end
// The ALU's operands are chosen on the first cycle too (120 MHz), and a memory
// access takes a third cycle: its address is added up into a register first. So
// does a branch or jump: the compare ends in registers (br_*_q).
reg  [31:0] alu_a_q, alu_b_q, mem_addr_q;
always @(posedge clk) begin
    if (!opr_rdy) begin
        alu_a_q <= ALU_sel1_o ? current_fwd_data1 : pc_o;
        alu_b_q <= ALU_sel2_o ? imm_o : current_fwd_data2;
    end
    mem_addr_q <= op1_q + imm_o;
end
wire [4:0] shamt_w = alu_b_q[4:0];
wire is_mem_op_w = mem_wr_en_o || mem_rd_en_o
                || (mem_ctrl_o[1:0] == 2'b11)      // Zicbom cbo.*
                || (mem_ctrl_o[2:1] == 2'b11);     // fence.i
// the operands (and the address) are ready: the instruction may start
reg  start_rdy;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) start_rdy <= 1'b0;
    else        start_rdy <= !en && pc_valid_o && is_impl_o &&
                             (opr_rdy || !(is_mem_op_w || is_br_o || is_j_o));
end

// EX start control
wire bypass_start;
wire ALU_start;
wire Br_start;
wire SYS_start;

// start logic
/*
set to 0 if
    - first cycle of execution
    - not executing
set to 1 if
    - not the first cycle of execution
*/
reg started;
always @(posedge clk or negedge rst_n) begin
    if(!rst_n) started <= 0;
    else begin
        if(en || !(pc_valid_o && is_impl_o)) started <= 0;
        else if(start_rdy && !started)
            started <= 1;
    end
end
assign EX_start_o = (!started) && start_rdy;   // start_rdy: a valid instruction is in EX

// Every multi-cycle unit (DSP_Multiplier, Divider, NPU) latches its own
// operands on its first cycle (started == 0), and every single-cycle unit
// retires on started == 0, so reg_fwd_data1/2_o need no started mux.
assign reg_fwd_data1_o = op1_q;
assign reg_fwd_data2_o = op2_q;
// ====================================================================

// ALU src
wire [31:0] ALU_src1 = alu_a_q;
wire [31:0] ALU_src2 = alu_b_q;

assign bypass_start = EX_start_o && (|bypass_sel_o);
assign ALU_start = EX_start_o && (|ALU_ctrl_o);
assign Br_start  = EX_start_o && (is_br_o || is_j_o);
assign SYS_start = EX_start_o && is_csr_o;
assign MUL_DIV_start_o = EX_start_o && is_MUL_DIV_o;
assign NPU_start_o = EX_start_o && is_npu_o;
// The start pulse of a memory access, from a register of its own (125 MHz): the
// access leaves EX on the cycle it starts, so `started` never matters here.
(* max_fanout = 4 *) reg mem_req_q;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) mem_req_q <= 1'b0;
    else        mem_req_q <= !en && pc_valid_o && is_impl_o && opr_rdy && is_mem_op_w;
end
assign mem_req_o = mem_req_q;
`ifndef SYNTHESIS
always @(posedge clk) begin
    if (rst_n && (mem_req_q !== (EX_start_o && is_mem_op_w))) begin
        $display("Exec: mem_req differs at %0t", $time);
        $fatal;
    end
end
`endif

// Load/store address + byte mask + rotated store-data =====
// decode mirrors lsu.v's former lb_inst/lh_inst/.../sw_inst (now computed here, one cycle earlier)
wire mem_is_lb_w = (mem_ctrl_o[2:0] == 3'b001) & mem_rd_en_o & mem_req_o;
wire mem_is_lh_w = (mem_ctrl_o[2:0] == 3'b010) & mem_rd_en_o & mem_req_o;
wire mem_is_lw_w = (mem_ctrl_o[2:0] == 3'b100) & mem_rd_en_o & mem_req_o;
wire mem_is_sb_w = (mem_ctrl_o[2:0] == 3'b001) & mem_wr_en_o & mem_req_o;
wire mem_is_sh_w = (mem_ctrl_o[2:0] == 3'b010) & mem_wr_en_o & mem_req_o;
wire mem_is_sw_w = (mem_ctrl_o[2:0] == 3'b100) & mem_wr_en_o & mem_req_o;

assign mem_addr_o = mem_addr_q;

// Fast-path eligibility (plain aligned cacheable ld/st), classified here so
// MEM.v's dispatch_is_fast is just req_p & this held bit (85 MHz: it selects
// the dcache address on the load-hit -> WB path). Cacheable uses the same
// range check as mmu.v's d_cachable (mmu.v:3-4,76); misaligned = lh/sh
// straddling a word, or lw/sw not word-aligned.
localparam [31:0] D_ADDR_MIN = 32'h6000_0000;
localparam [31:0] D_ADDR_MAX = 32'hFFFF_FFFF;
wire mem_cacheable_w  = (mem_addr_o >= D_ADDR_MIN) && (mem_addr_o <= D_ADDR_MAX);
wire mem_misaligned_w = ((mem_addr_o[1:0] == 2'b11) & (mem_ctrl_o[2:0] == 3'b010)) |
                        ((mem_addr_o[1:0] != 2'b00) & (mem_ctrl_o[2:0] == 3'b100));
assign mem_fast_o = (mem_rd_en_o | mem_wr_en_o) & mem_cacheable_w & ~mem_misaligned_w;

reg [31:0] mem_data_wr_r;
reg [ 3:0] mem_mask_r;
always @(*) begin
    mem_mask_r = 4'b0000; mem_data_wr_r = 32'b0;
    if (mem_is_sw_w) begin
        case (mem_addr_o[1:0])
        2'b11:   mem_data_wr_r = {reg_fwd_data2_o[7:0], 24'h0};
        2'b10:   mem_data_wr_r = {reg_fwd_data2_o[15:0], 16'h0};
        2'b01:   mem_data_wr_r = {reg_fwd_data2_o[23:0], 8'h0};
        2'b00:   mem_data_wr_r = reg_fwd_data2_o;
        endcase
    end else if (mem_is_sh_w) begin
        case (mem_addr_o[1:0])
        2'b11:   mem_data_wr_r = {reg_fwd_data2_o[7:0], 24'h0};
        2'b10:   mem_data_wr_r = {reg_fwd_data2_o[15:0], 16'h0};
        2'b01:   mem_data_wr_r = {8'h0, reg_fwd_data2_o[15:0], 8'h0};
        2'b00:   mem_data_wr_r = {16'h0, reg_fwd_data2_o[15:0]};
        endcase
    end else if (mem_is_sb_w) begin
        case (mem_addr_o[1:0])
        2'b11:   mem_data_wr_r = {reg_fwd_data2_o[7:0], 24'h0};
        2'b10:   mem_data_wr_r = {{8'h0, reg_fwd_data2_o[7:0]}, 16'h0};
        2'b01:   mem_data_wr_r = {{16'h0, reg_fwd_data2_o[7:0]}, 8'h0};
        2'b00:   mem_data_wr_r = {24'h0, reg_fwd_data2_o[7:0]};
        endcase
    end

    if (mem_is_sw_w || mem_is_lw_w) begin
        case (mem_addr_o[1:0])
        2'b11: mem_mask_r = 4'b1000; 2'b10: mem_mask_r = 4'b1100;
        2'b01: mem_mask_r = 4'b1110; 2'b00: mem_mask_r = 4'b1111;
        endcase
    end else if (mem_is_sh_w || mem_is_lh_w) begin
        case (mem_addr_o[1:0])
        2'b11: mem_mask_r = 4'b1000; 2'b10: mem_mask_r = 4'b1100;
        2'b01: mem_mask_r = 4'b0110; 2'b00: mem_mask_r = 4'b0011;
        endcase
    end else if (mem_is_sb_w || mem_is_lb_w) begin
        case (mem_addr_o[1:0])
        2'b11: mem_mask_r = 4'b1000; 2'b10: mem_mask_r = 4'b0100;
        2'b01: mem_mask_r = 4'b0010; 2'b00: mem_mask_r = 4'b0001;
        endcase
    end
end
assign mem_mask_o    = mem_mask_r;
assign mem_data_wr_o = mem_data_wr_r;

// ALU =========================
wire ALU_done;
ALU_top m_ALU(
    .ALU_ctrl(ALU_ctrl_o),
    .a(ALU_src1),
    .raw_a(alu_a_q),
    .shamt_i(shamt_w),
    .b(ALU_src2),
    .is_imm_i(ALU_sel2_o),
    
    .out(ALU_o)
);
assign ALU_done = ALU_start;

// BypassUnit ==================
wire bypass_done;
BypassUnit m_BypassUnit(
    .bypass_sel(bypass_sel_o),
    .imm(imm_o),
    .reg_data1(reg_fwd_data1_o),
    .result_o(bypass_o)
);
assign bypass_done = bypass_start;

// Branch Unit =================
// Branches and jumps retire on the cycle they start (started == 0).
wire Br_done;
wire br_taken_w, br_lt_w, br_eq_w;
BranchUnit m_Branch(
    .is_br(is_br_o),
    .is_j(is_j_o),
    .cmp_op(cmp_op_o),
    .reg_rd_data1(op1_q),
    .reg_rd_data2(op2_q),

    .br_taken(br_taken_w),
    .lt_o(br_lt_w),
    .eq_o(br_eq_w)
);
reg br_taken_q, br_lt_q, br_eq_q;     // valid from the third cycle in EX on
always @(posedge clk) begin
    br_taken_q <= br_taken_w;
    br_lt_q    <= br_lt_w;
    br_eq_q    <= br_eq_w;
end
assign br_taken_o = br_taken_q;
assign br_lt_o    = br_lt_q;
assign br_eq_o    = br_eq_q;
`ifndef SYNTHESIS
always @(posedge clk) begin
    if (rst_n && Br_start && (br_taken_q !== br_taken_w || br_lt_q !== br_lt_w || br_eq_q !== br_eq_w)) begin
        $display("Exec: registered branch compare differs at %0t", $time);
        $fatal;
    end
end
`endif
assign Br_done = Br_start;
`ifndef SYNTHESIS
always @(posedge clk) begin
    if (rst_n && pc_valid_o && is_impl_o && (is_br_o || is_j_o) && started) begin
        $display("Exec: branch/jump observed started=1 at %0t", $time);
        $fatal;
    end
end
`endif

// CSR =========================
CSR m_CSR(
    .clk(clk),
    .rst_n(rst_n),
    .csr_rd_addr_i(csr_addr_o),
    .csr_rd_data_o(csr_rd_data_o)
);

assign SYS_done = SYS_start;

// EX done logic
//
// Memory is dispatch-and-forget again: mem_req_o itself (the EX_start_o pulse
// for a load/store/CBO/fence.i, already qualified by is_mem_op_w) is what
// retires the instruction out of EX, not a completion strobe. EX no longer
// knows or cares when the access actually finishes -- MEM.v owns that, using
// the request register it already latches off this same mem_req_o pulse.
// This brings the load-use hazard back (a dependent instruction can enter EX
// before the load's data exists), so something downstream of EX -- MEM.v's
// own busy/admission tracking plus a stall into EX -- has to interlock it;
// EX itself has no completion signal left to interlock on.
//
// MUL/DIV are unaffected by this: both still hold EX until their own
// completion strobe, same as before.
//
// Each completion strobe is qualified by the instruction actually in EX. The
// units' done pulses are one cycle wide and are not otherwise tied to who owns
// them, so an unqualified strobe could retire an unrelated instruction that
// happened to be sitting in EX.
wire MUL_done_w = MUL_done_i && is_mul_o;
wire DIV_done_w = DIV_done_i && is_div_o;

// Everything but MUL / DIV and the NPU is done on the cycle it starts.
assign EX_done_o = (!pc_valid_o) | (!is_impl_o) |
    (EX_start_o & ~is_MUL_DIV_o & ~is_npu_o) | MUL_done_w | DIV_done_w |
    NPU_done_i;
`ifndef SYNTHESIS
wire EX_done_ref = (!pc_valid_o) | (!is_impl_o) |
    ALU_done | Br_done | mem_req_o | MUL_done_w |
    SYS_done | bypass_done | DIV_done_w |
    NPU_done_i;
always @(posedge clk) begin
    if (rst_n && (EX_done_o !== EX_done_ref || (EX_start_o && !(pc_valid_o && is_impl_o)))) begin
        $display("Exec: EX_done %b differs from %b (inst %08x) at %0t", EX_done_o, EX_done_ref, inst_o, $time);
        $fatal;
    end
end
`endif

endmodule

(* keep_hierarchy = "yes" *)
module FwdMux32 (
    input  wire [ 1:0] sel,
    input  wire [31:0] wb,
    input  wire [31:0] mem,
    input  wire [31:0] rf,
    output reg  [31:0] y
);
    always @(*) begin
        case (sel)
            2'd0:    y = wb;
            2'd2:    y = mem;
            default: y = rf;
        endcase
    end
endmodule
