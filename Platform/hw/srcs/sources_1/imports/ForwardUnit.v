// Forwarding for the 5-stage pipeline, with the select computed one cycle early.
//
// The register file passes a value being written on to a read in the same
// cycle (Register.v), so only the two stages that sit between a producer
// and a consumer in EX need explicit forwarding paths:
//
//   MEM -> EX : producer one instruction ahead (EX/MEM register). A load's
//               data does not exist yet; Backend_top turns that case into a
//               one-cycle load-use stall.
//   WB  -> EX : producer two instructions ahead, result in the MEM/WB register.
//
// MEM wins over WB when both match: it holds the newer value.
//
// Why registered: comparing EX's rs1/rs2 against MEM/WB rd in the same cycle
// put r_rd/r_reg_wr_en -> compare -> forward mux -> ALU -> EX/MEM result on the
// 85 MHz critical path (WNS -0.13..-0.17 ns). Here the compare runs on the
// values those registers will hold next cycle (each mirrors its
// PipelineRegister: en ? (clear ? 0 : d) : q), so EX only sees a 2-bit select.
//
// Structure: 1. next-cycle values  2. compare -> select register
//            3. simulation-only check against the old same-cycle compare
module ForwardUnit (
    input  wire       clk,
    input  wire       rst_n,

    // ID/EX: rs1/rs2 now (EX_*) and its input from ID. EX_clear is given in
    // two parts, EX_clear = redirect_flush | EX_clear_nf (PipelineCtrl): the
    // redirect comes late in the cycle (forward mux -> compare -> mispredict)
    // and must only select between two ready results (100 MHz).
    input  wire       EX_en,  input wire EX_clear_nf, input wire redirect_flush,
    input  wire [4:0] ID_rs1, input wire [4:0] ID_rs2,
    input  wire [4:0] EX_rs1, input wire [4:0] EX_rs2,
    // EX/MEM: rd / reg_wr_en now and their register inputs
    input  wire       MEM_en, input wire MEM_clear,
    input  wire [4:0] MEM_rd_d, input wire MEM_wr_d,
    input  wire [4:0] MEM_rd,   input wire MEM_wr,
    // MEM/WB: same
    input  wire       WB_en,  input wire WB_clear,
    input  wire [4:0] WB_rd_d,  input wire WB_wr_d,
    input  wire [4:0] WB_rd,    input wire WB_wr,

    (* max_fanout = 8 *) output reg [1:0] EX_fwd_sel1,       // 0 = WB, 1 = regfile, 2 = MEM
    (* max_fanout = 8 *) output reg [1:0] EX_fwd_sel2,
    (* max_fanout = 8 *) output reg [1:0] EX_fwd_sel1_shf,
    (* max_fanout = 8 *) output reg [1:0] EX_fwd_sel2_shf,
    (* max_fanout = 8 *) output reg [1:0] EX_fwd_sel1_br,
    (* max_fanout = 8 *) output reg [1:0] EX_fwd_sel2_br
);

localparam SEL_WB = 2'd0, SEL_REG = 2'd1, SEL_MEM = 2'd2;

function [1:0] sel;   // same priority as the original same-cycle ForwardUnit
    input [4:0] rs, mem_rd, wb_rd;
    input       mem_wr, wb_wr;
    begin
        if      (mem_wr && mem_rd != 5'd0 && mem_rd == rs) sel = SEL_MEM;
        else if (wb_wr  && wb_rd  != 5'd0 && wb_rd  == rs) sel = SEL_WB;
        else                                               sel = SEL_REG;
    end
endfunction

// ---- 1. what each register will hold after this clock edge ----
// without a redirect / with one (then ID/EX is cleared if enabled, else holds)
wire [4:0] rs1_n    = EX_en  ? (EX_clear_nf ? 5'd0 : ID_rs1) : EX_rs1;
wire [4:0] rs2_n    = EX_en  ? (EX_clear_nf ? 5'd0 : ID_rs2) : EX_rs2;
wire [4:0] rs1_f    = EX_en  ? 5'd0 : EX_rs1;
wire [4:0] rs2_f    = EX_en  ? 5'd0 : EX_rs2;
wire [4:0] mem_rd_n = MEM_en ? (MEM_clear ? 5'd0 : MEM_rd_d) : MEM_rd;
wire       mem_wr_n = MEM_en ? (MEM_clear ? 1'b0 : MEM_wr_d) : MEM_wr;
wire [4:0] wb_rd_n  = WB_en  ? (WB_clear  ? 5'd0 : WB_rd_d)  : WB_rd;
wire       wb_wr_n  = WB_en  ? (WB_clear  ? 1'b0 : WB_wr_d)  : WB_wr;

// The same function with the late controls last (105 MHz): EX_en and
// EX_clear_nf come from the load-use / stall logic and used to go through the
// rs mux, the compares and the priority (8 levels to the select registers).
// Both candidates are compared in parallel instead, ID's rs (the instruction
// entering EX) and EX's own rs (it stays), and the controls pick one in the
// last LUT. A cleared ID/EX has rs = 0, which never matches: SEL_REG.
//   EX_en ? ((EX_clear_nf | redirect_flush) ? SEL_REG : sel(ID_rs)) : sel(EX_rs)
wire [1:0] sel1_id = sel(ID_rs1, mem_rd_n, wb_rd_n, mem_wr_n, wb_wr_n);
wire [1:0] sel2_id = sel(ID_rs2, mem_rd_n, wb_rd_n, mem_wr_n, wb_wr_n);
wire [1:0] sel1_ex = sel(EX_rs1, mem_rd_n, wb_rd_n, mem_wr_n, wb_wr_n);
wire [1:0] sel2_ex = sel(EX_rs2, mem_rd_n, wb_rd_n, mem_wr_n, wb_wr_n);
wire       ex_none = EX_clear_nf || redirect_flush;
wire [1:0] next_sel1 = EX_en ? (ex_none ? SEL_REG : sel1_id) : sel1_ex;
wire [1:0] next_sel2 = EX_en ? (ex_none ? SEL_REG : sel2_id) : sel2_ex;
`ifndef SYNTHESIS
// the form this replaces
wire [1:0] old_sel1 = redirect_flush ? sel(rs1_f, mem_rd_n, wb_rd_n, mem_wr_n, wb_wr_n)
                                     : sel(rs1_n, mem_rd_n, wb_rd_n, mem_wr_n, wb_wr_n);
wire [1:0] old_sel2 = redirect_flush ? sel(rs2_f, mem_rd_n, wb_rd_n, mem_wr_n, wb_wr_n)
                                     : sel(rs2_n, mem_rd_n, wb_rd_n, mem_wr_n, wb_wr_n);
always @(posedge clk) begin
    if (rst_n && (next_sel1 !== old_sel1 || next_sel2 !== old_sel2)) begin
        $display("ForwardUnit: late-select form differs at %0t", $time);
        $fatal;
    end
end
`endif

// ---- 2. compare now, use next cycle (reset: everything 0 -> regfile) ----
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        EX_fwd_sel1     <= SEL_REG;
        EX_fwd_sel2     <= SEL_REG;
        EX_fwd_sel1_shf <= SEL_REG;
        EX_fwd_sel2_shf <= SEL_REG;
        EX_fwd_sel1_br  <= SEL_REG;
        EX_fwd_sel2_br  <= SEL_REG;
    end else begin
        EX_fwd_sel1     <= next_sel1;
        EX_fwd_sel2     <= next_sel2;
        EX_fwd_sel1_shf <= next_sel1;
        EX_fwd_sel2_shf <= next_sel2;
        EX_fwd_sel1_br  <= next_sel1;
        EX_fwd_sel2_br  <= next_sel2;
    end
end

// ---- 3. simulation only: must equal the same-cycle compare every cycle ----
`ifndef SYNTHESIS
always @(posedge clk) begin
    if (rst_n && (EX_fwd_sel1 !== sel(EX_rs1, MEM_rd, WB_rd, MEM_wr, WB_wr) ||
                  EX_fwd_sel2 !== sel(EX_rs2, MEM_rd, WB_rd, MEM_wr, WB_wr))) begin
        $display("ForwardUnit: registered select mismatch at %0t", $time);
        $fatal;
    end
end
`endif

endmodule
