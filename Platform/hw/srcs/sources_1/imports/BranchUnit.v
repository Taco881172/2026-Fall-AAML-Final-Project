module BranchUnit (
    input is_br,
    input is_j,
    
    input [2:0] cmp_op,
    input signed [31:0] reg_rd_data1,
    input signed [31:0] reg_rd_data2,

    output br_taken, // inst br taken
    output lt_o,
    output eq_o
);
// 0 beq
// 1 bne
// 2 blt
// 3 bge
// 4 bltu
// 5 bgeu

wire        eq       = (reg_rd_data1 == reg_rd_data2);
wire        sign_cmp = ~cmp_op[2];
wire [32:0] diff     = {reg_rd_data1[31] & sign_cmp, reg_rd_data1} -
                       {reg_rd_data2[31] & sign_cmp, reg_rd_data2};
wire        lt       = diff[32];

reg cmp_match;
always @(*) begin
    case (cmp_op)
        3'b000:  cmp_match =  eq;
        3'b001:  cmp_match = ~eq;
        3'b010:  cmp_match =  lt;
        3'b011:  cmp_match = ~lt;
        3'b100:  cmp_match =  lt;
        3'b101:  cmp_match = ~lt;
        default: cmp_match = 1'b0;
    endcase
end

wire valid_cmp = ~cmp_op[2] | ~cmp_op[1];
assign br_taken = (is_br & cmp_match) | (is_j & valid_cmp);
assign lt_o     = lt;
assign eq_o     = eq;

`ifndef SYNTHESIS
reg ref_taken;
always @(*) begin
    case (cmp_op)
        3'b000: ref_taken = (is_br & (reg_rd_data1 == reg_rd_data2)) | is_j;
        3'b001: ref_taken = (is_br & (reg_rd_data1 != reg_rd_data2)) | is_j;
        3'b010: ref_taken = (is_br & (reg_rd_data1 < reg_rd_data2)) | is_j;
        3'b011: ref_taken = (is_br & (reg_rd_data1 >= reg_rd_data2)) | is_j;
        3'b100: ref_taken = (is_br & ($unsigned(reg_rd_data1) < $unsigned(reg_rd_data2))) | is_j;
        3'b101: ref_taken = (is_br & ($unsigned(reg_rd_data1) >= $unsigned(reg_rd_data2))) | is_j;
        default: ref_taken = 1'b0;
    endcase
    if ((is_br === 1'b1 || is_j === 1'b1) && br_taken !== ref_taken) begin
        $display("BranchUnit: unified comparator mismatch at %0t", $time);
        $fatal;
    end
end
`endif


endmodule
