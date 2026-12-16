//-----------------------------------------------------------------
// Radix-4 Barrel Shifter (3 LUT6 levels for RV32I SLL / SRL / SRA, 105 MHz)
//-----------------------------------------------------------------
module ALU_barrel_shifter(
    input  [31:0] In,
    input  [ 4:0] ShAmt,
    input  [ 1:0] Oper,
    output [31:0] Out
);
    // Oper (from ALU_top when Oper[2]==0): 01 = SLL, 10 = SRA, 11 = SRL
    wire fill = ~Oper[0] & In[31];

    // Left shift radix-4 stages: 0/1/2/3 then 0/4/8/12
    wire [31:0] l_s1 = ShAmt[1]
        ? (ShAmt[0] ? {In[28:0], 3'b0} : {In[29:0], 2'b0})
        : (ShAmt[0] ? {In[30:0], 1'b0} : In);
    wire [31:0] l_s2 = ShAmt[3]
        ? (ShAmt[2] ? {l_s1[19:0], 12'b0} : {l_s1[23:0], 8'b0})
        : (ShAmt[2] ? {l_s1[27:0],  4'b0} : l_s1);

    // Unified logical/arithmetic right shift radix-4 stages: 0/1/2/3 then 0/4/8/12
    wire [31:0] r_s1 = ShAmt[1]
        ? (ShAmt[0] ? {{3{fill}}, In[31:3]} : {{2{fill}}, In[31:2]})
        : (ShAmt[0] ? {{1{fill}}, In[31:1]} : In);
    wire [31:0] r_s2 = ShAmt[3]
        ? (ShAmt[2] ? {{12{fill}}, r_s1[31:12]} : {{8{fill}}, r_s1[31:8]})
        : (ShAmt[2] ? {{ 4{fill}}, r_s1[31: 4]} : r_s1);

    // Final stage: shift by 0/16 and select left (Oper[1]=0) vs right (Oper[1]=1) in one LUT6
    wire [31:0] l_s3 = ShAmt[4] ? {l_s2[15:0], 16'b0}      : l_s2;
    wire [31:0] r_s3 = ShAmt[4] ? {{16{fill}}, r_s2[31:16]} : r_s2;
    assign Out = Oper[1] ? r_s3 : l_s3;

`ifndef SYNTHESIS
    reg [31:0] ref_out;
    always @(*) begin
        case (Oper)
            2'b01:   ref_out = In << ShAmt;
            2'b10:   ref_out = $signed(In) >>> ShAmt;
            2'b11:   ref_out = In >> ShAmt;
            default: ref_out = Out;
        endcase
        if ((Oper !== 2'b00) && (^In !== 1'bx) && (^ShAmt !== 1'bx) && (^Oper !== 1'bx) && (Out !== ref_out)) begin
            $display("ALU_barrel_shifter: mismatch Oper=%b ShAmt=%0d In=%08x got=%08x ref=%08x",
                     Oper, ShAmt, In, Out, ref_out);
            $fatal;
        end
    end
`endif
endmodule
