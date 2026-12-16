//-----------------------------------------------------------------
// ALU
//-----------------------------------------------------------------
module ALU(
    input  [31:0] InA,
    input  [31:0] InA_shift,
    input  [ 4:0] ShAmt_i,
    input  [31:0] InB,
    input         Cin,
    input  [2:0]  Oper,
    input         invA,
    input         invB,
    input         Sign,
    output [31:0] Out,
    output        Ofl,
    output        Zero
);
// The only user is ALU_top, which ties invA and Cin to 0, asks for invB only
// together with Oper = 100 (subtract), and does not use Ofl / Zero. Written
// for that use (100 MHz):
//   - A - B is one adder, A + ~B + 1, not a negation followed by an addition
//     (two carry chains in a row on the path forward mux -> ALU -> EX/MEM);
//   - the shifter and the logic operations take InB as it is, so the shift
//     amount does not pass through the negation and its mux.
// Ofl and Zero keep their old expressions. A simulation-only check compares
// Out with the previous formulation on every evaluation.
wire [31:0] shift_out;
reg  [31:0] result;
reg         Ofl_result;

ALU_barrel_shifter shifter(
    .In(InA_shift),
    .ShAmt(ShAmt_i),
    .Oper(Oper[1:0]),
    .Out(shift_out)
);

wire [31:0] Bx    = invB ? ~InB : InB;
wire [32:0] sum33 = {InA, invB} + {Bx, invB};
wire [31:0] sum   = sum33[32:1];

// what the previous formulation called A and B (for Ofl, and the check below)
wire [31:0] A_old = invA ? (~InA + 32'd1) : InA;
wire [31:0] B_old = invB ? (~InB + 32'd1) : InB;
wire sign_ofl   = (~A_old[31] & ~B_old[31] & result[31]) | (A_old[31] & B_old[31] & ~result[31]);
wire unsign_ofl = (A_old[31] & B_old[31]) | (A_old[31] & ~result[31]) | (B_old[31] & ~result[31]);

always @(*) begin
    case (Oper)
        3'b100: result = sum;
        3'b101: result = InA & InB;
        3'b110: result = InA | InB;
        3'b111: result = InA ^ InB;
        default: result = shift_out;
    endcase
    case (Oper)
        3'b100:  Ofl_result = Sign ? sign_ofl : unsign_ofl;
        default: Ofl_result = 1'b0;
    endcase
end
assign Out  = result;
assign Ofl  = Ofl_result;
assign Zero = (result == 32'b0);

// synthesis translate_off
`ifndef SYNTHESIS
// simulation only: equal to the previous formulation for the way ALU_top
// drives this module (no invA, invB only with the adder)
wire [31:0] old_add = A_old + B_old + {31'h0, Cin};
always @(*) begin
    if ((invA !== 1'b0) || (Cin !== 1'b0) || (Oper === 3'b000) ||
        (invB === 1'b1 && Oper !== 3'b100) ||
        (Oper === 3'b100 && sum !== old_add) ||
        (Oper[2] === 1'b0 && (InA_shift !== InA || ShAmt_i !== InB[4:0]))) begin
        $display("ALU: not the case it was rewritten for, or sum/shift mismatch, at %0t", $time);
        $fatal;
    end
end
`endif
// synthesis translate_on
endmodule
