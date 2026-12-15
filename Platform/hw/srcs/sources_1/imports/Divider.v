// Iterative divider for DIV / DIVU / REM / REMU (RISC-V M semantics).
//
// Replaces the 22-stage unrolled SRT divider (about 4100 LUTs and 3400 flip-
// flops): the firmware divides rarely, and the area was better spent on
// routing room for everything else. Restoring division on magnitudes, two
// quotient bits per cycle.
//
//   cycle 0        start: operands and control are registered
//   cycle 1        magnitudes, special cases
//   cycles 2..17   16 steps of two bits
//   cycle 18       signs applied, result registered
//   cycle 19       DIV_done (one cycle), DIV_out valid from then on
//
// Division by zero gives quotient -1 and remainder = dividend; the signed
// overflow -2^31 / -1 gives quotient -2^31 and remainder 0 (both fall out of
// the magnitude arithmetic, no special case needed for the second).
module Divider (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,        // one cycle
    input  wire [31:0] dividend,
    input  wire [31:0] divisor,
    input  wire [2:0]  MUL_DIV_ctrl, // [0] unsigned, [1] remainder
    output wire [31:0] DIV_out,
    output wire        DIV_done
);
    // ---- cycle 0: inputs ----
    reg        start_q;
    reg [31:0] a_q, b_q;
    reg        unsign_q, rem_q;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) start_q <= 1'b0;
        else        start_q <= start;
    end
    always @(posedge clk) begin
        if (start) begin
            a_q      <= dividend;
            b_q      <= divisor;
            unsign_q <= MUL_DIV_ctrl[0];
            rem_q    <= MUL_DIV_ctrl[1];
        end
    end

    // ---- cycle 1: magnitudes ----
    wire        a_neg = a_q[31] & ~unsign_q;
    wire        b_neg = b_q[31] & ~unsign_q;
    wire [31:0] a_mag = a_neg ? -a_q : a_q;
    wire [31:0] b_mag = b_neg ? -b_q : b_q;

    // ---- cycles 2..17: two restoring steps per cycle ----
    reg [4:0]  cnt;          // 16 .. 1 while running
    reg        run, fin;
    reg [31:0] q;            // dividend bits not used yet (high) + quotient so far (low)
    reg [32:0] r;            // partial remainder, < d
    reg [31:0] d;
    reg        q_neg, r_neg, d_zero;

    wire [32:0] r1_in  = {r[31:0], q[31]};
    wire [33:0] r1_sub = {1'b0, r1_in} - {2'b00, d};
    wire        q1     = ~r1_sub[33];
    wire [32:0] r1     = q1 ? r1_sub[32:0] : r1_in;
    wire [32:0] r2_in  = {r1[31:0], q[30]};
    wire [33:0] r2_sub = {1'b0, r2_in} - {2'b00, d};
    wire        q2     = ~r2_sub[33];
    wire [32:0] r2     = q2 ? r2_sub[32:0] : r2_in;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            run <= 1'b0;
            fin <= 1'b0;
        end else begin
            fin <= run && (cnt == 5'd1);
            if (start_q)                 run <= 1'b1;
            else if (run && cnt == 5'd1) run <= 1'b0;
        end
    end
    always @(posedge clk) begin
        if (start_q) begin
            cnt    <= 5'd16;
            q      <= a_mag;
            r      <= 33'd0;
            d      <= b_mag;
            q_neg  <= a_neg ^ b_neg;
            r_neg  <= a_neg;
            d_zero <= (b_q == 32'd0);
        end else if (run) begin
            cnt <= cnt - 5'd1;
            q   <= {q[29:0], q1, q2};
            r   <= r2;
        end
    end

    // ---- cycle 18: signs, special case ----
    reg [31:0] out_q;
    reg        done_q;
    wire [31:0] quot = d_zero ? 32'hFFFF_FFFF : q_neg ? -q : q;
    wire [31:0] rema = d_zero ? a_q : r_neg ? -r[31:0] : r[31:0];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) done_q <= 1'b0;
        else        done_q <= fin;
    end
    always @(posedge clk) begin
        if (fin) out_q <= rem_q ? rema : quot;
    end
    assign DIV_out  = out_q;
    assign DIV_done = done_q;
endmodule
