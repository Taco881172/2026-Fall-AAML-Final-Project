`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// npu_fc: matrix engine for FULLY_CONNECTED.
//
//   y[t][oc] = clamp( requant( bias[oc] + sum_d w[oc][d] * (x[t][d] + in_off) )
//                     + out_off )           t < rows (<=125), oc < outc (<=512)
//
// One START does a whole block of output channels:
//   1. BIAS    read bias[0..outc)            -> bias RAM
//   2. XLOAD   read x[rows][accum]           -> X store (skipped when the
//              (optional)                       store already holds this x)
//   3. WSTREAM read w[outc][accum] once, two weight bytes per cycle. Both
//              are multiplied with the matching x bytes of all tokens at the
//              same time (125 MAC lanes; one DSP48 does one weight for two
//              lanes, see npu_mac_pair).
//      at the end of each weight row the 125 sums are copied out and
//      requantised one per cycle (bias, offset correction, fixed-point
//      multiply, rounding shift, clamp) into the Y store, while the next
//      row is already accumulating.
//   4. YWRITE  write y back to memory, one AXI burst sequence per token row.
//
// X store: 125 block RAMs (one per token) x 1024 words of two bytes, read
// two columns at a time.
// The input offset is folded out of the lanes:
//   sum w*(x+off) = sum w*x + off * sum w      (sum w is tracked per row)
//
// All pointers must be 4-byte aligned, accum and outc multiples of 4.
//
// The same engine does BATCH_MATMUL, where the "weights" are activations too:
//   - W_OFF is added to every streamed byte (a weight offset), so the lanes
//     multiply an 8-bit x with a 9-bit w;
//   - X_SKIP drops the first 0..3 bytes of the x stream, so x itself may start
//     at any address (rows of 125 bytes are not word aligned);
//   - the row length (accum) can be any number of bytes, only the total
//     weight stream must be a whole number of words.
//
// Element-wise mode (OP_MODE != 0), one element per cycle, rows x cols:
//   ADD / SUB / SQDIFF   y = requant( f( tab1[a], tab2[b] ) )
//   MUL                  y = requant( (a + off1) * (b + off2) )
//   ROWSUM               rsum[r] = sum_c a[r][c]          (no y)
// The requantisation, Y store and write-back are the ones used by FC.
// Each operand comes from one of four places:
//   STREAM  a full rows x cols tensor read from memory while computing
//   STORE   a full tensor loaded into the X store first
//   ROW     one value per row,    written by the CPU into rowvec
//   COL     one value per column, written by the CPU into colvec
// tab1/tab2 (256 x 32 bit) are written by the CPU: they hold the per-operand
// fixed-point scaling of ADD/SUB/SQDIFF, computed with the TFLM routine.
//
// Attention without leaving the NPU (one head at a time):
//   1. FC mode (Q.K^T) with FLAGS: every requantised score goes through
//      `postlut` (the scale-MUL / mask-ADD / const-ADD of the graph folded into
//      one 256-entry table), the running maximum of each row is kept in
//      `rowmax`, and the result stays in the Y store (no write-back).
//   2. SMSUM: rsum[r] = sum_c tab1[rowmax[r] - y[r][c]]   (softmax, first pass;
//      tab1 holds exp() in the accumulation format). The CPU reads the row
//      sums, takes the reciprocals and writes them to rmult/rshift.
//   3. SMOUT: p[r][c] = requant(tab2[rowmax[r] - y[r][c]]) with the row's own
//      multiplier and shift (softmax, second pass), written into the X store.
//   4. FC mode (P.V) with the x operand already in the X store.
// Two passes over the Y store instead of an "online" single pass keep the
// fixed-point result bit-identical to the reference softmax.
//
// LayerNorm tail in one pass (OP_LNTAIL). The five nodes that end a layer
// normalisation,
//   s = MUL(r[row], g[col])   a = MUL(x, s)   m = MUL(mean[row], s)
//   d = SUB(b[col], m)        y = ADD(a, d)
// are computed element by element in one pipeline: x is streamed once and
// only y is written back. Every stage is the same arithmetic as the
// stand-alone MUL / SUB / ADD (own offsets, multiplier, shift, clamp), so y
// is bit-identical to running the five nodes one after the other.
//   r, mean   one value per row     (rowvec, rowvec2)
//   g         one value per column  (colvec)
//   b         per column, already through the SUB's first scale table (colw)
//   tab3      the SUB's second scale table; tab1 / tab2 those of the ADD
//
// By-products and output options:
//   - FC mode: colsum[oc] = sum over the token rows of y[t][oc]. Read by the
//     CPU; with FLAGS.keep_y nothing is written back (a BATCH_MATMUL whose
//     other operand is one repeated value only needs these sums).
//   - element-wise modes: rsum[r] = sum over the columns of y[r][c] (the
//     following MEAN needs nothing else; with FLAGS.keep_y the tensor itself
//     is not written back).
//   - FLAGS.flat (FC mode): y is written back in the order it is produced,
//     y[oc][t] with the tokens of one channel side by side, i.e. transposed.
//   - write-back streams one beat per cycle (read-ahead from the Y store
//     through a 4-entry FIFO).
//////////////////////////////////////////////////////////////////////////////////

// Two bytes per word, written one byte or both at a time.
module npu_xram (
    input             clk,
    input      [1:0]  we,
    input      [9:0]  waddr,
    input      [15:0] wdata,
    input      [9:0]  raddr,
    output reg [15:0] rdata
);
    (* ram_style = "block" *) reg [15:0] mem [0:1023];
    always @(posedge clk) begin
        if (we[0]) mem[waddr][7:0]  <= wdata[7:0];
        if (we[1]) mem[waddr][15:8] <= wdata[15:8];
        rdata <= mem[raddr];
    end
endmodule

// Multiply-accumulate for two lanes (lo, hi), two weights per cycle, on two
// DSP48E1. One multiplier does one weight for both lanes:
//     (hi * 2^16 + lo) * w  =  (hi * w) * 2^16 + (lo * w)
// With |w| <= 255 (the software only uses weight offsets that guarantee it),
// |lo * w| <= 128 * 255 < 2^15, so lo * w occupies the low 16 bits as a
// signed number, and the upper part is hi * w minus one when lo * w is
// negative (its sign bit borrows). Adding that sign bit back gives hi * w
// exactly. hi * 2^16 + lo itself fits the 25-bit multiplier input.
// The sums are kept in ordinary registers (the DSP post-adder cannot keep
// two of them apart).
module npu_mac_pair (
    input                    clk,
    input      signed [7:0]  xlo0,    // lane lo: x byte for weight 0
    input      signed [7:0]  xlo1,    //          x byte for weight 1
    input      signed [7:0]  xhi0,    // lane hi
    input      signed [7:0]  xhi1,
    input      signed [8:0]  w0,      // weights, already offset (0 = unused)
    input      signed [8:0]  w1,
    input                    v,       // x/w valid
    input                    first,   // first element of a row: restart the sums
    output     signed [31:0] acc_lo,
    output     signed [31:0] acc_hi
);
    // |sum| <= 2048 * 128 * 255 < 2^26: 28 bits hold it
    (* use_dsp = "no" *) reg signed [27:0] a_lo, a_hi;
    assign acc_lo = {{4{a_lo[27]}}, a_lo};
    assign acc_hi = {{4{a_hi[27]}}, a_hi};
    reg signed [24:0] ad0, ad1;
    reg signed [8:0]  b0, b1;
    (* use_dsp = "yes" *) reg signed [33:0] m0, m1;
    reg signed [33:0] q0, q1;
    // the small adders and the accumulators stay in ordinary logic: a DSP
    // slice each would leave none for anything else
    (* use_dsp = "no" *) reg signed [17:0] s_lo, s_hi;
    // Every pair keeps its own copy of the control bits: they enable 64
    // accumulator bits right next to them. (Merged into one register for all
    // pairs they would have to reach across the whole array in one cycle.)
    (* dont_touch = "true" *) reg v1, v2, v3, v4, f1, f2, f3, f4;
    wire signed [24:0] hi0_sh = {xhi0[7], xhi0, 16'd0};
    wire signed [24:0] hi1_sh = {xhi1[7], xhi1, 16'd0};
    wire signed [15:0] l0 = q0[15:0];
    wire signed [15:0] l1 = q1[15:0];
    wire signed [16:0] h0 = q0[32:16];
    wire signed [16:0] h1 = q1[32:16];
    wire signed [17:0] borrow = {17'd0, q0[15]} + {17'd0, q1[15]};
    always @(posedge clk) begin
        ad0 <= hi0_sh + xlo0;
        ad1 <= hi1_sh + xlo1;
        b0  <= w0;
        b1  <= w1;
        m0  <= ad0 * b0;
        m1  <= ad1 * b1;
        q0  <= m0;
        q1  <= m1;
        s_lo <= l0 + l1;
        s_hi <= h0 + h1 + borrow;
        v1 <= v;   v2 <= v1;  v3 <= v2;  v4 <= v3;
        f1 <= first;  f2 <= f1;  f3 <= f2;  f4 <= f3;
        if (v4) begin
            a_lo <= f4 ? {{10{s_lo[17]}}, s_lo} : a_lo + {{10{s_lo[17]}}, s_lo};
            a_hi <= f4 ? {{10{s_hi[17]}}, s_hi} : a_hi + {{10{s_hi[17]}}, s_hi};
        end
    end
endmodule

// Fixed delay of N clock cycles (N >= 1).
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

// The TFLM requantisation of npu_fc's main pipeline as a stand-alone block:
//   y = clamp(RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(x, mult),
//                                 rshift) + out_off)
// y is valid 8 clock cycles after x.
module npu_requant #(
    parameter XW = 32                    // bits of x that carry information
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
    wire signed [63:0] r3_w;             // x * mult, four cycles after x
    generate
        if (XW <= 25) begin : narrow
            // x fits the A port of one DSP48E1, so Vivado builds the product
            // from two DSPs that share A through the ACIN cascade. Left free
            // to pack the registers below into them, it produced (in the full
            // design only) a second DSP without its A registers: the upper
            // partial product then ran two cycles ahead of the lower one. The
            // RTL simulation cannot show that; the board did. dont_touch keeps
            // these registers as plain flip-flops and the DSPs combinational.
            (* dont_touch = "true" *) reg signed [XW-1:0] r0_x;
            (* use_dsp = "yes", dont_touch = "true" *) reg signed [XW+32:0] r1_p;
            (* dont_touch = "true" *) reg signed [XW+32:0] r2_p, r3_p;
            always @(posedge clk) begin
                r0_x <= x;
                r1_p <= r0_x * mult_s;
                r2_p <= r1_p;
                r3_p <= r2_p;
            end
            assign r3_w = r3_p;          // sign-extended to 64 bits
        end else begin : wide
            reg signed [XW-1:0] r0_x;
            (* use_dsp = "yes" *) reg signed [XW+32:0] r1_p;
            reg signed [63:0] r2_p, r3_p;
            wire signed [63:0] r1_ext = r1_p;   // sign-extended (or exact) to 64 bits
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

module npu_fc (
    input             clk,
    input             rst_n,

    // configuration registers (written one per custom instruction)
    input             cfg_we,
    input      [5:0]  cfg_idx,
    input      [31:0] cfg_data,
    // small memories written by the CPU: 0 rowvec, 1 colvec, 2 tab1, 3 tab2,
    // 4 rmult, 5 rshift, 6 postlut, 7 rowvec2, 8 colw, 9 tab3
    input             vec_we,
    input      [3:0]  vec_sel,
    input      [9:0]  vec_idx,
    input      [31:0] vec_data,
    // row sums (ROWSUM, SMSUM, element-wise) and column sums (FC)
    input      [6:0]  rs_idx,
    output     [31:0] rs_data,
    input      [8:0]  cs_idx,
    output     [31:0] cs_data,
    // start a block; load_x = 1 reads x into the X store first
    input             start,
    input             start_load_x,
    output            busy,
    output reg        done,

    // AXI read
    output reg [31:0] m_araddr,
    output reg [7:0]  m_arlen,
    output reg        m_arvalid,
    input             m_arready,
    input      [31:0] m_rdata,
    input             m_rvalid,
    output            m_rready,

    // AXI write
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
    // configuration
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
               OP_SMOUT = 4'd7, OP_LNTAIL = 4'd8;
    // LayerNorm tail: three registers for each of its first four stages
    //   +0 multiplier   +1 {act_max, act_min, out_off[8:0], rshift[4:0]}
    //   +2 {offset of the second operand [8:0], of the first [8:0]}
    localparam CFG_L1 = 6'd24, CFG_L2 = 6'd27, CFG_L3 = 6'd30, CFG_L4 = 6'd33;
    localparam SEL_STREAM = 2'd0, SEL_STORE = 2'd1, SEL_ROW = 2'd2,
               SEL_COL = 2'd3;

    reg [31:0] x_ptr, w_ptr, b_ptr, y_ptr;
    reg [7:0]  rows;                 // 1..125
    reg [11:0] accum;                // bytes per weight row, multiple of 4, <= 2048
    reg [11:0] accum_m1;             // accum - 1, registered for the stream compare
    reg [9:0]  outc;                 // output channels in this block, multiple of 4, <= 512
    reg [9:0]  outc_m1;              // (element-wise: outc is the column count)
    reg [3:0]  op_mode;
    reg [1:0]  sel_a, sel_b;
    reg signed [8:0] mul_off1, mul_off2;
    reg signed [8:0] w_off;          // added to every streamed weight byte
    reg [1:0]  x_skip;               // leading bytes of the x stream to drop
    reg [3:0]  flags;                // {flat, keep y in the store, track row max, postlut}
    wire       f_postlut  = flags[0];
    wire       f_maxtrack = flags[1];
    wire       f_keep_y   = flags[2];
    wire       f_flat     = flags[3] && (op_mode == OP_FC);
    wire       sm_mode    = (op_mode == OP_SMSUM) || (op_mode == OP_SMOUT);
    wire       sm_out     = (op_mode == OP_SMOUT);
    reg [31:0] y_stride;             // bytes between consecutive y rows
    reg signed [8:0]  in_off;
    reg [31:0] out_mult;             // 0 .. 2^31-1
    reg [4:0]  out_rshift;
    reg signed [8:0]  out_off;
    reg signed [7:0]  act_min, act_max;
    reg [19:0] x_beats, w_beats;     // rows*accum/4, outc*accum/4
    // LayerNorm tail, stages 1..4 (stage 5 uses the registers above)
    reg [31:0] l1_mult, l2_mult, l3_mult, l4_mult;
    reg [29:0] l1_misc, l2_misc, l3_misc, l4_misc;
    reg [17:0] l1_offs, l2_offs, l3_offs;
    wire       lntail = (op_mode == OP_LNTAIL);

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
                CFG_FLAGS:    flags    <= cfg_data[3:0];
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
                CFG_L4 + 6'd1: l4_misc <= cfg_data[29:0];
                default: ;
            endcase
        end
    end

    // ------------------------------------------------------------------
    // main sequencer
    // ------------------------------------------------------------------
    localparam S_IDLE = 3'd0, S_BIAS = 3'd1, S_XLOAD = 3'd2, S_WSTREAM = 3'd3,
               S_WFIN = 3'd4, S_YWRITE = 3'd5, S_DONE = 3'd6, S_EW = 3'd7;
    reg [2:0] state;
    reg       load_x_r;
    assign busy = (state != S_IDLE);

    // ------------------------------------------------------------------
    // AXI reader: `rd_total` beats starting at `rd_base`, split into bursts of
    // at most 256 beats that do not cross a 4 KB boundary.
    // ------------------------------------------------------------------
    localparam R_IDLE = 2'd0, R_CALC = 2'd1, R_AR = 2'd2, R_DATA = 2'd3;
    reg  [1:0]  r_state;
    reg  [31:0] r_addr;
    reg  [19:0] r_left;       // beats still to receive
    reg  [8:0]  r_beats;      // beats in the current burst (1..256)
    reg  [8:0]  r_cnt;
    reg         rd_go;        // one-cycle request from the sequencer
    reg  [31:0] rd_base;
    reg  [19:0] rd_total;

    wire [10:0] r_to_4k   = 11'd1024 - {1'b0, r_addr[11:2]};
    wire [10:0] r_cap     = (r_to_4k > 11'd256) ? 11'd256 : r_to_4k;
    wire [8:0]  r_beats_n = (r_left < {9'd0, r_cap}) ? r_left[8:0] : r_cap[8:0];

    // Read FIFO between the bus and the consumer. The bus fills it as fast
    // as it can, so the next burst is requested (and its latency spent)
    // while the consumer is still working through the previous one.
    (* ram_style = "distributed" *) reg [31:0] rf_mem [0:63];
    reg  [5:0]  rf_wr, rf_rd;
    reg  [6:0]  rf_cnt;                               // 0..64
    wire        rf_valid = (rf_cnt != 7'd0);
    wire [31:0] rf_data  = rf_mem[rf_rd];
    assign m_rready = (r_state == R_DATA) && !rf_cnt[6];
    wire axi_fire   = m_rready && m_rvalid;           // bus -> FIFO
    wire beat_ready;                                  // consumer can take a beat
    wire beat_fire  = rf_valid && beat_ready;         // FIFO -> consumer
    // nothing requested, nothing on the way, nothing buffered
    wire rd_idle    = (r_state == R_IDLE) && !rd_go && !rf_valid;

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
            m_arvalid <= 1'b0;
        end else begin
            case (r_state)
                R_IDLE: if (rd_go) begin
                    r_addr  <= rd_base;
                    r_left  <= rd_total;
                    r_state <= R_CALC;
                end
                R_CALC: begin
                    r_beats   <= r_beats_n;
                    m_araddr  <= r_addr;
                    m_arlen   <= r_beats_n[7:0] - 8'd1;
                    m_arvalid <= 1'b1;
                    r_cnt     <= 9'd0;
                    r_state   <= R_AR;
                end
                R_AR: if (m_arready) begin
                    m_arvalid <= 1'b0;
                    r_state   <= R_DATA;
                end
                R_DATA: if (axi_fire) begin
                    r_cnt  <= r_cnt + 9'd1;
                    r_left <= r_left - 20'd1;
                    if (r_cnt + 9'd1 == r_beats) begin
                        r_addr <= r_addr + {21'd0, r_beats, 2'b00};
                        if (r_left == 20'd1) begin
                            r_state <= R_IDLE;
                        end else begin
                            r_state <= R_CALC;
                        end
                    end
                end
            endcase
        end
    end

    // ------------------------------------------------------------------
    // byte serialiser: bus beats (four bytes) in, one or two bytes per cycle
    // out. Up to eight bytes are held, the next byte in hold[7:0]; a new beat
    // is accepted whenever at most four will be left.
    // ------------------------------------------------------------------
    reg  [63:0] hold;                 // bytes beyond bcnt are zero
    reg  [3:0]  bcnt;                 // bytes in `hold`
    wire        bs_valid  = (bcnt != 4'd0);
    wire        bs_valid2 = (bcnt >= 4'd2);
    wire [7:0]  bs_data   = hold[7:0];
    wire [7:0]  bs_data1  = hold[15:8];
    wire        bs_take;              // the active consumer takes bytes ...
    wire        bs_take2;             // ... two of them
    wire        ser_phase = (state == S_XLOAD) || (state == S_WSTREAM) ||
                            (state == S_EW);
    wire [3:0]  bcnt_after = bs_take ? (bs_take2 ? bcnt - 4'd2 : bcnt - 4'd1) : bcnt;
    wire [63:0] hold_after = bs_take ? (bs_take2 ? {16'd0, hold[63:16]}
                                                 : {8'd0, hold[63:8]})
                                     : hold;
    wire [63:0] beat_placed = (bcnt_after == 4'd0) ? {32'd0, rf_data}
                            : (bcnt_after == 4'd1) ? {24'd0, rf_data, 8'd0}
                            : (bcnt_after == 4'd2) ? {16'd0, rf_data, 16'd0}
                            : (bcnt_after == 4'd3) ? {8'd0, rf_data, 24'd0}
                            :                        {rf_data, 32'd0};
    assign beat_ready = (state == S_BIAS) ? 1'b1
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
    // bias RAM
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
    // X store: load (row major stream -> one RAM per token)
    // ------------------------------------------------------------------
    // requantisation output stage (declared here: it also feeds the X store)
    reg               q8_v;
    reg  [6:0]        q8_t;
    reg  [8:0]        q8_oc;
    reg  [7:0]        q8_y;
    // Two bytes per cycle, except: the leading bytes that are dropped, the
    // last byte of a row of odd length, and whatever follows the last row
    // (padding up to a whole bus word). xd is even whenever a pair is taken.
    reg  [1:0]       xskip_cnt;          // leading bytes still to drop
    reg  [10:0]      xd;                 // column being written
    reg  [7:0]       xr;                 // rows stored so far
    reg  [LANES-1:0] xt_onehot;          // token being written
    wire             x_skipb  = (xskip_cnt != 2'd0);
    wire             x_all    = (xr == rows);
    wire             x_last1  = ({1'b0, xd} == accum_m1);          // one byte left in the row
    wire             x_last2  = ({1'b0, xd} + 12'd1 == accum_m1);  // two left
    wire             x_single = x_skipb || x_all || x_last1;
    wire             x_take   = (state == S_XLOAD) && (x_single ? bs_valid : bs_valid2);
    wire             x_take2  = x_take && !x_single;
    wire             x_store  = x_take && !x_skipb && !x_all;
    reg              xw_en;
    reg  [1:0]       xw_we;
    reg  [LANES-1:0] xw_onehot;
    (* max_fanout = 32 *) reg [9:0]  xw_addr;
    (* max_fanout = 32 *) reg [15:0] xw_data;

    always @(posedge clk) begin
        // written from the x stream, or (SMOUT) from the requantisation output
        xw_en     <= sm_out ? q8_v : x_store;
        xw_onehot <= sm_out ? ({{(LANES-1){1'b0}}, 1'b1} << q8_t) : xt_onehot;
        xw_addr   <= sm_out ? {2'b00, q8_oc[8:1]} : xd[10:1];
        xw_data   <= sm_out ? {q8_y, q8_y}
                   : x_take2 ? {bs_data1, bs_data} : {bs_data, bs_data};
        xw_we     <= sm_out ? (q8_oc[0] ? 2'b10 : 2'b01)
                   : x_take2 ? 2'b11 : (xd[0] ? 2'b10 : 2'b01);
        if (state != S_XLOAD)        xskip_cnt <= x_skip;
        else if (x_take && x_skipb)  xskip_cnt <= xskip_cnt - 2'd1;
        if (state != S_XLOAD) begin
            xd        <= 11'd0;
            xr        <= 8'd0;
            xt_onehot <= {{(LANES-1){1'b0}}, 1'b1};
        end else if (x_store) begin
            if (x_last1 || (x_take2 && x_last2)) begin
                xd        <= 11'd0;
                xr        <= xr + 8'd1;
                xt_onehot <= {xt_onehot[LANES-2:0], 1'b0};
            end else begin
                xd <= x_take2 ? xd + 11'd2 : xd + 11'd1;
            end
        end
    end

    // ------------------------------------------------------------------
    // weight stream -> MAC lanes
    // ------------------------------------------------------------------
    reg  [10:0] wd;                       // column of the next weight byte (even)
    wire        w_last1 = ({1'b0, wd} == accum_m1);          // one byte left in the row
    wire        w_last2 = ({1'b0, wd} + 12'd1 == accum_m1);  // two left
    wire        w_last  = w_last1 || w_last2;                // this take ends the row
    reg         fin_pending;              // a finished row is not requantised yet
    wire        w_take  = (state == S_WSTREAM) && (w_last1 ? bs_valid : bs_valid2) &&
                          !(w_last && fin_pending);
    wire        w_take2 = w_take && !w_last1;
    // element-wise issue (declared here, defined further down)
    wire        ew_mode   = (op_mode != OP_FC);
    wire        ew_stream = !sm_mode &&
                            ((op_mode == OP_ROWSUM) || (sel_a == SEL_STREAM) ||
                             (sel_b == SEL_STREAM) || lntail);
    reg         e_active;
    wire        e_take = (state == S_EW) && e_active && (!ew_stream || bs_valid);
    assign bs_take  = x_take || w_take || (e_take && ew_stream);
    assign bs_take2 = x_take2 || w_take2;

    // p0: bytes taken; p1: X store output valid, weights offset;
    // p2..p5: the lanes (npu_mac_pair) work; p6_cap: their sums are final
    reg        p0_v, p0_v1, p0_first, p0_last;
    reg [7:0]  p0_w0, p0_w1;
    (* max_fanout = 32 *) reg [9:0] p0_d;          // pair of columns
    reg        p1_v, p1_first, p1_last;
    (* max_fanout = 32 *) reg signed [8:0] p1_w0;  // weight + W_OFF
    (* max_fanout = 32 *) reg signed [8:0] p1_w1;  // second weight, 0 when there is none
    reg        p2_v, p2_first, p2_last;
    reg        p3_v, p3_first, p3_last;
    reg        p4_v, p4_first, p4_last;
    reg        p5_v, p5_first, p5_last;
    reg signed [9:0] p2_ws, p3_ws, p4_ws, p5_ws;   // sum of the two weights
    reg        p6_cap;                    // lane sums are final for one row
    reg signed [20:0] sum_w;              // sum of the (offset) weights of the row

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
    always @(posedge clk) begin
        p0_w0 <= bs_data;  p0_w1 <= bs_data1;  p0_v1 <= w_take2;
        p0_d  <= wd[10:1];  p0_first <= (wd == 11'd0);  p0_last <= w_last;
        p1_w0 <= {p0_w0[7], p0_w0} + w_off;
        p1_w1 <= p0_v1 ? ({p0_w1[7], p0_w1} + w_off) : 9'sd0;
        p1_first <= p0_first;  p1_last <= p0_last;
        p2_ws <= {p1_w0[8], p1_w0} + {p1_w1[8], p1_w1};
        p2_first <= p1_first;  p2_last <= p1_last;
        p3_ws <= p2_ws;   p3_first <= p2_first;  p3_last <= p2_last;
        p4_ws <= p3_ws;   p4_first <= p3_first;  p4_last <= p3_last;
        p5_ws <= p4_ws;   p5_first <= p4_first;  p5_last <= p4_last;
        if (p5_v) sum_w <= p5_first ? {{11{p5_ws[9]}}, p5_ws} : sum_w + {{11{p5_ws[9]}}, p5_ws};
        if (state != S_WSTREAM) wd <= 11'd0;
        else if (w_take) wd <= w_last ? 11'd0 : wd + 11'd2;
    end

    wire [15:0]        xq  [0:LANES];        // [LANES] is a dummy partner
    wire signed [31:0] acc [0:LANES];
    assign xq[LANES] = 16'd0;
    // the X store is read by pairs of columns: the weight columns for FC,
    // the element's column in element-wise mode
    (* max_fanout = 32 *) reg [10:0] e0_c_rd;
    wire [9:0] x_raddr = ew_mode ? e0_c_rd[10:1] : p0_d;
    genvar gi;
    generate
        for (gi = 0; gi < LANES; gi = gi + 1) begin : lane
            npu_xram u_xram (
                .clk(clk), .we({2{xw_en && xw_onehot[gi]}} & xw_we), .waddr(xw_addr),
                .wdata(xw_data), .raddr(x_raddr), .rdata(xq[gi]));
        end
        for (gi = 0; gi < LANES; gi = gi + 2) begin : pair
            npu_mac_pair u_mac (
                .clk(clk),
                .xlo0(xq[gi][7:0]),     .xlo1(xq[gi][15:8]),
                .xhi0(xq[gi + 1][7:0]), .xhi1(xq[gi + 1][15:8]),
                .w0(p1_w0), .w1(p1_w1), .v(p1_v), .first(p1_first),
                .acc_lo(acc[gi]), .acc_hi(acc[gi + 1]));
        end
    endgenerate

    // ------------------------------------------------------------------
    // per-row finish: copy the sums out, then requantise one per cycle
    // ------------------------------------------------------------------
    wire signed [31:0] shadow_w [0:LANES];   // shift chain, [0] is the next token
    reg  [9:0]  oc_cnt;                  // row (output channel) being accumulated
    reg  [9:0]  cap_oc;
    reg signed [20:0] cap_sw;
    reg signed [31:0] cap_bias;
    reg  [1:0]  ser_wait;
    reg         ser_active;
    reg  [7:0]  ser_t;                   // token being serialised
    reg signed [29:0] off_prod;
    reg signed [31:0] row_const;         // bias + in_off * sum_w

    assign shadow_w[LANES] = 32'sd0;
    generate
        for (gi = 0; gi < LANES; gi = gi + 1) begin : shd
            reg signed [31:0] sh;
            always @(posedge clk) begin
                if (p6_cap)          sh <= acc[gi];           // parallel load
                else if (ser_active) sh <= shadow_w[gi + 1];  // shift towards [0]
            end
            assign shadow_w[gi] = sh;
        end
    endgenerate

    // ------------------------------------------------------------------
    // element-wise mode
    // ------------------------------------------------------------------
    // small memories written by the CPU
    reg [31:0] rowvec [0:31];        // 4 row values per word
    reg [31:0] rowvec2 [0:31];       // a second value per row (LayerNorm tail)
    reg [31:0] colvec [0:127];       // 4 column values per word
    (* ram_style = "block" *) reg [31:0] tab1 [0:255];
    (* ram_style = "block" *) reg [31:0] tab2 [0:255];
    reg [31:0] rsum [0:127];
    assign rs_data = rsum[rs_idx];
    // attention
    reg [31:0] postlut [0:63];       // 256 bytes, 4 per word
    reg [7:0]  rowmax  [0:127];      // running maximum of each row (signed)
    reg [31:0] rmult   [0:127];      // per-row softmax multiplier (reciprocal)
    reg [4:0]  rshiftm [0:127];      // per-row softmax shift
    reg [7:0]  yq0, yq1, yq2, yq3;   // Y store read data (also read by the softmax passes)

    always @(posedge clk) begin
        if (vec_we && vec_sel == 4'd0) rowvec[vec_idx[4:0]] <= vec_data;
        if (vec_we && vec_sel == 4'd1) colvec[vec_idx[6:0]] <= vec_data;
        if (vec_we && vec_sel == 4'd4) rmult[vec_idx[6:0]]  <= vec_data;
        if (vec_we && vec_sel == 4'd5) rshiftm[vec_idx[6:0]] <= vec_data[4:0];
        if (vec_we && vec_sel == 4'd6) postlut[vec_idx[5:0]] <= vec_data;
        if (vec_we && vec_sel == 4'd7) rowvec2[vec_idx[4:0]] <= vec_data;
    end

    // ------------------------------------------------------------------
    // LayerNorm tail (OP_LNTAIL): stages 1..4, tN = value visible N cycles
    // after the element was taken (e0 = t0). Stage 5 is the normal ADD path
    // of the element-wise pipeline, entered at e3.
    //   t1        r, mean, g, x, b' read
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

    // element counters
    reg        e_start;              // one-cycle pulse from the sequencer
    reg [6:0]  er;
    reg [8:0]  ec;
    wire       e_row_last = (ec == outc_m1[8:0]);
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
                ec <= ec + 9'd1;
            end
            if (op_mode == OP_ROWSUM) begin
                rs_acc <= e_row_last ? 32'sd0 : rs_next;
            end
        end
    end

    // e0: element taken        e1: X store / rowvec / colvec read
    // e2: store byte selected  e3: operands a, b
    // e4: tables read          e5: combine         e6: value for requant
    reg        e0_v, e1_v, e2_v, e3_v, e4_v, e5_v, e6_v;
    reg [6:0]  e0_r, e1_r, e2_r, e3_r, e4_r, e5_r, e6_r;
    reg [8:0]  e0_c, e1_c, e2_c, e3_c, e4_c, e5_c, e6_c;
    reg [7:0]  e0_s, e1_s, e2_s;                 // stream byte
    reg [7:0]  e1_rowb, e2_rowb, e1_colb, e2_colb, e2_st;
    reg [7:0]  e3_a, e3_b;
    // softmax passes: Y store byte, row maximum, "last element of the row"
    reg [7:0]  e2_yb, e2_max;
    reg        e0_rl, e1_rl, e2_rl, e3_rl, e4_rl;
    reg signed [31:0] e5_tb;
    reg signed [31:0] ta_q, tb_q;
    reg signed [9:0]  e4_ma, e4_mb;
    reg signed [31:0] e5_add, e5_sub;
    reg signed [19:0] e5_mul;
    reg signed [31:0] e6_x;

    wire [31:0] rowvec_w = rowvec[e0_r[6:2]];
    wire [31:0] colvec_w = colvec[e0_c[8:2]];
    wire [7:0]  sel_a_byte = (sel_a == SEL_STREAM) ? e2_s
                           : (sel_a == SEL_STORE)  ? e2_st
                           : (sel_a == SEL_ROW)    ? e2_rowb : e2_colb;
    wire [7:0]  sel_b_byte = (sel_b == SEL_STREAM) ? e2_s
                           : (sel_b == SEL_STORE)  ? e2_st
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
            e3_v <= lntail ? t_v[31] : e2_v;     // the tail joins at stage 3
            e4_v <= e3_v; e5_v <= e4_v; e6_v <= e5_v;
        end
    end
    always @(posedge clk) begin
        e0_r <= er;  e0_c <= ec;  e0_s <= bs_data;  e0_c_rd <= {2'b00, ec};
        e0_rl <= e_row_last;

        e1_r <= e0_r;  e1_c <= e0_c;  e1_s <= e0_s;  e1_rl <= e0_rl;
        e1_rowb <= rowvec_w[8 * e0_r[1:0] +: 8];
        e1_colb <= colvec_w[8 * e0_c[1:0] +: 8];

        e2_r <= e1_r;  e2_c <= e1_c;  e2_s <= e1_s;
        e2_rowb <= e1_rowb;  e2_colb <= e1_colb;
        e2_st <= e1_c[0] ? xq[e1_r][15:8] : xq[e1_r][7:0];
        e2_rl <= e1_rl;
        e2_yb <= (e1_c[1:0] == 2'd0) ? yq0 : (e1_c[1:0] == 2'd1) ? yq1
               : (e1_c[1:0] == 2'd2) ? yq2 : yq3;
        e2_max <= rowmax[e1_r];

        e3_r <= lntail ? t31_r : e2_r;
        e3_c <= lntail ? t31_c : e2_c;
        e3_rl <= e2_rl;
        // softmax: both tables are indexed by (row maximum - value), 0..255
        // LayerNorm tail: the operands of its last stage, the ADD
        e3_a <= sm_mode ? (e2_max - e2_yb) : lntail ? t31_a : sel_a_byte;
        e3_b <= sm_mode ? (e2_max - e2_yb) : lntail ? t31_d : sel_b_byte;

        if (vec_we && vec_sel == 4'd2) tab1[vec_idx[7:0]] <= vec_data;
        if (vec_we && vec_sel == 4'd3) tab2[vec_idx[7:0]] <= vec_data;
        ta_q  <= tab1[e3_a];
        tb_q  <= tab2[e3_b];
        e4_ma <= {{2{e3_a[7]}}, e3_a} + {mul_off1[8], mul_off1};
        e4_mb <= {{2{e3_b[7]}}, e3_b} + {mul_off2[8], mul_off2};
        e4_r  <= e3_r;  e4_c <= e3_c;  e4_rl <= e3_rl;

        e5_add <= ta_q + tb_q;
        e5_sub <= ta_q - tb_q;
        e5_mul <= e4_ma * e4_mb;
        e5_r   <= e4_r;  e5_c <= e4_c;
        e5_tb  <= tb_q;

        e6_x <= (op_mode == OP_SMOUT)  ? e5_tb
              : (op_mode == OP_ADD || lntail) ? e5_add
              : (op_mode == OP_SUB)    ? e5_sub
              : (op_mode == OP_SQDIFF) ? sq_out[31:0]
              : {{12{e5_mul[19]}}, e5_mul};
        e6_r <= e5_r;  e6_c <= e5_c;
    end
    // LayerNorm tail, stages 1..4 (declared above)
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
        if (vec_we && vec_sel == 4'd8) colw[vec_idx[8:0]] <= vec_data;
        if (vec_we && vec_sel == 4'd9) tab3[vec_idx[7:0]] <= vec_data;
        colw_q <= colw[e0_c];
        tab3_q <= tab3[t21_m];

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
    npu_requant u_rq4 (
        .clk(clk), .x(t23_diff), .mult(l4_mult),
        .rshift(l4_misc[4:0]), .out_off(l4_misc[13:5]),
        .act_min(l4_misc[21:14]), .act_max(l4_misc[29:22]), .y(t31_d));

    npu_delay #(.W(8),  .N(10)) u_dx  (.clk(clk), .d(t1_x),    .q(t11_x));
    npu_delay #(.W(8),  .N(10)) u_dm  (.clk(clk), .d(t1_mean), .q(t11_mean));
    npu_delay #(.W(32), .N(21)) u_db  (.clk(clk), .d(colw_q),  .q(t22_b));
    npu_delay #(.W(8),  .N(10)) u_da  (.clk(clk), .d(t21_a),   .q(t31_a));
    npu_delay #(.W(16), .N(31)) u_drc (.clk(clk), .d({e0_r, e0_c}), .q({t31_r, t31_c}));

    // By-product of ADD / SUB / SQDIFF / MUL: the sum of every output row
    // (results leave the requantisation in row-major order).
    reg  signed [17:0] rw_acc;
    wire signed [17:0] q8_sx   = {{10{q8_y[7]}}, q8_y};
    wire signed [17:0] rw_next = (q8_oc == 9'd0) ? q8_sx : rw_acc + q8_sx;
    wire        rw_en = q8_v && ew_mode && !sm_mode;
    wire        rw_wr = rw_en && (q8_oc == outc_m1[8:0]);
    always @(posedge clk) begin
        if (rw_en) rw_acc <= rw_next;
    end

    // Row sums. ROWSUM adds the stream bytes of a row; SMSUM (softmax first
    // pass) adds tab1[diff] of a row at stage e4; the element-wise modes add
    // their own results (above). All land in rsum.
    reg signed [31:0] sm_acc;
    wire signed [31:0] sm_next = sm_acc + ta_q;
    always @(posedge clk) begin
        if (e_start) begin
            sm_acc <= 32'sd0;
        end else if (e4_v && op_mode == OP_SMSUM) begin
            sm_acc <= e4_rl ? 32'sd0 : sm_next;
        end
        if (e_take && op_mode == OP_ROWSUM && e_row_last) rsum[er] <= rs_next;
        else if (e4_v && op_mode == OP_SMSUM && e4_rl)    rsum[e4_r] <= sm_next;
        else if (rw_wr)                                   rsum[q8_t] <= {{14{rw_next[17]}}, rw_next};
    end

    // By-product of FC mode: the sum of every output channel over the token
    // rows (results leave the requantisation channel by channel).
    (* ram_style = "distributed" *) reg [17:0] colsum [0:511];
    reg  signed [17:0] cs_acc;
    wire signed [17:0] cs_next = (q8_t == 7'd0) ? q8_sx : cs_acc + q8_sx;
    wire        cs_en = q8_v && !ew_mode;
    wire [17:0] cs_q  = colsum[cs_idx];
    assign cs_data = {{14{cs_q[17]}}, cs_q};
    always @(posedge clk) begin
        if (cs_en) begin
            cs_acc <= cs_next;
            if ({1'b0, q8_t} + 8'd1 == rows) colsum[q8_oc] <= cs_next;
        end
    end

    wire ew_busy = e_active || e_start || e0_v || e1_v || e2_v || e3_v ||
                   e4_v || e5_v || e6_v || (|t_v);

    // requantisation pipeline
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
    wire        [4:0]  rsh_sel   = sm_out ? rshiftm[q5_t] : out_rshift;
    wire signed [63:0] nudge     = q3_p[63] ? -64'sd1073741823 : 64'sd1073741824;
    wire signed [63:0] q4_trunc  = q4_n[63] ? (q4_n + 64'sd2147483647) : q4_n;
    wire        [31:0] rd_mask   = (32'd1 << rsh_sel) - 32'd1;
    wire        [31:0] rd_rem    = q5_h & rd_mask;
    wire        [31:0] rd_thr    = (rd_mask >> 1) + {31'd0, q5_h[31]};
    wire signed [31:0] rd_shift  = q5_h >>> rsh_sel;
    wire signed [31:0] q6_off    = q6_r + {{23{out_off[8]}}, out_off};
    wire signed [31:0] act_min_x = {{24{act_min[7]}}, act_min};
    wire signed [31:0] act_max_x = {{24{act_max[7]}}, act_max};
    wire        [31:0] post_word = postlut[q7_y[7:2]];
    wire        [7:0]  post_byte = post_word[8 * q7_y[1:0] +: 8];
    wire        [7:0]  rowmax_q8 = rowmax[q8_t];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fin_pending <= 1'b0;
            ser_active  <= 1'b0;
            ser_wait    <= 2'd0;
            oc_cnt      <= 10'd0;
            q0_v <= 1'b0; q1_v <= 1'b0; q2_v <= 1'b0; q3_v <= 1'b0;
            q4_v <= 1'b0; q5_v <= 1'b0; q6_v <= 1'b0; q7_v <= 1'b0;
        end else begin
            // a row is "pending" from the moment its last byte is taken until
            // its last token has entered the requantisation pipeline
            if (w_take && w_last) fin_pending <= 1'b1;
            if (state == S_IDLE) oc_cnt <= 10'd0;

            if (p6_cap) begin
                cap_oc   <= oc_cnt;
                cap_sw   <= sum_w;
                cap_bias <= bias_q;                // bias of the row just finished
                oc_cnt   <= oc_cnt + 10'd1;
                ser_wait <= 2'd3;
            end else if (ser_wait != 2'd0) begin
                ser_wait <= ser_wait - 2'd1;
                if (ser_wait == 2'd1) begin
                    ser_active <= 1'b1;
                    ser_t      <= 8'd0;
                end
            end

            q0_v <= ew_mode ? (e6_v && op_mode != OP_SMSUM) : ser_active;
            q8_v <= q7_v;
            if (ser_active) begin
                if (ser_t + 8'd1 == rows) begin
                    ser_active  <= 1'b0;
                    fin_pending <= 1'b0;
                end
                ser_t <= ser_t + 8'd1;
            end

            q1_v <= q0_v; q2_v <= q1_v; q3_v <= q2_v; q4_v <= q3_v;
            q5_v <= q4_v; q6_v <= q5_v; q7_v <= q6_v;
        end
    end

    always @(posedge clk) begin
        // Row constant. bias_q follows oc_cnt, so it already shows the bias of
        // the row being accumulated when that row is captured (cap_bias).
        // off_prod and row_const settle in the three cycles between the
        // capture and the first token, and then stay put for the whole row.
        bias_raddr <= oc_cnt[8:0];
        off_prod   <= in_off * cap_sw;
        row_const  <= cap_bias + {{2{off_prod[29]}}, off_prod};

        q0_x  <= ew_mode ? e6_x : (shadow_w[0] + row_const);
        q0_t  <= ew_mode ? e6_r : ser_t[6:0];
        q0_oc <= ew_mode ? e6_c : cap_oc[8:0];

        // SaturatingRoundingDoublingHighMul(x, mult), mult >= 0
        q1_p <= q0_x * mult_s;        q1_t <= q0_t; q1_oc <= q0_oc;
        q2_p <= q1_p;                 q2_t <= q1_t; q2_oc <= q1_oc;
        q3_p <= q2_p;                 q3_t <= q2_t; q3_oc <= q2_oc;
        q4_n <= q3_p + nudge;         q4_t <= q3_t; q4_oc <= q3_oc;
        q5_h <= q4_trunc[62:31];      q5_t <= q4_t; q5_oc <= q4_oc;
        // RoundingDivideByPOT(x, rshift)
        q6_r <= rd_shift + ((rd_rem > rd_thr) ? 32'sd1 : 32'sd0);
        q6_t <= q5_t; q6_oc <= q5_oc;
        // + output offset, activation clamp
        q7_y <= (q6_off < act_min_x) ? act_min
              : (q6_off > act_max_x) ? act_max
              : q6_off[7:0];
        q7_t <= q6_t; q7_oc <= q6_oc;
        // output stage: optional lookup (attention), running row maximum
        q8_y  <= (f_postlut && !ew_mode) ? post_byte : q7_y;
        q8_t  <= q7_t;
        q8_oc <= q7_oc;
        if (q8_v && f_maxtrack && !ew_mode) begin
            rowmax[q8_t] <= (q8_oc == 9'd0 || $signed(q8_y) > $signed(rowmax_q8))
                                ? q8_y : rowmax_q8;
        end
    end

    // ------------------------------------------------------------------
    // Y store: 4 byte-lane RAMs, word address {token, oc/4}
    // ------------------------------------------------------------------
    (* ram_style = "block" *) reg [7:0] ymem0 [0:16383];
    (* ram_style = "block" *) reg [7:0] ymem1 [0:16383];
    (* ram_style = "block" *) reg [7:0] ymem2 [0:16383];
    (* ram_style = "block" *) reg [7:0] ymem3 [0:16383];
    // FLAGS.flat: bytes are stored in arrival order (channel by channel)
    reg  [16:0] flat_n;                          // bytes stored so far
    wire [13:0] y_waddr = f_flat ? flat_n[15:2] : {q8_t, q8_oc[8:2]};
    wire [1:0]  y_wlane = f_flat ? flat_n[1:0] : q8_oc[1:0];
    wire        y_we    = q8_v && !sm_out;       // SMOUT writes the X store instead
    wire [13:0] y_rd    = sm_mode ? {e0_r, e0_c[8:2]} : y_raddr;
    reg  [13:0] y_raddr;
    always @(posedge clk) begin
        if (state == S_IDLE)       flat_n <= 17'd0;
        else if (y_we && f_flat)   flat_n <= flat_n + 17'd1;
    end
    always @(posedge clk) begin
        if (y_we && y_wlane == 2'd0) ymem0[y_waddr] <= q8_y;
        if (y_we && y_wlane == 2'd1) ymem1[y_waddr] <= q8_y;
        if (y_we && y_wlane == 2'd2) ymem2[y_waddr] <= q8_y;
        if (y_we && y_wlane == 2'd3) ymem3[y_waddr] <= q8_y;
        yq0 <= ymem0[y_rd];
        yq1 <= ymem1[y_rd];
        yq2 <= ymem2[y_rd];
        yq3 <= ymem3[y_rd];
    end

    // ------------------------------------------------------------------
    // Y write-back. Normal: for each token row, outc/4 beats to
    // y_ptr + row*stride. Flat: one run of (bytes stored)/4 beats from y_ptr.
    // Inside a burst the Y store is read ahead through a 4-entry FIFO, so the
    // W channel gets one beat per cycle whenever the slave is ready.
    // ------------------------------------------------------------------
    localparam Y_IDLE = 3'd0, Y_ROW = 3'd1, Y_CALC = 3'd2, Y_AW = 3'd3,
               Y_SEND = 3'd4, Y_RESP = 3'd5;
    reg  [2:0]  y_state;
    reg  [7:0]  y_row;
    reg  [31:0] y_row_addr;       // address of the current row
    reg  [31:0] y_addr;           // address of the next burst
    reg  [14:0] y_left;           // beats left in this row
    reg  [8:0]  y_beats;          // beats in the current burst (1..256)
    reg  [8:0]  y_iss;            // Y store reads still to issue in this burst
    reg  [8:0]  y_sent;           // beats still to hand to the W channel
    reg  [13:0] y_k;              // next word inside the row
    reg         ya_v, yd_v;       // read pipeline: address set, data in yq*
    reg  [31:0] yf [0:3];         // FIFO
    reg  [1:0]  yf_rd, yf_wr;
    reg  [2:0]  yf_cnt;
    reg         yw_go;
    reg         yw_done;

    wire [10:0] y_to_4k   = 11'd1024 - {1'b0, y_addr[11:2]};
    wire [10:0] y_cap     = (y_to_4k > 11'd256) ? 11'd256 : y_to_4k;
    wire [8:0]  y_beats_n = (y_left < {4'd0, y_cap}) ? y_left[8:0] : y_cap[8:0];
    wire [2:0]  y_inflight = yf_cnt + {2'd0, ya_v} + {2'd0, yd_v};
    wire        y_issue   = (y_state == Y_SEND) && (y_iss != 9'd0) &&
                            (y_inflight < 3'd4);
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
            ya_v      <= 1'b0;
            yd_v      <= 1'b0;
            yf_cnt    <= 3'd0;
            yf_rd     <= 2'd0;
            yf_wr     <= 2'd0;
        end else begin
            yw_done <= 1'b0;

            // read-ahead pipeline and FIFO (only active in Y_SEND)
            ya_v <= y_issue;
            yd_v <= ya_v;
            if (y_issue) begin
                y_raddr <= f_flat ? y_k : {y_row[6:0], y_k[6:0]};
                y_k     <= y_k + 14'd1;
                y_iss   <= y_iss - 9'd1;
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
                Y_ROW: begin
                    y_addr  <= y_row_addr;
                    y_left  <= f_flat ? flat_n[16:2] : {7'd0, outc[9:2]};
                    y_k     <= 14'd0;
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
                        y_state <= Y_CALC;            // the row continues
                    end else if (f_flat || y_row + 8'd1 == rows) begin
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
    // sequencer
    // ------------------------------------------------------------------
    reg [4:0] drain;      // lets the requantisation pipeline empty

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state   <= S_IDLE;
            done    <= 1'b0;
            rd_go   <= 1'b0;
            yw_go   <= 1'b0;
            e_start <= 1'b0;
        end else begin
            done    <= 1'b0;
            rd_go   <= 1'b0;
            yw_go   <= 1'b0;
            e_start <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    load_x_r <= start_load_x;
                    if (!ew_mode) begin
                        rd_base  <= b_ptr;
                        rd_total <= {10'd0, outc};      // one 32-bit bias per channel
                        rd_go    <= 1'b1;
                        state    <= S_BIAS;
                    end else if (start_load_x) begin    // STORE operand first
                        rd_base  <= x_ptr;
                        rd_total <= x_beats;
                        rd_go    <= 1'b1;
                        state    <= S_XLOAD;
                    end else begin
                        rd_base  <= w_ptr;              // STREAM operand, if any
                        rd_total <= w_beats;
                        rd_go    <= ew_stream;
                        e_start  <= 1'b1;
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
                // The last beat is still being unpacked when the reader stops,
                // so wait for the serialiser (and the write pipeline) to empty.
                S_XLOAD: if (rd_idle && !bs_valid && !xw_en) begin
                    rd_base  <= w_ptr;
                    rd_total <= w_beats;
                    if (ew_mode) begin
                        rd_go   <= ew_stream;
                        e_start <= 1'b1;
                        state   <= S_EW;
                    end else begin
                        rd_go <= 1'b1;
                        state <= S_WSTREAM;
                    end
                end
                // element-wise: all elements issued and the stream fully used
                S_EW: if (!e_active && !e_start && rd_idle && !bs_valid) begin
                    drain <= 5'd24;
                    state <= S_WFIN;
                end
                S_WSTREAM: if (rd_idle && !bs_valid) begin
                    drain <= 5'd24;
                    state <= S_WFIN;
                end
                S_WFIN: begin
                    // every row has been captured and requantised once nothing
                    // is pending and the pipelines have had time to drain
                    if (fin_pending || ser_active || ser_wait != 2'd0 ||
                        p0_v || p1_v || p2_v || p3_v || p4_v || p5_v || p6_cap ||
                        ew_busy) begin
                        drain <= 5'd24;
                    end else if (drain != 5'd0) begin
                        drain <= drain - 5'd1;
                    end else if (op_mode == OP_ROWSUM || sm_mode || f_keep_y) begin
                        state <= S_DONE;                // nothing to write back
                    end else begin
                        yw_go <= 1'b1;
                        state <= S_YWRITE;
                    end
                end
                S_YWRITE: if (yw_done) state <= S_DONE;
                S_DONE: begin
                    done  <= 1'b1;
                    state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
