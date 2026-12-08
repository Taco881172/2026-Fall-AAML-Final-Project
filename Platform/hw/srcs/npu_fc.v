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
//   3. WSTREAM read w[outc][accum] once, four weight bytes per cycle. All
//              are multiplied with the matching x bytes of all tokens at the
//              same time (125 MAC lanes; one DSP48 does one weight for two
//              lanes, see npu_mac_pair; the device has 240 DSP48E1, so the
//              last LUT_PAIRS pairs of lanes use multipliers in ordinary
//              logic, npu_mac_pair_lut).
//      at the end of each weight row the 125 sums are copied out and
//      requantised one per cycle (bias, offset correction, fixed-point
//      multiply, rounding shift, clamp) into the Y store, while the next
//      row is already accumulating.
//   4. YWRITE  write y back to memory, one AXI burst sequence per token row.
//
// X store: 125 block RAMs (one per token) x 512 words of four bytes, read
// four columns at a time and loaded a word per cycle.
// Both offsets are folded out of the lanes, which multiply plain bytes:
//   sum (w+woff)*(x+off) = sum w*x + woff * sum x + off * sum (w+woff)
// (sum x is kept per token when the X store is written, the sums of w per
// weight row.)
// The read side asks for the next bus burst while the previous one is still
// arriving (CFG RD_MODE), so a row of weights is not held up between bursts.
//
// All pointers must be 4-byte aligned, accum and outc multiples of 4.
//
// The same engine does BATCH_MATMUL, where the "weights" are activations too:
//   - W_OFF is a weight offset (applied outside the lanes, see above);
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
//   STORE   a full tensor loaded first, into the Y store: the pass reads it
//           there and writes its result over it
//   ROW     one value per row,    written by the CPU into rowvec
//   COL     one value per column, written by the CPU into colvec
// tab1/tab2 (256 x 32 bit) hold the per-operand fixed-point scaling of
// ADD/SUB/SQDIFF, computed by the CPU with the TFLM routine. Like the other
// small memories they are written by the CPU word by word (VEC) or read by
// the NPU from memory in one burst (a start with start_vload).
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
// When exp() is 0 for every element below the row maximum (the model's
// softmax: its input scale is so large that diff_min is 0), steps 2 and 3
// collapse: step 1 also counts the elements equal to the maximum (rowcnt),
// and OP_SMDEG writes a whole word per cycle into the X store, P[count] where
// a score equals the maximum and -128 elsewhere, with P[] and the row sums
// from rmult (filled by the CPU, see npu_attn.h).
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
// FC output into the X store (FLAGS.to_x, FLAGS.xblk; CFG X_BASE): the
// output of a layer is the x of the next one. With to_x a block's results
// are not written to the Y store or memory but into the X store, token t's
// lane, at byte xblk*512 + oc. X_BASE (words) is where the block's own x is
// loaded and read, so x can sit in the part of the store the last block
// will fill. That last block keeps its result in the Y store
// (FLAGS.keep_y), and OP_YTOX then copies rows x outc bytes from the Y
// store to byte xblk*512 of every lane, a word per cycle. The next layer
// starts without loading x. (Neither path keeps the X store row sums that
// a non-zero W_OFF needs.) OP_LNTAIL with to_x (rev 7) writes y the same way,
// byte xblk*512 + column of row r's lane, and also writes it back as usual:
// the layers that read the LayerNorm output skip loading their x.
//
// FLAGS.x_bcast (FC, rev 8): x is a single row of accum bytes, written into
// every lane as it arrives, for a layer whose input rows are all the same
// (the attention output of a layer whose attention is uniform); with res_add
// that layer and its residual ADD run in one pass for all rows.
//
// Residual ADD in the FC epilogue (FLAGS.res_add, rev 6). OP_YLOAD first
// loads the residual, rows x outc bytes, into the Y store; the FC then sends
// each result y through tab1 and the matching residual byte through tab2 and
// requantises their sum with u_rq4 (L4 registers, idle in FC mode). The sum z
// overwrites the residual, the store is written back as usual and rsum[t]
// collects every z row (for the MEAN that follows).
//
// OP_MEAN (rev 6): out[r] = (number of thresholds <= rsum[r]) - 128, the 255
// thresholds in tab3, eight binary-search steps per row; the bytes go to the
// unused row 127 of the Y store and are written back as ceil(rows / 4) words.
// rsum is left as it was.
//
// FLAGS.wb_overlap (element-wise, rev 6): the write-back starts with the pass
// and writes row r as soon as its last element is in the Y store, sharing
// the store's read port with the pipeline (which reads a STORE operand word
// once per four columns).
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

// Four bytes per word, written whole or byte by byte. `en` selects the
// lane, `we` (shared by all lanes) the bytes.
module npu_xram (
    input             clk,
    input             en,
    input      [3:0]  we,
    input      [8:0]  waddr,
    input      [31:0] wdata,
    input      [8:0]  raddr,
    output reg [31:0] rdata
);
    (* ram_style = "block" *) reg [31:0] mem [0:511];
    always @(posedge clk) begin
        if (en) begin
            if (we[0]) mem[waddr][7:0]   <= wdata[7:0];
            if (we[1]) mem[waddr][15:8]  <= wdata[15:8];
            if (we[2]) mem[waddr][23:16] <= wdata[23:16];
            if (we[3]) mem[waddr][31:24] <= wdata[31:24];
        end
        rdata <= mem[raddr];
    end
endmodule

// Multiply-accumulate for two lanes (lo, hi), four weights per cycle, on four
// DSP48E1. One multiplier does one weight for both lanes:
//     (hi * 2^17 + lo') * w  =  (hi * w) * 2^17 + (lo' * w)
// and the post-adder of the second DSP of a couple adds two such products
// (weights 0+1 and 2+3). lo' = lo + 128 is lane lo's byte as an unsigned
// number (the caller takes 128 * sum(w) off again): hi * 2^17 + lo' then
// always fits the 25-bit multiplier input, and with |w| <= 128 the sum of two
// lo' * w is within +-65280, a signed 17-bit number. So the low 17 bits of
// the couple's sum are lane lo's part, and the upper bits are lane hi's part
// minus one when the low part is negative (its sign bit borrows); adding that
// bit back gives it exactly.
// The sums over the row are kept in ordinary registers (the DSP post-adder
// cannot keep two of them apart).
module npu_mac_pair (
    input                    clk,
    input             [31:0] xlo,     // lane lo: the x bytes for weights 0..3
    input             [31:0] xhi,     // lane hi
    input      signed [7:0]  w0,      // weights (0 = unused)
    input      signed [7:0]  w1,
    input      signed [7:0]  w2,
    input      signed [7:0]  w3,
    input                    v,       // x/w valid
    input                    first,   // first element of a row: restart the sums
    output     signed [27:0] acc_lo,  // sum of w * (lo + 128)
    output     signed [27:0] acc_hi   // sum of w * hi
);
    // |sum| <= 2048 * 255 * 128 < 2^26: 28 bits hold it
    (* use_dsp = "no" *) reg signed [27:0] a_lo, a_hi;
    assign acc_lo = a_lo;
    assign acc_hi = a_hi;
    reg signed [24:0] ad0, ad1, ad2, ad3;
    reg signed [7:0]  b0, b1, b2, b3;
    (* use_dsp = "yes" *) reg signed [32:0] m0, m1, m2, m3;
    (* use_dsp = "yes" *) reg signed [33:0] q01, q23;
    (* use_dsp = "no" *)  reg signed [18:0] s_lo, s_hi;
    // Every pair keeps its own copy of the control bits: they enable 56
    // accumulator bits right next to them. (Merged into one register for all
    // pairs they would have to reach across the whole array in one cycle.)
    (* dont_touch = "true" *) reg v1, v2, v3, v4, f1, f2, f3, f4;
    wire signed [16:0] l01 = q01[16:0];
    wire signed [16:0] l23 = q23[16:0];
    wire signed [16:0] h01 = q01[33:17];
    wire signed [16:0] h23 = q23[33:17];
    always @(posedge clk) begin
        ad0 <= {xhi[7:0],   9'd0, ~xlo[7],  xlo[6:0]};
        ad1 <= {xhi[15:8],  9'd0, ~xlo[15], xlo[14:8]};
        ad2 <= {xhi[23:16], 9'd0, ~xlo[23], xlo[22:16]};
        ad3 <= {xhi[31:24], 9'd0, ~xlo[31], xlo[30:24]};
        b0  <= w0;  b1 <= w1;  b2 <= w2;  b3 <= w3;
        m0  <= ad0 * b0;  m1 <= ad1 * b1;  m2 <= ad2 * b2;  m3 <= ad3 * b3;
        q01 <= m0 + m1;
        q23 <= m2 + m3;
        s_lo <= l01 + l23;
        s_hi <= h01 + h23 + $signed({18'd0, q01[16]}) + $signed({18'd0, q23[16]});
        v1 <= v;   v2 <= v1;  v3 <= v2;  v4 <= v3;
        f1 <= first;  f2 <= f1;  f3 <= f2;  f4 <= f3;
        if (v4) begin
            a_lo <= f4 ? {{9{s_lo[18]}}, s_lo} : a_lo + {{9{s_lo[18]}}, s_lo};
            a_hi <= f4 ? {{9{s_hi[18]}}, s_hi} : a_hi + {{9{s_hi[18]}}, s_hi};
        end
    end
endmodule

// Two lanes without DSP48E1 (there are not enough of them for every pair):
// eight small multipliers in ordinary logic, same timing. Here both lanes
// are plain: acc_lo = sum of w * lo.
module npu_mac_pair_lut (
    input                    clk,
    input             [31:0] xlo,
    input             [31:0] xhi,
    input      signed [7:0]  w0,
    input      signed [7:0]  w1,
    input      signed [7:0]  w2,
    input      signed [7:0]  w3,
    input                    v,
    input                    first,
    output     signed [27:0] acc_lo,
    output     signed [27:0] acc_hi
);
    (* use_dsp = "no" *) reg signed [27:0] a_lo, a_hi;
    assign acc_lo = a_lo;
    assign acc_hi = a_hi;
    reg signed [7:0]  xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
    reg signed [7:0]  b0, b1, b2, b3;
    (* use_dsp = "no" *) reg signed [15:0] ml0, ml1, ml2, ml3, mh0, mh1, mh2, mh3;
    (* use_dsp = "no" *) reg signed [16:0] ql01, ql23, qh01, qh23;
    (* use_dsp = "no" *) reg signed [17:0] s_lo, s_hi;
    (* dont_touch = "true" *) reg v1, v2, v3, v4, f1, f2, f3, f4;
    always @(posedge clk) begin
        xl0 <= xlo[7:0];  xl1 <= xlo[15:8];  xl2 <= xlo[23:16];  xl3 <= xlo[31:24];
        xh0 <= xhi[7:0];  xh1 <= xhi[15:8];  xh2 <= xhi[23:16];  xh3 <= xhi[31:24];
        b0  <= w0;  b1 <= w1;  b2 <= w2;  b3 <= w3;
        ml0 <= xl0 * b0;  ml1 <= xl1 * b1;  ml2 <= xl2 * b2;  ml3 <= xl3 * b3;
        mh0 <= xh0 * b0;  mh1 <= xh1 * b1;  mh2 <= xh2 * b2;  mh3 <= xh3 * b3;
        ql01 <= ml0 + ml1;  ql23 <= ml2 + ml3;
        qh01 <= mh0 + mh1;  qh23 <= mh2 + mh3;
        s_lo <= ql01 + ql23;
        s_hi <= qh01 + qh23;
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

module npu_fc #(
    parameter LUT_PAIRS = 8              // MAC pairs without DSP48E1
) (
    input             clk,
    input             rst_n,

    // configuration registers (written one per custom instruction)
    input             cfg_we,
    input      [5:0]  cfg_idx,
    input      [31:0] cfg_data,
    // small memories written by the CPU: 0 rowvec, 1 colvec, 2 tab1, 3 tab2,
    // 4 rmult, 5 rshift, 6 postlut, 7 rowvec2, 8 colw, 9 tab3
    // (or filled from memory by a start with start_vload, see below)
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
    // start_vload = 1: instead of a block, read vl_cnt words at vl_ptr into
    // the small memory vl_sel, from its index 0
    input             start_vload,
    input      [3:0]  vl_sel,
    input      [10:0] vl_cnt,
    input      [31:0] vl_ptr,
    output            busy,
    output reg        done,

    // AXI read
    output reg [31:0] m_araddr,
    output reg [7:0]  m_arlen,
    output reg        m_arvalid,
    input             m_arready,
    input      [31:0] m_rdata,
    input             m_rvalid,
    input             m_rlast,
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
               OP_SMOUT = 4'd7, OP_LNTAIL = 4'd8, OP_YTOX = 4'd9,
               OP_YLOAD = 4'd10, OP_SMDEG = 4'd11, OP_MEAN = 4'd12;
    // LayerNorm tail: three registers for each of its first four stages
    //   +0 multiplier   +1 {act_max, act_min, out_off[8:0], rshift[4:0]}
    //   +2 {offset of the second operand [8:0], of the first [8:0]}
    localparam CFG_L1 = 6'd24, CFG_L2 = 6'd27, CFG_L3 = 6'd30, CFG_L4 = 6'd33;
    // RD_MODE bit 0: ask for the next read burst while the previous one is
    // still arriving (two outstanding bursts). 0 after reset.
    localparam CFG_RD_MODE = 6'd36;
    // X_BASE: word offset of x in the X store (FC mode; 0 after reset)
    localparam CFG_X_BASE = 6'd37;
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
    reg [9:0]  flags;                // {x_bcast, res_add, wb_overlap, xblk[1:0], to_x, flat,
                                     //  keep y in the store, track row max, postlut}
    wire       f_postlut  = flags[0];
    wire       f_maxtrack = flags[1];
    wire       f_keep_y   = flags[2];
    wire       f_flat     = flags[3] && (op_mode == OP_FC);
    wire       f_tox      = flags[4] && (op_mode == OP_FC);
    // LayerNorm tail with to_x (rev 7): y also into the X store, as the x of
    // the FULLY_CONNECTED layers that read it, and still written back
    wire       f_lnx      = flags[4] && (op_mode == OP_LNTAIL);
    wire [1:0] f_xblk     = flags[6:5];
    // element-wise: write each output row back as soon as it is complete
    wire       f_wbov     = flags[7];
    // FC: residual ADD in the epilogue, z = rq4(tab1[y] + tab2[res]), with the
    // residual already in the Y store (OP_YLOAD) and z written over it
    wire       f_resadd   = flags[8] && (op_mode == OP_FC);
    // FC (rev 8): x is one row, loaded into every lane at once (X_BEATS =
    // accum / 4): all `rows` outputs are that row's, as for a tensor whose
    // rows are all the same
    wire       f_bcast    = flags[9] && (op_mode == OP_FC);
    reg  [8:0] x_base;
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
    reg        rd_two;               // two outstanding read bursts allowed

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)                                x_base <= 9'd0;
        else if (cfg_we && cfg_idx == CFG_X_BASE)  x_base <= cfg_data[8:0];
    end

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
                CFG_FLAGS:    flags    <= cfg_data[9:0];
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
                CFG_RD_MODE:   rd_two  <= cfg_data[0];
                default: ;
            endcase
        end
    end

    // ------------------------------------------------------------------
    // main sequencer
    // ------------------------------------------------------------------
    localparam S_IDLE = 4'd0, S_BIAS = 4'd1, S_XLOAD = 4'd2, S_WSTREAM = 4'd3,
               S_WFIN = 4'd4, S_YWRITE = 4'd5, S_DONE = 4'd6, S_EW = 4'd7,
               S_VLOAD = 4'd8, S_YTOX = 4'd9, S_MEAN = 4'd10;
    reg [3:0] state;
    reg       load_x_r;
    assign busy = (state != S_IDLE);

    // ------------------------------------------------------------------
    // AXI reader: `rd_total` beats starting at `rd_base`, split into bursts of
    // at most 256 beats that do not cross a 4 KB boundary. With RD_MODE.0 the
    // next burst is requested while the previous one is still arriving, so
    // the slave's latency is not paid between bursts.
    // ------------------------------------------------------------------
    localparam R_IDLE = 2'd0, R_CALC = 2'd1, R_AR = 2'd2;
    reg  [1:0]  r_state;
    reg  [31:0] r_addr;
    reg  [19:0] r_left;       // beats still to request
    reg  [8:0]  r_beats;      // beats in the burst being requested (1..256)
    reg  [1:0]  r_out;        // bursts requested and not completely received
    reg         rd_go;        // one-cycle request from the sequencer
    reg  [31:0] rd_base;
    reg  [19:0] rd_total;

    wire [10:0] r_to_4k   = 11'd1024 - {1'b0, r_addr[11:2]};
    wire [10:0] r_cap     = (r_to_4k > 11'd256) ? 11'd256 : r_to_4k;
    wire [8:0]  r_beats_n = (r_left < {9'd0, r_cap}) ? r_left[8:0] : r_cap[8:0];

    // Read FIFO between the bus and the consumer.
    (* ram_style = "distributed" *) reg [31:0] rf_mem [0:63];
    reg  [5:0]  rf_wr, rf_rd;
    reg  [6:0]  rf_cnt;                               // 0..64
    wire        rf_valid = (rf_cnt != 7'd0);
    wire [31:0] rf_data  = rf_mem[rf_rd];
    assign m_rready = (r_out != 2'd0) && !rf_cnt[6];
    wire axi_fire   = m_rready && m_rvalid;           // bus -> FIFO
    wire ar_fire    = m_arvalid && m_arready;
    wire last_fire  = axi_fire && m_rlast;
    wire beat_ready;                                  // consumer can take a beat
    wire beat_fire  = rf_valid && beat_ready;         // FIFO -> consumer
    // nothing requested, nothing on the way, nothing buffered
    wire rd_idle    = (r_state == R_IDLE) && !rd_go && (r_out == 2'd0) && !rf_valid;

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
            r_out     <= 2'd0;
            m_arvalid <= 1'b0;
        end else begin
            r_out <= r_out + {1'b0, ar_fire} - {1'b0, last_fire};
            case (r_state)
                R_IDLE: if (rd_go) begin
                    r_addr  <= rd_base;
                    r_left  <= rd_total;
                    r_state <= R_CALC;
                end
                R_CALC: if (r_out == 2'd0 || (rd_two && r_out == 2'd1)) begin
                    r_beats   <= r_beats_n;
                    m_araddr  <= r_addr;
                    m_arlen   <= r_beats_n[7:0] - 8'd1;
                    m_arvalid <= 1'b1;
                    r_state   <= R_AR;
                end
                R_AR: if (m_arready) begin
                    m_arvalid <= 1'b0;
                    r_addr    <= r_addr + {21'd0, r_beats, 2'b00};
                    r_left    <= r_left - {11'd0, r_beats};
                    r_state   <= (r_left == {11'd0, r_beats}) ? R_IDLE : R_CALC;
                end
                default: r_state <= R_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------------
    // byte serialiser: bus beats (four bytes) in, up to four bytes per cycle
    // out. Up to eight bytes are held, the next byte in hold[7:0]; a new beat
    // is accepted whenever at most four will be left.
    // ------------------------------------------------------------------
    reg  [63:0] hold;                 // bytes beyond bcnt are zero
    reg  [3:0]  bcnt;                 // bytes in `hold`
    wire        bs_valid  = (bcnt != 4'd0);
    wire [7:0]  bs_data   = hold[7:0];
    wire [2:0]  bs_n;                 // bytes the active consumer takes (0..4)
    wire        ser_phase = (state == S_XLOAD) || (state == S_WSTREAM) ||
                            (state == S_EW);
    wire [3:0]  bcnt_after = bcnt - {1'b0, bs_n};
    wire [63:0] hold_after = (bs_n == 3'd0) ? hold
                           : (bs_n == 3'd1) ? {8'd0,  hold[63:8]}
                           : (bs_n == 3'd2) ? {16'd0, hold[63:16]}
                           : (bs_n == 3'd3) ? {24'd0, hold[63:24]}
                           :                  {32'd0, hold[63:32]};
    wire [63:0] beat_placed = (bcnt_after == 4'd0) ? {32'd0, rf_data}
                            : (bcnt_after == 4'd1) ? {24'd0, rf_data, 8'd0}
                            : (bcnt_after == 4'd2) ? {16'd0, rf_data, 16'd0}
                            : (bcnt_after == 4'd3) ? {8'd0, rf_data, 24'd0}
                            :                        {rf_data, 32'd0};
    assign beat_ready = (state == S_BIAS || state == S_VLOAD) ? 1'b1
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
    // A whole word (four bytes) per cycle, except: the leading bytes that are
    // dropped, the last word of a row whose length is not a multiple of four,
    // and whatever follows the last row (padding up to a whole bus word).
    // Every row starts a new word in its lane.
    reg  [1:0]       xskip_cnt;          // leading bytes still to drop
    reg  [10:0]      xd;                 // column being written (multiple of 4)
    reg  [11:0]      x_rem;              // bytes left in the row
    reg  [7:0]       xr;                 // rows stored so far
    reg  [LANES-1:0] xt_onehot;          // token being written
    wire             x_skipb  = (xskip_cnt != 2'd0);
    wire             x_all    = (xr == rows);
    wire             x_single = x_skipb || x_all;
    wire             x_last   = (x_rem <= 12'd4);
    wire [2:0]       x_n      = x_single ? 3'd1 : x_last ? x_rem[2:0] : 3'd4;
    wire             x_take   = (state == S_XLOAD) && (bcnt >= {1'b0, x_n});
    wire             x_store  = x_take && !x_single;
    reg              xw_en;              // a word or byte is being stored
    reg  [3:0]       xw_we;
    reg  [LANES-1:0] xw_lane;            // X store lane written (none: all 0)
    reg              yl_we;              // the word goes to the Y store instead
    reg  [6:0]       xw_t;
    (* max_fanout = 32 *) reg [8:0]  xw_addr;
    (* max_fanout = 32 *) reg [31:0] xw_data;
    wire             ew_mode_x = (op_mode != OP_FC);   // (ew_mode, declared below)

    // OP_YTOX: a Y store word read in cycle k (cp_v) is in yq* in k+1 (cp1_v)
    // and, as it goes to the X store (OP_SMDEG: made into probabilities), in
    // cp2_word in k+2 (cp2_v). The extra stage keeps the X store's write
    // data from waiting on the store's read and the comparisons: cp2_v
    // selects the data of every copy of xw_data (max_fanout: replicated).
    reg              cp_v, cp1_v;
    (* max_fanout = 24 *) reg cp2_v;
    reg  [6:0]       cp_t, cp1_t, cp2_t;
    reg  [6:0]       cp_w, cp1_w, cp2_w;
    reg  [31:0]      cp2_word;
    reg              cp_end;             // every word issued
    wire             q8x = q8_v && (f_tox || f_lnx);  // result into the X store
    always @(posedge clk) begin
        // FC: the x stream goes to the X store. Element-wise: the STORE
        // operand goes to the Y store, where the pass reads it and writes its
        // result over it. SMOUT writes the requantisation output (the
        // softmax result) to the X store, byte by byte; FC with to_x does
        // the same with its result. OP_YTOX copies Y store words.
        xw_en     <= sm_out ? q8_v : (q8x || x_store || cp2_v);
        xw_lane   <= sm_out ? (q8_v ? ({{(LANES-1){1'b0}}, 1'b1} << q8_t) : {LANES{1'b0}})
                   : q8x   ? ({{(LANES-1){1'b0}}, 1'b1} << q8_t)
                   : cp2_v ? ({{(LANES-1){1'b0}}, 1'b1} << cp2_t)
                   : (x_store && !ew_mode_x) ? (f_bcast ? {LANES{1'b1}} : xt_onehot)
                   : {LANES{1'b0}};
        yl_we     <= x_store && ew_mode_x && !sm_out;
        xw_t      <= xr[6:0];
        xw_addr   <= sm_out ? {2'b00, q8_oc[8:2]}
                   : q8x   ? {f_xblk, q8_oc[8:2]}
                   : cp2_v ? {f_xblk, cp2_w}
                   : ew_mode_x ? xd[10:2] : xd[10:2] + x_base;
        xw_data   <= (sm_out || q8x) ? {4{q8_y}}
                   : cp2_v ? cp2_word : hold[31:0];
        xw_we     <= (sm_out || q8x) ? (4'b0001 << q8_oc[1:0]) : 4'b1111;
        if (state != S_XLOAD)        xskip_cnt <= x_skip;
        else if (x_take && x_skipb)  xskip_cnt <= xskip_cnt - 2'd1;
        if (state != S_XLOAD) begin
            xd        <= 11'd0;
            x_rem     <= accum;
            xr        <= 8'd0;
            xt_onehot <= {{(LANES-1){1'b0}}, 1'b1};
        end else if (x_store) begin
            if (x_last) begin
                xd        <= 11'd0;
                x_rem     <= accum;
                xr        <= xr + 8'd1;
                xt_onehot <= {xt_onehot[LANES-2:0], 1'b0};
            end else begin
                xd    <= xd + 11'd4;
                x_rem <= x_rem - 12'd4;
            end
        end
    end

    // Sum of every row stored in the X store (the weight offset is applied
    // outside the lanes: sum (w + w_off) * x = sum w * x + w_off * sum x).
    // Rows written by SMOUT are summed further down (rw_acc).
    wire signed [9:0] x_b0 = {{2{hold[7]}},  hold[7:0]};
    wire signed [9:0] x_b1 = (x_n >= 3'd2) ? {{2{hold[15]}}, hold[15:8]}  : 10'sd0;
    wire signed [9:0] x_b2 = (x_n >= 3'd3) ? {{2{hold[23]}}, hold[23:16]} : 10'sd0;
    wire signed [9:0] x_b3 = (x_n >= 3'd4) ? {{2{hold[31]}}, hold[31:24]} : 10'sd0;
    reg               xs_v, xs_first, xs_last;
    reg  [6:0]        xs_t;
    reg  signed [9:0] xs_part;
    reg  signed [18:0] xs_acc;
    wire signed [18:0] xs_next = (xs_first ? 19'sd0 : xs_acc) + {{9{xs_part[9]}}, xs_part};
    always @(posedge clk) begin
        xs_v     <= x_store && !ew_mode_x;
        xs_first <= (xd == 11'd0);
        xs_last  <= x_last;
        xs_t     <= xr[6:0];
        xs_part  <= (x_b0 + x_b1) + (x_b2 + x_b3);
        if (xs_v) xs_acc <= xs_next;
    end

    // ------------------------------------------------------------------
    // weight stream -> MAC lanes
    // ------------------------------------------------------------------
    reg  [10:0] wd;                       // column of the next weight byte (multiple of 4)
    reg  [11:0] w_rem;                    // weight bytes left in the row
    wire        w_last = (w_rem <= 12'd4);                  // this take ends the row
    wire [2:0]  w_n    = w_last ? w_rem[2:0] : 3'd4;
    // Rows whose sums wait for the requantisation: 0, 1 or (for a moment) 2.
    // The last bytes of a row may only be taken when the sums of the row
    // before will have left the shadow registers by the time these arrive.
    reg  [1:0]  fin_cnt;
    reg         ser_near_end;             // at most four tokens left to serialise
    wire        fin_pending = (fin_cnt != 2'd0);
    wire        w_fin_ok = (fin_cnt == 2'd0) || (fin_cnt == 2'd1 && ser_near_end);
    wire        w_take = (state == S_WSTREAM) && (bcnt >= {1'b0, w_n}) &&
                         !(w_last && !w_fin_ok);
    // element-wise issue (declared here, defined further down)
    wire        ew_mode   = (op_mode != OP_FC);
    wire        ew_stream = !sm_mode &&
                            ((op_mode == OP_ROWSUM) || (sel_a == SEL_STREAM) ||
                             (sel_b == SEL_STREAM) || lntail);
    reg         e_active;
    wire        e_take = (state == S_EW) && e_active && (!ew_stream || bs_valid);
    assign bs_n = x_take ? x_n : w_take ? w_n : (e_take && ew_stream) ? 3'd1 : 3'd0;

    // p0: bytes taken; p1: X store output valid, weights offset;
    // p2..p5: the lanes (npu_mac_pair) work; p6_cap: their sums are final
    reg        p0_v, p0_first, p0_last;
    reg [2:0]  p0_n;
    reg [7:0]  p0_w0, p0_w1, p0_w2, p0_w3;
    (* max_fanout = 32 *) reg [8:0] p0_d;          // word of four columns
    reg        p1_v, p1_first, p1_last;
    // the weights for the lanes, 0 where the row has no byte
    (* max_fanout = 32 *) reg signed [7:0] p1_r0;
    (* max_fanout = 32 *) reg signed [7:0] p1_r1;
    (* max_fanout = 32 *) reg signed [7:0] p1_r2;
    (* max_fanout = 32 *) reg signed [7:0] p1_r3;
    reg [2:0]  p1_n;
    reg        p2_v, p2_first, p2_last;
    reg        p3_v, p3_first, p3_last;
    reg        p4_v, p4_first, p4_last;
    reg        p5_v, p5_first, p5_last;
    reg signed [10:0] p2_ws, p3_ws, p4_ws, p5_ws;  // sum of the four weights
    reg signed [12:0] p2_wo;              // W_OFF times the number of weights
    reg signed [10:0] p3_wr, p4_wr, p5_wr; // sum of the four weights, without W_OFF
    reg        p6_cap;                    // lane sums are final for one row
    reg signed [20:0] sum_w;              // sum of the weights of the row
    reg signed [20:0] sum_wo;             // sum of the weights + W_OFF
    wire signed [12:0] w_off_x = {{4{w_off[8]}}, w_off};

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
        p0_w0 <= hold[7:0];    p0_w1 <= hold[15:8];
        p0_w2 <= hold[23:16];  p0_w3 <= hold[31:24];
        p0_n  <= w_n;
        p0_d  <= wd[10:2] + x_base;  p0_first <= (wd == 11'd0);  p0_last <= w_last;
        p1_r0 <= p0_w0;
        p1_r1 <= (p0_n >= 3'd2) ? p0_w1 : 8'sd0;
        p1_r2 <= (p0_n >= 3'd3) ? p0_w2 : 8'sd0;
        p1_r3 <= (p0_n >= 3'd4) ? p0_w3 : 8'sd0;
        p1_n  <= p0_n;
        p1_first <= p0_first;  p1_last <= p0_last;
        p2_ws <= ({{3{p1_r0[7]}}, p1_r0} + {{3{p1_r1[7]}}, p1_r1}) +
                 ({{3{p1_r2[7]}}, p1_r2} + {{3{p1_r3[7]}}, p1_r3});
        p2_wo <= (p1_n == 3'd1) ? w_off_x
               : (p1_n == 3'd2) ? (w_off_x <<< 1)
               : (p1_n == 3'd3) ? (w_off_x <<< 1) + w_off_x
               :                  (w_off_x <<< 2);
        p2_first <= p1_first;  p2_last <= p1_last;
        p3_ws <= p2_ws + $signed(p2_wo[10:0]);       // weights + W_OFF (fits: 4 * 255)
        p3_first <= p2_first;  p3_last <= p2_last;
        p3_wr <= p2_ws;
        p4_ws <= p3_ws;   p4_first <= p3_first;  p4_last <= p3_last;  p4_wr <= p3_wr;
        p5_ws <= p4_ws;   p5_first <= p4_first;  p5_last <= p4_last;  p5_wr <= p4_wr;
        if (p5_v) begin
            sum_wo <= p5_first ? {{10{p5_ws[10]}}, p5_ws} : sum_wo + {{10{p5_ws[10]}}, p5_ws};
            sum_w  <= p5_first ? {{10{p5_wr[10]}}, p5_wr} : sum_w  + {{10{p5_wr[10]}}, p5_wr};
        end
        if (state != S_WSTREAM) begin
            wd    <= 11'd0;
            w_rem <= accum;
        end else if (w_take) begin
            wd    <= w_last ? 11'd0 : wd + 11'd4;
            w_rem <= w_last ? accum : w_rem - 12'd4;
        end
    end

    wire [31:0]        xq  [0:LANES];        // [LANES] is a dummy partner
    wire signed [27:0] acc [0:LANES];
    assign xq[LANES] = 32'd0;
    // The X store is read a word of four columns at a time.
    // The last LUT_PAIRS pairs are built without DSP48E1 (the device has 240).
    localparam PAIRS     = (LANES + 1) / 2;
    localparam DSP_LANES = 2 * (PAIRS - LUT_PAIRS);
    genvar gi;
    generate
        for (gi = 0; gi < LANES; gi = gi + 1) begin : lane
            npu_xram u_xram (
                .clk(clk), .en(xw_lane[gi]), .we(xw_we), .waddr(xw_addr),
                .wdata(xw_data), .raddr(p0_d), .rdata(xq[gi]));
        end
        for (gi = 0; gi < LANES; gi = gi + 2) begin : pair
            if (gi < DSP_LANES) begin : d
                npu_mac_pair u_mac (
                    .clk(clk), .xlo(xq[gi]), .xhi(xq[gi + 1]),
                    .w0(p1_r0), .w1(p1_r1), .w2(p1_r2), .w3(p1_r3),
                    .v(p1_v), .first(p1_first),
                    .acc_lo(acc[gi]), .acc_hi(acc[gi + 1]));
            end else begin : l
                npu_mac_pair_lut u_mac (
                    .clk(clk), .xlo(xq[gi]), .xhi(xq[gi + 1]),
                    .w0(p1_r0), .w1(p1_r1), .w2(p1_r2), .w3(p1_r3),
                    .v(p1_v), .first(p1_first),
                    .acc_lo(acc[gi]), .acc_hi(acc[gi + 1]));
            end
        end
    endgenerate

    // ------------------------------------------------------------------
    // per-row finish: copy the sums out, then requantise one per cycle.
    // The copies are read through a two-stage multiplexer (s1, s2), so a
    // token reaches the requantisation (q0) three cycles after it is selected.
    // ------------------------------------------------------------------
    wire signed [27:0] shadow_w [0:127];
    reg  [9:0]  oc_cnt;                  // row (output channel) being accumulated
    reg  [9:0]  cap_oc;
    reg signed [20:0] cap_sw;            // sum of the row's weights
    reg signed [20:0] cap_swo;           // ... with W_OFF added to each
    reg signed [31:0] cap_bias;
    reg         ser_active;
    reg  [7:0]  ser_t;                   // token being selected
    reg signed [29:0] off_prod;
    reg signed [31:0] lo_base;
    reg signed [31:0] row_const;         // bias + in_off * sum (w + w_off)
    reg signed [31:0] row_const_lo;      // the same - 128 * sum w (lane lo of a DSP pair)

    generate
        for (gi = 0; gi < 128; gi = gi + 1) begin : shd
            if (gi < LANES) begin : r
                reg signed [27:0] sh;
                always @(posedge clk) begin
                    if (p6_cap) sh <= acc[gi];
                end
                assign shadow_w[gi] = sh;
            end else begin : z
                assign shadow_w[gi] = 28'sd0;
            end
        end
    endgenerate

    reg signed [27:0] sg [0:15];         // stage 1: one of eight, sixteen times
    reg               s1_v, s2_v;
    reg  [6:0]        s1_t, s2_t;
    reg  [9:0]        s1_oc, s2_oc;
    reg               s2_lo;
    reg signed [27:0] s2_x;              // stage 2: the selected sum
    // row sums of the X store, and W_OFF times the selected one
    (* ram_style = "distributed" *) reg [18:0] sx_mem [0:127];
    reg  signed [18:0] sx1;
    (* use_dsp = "no" *) reg signed [27:0] wsx2;
    integer gk;
    always @(posedge clk) begin
        for (gk = 0; gk < 16; gk = gk + 1) begin
            sg[gk] <= shadow_w[gk * 8 + ser_t[2:0]];
        end
        s1_t  <= ser_t[6:0];
        s1_oc <= cap_oc;
        sx1   <= sx_mem[ser_t[6:0]];
        s2_x  <= sg[s1_t[6:3]];
        s2_t  <= s1_t;
        s2_oc <= s1_oc;
        s2_lo <= !s1_t[0] && ({1'b0, s1_t} < DSP_LANES);
        wsx2  <= sx1 * w_off;
    end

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
    reg [6:0]  rowcnt  [0:127];      // how many elements of the row equal it
    reg [31:0] rmult   [0:127];      // per-row softmax multiplier (reciprocal)
    reg [4:0]  rshiftm [0:127];      // per-row softmax shift
    reg [7:0]  yq0, yq1, yq2, yq3;   // Y store read data (also read by the softmax passes)

    // One write port for all of them: the CPU (VEC instruction) or, while a
    // load from memory runs, the read FIFO.
    reg  [3:0]  vl_sel_r;
    reg  [9:0]  vl_idx;
    wire        vl_fire = (state == S_VLOAD) && beat_fire;
    wire        vw_we   = vec_we || vl_fire;
    wire [3:0]  vw_sel  = vl_fire ? vl_sel_r : vec_sel;
    wire [9:0]  vw_idx  = vl_fire ? vl_idx   : vec_idx;
    wire [31:0] vw_data = vl_fire ? rf_data  : vec_data;
    always @(posedge clk) begin
        if (state == S_IDLE) begin
            vl_idx   <= 10'd0;
            vl_sel_r <= vl_sel;
        end else if (vl_fire) begin
            vl_idx <= vl_idx + 10'd1;
        end
    end

    always @(posedge clk) begin
        if (vw_we && vw_sel == 4'd0) rowvec[vw_idx[4:0]] <= vw_data;
        if (vw_we && vw_sel == 4'd1) colvec[vw_idx[6:0]] <= vw_data;
        if (vw_we && vw_sel == 4'd4) rmult[vw_idx[6:0]]  <= vw_data;
        if (vw_we && vw_sel == 4'd5) rshiftm[vw_idx[6:0]] <= vw_data[4:0];
        if (vw_we && vw_sel == 4'd6) postlut[vw_idx[5:0]] <= vw_data;
        if (vw_we && vw_sel == 4'd7) rowvec2[vw_idx[4:0]] <= vw_data;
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
    reg [7:0]  e1_rowb, e2_rowb, e1_colb, e2_colb;
    reg [7:0]  e3_a, e3_b;
    // softmax passes: Y store byte, row maximum, "last element of the row"
    reg [7:0]  e2_yb, e2_max;
    reg [31:0] e_ylat;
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
                           : (sel_a == SEL_STORE)  ? e2_yb
                           : (sel_a == SEL_ROW)    ? e2_rowb : e2_colb;
    wire [7:0]  sel_b_byte = (sel_b == SEL_STREAM) ? e2_s
                           : (sel_b == SEL_STORE)  ? e2_yb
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
        e0_r <= er;  e0_c <= ec;  e0_s <= bs_data;
        e0_rl <= e_row_last;

        e1_r <= e0_r;  e1_c <= e0_c;  e1_s <= e0_s;  e1_rl <= e0_rl;
        e1_rowb <= rowvec_w[8 * e0_r[1:0] +: 8];
        e1_colb <= colvec_w[8 * e0_c[1:0] +: 8];

        e2_r <= e1_r;  e2_c <= e1_c;  e2_s <= e1_s;
        e2_rowb <= e1_rowb;  e2_colb <= e1_colb;
        e2_rl <= e1_rl;
        // The Y store is read (at e0) only for the first column of a word;
        // the word is kept here for the other three, leaving the read port to
        // the write-back in between (FLAGS.wb_overlap).
        if (e1_v && e1_c[1:0] == 2'd0) e_ylat <= {yq3, yq2, yq1, yq0};
        e2_yb <= (e1_c[1:0] == 2'd0) ? yq0 : (e1_c[1:0] == 2'd1) ? e_ylat[15:8]
               : (e1_c[1:0] == 2'd2) ? e_ylat[23:16] : e_ylat[31:24];
        e2_max <= rowmax[e1_r];

        e3_r <= lntail ? t31_r : e2_r;
        e3_c <= lntail ? t31_c : e2_c;
        e3_rl <= e2_rl;
        // softmax: both tables are indexed by (row maximum - value), 0..255
        // LayerNorm tail: the operands of its last stage, the ADD
        e3_a <= sm_mode ? (e2_max - e2_yb) : lntail ? t31_a
              : f_resadd ? q8_y : sel_a_byte;
        e3_b <= sm_mode ? (e2_max - e2_yb) : lntail ? t31_d
              : f_resadd ? ra_res : sel_b_byte;

        if (vw_we && vw_sel == 4'd2) tab1[vw_idx[7:0]] <= vw_data;
        if (vw_we && vw_sel == 4'd3) tab2[vw_idx[7:0]] <= vw_data;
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
        if (vw_we && vw_sel == 4'd8) colw[vw_idx[8:0]] <= vw_data;
        if (vw_we && vw_sel == 4'd9) tab3[vw_idx[7:0]] <= vw_data;
        colw_q <= colw[e0_c];
        tab3_q <= tab3[lntail ? t21_m : mn_idx];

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
        .clk(clk), .x(f_resadd ? e5_add : t23_diff), .mult(l4_mult),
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
    // SMOUT: the same sum, of the row it writes into the X store.
    wire        rw_en = q8_v && ew_mode && (!sm_mode || sm_out);
    wire        rw_last = rw_en && (q8_oc == outc_m1[8:0]);
    wire        rw_wr = rw_last && !sm_out;
    always @(posedge clk) begin
        if (rw_en) rw_acc <= rw_next;
        if (xs_v && xs_last)          sx_mem[xs_t] <= xs_next;
        else if (rw_last && sm_out)   sx_mem[q8_t] <= {rw_next[17], rw_next};
        else if (cp1_v && smdeg)      sx_mem[cp1_t] <= dg_ent[26:8];
    end

    // ------------------------------------------------------------------
    // FC with FLAGS.res_add: the residual byte of (t, oc) is read from the Y
    // store at q7 (in yq at q8), both operands go through tab1 / tab2 (e3,
    // e4: ta_q, tb_q), their sum (e5_add) through u_rq4 with the L4
    // registers; z = t31_d is ready 11 cycles after q8 and written over the
    // residual. rsum[t] collects the sum of every z row (outputs leave the
    // pipeline channel by channel, so this is a read-modify-write).
    // ------------------------------------------------------------------
    wire [7:0]  ra_res = (q8_oc[1:0] == 2'd0) ? yq0 : (q8_oc[1:0] == 2'd1) ? yq1
                       : (q8_oc[1:0] == 2'd2) ? yq2 : yq3;
    reg  [10:0] ra_sr;
    wire        ra_we = ra_sr[10];
    wire [6:0]  ra_t;
    wire [8:0]  ra_oc;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) ra_sr <= 11'd0;
        else        ra_sr <= {ra_sr[9:0], q8_v && f_resadd};
    end
    npu_delay #(.W(16), .N(11)) u_dra (.clk(clk), .d({q8_t, q8_oc}), .q({ra_t, ra_oc}));

    // ------------------------------------------------------------------
    // OP_MEAN: out[r] = (number of thresholds <= rsum[r]) - 128, r < rows,
    // the 255 non-decreasing thresholds in tab3 (index 255 is never read).
    // Eight steps of a binary search per row. tab3 is read synchronously, so
    // a step takes two cycles (address, compare); two searches (contexts 0
    // and 1, each on its own row) take turns: every cycle tab3 is addressed
    // for context mn_a and context !mn_a compares the word it asked for the
    // cycle before. About 8 cycles per row. A context that is empty, or has
    // just finished a row, takes the next row in its compare slot (row sums
    // have one read port: one load per cycle). The bytes go to row 127 of
    // the Y store and are then written back as ceil(rows / 4) words at Y_PTR.
    // ------------------------------------------------------------------
    reg         mn_a;                 // context addressing tab3 this cycle
    reg  [1:0]  mn_busy;
    reg  [6:0]  mn_r;                 // next row to start
    reg  [6:0]  mn_row [0:1];
    reg  [7:0]  mn_pos [0:1];
    reg  [2:0]  mn_bit [0:1];
    reg signed [31:0] mn_sum [0:1];
    reg         mn_we;
    reg  [6:0]  mn_wr;
    reg  [7:0]  mn_byte;
    reg         mn_done;
    wire        mn_c    = !mn_a;      // context comparing this cycle
    wire [7:0]  mn_idx  = mn_pos[mn_a] + (8'd1 << mn_bit[mn_a]) - 8'd1;
    wire [7:0]  mn_cstep = 8'd1 << mn_bit[mn_c];
    wire        mn_le   = ($signed(tab3_q) <= mn_sum[mn_c]);
    wire [7:0]  mn_next = mn_pos[mn_c] + (mn_le ? mn_cstep : 8'd0);
    wire        mn_more = ({1'b0, mn_r} < rows);
    wire        mn_last = mn_busy[mn_c] && (mn_bit[mn_c] == 3'd0);
    wire        mn_load = mn_more && (!mn_busy[mn_c] || mn_last);
    wire [31:0] rsum_rd = rsum[(state == S_MEAN) ? mn_r : ra_t];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mn_a    <= 1'b0;
            mn_busy <= 2'b00;
            mn_we   <= 1'b0;
            mn_done <= 1'b0;
        end else begin
            mn_we   <= 1'b0;
            mn_done <= 1'b0;
            if (state != S_MEAN) begin
                mn_a    <= 1'b1;      // first cycle: context 0 compares (loads)
                mn_busy <= 2'b00;
                mn_r    <= 7'd0;
            end else begin
                mn_a <= mn_c;
                if (mn_busy[mn_c]) begin
                    mn_pos[mn_c] <= mn_next;
                    mn_bit[mn_c] <= mn_bit[mn_c] - 3'd1;
                end
                if (mn_last) begin
                    mn_we   <= 1'b1;
                    mn_wr   <= mn_row[mn_c];
                    mn_byte <= mn_next ^ 8'h80;
                    mn_busy[mn_c] <= 1'b0;
                end
                if (mn_load) begin
                    mn_sum[mn_c] <= rsum_rd;
                    mn_row[mn_c] <= mn_r;
                    mn_pos[mn_c] <= 8'd0;
                    mn_bit[mn_c] <= 3'd7;
                    mn_busy[mn_c] <= 1'b1;
                    mn_r <= mn_r + 7'd1;
                end
                // every row started and finished, its byte stored
                if (!mn_more && mn_busy == 2'b00 && !mn_we)
                    mn_done <= !mn_done;
            end
        end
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
        else if (ra_we)  rsum[ra_t] <= ((ra_oc == 9'd0) ? 32'd0 : rsum_rd) +
                                       {{24{t31_d[7]}}, t31_d};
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
            fin_cnt      <= 2'd0;
            ser_near_end <= 1'b0;
            ser_active   <= 1'b0;
            s1_v <= 1'b0; s2_v <= 1'b0;
            oc_cnt      <= 10'd0;
            q0_v <= 1'b0; q1_v <= 1'b0; q2_v <= 1'b0; q3_v <= 1'b0;
            q4_v <= 1'b0; q5_v <= 1'b0; q6_v <= 1'b0; q7_v <= 1'b0;
        end else begin
            // a row is "pending" from the moment its last byte is taken until
            // its last token has been selected from the copies
            fin_cnt <= fin_cnt + {1'b0, w_take && w_last}
                               - {1'b0, ser_active && (ser_t + 8'd1 == rows)};
            // next cycle: still selecting, at most six tokens left. The row
            // that follows may then finish: its sums are copied seven cycles
            // after its last bytes are taken, one cycle after the last of
            // these tokens has been selected.
            ser_near_end <= ser_active && (ser_t + 8'd1 != rows) &&
                            ({1'b0, ser_t} + 9'd7 >= {1'b0, rows});
            if (state == S_IDLE) oc_cnt <= 10'd0;

            if (p6_cap) begin
                cap_oc   <= oc_cnt;
                cap_sw   <= sum_w;
                cap_swo  <= sum_wo;
                cap_bias <= bias_q;                // bias of the row just finished
                oc_cnt   <= oc_cnt + 10'd1;
                ser_active <= 1'b1;                // token 0 is selected next cycle
                ser_t      <= 8'd0;
            end else if (ser_active) begin
                if (ser_t + 8'd1 == rows) ser_active <= 1'b0;
                ser_t <= ser_t + 8'd1;
            end
            s1_v <= ser_active;
            s2_v <= s1_v;

            q0_v <= ew_mode ? (e6_v && op_mode != OP_SMSUM) : s2_v;
            q8_v <= q7_v;

            q1_v <= q0_v; q2_v <= q1_v; q3_v <= q2_v; q4_v <= q3_v;
            q5_v <= q4_v; q6_v <= q5_v; q7_v <= q6_v;
        end
    end

    always @(posedge clk) begin
        // Row constant. bias_q follows oc_cnt, so it already shows the bias of
        // the row being accumulated when that row is captured (cap_bias).
        // The row constants settle in the two cycles after the copy; the
        // first token of the row needs them a cycle later, and they stay put
        // until the next row is copied.
        //   sum (w + w_off) * (x + in_off)
        //     = sum w * x  +  w_off * sum x  +  in_off * sum (w + w_off)
        bias_raddr   <= oc_cnt[8:0];
        off_prod     <= in_off * cap_swo;
        lo_base      <= cap_bias - {{4{cap_sw[20]}}, cap_sw, 7'd0};
        row_const    <= cap_bias + {{2{off_prod[29]}}, off_prod};
        row_const_lo <= lo_base  + {{2{off_prod[29]}}, off_prod};

        q0_x  <= ew_mode ? e6_x
               : ({{4{s2_x[27]}}, s2_x} + (s2_lo ? row_const_lo : row_const) +
                  {{4{wsx2[27]}}, wsx2});
        q0_t  <= ew_mode ? e6_r : s2_t;
        q0_oc <= ew_mode ? e6_c : s2_oc[8:0];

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
            if (q8_oc == 9'd0 || $signed(q8_y) > $signed(rowmax_q8)) begin
                rowmax[q8_t] <= q8_y;
                rowcnt[q8_t] <= 7'd1;
            end else if (q8_y == rowmax_q8) begin
                rowcnt[q8_t] <= rowcnt[q8_t] + 7'd1;
            end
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
    // SMOUT, to_x: the X store instead; res_add: z is written further on
    wire        y_we    = q8_v && !sm_out && !f_tox && !f_resadd;
    // One read port. The write-back's own reads (ya_v) come first; the
    // element-wise pipeline never asks for it in the same cycle (y_issue).
    wire [13:0] y_rd    = ya_v              ? y_raddr
                        : (state == S_EW)   ? {e0_r, e0_c[8:2]}
                        : (state == S_YTOX) ? {cp_t, cp_w}
                        : f_resadd          ? {q7_t, q7_oc[8:2]}
                        : y_raddr;
    // OP_YTOX address counter: token rows x outc/4 words
    always @(posedge clk) begin
        cp1_v <= cp_v;
        cp1_t <= cp_t;
        cp1_w <= cp_w;
        cp2_v <= cp1_v;
        cp2_t <= cp1_t;
        cp2_w <= cp1_w;
        cp2_word <= smdeg ? deg_word : {yq3, yq2, yq1, yq0};
        if (state != S_YTOX) begin
            cp_v   <= 1'b0;
            cp_t   <= 7'd0;
            cp_w   <= 7'd0;
            cp_end <= 1'b0;
        end else if (!cp_end) begin
            cp_v <= 1'b1;
            if (cp_v) begin
                if (cp_w == outc_m1[8:2]) begin
                    cp_w <= 7'd0;
                    cp_t <= cp_t + 7'd1;
                    if ({1'b0, cp_t} + 8'd1 == rows) begin
                        cp_v   <= 1'b0;
                        cp_end <= 1'b1;
                    end
                end else begin
                    cp_w <= cp_w + 7'd1;
                end
            end
        end
    end
    // OP_SMDEG (softmax whose exp() is 0 for every element below the row
    // maximum): p = P[count] where the element equals the row maximum, -128
    // elsewhere. rmult[count] = {sum of the P row [18:0], P[count] [7:0]},
    // computed by the CPU from the reference routines; count = rowcnt.
    wire        smdeg = (op_mode == OP_SMDEG);
    reg  [7:0]  dg_max;
    reg  [31:0] dg_ent;
    always @(posedge clk) begin
        dg_max <= rowmax[cp_t];
        dg_ent <= rmult[rowcnt[cp_t]];
    end
    wire [7:0]  dg_b0 = (yq0 == dg_max) ? dg_ent[7:0] : 8'h80;
    wire [7:0]  dg_b1 = (yq1 == dg_max) ? dg_ent[7:0] : 8'h80;
    wire [7:0]  dg_b2 = (yq2 == dg_max) ? dg_ent[7:0] : 8'h80;
    wire [7:0]  dg_b3 = (yq3 == dg_max) ? dg_ent[7:0] : 8'h80;
    wire [31:0] deg_word = {dg_b3, dg_b2, dg_b1, dg_b0};
    // Write port: the STORE / YLOAD operand (a word), the requantised result
    // (a byte; FC res_add: z, 11 cycles later), or a MEAN result (row 127 of
    // the store, which no job uses: rows <= 125).
    wire        y_wb    = y_we || ra_we || mn_we;
    wire [13:0] y_wa    = yl_we ? {xw_t, xw_addr[6:0]}
                        : ra_we ? {ra_t, ra_oc[8:2]}
                        : mn_we ? {7'd127, 2'b00, mn_wr[6:2]} : y_waddr;
    wire [1:0]  y_wl    = ra_we ? ra_oc[1:0] : mn_we ? mn_wr[1:0] : y_wlane;
    wire [7:0]  y_wd    = ra_we ? t31_d : mn_we ? mn_byte : q8_y;
    reg  [13:0] y_raddr;
    always @(posedge clk) begin
        if (state == S_IDLE)       flat_n <= 17'd0;
        else if (y_we && f_flat)   flat_n <= flat_n + 17'd1;
    end
    always @(posedge clk) begin
        if (yl_we || (y_wb && y_wl == 2'd0)) ymem0[y_wa] <= yl_we ? xw_data[7:0]   : y_wd;
        if (yl_we || (y_wb && y_wl == 2'd1)) ymem1[y_wa] <= yl_we ? xw_data[15:8]  : y_wd;
        if (yl_we || (y_wb && y_wl == 2'd2)) ymem2[y_wa] <= yl_we ? xw_data[23:16] : y_wd;
        if (yl_we || (y_wb && y_wl == 2'd3)) ymem3[y_wa] <= yl_we ? xw_data[31:24] : y_wd;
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
    reg         yw_fin;           // yw_done seen since the last yw_go
    // wb_overlap: the writer starts with the pass and takes row r once the
    // requantisation has stored its last element (rows_done > r).
    reg         ov_run;
    reg  [7:0]  rows_done;
    // the element-wise pipeline reads the Y store in the next cycle
    wire        e_uses_y  = sm_mode || (!lntail && (sel_a == SEL_STORE || sel_b == SEL_STORE));
    wire        e_rd_next = (state == S_EW) && e_take && e_uses_y && (ec[1:0] == 2'd0);
    wire        mean_wr   = (op_mode == OP_MEAN);
    wire [8:0]  mean_words = ({1'b0, rows} + 9'd3) >> 2;

    wire [10:0] y_to_4k   = 11'd1024 - {1'b0, y_addr[11:2]};
    wire [10:0] y_cap     = (y_to_4k > 11'd256) ? 11'd256 : y_to_4k;
    wire [8:0]  y_beats_n = (y_left < {4'd0, y_cap}) ? y_left[8:0] : y_cap[8:0];
    wire [2:0]  y_inflight = yf_cnt + {2'd0, ya_v} + {2'd0, yd_v};
    wire        y_issue   = (y_state == Y_SEND) && (y_iss != 9'd0) &&
                            (y_inflight < 3'd4) && !e_rd_next;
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
            yw_fin    <= 1'b0;
            ya_v      <= 1'b0;
            yd_v      <= 1'b0;
            yf_cnt    <= 3'd0;
            yf_rd     <= 2'd0;
            yf_wr     <= 2'd0;
        end else begin
            yw_done <= 1'b0;
            if (yw_go)        yw_fin <= 1'b0;
            else if (yw_done) yw_fin <= 1'b1;

            // read-ahead pipeline and FIFO (only active in Y_SEND)
            ya_v <= y_issue;
            yd_v <= ya_v;
            if (y_issue) begin
                y_raddr <= f_flat ? y_k : mean_wr ? {7'd127, y_k[6:0]}
                         : {y_row[6:0], y_k[6:0]};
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
                Y_ROW: if (!ov_run || rows_done > y_row) begin
                    y_addr  <= y_row_addr;
                    y_left  <= f_flat  ? flat_n[16:2]
                             : mean_wr ? {6'd0, mean_words}
                             : {7'd0, outc[9:2]};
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
                    end else if (f_flat || mean_wr || y_row + 8'd1 == rows) begin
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
    // write-back overlapped with an element-wise pass (FLAGS.wb_overlap)
    wire ov_en = f_wbov && !f_keep_y &&
                 (op_mode == OP_ADD || op_mode == OP_SUB || op_mode == OP_SQDIFF ||
                  op_mode == OP_MUL || lntail);
    // rows whose last element has been stored (element-wise passes)
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)       rows_done <= 8'd0;
        else if (state == S_IDLE || e_start) rows_done <= 8'd0;
        else if (q8_v && ew_mode && q8_oc == outc_m1[8:0])
                          rows_done <= rows_done + 8'd1;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state   <= S_IDLE;
            done    <= 1'b0;
            rd_go   <= 1'b0;
            yw_go   <= 1'b0;
            e_start <= 1'b0;
            ov_run  <= 1'b0;
        end else begin
            done    <= 1'b0;
            rd_go   <= 1'b0;
            yw_go   <= 1'b0;
            e_start <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    load_x_r <= start_load_x;
                    if (start_vload) begin              // fill a small memory
                        rd_base  <= vl_ptr;
                        rd_total <= {9'd0, vl_cnt};
                        rd_go    <= 1'b1;
                        state    <= S_VLOAD;
                    end else if (op_mode == OP_YTOX || op_mode == OP_SMDEG) begin
                        state    <= S_YTOX;             // Y store -> X store
                    end else if (op_mode == OP_MEAN) begin
                        state    <= S_MEAN;
                    end else if (!ew_mode) begin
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
                        yw_go    <= ov_en;
                        ov_run   <= ov_en;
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
                    if (op_mode == OP_YLOAD) begin      // only the Y store load
                        state   <= S_DONE;
                    end else if (ew_mode) begin
                        rd_go   <= ew_stream;
                        e_start <= 1'b1;
                        yw_go   <= ov_en;
                        ov_run  <= ov_en;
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
                    if (fin_pending || ser_active || s1_v || s2_v ||
                        p0_v || p1_v || p2_v || p3_v || p4_v || p5_v || p6_cap ||
                        ew_busy || (|ra_sr)) begin
                        drain <= 5'd24;
                    end else if (drain != 5'd0) begin
                        drain <= drain - 5'd1;
                    end else if (ov_run) begin
                        state <= S_YWRITE;              // already writing
                    end else if (op_mode == OP_ROWSUM || sm_mode || f_keep_y || f_tox) begin
                        state <= S_DONE;                // nothing to write back
                    end else begin
                        yw_go <= 1'b1;
                        state <= S_YWRITE;
                    end
                end
                S_YWRITE: if (yw_done || (yw_fin && !yw_go)) begin
                    ov_run <= 1'b0;
                    state  <= S_DONE;
                end
                S_MEAN: if (mn_done) begin
                    if (f_keep_y) begin
                        state <= S_DONE;
                    end else begin
                        yw_go <= 1'b1;
                        state <= S_YWRITE;
                    end
                end
                S_VLOAD:  if (rd_idle) state <= S_DONE;
                // the last word is written three cycles after it is issued
                S_YTOX:   if (cp_end && !cp_v && !cp1_v && !cp2_v && !xw_en) state <= S_DONE;
                S_DONE: begin
                    done  <= 1'b1;
                    state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
