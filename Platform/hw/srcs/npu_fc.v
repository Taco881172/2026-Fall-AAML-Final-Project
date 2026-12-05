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
//   3. WSTREAM read w[outc][accum] once, one weight byte per cycle. Every
//              byte is multiplied with the matching x byte of all tokens at
//              the same time (125 MAC lanes, one DSP each).
//      at the end of each weight row the 125 sums are copied out and
//      requantised one per cycle (bias, offset correction, fixed-point
//      multiply, rounding shift, clamp) into the Y store, while the next
//      row is already accumulating.
//   4. YWRITE  write y back to memory, one AXI burst sequence per token row.
//
// X store: 125 block RAMs (one per token) x 2048 bytes, read by column.
// The input offset is folded out of the lanes:
//   sum w*(x+off) = sum w*x + off * sum w      (sum w is tracked per row)
//
// All pointers must be 4-byte aligned, accum and outc multiples of 4.
//////////////////////////////////////////////////////////////////////////////////

module npu_xram (
    input            clk,
    input            we,
    input      [10:0] waddr,
    input      [7:0]  wdata,
    input      [10:0] raddr,
    output reg [7:0]  rdata
);
    (* ram_style = "block" *) reg [7:0] mem [0:2047];
    always @(posedge clk) begin
        if (we) mem[waddr] <= wdata;
        rdata <= mem[raddr];
    end
endmodule

// One multiply-accumulate lane; maps onto a single DSP48E1 (A, B, M, P regs).
module npu_mac_lane (
    input                    clk,
    input      signed [7:0]  x,
    input      signed [7:0]  w,
    input                    v,       // x/w valid
    input                    first,   // first element of a row: restart the sum
    output reg signed [31:0] acc
);
    (* use_dsp = "yes" *) reg signed [7:0]  a_r;
    (* use_dsp = "yes" *) reg signed [7:0]  b_r;
    (* use_dsp = "yes" *) reg signed [15:0] m_r;
    reg v1, v2, f1, f2;
    always @(posedge clk) begin
        a_r <= x;
        b_r <= w;
        v1  <= v;
        f1  <= first;
        m_r <= a_r * b_r;
        v2  <= v1;
        f2  <= f1;
        if (v2) acc <= f2 ? {{16{m_r[15]}}, m_r} : acc + {{16{m_r[15]}}, m_r};
    end
endmodule

module npu_fc (
    input             clk,
    input             rst_n,

    // configuration registers (written one per custom instruction)
    input             cfg_we,
    input      [3:0]  cfg_idx,
    input      [31:0] cfg_data,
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
    localparam CFG_X_PTR = 4'd0,  CFG_W_PTR = 4'd1,   CFG_B_PTR = 4'd2,
               CFG_Y_PTR = 4'd3,  CFG_ROWS = 4'd4,    CFG_ACCUM = 4'd5,
               CFG_OUTC = 4'd6,   CFG_YSTRIDE = 4'd7, CFG_IN_OFF = 4'd8,
               CFG_MULT = 4'd9,   CFG_RSHIFT = 4'd10, CFG_OUT_OFF = 4'd11,
               CFG_ACT_MIN = 4'd12, CFG_ACT_MAX = 4'd13,
               CFG_X_BEATS = 4'd14, CFG_W_BEATS = 4'd15;

    reg [31:0] x_ptr, w_ptr, b_ptr, y_ptr;
    reg [7:0]  rows;                 // 1..125
    reg [11:0] accum;                // bytes per weight row, multiple of 4, <= 2048
    reg [11:0] accum_m1;             // accum - 1, registered for the stream compare
    reg [9:0]  outc;                 // output channels in this block, multiple of 4, <= 512
    reg [31:0] y_stride;             // bytes between consecutive y rows
    reg signed [8:0]  in_off;
    reg [31:0] out_mult;             // 0 .. 2^31-1
    reg [4:0]  out_rshift;
    reg signed [8:0]  out_off;
    reg signed [7:0]  act_min, act_max;
    reg [19:0] x_beats, w_beats;     // rows*accum/4, outc*accum/4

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
                CFG_OUTC:    outc       <= cfg_data[9:0];
                CFG_YSTRIDE: y_stride   <= cfg_data;
                CFG_IN_OFF:  in_off     <= cfg_data[8:0];
                CFG_MULT:    out_mult   <= cfg_data;
                CFG_RSHIFT:  out_rshift <= cfg_data[4:0];
                CFG_OUT_OFF: out_off    <= cfg_data[8:0];
                CFG_ACT_MIN: act_min    <= cfg_data[7:0];
                CFG_ACT_MAX: act_max    <= cfg_data[7:0];
                CFG_X_BEATS: x_beats    <= cfg_data[19:0];
                CFG_W_BEATS: w_beats    <= cfg_data[19:0];
            endcase
        end
    end

    // ------------------------------------------------------------------
    // main sequencer
    // ------------------------------------------------------------------
    localparam S_IDLE = 3'd0, S_BIAS = 3'd1, S_XLOAD = 3'd2, S_WSTREAM = 3'd3,
               S_WFIN = 3'd4, S_YWRITE = 3'd5, S_DONE = 3'd6;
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
    reg         rd_done;      // one-cycle pulse: last beat delivered

    wire [10:0] r_to_4k   = 11'd1024 - {1'b0, r_addr[11:2]};
    wire [10:0] r_cap     = (r_to_4k > 11'd256) ? 11'd256 : r_to_4k;
    wire [8:0]  r_beats_n = (r_left < {9'd0, r_cap}) ? r_left[8:0] : r_cap[8:0];

    wire beat_ready;                                  // consumer can take a beat
    assign m_rready = (r_state == R_DATA) && beat_ready;
    wire beat_fire  = m_rready && m_rvalid;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_state   <= R_IDLE;
            m_arvalid <= 1'b0;
            rd_done   <= 1'b0;
        end else begin
            rd_done <= 1'b0;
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
                R_DATA: if (beat_fire) begin
                    r_cnt  <= r_cnt + 9'd1;
                    r_left <= r_left - 20'd1;
                    if (r_cnt + 9'd1 == r_beats) begin
                        r_addr <= r_addr + {21'd0, r_beats, 2'b00};
                        if (r_left == 20'd1) begin
                            rd_done <= 1'b1;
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
    // byte serialiser: one bus beat -> four bytes, one per cycle
    // ------------------------------------------------------------------
    reg  [31:0] hold;
    reg  [2:0]  bcnt;                 // bytes left in `hold`
    wire        bs_valid = (bcnt != 3'd0);
    wire [7:0]  bs_data  = hold[7:0];
    wire        bs_take;              // set by the active consumer
    wire        ser_phase = (state == S_XLOAD) || (state == S_WSTREAM);
    assign beat_ready = (state == S_BIAS) ? 1'b1
                      : ser_phase ? ((bcnt == 3'd0) || (bcnt == 3'd1 && bs_take))
                      : 1'b0;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bcnt <= 3'd0;
        end else if (!ser_phase) begin
            bcnt <= 3'd0;
        end else if (beat_fire) begin
            hold <= m_rdata;
            bcnt <= 3'd4;
        end else if (bs_take) begin
            hold <= {8'd0, hold[31:8]};
            bcnt <= bcnt - 3'd1;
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
        if (state == S_BIAS && beat_fire) bias_mem[bias_wi] <= m_rdata;
        bias_q <= bias_mem[bias_raddr];
    end
    always @(posedge clk) begin
        if (state == S_IDLE) bias_wi <= 9'd0;
        else if (state == S_BIAS && beat_fire) bias_wi <= bias_wi + 9'd1;
    end

    // ------------------------------------------------------------------
    // X store: load (row major stream -> one RAM per token)
    // ------------------------------------------------------------------
    wire             x_take = (state == S_XLOAD) && bs_valid;
    reg  [10:0]      xd;                 // column being written
    reg  [LANES-1:0] xt_onehot;          // token being written
    reg              xw_en;
    reg  [LANES-1:0] xw_onehot;
    (* max_fanout = 32 *) reg [10:0] xw_addr;
    (* max_fanout = 32 *) reg [7:0]  xw_data;

    always @(posedge clk) begin
        xw_en     <= x_take;
        xw_onehot <= xt_onehot;
        xw_addr   <= xd;
        xw_data   <= bs_data;
        if (state != S_XLOAD) begin
            xd        <= 11'd0;
            xt_onehot <= {{(LANES-1){1'b0}}, 1'b1};
        end else if (x_take) begin
            if ({1'b0, xd} == accum_m1) begin
                xd        <= 11'd0;
                xt_onehot <= {xt_onehot[LANES-2:0], 1'b0};
            end else begin
                xd <= xd + 11'd1;
            end
        end
    end

    // ------------------------------------------------------------------
    // weight stream -> MAC lanes
    // ------------------------------------------------------------------
    reg  [10:0] wd;                       // column of the next weight byte
    wire        w_last = ({1'b0, wd} == accum_m1);
    reg         fin_pending;              // a finished row is not requantised yet
    wire        w_take = (state == S_WSTREAM) && bs_valid && !(w_last && fin_pending);
    assign bs_take = x_take || w_take;

    // p0: byte taken; p1: X store output valid
    reg        p0_v, p0_first, p0_last;
    reg [7:0]  p0_w;
    (* max_fanout = 32 *) reg [10:0] p0_d;
    reg        p1_v, p1_first, p1_last;
    (* max_fanout = 32 *) reg [7:0] p1_w;
    reg        p2_v, p2_first, p2_last;
    reg signed [7:0] p2_w;
    reg        p3_v, p3_first, p3_last;
    reg signed [7:0] p3_w;
    reg        p4_cap;                    // lane sums are final for one row
    reg signed [19:0] sum_w;              // sum of the weights of the row

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            p0_v <= 1'b0; p1_v <= 1'b0; p2_v <= 1'b0; p3_v <= 1'b0; p4_cap <= 1'b0;
        end else begin
            p0_v   <= w_take;
            p1_v   <= p0_v;
            p2_v   <= p1_v;
            p3_v   <= p2_v;
            p4_cap <= p3_v && p3_last;
        end
    end
    always @(posedge clk) begin
        p0_w <= bs_data;  p0_d <= wd;  p0_first <= (wd == 11'd0);  p0_last <= w_last;
        p1_w <= p0_w;     p1_first <= p0_first;  p1_last <= p0_last;
        p2_w <= p1_w;     p2_first <= p1_first;  p2_last <= p1_last;
        p3_w <= p2_w;     p3_first <= p2_first;  p3_last <= p2_last;
        if (p3_v) sum_w <= p3_first ? {{12{p3_w[7]}}, p3_w} : sum_w + {{12{p3_w[7]}}, p3_w};
        if (state != S_WSTREAM) wd <= 11'd0;
        else if (w_take) wd <= w_last ? 11'd0 : wd + 11'd1;
    end

    wire [7:0]         xq  [0:LANES-1];
    wire signed [31:0] acc [0:LANES-1];
    genvar gi;
    generate
        for (gi = 0; gi < LANES; gi = gi + 1) begin : lane
            npu_xram u_xram (
                .clk(clk), .we(xw_en && xw_onehot[gi]), .waddr(xw_addr),
                .wdata(xw_data), .raddr(p0_d), .rdata(xq[gi]));
            npu_mac_lane u_mac (
                .clk(clk), .x(xq[gi]), .w(p1_w), .v(p1_v), .first(p1_first),
                .acc(acc[gi]));
        end
    endgenerate

    // ------------------------------------------------------------------
    // per-row finish: copy the sums out, then requantise one per cycle
    // ------------------------------------------------------------------
    wire signed [31:0] shadow_w [0:LANES];   // shift chain, [0] is the next token
    reg  [9:0]  oc_cnt;                  // row (output channel) being accumulated
    reg  [9:0]  cap_oc;
    reg signed [19:0] cap_sw;
    reg signed [31:0] cap_bias;
    reg  [1:0]  ser_wait;
    reg         ser_active;
    reg  [7:0]  ser_t;                   // token being serialised
    reg signed [28:0] off_prod;
    reg signed [31:0] row_const;         // bias + in_off * sum_w

    assign shadow_w[LANES] = 32'sd0;
    generate
        for (gi = 0; gi < LANES; gi = gi + 1) begin : shd
            reg signed [31:0] sh;
            always @(posedge clk) begin
                if (p4_cap)          sh <= acc[gi];           // parallel load
                else if (ser_active) sh <= shadow_w[gi + 1];  // shift towards [0]
            end
            assign shadow_w[gi] = sh;
        end
    endgenerate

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

    wire signed [32:0] mult_s    = {1'b0, out_mult};
    wire signed [63:0] nudge     = q3_p[63] ? -64'sd1073741823 : 64'sd1073741824;
    wire signed [63:0] q4_trunc  = q4_n[63] ? (q4_n + 64'sd2147483647) : q4_n;
    wire        [31:0] rd_mask   = (32'd1 << out_rshift) - 32'd1;
    wire        [31:0] rd_rem    = q5_h & rd_mask;
    wire        [31:0] rd_thr    = (rd_mask >> 1) + {31'd0, q5_h[31]};
    wire signed [31:0] rd_shift  = q5_h >>> out_rshift;
    wire signed [31:0] q6_off    = q6_r + {{23{out_off[8]}}, out_off};
    wire signed [31:0] act_min_x = {{24{act_min[7]}}, act_min};
    wire signed [31:0] act_max_x = {{24{act_max[7]}}, act_max};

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

            if (p4_cap) begin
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

            q0_v <= ser_active;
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
        row_const  <= cap_bias + {{3{off_prod[28]}}, off_prod};

        q0_x  <= shadow_w[0] + row_const;
        q0_t  <= ser_t[6:0];
        q0_oc <= cap_oc[8:0];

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
    end

    // ------------------------------------------------------------------
    // Y store: 4 byte-lane RAMs, word address {token, oc/4}
    // ------------------------------------------------------------------
    (* ram_style = "block" *) reg [7:0] ymem0 [0:16383];
    (* ram_style = "block" *) reg [7:0] ymem1 [0:16383];
    (* ram_style = "block" *) reg [7:0] ymem2 [0:16383];
    (* ram_style = "block" *) reg [7:0] ymem3 [0:16383];
    wire [13:0] y_waddr = {q7_t, q7_oc[8:2]};
    reg  [13:0] y_raddr;
    reg  [7:0]  yq0, yq1, yq2, yq3;
    always @(posedge clk) begin
        if (q7_v && q7_oc[1:0] == 2'd0) ymem0[y_waddr] <= q7_y;
        if (q7_v && q7_oc[1:0] == 2'd1) ymem1[y_waddr] <= q7_y;
        if (q7_v && q7_oc[1:0] == 2'd2) ymem2[y_waddr] <= q7_y;
        if (q7_v && q7_oc[1:0] == 2'd3) ymem3[y_waddr] <= q7_y;
        yq0 <= ymem0[y_raddr];
        yq1 <= ymem1[y_raddr];
        yq2 <= ymem2[y_raddr];
        yq3 <= ymem3[y_raddr];
    end

    // ------------------------------------------------------------------
    // Y write-back: for each token row, outc/4 beats to y_ptr + row*stride
    // ------------------------------------------------------------------
    localparam Y_IDLE = 3'd0, Y_ROW = 3'd1, Y_CALC = 3'd2, Y_AW = 3'd3,
               Y_LOAD0 = 3'd4, Y_LOAD1 = 3'd5, Y_SEND = 3'd6, Y_RESP = 3'd7;
    reg  [2:0]  y_state;
    reg  [7:0]  y_row;
    reg  [31:0] y_row_addr;       // address of the current row
    reg  [31:0] y_addr;           // address of the next burst
    reg  [7:0]  y_left;           // beats left in this row (<= 128)
    reg  [7:0]  y_beats;          // beats in the current burst
    reg  [7:0]  y_cnt;
    reg  [6:0]  y_k;              // word index inside the row
    reg         yw_go;
    reg         yw_done;

    wire [10:0] y_to_4k   = 11'd1024 - {1'b0, y_addr[11:2]};
    wire [7:0]  y_beats_n = (y_to_4k < {3'd0, y_left}) ? y_to_4k[7:0] : y_left;
    assign m_bready = 1'b1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            y_state   <= Y_IDLE;
            m_awvalid <= 1'b0;
            m_wvalid  <= 1'b0;
            m_wlast   <= 1'b0;
            yw_done   <= 1'b0;
        end else begin
            yw_done <= 1'b0;
            case (y_state)
                Y_IDLE: if (yw_go) begin
                    y_row      <= 8'd0;
                    y_row_addr <= y_ptr;
                    y_state    <= Y_ROW;
                end
                Y_ROW: begin
                    y_addr  <= y_row_addr;
                    y_left  <= outc[9:2];
                    y_k     <= 7'd0;
                    y_state <= Y_CALC;
                end
                Y_CALC: begin
                    y_beats   <= y_beats_n;
                    m_awaddr  <= y_addr;
                    m_awlen   <= y_beats_n - 8'd1;
                    m_awvalid <= 1'b1;
                    y_cnt     <= 8'd0;
                    y_state   <= Y_AW;
                end
                Y_AW: if (m_awready) begin
                    m_awvalid <= 1'b0;
                    y_state   <= Y_LOAD0;
                end
                Y_LOAD0: begin                       // address the Y store
                    y_raddr <= {y_row[6:0], y_k};
                    y_state <= Y_LOAD1;
                end
                Y_LOAD1: y_state <= Y_SEND;          // RAM output register
                Y_SEND: begin
                    if (!m_wvalid) begin
                        m_wdata  <= {yq3, yq2, yq1, yq0};
                        m_wvalid <= 1'b1;
                        m_wlast  <= (y_cnt + 8'd1 == y_beats);
                    end else if (m_wready) begin
                        m_wvalid <= 1'b0;
                        m_wlast  <= 1'b0;
                        y_cnt    <= y_cnt + 8'd1;
                        y_k      <= y_k + 7'd1;
                        y_left   <= y_left - 8'd1;
                        if (y_cnt + 8'd1 == y_beats) begin
                            y_addr  <= y_addr + {22'd0, y_beats, 2'b00};
                            y_state <= Y_RESP;
                        end else begin
                            y_state <= Y_LOAD0;
                        end
                    end
                end
                Y_RESP: if (m_bvalid) begin
                    if (y_left != 8'd0) begin
                        y_state <= Y_CALC;            // row continues after a 4 KB split
                    end else if (y_row + 8'd1 == rows) begin
                        yw_done <= 1'b1;
                        y_state <= Y_IDLE;
                    end else begin
                        y_row      <= y_row + 8'd1;
                        y_row_addr <= y_row_addr + y_stride;
                        y_state    <= Y_ROW;
                    end
                end
            endcase
        end
    end

    // ------------------------------------------------------------------
    // sequencer
    // ------------------------------------------------------------------
    reg [4:0] drain;      // lets the requantisation pipeline empty

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            done  <= 1'b0;
            rd_go <= 1'b0;
            yw_go <= 1'b0;
        end else begin
            done  <= 1'b0;
            rd_go <= 1'b0;
            yw_go <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    load_x_r <= start_load_x;
                    rd_base  <= b_ptr;
                    rd_total <= {10'd0, outc};          // one 32-bit bias per channel
                    rd_go    <= 1'b1;
                    state    <= S_BIAS;
                end
                S_BIAS: if (rd_done) begin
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
                // The last beat is still being unpacked when rd_done pulses,
                // so wait for the serialiser (and the write pipeline) to empty.
                S_XLOAD: if (r_state == R_IDLE && !rd_go && !bs_valid && !xw_en) begin
                    rd_base  <= w_ptr;
                    rd_total <= w_beats;
                    rd_go    <= 1'b1;
                    state    <= S_WSTREAM;
                end
                S_WSTREAM: if (r_state == R_IDLE && !rd_go && !bs_valid) begin
                    drain <= 5'd24;
                    state <= S_WFIN;
                end
                S_WFIN: begin
                    // every row has been captured and requantised once nothing
                    // is pending and the pipelines have had time to drain
                    if (fin_pending || ser_active || ser_wait != 2'd0 ||
                        p0_v || p1_v || p2_v || p3_v || p4_cap) begin
                        drain <= 5'd24;
                    end else if (drain != 5'd0) begin
                        drain <= drain - 5'd1;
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
