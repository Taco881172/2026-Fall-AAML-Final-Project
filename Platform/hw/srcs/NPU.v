`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// NPU, stage 1: AXI-burst dot product (ported from Lab 2).
//
//   funct3 = 3  SET_PTR  rs1 = ptr_a, rs2 = ptr_b
//   funct3 = 4  RUN      rs1 = N (1..2048 bytes), rs2 = offset (signed 9 bit)
//                        funct7[0] = 1: reuse the copy of a[] from the last RUN
//                        returns sum_{k<N} (a[k] + offset) * b[k]   (int8 a, b)
//
// Changes against the Lab 2 version:
//   1. a[] buffer is 512 words, so N goes up to 2048 (the 2048-wide FC input).
//   2. offset is 9 bit signed: -zero_point can be +128.
//   3. the multiply-accumulate is a 2-stage pipeline (products, then sum) so it
//      is not the critical path at 65 MHz; STATE_FLUSH lets it drain.
//   4. the burst length is computed in its own cycle (STATE_CALC) and ARLEN is
//      driven from a register instead of a long combinational path.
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
    output M_AXI_RREADY
);

    // The write channels are not used in stage 1.
    assign M_AXI_WVALID  = 1'b0;
    assign M_AXI_WDATA   = 32'b0;
    assign M_AXI_WLAST   = 1'b0;
    assign M_AXI_WSTRB   = 4'b0;

    assign M_AXI_AWLEN   = 8'h00;
    assign M_AXI_AWVALID = 1'b0;
    assign M_AXI_AWADDR  = 32'b0;
    assign M_AXI_AWSIZE  = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;

    assign M_AXI_BREADY  = 1'b0;

    assign M_AXI_ARSIZE  = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    // states
    localparam STATE_IDLE   = 4'd0;
    localparam STATE_AR     = 4'd1;
    localparam STATE_R      = 4'd2;
    localparam STATE_DRAIN  = 4'd3;
    localparam STATE_FLUSH  = 4'd4;   // wait for the MAC pipeline to empty
    localparam STATE_DONE   = 4'd5;
    localparam STATE_CALC   = 4'd6;   // register the length of the next burst

    // func                                   (rs1, rs2)
    localparam func_set_ptr      = 3'b011; // (ptr_a, ptr_b)
    localparam func_run          = 3'b100; // (N, offset)

    reg  [3:0]  state_r;
    reg signed [8:0]  offset_r;
    reg signed [31:0] acc_r;
    reg  [31:0] ptr1_r;
    reg  [31:0] ptr2_r;
    reg  [11:0] len_r;          // N (bytes), 1..2048
    reg         phase_r;        // 0: read a[] into buf ; 1: read b[] and do mac
    reg  [8:0]  beat_cnt_r;     // word index into buf (N/4 <= 512)
    (* ram_style = "distributed" *)
    reg  [31:0] buf_r [0:511];  // copy of a[]
    reg         buf_valid_r;

    // handling misaligned
    wire  [1:0] off  = (phase_r) ? ptr2_r[1:0] : ptr1_r[1:0];
    reg [31:0] temp_r;
    reg first_r;
    // one aligned word of the stream, rebuilt from two bus beats when off != 0
    wire [31:0] w_raw = (off==2'b00) ? M_AXI_RDATA : ((temp_r >> (off*8) | M_AXI_RDATA << (32-off*8)));
    // handling last word: bytes at index >= N become 0
    wire [11:0] rem   = len_r - {1'b0, beat_cnt_r, 2'b00};
    wire [31:0] b_mask = { {8{rem > 12'd3}}, {8{rem > 12'd2}}, {8{rem > 12'd1}}, 8'hFF };

    // handling acrossing 4KB
    reg  [31:0] addr_r;
    reg  [9:0]  beats_left_r;   // <= 513
    wire [10:0] to_4KB = 11'd1024 - {1'b0, addr_r[11:2]};
    // #beats = min (256, to_4KB, beats_left_r)
    wire [9:0]  beats  = ( to_4KB > 11'd256 ) ? ( ( 10'd256 > beats_left_r         ) ? beats_left_r : 10'd256)
                                              : ( ( to_4KB  > {1'b0, beats_left_r} ) ? beats_left_r : to_4KB[9:0]);
    reg  [9:0]  beats_r;        // length of the current burst (registered)
    reg  [9:0]  last_idx_r;     // beats_r - 1  (= ARLEN, index of the last beat)
    wire [9:0]  beats_of_n = ((rs1_i[11:0] + 12'd3) >> 2);

    // error detection and handling
    reg  [8:0] burst_cnt_r;
    reg        NPU_exception;
    wire last_beat = ({1'b0, burst_cnt_r} == last_idx_r);
    wire r_err     = (M_AXI_RRESP != 2'b00) || (M_AXI_RLAST != last_beat);

    wire r_fire    = (state_r==STATE_R) && M_AXI_RVALID && M_AXI_RREADY;
    // this beat completes an aligned word
    wire word_fire = r_fire && !r_err && (off==2'b00 || !first_r);
    wire run_start = (state_r==STATE_IDLE) && NPU_start && (funct3_i[2:0]==func_run);

    // independent always block without reset => vivado will not use FF but LUTRAM
    always @(posedge clk) begin
        if (word_fire && !phase_r) begin
            buf_r[beat_cnt_r] <= w_raw;
        end
    end

    // ---------------------------------------------------------------------
    // MAC pipeline: word -> [s1] operands -> [s2] 4 products -> acc_r
    // ---------------------------------------------------------------------
    reg               s1_v, s2_v;
    reg        [31:0] s1_a, s1_b;
    reg signed [17:0] s2_p0, s2_p1, s2_p2, s2_p3;   // (8b + 9b) * 8b

    always @(posedge clk) begin
        if (word_fire && phase_r) begin
            s1_a <= buf_r[beat_cnt_r];
            s1_b <= w_raw & b_mask;
        end
        if (s1_v) begin
            s2_p0 <= ($signed(s1_a[ 7: 0]) + offset_r) * $signed(s1_b[ 7: 0]);
            s2_p1 <= ($signed(s1_a[15: 8]) + offset_r) * $signed(s1_b[15: 8]);
            s2_p2 <= ($signed(s1_a[23:16]) + offset_r) * $signed(s1_b[23:16]);
            s2_p3 <= ($signed(s1_a[31:24]) + offset_r) * $signed(s1_b[31:24]);
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_v  <= 1'b0;
            s2_v  <= 1'b0;
            acc_r <= 32'sd0;
        end else begin
            s1_v <= word_fire && phase_r;
            s2_v <= s1_v;
            if (run_start) begin
                acc_r <= 32'sd0;            // the pipeline is empty here
            end else if (s2_v) begin
                acc_r <= acc_r + s2_p0 + s2_p1 + s2_p2 + s2_p3;
            end
        end
    end

    // ---------------------------------------------------------------------
    // control
    // ---------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            temp_r        <= 32'd0;
            first_r       <= 1'b1;
            addr_r        <= 32'd0;
            beats_left_r  <= 10'd0;
            state_r       <= STATE_IDLE;
            offset_r      <= 9'sd0;
            ptr1_r        <= 32'd0;
            ptr2_r        <= 32'd0;
            len_r         <= 12'b0;
            phase_r       <= 1'b0;
            buf_valid_r   <= 1'b0;
            beat_cnt_r    <= 9'b0;
            burst_cnt_r   <= 9'd0;
            beats_r       <= 10'd0;
            last_idx_r    <= 10'd0;
            NPU_exception <= 1'b0;
            NPU_out       <= 32'd0;
            NPU_done      <= 1'b0;
        end else begin
            NPU_done      <= 1'b0;
            case (state_r)
                STATE_IDLE : begin
                    if (NPU_start) begin
                        // reset exception
                        NPU_exception <= 1'b0;
                        if (funct3_i[2:0]==func_set_ptr) begin
                            ptr1_r  <= rs1_i;
                            ptr2_r  <= rs2_i;
                            state_r <= STATE_DONE;
                        end else if(funct3_i[2:0]==func_run) begin
                            len_r        <= rs1_i[11:0];
                            first_r      <= 1'b1;
                            offset_r     <= $signed(rs2_i[8:0]);
                            // skip read if same input in buf
                            if(funct7_i[0] && buf_valid_r) begin
                                phase_r      <= 1'b1;
                                addr_r       <= {ptr2_r[31:2], 2'b00};
                                beats_left_r <= beats_of_n + (ptr2_r[1:0] != 2'b00);
                            end else begin
                                buf_valid_r  <= 1'b0;
                                phase_r      <= 1'b0;
                                addr_r       <= {ptr1_r[31:2], 2'b00};
                                beats_left_r <= beats_of_n + (ptr1_r[1:0] != 2'b00);
                            end
                            beat_cnt_r   <= 9'd0;
                            state_r      <= STATE_CALC;
                        end else begin
                            state_r <= STATE_DONE;
                        end
                    end
                end

                STATE_CALC : begin
                    beats_r    <= beats;
                    last_idx_r <= beats - 10'd1;
                    state_r    <= STATE_AR;
                end

                STATE_AR : begin
                    if(M_AXI_ARVALID && M_AXI_ARREADY) begin
                        burst_cnt_r <= 9'd0;
                        state_r <= STATE_R;
                    end
                end

                STATE_R : begin
                    if(M_AXI_RREADY && M_AXI_RVALID) begin
                        // assert NPU_exception
                        if(r_err) begin
                            NPU_exception <= 1'b1;
                            if(M_AXI_RLAST) begin
                                state_r <= STATE_FLUSH;
                            end else begin
                                state_r <= STATE_DRAIN;
                            end
                        end else begin
                            burst_cnt_r <= burst_cnt_r + 9'b1;
                            // both phases walk the stream the same way; what
                            // happens to a completed word is decided above
                            // (buf_r write in phase 0, MAC pipeline in phase 1)
                            if (off == 2'b00) begin
                                beat_cnt_r <= beat_cnt_r + 9'b1;
                            end else begin
                                temp_r <= M_AXI_RDATA;
                                if (first_r) begin
                                    first_r <= 1'b0;
                                end else begin
                                    beat_cnt_r <= beat_cnt_r + 9'b1;
                                end
                            end
                            if(M_AXI_RLAST) begin
                                if (beats_left_r == beats_r) begin
                                    first_r <= 1'b1;
                                    if(phase_r) begin
                                        // all of b[] is in the pipeline
                                        state_r <= STATE_FLUSH;
                                    end else begin
                                        // read a done => switch to read b and do mac
                                        buf_valid_r <= 1'b1;
                                        phase_r     <= 1'b1;
                                        addr_r       <= {ptr2_r[31:2], 2'b00};
                                        beats_left_r <= ((len_r + 12'd3) >> 2) + (ptr2_r[1:0] != 2'b00);
                                        beat_cnt_r   <= 9'd0;
                                        state_r <= STATE_CALC;
                                    end
                                end else begin
                                    // handling acrossing 4KB / 256-beat limit
                                    addr_r       <= addr_r + {20'd0, beats_r, 2'b00};
                                    beats_left_r <= beats_left_r - beats_r;
                                    state_r <= STATE_CALC;
                                end
                            end
                        end
                    end
                end

                STATE_DRAIN : begin
                    if (M_AXI_RVALID && M_AXI_RREADY && M_AXI_RLAST) begin
                        state_r <= STATE_FLUSH;
                    end
                end

                STATE_FLUSH : begin
                    if (!s1_v && !s2_v) begin
                        state_r <= STATE_DONE;
                    end
                end

                STATE_DONE : begin
                    NPU_out  <= NPU_exception ? 32'd0 : acc_r;
                    NPU_done <= 1'b1;
                    state_r  <= STATE_IDLE;
                end

                default: state_r <= STATE_IDLE;
            endcase
        end
    end

    assign M_AXI_ARVALID = (state_r == STATE_AR);
    assign M_AXI_ARADDR  = addr_r;
    assign M_AXI_ARLEN   = last_idx_r[7:0]; // ARLEN = #beats-1
    assign M_AXI_RREADY  = (state_r == STATE_R) || (state_r == STATE_DRAIN);

endmodule
