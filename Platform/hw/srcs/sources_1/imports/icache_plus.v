`timescale 1ns / 1ps
module icache_plus(
    input clk,
    input rst_n,
    input fetch_vld,
    input [31:0] fetch_addr,
    input invalidate_i,
    input flush_i,
    output flush_status_o,
    output icache_rdy_o,
    output [31:0] cpu_inst_o,
    output reg i_exception,
    output hit_o,
    output reg icache_vld_o,
    input rm_rdy,
    output reg [31:0] mem_addr,
    input rm_success,
    input rm_complete,
    output reg req_rm,
    input [255:0] rm_data
);
    reg fifo_en; wire fifo;
    reg wr0, wr1, wr_tv0, wr_tv1;
    reg [255:0] mem_data;
    wire [31:0] cpu_inst_0, cpu_inst_1;
    wire [16:0] cache_tag; wire [9:0] cache_idx; wire [4:0] cache_ofs;
    wire [16:0] tag_i; wire [9:0] idx_i; wire [4:0] ofs_i;
    assign {tag_i, idx_i, ofs_i} = fetch_addr;

    parameter IDLE = 0, RM = 1, UPDATE = 2, RECOMP = 3;
    reg [1:0] cs;
    reg invld_s, flush_s;
    assign flush_status_o = flush_s;

    // Reset and fence.i clear the 1024-entry {vld, tag} BRAMs in both ways.
    reg        sweeping;
    reg [9:0]  sweep_idx;
    reg [9:0]  sram_working_idx;
    reg        sram_valid_q;

    assign cache_tag = sweeping ? 17'd0 : (cs == IDLE) ? tag_i : mem_addr[31:15];
    assign cache_idx = sweeping ? sweep_idx : (cs == IDLE) ? idx_i : mem_addr[14:5];
    assign cache_ofs = (cs == IDLE) ? ofs_i : mem_addr[4:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sram_working_idx <= 10'h3FF;
            sram_valid_q     <= 1'b0;
        end else begin
            sram_working_idx <= cache_idx;
            sram_valid_q     <= !sweeping && !invalidate_i &&
                                !(cs == UPDATE && rm_complete && rm_success);
        end
    end
    wire sram_ready = sram_valid_q && (idx_i == sram_working_idx);

    wire [16:0] tag_0, tag_1;
    wire vld_0, vld_1;
    wire match1 = vld_1 & (tag_i == tag_1);
    wire match0 = vld_0 & (tag_i == tag_0);
    wire hit = !sweeping && (match1 | match0) && sram_ready;
    assign hit_o = hit;

    assign icache_rdy_o = !sweeping && (cs == IDLE) &&
                          (!fetch_vld || hit || invalidate_i || flush_i);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cs <= IDLE; req_rm <= 0; fifo_en <= 0;
            i_exception <= 0; mem_addr <= 0; icache_vld_o <= 0;
            invld_s <= 0; flush_s <= 0;
            sweeping <= 1'b1;
            sweep_idx <= 10'd0;
        end else if (sweeping) begin
            icache_vld_o <= 1'b0;
            fifo_en <= 1'b0;
            i_exception <= 1'b0;
            if (invalidate_i) begin
                sweep_idx <= 10'd0;
            end else if (sweep_idx == 10'h3FF) begin
                sweeping <= 1'b0;
            end else begin
                sweep_idx <= sweep_idx + 10'd1;
            end
        end else begin
            case (cs)
                IDLE: begin
                    i_exception <= 0; fifo_en <= 0;
                    invld_s <= 0; flush_s <= 0; mem_addr <= {tag_i, idx_i, ofs_i};
                    if (invalidate_i) begin
                        cs <= IDLE; icache_vld_o <= 0;
                        sweeping <= 1'b1; sweep_idx <= 10'd0;
                    end else if (flush_i) begin
                        cs <= IDLE; icache_vld_o <= 0;
                    end else if (!sram_ready && fetch_vld) begin
                        icache_vld_o <= 0;
                    end else if (hit && fetch_vld) begin
                        cs <= IDLE; icache_vld_o <= 1;
                    end else if (fetch_vld) begin
                        cs <= RM; req_rm <= 1; icache_vld_o <= 0;
                    end else begin
                        icache_vld_o <= 0;
                    end
                end
                RM: begin
                    invld_s <= invld_s | invalidate_i; flush_s <= flush_s | flush_i;
                    if (rm_rdy) begin cs <= UPDATE; req_rm <= 0; end
                end
                UPDATE: begin
                    invld_s <= invld_s | invalidate_i; flush_s <= flush_s | flush_i;
                    if (rm_complete & rm_success) begin
                        fifo_en <= 1;
                        if (invld_s | invalidate_i) begin
                            cs <= IDLE; invld_s <= 0;
                            sweeping <= 1'b1; sweep_idx <= 10'd0;
                        end else begin
                            cs <= RECOMP;
                        end
                    end else if (rm_complete & ~rm_success) begin
                        cs <= IDLE; i_exception <= 1;
                        if (invld_s | invalidate_i) begin
                            invld_s <= 0;
                            sweeping <= 1'b1; sweep_idx <= 10'd0;
                        end
                    end
                end
                RECOMP: begin
                    fifo_en <= 0; cs <= IDLE;
                    icache_vld_o <= 0;
                    if (invalidate_i) begin
                        sweeping <= 1'b1; sweep_idx <= 10'd0;
                    end
                end
            endcase
        end
    end

    // (110 MHz) Both ways' instructions are kept and the way is chosen after
    // the register, not between the tag compare and it. cpu_inst_o only counts
    // in the cycle icache_vld_o is set (I_bus.v).
    reg [31:0] inst_0_q, inst_1_q;
    reg        way1_q;
    always @(posedge clk) begin
        inst_0_q <= cpu_inst_0;
        inst_1_q <= cpu_inst_1;
        way1_q   <= match1;
    end
    assign cpu_inst_o = way1_q ? inst_1_q : inst_0_q;

    // (115 MHz) The way to replace is read a cycle early: the set index stays the
    // same from RM on. A sweep only runs in IDLE, so UPDATE excludes it.
    reg fifo_q;
    always @(posedge clk) fifo_q <= fifo;
    wire refill_we = (cs == UPDATE) && rm_complete && rm_success;
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_n && refill_we && (sweeping || (fifo_q !== fifo))) begin
            $display("icache_plus: refill way %b differs from %b (sweeping %b) at %0t", fifo_q, fifo, sweeping, $time);
            $fatal;
        end
    end
`endif
    wire tv_vld    = !sweeping && (!invld_s) && (!invalidate_i);
    always @(*) begin
        {wr1, wr0} = 2'b00;
        {wr_tv1, wr_tv0} = 2'b00;
        mem_data = 256'd0;
        if (sweeping) begin
            {wr_tv1, wr_tv0} = 2'b11;
        end else if (refill_we) begin
            {wr1, wr0} = fifo_q ? 2'b10 : 2'b01;
            {wr_tv1, wr_tv0} = {wr1, wr0};
            mem_data = rm_data;
        end
    end

    fifo_block1bx1024 f0(.clk(clk), .en(fifo_en), .index(cache_idx), .fifo(fifo));
    icache_way_32Bx1024 w0(.clk(clk), .rst_n(rst_n), .write(wr0), .tv_we(wr_tv0), .tag_i(cache_tag), .index(cache_idx), .word_offset(cache_ofs[4:2]), .mem_data(mem_data), .vld_i(tv_vld), .tag_o(tag_0), .cpu_inst_o(cpu_inst_0), .vld_o(vld_0));
    icache_way_32Bx1024 w1(.clk(clk), .rst_n(rst_n), .write(wr1), .tv_we(wr_tv1), .tag_i(cache_tag), .index(cache_idx), .word_offset(cache_ofs[4:2]), .mem_data(mem_data), .vld_i(tv_vld), .tag_o(tag_1), .cpu_inst_o(cpu_inst_1), .vld_o(vld_1));

`ifndef SYNTHESIS
    // Simulation-only equivalence check against ideal flip-flop valid + tag arrays.
    reg [1023:0] ref_vld0, ref_vld1;
    reg [16:0]   ref_tag0 [0:1023];
    reg [16:0]   ref_tag1 [0:1023];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ref_vld0 <= 1024'b0;
            ref_vld1 <= 1024'b0;
        end else begin
            if (!sweeping && (cs == IDLE) && sram_ready && !invalidate_i) begin
                if ((vld_0 !== ref_vld0[idx_i]) ||
                    (vld_0 && tag_0 !== ref_tag0[idx_i]) ||
                    (vld_1 !== ref_vld1[idx_i]) ||
                    (vld_1 && tag_1 !== ref_tag1[idx_i])) begin
                    $display("icache_plus: BRAM tag/valid mismatch at idx=%0d time=%0t", idx_i, $time);
                    $fatal;
                end
            end
            if (invalidate_i) begin
                ref_vld0 <= 1024'b0;
                ref_vld1 <= 1024'b0;
            end else if (refill_we) begin
                if (fifo) begin
                    ref_vld1[cache_idx] <= tv_vld;
                    ref_tag1[cache_idx] <= cache_tag;
                end else begin
                    ref_vld0[cache_idx] <= tv_vld;
                    ref_tag0[cache_idx] <= cache_tag;
                end
            end
        end
    end
`endif
endmodule
