`timescale 1ns / 1ps
// One way of the 64 KB I-cache: 1024 sets x 32 B.
// {vld, tag[16:0]} is stored in one 18-bit x 1024 SDPBRAM (1 RAMB18E1 per way),
// matching the 1-cycle synchronous read of the data SDPBRAMs (sram_ready in
// icache_plus). Reset and fence.i clear all 1024 entries via a sweep in
// icache_plus, freeing ~1.7k LUTs and ~2k FFs and removing the DistributedRAM
// tag + 1024:1 valid-mux critical path for 100 MHz.
module icache_way_32Bx1024(
    input clk,
    input rst_n,
    input write,
    input tv_we,
    input [16:0] tag_i,
    input [9:0] index,
    input [2:0] word_offset,
    input [255:0] mem_data,
    input vld_i,
    output [16:0] tag_o,
    output [31:0] cpu_inst_o,
    output vld_o
);
    wire [17:0] tv_o;
    SDPBRAM #(.DATA_WIDTH(18), .ADDR_WIDTH(10)) tv_bram (
        .clk(clk), .we(tv_we), .waddr(index),
        .din({vld_i, tag_i}),
        .raddr(index), .dout(tv_o));
    assign vld_o = tv_o[17];
    assign tag_o = tv_o[16:0];

    wire [31:0] data_o [0:7];
    genvar j;
    generate
        for (j = 0; j < 8; j = j + 1) begin : ram_bank
            SDPBRAM #(.DATA_WIDTH(32), .ADDR_WIDTH(10)) b (
                .clk(clk), .we(write), .waddr(index),
                .din(mem_data[j*32 + 31 -: 32]),
                .raddr(index), .dout(data_o[j]));
        end
    endgenerate
    assign cpu_inst_o = data_o[word_offset];
endmodule
