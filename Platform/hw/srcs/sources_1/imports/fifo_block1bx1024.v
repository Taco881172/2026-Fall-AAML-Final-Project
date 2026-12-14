`timescale 1ns / 1ps
module fifo_block1bx1024(
    input clk,
    input en,
    input [9:0] index,
    output fifo
);
    wire fifo_i = ~fifo;
    DistributedRAM #(.DATA_WIDTH(1), .ADDR_WIDTH(10)) fifo_arr (
        .a(index), .d(fifo_i), .clk(clk), .we(en), .spo(fifo));
endmodule
