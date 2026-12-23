`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:54:52 PM
// Design Name: 
// Module Name: lru_1b
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


// The bit is inverted on a hit; the write is done one cycle late, from
// registers, and a read of the same set in between gets the new value.
module lru_1b(
    input clk,
    input rst_n,
    input hit,
    input [8:0]index,
    input [8:0]st_index,   // index of the cycle before
    input st_same,         // st_index == index
    output lru
);
    reg  st_we, st_d;
    wire lru_q;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) st_we <= 1'b0;
        else        st_we <= hit;
    end
    always @(posedge clk) st_d <= ~lru;
    DistributedRAM_2P #(.ADDR_WIDTH(9)) lru_arr (
        .clk(clk), .we(st_we), .wa(st_index), .d(st_d), .ra(index), .q(lru_q));
    assign lru = (st_we & st_same) ? st_d : lru_q;
endmodule
