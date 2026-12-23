`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:55:42 PM
// Design Name: 
// Module Name: way_32Bx512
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



module way_32Bx512(
    input clk,
    input cpu_wr,
    input mem_wr,
	// valid / dirty bits: the write of the cycle before (from registers), and
	// whether it was for the set that is read now
	input st_vwe, st_vd, st_dwe, st_dd,
	input [8:0] st_index,
	input st_same,
    input [3:0]mask, //
    input [17:0]tag_i,
    input [8:0]index,
    input [8:0]tag_index,   // the same value as index (own copy, for fanout)
    input [8:0]tag_index_n, // next-cycle tag index for synchronous BRAM read
    input [2:0]word_offset, // equal to the first three of 5 bits offset.
    input [8:0]wr_index,    // cpu_wr only (see data_block32B)
    input [2:0]wr_offset,
    input [31:0]cpu_data_i,
    input [255:0]mem_data_i,
	input vld_i,
	input dty_i,
    
    output [31:0]cpu_data_o,
    output [255:0]mem_data_o,
    output vld_o,
    output dty_o,
    output [17:0]tag_o,
    output [17:0]tag_ram_o,
    output tag_byp_o,
    output [17:0]tag_wr_o
);
    // parameter definition //
    // wire write = cpu_wr | mem_wr;
    
    // instance struction //
    wire vld_q, dty_q;
    DistributedRAM_2P #(.ADDR_WIDTH(9)) vld_arr (
        .clk(clk), .we(st_vwe), .wa(st_index), .d(st_vd), .ra(index), .q(vld_q));
    DistributedRAM_2P #(.ADDR_WIDTH(9)) dty_arr (
        .clk(clk), .we(st_dwe), .wa(st_index), .d(st_dd), .ra(index), .q(dty_q));
    assign vld_o = (st_vwe & st_same) ? st_vd : vld_q;
    assign dty_o = (st_dwe & st_same) ? st_dd : dty_q;
    
    tag_block18b t_arr (.clk(clk), .write(mem_wr), .index(tag_index), .r_index_n(tag_index_n), .tag_i(tag_i), .tag_o(tag_o),
                       .tag_ram_o(tag_ram_o), .tag_byp_o(tag_byp_o), .tag_wr_o(tag_wr_o));
    data_block32B d_arr (.clk(clk), .cpu_wr(cpu_wr), .mem_wr(mem_wr), .mask(mask), .index(index), .word_offset(word_offset), .wr_index(wr_index), .wr_offset(wr_offset), .cpu_data_i(cpu_data_i), .mem_data_i(mem_data_i), .cpu_data_o(cpu_data_o), .mem_data_o(mem_data_o));
    
    // input logic //
    
    
    // output logic //
    
endmodule