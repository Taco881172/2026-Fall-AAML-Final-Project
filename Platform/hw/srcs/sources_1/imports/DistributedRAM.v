`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 2026/01/06 02:35:23
// Design Name: 
// Module Name: DistributedRAM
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

module DistributedRAM #(
    parameter DATA_WIDTH = 1,
    parameter ADDR_WIDTH = 8
)(
    input  wire                    clk,
    input  wire                    we,
    input  wire [ADDR_WIDTH-1:0]   a,
    input  wire [DATA_WIDTH-1:0]   d,
    output wire [DATA_WIDTH-1:0]   spo
);

    localparam DEPTH = 1 << ADDR_WIDTH;

    (* ram_style = "distributed" *)
    reg [DATA_WIDTH-1:0] ram [0:DEPTH-1];

    integer i;
    initial begin
        for (i = 0; i < DEPTH; i = i + 1) begin
            ram[i] = 0;
        end
    end

    always @(posedge clk) begin
        if (we) begin
            ram[a] <= d;
        end
    end

    assign spo = ram[a];

endmodule

// one bit wide, separate write and read address
module DistributedRAM_2P #(parameter ADDR_WIDTH = 9)(
    input  wire                  clk,
    input  wire                  we,
    input  wire [ADDR_WIDTH-1:0] wa,
    input  wire                  d,
    input  wire [ADDR_WIDTH-1:0] ra,
    output wire                  q
);
    (* ram_style = "distributed" *) reg ram [0:(1 << ADDR_WIDTH)-1];
    integer i;
    initial for (i = 0; i < (1 << ADDR_WIDTH); i = i + 1) ram[i] = 1'b0;
    always @(posedge clk) if (we) ram[wa] <= d;
    assign q = ram[ra];
endmodule
