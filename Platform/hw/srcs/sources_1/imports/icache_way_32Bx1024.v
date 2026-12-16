`timescale 1ns / 1ps
// One way of the 64 KB I-cache: 1024 sets x 32 B. Same behaviour as way_32Bx256,
// with a 10-bit index and a 17-bit tag (85 MHz build: the per-layer code no
// longer fits 32 KB, see analysis/report_v2.md).
module icache_way_32Bx1024(
    input clk,
    input rst_n,
    input invalidate,
    input write,
    input wr_vld,
    input [16:0] tag_i,
    input [9:0] index,
    input [9:0] rd_index,     // where tag_o / vld_o are read (100 MHz: a register)
    input [2:0] word_offset,
    input [255:0] mem_data,
    input vld_i,
    output [16:0] tag_o,
    output [31:0] cpu_inst_o,
    output vld_o
);
    // valid bits: registers, cleared by reset and by invalidate
    reg [1023:0] valid_array;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)          valid_array <= 1024'b0;
        else if (invalidate) valid_array <= 1024'b0;
        else if (wr_vld)     valid_array[index] <= vld_i;
    end
    assign vld_o = valid_array[rd_index];

    // tags: written at `index`, read at `rd_index` (a dual-port distributed RAM)
    (* ram_style = "distributed" *) reg [16:0] tag_arr [0:1023];
    integer i;
    initial for (i = 0; i < 1024; i = i + 1) tag_arr[i] = 17'd0;
    always @(posedge clk) if (write) tag_arr[index] <= tag_i;
    assign tag_o = tag_arr[rd_index];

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
