`timescale 1ns / 1ps

module tag_block18b(
    input         clk,
    input         write,
    input  [8:0]  index,
    input  [8:0]  r_index_n,
    input  [17:0] tag_i,
    output [17:0] tag_o,
    output [17:0] tag_ram_o,
    output        tag_byp_o,
    output [17:0] tag_wr_o
);

    wire [17:0] ram_dout;

    SDPBRAM #(
        .DATA_WIDTH(18),
        .ADDR_WIDTH(9)
    ) tag_arr (
        .clk  (clk),
        .we   (write),
        .waddr(index),
        .din  (tag_i),
        .raddr(r_index_n),
        .dout (ram_dout)
    );

    reg        bypass_we;
    reg [17:0] bypass_din;
    initial begin
        bypass_we  = 1'b0;
        bypass_din = 18'd0;
    end
    always @(posedge clk) begin
        bypass_we  <= write;
        bypass_din <= tag_i;
    end

    assign tag_o = bypass_we ? bypass_din : ram_dout;
    // For the tag compare (115 MHz): the RAM's word and the word written on the
    // cycle before are compared separately and selected afterwards.
    assign tag_ram_o = ram_dout;
    assign tag_byp_o = bypass_we;
    assign tag_wr_o  = bypass_din;

// synthesis translate_off
`ifndef SYNTHESIS
    reg [17:0] ref_ram [0:511];
    integer k;
    initial begin
        for (k = 0; k < 512; k = k + 1) ref_ram[k] = 18'd0;
    end
    always @(posedge clk) begin
        if (write) ref_ram[index] <= tag_i;
    end
`endif
// synthesis translate_on

endmodule
