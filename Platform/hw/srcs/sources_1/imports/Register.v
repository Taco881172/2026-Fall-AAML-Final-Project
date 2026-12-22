module Register #(parameter sp_init = 65536) (
    input clk,
    input rst_n,

    input [4:0] rs1,
    input [4:0] rs2,
    
    input wr_en,
    input [4:0] rd,
    input [31:0] data_i,
    
    output [31:0] rd_data1_o,
    output [31:0] rd_data2_o
);
    // Distributed RAM, written on the rising edge, with the value being
    // written passed on to a read of the same register in that cycle. (It was
    // 1024 flip-flops written on the falling edge, which gave a read in the
    // same cycle the same value but left the write half a cycle.)
    // A reset sets x2 (the boot ROM starts with sp = sp_init), as before; the
    // other registers have no defined value after a reset in RISC-V, they
    // start at 0 after configuration.
    (* ram_style = "distributed" *) reg [31:0] regs [0:31];
    integer i;
    initial for (i = 0; i < 32; i = i + 1) regs[i] = 32'd0;

    reg init_q;                 // reset is active, or was until this cycle
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) init_q <= 1'b1;
        else        init_q <= 1'b0;
    end
    wire        we = init_q || (wr_en && rd != 5'd0);
    wire [4:0]  wa = init_q ? 5'd2 : rd;
    wire [31:0] wd = init_q ? sp_init : data_i;
    always @(posedge clk) begin
        if (we) regs[wa] <= wd;
    end

    wire pass = wr_en && (rd != 5'd0);
    assign rd_data1_o = (pass && rd == rs1) ? data_i : regs[rs1];
    assign rd_data2_o = (pass && rd == rs2) ? data_i : regs[rs2];

endmodule
