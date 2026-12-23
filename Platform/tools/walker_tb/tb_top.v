// The NPU's D-cache walker against the CPU's real D-cache (dcache_pro.v),
// with Backend_top's one-cycle request register in between, as on the board.
module tb_top (
    input          clk,
    input          rst_n,
    // CPU side (only while the NPU is idle)
    input  [31:0]  cpu_addr,
    input  [8:0]   cpu_idx_n,   // set index cpu_addr will have on the next cycle
    input  [2:0]   cpu_ofs_n,   // word offset cpu_addr will have on the next cycle
    input  [31:0]  cpu_data,
    input          cpu_rd,
    input          cpu_wr,
    output [31:0]  cpu_q,
    output         dc_rdy,
    output         dc_vld,
    // the NPU's CACHE instruction
    input          npu_start,
    input  [31:0]  rs1,
    input  [31:0]  rs2,
    input          prepare,
    output         npu_done,
    // memory side of the D-cache
    output [31:0]  mem_addr,
    output         rm_vld,
    output         wm_vld,
    output [255:0] wm_data,
    input          rm_rdy,
    input  [255:0] rm_data,
    input          rm_complete,
    input          wm_rdy,
    input          wm_complete
);
    wire [31:0] n_addr;
    wire n_wb, n_inv, n_flush;
    wire [31:0] npu_out;
    NPU u_npu (
        .clk(clk), .rst_n(rst_n),
        .rs1_i(rs1), .rs2_i(rs2), .NPU_out(npu_out), .NPU_start(npu_start),
        .NPU_done(npu_done), .funct3_i(4'd1), .funct7_i({31'd0, prepare}),
        .M_AXI_AWREADY(1'b0), .M_AXI_WREADY(1'b0), .M_AXI_BRESP(2'b00),
        .M_AXI_BVALID(1'b0), .M_AXI_ARREADY(1'b0), .M_AXI_RID(4'd0),
        .M_AXI_RDATA(32'd0), .M_AXI_RRESP(2'b00), .M_AXI_RLAST(1'b0),
        .M_AXI_RVALID(1'b0),
        .dcache_addr_o(n_addr), .dcache_wb_o(n_wb),
        .dcache_invalidate_o(n_inv), .dcache_flush_o(n_flush),
        .dcache_idle_i(dc_rdy), .dcache_done_i(dc_vld));

    // Backend_top: the NPU's request, registered once
    reg [31:0] n_addr_r;
    reg n_wb_r, n_inv_r, n_flush_r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            n_addr_r <= 0; n_wb_r <= 0; n_inv_r <= 0; n_flush_r <= 0;
        end else begin
            n_addr_r <= n_addr; n_wb_r <= n_wb; n_inv_r <= n_inv; n_flush_r <= n_flush;
        end
    end
    wire n_sel = n_wb_r | n_inv_r | n_flush_r;

    wire [1:0] d_exc;
    wire hit, clean_done;
    dcache_pro u_dc (
        .clk(clk), .rst_n(rst_n),
        .cpu_daddr_i(n_sel ? n_addr_r : cpu_addr), .cpu_data_i(cpu_data),
        .idx_live_n_i((n_wb | n_inv | n_flush) ? n_addr[13:5] : cpu_idx_n),
        .ofs_live_n_i((n_wb | n_inv | n_flush) ? n_addr[4:2] : cpu_ofs_n),
        .mask_i(4'hF), .cpu_req_wr(cpu_wr), .cpu_req_rd(cpu_rd),
        .cpu_data_o(cpu_q), .dcache_rdy_o(dc_rdy), .dcache_data_vld_o(dc_vld),
        .d_exception(d_exc), .hit_o(hit),
        .invalidate_i(n_inv_r), .flush_i(n_flush_r), .writeback_i(n_wb_r),
        .clean_all_i(1'b0), .clean_done_o(clean_done),
        .mem_addr(mem_addr), .rm_rdy(rm_rdy), .rm_data(rm_data),
        .rm_success(1'b1), .rm_complete(rm_complete), .rm_vld(rm_vld),
        .wm_rdy(wm_rdy), .wm_data(wm_data), .wm_vld(wm_vld),
        .wm_success(1'b1), .wm_complete(wm_complete));
endmodule
