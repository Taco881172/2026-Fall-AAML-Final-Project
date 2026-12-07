// CPU + NPU + the two cache bridges of the SoC, as in the block design
// (hw/srcs/sources_1/bd/MMIO); the AXI slaves (DDR through SmartConnect and
// MIG, the UART Lite) are modelled in main.cpp.
module tb_soc (
    input          clk,
    input          rst_n,
    // I-cache bridge: AXI read, 256 bit
    output [31:0]  i_araddr,  output i_arvalid, input i_arready,
    input  [255:0] i_rdata,   input  i_rvalid,  input i_rlast, output i_rready,
    // D-cache bridge: AXI read and write, 256 bit
    output [31:0]  d_araddr,  output d_arvalid, input d_arready,
    input  [255:0] d_rdata,   input  d_rvalid,  input d_rlast, output d_rready,
    output [31:0]  d_awaddr,  output d_awvalid, input d_awready,
    output [255:0] d_wdata,   output d_wvalid,  output d_wlast, input d_wready,
    input          d_bvalid,  output d_bready,
    // NPU: AXI read and write, 32 bit, bursts
    output [31:0]  n_araddr,  output [7:0] n_arlen, output n_arvalid, input n_arready,
    input  [31:0]  n_rdata,   input  n_rvalid,  input n_rlast, output n_rready,
    output [31:0]  n_awaddr,  output [7:0] n_awlen, output n_awvalid, input n_awready,
    output [31:0]  n_wdata,   output n_wvalid,  output n_wlast, input n_wready,
    input          n_bvalid,  output n_bready,
    // CPU AXI-lite (UART)
    output         l_awvalid, input l_awready, output [31:0] l_awaddr,
    output         l_wvalid,  input l_wready,  output [31:0] l_wdata,
    input          l_bvalid,  output l_bready,
    output         l_arvalid, input l_arready, output [31:0] l_araddr,
    input          l_rvalid,  output l_rready, input [31:0] l_rdata,
    // profiling (main.cpp, SOC_PROF): the instruction in EX, else in ID,
    // else the one the front end is handing over
    output [31:0]  prof_pc
);
    assign prof_pc = u_cpu.u_Backend.EX_pc_valid_out ? u_cpu.u_Backend.EX_pc_out
                   : u_cpu.u_Backend.ID_pc_valid_out ? u_cpu.u_Backend.ID_pc_out
                   : u_cpu.u_Backend.inst_pc_i;
    wire        ib_rdy, ib_succ, ib_cmpl, ib_req;
    wire [255:0] ib_data;
    wire [31:0] ib_addr;
    wire [31:0] db_addr;
    wire        db_rm_rdy, db_rm_succ, db_rm_cmpl, db_rm_vld;
    wire [255:0] db_rm_data, db_wm_data;
    wire        db_wm_rdy, db_wm_vld, db_wm_succ, db_wm_cmpl;
    wire [31:0] npu_rs1, npu_rs2, npu_out, npu_f7, nd_addr;
    wire [3:0]  npu_f3;
    wire        npu_start, npu_done, nd_wb, nd_inv, nd_flush, nd_idle, nd_done;

    CPU u_cpu (
        .clk(clk), .rst_n(rst_n),
        .ibus_rm_rdy(ib_rdy), .ibus_rm_success(ib_succ), .ibus_rm_complete(ib_cmpl),
        .ibus_rm_data(ib_data), .ibus_req_rm(ib_req), .ibus_rm_addr(ib_addr),
        .dbus_rm_addr(db_addr), .dbus_rm_rdy(db_rm_rdy), .dbus_rm_data(db_rm_data),
        .dbus_rm_success(db_rm_succ), .dbus_rm_complete(db_rm_cmpl), .dbus_rm_vld(db_rm_vld),
        .dbus_wm_rdy(db_wm_rdy), .dbus_wm_data(db_wm_data), .dbus_wm_vld(db_wm_vld),
        .dbus_wm_success(db_wm_succ), .dbus_wm_complete(db_wm_cmpl),
        .m_axi_lite_awvalid(l_awvalid), .m_axi_lite_awready(l_awready), .m_axi_lite_awaddr(l_awaddr),
        .m_axi_lite_wvalid(l_wvalid), .m_axi_lite_wready(l_wready), .m_axi_lite_wdata(l_wdata),
        .m_axi_lite_wstrb(), .m_axi_lite_bvalid(l_bvalid), .m_axi_lite_bready(l_bready),
        .m_axi_lite_bresp(2'b00), .m_axi_lite_arvalid(l_arvalid), .m_axi_lite_arready(l_arready),
        .m_axi_lite_araddr(l_araddr), .m_axi_lite_rvalid(l_rvalid), .m_axi_lite_rready(l_rready),
        .m_axi_lite_rdata(l_rdata), .m_axi_lite_rresp(2'b00),
        .npu_rs1(npu_rs1), .npu_rs2(npu_rs2), .npu_out(npu_out), .npu_start(npu_start),
        .npu_done(npu_done), .npu_funct3(npu_f3), .npu_funct7(npu_f7),
        .npu_dcache_addr(nd_addr), .npu_dcache_wb(nd_wb), .npu_dcache_invalidate(nd_inv),
        .npu_dcache_flush(nd_flush), .npu_dcache_idle(nd_idle), .npu_dcache_done(nd_done));

    icache_axiBus_bridge u_ib (
        .aclk(clk), .aresetn(rst_n), .mem_addr(ib_addr), .rm_rdy(ib_rdy), .req_rm(ib_req),
        .rm_data(ib_data), .rm_success(ib_succ), .rm_complete(ib_cmpl),
        .M_AXI_ARADDR(i_araddr), .M_AXI_ARLEN(), .M_AXI_ARSIZE(), .M_AXI_ARBURST(),
        .M_AXI_ARLOCK(), .M_AXI_ARCACHE(), .M_AXI_ARPROT(), .M_AXI_ARQOS(), .M_AXI_ARUSER(),
        .M_AXI_ARVALID(i_arvalid), .M_AXI_ARREADY(i_arready), .M_AXI_RDATA(i_rdata),
        .M_AXI_RRESP(2'b00), .M_AXI_RLAST(i_rlast), .M_AXI_RVALID(i_rvalid), .M_AXI_RREADY(i_rready));

    dcache_axiBus_bridge u_db (
        .aclk(clk), .aresetn(rst_n), .mem_addr(db_addr), .rm_rdy(db_rm_rdy), .rm_vld(db_rm_vld),
        .rm_data(db_rm_data), .rm_success(db_rm_succ), .rm_complete(db_rm_cmpl),
        .wm_rdy(db_wm_rdy), .wm_vld(db_wm_vld), .wm_data(db_wm_data),
        .wm_success(db_wm_succ), .wm_complete(db_wm_cmpl),
        .M_AXI_AWADDR(d_awaddr), .M_AXI_AWLEN(), .M_AXI_AWSIZE(), .M_AXI_AWBURST(),
        .M_AXI_AWLOCK(), .M_AXI_AWCACHE(), .M_AXI_AWPROT(), .M_AXI_AWQOS(), .M_AXI_AWUSER(),
        .M_AXI_AWVALID(d_awvalid), .M_AXI_AWREADY(d_awready), .M_AXI_WDATA(d_wdata),
        .M_AXI_WSTRB(), .M_AXI_WLAST(d_wlast), .M_AXI_WVALID(d_wvalid), .M_AXI_WREADY(d_wready),
        .M_AXI_BRESP(2'b00), .M_AXI_BVALID(d_bvalid), .M_AXI_BREADY(d_bready),
        .M_AXI_ARADDR(d_araddr), .M_AXI_ARLEN(), .M_AXI_ARSIZE(), .M_AXI_ARBURST(),
        .M_AXI_ARLOCK(), .M_AXI_ARCACHE(), .M_AXI_ARPROT(), .M_AXI_ARQOS(), .M_AXI_ARUSER(),
        .M_AXI_ARVALID(d_arvalid), .M_AXI_ARREADY(d_arready), .M_AXI_RID(4'd0),
        .M_AXI_RDATA(d_rdata), .M_AXI_RRESP(2'b00), .M_AXI_RLAST(d_rlast),
        .M_AXI_RVALID(d_rvalid), .M_AXI_RREADY(d_rready));

    NPU u_npu (
        .clk(clk), .rst_n(rst_n), .rs1_i(npu_rs1), .rs2_i(npu_rs2), .NPU_out(npu_out),
        .NPU_start(npu_start), .NPU_done(npu_done), .funct3_i(npu_f3), .funct7_i(npu_f7),
        .M_AXI_AWADDR(n_awaddr), .M_AXI_AWLEN(n_awlen), .M_AXI_AWSIZE(), .M_AXI_AWBURST(),
        .M_AXI_AWLOCK(), .M_AXI_AWCACHE(), .M_AXI_AWPROT(), .M_AXI_AWQOS(), .M_AXI_AWUSER(),
        .M_AXI_AWVALID(n_awvalid), .M_AXI_AWREADY(n_awready),
        .M_AXI_WDATA(n_wdata), .M_AXI_WSTRB(), .M_AXI_WLAST(n_wlast), .M_AXI_WVALID(n_wvalid),
        .M_AXI_WREADY(n_wready), .M_AXI_BRESP(2'b00), .M_AXI_BVALID(n_bvalid), .M_AXI_BREADY(n_bready),
        .M_AXI_ARADDR(n_araddr), .M_AXI_ARLEN(n_arlen), .M_AXI_ARSIZE(), .M_AXI_ARBURST(),
        .M_AXI_ARLOCK(), .M_AXI_ARCACHE(), .M_AXI_ARPROT(), .M_AXI_ARQOS(), .M_AXI_ARUSER(),
        .M_AXI_ARVALID(n_arvalid), .M_AXI_ARREADY(n_arready), .M_AXI_RID(4'd0),
        .M_AXI_RDATA(n_rdata), .M_AXI_RRESP(2'b00), .M_AXI_RLAST(n_rlast),
        .M_AXI_RVALID(n_rvalid), .M_AXI_RREADY(n_rready),
        .dcache_addr_o(nd_addr), .dcache_wb_o(nd_wb), .dcache_invalidate_o(nd_inv),
        .dcache_flush_o(nd_flush), .dcache_idle_i(nd_idle), .dcache_done_i(nd_done));
endmodule
