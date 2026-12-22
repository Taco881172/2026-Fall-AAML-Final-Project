`timescale 1ns/1ps
// Replays a per-cycle vector file recorded from the Verilator co-simulation
// (NPU_VEC_DUMP) against a synthesized NPU netlist and compares the outputs.
module tb;
    reg clk = 0, rst_n = 0;
    reg [31:0] rs1 = 0, rs2 = 0, rdata = 0, f7 = 0;
    reg [3:0]  f3 = 0;
    reg start = 0, awready = 0, wready = 0, bvalid = 0, arready = 0, rvalid = 0, rlast = 0;
    reg dc_idle = 1, dc_done = 0;
    wire [31:0] out, awaddr, wdata, araddr, dc_addr;
    wire [7:0]  awlen, arlen;
    wire done, awvalid, wvalid, wlast, bready, arvalid, rready, wb, inv, fl;
    npu_net dut (
        .clk(clk), .rst_n(rst_n), .rs1_i(rs1), .rs2_i(rs2), .NPU_out(out),
        .NPU_start(start), .NPU_done(done), .funct3_i(f3), .funct7_i(f7),
        .M_AXI_AWADDR(awaddr), .M_AXI_AWLEN(awlen), .M_AXI_AWVALID(awvalid), .M_AXI_AWREADY(awready),
        .M_AXI_WDATA(wdata), .M_AXI_WLAST(wlast), .M_AXI_WVALID(wvalid), .M_AXI_WREADY(wready),
        .M_AXI_BRESP(2'b00), .M_AXI_BVALID(bvalid), .M_AXI_BREADY(bready),
        .M_AXI_ARADDR(araddr), .M_AXI_ARLEN(arlen), .M_AXI_ARVALID(arvalid), .M_AXI_ARREADY(arready),
        .M_AXI_RID(4'd0), .M_AXI_RDATA(rdata), .M_AXI_RRESP(2'b00), .M_AXI_RLAST(rlast),
        .M_AXI_RVALID(rvalid), .M_AXI_RREADY(rready),
        .dcache_addr_o(dc_addr), .dcache_wb_o(wb), .dcache_invalidate_o(inv), .dcache_flush_o(fl),
        .dcache_idle_i(dc_idle), .dcache_done_i(dc_done));

    integer fd, n, cyc = 0, bad = 0, shown = 0, limit = 0, first_bad = -1;
    reg [31:0] i_flags, i_f3, e_flags, e_out, e_awaddr, e_awlen, e_wdata, e_araddr, e_arlen, e_dcaddr;
    reg [1023:0] path;
    // BREADY is a constant 1 in the RTL and is tied off outside the NPU cell
    wire [9:0] o_flags = {fl, inv, wb, rready, arvalid, 1'b1, wlast, wvalid, awvalid, done};
    reg miss, dc_miss, dc_seen = 0;
    integer k, dc_shown = 0;
    initial begin
        if (!$value$plusargs("vec=%s", path)) begin $display("no +vec="); $finish; end
        if (!$value$plusargs("limit=%d", limit)) limit = 0;
        fd = $fopen(path, "r");
        if (fd == 0) begin $display("cannot open vector file"); $finish; end
        #200;                         // past the global set/reset
        clk = 1; #5; clk = 0; #1; rst_n = 1; #4;
        // The NPU leaves reset one cycle after rst_n (NPU.v, n_rst_n): idle
        // cycles before the first instruction, as in sw/host/npu_cosim.cc.
        repeat (4) begin #5; clk = 1; #5; clk = 0; end
        while (!$feof(fd) && (limit == 0 || cyc < limit)) begin
            n = $fscanf(fd, "%h %h %h %h %h %h %h %h %h %h %h %h %h %h\n",
                        i_flags, i_f3, f7, rs1, rs2, rdata,
                        e_flags, e_out, e_awaddr, e_awlen, e_wdata, e_araddr, e_arlen, e_dcaddr);
            if (n != 14) begin $display("short line at cycle %0d (n=%0d)", cyc, n); $finish; end
            f3 = i_f3[3:0];
            {dc_done, dc_idle, rlast, rvalid, arready, bvalid, wready, awready, start} = i_flags[8:0];
            #5; clk = 1; #5; clk = 0;
            // control outputs always; data outputs when their valid is set
            miss = (o_flags !== e_flags[9:0]);
            if (done    && out     !== e_out)     miss = 1;
            if (awvalid && (awaddr !== e_awaddr || awlen !== e_awlen[7:0])) miss = 1;
            if (wvalid  && wdata   !== e_wdata)   miss = 1;
            if (arvalid && (araddr !== e_araddr || arlen !== e_arlen[7:0])) miss = 1;
            // the cache-line address: bits the SoC does not use are trimmed
            // from the cell (they read as Z), so only driven bits are compared
            dc_miss = 0;
            if (wb || inv || fl) begin
                for (k = 0; k < 32; k = k + 1)
                    if (dc_addr[k] !== 1'bz && dc_addr[k] !== e_dcaddr[k]) dc_miss = 1;
                if (dc_miss && dc_shown < 2) begin
                    dc_shown = dc_shown + 1;
                    $display("DCADDR cycle=%0d got=%h want=%h", cyc, dc_addr, e_dcaddr);
                end
                if (!dc_seen) begin dc_seen = 1; $display("DCADDR sample got=%h want=%h", dc_addr, e_dcaddr); end
            end
            if (dc_miss) miss = 1;
            if (miss) begin
                bad = bad + 1;
                if (first_bad < 0) first_bad = cyc;
                if (shown < 4) begin
                    shown = shown + 1;
                    $display("MISMATCH cycle=%0d flags=%h/%h out=%h/%h aw=%h/%h w=%h/%h ar=%h/%h",
                             cyc, o_flags, e_flags[9:0], out, e_out, awaddr, e_awaddr, wdata, e_wdata, araddr, e_araddr);
                end
            end
            cyc = cyc + 1;
        end
        $display("RESULT cycles=%0d mismatching_cycles=%0d first=%0d", cyc, bad, first_bad);
        $finish;
    end
endmodule
