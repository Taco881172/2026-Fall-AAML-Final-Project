`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 2025/11/07 00:36:46
// Design Name: 
// Module Name: dcache_pro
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


module dcache_pro(
    input clk,
    input rst_n,
    
	// cpu interface //
	input [31:0] cpu_daddr_i,
	input [8:0]  idx_live_n_i,   // set index of cpu_daddr_i on the next cycle (Backend_top)
    input [31:0]cpu_data_i,
    input [3:0]mask_i,
    input cpu_req_wr,
    input cpu_req_rd,
	output reg [31:0]cpu_data_o,
    output dcache_rdy_o,
	output reg dcache_data_vld_o,
	output reg [1:0]d_exception,
	output hit_o, // combinational hit/miss for this cycle's request -- for the future MEM stage's hit=no-stall/miss=stall logic
	
	// MMU interface
	input invalidate_i,
	input flush_i,
	input writeback_i,
	input clean_all_i,       // fence.i: write back every dirty line (level, held until clean_done_o)
	output clean_done_o,     // one-cycle pulse when the whole-cache writeback walk has finished
	
	// mem interface //
	output reg [31:0] mem_addr,
	// AR, R
    input rm_rdy,
	input [255:0]rm_data,
	input rm_success,
	input rm_complete,
	output reg rm_vld,
	
	// AW, W
	input wm_rdy,
    output reg [255:0]wm_data,
    output reg wm_vld,
    
    //B
    input wm_success,
    input wm_complete 
);  
    
    // cpu valid
	reg data_vld;
	
	// way parameter //
	wire [17:0] tag_0,tag_1;
    reg [1:0]cpu_wr;
    reg [1:0]mem_wr;  
	reg [1:0]wr_vld;
	reg [1:0]wr_dty;
	reg vld_i;
	reg dty_i;
	wire dty_0,dty_1;
    reg [17:0]cache_tag_i;
    reg [8:0]cache_idx_i;
    reg [2:0]cache_ofs_i; 
	reg [3:0]cache_mask;
    reg [31:0]cache_cpu_data_i;
    reg [255:0]cache_mem_data_i;
    wire [17:0]tag_i;
    wire [8:0]idx_i;
    wire [2:0]word_ofs_i;
    reg exception_laf;
    reg exception_saf;
    
    
    wire [31:0]cpu_data_o1,cpu_data_o0;
    wire [255:0]mem_data_o1,mem_data_o0;
	
	// hold signal //
	reg hold_cpu_wr;
    reg [17:0]hold_tag_i;
    reg [8:0]hold_idx_i;
    reg [2:0]hold_word_ofs;
    reg [31:0]hold_data_i;
    reg [3:0]hold_mask;
    reg hold_match0;
    reg hold_match1;
    reg hold_wb;
	reg hold_flush;
	reg [17:0]hold_tag0;
	reg [17:0]hold_tag1;
	
	// decode address
	assign {tag_i, idx_i, word_ofs_i} = cpu_daddr_i[31:2];
	
    // replacement related parameter  //
    wire lru;
	reg do_lru;
    wire is_dty = lru ? dty_1 : dty_0;

    // hit_miss & replacement policy //
    reg data_o_sel;
	wire vld_0,vld_1;
    wire match1 = vld_1 & (tag_i == tag_1);
    wire match0 = vld_0 & (tag_i == tag_0);
	wire match = match0 | match1;
	wire comp_mode = cpu_req_rd | cpu_req_wr;
    wire hit =  comp_mode & match;
    assign hit_o = hit;
	
    
    // FSM parameter //
    parameter IDLE = 0;//000   
	parameter WM = 1;  //001    // 
	parameter WMEND = 2;//010
	parameter RM = 3;   //011
	parameter RMEND = 4;//100
	parameter EXC = 5;  //101
	parameter RECOMP = 6;//110  // Recompare when miss
	parameter CL_SCAN = 7;      // fence.i walk: look for a dirty way at walk_idx
	parameter CL_WM = 8;        // fence.i walk: write that line to memory
	parameter CL_WMEND = 9;     // fence.i walk: wait for the write response, then clear dirty
	parameter CL_DONE = 10;     // fence.i walk: all 512 sets clean
	// Two cycles between IDLE and WM / RM. In IDLE the set index registers
	// (idx_*, below) always move on to the next address, so that they do not
	// depend on this cycle's tag compare; when the access turns out to need the
	// memory, MW1 puts the index back (hold_idx_i) and MW2 gives the data RAM
	// a read cycle at it, as WM expects.
	parameter MW1 = 11;
	parameter MW2 = 12;
	parameter CL_PREP = 13;     // fence.i walk: register dirty flags before CL_SCAN
	reg miss_wm;                // WM (1) or RM (0) after the two cycles

    reg [3:0]cs, ns;

	// fence.i whole-cache writeback walk state
	reg [8:0]walk_idx;
	reg walk_way;
	reg [17:0]walk_tag;
	reg cl_dty0_q, cl_dty1_q;
	wire walk_dty0 = vld_0 & dty_0;
	wire walk_dty1 = vld_1 & dty_1;
	assign clean_done_o = (cs == CL_DONE);

	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			walk_idx  <= 0;
			walk_way  <= 0;
			walk_tag  <= 0;
			cl_dty0_q <= 1'b0;
			cl_dty1_q <= 1'b0;
		end
		else if(cs == IDLE)
			walk_idx <= 0;
		else if(cs == CL_PREP)begin
			cl_dty0_q <= walk_dty0;
			cl_dty1_q <= walk_dty1;
		end
		else if(cs == CL_SCAN)begin
			if(cl_dty0_q | cl_dty1_q)begin
				walk_way <= ~cl_dty0_q;
				walk_tag <= cl_dty0_q ? tag_0 : tag_1;
			end
			else
				walk_idx <= walk_idx + 1;
		end
	end
    //reg skip_wb;
	
	// signal hold //
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			hold_tag0        <= 0;
			hold_tag1        <= 0;
			hold_cpu_wr      <= 0;
			hold_tag_i       <= 0;
			hold_idx_i       <= 0;
			hold_word_ofs	 <= 0;
			hold_data_i      <= 0;
			hold_flush       <= 0;
			hold_wb          <= 0;
			hold_mask        <= 0;
			hold_match0      <= 0;
            hold_match1      <= 0;end
		else if(cs == IDLE)begin 
			hold_tag0        <= tag_0;
			hold_tag1        <= tag_1;
			hold_cpu_wr      <=  cpu_req_wr;
            hold_tag_i       <=  tag_i;
            hold_idx_i       <=  idx_i;
            hold_word_ofs    <=  word_ofs_i;
            hold_data_i      <=  cpu_data_i;
			hold_flush       <=  flush_i;
            hold_wb          <=  writeback_i;
            hold_mask        <=  mask_i; 
            hold_match0      <= match0;
            hold_match1      <= match1;end
    end
    
    always@(posedge clk)begin
        if(cs == IDLE) miss_wm <= (flush_i | writeback_i) | is_dty;
    end

    // state control //
    always@(posedge clk or negedge rst_n)begin //state update
        if(!rst_n)
            cs <= IDLE;
        else
            cs <= ns;
    end
    
	// state transfer //
    always@(*)begin
        ns = IDLE;
		case(cs)
			IDLE :  if(clean_all_i)
						ns = CL_PREP;
					else if(flush_i | writeback_i)begin
						ns = (match1 & dty_1 | match0 & dty_0) ? MW1 : IDLE;
					end
					else if(invalidate_i | hit | !comp_mode ) begin
						ns = IDLE;
					end
					else
						ns = MW1;     // then WM if the victim is dirty, else RM
			MW1 :	ns = MW2;
			MW2 :	ns = miss_wm ? WM : RM;
			WM : 	if(wm_rdy)
						ns = WMEND;
					else
						ns = WM;
			WMEND: 	if(wm_complete & wm_success)begin //update cache block&status
						ns = (hold_wb | hold_flush) ? IDLE : RM;
					end
				    else if(wm_complete & ~wm_success)
				        ns = IDLE;
					else
						ns = WMEND;
			RM : 	if(rm_rdy)
						ns = RMEND;
					else
						ns = RM;
			RMEND : if(rm_complete)begin
						ns = rm_success ? RECOMP : IDLE;
					end
					else 
						ns = RMEND;
			RECOMP: begin
			            ns = IDLE;
			        end
			CL_PREP: ns = CL_SCAN;
			CL_SCAN:if(cl_dty0_q | cl_dty1_q)
						ns = CL_WM;
					else if(walk_idx == 9'd511)
						ns = CL_DONE;
					else
						ns = CL_PREP;
			CL_WM : if(wm_rdy)
						ns = CL_WMEND;
					else
						ns = CL_WM;
			CL_WMEND: if(wm_complete)   // rescan the same set: the other way may be dirty too
						ns = CL_PREP;
					else
						ns = CL_WMEND;
			CL_DONE: ns = IDLE;
			default:ns = IDLE;
		endcase
	end

    always@(*)begin
		data_vld = 0;
        do_lru = 0;
        vld_i = 0;
        wr_vld = 2'b00;
        cpu_wr = 2'b00;
        dty_i = 0;
        wr_dty = 2'b00;
        mem_wr = 2'b00;
        {exception_saf,exception_laf} = 0;
		case(cs)
			IDLE :  if(flush_i | writeback_i)begin
						wr_vld = flush_i ? {match1& ~dty_1,match0& ~dty_0} : 2'b00;
						data_vld = ns == IDLE;
					end
					else if(invalidate_i) begin
                        wr_vld = {match1,match0};
						wr_dty = {match1,match0};
						data_vld = 1;
					end
					// else if(writeback_i) begin
						// ns = (match1 & dty_1 | match0 & dty_0) ? WM : IDLE;
					// end
					else if(hit)begin
						do_lru = 1;
						cpu_wr = {cpu_req_wr & match1,cpu_req_wr & match0};
						dty_i = cpu_req_wr;
						wr_dty = cpu_wr;
						data_vld = 1;
					end
			WMEND: 	if(wm_complete & wm_success)begin //update cache block&status
						wr_dty = (hold_wb | hold_flush) ? {hold_match1, hold_match0} : {lru, ~lru};//lru ? 2'b10 : 2'b01;
						wr_vld = {hold_match1 & hold_flush, hold_match0 & hold_flush};
						//dty_i = 0;
						data_vld = ns == IDLE;
					end
				    else if(wm_complete & ~wm_success)
				        {exception_saf,exception_laf} = {hold_cpu_wr,~hold_cpu_wr};
			RMEND : if(rm_complete & rm_success)begin
					    mem_wr = {lru, ~lru};//lru ? 2'b10 : 2'b01;
						wr_dty = mem_wr;
						wr_vld = mem_wr;
						vld_i = 1;
					end
				    else if(rm_complete & ~rm_success)
				        {exception_saf,exception_laf} = {hold_cpu_wr,~hold_cpu_wr};
			CL_WMEND: if(wm_complete)   // clear dirty even on a failed write, so the walk always terminates
						wr_dty = {walk_way, ~walk_way};
			RECOMP: begin
                        //cpu_wr = {(hold_tag_i == tag_1) & hold_cpu_wr, (hold_tag_i == tag_0) & hold_cpu_wr};
                        cpu_wr = {lru & hold_cpu_wr, ~lru & hold_cpu_wr};
                        do_lru = 1;
                        dty_i  = hold_cpu_wr;
                        wr_dty = cpu_wr;
						data_vld = 1;
			        end            
		endcase
	end
	
	always@(posedge clk or negedge rst_n)begin
	   if(!rst_n)begin
            d_exception <= 0;
	   end
	   else begin
	       d_exception <= {exception_saf,exception_laf};
	   end
	end

    
	// Define cache input
	always@(*)begin
		cache_ofs_i = (cs == IDLE) ? word_ofs_i : hold_word_ofs;
		if(cs == IDLE)begin
			cache_tag_i = tag_i;
			cache_idx_i = idx_i;
			cache_mask = mask_i;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = cpu_data_i;end
		else if(cs == WM || cs == MW1 || cs == MW2)begin //RO cache, tag & data
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end
		else if(cs == WMEND)begin
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_mem_data_i = rm_data;
			cache_mask = 0;
			cache_cpu_data_i = 0;end
		else if(cs == RM)begin
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_mem_data_i = rm_data;
			cache_mask = 0;
			cache_cpu_data_i = 0;end
		else if(cs == RMEND)begin
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end	
		else if(cs == CL_PREP || cs == CL_SCAN || cs == CL_WM || cs == CL_WMEND)begin
			cache_tag_i = walk_tag;
			cache_idx_i = walk_idx;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end
		else if(cs == RECOMP)begin
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_mask = hold_mask;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = hold_data_i;end
		else begin
			cache_tag_i = 0;
			cache_idx_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end	
	end
	
	
	// WM/RM setting
	always@(*)begin
       rm_vld = 0;
       wm_vld = 0;
       wm_data = 0;
       mem_addr = 0;
	   if(cs == WM)begin
	       wm_vld = 1;
			if(hold_flush | hold_wb)begin
			   wm_data = hold_match1 ? mem_data_o1 : mem_data_o0;
			   //mem_addr = {hold_match1 ? tag_1 : tag_0, hold_idx_i,5'd0};
			   mem_addr = {hold_match1 ? hold_tag1 : hold_tag0, hold_idx_i,5'd0};
			end
			else begin
			   wm_data = lru ? mem_data_o1 : mem_data_o0;
			   //mem_addr = {lru? tag_1 : tag_0, hold_idx_i,5'd0};
			   mem_addr = {lru? hold_tag1 : hold_tag0, hold_idx_i,5'd0};
			end
	   end
	   else if(cs == CL_WM)begin
	       wm_vld = 1;
	       wm_data = walk_way ? mem_data_o1 : mem_data_o0;
	       mem_addr = {walk_tag, walk_idx, 5'd0};
	   end
	   else if(cs == RM)begin
	       rm_vld = 1;
	       mem_addr = {hold_tag_i,hold_idx_i,5'd0};
	   end
    end

	// output logic
    assign dcache_rdy_o = (cs == IDLE);
    
    // always@(posedge clk or negedge rst_n)begin
        // if(!rst_n)
            // data_o_sel <= 0;
        // else 
			// data_o_sel <= match1;
    // end
    
    always@(*)begin
            cpu_data_o = match1 ? cpu_data_o1 : cpu_data_o0;
    end
	
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)
			dcache_data_vld_o <= 0;
		else
			dcache_data_vld_o <= data_vld; 
	end
    

    
    // Stores write the data arrays one cycle late (75 MHz): the hit way of a
    // store came out of the tag compare too late to also drive the block RAM
    // write enables in the same cycle. The write lands at the next clock edge
    // from these registers. A read of the same set on that cycle (a load, or
    // the line read for a write-back) gets the new bytes from SDPBRAMD's
    // bypass; later reads see them in the RAM. The dirty/valid/LRU bits are
    // still written on the hit cycle itself. The cycle after a store is
    // always IDLE (a hit stays in IDLE, RECOMP goes to IDLE), so no refill
    // (mem_wr, RMEND) competes for the write port.
    reg [1:0]  st_we;
    reg [8:0]  st_idx;
    reg [2:0]  st_ofs;
    reg [3:0]  st_mask;
    reg [31:0] st_data;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) st_we <= 2'b00;
        else        st_we <= cpu_wr;
    end
    always @(posedge clk) begin
        st_idx  <= cache_idx_i;
        st_ofs  <= cache_ofs_i;
        st_mask <= cache_mask;
        st_data <= cache_cpu_data_i;
    end

    // instance construction //
    // The set index drives every array (about 360 loads): the timing path
    // address -> tags -> hit -> stall spent most of its time in that one net.
    // Each group of arrays gets its own copy of the index mux (dont_touch, so
    // synthesis does not merge them back).
    function [8:0] idx_of;
        input [3:0] st;
        input [8:0] i_live, i_hold, i_walk;
        begin
            if (st == IDLE)                                                  idx_of = i_live;
            else if (st == CL_PREP || st == CL_SCAN || st == CL_WM || st == CL_WMEND) idx_of = i_walk;
            else if (st == WM || st == WMEND || st == RM || st == RMEND || st == RECOMP ||
                     st == MW2)                                              idx_of = i_hold;
            else                                                             idx_of = 9'd0;
        end
    endfunction
    // The index is kept in registers (90 MHz): select -> index mux -> the
    // arrays' address pins took about 4 ns of the cycle before the tags were
    // even read. idx_n is what the arrays must see on the next cycle:
    //   from IDLE               the next live index (idx_live_n_i), whatever
    //                           this cycle's compare says (see MW1); 0 when a
    //                           fence.i walk starts
    //   MW1, MW2                the index of the access being served
    //   WM .. RECOMP            that index, or the next live one when the
    //                           access ends (next state IDLE)
    //   CL_*                    the walk index after this edge
    // Five copies, one per group of arrays, as before. A simulation-only
    // check compares them with idx_of() every cycle but MW1, where the arrays
    // are not used.
    wire [8:0] walk_idx_p1 = walk_idx + 9'd1;
    wire       cl_dty_any  = cl_dty0_q | cl_dty1_q;
    function [8:0] calc_idx_n;
        input [3:0] st;
        input       clean_all, wm_comp, wm_succ, h_wb, h_fl, rm_comp, rm_succ, cl_dty;
        input [8:0] i_live_n, i_hold, i_walk, i_walk_p1;
        begin
            case (st)
                IDLE:     calc_idx_n = clean_all ? 9'd0 : i_live_n;
                MW1, MW2,
                WM, RM:   calc_idx_n = i_hold;
                WMEND:    calc_idx_n = (wm_comp & (~wm_succ | h_wb | h_fl)) ? i_live_n : i_hold;
                RMEND:    calc_idx_n = (rm_comp & ~rm_succ) ? i_live_n : i_hold;
                RECOMP,
                CL_DONE:  calc_idx_n = i_live_n;
                CL_PREP,
                CL_WM,
                CL_WMEND: calc_idx_n = i_walk;
                CL_SCAN:  calc_idx_n = cl_dty ? i_walk : i_walk_p1;
                default:  calc_idx_n = 9'd0;
            endcase
        end
    endfunction
    (* dont_touch = "true" *) reg  [8:0] idx_t0, idx_t1, idx_d0, idx_d1, idx_l;
    (* dont_touch = "true" *) wire [8:0] idx_n_fab = calc_idx_n(
        cs, clean_all_i, wm_complete, wm_success, hold_wb, hold_flush,
        rm_complete, rm_success, cl_dty_any, idx_live_n_i, hold_idx_i, walk_idx, walk_idx_p1);
    (* dont_touch = "true" *) wire [8:0] idx_n_b0 = calc_idx_n(
        cs, clean_all_i, wm_complete, wm_success, hold_wb, hold_flush,
        rm_complete, rm_success, cl_dty_any, idx_live_n_i, hold_idx_i, walk_idx, walk_idx_p1);
    (* dont_touch = "true" *) wire [8:0] idx_n_b1 = calc_idx_n(
        cs, clean_all_i, wm_complete, wm_success, hold_wb, hold_flush,
        rm_complete, rm_success, cl_dty_any, idx_live_n_i, hold_idx_i, walk_idx, walk_idx_p1);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            idx_t0 <= 9'd0; idx_t1 <= 9'd0; idx_d0 <= 9'd0; idx_d1 <= 9'd0; idx_l <= 9'd0;
        end else begin
            idx_t0 <= idx_n_fab; idx_t1 <= idx_n_fab; idx_d0 <= idx_n_fab; idx_d1 <= idx_n_fab; idx_l <= idx_n_fab;
        end
    end
// synthesis translate_off
`ifndef SYNTHESIS
    wire [8:0] idx_ref = idx_of(cs, idx_i, hold_idx_i, walk_idx);
    always @(posedge clk) begin
        if (rst_n && cs != MW1 && (idx_t0 !== idx_ref || idx_t1 !== idx_ref || idx_d0 !== idx_ref ||
                      idx_d1 !== idx_ref || idx_l !== idx_ref)) begin
            $display("dcache_pro: registered index %0d differs from %0d (cs %0d) at %0t",
                     idx_l, idx_ref, cs, $time);
            $fatal;
        end
    end
`endif
// synthesis translate_on
    lru_1b lru_arr(clk, do_lru, idx_l, lru);
	
    way_32Bx512 way0(
        .clk(clk),
        .cpu_wr(st_we[0]),
        .mem_wr(mem_wr[0]),
		.wr_vld(wr_vld[0]),
		.wr_dty(wr_dty[0]),
		.vld_i(vld_i),
		.dty_i(dty_i),
        .mask(st_mask),
        .tag_i(cache_tag_i),
.index(idx_d0),
        .tag_index(idx_t0),
        .tag_index_n(idx_n_b0),
        .word_offset(cache_ofs_i),
        .wr_index(st_idx),
        .wr_offset(st_ofs),
        .cpu_data_i(st_data),
        .mem_data_i(cache_mem_data_i),
        .cpu_data_o(cpu_data_o0),
        .mem_data_o(mem_data_o0),
        .vld_o(vld_0),
        .dty_o(dty_0),
        .tag_o(tag_0)
    );
    
    way_32Bx512 way1(
        .clk(clk),
        .cpu_wr(st_we[1]),
        .mem_wr(mem_wr[1]),
		.wr_vld(wr_vld[1]),
		.wr_dty(wr_dty[1]),
		.vld_i(vld_i),
		.dty_i(dty_i),
        .mask(st_mask),
        .tag_i(cache_tag_i),
.index(idx_d1),
        .tag_index(idx_t1),
        .tag_index_n(idx_n_b1),
        .word_offset(cache_ofs_i),
        .wr_index(st_idx),
        .wr_offset(st_ofs),
        .cpu_data_i(st_data),
        .mem_data_i(cache_mem_data_i),
        .cpu_data_o(cpu_data_o1),
        .mem_data_o(mem_data_o1),
        .vld_o(vld_1),
        .dty_o(dty_1),
        .tag_o(tag_1)
    );
// synthesis translate_off
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_n && cs != MW1 &&
            ((vld_0 && tag_0 !== way0.t_arr.ref_ram[idx_t0]) ||
             (vld_1 && tag_1 !== way1.t_arr.ref_ram[idx_t1]))) begin
            $display("dcache_pro: BRAM tag mismatch at idx=%0d cs=%0d time=%0t",
                     idx_t0, cs, $time);
            $fatal;
        end
    end
`endif
// synthesis translate_on
endmodule
