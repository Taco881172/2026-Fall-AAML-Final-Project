# timing_paths.tcl：只讀打開 routed checkpoint，列出 CPU/NPU 時脈（80 MHz）上 slack 小的 setup path。
# 每個終點只取最差的一條（-nworst 1），輸出 CSV：slack、logic levels、起點、終點。
#   85 MHz 要 slack >= 0.735 ns，90 MHz 要 >= 1.389 ns（以目前 12.5 ns 的結果推算）
# 用法：vivado -mode batch -nolog -nojournal -source analysis/timing_paths.tcl -tclargs <dcp> <out.csv>
set dcp [lindex $argv 0]
set out [lindex $argv 1]
open_checkpoint $dcp
set paths [get_timing_paths -group clk_out2_MMIO_clk_wiz_0_1 -setup -max_paths 20000 -nworst 1 -slack_lesser_than 1.6]
set f [open $out w]
puts $f "slack,levels,datapath,start,end"
foreach p $paths {
    puts $f "[get_property SLACK $p],[get_property LOGIC_LEVELS $p],[get_property DATAPATH_DELAY $p],[get_property STARTPOINT_PIN $p],[get_property ENDPOINT_PIN $p]"
}
close $f
puts "paths: [llength $paths]"
