# usage: vivado -mode batch -source export.tcl -tclargs <dcp> <out.v>
open_checkpoint [lindex $argv 0]
write_verilog -mode funcsim -force -cell [get_cells MMIO_i/NPU_0] -rename_top npu_net [lindex $argv 1]
