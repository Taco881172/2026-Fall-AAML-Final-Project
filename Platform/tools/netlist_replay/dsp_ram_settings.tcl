# usage: vivado -mode batch -source dsp_ram_settings.tcl -tclargs <dcp> <out file>
# Diff the output of two builds: a DSP48E1 whose AREG/BREG/MREG/PREG or cascade
# setting changed deserves a look before the bitstream goes to the board.
# One line per DSP48E1 / block RAM of the NPU with the settings that decide its latency.
open_checkpoint [lindex $argv 0]
set f [open [lindex $argv 1] w]
proc drv {pin} {
  set n [get_nets -quiet -of [get_pins -quiet $pin]]
  if {$n eq ""} { return "-" }
  if {[string match *const0* $n]} { return 0 }
  if {[string match *const1* $n]} { return 1 }
  return "s"
}
foreach c [lsort [get_cells -hier -filter {REF_NAME == DSP48E1 && NAME =~ MMIO_i/NPU_0/*}]] {
  set line "DSP [get_property NAME $c]"
  foreach p {A_INPUT B_INPUT AREG ACASCREG BREG BCASCREG CREG DREG ADREG MREG PREG} { append line " $p=[get_property $p $c]" }
  puts $f $line
}
foreach c [lsort [get_cells -hier -filter {REF_NAME =~ RAMB* && NAME =~ MMIO_i/NPU_0/*}]] {
  puts $f "RAM [get_property NAME $c] [get_property REF_NAME $c] DOA_REG=[get_property DOA_REG $c] DOB_REG=[get_property DOB_REG $c] REGCEA=[drv $c/REGCEAREGCE] REGCEB=[drv $c/REGCEB]"
}
close $f
