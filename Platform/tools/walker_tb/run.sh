#!/bin/bash
# The NPU's D-cache walker (hw/srcs/NPU.v) against the CPU's real D-cache
# (dcache_pro.v and its parts, unchanged), with Backend_top's one-cycle
# request register in between: random CPU reads and writes (many lines
# dirty, three times the cache size), NPU clean / prepare ranges, every CPU
# read checked against what it must see and DDR checked after every range.
# The co-simulation's D-cache model (sw/host/npu_cosim.cc) is only a model:
# run this after any change to the walker or to the D-cache.
#   usage: tools/walker_tb/run.sh [rounds] [seeds...]     (about a minute)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
I=$ROOT/hw/srcs/sources_1/imports
OBJ=$ROOT/build/walker_tb
ROUNDS=${1:-300}; shift || true
SEEDS=${*:-7 11 23 99 1234}
mkdir -p "$OBJ"
verilator --cc --exe --build -j 8 -O2 --x-assign fast --x-initial fast -Wno-fatal \
  -Wno-lint -Wno-style -Wno-WIDTH -Wno-TIMESCALEMOD -y "$I" --top-module tb_top \
  --Mdir "$OBJ" "$HERE/tb_top.v" "$ROOT/hw/srcs/NPU.v" "$ROOT/hw/srcs/npu_fc.v" \
  "$I/DistributedRAM.v" "$I/dcache_pro.v" "$HERE/main.cpp" > "$OBJ/build.log" 2>&1 \
  || { tail -20 "$OBJ/build.log"; exit 2; }
status=0
for s in $SEEDS; do
  timeout 900 "$OBJ/Vtb_top" "$ROUNDS" "$s" | tail -1 | sed "s/^/seed $s: /"
  [ "${PIPESTATUS[0]}" -eq 0 ] || status=1
done
[ $status -eq 0 ] && echo "walker testbench: ALL PASS" || echo "walker testbench: FAIL"
exit $status
