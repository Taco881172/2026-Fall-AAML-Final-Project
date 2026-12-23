#!/bin/bash
# Checks the SYNTHESIZED NPU against the RTL, before a bitstream goes to the board.
#
# The co-simulation (sw/host, Verilator) runs the RTL sources. Vivado's netlist
# can differ from them: in Dec 2026 it packed the registers around a 20x33
# multiplier into two cascaded DSP48E1s and dropped the A registers of the
# second one, which the board showed and no RTL simulation could.
#
# What this does:
#   1. runs the co-simulation self-tests with short jobs and records every NPU
#      input and output, cycle by cycle (NPU_VEC_DUMP, NPU_SELFTEST_SMALL)
#   2. exports the NPU cell of a synthesis checkpoint as a gate-level netlist
#   3. replays the recorded inputs into the netlist with xsim and compares the
#      outputs with the recorded ones
#
# usage: tools/netlist_replay/run.sh [synth checkpoint] [work dir]
#   default checkpoint: build/hw/SoC/SoC.runs/synth_1/SoC.dcp
#   default work dir:   build/netlist_replay
# needs: `make -C sw/host cosim` done, vivado on the PATH. About 15 minutes.
# Use the checkpoint of synth_1, not a routed one: after place and route the
# cell boundary is no longer the module's port list.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
DCP=${1:-$ROOT/build/hw/SoC/SoC.runs/synth_1/SoC.dcp}
WORK=${2:-$ROOT/build/netlist_replay}
COSIM=${COSIM:-$ROOT/build/host/host_cosim}
MODEL=$ROOT/sw/models/bert_medium_int8.tflite
command -v vivado > /dev/null || { echo "vivado is not on the PATH"; exit 2; }
VBIN=$(dirname "$(readlink -f "$(command -v vivado)")")
[ -x "$COSIM" ] || { echo "no $COSIM (run: make -C sw/host cosim)"; exit 2; }
[ -f "$DCP" ] || { echo "no checkpoint $DCP"; exit 2; }
mkdir -p "$WORK" && cd "$WORK" || exit 2

echo ">> recording vectors from the co-simulation"
# fc is split into the random jobs and the three outer-product cases, so that
# the longest replay is not one long simulation (NPU_SELFTEST_FC_PART)
for t in ln:6 ln1p:8 fc.jobs:5 fc.1:5 fc.2:5 fc.5:5 ew:12 mat:8 attn:4; do
  n=${t%%:*}; c=${t##*:}; kind=${n%%.*}; part=${n#*.}
  if [ "$part" = "$n" ]; then unset NPU_SELFTEST_FC_PART; else export NPU_SELFTEST_FC_PART=$part; fi
  NPU_SELFTEST_SMALL=1 NPU_VEC_DUMP=$WORK/vec_$n.txt "$COSIM" "$MODEL" --selftest-$kind $c --dc-dirty 20 > cosim_$n.log 2>&1
  grep -q 'ALL PASS' cosim_$n.log || { echo "co-simulation self-test $n failed, see $WORK/cosim_$n.log"; exit 2; }
done

echo ">> exporting the NPU netlist of $DCP"
vivado -mode batch -nolog -nojournal -source "$HERE/export.tcl" -tclargs "$DCP" "$WORK/npu_net.v" > export.log 2>&1 \
  || { echo "export failed, see $WORK/export.log"; exit 2; }

echo ">> compiling"
rm -rf xsim.dir
"$VBIN/xvlog" npu_net.v "$HERE/tb_replay.v" > xvlog.log 2>&1
"$VBIN/xelab" -L unisims_ver tb glbl -s replay > xelab.log 2>&1 \
  || { echo "elaboration failed, see $WORK/xelab.log"; exit 2; }

echo ">> replaying (nine simulations in parallel)"
for n in ln ln1p fc.jobs fc.1 fc.2 fc.5 ew mat attn; do
  # a copy of the snapshot each: runs that share one pick up each other's arguments
  rm -rf run_$n && mkdir run_$n && cp -r xsim.dir run_$n/xsim.dir
  ( cd run_$n && "$VBIN/xsim" replay -R -testplusarg vec=$WORK/vec_$n.txt > ../xsim_$n.log 2>&1 ) &
done
wait
status=0
for n in ln ln1p fc.jobs fc.1 fc.2 fc.5 ew mat attn; do
  r=$(grep -E 'RESULT' xsim_$n.log | head -1)
  echo "$n: ${r:-no result, see $WORK/xsim_$n.log}"
  echo "$r" | grep -q 'mismatching_cycles=0 ' || status=1
done
[ $status -eq 0 ] && echo "netlist replay: ALL MATCH" || echo "netlist replay: MISMATCH (first lines: grep MISMATCH $WORK/xsim_*.log)"
exit $status
