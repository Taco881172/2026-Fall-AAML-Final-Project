#!/bin/bash
# Whole-SoC simulation (Verilator) of hw/srcs: the real CPU, NPU and cache
# bridges run the firmware image build/sw/main.bin from the bootloader on,
# through the menu's 't' (all public samples), and print the UART output.
#   usage: tools/soc_sim/run.sh [max cycles] [read latency]   > log
# Compare the @N lines (node checksums) with a board log of the same firmware.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
I=$ROOT/hw/srcs/sources_1/imports
OBJ=$ROOT/build/soc_sim
# BootROM.v reads ../../../../boot/boot.hex: run from $OBJ/r/a/b/c
mkdir -p "$OBJ/r/a/b/c" "$OBJ/boot"
cp "$ROOT/build/boot/boot.hex" "$OBJ/boot/"
if [ ! -x "$OBJ/Vtb_soc" ] || [ -n "$(find "$ROOT/hw/srcs" "$HERE" -newer "$OBJ/Vtb_soc" -name '*.v' -o -newer "$OBJ/Vtb_soc" -name '*.cpp' | head -1)" ]; then
  CPU_SRCS=$(ls "$I"/*.v "$I"/*.sv 2>/dev/null | grep -v '/SoC.v$')
  verilator --cc --exe --build -j 8 -O3 --x-assign fast --x-initial fast -Wno-fatal \
    -Wno-lint -Wno-style -Wno-WIDTH -Wno-TIMESCALEMOD -Wno-MULTIDRIVEN \
    --top-module tb_soc --Mdir "$OBJ" "+incdir+$ROOT/hw/srcs/sources_1" "+incdir+$I" "$HERE/tb_soc.v" "$ROOT/hw/srcs/NPU.v" "$ROOT/hw/srcs/npu_fc.v" \
    $CPU_SRCS "$HERE/main.cpp" -CFLAGS -O2 > "$OBJ/build.log" 2>&1 || { tail -30 "$OBJ/build.log" >&2; exit 2; }
fi
cd "$OBJ/r/a/b/c"
exec "$OBJ/Vtb_soc" "$ROOT/build/sw/main.bin" "${1:-400000000}" "${2:-40}"
