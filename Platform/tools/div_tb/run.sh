#!/bin/bash
# Divider.v against a C reference: random and corner-case DIV / DIVU / REM /
# REMU, operands changed after the start cycle, done checked to be one cycle.
#   usage: tools/div_tb/run.sh [divides] [seed]      (seconds)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OBJ=$ROOT/build/div_tb
mkdir -p "$OBJ"
verilator --cc --exe --build -j 4 -O2 -Wno-fatal -Wno-lint -Wno-style -Wno-WIDTH \
  --top-module Divider --Mdir "$OBJ" "$ROOT/hw/srcs/sources_1/imports/Divider.v" \
  "$HERE/main.cpp" > "$OBJ/build.log" 2>&1 || { tail -20 "$OBJ/build.log"; exit 2; }
"$OBJ/VDivider" "${1:-2000000}" "${2:-7}"
