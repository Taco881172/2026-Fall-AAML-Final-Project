#!/bin/bash
# run_impl.sh：在 repo 的副本跑 Vivado 合成 + 實作（不燒錄），不會蓋掉 Platform/build 裡現有的 bitstream 與報告。
#
# 結構：
#   1. 把目前工作樹複製到 ~/projects/aaml/hw-work/<tag>
#   2. 在副本設定時脈（platform_config.h）與實作策略（build_SoC.tcl 的 impl_1）
#   3. 跑 build_SoC.tcl，再用 analysis/timing_paths.tcl 抓 slack 分布
# 用法：analysis/hw/run_impl.sh <tag> <MHz> [impl strategy，預設 Vivado 預設值]
set -euo pipefail
SRC=$(cd "$(dirname "$0")/../.." && pwd)
TAG=$1; MHZ=$2; STRATEGY=${3:-}
WORK=$HOME/projects/aaml/hw-work/$TAG
source /tools/Xilinx/Vivado/2024.1/settings64.sh

# ---- 1. 副本，並編 bootloader（build_SoC.tcl 把 boot.hex 放進 BootROM；
#         沒有它 Vivado 只給 CRITICAL WARNING，板子收不到 SYNC）----
mkdir -p "$WORK"
rsync -a --delete --exclude .git --exclude analysis --exclude 'Platform/build/hw' \
      --exclude 'Platform/build/sw' --exclude 'Platform/build/reports' "$SRC/" "$WORK/"
cd "$WORK/Platform"
make -C hw/boot all BUILD_DIR="$WORK/Platform/build/boot" > /dev/null
test -s build/boot/boot.hex

# ---- 2. 時脈與策略 ----
sed -i "s/^#define PLATFORM_CLOCK_HZ .*/#define PLATFORM_CLOCK_HZ ${MHZ}000000u/" sw/app/platform_config.h
grep -n 'define PLATFORM_CLOCK_HZ' sw/app/platform_config.h
if [ -n "$STRATEGY" ]; then
  sed -i "s/^launch_runs impl_1 /set_property strategy $STRATEGY [get_runs impl_1]\nlaunch_runs impl_1 /" hw/build_SoC.tcl
fi

# ---- 3. 合成、實作、slack 分布 ----
mkdir -p build/hw && cd build/hw
start=$(date +%s)
vivado -mode batch -source ../../hw/build_SoC.tcl -notrace -nolog -nojournal > "$WORK/vivado.log" 2>&1 || true
echo "vivado: $(( ($(date +%s) - start) / 60 )) min"
cd "$WORK/Platform"
awk '/WNS\(ns\)/ {getline; getline; print "WNS(all clocks) " $1; exit}' build/reports/post_route_timing_summary.rpt
vivado -mode batch -nolog -nojournal -source "$SRC/analysis/timing_paths.tcl" \
       -tclargs build/hw/SoC/SoC.runs/impl_1/SoC_routed.dcp "$WORK/paths.csv" > /dev/null 2>&1
echo "endpoints with slack < 1.6 ns: $(($(wc -l < "$WORK/paths.csv") - 1))"
sort -t, -k1 -g "$WORK/paths.csv" | head -n 6 | cut -c1-220
