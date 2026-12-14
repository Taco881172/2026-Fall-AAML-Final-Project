#!/bin/bash
# run_breakdown.sh：在 repo 的副本（~/projects/aaml/sim-work）跑整顆 SoC 的 Verilator 模擬，
# 每個 node 輸出 CPU / 記憶體 / NPU 的 cycle 拆分（breakdown.h）。原本的 repo 不會被修改。
#
# 結構：
#   1. 建副本、套 tracer patch（OP_TRACE=1）、編韌體
#   2. 在副本的 tb_soc.v / main.cpp 插入探針訊號與 bd_observe()
#   3. 找 OpTracer::BeginEvent / EndEvent 的位址，跑模擬
# 用法：analysis/sim/run_breakdown.sh [DDR read latency, 預設 40] [樣本數, 預設 2]
#       SIM_WORK=<資料夾> 可換副本位置（多個 worktree 平行跑時各用一份）
set -euo pipefail
SRC=$(cd "$(dirname "$0")/../.." && pwd)
WORK=${SIM_WORK:-$HOME/projects/aaml/sim-work}
LAT=${1:-40}
SAMPLES=${2:-2}
export PATH=$HOME/.local/verilator/bin:$HOME/riscv64-unknown-elf-gcc-10.1.0-2020.08.2-x86_64-linux-ubuntu14/bin:$PATH

# ---- 1. 副本與韌體（已經編過就略過）---------------------------------------
if [ ! -f "$WORK/Platform/build/sw/main.bin" ]; then
  rsync -a --delete --exclude .git --exclude 'Platform/build/hw' --exclude 'Platform/build/sw' \
        --exclude analysis "$SRC/" "$WORK/"
  cd "$WORK"
  patch -p1 --forward < Platform/tools/op_trace.patch   # 不用 git apply：副本在別的 git repo 裡時它會默默略過
  echo 'APP_DEFINES += -DOP_TRACE=1' >> Platform/sw/project.mk      # 只量 cycles，不算 checksum
  make -C Platform sw_build
  make -C Platform/hw/boot all BUILD_DIR="$WORK/Platform/build/boot"   # soc_sim 的 BootROM 要 boot.hex
fi
# RTL 每次都同步（韌體編過後也要），run.sh 看到較新的 .v 會重編 Vtb_soc
rsync -a --delete "$SRC/Platform/hw/srcs/" "$WORK/Platform/hw/srcs/"
cd "$WORK/Platform"

# ---- 2. 探針：tb_soc.v 多拉出 NPU 訊號，main.cpp 每個 cycle 呼叫 bd_observe() --------
SIM=tools/soc_sim
if ! grep -q p_fc_state $SIM/tb_soc.v; then
  sed -i 's|^    output \[31:0\]  prof_pc$|    output [31:0]  prof_pc, output [3:0] p_fc_state, output p_npu_start, output p_npu_done, output p_is_cache|' $SIM/tb_soc.v
  sed -i 's|^endmodule|    assign p_fc_state = u_npu.u_fc.state;\n    assign p_npu_start = npu_start;\n    assign p_npu_done = npu_done;\n    assign p_is_cache = u_npu.is_cache;\nendmodule|' $SIM/tb_soc.v
  cp "$SRC/analysis/sim/breakdown.h" $SIM/
  sed -i 's|^int main(int argc, char\*\* argv) {|#include "breakdown.h"\nint main(int argc, char** argv) {|' $SIM/main.cpp
  sed -i 's|^    Tick();$|    Tick(); bd_observe();|' $SIM/main.cpp
  grep -c 'bd_observe' $SIM/main.cpp
fi

# ---- 3. 符號位址，跑模擬 ------------------------------------------------------
ELF=$(ls build/sw/*.elf | head -1)
sym() { riscv64-unknown-elf-nm -C "$ELF" | grep -E " T OpTracer::$1\(" | cut -d' ' -f1; }
export BD_SYMS="$(sym BeginEvent) $(sym EndEvent)"
export BD_FILE=$WORK/breakdown_lat$LAT.csv
export SOC_SAMPLES=$SAMPLES
echo "symbols: $BD_SYMS  latency: $LAT  samples: $SAMPLES"
time bash $SIM/run.sh 2000000000 "$LAT" > "$WORK/uart_lat$LAT.log"
grep -c '^@N' "$WORK/uart_lat$LAT.log" || true
wc -l "$BD_FILE"
