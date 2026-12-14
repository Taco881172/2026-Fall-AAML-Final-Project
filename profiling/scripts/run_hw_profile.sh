#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
P=$(realpath ../Platform)
D=$PWD/results/hardware/$(date +%Y%m%d_%H%M%S)
echo "$D"
mkdir -p "$D"
cp -r "$P/tools/soc_sim" "$D/src"
cp hardware/counters.h "$D/src/"
patch -d "$D/src" -p1 <hardware/soc_probe.patch
cd "$D"
riscv64-unknown-elf-objcopy -O binary "$P/build/sw/main.elf" main.bin
cmp main.bin ../../board/20261211_145135/trace.bin
sha256sum main.bin "$P/build/sw/main.elf" > hashes
riscv64-unknown-elf-nm -C "$P/build/sw/main.elf" > symbols
export SOC_PROF_SYMS="$(awk '/MicroInterpreter::Invoke[(]/{i=$1}/OpTracer::BeginEvent/{b=$1}/OpTracer::EndEvent/{e=$1}END{print i,b,e}' symbols)"
export SOC_PROF=/dev/null SOC_PROF_SAMPLE=-2
sed -e "s|^ROOT=.*|ROOT=$P|" -e "s|^OBJ=.*|OBJ=$D/obj|" -e '/^exec /d' src/run.sh >src/build.sh
bash src/build.sh
for l in 40 20 80;do
 (mkdir -p "$l/r/a/b/c"; cp -r obj/boot "$l/"; cd "$l/r/a/b/c"
 if [ "$l" != 40 ];then export SOC_SAMPLES=2;fi
 "$D/obj/Vtb_soc" "$D/main.bin" 400000000 "$l" >../../../../uart.log 2>../../../../sim.log
 mv *.csv ../../../..) &
done
wait
