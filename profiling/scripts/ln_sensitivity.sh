#!/bin/bash
set -euo pipefail
cd "$1"
mkdir sensitivity
cp -r src sensitivity/
cd sensitivity
sed -i 's/1, lat}, nd/1, ilat}, nd/;s/d_araddr \& ~31u, 1, lat}/d_araddr \& ~31u, 1, dlat}/; /static int lat = 40;/a static int ilat=atoi(getenv("ILAT")),dlat=atoi(getenv("DLAT"));' src/main.cpp
sed -i "s|^OBJ=.*|OBJ=$PWD/obj|" src/build.sh
bash src/build.sh
export SOC_PROF_SYMS="$(awk '/MicroInterpreter::Invoke[(]/{i=$1}/OpTracer::BeginEvent/{b=$1}/OpTracer::EndEvent/{e=$1}END{print i,b,e}' ../symbols)"
export SOC_PROF=/dev/null SOC_PROF_SAMPLE=-2 SOC_SAMPLES=2
D=$PWD
for x in I D ID;do
 (mkdir -p "$x/r/a/b/c"; cp -r obj/boot "$x/"; cd "$x/r/a/b/c"
 export ILAT=40 DLAT=40
 if [[ $x == *I* ]];then export ILAT=1;fi
 if [[ $x == *D* ]];then export DLAT=1;fi
 "$D/obj/Vtb_soc" "$D/../main.bin" 400000000 40 >../../../../uart.log 2>../../../../sim.log
 mv *.csv ../../../..) &
done
wait
