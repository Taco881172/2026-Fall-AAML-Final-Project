from pathlib import Path
import subprocess
p=Path(__file__).resolve().parents[1]
src=(p/'scripts/run_hw_profile.sh').read_text().replace('results/hardware','results/roofline').replace('for l in 40 20 80;do','for l in 40;do').replace('..) &','..)')
extra="""python3 - <<'PY'
from pathlib import Path
f=Path('src/tb_soc.v')
s=f.read_text().replace('output [3:0] hstrb','output [3:0] hstrb, output [7:0] hrows, output ht,he, output [2:0] hsize').replace('endmodule','''assign hrows=u_npu.u_fc.rows;
assign ht=u_npu.u_fc.w_take;
assign hsize=u_npu.u_fc.w_n;
assign he=u_npu.u_fc.e_take;
endmodule''')
f.write_text(s)
f=Path('src/counters.h')
s=f.read_text().replace('c[24]','c[32]').replace('ytox,mean','ytox,mean,mac,check_mac,terms,ticks,ew_issue,read_ticks,write_ticks,both').replace(' c[0]++;',''' if(t->hv){c[24]+=t->hn*t->hrows;c[26]+=t->hn;c[27]++;}
 if(t->ht)c[25]+=t->hsize*t->hrows;
 c[28]+=t->he;c[29]+=r;c[30]+=w;c[31]+=r&&w;
 c[0]++;''')
f.write_text(s)
PY
"""
subprocess.run(['bash','-c',src.replace('bash src/build.sh',extra+'bash src/build.sh'),str(p/'scripts/run_hw_profile.sh')],check=True)

