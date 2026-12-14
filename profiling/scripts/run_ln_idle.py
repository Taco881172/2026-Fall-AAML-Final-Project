from pathlib import Path
import subprocess
p=Path(__file__).resolve().parents[1]
src=(p/'scripts/run_hw_profile.sh').read_text().replace('results/hardware','results/ln_idle').replace('for l in 40 20 80;do','for l in 40;do').replace('..) &','..)')
extra="""python3 - <<'PY'
from pathlib import Path
f=Path('src/tb_soc.v')
s=f.read_text().replace('output [3:0] hstrb','output [3:0] hstrb, output hexv,hmem,hen,hidv, output [2:0] hf').replace('endmodule','''assign hexv=u_cpu.u_Backend.EX_pc_valid_out;
assign hidv=u_cpu.u_Backend.ID_pc_valid_out;
assign hmem=u_cpu.u_Backend.mem_busy;
assign hen=u_cpu.u_Backend.EX_en;
assign hf=npu_f3[2:0];
endmodule''')
f.write_text(s)
f=Path('src/counters.h')
s=f.read_text().replace('static void observe()', '''static FILE* lnf;
static int fun;
static std::map<uint64_t,unsigned> lnmap;
static void observe()''').replace(' raw=fopen',' lnf=fopen("lnpc.csv","w");fprintf(lnf,"sample,node,pc,flags,cycles\\\\n"); raw=fopen').replace('fflush(raw);active=false;', '''fflush(raw);active=false;
 for(auto x:lnmap)fprintf(lnf,"%d,%d,%08x,%u,%u\\\\n",sample,node,(unsigned)(x.first>>32),(unsigned)x.first,x.second);
 lnmap.clear();fflush(lnf);''').replace('if(t->hstart)cmd=true;', 'if(t->hstart){cmd=true;fun=t->hf;}').replace(' c[0]++;',''' int off=(node-17)%42;
 if(node>=17 && node<=352 && ((off>=19&&off<=28)||off>=32) && t->hs==0){
 unsigned flags=(t->hexv?1:0)|(t->hidv?2:0)|(t->hmem?4:0)|(t->hen?8:0)|
 (!ird.q.empty()?16:0)|(!drd.q.empty()?32:0)|(cacheop&&!t->hcd?64:0)|
 (cmd?128:0)|(cmd?fun<<8:0)|(t->hstart?2048:0)|(t->hdone?4096:0)|(t->hstall?8192:0);
 ++lnmap[((uint64_t)pc<<32)|flags];
 }
 c[0]++;''')
f.write_text(s)
PY
"""
subprocess.run(['bash','-c',src.replace('bash src/build.sh',extra+'bash src/build.sh'),str(p/'scripts/run_hw_profile.sh')],check=True)

