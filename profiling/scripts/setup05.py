from pathlib import Path
import difflib
d=Path('hardware');d.mkdir(exist_ok=True)
src=Path('../Platform/tools/soc_sim')
patch=''
for f in ['tb_soc.v','main.cpp']:
 a=(src/f).read_text()
 if f=='tb_soc.v':
  b=a.replace('output [31:0]  prof_pc','''output [31:0] prof_pc, output [3:0] hs, output hv, output [2:0] hn,
 output hgo,hstall,hcache,hcd,hstart,hdone,output [3:0] hstrb''').replace('.M_AXI_WSTRB()', '.M_AXI_WSTRB(hstrb)').replace('endmodule','''assign hs=u_npu.u_fc.state;
 assign hv=u_npu.u_fc.p1_v;
 assign hn=u_npu.u_fc.p1_n;
 assign hgo=u_npu.u_fc.start && !u_npu.fc_busy;
 assign hstall=u_cpu.u_Backend.EX_is_npu_out && !u_cpu.u_Backend.EX_en;
 assign hcache=npu_start && u_npu.is_cache;
 assign hcd=u_npu.cache_done;
 assign hstart=npu_start;
 assign hdone=npu_done;
endmodule''')
 else:
  b=a.replace('static void Tick() {','#include "counters.h"\nstatic void Tick() {').replace('  const bool i_ar =','  observe();\n  const bool i_ar =').replace('p_sample = atoi(out.c_str() + k + 18);','p_sample = atoi(out.c_str() + k + 18); sample=p_sample;').replace('  int stage =','  beg=a_beg; fin=a_end; inv=a_inv;\n  int stage =')
 patch+=''.join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),'a/'+f,'b/'+f))
(d/'soc_probe.patch').write_text(patch)

