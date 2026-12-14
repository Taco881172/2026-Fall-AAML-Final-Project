from pathlib import Path
p=Path('scripts/run_roofline.py')
s=p.read_text().replace("results/roofline","results/bmm_wait").replace("extra=\"\"\"","extra=\"\"\"export SOC_SAMPLES=2\n",1)
s=s.replace('output [2:0] hsize','output [2:0] hsize, output hshort,hser,hout,output [3:0] hmode').replace('assign he=u_npu.u_fc.e_take;', '''assign he=u_npu.u_fc.e_take;
assign hshort=u_npu.u_fc.bcnt < {1'b0,u_npu.u_fc.w_n};
assign hser=u_npu.u_fc.w_last && !u_npu.u_fc.w_fin_ok;
assign hout=(u_npu.u_fc.r_out!=0);
assign hmode=u_npu.u_fc.op_mode;''')
s=s.replace("c[32]","c[44]").replace("read_ticks,write_ticks,both","read_ticks,write_ticks,both,fetch_gap,ready_low,issue,short_only,serial_only,short_serial,other,mode_fc,mode_smsum,mode_smout,mode_smdeg,wait_idle").replace(" c[0]++;'''",""" if(t->hout&&!t->n_rvalid)c[32]++;
 if(t->n_rvalid&&!t->n_rready)c[33]++;
 if(t->hs==3){
  if(t->ht)c[34]++;
  else if(t->hshort&&t->hser)c[37]++;
  else if(t->hshort)c[35]++;
  else if(t->hser)c[36]++;
  else c[38]++;
 }
 if(t->hgo){
  if(t->hmode==0)c[39]++;
  if(t->hmode==6)c[40]++;
  if(t->hmode==7)c[41]++;
  if(t->hmode==11)c[42]++;
 }
 if(t->hs==0&&cmd&&t->hstall)c[43]++;
 c[0]++;'''""").replace('both,fetch_gap,ready_low,issue,','both,fetch_gap,ready_low,weight_issue,')
exec(compile(s,str(p.resolve()),'exec'),{'__file__':str(p.resolve())})

