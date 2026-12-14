from pathlib import Path
import csv,sys,json,statistics as st, math,html
D=Path(sys.argv[1]).resolve()
root=D.parents[1]
def read(f):
 with f.open() as h:return [{k:int(v) for k,v in x.items()} for x in csv.DictReader(h)]
def write(name,rows):
 with (D/name).open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
old=read(root/'hardware/20261211_191927/40/raw.csv')
bdir=root/'board/20261211_145135'
graph=list(csv.DictReader((root/'baseline/20261211_142848/model/nodes.csv').open()))
def trace(p):return [x.split() for x in p.read_text(errors='replace').splitlines() if x.startswith('@N ')]
board=[trace(bdir/f'trace{i}.trace') for i in range(1,4)]
preview=len(sys.argv)>2
raw=D/'40/raw.csv'
if preview and not raw.exists():raw=D/'40/r/a/b/c/raw.csv'
data=read(raw)
ns=len(data)//358 if preview else 5
assert ns>0
data=data[:ns*358]
log=(D/'40/uart.log').read_text(errors='replace')
if not preview:
 assert log.count('ALL OUTPUTS PASS')==5
 tr=trace(D/'40/uart.log')
 assert len(tr)==len(data)==1790
for i,r in enumerate(data):
 assert (r['sample'],r['node'])==divmod(i,358)
 assert all(r[k]==v for k,v in old[i].items()),i
 assert r['mac']==r['check_mac'] and r['mac']<=125*r['terms']<=500*r['ticks'] and r['ticks']<=r['total'],r
 assert r['read_ticks']*4==r['read'] and r['write_ticks']*4==r['write']
 assert r['ew_issue']<=r['ew']
 assert all(t[i][1:4]==['s'+str(i//358),str(i%358),graph[i%358]['op']] for t in board)
 if not preview:assert tr[i][1:4]==board[0][i][1:4]
 r['board3']=sum(int(t[i][4]) for t in board)
 r['dense']=int(graph[i%358]['macs'] or 0)
def span(a,b):return list(range(a,b+1))
def layers(a,b,ls=range(8)):return [j+42*i for i in ls for j in span(a,b)]
blocks={'FFN':layers(46,48),'ATT':layers(17,35),'LN':layers(36,45)+layers(49,58),'FFN17':layers(46,48,range(7)),'FFN8':span(340,342),'KQ':layers(17,22),'V':layers(28,30),'OUT':layers(34,35),'BMMslow':[73,199],'BMMfast':[31,115,157,241,283,325],'LN17':layers(36,45,range(7))+layers(49,58,range(7)),'LN8':span(330,339)+span(343,352),'ALL':span(0,357)}
blocks["lnsq"]=layers(37,37)+layers(50,50)
blocks["lntail"]=layers(45,45)+layers(58,58)
for i in range(8):
 for key,lo,hi in [('F',46,48),('A',17,35),('O',34,35),('B',31,31),('K',17,22),('V',28,30)]:
  blocks[key+str(i+1)]=layers(lo,hi,[i])
for n in [31,34,35,46,47,48,73,199,340,341,342]:blocks['N'+str(n)]=[n]
def calc(key,ix,ss):
 rr=[data[s*358+i] for s in ss for i in ix]
 t={k:sum(r[k] for r in rr)/len(ss) for k in 'mac dense read write total terms ticks ew ew_issue stream both board3 idle'.split()}
 m=t['mac'];c=t['total'];byte=max(t['read'],t['write']);ai=m/byte if byte else 0
 peak=min(40,.32*ai);p=.08*m/c
 t.update(block=key,sample='mean' if len(ss)>1 else ss[0],ai=ai,peak=peak,perf=p,eff=p/peak if peak else 0,ms=c/80000,board_ms=t['board3']/240000,read_MBps=t['read']*.08*1000/c,rows=t['mac']/t['terms'] if t['terms'] else 0,ew_Mps=80*t['ew_issue']/c,ew_AI=t['ew_issue']/byte if byte else 0,ew_peak=min(80,320*t['ew_issue']/byte) if byte else 0)
 assert p<=peak+1e-7 and t['ew_Mps']<=t['ew_peak']+1e-7,(key,t)
 return t
R={k:calc(k,ix,range(ns)) for k,ix in blocks.items()}
for k in ['FFN','FFN17','FFN8','ATT','KQ','V','OUT','BMMslow','BMMfast','LN','LN17','LN8','N46','N48','N73','N31','ALL']:
 print(k,*[round(R[k][v],4) for v in 'mac ai perf peak eff rows ew_Mps ew_AI ms'.split()])
if not preview:
 write('roofline.csv',list(R.values()))
 write('samples.csv',[calc(k,ix,[s]) for k,ix in blocks.items() for s in range(ns)])
 write('nodes.csv',data)

ink='#152e43';muted='#486176';grid='#d9e3eb';green='#007669';orange='#b54a10';blue='#215ea1';purple='#73449e'
def canvas(h,title,sub):
 global a
 a=[f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="{h}" viewBox="0 0 800 {h}"><rect width="800" height="{h}" rx="16" fill="#f8fafc"/>']
 text(26,39,title,24,ink,'start',700);text(26,69,sub,17,muted,'start')
def text(x,y,t,size=17,color=ink,anchor='middle',bold=500):
 a.append(f'<text x="{x}" y="{y}" font-family="Microsoft JhengHei, Segoe UI, sans-serif" font-weight="{bold}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{html.escape(str(t))}</text>')
def line(x,y,u,v,col=grid,w=1,dash=''):
 a.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{col}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')
def dot(x,y,col,rad=7):
 a.append(f'<circle cx="{x}" cy="{y}" r="{rad}" fill="{col}" stroke="white" stroke-width="2"/>')
def save(n):
 (D/(n+'.svg')).write_text(''.join(a)+'</svg>')
def frame(title,sub,xt,yt,xx,yy,knee,top,units,xunit):
 canvas(560,title,sub)
 X=lambda n:83+675*n/xx
 Y=lambda n:463-339*n/yy
 for t in xt:
  x=X(t);line(x,Y(0),x,Y(yy));text(x,490,t,16,muted)
 for t in yt:
  y=Y(t);line(X(0),y,X(xx),y);text(68,y+5,t,16,muted,'end')
 text(82,106,units,17,ink,'start',700);text(420,535,xunit,18)
 line(X(0),Y(0),X(xx),Y(0),muted,1.5);line(X(0),Y(0),X(0),Y(yy),muted,1.5)
 line(X(knee),Y(0),X(knee),Y(top),muted,1.5,'5 5')
 line(X(0),Y(0),X(knee),Y(top),blue,4);line(X(knee),Y(top),X(xx),Y(top),green,4)
 text((X(knee)+X(xx))/2,Y(top)-13,'計算上限 '+str(top),16,green,'middle',700)
 return X,Y
def tag(k,name,c,dx,dy,ew=False):
 r=R[k];x=X(r['ew_AI' if ew else 'ai']);y=Y(r['ew_Mps' if ew else 'perf'])
 u=x+dx;v=y+dy
 line(x,y,u,v,c,1.6);dot(x,y,c)
 text(u+(6 if dx>0 else -6),v+6,name,17,c,'start' if dx>0 else 'end',700)
X,Y=frame('矩陣運算｜每搬一個 Byte，完成多少乘加？','藍線為 AXI 單向上限，綠線為矩陣上限。點越靠近上緣，剩餘空間越小。',[0,25,50,75,100,125,150,175],[0,10,20,30,40],175,45,125,40,'GMAC/s','運算強度　MAC / B')
tag('FFN17','FFN 第 1–7 層',green,29,30)
tag('OUT','Attention 輸出',purple,35,28)
tag('BMMslow','BMM 73、199',orange,28,-28)
text(152,175,'頻寬上限 320 MB/s',17,blue,'start',700)
line(248,187,X(65),Y(20.8),blue,1.5,'4 4')
text(X(125)-10,448,'轉折 125',15,muted,'end')
save('matrix09')
X,Y=frame('LayerNorm｜以逐元素管線的發送量衡量','僅計入 e_take 有效的工作。每個工作可融合數個算子，橫軸單位與矩陣圖不同。',[0,0.1,0.25,0.4,0.5,0.6,0.7,0.8,0.9,1],[0,20,40,60,80],1,92,.25,80,'百萬元素 / 秒','逐元素發送次數 / B')
tag('LN','全部 16 段 LN',purple,-42,35,True)
tag('LN8','第 8 層',orange,32,-48,True)
save('ln09')

canvas(514,'同一把尺比較｜各區段達到自己上限的幾成？','每條灰底代表該區段的理論上限。右欄是實際吞吐量 ÷ 該上限。')
entries=[('FFN17','FFN 第 1–7 層'),('FFN8','FFN 第 8 層'),('OUT','Attention 輸出'),('BMMslow','BMM 73、199'),('BMMfast','其餘六個 BMM'),('LN','Encoder LN')]
for t in range(0,101,25):
 x=224+4.4*t;line(x,120,x,455);text(x,107,str(t)+'%',16,muted)
for i,(k,label) in enumerate(entries):
 r=R[k];frac=r['eff'] if k!='LN' else r['ew_Mps']/r['ew_peak']
 y=149+i*55
 col=green if i<2 else purple if i in [2,5] else orange
 text(25,y+6,label,17,ink,'start',600)
 line(224,y,664,y,'#e2eaf0',21);line(224,y,224+440*frac,y,col,21)
 text(770,y+6,f'{frac:.1%}',18,col,'end',700)
line(24,453,775,453)
text(25,488,'低比例可能來自其他工作或停等。百分比本身無法指出原因。',17,muted,'start')
save('compare09')

canvas(402,'為何短矩陣較吃虧？｜每個輸出通道的工作拍數','同一通道的 125 個結果，每拍只能送出 1 個。兩段可重疊，請比較長短，不要相加。')
for i,(name,n) in enumerate([('FFN 擴張',128),('Q × Kᵀ',16),('P × V',32)]):
 y=140+i*83
 text(24,y+9,name,18,ink,'start',700)
 for j,(label,val,col) in enumerate([('乘加發送',n,blue),('送出結果',125,orange)]):
  pos=y+j*29-11
  text(216,pos+5,label,16,col,'end')
  line(232,pos,232+3.5*val,pos,col,17)
  text(245+3.5*val,pos+6,f'{val} 拍',17,col,'start',700)
text(24,378,'假設 125 列、每拍 4 個權重。圖中未計載入、管線排空和寫回。',17,muted,'start')
save('serial09')

def table(h,rs):
 return '| '+h+' |\n|'+'---|'*(h.count('|')+1)+'\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rs)+'\n'
def fmt(v):return f'{v:.3f}' if v<1 else f'{v:.2f}'
def tab(keys):
 rows=[]
 for k,t in keys:
  r=R[k];rows.append([t,*[fmt(r[j]) for j in ['ai','perf','peak']],f"{r['eff']:.1%}"])
 return table('區段 | MAC/B | 模擬 GMAC/s | 上限 | 達成率',rows)
def times(keys):
 rows=[]
 for k,t in keys:
  r=R[k];rows.append([t, f"{r['board_ms']:.3f}", f"{r['ms']:.3f}",fmt(r['mac']/1e6),f"{r['read']:,.0f}",f"{r['write']:,.0f}"])
 return table('區段 | 板測 ms | 模擬 ms | 百萬 MAC | 讀 B | 寫 B',rows)
f=R['FFN17'];last=R['FFN8'];b=R['BMMslow'];fast=R['BMMfast'];ln=R['LN'];out=R['OUT']
doc=f"""# 09　Roofline Analysis｜從硬體上限選優化目標

> [!summary] 先看結論
> - **FFN 是最大區段，前七層已接近上限。** 模擬平均 {f['perf']:.2f} GMAC/s，達目前介面與運算能力所允許上限的 {f['eff']:.1%}。同樣工作量與搬移量下，理想最多再省 {f['ms']*(1-f['eff']):.2f} ms。
> - **先查 #73、#199 的串流空拍。** 兩個節點合計板測 {b['board_ms']:.2f} ms，模擬達基礎上限的 {b['eff']:.1%}。考慮結果逐筆送出的限制後，約達修正上限的 {b['perf']/(16e6*.08/189000):.1%}。建議先量輸出停等。
> - **LayerNorm 另外看逐元素管線。** 板測 {ln['board_ms']:.2f} ms。逐元素狀態內有 {ln['ew_issue']/ln['ew']:.1%} 的拍數在發送，優先查狀態外的時間。

## 1　怎麼讀這張圖？

**往右**代表每搬一個 Byte 能做更多工作。**往上**代表每秒完成更多工作。藍色斜線受資料率限制，綠色水平線受計算能力限制。兩線交會在 **125 MAC/B**。

![[roof09/matrix09.svg]]

"""+tab([('FFN17','FFN 第 1–7 層'),('FFN8','FFN 第 8 層'),('KQ','K、Q 投影'),('V','V 投影'),('OUT','Attention 輸出＋殘差'),('BMMslow','BMM 73、199'),('BMMfast','其餘六個 BMM')])+"""以上為基礎 Roofline，只計 AXI 和矩陣運算兩種上限。主圖只標三組代表點。接近原點的區段請看表格和下方比例圖。斜線下方的點代表還有未解釋的時間，不能只憑位置認定 DDR 是主因。

![[roof09/compare09.svg]]

## 2　為什麼同樣是矩陣運算，效率不同？

"""+f"""### FFN｜權重與乘加速度剛好配對

滿載時每拍讀 4 B 權重，送往 125 條 lane，每拍最多做 500 MAC。前七層 FFN 平均每個權重對應 **{f['rows']:.1f} 列**，含偏置和殘差的整段讀取速率為 **{f['read_MBps']:.1f} MB/s**。只增加 MAC 數量，仍會受到現有讀取介面的限制。

第八層 FFN 平均每個權重只對應 **{last['rows']:.1f} 列**。它仍需讀取 {last['read']/1e6:.2f} MB，運算量卻只有前七層單層的 {last['mac']/(f['mac']/7):.2%}。因此 GMAC/s 很低，仍可達自身頻寬上限的 {last['eff']:.1%}。

### BMM｜先拆時間，再決定改哪裡

以下是兩組節點各自的合計，括號內為占該組總時間的比例。有效發送按 p1_v 計算，包含管線尾端。

"""+table('對照 | #73、#199 | 其餘六個 BMM',[[label,*[f"{r[k]/80000:.3f} ms（{r[k]/r['total']:.1%}）" for r in [b,fast]]] for label,k in [('權重串流狀態','stream'),('矩陣有效發送','ticks'),('引擎閒置','idle')]])+f"""這三列有重疊，不能相加。#73、#199 每個有效發送拍平均處理 {b['mac']/b['ticks']:.1f} MAC。下一次量測應在 WSTREAM 逐拍區分「資料還沒到」與「上一列結果還沒送完」。RTL 的 w_take 同時受 bcnt 和 w_fin_ok 限制，這輪未將兩者分別計數。

### 可能的限制｜乘加做完後，結果來得及送出嗎？

![[roof09/serial09.svg]]

#73、#199 **各送出 1,600 萬 MAC**，符合 8 個 head 各做 Q × Kᵀ 和 P × V 的總量。#31 只有 2,048 MAC，不能視為相同工作量的速度比較。

若慢組走上述完整融合路徑，每個節點需送出 8 × (125 + 64) × 125 = **189,000 個結果**。硬體一次送 1 個，僅這一項就至少要 189,000 拍。對照每個節點平均約 {b['stream']/2:,.0f} 拍的 WSTREAM，兩者很接近。兩個區間並不完全重合，這是推算，不能當成實測停等拍數。可對照 Platform/hw/srcs/npu_fc.v 第 822–827、1443–1467 行。

**加入這項限制後**，慢組在目前輸出路徑的理論上限降至約 **6.77 GMAC/s**（1,600 萬 × 80 MHz ÷ 189,000）。實際 {b['perf']:.2f} GMAC/s 約為此上限的 {b['perf']/(16e6*.08/189000):.1%}。優先驗證結果輸出路徑，比直接加 MAC 更有依據。

## 3　LayerNorm｜換成逐元素管線的上限

![[roof09/ln09.svg]]

16 段 Encoder LayerNorm 平均發送 **{ln['ew_Mps']:.2f} 百萬元素／秒**。以 {ln['ew_AI']:.3f} 次發送／B 計算，上限為 {ln['ew_peak']:.2f} 百萬元素／秒，達成率 {ln['ew_Mps']/ln['ew_peak']:.1%}。

- 在逐元素狀態內，{ln['ew_issue']/ln['ew']:.1%} 的拍數有發送。整段有 {1-ln['ew']/ln['total']:.1%} 的時間在其他狀態或引擎閒置。
- 全段 {ln['ms']:.2f} ms 中，逐元素運作 {ln['ew']/80000:.2f} ms、引擎閒置 {ln['idle']/80000:.2f} ms、其他狀態 {(ln['total']-ln['idle']-ln['ew'])/80000:.2f} ms。閒置時仍可能在執行 CPU 指令或維護快取。
- 先查每組最後一個 ADD（如 #45、#58）和平方差（如 #37、#50）。兩類計時區間的引擎閒置合計 {(R['lntail']['idle']+R['lnsq']['idle'])/80000:.2f} ms，占 LN 閒置時間的 {(R['lntail']['idle']+R['lnsq']['idle'])/ln['idle']:.1%}。
- 每拍最多發送 1 個元素，融合的 LNTAIL 可一次完成多個算子。這裡衡量發送率，不換算成矩陣 MAC。

## 4　板測與模擬對照

全模型按張量尺寸計算約 **{R['ALL']['dense']/1e9:.3f} G MAC**，NPU 矩陣管線實際發送約 **{R['ALL']['mac']/1e9:.3f} G MAC**。兩者相差的部分可能包含重用、跳過或其他路徑處理的工作，不能全算作硬體加速收益。

"""+times([('FFN17','FFN 1–7'),('FFN8','FFN 8'),('ATT','Attention 全部'),('LN','Encoder LN')])+"""下表放大 Attention，已包含在上一表，不能重複加總。

"""+times([('KQ','K、Q 投影'),('V','V 投影'),('OUT','輸出＋殘差'),('BMMslow','慢組 BMM'),('BMMfast','其餘 BMM')])+"""## 5　計算與核對

- **板測**　[[04 FPGA 板測結果]] 的 5 筆輸入各跑 3 輪，分組沿用 [[07 Block-level Profiling]]。時間為每次推論該組所有節點合計的平均。
- **模擬**　80 MHz、讀取延遲 40 cycles。五筆的工作量、資料量與節點 cycles 先加總再相除。圖上沒有把模擬工作量除以板測時間。
- **工作量**　每個 p1_v 有效拍累加 p1_n × rows，與 w_take 端的 w_n × rows 核對。這是配置列數下的有效乘加，包含零值，排除未使用列。詳見 [[08 NPU Architecture and Dataflow]]。
- **頻寬**　NPU AXI 讀寫各 4 B／拍，單向理論 320 MB/s。讀寫可重疊，因此以較大的方向流量 max(讀 B, 寫 B) 當分母。沒有量到實板持續頻寬，CPU 快取流量與片上搬移也未計入。
- **矩陣上限**　min(40, 0.32 × MAC/B)，單位 GMAC/s。1 MAC 表示一次乘加，按兩個運算計相當於 2 OPS。達成率是模擬吞吐量除以該區段上限，與 DSP 使用率不同。
- **範圍**　第一層 K、Q 為 17–22，V 為 28–30，第二個 BMM 為 31，輸出含殘差為 34–35，FFN 為 46–48。每層加 42。融合後的節點名稱僅標明計時位置。
"""

if not preview:
 doc+=f"""- **驗收**　五筆 golden output 全數通過。1,790 個節點的兩端 MAC 計數相符，且與 [[06 Hardware Profiling 結果]] 同設定的逐節點時間、狀態及 AXI 計數一致。
- **Desktop-WSL**　`profiling/results/roofline/{D.name}/` 內的 roofline.csv、samples.csv、nodes.csv 依序為區段平均、逐樣本、逐節點資料。模擬與分析腳本為 `profiling/scripts/run_roofline.py`、`profiling/scripts/roofline_analysis.py`。
"""
(D/'09.md').write_text(doc)

