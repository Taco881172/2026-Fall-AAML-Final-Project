import csv,sys,subprocess,re,collections,statistics as st
from pathlib import Path
from collections import Counter,defaultdict
D=Path(sys.argv[1]).resolve()
prev=len(sys.argv)>2
elf=D.parents[3]/'Platform/build/sw/main.elf'
def get(f):
 if f.exists():return f
 return f.parent/'r/a/b/c'/f.name
def rows(f):
 with get(f).open() as h:return list(csv.DictReader(h))
def save(f,header,rr):
 with (D/f).open('w',newline='') as h:
  w=csv.writer(h);w.writerow(header);w.writerows(rr)
def pos(n):
 t=(n-17)%42
 if 17<=n<=352:
  if 19<=t<=28:return t-19
  if t>=32:return t-32
 return -1
def stage(n):
 return 2*((n-17)//42)+int((n-17)%42>=32)
b=D/'40'
raw=rows(b/'raw.csv');old=rows(D.parents[1]/'hardware/20261211_191927/40/raw.csv')
N=len(raw)//358 if prev else 5
assert N>0
assert raw[:N*358]==old[:N*358]
if not prev:assert len(raw)==1790 and (b/'uart.log').read_text(errors='replace').count('ALL OUTPUTS PASS')==5
valid={(i//358,i%358):int(r['idle']) for i,r in enumerate(raw[:N*358]) if pos(i%358)!=-1}
pc=[]
with get(b/'lnpc.csv').open() as h:
 for x in csv.reader(h):
  if x[0]=='sample':continue
  if int(x[0])>=N:break
  s,n,p,fl,c=x
  pc.append((int(s),int(n),int(p,16),int(fl),int(c)))
pcs=sorted(set(x[2] for x in pc))
out=subprocess.run(['riscv64-unknown-elf-addr2line','-afiC','-e',str(elf)],input=''.join(f'0x{i:x}\n' for i in pcs),text=True,capture_output=True,check=True).stdout
frames={}
for l in out.splitlines():
 if re.fullmatch('0x[0-9a-f]+',l):cur=int(l,16);frames[cur]=[]
 else:frames[cur].append(l)
assert len(frames)==len(pcs)
def fn(s):return s.replace('(anonymous namespace)::','').split('(')[0].split('<')[0]
def loc(s):return s.split('/')[-1].split(' ')[0]
def classify(f):
 if f&64:return 'cache'
 if f&128:return {1:'cache_edge',5:'cfg',6:'start',7:'vec'}.get((f>>8)&7,'other_npu')
 if f&1:return 'ex_run' if f&8 else 'ex_hold'
 if f&4:return 'mem'
 if f&16:return 'ifetch'
 if f&32:return 'dread'
 return 'bubble'
A=Counter();B=Counter();P=Counter();F=Counter();L=Counter();Q=Counter();H=Counter();C=Counter();Z=Counter();E=Counter()
for s,n,p,f,c in pc:
 t=pos(n);k=classify(f)
 fr=frames[p];name=fn(fr[-2]);inner=fn(fr[0]);where=loc(fr[1])
 A[s,n]+=c;B[t,k]+=c;P[k]+=c;F[name]+=c;L[t,name]+=c;Q[t,inner]+=c;H[inner]+=c;C[where]+=c;Z[t,where,k]+=c
 if f&2048:E[t,(f>>8)&7]+=c
assert A==valid and len(valid)==N*160
assert all(int(r['commands'])==0 for r in raw[:N*358] if 3<=pos(int(r['node']))<=8)
u=80000*N
total=sum(A.values())/u
print('samples',N,'PCs',len(pcs),'idle',total)
print('bucket',[(k,round(v/u,4)) for k,v in P.most_common()])
for name,ctr in [('outer',F),('inner',H),('lines',C)]:
 print(name,[(k[-46:],round(v/u,4)) for k,v in ctr.most_common(16)])
for t in [1,9,3,4,0,2,5,6,7,8]:
 print(t,[(k[-40:],round(v/u,3)) for (j,k),v in Q.most_common() if j==t][:6])
print('cmds',E)
save('functions.csv',['stage','function','cycles_mean'],[(t,k,v/N) for (t,k),v in Q.most_common()])
save('hotspots.csv',['stage','file_line','bucket','cycles_mean'],[(t,w,k,v/N) for (t,w,k),v in Z.most_common()])
save('address.csv',['pc','inline_stack'],[(hex(p),' | '.join(frames[p])) for p in pcs])
save('states.csv',['stage','state','cycles_mean'],[(t,k,v/N) for (t,k),v in B.most_common()])
def ms(t):return sum(v for (j,k),v in B.items() if j==t)/u
def amount(t,ks):return sum(B[t,k] for k in ks)/u
def category(ks):return sum(P[k] for k in ks)/u
def which(t,kw):return sum(v for (j,k),v in Q.items() if t==j and kw in k)/u
names=['輸入平均','平方差','變異數平均','加 ε','RSQRT','MUL ①','MUL ②','MUL ③','SUB','尾端 ADD']
ranges=['36、49','37、50','38、51','39、52','40、53','41、54','42、55','43、56','44、57','45、58']
cmd=['cache','cache_edge','cfg','start','vec','other_npu']
def compare(rr,s):
 t=rr[s*358:(s+1)*358]
 assert len(t)==358
 assert all(int(r['node'])==i and int(r['sample'])==s for i,r in enumerate(t))
 ln=[r for r in t if pos(int(r['node']))>=0]
 return [sum(int(r[key]) for r in ln)/80000 for key in ('idle','total','ew','cache')]+[sum(int(r['idle']) for r in ln if pos(int(r['node']))==j)/80000 for j in [1,9]]
if prev and N<2:sys.exit()
exp={};byop={}
for label in ['base','I','D','ID']:
 path=D/'sensitivity'/label if label!='base' else b
 uart=(path/'uart.log').read_text(errors='replace')
 rr=rows(path/'raw.csv')
 assert uart.count('ALL OUTPUTS PASS')>=(2 if label!='base' or prev else 5)
 assert all(all(x[k]==y[k] for k in ('sample','node','starts','read','write','commands','done')) for x,y in zip(rr[:716],old[:716]))
 byop[label]=[sum(int(r['idle']) for r in rr[:716] if pos(int(r['node']))==j)/160000 for j in range(10)]
 exp[label]=[compare(rr,s) for s in range(2)]
print('exp',exp)
save('experiments.csv',['case','sample','idle_ms','total_ms','ew_ms','cache_ms','sq_idle','tail_idle'],[[k,i,*r] for k,x in exp.items() for i,r in enumerate(x)])

import html
ink='#19364d';muted='#4b6378'
def text(x,y,t,z=17,c=ink,align='start',w=500):
 a.append(f'<text x="{x}" y="{y}" font-family="Microsoft JhengHei,Segoe UI,sans-serif" font-weight="{w}" text-anchor="{align}" font-size="{z}" fill="{c}">{html.escape(str(t))}</text>')
def line(x,y,x1,y1,c,w=1):
 a.append(f'<line x1="{x}" x2="{x1}" y1="{y}" y2="{y1}" stroke="{c}" stroke-width="{w}"/>')
def chart(h,title,sub):
 global a
 a=[f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="{h}" viewBox="0 0 800 {h}"><rect width="800" height="{h}" fill="#f7fafc" rx="15"/>']
 text(24,38,title,23,ink,'start',700);text(24,69,sub,17,muted)
def done(n):(D/(n+'.svg')).write_text(''.join(a)+'</svg>')
cats=[('CPU 執行',['ex_run','ex_hold'],'#126e71'),('取指令中',['ifetch'],'#e69335'),('資料存取',['mem','dread'],'#476eaa'),('NPU 命令',cmd,'#9258a8'),('其他空拍',['bubble'],'#98a8b9')]
assert abs(sum(category(ks) for _,ks,_ in cats)-total)<1e-8
chart(582,'7.43 ms 分布在哪些節點？','合計 16 組 LayerNorm，每一列都是單次推論的平均閒置時間。')
for i,(name,ks,col) in enumerate(cats):
 x=26+i*152;line(x,106,x+19,106,col,13);text(x+26,112,name,16)
for tick in range(6):
 x=175+tick*100;line(x,151,x,544,'#d8e3ec');text(x,143,f'{tick*.5:g}',15,muted,'middle')
text(775,143,'ms',16,muted,'end')
for i,t in enumerate(sorted(range(10),key=ms,reverse=True)):
 y=173+40*i
 text(24,y+6,names[t],17,ink,'start',650);x=175
 for name,ks,col in cats:
  size=amount(t,ks)*200
  if size>0:line(x,y,x+size,y,col,21)
  x+=size
 text(775,y+6,f'{ms(t):.3f}',17,ink,'end',650)
text(24,566,'顏色代表當拍觀測到的狀態。讀取請求與 CPU 工作重疊時，優先計入 CPU。',16,muted)
done('ln_breakdown10')
def table(h,rs):return '| '+h+' |\n|'+'---|'*(h.count('|')+1)+'\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rs)+'\n'
def metric(label,i):return st.mean(r[i] for r in exp[label])
def gain(label):return metric('base',0)-metric(label,0)
def fmt(n):return f'{n:.3f}'
def stage_row(t):
 return [names[t],ranges[t],fmt(ms(t)),f'{ms(t)/total:.1%}',fmt(amount(t,cmd)),fmt(amount(t,['ifetch'])),fmt(amount(t,['mem','dread']))]
def test_row(label,name):
 return [name,*[fmt(r[0]) for r in exp[label]],fmt(metric(label,0)),fmt(gain(label)),fmt(metric(label,1))]
save('breakdown.csv',['step','example','idle_ms','pct','cmd_ms','i_ms','d_ms'],[stage_row(i) for i in range(10)])

sqt=ms(1)+ms(9);six=sum(ms(t) for t in range(3,9))
fns=sorted(((v/u,k) for k,v in H.items()),reverse=True)
doc=f"""# 10　Bottleneck Analysis｜LayerNorm

> [!summary] 7.43 ms 花在哪裡？
> - **先看節點**　尾端 ADD 與平方差共 {sqt:.3f} ms，占 {sqt/total:.1%}。加 ε 到 SUB 六個節點另占 {six:.3f} ms，期間沒有啟動 NPU。
> - **再看硬體**　所有 NPU 命令在引擎閒置期間合計 {category(cmd):.3f} ms，其中 Cache 維護約 {P['cache']/u:.3f} ms，其餘時間還有 CPU 執行與取指、讀資料等活動。
> - **對照實驗**　CPU 指令與資料讀取延遲同時由 40 降至 1 拍，前兩筆平均閒置時間減少 {gain('ID'):.3f} ms。這是理想化測試，實板收益仍待驗證。

## 1　從 30.90 ms 放大到 7.43 ms

[[09 Roofline Analysis]] 的 16 組 Encoder LayerNorm 平均每次推論花 **30.902 ms**。逐元素狀態 22.444 ms，其他忙碌狀態 1.029 ms，剩下 **{total:.3f} ms** 是引擎位於 S_IDLE 的時間。這段時間 CPU 與快取控制器仍可能工作。

![[ln10/ln_breakdown10.svg]]

下表的節點編號以第一層為例，下一層加 42。時間為八層合計，每次推論平均 ms。第 1、2 節是同一段時間的兩種切法，不可相加。

"""+table('步驟 | Node ID | 閒置 ms | 占比',[stage_row(i)[:4] for i in range(10)])+"""## 2　引擎閒置的每一拍，CPU 在做什麼？

"""+table('當拍狀態 | ms | 占比 | 判定',[[name,fmt(category(ks)),f'{category(ks)/total:.1%}',note] for (name,ks,col),note in zip(cats,['EX 有有效指令，含指令本身的停等','EX 無有效指令，指令讀取尚未返回','EX 無有效指令，資料側忙碌或讀取未返回','CACHE、CFG、START、VEC 等指令期間','其餘無有效 EX 指令的拍數'])])+f"""判定順序為 NPU 命令 → EX 有效 → 資料側 mem_busy → 取指未返回 → 資料讀取未返回 → 其他。每拍只算一次。**讀取請求尚未返回不等於整拍都可以省掉**，因此另做延遲對照。

## 3　縮短 CPU 讀取延遲，有多少影響？

固定 NPU 讀取延遲 40 拍，只改 CPU 快取向外部記憶體讀取時的延遲。下表使用相同的 s0、s1，時間均為 ms。節省量相對同兩筆基準。

"""+table('指令／資料延遲（拍） | s0 閒置 | s1 閒置 | 平均閒置 | 省下 | LN 總時間', [test_row(k,label) for k,label in [('base','40／40'),('I','1／40'),('D','40／1'),('ID','1／1')]])+f"""指令與資料讀取可能重疊，兩個單項收益不能相加。保持運算與 NPU 設定不變，兩者一起調整時，LayerNorm 總時間減少 {metric('base',1)-metric('ID',1):.3f} ms。

### 取指令延遲主要影響哪些節點？

"""+table('區段 | 基準閒置 ms | 只縮短取指令可省 | 只縮短讀資料可省',[[name,*[fmt(sum(byop['base'][j]-(0 if lab=='base' else byop[lab][j]) for j in ix)) for lab in ['base','I','D']]] for name,ix in [('兩次平均',[0,2]),('平方差',[1]),('加 ε、RSQRT',[3,4]),('三個 MUL、SUB',[5,6,7,8]),('尾端 ADD',[9])]])+f"""**從軟體著手**　只降低取指令延遲，平均少 {gain('I'):.3f} ms，只降低資料讀取延遲，少 {gain('D'):.3f} ms。先讓常走的路徑少跑幾段通用檢查，並將很少執行的 fallback 分離。重新編譯後比較指令讀取拍數與整體速度，不能將模擬的 1 拍直接當作可達目標。

平方差和尾端 ADD 合計貢獻 **{sum(byop['base'][j]-byop['I'][j] for j in [1,9])/gain('I'):.1%}** 的取指令實驗改善。資料存取狀態也包含正常載入與儲存流程，不能把它整段解讀為 cache miss。

## 4　優先優化方向

**第一個改動建議選平方差。** 它在取指令實驗中改善最多，而且能直接從程式碼看到重複的形狀檢查。先移除同一次呼叫中的第二次檢查，再評估固定形狀的專用路徑。

下面按 ELF 的行號和最內層函式對照 CPU 程式位置。表內時間包含對應位置的停等，是找程式熱點的線索。這些時間與前兩節重疊，不能當成保證收益。EX 無效時，prof_pc 會退回解碼或取指位置。

"""+table('執行位置 | 觀測 ms | 可嘗試的改動',[
['加 ε、RSQRT 的 LutBytes',fmt(which(3,'LutBytes')+which(4,'LutBytes')),'兩次查表合成一次，少讀寫一份中間向量'],
['MUL × 3、SUB 的 DeferData',fmt(sum(which(j,'DeferData') for j in range(5,9))),'固定量化參數在初始化時打包，推論只更新張量指標'],
['平方差的 ClassifyOperand／Classify',fmt(which(1,'fastops::Classify')),'沿用已驗證的 Geometry，避免重複檢查形狀'],
['尾端 ADD 的 ScaleTablesFor、BetaScaled',fmt(which(9,'ScaleTablesFor')+which(9,'BetaScaled')),'固定模型預存查表指標與索引，保留失效檢查'],
['尾端 ADD 的 npu_prepare_output',fmt(which(9,'npu_prepare_output')),'確認輸出緩衝區的快取所有權，保留必要的一致性維護']])+f"""### 第二個實驗｜把加 ε 和 RSQRT 合成一次查表

1. 在 `sw/project/fast_node.cc` 的 kScalarLut、kRsqrt 路徑確認兩節點相鄰、量化固定，且加 ε 的結果沒有其他使用者。只對符合條件的組合啟用。
2. 初始化時用原本兩張表合成 256 項結果，保留 int8 索引、第一步捨入與 RSQRT 的有效輸入限制。無法保證一致就走原路。逐一驗證全部輸入值，包含原本需要 fallback 的情形。
3. 兩段現在總共 {ms(3)+ms(4):.3f} ms，只有一部分能省。驗收用相同五筆輸入逐層比對，另用一般版 Invoke 驗證整體時間。追蹤版若有中間結果檢查，需保留對應語義。

### 平方差與尾端 ADD 的程式位置

- **平方差**　`sw/tflm_patches/tensorflow/lite/micro/kernels/squared_difference.cc` 約 238 行先做 BinarySupported，`sw/project/fast_kernel.h` 第 380 行在 RunBinary 再做一次。只傳遞同一次呼叫已驗證的形狀；動態的 prefix、period、別名仍要重算。
- **尾端融合**　`sw/project/ln_chain.h` 第 88、100 行複製參數，第 268–275 行搜尋 beta 快取。表格本來就有快取，可優先測試直接索引。第 45、58 等末端節點還會呼叫 `npu_api.h` 的 npu_lntail_run。當引擎處於 VLOAD 時已列入忙碌，不能重複算成可省的閒置時間。

### 怎麼判斷是否值得繼續？

先固定韌體、模型與輸入條件，只變更一個優化。每個版本檢查五筆輸出與原版逐位元組相同，再比較 16 組 LN 合計、一般版整體 Invoke 與程式碼大小。優先看整體耗時，避免把工作移到其他節點或初始化卻誤認為省下時間。

**重新評估收益**　先前估計可省 3–5 ms 缺乏實測依據。這次把 CPU 兩種讀取都壓到 1 拍，仍有 {metric('ID',0):.3f} ms 閒置。這個對照實驗只量讀取延遲的影響，未測得上述軟體改動的實際收益。

## 5　如何重現

- Desktop-WSL，版本 `7c9c4d6`。使用 [[04 FPGA 板測結果]] 的逐節點韌體及同版 ELF，在 Verilator 以 80 MHz 換算。這裡的閒置時間來自模擬，非實板計數器。
- 只統計 8 層 × 2 組 LN × 10 個節點，不含 Embedding。節點採 BeginEvent 至 EndEvent 入口，計入一部分追蹤與框架成本，不含節點間空檔。
- 基準 s0–s4，對照各 s0、s1。基準 1,790 筆與 06 原始計數逐欄一致，800 筆 LN 的閒置拍數逐節點對齊。所有測試通過 golden output。
- `profiling/results/ln_idle/{D.name}/`　states.csv 為狀態分類，functions.csv 與 hotspots.csv 為函式及行號，experiments.csv 為對照結果，40/lnpc.csv 為原始逐 PC 計數。
- `profiling/scripts/`　run_ln_idle.py、ln_sensitivity.sh、analyze_ln_idle.py。修改僅在模擬副本與分析腳本，未變更上板程式及 RTL。
"""

(D/'10.md').write_text(doc)

