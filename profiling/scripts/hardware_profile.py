import csv,json,sys,re,statistics,shutil
from pathlib import Path
D=Path(sys.argv[1]).resolve()
B=D.parents[1]/'board/20261211_145135'
def read(f):
 return [{k:int(v) for k,v in r.items()} for r in csv.DictReader(f.open())]
def write(name,rows):
 with (D/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def trace(f):
 return [l.split() for l in f.read_text(errors='replace').splitlines() if l.startswith('@N ')]
board=[trace(B/f'trace{i}.trace') for i in (1,2,3)]
allrows=[]; checks={}
for l in (40,20,80):
 d=D/str(l)
 n=5 if l==40 else 2
 rows=read(d/'raw.csv')
 t=trace(d/'uart.log')
 assert len(rows)==len(t)==n*358,(l,len(rows),len(t))
 log=(d/'uart.log').read_text(errors='replace')
 assert log.count('ALL OUTPUTS PASS')==n
 checks[l]=dict(samples=n,passed=n,rows=len(rows))
 for i,r in enumerate(rows):
  assert (r['sample'],r['node'])==divmod(i,358)
  assert all(b[i][1:4]==t[i][1:4] and b[i][5:]==t[i][5:] for b in board)
  assert sum(list(r.values())[17:])==r['total']
  r.update(latency=l,op=t[i][3],board=round(statistics.mean(int(b[i][4]) for b in board),2),uart=int(t[i][4]),busy=r['total']-r['idle'],other=r['total']-r['wait']-r['unknown'])
  assert r['other']>=0
  allrows.append(r)
def select(keys):
 return [{k:r[k] for k in ('latency sample node op '+keys).split()} for r in allrows]
write('summary.csv',select('start invoke total wait other unknown busy commands done board uart'))
write('npu.csv',select('starts idle bias xload stream finish ywrite end ew vload ytox mean issue n'))
write('memory.csv',select('read write first blocked cache'))
shutil.copy(D/'40/timeline.csv',D/'timeline.csv')
(D/'manifest.json').write_text(json.dumps(dict(checks=checks,hashes=(D/'hashes').read_text(),units='cycles, bytes',scope='20/80: s0 warmup and s1; 40: s0-s4'),indent=2))

def group(l,ids,s=1):
 rr=[r for r in allrows if r['latency']==l and r['sample']==s and r['node'] in ids]
 return {k:sum(r[k] for r in rr) for k in rr[0] if k!='op'}
def chart(name,title,rows,keys,labels,den=None):
 h=95+len(rows)*39
 a=[f'<svg xmlns="http://www.w3.org/2000/svg" width="740" height="{h}" font-family="Segoe UI,Microsoft JhengHei,sans-serif" fill="#17324c"><rect width="100%" height="100%" rx="12" fill="#f7fafc"/><text x="18" y="28" font-size="19" font-weight="bold">{title}</text>']
 colors=['#107b78','#6b9edb','#dc9238','#8e74b7','#a4afb9']
 for i,k in enumerate(labels):
  x=18+i*143
  a.append(f'<rect x="{x}" y="46" width="12" height="12" fill="{colors[i]}"/><text x="{x+17}" y="58" font-size="14">{k}</text>')
 mx=den or max(r['total'] for _,r in rows)
 for i,(key,r) in enumerate(rows):
  y=78+39*i;x=105
  a.append(f'<text x="15" y="{y+17}">{key}</text>')
  for j,k in enumerate(keys):
   w=510*r[k]/mx
   a.append(f'<rect x="{x}" y="{y}" width="{w}" height="22" fill="{colors[j]}"/>')
   x+=w
  a.append(f'<text x="630" y="{y+17}">{r["total"]:,}</text>')
 (D/name).write_text(''.join(a)+'</svg>')
bmm=[(str(i),group(40,[i])) for i in range(31,326,42)]
ffn=[(str(i)+'–'+str(i+2),group(40,range(i,i+3))) for i in range(46,341,42)]
for _,r in ffn:r['rest']=r['busy']-r['stream']-r['xload']-r['ew']
chart('bmm.svg','BMM  ·  s1  /  cycles',bmm,['wait','other','unknown'],['CPU 等 NPU','CPU 其他','未分類'])
chart('ffn.svg','FFN  ·  s1  /  cycles',ffn,['stream','xload','ew','rest','idle'],['權重串流','輸入載入','逐元素','其他忙碌','引擎閒置'])
bins=read(D/'timeline.csv')
a=['<svg xmlns="http://www.w3.org/2000/svg" width="740" height="245" font-family="Segoe UI,Microsoft JhengHei,sans-serif" fill="#17324c"><rect width="740" height="245" rx="12" fill="#f7fafc"/><text x="18" y="28" font-size="19">Node 73  ·  s1  /  每 512 cycles 的活動比例</text>']
for j,(key,label) in enumerate(zip(['wait','busy','axi'],['CPU 等待','NPU 忙碌','AXI 傳輸'])):
 y=91+j*56
 a.append(f'<text x="12" y="{y-12}">{label}</text><rect x="100" y="{y-42}" width="610" height="42" fill="#e4ebf1"/>')
 for i,r in enumerate(bins):
  h=42*r[key]/512;w=610/len(bins)
  a.append(f'<rect x="{100+w*i}" y="{y-h}" width="{w+.05}" height="{h}" fill="{["#107b78","#487cbf","#cf812b"][j]}"/>')
a.append(f'<text x="100" y="230">0</text><text x="710" y="230" text-anchor="end">{512*len(bins):,} cycles</text></svg>')
(D/'timeline.svg').write_text(''.join(a))
verify=[]
for s in range(5):
 rr=[r for r in allrows if r['latency']==40 and r['sample']==s]
 a=sum(r['total'] for r in rr)
 span=rr[-1]['start']+rr[-1]['total']-rr[0]['invoke']
 assert rr[0]['invoke'] and span>=a
 verify.append([f's{s}',a,round(sum(r['board'] for r in rr)),span,span-a])
g=[('全部',range(358)),('31',[31]),('73',[73]),('199',[199]),('46–48',range(46,49)),('340–342',range(340,343)),('34',[34]),('35',[35])]
def table(head,rows):
 return '| '+head+' |\n|'+'---|'*(head.count('|')+1)+'\n'+''.join('| '+' | '.join(f'{v:,}' if type(v)==int else str(v) for v in row)+' |\n' for row in rows)+'\n'
def tab(head,keys,extra=lambda r:[]):
 out=[]
 for name,ids in g:
  r=group(40,ids)
  out.append([name]+[r[k] for k in keys.split()]+extra(r))
 return table('Node | '+head,out)
doc='''## 2　硬體時間分配

以下三張表取 **s1、讀取延遲 40 cycles**。全部指 358 個節點區間，排除節點間的時間。CPU 三欄互斥。NPU 忙碌時 CPU 可能也在等待，兩者不能相加。

'''+tab('總 cycles | 等 NPU | CPU 其他 | 未分類 | NPU 忙碌率','total wait other unknown',lambda r:[f"{r['busy']/r['total']:.1%}"])+'''### 引擎狀態（cycles）

'''+tab('啟動次數 | 載入 X | 權重串流 | 逐元素 | 寫回狀態 | MAC 發送率','starts xload stream ew ywrite',lambda r:[f"{r['issue']/r['stream']:.1%}" if r['stream'] else '—'])+'''發送率只計權重串流期間 p1_v 有效的比例。其他狀態另存 npu.csv。

### NPU 記憶體介面

'''+tab('讀 B | 寫 B | 等首筆 cycles | 寫入受阻 cycles | Cache 維護 cycles','read write first blocked cache')+'''等首筆資料的區間可能和運算重疊。Cache 欄只計維護命令。

## 3　改變讀取延遲，哪些區段受影響？

固定 s1，各欄為節點區間 cycles。設定同時影響 CPU 指令、資料和 NPU 讀取。

'''+table('Node | 20 | 40 | 80 | 40 → 20 節省',[[k,*[group(l,ids)['total'] for l in (20,40,80)],f"{1-group(20,ids)['total']/group(40,ids)['total']:.1%}"] for k,ids in g])+'''## 4　圖表

![[hw_191927/bmm.svg]]

![[hw_191927/ffn.svg]]

![[hw_191927/timeline.svg]]

時間軸只顯示完整的 512-cycle 視窗。AXI 活動表示當拍有讀或寫握手。

## 5　驗收與資料來源

'''+table('樣本 | 模擬節點合計 | 板測節點合計（三輪平均） | 模擬 Invoke 入口至最後 EndEvent | 其中節點外',verify)
def fmt(r):return f"{r:,}"
def gr(ids):return group(40,ids)
for l in (40,20,80):
 for s in range(5 if l==40 else 2):
  rows=[r for r in allrows if r['sample']==s and r['latency']==l]
  assert all(r['commands']==r['done'] for r in rows)
  assert all(x['start']+x['total']<=y['start'] for x,y in zip(rows,rows[1:]))
  assert all(rows[i]['starts']==(26 if i in (73,199) else 1) for i in range(31,326,42))
  assert rows[34]['starts']==0 and rows[35]['starts']==4
fids=[i+j for i in range(46,341,42) for j in range(3)]
f=gr(fids);total=gr(range(358))
a=gr([73,199]);q=gr([31])
intro=f"""# 06　Hardware Profiling 結果

> [!summary] 下一步先看 FFN，再追兩個慢 BMM
> **8 組 FFN 占節點時間 {f['total']/total['total']:.1%}**，其中 {f['stream']/f['total']:.1%} 在權重串流狀態。#73、#199 合計占 {a['total']/total['total']:.1%}。若先追單一異常，從 #73 入手最容易看出差異。
>
> 這是 Desktop-WSL 上的 Verilator 全系統模擬。板測比較來自 [[04 FPGA 板測結果]]。節點位置見 [[01 模型靜態分析]]，方法見 [[05 Hardware Profiling 設計]]。

## 1　三個問題的答案

| 區段 | 觀察（s1，40 cycles） | 建議 |
|---|---|---|
| FFN | 46–48 寫回 64,000 B，340–342 只寫 3,072 B。兩者的權重串流都約 52.5 萬拍 | 優先研究每拍處理的權重數。先核對 AXI 和 MAC 資料寬度，再估硬體成本 |
| BMM | #73、#199 各啟動 26 次，另六層各 1 次。#73 讀取量是 #31 的 {gr([73])['read']/q['read']:.1f} 倍 | 比對 attention chain 的分支條件與資料重用。這輪沒有記錄分支旗標，尚不能確定觸發原因 |
| Attention 輸出 | #34 的引擎啟動為 0，#35 啟動 4 次，含 65,605 拍權重串流 | 把 #34–35 合看。同樣地，#47 沒有啟動，#48 才出現第二段矩陣運算 |

**把讀取延遲從 40 降到 20**，全部節點省下 {1-group(20,range(358))['total']/total['total']:.1%}，八組 FFN 省下 {1-group(20,fids)['total']/f['total']:.1%}。這項實驗只改讀取延遲，沒有增加頻寬。即使首筆等待很長，也不能直接當成可省下的時間。

### 同一位置的八個 BMM

"""+table('Node | 板測 cycles（三輪平均） | 模擬 cycles | 啟動 | 權重串流 | 讀 B | 寫 B',[[k,round(r['board']),r['total'],r['starts'],r['stream'],r['read'],r['write']] for k,r in bmm])
(D/'report.md').write_text(intro+doc+"""
- 40 cycles 完成 s0–s4，5/5 通過 golden output。20、80 各跑 s0、s1，兩組皆 2/2 通過。比較固定用 s1。
- 共 3,222 筆節點紀錄。已核對三輪板測的 Node ID、OP 順序、引擎狀態加總、命令與完成數。UART 的節點 checksum 欄為零，正確性依最終輸出驗證。
- CPU 等待要求命令未完成且 EX 停等。命令和停等訊號不一致的拍數單列。節點用 prof_pc 觀察 BeginEvent 到 EndEvent，與韌體內計時位置不同。Invoke 欄截止最後一個 EndEvent，未含函式返回。
- 模擬的寫入端可立即收資料，背壓為零不能推論實板情況。模型中的串流發送率也無法代表每條 MAC lane 的利用率。
- WSL 目錄 `profiling/results/hardware/"""+D.name+"""/`。summary.csv 含逐節點與板測比較，npu.csv 和 memory.csv 為硬體計數，timeline.csv 為 #73 的時間軸。各延遲目錄保留原始紀錄。
""")

