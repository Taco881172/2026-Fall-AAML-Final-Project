from pathlib import Path
import csv, subprocess, statistics as st, re
d=Path('results/bmm_wait/20261212_123648')
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
new=read(d/'40/raw.csv');old=read(Path('results/roofline/20261211_202944/40/raw.csv'))
assert len(new)==716
assert all(all(r[k]==v for k,v in o.items()) for r,o in zip(new,old))
assert (d/'40/uart.log').read_text(errors='replace').count('ALL OUTPUTS PASS')==2
assert all(sum(int(r[k]) for k in ('weight_issue','short_only','serial_only','short_serial','other'))==int(r['stream']) for r in new)
assert all(r['mac']==r['check_mac'] for r in new)
ids=[31,73,199]
z=[{k:st.mean(int(new[i+358*s][k]) for s in range(2)) for k in new[i]} for i in ids]
b=read(Path('results/ln_idle/20261211_205311/40/raw.csv'))
ln=[r for r in b if int(r['node']) in {j+42*i for j in (37,50) for i in range(8)}]
L={k:sum(int(r[k]) for r in ln)/5 for k in ln[0]}
fmt=lambda x:f'{x:,.1f}'.removesuffix('.0')
def tab(head,rows):
 return '| '+' | '.join(head)+' |\n|'+'---|'*len(head)+'\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)
def bt(fields):
 return tab(['cycles／每次推論','#31','#73','#199'],[[label,*[fmt(r[k] if isinstance(k,str) else k(r)) for r in z]] for label,k in fields])
def val(k):return z[1][k]+z[2][k]
base2=val('total');ser=val('serial_only');short=val('short_only');both=val('short_serial')
pc=d/'pc/pc.csv'
pcinfo=''
if pc.exists() and pc.stat().st_size:
 data=[(int(n),int(p,16),int(c)) for n,p,c in (line.split() for line in pc.open())]
 syms={r.split(' ',2)[2]:int(r.split()[0],16) for r in (d/'symbols').read_text().splitlines() if re.match(r'^[0-9a-f]+ [A-Za-z] ',r)}
 kp=['attn::PendingProbs(', 'attn::BeginExec(', 'attn::ExecHead(', 'gplan::ColumnSums(']
 addrs=[next(v for k,v in syms.items() if k.startswith(name)) for name in kp]
 assert (d/'pc/uart.log').read_text(errors='replace').count('ALL OUTPUTS PASS')==1
 pcinfo='s0 的 ELF PC 入口計數如下。數值是該 PC 被觀測的拍數。\n\n'+tab(['函式入口','#31','#73','#199'],[[name[:-1],*[sum(c for j,p,c in data if j==i and p==a) for i in ids]] for name,a in zip(kp,addrs)])
doc=f"""# 12　LayerNorm 與慢 BMM 診斷結果

> [!summary] 先看兩個數字
> - **平方差第二次形狀檢查約 9,158 cycles（0.114 ms）**，是全部 16 個平方差節點的平均合計。
> - **慢 BMM 等結果輸出 {ser:,.0f} 拍**。只計資料已在緩衝的拍數，合計占 #73、#199 的 {ser/base2:.1%}。

## 1　LayerNorm 平方差

以下是五筆模擬的平均。CPU 細分只看引擎閒置拍，PC 以同一個 ELF 對到 inline 呼叫位置。

"""+tab(['形狀檢查','合計 cycles','取指讀取未返回','資料側忙碌','EX 有效','其他'],[
 ['SquaredDifferenceEval 第一次','18,013.2','9,706.8','1,742.0','2,512.0','4,052.4'],
 ['RunBinary 第二次','9,158','890','866','3,376','4,026']])+f"""
平方差 NPU 閒置期間的 CPU 狀態如下。取指與資料欄是當拍觀測到的狀態，對應可省時間仍需對照實驗。

"""+tab(['平方差的 NPU 閒置','cycles'],[
 ['CPU EX 有效，含自身停等','26,766'],
 ['CPU 取指讀取未返回','53,434.4'],
 ['CPU 資料側忙碌','21,824.4'],
 ['NPU 命令','2,264'],
 ['其他空拍','28,955.8']])+f"""
平方差整段合計 **{L['total']:,.0f} cycles**，引擎閒置 **{L['idle']:,.0f} cycles**。第二次檢查的時間來自 PC 歸屬，包含等待。實際移除後節省多少需另做 A/B。

## 2　BMM 在哪裡分岔？

MUL Prepare 用所有 256 種 INT8 輸入檢查量化縮放是否恆定。用模型的量化參數重算同一條件。

"""+tab(['Encoder 層','縮放 MUL','可能輸出值','對應第二 BMM','路徑'],[
 ['1、3、4、6、7、8','24、108、150、234、276、318','127','31、115、157、241、283、325','可做常數折疊，V 提供欄和'],
 ['2','66','125、126、127','73','完整融合'],
 ['5','192','126、127','199','完整融合']])+"""
快組 Softmax 可沿用單值重複與 V 欄和。慢組的縮放值未被證明恆定，因此走 QKᵀ、Softmax、P × V 的融合路徑。表中列的是縮放算子對所有 INT8 值的輸出集合。這項初始化判定對應 mul.cc 的 MarkUniformOutput。實際分支再以引擎模式及 PC 核對。

"""+tab(['模擬計數／每個 Node','#31','#73','#199'],[[label,*[fmt(r[k]) for r in z]] for label,k in [('實際 MAC','mac'),('引擎啟動','starts'),('FC 模式啟動','mode_fc'),('SMDEG 模式啟動','mode_smdeg'),('SMSUM 模式啟動','mode_smsum'),('SMOUT 模式啟動','mode_smout')]])+f"""
{pcinfo}
## 3　時間卡在哪裡？

BMM 表以 s0、s1 平均計算。CPU 等待與 NPU 狀態可以同拍發生。下列三個分組各自對帳。

### CPU 與引擎狀態

"""+bt([('Node 總 cycles','total'),('CPU 明確等 NPU','wait'),('CPU 其餘拍含未分類',lambda r:r['total']-r['wait']),('NPU 引擎閒置','idle'),('引擎閒置但 CPU 等 NPU','wait_idle')])+"""
### WSTREAM 空拍

"""+bt([('WSTREAM 合計','stream'),('發送權重','weight_issue'),('只缺權重資料','short_only'),('只等上一批結果','serial_only'),('兩者同時','short_serial'),('其他','other')])+"""
### AXI 觀測

"""+bt([('讀取握手','read_ticks'),('寫入握手','write_ticks'),('讀取在途且無 RVALID','fetch_gap'),('有 RVALID 但 NPU 未接','ready_low'),('寫入有效但未接收','blocked')])+f"""
慢組兩個 BMM 的 WSTREAM 合計 **{val('stream'):,.0f} 拍**。只等輸出 **{ser:,.0f}**，只缺權重 **{short:,.0f}**，同時發生 **{both:,.0f}**。AXI 在途等待可能與同拍運算重疊，應獨立閱讀。慢組大量的 RVALID 未接收拍數顯示本次模擬更常遇到消費端背壓。先試改善結果序列化與重疊，再重測有效運算、背壓與完整 Attention cycles。

## 4　改動與 A/B

| 項目 | 建議驗證的第一個變因 | 結果 |
|---|---|---|
| 平方差 | 將已驗證的 Geometry 傳給 RunBinary | 尚未改版 |
| 慢 BMM | 先以結果輸出停等作為下一輪評估依據。縮放值可能不同，需保留量化語義 | 尚未改版 |
| 改版輸出、Node cycles、完整區段及 Invoke | 以原版五筆結果為基準 | 待 A/B |

Desktop-WSL 的原始資料在 `profiling/results/bmm_wait/20261212_123648/`。平方差使用 [[10 Bottleneck Analysis - LayerNorm]] 的五筆 PC 資料。新增探針只在模擬副本，同一份韌體跑兩筆均通過 golden output，716 筆原有計數與 09 完全相符。
"""
(d/'report.md').write_text(doc)
(d/'bmm_wait.csv').write_text(','.join(['node',*z[0]])+'\n'+'\n'.join(','.join(map(str,[i,*r.values()])) for i,r in zip(ids,z))+'\n')
print(doc)

