"""Validate and compare three five-input FPGA captures with the archived node trace."""
import csv, json, sys, statistics, contextlib
from pathlib import Path
from software_profile import profile,save,sha
root=Path(__file__).resolve().parents[2]
dest=Path(sys.argv[1]).resolve()
src=root/'profiling/results/baseline/20261211_142848/model'
model=list(csv.DictReader((src/'nodes.csv').open()))
meta=json.loads((src/'manifest.json').read_text())
assert sha(root/meta['model'])==meta['sha256']
ref=root/'Platform/tools/profiles/24_80mhz.trace'
runs=[]
for n,p in enumerate([ref]+[dest/f'trace{i}.trace' for i in range(1,4)]):
    d=dest/('reference' if not n else 'run'+str(n))
    d.mkdir(exist_ok=True)
    with (d/'stats.txt').open('w') as f,contextlib.redirect_stdout(f):
        ops,blocks,nodes,totals=profile(p,d,model)
    runs.append((ops,blocks,nodes,totals))
metrics=[]
for mode in ['plain','trace']:
    rep=json.loads((dest/(mode+'.json')).read_text())
    assert rep['passed']==15 and rep['clock']==80000000
    assert rep['bit']==sha(root/'Platform/build/out.bit')
    for j,a in enumerate(rep['cycles'],1):
        for i,c in enumerate(a):
            nc=runs[j][3][i] if mode=='trace' else None
            metrics.append(dict(mode=mode,run=j,sample=i,cycles=c,ms=c/80000,node_cycles=nc))
    print(mode,[round(sum(a)/400000,5) for a in rep['cycles']],statistics.mean(sum(rep['cycles'],[]))/80000)
save(dest/'invoke.csv',metrics)
print('nodes ms',[round(sum(v[3])/400000,5) for v in runs])
for idx,key,file in [(0,'op','ops'),(1,'layer','layers'),(2,'node','nodes')]:
    tables=[{r[key]:r for r in v[idx]} for v in runs]
    rows=[]
    for name,r in tables[0].items():
        a=[t[name]['ms'] for t in tables[1:]]
        now=statistics.mean(a)
        rows.append({key:name,'reference_ms':r['ms'],'board_ms':now,'delta_ms':now-r['ms'],'share_pct':statistics.mean(t[name]['share'] for t in tables[1:]),'round1':a[0],'round2':a[1],'round3':a[2]})
    save(dest/('compare_'+file+'.csv'),rows)
    if not idx:
        for r in rows[:5]:print(r[key],*[round(r[k],5) for k in ['reference_ms','board_ms','share_pct']])
    if idx==2:
        for ids in [[47,48],[73,199],[46+42*l+j for l in range(8) for j in range(3)]]:
            print(ids[:2],sum(r['board_ms'] for r in rows if r[key] in ids))
print('COMPLETE')
