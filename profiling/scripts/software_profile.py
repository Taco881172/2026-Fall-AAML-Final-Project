"""Software profile for the checked BERT-Medium graph. Standard library only."""
from pathlib import Path
import csv,json,hashlib,subprocess,statistics as st,datetime,ast
from xml.etree import ElementTree as ET
mean=st.mean
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,rows):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def group(i):
    if i<17:return 0,'Input'
    if i>=353:return 9,'Head'
    l,j=divmod(i-17,42)
    return l+1,('Attention' if j<18 else 'FFN' if j in (29,30) else 'Residual+LN')
def profile(trace,out,model):
    samples=[[] for _ in range(5)]
    for line in trace.read_text().splitlines():
        f=line.split()
        if f[:1]!=['@N']:continue
        _,s,i,op,c,h,b=f
        assert s in ['s0','s1','s2','s3','s4']
        samples[int(s[1])].append((int(i),op,int(c),h,int(b)))
    ref=[(i,op) for i,op,*_ in samples[0]]
    assert [i for i,o in ref]==list(range(358))
    for a in samples: assert [(i,o) for i,o,*_ in a]==ref
    names=[o for i,o in ref]
    assert names[17:353]==names[17:59]*8
    if model:
        assert [(int(r['node']),r['op']) for r in model]==ref
        for start in range(17,353,42):
            for j,k in [(17,18),(29,30),(30,31)]:
                assert set(ast.literal_eval(model[start+j]['outputs'])) & set(ast.literal_eval(model[start+k]['inputs']))
    totals=[sum(r[2] for r in a) for a in samples]
    def cycles(ids):return [sum(a[i][2] for i in ids) for a in samples]
    def share(v):return mean([100*x/y for x,y in zip(v,totals)])
    def summary(ids):
        v=cycles(ids)
        return dict(count=len(ids),avg_cycles_per_call=mean(v)/len(ids),ms=mean(v)/80000,share=share(v),min_cycles=min(v),max_cycles=max(v),**{'s'+str(j):x for j,x in enumerate(v)})
    ops=[dict(op=o,**summary([i for i,n in ref if n==o])) for o in sorted(set(names))]
    ops.sort(key=lambda r:-r['share'])
    layers=[]
    for l in range(10):
        ids=[i for i,o in ref if group(i)[0]==l]
        parts={k:mean(cycles([i for i in ids if group(i)[1]==k]))/80000 for k in ['Attention','FFN','Residual+LN','Input','Head']}
        layers.append(dict(layer=l,first=ids[0],last=ids[-1],**parts,**summary(ids)))
    for j in range(5):
        for rows in [ops,layers]:assert sum(r['s'+str(j)] for r in rows)==totals[j]
    nodes=[]
    for i,o in ref:
        l,k=group(i)
        pair=0<l<9 and (i-17)%42 in [17,18,30,31]
        nodes.append(dict(node=i,op=o,layer=l,block=k,fusion='check' if pair else 'unknown',**summary([i])))
    nodes.sort(key=lambda r:-r['avg_cycles_per_call'])
    if model:
        for r in nodes:r['shape']=model[r['node']]['output_shapes']
        save(out/'samples.csv',[dict(sample=j,node=i,op=o,cycles=c,ms=c/80000,checksum=h,bytes=b,layer=group(i)[0],block=group(i)[1],shape=model[i]['output_shapes']) for j,a in enumerate(samples) for i,o,c,h,b in a])
        for name,rows in [('ops',ops),('nodes',nodes),('layers',layers)]:save(out/(name+'.csv'),rows)
    def chart(name,title,rows,colors,mode):
        svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',width='940',height=str(90+len(rows)*31))
        def el(tag,**kw):return ET.SubElement(svg,tag,{k:str(v) for k,v in kw.items()})
        def label(x,y,s,size=15):el('text',x=x,y=y,fill='#18344a',style=f'font:{size}px sans-serif').text=s
        el('rect',width='100%',height='100%',fill='#f6f9fb')
        label(20,30,title,20)
        mx=max(max(v) if mode else sum(v) for _,v in rows)
        for j,(key,v) in enumerate(rows):
            y=65+j*31
            label(18,y,key,14)
            x=215
            for a,val in enumerate(v):
                w=590*val/mx
                if mode:el('circle',cx=x+w,cy=y-11+3*a,r=2.8,fill=colors[a])
                else:
                    el('rect',x=x,y=y-13,width=w,height=16,fill=colors[a%len(colors)])
                    x+=w
            label(821,y,f'{mean(v) if mode else sum(v):.3f}')
        p=out/(name+'.svg')
        ET.ElementTree(svg).write(p,encoding='utf-8')
        ET.parse(p)
    chart('op_share','OP  /  mean share (%)',[(r['op'],[r['share']]) for r in ops],['#117b79'],False)
    chart('encoder_time','Encoder  /  ms     1. Attention       2. FFN       3. Residual + LN',[(str(r['layer']),[r[k] for k in ('Attention','FFN','Residual+LN')]) for r in layers[1:9]],['#24527a','#0d9488','#d99132'],False)
    chart('top20','Top 20  /  ms     dots top to bottom: s0 to s4     right: mean',[(str(r['node'])+' '+r['op'],[x/80000 for x in cycles([r['node']])]) for r in nodes[:20]],['#274366','#14847a','#cd643d','#9563a8','#316fb5'],True)
    print(totals,mean(totals)/80000)
    for k in ['Attention','FFN','Residual+LN']:
        v=cycles([i for i,o in ref if group(i)[1]==k])
        print(k,mean(v)/80000,share(v))
    for j in [29,30,31,14,18]:
        print(j,[round(mean(cycles([17+42*l+j]))/80000,3) for l in range(8)])
    for ids in [[47,48],[46+42*l+j for l in range(8) for j in range(3)],[73,199],[35+42*l for l in range(8)]]:
        v=cycles(ids)
        print(ids[:2],mean(v)/80000,share(v),min(v),max(v))
    print('figures',*[sha(out/(n+'.svg'))[:12] for n in ['op_share','encoder_time','top20']])
    return ops,layers,nodes,totals
if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]
    base=root/'profiling/results/baseline'
    src=base/'20261211_142848/model'
    trace=root/'Platform/tools/profiles/24_80mhz.trace'
    model=list(csv.DictReader((src/'nodes.csv').open()))
    meta=json.loads((src/'manifest.json').read_text())
    assert sha(root/meta['model'])==meta['sha256']
    assert sha(trace)=='7b8c14807125cfa4cb2bd36b80ce4a21c793605f016c9a0f01c73e0c28b18635'
    out=base/datetime.datetime.now().strftime('%Y%m%d_%H%M%S')/'software'
    out.mkdir(parents=True)
    print(out.relative_to(root))
    *_,totals=profile(trace,out,model)
    meta.update(trace=str(trace.relative_to(root)),trace_sha256=sha(trace),clock_mhz=80,model_csv=str(src.relative_to(root)),cycles=totals,script_sha256=sha(Path(__file__)),grouping='By recorded node, FC+ADD fusion unconfirmed. Layers 0 and 9 are input and head.')
    (out/'manifest.json').write_text(json.dumps(meta,indent=2))
    print('verified',*[len(list(csv.DictReader((out/(s+'.csv')).open()))) for s in ['samples','ops','layers','nodes']])
