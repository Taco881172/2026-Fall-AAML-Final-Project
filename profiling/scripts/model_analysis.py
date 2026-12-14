"""Run with Python 3 and tflite==2.18.0. Reads the configured model without inference."""
import csv, json, hashlib, re, subprocess, sys
from pathlib import Path
from collections import Counter, defaultdict
from math import prod
from datetime import datetime
import tflite as t
import numpy as np

root = Path(__file__).resolve().parents[2]
sw = root/'Platform/sw'
cfg = dict(re.findall(r'^(MODEL_DIR|MODEL_FILE)\s*:=\s*(\S+)', (sw/'project.mk').read_text(), re.M))
path = sw/cfg['MODEL_DIR']/cfg['MODEL_FILE']
raw = path.read_bytes()
m = t.Model.GetRootAsModel(raw, 0)
assert m.SubgraphsLength()==1 and raw[4:8]==b'TFL3'
g = m.Subgraphs(0)
def enum(cls):
    return {v:k for k,v in vars(cls).items() if isinstance(v,int)}
types, codes = enum(t.TensorType), enum(t.BuiltinOperator)
def arr(obj, key):
    return [getattr(obj,key)(i) for i in range(getattr(obj,key+'Length')())]
ts, nodes, buffers = [], [], {}
for i in range(g.TensorsLength()):
    x=g.Tensors(i)
    sh=arr(x,'Shape')
    dt=types[x.Type()]
    assert all(d>=0 for d in sh)
    b=x.Buffer()
    size=m.Buffers(b).DataLength()
    if size: buffers[b]=size
    q=x.Quantization()
    ts.append(dict(id=i,name=x.Name().decode() if x.Name() else '',shape=sh,dtype=dt,
        bytes=prod(sh)*np.dtype(dt.lower()).itemsize,buffer=b,constant_bytes=size,
        scale=arr(q,'Scale') if q else [],zero=arr(q,'ZeroPoint') if q else [],
        axis=q.QuantizedDimension() if q else None))
def shape(i):
    return ts[i]['shape'] if i>=0 else None
weights,bias=set(),set()
for i in range(g.OperatorsLength()):
    o=g.Operators(i)
    oc=m.OperatorCodes(o.OpcodeIndex())
    op=codes[oc.BuiltinCode()]
    a,z=arr(o,'Inputs'),arr(o,'Outputs')
    ins,outs=list(map(shape,a)),list(map(shape,z))
    y=outs[0]
    mac=None
    flags=''
    if op=='FULLY_CONNECTED':
        n,k=ins[1]
        assert y[-1]==n and prod(ins[0])==prod(y)*k//n
        mac=prod(y)*k
        for idx,group in zip(a[1:3],[weights,bias]):
            if idx>=0 and ts[idx]['constant_bytes']: group.add(ts[idx]['buffer'])
    elif op=='BATCH_MATMUL':
        opts=t.BatchMatMulOptions()
        tab=o.BuiltinOptions()
        opts.Init(tab.Bytes,tab.Pos)
        l,r=ins
        u,k=l[-2:][::-1] if opts.AdjX() else l[-2:]
        h,v=r[-2:][::-1] if opts.AdjY() else r[-2:]
        assert k==h and list(np.broadcast_shapes(l[:-2],r[:-2]))+[u,v]==y
        mac=prod(y)*k
        flags=f'adjX={opts.AdjX()} adjY={opts.AdjY()}'
    nodes.append(dict(subgraph=0,node=i,op=op,version=oc.Version(),inputs=a,outputs=z,
        input_shapes=ins,output_shapes=outs,options=flags,macs=mac,
        output_elements=sum(map(prod,outs)),output_bytes=sum(ts[j]['bytes'] for j in z)))
groups=defaultdict(list)
for n in nodes: groups[n['op']].append(n)
ops=[]
bars=[]
for op,rows in groups.items():
    shapes=Counter(str(n['input_shapes'])+' -> '+str(n['output_shapes']) for n in rows)
    ops.append(dict(op=op,count=len(rows),macs=sum(n['macs'] for n in rows) if rows[0]['macs'] is not None else None,
        output_elements=sum(n['output_elements'] for n in rows),output_bytes=sum(n['output_bytes'] for n in rows),
        shape_counts=json.dumps(shapes)))
    if rows[0]['macs']:
        for s,c in shapes.items():
            val=sum(n['macs'] for n in rows if str(n['input_shapes'])+' -> '+str(n['output_shapes'])==s)
            bars.append((val,op,s,c))
assert sum(r['count'] for r in ops)==len(nodes)
trace=root/'Platform/tools/profiles/24_80mhz.trace'
samples=defaultdict(list)
for line in trace.read_text().splitlines():
    f=line.split()
    if f[:1]==['@N']: samples[f[1]].append((int(f[2]),f[3]))
expected=[(n['node'],n['op']) for n in nodes]
diff={s:[(k,x,y) for k,(x,y) in enumerate(__import__('itertools').zip_longest(expected,rows)) if x!=y] for s,rows in samples.items()}
out=root/'profiling/results/baseline'/datetime.now().strftime('%Y%m%d_%H%M%S')/'model'
out.mkdir(parents=True)
for name,rows in [('nodes',nodes),('tensors',ts),('ops',ops)]:
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
meta=dict(model=str(path.relative_to(root)),sha256=hashlib.sha256(raw).hexdigest(),schema=m.Version(),
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),tflite=t.__version__,
    subgraphs=1,inputs=arr(g,'Inputs'),outputs=arr(g,'Outputs'),file_bytes=len(raw),
    constants=sum(buffers.values()),fc_weights=sum(buffers[b] for b in weights),fc_bias=sum(buffers[b] for b in bias),
    trace_counts={s:len(v) for s,v in samples.items()},mismatches=diff)
(out/'manifest.json').write_text(json.dumps(meta,indent=2))
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="%d" style="background:white;font:15px monospace">'%(75+len(bars)*60),
     '<text x="20" y="28">BERT-Medium | Dense MACs by input and output shape</text>']
for j,(val,op,s,c) in enumerate(sorted(bars,reverse=True)):
    y=57+j*60
    svg.append(f'<text x="20" y="{y}">{op} {s} x {c}</text><rect x="20" y="{y+6}" width="{760*val/max(bars)[0]}" height="16" fill="#167b80"/><text x="800" y="{y+20}">{val:,} MACs</text>')
(out/'shapes.svg').write_text('\n'.join(svg+['</svg>']))
print(out.relative_to(root),len(ts),len(nodes),len(ops))
print('IO',list(map(shape,meta['inputs'])),list(map(shape,meta['outputs'])))
print('bytes',len(raw),meta['constants'],meta['fc_weights'],meta['fc_bias'])
print('trace',[(s,len(samples[s]),len(v)) for s,v in diff.items()])
print(' '.join(r['op']+'='+str(r['count']) for r in ops))
for val,op,s,c in sorted(bars,reverse=True): print(op[:2],c,val,s)
print('MAC',sum(x[0] for x in bars))
