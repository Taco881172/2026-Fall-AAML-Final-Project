import csv, json, math
from pathlib import Path
import tflite
d=Path('results/baseline/20261211_142848/model')
nodes=list(csv.DictReader((d/'nodes.csv').open()))
ts=list(csv.DictReader((d/'tensors.csv').open()))
m=tflite.Model.GetRootAsModel(Path('../Platform/sw/models/bert_medium_int8.tflite').read_bytes(),0)
def meta(i):
 t=ts[i]
 return [json.loads(t[f])[0] for f in ('scale','zero')]
def rounded(x,s):
 return (x>>s)+int((x&((1<<s)-1))>(((1<<s)-1)>>1)+(x<0)) if s else x
for l in range(8):
 n=nodes[24+42*l]
 i,k=json.loads(n['inputs']);o=json.loads(n['outputs'])[0]
 si,zi=meta(i);sk,zk=meta(k);so,zo=meta(o)
 byte=m.Buffers(int(ts[k]['buffer'])).Data(0)
 q=byte if byte<128 else byte-256
 coef=si*sk/so
 frac,shift=math.frexp(coef); mult=math.floor(frac*(1<<31)+.5)
 values={max(-128,min(127,zo+rounded(((a-zi)*(q-zk)*mult+(1<<30))//(1<<31),-shift))) for a in range(-128,128)}
 single={max(-128,min(127,zo+(((a-zi)*(q-zk)*mult+(1<<(30-shift)))>>(31-shift)))) for a in range(-128,128)}
 print(l+1,n['node'],q,sorted(values),sorted(single))

