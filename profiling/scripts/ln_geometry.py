import csv, collections
from pathlib import Path
d=Path('results/ln_idle/20261211_205311')
a={int(r['pc'],16):r['inline_stack'] for r in csv.DictReader((d/'address.csv').open())}
z=collections.Counter(); u=collections.Counter(); details=collections.Counter()
for r in csv.DictReader((d/'40/lnpc.csv').open()):
 n=int(r['node'])
 if n not in {i+42*l for i in (37,50) for l in range(8)}:continue
 addr=int(r['pc'],16); f=a[addr]; k=int(r['cycles']); flags=int(r['flags'])
 if flags&128: state='npu_cmd'
 elif flags&1:state='ex_run' if flags&8 else 'ex_hold'
 elif flags&4:state='mem'
 elif flags&16:state='ifetch'
 elif flags&32:state='mem'
 else:state='other'
 u[state]+=k
 if any(x in f for x in ('ClassifyOperand','fastops::Classify(','fastkernel::Geometry(','fastkernel::BinarySupported(')):
  caller='second' if 'RunBinary' in f else 'first' if 'SquaredDifferenceEval' in f else 'unresolved'
  z[caller,state]+=k
  details[n,caller,state]+=k
print('idle cycles mean',{k:v/5 for k,v in u.items()})
print('geometry cycles mean',{str(k):v/5 for k,v in z.items()})
with open('results/bmm_wait/20261212_123648/ln_geometry.csv','w') as h:
 w=csv.writer(h);w.writerow(['node','call','cpu_state','cycles_mean'])
 w.writerows([n,k,s,v/5] for (n,k,s),v in sorted(details.items()))

