"""Internal checks for rates during first courses. Input frames stay in memory."""
from pathlib import Path
import numpy as np,pandas as pd,json,os
os.umask(0o077)
def save(obj,name):
 p=Path(__file__).resolve().parent/(name+'.json')
 p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def summary(d):
 return dict(n=len(d),peak_q=d.peak.quantile([.25,.5,.75,.99]).tolist(),terminal_q=d.terminal.quantile([.25,.5,.75,.99]).tolist())
def sweep(z,starts,ends):
 assert not z[['pid','a','b','eq','agent']].isna().any().any()
 assert z['eq'].gt(0).all() and np.isfinite(z['eq']).all() and z.a.lt(z.b).all()
 assert (z.groupby('pid').a.min()==starts.sort_index()).all()
 assert (z.groupby('pid').b.max()==ends.sort_index()).all()
 per=[]
 for _,x in z.groupby('pid'):
  x=x.sort_values('a')
  a,b,n,g=[x[k].to_numpy() for k in ['a','b','eq','agent']]
  unique=np.unique(g)
  times=np.unique(np.r_[a,b])[:-1]
  score=np.zeros(len(times))
  overlap=False
  for agent in unique:
   j=g==agent
   mask=(a[j,None]<=times)&(b[j,None]>times)
   overlap|=bool((mask.sum(0)>1).any())
   score+=(mask*n[j,None]).max(0)
  # Independent boundary check: peak can first be reached only at a start;
  # the final pre-stop rate is fully determined by intervals ending last.
  terminal=sum(n[(g==agent)&(b==b.max())].max(initial=0.) for agent in unique)
  check=0.; active={}
  for idx,t in enumerate(a):
   active={k:v for k,v in active.items() if b[k]>t};active[idx]=g[idx]
   by={}
   for k,drug in active.items():by[drug]=max(n[k],by.get(drug,0))
   check=max(check,sum(by.values()))
  assert abs(check-score.max())<1e-9 and abs(terminal-score[-1])<1e-9
  per.append((score.max(),score[-1],overlap))
 q=pd.DataFrame(per,columns=['peak','terminal','overlap'])
 assert q.terminal.between(0,q.peak,inclusive='right').all()
 return dict(full=summary(q),overlap=int(q.overlap.sum()),no_overlap=summary(q[~q.overlap]))
