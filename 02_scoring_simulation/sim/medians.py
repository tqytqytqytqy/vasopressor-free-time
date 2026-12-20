"""Compare marginal medians and the median of within-person differences.
Reuses the source setup of score_matrix.py. Writes aggregate summaries only."""
import os,contextlib,io
from pathlib import Path
import pandas as pd,numpy as np
with contextlib.redirect_stdout(io.StringIO()):
 import score_matrix as sm
root=Path(__file__).resolve().parent
v=pd.read_csv(root/'joint_distribution.csv').set_index(['db','days'])
out=[]
for db in ['MIMIC-IV','SICdb','eICU']:
 with contextlib.redirect_stdout(io.StringIO()):
  d,vv,other,k=sm.setup(db)
 rng=np.random.default_rng(20261213)
 scores=[]
 for days in (7,28):
  h=days*86400;c=d.C.to_numpy();t=d.death_time.to_numpy()
  end=np.where((~d.D&~d.U).to_numpy(),np.minimum(h,t),np.minimum(h,c))
  a=np.asarray([sm.score(vv[j]+(other[j] if db!='SICdb' else []),e) for j,e in zip(d.index,end)],float)[:,[0,2]]
  a[t<=h]=0
  r=v.loc[db,days]
  assert np.allclose(a.mean(axis=0),[r.mean4,r.mean24]) and (a[:,0]>=a[:,1]).all()
  assert np.median(a[:,0]-a[:,1])==r.p50
  scores.append(a/24)
 x=np.hstack(scores)
 m=np.median(x,axis=0)
 if db=='eICU':
  units=list(d.groupby('site').indices.values());assert len(units)==104
  b=np.asarray([np.median(x[np.concatenate([units[j] for j in z])],axis=0) for z in rng.integers(len(units),size=(3000,len(units)))])
 else:
  b=np.vstack([np.median(x[rng.integers(len(x),size=(100,len(x)))],axis=1) for _ in range(30)])
 for n,days in [(0,7),(2,28)]:
  lo,hi=np.quantile(b[:,n]-b[:,n+1],[.025,.975])
  out.append(dict(db=db,days=days,N=len(x),median4=m[n],median24=m[n+1],difference=m[n]-m[n+1],lo=lo,hi=hi,median_paired_difference=np.median(x[:,n]-x[:,n+1])))
pd.DataFrame(out).to_csv(root/'medians.csv',index=False,float_format='%.8f')
print(pd.DataFrame(out).round(3).to_string(index=False))
