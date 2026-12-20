"""First in-hospital gap sensitivity. No records written. See README.md for environment variables."""
import os,sys,contextlib,io
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,os.environ['PRIOR_ROOT']+'/score')
import score_matrix as sm
H=3600
out=Path(os.environ['VASO_OUT']);out.mkdir(exist_ok=True,parents=True)
d,v,o,k=sm.setup('MIMIC-IV')
x=pd.read_pickle(sm.cp.base/'main/private/features.bin').reindex(d.index)
z=x.imv.to_numpy(int)
assert sum(z)==1320 and len(z)==3520 and set(z)=={0,1}
c=d.C.to_numpy()/H;r=d.R.to_numpy()/H;f=d.death_time.to_numpy()/H
live=(~d.D&~d.U).to_numpy()
end=np.minimum.reduce([k.groupby('pid').begin.min().reindex(d.index).fillna(np.inf).to_numpy()/H,f,d.discharge_time.to_numpy()/H,np.full(len(z),168)])
eligible=live&(c<24)&(c<r)&(end>c)
assert sum(eligible&(end>=c+7))==530
idx=np.where(eligible)[0]
assert all(not v[d.index[j]] for j in idx)
print("Eligible",len(idx),'overlap to 48 h',round(np.sum(np.minimum(end[idx],48)-c[idx])))
edges=[4,8,12,24,48]
rng=np.random.default_rng(20261216)
data=[]
for a,b in zip(edges,edges[1:]):
 for g in (0,1):
  obs=np.sum(np.clip(np.minimum(c,r)[z==g]-a,0,b-a))
  who=(z==g)&(r>a)&(r<=b)&(r<=c)
  spans=np.array([(v[i][0][1]-v[i][0][0])/H for i in d.index[who]])
  assert len(spans)>=5
  data.append((a,b,g,obs,spans))
assert sum(len(l) for a,b,g,t,l in data if b<=24)==815
assert sum(len(l) for a,b,g,t,l in data if b==48)==165
pd.DataFrame([(a,b,g,hrs,len(ds),1000*len(ds)/hrs,np.median(ds)) for a,b,g,hrs,ds in data],columns='from_h through_h invasive4 at_risk_h events rate1000 median_span'.split()).to_csv(out/'gap_rates.csv',index=False)
def base(i):
 p=d.index[i]
 if f[i]<=168:return np.zeros(2)
 return np.array(sm.score(v[p]+o[p],(168 if live[i] else min(c[i],168))*H))[::2]
ref=np.array([base(i) for i in range(len(z))])
assert round((ref[:,0]-ref[:,1]).mean(),2)==3.69 and round(ref[:,0].mean(),2)==136.30
print('Base',ref.mean(0))
# Bayesian bootstrap of observed first-course spans. Gamma with shape events+1/2 and rate person-time.
def sim(delta):
 onset=np.full(len(d),np.inf);stop=np.zeros(len(d))
 for a,b,g,t,ds in data:
  ix=idx[(z[idx]==g)&(c[idx]<b)&(end[idx]>a)&~np.isfinite(onset[idx])]
  rate=delta*rng.gamma(len(ds)+.5,1/t)
  t0=np.maximum(c[ix],a)+rng.exponential(1/rate,len(ix))
  ok=t0<np.minimum(end[ix],b)
  J=ix[ok]
  onset[J]=t0[ok]
  stop[J]=np.minimum(onset[J]+rng.choice(ds,len(J),p=rng.dirichlet(np.ones(len(ds)))),end[J])
 updated=ref.copy()
 for i in np.where(np.isfinite(onset)&(f>168))[0]:
  pid=d.index[i]
  assert onset[i]>c[i] and stop[i]<=end[i] and stop[i]>onset[i]
  updated[i]=sm.score([(onset[i]*H,stop[i]*H)]+o[pid],168*H)[::2]
 assert np.all(updated<=ref+1e-6)
 avg=updated.mean(0)
 return np.isfinite(onset).sum(),avg[0],avg[1],avg[0]-avg[1],np.mean(ref[:,1]-updated[:,1])
rows=[]
for delta in [.25,.5,1]:
 sims=np.array([sim(delta) for _ in range(500)])
 row=[len(idx),delta,*sims.mean(0),*np.quantile(sims[:,3],[.025,.975]),sims[:,3].std(ddof=1)/np.sqrt(len(sims))]
 print(np.round(row,6));rows.append(row)
pd.DataFrame(rows,columns='N multiplier starts mean4 mean24 difference loss24 draw_p025 draw_p975 mcse_gap'.split()).to_csv(out/'gap_scenarios.csv',index=False)
