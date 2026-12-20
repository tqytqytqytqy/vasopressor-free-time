"""Synthetic two-arm score perturbation, licensed local MIMIC-IV inputs, aggregate output."""
import os,numpy as np,pandas as pd
from pathlib import Path
import compete as cp
H=3600
out=Path(os.environ['VASO_OUT'])
d,v,T=cp.mimic()
assert len(d)==3520
v=v.sort_values(['pid','a'])
v[['a','b']]=v[['a','b']].sub(v.pid.map(T),axis=0)
v['rank']=v.groupby('pid').cumcount()
assert (v.loc[v['rank']==0,'b']==0).all()
restart=d.R.le(24*H);assert restart.sum()==815
off=d.C-v.groupby('pid').b.max().reindex(d.index)
assert off.ge(0).all()
early=(~d.U & ~d.D & (d.C<=168*H) & (off>16*H))
assert (d.C.loc[early]-12*H>4*H).all()
def derive(mask,erase):
 t=v[~(v['rank'].eq(1)&v.pid.isin(restart.index[restart])&erase)].copy()
 cut=np.minimum(d.C-12*H*(early&mask).astype(int),168*H)
 t['en']=np.minimum(t.groupby('pid').a.shift(-1).fillna(np.inf),t.pid.map(cut))
 t['gap']=(t.en-t.b).clip(lower=0)/H
 scores=np.column_stack([t[t.gap.ge(k)].groupby('pid').gap.sum().reindex(d.index,fill_value=0).to_numpy() for k in [4,24]])
 assert (scores>=0).all() and np.all(scores[:,0]>=scores[:,1]) and np.all(scores[:,0]<=168+1e-6)
 return scores
y=derive(False,False); z=derive(False,True);a=derive(True,False);b=derive(True,True)
assert np.allclose(y.mean(axis=0),[65.17,57.97],atol=.005) and np.isclose((y[:,0]-y[:,1]).mean(),7.2049983)
assert np.all(z>=y-1.e-8) and np.all(a<=y+1.e-8)
assert np.allclose(y[~early],a[~early])
assert np.allclose(y[~restart],z[~restart])
assert np.allclose((y-a)[early,0],12)
pr=.30
res=[]
def pair(u):return np.column_stack([u,u[:,0]-u[:,1]])
for k in [500,2000]:
 rng=np.random.default_rng(20261214+k)
 reps=10000;parts=[]
 for i in range(reps//100):
  cidx=rng.integers(0,len(d),size=(100,k));eidx=rng.integers(0,len(d),size=(100,k))
  delete=(rng.random((100,k))<pr)[:,:,None]
  control=pair(y)[cidx];m=control.mean(axis=1);var=control.var(axis=1,ddof=1)
  scenarios=[(y,y,0),(y,z,pr),(a,a,0),(a,b,pr)]
  outputs=[]
  for first,second,p in scenarios:
   case=np.where(delete,pair(second)[eidx],pair(first)[eidx])
   est=case.mean(axis=1)-m;se=np.sqrt((var+case.var(axis=1,ddof=1))/k)
   outputs.append(np.stack([est,se],axis=2))
  parts.append(np.stack(outputs,axis=1))
 sims=np.concatenate(parts)
 for j,((u,w,p),lab) in enumerate(zip(scenarios,['unchanged','remove','earlier','both'])):
  truth=pair((1-p)*u+p*w-y).mean(axis=0)
  target=p*pair(z-y).mean(axis=0)
  est=sims[:,j,:,0];se=sims[:,j,:,1]
  assert np.allclose(est.mean(axis=0),truth,atol=0.16)
  for i,rule in enumerate([4,24,'interaction']):
   reject=100*np.mean(abs(est[:,i])>1.959964*se[:,i])
   cover=100*np.mean(abs(est[:,i]-truth[i])<=1.959964*se[:,i])
   res.append(dict(n_arm=k,scenario=lab,rule=rule,original_endpoint=target[i],assigned_endpoint=truth[i],shift=truth[i]-target[i],mcmean=est[:,i].mean(),se_mean=est[:,i].std()/100,exclude0_pct=reject,coverage_assigned=cover,coverage_original=100*np.mean(abs(est[:,i]-target[i])<=1.959964*se[:,i]),earlier_eligible=int(early.sum()),both=int((early&restart).sum())))
r=pd.DataFrame(res)
r.to_csv(out/'simulation.csv',index=False,float_format='%.7f')
print('Eligible for 12 h shortening',int(early.sum()),'early restart',int(restart.sum()),'both',int((early&restart).sum()))
print(r.query('n_arm==500')[['scenario','rule','original_endpoint','assigned_endpoint','exclude0_pct','coverage_assigned']].round(3).to_string(index=False))
