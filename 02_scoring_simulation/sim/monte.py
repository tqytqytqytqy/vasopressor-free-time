"""Pair trial perturbations on identical resamples. No individual data are written."""
import numpy as np,pandas as pd
def simulate(draw,sim,path,ref):
 n0=len(next(iter(draw.values()))[0]);assert n0==3520
 # Matrix columns are policies for each scenario. Sum scores and squares by resampled counts.
 base=[];left=[];right=[];tags=[]
 for days in [7,28]:
  for mode in ['observed','assume_off','linked']:
   for mortality in ['retain','zero']:
    for label,lag,p in [('unchanged',0,0),('remove',0,.3),('earlier',12,0),('both',12,.3)]:
     b=draw[days,mode,mortality,0][0]
     x,u=draw[days,mode,mortality,lag]
     if p==0:u=x
     for rule in [4,24,'interaction']:
      def bind(z):return z[:,0]-z[:,1] if rule=='interaction' else z[:,int(rule==24)]
      z0,z1,z2=[bind(z) for z in [b,x,u]]
      truth=np.mean((1-p)*z1+p*z2-z0)
      target=p*np.mean(bind(draw[days,mode,mortality,0][1])-z0)
      base.append(z0);left.append(z1);right.append(z2)
      tags.append(dict(days=days,exit=mode,mortality=mortality,scenario=label,rule=rule,truth=truth,target=target))
 def mat(a):
  z=np.column_stack(a)
  return np.hstack([z,z**2])
 # Collapse repeated identical columns for efficient multiplication.
 def simple(m):
  lut={};idx=[];keys=[]
  for j in range(m.shape[1]):
   tag=m[:,j].tobytes()
   if tag not in lut:keys.append(j);lut[tag]=len(keys)-1
   idx.append(lut[tag])
  return np.ascontiguousarray(m[:,keys]),np.array(idx)
 def mult(s,v):return (v@s[0])[:,s[1]]
 def sums(a,k):
  x,y=np.split(a,2,axis=1);return x/k,np.maximum(0,(y-x*x/k)/(k-1))
 b0=mat(base);b1=mat(left);b2=mat(right)-b1
 tables=[simple(z) for z in [b0,b1,b2]]
 rows=[]
 for k in [500,2000]:
  rng=np.random.default_rng(20261214+k);arr=[];t=100
  offsets=np.arange(t)[:,None]*n0
  for i in range(100):
   cidx=rng.integers(0,n0,size=(t,k))+offsets;eidx=rng.integers(0,n0,size=(t,k))+offsets
   delete=rng.random((t,k))<.3
   def weights(ids):return np.bincount(ids.ravel(),minlength=n0*t).reshape(t,n0).astype(float)
   wc=weights(cidx);wm=weights(eidx);wd=weights(eidx[delete])
   cr,cv=sums(mult(tables[0],wc),k)
   mr,mv=sums(mult(tables[1],wm)+mult(tables[2],wd),k)
   arr.append(np.stack([mr-cr,np.sqrt((cv+mv)/k)],axis=2))
  vals=np.concatenate(arr)
  for j,r in enumerate(tags):
   est=vals[:,j,0];z=1.959964*vals[:,j,1]
   mean=est.mean();se=est.std()/100
   assert abs(mean-r['truth'])<5*se
   result=dict(n_arm=k,**r,mc_mean=mean,mc_se=se,exclude0_pct=100*np.mean(np.abs(est)>z),coverage_assigned=100*np.mean(np.abs(est-r['truth'])<=z),coverage_original=100*np.mean(np.abs(est-r['target'])<=z))
   if r['exit']=='observed' and r['mortality']=='retain' and r['days']==7:
    old=ref[(ref.n_arm==k)&(ref.scenario==r['scenario'])&(ref.rule==str(r['rule']))].iloc[0]
    for name,out in [('mcmean','mc_mean'),('se_mean','mc_se'),('exclude0_pct','exclude0_pct'),('coverage_assigned','coverage_assigned'),('coverage_original','coverage_original')]:
     assert abs(old[name]-result[out])<1e-6,(k,r['scenario'],r['rule'],name,old[name],result[out])
   rows.append(result)
  print('replicated',k,'per arm',flush=True)
 pd.DataFrame(rows).to_csv(path/'monte.csv',index=False,float_format='%.8f')
