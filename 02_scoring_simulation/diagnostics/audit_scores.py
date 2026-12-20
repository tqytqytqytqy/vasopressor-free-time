"""Review diagnostics only. Reproduce existing scores from existing study inputs. No row-level files."""
import sys,os
from pathlib import Path
import pandas as pd, numpy as np
from math import comb
root=Path(os.environ['PRIOR_ROOT'])
sys.path.insert(0,str(root/'score'))
rdata=pd.read_csv(root/'sim/joint_distribution.csv').set_index(['db','days'])
ad=[]
def reversals(a):
 x,y=a.T
 return int(sum(np.count_nonzero((x[i]-x[:i])*(y[i]-y[:i])<0) for i in range(1,len(x))))

# The setup and the bootstrap block below are taken from Revision 2 sim/medians.py.
import os,contextlib,io
from pathlib import Path
import pandas as pd,numpy as np
with contextlib.redirect_stdout(io.StringIO()):
 import score_matrix as sm
root=root/'sim'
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

  x1=np.rint(x[:,n:n+2]*86400).astype('int64')
  assert (x1[:,0]>=x1[:,1]).all()
  mid=(x1[:,0]>0)&(x1[:,0]<days*86400)
  assert (x1[~mid,0]==x1[~mid,1]).all()
  base=rdata.loc[db,days]
  assert reversals(x1)==base.reversed==reversals(x1[mid])
  assert int((x1[:,0]>x1[:,1]).sum())==base.changed
  # Sensitivity diagnostic of extrapolating after an infusion reaches the live exit boundary.
  L=days*86400
  atbound=np.array([any(a<c0<=b0 for a,b0 in vv[j]) for j,c0 in zip(d.index,c)],bool)&(c<L)&(~d.D&~d.U).values
  x2=x1/3600.
  xs=x2.copy()
  changed=atbound&(t>L)
  for idx in np.flatnonzero(changed):
   xs[idx]=np.asarray(sm.score(vv[d.index[idx]],c[idx]))[[0,2]]
  assert np.all(xs<=x2+1e-8)
  # no inference on selected pairs. check arithmetic and tie mechanism only.
  ad.append(dict(db=db,days=days,n=len(d),nonzero_bmed=int(np.count_nonzero(b[:,n]-b[:,n+1])),nonzero_over_1sec=int(np.count_nonzero((b[:,n]-b[:,n+1])*86400>1)),q025_days=lo,q975_days=hi,largest_diff_hours=float((b[:,n]-b[:,n+1]).max()*24),zero4=int((x1[:,0]==0).sum()),max4=int((x1[:,0]==L).sum()),interior4=int(mid.sum()),changed=int(base.changed),reversed=int(base.reversed),allpairs=comb(len(x),2),interiorpairs=comb(int(mid.sum()),2),conditional_pct=100*base.reversed/comb(int(mid.sum()),2),all_pct=base.reverse_pct,live_boundary_with_infusion=int(atbound.sum()),alive_end_with_boundary=int(changed.sum()),mean4=x2[:,0].mean(),no_projection_if_boundary4=xs[:,0].mean(),gap=x2[:,0].mean()-x2[:,1].mean(),no_projection_if_boundary_gap=xs[:,0].mean()-xs[:,1].mean()))

  diff=xs-x2
  z=np.column_stack((diff[:,0],diff[:,0]-diff[:,1]))
  # Reset separately to keep the RNG state of the original median test unchanged.
  unit_codes=pd.factorize(d['site'],sort=True)[0] if db=='eICU' else np.arange(len(d))
  assert unit_codes.min()==0
  n_unit=unit_codes.max()+1
  sums=np.zeros((n_unit,3))
  np.add.at(sums,unit_codes,np.column_stack((z,np.ones(len(d)))))
  rg=np.random.default_rng(20261213)
  vals=np.vstack([sums[rg.integers(n_unit,size=(100,n_unit))].sum(axis=1) for _ in range(30)])
  qi=np.quantile(vals[:,:2]/vals[:,2:], [.025,.975],axis=0)
  ad[-1].update(delta_mean4=z[:,0].mean(),delta_mean4_low=qi[0,0],delta_mean4_high=qi[1,0],
                delta_gap=z[:,1].mean(),delta_gap_low=qi[0,1],delta_gap_high=qi[1,1],n_units=n_unit)
pd.DataFrame(ad).to_csv(Path(os.environ['VASO_OUT'])/'diagnostics.csv',index=False,float_format='%.7f')
