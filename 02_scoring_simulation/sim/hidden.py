"""Two sensitivity scenarios for missed care outside the original observation period."""
import numpy as np,pandas as pd
from score_matrix import H,score
def evaluate(d,vv,other,k,dd,cfg):
 rows=[];pids=d.index
 c=d.C.to_numpy();f=d.death_time.to_numpy();live=(~d.D&~d.U).to_numpy();h=dd*24*H
 later=[other[pid] for pid in pids];v=[vv[pid] for pid in pids]
 e=np.where(live,np.minimum(h,f),np.minimum(c,h))
 def summarize(name,lag,mode,reference,target,eligible,affected):
  for form in ['retain','zero']:
   keep=np.where((form=='zero')&(f<=h),0,1)
   for j,w in enumerate([4,24]):
    x=keep*(target[:,j]-reference[:,j])
    assert np.allclose(x[~affected],0)
    rows.append(dict(days=dd,variation=name,timing=lag,exit=mode,mortality=form,rule=w,eligible=eligible.sum(),affected=affected.sum(),changed=(abs(x)>1.e-7).sum(),shift=x.mean(),shift_among_affected=x[affected].mean()))
 for lag in [6,12]:
  cutoff=c-lag*H
  # Reassign observation end only for live exits not on treatment at earlier end.
  eligible=live&(c<=h)&(cutoff>4*H)&np.array([not any(a<=s and s<b for a,b in iv) for iv,s in zip(v,cutoff)])
  full=[iv if not ai else [(a,b) for a,b in iv if a<s] for ai,iv,s in zip(eligible,v,cutoff)]
  masked=np.array([len(a)!=len(b) for a,b in zip(v,full)])
  assert np.all(eligible[masked])
  for mode in ['observed','assume_off','linked']:
   L=np.minimum(np.where(eligible,cutoff,c),h) if mode=='observed' else e
   score_cut=np.array([score(iv+(ov if mode=='linked' else []),l) for iv,ov,l in zip(full,later,L)])[:,[0,2]]
   ref=cfg[mode,'retain'][:,[0,2]]
   if mode=='observed':assert (score_cut<=ref+1.e-6).all()
   else:
    assert (score_cut>=ref-1.e-6).all()
    assert np.allclose(score_cut[~masked],ref[~masked])
   summarize('early_mask',lag,mode,ref,score_cut,eligible,masked if mode!='observed' else eligible)
   for r in rows[-4:]:r['restarts_hidden']=masked.sum()
 # Hypothetical undocumented ward course, starting 1h after live first exit without prior restart.
 start=c+H;stop=start+6*H
 nxt=k.groupby('pid').begin.min().reindex(pids).fillna(np.inf).to_numpy()
 eligible=(live&(c<24*H)&(d.R.to_numpy()>c)&(d.discharge_time.to_numpy()>=stop)&(nxt>=stop)&(f>=stop))
 assert np.all(eligible<=(np.array([not bool(u) for u in v])))
 wv=[iv+([(a,b)] if ok else []) for iv,a,b,ok in zip(v,start,stop,eligible)]
 for mode in ['assume_off','linked']:
  ref=cfg[mode,'retain'][:,[0,2]]
  withuse=np.array([score(iv+(ov if mode=='linked' else []),l) for iv,ov,l in zip(wv,later,e)])[:,[0,2]]
  assert (withuse<=ref+1.e-6).all()
  for p in [.02,.05,.10]:
   # positive means omission overcredits actual score
   summarize('ward_gap',p,mode,withuse,ref,eligible,eligible)
   for r in rows[-4:]:
    r['shift']*=p
    r['changed_if_assigned_all']=r['changed'];r['changed']=np.nan
    r['restarts_hidden']=p*eligible.sum()
 return rows
