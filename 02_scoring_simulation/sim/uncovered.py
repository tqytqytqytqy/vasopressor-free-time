"""Sensitivity to unobserved inpatient treatment after exit during (24,48] h.
Apply assumptions only to patients who are alive at exit, have additional inpatient
time and no documented first restart through hour 48 in index or subsequent units.
No patient rows written.
"""
from pathlib import Path
import os
import pandas as pd,numpy as np
import score_matrix as sm
out=Path(os.environ['VASO_OUT'])
H=sm.H
def minutes_uncovered(a,b,units):
 if b<=a:return 0
 gaps=[]
 for left,right in sorted(units):
  if left>=b:break
  if right<=a:continue
  if left>a:gaps.append(left-a)
  a=max(a,right)
 if a<b:gaps.append(b-a)
 return max([0]+gaps)/60
def eval_one(db):
 d,vv,other,k=sm.setup(db)
 link=next(z for z in sm.links(db,d,k) if z['assessment']==24 and z['window']==24)
 w=48*H
 at=d.R.gt(24*H)&d.C.gt(24*H)
 recorded=at & d.R.le(w)
 live=at&~recorded&d.C.le(w)&~d.D&~d.U
 post=live&d.later.le(w)
 linked=recorded|post
 left=live&d.C.lt(w)&d.C.lt(d.discharge_time)
 unknown=at&~recorded&d.U&d.C.le(w)
 assert [v.sum() for v in [at,recorded,live,post,linked,left,unknown]]==[link[j] for j in ['n','index','exit','later_only','linked','still_hospitalised','unknown']]
 assert (post<=left).all()
 unc=left &~linked
 periods={}
 for pid,a,b in k[['pid','begin','close']].itertuples(index=False,name=None):periods.setdefault(pid,[]).append((a,b))
 t=np.minimum.reduce([np.repeat(w,len(d)),d.discharge_time.to_numpy(),d.death_time.to_numpy()])
 assert (t[unc]>d.C[unc]).all()
 gap=pd.Series([minutes_uncovered(c,m,periods.get(pid,[])) if ok else 0 for pid,c,m,ok in zip(d.index,d.C,t,unc)],index=d.index)
 assert (gap<=1440).all() and (gap>=0).all()
 rows=[]
 for cutoff in [-1,0,60,180,360,420]:
  eligible=unc if cutoff==-1 else gap.gt(0) if cutoff==0 else gap.ge(cutoff)
  assert (eligible<=unc).all()
  _,boot=sm.bstrap(d,np.column_stack([at,linked,eligible]),'window')
  orig=np.quantile(100*boot[:,1]/boot[:,0],[.025,.975])
  assert max(abs(orig-np.array([link['linked_lo'],link['linked_hi']])))<1.e-6
  for p in [0,.02,.05,.10]:
   expect=linked.sum()+eligible.sum()*p
   lo,hi=np.quantile(100*(boot[:,1]+p*boot[:,2])/boot[:,0],[.025,.975])
   rows.append(dict(db=db,at=at.sum(),recorded=recorded.sum(),live=live.sum(),post=post.sum(),linked=linked.sum(),still_inpatient=left.sum(),unknown=unknown.sum(),unlinked_inpatient=unc.sum(),minimum_gap_min=cutoff,eligible=eligible.sum(),assumed_p=p,expected_added=eligible.sum()*p,expected_total=expect,risk=100*expect/at.sum(),lo=lo,hi=hi))
 print(db,'verified index and linked denominators',flush=True)
 return rows
if __name__=='__main__':
 rows=[]
 for db in ['MIMIC-IV','eICU']:
  rows+=eval_one(db)
  pd.DataFrame(rows).to_csv(out/'uncovered.csv',index=False,float_format='%.8f')
