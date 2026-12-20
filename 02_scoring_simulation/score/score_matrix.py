"""Sensitivity analysis, reporting only aggregate counts, means and paired contrasts.
Dependencies: study-specific cohort builders in VASO_WORK and PACK/Code (protocol).
Usage: set VASO_WORK, VASO_OUT, PACK and ANCHOR (reference aggregate directory); 
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python score_matrix.py.
No patient-level export. Inputs loaded read only. Scripts use seconds since the first cessation.
"""
import os,sys,contextlib,io,warnings
from pathlib import Path
import numpy as np,pandas as pd
from collections import defaultdict
sys.dont_write_bytecode=True;os.umask(0o077)
folder=Path(os.environ['VASO_WORK']);output=Path(os.environ['VASO_OUT']);bench=Path(os.environ['ANCHOR'])
sys.path[:0]=[str(Path(os.environ['PACK'])/'Code'),str(folder/'mimic_link'),str(folder/'eicu_core/main')]
import compete as cp
with contextlib.redirect_stdout(io.StringIO()):
 import link,core
H=3600;limmax=672*H;windows=[4,12,24,48]
boot_n=3000;seed=20261213
def linked_mimic(d,T):
 # Later unit admissions in same hospitalisation, aligned with the main S4B search.
 a=link.first.set_index('patient_id').loc[d.index]
 assert a.hadm_id.is_unique
 t0=T+a.start
 assert (a[['end','death','discharge']].min(axis=1)-t0==d.C).all()
 d['death_time']=(a.death-t0).where(d.expire,np.inf)
 d['discharge_time']=a.discharge-t0
 d['dod']=a.dod_s-t0
 d['flag_bad']=d.expire.ne(a.death.notna())|a.death.gt(a.discharge)
 later=link.s[link.s.hadm_id.isin(a.hadm_id)&~link.s.stay_id.isin(a.stay_id)].copy()
 later['pid']=later.hadm_id.map(pd.Series(a.index,index=a.hadm_id))
 later['begin']=later.start-later.pid.map(t0)
 later['close']=later[['end','discharge','death']].min(axis=1)-later.pid.map(t0)
 k=later[later.begin.ge(later.pid.map(d.C))&later.begin.lt(limmax)&later.close.gt(later.begin)&later.pid.map(~d.D&~d.U)].set_index('stay_id')
 assert k.subject_id.eq(k.pid.map(a.subject_id)).all() and k.index.is_unique
 need=['stay_id','itemid','starttime','endtime','rate','amount','ordercategorydescription','statusdescription']
 out=[]
 for chunk in pd.read_csv(link.src/'icu/inputevents.csv.gz',usecols=need,chunksize=400000,low_memory=False):
  r=chunk[chunk.stay_id.isin(k.index)&chunk.itemid.isin([221906,221289,221662,221749,222315,229617,229630,229631,229632,229709,229764])&chunk.rate.gt(0)&chunk.amount.gt(0)&chunk.ordercategorydescription.eq('Continuous Med')&chunk.statusdescription.isin(['FinishedRunning','Stopped','ChangeDose/Rate','Paused'])].copy()
  if r.empty: continue
  r['pid']=r.stay_id.map(k.pid)
  r['a']=link.sec(r.starttime)-r.pid.map(t0)
  r['b']=np.minimum(link.sec(r.endtime)-r.pid.map(t0),r.stay_id.map(k.close))
  r=r[r.a.ge(r.stay_id.map(k.begin))&r.a.lt(r.stay_id.map(k.close))&r.b.gt(r.a)]
  out.append(r[['pid','a','b']])
 return pd.concat(out,ignore_index=True),k
def linked_eicu(d,T):
 x=pd.read_pickle(core.priv/'feat.dat').loc[d.index]
 p=pd.read_pickle(core.priv/'p.dat')
 a=x.reset_index().set_index('patienthealthsystemstayid')
 assert a.index.is_unique
 later=p[p.patienthealthsystemstayid.isin(a.index)&~p.patientunitstayid.isin(d.index)&p.unitvisitnumber.gt(1)].copy()
 later['pid']=later.patienthealthsystemstayid.map(a.patientunitstayid)
 later['begin']=(later.pid.map(x.hospitaladmitoffset)-later.hospitaladmitoffset)*60-later.pid.map(T)
 later['close']=np.minimum(later.begin+later[['unitdischargeoffset','hospitaldischargeoffset']].min(axis=1)*60,(later.pid.map(x.hospitaldischargeoffset)*60-later.pid.map(T)))
 valid=later.begin.ge(later.pid.map(d.C))&later.begin.lt(limmax)&later.close.gt(later.begin)&later.pid.map(~d.U&~d.D)
 valid &= later.hospitalid.eq(later.pid.map(x.hospitalid))&later.uniquepid.eq(later.pid.map(x.uniquepid))
 k=later[valid].set_index('patientunitstayid')
 assert k.index.is_unique
 d['death_time']=((x.hospitaldischargeoffset*60-T).where(d.expire&d.valid,np.inf))
 d['discharge_time']=x.hospitaldischargeoffset*60-T
 d['flag_bad']=~d.valid|d.conflict
 v=core.clean()[0]
 v=v[v.id.isin(k.index)&v.t.ge(0)&(60*v.t+v.id.map(k.begin)).lt(v.id.map(k.close))].copy()
 k['end']=(k.close-k.begin)/60
 u,ev=core.summarize_events(v,k)
 g=core.merge(u,30)
 g['pid']=g.id.map(k.pid)
 g['a']=g.id.map(k.begin)+60*g.a
 g['b']=(g.id.map(k.begin)+60*g.off).fillna(g.id.map(k.close))
 assert g.b.gt(g.a).all()
 return g[['pid','a','b']],k
def setup(db):
 d,v,T={'MIMIC-IV':cp.mimic,'eICU':cp.eicu,'SICdb':cp.sic}[db]()
 d.R=d.R.fillna(np.inf)
 v=v[v.pid.isin(d.index)].copy();v[['a','b']]=v[['a','b']].sub(v.pid.map(T),axis='index')
 assert d.index.is_unique and d.index.equals(T.index) and d.C.gt(4*H).all() and d.R.gt(4*H).all()
 assert (v.groupby('pid').b.min().reindex(d.index)==0).all()
 v=v[v.a.gt(0)].copy()
 v['b']=np.minimum(v.b.fillna(np.inf),v.pid.map(d.C))
 assert np.array_equal(v.groupby('pid').a.min().reindex(d.index).fillna(np.inf).values,d.R.values)
 assert v.b.gt(v.a).all()
 vv=defaultdict(list);other=defaultdict(list)
 for pid,a,b in v[['pid','a','b']].sort_values(['pid','a']).itertuples(index=False,name=None):vv[pid].append((a,b))
 if db=='SICdb':
  d['death_time']=d.post_end.fillna(np.inf)+24*H
  d['flag_bad']=d.missing_death
  d['discharge_time']=np.inf
  post=pd.DataFrame(columns=['pid','a','b'],dtype=float);k=None
 else:
  post,k=(linked_mimic if db=='MIMIC-IV' else linked_eicu)(d,T)
  assert post.a.ge(post.pid.map(d.C)).all()
  for pid,a,b in post[['pid','a','b']].sort_values(['pid','a']).itertuples(index=False,name=None):other[pid].append((a,b))
 d['later']=post.groupby('pid').a.min().astype(float).reindex(d.index).fillna(np.inf)
 # terminal index deaths are counted even if the hospital death time is later
 d['death_time']=np.minimum(d.death_time.fillna(np.inf),d.C.where(d.D,np.inf))
 assert d.death_time.gt(4*H).all()
 print(db,'n',len(d),'recorded death by 7/28 days',d.death_time.le(168*H).sum(),d.death_time.le(limmax).sum(),'uncertain flags',d.flag_bad.sum(),'later',np.isfinite(d.later).sum(),flush=True)
 return d,vv,other,k
if __name__=='__main__' and len(sys.argv)>1:
 for db in sys.argv[1:]:
  d,vv,other,k=setup(db)
  print('death flags',d.flag_bad.sum(),d.D.sum(),d.U.sum(),'post+ 7d',d.later.le(168*H).sum(),'release', (d.discharge_time<d.C).sum())
  if 'dod' in d:print('DOD cases',d.dod.notna().sum(),(d.dod+24*H<d.C).sum())
  if k is not None:print('later stays',len(k),'people',k.pid.nunique())


def score(rows,cut):
 # Fold adjacent/overlapping periods including across stays. Index courses already joined at 30 min.
 terms=[];last=0
 for a,b in rows:
  if a>=cut:break
  assert a>=0 and b>a
  if a-last>1800:terms.append((a-last)/H)
  last=max(b,last)
 if last<cut:terms.append((cut-last)/H)
 return [sum(g for g in terms if g>=h) for h in windows]
def bstrap(d,val,purpose):
 a=pd.DataFrame(val,index=d.index)
 cp.rng=np.random.default_rng(seed)
 # Recreate original pairing of resamples across tables, first-event and score estimates, and
 # corresponding resamples from clock.py for every analysis at successive assessments.
 sizes={3520:[3520],2490:[3520,3520,104],1641:[3520,3520,104,104,1641]} if purpose=='score' else {3520:[],2490:[3520],1641:[3520,104]}
 for n in sizes[len(d)]:
  for _ in range(30):cp.rng.integers(0,n,size=(100,n))
 sims=cp.boot(d,a)
 return a,sims
def estimates(db,d,vv,other):
 rows=[];maps=[];dist=[];checks=[]
 refs=pd.read_csv(bench/'paired_corrected.csv').query('database==@db').set_index('item')
 for days in [7,28]:
  t=days*24*H
  c=d.C.values;f=d.death_time.values
  live=(~d.D&~d.U).values
  boundary=np.minimum(c,t)
  death=f<=t
  # Projection never extends an uncertain terminal record; death truncates any extension.
  extended=np.where(live,np.minimum(t,f),boundary)
  old=np.array([score(vv[pid],L) for pid,L in zip(d.index,boundary)])
  assert old.min()>=0
  imputed=np.array([score(vv[pid],L) for pid,L in zip(d.index,extended)])
  linked=np.array([score(vv[pid]+other[pid],L) for pid,L in zip(d.index,extended)])
  variants={'observed':old,'assume_off':imputed,'linked':linked}
  if db=='SICdb':del variants['linked']
  true=np.ones(len(d),bool);neg=~true
  valid=~(d.flag_bad|d.U).values
  mortality={'retain':neg,'zero':death}
  if db=='MIMIC-IV':
   # Day-resolution out-of-hospital death. Primary timed in-hospital events take precedence.
   for key,date in [('date_early',d.dod),('date_late',d.dod+24*H)]:
    mortality[key]=death|((~d.expire)&date.le(t)).values
  diffs=old[:,0]-old[:,2]
  if days==7:
   assert abs(diffs.mean()-refs.loc['diff','mean'])<1e-6
   assert (diffs>0).sum()==refs.loc['diff','positive']
   for i,j in enumerate(windows):assert abs(old[:,i].mean()-refs.loc['hours'+str(j),'mean'])<1e-6
   for l,u in zip([0,0.000001,4,8,12,16,20,24,36,48,72],[0.000001,4,8,12,16,20,24,36,48,72,169]):
    dist.append(dict(db=db,band_low=l,band_high=u,n=int(((diffs>=l)&(diffs<u)).sum())))
   checks.append(dict(db=db,obs_death_zero=np.mean(np.where(d.D.values&(c<=t),0,diffs)),mean=diffs.mean(),median=np.median(diffs),q25=np.quantile(diffs,.25),q75=np.quantile(diffs,.75),p90=np.quantile(diffs,.90),p95=np.quantile(diffs,.95)))
   assert abs(checks[-1]['obs_death_zero']-refs.loc['death_zero_diff','mean'])<1e-6
  series=[]
  for mode,arr in variants.items():
   assert (np.diff(arr,axis=1)<=0).all() and arr.max()<=24*days
   for form,flag in mortality.items():
    if form.startswith('date_') and mode!='linked':continue
    for restriction,mask in [('all',true),('valid',valid)]:
     if restriction=='valid' and form not in ('zero',):continue
     score_mat=np.where(flag[:,None],0,arr)
     delta=score_mat[:,0]-score_mat[:,2]
     vals=np.c_[mask,score_mat*mask[:,None],(delta>0)*mask,delta*mask,(delta-diffs)*mask]
     series.append(vals)
     maps.append(dict(db=db,days=days,exit=mode,mortality=form,cohort=restriction,n=mask.sum(),zeroed=(mask&flag).sum(),changed=((delta>0)&mask).sum(),patients_later_use=(mask&(d.later.values<t)).sum(),uncertain_exit=(mask&(d.C.values<t)&d.U.values).sum(),flags_invalid=(mask&d.flag_bad.values).sum()))
  a,res=bstrap(d,np.hstack(series),'score')
  for i,meta in enumerate(maps[-len(series):]):
   z=res[:,i*8:(i+1)*8];obs=a.iloc[:,i*8:(i+1)*8].mean().values
   for j,col in enumerate(['h4','h12','h24','h48','pct_changed','difference','change_vs_observed'],1):
    mult=100 if col=='pct_changed' else 1
    meta[col]=mult*obs[j]/obs[0]
    meta[col+'_lo'],meta[col+'_hi']=np.quantile(mult*z[:,j]/z[:,0],[.025,.975])
   if days==7 and meta['exit']=='observed' and meta['mortality']=='retain':
    for name1,name2 in [('diff','difference'),('hours4','h4'),('hours12','h12'),('hours24','h24'),('hours48','h48')]:
     for col in ['lo','hi']:
      assert abs(meta[name2+'_'+col]-refs.loc[name1,col])<1e-6,(db,name1,col,meta[name2+'_'+col],refs.loc[name1,col])
   rows.append(meta)
  print(db,days,'ok',flush=True)
 return rows,dist,checks
def links(db,d,k):
 out=[]
 if db=='SICdb':return out
 for point,hz in [(4,20),(4,24),(8,24),(12,24),(24,24)]:
  p=point*H;w=(point+hz)*H
  at=(d.R>p)&(d.C>p)
  den=at.sum()
  recorded=at&d.R.le(w)
  left=at&d.C.le(w)&~d.D&~d.U&~recorded
  post=left&d.later.le(w)
  # Upper envelope if any residual inpatient time after live exit could include a restart.
  any_gap=left&d.C.lt(w)&d.C.lt(d.discharge_time)
  ambiguous=at&d.U&d.C.le(w)&~recorded
  upper=recorded|post|any_gap|ambiguous
  assert post.le(any_gap).all()
  vals=[at,recorded,post,recorded|post,upper]
  _,sims=bstrap(d,np.column_stack(vals),'window')
  row=dict(db=db,assessment=point,window=hz,n=den,exit=left.sum(),still_hospitalised=any_gap.sum(),unknown=ambiguous.sum())
  for i,label in enumerate(['index','later_only','linked','upper'],1):
   row[label]=vals[i].sum();row[label+'_pct']=100*row[label]/den
   row[label+'_lo'],row[label+'_hi']=np.quantile(100*sims[:,i]/sims[:,0],[.025,.975])
  if hz==24:
   tab=pd.read_csv(bench/'Decision/risk.csv')
   r=tab[(tab.db==db)&(tab.k==point)&(tab.horizon==24)&(tab.stratum=='all')&(tab.event=='restart')].iloc[0]
   assert r.n==den and r['count']==row['index'] and max(abs(r.lo-row['index_lo']),abs(r.hi-row['index_hi']))<1e-6
  if row['later_only']==0:row['later_only_hi']=row['later_only_lo']=np.nan
  out.append(row)
  if point==4 and hz==20:assert row['later_only']==(4 if db=='MIMIC-IV' else 1)
 prev=pd.read_csv(bench/'post_unit.csv').query('database==@db')
 for r in prev.itertuples():
  assert (d.R.gt(r.horizon*H)&d.later.le(r.horizon*H)).sum()==r.new_records
 return out
def main():
 allscores=[];alldist=[];allchecks=[];allbounds=[]
 for db in ['eICU','SICdb','MIMIC-IV']:
  d,vv,other,k=setup(db)
  rows,dist,checks=estimates(db,d,vv,other)
  allscores.extend(rows);alldist.extend(dist);allchecks.extend(checks)
  allbounds.extend(links(db,d,k))
  for fname,rows in [('score',allscores),('distribution',alldist),('check',allchecks),('bounds',allbounds)]:
   pd.DataFrame(rows).to_csv(output/(fname+'.csv'),index=False,float_format='%.8f')
if __name__=='__main__' and len(sys.argv)==1:main()
