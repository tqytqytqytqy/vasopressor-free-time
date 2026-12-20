"""Re-run the first-stop analysis with age 18 as lower limit. Aggregate reports only."""
import io,sys,os,contextlib
from pathlib import Path
import numpy as np,pandas as pd
os.umask(0o077);sys.dont_write_bytecode=True
root=Path(os.environ['VASO_WORK']);out=Path(os.environ['VASO_OUT'])
sys.path[:0]=[str(root/'vasopressor_core/main'),str(root/'eicu_core/main'),str(Path(os.environ['PACK'])/'Code')]
import core,compete as cp
with contextlib.redirect_stdout(io.StringIO()):
 import shared,course
H=3600
def mimic():
 c=shared.first[shared.first.clock_valid].set_index('patient_id').rename_axis('pid').copy()
 assert c.age.ge(18).all() and c.hosp_age.ge(18).all()
 c['endsec']=(c[['death','end_clip']].min(axis=1)-c.start).astype(int)
 c['dsec']=c.death-c.start;c['dcsec']=c.discharge-c.start
 original=shared.c.index
 shared.c=c;course.c=c
 x=shared.collect('icu/inputevents',course.pressors,['subject_id','stay_id','itemid','starttime','endtime','amount','rate','ordercategorydescription','statusdescription'])
 x=x[x.rate.gt(0)&x.amount.gt(0)&x.ordercategorydescription.eq('Continuous Med')&x.statusdescription.isin(['FinishedRunning','Stopped','ChangeDose/Rate','Paused'])&x.endtime.gt(0)&x.endtime.gt(x.starttime)&x.starttime.lt(x.pid.map(c.endsec))].copy()
 x['a']=x.starttime.astype(int);x['b']=np.minimum(x.endtime,x.pid.map(c.endsec)).astype(int)
 x['ne']=x.itemid.eq(221906);x['other']=~x['ne']
 s=course.episodes(x.sort_values(['pid','a','b']),1800)
 z=course.risk(course.base(s))
 d=pd.DataFrame(dict(C=z.endsec-z['T'],R=z.R-z['T'],D=z.stopd,U=z.dsec.gt(z.dcsec)&z.endsec.eq(z.dcsec),primary=z.index.isin(original)),index=z.index)
 return d,s,z['T']
def eicu():
 p=pd.read_pickle(core.priv/'p.dat')
 p['age']=pd.to_numeric(p.age.replace({'> 89':'90'}),errors='coerce')
 yr=p.hospitaldischargeyear.eq(p.groupby('uniquepid').hospitaldischargeyear.transform('min'))
 eligible=p.uniquepid.map(p.loc[yr].groupby('uniquepid').patienthealthsystemstayid.nunique()).eq(1)&yr
 p['end']=p[['hospitaldischargeoffset','unitdischargeoffset']].min(axis=1)
 first=p.unitvisitnumber.eq(1)&p.hospitaladmitoffset.eq(p.groupby('patienthealthsystemstayid').hospitaladmitoffset.transform('max'))
 valid=p.age.ge(18)&p['end'].gt(0)&p.hospitaladmitoffset.le(0)
 x=p[eligible&first&valid].set_index('patientunitstayid').copy()
 x['discord']=x.unitdischargeoffset.gt(x.hospitaldischargeoffset)|(x.unitdischargestatus.eq('Expired') & x.hospitaldischargestatus.eq('Alive'))
 assert x.uniquepid.is_unique
 u,g=core.summarize_events(core.clean()[0],x);q=core.merge(u,30)
 y,flow=core.select(q,x,g)
 z=y[y.anchored].copy()
 conflict=z.unitdischargestatus.eq('Alive')&z.hospitaldischargestatus.eq('Expired')&z.unitdischargeoffset.eq(z.hospitaldischargeoffset)
 unk=z.discord|~z.unitdischargestatus.isin(['Expired','Alive'])|conflict
 d=pd.DataFrame(dict(C=z.obs*60,R=z.r*60,D=~unk&z.unitdischargestatus.eq('Expired'),U=unk,site=z.hospitalid,primary=z.age.ge(25)),index=z.index)
 s=q[['id','a','off']].rename(columns={'id':'pid','off':'b'}).copy()
 s[['a','b']]*=60
 return d,s,z['T']*60
def calc(db,d,s,T):
 assert d.index.is_unique and d.R.fillna(np.inf).gt(4*H).all() and d.C.gt(4*H).all()
 s=s[s.pid.isin(d.index)].sort_values(['pid','a']).copy()
 assert (s.groupby('pid').b.first().reindex(d.index)==T).all()
 s['start']=s.b-s.pid.map(T);s['next']=s.groupby('pid').a.shift(-1)-s.pid.map(T)
 cut=np.minimum(d.C,168*H);v=s[s.start.lt(s.pid.map(cut))].copy()
 v['hours']=(np.minimum(v.next.fillna(np.inf),v.pid.map(cut))-v.start)/H
 assert v.hours.gt(0).all()
 a=pd.DataFrame(index=d.index)
 a['restart']=d.R.le(24*H).astype(float)*100
 for j in (4,24):
  a['score'+str(j)]=v.hours.where(v.hours.ge(j),0).groupby(v.pid).sum()
 a['delta']=a.score4-a.score24
 a['changed']=a.delta.gt(0)*100
 assert not a.isna().any().any()
 base=a.loc[d.primary]
 n0,r0,delta0={'MIMIC-IV':(3520,815,7.20499834),'eICU':(2490,379,5.50670683)}[db]
 assert len(base)==n0 and base.restart.sum()==100*r0 and np.isclose(base.delta.mean(),delta0,atol=1e-6)
 # Cross-validate exact eligibility, restart, end of observation and death/unknown classifications.
 before,_,T0=(cp.mimic if db=='MIMIC-IV' else cp.eicu)()
 assert before.index.difference(base.index).empty and T0.eq(T.reindex(before.index)).all()
 for k in ('R','C','D','U'):
  assert np.allclose(d.loc[before.index,k],before[k],equal_nan=True)
 cp.rng=np.random.default_rng(20261213)
 b=cp.boot(d,a)
 row=dict(db=db,n=len(a),n_original=len(base),extra=len(a)-len(base),n_restart=int(a.restart.sum()/100),n_changed=int(a.changed.sum()/100),hospitals=d.site.nunique() if 'site' in d else 1)
 for j,k in enumerate(a.columns):
  row[k]=a[k].mean();row[k+'_lo'],row[k+'_hi']=np.quantile(b[:,j],[.025,.975])
 return row
if __name__=='__main__':
 rows=[]
 for name,f in [('eICU',eicu),('MIMIC-IV',mimic)]:
  rows.append(calc(name,*f()))
  print(name,'checks passed',flush=True)
 pd.DataFrame(rows).to_csv(out/'age18.csv',index=False,float_format='%.8f')
