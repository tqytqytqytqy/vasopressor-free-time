"""First time any observed off interval completes 4, 12, 24 or 48 hours.
Full-cohort denominators. Death or observation ending before confirmation competes.
No individual data are exported. See README.md for local environment settings.
"""
import os,sys,io,contextlib
from pathlib import Path
import numpy as np,pandas as pd
os.umask(0o077);sys.dont_write_bytecode=True
work=Path(os.environ['VASO_WORK']);out=Path(os.environ['VASO_OUT']);bench=Path(os.environ['ANCHOR'])
sys.path[:0]=[str(work/'vasopressor_core/main'),str(work/'vasopressor_core/sic'),str(work/'eicu_core/main'),str(Path(os.environ['PACK'])/'Code')]
import source,main,core,compete as cp
with contextlib.redirect_stdout(io.StringIO()):
 import course
H=3600
def mimic():
 m=course.ivs()
 s=course.episodes(m[m.itemid.isin(course.pressors)],1800)
 z=course.base(s)
 z=z[z.endsec.gt(z['T'])].copy()
 d=pd.DataFrame(dict(C=z.endsec-z['T'],R=z.R-z['T'],D=z.stopd,U=z.dsec.gt(z.dcsec)&z.endsec.eq(z.dcsec)),index=z.index)
 return d,s,z['T']
def sic():
 with contextlib.redirect_stdout(io.StringIO()):
  source.O=out
  from tempfile import TemporaryDirectory
  with TemporaryDirectory(dir=out) as td:
   source.O=Path(td)
   c,m,_=source.source()
 s=main.courses(m[m.DrugID.isin(source.press)],1800)
 z,_=main.first(c,s,'gap30')
 d=pd.DataFrame(dict(C=z.C,R=z.R,D=z.died,U=~z.died&~z.DischargeState.eq(2202)),index=z.index)
 return d,s.rename(columns={'i':'pid'}),z.b
def eicu():
 z=pd.read_pickle(core.priv/'base.dat')
 s=pd.read_pickle(core.priv/'merged.dat')[['id','a','off']].rename(columns={'id':'pid','off':'b'})
 s[['a','b']]*=60
 conflict=z.unitdischargestatus.eq('Alive')&z.hospitaldischargestatus.eq('Expired')&z.unitdischargeoffset.eq(z.hospitaldischargeoffset)
 unk=z.discord|~z.unitdischargestatus.isin(['Expired','Alive'])|conflict
 d=pd.DataFrame(dict(C=z.obs*60,R=z.r*60,D=~unk&z.unitdischargestatus.eq('Expired'),U=unk,site=z.hospitalid),index=z.index)
 return d,s,z['T']*60
def analyze(db,d,s,T):
 d.R=d.R.fillna(np.inf)
 d['a4']=d.C.gt(4*H)&d.R.gt(4*H)
 assert d.index.is_unique and not (d.U&d.D).any() and d.C.gt(0).all() and d.R.gt(0).all()
 refs=pd.read_csv(bench/'paired_corrected.csv').query('database==@db').set_index('item')
 fl=pd.read_csv(Path(os.environ['PACK'])/'Results/cohort_flow.csv').set_index('database').loc[db]
 assert len(d)==fl.any_followup and d.a4.sum()==fl.eligible_at4
 assert d.R.le(4*H).sum()==fl.restart_by4 and (d.C.le(4*H)&d.R.gt(4*H)).sum()==fl.end_by4_no_restart
 s=s[s.pid.isin(d.index)].sort_values(['pid','a']).copy()
 assert (s.groupby('pid').b.first().reindex(d.index)==T).all()
 s['start']=s.b-s.pid.map(T)
 s['restart']=s.groupby('pid').a.shift(-1)-s.pid.map(T)
 s['finish']=np.minimum(s.restart.fillna(np.inf),s.pid.map(d.C))
 s=s[s.start.notna()&s.start.lt(s.finish)].copy()
 assert s.start.ge(0).all() and s.start.eq(0).sum()==len(d)
 assert (s[s.start.eq(0)].set_index('pid').restart.reindex(d.index).fillna(np.inf)==d.R).all()
 rows=[];flags=[]
 for rule in [4,12,24,48]:
  ok=s[s.finish.ge(s.start+rule*H)]
  first=ok.groupby('pid').start.min().reindex(d.index).fillna(np.inf)+rule*H
  for t in [24,48,168]:
   confirmed=first.le(t*H)
   prior_stop=confirmed&first.eq(rule*H)
   ended=(~confirmed)&d.C.le(t*H)
   statuses=[confirmed,ended&d.D,ended&~d.D&~d.U,ended&d.U,~confirmed&~ended]
   assert sum(statuses).eq(1).all()
   for label,group in [('A4',d.a4),('A0',d.C.gt(0))]:
    n=int(group.sum())
    row=dict(db=db,cohort=label,n=n,rule=rule,by_h=t)
    for k,u in zip(['confirmed','death_first','live_exit_first','unknown_first','open'],statuses):
     row[k]=int((group&u).sum())
     row[k+'_pct']=100*row[k]/n
    row['first_gap']=int((group&prior_stop).sum())
    row['later_gap']=row['confirmed']-row['first_gap']
    row['tie_restart_first_gap']=int((group&prior_stop&d.R.eq(rule*H)).sum())
    row['tie_exit_first_gap']=int((group&prior_stop&d.C.eq(rule*H)).sum())
    if label=='A4' and t==168:
     assert row['confirmed']==refs.loc['hours'+str(rule),'positive']
    if label=='A4' and rule==4:assert row['confirmed']==n
    if t<=rule:assert row['later_gap']==0
    rows.append(row)
    flags.extend([group&confirmed,group])
 cp.rng=np.random.default_rng(20261213)
 a=cp.boot(d,pd.DataFrame(np.column_stack(flags),index=d.index))
 for i,row in enumerate(rows):
  lo,hi=np.quantile(100*a[:,2*i]/a[:,2*i+1],[.025,.975])
  row['confirmed_lo'],row['confirmed_hi']=(lo,hi) if 0<row['confirmed']<row['n'] else (None,None)
 return rows
def main_analysis():
 rows=[]
 for db,fn in [('MIMIC-IV',mimic),('SICdb',sic),('eICU',eicu)]:
  rows+=analyze(db,*fn());print(db,'checked',flush=True)
 tbl=pd.DataFrame(rows)
 tbl.to_csv(out/'confirmation.csv',index=False,float_format='%.7f')
 short=[]
 for (db,label,rule),r in tbl.groupby(['db','cohort','rule'],sort=False):
  assert r.confirmed.is_monotonic_increasing
  short.append(dict(db=db,cohort=label,n=r.n.iat[0],rule=rule,**{'h'+str(u.by_h):f'{u.confirmed:,} ({u.confirmed_pct:.1f}%)' for u in r.itertuples()}))
 pd.DataFrame(short).to_csv(out/'confirmation_short.csv',index=False)
 assert tbl.groupby(['db','cohort','by_h']).confirmed.apply(lambda u:u.is_monotonic_decreasing).all()
if __name__=='__main__':main_analysis()
