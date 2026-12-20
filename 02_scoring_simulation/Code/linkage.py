"""Assess additional recorded ICU restart after index observation; no assumption about ward drugs."""
import os,sys,contextlib,io
from pathlib import Path
import numpy as np,pandas as pd
sys.dont_write_bytecode=True
os.umask(0o077)
root=Path(os.environ['VASO_WORK']).resolve()
out=Path(os.environ['VASO_OUT']).resolve()
out.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(root/'mimic_link'),str(root/'eicu_core/main')]
with contextlib.redirect_stdout(io.StringIO()):import link
import core
from link import s,first,sec,src
rows=[]
def count(db,n,h,x,k,post):
 for cut in [24,48]:
    active=x[x['end'].le(cut)&x['r'].gt(cut)]
    avail=k[k['pid'].isin(active.index)&k['begin'].lt(cut)]
    red=post[post.pid.isin(active.index)&post.rt.le(cut)]
    assert red.pid.isin(avail.pid).all()
    prev=x['r'].le(cut).sum()
    rows.append(dict(database=db,horizon=cut,n=n,index_restart=prev,terminal_without_restart=len(active),later_units_patients=avail.pid.nunique(),new_records=red.pid.nunique(),extended=prev+red.pid.nunique(),extended_pct=100*(prev+red.pid.nunique())/n))
def mimic():
 x=pd.read_pickle(root/'vasopressor_core/main/private/main.bin').copy()
 a=first.set_index('patient_id').loc[x.index]
 assert (x.endsec==a[['end_clip','death']].min(axis=1)-a.start).all()
 x['t0']=x['T']+a.start
 x['end']=(x.endsec-x['T'])/3600
 x['r']=((x.R-x['T'])/3600).fillna(np.inf)
 later=s[s.hadm_id.isin(a.hadm_id)&~s.stay_id.isin(a.stay_id)].copy()
 later['pid']=later.hadm_id.map(pd.Series(a.index,index=a.hadm_id))
 later['begin']=(later.start-later.pid.map(x.t0))/3600
 later['close']=(later[['end','discharge','death']].min(axis=1)-later.pid.map(x.t0))/3600
 k=later[later.begin.ge(later.pid.map(x['end']))&later.begin.lt(48)&later.close.gt(later.begin)&later.pid.map(x.r).gt(24)].set_index('stay_id')
 wanted=['stay_id','itemid','starttime','endtime','rate','amount','ordercategorydescription','statusdescription']
 pos=[]
 for d in pd.read_csv(src/'icu/inputevents.csv.gz',usecols=wanted,chunksize=400000,low_memory=False):
    r=d[d.stay_id.isin(k.index)&d.itemid.isin([221906,221289,221662,221749,222315,229617,229630,229631,229632,229709,229764])&d.rate.gt(0)&d.amount.gt(0)&d.ordercategorydescription.eq('Continuous Med')&d.statusdescription.isin(['FinishedRunning','Stopped','ChangeDose/Rate','Paused'])].copy()
    if r.empty:continue
    r['pid']=r.stay_id.map(k.pid)
    r['rt']=(sec(r.starttime)-r.pid.map(x.t0))/3600
    r=r[r.rt.ge(r.stay_id.map(k.begin))&r.rt.lt(r.stay_id.map(k.close))&r.endtime.gt(r.starttime)]
    pos.append(r[['pid','rt']])
 count('MIMIC-IV',len(x),3600,x,k,pd.concat(pos) if pos else pd.DataFrame(columns=['pid','rt']))
def eicu():
 x=core.pd.read_pickle(core.priv/'base.dat').query('anchored').copy()
 p=pd.read_pickle(core.priv/'p.dat')
 x['r']=x.r.fillna(np.inf)/60
 x['end']=x.obs/60
 a=x.reset_index().set_index('patienthealthsystemstayid')
 assert a.index.is_unique
 later=p[p.patienthealthsystemstayid.isin(a.index)&~p.patientunitstayid.isin(x.index)&p.unitvisitnumber.gt(1)].copy()
 later['pid']=later.patienthealthsystemstayid.map(a.patientunitstayid)
 later['begin']=(later.pid.map(x.hospitaladmitoffset)-later.hospitaladmitoffset-later.pid.map(x['T']))/60
 later['close']=np.minimum(later.begin+later[['unitdischargeoffset','hospitaldischargeoffset']].min(axis=1)/60,(later.pid.map(x.hospitaldischargeoffset)-later.pid.map(x['T']))/60)
 valid=later.begin.ge(later.pid.map(x['end']))&later.begin.lt(48)&later.close.gt(later.begin)&later.pid.map(x.r).gt(24)&later.pid.map(x.unitdischargestatus).eq('Alive')&~later.pid.map(x.discord)
 valid&=later.hospitalid.eq(later.pid.map(x.hospitalid))&later.uniquepid.eq(later.pid.map(x.uniquepid))
 k=later[valid].set_index('patientunitstayid')
 v=core.clean()[0]
 v=v[v.pos&v.id.isin(k.index)&v.t.ge(0)].copy()
 v['pid']=v.id.map(k.pid)
 v['rt']=v.id.map(k.begin)+v.t/60
 v=v[v.rt.lt(v.id.map(k.close))]
 count('eICU',len(x),60,x,k,v)
if __name__=='__main__':
 eicu();mimic()
 t=pd.DataFrame(rows)
 print(t.to_string(index=False));t.to_csv(out/'post_unit.csv',index=False)
