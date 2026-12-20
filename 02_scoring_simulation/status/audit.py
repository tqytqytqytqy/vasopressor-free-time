"""Cross-check 24 h respiratory evidence and risk opportunity, no record-level exports.
Helper for the main run and separate verification. Requires the same licensed inputs.
"""
import csv,gzip,subprocess
import pandas as pd,numpy as np
from run import co,t,c,H,HERE


def procedure():
 # Re-read procedure start/end/storage directly from MIMIC-IV CSV; compare cached offsets to second.
 ids=[224385,225468,225477,225792,225794,227194,229517,225464,225448,226237]
 st=c.loc[co.index].reset_index().set_index('stay_id').pid
 col=['itemid','subject_id','stay_id','starttime','endtime','storetime','statusdescription']
 raw=pd.read_csv(t.data/'icu/procedureevents.csv.gz',usecols=col)
 u=raw[raw.stay_id.isin(st.index)&raw.itemid.isin(ids)&raw.statusdescription.isin(['FinishedRunning','Stopped','Paused','Bolus','ChangeDose/Rate'])].copy()
 u['pid']=u.stay_id.map(st)
 assert u.subject_id.eq(u.pid.map(c.subject_id)).all()
 origin=pd.to_datetime(u.pid.map(c.intime))
 for src,dest in [('starttime','dt'),('endtime','de'),('storetime','ds')]:
  u[dest]=(pd.to_datetime(u[src],format='mixed',errors='raise')-origin).dt.total_seconds()-u.pid.map(co.t24)
 u=u[u.dt.ge(-u.pid.map(co.t24))&u.dt.le(0)].copy()
 pp=t.npz(t.abbr,'procedures_full_index_hospital')
 pp=pp[pp.patient_id.isin(co.index)&pp.index_stay.eq(1)&pp.actual.eq(1)].rename(columns={'patient_id':'pid'}).copy()
 for src,dest in [('start_h','dt'),('end_h','de'),('store_h','ds')]:
  pp[dest]=(pp[src]*H).round()-pp.pid.map(co.t24)
 pp=pp[pp.dt.le(0)].copy()
 key=['pid','itemid','dt','de']
 assert len(u)==len(pp) and np.allclose(u[key].sort_values(key).to_numpy(),pp[key].sort_values(key).to_numpy(),rtol=0,atol=0,equal_nan=True)
 assert u.ds.notna().all()
 v=u[u.itemid.eq(225792)&u.de.gt(0)]
 early=v.ds.ge(v.dt)&v.ds.le(0)
 summary={'all_raw_in_scope':len(u),'cache_store_missing':int(pp.ds.isna().sum()),'raw_store_missing':int(u.ds.isna().sum()),'patients':v.pid.nunique(),'intervals':len(v),'stored_by_h24':v.loc[v.ds.le(0),'pid'].nunique(),'stored_in_time':v.loc[early,'pid'].nunique(),'after_h24':v.loc[v.ds.gt(0),'pid'].nunique(),'missing_storetime':v.loc[v.ds.isna(),'pid'].nunique(),'stored_before_start':v.loc[v.ds.lt(v.dt),'pid'].nunique(),'stored_at_or_after_interval_end':v.loc[v.ds.ge(v.de),'pid'].nunique()}
 print('Procedure time checks',summary,flush=True)
 pd.DataFrame([summary]).to_csv(HERE/'procedure_time_check.csv',index=False)
 return u

def chart():
 # Separate parser using CSV quote processing and direct landmark chronology.
 ids=[226732,223849,229314,224685]
 col=['subject_id','stay_id','itemid','charttime','storetime','warning','value','valuenum','valueuom']
 src=t.data/'icu/chartevents.csv.gz'
 st=c.loc[co.index].reset_index().set_index('stay_id').pid
 with gzip.open(src,'rt') as f: header=f.readline().strip().split(',')
 args=['rg','-z','-F','--no-filename','--no-line-number']
 for i in ids:args+=['-e',','+str(i)+',']
 blocks=[]
 with subprocess.Popen(args+[str(src)],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as p:
  for u in pd.read_csv(p.stdout,names=header,usecols=col,chunksize=450000,low_memory=False,quoting=csv.QUOTE_MINIMAL,dtype={'value':'string'}):
   a=u[u.stay_id.isin(st.index)&u.itemid.isin(ids)].copy()
   if a.empty:continue
   a['pid']=a.stay_id.map(st)
   assert a.subject_id.eq(a.pid.map(c.subject_id)).all()
   landmark=pd.to_datetime(a.pid.map(c.intime))+pd.to_timedelta(a.pid.map(co.t24),unit='s')
   a['dt']=(pd.to_datetime(a.charttime,format='mixed',errors='raise')-landmark).dt.total_seconds()
   a['ds']=(pd.to_datetime(a.storetime,format='mixed',errors='raise')-landmark).dt.total_seconds()
   keep=a.dt.gt(-21600)&a.dt.le(0)&a.warning.fillna(0).eq(0)
   blocks.append(a.loc[keep,['pid','dt','ds','itemid','value','valuenum','valueuom']])
  assert p.wait()==0
 ch=pd.concat(blocks,ignore_index=True)
 ch['namex']=ch.value.fillna('').str.strip().str.lower().astype('object')
 return ch
