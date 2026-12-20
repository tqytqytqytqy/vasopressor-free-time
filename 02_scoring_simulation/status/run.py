"""Internal aggregate-only T24 respiratory landmark. Read approved study environment, never write records."""
import os,sys,contextlib,io,gzip,subprocess
from pathlib import Path
import numpy as np,pandas as pd
os.umask(0o077)
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
F=Path(os.environ['PRIOR_ROOT']).resolve()
sys.path.insert(0,str(F/'tier'))
with contextlib.redirect_stdout(io.StringIO()):
 import tiers as t
sys.path.insert(0,str(HERE))
from shared import c
H=3600
co=t.x.loc[t.at].copy()
assert len(co)==2038 and int(t.fr.sum())==165
# On-disk files contain only this program and count tables. Rows are reduced to the original cohort in memory.
def chart():
 src=t.data/'icu/chartevents.csv.gz'
 items=[226732,223849,229314,224685]
 cols=['subject_id','stay_id','itemid','charttime','storetime','warning','value','valuenum','valueuom']
 st=c.loc[co.index].reset_index().set_index('stay_id').pid
 assert st.index.is_unique
 args=['rg','-z','--no-filename','--no-line-number','-F']
 for i in items:args.extend(['-e',','+str(i)+','])
 # Selected MIMIC-IV chartevents device and ventilator codes have no verbatim free text exported.
 with gzip.open(src,'rt') as f: header=f.readline().strip().split(',')
 blocks=[]
 with subprocess.Popen(args+[str(src)],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as p:
  for u in pd.read_csv(p.stdout,names=header,usecols=cols,chunksize=250000,low_memory=False,quoting=3,dtype={'value':'string'}):
   a=u[u.stay_id.isin(st.index)&u.itemid.isin(items)].copy()
   if a.empty:continue
   a['pid']=a.stay_id.map(st)
   assert a.subject_id.eq(a.pid.map(c.subject_id)).all()
   a['dt']=(pd.to_datetime(a.charttime,format='mixed',errors='raise')-pd.to_datetime(a.pid.map(c.intime))).dt.total_seconds()-a.pid.map(co.t24)
   a=a[a.dt.gt(-6*H)&a.dt.le(0)&a.warning.fillna(0).eq(0)].copy()
   if a.empty:continue
   a['ds']=(pd.to_datetime(a.storetime,format='mixed',errors='raise')-pd.to_datetime(a.pid.map(c.intime))).dt.total_seconds()-a.pid.map(co.t24)
   blocks.append(a[['pid','dt','ds','itemid','value','valuenum','valueuom']])
  assert p.wait()==0
 v=pd.concat(blocks,ignore_index=True)
 assert v.pid.isin(co.index).all() and v.dt.le(0).all()
 return v

if __name__=='__main__':
 sys.modules['run']=sys.modules[__name__]
 print('Reading indexed clinical records in memory',flush=True)
 ch=chart()
 print('Completed extraction for eligible cohort.',flush=True)
 from analyse import main
 from audit import procedure
 main(ch,co,t,H,HERE,procedure())
