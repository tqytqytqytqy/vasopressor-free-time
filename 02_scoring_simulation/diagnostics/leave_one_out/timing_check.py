"""Table S7. Reconstruct MIMIC-IV status twice in local memory using the archived algorithm.
Write only a single summary line, without identifiers or restricted individual records.
"""
import os,sys
from pathlib import Path
os.umask(0o077)
sys.dont_write_bytecode=True
out=Path(os.environ['VASO_OUT'])
src=Path(os.environ['PACK'])
sys.path.insert(0,str(src/'Code'))
import models as M
import pandas as pd
import numpy as np
db=M.db='MIMIC-IV'
raw=Path(os.environ['VASO_WORK'])/'vasopressor_core'/'main'/'private'
cohort=M.cohort(db)
x=pd.read_pickle(raw/'features.bin').query('at24')
assert x.index.is_unique and len(x)==len(cohort)==2827
v=pd.read_pickle(raw/'iv.bin')
agents=[221906,221289,221662,221749,222315,229617,229630,229631,229632,229709,229764]
keep=(v.pid.isin(x.index)&v.itemid.isin(agents)&v.amount.gt(0)&v.rate.gt(0)
      &v.statusdescription.isin(['FinishedRunning','Stopped','ChangeDose/Rate','Paused'])
      &v.ordercategorydescription.eq('Continuous Med')&v.endtime.gt(v.starttime)&v.endtime.gt(0)
      &v.starttime.lt(v.pid.map(x.endsec))&v.starttime.ge(v.pid.map(x['T']))&v.starttime.le(v.pid.map(x.t24)))
v=v[keep]
assert v.starttime.gt(v.pid.map(x.t4)).all() and v.storetime.notna().all()
def classify(a):
    last=(a.endtime-a.pid.map(x.t24)).groupby(a.pid).max().reindex(x.index)
    return np.select([last.isna(),last.le(-4*3600),last.gt(0)],[1,2,3],default=4)
assert np.array_equal(classify(v),cohort.state)
s=classify(v[v.storetime.le(v.pid.map(x.t24))])
assert (s!=cohort.state).sum()==107
z,vars=M.design(db,cohort.assign(state=s))
m=M.Model(z,vars,'state')
fit=m.contrast()
res=dict(database=db,fit_n=len(z),target_n=m.N,changed=int((s!=cohort.state).sum()),deaths=int(z.y.sum()),
         n3=int((s==3).sum()),d3=int(z.y[s==3].sum()),n2=int((s==2).sum()),d2=int(z.y[s==2].sum()),**fit)
old=pd.read_csv(Path(os.environ['VASO_WORK'])/'reference_checks/mort/audit_sens.csv')
old=old[old.scenario.eq('restrict_restart_records_to_storage_by_T24')].iloc[0]
assert old.n==m.N==len(z)
for key in ['deaths','n3','d3','n2','d2',*fit.keys()]:
    assert np.isclose(res[key],old[key],atol=1e-9,rtol=0)
pd.DataFrame([res]).to_csv(out/'timing_check.csv',index=False)
print('Table S7 full cohort standardisation and timing check passed')
