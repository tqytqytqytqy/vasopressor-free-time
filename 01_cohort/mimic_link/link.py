"""Verify the source chronology and cohort match without writing patient rows."""
import hashlib, json
import numpy as np
import pandas as pd
from pathlib import Path
import os
src=Path(os.environ['MIMIC_IV_DIR'])
folder=Path(os.environ['MIMIC_LINK_CHECKS'])
sigs=json.loads((folder/'source_manifest.json').read_text())['members']
def validate(stem):
    f=src/(stem+'.csv.gz')
    with f.open('rb') as g:
        assert hashlib.file_digest(g,'sha256').hexdigest()==sigs[stem]['gzip_sha256']
    return f
def small(stem,cols):
    return pd.read_csv(validate(stem),usecols=cols)
a=small('hosp/admissions',['subject_id','hadm_id','admittime','dischtime','deathtime','hospital_expire_flag'])
s=small('icu/icustays',['subject_id','hadm_id','stay_id','intime','outtime'])
p=small('hosp/patients',['subject_id','gender','anchor_age','anchor_year','dod'])
def sec(x):
    t=pd.to_datetime(x,errors="coerce").astype("datetime64[ns]")
    a=(t.astype('int64')//10**9).to_numpy(float)
    a[t.isna()]=np.nan
    return a
for k,cname in [('admit','admittime'),('discharge','dischtime'),('death','deathtime')]:
    a[k]=sec(a[cname])
s=s.merge(p,on='subject_id',validate='many_to_one').merge(a,on=['subject_id','hadm_id'],validate='many_to_one')
s['start']=sec(s.intime);s['end']=sec(s.outtime);s['dod_s']=sec(s.dod)
s['age']=s.anchor_age+pd.to_datetime(s.intime).dt.year-s.anchor_year;s['hosp_age']=s.anchor_age+pd.to_datetime(s.admittime).dt.year-s.anchor_year
eligible=s.age.ge(18)&s.hosp_age.ge(18)&s.start.notna()&s.end.gt(s.start)&s.admit.notna()&s.discharge.gt(s.admit)
first=s[eligible].sort_values(['subject_id','start','stay_id']).drop_duplicates('subject_id').copy()
first['patient_id']=np.arange(1,len(first)+1);first['episode_id']=first.patient_id
first['end_clip']=np.minimum(first.end,first.discharge);first['clock_valid']=first.end_clip.gt(first.start)&~first.death.lt(first.start)
cohort=pd.DataFrame(dict(patient_id=first.patient_id,episode_id=first.episode_id,age=first.age,sex_female=first.gender.eq('F').astype(int),icu_end_h=(first.end_clip-first.start)/3600,icu_raw_end_h=(first.end-first.start)/3600,hospital_start_h=(first.admit-first.start)/3600,hospital_end_h=(first.discharge-first.start)/3600,death_h=(first.death-first.start)/3600,dod_day_start_h=(first.dod_s-first.start)/3600,hospital_expire_flag=first.hospital_expire_flag,clock_valid=first.clock_valid.astype(int),hospital_age=first.hosp_age))
prior=np.load(folder/'private/cohort.npz')['rows']
print('Mismatches by column',prior.shape,cohort.shape, (~np.isclose(prior,cohort.to_numpy(float),rtol=0,atol=0,equal_nan=True)).sum(axis=0))
assert np.array_equal(prior,cohort.to_numpy(float),equal_nan=True)
print('Source mapping verified, 13 columns', len(first))
