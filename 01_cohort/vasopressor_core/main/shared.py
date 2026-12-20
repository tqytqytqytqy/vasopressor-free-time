import sys,os,gzip,subprocess,json,hashlib,csv
from pathlib import Path
import pandas as pd
import numpy as np
os.umask(0o077);sys.dont_write_bytecode=True
root=Path(__file__).resolve().parent; priv=root/'private';priv.mkdir(exist_ok=True,mode=0o700)
sys.path.insert(0,str(root.parents[1]/'mimic_link'))
from link import first,src,sec,folder
out=root/'agg';out.mkdir(exist_ok=True)
H=3600
c=first[first.age.ge(25)&first.hosp_age.ge(25)&first.clock_valid].set_index('patient_id').rename_axis('pid').copy()
c['endsec']=(c[['death','end_clip']].min(axis=1)-c.start).astype(int)
c['dsec']=c.death-c.start
c['dcsec']=c.discharge-c.start
def load(n):return pd.read_pickle(priv/(n+'.bin'))
def save(d,n):
    tmp=priv/(n+'.tmp')
    d.to_pickle(tmp);tmp.replace(priv/(n+'.bin'))
def npz(folder,n):
    path=folder/'private'/(n+'.npz')
    return pd.DataFrame(np.load(path)['rows'],columns=json.loads((folder/'private_schema.json').read_text())[n])
def collect(stem,items,cols,restrict=None):
    path=src/(stem+'.csv.gz')
    args=['rg','-z','--no-filename','--no-line-number','-F']
    for item in items:args+=['-e',','+str(item)+',']
    pipe=subprocess.Popen(args+[str(path)],stdout=subprocess.PIPE)
    h=gzip.open(path,'rt').readline().strip().split(',')
    big=stem in ('icu/chartevents','hosp/labevents')
    sub=c if restrict is None else c.loc[restrict]
    key='stay_id' if 'stay_id' in cols else 'hadm_id'
    m=sub.reset_index().set_index(key).pid
    chunks=[]
    for d in pd.read_csv(pipe.stdout,names=h,usecols=cols,chunksize=400000,low_memory=False,quoting=csv.QUOTE_NONE if big else csv.QUOTE_MINIMAL):
        d=d[d.itemid.isin(items)&d[key].isin(m.index)].copy()
        if not len(d):continue
        d['pid']=d[key].map(m)
        if 'subject_id' in cols:
            assert d.subject_id.eq(d.pid.map(c.subject_id)).all()
            d=d.drop(columns='subject_id')
        for k in cols:
            if k.endswith('time'):d[k]=sec(d[k])-d.pid.map(c.start)
        chunks.append(d.drop(columns=key))
    assert pipe.wait()==0
    return pd.concat(chunks,ignore_index=True)
