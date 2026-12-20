"""MIMIC-IV 3.1 timestamp proxies. For local restricted use, never export patient rows."""
from pathlib import Path
import hashlib, os, json, sys
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
H=3600
INTUB=[224385]; VENT=[225792]
OR=[225469,225470,225478,229585]
OTHER=[225400,225427,225430,225434,225439,225448,225462,226237,227550,229576,229577,229578]
SED=[222168,221668,221712]
BROADSED=[225150,229420,229233]   # dexmedetomidine and rocuronium are separate proxies, not a deep-sedation diagnosis
PRESS=[225464,225466,225475,229620]
PROC=INTUB+VENT+OR+OTHER+PRESS
IV=SED+BROADSED
def build():
    sys.path.insert(0,str(P.parents[1]/'mimic_link'))
    from link import first,src,sec
    old=os.umask(0o077)
    try:
        cache=P/'private'
        cache.mkdir(exist_ok=True,mode=0o700)
        meta={}
        c=first[first.clock_valid & first.age.ge(25)& first.hosp_age.ge(25)].set_index('stay_id')
        assert c.index.is_unique
        c['obs']=c[['end_clip','death']].min(axis=1)-c.start
        cols=['stay_id','itemid','starttime','endtime','statusdescription','ordercategorydescription']
        data=[]
        for stem,keys,quantity in [('procedureevents',PROC,'value'),('inputevents',IV,'amount')]:
            f=src/'icu'/(stem+'.csv.gz')
            with f.open('rb') as fp: meta[stem+'_sha256']=hashlib.file_digest(fp,'sha256').hexdigest()
            use=cols+[quantity]
            parts=[]
            for batch in pd.read_csv(f,usecols=use,low_memory=False,chunksize=300000):
                rows=batch[batch.itemid.isin(keys)&batch.stay_id.isin(c.index)].copy()
                rows['t']=sec(rows.starttime)-rows.stay_id.map(c.start)
                rows['e']=sec(rows.endtime)-rows.stay_id.map(c.start)
                rows['pid']=rows.stay_id.map(c.patient_id)
                ok=rows.statusdescription.isin(['FinishedRunning','Paused','Stopped','ChangeDose/Rate','Bolus'])
                ok &= rows[quantity].gt(0) & rows.t.lt(rows.stay_id.map(c.obs)) & rows.e.gt(rows.t) & rows.e.gt(0)
                rows=rows[ok].copy()
                rows['push']=rows.ordercategorydescription.eq('Drug Push') | rows.statusdescription.eq('Bolus')
                parts.append(rows[['pid','itemid','t','e','push']])
            x=pd.concat(parts,ignore_index=True)
            meta[stem+'_item_counts']={int(k):int(v) for k,v in x.groupby('itemid').size().items()}
            data.append(x)
        x=pd.concat(data,ignore_index=True)
        x=x.sort_values(['pid','itemid','t','e']).drop_duplicates(['pid','itemid','t','e','push'])
        ingredient=x.itemid.replace({229420:225150})
        prev=x.groupby([x.pid,ingredient]).e.cummax().groupby([x.pid,ingredient]).shift()
        x['new']=prev.isna()|((x.t-prev)>=2*H)
        x=x[x.t.ge(0)].copy()
        x=x[['pid','itemid','t','new','push']].astype(np.int64)
        with (cache/'tmp.npz').open('wb') as fp:np.savez_compressed(fp,events=x.to_numpy())
        os.replace(cache/'tmp.npz',cache/'events.npz')
        with (cache/'events.npz').open('rb') as fp:meta['cache_sha256']=hashlib.file_digest(fp,'sha256').hexdigest()
        (P/'manifest.json').write_text(json.dumps(meta,indent=2))
        print('MIMIC-IV context sources, aggregate only',meta)
    finally: os.umask(old)
if __name__=='__main__':build()

def _flags(cohort,x):
    assert cohort.index.is_unique and cohort.index.notna().all()
    # A subject with no restart is not event-tested. Leave all context flags False.
    z=cohort[['R','endsec']].copy()
    z=z[z.R.notna() & z.R.gt(0) & z.R.lt(z.endsec)]
    x=x[x.pid.isin(z.index)&x.t.lt(x.pid.map(z.endsec))].copy()
    lag=x.t-x.pid.map(z.R)
    x=x[lag.between(-2*H,2*H)].copy()
    lag=lag.reindex(x.index)
    narrow=lag.between(-H,H//2)
    before=lag.between(-H,0)
    airway=x.itemid.isin(INTUB)
    inv=x.itemid.isin(VENT)&x['new'].eq(1)
    surgery=x.itemid.isin(OR)
    invasive=x.itemid.isin(OTHER)
    procedure=(airway|inv|surgery|invasive)
    med=x.itemid.isin(SED)&x['new'].eq(1)
    extra=x.itemid.isin(BROADSED)&x['new'].eq(1)
    bolus=x.itemid.isin(IV)&x.push.eq(1)
    severe=x.itemid.isin(PRESS)
    masks={
      'procedure':procedure&narrow, 'sedation':med&narrow,
      'broad':procedure|med|extra|bolus, 'pre_only':(procedure|med)&before,
      'strict_prior':(procedure|med)&before&lag.lt(0),
      'intubation':airway&narrow, 'new_vent':inv&narrow,
      'or_proxy':surgery&narrow, 'intervention':invasive&narrow,
      'dex_or_nmb':extra&narrow, 'other_emergency':severe&narrow,
      'coincide':(procedure|med)&lag.eq(0),
      'sed_push':med&narrow&x.push.eq(1),
      'or_wide':surgery,'procedure_wide':procedure,
      'sed_wide':med|extra|bolus,
    }
    res=pd.DataFrame({name:cohort.index.isin(x.loc[mask,'pid']) for name,mask in masks.items()},index=cohort.index,dtype=bool)
    narrow_any=res.procedure|res.sedation
    assert (~res.pre_only|narrow_any).all() and (~narrow_any|res.broad).all()
    assert not res.loc[~res.index.isin(z.index)].any(axis=None)
    return res

def marks(cohort):
    """Input index is link.py patient_id and R/endsec relative seconds. All flags bool."""
    f=P/'private'/'events.npz'
    if not f.exists():build()
    meta=json.loads((P/'manifest.json').read_text())
    with f.open('rb') as fp: assert hashlib.file_digest(fp,'sha256').hexdigest()==meta['cache_sha256']
    with np.load(f) as packed: x=pd.DataFrame(packed['events'],columns=['pid','itemid','t','new','push'])
    return _flags(cohort,x)
