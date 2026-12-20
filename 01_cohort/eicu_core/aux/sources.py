from pathlib import Path
import os,sys,subprocess,gzip,json,hashlib,time,re
import pandas as pd
import numpy as np
os.umask(0o077);sys.dont_write_bytecode=True
here=Path(__file__).resolve().parent
P=here/'private'
P.mkdir(exist_ok=True,mode=0o700)
E=Path(os.environ['EICU_DIR'])
X=dict((y,x) for x,y in (a.split() for a in (E/'SHA256SUMS.txt').read_text().splitlines() if a.strip()))
I='patientunitstayid'
def save(name,d):
    d.to_pickle(P/(name+'.tmp'))
    (P/(name+'.tmp')).replace(P/(name+'.pkl'))
def load(name):return pd.read_pickle(P/(name+'.pkl'))
def start(f):return E/(f+'.csv.gz')
def scan(f,cols):
    p=start(f)
    with p.open('rb') as g:assert hashlib.file_digest(g,'sha256').hexdigest()==X[p.name]
    return pd.read_csv(p,usecols=[I]+cols,low_memory=False)
def short_data():
    v=scan('infusionDrug',['infusionoffset','drugname','drugrate','infusionrate'])
    n=v.drugname.str.lower().fillna('')
    nav=n.str.contains('norepi|norep|norad|levo|nor.?epi|levop|levophed|nor.?adr')
    sed=n.str.contains('propof|diprivan|midazol|versed|ketamin|ketalar|dexmedet|precedex|rocuron|zemuron|succinylch|etomid|atracur|fentanyl|sufentanil')
    print('names',v[nav|sed].drugname.value_counts().head(78).to_dict(),flush=True)
    ids=v.loc[nav,I].drop_duplicates().reset_index(drop=True)
    print('n',len(ids),flush=True)
    save('id',ids)
    v=v[v[I].isin(ids)&sed].copy()
    save('sed_orig',v)
    q=scan('treatment',['treatmentoffset','treatmentstring'])
    q=q[q[I].isin(ids)].copy()
    k=q.treatmentstring.str.contains('intubat|bronchos|surg|seda|ventila|opera|anasth|anesth|endo[sc]|catheter|drainage|revasc|cardiovers|defib',case=False,na=False)
    print('tx',q.loc[k].treatmentstring.value_counts().head(64).to_string(),flush=True)
    save('proc_orig',q[k])
    z=scan('respiratoryCare',['respcarestatusoffset','ventstartoffset','ventendoffset','airwaytype'])
    z=z[z[I].isin(ids)]
    print('resp',z.airwaytype.value_counts().to_dict())
    print('resp_n',len(z),z.ventstartoffset.notna().sum(),z.ventendoffset.notna().sum(),z[I].nunique(),z.ventendoffset.le(z.ventstartoffset).sum())
    save('air_orig',z)
if __name__=='__main__':short_data()
