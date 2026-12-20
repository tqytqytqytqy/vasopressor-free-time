"""Local eICU 2.0 ancillary observations. No admissible global drug-interval assumption."""
from pathlib import Path
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent/'private'
I='patientunitstayid'
def load(name):return pd.read_pickle(P/(name+'.pkl'))
def labs(d,a):
    z=load('lab')
    z=z[z[I].isin(d.index)&z.labresult.notna()&z.labresultoffset.between(z[I].map(a)-1440,z[I].map(a))&z.labresultrevisedoffset.between(z.labresultoffset,z[I].map(a))].copy()
    for col,lab,unit,lo,hi in [('creat','creatinine','mg/dL',.1,40),('lactate','lactate','mmol/L',.1,40)]:
        x=z[z.labname.eq(lab)&z.labmeasurenamesystem.eq(unit)&z.labresult.between(lo,hi)].copy()
        x=x[x.groupby([I,'labresultoffset']).labresult.transform('nunique').eq(1)]
        d[col]=x.sort_values('labresultoffset').drop_duplicates(I,keep='last').set_index(I).labresult
def tx(d,a,e,r):
    def cut(x,k):
        x=x[x[I].isin(d.index)].copy().rename(columns={k:'t'})
        return x[x.t.ge(0)&x.t.lt(x[I].map(e))].copy()
    tx=cut(load('treatment'),'treatmentoffset')
    text=tx.treatmentstring.str.lower()
    ar=cut(load('air_orig'),'respcarestatusoffset')
    ar=ar[ar.airwaytype.isin(['Oral ETT','Nasal ETT','Tracheostomy','Double-Lumen Tube','Cricothyrotomy'])].copy()
    v=text.str.contains(r'\|mechanical ventilation(?:\||$)')&~text.str.contains(r'non-invasive|noninvasive')
    ins=text.str.contains(r'\|endotracheal tube\|insertion|\|reintubation$')
    tube=ins|text.str.endswith('|endotracheal tube')
    invasive=tx.loc[v|tube,[I,'t']].copy()
    iv=pd.concat([invasive,ar[[I,'t']]],ignore_index=True)
    d['firstIMV']=iv.groupby(I).t.min()
    d['firstAirway']=pd.concat([tx.loc[tube,[I,'t']],ar[[I,'t']]],ignore_index=True).groupby(I).t.min()
    d['vent']=d.index.isin(iv.loc[iv.t.between(iv[I].map(a)-360,iv[I].map(a)),I])
    d['ventPrior']=d.firstIMV.le(a)
    k=text.str.startswith(('renal|dialysis|hemodialysis','renal|dialysis|c v v h','renal|dialysis|peritoneal dialysis','renal|dialysis|sled'))
    d['firstKRT']=tx[k].groupby(I).t.min()
    ak=text.str.startswith(('renal|dialysis|c v v h','renal|dialysis|sled'))|text.str.contains(r'^renal\|dialysis\|hemodialysis\|for acute renal')
    d['firstAcuteKRT']=tx[ak].groupby(I).t.min()
    d['renal_chronic']=d.index.isin(tx.loc[k&text.str.contains('for chronic renal failure'),I])
    d['target_tx_presence']=d.index.isin(tx[I])
    tr=tx.loc[ins|text.str.contains(r'\|bronchoscopy(?:\||$)|\|exploratory laparotomy|\|cardiac angiography|\|esophagogastroduodenoscopy|\|colonoscopy|\|cardioversion|\|tracheostomy\|performed during current admission'),[I,'t']].copy()
    ivf=iv.groupby(I,as_index=False).t.min()
    proc=pd.concat([tr,ivf],ignore_index=True).drop_duplicates([I,'t'])
    pr=proc.t-proc[I].map(r)
    d['procedure']=d.index.isin(proc.loc[pr.between(-60,30),I])
    z=cut(load('sed_orig'),'infusionoffset')
    n=z.drugname.str.lower()
    z['family']=np.select([n.str.contains('propof|diprivan'),n.str.contains('midazol|versed'),n.str.contains('ketamin|ketalar'),n.str.contains('dexmedet|precedex'),n.str.contains('rocuron|zemuron|succinylch|etomid|atracur')],[1,2,3,4,5],default=0)
    a1=pd.to_numeric(z.drugrate,errors='coerce');a2=pd.to_numeric(z.infusionrate,errors='coerce')
    z=z[z.family.gt(0)&(a1.gt(0)|a2.gt(0))&~(a1.le(0)|a2.le(0))].drop_duplicates([I,'family','t']).sort_values([I,'family','t'])
    prev=z.groupby([I,'family']).t.diff()
    z=z[prev.isna()|prev.ge(120)]
    diff=z.t-z[I].map(r)
    d['sedation']=d.index.isin(z.loc[diff.between(-60,30)&z.family.le(3),I])
    d['broad']=d.index.isin(proc.loc[pr.between(-120,120),I])|d.index.isin(z.loc[diff.between(-120,120),I])
    d['narrow']=d.procedure|d.sedation
    d['strict_prior']=d.index.isin(proc.loc[pr.between(-60,0,inclusive='left'),I])|d.index.isin(z.loc[diff.between(-60,0,inclusive='left')&z.family.le(3),I])
    assert (d.broad|~d.narrow).all() and (~d.strict_prior|d.narrow).all()
    d['proc_or_airway_source']=d.index.isin(pd.concat([tx[I],ar[I]]))
def vital(d,a,e,r):
    maxid=10_000_000
    ids=d.index.to_numpy(dtype=np.int64)
    assert np.all((ids>=0)&(ids<maxid))
    lookup=np.full(maxid,-1,dtype=np.int32);lookup[ids]=np.arange(len(ids))
    frames=[]
    t4=a.to_numpy(dtype=float)
    et=e.to_numpy(dtype=float)
    rt=r.to_numpy(dtype=float)
    for f,rank in [('vitalPeriodic',0),('vitalAperiodic',1)]:
        rows=np.memmap(P/(f+'.bin'),dtype=[(I,'<i4'),('t','<i4'),('m','<f4'),('h','<f4')],mode='r')
        for j in range(0,len(rows),1_000_000):
            part=rows[j:j+1_000_000]
            key=lookup[part[I]]
            t=part['t']
            good=(key>=0)&(t>=0)&(t<et[key])&(((t>=t4[key]-360)&(t<=t4[key]))|((t>=rt[key]-60)&(t<rt[key])))
            if good.any():
                z=pd.DataFrame.from_records(part[good]);z['order']=rank;frames.append(z)
    v=(pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=[I,'t','m','h','order']))
    for col,name,lo,hi in [('m','map',20,180),('h','hr',20,260)]:
        z=v[v[col].between(lo,hi)].copy()
        z=z[z.groupby([I,'t','order'])[col].transform('nunique').eq(1)].sort_values(['t','order']).drop_duplicates([I,'t'])
        t4=z[I].map(a)
        d[name]=z[z.t.between(t4-360,t4)].drop_duplicates(I,keep='last').set_index(I)[col]
        if name=='map':
            z=z[(z.t-z[I].map(r)).between(-60,0,inclusive='left')]
            d['preMAP']=z.groupby(I).m.min()
            d['preMAPn']=z.groupby(I).size()
            d['preLowN']=z[z.m.lt(65)].groupby(I).size()
def build(d):
    assert d.index.is_unique and {'T','R','end'}.issubset(d)
    if not d.index.isin(load('id')).all():
        raise ValueError('Upstream cohort outside the broad NE candidate universe. Check drug spelling before running.')
    a=d['T'].astype(float)+240;e=d['end'].astype(float);r=d['R'].astype(float)
    r=r.where(r.lt(e))
    z=pd.DataFrame(index=d.index.copy())
    tx(z,a,e,r);labs(z,a);vital(z,a,e,r)
    return z
