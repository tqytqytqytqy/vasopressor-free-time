"""SICdb v1.0.8. Hour 4 cohort, descriptive measures. Input is a licensed archive.
Run in a fresh output directory with SICDB_ZIP set, using python sic_rates.py.
No patient tables are written. Requires numpy, pandas. See README.md for dependencies.
"""
from pathlib import Path
import struct
import pandas as pd, numpy as np, csv, io, gzip, hashlib, json, os, sys, zipfile
from collections import Counter
os.umask(0o077)
O=Path(__file__).resolve().parent
H=3600
q={}
z=zipfile.ZipFile(os.environ["SICDB_ZIP"])
def by(name):
    [m]=[k for k in z.namelist() if k.endswith('/'+name) or k==name]
    return m
sig={a.split()[-1]:a.split()[0] for a in z.read(by('SHA256SUMS.txt')).decode().splitlines() if a.strip()}
def take(n):
    name=n+'.csv.gz'
    b=z.read(by(name))
    assert hashlib.sha256(b).hexdigest()==sig[name]
    return io.BytesIO(b)
def small(n): return pd.read_csv(take(n),compression='gzip')
ref=small('d_references').set_index('ReferenceGlobalID')
assert ref.index.is_unique
for item,label,unit in [(703,'BloodPressureArterialMAP','mmHg'),(706,'BloodPressureNIMAP','mmHg'),(707,'HeartRateECG','/min'),(367,'Kreatinin (ZL)','mg/dl'),(368,'Kreatinin enzymatisch (ZL)','mg/dl'),(454,'Lactat (BG) (ZL)','mmol/L'),(465,'Lactat (ZL)','mmol/L'),(657,'Lactat (BGA)','mmol/L')]:
    assert ref.loc[item,'ReferenceValue']==label and ref.loc[item,'ReferenceUnit']==unit
# Same cohort rules as the SICdb scoring source. All offsets use case admission as a common origin.
# Measure lag from ICU entry. Lab offsets may precede ICU entry when within the 24-hour window.
s=small('cases')
c=s[s.PatientID.notna()&s.AgeOnAdmission.ge(25)&s.ICUOffset.ge(0)&s.TimeOfStay.gt(s.ICUOffset)].sort_values(['PatientID','OffsetAfterFirstAdmission','CaseID'],na_position='last').drop_duplicates('PatientID').set_index('CaseID')
assert len(c)==21130 and c.index.is_unique
cut=c[['TimeOfStay','OffsetOfDeath']].min(axis=1)
ps=[]
for d in pd.read_csv(take('medication'),compression='gzip',chunksize=400000):
    d=d[d.CaseID.isin(c.index)&d.DrugID.isin([1562,1502,1550,1764,1593,1618]) & d.IsSingleDose.eq(0)&d.AmountPerMinute.gt(0)&d.OffsetDrugEnd.gt(d.Offset)].copy()
    assert d.PatientID.eq(d.CaseID.map(c.PatientID)).all()
    d['stop']=np.minimum(d.OffsetDrugEnd,d.CaseID.map(cut))
    d['ne']=d.DrugID.eq(1562)
    d['other']=~d['ne']
    ps.append(d[d.stop.gt(d.Offset)][['CaseID','Offset','stop','ne','other','AmountPerMinute','DrugID','GivenState','Amount','OffsetDrugEnd']])
p=pd.concat(ps,ignore_index=True).sort_values(['CaseID','Offset','stop'])
prev=p.groupby('CaseID').stop.cummax().groupby(p.CaseID).shift()
p['new']=(p.Offset-prev).gt(1800)
p['firstcourse']=p.new.groupby(p.CaseID).cumsum().eq(0)
first=p[p.firstcourse].groupby('CaseID').agg(a=('Offset','min'),b=('stop','max'),ne=('ne','max'),other=('other','max'))
first['restart']=p[~p.firstcourse].groupby('CaseID').Offset.min()
first['t4']=first.b+4*H
first['t24']=first.b+24*H
first['lag']=first.a-c.ICUOffset.reindex(first.index)
u=first[first.lag.between(0,72*H,inclusive='left')&first['ne']&(first.b-first.a).ge(6*H)&first.t4.lt(cut.reindex(first.index))&(first.restart.isna()|first.restart.gt(first.t4))].copy()
assert len(u)==1641 and u.other.sum()==102
assert (u.t4-c.ICUOffset.reindex(u.index)).ge(24*H).sum()==1043
assert ((u.restart>u.t24)|u.restart.isna()).mul(u.t24.lt(cut.reindex(u.index))).sum()==933
assert u.restart.le(u.t24).sum()==419
assert np.array_equal(c.loc[u.index,'AgeOnAdmission'].quantile([.25,.5,.75]).round().values,[60,70,75])
q['cohort']=dict(eligible=len(u),multi=int(u.other.sum()),restart_to_24=int(u.restart.le(u.t24).sum()))
print('cohort verified',q['cohort'],flush=True)

d=p[p.firstcourse&p.CaseID.isin(u.index)].copy()
w=c.loc[u.index,'WeightOnAdmission']
from rates import save,sweep
# Admission weight is binned in 5 kg steps; stored increments 5000.
assert w.mod(5000).eq(0).all() and w.eq(0).sum()==5 and w.between(20000,400000).sum()==1636
kg=w[w.gt(0)]/1000.
assert len(d)==32185 and np.isclose((d.OffsetDrugEnd-d.Offset)/60*d.AmountPerMinute,d.Amount,rtol=.01).all()
agents={1562:'ne',1502:'epi',1550:'vp',1593:'pe',1618:'da'}
assert set(d.DrugID)==set(agents)
for k in agents:assert ref.loc[k,'ReferenceUnit']==('IE' if k==1550 else 'g')
e=d[d.CaseID.isin(kg.index)].copy()
e['agent']=e.DrugID.map(agents)
e['eq']=e.AmountPerMinute*1e6/e.CaseID.map(kg)*e.agent.map({'ne':1,'epi':1,'pe':.1,'da':.01})
e.loc[e.agent.eq('vp'),'eq']=2.5*e.AmountPerMinute
t=e.rename(columns={'CaseID':'pid','Offset':'a','stop':'b'})
result=sweep(t,u.a.loc[kg.index],u.b.loc[kg.index])
result.update(eligible=len(u),no_weight=int(w.eq(0).sum()))
save(result,'sic_rates')
print(result)
