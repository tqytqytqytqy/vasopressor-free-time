"""SICdb v1.0.8. Descriptive hour-4 baseline only. Input is a licensed archive.
Run in a fresh output directory with SICDB_ZIP set, using python table1_sic.py.
No patient tables are written. Requires numpy, pandas. No other project scripts needed.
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
    ps.append(d[d.stop.gt(d.Offset)][['CaseID','Offset','stop','ne','other']])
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
def report(key,frame,lo,hi,start,unit):
    x=frame[frame.sec.between(-start*H,0)].copy()
    y=x[x.val.between(lo,hi)].copy()
    v=y[y.groupby(['CaseID','sec','priority']).val.transform('nunique').eq(1)]
    t=v.sort_values(['sec','priority']).drop_duplicates(['CaseID','sec']).drop_duplicates('CaseID',keep='last')
    assert len(t)>0 and t.sec.le(0).all() and t.sec.ge(-start*H).all()
    qr=[.25,.5,.75]
    def qc(s):return [round(float(k),4) for k in s.quantile(qr)]
    q[key]=dict(n=len(t),unit=unit,coverage_pct=round(100*len(t)/len(u),2),time_h=start,range=[lo,hi],quartiles=qc(t.val),median_iqr=f'{t.val.median():.1f} ({t.val.quantile(.25):.1f}–{t.val.quantile(.75):.1f})',lag_minutes_q=qc(-t.sec/60),records=len(x),out_of_range=len(x)-len(y),conflict_rows=len(y)-len(v),source_counts={str(int(k)):int(a) for k,a in t.code.value_counts().items()},at_t4=int(t.sec.eq(0).sum()))
    def check(group):
        w=group.sort_values(['sec','priority']).drop_duplicates(['CaseID','sec']).drop_duplicates('CaseID',keep='last')
        return {'n':len(w),'quartiles':qc(w.val)}
    # Independent reverse time selection, restricted to non-conflicting readings.
    second=v.loc[v.sec.eq(v.groupby('CaseID').sec.transform('max'))].copy()
    second=second.loc[second.priority.eq(second.groupby('CaseID').priority.transform('min'))].drop_duplicates('CaseID')
    assert second.set_index('CaseID').val.sort_index().equals(t.set_index('CaseID').val.sort_index())
    q[key]['before_t4_only']=check(v[v.sec<0])
    if 'consistent' in v:
        q[key]['compatible_hour_count_and_mean']=check(v[v.consistent])
    if 'Offset' in v:
        q[key]['after_unit_entry_only']=check(v[v.Offset.ge(v.CaseID.map(c.ICUOffset))])
    print(key,q[key],flush=True)
    return t
# Blood or serum/plasma tests only, based on dictionary and LOINC.
ls=[]
for b in pd.read_csv(take('laboratory'),compression='gzip',chunksize=350000):
    l=b[b.CaseID.isin(u.index)&b.LaboratoryID.isin([367,368,454,465,657])].copy()
    l['sec']=l.Offset-l.CaseID.map(u.t4)
    ls.append(l[l.sec.between(-24*H,0)])
lab=pd.concat(ls,ignore_index=True).rename(columns={'LaboratoryID':'code','LaboratoryValue':'val'})
lab['priority']=0
for name,ids,unit in [('creatinine',[367,368],'mg/dL'),('lactate',[454,465,657],'mmol/L')]:
    l=lab[lab.code.isin(ids)].copy()
    t=report(name,l,.1,40,24,unit)
    q[name]['source_types']={str(k):int(a) for k,a in l.LaboratoryType.value_counts(dropna=False).items()}
    q[name]['before_unit']=int(t.Offset.lt(t.CaseID.map(c.ICUOffset)).sum())
# Airway categories do not establish invasive ventilator support.
rg=small('data_range')
rg=rg[rg.CaseID.isin(u.index)&rg.Offset.le(rg.CaseID.map(u.t4))&rg.OffsetEnd.gt(rg.CaseID.map(u.t4))]
q['ranges_at_t4']={str(k):int(a) for k,a in rg.groupby('DataID').CaseID.nunique().items() if k in (720,3041)}
print('range codes',q['ranges_at_t4'],flush=True)
# Validate archive checksum and decode only true minute-level measurements.
name='data_float_h.csv.gz'
digest=hashlib.sha256()
with z.open(by(name)) as s:
    for block in iter(lambda:s.read(2**22),b''):digest.update(block)
assert digest.hexdigest()==sig[name]
t4={str(int(i)).encode():int(t) for i,t in u.t4.items()}
def series():
    stats=Counter()
    with gzip.GzipFile(fileobj=z.open(by(name))) as f:
        assert next(f).decode().replace('"','').strip()=='id,CaseID,DataID,Offset,Val,cnt,rawdata'
        for line in f:
            bits=line.split(b',',3)
            if bits[1] not in t4 or bits[2] not in (b'703',b'706',b'707'):continue
            off,val,cnt,raw=bits[-1].rstrip().split(b',')
            dt=int(off)-t4[bits[1]]
            if dt>0 or dt+3540< -6*H:continue
            code=int(bits[2])
            stats[f'{code}_hours']+=1
            if not raw:
                stats[f'{code}_no_minute_stream']+=1
                continue
            assert len(raw)==482
            a=np.frombuffer(bytes.fromhex(raw[2:].decode()),dtype='<f4')
            assert a.size==60
            mask=(a!=0)&np.isfinite(a)
            # SICdb documentation treats zero float blocks as missing. Check exact decoder equivalence.
            assert np.array_equal(a,struct.unpack('<60f',bytes.fromhex(raw[2:].decode())),equal_nan=True)
            count_ok=mask.sum()==int(cnt)
            mean_ok=not mask.any() or abs(a[mask].mean()-float(val))<=.1
            if not count_ok:stats[f'{code}_count_diff']+=1
            if not mean_ok:stats[f'{code}_mean_diff']+=1
            if not (count_ok and mean_ok) and abs(a.sum()/int(cnt)-float(val))<=.1:stats[f'{code}_matches_using_cnt']+=1
            for j in np.flatnonzero(mask):
                lag=dt+int(j)*60
                if -6*H<=lag<=0:
                    yield (int(bits[1]),code,lag,float(a[j]),int(code==706),bool(count_ok and mean_ok))
    q['signal_audit']=dict(stats)
sigdata=pd.DataFrame.from_records(series(),columns=['CaseID','code','sec','val','priority','consistent'])
for label,idx,hi,unit in [('heart_rate',[707],260,'beats/min'),('MAP',[703,706],180,'mmHg')]:
    t=report(label,sigdata[sigdata.code.isin(idx)],20,hi,6,unit)
print('signal audit',q['signal_audit'])
q['source_sha256']={k:v for k,v in sig.items() if k in ('cases.csv.gz','medication.csv.gz','data_range.csv.gz','d_references.csv.gz','laboratory.csv.gz',name)}
(O/'baseline_summary.json').write_text(json.dumps(q,indent=2,ensure_ascii=False)+'\n')
