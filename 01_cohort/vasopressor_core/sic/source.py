"""SICdb 1.0.8: verify licensed data members in place; never print or store row-level data."""
from pathlib import Path
import os,sys,json,numpy as np,pandas as pd,hashlib
sys.dont_write_bytecode=True
os.umask(0o077)
root=Path(os.environ['SICDB_CHECKS'])
ref=json.loads((root/'source_manifest.json').read_text())
archive=os.environ['SICDB_ZIP']
O=Path(__file__).resolve().parent
from zipfile import ZipFile
from io import BytesIO
H=3600
S=root
press=[1562,1502,1550,1764,1593,1618]
sed=[1493,1495,1499,1549,1556,1573,1578,1747]
nmb=[1479,1504,1597,1598,1871]
def fetch(z,h):
    raw=z.read(h['member'])
    assert hashlib.sha256(raw).hexdigest()==h['gzip_sha256']
    return BytesIO(raw)
def source():
    with ZipFile(archive) as z:
        s=pd.read_csv(fetch(z,ref['streams']['cases.csv.gz']),compression='gzip')
        r=pd.read_csv(fetch(z,ref['streams']['d_references.csv.gz']),compression='gzip')
        h=json.loads((S/'medication_source_manifest.json').read_text())['streams']['medication']
        raw=fetch(z,h)
    refs=r[r.ReferenceGlobalID.isin(press+sed+nmb+[1483])][['ReferenceGlobalID','ReferenceName','ReferenceValue','ReferenceUnit']].copy()
    assert refs.ReferenceName.eq('Drug').all() and len(refs)==len(press+sed+nmb+[1483])
    refs.to_csv(O/'dictionary.csv',index=False)
    c=s[s.PatientID.notna()&s.AgeOnAdmission.ge(25)&s.ICUOffset.ge(0)&s.TimeOfStay.gt(s.ICUOffset)].sort_values(['PatientID','OffsetAfterFirstAdmission','CaseID'],na_position='last').drop_duplicates('PatientID').copy()
    c['i']=np.arange(len(c)); c=c.set_index('CaseID')
    c['end']=(c.TimeOfStay-c.ICUOffset).astype('int64')
    c['death']=(c.OffsetOfDeath-c.ICUOffset)
    assert c.death.dropna().mod(1).eq(0).all()
    c['cut']=c[['end','death']].min(axis=1).astype('int64')
    c['died']=c.death.le(c.end)
    parts=[]
    for d in pd.read_csv(raw,compression='gzip',chunksize=400000):
        v=d[d.CaseID.isin(c.index)&d.DrugID.isin(press+sed+nmb+[1483])].copy()
        v['i']=v.CaseID.map(c.i)
        v['t']=v.Offset-v.CaseID.map(c.ICUOffset)
        assert v.PatientID.eq(v.CaseID.map(c.PatientID)).all()
        v['e']=v.OffsetDrugEnd-v.CaseID.map(c.ICUOffset)
        parts.append(v[['i','t','e','DrugID','AmountPerMinute','Amount','IsSingleDose','GivenState']])
    c=c.set_index('i')
    d=pd.concat(parts,ignore_index=True)
    assert len(c)==21130
    d['good']=d.IsSingleDose.eq(0)&d.AmountPerMinute.gt(0)&d.e.gt(d.t)&d.t.lt(d.i.map(c.cut))
    m=d[(d.DrugID.isin(press+[1483]))&d.good].sort_values(['i','t','e']).copy()
    m['e']=np.minimum(m.e,m.i.map(c.cut))
    assert m.e.gt(m.t).all() and m[['t','e']].mod(1).eq(0).all().all()
    m[['t','e']]=m[['t','e']].astype('int64')
    p=d[d.DrugID.isin(sed+nmb)&d.t.lt(d.i.map(c.cut))&(d.good|(d.IsSingleDose.eq(1)&d.Amount.gt(0)))].copy()
    print('Cases',len(c),'continuous records by source state & drug',m.groupby(['DrugID','GivenState'],dropna=False).size().to_dict(),'amount_missing_or_not_positive',int((~m.Amount.gt(0)).sum()),flush=True)
    print('All scorable SAPS3 and recorded death',c.saps3.gt(0).sum(),c.death.notna().sum(),flush=True)
    return c,m,p
if __name__=='__main__':source()
