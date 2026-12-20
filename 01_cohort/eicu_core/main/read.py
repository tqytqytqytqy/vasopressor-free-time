from pathlib import Path
import hashlib,os,sys,json
import pandas as pd, numpy as np
os.umask(0o077)
b=Path(__file__).resolve().parent
e=Path(os.environ['EICU_DIR'])
priv=b/'private';out=b/'agg'
def file(name):
 f=e/(name+'.csv.gz')
 ref={q[1]:q[0] for q in [line.split() for line in (e/'SHA256SUMS.txt').read_text().splitlines() if len(line.split())==2]}
 with f.open('rb') as s:sha=hashlib.file_digest(s,'sha256').hexdigest()
 assert ref[f.name]==sha
 return f,sha
def parse():
 pf,ps=file('patient');df,ds=file('infusionDrug')
 p=pd.read_csv(pf,usecols=['patientunitstayid','patienthealthsystemstayid','hospitalid','gender','age','hospitaladmitoffset','hospitaldischargeoffset','hospitaldischargestatus','hospitaldischargeyear','unitdischargeoffset','unitdischargestatus','unitvisitnumber','uniquepid','unittype','unitadmitsource','unitstaytype','admissionweight'],low_memory=False)
 d=pd.read_csv(df,usecols=['patientunitstayid','infusionoffset','drugname','drugrate','infusionrate'],dtype={'drugrate':str,'infusionrate':str},low_memory=False)
 print('raw',p.shape,d.shape,p.hospitalid.nunique(),p.uniquepid.nunique(),d.patientunitstayid.nunique())
 assert p.patientunitstayid.is_unique and d.patientunitstayid.isin(p.patientunitstayid).all()
 (out/'source.json').write_text(json.dumps(dict(patient=ps,infusionDrug=ds,unit_rows=len(p),infusion_rows=len(d),patient_n=p.uniquepid.nunique(),hospital_n=p.hospitalid.nunique(),units_with_infusion=d.patientunitstayid.nunique()),indent=2))
 p.to_pickle(priv/'p.dat')
 d[['patientunitstayid','infusionoffset']].drop_duplicates().to_pickle(priv/'any.dat')
 n=d.drugname.fillna('').str.lower()
 u=d[n.str.contains('pineph|epinep|norepi|levop|adren|epin|norad|ephrin|dopami|dopa |introp|phenyl|neo.syn|neosy|vasop|pitress|vasost|angiotensin|giaprez|^vaso|^neo |^levo |^epi |^ne |norep|epine|dopmin',regex=True)].copy()
 u.to_pickle(priv/'drug.dat')
 for col in ['drugrate','infusionrate']:
    v=pd.to_numeric(u[col],errors='coerce')
    u[col+'v']=np.select([v.gt(0),v.eq(0),u[col].isna()],['pos','zero','na'],default='other')
    print(col,u[col+'v'].value_counts().to_dict())
 print(u.groupby(['drugratev','infusionratev']).size().to_dict())
 print(u.groupby('drugname').size().sort_values(ascending=False).to_string()[:3400])
 print('age unknown',pd.to_numeric(p.age.str.replace('> 89','90'),errors='coerce').isna().sum(),p.unitdischargestatus.value_counts(dropna=False).to_dict(),p.hospitaldischargestatus.value_counts(dropna=False).to_dict())
 print('visits',p.unitvisitnumber.value_counts().head(5).to_dict())
 print('has data',p[p.patientunitstayid.isin(u.patientunitstayid)].hospitalid.nunique())
if __name__=='__main__':parse()
