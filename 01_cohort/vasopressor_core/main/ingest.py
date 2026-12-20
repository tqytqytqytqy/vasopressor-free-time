from shared import *
from concurrent.futures import ThreadPoolExecutor
pressors=[221906,221289,221662,221749,222315,229617,229630,229631,229632,229709,229764]
ino=[221653,221986]
blood=[225168,225170]
def extract():
 iv=collect('icu/inputevents',pressors+ino+blood,['subject_id','stay_id','itemid','starttime','endtime','storetime','amount','rate','rateuom','ordercategorydescription','statusdescription','patientweight'])
 save(iv,'iv')
 ids=iv.loc[iv.itemid.eq(221906),'pid'].unique()
 print('NE candidates',len(ids),flush=True)
 def vital():
    d=collect('icu/chartevents',[220052,220181,225312,220045,223758],['subject_id','stay_id','itemid','charttime','storetime','valuenum','valueuom','warning'],ids)
    for k in ['valuenum','warning']:d[k]=pd.to_numeric(d[k],errors='coerce')
    save(d,'vital');print('vital',len(d),flush=True)
 def labs():
    d=collect('hosp/labevents',[50813,52442,53154,50912,52546,51265,53189,50885,53089],['subject_id','hadm_id','itemid','charttime','storetime','valuenum','valueuom','comments'],ids)
    d['invalid']=d.comments.str.contains('hemol|haemol|clott|contamin|erroneous|disregard|invalid',case=False,na=False)
    d['valuenum']=pd.to_numeric(d.valuenum,errors='coerce')
    d=d.drop(columns='comments')
    save(d,'labs');print('labs',len(d),flush=True)
 def urine():
    d=collect('icu/outputevents',[226557,226558,226559,226560,226561,226564,226565,226567,226584,226566,227488,227489],['subject_id','stay_id','itemid','charttime','storetime','value','valueuom'],ids)
    save(d,'u');print('urine',len(d),flush=True)
 def micro():
    m=c.loc[ids].reset_index().set_index('hadm_id').pid
    v=pd.read_csv(src/'hosp/microbiologyevents.csv.gz',usecols=['hadm_id','micro_specimen_id','charttime','spec_type_desc'],low_memory=False)
    v=v[v.hadm_id.isin(m.index)&v.charttime.notna()&v.spec_type_desc.str.contains('BLOOD CULTURE|URINE|SPUTUM|BRONCHO|TRACHEAL|PLEURAL|PERITONEAL',case=False,na=False)].drop_duplicates('micro_specimen_id').copy()
    v['pid']=v.hadm_id.map(m);v['time']=sec(v.charttime)-v.pid.map(c.start)
    save(v[['pid','time']],'cult');print('culture',len(v),flush=True)
 def abx():
    m=c.loc[ids].reset_index().set_index('hadm_id').pid
    res=[]
    for x in pd.read_csv(src/'hosp/prescriptions.csv.gz',usecols=['hadm_id','starttime','drug_type','drug','route'],chunksize=300000,low_memory=False):
        x=x[x.hadm_id.isin(m.index)&x.drug_type.eq('MAIN')&x.route.isin(['IV','IV DRIP','IV BOLUS','IVPB'])].copy()
        x=x[x.drug.str.contains('vancomycin|meropenem|cefepime|piperacillin|ceftazidime|ceftriaxone|ciprofloxacin|levofloxacin|ampicillin|oxacillin|nafcillin|imipenem|ertapenem|aztreonam|tobramycin|daptomycin|linezolid|azithromycin|metronidazole|gentamicin|amikacin|clindamycin|ceftaroline|ceftolozane|cefiderocol|ceftazidime|colistin|tigecycline',case=False,na=False)].copy()
        x['pid']=x.hadm_id.map(m);x['time']=sec(x.starttime)-x.pid.map(c.start)
        res.append(x[['pid','time']])
    d=pd.concat(res,ignore_index=True);save(d,'abx');print('antibiotic orders',len(d),flush=True)
 with ThreadPoolExecutor(5) as pool:
    tasks=[pool.submit(f) for f in [vital,labs,urine,micro,abx]]
    for f in tasks:f.result()
if __name__=='__main__':extract()
