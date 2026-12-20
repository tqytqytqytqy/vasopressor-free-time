"""Screen linked MIMIC-IV eMAR records and pharmacy orders. Keep all source rows in memory only."""
import os,sys,contextlib,io,gzip
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd,numpy as np
import time
os.umask(0o077);sys.dont_write_bytecode=True
work=Path(os.environ['VASO_WORK'])
sys.path.insert(0,str(work/'vasopressor_core/main'))
with contextlib.redirect_stdout(io.StringIO()):
 import shared as sh
 import link
H=3600
out=Path(__file__).resolve().parent
x=sh.load('features')
c=sh.c.loc[x.index]
assert len(c)==3520 and c.hadm_id.is_unique and c.subject_id.is_unique
x['death']=x.endsec.eq(x.dsec)
x['unclass']=x.dsec.gt(x.dcsec)&x.endsec.eq(x.dcsec)
x['at24off']=x.endsec.gt(x['T']+24*H)&~x.R.le(x['T']+24*H)
x['full']=x.at24off&~x.R.le(x['T']+48*H)&x.endsec.le(x['T']+48*H)&~x.death&~x.unclass
x['audited']=x.full&x.endsec.lt(x.dcsec)&x.endsec.lt(x['T']+48*H)
a=c[x.audited].copy()
a['tzero']=a.start+x.loc[a.index,'T'];a['begin']=a.end
a['close']=np.minimum(a.tzero+48*H,a.discharge)
assert x.at24off.sum()==2038 and x.full.sum()==698 and len(a)==676 and (a.close>a.begin).all()
z=link.s[link.s.hadm_id.isin(a.hadm_id)&~link.s.stay_id.isin(a.stay_id)].copy()
h=a.reset_index().set_index('hadm_id').pid
z['pid']=z.hadm_id.map(h)
k=z[(z.start>=z.pid.map(a.begin))&(z.start<z.pid.map(a.close))&z.end.gt(z.start)].copy()
assert k.subject_id.eq(k.pid.map(a.subject_id)).all()
assert not len(z[(z.start<z.pid.map(a.begin))&(z.end>z.pid.map(a.begin))])
u={str(n).encode() for n in a.subject_id}
# Restrict to index hospitalisation, retaining all eMAR details for chosen patients until joined.
fields={'emar':['subject_id','hadm_id','emar_id','emar_seq','pharmacy_id','charttime','medication','event_txt','storetime'],
'emar_detail':['subject_id','emar_id','emar_seq','administration_type','pharmacy_id','complete_dose_not_given','dose_given','dose_given_unit','product_description','infusion_rate','infusion_rate_unit','route','infusion_complete','new_iv_bag_hung'],
'prescriptions':['subject_id','hadm_id','pharmacy_id','drug','starttime','stoptime','route','drug_type','dose_unit_rx'],
'pharmacy':['subject_id','hadm_id','pharmacy_id','starttime','stoptime','medication','status','route','infusion_type'],
'transfers':['subject_id','hadm_id','careunit','intime','outtime']}
def read(stem):
 f=link.src/f'hosp/{stem}.csv.gz'
 data=io.BytesIO()
 n=0
 with gzip.open(f,'rb') as s:
  header=s.readline()
  assert header.startswith(b'subject_id,')
  data.write(header)
  for line in s:
   if line.count(b'"')%2:
    n+=1
    while line.count(b'"')%2:
     more=s.readline()
     assert more
     line+=more
   if line[:8] in u and line[8:9]==b',':data.write(line)
 data.seek(0)
 b=pd.read_csv(data,usecols=fields[stem],low_memory=False)
 assert b.subject_id.isin(a.subject_id).all()
 if 'hadm_id' in b:
  b=b[b.hadm_id.isin(h.index)].copy()
  b['pid']=b.hadm_id.map(h)
  assert (b.pid.map(a.subject_id)==b.subject_id).all()
 for m in ['intime','outtime','charttime','storetime','starttime','stoptime']:
  if m in b:b[m]=link.sec(b[m])
 return b
if __name__=='__main__':
 import multiprocessing
 with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool:
  source=dict(zip(fields,pool.map(read,fields)))
 print('Loaded linked source rows into local memory',flush=True)

"""Uses in-memory source tables from the preceding block. No row data are written."""
import re
er=source['emar'];de=source['emar_detail'];ph=source['pharmacy'];pr=source['prescriptions'];tr=source['transfers']
assert not er.emar_id.duplicated().any()
vv=de[de.emar_id.isin(er.emar_id)].copy()
assert (vv.emar_id.map(er.set_index('emar_id').subject_id)==vv.subject_id).all()
assert (vv.emar_id.map(er.set_index('emar_id').emar_seq)==vv.emar_seq).all()
# Time windows are open left at the 24-h assessment. Unit stays are [start, end).
sub=[]
for j in a.index:
 left=a.at[j,'begin'];right=a.at[j,'close']
 for i in k[k.pid==j].sort_values('start').itertuples():
  if i.start>left:sub.append([j,left,i.start])
  left=max(left,i.end)
 if right>left:sub.append([j,left,right])
w=pd.DataFrame(sub,columns=['pid','lo','hi'])
assert (w.hi>w.lo).all()
a['wardhours']=(w.hi-w.lo).groupby(w.pid).sum().reindex(a.index,fill_value=0)/H
def select_window(z,t,stop=None,frame=w):
 f=z.reset_index(drop=True).reset_index().merge(frame,on='pid')
 if not stop:m=(f[t]>=f.lo)&(f[t]<f.hi)
 else:m=(f[t]<f.hi)&(f[stop]>f.lo)&(f[stop]>f[t])
 return z.iloc[f.loc[m,'index'].unique()].copy()
ec=select_window(er,'charttime')
ec2=select_window(er,'charttime',frame=a.assign(lo=a.start+x.loc[a.index,'a'],hi=a.tzero)[['lo','hi']])
pc=select_window(ph,'starttime','stoptime')
rc=select_window(pr,'starttime','stoptime')
names={'ne':r'nor\s*epi(?:nephrin(?:e)?)?|noradrenaline|levophed|arterenol',
'epi':r'(?<!nor)(?<!nor )epinephrin(?:e)?|(?<!nor)adrenaline|epipen|adrenalin\b',
'da':r'\bdopamine|intropin',
'pe':r'\bphenylephr|neo-?synephrine|neosynephrine|vazculep|biorphen',
'vp':r'\bvasopressin|vasostrict|pitressin',
'ag':r'angiotensin\s*(?:II|2)|giapreza',
'mi':r'\bmidodrine|proamatine|orvaten'}
def label(s):
 return pd.Series(np.select([s.str.contains(v,case=False,na=False) for v in names.values()],list(names),default='none'),index=s.index)
mp=ph.dropna(subset='pharmacy_id').drop_duplicates('pharmacy_id').set_index('pharmacy_id')
def feature(z):
 f=z.copy()
 f['drug']=label(z.medication)
 for field,s in [('description',vv.product_description),('order',vv.pharmacy_id.map(mp.medication))]:
  g=vv[['emar_id']].copy()
  g['agent']=label(s)
  m=g[g.agent!='none'].drop_duplicates('emar_id').set_index('emar_id').agent
  f[field]=f.emar_id.map(m)
  f['drug']=f.drug.mask(f.drug.eq('none')&f[field].notna(),f[field])
 f['rx']=label(f.pharmacy_id.map(mp.medication))
 f['drug']=f.drug.mask(f.drug.eq('none'),f.rx)
 return f
adc=feature(er)
ec=adc.loc[ec.index];ec2=adc.loc[ec2.index]

"""Aggregate counts of electronic medication administration records (eMAR), distinguishing orders from administrations."""
assert label(pd.Series(['NaCl','Midodrine','Phenylephrine','norepinephrine','epinephrine','ACE inhibitor'])).tolist()==['none','mi','pe','ne','epi','none']
# Account for an event exactly at 48 h unless a later unit starts at that time.
assert not (z.start==z.pid.map(a.tzero)+48*H).any()
assert not (a.discharge==a.tzero+48*H).any()
w2=w.copy()
w2.loc[(w2.hi==w2.pid.map(a.tzero)+48*H),'hi']+=1
ec=select_window(adc,'charttime',frame=w2)
assert len(ec) and (ec.charttime>ec.pid.map(a.tzero)+24*H).all()
def careunits():
 uc=ec[['pid','charttime']].reset_index().merge(tr[['pid','intime','outtime','careunit']],on='pid')
 uc=uc[(uc.charttime>=uc.intime)&(uc.charttime<uc.outtime)]
 return uc
uc=careunits()
# Secondary linkage to active transfer records: exclude ICU, PACU, discharge lounge, ED observation and missing unit.
sel=uc.careunit.notna()&~uc.careunit.str.contains('Intensive Care|ICU|Emergency|PACU|Lounge',na=False,case=False)
reg=ec.loc[uc.loc[sel,'index'].unique()]
icu=uc[uc.careunit.str.contains('ICU|Intensive Care',case=False,na=False)]
target=list(names)[:-1]
def posrec(y):
 f=y.event_txt.fillna('')
 return f.str.contains(r'(?:^|Delayed )(?:Started|Confirmed|Restarted|Administered)',regex=True,na=False)
def count_later(y):
 v=y[y.drug.isin(target)]
 m=y[y.drug.eq('mi')&y.event_txt.eq('Administered')&y.pharmacy_id.map(mp.route).eq('PO')]
 det=vv[vv.emar_id.isin(v.emar_id)]
 return dict(any_emar=y.pid.nunique(),n_emar_events=len(y),any_administered=y.loc[y.event_txt.eq('Administered'),'pid'].nunique(),any_target=v.pid.nunique(),target_events=len(v),target_positive=v.loc[posrec(v),'pid'].nunique(),target_with_recorded_rate=det.loc[det.infusion_rate.notna(),'subject_id'].nunique(),only_stopped=v[v.event_txt.eq('Stopped')].pid.nunique(),not_started=v[v.event_txt.eq('Not Started')].pid.nunique(),midodrine_po_given=m.pid.nunique(),midodrine_po_events=len(m))
later=ec[ec.drug.isin(target)]
assert (later.drug.eq('ne').all() and later.event_txt.isin(['Stopped','Not Started']).all())
assert vv.loc[vv.emar_id.isin(later.emar_id),['dose_given','infusion_rate']].notna().sum().sum()==0
assert len(later)==later.pid.nunique()
assert mp.index.is_unique
ht=mp.loc[mp.index.intersection(ec.pharmacy_id.dropna().unique())]
assert ec.loc[ec.pharmacy_id.isin(ht.index),'pharmacy_id'].map(ht.pid).equals(ec.loc[ec.pharmacy_id.isin(ht.index),'pid'].astype(float)) or np.all(ec.loc[ec.pharmacy_id.isin(ht.index),'pharmacy_id'].map(ht.pid).values==ec.loc[ec.pharmacy_id.isin(ht.index),'pid'].values)
cols=[]
for key,yy in [('all_non_icu_stay_time',ec),('documented_ward_transfer',reg)]:
 cols.append(dict(scope=key,n=676,**count_later(yy)))
gross=pd.DataFrame(cols)
# Overlapping prescriptions are not administrations. Do not treat initial ICU orders that span transfer as renewed support.
def ivorders(y,k,frame):
 d=y.copy();d['agent']=label(d[k]);ok=d.route.eq('IV DRIP')&d.agent.isin(target)
 ov=select_window(d[ok],'starttime','stoptime',frame)
 new=select_window(d[ok],'starttime',frame=frame)
 return ov,new
rec={}
for n,(v,s) in {'pharmacy':(ph,'medication'),'prescriptions':(pr,'drug')}.items():
 ov,new=ivorders(v,s,w2)
 rec[n+'_overlap']=ov.pid.nunique()
 rec[n+'_starts']=new.pid.nunique()
 rec[n+'_starts_with_emar']=new[new.pid.isin(ec.pid)].pid.nunique()
 rec[n+'_starts_with_registered_administration']=new[new.pid.isin(later.loc[posrec(later),'pid'])].pid.nunique()
# Evidence of documentation in this admission and positive control in the known norepinephrine-containing index course.
ctrl=ec2[ec2.drug.eq('ne')&ec2.event_txt.isin(['Started','Confirmed','Restarted'])]
rec.update(admission_emar=er.pid.nunique(),positive_control_index_any=ec2.pid.nunique(),positive_control_ne_active=ctrl.pid.nunique(),positive_control_and_postcoverage=ctrl[ctrl.pid.isin(ec.pid)].pid.nunique(),patients_with_later_icu=k.pid.nunique(),patients_with_non_icu_interval=w.pid.nunique(),nonicu_median_hours=a.wardhours.median(),nonicu_p25=a.wardhours.quantile(.25),nonicu_p75=a.wardhours.quantile(.75),patients_with_icu_label_outside_stay=icu.pid.nunique())
# Count any known transfer interval for restricted subset.
tc=select_window(tr,'intime','outtime',w2)
tc=tc[tc.careunit.notna()&~tc.careunit.str.contains('Intensive Care|ICU|Emergency|PACU|Lounge',na=False,case=False)]
rec['patients_with_known_ward_time']=tc.pid.nunique()
def fcoverage(m):
 return dict(n=int(m.sum()),during_admission=int(a[m].index.isin(er.pid).sum()),during_interval=int(a[m].index.isin(ec.pid).sum()),median_hours=a[m].wardhours.median(),any_hospital_order=int(a[m].index.isin(ph.pid).sum()))
by=[dict(group='all',**fcoverage(a.wardhours>0)),dict(group='at_least_6h',**fcoverage(a.wardhours>=6)),dict(group='at_least_12h',**fcoverage(a.wardhours>=12))]
for fname,tab in [('ward',gross),('orders',pd.DataFrame([rec])),('coverage',pd.DataFrame(by))]:
 tab.to_csv(out/(fname+'.csv'),index=False,float_format='%.5f')
 print(tab.to_string(index=False))
