"""Aggregate, independent clinical checks. Input is local licensed MIMIC-IV v3.1 plus the existing clinical caches. No individual outputs."""
from pathlib import Path
import os,sys,io,contextlib,json
import numpy as np,pandas as pd
os.umask(0o077)
root=Path(__file__).resolve().parent
src=Path(os.environ["VASO_WORK"])
main=src/'vasopressor_core'/'main'
sys.path[:0]=[str(main),str(src/'vasopressor_core'/'proc')]
with contextlib.redirect_stdout(io.StringIO()):
 import course as co
from shared import H, c, load, sec, npz,folder
data=co.src
abbr=Path(os.environ['MIMIC_LOOKUP'])
x=load('features')
x=x.copy()
assert len(x)==3520 and x.index.is_unique
y=load('times').reindex(x.index)
assert y.notna().all().all()
assert np.isclose(y.delta.mean(),7.2049983)
z=co.ivs();z=z[z.itemid.isin(co.pressors)].copy()
ep=co.episodes(z,1800)
al=co.base(ep)
assert len(al)==6035 and co.risk(al).index.equals(x.index)
assert (co.risk(al)['T']==x['T']).all()
can=al[al.endsec==al['T']].copy()
assert len(can)==421 and len(al[al.endsec>al['T']])==5614
early=al[al['R'].le(al['T']+4*H)&(al.endsec>al['T'])]
assert len(early)==1540
al['end']=(al.endsec-al['T'])/3600
al['hospdeath']=al.hospital_expire_flag.eq(1)
al['t4']=al['T']+4*H
al['female']=al.gender.eq('F')
al['duration']=al.span/H
# Pre-cessation CMO requires an explicit code and both clocks; never infer it from a DNR or DNI.
g=npz(abbr,'rhythm_codestatus_full_index_icu')
codes=[r['code'] for r in json.loads((abbr/'AF_categories.json').read_text()) if (r['itemid'] in [223758,228687]) and r['value'].strip().lower()=='comfort measures only']
assert sorted(codes)==[29,36]
g=g[g.patient_id.isin(al.index)&g.itemid.isin([223758,228687])].copy()
g['time']=np.maximum((g.t_hours*H).round(),(g.store_hours*H).round())
for cut in ('T','t4'):
 a=g[g.time.le(g.patient_id.map(al[cut]))]
 al['CMO'+cut]=al.index.isin(a.loc[a.category_code.isin(codes),'patient_id'])
 al['hasStatus'+cut]=al.index.isin(a.patient_id)
assert x.comfort.equals(al.loc[x.index,'CMOt4'])
raw=pd.read_csv(data/'icu/icustays.csv.gz',usecols=['stay_id','first_careunit']).set_index('stay_id').first_careunit
cu=c.loc[al.index].stay_id.map(raw)
assert not cu.isna().any()
al['unit']=cu.str.extract(r'\(([^()]+)\)',expand=False).fillna('Other')
al['cv']=al.unit.eq('CVICU')
# Unit type at entry and service at hour 4 are distinct.
ss=pd.read_csv(data/'hosp/services.csv.gz')
h=c.loc[al.index].reset_index().set_index('hadm_id').pid
ss=ss[ss.hadm_id.isin(h.index)].copy();ss['pid']=ss.hadm_id.map(h)
ss['t']=sec(ss.transfertime)-ss.pid.map(c.start)
for cut in ('T','t4'):
 cc=ss[ss.t.le(ss.pid.map(al[cut]))].sort_values('t').drop_duplicates('pid',keep='last').set_index('pid')
 al['svc'+cut]=cc.curr_service.reindex(al.index)
assert al.loc[x.index,'svct4'].eq('CSURG').equals(x.cardiac)
# Temporal marker dating using MIMIC anchor_year_group only. Do not interpret deidentified years as calendar years.
pat=pd.read_csv(data/'hosp/patients.csv.gz',usecols=['subject_id','anchor_year_group','anchor_year']).set_index('subject_id')
al['anchor']=c.loc[al.index].subject_id.map(pat.anchor_year_group)
al['lagyr']=pd.to_datetime(c.loc[al.index].intime).dt.year-c.loc[al.index].subject_id.map(pat.anchor_year)
# Abx and culture: same rules as models, additionally checked against first stop rather than hour 4.
abx=load('abx');cult=load('cult');labs=load('labs')
for cut in ('T','t4'):
 stop=al[cut]
 def before(df):
  t=df.pid.map(stop)
  return df[df.time.between(t-72*H,t)]
 pair=before(abx).merge(before(cult),on='pid',suffixes=('_ab','_cult'))
 al['pair'+cut]=al.index.isin(pair.loc[(pair.time_ab-pair.time_cult).between(-24*H,72*H),'pid'])
 t=labs.pid.map(stop)
 l=labs[(~labs.invalid)&labs.storetime.ge(labs.charttime)&labs.storetime.le(t)&labs.charttime.between(t-24*H,t)&labs.itemid.isin([50813,52442,53154])&labs.valueuom.eq('mmol/L')&labs.valuenum.between(.1,40)].copy()
 l=l[l.groupby(['pid','charttime']).valuenum.transform('nunique').eq(1)]
 al['lac'+cut]=l.sort_values(['charttime','storetime']).drop_duplicates('pid',keep='last').set_index('pid').valuenum
assert x.infection.equals(al.loc[x.index,'pairt4'])
assert np.allclose(x.lactate,al.loc[x.index,'lact4'],equal_nan=True)
p=al.loc[x.index]
at=x.endsec.gt(x.t24)&~x.R.le(x.t24)
fr=at&x.R.le(x['T']+48*H)
assert at.sum()==2038 and fr.sum()==165
def write(tab,fn):
 tab.to_csv(root/(fn+'.csv'),index=False,float_format='%.8f')
def boot(a,paired=False):
 A=np.column_stack([v.astype(float) for v in a])
 rng=np.random.default_rng(20261213)
 if paired:
  for _ in range(30):rng.integers(0,len(A),(100,len(A)))
 return np.vstack([np.stack([np.bincount(j,minlength=len(A)) for j in rng.integers(0,len(A),(100,len(A)))])@A for _ in range(30)])
def ci(v):
 return np.quantile(v,[.025,.975])
def run():
 flags={'All':pd.Series(True,index=x.index),'CVICU':p.cv,'NonCVICU':~p.cv,'MICU':p.unit.eq('MICU'),'MICU/SICU':p.unit.eq('MICU/SICU'),'SICU':p.unit.eq('SICU'),'TSICU':p.unit.eq('TSICU'),'CCU':p.unit.eq('CCU'),'Other':~p.unit.isin(['MICU','MICU/SICU','SICU','CCU','TSICU','CVICU']),'CSURG':p.svct4.eq('CSURG'),'Other_service':p.svct4.notna()&p.svct4.ne('CSURG'),'Infection':x.infection,'Infection_LacGt2':x.infection&x.lactate.gt(2),'Infection_LacLE2':x.infection&x.lactate.le(2),'Infection_LacMiss':x.infection&x.lactate.isna(),'NoInfectionPair':~x.infection,'Inf_LacGt2_zero':p.pairT&p.lacT.gt(2),'ExcludeCMO_zero':~p.CMOT,'ExcludeCMO_four':~p.CMOt4,'ExcludeInotropes4':~x.inotrope}
 for k in sorted(p.anchor.dropna().unique()):
  flags[k]=p.anchor.eq(k)
 Y=[];keys=[]
 for label,w in flags.items():
  assert w.notna().all()
  if w.sum()<20:continue
  keys.append(label);Y.extend([w,w*y.delta,w&at,w&fr,w&x.restart,w*y.due_restart])
 sims=boot(Y);sims_score=boot(Y,paired=True);A=np.column_stack(Y).sum(axis=0).reshape(-1,6)
 tab=[]
 for j,label in enumerate(keys):
  n,d,na,re,re4,dr=A[j]
  bs=sims[:,6*j:6*j+6];bscore=sims_score[:,6*j:6*j+6]
  def risk(num,den):
   assert bs[:,den].min()>0
   return ci(100*bs[:,num]/bs[:,den])
  tab.append([label,int(n),d/n,*ci(bscore[:,1]/bscore[:,0]),int(na),int(re),100*re/na,*risk(3,2),int(re4),100*re4/n,*risk(4,0),100*dr/d])
 tb=pd.DataFrame(tab,columns='stratum n diff lo hi eligible24 restart48 risk48 lo48 hi48 restart24 risk24 lo24 hi24 hourly_restart_share'.split())
 print(tb.iloc[0,:8])
 assert np.allclose(tb.loc[0,['diff','lo','hi']].to_numpy(float),[7.2049983,6.8678585,7.5455707])
 write(tb,'clinical_subgroups')
 print(tb.iloc[:,:10].round(2).to_string(index=False))
 print('missing services',p.svct4.isna().sum(),'CMO zero,4',p.CMOT.sum(),p.CMOt4.sum(),'status zero,4',p.hasStatusT.sum(),p.hasStatust4.sum(),'anchor lag year 0',p.lagyr.eq(0).sum())
 ag=[]
 for key,rows in [('All',al),('No observation',al.loc[can.index]),('Observed',al.loc[al.end>0]),('Early restart',al.loc[early.index]),('Endpoint by hour 4',al.loc[(al.end>0)&(al.end<=4)&~al.R.le(al.t4)]),('Hour 4 cohort',p)]:
  ag.append(dict(stratum=key,n=len(rows),n_F=rows.female.sum(),age_median=rows.age.median(),age_q1=rows.age.quantile(.25),age_q3=rows.age.quantile(.75),first_dur_median=rows.duration.median(),CVICU=rows.cv.sum(),multi=rows.multi.sum(),died_by_end=rows.stopd.sum(),hosp_death=rows.hospdeath.sum(),CMO_stop=rows.CMOT.sum(),status_stop=rows.hasStatusT.sum(),CSURG=rows.svcT.eq('CSURG').sum(),suspected_infection_pre=rows.pairT.sum()))
 ag=pd.DataFrame(ag);write(ag,'mimic_flow')
 print(ag.to_string(index=False))
 # Baseline contrasts by observed first restart (4,24] hours, including all otherwise eligible with competing events.
 g=pd.DataFrame({'Age':x.age,'Female':x.female,'CVICU':p.cv,'CSURG':x.cardiac,'Surgical/operative marker':x.surgop,'Infection pair':x.infection,'Time to treatment (h)':x.a/H,'First course span (h)':x.span/H,'Multi-agent':x.multi,'Peak NE (mcg/kg/min)':x.nemax,'Last NE (mcg/kg/min)':x.nelast,'Norepinephrine stopped last':x.nelastagent,'Vasopressin':x.index.isin(z.loc[z.itemid.eq(222315)&z.a.lt(z.pid.map(x['T'])),'pid']),'Inotropic support':x.inotrope,'IMV':x.imv,'Mean arterial pressure':x['map'],'Heart rate':x.hr,'Creatinine':x.creat,'Lactate':x.lactate,'Platelets':x.plt,'Treatment limits':x.lim})
 out=[]
 for field in g:
  a=g.loc[x.restart,field].dropna();b=g.loc[~x.restart,field].dropna()
  binary=(g[field].dtype==bool)
  def basic(v):
   return [len(v), int(v.sum()) if binary else np.nan, float(100*v.mean()) if binary else np.nan,*([np.nan]*3 if binary else v.quantile([.25,.5,.75]).tolist())]
  den=(((a.mean()*(1-a.mean())+b.mean()*(1-b.mean())) if binary else (a.var()+b.var()))/2)**.5
  out.append([field,*basic(a),*basic(b),(a.mean()-b.mean())/den if den>0 else np.nan])
 write(pd.DataFrame(out,columns=['field']+[k+'_'+j for k in ('restart','norestart') for j in ('valid','num','pct','q1','median','q3')]+['smd']),'baseline')
if __name__=='__main__':run()
