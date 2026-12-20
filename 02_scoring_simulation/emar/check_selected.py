"""Separate implementation of raw MIMIC-IV scoring and model checks.
No subject-level output is retained. This is a check by code, not independent human replication."""
from pathlib import Path
import os,sys,contextlib,io,gzip
import numpy as np,pandas as pd
os.umask(0o077);sys.dont_write_bytecode=True
work=Path(os.environ['VASO_WORK'])
out=Path(__file__).resolve().parent
sys.path.insert(0,str(work/'mimic_link'))
# Use study path registration, not the previously constructed cohort or scores.
with contextlib.redirect_stdout(io.StringIO()):import link
root=link.src
def scan(m,cols):
 d=pd.read_csv(root/(m+'.csv.gz'),usecols=cols.split())
 return d
ad=scan('hosp/admissions','subject_id hadm_id admittime dischtime deathtime hospital_expire_flag')
pt=scan('hosp/patients','subject_id gender anchor_year anchor_age')
ic=scan('icu/icustays','subject_id hadm_id stay_id intime outtime')
st=ic.merge(ad,on=['subject_id','hadm_id'],validate='m:1').merge(pt,on='subject_id',validate='m:1')
def secs(col):
 t=pd.to_datetime(col,errors='coerce')
 return (t-pd.Timestamp('2000-01-01')).dt.total_seconds().round()
st['age']=pd.to_datetime(st.intime).dt.year+st.anchor_age-st.anchor_year
st['admage']=pd.to_datetime(st.admittime).dt.year+st.anchor_age-st.anchor_year
for field in 'intime outtime admittime dischtime deathtime'.split():st[field]=secs(st[field])
eligible=st[(st.age>=18)&(st.admage>=18)&(st.intime<st.outtime)&(st.admittime<st.dischtime)]
allfirst=eligible.sort_values(['subject_id','intime','stay_id']).drop_duplicates('subject_id').reset_index(drop=True)
allfirst['pid']=np.arange(1,len(allfirst)+1)
first=allfirst[(allfirst.age>=25)&(allfirst.admage>=25)&(allfirst.dischtime>allfirst.intime)&~(allfirst.deathtime<allfirst.intime)].set_index('pid')
assert len(first)==63754
st=st[st.hadm_id.isin(first.hadm_id)].copy().set_index('stay_id')
st['end']=st[['outtime','dischtime','deathtime']].min(axis=1)
first['end']=first.stay_id.map(st.end)
factor={221906:('ne',1.),221289:('ep',1.),229617:('ep',1.),221749:('pe',.1),229630:('pe',.1),229631:('pe',.1),229632:('pe',.1),221662:('da',.01),222315:('vp',2.5),229709:('ag',10.),229764:('ag',10.)}
status=['FinishedRunning','Stopped','ChangeDose/Rate','Paused']
def raw():
 blocks=[]
 cols='stay_id itemid starttime endtime rate amount rateuom statusdescription ordercategorydescription'.split()
 for t in pd.read_csv(root/'icu/inputevents.csv.gz',usecols=cols,chunksize=350000,low_memory=False):
  d=t.loc[t.stay_id.isin(st.index)&t.itemid.isin(factor)&t.rate.gt(0)&t.amount.gt(0)&t.statusdescription.isin(status)&t.ordercategorydescription.eq('Continuous Med')].copy()
  if len(d)==0:continue
  d['s']=secs(d.starttime)
  d['e']=np.minimum(secs(d.endtime),d.stay_id.map(st.end))
  d=d[(d.e>d.s)&(d.e>d.stay_id.map(st.intime))]
  blocks.append(d[['stay_id','itemid','s','e','rate','rateuom']])
 return pd.concat(blocks,ignore_index=True).sort_values(['stay_id','s','e'])
iv=raw()
print('Medication source read',flush=True)
"""Separate course reconstruction from source ICU inputs (read-only)."""
from collections import defaultdict
H=3600
stays=defaultdict(list)
for stay,s,e,drug,rate,unit in iv[['stay_id','s','e','itemid','rate','rateuom']].itertuples(index=False,name=None):
 name,scale=factor[drug]
 if name=='vp':
  assert unit in ('units/hour','units/min');scale=scale/(60 if unit=='units/hour' else 1)
 elif name=='ag' and unit=='ng/kg/min':scale=scale/1000
 else:assert unit=='mcg/kg/min'
 stays[stay].append((int(s),int(e),name,rate*scale))
def collapse(rows):
 episodes=[]
 for left,right,med,rate in rows:
  assert right>left
  if not episodes or left>episodes[-1][1]+1800:episodes.append([left,right,{med}])
  else:
   episodes[-1][1]=max(right,episodes[-1][1])
   episodes[-1][2].add(med)
 return episodes
def get_score(t0,limit,post):
 left=t0
 accum=0
 for start,stop,_ in collapse(post):
  if start>=limit:break
  if 4*H<=start-left<24*H:accum+=start-left
  left=stop
 if 4*H<=limit-left<24*H:accum+=limit-left
 return accum/H
def dose_met(rows,start,stop,threshold):
 # Piecewise event sweep, timestamp ties included once. Gaps and subthreshold doses reset the clock.
 events=defaultdict(list)
 for a,b,dose,v in rows:
  if a<start or a>=stop:continue
  events[a].append((dose,v,True))
  events[min(b,stop)].append((dose,v,False))
 active=defaultdict(list);duration=0;last=start
 for t in sorted(events):
  rate_sum=sum(max(ls) if ls else 0 for ls in active.values())
  if rate_sum>=threshold:
   duration+=t-last
   if duration>=H:return True
  else:duration=0
  for dose,v,add in events[t]:
   if add:active[dose].append(v)
   else:active[dose].remove(v)
  last=t
 return False
other=defaultdict(list)
for stid,hadm_id,start in st[['hadm_id','intime']].itertuples():other[hadm_id].append((stid,start))
records=[]
for r in first.itertuples():
 rows=stays.get(r.stay_id,[])
 if not rows:continue
 epi=collapse(rows)
 started,t0,drugs=epi[0]
 if not (r.intime<=started<r.intime+72*H and t0-started>=6*H and 'ne' in drugs):continue
 restart=epi[1][0] if len(epi)>1 else np.inf
 if min(r.end,restart)<=t0+4*H:continue
 r24=t0+24*H;r48=t0+48*H
 ar=min(r.end,restart)>r24
 rs=ar and restart<=r48
 d05=rs and dose_met(rows,restart,min(r48,epi[1][1]),.05)
 d10=rs and dose_met(rows,restart,min(r48,epi[1][1]),.10)
 six=False
 if rs:
  prev=restart;actual=0
  for a,b,_,_ in rows:
   if a<restart or a>=min(r48,epi[1][1]):continue
   actual+=max(0,min(r48,b)-max(prev,a))
   prev=max(prev,b)
  six=actual>=6*H
 later=[row for sid,start in other[r.hadm_id] if sid!=r.stay_id and r.end<=start<=r48 for row in stays.get(sid,[]) if start<=row[0]<=r48]
 d=r.deathtime if r.hospital_expire_flag else np.inf
 death_here=r.end==r.deathtime
 unknown=r.end==r.dischtime and r.deathtime>r.dischtime
 if death_here:d=r.end
 if unknown or death_here:later=[]
 def vals(days):
  edge=t0+days*24*H
  limit=min(edge,r.end)
  post=[row for row in rows if row[0]>t0]
  baseline=get_score(t0,limit,post)
  later_all=[] if unknown or death_here else [row for sid,start in other[r.hadm_id] if sid!=r.stay_id and r.end<=start<edge for row in stays.get(sid,[]) if start<=row[0]<edge]
  linked=0 if d<=edge else get_score(t0,limit if unknown or death_here else edge,sorted(post+later_all))
  return baseline,linked
 ud,ld=vals(7);ud28,ld28=vals(28)
 state=1 if restart>r24 else 3 if any(a<=r24<b for a,b,_,_ in rows) else 4 if any(a<=r24 and b>r24-4*H for a,b,_,_ in rows) else 2
 records.append(dict(pid=r.Index,T=t0-r.intime,duration=(t0-started)/H,multi=len(drugs)>1,
 observed=ud,linked=ld,linked28=ld28,eligible=ar,rs=rs,d05=d05,d10=d10,six=six,tier_b=d10 or six,
 rs_plus=rs or (ar and bool(later)),state=state,alive24=r.end>r24,y=r24<d<=r24+168*H))
chk=pd.DataFrame(records).set_index('pid')
print(chk[['observed','linked','linked28']].mean().to_dict())
print('aggregate N',len(chk),chk[['eligible','rs','d05','d10','six','tier_b','rs_plus','alive24']].sum().to_dict())
assert len(chk)==3520 and chk.eligible.sum()==2038
assert np.allclose([chk.observed.mean(),chk.linked.mean()],[7.20499834,3.69295960],atol=1e-8,rtol=0)
assert chk.rs.sum()==165 and chk.d05.sum()==109 and chk.rs_plus.sum()==168 and chk.d10.sum()==56 and chk.six.sum()==88
assert chk.alive24.sum()==2827
z=pd.read_pickle(work/'vasopressor_core/main/private/features.bin')
assert chk.index.equals(z.index) and chk['T'].eq(z['T']).all()
assert chk.multi.eq(z.multi).all() and np.allclose(chk.duration,z.dur)
trunc=chk[chk.alive24]
assert trunc.y.eq(z.loc[trunc.index,'death7']).all()
print('risk counts',trunc.groupby('state').y.agg(['size','sum']).to_dict())

"""Separate IRLS refit using the study's frozen clinical covariates and freshly derived statuses."""
f=z.loc[trunc.index]
n=len(f)
def imp(k):return f[k].fillna(f[k].median()).to_numpy()
def dose(k):return np.log2(f[k].clip(upper=f[k].quantile(.99)))
mat=np.column_stack([np.ones(n),trunc.state.eq(2),trunc.state.eq(3),trunc.state.eq(4),first.loc[trunc.index,'age']/10,first.loc[trunc.index,'gender'].eq('F'),np.log2(trunc.duration),trunc.multi,dose('nemax'),dose('nelast'),f.nelastagent,f.surgop,f.infection,f.imv,imp('hr')/10,imp('map')/10,np.log2(imp('creat')),np.log2(imp('lactate')),f.lactate.isna(),np.log2(imp('plt')),f.priorK,f.burden,f.lim,f.prevadm]).astype(float)
assert np.isfinite(mat).all() and np.linalg.matrix_rank(mat)==mat.shape[1]
yy=trunc.y.to_numpy(dtype=int)
def logit(x):return np.exp(-np.logaddexp(0,-x))
coef=np.zeros(mat.shape[1]);coef[0]=np.log(np.mean(yy)/(1-np.mean(yy)))
for j in range(80):
 p=logit(mat@coef)
 fisher=mat.T@(mat*(p*(1-p))[:,None])
 step=np.linalg.solve(fisher,mat.T@(yy-p))
 coef+=step
 if np.abs(step).max()<1e-11:break
assert j<79 and np.max(np.abs(mat.T@(yy-logit(mat@coef))))<1e-8
def std(state):
 org=mat.copy();org[:,1:4]=0;org[:,state-1]=1
 return logit(org@coef)
rd=100*(std(3)-std(2))
re=trunc.state.isin([2,3]).to_numpy()
assert np.isclose(rd.mean(),8.36,atol=.005) and np.isclose(rd[re].mean(),9.01,atol=.005)
rows=[]
for opt in ['observed','linked','linked28']:
 rows.append([opt+'_hours',len(chk),int((chk[opt]>0).sum()),chk[opt].mean()])
for opt in ['rs','d05','d10','six','tier_b','rs_plus']:
 p=int(chk[opt].sum());q=int(chk.eligible.sum())
 rows.append([opt+'_percent',q,p,100*p/q])
rows.extend([['rd_all_pp',n,int(yy.sum()),rd.mean()],['rd_pair_pp',int(re.sum()),int(yy[re].sum()),rd[re].mean()]])
tab=pd.DataFrame(rows,columns=['measure','denominator','affected_or_events','estimate'])
tab.to_csv(out/'verification.csv',index=False,float_format='%.9f')
print(tab.to_string(index=False))
