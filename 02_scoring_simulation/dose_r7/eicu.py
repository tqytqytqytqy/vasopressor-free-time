"""eICU documentation audit. Reproduce original chart semantics. Do not infer unrecorded doses."""
from pathlib import Path
import numpy as np,pandas as pd,os,sys,io,contextlib
from rates import save,summary
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(os.environ['VASO_WORK'])/'eicu_core'/'main'))
import core
b=pd.read_pickle(core.priv/'base.dat')
x=b[b.anchored].copy()
assert len(x)==2490 and x.multi.sum()==656 and x.off.eq(x['T']).all()
d=pd.read_pickle(core.priv/'drug.dat')
d=d[d.patientunitstayid.isin(x.index)].copy()
d=d[d.infusionoffset.between(d.patientunitstayid.map(x.a),d.patientunitstayid.map(x.off))].copy()
n=d.drugname.fillna('').str.lower().str.strip()
match=n.str.extract(r'^(norepinephrine|levophed|vasopressin|epinephrine|dopamine|phenylephrine|neo[- ]?synephrine)(?:$| |\()',expand=False)
d['drug']=match.replace({'levophed':'norepinephrine','neo-synephrine':'phenylephrine','neo synephrine':'phenylephrine','neosynephrine':'phenylephrine'})
d['unit']=n.str.extract(r'\((ml/hr|mcg/min|mcg/kg/min|units/min|units/hr|mcg/hr|mcg/kg/hr)\)$',expand=False)
d=d[d.drug.notna()&~n.str.contains('volume|infused')].copy()
r=pd.to_numeric(d.drugrate,errors='coerce')
s=pd.to_numeric(d.infusionrate,errors='coerce')
plus=(r.gt(0)&(s.gt(0)|s.isna()))|(s.gt(0)&r.isna())
zero=(r.eq(0)&(s.eq(0)|s.isna()))|(s.eq(0)&r.isna())
d['pos']=plus;d['zero']=zero
d['r']=r
d=d.rename(columns={'patientunitstayid':'id','infusionoffset':'t'})
k=['id','t','drug']
v=d[plus|zero].groupby(k,sort=True)[['pos','zero']].max().reset_index()
conflict=v.pos&v.zero
coincident=set(v.loc[conflict,'id'])
v=v[~conflict].copy()
z=d[plus|zero].merge(v[k],on=k,how='inner')
w=pd.to_numeric(z.id.map(x.admissionweight),errors='coerce')
mass=z.drug.ne('vasopressin')
unit=z.unit.fillna('')
u=np.select([mass&unit.eq('mcg/kg/min'),mass&unit.eq('mcg/kg/hr'),mass&unit.eq('mcg/min')&w.between(20,400),mass&unit.eq('mcg/hr')&w.between(20,400),~mass&unit.eq('units/min'),~mass&unit.eq('units/hr')],[1,1/60,1/w,1/(60*w),1,1/60],default=np.nan)
z['eq']=(z.r*u*z.drug.map({'norepinephrine':1,'epinephrine':1,'phenylephrine':.1,'dopamine':.01,'vasopressin':2.5})).where(z.pos,0)
p=z[z.pos]
assert p.id.nunique()==2490
assert p.groupby('id').t.max().eq(x['last'].sort_index()).all()
assert p.groupby('id').t.min().eq(x.a.sort_index()).all()
c=z.groupby(k)['eq'].agg(['size','count','nunique','first']).reset_index()
bad=c[(c['size']!=c['count'])|(c['nunique']>1)]
keep=x.index.difference(bad.id)
# Require no discarded ambiguous chart entries during the first course,
# for records on all named pressors as above.
ambig=set(d.loc[~plus&~zero,'id'])|coincident
keep=keep.difference(pd.Index(list(ambig)))
from collections import Counter
problems=Counter()
results=[]
for pid,y in c[c.id.isin(keep)].groupby('id'):
 active=set()
 values=[]
 complete=True
 last_t=None
 for t,at in y.groupby('t',sort=True):
  drugs=set(at.drug)
  positives=set(at.loc[at['first'].gt(0),'drug'])
  active=active.difference(drugs)|positives
  if active-positives:
   # At a chart time, one previously active drug was not recharted.
   complete=False
  if positives:
   values.append(at['first'].sum())
   last_t=t
 assert not active and values and last_t==x.at[pid,'last']
 if not complete:
  problems['asynchronous']+=1
  continue
 results.append((max(values),values[-1],x.at[pid,'stoplag'],x.at[pid,'multi'],x.at[pid,'maxgap']))
r=pd.DataFrame(results,columns=['peak','terminal','lag','multi','maxgap'])
assert r.terminal.between(0,r.peak,inclusive='right').all()
q=[.25,.5,.75]
report={'n':len(x),'positive':len(p),'positive_ml_h':int(p.unit.eq('ml/hr').sum()),'positive_unit_missing':int(p.unit.isna().sum()),'positive_unusable_courses':int(p[p['eq'].isna()].id.nunique()),'incomplete_or_duplicate':bad.id.nunique(),'clean_all':len(keep),'asynchronous':problems['asynchronous'],'last_stop_lag_min_q':x.stoplag.quantile(q).tolist(),'lag_ge120':int((x.stoplag>=120).sum()),'complete':summary(r),'complete_multi':int(r.multi.sum()),'complete_lag':r.lag.quantile(q).tolist(),'complete_dense':summary(r[r.maxgap<=120]),'complete_terminal60':summary(r[r.lag<=60])}
assert report['complete']['n']+report['asynchronous']==report['clean_all']
assert report['n']==2490 and len(keep)==1538 and len(r)==1433 and len(r[r.lag<=60])==498
save(report,'eicu')
print('Verified chart and dose subsets.')
