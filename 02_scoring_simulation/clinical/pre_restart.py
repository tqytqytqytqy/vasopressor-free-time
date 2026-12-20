"""Secondary pre-restart sensitivity. No patient rows saved or printed."""
from checks import *
import subprocess
project=Path(os.environ['PACK'])
os.environ.update(VASO_WORK=str(src),VASO_OUT=str(root))
sys.path.insert(0,str(project/'Code'))
import models as mm
from data_source import cohort,design
review=root
db=mm.db='MIMIC-IV'
d=cohort(db);m,adj=design(db,d)
f=x[x.at24].copy()
assert np.array_equal(f.restart.to_numpy(),m.restart.to_numpy())
m['restart_hours']=((f.R-f['T'])/H).to_numpy()
m.index=f.index
e=m[m.state.isin([2,3])&m.restart_hours.lt(20)].copy()
assert len(e)==628 and e.y.sum()==90
# Strictly restrict both recorded measurement and entry to before restart, before de-duplication.
cut=f.R.reindex(e.index)
vitals=load('vital')
vitals=vitals[vitals.pid.isin(e.index)&vitals.warning.fillna(0).eq(0)&vitals.charttime.ge(0)]
rows=[];extra=[]
for k,frame,ids,unit,lo,hi,hours in [('HR',vitals,[220045],'bpm',20,260,1),('MAP',vitals,[220181,220052,225312],'mmHg',20,180,1),('Lac',labs[~labs.invalid],[50813,52442,53154],'mmol/L',.1,40,24)]:
 t=frame.pid.map(cut)
 v=frame[frame.itemid.isin(ids)&frame.valueuom.eq(unit)&frame.valuenum.between(lo,hi)&frame.charttime.between(t-hours*H,t,inclusive='left')].copy()
 v['tier']=v.itemid.eq(220181).astype(int)
 z=v[v.storetime.ge(v.charttime)&v.storetime.lt(v.pid.map(cut))].copy()
 z=z[z.groupby(['pid','charttime','tier']).valuenum.transform('nunique').eq(1)].sort_values(['charttime','tier','storetime']).drop_duplicates(['pid','charttime'])
 z=z.drop_duplicates('pid',keep='last').set_index('pid')
 assert z.charttime.lt(cut.loc[z.index]).all() and z.storetime.lt(cut.loc[z.index]).all()
 value=z.valuenum.reindex(e.index)
 t0=(cut-z.charttime)/60
 t1=(cut-z.storetime)/60
 for n,g in [('All',e),('Ongoing',e[e.state==3]),('Off',e[e.state==2])]:
  idx=g.index
  obs=value.reindex(idx).dropna()
  rows.append([n,k,len(g),int(idx.isin(v.pid).sum()),len(obs),int(g.y[obs.index].sum()),len(g)-len(obs),*obs.quantile([.25,.50,.75]).tolist(),t0.reindex(idx).median(),t1.reindex(idx).median(),int((z.charttime.reindex(idx)>f.t4.reindex(idx)).sum())])
 s='latest'+k
 extra.extend([s,s+'missing'])
 e[s+'missing']=value.isna().astype(float)
 recovered=value.fillna(value.median())
 e[s]=np.log2(recovered) if k=='Lac' else recovered/10
summary=pd.DataFrame(rows,columns='group metric N chart_record available deaths_if_available missing q25 median q75 median_minutes_chart_to_restart median_minutes_stored_to_restart newer_than_hour4'.split())
print(summary.round(2).to_string(index=False),flush=True)
write(summary,'pre_restart_availability')
known=e[['latest'+k+'missing' for k in ['HR','MAP','Lac']]].eq(0).all(axis=1)
print('Complete',known.sum(),'events',e[known].y.sum(),flush=True)
seed=20261213
def diagnostics(m):
 rng=np.random.default_rng(seed)
 x,y=m.X,m.y;g=len(y)
 slopes=[];exc={k:0 for k in ['constant','rank_failed','sep','numeric']}
 for _ in range(400):
  w=rng.multinomial(g,np.full(g,1/g)).astype(float);k=w>0
  if any(len(np.unique(y[(m.v.state==s)&k]))<2 for s in m.levels):
   exc['constant']+=1;continue
  if np.linalg.matrix_rank(x[k])<x.shape[1]:
   exc['rank_failed']+=1;continue
  if mm.check_sep(x[k],y[k])!='none':
   exc['sep']+=1;continue
  try:
   b=mm.scorefit(x,y,w,True)
   lp=x@b
   slopes.append(mm.scorefit(np.column_stack([np.ones(len(y)),lp]),y,fast=True)[1])
  except (ValueError,np.linalg.LinAlgError):
   exc['numeric']+=1
 assert len(slopes)+sum(exc.values())==400
 return dict(usable=len(slopes),**exc,corrected_slope=np.mean(slopes))
out=[];models={}
def fit(label,vs,v=e):
 tmp=v.copy().reset_index(drop=True)
 mod=mm.Model(tmp,vs)
 assert mod.sep=='none' and np.linalg.matrix_rank(mod.X)==mod.ncol
 res=mod.contrast()
 names=['risk1','risk0','rd','lo','hi']
 inp=tmp[['y','state','site']+vs].copy()
 inp['site']=np.arange(len(inp))
 test=subprocess.run(['Rscript','--vanilla',str(review.parents[1]/'03_r_validation/check.R'),db],input=inp.to_csv(index=False),text=True,capture_output=True)
 assert test.returncode==0
 r=np.fromstring(test.stdout,sep=' ')
 diff=np.max(np.abs(r-np.array([res[k] for k in names])))
 assert diff<1e-5
 if label=='reference':
  assert np.allclose(r,[17.72635814,9.226002132,8.500356005,3.167111917,13.83360009])
 u=tmp[tmp.state==3];w=tmp[tmp.state==2]
 out.append(dict(model=label,ongoing_n=len(u),ongoing_events=int(u.y.sum()),off_n=len(w),off_events=int(w.y.sum()),**{k:res[k] for k in names},terms=mod.ncol-1,events_per_term=tmp.y.sum()/(mod.ncol-1),separation=mod.sep,R_diff=diff))
 models[label]=mod
 print(label, np.round(r,3),flush=True)
ref=adj+['restart_hours']
fit('reference',ref)
fit('updated',ref+extra)
# More parsimonious sensitivity to assess instability. These terms were not locked in the prior SAP.
simple=['age10','female','duration','multi','imv','surgop','lc','restart_hours']
fit('smaller',simple+extra)
write(pd.DataFrame(out),'pre_restart')
for row in out:
 row.update(diagnostics(models[row['model']]))
 print(row['model'],row['usable'],row['corrected_slope'],flush=True)
write(pd.DataFrame(out),'pre_restart')
