"""Secondary MIMIC-IV restart burden analyses. Only aggregate tables are exported."""
import os,sys,io,contextlib
from pathlib import Path
prior=Path(os.environ['PRIOR_ROOT'])
sys.path.insert(0,str(prior/'clinical'))
from checks import *
import gc
out=Path(__file__).resolve().parent
def saveagg(tb,name):tb.to_csv(out/(name+'.csv'),index=False,float_format='%.8f')
def add_therapy(iv):
 z=iv[iv.pid.isin(x.index)].copy()
 z['agent']=z.itemid.map({221906:'ne',221289:'epi',229617:'epi',221749:'pe',229630:'pe',229631:'pe',229632:'pe',221662:'da',222315:'vp',229709:'ag',229764:'ag'})
 assert z.agent.notna().all()
 z['equiv']=z.rate*z.agent.map({'ne':1,'epi':1,'pe':.1,'da':.01,'vp':2.5,'ag':10})
 assert z.loc[~z.agent.isin(['ag','vp']),'rateuom'].eq('mcg/kg/min').all()
 assert z.loc[z.agent.eq('vp'),'rateuom'].eq('units/hour').all()
 assert z.loc[z.agent.eq('ag'),'rateuom'].isin(['ng/kg/min','mcg/kg/min']).all()
 z.loc[z.agent.eq('vp'),'equiv']/=60.
 z.loc[z.agent.eq('ag')&z.rateuom.eq('ng/kg/min'),'equiv']/=1000.
 assert z.equiv.gt(0).all() and np.isfinite(z.equiv).all()
 return z
def course(w,cut):
 # Sum across distinct therapies. Do not count the same drug twice at the same instant.
 v=w[w.a.lt(cut)]
 if v.empty:return [0,0,0,0]
 a=v.a.to_numpy();b=np.minimum(v.b.to_numpy(),cut)
 times=np.unique(np.r_[a,b]);dt=np.diff(times)
 assert dt.min()>0
 active=(a[:,None]<=times[None,:-1])&(b[:,None]>times[None,:-1])
 rate=v.equiv.to_numpy()[:,None]*active
 aa=v.agent.to_numpy()
 doses=np.sum([rate[aa==j].max(axis=0) for j in np.unique(aa)],axis=0)
 def longest(th):
  span=np.flatnonzero(np.diff(np.r_[False,doses>=th,False]));return 0 if len(span)==0 else int(max(times[span[1::2]]-times[span[::2]]))
 return [dt[doses>0].sum()/H,longest(.05),longest(.10),int((v.agent=='ag').any())]
def physiology(coh):
 # coh: one row for every restart to be classified (can repeat for each patient)
 idx=['pid','next']
 vs=load('vital')
 vs=vs[vs.pid.isin(coh.pid)&vs.warning.fillna(0).eq(0)&vs.charttime.ge(0)&vs.charttime.lt(vs.pid.map(x.endsec))&vs.itemid.isin([220181,220052,225312])&vs.valueuom.eq('mmHg')&vs.valuenum.between(20,180)].copy()
 vs['tier']=vs.itemid.eq(220181).astype(int)
 vs=vs[vs.groupby(['pid','charttime','tier']).valuenum.transform('nunique').eq(1)].sort_values(['charttime','tier','storetime']).drop_duplicates(['pid','charttime'])
 vs=vs.merge(coh[idx],on='pid')
 pre=vs[(vs.charttime-vs['next']).between(-H,0,inclusive='left')]
 lc=labs[labs.pid.isin(coh.pid)&~labs.invalid&labs.itemid.isin([50813,52442,53154])&labs.valueuom.eq('mmol/L')&labs.valuenum.between(.1,40)].copy()
 lc=lc[lc.groupby(['pid','charttime']).valuenum.transform('nunique').eq(1)].sort_values(['charttime','storetime']).drop_duplicates(['pid','charttime'])
 lc=lc.merge(coh[idx],on='pid')
 lc=lc[(lc.charttime-lc['next']).between(-24*H,0,inclusive='left')]
 u=coh.set_index(idx)
 for tag in ['','visible']:
  def before(a):return a[a.storetime.ge(a.charttime)&a.storetime.lt(a['next'])] if tag else a
  u[tag+'map']=before(pre).groupby(idx).valuenum.min()
  u[tag+'lac']=before(lc).sort_values('charttime').drop_duplicates(idx,keep='last').set_index(idx).valuenum
  u[tag+'maxlac']=before(lc).groupby(idx).valuenum.max()
 del vs;gc.collect()
 a=u[u.block==1].reset_index().set_index('pid')
 assert np.allclose(a['map'],x.loc[a.index,'preMAP'],equal_nan=True)
 assert np.allclose(a['visiblemap'],x.loc[a.index,'knownMAP'],equal_nan=True)
 return u.reset_index()
def criteria(b):
 anyuse=b.duration.ge(0)
 six=b.duration.ge(6);d05=b.d05.ge(H);d10=b.d10.ge(H);high=six|d10
 low=b['map'].lt(65); hyper=b.lac.gt(2);prior=high&(low|hyper)
 missing=b['map'].isna()|b.lac.isna()
 vis=high&(b.visiblemap.lt(65)|b.visiblelac.gt(2))
 masks={'A':anyuse,'six':six,'d05':d05,'d10':d10,'both':six&d10,'B':high,'C':prior,'C_visible':vis,'C_maxlac':high&(low|b.maxlac.gt(2)),'B_map_low':high&low,'B_lac_high':high&hyper,'B_no_map':high&b['map'].isna(),'B_no_lac':high&b.lac.isna(),'B_neither':high&b.lac.isna()&b['map'].isna(),'B_unclassified':high&~prior&missing,'B_measured_negative':high&~prior&~missing,'B_unclassified_visible':high&~vis&(b.visiblemap.isna()|b.visiblelac.isna()),'A_angiotensin':b.ang.eq(1)}
 assert (masks['B'] == (masks['C']|masks['B_unclassified']|masks['B_measured_negative'])).all()
 return masks
def identify():
 iv=add_therapy(z)
 tab=iv.groupby(['itemid','agent','rateuom']).size().to_frame('valid_records').reset_index()
 saveagg(tab,'unit_checks')
 w=ep[ep.pid.isin(x.index)].copy()
 w['next']=w.groupby('pid').a.shift(-1);w['rstop']=w.groupby('pid').b.shift(-1)
 w['gap']=(w['next']-w.b)/H
 w['cut']=np.minimum(w.pid.map(x.endsec),w.pid.map(x['T'])+168*H)
 w=w[(w['next']<w.cut)&(w.gap.between(4,24,inclusive='left')|w.block.eq(1))].copy()
 q=physiology(w)
 active=iv.merge(q[['pid','next','rstop','cut']],on='pid')
 active=active[(active.a>=active['next'])&(active.a<active.rstop)&(active.a<active.cut)]
 groups={k:g for k,g in active.groupby(['pid','next'])}
 assert len(groups)==len(q)
 def quantify(u,cut):
  tab=u.copy()
  tab[['duration','d05','d10','ang']]=[course(groups[pid,r],h) for pid,r,h in zip(u.pid,u['next'],cut)]
  return tab
 prev=pd.read_csv(prior/'clinical/dose.csv').set_index(['through_h','event'])
 outrows=[]
 for origin,end in [(4,24),(4,28),(24,48)]:
  eligible=x.endsec.gt(x['T']+origin*H)&~x.R.le(x['T']+origin*H)
  restarted=eligible&x.R.le(x['T']+end*H)
  u=q[q.block.eq(1)&q.pid.isin(x.index[restarted])]
  assert u.pid.nunique()==len(u)==restarted.sum()
  b=quantify(u,np.minimum(u.cut,u.pid.map(x['T'])+end*H))
  tab=criteria(b)
  vals=[eligible]+[pd.Series(x.index.isin(b.loc[m,'pid']),index=x.index) for m in tab.values()]
  sim=boot(vals)
  for j,(nm,m) in enumerate(tab.items(),1):
   cnt=int(m.sum());n=eligible.sum();r=restarted.sum()
   if nm in ['A','d05','d10','six']:
    old=prev.loc[end,'restart' if nm=='A' else nm]
    assert cnt==old['count'] and n==old['n']
    assert np.allclose(ci(100*sim[:,j]/sim[:,0]),old[['low','high']].to_numpy(float))
   outrows.append([origin,end,nm,n,r,cnt,100*cnt/n,*ci(100*sim[:,j]/sim[:,0]),100*cnt/r,*ci(100*sim[:,j]/sim[:,1])])
 res=pd.DataFrame(outrows,columns='from_h through_h tier n restart count pct low high pct_restart lo_restart hi_restart'.split())
 saveagg(res,'tier_risk')
 print(res[(res.through_h==48)].iloc[:,:9].round(3).to_string(index=False),flush=True)
 u=q[q.gap.between(4,24,inclusive='left')]
 assert np.isclose(u.gap.sum(),y.due_restart.sum())
 b=quantify(u,u.cut);masks=criteria(b)
 vals=[y.delta,y.due_restart,pd.Series(1,index=x.index)]
 for m in masks.values():vals.append(b[m].groupby('pid').gap.sum().reindex(x.index,fill_value=0))
 sim=boot(vals,True);rows=[]
 for j,(nm,m) in enumerate(masks.items(),3):
  a=vals[j]
  rows.append([nm,m.sum(),(a>0).sum(),a.mean(),*ci(sim[:,j]/sim[:,2]),100*a.sum()/y.delta.sum(),*ci(100*sim[:,j]/sim[:,0]),100*a.sum()/y.due_restart.sum(),*ci(100*sim[:,j]/sim[:,1])])
 df=pd.DataFrame(rows,columns='tier intervals people hours_per_patient lo hi share_all low_all high_all share_restart low_restart high_restart'.split())
 assert list(df.intervals[:4])==[1365,781,807,411]
 saveagg(df,'tier_contribution')
 print(df.head(9).round(3).to_string(index=False),flush=True)
if __name__=='__main__':identify()
