"""First restart intensity through fixed horizon, based on charted rates. Dose conversion per Goradia et al., J Crit Care. 2021;61:233-240. doi:10.1016/j.jcrc.2020.11.002. No patient rows are written."""
from checks import *
from collections import defaultdict
z=z[z.pid.isin(x.index)&z.a.ge(z.pid.map(x.R))&z.a.lt(z.pid.map(x.Rend))&z.a.lt(z.pid.map(x['T'])+48*H)].copy()
z['agent']=z.itemid.map({221906:'ne',221289:'epi',229617:'epi',221749:'pe',229630:'pe',229631:'pe',229632:'pe',221662:'da',222315:'vp',229709:'ag',229764:'ag'})
assert z.agent.notna().all()
z['equiv']=z.rate*z.agent.map({'ne':1,'epi':1,'pe':.1,'da':.01,'vp':2.5,'ag':10})
assert z.loc[~z.agent.isin(['ag','vp']),'rateuom'].eq('mcg/kg/min').all()
assert z.loc[z.agent.eq('vp'),'rateuom'].eq('units/hour').all()
assert z.loc[z.agent.eq('ag'),'rateuom'].isin(['ng/kg/min','mcg/kg/min']).all()
z.loc[z.agent.eq('vp'),'equiv']/=60.
z.loc[z.agent.eq('ag')&z.rateuom.eq('ng/kg/min'),'equiv']/=1000.
assert z.equiv.gt(0).all() and np.isfinite(z.equiv).all()
def course(w,cut):
 w=w[w.a.lt(cut)]
 if not len(w):return None
 a=w.a.to_numpy();b=np.minimum(w.b.to_numpy(),cut);v=w.equiv.to_numpy()
 t=np.unique(np.r_[a,b])
 dt=np.diff(t)
 active=(a[:,None]<=t[None,:-1])&(b[:,None]>t[None,:-1])
 group=w.agent.to_numpy()
 dose=[];ne=np.zeros(len(dt));overlap=False
 for ag in np.unique(group):
  rates=(active*v[:,None])[group==ag]
  dose.append(rates.max(axis=0))
  if ((rates>0).sum(axis=0)>1).any():overlap=True
  if ag=='ne':ne=dose[-1]
 total=np.stack(dose).sum(axis=0)
 def longest(above):
  # Never bridge an interruption or allow below-threshold time.
  seq=np.flatnonzero(np.diff(np.r_[False,above,False]))
  if not len(seq):return 0
  return int(np.max(t[seq[1::2]]-t[seq[::2]]))
 return dict(t0=t[0],duration=dt[total>0].sum()/H,starting=total[0],peak=total.max(),auc=(total*dt).sum()/60,overlap=overlap,d02=longest(total>=.02),d03=longest(total>=.03),d15=longest(total>=.15),d20=longest(total>=.20),d05=longest(total>=.05),d10=longest(total>=.10),ne05=longest(ne>=.05),ne10=longest(ne>=.1),total05=dt[total>=.05].sum(),total10=dt[total>=.1].sum(),anyNE=(ne>0).any())
risk=[];dist=[];frequency=[]
for origin,end in [(4,24),(4,28),(24,48)]:
 enrolled=x.endsec.gt(x['T']+origin*H)&~x.R.le(x['T']+origin*H)
 restart=enrolled&x.R.le(x['T']+end*H)
 c0=x['T']+end*H
 # Exact-boundary restarts count as restarts but accrue no in-window infusion.
 u={i:course(w,c0.loc[i]) for i,w in z[z.pid.isin(x.index[restart])].groupby('pid')}
 b=pd.DataFrame({i:v for i,v in u.items() if v is not None}).T
 assert np.array_equal(b.t0.to_numpy(),x.loc[b.index,'R'].to_numpy())
 assert b.index.is_unique and len(b)==(restart&x.R.lt(c0)).sum()
 assert (b.duration>=6).sum()=={24:445,28:481,48:88}[end]
 assert (b.duration>0).all()
 print('T',origin,end,'eligible',enrolled.sum(),'restart',restart.sum(),'with time',len(b),'same-drug overlap',b.overlap.sum(),'without NE',(~b.anyNE.astype(bool)).sum())
 vals={}
 for k in ['starting','peak','auc','duration']:
  v=b[k].astype(float)
  dist.append([origin,end,int(restart.sum()),len(b),k,*v.quantile([.25,.5,.75,.95,.99]).tolist()])
 vals.update({'restart':restart,'six':x.index.isin(b.index[b.duration.ge(6)]),'at3h':x.index.isin(b.index[b.duration.ge(3)]),'at12h':x.index.isin(b.index[b.duration.ge(12)])})
 for k in ['d02','d03','d05','d10','d15','d20','ne05','ne10','total05','total10']:
  met=pd.Series(x.index.isin(b.index[b[k].ge(H)]),index=x.index)
  vals[k]=met
  if k in ['d05','d10']:
   vals[k+'_lowmap']=met&x.preMAP.lt(65)
   vals[k+'_knownlow']=met&x.knownMAP.lt(65)
   vals[k+'_missingmap']=met&x.preMAP.isna()
   vals[k+'_lowmap2']=met&x.loMAPn.ge(2)
   vals[k+'_no_overlap']=met&~x.index.isin(b.index[b.overlap.astype(bool)])
   vals[k+'_six']=met&vals['six']

 vals['limited_at_window_end']=restart&x.Rend.ge(c0)
 vals['limited_by_observation']=restart&x.Rend.eq(x.endsec)&x.endsec.lt(c0)
 vals['limited']=vals['limited_at_window_end']|vals['limited_by_observation']
 vals['limited_under_six']=vals['limited']&~vals['six']
 vals['preMAP_missing']=restart&x.preMAP.isna()
 vals['preMAP_low']=restart&x.preMAP.lt(65)
 vals['any_NE']=x.index.isin(b.index[b.anyNE.astype(bool)])
 vals['overlap']=x.index.isin(b.index[b.overlap.astype(bool)])
 aggregate=[enrolled,*list(vals.values())]
 sims=boot(aggregate)
 for j,(name,status) in enumerate(vals.items(),1):
  n=int(enrolled.sum());r=int(restart.sum());cnt=int(status.sum())
  assert not (status&~restart).any()
  a=ci(100*sims[:,j]/sims[:,0]) if 0<cnt<n else (np.nan,np.nan)
  b2=ci(100*sims[:,j]/sims[:,1]) if 0<cnt<r else (np.nan,np.nan)
  risk.append([origin,end,name,n,r,cnt,100*cnt/n,*a,100*cnt/r,*b2])
 for dur in (0,1,2,3,4,6,8,12,16,20,24):
  ct=len(b) if dur==0 else int((b.duration>=dur).sum())
  frequency.append([origin,end,dur,ct,len(b),100*ct/len(b)])
t=pd.DataFrame(risk,columns='from_h through_h event n restart count pct low high among_restart lo_re hi_re'.split())
write(t,'dose')
v=pd.DataFrame(dist,columns='from_h through_h n_restart n_with_time measure q25 median q75 q95 q99'.split())
write(v,'dose_summary')
write(pd.DataFrame(frequency,columns='from_h through_h dur_ge_hours count n_with_time pct_among_restart'.split()),'duration_distribution')
print(v.round(3).to_string(index=False))
print(t[t.event.isin(['restart','d05','d10','d05_lowmap','d10_lowmap','d05_missingmap','d05_knownlow','d05_lowmap2','d05_no_overlap','ne05'])].round(3).to_string(index=False))
