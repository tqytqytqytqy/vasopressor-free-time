import pandas as pd,numpy as np
from core import events,classify
def main(ch,co,t,H,here,pp):
 ev,duration=events(co,t,H)
 ch['namex']=ch.value.fillna('').str.strip().str.lower().astype('object')
 print('Clinical checks passed',len(co),len(duration),flush=True)
 defs={};qc=[]
 for key,kwargs in [('concurrent',dict()),('lookback4',dict(window=4)),('match1',dict(match=1)),('measured',dict(stored=False))]:
  vals,audit=classify(ch,pp,co,H,**kwargs)
  defs[key]=vals; qc.append(dict(definition=key,**audit))
 procedure=pp[pp.itemid.eq(225792)&pp.de.gt(0)].copy()
 proc=pd.Series(co.index.isin(procedure.pid),index=co.index)
 early=pd.Series(co.index.isin(procedure.loc[procedure.ds.ge(procedure.dt)&procedure.ds.le(0),'pid']),index=co.index)
 t4=pp[pp.itemid.eq(225792)&pp.dt.le(-20*H)&pp.de.gt(-20*H)]
 assert co.imv.eq(co.index.isin(t4.pid)).all()
 defs['procedure']=proc.map({True:'interval',False:'no_interval'})
 defs['prior4']=co.imv.map({True:'interval',False:'no_interval'})
 table=pd.DataFrame(qc)
 print(table.to_string(index=False),flush=True)
 def save(tab,name):
  tab.to_csv(here/(name+'.csv'),index=False,float_format='%.8f')
 save(table,'coverage')
 cel=pd.DataFrame({'group':defs['concurrent'],'proc':proc,'proc_early':early})
 cel['N']=1
 save(cel.groupby('group',as_index=False).agg({'N':'sum','proc':'sum','proc_early':'sum'}),'interval_concordance')
 masks={};terms=[];labels=[];durs=[]
 for key,groups in defs.items():
  assert len(groups)==2038 and not groups.isna().any()
  for name in (['all'] if key=='concurrent' else [])+(['supported','other_device','uncertain'] if key not in ['prior4','procedure'] else ['interval','no_interval']):
   w=groups.eq(name) if name!='all' else pd.Series(True,index=co.index)
   assert w.sum()>25
   masks[key,name]=w
   labels.append((key,name))
   terms.append(w.reindex(t.x.index,fill_value=False))
   terms.extend((ev[col]&w).reindex(t.x.index,fill_value=False) for col in ev)
   dx=duration.reindex(co.index[w&ev.restart]).to_numpy()
   assert np.isfinite(dx).all()
   if len(dx)>=5:
    q1,med,q3=np.quantile(dx,[.25,.5,.75])
    draws=np.random.default_rng(20261213).choice(dx,(3000,len(dx)),replace=True)
    dtlo,dthi=np.quantile(np.median(draws,axis=1),[.025,.975])
    durs.append([key,name,int(w.sum()),len(dx),q1,med,q3,dtlo,dthi])
 dr=pd.DataFrame(durs,columns='definition group n restarts q1 median q3 median_lo median_hi'.split())
 save(dr,'duration')
 sim=t.boot(terms).reshape((3000,len(labels),1+len(ev.columns)))
 numer=np.asarray([v.sum() for v in terms]).reshape(len(labels),1+len(ev.columns))
 assert sim[:,:,0].min()>0
 risk=[];rd=[]
 for i,(key,name) in enumerate(labels):
  for j,event in enumerate(ev.columns,1):
   den=int(numer[i,0]);num=int(numer[i,j])
   m=100*num/den
   estimate=100*sim[:,i,j]/sim[:,i,0]
   lo,hi=t.ci(estimate) if num else (np.nan,np.nan)
   risk.append([key,name,event,den,num,m,lo,hi])
   if name in ['supported','interval']:
    comp='other_device' if name=='supported' else 'no_interval'
    k=labels.index((key,comp))
    contrast=m-100*numer[k,j]/numer[k,0]
    dlo,dhi=t.ci(estimate-100*sim[:,k,j]/sim[:,k,0]) if num and numer[k,j] else (np.nan,np.nan)
    rd.append([key,name,comp,event,contrast,dlo,dhi])
 z=pd.DataFrame(risk,columns='definition group event n count pct lo hi'.split())
 d=pd.DataFrame(rd,columns='definition first second event rd lo hi'.split())
 for key in defs:
  sub=z[z.definition.eq(key)&z.group.ne('all')]
  assert (sub.groupby('event').n.sum()==2038).all()
  assert sub.groupby('event')['count'].sum().reindex(ev.columns).eq(ev.sum(axis=0)).all()
 ref=pd.read_csv(t.Path(t.__file__).parent/'tier_risk.csv').query('from_h==24 and through_h==48').set_index('tier')
 for event in ['restart','six','d10','both','B','C','C_visible']:
  row=z[z.group.eq('all')&z.event.eq(event)].iloc[0]
  assert np.allclose([row['pct'],row['lo'],row['hi']],ref.loc['A' if event=='restart' else event,['pct','low','high']].values.astype(float))
 save(z,'risk')
 save(d,'rd')
 print(z[z.definition.eq('concurrent')].pivot(index='event',columns='group',values='count').to_string())
 print(d[d.definition.eq('concurrent')].round(2).to_string(index=False))
