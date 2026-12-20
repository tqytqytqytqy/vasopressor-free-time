"""Independent classification audit and short-window diagnostic. Uses only existing analysis data.
No patient-level results saved or printed."""
import numpy as np,pandas as pd
from run import co,t,H,HERE
from core import classify,events

def separate(ch,pr):
 c=ch[(ch.ds>=ch.dt)&(ch.ds<=0)&(ch.dt>-21600)&(ch.dt<=0)].copy()
 p=pr[(pr.dt>-21600)&(pr.dt<=0)&(pr.ds>=pr.dt)&(pr.ds<=0)]
 operations={i:list(zip(a.dt,a.itemid)) for i,a in p.groupby('pid')}
 labels=pd.Series('uncertain',index=co.index)
 interfaces={'nasal cannula','bipap mask','cpap mask','oxymizer','medium conc mask','high flow nasal cannula','non-rebreather','face tent','venti mask'}
 for pid,w in c.groupby('pid'):
  labels_by_time={}
  tidal=[];active=[];inactive=[]
  for row in w.itertuples():
   tm=row.dt
   value=row.namex
   if row.itemid==226732 and value:
    labels_by_time.setdefault(tm,set()).add(value)
   if row.itemid in (223849,229314) and value:
    if value in {'standby','ambient','niv','niv-st'}:inactive.append(tm)
    else:active.append(tm)
   if row.itemid==224685 and row.valueuom=='mL' and 40<=float(row.valuenum)<=2500:tidal.append(tm)
  if not labels_by_time:continue
  latest=max(labels_by_time)
  values=labels_by_time[latest]
  if len(values)!=1:continue
  device=next(iter(values))
  procedure_codes={i for tim,i in operations.get(pid,[]) if tim>=latest}
  if device in {'endotracheal tube','tracheostomy tube'}:
   if any(k in procedure_codes for k in [225468,225477,227194]):continue
   if any(abs(s-latest)<=7200 and not any(j>=s for j in inactive) for s in tidal+active):labels[pid]='supported'
  if device in interfaces:
   if any(k in procedure_codes for k in [224385,225448,226237]):continue
   if any(s>=latest and not any(j>s for j in inactive) for s in active):continue
   if device not in ['cpap mask','bipap mask'] and any(s>=latest and not any(j>=s for j in inactive) for s in tidal):continue
   labels[pid]='other_device'
 return labels

def check(raw,ch):
 ch['namex']=ch.value.fillna('').str.strip().str.lower().astype('object')
 labels=separate(ch,raw)
 assert labels.equals(classify(ch,raw,co,H)[0])
 ev,duration=events(co,t,H)
 submitted=pd.read_csv(HERE/'risk.csv')
 current=submitted[submitted.definition.eq('concurrent')].set_index(['group','event'])
 tag=['supported','other_device','uncertain','all']
 terms=[];indices=[]
 for nm in tag:
  w=labels.eq(nm) if nm!='all' else labels.notna()
  for event in ev:
   row=current.loc[(nm,event)]
   assert w.sum()==row.n and (w&ev[event]).sum()==row['count']
   assert np.isclose(100*ev.loc[w,event].mean(),row.pct)
  for win in (6,12,24):
   horizon=co.t24+win*H
   first=pd.concat([co.endsec,co.R,horizon],axis=1).min(axis=1)
   time=(first-co.t24)/H
   assert time.gt(0).all() and time.le(win).all()
   restart=co.R.eq(first)
   earlyexit=co.endsec.eq(first)
   death=earlyexit&co.dsec.eq(first)
   unknown=earlyexit&co.dsec.gt(co.dcsec)&co.dcsec.eq(first)
   live=earlyexit&~(death|unknown)
   still=~(earlyexit|restart)
   if win==12:assert restart.sum()==103
   if win==24:
    assert all(a.equals(ev[k]) for k,a in zip(['restart','death','exit','unknown','open'],[restart,death,live,unknown,still]))
   indices.append((nm,win))
   for val in [w,w*time,w&restart,w&live,w&death,w&unknown,w&still]:
    terms.append(val.reindex(t.x.index,fill_value=0).astype(float))
 totals=np.asarray([a.sum() for a in terms]).reshape(len(indices),7)
 draws=t.boot(terms).reshape(3000,len(indices),7)
 out=[];rd=[]
 for i,(nm,win) in enumerate(indices):
  vals=np.vstack([totals[i],draws[:,i]])
  assert all(vals[:,0]==vals[:,2:].sum(axis=1))
  n,h,a,l,d,u,s=totals[i]
  metrics=[]
  for measure,k,q,mul in [('mean_h',1,0,1),('restart_pct',2,0,100),('exit_pct',3,0,100),('per1000h',2,1,1000)]:
   y=mul*vals[:,k]/vals[:,q]
   metrics.extend([y[0],*t.ci(y[1:])])
   if nm=='supported':
    j=indices.index(('other_device',win))
    other=np.vstack([totals[j],draws[:,j]])
    diff=y-mul*other[:,k]/other[:,q]
    rd.append([win,measure,diff[0],*t.ci(diff[1:])])
  out.append([nm,win,int(n),h,int(a),int(l),int(d),int(u),int(s),*metrics])
 out=pd.DataFrame(out,columns='group window n hours restart live_exit death unclear open mean_h hlo hhi restart_pct rlo rhi exit_pct elo ehi per1000h plo phi'.split())
 d=pd.DataFrame(rd,columns='window metric diff lo hi'.split())
 out.to_csv(HERE/'opportunity.csv',index=False,float_format='%.8f')
 d.to_csv(HERE/'opportunity_contrasts.csv',index=False,float_format='%.8f')
 print('Reference implementation agreement on respiratory groups, event counts, denominators and proportions')
 print(out[['group','window','n','restart','live_exit','mean_h','restart_pct','exit_pct','per1000h']].round(2).to_string(index=False))
 print(d.round(2).to_string(index=False))
if __name__=='__main__':
 from audit import procedure,chart
 check(procedure(),chart())
