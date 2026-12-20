"""Helpers for the hour-24 analysis. Arrays stay in memory.""" 
import numpy as np
import pandas as pd
from pathlib import Path
def events(co,t,H):
 # Original risk set + original competition assignments in Formal/Code/compete.py
 cap=co.t24+24*H
 restart=co.R.le(cap)
 assert int(restart.sum())==165 and co.R[restart].gt(co.t24[restart]).all() and co.R[restart].lt(co.endsec[restart]).all()
 cut=~restart&co.endsec.le(cap)
 unknown=cut&co.dsec.gt(co.dcsec)&co.endsec.eq(co.dcsec)
 death=cut&co.stopd
 ev=pd.DataFrame(dict(restart=restart,death=death,exit=cut&~(unknown|death),unknown=unknown,open=~(restart|cut)))
 assert ev.sum().tolist()==[165,24,698,2,1149] and ev.sum(axis=1).eq(1).all()
 # Reuse Revision 2 exact course and physiology functions, first restart only.
 rr=co[restart]
 w=t.ep[t.ep.pid.isin(rr.index)&t.ep.block.eq(1)].copy()
 w['next']=w.pid.map(rr.R)
 w['rstop']=w.pid.map(rr.Rend)
 assert len(w)==165 and w.pid.nunique()==165
 q=t.physiology(w)
 assert set(q.pid)==set(rr.index)
 z=t.z[t.z.pid.isin(rr.index)&t.z.a.ge(t.z.pid.map(rr.R))&t.z.a.lt(t.z.pid.map(rr.Rend))].copy()
 iv=t.add_therapy(z)
 gr={k:v for k,v in iv.groupby('pid')}
 q[['duration','d05','d10','ang']]=[t.course(gr[i],min(cap.loc[i],co.endsec.loc[i])) for i in q.pid]
 assert np.allclose(q[['duration']].quantile([.25,.50,.75]).values.ravel(),[1.90,6.58,14.20],atol=.0051)
 b=t.criteria(q)
 ref=pd.read_csv(Path(t.__file__).parent/'tier_risk.csv').query('from_h==24 and through_h==48').set_index('tier')
 for name,w in b.items():
  assert w.sum()==ref.loc[name,'count']
  if name in ['six','d10','both','B','C','C_visible','B_unclassified','B_measured_negative']:
   ev[name]=ev.index.isin(q.loc[w,'pid'])
 assert ev.B.equals(ev.six|ev.d10) and ev.C.le(ev.B).all() and ev.C_visible.le(ev.B).all()
 return ev,q.set_index('pid').duration

def classify(ch,pp,co,H,window=6,stored=True,match=2):
 win=ch.dt.gt(-window*H)
 if stored:win &=ch.ds.ge(ch.dt)&ch.ds.le(0)
 ch=ch[win].copy()
 # Distinguish interfaces from airway and ambiguous oxygen delivery fields.
 nmask=['nasal cannula','face tent','non-rebreather','bipap mask','high flow nasal cannula','oxymizer','medium conc mask','venti mask','cpap mask']
 device=ch[ch.itemid.eq(226732)&ch.namex.ne('')].copy()
 latest=device[device.dt.eq(device.groupby('pid').dt.transform('max'))]
 conflicting=latest.groupby('pid').namex.nunique().gt(1)
 latest=latest.drop_duplicates('pid').set_index('pid').reindex(co.index)
 hasdev=latest.dt.notna()
 conflict=conflicting.reindex(co.index,fill_value=False)
 airway=latest.namex.isin(['endotracheal tube','tracheostomy tube'])
 tracheal=latest.namex.eq('tracheostomy tube').fillna(False)
 mask=latest.namex.isin(nmask)
 v=ch[ch.itemid.isin([223849,229314])&ch.namex.ne('')].copy()
 v['inactive']=v.namex.isin(['ambient','standby','niv','niv-st'])
 active=v[~v.inactive]
 vt=ch[ch.itemid.eq(224685)&ch.valueuom.eq('mL')&pd.to_numeric(ch.valuenum,errors='coerce').between(40,2500)]
 def last(q): return q.groupby('pid').dt.max().reindex(co.index).fillna(-1e10)
 # Closest-time evidence can predate or follow the last device entry. Superseding discordant modes veto it.
 def both(q):
  dt=q.dt-q.pid.map(latest.dt)
  return last(q[dt.abs().le(match*H)])
 mode=both(active)
 observed=both(vt)
 inactive=last(v[v.inactive])
 mp=np.maximum(mode,observed)
 active_vent=mp.gt(-1e10)&mp.gt(inactive)
 simultaneous=(last(active).ge(latest.dt)&last(active).ge(inactive))
 vt_after=last(vt).ge(latest.dt)
 # Positive pressure via NIV interface can coexist with measured volumes.
 niv_mask=latest.namex.isin(['bipap mask','cpap mask'])
 late_active_vent=simultaneous|(vt_after&~niv_mask&last(vt).gt(inactive))
 ac=pp[pp.dt.gt(-window*H)]
 if stored:ac=ac[ac.ds.ge(ac.dt)&ac.ds.le(0)]
 ext=last(ac[ac.itemid.isin([225468,225477,227194])])
 intub=last(ac[ac.itemid.isin([224385,225448,226237])])
 noninv=mask & ~conflict & ~intub.ge(latest.dt) & ~late_active_vent
 inv=airway & active_vent & ~conflict & ~ext.ge(latest.dt)
 assert not (inv&noninv).any()
 group=pd.Series(np.select([inv,noninv],['supported','other_device'],default='uncertain'),index=co.index)
 qc=dict(n=len(group),no_device=(~hasdev).sum(),device_conflict=conflict.sum(),airway=airway.sum(),trach=tracheal.sum(),supported_trach=(tracheal&inv).sum(),mask=mask.sum(),supported=inv.sum(),other_device=noninv.sum(),uncertain=(~(inv|noninv)).sum(),supported_with_mode=(inv&mode.gt(inactive)).sum(),supported_with_tidal=(inv&observed.gt(inactive)).sum(),supported_device_last2h=(inv&latest.dt.gt(-2*H)).sum(),other_device_last2h=(noninv&latest.dt.gt(-2*H)).sum())
 return group,qc
