import os,sys,contextlib,io
from pathlib import Path
import pandas as pd,numpy as np
r=Path(os.environ['PRIOR_ROOT'])
sys.path.insert(0,str(r/'tier'))
with contextlib.redirect_stdout(io.StringIO()):
 import tiers as tt
x,ep,z,H,load,labs=tt.x,tt.ep,tt.z,tt.H,tt.load,tt.labs
idx=['pid','next']
w=ep[ep.pid.isin(x.index)].copy()
w['next']=w.groupby('pid').a.shift(-1);w['rstop']=w.groupby('pid').b.shift(-1)
w['cut']=np.minimum(w.pid.map(x.endsec),w.pid.map(x['T'])+168*H)
w=w[w['next'].lt(w.cut)&w.block.eq(1)].copy()
iv=tt.add_therapy(z)
q=tt.physiology(w)
# availability before conflict selection for each first restart
vs=load('vital')
vs=vs[vs.pid.isin(w.pid)&vs.warning.fillna(0).eq(0)&vs.charttime.ge(0)&vs.charttime.lt(vs.pid.map(x.endsec))&vs.itemid.isin([220181,220052,225312])&vs.valueuom.eq('mmHg')&vs.valuenum.between(20,180)].copy()
vs['tier']=vs.itemid.eq(220181).astype(int)
def screen(v,lag):
 v=v.merge(w[idx],on='pid')
 return v[(v.charttime-v['next']).between(-lag*H,0,inclusive='left')&v.storetime.ge(v.charttime)&v.storetime.lt(v['next'])].copy()
vs=screen(vs,1)
vs=vs[vs.groupby(idx+['charttime','tier']).valuenum.transform('nunique').eq(1)].sort_values(['charttime','tier','storetime']).drop_duplicates(idx+['charttime'])
lc=labs[labs.pid.isin(w.pid)&~labs.invalid&labs.itemid.isin([50813,52442,53154])&labs.valueuom.eq('mmol/L')&labs.valuenum.between(.1,40)].copy()
lc=screen(lc,24)
lc=lc[lc.groupby(idx+['charttime']).valuenum.transform('nunique').eq(1)].sort_values(['charttime','storetime']).drop_duplicates(idx+['charttime'])
q=q.set_index(idx)
q['checkmap']=vs.groupby(idx).valuenum.min()
q['checklac']=lc.drop_duplicates(idx,keep='last').set_index(idx).valuenum
q=q.reset_index()
active=iv.merge(q[['pid','next','rstop','cut']],on='pid')
active=active[(active.a>=active['next'])&(active.a<active.rstop)&(active.a<active.cut)]
groups={k:g for k,g in active.groupby(idx)}
for start,end,ev,expected in [(4,24,815,217),(4,28,861,232),(24,48,165,44)]:
 eligible=x.endsec.gt(x['T']+start*H)&~x.R.le(x['T']+start*H)
 restarted=eligible&x.R.le(x['T']+end*H)
 b=q[q.pid.isin(x.index[restarted])].copy()
 assert len(b)==ev
 cutoff=np.minimum(b.cut,b.pid.map(x['T'])+end*H)
 b[['duration','d05','d10','ang']]=[tt.course(groups[pid,r],h) for pid,r,h in zip(b.pid,b['next'],cutoff)]
 tab=tt.criteria(b)
 high=tab['B']; vis=tab['C_visible']; late=tab['C']
 chk=high&(b.checkmap.lt(65)|b.checklac.gt(2))
 assert vis.sum()==expected
 isdiff=~np.isclose(b.checkmap,b.visiblemap,equal_nan=True)|~np.isclose(b.checklac,b.visiblelac,equal_nan=True)
 print((start,end),'n restart',len(b),'high',high.sum(),'measurement',late.sum(),'prior original',vis.sum(),'prior new',chk.sum(),'value change',isdiff.sum(),'marker changes',(chk!=vis).sum(),'newly positive vs measurement',(chk&~late).sum(),'no longer positive vs measurement',(late&~chk).sum(),'unclear',(high&~chk&(b.checkmap.isna()|b.checklac.isna())).sum())

# First-course overlapping NE and VP segments, reconstructed only to check terminology
f=z[z.pid.isin(x.index)&z.a.lt(z.pid.map(x['T']))].copy()
vp=f[f.itemid.eq(222315)][['pid','a','b']]
ne=f[f.itemid.eq(221906)][['pid','a','b']]
pair=vp.merge(ne,on='pid',suffixes=('_vp','_ne'))
ints=pair[pair.a_ne.lt(pair.b_vp)&pair.a_vp.lt(pair.b_ne)]
stop=pd.DataFrame({'vp':vp.groupby('pid').b.max(),'ne':ne.groupby('pid').b.max()}).dropna()
assert len(stop)==919
isover=stop.index.isin(ints.pid.unique())
print('any positive overlap',isover.sum(),'of',len(stop))
for k,flag in [('vp first',stop.vp<stop['ne']),('NE first',stop['ne']<stop.vp),('tie',stop.vp==stop['ne'])]:
 print(k,flag.sum(),'non-overlap', (flag&~isover).sum())
firststop=pair.pid.map(stop.min(axis=1))
both=pair[pair.a_ne.lt(firststop)&pair.b_ne.ge(firststop)&pair.a_vp.lt(firststop)&pair.b_vp.ge(firststop)]
print('overlap immediately before earlier final stop',both.pid.nunique(),'of',len(stop))
