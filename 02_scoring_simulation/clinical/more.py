"""Clinical adjuncts: score attribution, calendar strata and follow-up clipping."""
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()):
 import dose as D
from checks import *
# Admission windows lie wholly in each era only if the patient anchor group plus the offset is wholly contained.
lo=p.anchor.str[:4].astype(int)+p.lagyr
hi=p.anchor.str[-4:].astype(int)+p.lagyr
assert (hi-lo).eq(2).all()
bands={'2008-2013':lo.ge(2008)&hi.le(2013),'2014-2018':lo.ge(2014)&hi.le(2018),'2019-2022':lo.ge(2019)&hi.le(2022)}
bands['Crossing boundary']=~pd.DataFrame(bands).any(axis=1)
assert pd.DataFrame(bands).sum(axis=1).eq(1).all()
# Explicit CMO among available records. Also explore later coding but do not condition the main result on future care.
g0=g[g.patient_id.isin(x.index)].copy()
for t,cut in [('time_zero',x['T']),('hour4',x.t4)]:
 w=g0[g0.time.le(g0.patient_id.map(cut))]
 eligible=w.loc[w.category_code.isin(codes),'patient_id']
 bands['status available '+t]=pd.Series(x.index.isin(w.patient_id),index=x.index)
 bands['exclude explicit CMO, status available '+t]=pd.Series(x.index.isin(w.patient_id)&~x.index.isin(eligible),index=x.index)
bands['medical including mixed']=p.unit.isin(['MICU','MICU/SICU'])
bands['surgical including trauma']=p.unit.isin(['TSICU','SICU'])
# Selection if avoiding both cardiac surgery service and CVICU.
bands['excluding CSURG and CVICU']=~p.cv&~x.cardiac
v=[]
for label,w in bands.items():
 v.extend([w,w*y.delta,w&at,w&fr,w&x.restart])
b1,b2=boot(v,True),boot(v)
ag=[]
for j,(label,w) in enumerate(bands.items()):
 n,d,na,r,r4=[v0.sum() for v0 in v[j*5:j*5+5]]
 z1=b1[:,j*5:j*5+5];z2=b2[:,j*5:j*5+5]
 ag.append([label,int(n),d/n,*ci(z1[:,1]/z1[:,0]),int(na),int(r),100*r/na,*ci(100*z2[:,3]/z2[:,2]),int(r4),100*r4/n,*ci(100*z2[:,4]/z2[:,0])])
ag=pd.DataFrame(ag,columns='stratum n diff lo hi eligible24 restart48 risk48 lo48 hi48 restart24 risk24 lo24 hi24'.split())
write(ag,'era');print(ag.iloc[:,:10].round(2).to_string(index=False))
# End-of-record ties are not proof of active cessation. Is an input row clipped?
raw=z[z.pid.isin(can.index)].copy()
last=raw.groupby('pid').endtime.max().reindex(can.index)
assert last.ge(can['T']).all()
out=[]
for lab,pk in [('All',can),('Raw infusion end after cut',can.loc[last.gt(can['T'])]),('Raw infusion end at cut',can.loc[last.eq(can['T'])])]:
 out.append(dict(label=lab,n=len(pk),died_at_cut=pk.stopd.sum(),later_hospital_flag=pk.hospital_expire_flag.sum()-pk.stopd.sum(),died_any=pk.hospital_expire_flag.sum()))
out=pd.DataFrame(out);write(out,'clipped');print(out.to_string(index=False))
# Attribution (7 days). Every interval generating additional hours and ending in restart has a next course.
v=ep[ep.pid.isin(x.index)].copy()
v['next']=v.groupby('pid').a.shift(-1)
v['rstop']=v.groupby('pid').b.shift(-1)
v['gap']=(v['next']-v.b)/H
v['cut']=np.minimum(v.pid.map(x.endsec),v.pid.map(x['T'])+168*H)
v=v[(v['next']<v.cut)&v.gap.between(4,24,inclusive='left')].copy()
assert np.isclose(v.gap.sum(),y.due_restart.sum())
iv=z[z.pid.isin(v.pid)].copy()
iv['agent']=iv.itemid.map({221906:'ne',221289:'epi',229617:'epi',221749:'pe',229630:'pe',229631:'pe',229632:'pe',221662:'da',222315:'vp',229709:'ag',229764:'ag'})
iv['equiv']=iv.rate*iv.agent.map({'ne':1,'epi':1,'pe':.1,'da':.01,'vp':2.5,'ag':10})
iv.loc[iv.agent.eq('vp'),'equiv']/=60.
iv.loc[iv.agent.eq('ag')&iv.rateuom.eq('ng/kg/min'),'equiv']/=1000.
# Filter only the infusion intervals of courses following one of these gaps.
iv=iv.merge(v[['pid','next','rstop','cut']],on='pid')
iv=iv[(iv.a>=iv['next'])&(iv.a<iv.rstop)&(iv.a<iv.cut)]
assert iv.loc[~iv.agent.isin(['ag','vp']),'rateuom'].eq('mcg/kg/min').all()
assert iv.loc[iv.agent.eq('vp'),'rateuom'].eq('units/hour').all()
assert iv.loc[iv.agent.eq('ag'),'rateuom'].isin(['ng/kg/min','mcg/kg/min']).all()
assert iv.equiv.gt(0).all()
# Repeat pressure logic for every restart.
vs=load('vital')
vs=vs[vs.pid.isin(v.pid)&vs.warning.fillna(0).eq(0)&vs.charttime.ge(0)&vs.charttime.lt(vs.pid.map(x.endsec))&vs.itemid.isin([220181,220052,225312])&vs.valueuom.eq('mmHg')&vs.valuenum.between(20,180)].copy()
vs['tier']=vs.itemid.eq(220181).astype(int)
vs=vs[vs.groupby(['pid','charttime','tier']).valuenum.transform('nunique').eq(1)].sort_values(['charttime','tier','storetime']).drop_duplicates(['pid','charttime'])
vs=vs.merge(v[['pid','next']],on='pid')
pre=vs[(vs.charttime-vs['next']).between(-H,0,inclusive='left')]
low=pre.groupby(['pid','next']).valuenum.min()
q0=v.set_index(['pid','next'])
q0['low']=low
f0=q0[q0.block.eq(1)].reset_index().set_index('pid')
assert np.allclose(f0.low,x.loc[f0.index,'preMAP'],equal_nan=True)
q0['qualify']=False
rows={}
for key,w in iv.groupby(['pid','next']):
 rows[key]=D.course(w,w.cut.iloc[0])
summary=pd.DataFrame(rows).T
assert len(summary)==len(q0)
for k in ['d05','d10','duration','overlap']:
 q0[k]=summary[k]
assert q0.duration.gt(0).all()
q0=q0.reset_index()
sel={'Any':q0.duration.gt(0),'Duration_6h':q0.duration.ge(6),'NEE_005_1h':q0.d05.ge(H),'NEE_010_1h':q0.d10.ge(H),'NEE_005_1h_lowmap':q0.d05.ge(H)&q0.low.lt(65),'NEE_005_1h_missingmap':q0.d05.ge(H)&q0.low.isna()}
vals=[y.delta,y.due_restart,pd.Series(1,index=x.index)]
for nm,w in sel.items():
 vals.append(q0[w].groupby('pid').gap.sum().reindex(x.index,fill_value=0))
sims=boot(vals,True);out=[]
for j,(nm,w) in enumerate(sel.items(),3):
 vv=vals[j]
 out.append([nm,int(w.sum()),int((vv>0).sum()),vv.mean(),*ci(sims[:,j]/sims[:,2]),100*vv.sum()/y.delta.sum(),*ci(100*sims[:,j]/sims[:,0]),100*vv.sum()/y.due_restart.sum(),*ci(100*sims[:,j]/sims[:,1])])
out=pd.DataFrame(out,columns='name intervals people hours_per_patient low high share_all lo_all hi_all share_restart lo_re hi_re'.split())
write(out,'score_dose')
print(out.round(3).to_string(index=False))
