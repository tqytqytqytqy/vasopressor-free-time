"""Selection audit using the existing cohort builders, exporting only aggregate results.
Set VASO_WORK to the licensed project's work directory. VASO_OUT is the output folder.
The SICdb sensitivity admits only courses with direct positive-rate continuity across entry.
"""
from pathlib import Path
import os,sys,contextlib,io,math
import numpy as np,pandas as pd
os.umask(0o077);sys.dont_write_bytecode=True
w=Path(os.environ['VASO_WORK'])
out=Path(os.environ['VASO_OUT']);out.mkdir(exist_ok=True,parents=True)
sys.path[:0]=[str(w/'vasopressor_core/sic'),str(w/'eicu_core/main')]
import main,source,core
H=3600
groups=[]; flows=[]; sensitivity=[]; centers=[]
def panel(db,a,b,names):
 for attr,kind,label in names:
  vals=[df[attr].dropna().astype(float) for df in (a,b)]
  m=[u.mean() for u in vals]
  var=[u.var(ddof=1) for u in vals] if kind!='bin' else [p*(1-p) for p in m]
  sd=math.sqrt(sum(var)/2)
  z=dict(db=db,measure=label,first_n=len(a),second_n=len(b),kind=kind)
  for j,u in zip(('first','second'),vals):
   z[j+'_valid']=len(u)
   if kind=='bin':
    assert u.isin([0,1]).all()
    z[j+'_events']=int(u.sum()); z[j+'_display']=f'{int(u.sum()):,}/{len(u):,} ({u.mean()*100:.1f}%)'
   else:
    med,lo,hi=np.quantile(u,[.5,.25,.75])
    if kind=='integer':z[j+'_display']=f'{med:g} ({lo:g}–{hi:g})'
    else:z[j+'_display']=f'{med:.1f} ({lo:.1f}–{hi:.1f})'
    z[j+'_mean']=u.mean();z[j+'_std']=u.std()
  z['smd']=(m[0]-m[1])/sd if sd>0 else np.nan
  groups.append(z)

def eicu():
 x,_=core.pts()
 q=pd.read_pickle(core.priv/'merged.dat')
 z=x.join(q[q.seq.eq(1)].set_index('id'),how='inner')
 assert len(z)==14687
 z=z[z.a.between(0,4320,inclusive='left')].copy()
 assert len(z)==12030
 z=z[z.hasne].copy()
 z['female']=z.gender.eq('Female').where(z.gender.isin(['Female','Male']))
 z['hospital_death']=z.hospitaldischargestatus.eq('Expired').where(z.hospitaldischargestatus.isin(['Expired','Alive'])&~z.discord)
 z['raw_hospital_death']=z.hospitaldischargestatus.eq('Expired').where(z.hospitaldischargestatus.isin(['Expired','Alive']))
 z['unit_death']=z.unitdischargestatus.eq('Expired').where(z.unitdischargestatus.isin(['Expired','Alive'])&~z.discord)
 z['pspan_h']=z.pspan/60;z['multidrug']=z.multi
 z['six_positive_span']=z.pspan.ge(360);z['one_record']=z.num.eq(1)
 z['unit_h']=z.end/60
 z['admit_to_first_h']=z.a/60
 z['nostop']=z.off.isna()
 names=[('age','integer','Age, years'),('female','bin','Female sex'),('admit_to_first_h','time','Time from unit entry to first positive record, h'),('pspan_h','time','First to last positive record, h'),('six_positive_span','bin','Positive records spanning ≥6 h'),('multidrug','bin','Another agent in first course'),('one_record','bin','Single positive time'),('unit_h','time','Recorded time in unit, h'),('hospital_death','bin','Hospital death, valid disposition and timing'),('raw_hospital_death','bin','Hospital death, known disposition'),('unit_death','bin','Unit death, known non-discordant disposition')]
 if (core.e/'apachePatientResult.csv.gz').is_file():
  f,_=core.file("apachePatientResult")
  a=pd.read_csv(f,usecols=['apacheversion','apachescore','patientunitstayid'])
  a=a[a.apacheversion.eq('IVa')].set_index('patientunitstayid')
  assert a.index.is_unique
  z['severity']=a.apachescore.where(a.apachescore.gt(0))
  names.insert(2,('severity','integer','APACHE score, IVa record'))
 a=z[z.nostop]; b=z[~z.nostop]
 assert len(a)==4885 and len(b)==3797 and b.span.ge(360).sum()==3109
 assert (b['off']-b.a==b.span).all() and z.pspan.ge(0).all()
 assert len(b[b.span.ge(360)&(b.end-b.off).gt(240)])>=2490
 panel('eICU',a,b,names)
 piv=z.groupby('hospitalid').nostop.agg(['size','sum','mean'])
 both=piv['sum'].between(1,piv['size']-1)
 for k,sub in [('all',piv),('at least 20 first NE courses',piv[piv['size']>=20])]:
  both=sub['sum'].between(1,sub['size']-1)
  qq=np.quantile(sub['mean']*100,[.25,.5,.75])
  centers.append(dict(subset=k,hospitals=len(sub),patients=sub['size'].sum(),no_stop=sub['sum'].sum(),both=both.sum(),patients_at_both=sub.loc[both,'size'].sum(),no_stop_at_both=sub.loc[both,'sum'].sum(),only_no_stop=sub['mean'].eq(1).sum(),only_stop=sub['mean'].eq(0).sum(),nostop_q25=qq[0],nostop_q50=qq[1],nostop_q75=qq[2]))
 shared=piv.index[(piv['sum']>0)&(piv['sum']<piv['size'])]
 panel('eICU, shared hospitals',a[a.hospitalid.isin(shared)],b[b.hospitalid.isin(shared)],names)
 pd.DataFrame(centers).to_csv(out/'centres.csv',index=False,float_format='%.6f')
 print('eICU tested',len(a),len(b),flush=True)

def aggregate(label,d,q):
 assert d.index.is_unique
 off=d.d424.to_numpy()/H
 dead=d.D.le(168*H).to_numpy()
 # Project from a documented live departure, never an unknown ending.
 # A course ongoing at exit starts its projected gap there.
 uncertain=~d.died&~d.DischargeState.eq(2202)
 live=~d.died&~uncertain
 n=len(d)
 q=q[q.i.isin(d.index)&q.b.lt(q.i.map(d.b+168*H))].copy()
 q['duration']=np.minimum(q.next_a.fillna(np.inf),q.i.map(d.b+168*H))-q.b
 assert q.duration.gt(0).all()
 u=q.duration.where(q.duration.between(4*H,24*H,inclusive='left'),0).groupby(q.i).sum().reindex(d.index)
 assert u.notna().all()
 projected=np.where(dead,0,np.where(live,u/H,off))
 assert np.allclose((d.d424_closed+d.d424_terminal)/H,off)
 assert np.allclose((d.d424_exit+d.d424_death+d.d424_limit)/H,d.d424_terminal/H)
 v=np.column_stack((off,d.h4/H,d.h24/H,d.re24,off>0,d.d424_closed/H,d.d424_terminal/H,d.d424_exit.where(live,0)/H,d.d424_death/H,d.d424_exit.where(uncertain,0)/H,d.d424_limit/H,projected,projected>0))
 names=['delta','score4','score24','restart','changed','closed','terminal','live_end','death_end','unknown_end','cap','projected','projected_changed']
 z=dict(cohort=label,n=n,restart_n=int(d.re24.sum()),changed_n=int((off>0).sum()),timed_death7=dead.sum(),unknown_exit=uncertain.sum(),projected_changed_n=int((projected>0).sum()))
 rng=np.random.default_rng(20261213)
 # Preserve the original bootstrap stream for the original cohort, including prior calls.
 if label=='ICU onset':
  for size in (3520,3520,104,104):
   for it in range(30):rng.integers(0,size,size=(100,size))
  re=np.vstack([np.mean(v[rng.integers(0,n,size=(100,n)),3],axis=1)[:,None] for _ in range(30)]).ravel()
 sims=[]
 for _ in range(30):
  counts=np.array([np.bincount(r,minlength=n) for r in rng.integers(0,n,size=(100,n))])
  sims.append(counts@v/n)
 sims=np.vstack(sims)
 if label=='ICU onset':sims[:,3]=re
 for j,key in enumerate(names):
  coeff=100 if key in ('restart','changed','projected_changed') else 1
  z[key]=coeff*v[:,j].mean(); z[key+'_lo'],z[key+'_hi']=np.quantile(coeff*sims[:,j],[.025,.975])
 if label=='ICU onset':
  assert np.allclose([z[k] for k in ('delta_lo','delta_hi','restart_lo','restart_hi','projected','projected_lo','projected_hi')],[7.3904101,8.5199561,23.4613041,27.6660573,4.82292301,4.33137264,5.35449345],rtol=0,atol=1e-6)
 sensitivity.append(z)

def sic():
 with contextlib.redirect_stdout(io.StringIO()):
  source.O=out
  c,m,_=source.source()
 m=m[m.DrugID.isin(source.press)].copy()
 s=main.courses(m,1800)
 f=s[s.num.eq(1)].set_index('i').join(c)
 assert len(f)==11690 and f.index.is_unique
 f['female']=f.Sex.eq(736).where(f.Sex.isin([735,736]))
 f['severity']=f.saps3.where(f.saps3.gt(0))
 f['hospital_death']=f.HospitalDischargeType.eq(3130).where(f.HospitalDischargeType.notna())
 f['source_death']=f.death.le(f.end)
 f['heart_surgery']=f.HeartSurgeryBeginOffset.notna()
 f['span_h']=f.span/H
 f['span6']=f.span.ge(6*H);f['any_ne']=f['ne']
 f['unit_h']=f.cut/H
 a=f[f.a.lt(0)];b=f[f.a.between(0,72*H,inclusive='left')]
 assert (len(a),len(b))==(7685,3875)
 panel('SICdb',a,b,[('AgeOnAdmission','integer','Age, years'),('female','bin','Female sex'),('severity','integer','SAPS 3'),('heart_surgery','bin','Heart surgery start recorded'),('any_ne','bin','Norepinephrine in first course'),('span_h','time','First recorded course span, h'),('span6','bin','First course span ≥6 h'),('unit_h','time','Time from ICU entry to case end, h'),('hospital_death','bin','Hospital death, known discharge type'),('source_death','bin','Timed death by case end')])
 # Strict overlap: first merged course contains a positive exposure crossing zero.
 crossing=m[m.t.lt(0)&m.e.gt(0)&m.i.isin(a.index)&(m.e<=m.i.map(a.b))]
 ids=crossing.i.unique()
 # Do not assign a subsequent ICU-initiated course to people with a pre-ICU course that ended before admission.
 assert len(ids)<=a.b.gt(0).sum()
 post=m[m.i.isin(ids)&m.e.gt(0)].copy()
 post['t']=post.t.clip(lower=0)
 post=post.sort_values(['i','t','e'])
 assert post.groupby('i').t.min().eq(0).all()
 post_s=main.courses(post,1800)
 assert post_s[post_s.num.eq(1)].set_index('i').b.eq(a.b.reindex(ids)).all()
 results=[]
 for label,q,med in [('ICU onset',s,m),('Already receiving at entry',post_s,post)]:
  d,g=main.first(c,q,label)
  index=d[d.C.gt(4*H)&d.R.gt(4*H)].copy()
  if label=='ICU onset':
   assert g['span6']==2397 and g['start72_ne']==3712 and g['stopped']==2244 and len(index)==1641
  else:
   assert index.a.eq(0).all() and g['start72']==len(ids)
  w=main.paired(q,main.courses(med,0),index,label)
  if label=='ICU onset':
   assert abs(w.d424.mean()/H-7.94412960)<1e-6 and w.d424.gt(0).sum()==779
  flows.append(dict(group=label,start_window_group=len(b) if label=='ICU onset' else len(a),merged_course_after_zero=(b.b.gt(0) if label=='ICU onset' else a.b.gt(0)).sum(),candidate=g['start72'],contains_ne=g['start72_ne'],span6=g['span6'],stopped=g['stopped'],A4=len(index)))
  results.append(w)
  aggregate(label,w,q)
 combined=pd.concat(results)
 aggregate('Expanded cohort',combined,pd.concat([s[s.i.isin(results[0].index)],post_s[post_s.i.isin(results[1].index)]]))
 print('SICdb tested',len(a),len(b),len(ids),len(combined),flush=True)
 pd.DataFrame(flows).to_csv(out/'entry_flow.csv',index=False)
 pd.DataFrame(sensitivity).to_csv(out/'entry_score.csv',index=False,float_format='%.8f')
if __name__=='__main__':
 eicu();sic()
 pd.DataFrame(groups).to_csv(out/'characteristics.csv',index=False,float_format='%.6f')
