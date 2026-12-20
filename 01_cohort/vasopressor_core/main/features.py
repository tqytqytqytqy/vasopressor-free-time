from shared import *
from course import ivs,pressors,ino,wil
pt=Path(os.environ['MIMIC_LOOKUP'])
kid=Path(os.environ['MIMIC_RENAL'])
def trial():
 x=load('main')
 x['t4']=x['T']+4*H;x['t24']=x['T']+24*H
 x['at24']=x.endsec.gt(x.t24)
 x['restart']=x.R.le(x.t24)
 x['longknown']=x.restart&x.Rspan.ge(6*H)&x.R.le(x.t24-6*H)
 medall=ivs();medall=medall[medall.itemid.isin(pressors)]
 x['on24']=x.index.isin(medall.loc[medall.a.le(medall.pid.map(x.t24))&medall.b.gt(medall.pid.map(x.t24)),'pid'])
 x['lateoff']=x.index.isin(medall.loc[medall.a.le(medall.pid.map(x.t24))&medall.b.gt(medall.pid.map(x.t24)-4*H),'pid'])
 assert not (x.lateoff&~x.restart).any()
 # re-evaluate flags at t24 with no post-landmark event start allowed
 from context_marks import marks
 subx=x.copy()
 subx['endsec']=np.minimum(x.t24+1,x.endsec)
 fm=marks(subx)
 x['narrow24']=fm.procedure|fm.sedation
 x['broad24']=fm.broad
 from course import episodes
 before=medall[medall.a.le(medall.pid.map(x.t24))&medall.a.ge(medall.pid.map(x.R))].copy()
 before['b']=np.minimum(before.b,before.pid.map(x.t24))
 before=before[before.b.gt(before.a)]
 observed=episodes(before,1800)
 live=x.index.isin(observed.loc[observed.block.eq(1)&observed.span.ge(6*H),'pid'])
 print('limited to T24 changes',int((x.longknown!=live).sum()),int((x.restart&(x.broad!=x.broad24)).sum()))
 x['longknown']=live
 x['death7']=x.dsec.between(x.t24,x.t24+168*H,inclusive='right')&x.hospital_expire_flag.eq(1)
 x['death28']=x.dsec.between(x.t24,x.t24+672*H,inclusive='right')&x.hospital_expire_flag.eq(1)
 x['female']=x.gender.eq('F')
 x['presstop']=x['T']/H
 x['dur']=x.span/H
 x['lag']=x.a/H
 assert x.at24.sum()==2827 and x[x.at24&x.restart].death7.sum()==120 and x[x.at24&~x.restart].death7.sum()==175
 for file in [pt,kid]:
    ref=npz(file,'cohort').set_index('patient_id').loc[x.index]
    assert np.allclose(ref.age,x.age) and np.allclose((ref.icu_end_h*H).round(),(c.end_clip-c.start).loc[x.index]) and np.allclose(ref.death_h*H,x.dsec,equal_nan=True)
 def sub(z):
    return z[z.patient_id.isin(x.index)].rename(columns={'patient_id':'pid'}).copy()
 k=npz(kid,'renal_history_flags').set_index('patient_id')
 x['renalprior']=x.index.isin(k[k.prior_esrd.eq(1)|k.prior_dialysis_dependence.eq(1)].index)
 x['renalcode']=x.index.isin(k[k.index_hospital_esrd.eq(1)|k.index_hospital_dialysis_dependence.eq(1)].index)
 v=sub(npz(kid,'rrt_intervals'))
 v=v[v.actual_status.eq(1)&v.valid_interval.eq(1)&v.index_icu_link.eq(1)]
 v['s']=(v.start_h*H).round();v=v[v.s.lt(v.pid.map(x.endsec))]
 x['firstk']=v.groupby('pid').s.min()
 x['priorK']=x.firstk.le(x.t4)|x.renalprior
 x['kidok']=~x.firstk.le(x.t24)&~x.renalprior
 x['krt7']=x.firstk.between(x.t24,x.t24+168*H,inclusive='right')
 p=sub(npz(pt,'procedures_full_index_hospital'))
 p=p[p.actual.eq(1)&p.index_stay.eq(1)].copy()
 p['s']=(p.start_h*H).round();p['e']=(p.end_h*H).round()
 p=p[p.s.lt(p.pid.map(x.endsec))]
 v=p[p.itemid.eq(225792)&p.e.gt(p.s)].copy()
 x['firstv']=v.groupby('pid').s.min()
 x['imv']=x.index.isin(v.loc[v.s.le(v.pid.map(x.t4))&v.e.gt(v.pid.map(x.t4)),'pid'])
 x['imvprior']=x.firstv.le(x.t4)
 x['ventok']=~x.firstv.le(x.t24)
 x['imv7']=x.firstv.between(x.t24,x.t24+168*H,inclusive='right')
 procd=root.parent/'proc'
 assert hashlib.sha256((procd/'private/events.npz').read_bytes()).hexdigest()==json.loads((procd/'manifest.json').read_text())['cache_sha256']
 pp=pd.DataFrame(np.load(procd/'private/events.npz')['events'],columns=['pid','itemid','t','new','push'])
 x['op']=x.index.isin(pp.loc[pp.itemid.isin([225469,225470,225478,229585])&pp.t.between(0,pp.pid.map(x.t4)),'pid'])
 procfirst=pp.loc[pp.itemid.eq(225792)&pp.t.lt(pp.pid.map(x.endsec))].groupby('pid').t.min().reindex(x.index)
 print('IMV source discordance', (~np.isclose(procfirst,x.firstv,equal_nan=True)).sum())
 g=sub(npz(pt,'rhythm_codestatus_full_index_icu'))
 g=g[g.itemid.isin([223758,228687])&(g.t_hours*H).round().le(g.pid.map(x.t4))&(g.store_hours*H).round().le(g.pid.map(x.t4))]
 labs={r['code']:r['value'] for r in json.loads((pt/'AF_categories.json').read_text()) if r['itemid'] in [223758,228687]}
 g['code']=g.category_code.map(labs).str.lower()
 x['lim']=x.index.isin(g.loc[g.code.str.contains('dnr|dnar|dni|comfort|do not',na=False),'pid'])
 x['comfort']=x.index.isin(g.loc[g.code.str.contains('comfort',na=False),'pid'])
 # Consecutive pairs of actual continuous catecholamine dosing before first attempt
 iv=ivs()
 iv=iv[iv.pid.isin(x.index)].copy()
 neo=iv[iv.itemid.eq(221906)&iv.a.ge(iv.pid.map(x.a))&iv.a.lt(iv.pid.map(x['T']))].copy()
 assert neo.rateuom.eq('mcg/kg/min').all()
 x['nemax']=neo.groupby('pid').rate.max()
 last=neo.sort_values(['b','a']).drop_duplicates('pid',keep='last').set_index('pid')
 x['nelast']=last.rate;x['nelastagent']=last.b.eq(x['T'].reindex(last.index))
 x['weight']=last.patientweight.where(last.patientweight.between(30,250))
 x['inotrope']=x.index.isin(iv.loc[iv.itemid.isin(ino)&iv.a.le(iv.pid.map(x.t4))&iv.b.gt(iv.pid.map(x.t4)-6*H),'pid'])
 med=load('iv')
 x['transfusion']=x.index.isin(med.loc[med.itemid.isin([225168,225170])&med.amount.gt(0)&med.statusdescription.isin(['FinishedRunning','Stopped','Paused','ChangeDose/Rate','Bolus'])&med.starttime.between(med.pid.map(x.t4)-24*H,med.pid.map(x.t4)),'pid'])
 # Baseline hospital markers. No current discharge diagnoses in the main model.
 h=c.loc[x.index].reset_index().set_index('hadm_id').pid
 services=pd.read_csv(src/'hosp/services.csv.gz')
 services=services[services.hadm_id.isin(h.index)].copy(); services['pid']=services.hadm_id.map(h)
 services['s']=sec(services.transfertime)-services.pid.map(c.start)
 serv=services[services.s.le(services.pid.map(x.t4))].sort_values('s').drop_duplicates('pid',keep='last').set_index('pid')
 x['surgical']=serv.curr_service.isin('ORTHO GU ENT SURG NSURG PSURG GYN VSURG CSURG TSURG TRAUM EYE DENT'.split()).reindex(x.index,fill_value=False)
 x['cardiac']=serv.curr_service.eq('CSURG').reindex(x.index,fill_value=False)
 x['surgop']=x.surgical|x.op
 subs=c.loc[x.index].reset_index().set_index('subject_id').pid
 adm=pd.read_csv(src/'hosp/admissions.csv.gz',usecols=['subject_id','hadm_id','dischtime'])
 adm=adm[adm.subject_id.isin(subs.index)].copy()
 adm['pid']=adm.subject_id.map(subs)
 adm=adm[sec(adm.dischtime)<adm.pid.map(c.admit)]
 prior=adm.set_index('hadm_id').pid
 x['prevadm']=x.index.isin(prior.values)
 diag=pd.read_csv(src/'hosp/diagnoses_icd.csv.gz',usecols=['hadm_id','icd_code','icd_version'],dtype={'icd_code':str})
 now=diag[diag.hadm_id.isin(h.index)]
 x['sepscode']=x.index.isin(now.loc[now.icd_code.str.startswith(('A40','A41','R652','038','99591','99592','78552'),na=False),'hadm_id'].map(h))
 dx=diag[diag.hadm_id.isin(prior.index)].copy();dx['pid']=dx.hadm_id.map(prior)
 for k,codes in {'chf':('I50','428'),'ckd':('N18','585'),'cancer':('C','196','197','198','199','200','201','202','203','204','205','206','207','208'),'dm':('E10','E11','E13','250'),'liver':('K70','K72','K74','571','572'),'lung':('J44','496','491','492')}.items():
    x[k]=x.index.isin(dx.loc[dx.icd_code.str.startswith(codes,na=False),'pid'])
 x['burden']=x[['chf','ckd','cancer','dm','liver','lung']].sum(axis=1).clip(upper=3)
 a=load('abx');m=load('cult')
 def past(d):return d[d.time.between(d.pid.map(x.t4)-72*H,d.pid.map(x.t4))]
 v=past(a).merge(past(m),on='pid',suffixes=('_ab','_cult'))
 x['infection']=x.index.isin(v.loc[(v.time_ab-v.time_cult).between(-24*H,72*H),'pid'])
 # Lab at t4 (no post-restart observations); merge no missing lab values into negative findings
 d=load('labs')
 d=d[d.pid.isin(x.index)&~d.invalid&d.storetime.ge(d.charttime)&d.storetime.le(d.pid.map(x.t4))&d.charttime.between(d.pid.map(x.t4)-24*H,d.pid.map(x.t4))]
 for k,code,u,lo,hi in [('lactate',[50813,52442,53154],'mmol/L',.1,40),('creat',[50912,52546],'mg/dL',.1,40),('plt',[51265,53189],'K/uL',1,2500),('bili',[50885,53089],'mg/dL',.05,90)]:
    z=d[d.itemid.isin(code)&d.valueuom.eq(u)&d.valuenum.between(lo,hi)].copy()
    z=z[z.groupby(['pid','charttime']).valuenum.transform('nunique').eq(1)]
    x[k]=z.sort_values(['charttime','storetime']).drop_duplicates('pid',keep='last').set_index('pid').valuenum
 # Vitals and pressure prior to first re-initiation
 d=load('vital')
 d=d[d.pid.isin(x.index)&d.warning.fillna(0).eq(0)&d.charttime.ge(0)&d.charttime.lt(d.pid.map(x.endsec))]
 for name,keys,u,lo,hi in [('hr',[220045],'bpm',20,260),('map',[220181,220052,225312],'mmHg',20,180)]:
    v=d[d.itemid.isin(keys)&d.valueuom.eq(u)&d.valuenum.between(lo,hi)].copy()
    v['order']=v.itemid.eq(220181).astype(int)
    v=v[v.groupby(['pid','charttime','order']).valuenum.transform('nunique').eq(1)].sort_values(['charttime','order','storetime'])
    z=v[v.charttime.between(v.pid.map(x.t4)-6*H,v.pid.map(x.t4))&v.storetime.between(v.charttime,v.pid.map(x.t4))].drop_duplicates(['pid','charttime'])
    x[name]=z.drop_duplicates('pid',keep='last').set_index('pid').valuenum
    x[name+'min']=z.groupby('pid').valuenum.min()
    if name=='map':
        v=v.drop_duplicates(['pid','charttime'])
        pre=v[(v.charttime-v.pid.map(x.R)).between(-H,0,inclusive='left')]
        x['preMAP']=pre.groupby('pid').valuenum.min()
        x['preMAPn']=pre.groupby('pid').valuenum.count()
        x['loMAPn']=pre[pre.valuenum.lt(65)].groupby('pid').valuenum.count()
        known=pre[pre.storetime.ge(pre.charttime)&pre.storetime.lt(pre.pid.map(x.R))]
        x['knownMAP']=known.groupby('pid').valuenum.min()
 u=load('u')
 u=u[u.valueuom.eq('mL')&u.pid.isin(x.index)&u.charttime.between(u.pid.map(x.t4)-6*H,u.pid.map(x.t4),inclusive='right')&u.storetime.between(u.charttime,u.pid.map(x.t4))]
 irr=u.loc[u.itemid.isin([226566,227488,227489]),'pid']
 u=u[~u.pid.isin(irr)&u.value.between(0,4000)]
 x['uocount']=u.groupby('pid').charttime.nunique()
 x['uo']=u.groupby('pid').value.sum().where(x.uocount.ge(3))/(6*x.weight)
 x.loc[x.uo.gt(20),'uo']=np.nan
 x['r_early']=x.R.le(x['T']+12*H)
 return x
def run():
 x=trial()
 save(x,'features')
 cols='age female dur lag multi nemax nelast nelastagent lim comfort surgical cardiac op surgop infection sepscode prevadm burden chf ckd cancer dm liver lung lactate creat plt bili hr map mapmin uo imv imvprior priorK inotrope transfusion'.split()
 q=x[x.at24]
 rows=[]
 for k in cols:
    for g,u in q.groupby('restart'):
        w=u[k].dropna().astype(float)
        rows.append(dict(feature=k,restart=int(g),n=len(u),valid=len(w),missing=len(u)-len(w),mean=w.mean(),sd=w.std(),p25=w.quantile(.25),p50=w.median(),p75=w.quantile(.75)))
 pd.DataFrame(rows).to_csv(out/'baseline.csv',index=False)
 r=x[x.restart]
 rows=[]
 for k,u in [('all',r),('sustained',r[r.Rspan.ge(6*H)]),('no_broad',r[~r.broad]),('sustained_no_broad',r[~r.broad&r.Rspan.ge(6*H)]),('sustained_no_surgery',r[~r.surgop&r.Rspan.ge(6*H)])]:
    rows.append(dict(group=k,n=len(u),observed=u.preMAP.notna().sum(),low=u.preMAP.lt(65).sum(),repeated=u.loMAPn.ge(2).sum(),visible=u.knownMAP.notna().sum(),low_visible=u.knownMAP.lt(65).sum()))
 pd.DataFrame(rows).to_csv(out/'pre_restart.csv',index=False)
 for flag,y in [('mort','death7'),('renal','krt7'),('vent','imv7')]:
    a=q if flag=='mort' else q[q.kidok] if flag=='renal' else q[q.ventok]
    print(flag,a.groupby('restart')[y].agg(['size','sum']).to_dict())
 keep=cols+' at24 restart death7 death28 krt7 kidok renalcode ventok imv7 longknown on24 lateoff r_early narrow24 broad24 strict_prior pre_only'.split()
 q[keep].astype(float).to_csv(priv/'model.csv',index=False)
if __name__=='__main__':run()
