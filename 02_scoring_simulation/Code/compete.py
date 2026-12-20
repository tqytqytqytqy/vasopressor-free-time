"""Cumulative incidence and paired estimands in local, licensed cohorts. No individual rows exported."""
import sys,os,io,contextlib,json,importlib.util,subprocess
from pathlib import Path
import pandas as pd,numpy as np
os.umask(0o077)
sys.dont_write_bytecode=True
w=Path(os.environ['VASO_WORK']).resolve()
base=w/'vasopressor_core'
ei=w/'eicu_core/main'
out=Path(os.environ['VASO_OUT']).resolve()
out.mkdir(exist_ok=True,parents=True)
H=3600
def sic():
 sys.path.insert(0,str(base/'sic'))
 import source,main
 from tempfile import TemporaryDirectory
 with TemporaryDirectory() as td,contextlib.redirect_stdout(io.StringIO()):
    source.O=Path(td)
    c,m,_=source.source()
 m=m[m.DrugID.isin(source.press)]
 g=main.courses(m,1800)
 z,_=main.first(c,g,'gap30')
 x=z[z.C.gt(4*H)&z.R.gt(4*H)].copy()
 assert len(x)==1641
 d=pd.DataFrame(dict(C=x.C,R=x.R,D=x.died,U=~x.died&~x.DischargeState.eq(2202)),index=x.index)
 # original intervals, not bridged gaps, for status at 24 h
 v=m[m.i.isin(x.index)].copy()
 v=v[(v.t-v.i.map(x.b)).between(4*H,24*H,inclusive='right')]
 last=(v.e-v.i.map(x.b)).groupby(v.i).max().reindex(x.index)
 d['state']=np.select([x.R.gt(24*H),last.le(20*H),last.gt(24*H)],[1,2,3],default=4)
 d['post_end']=x.D-24*H
 d['hospital_flag']=x.HospitalDischargeType.eq(3130)
 d['missing_death']=x.deathflag_notime
 d['age10']=x.AgeOnAdmission/10;d['female']=x.Sex.eq(736);d['duration']=np.log2(x.span/H);d['multi']=x.multi
 return d,g.rename(columns={'i':'pid'}),x.b
def mimic():
 x=pd.read_pickle(base/'main/private/features.bin')
 d=pd.DataFrame(dict(C=x.endsec-x['T'],R=x.R-x['T'],D=x.stopd,U=x.dsec.gt(x.dcsec)&x.endsec.eq(x.dcsec)))
 d['state']=np.select([~x.restart,~x.lateoff,x.on24],[1,2,3],default=4)
 d['post_end']=x.dsec-x.t24;d['expire']=x.hospital_expire_flag.eq(1);d['discharge']=x.dcsec-x.t24;d['invalid']=x.dsec.gt(x.dcsec)
 v=pd.read_pickle(base/'main/private/iv.bin')
 v=v[v.pid.isin(x.index)&v.itemid.isin([221906,221289,221662,221749,222315,229617,229630,229631,229632,229709,229764])&v.amount.gt(0)&v.rate.gt(0)&v.statusdescription.isin(['FinishedRunning','Stopped','ChangeDose/Rate','Paused'])&v.ordercategorydescription.eq('Continuous Med')&v.endtime.gt(0)&v.endtime.gt(v.starttime)&v.starttime.lt(v.pid.map(x.endsec))].sort_values(['pid','starttime','endtime']).copy()
 v['endtime']=np.minimum(v.endtime,v.pid.map(x.endsec))
 prev=v.groupby('pid').endtime.cummax().groupby(v.pid).shift()
 v['chunk']=(prev.isna()|(v.starttime-prev).gt(1800)).groupby(v.pid).cumsum()
 s=v.groupby(['pid','chunk'],as_index=False).agg(a=('starttime','min'),b=('endtime','max'))
 return d,s,x['T']
def eicu():
 x=pd.read_pickle(ei/'private/feat.dat')
 u=x.unitdischargestatus
 h=x.hospitaldischargestatus
 conflict=u.eq('Alive')&h.eq('Expired')&x.unitdischargeoffset.eq(x.hospitaldischargeoffset)
 unk=x.discord|~u.isin(['Expired','Alive'])|conflict
 d=pd.DataFrame(dict(C=x.obs*60,R=x.r*60,D=~unk&u.eq('Expired'),U=unk,site=x.hospitalid,state=x.group,post_end=(x.hospitaldischargeoffset-x.vital24)*60,expire=h.eq('Expired'),valid=x.validdeath,conflict=conflict))
 d['discharge']=d.post_end
 v=pd.read_pickle(ei/'private/merged.dat')
 s=v[v.id.isin(x.index)][['id','a','off']].rename(columns={'id':'pid','off':'b'}).copy()
 s[['a','b']]*=60
 return d,s,x['T']*60
def cif(t,cause,endpoints,m=4):
 # Each cause is terminal for this first-event estimand. Cause 0 = censored.
 a=pd.crosstab(t,cause).reindex(columns=range(m+1),fill_value=0)
 n=len(t)-a.sum(axis=1).cumsum().shift(1,fill_value=0)
 p=a.iloc[:,1:].div(n,axis=0)
 s=(1-p.sum(axis=1)).cumprod()
 F=p.mul(s.shift(1,fill_value=1),axis=0).cumsum()
 c=pd.concat([F,s.rename(0)],axis=1)
 assert np.allclose(c.sum(axis=1),1)
 # display flawed 1-KM for the first event only as a sensitivity diagnostic
 c['naive']=1-(1-p.iloc[:,0]).cumprod()
 z=pd.DataFrame([[0]*m+[1,0]],index=[0],columns=c.columns)
 return pd.concat([z,c]).reindex(endpoints,method='ffill')
def boot(x,Y):
 # sufficient totals by patient or hospital; no loss to follow-up before specified horizon for the in-source outcome
 a=Y.astype(float).copy();a['den']=1.
 if 'site' in x:
    a=a.groupby(x.site).sum()
 M=a.to_numpy()
 sims=np.vstack([weights(M) for i in range(30)])
 return sims
def weights(M):
 j=rng.integers(0,len(M),size=(100,len(M)))
 B=np.array([np.bincount(q,minlength=len(M)) for q in j])@M
 return B[:,:-1]/B[:,[-1]]
def ci(v):
 return np.quantile(v,[.025,.975],axis=0)
names=['restart','death','exit','unknown','open']
def risks(db,d):
 t=np.minimum(d.R,d.C)
 assert t.gt(4*H).all() and not d.R.eq(d.C).any() and not (d.D&d.U).any()
 typ=np.select([d.R.lt(d.C),d.D,d.U],[1,2,4],default=3)
 hours=[6,8,12,18,24,28,48,72,168]
 r=cif(t,typ,[i*H for i in hours])
 ys=[]
 for h in hours:
    v=pd.DataFrame(np.eye(5)[np.where(t.le(h*H),typ-1,4)],index=d.index,columns=names)
    ys.append(v)
 b=boot(d,pd.concat(ys,axis=1,ignore_index=True))
 for i,h in enumerate(hours):
    a=r.loc[h*H].to_numpy()
    v=ys[i]
    assert np.allclose(v.mean(),a[:5])
    row=dict(database=db,end_h=h,n=len(d),naive_pct=100*a[-1],naive_bias_pp=100*(a[-1]-a[0]))
    for j,k in enumerate(names):
        l,u=ci(100*b[:,5*i+j])
        row.update({k:int(v[k].sum()),k+'_pct':100*a[j],k+'_lo':l,k+'_hi':u})
    row['combined_restart_death_pct']=100*(a[0]+a[1])
    row['combined_lo'],row['combined_hi']=ci(100*(b[:,5*i]+b[:,5*i+1]))
    tables['first_event'].append(row)
 # status at T+24 retains deaths and exits even after restart
 obs=d.C.gt(24*H)
 oc=np.select([~obs&d.D,~obs&d.U,~obs],[6,8,7],default=d.state)
 assert (d.state.eq(1)==d.R.gt(24*H)).all()
 for k in (0,1):
    for j in range(1,9):
        tables['snapshot'].append(dict(database=db,restart=k,status=j,n=int(((oc==j)&d.R.le(24*H).eq(k)).sum())))
 assert (oc<=5).sum()==obs.sum()
def paired(db,x,v,T):
 v=v[v.pid.isin(x.index)].sort_values(['pid','a']).copy()
 assert (v.groupby('pid').b.first().reindex(x.index)==T).all()
 v['start']=v.b-v.pid.map(T)
 v['restart']=v.groupby('pid').a.shift(-1)-v.pid.map(T)
 assert np.array_equal(v.drop_duplicates('pid').set_index('pid').restart.reindex(x.index).fillna(np.inf).to_numpy(),x.R.to_numpy())
 cut=np.minimum(x.C,168*H)
 u=v[v.start.lt(v.pid.map(cut))].copy()
 u['end']=np.minimum(u.restart.fillna(np.inf),u.pid.map(cut))
 u['term']=np.select([u.restart.lt(u.pid.map(cut)),u.pid.map(x.C).gt(168*H),u.pid.map(x.D),u.pid.map(x.U)],['restart','cap','death','unknown'],default='exit')
 u['gap']=(u.end-u.start)/H
 assert u.gap.gt(0).all()
 y=pd.DataFrame(index=x.index)
 def sumh(v):return v.groupby('pid').gap.sum().reindex(x.index,fill_value=0)
 for h in [4,12,24,48]:
    z=u[u.gap.ge(h)]
    y['hours'+str(h)]=sumh(z)
    y['first'+str(h)]=(cut-z.groupby('pid').start.min()).fillna(0)/H
 y['diff']=y.hours4-y.hours24
 y['first_diff']=y.first4-y.first24
 y['changed']=100*y['diff'].gt(0)
 short=u[u.gap.between(4,24,inclusive='left')]
 for k in names[:4]+['cap']:
    y[k]=sumh(short[short.term.eq(k)])
 y['closed_sensitivity']=y.restart
 y['death_zero_diff']=y['diff'].mask(x.D&x.C.le(168*H),0)
 y['exit_success_diff']=y['diff']-y.exit
 assert np.allclose(y['diff'],y[names[:4]+['cap']].sum(axis=1))
 assert abs(y['diff'].mean()-{'MIMIC-IV':7.20,'SICdb':7.94,'eICU':5.51}[db])<0.006
 z=boot(x,y)
 for i,k in enumerate(y.columns):
    a,b=ci(z[:,i])
    tables['paired'].append(dict(database=db,item=k,mean=y[k].mean(),lo=a,hi=b,positive=int(y[k].gt(0).sum()),n=len(y)))
 for k in names[:4]+['cap']:
    a,b=ci(100*z[:,y.columns.get_loc(k)]/z[:,y.columns.get_loc('diff')])
    tables['shares'].append(dict(database=db,cause=k,pct=100*y[k].sum()/y['diff'].sum(),lo=a,hi=b))
def mortality(db,d):
 z=d[d.C.gt(24*H)].copy()
 if db=='eICU':z=z[z.valid].copy()
 z['restart']=z.R.le(24*H)
 if db=='SICdb':
    z['death7']=z.post_end.le(168*H)
    z['clinical']=z.death7&z.hospital_flag
    z['proxy']=z.death7&z.post_end.le(z.C-24*H)
    z['keep']=~z.missing_death
    options={'timed':z.death7,'flag_timed':z.clinical,'in_case':z.proxy}
 else:
    z['death7']=z.expire&z.post_end.le(168*H)
    z['proxy']=z.expire&z.discharge.le(168*H)
    z['clinical']=z.proxy
    z['keep']=~(z.invalid if db=='MIMIC-IV' else z.conflict)
    options={'timed':z.death7}
    if db=='MIMIC-IV':options['discharge']=z.proxy
    # living discharge competes with death, hospital exit of a decedent is not a living discharge
    for group,j in [(-1,z)]+list(z.groupby('state')):
        when=j.post_end.where(j.expire,j.discharge)
        assert when.gt(0).all()
        a=cif(when,np.where(j.expire,1,2),[168*H],2).iloc[0]
        assert abs(a[1]-j.death7.mean())<1e-8
        tables['hospital'].append(dict(database=db,status=group,n=len(j),deaths=int(j.death7.sum()),discharged_alive=int((~j.expire&j.discharge.le(168*H)).sum()),death_cif=100*a[1],discharge_cif=100*a[2],still_at_risk=100*a[0],naive=100*a.naive))
 for label,events in options.items():
    for j,v in z.groupby('restart'):
        tables['deaths'].append(dict(database=db,rule=label,restart=int(j),n=len(v),death7=int(events.loc[v.index].sum())))
 # Refits use the frozen model rows and exact covariate definitions, via anonymous pipe.
 if db!='SICdb':
    if db=='MIMIC-IV':
        a=pd.read_csv(base/'main/private/model.csv')
        assert np.allclose(z.age.to_numpy(),a.age.to_numpy()) if 'age' in z else np.allclose(pd.read_pickle(base/'main/private/features.bin').loc[z.index,'age'],a.age)
        assert (z.state.to_numpy()==np.select([~a.restart.eq(1),~a.lateoff.eq(1),a.on24.eq(1)],[1,2,3],default=4)).all()
    else:
        a=pd.read_csv(ei/'private/model.csv')
        a=a[a.eligible24.eq(1)&a.validdeath.eq(1)].reset_index(drop=True)
        assert np.array_equal(a.group,z.state) and np.array_equal(a.d7,z.death7)
    for key in ['death7','restart','state','keep','clinical','proxy']:a[key]=z[key].astype(int).to_numpy()
 else:a=z[['age10','duration','female','multi','death7','restart','state','keep','clinical','proxy']].astype(float)
 p=subprocess.run(['Rscript','--vanilla',str(Path(__file__).resolve().parents[2]/'03_r_validation/refit.R'),db,str(out)],input=a.to_csv(index=False),capture_output=True,text=True,env={**os.environ,'LC_ALL':'C'})
 if p.returncode:raise ValueError(p.stderr[:480])
def run():
 for db,fn,n in [('MIMIC-IV',mimic,3520),('eICU',eicu,2490),('SICdb',sic,1641)]:
    d,s,t=fn()
    assert d.index.is_unique and len(d)==n
    d['R']=d.R.fillna(np.inf)
    risks(db,d);paired(db,d,s,t);mortality(db,d)
    print(db,'pass',flush=True)
 for k,v in tables.items():pd.DataFrame(v).round(7).to_csv(out/(k+'.csv'),index=False)
if __name__=='__main__':
 rng=np.random.default_rng(20261213)
 tables={k:[] for k in ['first_event','paired','shares','snapshot','deaths','hospital']}
 run()
