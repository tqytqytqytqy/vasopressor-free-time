"""Restricted local input only. Uses original model definitions and exports aggregate diagnostics only.
Set PACK to the formal project folder, VASO_WORK to the authorised work folder,
VASO_OUT to a separate empty results directory, PYTHONPATH to the original formal dependencies.
"""
import os,sys,contextlib,io,hashlib
from pathlib import Path
os.umask(0o077)
sys.dont_write_bytecode=True
out=Path(os.environ['VASO_OUT'])
src=Path(os.environ['PACK'])
sys.path.insert(0,str(src/'Code'))
import models as M
import pandas as pd
import numpy as np
from scipy.special import expit
def summarize(db):
    M.db=db
    df=M.cohort(db)
    z,adj=M.design(db,df)
    kind='clinical' if db=='MIMIC-IV' else 'base'
    vs=adj if kind=='clinical' else M.base
    m=M.Model(z,vs,'state')
    pair=z.state.isin([2,3])
    assert m.sep=='none'
    # Repeat original diagnostics and verify the archived results
    m.diagnostics(kind,'linear')
    old=pd.read_csv(src/'Results'/'deletion.csv')
    old=old[(old.database==db)&(old.model==kind)&(old.comparison=='state')].iloc[0]
    new=M.acc['deletion'][-1]
    for c in ['rd','examined','min_rd','max_rd','max_abs_change']:
        assert np.isclose(new[c],old[c],atol=1e-9,rtol=0)
    a,u=m.risk(3);b,v=m.risk(2)
    sites=np.unique(m.site)
    influences=M.cluster(u-v,m.site).ravel()
    sel=sites[np.argsort(np.abs(influences))[-12:]] if db!='eICU' else sites
    picked=z.site.isin(sel)
    # Cross-check every deletion by refitting on a fixed full-design scaling.
    A=m.X.copy();B=m.X.copy()
    for i,k in enumerate(m.levels[1:],1):
        A[:,i]=(float(k==3)-m.m[i])/m.s[i]
        B[:,i]=(float(k==2)-m.m[i])/m.s[i]
    rds=[]; sub=[]; maxscore=0
    for k in sites:
        keep=m.site!=k
        beta,_,_,_,sc=M.scorefit(m.X[keep],m.y[keep])
        maxscore=max(sc,maxscore)
        rd=(expit(A@beta)-expit(B@beta))[keep].mean()*100
        rds.append(rd)
        if k in sel: sub.append(rd)
    assert len(sub)==new['examined'] and np.allclose([min(sub),max(sub)],[new['min_rd'],new['max_rd']],rtol=0,atol=1e-9)
    aux=dict(database=db,model=kind,fit_n=len(z),deaths=int(z.y.sum()),unit=new['unit'],rd_pp=new['rd'],selected_n=len(sel),
             selected_min_pp=min(sub),selected_max_pp=max(sub),selected_positive=sum(np.array(sub)>new['rd']),
             selected_negative=sum(np.array(sub)<new['rd']),all_deletions_n=len(sites),all_min_pp=min(rds),all_max_pp=max(rds),
             all_min_shift_pp=min(rds)-new['rd'],all_max_shift_pp=max(rds)-new['rd'],all_max_score=maxscore)
    if db=='MIMIC-IV':aux['selected_all_off_again_deaths']=bool((z.state.eq(2)&z.y.eq(1))[picked].all())
    print(aux,flush=True)
    rr=[]
    old=pd.read_csv(src/'Results'/'associations.csv')
    for target,mask in [('main',None),('standardize_to_pair',pair.to_numpy())]:
        estimates=m.contrast(mask=mask)
        orig=old[(old.database==db)&(old.model==kind)&(old.comparison=='state')&(old.basis=='linear')&(old.scenario==target)].iloc[0]
        for key,val in estimates.items():assert np.isclose(val,orig[key],rtol=0,atol=1e-9)
        rr.append(dict(database=db,model=kind,fit_n=len(z),target=target,target_n=len(z) if mask is None else int(mask.sum()),**estimates))
    return aux,rr
if __name__=='__main__':
    rows=[];risks=[]
    for db in ['MIMIC-IV','eICU','SICdb']:
        agg,res=summarize(db)
        rows.append(agg);risks+=res
        pd.DataFrame(rows).to_csv(out/'deletion_check.csv',index=False)
        pd.DataFrame(risks).to_csv(out/'standardisation_check.csv',index=False)
    print('Aggregate checks passed')
