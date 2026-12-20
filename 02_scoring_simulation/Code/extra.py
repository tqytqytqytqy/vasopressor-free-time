"""Exploratory documentation checks and diagnostic plots. All summaries are aggregate."""
import models as M
from models import *
from importlib import reload
from tempfile import TemporaryDirectory
orig=compete.boot
compete.tables={'paired':[],'shares':[]}
compete.rng=np.random.default_rng(20261213)
def capture(x,Y):
 global y
 y=Y.copy()
 return orig(x,Y)
compete.boot=capture
for db,fn in [('MIMIC-IV',compete.mimic),('SICdb',compete.sic),('eICU',compete.eicu)]:
 M.db=db
 x,v,T=fn();x['R']=x.R.fillna(np.inf)
 compete.paired(db,x,v,T)
 span=x.C.clip(upper=168*3600)/3600
 p=y['diff']
 emit('distribution',n=len(p),observed_hours=span.mean(),median=p.median(),p25=p.quantile(.25),p75=p.quantile(.75),p90=p.quantile(.90),p95=p.quantile(.95),positive_mean=p[p>0].mean(),positive_median=p[p>0].median(),ge12=sum(p>=12),ge24=sum(p>=24))
 d=cohort(db);z,adj=design(db,d)
 vs=adj if db=='MIMIC-IV' else base
 for c in ['age10','duration']:
    xx=z[c].to_numpy()
    z[c+'_rcs']=rcs(xx,np.quantile(xx,[.10,.50,.90]))
 for vt in ['linear','both']:
    fit=Model(z,vs+(['age10_rcs','duration_rcs'] if vt=='both' else []))
    for c in ['age10','duration']:
        xx=z[c].to_numpy()
        ref=6.5 if c=='age10' else np.log2(24.)
        lo,hi=np.quantile(xx,[.05,.95])
        grid=np.sort(np.r_[np.linspace(lo,hi,100),ref])
        W=np.zeros((len(grid),fit.ncol))
        W[:,fit.cols.index(c)]=grid-ref
        if vt=='both':
            knots=np.quantile(xx,[.10,.50,.90])
            W[:,fit.cols.index(c+'_rcs')]=rcs(grid,knots)-rcs(np.array([ref]),knots)[0]
        W/=fit.s
        mu=W@fit.b;se=np.linalg.norm(cluster(fit.infb,fit.site)@W.T,axis=0)
        for j,g in enumerate(grid):
            emit('shape',basis=vt,variable=c,value=10*g if c=='age10' else 2**g,logOR=mu[j],lo=mu[j]-fit.se*se[j],hi=mu[j]+fit.se*se[j])
 if db!='eICU':continue
 e=pd.read_csv(E/'private/extra.csv')
 u=pd.read_csv(E/'private/model.csv')
 assert len(u)==len(x) and np.allclose(u.site,pd.factorize(x.site)[0]+1) and np.allclose(u.group,x.state)
 for label,cond in [('all',np.ones(len(x),bool)),('repeat0',e.repeat0.eq(1).values),('no_repeat',e.repeat0.eq(0).values),('dense',u.dense.eq(1).values)]:
    a=x[cond];b=y[cond];r=orig(a,b)
    q=100*r[:,b.columns.get_loc('restart')]/r[:,b.columns.get_loc('diff')]
    bounds=compete.ci(r[:,b.columns.get_loc('diff')]);pct=compete.ci(q)
    if label!='all':emit('recording',rule=label,n=len(b),sites=a.site.nunique(),change=b.changed.mean(),hours=b['diff'].mean(),lo=bounds[0],hi=bounds[1],restart_pct=100*b.restart.sum()/b['diff'].sum(),rlo=pct[0],rhi=pct[1],exit_pct=100*b.exit.sum()/b['diff'].sum())
    part=z if label=='all' else z[z['repeat0' if label=='no_repeat' else label]==int(label!='no_repeat')]
    both=part[part.state.isin([2,3])]
    sites=both.groupby('site').size().sort_values(ascending=False)
    for model,vs2 in [('base',base),('clinical',adj)]:
        m=Model(part,vs2)
        emit('documentation',rule=label,model=model,n=len(part),sites=part.site.nunique(),pair=len(both),pair_sites=len(sites),shared=(both.groupby('site').state.nunique()==2).sum(),top3_pct=100*sites.head(3).sum()/len(both),events=both.y.sum(),**m.contrast())
 for k in ['hr','map','creat','lactate']:
    emit('missing_strata',field=k,total=len(z),n=int(z['miss'+k].sum()),d=int(z.loc[z['miss'+k]==1,'y'].sum()))
for k,tbl in acc.items():pd.DataFrame(tbl).to_csv(O/(k+'.csv'),index=False)
