"""Locked primary estimators, functional form, separation and support diagnostics. No individual data saved."""
from data_source import *
from scipy.special import expit
from scipy.stats import norm,t,chi2,f,rankdata
from scipy.optimize import linprog
from collections import defaultdict
import json
acc=defaultdict(list)
def emit(table,**kw):
 acc[table].append(dict(database=db,**kw))
def bound(z,g):
 return t.ppf(.975,g-1) if db=='eICU' else norm.ppf(.975)
def rcs(x,knots):
 a,b,c=knots
 assert a<b<c
 return ((x-a).clip(min=0)**3-((c-a)*(x-b).clip(min=0)**3-(b-a)*(x-c).clip(min=0)**3)/(c-b))/(c-a)**2
def scorefit(X,y,weights=None,fast=False):
 if weights is None:weights=np.ones(len(y))
 b=np.zeros(X.shape[1])
 for it in range(48):
    p=expit(X@b)
    H=(X.T*(weights*p*(1-p)))@X
    sc=X.T@(weights*(y-p))
    if abs(sc).max()<1e-8:break
    step=np.linalg.solve(H,sc)
    b+=step*min(1,8/max(abs(step).max(),1e-8))
    if np.linalg.norm(b)>1000:raise ValueError("unstable")
 else:raise ValueError('no convergence')
 if fast:return b
 return b,np.linalg.inv(H),p,it+1,abs(sc).max()
def check_sep(X,y):
 # An improving ray has nonnegative signed margins and strictly positive sum.
 Z=X*(2*y-1)[:,None]
 sol=linprog(-Z.sum(axis=0),A_ub=-Z,b_ub=np.zeros(len(Z)),bounds=(-1,1),method='highs')
 assert sol.success
 if -sol.fun<1e-6:return 'none'
 sol=linprog(np.zeros(Z.shape[1]),A_ub=-Z,b_ub=-np.ones(len(Z)),bounds=(None,None),method='highs')
 return 'complete' if sol.success else 'quasi'
def zscale(X):
 mm=X.mean(axis=0);ss=X.std(axis=0);mm[0]=0;ss[0]=1
 assert (ss>1e-10).all()
 return (X-mm)/ss,mm,ss
def cluster(ifn,id):
 if ifn.ndim==1:ifn=ifn[:,None]
 k,inv=np.unique(id,return_inverse=True);g=len(k)
 W=np.zeros((g,ifn.shape[1]));np.add.at(W,inv,ifn)
 return W*np.sqrt(g/(g-1))
class Model:
 def __init__(self,v,vars,grp='state',label='main',endpoint='y',diag=True):
    self.v=v;self.vars=vars;self.g=grp;self.name=label
    c=v[grp].to_numpy(); self.y=y=v[endpoint].to_numpy();self.site=v.site.to_numpy()
    self.levels=levels=sorted(set(c));self.cols=['cons']+[str(int(z)) for z in levels[1:]]+vars
    x=np.column_stack([np.ones(len(v))]+[c==z for z in levels[1:]]+[v[h].to_numpy() for h in vars])
    self.X,self.m,self.s=zscale(x)
    self.sep=check_sep(self.X,y) if diag else 'not_checked'
    if self.sep in ['complete','quasi']:raise ValueError('separation '+self.sep)
    self.b,self.inv,self.p,self.it,self.score=scorefit(self.X,y)
    self.N=len(y)
    self.infb=(self.X*(y-self.p)[:,None])@self.inv
    self.G=v.site.nunique()
    self.se=bound(None,self.G)
    self.ncol=self.X.shape[1]
    self.primary=(3,2) if grp=='state' else (1,0)
 def risk(self,lvl,mask=None):
    A=self.X.copy()
    for i,k in enumerate(self.levels[1:],1):A[:,i]=(float(lvl==k)-self.m[i])/self.s[i]
    p=expit(A@self.b)
    w=np.ones(self.N) if mask is None else np.asarray(mask,dtype=float)
    w=w/w.sum();val=w@p
    inf=w*(p-val)+self.infb@(A.T@(w*p*(1-p)))
    assert abs(inf.sum())<1e-6
    return val,inf
 def contrast(self,lev=None,mask=None):
    high,low=lev or self.primary
    a,u=self.risk(high,mask);b,v=self.risk(low,mask)
    z=cluster(u-v,self.site);sd=np.linalg.norm(z);diff=a-b
    sdrr=np.linalg.norm(cluster(u/a-v/b,self.site))
    return dict(risk1=100*a,risk0=100*b,rd=100*diff,lo=100*(diff-self.se*sd),hi=100*(diff+self.se*sd),rr=a/b,rrlo=a/b*np.exp(-self.se*sdrr),rrhi=a/b*np.exp(self.se*sdrr))
 def store(self,model,form='linear',tag=None,mask=None):
    lev=self.primary;v=self.v if mask is None else self.v[mask];c=v[self.g]
    wt=mask if mask is not None else np.ones(self.N,bool)
    d1=self.y[(self.v[self.g]==lev[0])&wt];d0=self.y[(self.v[self.g]==lev[1])&wt]
    emit("associations",model=model,comparison=self.g,basis=form,scenario=tag or self.name,n=len(v),events=int(self.y[wt].sum()),n1=len(d1),deaths1=int(d1.sum()),n0=len(d0),deaths0=int(d0.sum()),centers=v.site.nunique() if db=='eICU' else 1,**self.contrast(mask=mask))
 def diagnostics(self,model,form):
    X=self.X;y=self.y;p=self.p
    h=np.sum((X @ self.inv)*X,axis=1)*p*(1-p)
    rp=(y-p)/np.sqrt(p*(1-p)*(1-h))
    cook=rp**2*h/(self.ncol*(1-h))
    vif=np.diag(np.linalg.inv(X.T@X/self.N))[1:]
    lik=np.sum(y*np.log(p)+(1-y)*np.log1p(-p))
    phi=(y-p)**2/(p*(1-p))
    k=self.ncol-1
    emit("model_diagnostics",model=model,comparison=self.g,basis=form,n=self.N,events=int(y.sum()),terms=k,events_per_df=y.sum()/k,rank=np.linalg.matrix_rank(X),columns=self.ncol,separation=self.sep,iterations=self.it,max_score=self.score,condition_number=np.linalg.cond(X),max_vif=vif.max(),max_vif_term=self.cols[1+np.argmax(vif)],highest_hat=h.max(),hat_above_2p=int(sum(h>2*self.ncol/self.N)),max_cook=cook.max(),cook_above_4n=int(sum(cook>4/self.N)),min_fit=p.min(),max_fit=p.max(),brier=np.mean((p-y)**2),pearson_df=phi.sum()/(self.N-self.ncol),aic=2*(self.ncol-lik),max_abs_std_resid=np.max(abs(rp)))
    if form!='linear':
        j=[i for i,k in enumerate(self.cols) if k.endswith('_rcs')]
        f0=cluster(self.infb[:,j],self.site)
        w=self.b[j]@np.linalg.solve(f0.T@f0,self.b[j])
        prob=chi2.sf(w,len(j)) if db!='eICU' else f.sf(w/len(j),len(j),self.G-1)
        emit("curvature",model=model,comparison=self.g,basis=form,df=len(j),wald=w,p_nonlinear=prob)
    if form=='linear':
        # exact case or cluster deletion for highest estimated perturbations
        a,u=self.risk(self.primary[0]);b,v=self.risk(self.primary[1]);effect=(a-b)*100
        ids=np.unique(self.site);z=np.abs(cluster(u-v,self.site).ravel())
        selected=ids if db=='eICU' else ids[np.argsort(z)[-12:]]
        rd=[]
        for k in selected:
            fit=Model(self.v[self.v.site.ne(k)],self.vars,self.g,diag=False)
            rd.append(fit.contrast()['rd'])
        emit('deletion',model=model,comparison=self.g,unit='hospital' if db=='eICU' else 'case',examined=len(rd),rd=effect,min_rd=min(rd),max_rd=max(rd),max_abs_change=max(abs(np.array(rd)-effect)))
def optimistic(m,model,draws=400):
 # Internal stability for a nuisance model. Refit with fixed preprocessing using subject or hospital bootstrap.
 y=m.y;X=m.X
 def est(beta):
    pred=X@beta
    a=scorefit(np.column_stack([np.ones(len(y)),pred]),y,fast=True)
    return a[1]
 groups,inv=np.unique(m.site,return_inverse=True);g=len(groups)
 slopes=[];bs=[];fail=0
 for _ in range(draws):
    w=rng.multinomial(g,np.full(g,1/g))[inv].astype(float)
    try:
        beta=scorefit(X,y,w,True)
        if abs(beta).max()>12:raise ValueError('unstable coefficient')
        slope=est(beta);p=expit(X@beta)
        bs.append(np.average((p-y)**2,weights=w)-np.mean((p-y)**2))
        slopes.append(slope)
    except (ValueError,np.linalg.LinAlgError):fail+=1
 brier=np.mean((y-m.p)**2)
 emit('optimism',model=model,comparison=m.g,attempts=draws,usable=len(slopes),failed_or_unstable=fail,adjusted_calibration_slope=np.mean(slopes),brier=brier,adjusted_brier=brier-np.mean(bs))
def cov_profile(raw,mask,model,label):
 x=raw[mask]
 variables=['age','female','dur','multi','nemax','nelast','nelastagent','surgop','infection','imv','hr','map','creat','lactate','plt','priorK','burden','lim','prevadm','op','vent','day','score']
 for col in variables:
    if col not in x:continue
    pair=[x[x.state.eq(k)][col].dropna() for k in [2,3]]
    if min(map(len,pair))<2:continue
    scale=np.sqrt(sum(y.var() for y in pair)/2)
    smd=(pair[1].mean()-pair[0].mean())/scale if scale>0 else np.nan
    for j,a in enumerate(pair):
        emit('profiles',model=model,target=label,variable=col,state=j+2,n=int(x.state.eq(j+2).sum()),valid=len(a),mean=a.mean(),sd=a.std(),p25=a.quantile(.25),median=a.median(),p75=a.quantile(.75),smd=smd)
def support(m,raw,model):
 z=m.v;sub=z.state.isin([2,3]);w=z[sub];c=w.state
 xs=np.column_stack([np.ones(len(w)),w[m.vars].to_numpy()])
 X,mm,ss=zscale(xs)
 yg=c.eq(3).to_numpy().astype(float)
 sep=check_sep(X,yg)
 assert sep=='none'
 beta,inv,p,it,sc=scorefit(X,yg)
 pred=expit(((np.column_stack([np.ones(len(z)),z[m.vars].to_numpy()])-mm)/ss)@beta)
 assert np.allclose(p,pred[sub])
 q=np.array([np.quantile(p[c==k],[.01,.50,.99]) for k in [2,3]])
 low=q[:,0].max();high=q[:,2].min()
 common=(pred>=low)&(pred<=high)
 both=sub&common
 sites=set(w.site[c==2])&set(w.site[c==3])
 sharing=z.site.isin(sites) if db=='eICU' else pd.Series(True,index=z.index)
 for i,k in enumerate([2,3]):
    mask=z.state.eq(k)
    emit('overlap',model=model,state=k,n=int(sum(mask)),events=int(z.y[mask].sum()),p01=q[i,0],median=q[i,1],p99=q[i,2],common_lo=low,common_hi=high,selected=int(sum(both&mask)),selected_events=int(z.y[both&mask].sum()),hospitals=z.site[mask].nunique() if db=='eICU' else 1,shared_hospitals=len(sites) if db=='eICU' else 1,shared_n=int(sum(sharing&mask)),shared_events=int(z.y[sharing&mask].sum()),meet_both=int(sum(both&sharing&mask)),all_A24_inside=int(common.sum()),all_A24_n=len(z),all_A24_shared=int(sharing.sum()),class_separation=sep,ps_iterations=it)
    counts,bins=np.histogram(pred[mask],bins=np.linspace(0,1,21))
    for j,n in enumerate(counts):emit('histogram',model=model,state=k,bin_left=bins[j],bin_right=bins[j+1],n=int(n),percent=n/sum(mask)*100)
 cov_profile(raw,sub,model,'observed_pair')
 cov_profile(raw,both,model,'central_overlap')
 m.store(model,tag='standardize_to_pair',mask=sub.to_numpy())
 m.store(model,tag='standardize_to_overlap',mask=both.to_numpy())
 for tag,mask in [('pair_only',sub),('pair_overlap',both)]:
    v=z[mask]
    try:
        h=Model(v,m.vars,label=tag)
        h.store(model)
        emit('restricted_fit',model=model,scenario=tag,n=len(v),events=int(v.y.sum()),df=h.ncol-1,separation=h.sep,iterations=h.it,valid=True)
    except (ValueError,np.linalg.LinAlgError) as err:
        emit('restricted_fit',model=model,scenario=tag,n=len(v),events=int(v.y.sum()),df=len(m.vars)+1,separation=str(err),valid=False)
 if db=='eICU':
    m.store(model,tag='standardize_to_shared',mask=(sharing&sub).to_numpy())
    h=Model(z[sharing],m.vars,label='shared_A24_refit')
    h.store(model)
    for which,subset in [('within_shared',sub&sharing),('within_shared_overlap',both&sharing)]:
        v=z[subset].copy()
        v=v[v.site.isin(v.groupby('site').state.nunique().loc[lambda x:x==2].index)]
        # Linear risk difference with hospital effects via demeaning, CR1 + t(G-1)
        n=len(v);g=v.site.nunique()
        xc=v[['state']+m.vars]
        X=(xc-xc.groupby(v.site).transform('mean')).to_numpy();y=(v.y-v.y.groupby(v.site).transform('mean')).to_numpy()
        R=np.linalg.matrix_rank(X);assert R==X.shape[1]
        inv=np.linalg.inv(X.T@X);beta=inv@X.T@y
        inf=(X*(y-X@beta)[:,None])@inv
        se=np.linalg.norm(cluster(inf[:,0],v.site))*np.sqrt((n-1)/(n-g-R))
        emit('within',model=model,scenario=which,sites=g,n=n,d=int(v.y.sum()),n3=int(sum(v.state==3)),d3=int(v[v.state==3].y.sum()),n2=int(sum(v.state==2)),d2=int(v[v.state==2].y.sum()),df=R,rd=beta[0]*100,lo=(beta[0]-t.ppf(.975,g-1)*se)*100,hi=(beta[0]+t.ppf(.975,g-1)*se)*100)


def other(z,adj):
 def test(v,vs,name,model='clinical',target='y'):
    for g in ['state','restart']:
        mask=v[vs].std()>0
        vars=[x for x in vs if mask[x]]
        assert v[vars].notna().all().all()
        try:
            m=Model(v,vars,g,name,target)
            if g=='state':assert {2,3}<=set(m.levels)
            m.store(model)
            emit('alternatives',model=model,comparison=g,scenario=name,n=len(v),deaths=int(m.y.sum()),terms=m.ncol-1,separation=m.sep,steps=m.it,valid=True)
        except (ValueError,np.linalg.LinAlgError) as err:
            emit('alternatives',model=model,comparison=g,scenario=name,n=len(v),deaths=int(v[target].sum()),valid=False,separation=str(err))
 if db=='SICdb':
    test(z,base+['score10'],'saps3','base')
    for nm in ['in_case','flag']:test(z,base,nm,'base',nm)
    test(z[z.missing_time==0],base,'known_time','base')
    return
 miss=['misshr','missmap','misscreat']+(['misslactate','missplt'] if db=='MIMIC-IV' else [])
 test(z[z[miss].sum(axis=1)==0],adj,'complete')
 test(z,adj+[k for k in miss if k not in adj],'extra_indicators')
 test(z[(z.restart==0)|(z.broad24==0)],adj,'no_broad_proxy')
 if db=='MIMIC-IV':
    test(z[z.clean==1],adj,'valid_clock')
    test(z,adj,'discharge_clock',target='alternative')
 else:
    zz=z.assign(delay=np.log2(1+z.maxgap/60),freq=np.log2(1+z.num/z.dur))
    test(zz,adj+['ll','misslactate','delay','freq'],'extended')
    for j,vs in [('base',base),('clinical',adj)]:
        for k in ['dense','repeat0']:test(z[z[k]==1],vs,k,j)
        test(z[z.conflict==0],vs,'remove_coincident',j)
        for k in ['g30','g120','direct']:
            x=z.copy()
            if k=='direct':x.loc[(x.state==3)&(x.direct==0),'state']=5.
            else:x['state']=x[k]
            assert (x.restart==(x.state!=1)).all()
            m=Model(x,vs,label=k);m.store(j)
    for h in [24,48]:
        q=z[z.score.notna()&(z.admHours>=h)]
        test(q,adj,'before_apache'+str(h));test(q,adj+['score10'],'after_apache'+str(h))
if __name__=='__main__':
 rng=np.random.default_rng(20261213)
 for db in ['MIMIC-IV','SICdb','eICU']:
    d=cohort(db);z,adj=design(db,d)
    for k in ['age10','duration']:
        x=z[k].to_numpy();knots=np.quantile(x,[.10,.50,.90])
        z[k+'_rcs']=rcs(x,knots)
        emit('knots',variable=k,p10=knots[0],p50=knots[1],p90=knots[2])
    for k in ['age','dur','multi','female','hr','map','creat','lactate','plt','score','nemax','nelast']:
        if k in d:
            for lvl,group in [('all',d)]+list(d.groupby('state')):
                emit('missing',variable=k,state=lvl,n=len(group),missing=group[k].isna().sum(),pct=group[k].isna().mean()*100)
    for model,vs in [('base',base)]+([('clinical',adj)] if db!='SICdb' else []):
        print(db,model,flush=True)
        for grp in ['state','restart']:
            for form,add in [('linear',[]),('age',['age10_rcs']),('duration',['duration_rcs']),('both',['age10_rcs','duration_rcs'])]:
                m=Model(z,vs+add,grp)
                m.store(model,form);m.diagnostics(model,form)
                if form=='linear':
                    optimistic(m,model)
                    if grp=='state':
                        support(m,d,model)
                        for k in m.levels:
                            ii=z.state==k
                            emit('vs_none',model=model,state=int(k),n=int(ii.sum()),events=int(z.y[ii].sum()),observed=z.y[ii].mean()*100,**m.contrast((k,1)))
    other(z,adj)
    for key,v in acc.items():pd.DataFrame(v).to_csv(O/(key+'.csv'),index=False)
 print('all complete',flush=True)
