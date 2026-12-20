from shared import *
from ingest import pressors,ino
sys.path.insert(0,str(root.parent/'proc'))
from context_marks import marks
def ivs():
    x=load('iv')
    x=x[x.rate.gt(0)&x.amount.gt(0)&x.ordercategorydescription.eq('Continuous Med')&x.statusdescription.isin(['FinishedRunning','Stopped','ChangeDose/Rate','Paused'])&x.endtime.gt(0)&x.endtime.gt(x.starttime)&x.starttime.lt(x.pid.map(c.endsec))].copy()
    x['a']=x.starttime.astype(int);x['b']=np.minimum(x.endtime,x.pid.map(c.endsec)).astype(int)
    x['ne']=x.itemid.eq(221906);x['other']=~x['ne']
    return x.sort_values(['pid','a','b'])
def episodes(x,gap):
    x=x.copy()
    prev=x.groupby('pid').b.cummax().groupby(x.pid).shift()
    x['gap']=x.a-prev
    x['block']=(x.gap.isna()|x.gap.gt(gap)).groupby(x.pid).cumsum()
    x['on']=np.maximum(0,x.b-np.maximum(x.a,prev.fillna(x.a))).astype(int)
    s=x.groupby(['pid','block'],as_index=False).agg(a=('a','min'),b=('b','max'),active=('on','sum'),hasne=('ne','max'),multi=('other','max'))
    s['span']=s.b-s.a
    assert s.span.ge(s.active).all() and s.active.gt(0).all()
    return s
def wil(y,n):
    z=1.959963985;p=y/n;v=1+z*z/n;r=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n));return [100*p,100*(p+z*z/(2*n)-r)/v,100*(p+z*z/(2*n)+r)/v]
def base(s):
    i=s[s.block.eq(1)&s.a.between(0,72*H,inclusive='left')&s.span.ge(6*H)&s.hasne].set_index('pid').rename(columns={'b':'T'})
    i=i.join(c[['endsec','dsec','dcsec','age','gender','hospital_expire_flag']])
    z=s[s.block.eq(2)].set_index('pid')
    i['R']=z.a;i['Rend']=z.b;i['Rspan']=z.span;i['Ractive']=z.active
    i['stopd']=i.endsec.eq(i.dsec)
    return i
def risk(i,h=4):
    return i[(i.endsec>i['T']+h*H)&~i.R.le(i['T']+h*H)].copy()
def flags(x):
    f=marks(x)
    f['narrow']=f.procedure|f.sedation
    return x.join(f)
def summarize(x,ref,h,t):
    end=x['T']+t*H
    r=x.R.le(end)
    lng=r&x.Rspan.ge(6*H)
    wk=x.endsec.le(end)&~r
    assert (r.sum()+wk.sum()+(~r&~wk).sum())==len(x)
    outrow=dict(rule=ref,h=h,until=t,n=len(x),restart=r.sum(),sustained=lng.sum(),sustained_on=(r&x.Ractive.ge(6*H)).sum(),sustained_within=(lng&(x.R+6*H).le(end)).sum(),unresolved=(r&~lng&x.Rend.eq(x.endsec)).sum(),death=(wk&x.stopd).sum(),exit=(wk&~x.stopd).sum(),ongoing=(~r&~wk).sum())
    for name,y in [('re',r),('long',lng)]:
        outrow.update(dict(zip([name+'_pct',name+'_low',name+'_high'],wil(y.sum(),len(x)))))
    for k in ['strict_prior','pre_only','narrow','broad']:
        if k in x:outrow['long_without_'+k]=(lng&~x[k]).sum()
    return outrow
def durations(x,s,iv):
    v=s[s.pid.isin(x.index)].copy()
    v['next']=v.groupby('pid').a.shift(-1)
    v['nextspan']=v.groupby('pid').span.shift(-1)
    limit=np.minimum(x.endsec,x['T']+168*H)
    v['censor']=v.pid.map(limit)
    v=v[v.b.lt(v.censor)].copy()
    v['finish']=np.minimum(v['next'].fillna(np.inf),v.censor)
    v['term']=np.select([v['next'].lt(v.censor),v.censor.lt(v.pid.map(x.endsec)),v.pid.map(x.stopd)],['restart','cap','death'],default='exit')
    v['hours']=(v.finish-v.b)/H
    y=pd.DataFrame(index=x.index)
    y['obs']=(limit-x['T'])/H
    # reconstruct actual union of drug intervals without filling gaps
    w=episodes(iv[iv.pid.isin(x.index)&iv.a.ge(iv.pid.map(x['T']))],0)
    w['hours']=(np.minimum(w.b,w.pid.map(limit))-w.a).clip(lower=0)/H
    y['actual_on']=w.groupby('pid').hours.sum().reindex(y.index,fill_value=0)
    y['actual_off']=y.obs-y.actual_on
    y['short_gaps_merged']=y.actual_off-v.groupby('pid').hours.sum()
    assert y.short_gaps_merged.min()>-1e-6
    for h in [4,12,24,48]:
        passed=v[v.hours.ge(h)]
        y['count_'+str(h)]=passed.groupby('pid').hours.sum().reindex(y.index,fill_value=0)
        # First qualifying start pretends subsequent support-free, to isolate endpoint convention
        y['first_'+str(h)]=(limit-passed.groupby('pid').b.min()).fillna(0)/H
        y['attained_'+str(h)]=y.index.isin(passed.pid).astype(int)
    y['first_delta']=y.first_4-y.first_24
    y['delta']=y.count_4-y.count_24
    y['delta48']=y.count_4-y.count_48
    g=v[v.hours.between(4,24,inclusive='left')].copy()
    for k in ['restart','cap','death','exit','long','unmarked','unmarkedlong']:
        if k=='unmarked':
            f=g[g.term.eq('restart')].copy()
            j=f[['pid','next','censor']].rename(columns={'next':'R','censor':'endsec'})
            j['endsec']=j.pid.map(x.endsec)
            # Multiple gap events per person, apply context matcher per gap in temporal order
            f['k']=f.groupby('pid').cumcount()
            f['flag']=False
            for _,index in f.groupby('k').groups.items():
                block=j.loc[index].set_index('pid')
                f.loc[index,'flag']=marks(block).broad.to_numpy()
            v1=f[~f.flag]
        elif k=='unmarkedlong':v1=f[~f.flag&f.nextspan.ge(6*H)]
        elif k=='long':v1=g[g.term.eq('restart')&g.nextspan.ge(6*H)]
        else:v1=g[g.term.eq(k)]
        y['due_'+k]=v1.groupby('pid').hours.sum().reindex(y.index,fill_value=0)
    assert np.allclose(y.delta,y[['due_restart','due_exit','due_death','due_cap']].sum(axis=1))
    assert (y.actual_off>=y.count_4-1e-7).all() and np.allclose(y.first_4,y.obs)
    assert (y.first_delta>=-1e-7).all()
    return y
def stats(y):
    rows=[];rng=np.random.default_rng(12122026)
    for k in y.columns:
        r=y[k].to_numpy();n=len(r)
        u=np.concatenate([r[rng.integers(0,n,(100,n))].mean(1) for j in range(20)])
        a,b=np.quantile(u,[.025,.975]);q=np.quantile(r,[.25,.5,.75])
        rows.append(dict(measure=k,n=n,mean=r.mean(),low=a,high=b,p25=q[0],p50=q[1],p75=q[2],positive=(r>1e-6).sum()))
    return pd.DataFrame(rows)
def run():
    ii=ivs();vv=ii[ii.itemid.isin(pressors)]
    rows=[];contexts=[];sens=[]
    for label,inp,gap in [('main',vv,30),('0min',vv,0),('60min',vv,60),('120min',vv,120),('common5',vv[~vv.itemid.isin([229709,229764])],30),('with_inotropes',ii,30)]:
        s=episodes(inp,gap*60)
        i=base(s);x=flags(risk(i))
        row=summarize(x,label,4,24)
        y=durations(x,s,inp)
        row.update(eligible=len(i),delta=y.delta.mean(),due_reuse=y.due_restart.mean(),due_reuse_long=y.due_long.mean(),due_clean_long=y.due_unmarkedlong.mean(),actual_on=y.actual_on.mean())
        sens.append(row)
        if label=='main':
            save(x,'main');save(y,'times')
            stats(y).to_csv(out/'hours.csv',index=False)
            for h,t in [(4,24),(4,48),(4,28),(6,30),(12,36),(24,48),(48,72)]:
                rows.append(summarize(x if h==4 else risk(i,h),label,h,t))
            for k in ['procedure','sedation','pre_only','strict_prior','narrow','broad','intubation','new_vent','or_proxy','intervention','other_emergency','coincide','sed_push','procedure_wide','sed_wide']:
                r=x.R.le(x['T']+24*H);l=r&x.Rspan.ge(6*H)
                contexts.append(dict(proxy=k,restart=(x[k]&r).sum(),n_restart=r.sum(),sustained=(x[k]&l).sum(),n_sustained=l.sum()))
            assert len(x)==3520 and row['restart']==815 and row['sustained']==496
            assert np.isclose(y.delta.mean(),7.204998,atol=.00001)
        print(label,row['n'],row['restart'],row['sustained'],row['long_without_broad'],row['delta'],flush=True)
    for name,a in [('windows',rows),('context',contexts),('sensitivity',sens)]:pd.DataFrame(a).to_csv(out/(name+'.csv'),index=False)
if __name__=='__main__':run()
