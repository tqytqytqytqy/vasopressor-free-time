"""SICdb timing and endpoint checks. Exactly one eligible course per person. Source-level aggregate outputs."""
from source import *
from math import sqrt
def wilson(y,n):
    z=1.95996398454
    p=y/n
    mid=p+z*z/(2*n);delta=z*sqrt(p*(1-p)/n+z*z/(4*n*n));u=100/(1+z*z/n)
    return [100*p,(mid-delta)*u,(mid+delta)*u]
def aggregate(v,label,group=''):
    return dict(scenario=label,group=group,n=len(v))
def courses(m,g):
    n=m.copy()
    n['ne']=n.DrugID.eq(1562)
    n['target']=n.DrugID.ne(1562)
    before=n.groupby('i').e.cummax().groupby(n.i).shift()
    n['new']=before.isna()|(n.t-before).gt(g)
    n['gap']=(n.t-before).clip(lower=0).where(~n.new,0).astype('int64')
    n['num']=n.groupby('i').new.cumsum()
    s=n.groupby(['i','num'],as_index=False,sort=False).agg(a=('t','min'),b=('e','max'),gaps=('gap','sum'),ne=('ne','max'),multi=('target','max'))
    s['span']=s.b-s.a;s['on']=s.span-s.gaps
    assert s.on.gt(0).all()
    for k in ['a','b','span','on','ne','multi']:
        s['next_'+k]=s.groupby('i')[k].shift(-1)
    return s
def first(c,s,label):
    u=s[s.num.eq(1)&s.a.between(0,72*H,inclusive='left')].set_index('i')
    vals=[len(c),len(u),int(u['ne'].sum())]
    z=u[u['ne']&u.span.ge(6*H)].join(c)
    vals+=[len(z),int(z.multi.sum()),int(z.b.lt(z.cut).sum())]
    z=z[z.b.lt(z.cut)].copy()
    z['R']=(z.next_a-z.b).fillna(np.inf)
    z['C']=z.cut-z.b;z['D']=z.death-z.b
    z['re24']=z.R.le(24*H)
    z['d7']=z.D.gt(24*H)&z.D.le(24*8*H)
    z['d7h']=z.d7&z.HospitalDischargeType.eq(3130)
    z['d7src']=z.d7&z.died
    z['op']=z.HeartSurgeryBeginOffset.notna()&(z.HeartSurgeryBeginOffset-z.ICUOffset).le(z.next_a+H)&(z.HeartSurgeryEndOffset-z.ICUOffset).ge(z.next_a-H)
    z['deathflag_notime']=(z.DischargeState.eq(2215)|z.HospitalDischargeType.eq(3130))&z.death.isna()
    return z,dict(zip(['scenario','cases','start72','start72_ne','span6','multi','stopped'],[label]+vals))
def risk(z,label):
    rows=[]
    for h,j in [(4,24),(4,48),(4,28),(6,30),(12,36),(24,48),(48,72)]:
        a=z[(z.C>h*H)&(z.R>h*H)].copy()
        a['restart']=a.R.le(j*H)
        a['prolonged']=a.restart&a.next_span.ge(6*H)
        a['actual6']=a.restart&a.next_on.ge(6*H)
        a['prolonged_confirmed_by_end']=a.prolonged&a.R.le((j-6)*H)
        a['short_unresolved']=a.restart&~a.prolonged&a.next_b.eq(a.cut)
        a['short_observed']=a.restart&~a.prolonged&~a.short_unresolved
        a['death_first']=~a.restart&a.C.le(j*H)&a.died
        a['exit_first']=~a.restart&a.C.le(j*H)&~a.died
        a['open_no_restart']=~a.restart&a.C.gt(j*H)
        a['ne_again']=a.restart&a.next_ne.eq(True)
        a['other_only']=a.restart&~a.ne_again
        assert a[['restart','death_first','exit_first','open_no_restart']].sum(axis=1).eq(1).all()
        assert a[['prolonged','short_unresolved','short_observed']].sum(axis=1).eq(a.restart).all()
        r=dict(scenario=label,off_h=h,until_h=j,n=len(a))
        for k in ['restart','prolonged','actual6','prolonged_confirmed_by_end','short_unresolved','short_observed','death_first','exit_first','open_no_restart','ne_again','other_only','deathflag_notime']:
            r[k]=int(a[k].sum())
            if k in ['restart','prolonged']:
                r.update(dict(zip([k+'_pct',k+'_low',k+'_high'],wilson(r[k],len(a)))))
        rows.append(r)
    return rows
def paired(s,strict,base,label,duration=168):
    # s and strict are positive course tables with scenario-specific gaps and gaps=0, respectively
    w=base.copy()
    w['endobs']=np.minimum(w.cut,w.b+duration*H)
    w['obsh']=w.endobs-w.b
    q=s[s.i.isin(w.index)&s.b.lt(s.i.map(w.endobs))].copy()
    nxt=q.next_a.fillna(np.inf)
    q['off']=(np.minimum(nxt,q.i.map(w.endobs))-q.b).astype('int64')
    assert q.off.gt(0).all()
    for k in [4,12,24,48]:
        w['h'+str(k)]=q.off.where(q.off.ge(k*H),0).groupby(q.i).sum()
    w['d424']=w.h4-w.h24
    w['d448']=w.h4-w.h48
    w['d424_closed']=q.off.where(q.off.ge(4*H)&q.off.lt(24*H)&nxt.lt(q.i.map(w.endobs)),0).groupby(q.i).sum()
    w['d424_terminal']=w.d424-w.d424_closed
    w['d424_death']=w.d424_terminal.where(w.died&w.cut.le(w.b+duration*H),0)
    w['d424_exit']=w.d424_terminal.where(~w.died&w.cut.le(w.b+duration*H),0)
    w['d424_limit']=w.d424_terminal.where(w.cut.gt(w.b+duration*H),0)
    assert (w.d424_death+w.d424_exit+w.d424_limit).eq(w.d424_terminal).all()
    a=strict[strict.i.isin(w.index)&strict.a.gt(strict.i.map(w.b))&strict.a.lt(strict.i.map(w.endobs))]
    w['retreat']=(np.minimum(a.b,a.i.map(w.endobs))-a.a).groupby(a.i).sum().reindex(w.index,fill_value=0)
    w['free']=w.obsh-w.retreat
    assert (w.free>=w.h4).all() and w.h4.ge(4*H).all() and (w.d424_terminal>=0).all()
    return w
def summarize_pair(w,label,duration,boot=True):
    r=dict(scenario=label,duration=duration,n=len(w),complete168=int(w.obsh.eq(duration*H).sum()),exit_early=int((w.obsh.lt(duration*H)&~w.died).sum()),death_early=int((w.obsh.lt(duration*H)&w.died).sum()))
    rng=np.random.default_rng(30872)
    if boot:idx=rng.integers(len(w),size=(3000,len(w)),dtype=np.int32)
    for v in ['obsh','free','h4','h12','h24','h48','d424','d448','d424_closed','d424_terminal','d424_death','d424_exit','d424_limit','retreat']:
        x=w[v].to_numpy()/H
        r[v+'_mean']=x.mean()
        if v.startswith('d') or v=='retreat':
            r[v+'_n']=int((x>0).sum());r[v+'_pct']=100*(x>0).mean();r[v+'_n6']=int((x>=6).sum());r[v+'_n24']=int((x>=24).sum())
            if boot:
                r[v+'_lo'],r[v+'_hi']=np.percentile(x[idx].mean(axis=1),[2.5,97.5])
    return r
def mortality(z,label):
    # eligible after 4h, then require observing through the 24h group-assignment cutoff
    q=z[z.C.gt(24*H)].copy()
    rows=[]
    for k,d in q.groupby('re24'):
        row=dict(scenario=label,any_restart=int(k),n=len(d),death7=int(d.d7.sum()),hospital_flag_and_death7=int(d.d7h.sum()),before_source_end=int(d.d7src.sum()),flag_missing_time=int(d.deathflag_notime.sum()),hospital_type_missing=int(d.HospitalDischargeType.isna().sum()),saps3=int(d.saps3.median()))
        row.update(dict(zip(['pct','low','high'],wilson(int(d.d7.sum()),len(d)))))
        rows.append(row)
    return rows
def analyze(c,m,p):
    m=m[m.DrugID.isin(press)]
    strict=courses(m,0);flows=[];counts=[];pairs=[];mort=[]
    out={}
    for g in [1800,0,3600,7200]:
        tag=f'gap{g//60}'
        s=courses(m,g) if g else strict
        z,f=first(c,s,tag);rows=risk(z,tag)
        a=z[z.C.gt(4*H)&z.R.gt(4*H)].copy()
        w=paired(s,strict,a,tag)
        pairs.append(summarize_pair(w,tag,168,g==1800))
        if g==1800:
            pairs.append(summarize_pair(paired(s,strict,a,tag,48),tag,48))
        flows.append(f);counts+=rows;mort+=mortality(a,tag)
        out[g]=(z,w)
    for data,key in [(flows,'flow'),(counts,'counts'),(pairs,'paired'),(mort,'mortality')]:
        d=pd.DataFrame(data).round(5);d.to_csv(O/(key+'.csv'),index=False)
        v=d[d.scenario.eq('gap30')]
        if key=='paired':v=v[['duration','n','complete168','exit_early','death_early','obsh_mean','h4_mean','h24_mean','d424_mean','d424_n','d424_closed_mean','d424_terminal_mean','retreat_mean','retreat_n']]
        print(v.to_string(index=False))
    return out
if __name__=='__main__':analyze(*source())
