"""New quantitative sensitivity analyses. See README.md. No individual data are written."""
from cohorts import *
POL=('observed','confirmed','linked')
RUL=(4,24)
def save(name,rows):
    f=pd.DataFrame(rows)
    f.to_csv(out/(name+'.csv'),index=False,float_format='%.9f')
    return f
def choose(data,entry):
    d,v,a,m=data
    if entry:
        d=d.copy()
        idx=d.index
        seq=[v[i] for i in idx]
        more=[a[i] for i in idx]
    else:
        d=d.loc[m].copy()
        idx=m
        b=d['first'].astype('int64')
        def shift(t,k):return [(i-k,j-k) for i,j in t]
        seq=[shift(v[i][1:],k) for i,k in zip(idx,b)]
        more=[shift(a[i],k) for i,k in zip(idx,b)]
        d[['C','death_time','R','first']]=d[['C','death_time','R','first']].sub(b,axis=0)
    assert all(b>=s>0 or (s==0 and b>=s) for t in seq for s,b in t)
    return d,seq,more

def score(seq,c,cap,w,gate):
    # Integer-time scores. Restrict the crossing gap only at the index boundary.
    first=total=0
    for a,b in seq:
        end=min(a,cap)
        if end-first>=w and not (gate and first<=c<end and c-first<w):total+=end-first
        if end==cap:return total
        first=max(first,b)
    if cap-first>=w and not (gate and first<=c<cap and c-first<w):total+=cap-first
    return total

def score_arrays(inp,entry,days,lags):
    d,seg,after=inp
    C=d.C.astype('int64').values
    live=(~d.D&~d.U).values
    HZ=days*24*H
    death=d.death_time.values
    last=np.array([t[-1][1] if t else 0 for t in seg])
    assert (last<=C).all()
    off=live&(C<=HZ)&(C-last>16*H)
    if not entry and days==7: assert off.sum()==2057
    # Same deletion perturbation, indexed at first cessation, accounting for entry horizon.
    eligible=((d.R-d['first']).between(4*H,24*H,inclusive='right')&(d.R<HZ)).values
    assert all((not flag) or (len(t)>entry and t[int(entry)][0]==r) for t,flag,r in zip(seg,eligible,d.R))
    if not entry:assert eligible.sum()==815
    meta=dict(n=len(d),death_by_day=int((death<=HZ).sum()),eligible_closure=int(off.sum()),eligible_removal=int(eligible.sum()),overlap=int((off&eligible).sum()))
    arr={}
    for lag in lags:
        for rm in (False,True):
            raw=np.zeros((len(C),3,2),dtype=np.int64)
            for i,(seq,z,c0,u,flag,elig,f) in enumerate(zip(seg,after,C,live,off,eligible,death)):
                c=c0-lag*H*flag
                if rm and elig: seq=seq[:int(entry)]+seq[int(entry)+1:]
                assert not seq or seq[-1][1]<=c
                e=min(c,HZ)
                x=min(f,HZ) if u else e
                x=int(x)
                for j,h in enumerate(RUL):
                    raw[i,0,j]=score(seq,c,e,h*H,False)
                    raw[i,1,j]=score(seq+z,c,x,h*H,u)
                    raw[i,2,j]=score(seq+z,c,x,h*H,False)
                if lag==0 and not rm:
                    assert np.array_equal(raw[i,0,:],np.rint(np.array(sm.score(seq,e))[::2]*H))
                    assert np.array_equal(raw[i,2,:],np.rint(np.array(sm.score(seq+z,x))[::2]*H))
            assert (raw>=0).all() and (raw[:,:,0]>=raw[:,:,1]).all() and (raw<=HZ).all()
            assert (raw[:,1,:]>=raw[:,0,:]).all() and (raw[:,2,:]>=raw[:,1,:]).all()
            for mode in ('retain','zero'):
                val=raw.copy()
                if mode=='zero':val[death<=HZ]=0
                for j,pol in enumerate(POL):
                    for k,h in enumerate(RUL):
                        arr[lag,rm,mode,pol,h]=val[:,j,k]/H
                        if lag and (pol=='linked' or (pol=='confirmed' and h==4)):
                            assert np.array_equal(val[:,j,k]/H,arr[0,rm,mode,pol,h])
    return arr,meta

def win(z,a):
    v=np.sort(a)
    return (np.searchsorted(v,z,'left')+np.searchsorted(v,z,'right')).mean()*50/len(v)
def effects(a,meta,days,entry,lags):
    rows=[]
    for mode in ('retain','zero'):
      for pol in POL:
        for h in RUL:
          v=a[0,False,mode,pol,h]
          for lag in lags:
            x=a[lag,False,mode,pol,h]
            y=a[lag,True,mode,pol,h]
            assert np.all(y>=x)
            win0,win1=win(x,v),win(y,v)
            for p in (0,.1,.2,.3):
                shift=(x-v).mean()+p*(y-x).mean()
                rows.append(dict(origin='start' if entry else 'stop',days=days,**meta,mode=mode,policy=pol,rule_h=h,lag_h=lag,p=p,baseline_h=v.mean(),mean_diff_h=shift,win_pct=(1-p)*win0+p*win1))
    return rows

def monte(arr):
    # Round 2 sample stream, including the column order of the original cohort.
    tags=[];base=[];left=[];right=[]
    for mode in ('retain','zero'):
        for pol in POL:
            for h in RUL:
                for label,lag,p in [('unchanged',0,0),('remove',0,.3),('earlier',12,0),('both',12,.3)]:
                    b=arr[0,False,mode,pol,h]
                    x=arr[lag,False,mode,pol,h]
                    y=arr[lag,bool(p),mode,pol,h]
                    base.append(b);left.append(x);right.append(y)
                    tags.append(dict(days=7,exit=pol,mortality=mode,scenario=label,rule=str(h),truth=((1-p)*x+p*y-b).mean(),target=p*(arr[0,True,mode,pol,h]-b).mean()))
    def mat(a):
        x=np.column_stack(a)
        return np.hstack([x,x**2])
    def simple(m):
        lut={};idx=[];keys=[]
        for j in range(m.shape[1]):
            tag=m[:,j].tobytes()
            if tag not in lut:keys.append(j);lut[tag]=len(keys)-1
            idx.append(lut[tag])
        return np.ascontiguousarray(m[:,keys]),np.array(idx)
    def mult(s,v):return (v@s[0])[:,s[1]]
    def sums(a,k):
        x,y=np.split(a,2,axis=1)
        return x/k,np.maximum(0,(y-x*x/k)/(k-1))
    b0,b1,b2=map(mat,[base,left,right])
    tables=[simple(z) for z in [b0,b1,b2-b1]]
    rows=[]
    for k in (100,250,500,2000):
        rng=np.random.default_rng(20261214+k);buf=[];t=100
        offsets=np.arange(t)[:,None]*3520
        for i in range(100):
            cidx=rng.integers(0,3520,size=(t,k))+offsets
            eidx=rng.integers(0,3520,size=(t,k))+offsets
            delete=rng.random((t,k))<.3
            def weights(ids):return np.bincount(ids.ravel(),minlength=3520*t).reshape(t,3520).astype(float)
            wc=weights(cidx);wm=weights(eidx);wd=weights(eidx[delete])
            cr,cv=sums(mult(tables[0],wc),k)
            mr,mv=sums(mult(tables[1],wm)+mult(tables[2],wd),k)
            buf.append(np.stack([mr-cr,np.sqrt((cv+mv)/k)],axis=2))
        vals=np.concatenate(buf)
        for j,r in enumerate(tags):
            est=vals[:,j,0];z=1.959964*vals[:,j,1]
            mean=est.mean();se=est.std()/100
            assert abs(mean-r['truth'])<5*se
            fac=np.mean(np.abs(est)>z)
            row=dict(n_arm=k,**r,mc_mean=mean,mc_se=se,exclude0_pct=100*fac,below0_pct=100*np.mean(est<-z),above0_pct=100*np.mean(est>z),se_excl_pp=np.sqrt(fac*(1-fac)),coverage_assigned=100*np.mean(np.abs(est-r['truth'])<=z),coverage_original=100*np.mean(np.abs(est-r['target'])<=z))
            assert abs(row['below0_pct']+row['above0_pct']-row['exclude0_pct'])<1.e-8
            rows.append(row)
    val=pd.DataFrame(rows)
    keys=['n_arm','days','exit','mortality','scenario','rule']
    old=pd.read_csv(prior/'sim/monte.csv')
    old=old[(old.days==7)&(old.rule!='interaction')&(old.exit!='assume_off')]
    both=old.merge(val,on=keys,validate='1:1')
    assert len(both)==64
    for col in set(old.columns)-set(keys):
        assert np.max(abs(both[col+'_x']-both[col+'_y']))<1.e-7
    save('monte_size',rows)
    print('All legacy 7-day Monte Carlo estimates reproduced across 64 rows',flush=True)


def verify(s):
    x=s[s.origin.eq('stop')&s.days.eq(7)]
    orig=pd.read_csv(prior/'bridge/bridge_contrasts.csv').rename(columns={'shift_h':'lag_h','remove_p':'p','reference_mean_h':'baseline_h'})
    chk=orig.merge(x[x['mode'].eq('zero')],on=['rule_h','policy','lag_h','p'])
    assert len(chk)==24
    for col in ['mean_diff_h','win_pct','baseline_h']:
        assert abs(chk[col+'_x']-chk[col+'_y']).max()<1e-7
    base=pd.read_csv(prior/'sim/perturbation.csv').rename(columns={'closure_h':'lag_h','remove_p':'p','rule':'rule_h','mortality':'mode','exit':'policy','mean_diff':'mean_diff_h'})
    ref=base.merge(x,on=['rule_h','policy','lag_h','p','days','mode'])
    assert len(ref)==96
    for col in ['mean_diff_h','win_pct','overlap','eligible_closure']:
        assert abs(ref[col+'_x']-ref[col+'_y']).max()<1e-7
    print('Verified 24 bridge and 96 perturbation benchmarks',flush=True)

def run(data):
    lags=range(13)
    stop=choose(data,False)
    a,meta=score_arrays(stop,False,7,lags)
    grid=pd.DataFrame(effects(a,meta,7,False,lags))
    verify(grid)
    save('grid',grid)
    drop=a[0,False,'zero','confirmed',24]-a[12,False,'zero','confirmed',24]
    assert (drop>=0).all() and (drop>0).sum()==545 and abs(drop.mean()-24.714180871)<1e-8
    print('Loss decomposition',round(drop[drop>0].mean(),5),round(drop.mean(),5),flush=True)
    monte(a)
    start=choose(data,True)
    grid2=[];tables=[]
    for days in (7,28):
        a,meta=score_arrays(start,True,days,(0,12))
        grid2+=effects(a,meta,days,True,(0,12))
        rng=np.random.default_rng(20261216+days)
        rows=[];values=[]
        for mode in ('retain','zero'):
            for pol in POL:
                y=a[0,False,mode,pol,4];z=a[0,False,mode,pol,24]
                rows.append(dict(days=days,**meta,mode=mode,policy=pol,score4_h=y.mean(),score24_h=z.mean(),mean_diff_h=(y-z).mean(),n_changed=(y!=z).sum()))
                values.append(y-z)
        b=np.column_stack(values)
        k=len(b)
        boots=np.concatenate([np.array([np.bincount(row,minlength=k) for row in rng.integers(0,k,(100,k))])@b/k for _ in range(30)])
        for row,p in zip(rows,np.quantile(boots,[.025,.975],axis=0).T):
            tables.append(dict(**row,lo=p[0],hi=p[1]))
    save('start_perturbation',grid2)
    save('start_scores',tables)
    print('Start cohort completed',flush=True)
if __name__=='__main__':
    if 'data' not in globals():data=histories()
    run(data)
