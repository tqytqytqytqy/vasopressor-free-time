"""Independent score decomposition and integer-second sign boundary checks."""
from analyse import score_arrays, choose, POL, RUL, H, np, pd, save, histories

def audit(data):
    entry=choose(data,True)
    d,q,z=entry
    end=d.C.to_numpy()
    death=d.death_time.values
    first=d['first'].to_numpy()
    last=np.array([s[-1][1] for s in q])
    live=(~d.D&~d.U).to_numpy()
    active=first==end
    assert active.sum()==421
    assert np.all(first<=end)
    rows=[]
    for k in [7,28]:
        T=24*k*H
        premature=live&(end<=T)&(end-last>16*H)
        removal=((d.R-d['first']).between(4*H,24*H,inclusive='right')&(d.R<T)).to_numpy()
        assert not np.any(active&(premature|removal))
        assert not np.any((end-12*H*premature)<last)
        assert all(seg[0]==(0,ft) and (not drop or len(seg)>=2) for seg,ft,drop in zip(q,first,removal))
        a,_=score_arrays(entry,True,k,(0,12))
        for mode in ('zero','retain'):
            for pol in POL:
                for w in RUL:
                    for lag in [0,12]:
                        for rem in (False,True):
                            v=a[lag,rem,mode,pol,w]
                            base=a[0,False,mode,pol,w]
                            assert np.all(v[active]==base[active])
                            if pol=='observed':assert np.all(v[active]==0)
                            for i,(seg,ext) in enumerate(zip(q,z)):
                                cap=min(T,end[i]-lag*H*premature[i])
                                full=min(T,death[i]) if live[i] and pol!='observed' else cap
                                if mode=='zero' and death[i]<=T or first[i]>=T:
                                    assert v[i]==0
                                    continue
                                seg=seg[:1]+seg[1+int(rem and removal[i]):]
                                assert seg[0][0]==0 and seg[0][1]==first[i]
                                ii=seg+(ext if pol!='observed' else [])
                                bound=0;gaps=[]
                                for a0,b0 in ii:
                                    if a0>=full: break
                                    if a0-bound>=w*H:gaps.append((bound,a0))
                                    bound=max(b0,bound)
                                if full-bound>=w*H:gaps.append((bound,full))
                                accrued=sum(f-s for s,f in gaps)
                                if pol=='confirmed' and live[i] and cap<full:
                                    finish=min(full,ext[0][0]) if ext else full
                                    stop=seg[-1][1]
                                    if finish-stop>=w*H and cap-stop<w*H:
                                        assert (stop,finish) in gaps
                                        accrued-=finish-stop
                                assert abs(accrued-v[i]*H)<1.e-6
        rows.append(dict(days=k,n=len(q),no_prior_stop=active.sum(),no_stop_and_shift=(active&premature).sum(),no_stop_and_removal=(active&removal).sum(),shift_before_last_course_end=(end-12*H*premature<last).sum(),removed_initial_course=0,
                         eligible_earlier_exit=premature.sum(),eligible_earlier_exit_outside_landmark=(premature&~d.stopset).sum(),active_live=(active&live).sum(),active_linked_projection_positive_24h_n=(active&(a[0,False,'zero','linked',24]>0)).sum()))
    save("entry_audit",rows)
    print('Onset policy scores, first course and shift eligibility independently checked',flush=True)

def bounds(data):
    cohort=choose(data,False)
    d,q,z=cohort
    end=d.C.to_numpy().astype(int)
    last=np.array([s[-1][1] if s else 0 for s in q])
    live=(~d.D&~d.U).to_numpy()
    T=7*24*H
    valid=live&(end<=T)&(end-last>16*H)&(d.death_time>T).to_numpy()
    eligible=(d.R<=24*H).to_numpy()
    finish=np.array([min(T,t[0][0]) if t else T for t in z],dtype=int)
    a,_=score_arrays(cohort,False,7,(0,1,2,3,6,12))
    lag=np.arange(12*H+1)
    rows=[]
    for h in RUL:
        for pol in POL:
            y=a[0,True,'zero',pol,h]; x=a[0,False,'zero',pol,h]
            gain=int(np.rint(((y-x)*H).sum()))
            loss=[]
            for rem in [False,True]:
                ls=np.array([t[-1][1] if len(t)>int(rem and elig) else 0 for t,elig in zip(q,eligible)])
                L=end-ls
                ok=valid&(L>=h*H)
                k=(L[ok]-h*H+1)
                def csum(w):
                    return np.bincount(k,weights=w,minlength=len(lag))[:len(lag)].cumsum().astype('int64')
                if pol=='observed':
                    lost=(ok.sum()-csum(None))*lag+csum(L[ok])
                elif pol=='confirmed':
                    lost=csum((finish-ls)[ok])
                else:
                    lost=lag*0
                for test in (0,1,2,3,6,12):
                    direct=((a[0,rem,'zero',pol,h]-a[test,rem,'zero',pol,h])*H).sum()
                    assert abs(lost[test*H]-direct)<1e-6
                assert np.all(np.diff(lost)>=0)
                loss.append(lost)
            for n in (1,2,3):
                # Exact arithmetic on 0.1 probability increments.
                contrast=n*gain-(10-n)*loss[0]-n*loss[1]
                jj=np.nonzero(contrast<0)[0]
                i=jj[0] if len(jj) else None
                rows.append(dict(policy=pol,rule_h=h,p=n/10,first_negative_s=i,first_negative_h=i/H if i is not None else np.nan,
                           just_before_h=contrast[i-1]/(10*len(q)*H) if i is not None else np.nan,first_negative_mean_h=contrast[i]/(10*len(q)*H) if i is not None else np.nan))
    save('bounds',rows)
    print('Boundary calculations checked against direct scoring',flush=True)
if __name__=='__main__':
    d=histories()
    bounds(d)
    audit(d)
