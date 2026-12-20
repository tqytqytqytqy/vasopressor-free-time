"""New sensitivity analysis. Keep the original eligibility for each perturbation.
MIMIC-IV, seven days, recorded death through day 7 assigned zero, 4 or 24 h confirmation.
Run only within the licensed local environment. No patient-level outputs.
"""
import os,sys,contextlib,io
from pathlib import Path
os.umask(0o077)
sys.dont_write_bytecode=True
import numpy as np, pandas as pd
source=Path(os.environ['PRIOR_ROOT'])
sys.path.insert(0,str(source/'score'))
out=Path(os.environ['VASO_OUT'])
H=3600;T=168*H
with contextlib.redirect_stdout(io.StringIO()):
    import score_matrix as sm
    d,iv,post,_=sm.setup('MIMIC-IV')
N=len(d)
def integer(x):
    assert int(x)==x
    return int(x)
def seconds(z):return [(integer(a),integer(b)) for a,b in z]
v=[seconds(iv[i]) for i in d.index]
after=[seconds(post[i]) for i in d.index]
end=d.C.values.astype('int64')
assert np.array_equal(end,d.C.values)
last=np.array([max([b for a,b in x]+[0]) for x in v])
assert np.all(end>=last)
restart=(d.R<=24*H).to_numpy()
live=(~d.D&~d.U).to_numpy()
death=(d.death_time<=T).to_numpy()
can=live&(end<=T)&(end-last>16*H)
assert (N,can.sum(),restart.sum(),(restart&can).sum())==(3520,2057,815,325)
assert np.all(d.R.values==[x[0][0] if x else np.inf for x in v])
print('MIMIC-IV aggregate selection and raw time resolution validated',flush=True)

def calculate(episodes,limit,w,gate=None):
    """Seconds. For a gated analysis ignore only the spanning interval lacking prior confirmation.
    Later treatment ends can open new intervals under the same linked scoring as before.
    """
    prev=0
    result=0
    def points(start,stop):
        if stop-start<w:return 0
        if gate is not None and start<=gate<stop and gate-start<w:return 0
        return stop-start
    for a,b in episodes:
        if a>=limit:break
        result+=points(prev,a)
        prev=max(prev,b)
    result+=points(prev,limit)
    return result

def validate(a,b,c,live,w,obs,full,gated):
    # Independent calculations from the original scoring module and subtraction.
    j=0 if w==4*H else 2
    e=T if live else min(T,c)
    assert round(sm.score(a,min(T,c))[j]*H)==obs
    assert round(sm.score(a+b,e)[j]*H)==full
    last=max([y for x,y in a]+[0])
    omitted=0
    if live and c<T and c-last<w:
        stretch=min([r for r,s in b]+[T])-last
        if stretch>=w:omitted=stretch
    assert full-omitted==gated
    assert 0<=obs<=gated<=full<=T

# Each subject contributes both removal branches, before and after truncation.
A={}
for h in [4,24]:
    w=h*H
    for shift in [0,12]:
        for rem in [False,True]:
            arr=np.zeros((N,3),dtype=np.int64)
            for i in range(N):
                if death[i]:continue
                r=v[i][int(rem and restart[i]):]
                later=after[i]
                c=end[i]-int(can[i])*shift*H
                assert c>4*H and (not r or r[-1][1]<=c)
                e=T if live[i] else min(T,c)
                obs=calculate(r,min(T,c),w)
                projected=calculate(r+later,e,w)
                g=calculate(r+later,e,w,c if live[i] else None)
                validate(r,later,c,live[i],w,obs,projected,g)
                arr[i]=[obs,g,projected]
            for k,label in enumerate(['observed','confirmed','linked']):A[h,label,shift,rem]=arr[:,k]

def probability(x,r):
    """All N×N cross-arm comparisons, one half for tied integer-second scores."""
    values,bins=np.unique(r,return_counts=True)
    dist=bins.cumsum()
    score=0
    for val,n in zip(*np.unique(x,return_counts=True)):
        j=np.searchsorted(values,val)
        score+=n*(2*(dist[j-1] if j>0 else 0)+(bins[j] if j<len(values) and values[j]==val else 0))
    return score*50/(N*N)
def average(x,y,p10):return (x*(10-p10)+y*p10)/10
base=pd.read_csv(source/'sim/perturbation.csv')
rows=[]
for h in [4,24]:
    for label in ['observed','confirmed','linked']:
        ref=A[h,label,0,False]
        for shift in [0,12]:
            x=A[h,label,shift,False];y=A[h,label,shift,True]
            assert np.all((y>=x)|(end<w))  # linked gap can lengthen before confirmation at an exit before hour 24
            for p in [0,3]:
                score=average(x,y,p)
                delta=(score-ref).mean()/H
                win=average(probability(x,ref),probability(y,ref),p)
                if label!='confirmed':
                    r=base.query("exit==@label and days==7 and mortality=='zero' and rule==@h and closure_h==@shift and remove_p==@p/10")
                    assert len(r)==1
                    assert abs(r.iloc[0].mean_diff-delta)<1e-8
                    assert abs(r.iloc[0].win_pct-win)<1e-8
                if p==shift==0:
                    assert delta==0 and win==50
                if h==4 and label=='confirmed':
                    assert np.array_equal(x,ref)
                    assert np.array_equal(y,A[h,label,0,True])
                rows.append(dict(rule_h=h,policy=label,shift_h=shift,remove_p=p/10,n=N,reference_mean_h=ref.mean()/H,modified_mean_h=score.mean()/H,mean_diff_h=delta,win_pct=win))
print('All 16 observed and linked benchmark rows reproduced for means and rank probabilities',flush=True)
# Decompose time lost when observation alone ends earlier, gross and net of confirmations.
loss=[]
for h in [4,24]:
    for rem in [False,True]:
        span0=np.array([end[i]-max([b for a,b in v[i][int(rem and restart[i]):]]+[0]) for i in range(N)])
        span1=span0-can*(12*H)
        pre=can&(span0>=h*H)
        new=pre&(span1<h*H)
        miss=can&(span1<h*H)
        raw=12*H*(pre&~death)
        extra=span1*(new&~death)
        difference=A[h,'observed',0,rem]-A[h,'observed',12,rem]
        greater=A[h,'confirmed',0,rem]-A[h,'confirmed',12,rem]
        assert np.array_equal(difference,raw+extra)
        assert np.all(greater>=0) and np.all(greater[~new]==0)
        assert np.array_equal(A[h,'linked',0,rem],A[h,'linked',12,rem])
        loss.append(dict(rule_h=h,remove_p=int(rem),n_total=N,eligible=can.sum(),eligible_no_recorded_death=(can&~death).sum(),
                         pre_unconfirmed=(can&~pre).sum(),post_unconfirmed=miss.sum(),post_unconfirmed_pct=100*miss.sum()/can.sum(),
                         newly_unconfirmed=new.sum(),newly_unconfirmed_pct=100*new.sum()/can.sum(),
                         pre_confirmed_no_recorded_death=(pre&~death).sum(),post_unconfirmed_no_recorded_death=(miss&~death).sum(),
                         newly_unconfirmed_no_recorded_death=(new&~death).sum(),omitted_observation_h=raw.mean()/H,extra_confirmation_loss_h=extra.mean()/H,
                         observed_total_loss_h=difference.mean()/H,confirmed_projection_total_loss_h=greater.mean()/H))
L=pd.DataFrame(loss)
for h in [4,24]:
    x=L[L.rule_h==h].iloc[0]
    y=L[L.rule_h==h].iloc[1]
    L.loc[len(L)]=average(x,y,3)
for x in [pd.DataFrame(rows),L]:
    name='bridge_contrasts.csv' if 'policy' in x.columns else 'bridge_components.csv'
    x.to_csv(out/name,index=False,float_format='%.9f')
print('Boundary gate, death, course removal and time-loss partitions validated')


# Diagnostic variant only: preserve the linked assumption for infusions ending exactly at exit.
# Distinguish the fifth-round projection from changing confirmation at the boundary.
audit=[]
for h in [4,24]:
    w=h*H
    for shift in [0,12]:
        for rem in [False,True]:
            S=end-can*(shift*H)
            last1=np.array([max([b for a,b in v[i][int(rem and restart[i]):]]+[0]) for i in range(N)])
            active=(S==last1)&live&(S<T)
            short=(S>last1)&(S-last1<w)&live&(S<T)
            if h==4:
                assert np.all(~can|(S-last1>w))
                assert not (can&short).any()
            g=A[h,'confirmed',shift,rem];p=A[h,'linked',shift,rem]
            assert np.all((p==g)|active|short)
            assert not (can&active).any()
            A[h,'active',shift,rem]=np.where(active,p,g)
            A[h,'positive',shift,rem]=np.where(active,g,p)

    # Gate vs linked decomposition, including non-shifted histories where one course is erased.
    y=A[h,'linked',0,False]-A[h,'confirmed',0,False]
    x=A[h,'linked',0,True]-A[h,'confirmed',0,True]
    assert np.all((y>=x)|(end<w))  # linked gap can lengthen before confirmation at an exit before hour 24
    ix=(y!=x)
    assert np.all(~ix|((np.array(list(map(len,v)))==1)&restart&live&(~death)&(end<T)&(end-last<w)))
    if h==4:
        assert np.all(~ix|~can)
        assert np.all(x[ix]==0)
        assert np.array_equal(y,A[h,'linked',12,False]-A[h,'confirmed',12,False])
        assert np.array_equal(x,A[h,'linked',12,True]-A[h,'confirmed',12,True])
    for label in ['linked','active','positive','confirmed']:
        ref=A[h,label,0,False]
        for shift in [0,12]:
            s=A[h,label,shift,False]
            b=A[h,label,shift,True]
            delta=average(s,b,3)-ref
            theta=average(probability(s,ref),probability(b,ref),3)
            change=average(A[h,'linked',shift,False],A[h,'linked',shift,True],3)-A[h,'linked',0,False]
            correction=delta-change
            if h==4:assert np.all(correction[can]==0)
            audit.append(dict(rule_h=h,policy=label,shift_h=shift,remove_p=.3,n=N,reference_mean_h=ref.mean()/H,mean_diff_h=delta.mean()/H,win_pct=theta,
                    additional_change_vs_linked_h=correction.mean()/H,
                    contribution_not_shift_eligible_h=(correction*~can).mean()/H,
                    contribution_eligible_h=(correction*can).mean()/H))
    for condition in [end==last,end>last]:
        qty=(.3*(y-x)*condition).mean()/H
        print('rule',h,'boundary-only' if np.array_equal(condition,end==last) else 'short-positive','overall mean effect of applying gate to this type, removal only',round(qty,9))
pd.DataFrame(audit).to_csv(out/'bridge_checks.csv',index=False,float_format='%.9f')
print('Policy differences by shift eligibility, last-course status and active-at-exit assumption verified')
