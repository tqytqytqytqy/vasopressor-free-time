"""Retrospective MIMIC-IV course entry and cessation risk sets. No individual outputs."""
import contextlib, io, os, sys
from pathlib import Path
from collections import defaultdict
os.umask(0o077)
sys.dont_write_bytecode=True
import pandas as pd, numpy as np
prior=Path(os.environ['PRIOR_ROOT'])
out=Path(os.environ['VASO_OUT'])
sys.path.insert(0,str(prior/'score'))
with contextlib.redirect_stdout(io.StringIO()):
    import score_matrix as sm
H=3600

def histories():
    # First admission, age, start times, observation boundaries as in the original cohort.
    q=sm.link.cohort.set_index('patient_id')
    q=q[q.age.ge(25)&q.hospital_age.ge(25)&q.clock_valid.eq(1)].copy()
    q['endsec']=np.rint(np.fmin(q.icu_end_h,q.death_h)*H)
    q['dcsec']=np.rint(q.hospital_end_h*H)
    q['dsec']=np.rint(q.death_h*H)
    codes=[221906,221289,221662,221749,222315,229617,229630,229631,229632,229709,229764]
    v=pd.read_pickle(sm.cp.base/'main/private/iv.bin')
    v=v.loc[v.pid.isin(q.index)&v.itemid.isin(codes)&v.endtime.gt(v.starttime)&v.endtime.gt(0)&v.amount.gt(0)&v.rate.gt(0)&v.ordercategorydescription.eq('Continuous Med')&v.statusdescription.isin(['FinishedRunning','Stopped','ChangeDose/Rate','Paused'])].copy()
    v=v[v.starttime.lt(v.pid.map(q.endsec))].sort_values(['pid','starttime','endtime'])
    v['endtime']=np.minimum(v.endtime,v.pid.map(q.endsec))
    v['ne']=v.itemid.eq(221906)
    prev=v.groupby('pid').endtime.cummax().groupby(v.pid).shift()
    v['seq']=(prev.isna()|(v.starttime-prev).gt(1800)).groupby(v.pid).cumsum()
    seg=v.groupby(['pid','seq'],as_index=False).agg(a=('starttime','min'),b=('endtime','max'),ne=('ne','max'))
    f=seg[seg.seq.eq(1)&seg["ne"]&seg.a.between(0,72*H,inclusive='left')&(seg.b-seg.a).ge(6*H)].set_index('pid')
    assert len(f)==6035
    f=f.join(q)
    f['restart']=seg[seg.seq.eq(2)].set_index('pid').a
    f.restart=f.restart.fillna(np.inf)
    d=pd.DataFrame(dict(C=f.endsec-f.a,D=f.endsec.eq(f.dsec),U=f.dsec.gt(f.dcsec)&f.endsec.eq(f.dcsec),expire=f.hospital_expire_flag.eq(1),first=f.b-f.a,R=f.restart-f.a))
    d['stopset']=d.C.gt(d['first']+4*H)&d.R.gt(d['first']+4*H)
    m,_,t=sm.cp.mimic()
    assert len(m)==d.stopset.sum()==3520 and d[d.stopset].index.isin(m.index).all()
    a=d.loc[m.index]
    assert np.array_equal(a.C-a['first'],m.C)
    assert np.array_equal(a.R-a['first'],m.R.fillna(np.inf))
    assert all((a[c]==m[c]).all() for c in ['expire','D','U'])
    assert np.array_equal(t,f.loc[m.index,'b'])
    print('Rebuilt 6035 and matched 3520 landmark histories, start to first stop ≥6 h',flush=True)
    # Use original later same-admission ICU linkage relative to entry. For 7-day restart
    # analysis, later infusions beyond 28 days from entry are immaterial only if all
    # histories start their 7-day follow-up by day 21. Instead link from first stop
    # to cover both horizons for every history, including lengthy courses.
    d['C']-=d['first']
    post,_=sm.linked_mimic(d,f.b)
    d['death_time']=np.minimum(d.death_time.fillna(np.inf),d.C.where(d.D,np.inf))
    assert d.death_time.ge(d.C).all() and post.a.ge(post.pid.map(d.C)).all()
    d['C']+=d['first']
    d['death_time']+=d['first']
    v=seg[seg.pid.isin(d.index)].copy()
    v[['a','b']]=v[['a','b']].sub(v.pid.map(f.a),axis=0)
    post[['a','b']]=post[['a','b']].add(post.pid.map(d['first']),axis=0)
    def episodes(df):
        buf=defaultdict(list)
        for key,x,y in df[['pid','a','b']].sort_values(['pid','a','b']).itertuples(index=False,name=None):
            assert x==int(x) and y==int(y) and x>=0 and y>x
            buf[key].append((int(x),int(y)))
        return buf
    seg=episodes(v)
    more=episodes(post)
    assert np.array_equal([seg[k][0][1] for k in d.index],d['first'])
    assert np.array_equal([seg[k][1][0] if len(seg[k])>1 else np.inf for k in d.index],d.R)
    assert all(seg[k][0][0]==0 for k in d.index)
    return d,seg,more,m.index
