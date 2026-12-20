"""Denominator and duration sensitivities. No inference about untreated time beyond the source."""
from compete import *
sys.path[:0]=[str(w/'mimic_link')]
with contextlib.redirect_stdout(io.StringIO()):import link
zlist=[];sens=[]
def build(db,T,R,C,v,strict,active):
 obs=C-T
 assert (R.isna()|R.ge(T)).all()
 rv=(R-T).fillna(np.inf)
 ok=obs.gt(0);src=obs.gt(4*H)&rv.gt(4*H)
 assert int(src.sum())=={'MIMIC-IV':3520,'eICU':2490,'SICdb':1641}[db]
 r4=rv.le(4*H)&ok
 c4=obs.le(4*H)&ok&~r4
 assert (ok==(r4|c4|src)).all()
 zlist.append(dict(database=db,eligible_episode=len(C),no_post_observation=int((~ok).sum()),any_followup=int(ok.sum()),restart_by4=int(r4.sum()),end_by4_no_restart=int(c4.sum()),eligible_at4=int(src.sum())))
 v=v[v.pid.isin(T.index[ok])].sort_values(['pid','a']).copy()
 v['next']=v.groupby('pid').a.shift(-1)
 v['cap']=v.pid.map(np.minimum(C,T+168*H))
 v=v[v.b.lt(v.cap)]
 v['h']=(np.minimum(v['next'].fillna(np.inf),v.cap)-v.b)/H
 v=v[v.h.ge(4)&v.h.lt(24)]
 tot=v.groupby('pid').h.sum().reindex(T.index,fill_value=0)
 # Only gaps ending with a restart below the 7 day cap.
 closed=v[v['next'].lt(v.cap)].groupby('pid').h.sum().reindex(T.index,fill_value=0)
 for name,m in [('T',ok),('T4',src)]:
    zlist[-1][name+'_paired']=tot[m].mean()
    zlist[-1][name+'_restart_contribution']=closed[m].mean()
 if active is None:return
 # Clip unbridged medication union in the second course to the T+24 boundary.
 a=active[active.pid.isin(T.index[src&rv.le(24*H)])].copy()
 a=a[a.a.ge(a.pid.map(R))&a.a.le(a.pid.map(T)+24*H)&a.a.lt(a.pid.map(strict))]
 a['cut']=np.minimum(a.b,a.pid.map(T)+24*H)
 a=a.sort_values(['pid','a','b'])
 left=a.groupby('pid').cut.cummax().groupby(a.pid).shift()
 a['use']=(a.cut-np.maximum(a.a,left.fillna(a.a))).clip(lower=0)
 drug=a.groupby('pid').use.sum().reindex(T.index,fill_value=0)
 assert drug.gt(0).sum()==(src&rv.le(24*H)).sum()
 for cutoff in (1,6):
    yes=drug.gt(cutoff*H) if cutoff==1 else drug.ge(cutoff*H)
    short=src&rv.le(24*H)&~yes
    cens=short&((strict>=C)|(strict>T+24*H))
    sens.append(dict(database=db,hours=cutoff,n=int(src.sum()),any_restart=int((src&rv.le(24*H)).sum()),observed=int(yes.sum()),pct=100*yes.sum()/src.sum(),below_ended=int((short&~cens).sum()),below_truncated=int(cens.sum())))
def mi():
 c=link.first[link.first.age.ge(25)&link.first.hosp_age.ge(25)&link.first.clock_valid].set_index('patient_id')
 C=c[['end_clip','death']].min(axis=1)-c.start
 v=pd.read_pickle(base/'main/private/iv.bin')
 v=v[v.pid.isin(c.index)&v.itemid.isin([221906,221289,221662,221749,222315,229617,229630,229631,229632,229709,229764])&v.amount.gt(0)&v.rate.gt(0)&v.statusdescription.isin(['FinishedRunning','Stopped','ChangeDose/Rate','Paused'])&v.ordercategorydescription.eq('Continuous Med')&v.endtime.gt(0)&v.endtime.gt(v.starttime)&v.starttime.lt(v.pid.map(C))].sort_values(['pid','starttime','endtime']).copy()
 v['a']=v.starttime;v['b']=np.minimum(v.endtime,v.pid.map(C));v['ne']=v.itemid.eq(221906)
 prev=v.groupby('pid').b.cummax().groupby(v.pid).shift()
 v['ord']=(prev.isna()|(v.a-prev).gt(1800)).groupby(v.pid).cumsum()
 g=v.groupby(['pid','ord'],as_index=False).agg(a=('a','min'),b=('b','max'),ne=('ne','max'))
 x=g[g.ord.eq(1)&g['ne']&g.a.between(0,72*H,inclusive='left')&(g.b-g.a).ge(6*H)].set_index('pid')
 j=g[g.ord.eq(2)].set_index('pid').reindex(x.index)
 build('MIMIC-IV',x.b,j.a,C.loc[x.index],g,j.b,v)
def ei2():
 x=pd.read_pickle(ei/'private/base.dat')
 s=pd.read_pickle(ei/'private/merged.dat').rename(columns={'id':'pid','off':'b'})
 s[['a','b']]*=60
 build('eICU',x['T']*60,x.R*60,x.end*60,s,None,None)
def sic2():
 sys.path.insert(0,str(base/'sic'))
 import source,main
 from tempfile import TemporaryDirectory
 with TemporaryDirectory() as td,contextlib.redirect_stdout(io.StringIO()):
    source.O=Path(td)
    c,m,_=source.source()
 m=m[m.DrugID.isin(source.press)]
 g=main.courses(m,1800)
 x=g[g.num.eq(1)&g['ne']&g.a.between(0,72*H,inclusive='left')&g.span.ge(6*H)].set_index('i')
 build('SICdb',x.b,x.next_a,c.cut.loc[x.index],g.rename(columns={'i':'pid'}),x.next_b,m.rename(columns={'i':'pid','t':'a','e':'b'}))
if __name__=='__main__':
 mi();ei2();sic2()
 for label,t in [('denominator',zlist),('duration',sens)]:
    z=pd.DataFrame(t)
    z.to_csv(out/(label+'.csv'),index=False);print(z.round(3).to_string(index=False))
