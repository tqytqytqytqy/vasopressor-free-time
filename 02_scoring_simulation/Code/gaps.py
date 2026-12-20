from data_source import *
from tempfile import TemporaryDirectory
sys.path[:0]=[str(W/'mimic_link')]
with contextlib.redirect_stdout(io.StringIO()):import link
H=3600
def mi(gap):
 c=link.first[link.first.age.ge(25)&link.first.hosp_age.ge(25)&link.first.clock_valid].set_index('patient_id')
 C=c[['end_clip','death']].min(axis=1)-c.start
 v=pd.read_pickle(F/'main/private/iv.bin')
 v=v[v.pid.isin(c.index)&v.itemid.isin([221906,221289,221662,221749,222315,229617,229630,229631,229632,229709,229764])&v.amount.gt(0)&v.rate.gt(0)&v.statusdescription.isin(['FinishedRunning','Stopped','ChangeDose/Rate','Paused'])&v.ordercategorydescription.eq('Continuous Med')&v.endtime.gt(0)&v.endtime.gt(v.starttime)&v.starttime.lt(v.pid.map(C))].sort_values(['pid','starttime','endtime']).copy()
 v['a']=v.starttime;v['b']=np.minimum(v.endtime,v.pid.map(C));v['ne']=v.itemid.eq(221906)
 prev=v.groupby('pid').b.cummax().groupby(v.pid).shift()
 v['ord']=(prev.isna()|(v.a-prev).gt(gap*60)).groupby(v.pid).cumsum()
 g=v.groupby(['pid','ord'],as_index=False).agg(a=('a','min'),b=('b','max'),ne=('ne','max'))
 x=g[g.ord.eq(1)&g['ne']&g.a.between(0,72*H,inclusive='left')&(g.b-g.a).ge(6*H)].set_index('pid')
 j=g[g.ord.eq(2)].set_index('pid').reindex(x.index)
 return x.b,(j.a-x.b).fillna(np.inf),C.loc[x.index]-x.b,g
sys.path.insert(0,str(F/'sic'))
import main,source
with TemporaryDirectory() as td,contextlib.redirect_stdout(io.StringIO()):
 source.O=Path(td)
 c,m,_=source.source()
m=m[m.DrugID.isin(source.press)]
def si(gap):
 g=main.courses(m,gap*60);z,_=main.first(c,g,'gap'+str(gap))
 return z.b,z.R,z.C,g.rename(columns={'i':'pid'})
r=[]
compete.rng=np.random.default_rng(20261213)
for gap in [0,30,60,120]:
 for db,fn in [('MIMIC-IV',mi),('SICdb',si)]:
    t,re,C,g=fn(gap)
    y=pd.DataFrame(dict(t=t,re=re,C=C))
    y=y[(y.re>4*H)&(y.C>4*H)].copy()
    g=g[g.pid.isin(y.index)].sort_values(['pid','a']).copy()
    g['next']=g.groupby('pid').a.shift(-1).fillna(np.inf)
    g['cap']=g.pid.map(y.t+y.C.clip(upper=168*H))
    g['off']=(np.minimum(g['next'],g.cap)-g.b)/H
    use=g[(g.off>=4)&(g.off<24)]
    y['delta']=use.groupby('pid').off.sum().reindex(y.index,fill_value=0)
    y['continued']=use[use['next']<use.cap].groupby('pid').off.sum().reindex(y.index,fill_value=0)
    y['any']=100*(y.re<=24*H)
    y['pos']=100*(y.delta>0)
    samples=compete.boot(y,y[['delta','continued','any','pos']])
    lo,hi=compete.ci(samples)
    r.append(dict(database=db,gap_min=gap,n=len(y),restart=int(sum(y.re<=24*H)),pct=y['any'].mean(),pct_lo=lo[2],pct_hi=hi[2],delta=y.delta.mean(),lo=lo[0],hi=hi[0],restart_hours=y.continued.mean(),re_lo=lo[1],re_hi=hi[1],changed=y.pos.mean(),changed_lo=lo[3],changed_hi=hi[3]))
a=pd.DataFrame(r)
if (O/'Checks/gap.csv').is_file():
 b=pd.read_csv(O/'Checks/gap.csv')
 assert (a.n==b.n).all() and (a.restart==b.restart).all()
assert np.allclose(a[a.gap_min==30].delta,[7.20499834,7.94412960])
# Use the original bootstrap stream for the prespecified 30 min comparison.
for db in ['MIMIC-IV','SICdb']:
 p=pd.read_csv(O/'paired.csv').query("database==@db").set_index('item')
 e=pd.read_csv(O/'first_event.csv').query('database==@db and end_h==24').iloc[0]
 flag=(a.database==db)&(a.gap_min==30)
 for lab,prefix in [('diff',''),('restart','re_'),('changed','changed_')]:
    for suffix in ['lo','hi']:a.loc[flag,prefix+suffix]=p.loc[lab,suffix]
 a.loc[flag,['pct_lo','pct_hi']]=[e.restart_lo,e.restart_hi]
a.to_csv(O/'gap_sensitivity.csv',index=False)
print(a[['database','gap_min','n','restart','delta','lo','hi','restart_hours']].round(2))
