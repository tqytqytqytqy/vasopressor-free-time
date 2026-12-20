from read import *
from collections import defaultdict
import re
H=60
def pts(mode='unique'):
 p=pd.read_pickle(priv/'p.dat')
 p['age']=pd.to_numeric(p.age.replace({'> 89':'90'}),errors='coerce')
 yr=p.hospitaldischargeyear.eq(p.groupby('uniquepid').hospitaldischargeyear.transform('min'))
 one=p.loc[yr].groupby('uniquepid').patienthealthsystemstayid.nunique()
 eligible=p.uniquepid.map(one).eq(1)&yr
 p['end']=p[['hospitaldischargeoffset','unitdischargeoffset']].min(axis=1)
 first=p.unitvisitnumber.eq(1)&p.hospitaladmitoffset.eq(p.groupby('patienthealthsystemstayid').hospitaladmitoffset.transform('max'))
 valid=p.age.ge(25)&p['end'].gt(0)&p.hospitaladmitoffset.le(0)
 f=dict(patients=p.uniquepid.nunique(),stays=len(p),person_year_unique=int(one.eq(1).sum()),first=int((eligible&first).sum()),valid=int((eligible&first&valid).sum()))
 x=p[(eligible if mode=='unique' else True)&first&valid].set_index('patientunitstayid').copy()
 x['died']=x.unitdischargestatus.eq('Expired')|(x.hospitaldischargestatus.eq('Expired')&x.hospitaldischargeoffset.le(x.unitdischargeoffset))
 x['discord']=x.unitdischargeoffset.gt(x.hospitaldischargeoffset)| (x.unitdischargestatus.eq('Expired') & x.hospitaldischargestatus.eq('Alive'))
 if mode=='unique':assert x.uniquepid.is_unique
 return x,f
def clean(mode='main'):
 d=pd.read_pickle(priv/'drug.dat')
 n=d.drugname.fillna('').str.lower().str.strip()
 match=n.str.extract(r'^(norepinephrine|levophed|vasopressin|epinephrine|dopamine|phenylephrine|neo[- ]?synephrine)(?:$| |\()',expand=False)
 d['drug']=match.replace({'levophed':'norepinephrine','neo-synephrine':'phenylephrine','neo synephrine':'phenylephrine','neosynephrine':'phenylephrine'})
 d['exact']=n.str.contains(r'\((?:ml/hr|mcg/min|mcg/kg/min|units/min|units/hr|mcg/hr|mcg/kg/hr)\)$')
 use=d.drug.notna()&~n.str.contains('volume|infused')
 if mode=='units':use=use&d.exact
 d=d[use].copy()
 r=pd.to_numeric(d.drugrate,errors='coerce')
 s=pd.to_numeric(d.infusionrate,errors='coerce')
 plus=(r.gt(0)&(s.gt(0)|s.isna()))|(s.gt(0)&r.isna())
 zero=(r.eq(0)&(s.eq(0)|s.isna()))|(s.eq(0)&r.isna())
 d['pos']=plus;d['zero']=zero
 d=d.rename(columns={'patientunitstayid':'id','infusionoffset':'t'})
 info=dict(selected=len(d),definite_positive=int(plus.sum()),definite_zero=int(zero.sum()),conflict_or_invalid=int((~plus&~zero).sum()),conflict=int(((r.gt(0)&s.eq(0))|(s.gt(0)&r.eq(0))).sum()))
 errors=d.loc[~plus&~zero,['id','t']].copy()
 v=d[plus|zero].groupby(['id','t','drug'],sort=True)[['pos','zero']].max().reset_index()
 conflict=v.pos&v.zero
 errors=pd.concat([errors,v.loc[conflict,['id','t']]])
 info['coincident_conflicting']=int(conflict.sum())
 return v[~conflict].copy(),errors,info
def summarize_events(v,x):
 v=v[v.id.isin(x.index)].copy()
 v=v[v.t.lt(v.id.map(x.end))].copy()
 v['ne']=v.drug.eq('norepinephrine')&v.pos
 v['other']=~v.drug.eq('norepinephrine')&v.pos
 v['prev']=v.groupby(['id','drug']).pos.shift(1,fill_value=False)
 v['gap']=np.where(v.prev,v.groupby(['id','drug']).t.diff(),0)
 v['step']=v.pos.astype(int)-v.prev.astype(int)
 g=v.groupby(['id','t'],sort=False).agg(change=('step','sum'),positive=('pos','max'),ne=('ne','max'),other=('other','max'),gap=('gap','max')).reset_index()
 g['state']=g.groupby('id').change.cumsum()
 assert g.state.between(0,5).all() and not (g.state.eq(0)&g.positive).any()
 g['start']=g.state.gt(0)&g.state.eq(g.change)
 g['stop']=g.state.eq(0)&g.change.lt(0)
 g['ord']=g.groupby('id').start.cumsum()
 g['gap']=g.groupby(['id','ord']).gap.transform('max')
 z=g[g.positive|g.stop].copy()
 z['p']=z.t.where(z.positive);z['s']=z.t.where(z.stop)
 u=z.groupby(['id','ord'],sort=False).agg(a=('t','min'),last=('p','max'),off=('s','max'),hasne=('ne','max'),multi=('other','max'),maxgap=('gap','max'),num=('positive','sum')).reset_index()
 u['prevstop']=u.groupby('id').off.shift()
 assert u[u.ord.gt(1)].prevstop.notna().all()
 return u,g
def merge(u,bridge):
 w=u.copy()
 w['seq']=(w.prevstop.isna()|(w.a-w.prevstop).gt(bridge)).groupby(w.id).cumsum()
 w['lastoff']=w.off.fillna(-1e8)
 q=w.groupby(['id','seq'],sort=False).agg(a=('a','min'),off=('lastoff','last'),last=('last','max'),hasne=('hasne','max'),multi=('multi','max'),maxgap=('maxgap','max'),num=('num','sum')).reset_index()
 q['off']=q.off.replace(-1e8,np.nan)
 q['stoplag']=q.off-q['last']
 q['span']=q.off-q.a
 q['pspan']=q['last']-q.a
 return q
def select(q,x,g):
 u=q[q.seq.eq(1)].set_index('id')
 y=x.join(u,how='inner')
 f=dict(any=len(y),start72=0)
 y=y[y.a.between(0,4320,inclusive='left')]
 f['start72']=len(y)
 y=y[y.hasne];f['hasNE']=len(y);f['explicit']=int(y.off.notna().sum())
 y=y[y.span.ge(360)];f['span']=len(y)
 k=q[q.seq.eq(2)].set_index('id')
 y['R']=k.a;y['Rlast']=k['last'];y['Roff']=k.off;y['Rspan']=k.pspan;y['Rgap']=k.maxgap;y['Rnum']=k.num
 y['T']=y.off
 y['r']=y.R-y['T'];y['obs']=y.end-y['T']
 y.index.name='patientunitstayid'
 y['anchored']=y.obs.gt(240)&~y.r.le(240)
 y['re']=y.r.le(1440)
 y['long']=y.re&y.Rspan.ge(360)
 y['re24']=y.r.le(1440)
 y['d7']=y.hospitaldischargestatus.eq('Expired') & (y.hospitaldischargeoffset-y['T']).between(1440,1440+10080,inclusive='right')
 y['validdeath']=y.hospitaldischargestatus.isin(['Alive','Expired'])&~y.discord
 y['eligible24']=y.obs.gt(1440)
 y['d7icu']=y.unitdischargestatus.eq('Expired')&y.obs.between(1440,1440+10080,inclusive='right')
 y['dense']=y.maxgap.le(120)&y.num.ge(3)
 y['vital24']=y['T']+1440
 z=g[g.id.isin(y.index)&g.t.gt(g.id.map(y['T']))&g.t.le(g.id.map(y.vital24))]
 y['at24_onlast']=z.loc[z.positive].groupby('id').t.max()
 y['at24_offlast']=z.loc[z.stop].groupby('id').t.max()
 y['offagain']=y.re&y.at24_offlast.gt(y.at24_onlast)&y.at24_offlast.le(y['T']+1200)
 y['onrecent']=y.re&y.at24_onlast.gt(y.at24_offlast.fillna(-1e8))&y.at24_onlast.gt(y['T']+1380)
 y['offrecent']=y.re&y.at24_offlast.gt(y.at24_onlast)&y.at24_offlast.gt(y['T']+1200)
 y['unresolved']=y.re&~(y.offagain|y.onrecent|y.offrecent)
 return y,f
def main():
 x,f=pts();v,bad,meta=clean()
 meta['hosp_positive']=int(x.loc[x.index.isin(v.loc[v.pos,'id']),'hospitalid'].nunique())
 meta['hosp_zero']=int(x.loc[x.index.isin(v.loc[v.zero,'id']),'hospitalid'].nunique())
 u,g=summarize_events(v,x)
 q=merge(u,30)
 y,flow=select(q,x,g)
 s=y[y.anchored].copy()
 print(f,meta,flow)
 print('post',len(s),s.hospitalid.nunique(),s.re.sum(),s.long.sum(),s.dense.sum())
 print('gaps',s[['maxgap','stoplag','num','span','pspan']].quantile([0,.1,.25,.5,.75,.9,.95,1]).to_string())
 for k,w in [('all',s),('dense',s[s.dense]),('1h',s[s.maxgap.le(60)]),('3h',s[s.maxgap.le(180)])]:
    t=w[w.eligible24&w.validdeath]
    print(k,len(w),w.hospitalid.nunique(),w.hospitalid.value_counts().head(6).to_list(),w.re.sum(),w.long.sum(),w.re.sum() and w.loc[w.re,'Roff'].notna().sum(),w.loc[w.re,'Rnum'].median())
    print(t.groupby('re').d7.agg(['sum','size']).to_dict(),t[['offagain','onrecent','offrecent','unresolved']].sum().to_list())
 for j,n in [(u,'episodes'),(g,'chart'),(y,'base'),(q,'merged'),(bad,'bad')]:j.to_pickle(priv/(n+'.dat'))
 (out/'flow.json').write_text(json.dumps(dict(pop=f,source=meta,selection=flow),indent=2))
if __name__=='__main__':main()
