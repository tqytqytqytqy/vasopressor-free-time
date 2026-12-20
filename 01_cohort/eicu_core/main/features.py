from core import *
sys.path.insert(0,str(b.parent/'aux'))
from aux import build
def data():
 x=pd.read_pickle(priv/'base.dat').query('anchored').copy()
 base=x[['T','R','end']].copy()
 z=build(base)
 x=x.join(z)
 base['end']=np.minimum(base.end,x.vital24+1)
 z2=build(base)
 x['broad24']=z2.broad
 x['narrow24']=z2.narrow
 x['op']=x.unitadmitsource.isin(['Operating Room','Recovery Room','PACU'])
 x['female']=x.gender.eq('Female')
 x['unksex']=~x.gender.isin(['Male','Female'])
 x['newk']=x.firstKRT.between(x.vital24,x.vital24+10080,inclusive='right')
 x['newv']=x.firstIMV.between(x.vital24,x.vital24+10080,inclusive='right')
 x['kid']=~x.firstKRT.le(x.vital24)
 x['breath']=~x.firstIMV.le(x.vital24)
 x['over']=x.Roff.le(x.vital24)
 x['late']=x.at24_onlast.gt(x.vital24-120)&x.at24_onlast.gt(x.at24_offlast.fillna(-1e8))
 x['group']=np.select([~x.re,x.offagain,x.onrecent,x.offrecent],[1,2,3,4],default=5)
 x['g120']=np.select([~x.re,x.offagain,x.late,x.offrecent],[1,2,3,4],default=5)
 x['g30']=np.select([~x.re,x.offagain,x.onrecent&x.at24_onlast.gt(x.vital24-30),x.offrecent],[1,2,3,4],default=5)
 x['direct']=x.at24_onlast.eq(x.vital24)
 x['uic']=x.unitdischargestatus.isin(['Alive','Expired'])
 x['hospknown']=x.hospitaldischargestatus.isin(['Alive','Expired'])
 x['day']=x['T']/1440
 x['dur']=x.span/60
 x['gap']=x.maxgap/60
 bad=pd.read_pickle(priv/'bad.dat')
 x['invalid']=x.index.isin(bad.loc[bad.t.between(bad.id.map(x.a),bad.id.map(x.vital24)),'id'])
 v=pd.read_pickle(priv/'chart.dat')
 v=v[v.id.isin(x.index)&v.positive].copy()
 v['rel']=v.t-v.id.map(x.R)
 v=v[v.rel.ge(0)&v.t.le(v.id.map(x.Rlast))]
 # Confirm at least two points separated by 6h, with no >120-min hole up to the qualifying point
 v['length']=v.groupby('id').t.diff().fillna(0)
 v['gap_max']=v.groupby('id').length.cummax()
 v=v[v.gap_max.le(120)&v.rel.ge(360)]
 x['persist']=x.re&x.index.isin(v.id)
 x['persist24']=x.re&x.index.isin(v.loc[v.t.le(v.id.map(x.vital24)),'id'])
 x['long24']=x.re&x.at24_onlast.ge(x.R+360)&(x.Roff.isna()|x.Roff.gt(x.vital24)|x.Rlast.ge(x.R+360))
 x['strict4']=x.maxgap.le(120)&x.num.ge(3)&x.pspan.ge(360)
 v=pd.read_pickle(priv/'any.dat')
 v=v[v.patientunitstayid.isin(x.index)].copy()
 v['rel']=v.infusionoffset-v.patientunitstayid.map(x['T'])
 v=v[v.rel.gt(0)&v.rel.le(1440)&v.infusionoffset.lt(v.patientunitstayid.map(x.end))]
 x['chart4']=x.index.isin(v[v.rel.le(240)].patientunitstayid)
 x['chart20']=x.index.isin(v[v.rel.gt(1200)].patientunitstayid)
 assert not (x.onrecent&x.offagain).any() and not (x.persist&~x.long).any()
 x.to_pickle(priv/'feat.dat')
 cols='age female unksex op multi dur num day maxgap stoplag gap dense strict4 map hr creat lactate vent ventPrior invalid chart4 chart20'.split()
 l=x[x.eligible24&x.validdeath].copy()
 res=[]
 for k in cols:
    for g,d in l.groupby('re'):
        a=d[k].dropna().astype(float)
        res.append(dict(feature=k,restart=int(g),n=len(d),missing=len(d)-len(a),mean=a.mean(),sd=a.std(),q1=a.quantile(.25),median=a.median(),q3=a.quantile(.75)))
 pd.DataFrame(res).to_csv(out/'baseline.csv',index=False)
 idx=pd.factorize(x.hospitalid)[0]+1;x['site']=idx
 use=cols+' site eligible24 validdeath hospknown discord uic d7 d7icu re offagain onrecent offrecent unresolved group g120 g30 direct procedure sedation narrow broad strict_prior narrow24 broad24 long persist persist24 long24 kidney_placeholder breath newk newv renal_chronic target_tx_presence preMAP'.replace('kidney_placeholder','kid').split()
 x[use].astype(float).to_csv(priv/'model.csv',index=False)
 print('flags',x[['invalid','chart4','chart20','direct','persist','persist24','long24']].sum().to_dict())
 print('features_na',l[cols].isna().sum().loc[lambda x:x>0].to_dict())
 for flag,y in [('kid','newk'),('breath','newv')]:
    print(flag,l[l[flag]].groupby('re')[y].agg(['size','sum']).to_dict())
 print('contexts',x[x.re][['procedure','sedation','strict_prior','narrow','broad','narrow24','broad24']].sum().to_dict())
if __name__=='__main__':data()
