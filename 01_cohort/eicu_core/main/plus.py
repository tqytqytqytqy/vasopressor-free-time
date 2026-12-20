from core import *
x=pd.read_pickle(priv/'feat.dat')
m=pd.read_csv(priv/'model.csv')
for name in ['age','day','re','d7','dense','group','direct']:
 assert np.allclose(m[name].to_numpy(),x[name].astype(float).to_numpy(),equal_nan=True)
f,sha=file("apachePatientResult")
a=pd.read_csv(f,usecols=['apacheversion','apachescore','patientunitstayid'])
a=a[a.apacheversion.eq("IVa")].set_index("patientunitstayid")
assert a.index.is_unique
w,_,_=clean()
w=w[w.id.isin(x.index)].copy()
w['r']=w.t-w.id.map(x['T'])
last=w[w.r.le(0)].copy()
last['prev']=last.groupby(['id','drug']).pos.shift(fill_value=False)
last=last[last.r.eq(0)&last.zero&last.prev][['id','drug']]
assert last.id.nunique()==len(x)
repeat=w[w.r.gt(0)&w.r.le(240)&w.zero].merge(last,on=['id','drug'])
k=x[['T','d7','re','validdeath','eligible24']].join(a[['apachescore']])
k['repeat0']=k.index.isin(repeat.id)
assert k.repeat0.sum()==769 and (k.re&k.repeat0).sum()==125
k['admHours']=(k['T']+240)/60
k['score']=k.apachescore.where(k.apachescore.gt(0))
k[['score','repeat0','admHours']].astype(float).to_csv(priv/'extra.csv',index=False)
z=k[k.validdeath&k.eligible24]
info=dict(sha256=sha)
for h in (24,48):
 u=z[z.admHours.ge(h)]
 info[str(h)]=dict(all=len(u),n=int(u.score.notna().sum()),median_by_re=[float(d.score.median()) for g,d in u.groupby("re")])
(out/'severity.json').write_text(json.dumps(info,indent=2))
print(info)
