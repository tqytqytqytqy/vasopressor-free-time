"""MIMIC-IV case mix before/after the change of observation/death rules.
Read-only study inputs, no patient records written.
"""
from tiers import *
sys.path.insert(0,str(prior/'score'))
import score_matrix as sm
def subgroup_masks():
 # Explicitly use admission era and not merely the anchor band.
 lo=p.anchor.str[:4].astype(int)+p.lagyr
 hi=p.anchor.str[-4:].astype(int)+p.lagyr
 assert (hi-lo).eq(2).all()
 era={'2008-2013':lo.ge(2008)&hi.le(2013),'2014-2018':lo.ge(2014)&hi.le(2018),'2019-2022':lo.ge(2019)&hi.le(2022)}
 era['Crossing boundary']=~pd.DataFrame(era).any(axis=1)
 assert pd.DataFrame(era).sum(axis=1).eq(1).all()
 era['Excluding possible 2020-21']=(hi<2020)|(lo>2021)
 dx=pd.read_csv(data/'hosp/diagnoses_icd.csv.gz',usecols=['hadm_id','icd_code','icd_version'])
 dx=dx[dx.hadm_id.isin(c.loc[x.index,'hadm_id'])].copy()
 dx['code']=dx.icd_code.str.upper().str.replace('.','',regex=False).str.strip()
 def coded(mask):
  return c.loc[x.index,'hadm_id'].isin(dx.loc[mask,'hadm_id'])
 covid=coded(dx.icd_version.eq(10)&dx.code.eq('U071'))
 codedshock=coded((dx.icd_version.eq(10)&dx.code.eq('R6521'))|(dx.icd_version.eq(9)&dx.code.eq('78552')))
 dxobs=coded(dx.icd_code.notna())
 # First course intensity and documentation relative to duration.
 f=z[z.pid.isin(x.index)&z.a.ge(z.pid.map(x.a))&z.a.lt(z.pid.map(x['T']))].copy()
 f['paused']=f.statusdescription.eq('Paused')
 cnt=f.groupby('pid').size().reindex(x.index)
 paused=f.groupby('pid').paused.sum().reindex(x.index)
 assert not cnt.isna().any() and (cnt>0).all()
 assert np.all(f.groupby('pid').b.max().reindex(x.index)==x['T'])
 assert np.all(f.groupby('pid').a.min().reindex(x.index)==x.a)
 per24=cnt*24*H/x.span
 rv=f.groupby('pid').itemid.apply(lambda v: (v==222315).any()).reindex(x.index)
 # Clinical sensitivity with a lactate measured during norepinephrine in the first course.
 # IV order and culture in 72 h before first cessation. All times <= stop.
 a=abx[abx.pid.isin(x.index)&abx.time.between(abx.pid.map(x['T'])-72*H,abx.pid.map(x['T']))]
 b=cult[cult.pid.isin(x.index)&cult.time.between(cult.pid.map(x['T'])-72*H,cult.pid.map(x['T']))]
 t=a.merge(b,on='pid',suffixes=('_a','_b'))
 t=t[(t.time_a-t.time_b).between(-24*H,72*H)]
 t['suspicion']=t[['time_a','time_b']].min(axis=1)
 assert (x.index.isin(t.pid)==p.pairT).all()
 ll=labs[labs.pid.isin(x.index)&~labs.invalid&labs.itemid.isin([50813,52442,53154])&labs.valueuom.eq('mmol/L')&labs.valuenum.between(.1,40)&labs.storetime.ge(labs.charttime)&labs.storetime.le(labs.pid.map(x['T']))].copy()
 ll=ll[ll.groupby(['pid','charttime']).valuenum.transform('nunique').eq(1)]
 ll=ll[ll.charttime.ge(ll.pid.map(x.a))]
 therapy=f[f['ne']][['pid','a','b']]
 episodes=therapy.merge(ll[['pid','charttime','valuenum']],on='pid')
 episodes=episodes[episodes.charttime.between(episodes.a,episodes.b,inclusive='left')]
 episodes=episodes.merge(t[['pid','suspicion']],on='pid')
 episodes=episodes[(episodes.charttime-episodes.suspicion).between(-48*H,24*H)]
 aligned=pd.Series(x.index.isin(episodes.pid),index=x.index)
 aligned_high=pd.Series(x.index.isin(episodes.loc[episodes.valuenum.gt(2),'pid']),index=x.index)
 original=x.infection&x.lactate.gt(2)
 assert original.sum()==373
 assert 0 < aligned_high.sum() < aligned.sum() < p.pairT.sum()
 neither=~p.cv&~x.cardiac
 assert neither.sum()==2811
 def counts_for(tag,w):
  n=int(w.sum())
  k=cnt[w];u=per24[w]
  total=k.sum()
  m24=w&at
  return dict(group=tag,n=n,median_rows=k.median(),q1_rows=k.quantile(.25),q3_rows=k.quantile(.75),median_rows24=u.median(),q1_rows24=u.quantile(.25),q3_rows24=u.quantile(.75),rows=total,paused=paused[w].sum(),paused_pct=100*paused[w].sum()/total,paused_people=(paused[w]>0).sum(),any_pause_pct=100*(paused[w]>0).mean(),imv4=x.imv[w].sum(),imv4_pct=100*x.imv[w].mean(),cvicu=p.cv[w].sum(),cvicu_pct=100*p.cv[w].mean(),csurg=x.cardiac[w].sum(),vasopressin=rv[w].sum(),vasopressin_pct=100*rv[w].mean(),icd_records=dxobs[w].sum(),covidcode=covid[w].sum(),covidcode_pct=100*covid[w].mean(),coded_shock=codedshock[w].sum(),aligned=aligned_high[w].sum(),n24=m24.sum(),imv4_still24=x.imv[m24].sum(),imv4_still24_pct=100*x.imv[m24].mean(),cvicu_still24=p.cv[m24].sum(),cvicu_still24_pct=100*p.cv[m24].mean(),covid_still24=covid[m24].sum(),covid_restart48=covid[m24&fr].sum())
 groups={'All':pd.Series(True,index=x.index),**era,'No U071':~covid,'2019-2022 excluding U071':era['2019-2022']&~covid,'No CVICU or CSURG':neither,'Infection paired, latest lactate >2 at h4':original,'Suspected infection, lactate on norepinephrine':aligned,'Suspected infection, lactate >2 on norepinephrine':aligned_high,'Coded septic shock':codedshock,'IMV at h4':x.imv,'No IMV at h4':~x.imv,'CVICU':p.cv,'Non-CVICU':~p.cv,'First course with vasopressin':rv,'First course without vasopressin':~rv}
 tab=pd.DataFrame([counts_for(tag,w) for tag,w in groups.items()])
 saveagg(tab,'case_mix')
 print(tab[['group','n','median_rows','median_rows24','paused_pct','imv4_pct','cvicu_pct','covidcode','n24','covid_restart48']].round(2).to_string(index=False),flush=True)
 print('original with aligned',int((aligned_high&original).sum()),'coded with aligned',int((aligned_high&codedshock).sum()),flush=True)
 return groups
def estimate(groups):
 d,vv,other,k=sm.setup('MIMIC-IV')
 assert d.index.equals(x.index)
 def score(days):
  t=days*24*H;cut=np.minimum(t,d.C.to_numpy())
  f=d.death_time.to_numpy()
  ext=np.where((~d.D&~d.U).to_numpy(),np.minimum(t,f),cut)
  joint=np.array([sm.score(vv[pid]+other[pid],output) for pid,output in zip(d.index,ext)])
  joint[f<=t,:]=0
  return pd.Series(joint[:,0]-joint[:,2],index=d.index)
 seven=score(7);twentyeight=score(28)
 assert np.isclose(seven.mean(),3.69,atol=.005) and np.isclose(twentyeight.mean(),3.65,atol=.005)
 V=[]
 for tag,w in groups.items():
  assert w.notna().all() and w.index.equals(x.index) and w.dtype==bool
  V.extend([w,w*y.delta,w*seven,w*twentyeight,w&at,w&fr,w&x.restart])
 scored=boot(V,True);risks=boot(V)
 rows=[]
 for j,(tag,w) in enumerate(groups.items()):
  vals=np.column_stack(V[7*j:7*j+7]).sum(axis=0);n,obs,h7,h28,at24,re,re4=vals
  sd=scored[:,7*j:7*j+7];rs=risks[:,7*j:7*j+7]
  assert min(rs[:,4])>0
  rows.append([tag,int(n),obs/n,*ci(sd[:,1]/sd[:,0]),h7/n,*ci(sd[:,2]/sd[:,0]),h28/n,*ci(sd[:,3]/sd[:,0]),int(at24),int(re),100*re/at24,*ci(100*rs[:,5]/rs[:,4]),int(re4),100*re4/n,*ci(100*rs[:,6]/rs[:,0])])
 tab=pd.DataFrame(rows,columns='group n original orig_lo orig_hi linked7 linked7_lo linked7_hi linked28 linked28_lo linked28_hi n24 restart48 pct48 lo48 hi48 restart24 pct24 lo24 hi24'.split())
 prev=pd.read_csv(prior/'clinical/era.csv')
 assert np.allclose(tab.iloc[1:5,[1,2,3,4,11,12,13,14,15]].to_numpy(float),prev.iloc[:4,1:10].to_numpy(float))
 assert np.allclose(tab.loc[0,['linked7_lo','linked7_hi','linked28_lo','linked28_hi']].to_numpy(float),[3.41,3.98,3.33,3.99],atol=.005)
 saveagg(tab,'group_scores')
 print(tab.iloc[:,:16].round(3).to_string(index=False))
if __name__=='__main__':estimate(subgroup_masks())
