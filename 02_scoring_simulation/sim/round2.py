"""Reconstruct paired scores and frozen-history perturbation scenarios. All times from first stop.
Only aggregate summaries are written. Import score_matrix.py from the score directory on PYTHONPATH.
Set PRIOR_SCORE and PRIOR_SIM to the original summary CSV files. See README.md. 
"""
import os,sys,math
from pathlib import Path
import numpy as np,pandas as pd
import score_matrix as sm
H=3600
path=Path(os.environ['VASO_OUT'])
prior=pd.read_csv(os.environ['PRIOR_SCORE']).query("cohort=='all'").set_index(['db','days','exit','mortality'])
s0=pd.read_csv(os.environ['PRIOR_SIM'])
def write(label,data):
 pd.DataFrame(data).to_csv(path/(label+'.csv'),index=False,float_format='%.9f')
def estimate(d,values,records,tags):
 x,bs=sm.bstrap(d,np.column_stack(values),'score')
 for i,t in enumerate(tags):
  t['est']=x[i].mean();t['lo'],t['hi']=np.quantile(bs[:,i],[.025,.975]);records.append(t)
def rank_order(x,y):
 # Use raw time to the second, allowing sub-second floating point noise only.
 a=np.rint(x*H).astype('int64');b=np.rint(y*H).astype('int64')
 assert max(abs(x*H-a))<1.e-6 and max(abs(y*H-b))<1.e-6
 ra,rb=[pd.Series(z).rank(method='average').to_numpy() for z in [a,b]]
 moves=abs(ra-rb)*100/len(a); rev=ties=0
 for i in range(len(a)-1):
  m=np.sign(a[i]-a[i+1:]);n=np.sign(b[i]-b[i+1:])
  rev+=np.sum(m*n<0);ties+=np.sum((m==0)^(n==0))
 npairs=len(a)*(len(a)-1)//2
 return dict(rho=np.corrcoef(ra,rb)[0,1],mean_abs_midrank_pp=moves.mean(),q90_abs_midrank_pp=np.quantile(moves,.90),rank_ge10pp=(moves>=10).sum(),pairs=npairs,reversed=rev,reverse_pct=100*rev/npairs,ties_changed=ties,ties_changed_pct=100*ties/npairs)
def matrix(d,vv,other,db,days):
 n=len(d);h=days*24*H
 c=d.C.values; f=d.death_time.values; death=f<=h; pids=d.index
 live=(~d.D&~d.U).to_numpy()
 cap=np.minimum(c,h);e=np.where(live,np.minimum(h,f),cap)
 combined_mode=('linked' if db!='SICdb' else 'assume_off')
 cfg={};modes=['observed','assume_off']+(['linked'] if db!='SICdb' else [])
 vals=[];desc=[]
 def add(label,which,form,rule,x):
  vals.append(np.array(x))
  desc.append(dict(db=db,days=days,contrast=label,exit=which,mortality=form,rule=rule))
 for mode in modes:
  L=cap if mode=='observed' else e
  arr=np.array([sm.score(vv[pid]+(other[pid] if mode=='linked' else []),k) for pid,k in zip(pids,L)],float)
  for form in ['retain','zero']:
   scores=np.where((death&(form=='zero'))[:,None],0,arr)
   cfg[mode,form]=scores
   orig=prior.loc[db,days,mode,form]
   g=scores[:,0]-scores[:,2];assert (g>=0).all()
   assert np.allclose(scores.mean(0),orig[['h4','h12','h24','h48']].astype(float),atol=1e-7,rtol=0)
   assert int((g>0).sum())==orig.changed
   assert np.isclose(g.mean(),orig.difference,atol=1e-7,rtol=0)
   for i,w in enumerate(sm.windows):add('score',mode,form,w,scores[:,i])
   add('difference',mode,form,0,g)
   add('changed_pct',mode,form,0,100*(g>0))
   if mode==combined_mode and form=='zero':
    row=dict(db=db,days=days,n=n,mean4=scores[:,0].mean(),mean24=scores[:,2].mean(),diff=g.mean(),diff_days=g.mean()/24,diff_pct=100*g.mean()/scores[:,0].mean(),changed=(g>0).sum(),changed_pct=(g>0).mean()*100,cond_mean=g[g>0].mean(),p50=np.median(g),p90=np.quantile(g,.9),p95=np.quantile(g,.95),ge24=(g>=24).sum(),**rank_order(scores[:,0],scores[:,2]))
    distribution.append(row)
 for mode in modes:
  for j,w in enumerate(sm.windows):
   add('zero_minus_retain',mode,'vary',w,cfg[mode,'zero'][:,j]-cfg[mode,'retain'][:,j])
 for form in ('retain','zero'):
  for j,w in enumerate(sm.windows):
   for lhs,rhs in [('assume_off','observed')]+([('linked','assume_off'),('linked','observed')] if db!='SICdb' else []):
    add(lhs+'_minus_'+rhs,'vary',form,w,cfg[lhs,form][:,j]-cfg[rhs,form][:,j])
 for j,w in enumerate(sm.windows):
  add('joint_minus_original',combined_mode,'vary',w,cfg[combined_mode,'zero'][:,j]-cfg['observed','retain'][:,j])
 estimate(d,vals,policy,desc)
 for z in desc:
  k=z['contrast']
  if k in ['score','difference','changed_pct']:
   label='h'+str(z['rule']) if k=='score' else 'pct_changed' if k=='changed_pct' else 'difference'
   ref=prior.loc[db,days,z['exit'],z['mortality']]
   for key,suff in [('est',''),('lo','_lo'),('hi','_hi')]:
    assert abs(z[key]-ref[label+suff])<1.e-6,(db,days,z['exit'],z['mortality'],label,key)
 return cfg
def win(u,base):
 x=np.sort(np.rint(base*H).astype('int64')); y=np.rint(u*H).astype('int64')
 return (np.searchsorted(x,y,side='left')+np.searchsorted(x,y,side='right'))/(2*len(x))
def scenarios(d,vv,other,dd,cfg):
 # Terminal time loss among those entirely off during that loss and for >4h before it.
 # Use same group for shifts of 6/12 hours and each source endpoint, selected on unedited data.
 c=d.C.values;f=d.death_time.values;live=(~d.D&~d.U).to_numpy();h=dd*24*H
 later=[other[pid] for pid in d.index];v=[vv[pid] for pid in d.index]
 early=(live&(c<=h)&(c-np.array([max([b for a,b in z]+[0]) for z in v])>16*H))
 restart=d.R.le(24*H).to_numpy()
 assert restart.sum()==815
 if dd==7:assert (early.sum(),(early&restart).sum())==(2057,325)
 assert np.all(c[early]-12*H>4*H)
 e=np.where(live,np.minimum(h,f),np.minimum(c,h))
 for mode in ['observed','assume_off','linked']:
  for lag in [0,6,12]:
   L=np.minimum(c-lag*H*early,h) if mode=='observed' else e
   y,z=[np.array([sm.score(a[int(flag and erase):]+(b if mode=='linked' else []),l) for a,b,l,flag in zip(v,later,L,restart)],float)[:,[0,2]] for erase in (False,True)]
   assert np.all(z>=y-1.e-7)
   for form in ('retain','zero'):
    col=(form=='zero')&(f<=h)
    first,second=[np.where(col[:,None],0,x) for x in [y,z]]
    base=cfg[mode,form][:,[0,2]]
    assert np.allclose(first[~early],base[~early])
    if not lag or mode!='observed':assert np.array_equal(first,base)
    draw[dd,mode,form,lag]=first,second
    for idx,rule in enumerate([4,24]):
     b=base[:,idx];x=first[:,idx];u=second[:,idx]
     v0=x-b;v1=u-b
     w0=win(x,b);w1=win(u,b)
     target=draw[dd,mode,form,0][1][:,idx]-b
     if lag==0:assert np.isclose(w0.mean(),.5)
     for p in [0,.10,.20,.30]:
      effect=(1-p)*v0+p*v1
      signal=p*target.mean()
      theta=np.mean((1-p)*w0+p*w1)
      if mode!='observed':assert abs(signal-effect.mean())<1e-9
      if dd==7 and mode=='observed' and form=='retain' and lag in [0,12] and p in [0,.30]:
       key={(0,0):'unchanged',(0,.30):'remove',(12,0):'earlier',(12,.30):'both'}[lag,p]
       ref=s0.query('n_arm==500 and scenario==@key and rule==@strrule',local_dict={'strrule':str(rule),'key':key}).iloc[0]
       assert abs(ref.assigned_endpoint-effect.mean())<1e-6
      sim.append(dict(days=dd,exit=mode,mortality=form,closure_h=lag,remove_p=p,rule=rule,eligible_closure=early.sum(),overlap=(early&restart).sum(),mean_diff=effect.mean(),repeat_standardised=signal,shift_due_closure=effect.mean()-signal,win_pct=100*theta,win_minus50_pp=100*(theta-.5)))
     if lag==0:
      var=b.var(ddof=0);k=2*var*(1.959963984540054+.8416212335729143)**2
      ss.append(dict(days=dd,exit=mode,mortality=form,rule=rule,mean=b.mean(),sd=np.sqrt(var),zeros=(b==0).sum(),max_at_horizon=(b==dd*24).sum(),n_per_12h=math.ceil(k/144),n_per_24h=math.ceil(k/576)))
def run():
 global distribution,policy,draw,sim,ss
 distribution=[];policy=[];draw={};sim=[];ss=[]
 omitted=[]
 for db in ['MIMIC-IV','SICdb','eICU']:
  d,vv,other,k=sm.setup(db)
  for dd in [7,28]:
   scores=matrix(d,vv,other,db,dd)
   if db=='MIMIC-IV':
    import hidden
    scenarios(d,vv,other,dd,scores)
    omitted.extend(hidden.evaluate(d,vv,other,k,dd,scores))
    write('missed_use',omitted)
   for key,vals in [('joint_distribution',distribution),('component_effects',policy),('perturbation',sim),('sample_size',ss)]:write(key,vals)
   print(db,dd,'days fixed criteria and interval estimates match',flush=True)
 if '--mc' in sys.argv:
  import monte
  monte.simulate(draw,sim,path,s0)
if __name__=='__main__':run()
