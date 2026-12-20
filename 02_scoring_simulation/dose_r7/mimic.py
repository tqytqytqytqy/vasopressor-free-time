"""Requires original VASO_WORK and registered MIMIC-IV local source mappings."""
from pathlib import Path
import numpy as np,pandas as pd,os,sys,io,contextlib
from rates import save,sweep
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(os.environ['VASO_WORK'])/'vasopressor_core'/'main'))
with contextlib.redirect_stdout(io.StringIO()):
 import course as co
v=co.ivs()
v=v[v.itemid.isin(co.pressors)].copy()
base=co.base(co.episodes(v,1800))
x=co.risk(base)
anchor=co.load('features')
assert len(base)==6035 and len(x)==3520 and x.index.equals(anchor.index)
assert (x.a==anchor.a).all() and (x['T']==anchor['T']).all()
z=v[v.pid.isin(x.index)&v.a.lt(v.pid.map(x['T']))].copy()
assert z.a.ge(z.pid.map(x.a)).all() and z.b.le(z.pid.map(x['T'])).all()
z['agent']=z.itemid.map({221906:'ne',221289:'epi',229617:'epi',221749:'pe',229630:'pe',229631:'pe',229632:'pe',221662:'da',222315:'vp',229709:'ag',229764:'ag'})
assert z.agent.notna().all() and z[z.agent.ne('ne')].pid.nunique()==1811
z['eq']=z.rate*z.agent.map({'ne':1,'epi':1,'pe':.1,'da':.01,'vp':2.5,'ag':10})
assert z.loc[~z.agent.isin(['ag','vp']),'rateuom'].eq('mcg/kg/min').all()
assert z.loc[z.agent.eq('vp'),'rateuom'].eq('units/hour').all()
assert z.loc[z.agent.eq('ag'),'rateuom'].isin(['ng/kg/min','mcg/kg/min']).all()
z.loc[z.agent.eq('vp'),'eq']/=60.
z.loc[z.agent.eq('ag')&z.rateuom.eq('ng/kg/min'),'eq']/=1000.
result=sweep(z,x.a,x['T'])
save(result,'mimic')
print(result)
