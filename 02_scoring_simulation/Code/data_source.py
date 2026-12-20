"""Construct the approved A24 cohorts from the frozen local workspace. Aggregate exports only."""
from pathlib import Path
import os,sys,contextlib,io
import numpy as np,pandas as pd
os.umask(0o077);sys.dont_write_bytecode=True
W=Path(os.environ['VASO_WORK']).resolve()
O=Path(os.environ['VASO_OUT']).resolve()
O.mkdir(parents=True,exist_ok=True)
F=W/'vasopressor_core';E=W/'eicu_core/main'
os.environ['VASO_OUT']=str(O)
sys.path.insert(0,str(Path(__file__).resolve().parent))
import compete
def cohort(db):
 if db=='MIMIC-IV':
    f=pd.read_pickle(F/'main/private/features.bin').query('at24').reset_index(drop=True)
    d=pd.read_csv(F/'main/private/model.csv')
    for k in d.columns.intersection(f.columns):
        assert np.allclose(f[k].astype(float),d[k],equal_nan=True)
    d['state']=np.select([d.restart.eq(0),d.lateoff.eq(0),d.on24.eq(1)],[1,2,3],default=4)
    d['clean']=f.dsec.le(f.dcsec)|f.dsec.isna()
    d['alternative']=(f.hospital_expire_flag.eq(1)&(f.dcsec-f.t24).le(168*3600)).astype(int)
    d['site']=np.arange(len(d));d['y']=d.death7
 elif db=='eICU':
    p=pd.read_csv(E/'private/model.csv')
    q=pd.read_csv(E/'private/extra.csv')
    assert np.allclose(q.admHours,p.day*24+4)
    f=pd.read_pickle(E/'private/feat.dat').reset_index(drop=True)
    for k in ['age','day','dur','d7','re','group','female','eligible24','validdeath']:assert np.allclose(f[k],p[k])
    p['score']=q.score;p['repeat0']=q.repeat0;p['admHours']=q.admHours
    p['conflict']=f.unitdischargestatus.eq("Alive")&f.hospitaldischargestatus.eq("Expired")&f.unitdischargeoffset.eq(f.hospitaldischargeoffset)
    d=p[p.eligible24.eq(1)&p.validdeath.eq(1)].reset_index(drop=True)
    d['y']=d.d7;d['state']=d.group;d['restart']=d.re
 elif db=='SICdb':
    sys.path.insert(0,str(F/'sic'))
    import main,source
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
        source.O=Path(tmp)
        c,m,_=source.source()
    m=m[m.DrugID.isin(source.press)]
    z,_=main.first(c,main.courses(m,1800),'gap30')
    x=z[z.C.gt(24*3600)&z.R.gt(4*3600)].copy()
    v=m[m.i.isin(x.index)].copy()
    v=v[(v.t-v.i.map(x.b)).between(4*3600,24*3600,inclusive='right')]
    late=(v.e-v.i.map(x.b)).groupby(v.i).max().reindex(x.index)
    d=pd.DataFrame(dict(y=x.d7,restart=x.re24,state=np.select([~x.re24,late.le(20*3600),late.gt(24*3600)],[1,2,3],default=4),age=x.AgeOnAdmission,female=x.Sex.eq(736),dur=x.span/3600,multi=x.multi,score=x.saps3.where(x.saps3.gt(0)),in_case=x.d7src,flag=x.d7h,missing_time=x.deathflag_notime)).reset_index(drop=True)
    d['site']=np.arange(len(d))
 else:raise ValueError()
 d=d.astype(float)
 assert (len(d),int(d.y.sum()),int(d.restart.sum()),int(d.site.nunique()))=={'MIMIC-IV':(2827,295,789,2827),'eICU':(1862,192,347,99),'SICdb':(1331,78,398,1331)}[db]
 assert (d.state.ne(1)==d.restart).all()
 return d

base=['age10','female','duration','multi']
def design(db,d):
 z=d.copy();z['age10']=z.age/10;z['duration']=np.log2(z.dur)
 for k in ['hr','map','creat','lactate','plt']:
    if k in z:
        z['miss'+k]=z[k].isna().astype(float)
        z[k]=z[k].fillna(z[k].median())
 if 'score' in z:z['score10']=z.score/10
 if db=='SICdb': return z,base
 z['lc']=np.log2(z.creat);z['ll']=np.log2(z.lactate)
 z['rate']=z.hr/10;z['pressure']=z['map']/10
 if db=='MIMIC-IV':
    z['lp']=np.log2(z.plt)
    for k,key in [('nemax','peak'),('nelast','last')]:z[key]=np.log2(z[k].clip(upper=z[k].quantile(.99)))
    adj=base+' peak last nelastagent surgop infection imv rate pressure lc ll misslactate lp priorK burden lim prevadm'.split()
 else:
    z['timeto']=np.log2(1+z.day);adj=base+' op vent rate pressure lc misscreat timeto'.split()
 return z,adj
