"""Internal aggregate check for Supplementary Appendix, Table S4D and APACHE (no patient-level output).
Requires VASO_WORK and PACK (Code/linkage.py and Code/compete.py from the formal analysis).
Set VASO_OUT to a separate writable output directory."""
import os,sys,contextlib,io,json
from pathlib import Path
import pandas as pd,numpy as np
os.umask(0o077);sys.dont_write_bytecode=True
out=Path(os.environ['VASO_OUT']);pack=Path(os.environ['PACK']);sys.path.insert(0,str(pack/'Code'))
with contextlib.redirect_stdout(io.StringIO()):
 import linkage as lk
 import compete as cp
def check(db,n,h,x,k,post):
 d,_,_=cp.mimic() if db=='MIMIC-IV' else cp.eicu()
 assert len(x)==len(d)==n and x.index.is_unique and d.index.is_unique
 d=d.reindex(x.index)
 assert np.allclose(x['end'],d.C/3600)
 assert np.allclose(x.r,d.R.fillna(np.inf)/3600)
 assert not (d.D&d.U).any()
 active=x['end'].le(24)&x.r.gt(24)
 matched=active&x.index.isin(k.loc[k.begin.lt(24),'pid'])
 red=active&x.index.isin(post.loc[post.rt.le(24),'pid'])
 inp= (d.discharge.gt(d.C-24*3600)) & x['end'].lt(24)
 assert not (red&~matched).any()
 assert not (matched&(d.D|d.U|~inp)).any()
 A=dict()
 for l,case in [('all',active),('died',active&d.D),('unknown',active&d.U),('left_alive',active&~(d.D|d.U)),('alive_inpatient_before24',active&~(d.D|d.U)&inp)]:
  A[l]={'n':int(case.sum()),'matched':int((matched&case).sum()),'positive':int((red&case).sum())}
 for l,ex in zip(A,([667,111,3,553,544] if db=='MIMIC-IV' else [561,53,4,504,487])):
  assert A[l]['n']==ex
 assert [A['all'][k] for k in ['matched','positive']]==([13,4] if db=='MIMIC-IV' else [107,1])
 result[db]=A
result={}
lk.count=check
def audit():
 lk.eicu()
 extra=pd.read_csv(lk.core.priv/'extra.csv')
 sel=extra[extra.admHours.ge(24)].score
 result['eICU_APACHE_IVa']={'unit_ge24':int(len(sel)),'n':int(sel.notna().sum()),'quartiles':sel.quantile([.25,.5,.75]).tolist()}
 lk.mimic()
try:
 with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
  audit()
except Exception as e:
 import traceback
 print(type(e).__name__,[(Path(f.filename).name,f.lineno,f.name) for f in traceback.extract_tb(e.__traceback__)])
 sys.exit(1)
(out/'s4d_counts.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
