import io,os,sys,contextlib
from pathlib import Path
import pandas as pd,numpy as np
H=3600; target=Path(os.environ['VASO_OUT']); sys.path.insert(0,str(Path(os.environ['PACK'])/'Code'));import compete as cp
out=[]
for db,func in [('MIMIC-IV',cp.mimic),('eICU',cp.eicu),('SICdb',cp.sic)]:
 d,v,T=func();d.R=d.R.fillna(np.inf)
 assert d.index.is_unique and d.C.gt(4*H).all() and d.R.gt(4*H).all()
 for k in [4,8,12,24]:
  at=k*H;t=np.minimum(d.R,d.C)
  end=d.C.eq(at)&d.R.gt(at)
  assert not d.C.eq(d.R).any()
  x=dict(db=db,h=k,before=(t>=at).sum(),after=(t>at).sum(),diff=(t==at).sum(),restart=(d.R==at).sum(),live=(end&~d.U&~d.D).sum(),death=(end&d.D).sum(),unknown=(end&d.U).sum())
  assert x['diff']==sum(x[j] for j in ('restart','live','death','unknown'))
  out.append(x)
 print(db,'ok',flush=True)
 pd.DataFrame(out).to_csv(target/'boundary.csv',index=False)
