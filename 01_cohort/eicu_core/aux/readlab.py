from sources import *
from io import BytesIO
ids=load('id')
l=[]
for f,cols in [('treatment',['treatmentoffset','treatmentstring']),('lab',['labresultoffset','labresultrevisedoffset','labname','labresult','labmeasurenamesystem','labmeasurenameinterface'])]:
    p=start(f)
    raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==X[p.name]
    lst=[]
    for d in pd.read_csv(BytesIO(raw),compression='gzip',low_memory=False,usecols=[I]+cols,chunksize=500000):
        v=d[d[I].isin(ids)].copy()
        if f=='treatment': v=v[v.treatmentstring.str.contains('ventila|intubat|dialys|hemo(?:dia|fil)|CVVH|CRRT|bronchos|laparotom|bypass|cath lab|angiog|tracheos|endoscop|cardioversion|surgi.cal proc|sedat',case=False,na=False)].copy()
        else:v=v[v.labname.str.contains('creat|lactate|lactic',case=False,na=False)].copy()
        lst.append(v)
    a=pd.concat(lst,ignore_index=True)
    save(f,a)
    if f=='lab':print(a.groupby(['labname','labmeasurenamesystem','labmeasurenameinterface'],dropna=False).size().sort_values(ascending=False).head(30).to_string())
    else:
        print(a[a.treatmentstring.str.contains('intubat|dialys|hemo(?:dia|fil)|CVVH|CRRT|bronchos|laparotom|bypass|cath lab|angiog|tracheos|endoscop|cardioversion|surgi.cal proc|mechanical vent',case=False)].treatmentstring.value_counts().head(75).rename_axis('item').rename('n').reset_index().to_csv(index=False),flush=True)
