"""Sensitivity analyses preserving the literal None entry. Use device_values.py to run."""
import numpy as np
import pandas as pd
from core import events
from run import H, co, t

from pathlib import Path
import os

def additional(directory, observed, devices, procedure, original, literal):
    # Purely descriptive documentation pattern: no inferences about oxygen therapy.
    latest = devices[devices.dt.eq(devices.groupby("pid").dt.transform("max"))]
    values = latest.groupby("pid").namex.agg(set)
    single_none = values.apply(lambda value: value == {"none"})
    hasnone = values.apply(lambda value: "none" in value)
    assert set(original.index[original!=literal]).issubset(set(hasnone[hasnone].index))
    assert (observed.loc[observed.none,"itemid"] == 226732).all()
    # Split literal-only latest rows from uncertain status, leaving ties uncertain.
    remap = literal.copy()
    assert remap.loc[single_none[single_none].index].eq("uncertain").all()
    remap.loc[single_none[single_none].index] = "none_record"
    # Confirm temporal precedence using chart times in the restricted sample.
    prior_device = devices.loc[~devices.none].groupby("pid").dt.max()
    last_none = devices.loc[devices.none].groupby("pid").dt.max()
    shifted = original.index[original!=literal]
    assert len(shifted)==26 and original.loc[shifted].eq("other_device").all()
    assert (last_none.loc[shifted] > prior_device.loc[shifted]).all()
    assert hasnone.equals(single_none) and single_none.sum()==273
    # Exploratory arithmetic check only: assign latest None as a distinct fourth group,
    # then compute a hypothetical pooled reference, without assuming breathing room air.
    merge = remap.replace("none_record","other_device")
    ev, duration = events(co,t,H)
    assert ev.index.equals(co.index)
    proc = procedure[procedure.itemid.eq(225792) & procedure.de.gt(0)]
    shift_summary = pd.DataFrame([{
        "previous_group": "other_device", "retaining_None": "uncertain",
        "moved": len(shifted), "strictly_later_None": int((last_none.loc[shifted] > prior_device.loc[shifted]).sum()),
        "restart": int(ev.loc[shifted,"restart"].sum()), "live_exit": int(ev.loc[shifted,"exit"].sum())
    }])
    shift_summary.to_csv(directory / "changed_entries.csv",index=False)
    terms = []
    labels = []
    report = []
    for key, labels_for_patient in [("last_named_device",original),("last_literal",literal),("none_explicit",remap),("pooled_sensitivity",merge)]:
        g = pd.Series(labels_for_patient,index=co.index)
        for grp in ["supported","other_device","uncertain","none_record"]:
            mask = g.eq(grp)
            if not mask.any():
                continue
            dur = duration.reindex(co.index[ev.restart & mask])
            assert dur.notna().all()
            q1,med,q3 = np.quantile(dur,[.25,.5,.75])
            subgroup = ev[mask].sum()
            report.append({"definition":key, "group":grp, "n":mask.sum(), **subgroup.to_dict(), "q1":q1,"median":med,"q3":q3,
                           "procedure_overlap":mask.index[mask].isin(proc.pid).sum()})
            labels.append((key,grp))
            terms.append(mask.reindex(t.x.index,fill_value=False))
            terms.extend((ev[col]&mask).reindex(t.x.index,fill_value=False) for col in ev)
    contrast = []
    intervals = []
    sim = t.boot(terms).reshape((3000,len(labels),1+len(ev.columns)))
    numer = np.asarray([v.sum() for v in terms]).reshape(len(labels),1+len(ev.columns))
    assert sim[:,:,0].min() > 0
    for i,(key,grp) in enumerate(labels):
        for j,event in enumerate(ev.columns,1):
            num,den = int(numer[i,j]),int(numer[i,0])
            pct = 100*num/den
            estimate = 100*sim[:,i,j]/sim[:,i,0]
            lo,hi = t.ci(estimate) if num else (np.nan,np.nan)
            intervals.append([key,grp,event,den,num,pct,lo,hi])
            if grp == "supported":
                k = labels.index((key,"other_device"))
                delta = pct-100*numer[k,j]/numer[k,0]
                dlo,dhi = t.ci(estimate-100*sim[:,k,j]/sim[:,k,0]) if num and numer[k,j] else (np.nan,np.nan)
                contrast.append([key,event,delta,dlo,dhi])
    summary = pd.DataFrame(report)
    assert summary.groupby("definition").n.sum().eq(2038).all()
    assert summary.groupby("definition").restart.sum().eq(165).all()
    assert summary.groupby("definition").exit.sum().eq(698).all()
    print(summary[["definition","group","n","restart","exit","six","B","median","procedure_overlap"]].to_string(index=False))
    print("Only literal None most recently, or literal None and simultaneous entries:", single_none.sum(), hasnone.sum()-single_none.sum())
    out = pd.DataFrame(contrast,columns="definition event rd lo hi".split())
    risks = pd.DataFrame(intervals,columns="definition group event n count pct lo hi".split())
    print(out[out.event.eq("restart")].to_string(index=False))
    previous = pd.read_csv(Path(os.environ["PRIOR_ROOT"]) / "status/risk.csv")
    idx = ["group", "event"]
    checks = ["n", "count", "pct", "lo", "hi"]
    ref = previous[(previous.definition=="concurrent") & (previous.group!="all")].set_index(idx)[checks].sort_index()
    current = risks[risks.definition.eq("last_named_device")].set_index(idx)[checks].sort_index()
    assert current.index.equals(ref.index)
    assert np.allclose(ref.values, current.values, rtol=0, atol=1e-7, equal_nan=True)
    summary.to_csv(directory/"sensitivity_summary.csv",index=False,float_format="%.8f")
    out.to_csv(directory/"sensitivity_contrasts.csv",index=False,float_format="%.8f")
    risks.to_csv(directory/"sensitivity_risk.csv",index=False,float_format="%.8f")
    cross = pd.crosstab(original,remap)
    print(cross.to_string())
    cross.rename_axis('prior_group').to_csv(directory / "class_shifts.csv")
