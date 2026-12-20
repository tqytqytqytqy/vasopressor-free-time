"""Audit item 226732 among MIMIC-IV patients at the 24 h landmark. Aggregate outputs only."""
import csv
import gzip
import os
from pathlib import Path
import subprocess
import sys
from contextlib import redirect_stdout
import io

import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ["PRIOR_ROOT"])
sys.path.insert(0, str(BASE / "status"))
from run import co, c, t, H
from core import classify
from audit import procedure
import audit
from verify_status import separate

def raw_values():
    src = t.data / "icu/chartevents.csv.gz"
    stay = c.loc[co.index].reset_index().set_index("stay_id").pid
    with gzip.open(src, "rt") as handle:
        columns = next(csv.reader(handle))
    items = [226732, 223849, 229314, 224685]
    args = ["rg", "-z", "--no-filename", "--no-line-number", "-F"]
    for item in items:
        args.extend(["-e", f",{item},"])
    keep = ["subject_id", "stay_id", "itemid", "charttime", "storetime", "warning", "value", "valuenum", "valueuom"]
    blocks = []
    with subprocess.Popen(args + [str(src)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        raw = pd.read_csv(process.stdout, names=columns, usecols=keep, chunksize=300000,
                          dtype={"value": "string"}, keep_default_na=False, low_memory=False)
        for chunk in raw:
            rows = chunk[chunk.stay_id.isin(stay.index) & chunk.itemid.isin(items)].copy()
            if rows.empty:
                continue
            rows["pid"] = rows.stay_id.map(stay)
            assert rows.subject_id.eq(rows.pid.map(c.subject_id)).all()
            start = pd.to_datetime(rows.pid.map(c.intime)) + pd.to_timedelta(rows.pid.map(co.t24), unit="s")
            for source, dest in [("charttime", "dt"), ("storetime", "ds")]:
                rows[dest] = (pd.to_datetime(rows[source], format="mixed", errors="raise") - start).dt.total_seconds()
            rows = rows[rows.dt.gt(-6*H) & rows.dt.le(0)].copy()
            rows["warning"] = pd.to_numeric(rows.warning.replace("", "0"), errors="raise")
            rows["valuenum"] = pd.to_numeric(rows.valuenum.replace("", None), errors="raise")
            blocks.append(rows[["pid", "itemid", "dt", "ds", "value", "valuenum", "valueuom", "warning"]])
        assert process.wait() == 0
    df = pd.concat(blocks, ignore_index=True)
    df["namex"] = df.value.str.strip().str.lower().astype("object")
    df["none"] = df.namex.eq("none")
    df["room_air"] = df.namex.str.contains(r"room\s*air|ambient|^ra$|^air$", regex=True, na=False)
    return df

def main():
    df = raw_values()
    observed = df[df.warning.eq(0)].copy()
    timely = observed[observed.ds.ge(observed.dt) & observed.ds.le(0)].copy()
    devices = timely[timely.itemid.eq(226732)].copy()
    candidate = devices[devices.namex.ne("")].copy()
    default = pd.read_csv(io.StringIO("v\nNone\n"), dtype={"v":"string"})
    print("Default NA for literal 'None':", bool(default.v.isna().iloc[0]), flush=True)
    audit.HERE = HERE
    with redirect_stdout(io.StringIO()):
        proc = procedure()
    # Replicate pandas default token semantics on each unique string, including literal None.
    # By parsing the actual values again, we avoid depending on a private parser token list.
    values = observed.value.drop_duplicates().reset_index(drop=True)
    sample = io.StringIO()
    pd.DataFrame({"v": values}).to_csv(sample, index=False)
    sample.seek(0)
    default_values = pd.read_csv(sample, dtype={"v":"string"})
    assert len(default_values)==len(values)
    tokens = set(values[default_values.v.isna()])
    assert default.v.isna().all() and tokens.difference({""}) == {"None"}
    standard = observed.copy()
    standard.loc[standard.value.isin(tokens), "namex"] = ""
    group, totals = classify(standard, proc, co, H)
    assert group.equals(separate(standard, proc))
    assert [totals[k] for k in ["supported", "other_device", "uncertain", "no_device"]] == [552,559,927,829]
    literal_group, _ = classify(observed, proc, co, H)
    assert literal_group.equals(separate(observed, proc))
    print("Changed assignments preserving raw strings:", (literal_group!=group).sum(), flush=True)
    assert (group != literal_group).sum() == 26
    assert group[group!=literal_group].eq("other_device").all()
    assert literal_group[group!=literal_group].eq("uncertain").all()
    data = []
    for scope, frame in [("all", df), ("nonwarning", observed), ("by_landmark", timely)]:
        rows = frame[frame.itemid.eq(226732)]
        for name, index in [("eligible", group.index), ("uncertain", group[group.eq("uncertain")].index)]:
            g = rows[rows.pid.isin(index)]
            data.append({"scope":scope, "group":name, "n":len(index), "rows":len(g), "patients":g.pid.nunique(),
                         "empty":g[g.namex.eq("")].pid.nunique(), "none":g[g.none].pid.nunique(),
                         "room_air":g[g.room_air].pid.nunique(),
                         "nonblank_lost_default":g[g.namex.ne("") & g.value.isin(tokens)].pid.nunique()})
    summary = pd.DataFrame(data)
    summary.to_csv(HERE / "entry_counts.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    masked = candidate[~candidate.value.isin(tokens)]
    recent = masked[masked.dt.eq(masked.groupby("pid").dt.transform("max"))]
    unique_values = recent.groupby("pid").namex.nunique()
    first = recent.drop_duplicates("pid").set_index("pid").namex
    airway = {"endotracheal tube", "tracheostomy tube"}
    oxygen = {"nasal cannula","face tent","non-rebreather","bipap mask","high flow nasal cannula","oxymizer","medium conc mask","venti mask","cpap mask"}
    counts = pd.Series(index=group[group.eq("uncertain")].index, dtype="object")
    source_stays = set(df.loc[df.itemid.eq(226732), "pid"])
    nonwarning_stays = set(observed.loc[observed.itemid.eq(226732), "pid"])
    timely_stays = set(devices.pid)
    informative_stays = set(candidate.pid)
    for pid in counts.index:
        if pid not in first.index:
            if pid not in source_stays:
                key = "no_device_row"
            elif pid not in nonwarning_stays:
                key = "warnings_only"
            elif pid not in timely_stays:
                key = "timing_ineligible"
            elif pid not in informative_stays:
                key = "blank_only_by_hour24"
            else:
                key = "NA_token_only_by_hour24"
        elif unique_values.loc[pid] > 1:
            key = "multiple_latest_devices"
        elif first.loc[pid] in airway:
            key = "airway_conflict_or_uncorroborated"
        elif first.loc[pid] in oxygen:
            key = "oxygen_device_conflict"
        else:
            key = "other_or_ambiguous"
        counts.loc[pid] = key
    assert counts.notna().all() and len(counts)==927
    assert counts.isin(["no_device_row","warnings_only","timing_ineligible"]).sum() == 583
    assert counts.eq("NA_token_only_by_hour24").sum() == 246
    assert counts.index.isin(first.index).sum() == 98
    result = counts.value_counts().rename_axis("reason").reset_index(name="n")
    result.to_csv(HERE / "indeterminate.csv", index=False)
    print(result.to_string(index=False),flush=True)
    eligible_intervals = set(proc.loc[proc.itemid.eq(225792)&proc.dt.le(0)&proc.de.gt(0),'pid'])
    comparison = group.to_frame(name="stratum")
    comparison["interval"] = comparison.index.isin(eligible_intervals)
    comparison['restart'] = co.R.le(co.t24+24*H)
    comparison["left"] = ~comparison.restart & co.endsec.le(co.t24+24*H) & ~co.stopd & ~(co.dsec.gt(co.dcsec)&co.endsec.eq(co.dcsec))
    totals = comparison.groupby("stratum").agg(n=("restart","size"),restart=("restart","sum"),live_exit=("left","sum"),procedure=("interval","sum"))
    assert list(totals.loc["uncertain",["restart","live_exit"]]) == [50,415]
    totals.to_csv(HERE/"validation.csv")
    print(totals.to_string())
    from sensitivity import additional
    additional(HERE, observed, candidate, proc, group, literal_group)

if __name__ == "__main__":
    main()
