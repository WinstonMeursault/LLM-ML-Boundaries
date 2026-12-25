"""Check every A5-S6 prediction and report new groups separately from A5."""
import json
import sys

import numpy as np
import pandas as pd

from .limits import METRICS, ROOT, digest, metrics
from .s6 import COLS, OUT, RATES, design


def verify_archive():
    manifest = ROOT/"metadata/s6/manifest.json"
    files = json.loads(manifest.read_text())
    assert len(files)==191
    for name,expected in files.items():
        if digest(ROOT/name)!=expected:
            raise ValueError(f"Checksum mismatch: {name}")
    print("Verified",len(files),"S6 source files")


def summarize(check_only=False):
    verify_archive()
    meta = ROOT/"metadata/s6"
    pred = ROOT/"predictions/s6"
    logs = ROOT/"logs/s6"
    _,_,m,_,groups = design()
    pd.testing.assert_frame_equal(pd.read_csv(meta/"masks.csv",dtype={"bits":str}).fillna(""),
                                  m.reset_index().fillna(""))
    subset = pd.read_csv(meta/"groups.csv")
    assert len(subset)==400
    cpu = pd.read_csv(pred/"cpu.csv",converters={"LR":float,"RF":float})
    assert len(cpu)==len(m)*17 and not cpu.duplicated(["row","group"]).any()
    assert cpu["size"].eq(4).all() and cpu.fold.eq(cpu.row.map(m.fold)).all()
    assert (logs/"gpu.exit").read_text().strip()=="0"
    assert "GPU DONE" in (logs/"gpu.log").read_text()
    assert len(list((pred/"gpu").glob("*.csv")))==170
    assert np.isfinite(cpu[["LR","RF"]]).all().all()
    original = pd.read_csv("results/metrics/limits/A5_detail.csv")
    original = original[original.rate.isin(RATES)&((original["size"]==4)|(original.model=="Four"))]
    keys = ["fold","group","rate","rep","model","order"]
    expected = {(f,j,r,k,model,order) for f,r,k in m[["fold","rate","rep"]].drop_duplicates().values
                for j in range(3) for model,order in [("LR",-1),("RF",-1),("Four",0),("Four",1)]}
    assert len(original)==len(expected)==15*31*4
    assert set(original[keys].itertuples(index=False,name=None))==expected
    assert np.isfinite(original[METRICS]).all().all()
    detail = []
    for (f,j),ids in groups.items():
        assert subset[(subset.fold==f)&(subset.group==j)].id.tolist()==ids
        if j<3:
            continue
        cell = m[m.fold==f].copy()
        base = cpu[(cpu.fold==f)&(cpu.group==j)].set_index("row")
        np.testing.assert_array_equal(base.index,cell.index)
        cell[["LR","RF"]] = base[["LR","RF"]]
        for d in [0,1]:
            q = pd.read_csv(pred/"gpu"/f"f{f}_g{j:02}_d{d}.csv").set_index("row")
            np.testing.assert_array_equal(q.index,cell.index)
            assert np.isfinite(q[COLS]).all().all() and q.tokens.gt(0).all()
            assert q.mass.between(0,1.00001).all()
            cell[f"Four{d}"] = q.z1-q.z0
        if check_only:
            continue
        for (rate,rep),g in cell.groupby(["rate","rep"]):
            for name in ["LR","RF","Four0","Four1"]:
                model = name[:4]
                order = int(name[-1]) if model=="Four" else -1
                detail.append([f,j,rate,rep,order,model,*metrics(g.y.to_numpy(),g[name].to_numpy(),model)])
    if check_only:
        print("Matched 85 new groups, both orders, and 15 original groups")
        return
    OUT.mkdir(exist_ok=True,parents=True)
    frame = pd.DataFrame(detail,columns=["fold","group","rate","rep","order","model",*METRICS])
    assert len(frame)==85*31*4 and np.isfinite(frame[METRICS]).all().all()
    frame.to_csv(OUT/"detail.csv",index=False)
    all_cells = pd.concat([original,frame]).groupby(["fold","group","rate","model"])[METRICS].mean()
    assert len(all_cells)==100*7*3
    auc = all_cells.auc.unstack()
    for name in ["LR","RF"]:
        auc["delta_"+name] = auc.Four-auc[name]
    auc.to_csv(OUT/"paired.csv")
    tables = []
    index = all_cells.index.get_level_values("group")
    for label,mask in [("new",index>=3),("original",index<3),("all",index>=0)]:
        table = all_cells[mask].groupby(["rate","model"]).mean().reset_index()
        tables.append(table.assign(cohort=label))
        report = auc[auc.index.get_level_values("group").isin(index[mask])].groupby("rate").mean()
        print(label, "\n".join(line.rstrip() for line in report.round(5).to_string().splitlines()))
    pd.concat(tables).to_csv(OUT/"summary.csv",index=False)
    print("A5-S6 summaries saved to",OUT)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["verify"],["summarize"]):
        raise SystemExit("python -m src.s6_summary verify|summarize")
    summarize(check_only=sys.argv[1]=="verify")
