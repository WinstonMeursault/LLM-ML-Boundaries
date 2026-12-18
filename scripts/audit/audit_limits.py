"""Check matched budgets, stored bootstrap draws and selected A6 strata."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

root = Path(sys.argv[1] if len(sys.argv)>1 else "results")
meta = root/"metadata/limits"
subsets = pd.read_csv(meta/"A5_subsets.csv")
plans = json.loads(Path("results/metadata/splits/baseline.json").read_text())
for (fold,j),g in subsets.groupby(["fold","group"]):
    plan = plans[f"cleveland_{fold}"]
    assert g.id.tolist()[:8] == plan["examples8"][j]
    assert set(g.id) <= set(plan["train"]) and set(g.id).isdisjoint(plan["test"])
    assert g.id.nunique()==32 and g.y.tolist()==[0,1]*16

m = pd.read_csv(meta/"A6_masks.csv",dtype={"bits":str}).set_index("row")
assert (m.visible==m.bits.str.count("0")).all()
q = pd.read_csv("results/predictions/baseline/four_shot.csv")
q = q[(q.source=="cleveland") & q.row.isin(m.index)].copy()
q["Four"] = q.z1-q.z0
q["group"] = q.configuration//2
q = q.join(m.drop(columns="fold"),on="row")
pred = pd.read_csv(root/"predictions/limits/A5_scores.csv",converters={"LR":float,"RF":float})
pred = pred[pred["size"]==4].join(m.drop(columns="fold"),on="row")
draws = np.load("results/statistics/calibration/patients.npz")
w = pd.Series(draws["counts"][0],index=draws["ids"])
deltas = np.load(root/"statistics/limits/A5_deltas.npz")
ref = pd.read_csv(root/"metrics/limits/A5_matched.csv")
for rate in (0,90):
    avg = []
    for table,models in [(q,["Four"]),(pred,["LR","RF"])]:
        for model in models:
            cols = ["fold","group","rep"]+(["configuration"] if model=="Four" else [])
            sample = table[table.rate==rate]
            for weighted in (False,True):
                values = [roc_auc_score(g.y,g[model],sample_weight=g.id.map(w) if weighted else None)
                          for _,g in sample.groupby(cols)]
                if weighted:
                    avg.append(np.mean(values))
                else:
                    np.testing.assert_allclose(np.mean(values),ref[ref.rate==rate][model].mean(),atol=1e-12)
    for model,v in zip(["LR","RF"],avg[1:]):
        np.testing.assert_allclose(avg[0]-v,deltas[f"Four_{model}_n4_r{rate}"][0],atol=1e-12)

summary = pd.read_csv(root/"metrics/limits/A6_summary.csv")
for field in ["cp","thalach","oldpeak"]:
    test = q[(q.field==field)&(q.rate<100)].drop_duplicates(["id","configuration"])
    assert test.visible.eq(1).all()
    values = [roc_auc_score(g.y,g.Four) for _,g in test.groupby(["fold","configuration"])]
    value = summary.query("scope=='all' and level==@field and model=='Four'").auc.item()
    np.testing.assert_allclose(np.mean(values),value,atol=1e-12)
assert summary.query("axis=='count' and level=='0'").auc.eq(.5).all()
print("A5 matching, independent AUC and resampling, A6 fields and blank checks passed")
