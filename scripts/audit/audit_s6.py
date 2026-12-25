"""Check published S6 summaries and resampled endpoint AUCs independently."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

root = Path("results")
metrics = root/"metrics/s6"
stats = root/"statistics/s6"
meta = root/"metadata/s6"
for file in ["manifest.json","analysis.json"]:
    data = json.loads((meta/file).read_text())
    for name,digest in data.get("files",data).items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name

pairs = pd.read_csv(metrics/"paired.csv")
summary = pd.read_csv(metrics/"summary.csv")
intervals = pd.read_csv(stats/"intervals.csv")
boot = np.load(stats/"bootstrap.npz")
patients = np.load(root/"statistics/calibration/patients.npz")
masks = pd.read_csv(meta/"masks.csv")
cpu = pd.read_csv(root/"predictions/s6/cpu.csv")
assert len(pairs)==700 and len(summary)==63 and len(intervals)==28
for cohort,selection in [("original",pairs.group<3),("new",pairs.group>=3),("all",pairs.group>=0)]:
    means = pairs[selection].groupby("rate")[["Four","LR","RF"]].mean()
    published = summary[summary.cohort==cohort].pivot(index="rate",columns="model",values="auc")
    np.testing.assert_allclose(means,published[means.columns],atol=1e-12,rtol=0)
    if cohort=="original":
        continue
    delta = means[["LR","RF"]].rsub(means.Four,axis=0).to_numpy()
    draws = boot[cohort]
    width = np.percentile(abs(draws-delta).max(axis=(1,2)),95)
    ci = intervals[intervals.cohort==cohort].sort_values(["rate","model"])
    for col,v in [("delta",delta),("band_low",delta-width),("band_high",delta+width),
                  ("lower",np.percentile(draws,2.5,axis=0)),("upper",np.percentile(draws,97.5,axis=0))]:
        np.testing.assert_allclose(ci[col],v.ravel(),atol=1e-12,rtol=0)

# Compare direct weighted ROC calculations to the vectorized pair-credit calculation.
for rate,draw in [(0,0),(90,4999)]:
    w = pd.Series(patients["counts"][draw],index=patients["ids"])
    differences = []
    for f in range(5):
        test = masks[(masks.fold==f)&(masks.rate==rate)].set_index("row")
        for j,count in enumerate(boot[f"new_counts_f{f}"][draw],3):
            if not count:
                continue
            cell = test.join(cpu[(cpu.group==j)&(cpu.fold==f)].set_index("row")[["LR","RF"]])
            for d in (0,1):
                q = pd.read_csv(root/f"predictions/s6/gpu/f{f}_g{j:02}_d{d}.csv").set_index("row")
                cell["Four"] = q.z1-q.z0
                for _,g in cell.groupby("rep"):
                    auc = [roc_auc_score(g.y,g[k],sample_weight=g.id.map(w)) for k in ["Four","LR","RF"]]
                    differences.extend([[auc[0]-auc[1],auc[0]-auc[2]]]*int(count))
    expected = boot["new"][draw,list(boot["rates"]).index(rate)]
    np.testing.assert_allclose(np.mean(differences,axis=0),expected,atol=1e-12,rtol=0)
print("Verified S6 hashes, cohort AUCs, intervals and two paired bootstrap draws")
