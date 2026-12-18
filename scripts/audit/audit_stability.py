"""Independent checks on an A5-S1..S5 publication or staging directory."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

root = Path(sys.argv[1] if len(sys.argv)>1 else "results")
metrics = root/"metrics/stability"
stats = root/"statistics/stability"
plans = json.loads(Path("results/metadata/splits/baseline.json").read_text())
m = pd.read_csv("results/metadata/limits/A6_masks.csv").set_index("row")
labels = m.drop_duplicates("id").set_index("id").y.to_dict()
original = pd.read_csv("results/predictions/limits/A5_scores.csv",converters={"LR":float,"RF":float})
settings = json.loads((root/"metadata/stability/settings.json").read_text())
s3 = pd.read_csv(metrics/"S3_summary.csv")
s5 = pd.read_csv(metrics/"S5_summary.csv")
nfits = 0
for size,total in settings["draws"].items():
    n = int(size)
    means = {"LR":[],"RF":[]}
    for f in range(5):
        plan = plans[f"cleveland_{f}"]
        cells = np.load(metrics/f"auc_f{f}_n{n}.npz")
        panel = m[m.fold==f]
        base = original[(original.fold==f)&(original["size"]==n)].sort_values(["group","row"])
        for exp in ("S3","S5"):
            with np.load(root/f"predictions/stability/{exp}_f{f}_n{n}.npz") as data:
                ids = data["ids"]
                assert ids.shape==(total if exp=="S3" else 3,n)
                assert set(ids.ravel())<=set(plan["train"]) and set(ids.ravel()).isdisjoint(plan["test"])
                for row in ids:
                    assert len(set(row))==n and sum(labels[i] for i in row)==n//2
                if exp=="S5":
                    for j,row in enumerate(ids):
                        assert row[:min(n,8)].tolist()==plan["examples8"][j][:n]
                if n>4:
                    prev = {8:4,12:8,16:12,24:16,32:24}[n]
                    with np.load(root/f"predictions/stability/{exp}_f{f}_n{prev}.npz") as prior:
                        np.testing.assert_array_equal(prior["ids"][:len(ids)],ids[:,:prev])
                np.testing.assert_array_equal(data["row"],panel.index)
                for model in ("LR","RF"):
                    z = data[model]
                    assert np.isfinite(z).all() and z.min()>=0 and z.max()<=1
                    nfits += z.shape[0]*z.shape[1]
                    auc = cells[exp+"_"+model]
                    if exp=="S5":
                        np.testing.assert_allclose(z[:,2 if model=="LR" else 0].ravel(),base[model],atol=1e-12,rtol=0)
                    else:
                        means[model].append(auc[:,0,cells["rate"]==0].ravel())
                    for rate,rep in [(0,0),(60,2),(90,4)]:
                        mask = (panel.rate==rate)&(panel.rep==rep)
                        i = np.flatnonzero((cells["rate"]==rate)&(cells["rep"]==rep)).item()
                        expected = roc_auc_score(panel.y[mask],z[-1,-1,mask])
                        assert abs(expected-auc[-1,-1,i])<1e-12
    for model,values in means.items():
        a = np.array(values)
        with np.load(stats/f"S3_{model}_{n}.npz") as draws:
            np.testing.assert_allclose(draws["single"][:,0],a.mean(0))
            triples = a[np.arange(5)[:,None,None],draws["indices"]].mean((0,2))
            np.testing.assert_allclose(triples,draws["triples"][:,0])
            g = s3.query("size==@n and model==@model and rate==0 and sampling=='triples'")
            assert abs(g["mean"].item()-triples.mean())<1e-12
assert nfits==17170 and len(s5)==780
bands = pd.read_csv(stats/"S2_bands.csv")
raw = np.load("results/statistics/limits/A5_deltas.npz")
draws = pd.read_csv(stats/"S4_draws.csv")
for name,frame in [("matched",bands[bands["size"]==4]),("grid",bands)]:
    errors = [abs(raw[f"Four_{r.model}_n{r.size}_r{r.rate}"]-r.delta) for r in frame.itertuples()]
    width = np.percentile(np.maximum.reduce(errors),95)
    np.testing.assert_allclose(frame[name+"_high"]-frame.delta,width)
    np.testing.assert_allclose(frame.delta-frame[name+"_low"],width)
for model in ("LR","RF"):
    x = draws[draws.model==model]
    np.testing.assert_allclose(x.interaction,raw[f"Four_{model}_n4_r0"]-raw[f"Four_{model}_n4_r90"])
    for row in x.iloc[::37].itertuples():
        signs = [(r,np.sign(raw[f"Four_{model}_n4_r{r}"][row.draw])) for r in range(0,100,10)]
        signs = [pair for pair in signs if pair[1]!=0]
        flips = [(r,s) for (r,a),(s,b) in zip(signs,signs[1:]) if a!=b]
        assert len(flips)==row.changes and (flips or [(-1,-1)])[0]==(row.left,row.right)
excl = pd.read_csv(metrics/"S1_exclusions.csv")
source = pd.read_csv("results/metrics/limits/A5_matched.csv")
for r in excl.itertuples():
    drop = (source.fold==r.fold)&((source.group==r.group)|(r.group==-1))
    expected = source.loc[(source.rate==r.rate)&~drop,"delta_"+r.model].mean()
    assert abs(expected-r.remaining_delta)<1e-12
print("A5-S1 to S5 audit passed,",nfits,"fits checked")
