"""A5-S1 to S5. All comparisons are exploratory and conditional on the archived folds."""
import json
import platform
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd

from .limits import ROOT, SIZES, digest
from .stability_fit import OUT, GRID, DRAWS, folder

RATES = list(range(0,100,10))
MODELS = ["LR","RF"]
REF = ROOT/"metrics/limits"


def save(data, name, columns=None, kind="metrics"):
    pd.DataFrame(data,columns=columns).to_csv(folder(kind)/(name+".csv"),index=False)


def matched():
    cells = pd.read_csv(REF/"A5_matched.csv").query("rate < 100")
    detail = pd.read_csv(REF/"A5_detail.csv").query("model=='Four' and rate < 100")
    orders = detail.groupby(["rate","fold","group","order"]).auc.mean().unstack()
    cells = cells.join(orders.rename(columns={0:"forward",1:"reverse"}),on=["rate","fold","group"])
    np.testing.assert_allclose((cells.forward+cells.reverse)/2,cells.Four,atol=1e-12)
    stability, deletions = [], []
    for r,g in cells.groupby("rate"):
        assert len(g)==15
        for m in MODELS:
            for label in ["Four","forward","reverse"]:
                d = g[label]-g[m]
                stability.append([r,m,label,d.mean(),d.median(),d.std(),d.min(),d.max(),
                                  d.quantile(.25),d.quantile(.75),(d>0).sum(),(d==0).sum(),(d<0).sum()])
            for f,part in g.groupby("fold"):
                deletions.append([r,m,f,-1,g.loc[g.fold!=f,"delta_"+m].mean()])
                for i,row in part.iterrows():
                    deletions.append([r,m,f,int(row.group),g.drop(i)["delta_"+m].mean()])
    save(cells,"S1_orders")
    save(stability,"S1_summary","rate model order mean median sd min max q25 q75 wins ties losses".split())
    save(deletions,"S1_exclusions",["rate","model","fold","group","remaining_delta"])


def paired():
    ci = pd.read_csv(ROOT/"statistics/limits/A5_intervals.csv")
    ci = ci.query("prompt=='Four' and rate<100").sort_values(["size","model","rate"]).copy()
    raw = np.load(ROOT/"statistics/limits/A5_deltas.npz")
    z = np.stack([raw[f"Four_{m}_n{n}_r{r}"] for n,m,r in zip(ci["size"],ci.model,ci.rate)])
    np.testing.assert_allclose(np.quantile(z,[.025,.975],axis=1).T,ci[["lower","upper"]],atol=1e-12)
    error = np.abs(z-ci.delta.to_numpy()[:,None])
    selected = ci["size"].to_numpy()==4
    assert z.shape==(120,5000) and selected.sum()==20
    maxima = {}
    for name,mask in [("matched",selected),("grid",np.ones(len(ci),bool))]:
        maxima[name] = error[mask].max(0)
        width = np.quantile(maxima[name],.95)
        ci.loc[mask,name+"_low"] = ci.loc[mask,"delta"]-width
        ci.loc[mask,name+"_high"] = ci.loc[mask,"delta"]+width
    save(ci,"S2_bands",kind="statistics")
    save(maxima,"S2_maxima",kind="statistics")
    interactions, results = [], []
    for m in MODELS:
        mask = selected & (ci.model.to_numpy()==m)
        draws = z[mask].T
        effect = draws[:,0]-draws[:,-1]
        point = ci.loc[mask,"delta"].to_numpy()
        interactions.append([m,point[0]-point[-1],*np.quantile(effect,[.025,.975])])
        for i,curve in enumerate(draws):
            # Skip exact zeros and keep the bracket between successive nonzero signs.
            ix = np.flatnonzero(curve)
            switches = np.flatnonzero(np.diff(np.sign(curve[ix])))
            left,right = (RATES[ix[switches[0]]],RATES[ix[switches[0]+1]]) if len(switches) else (-1,-1)
            results.append([m,i,effect[i],np.sign(curve[0]),np.sign(curve[-1]),len(switches),left,right])
    save(interactions,"S4_interaction",["model","effect","lower","upper"],"statistics")
    draws = pd.DataFrame(results,columns="model draw interaction start end changes left right".split())
    save(draws,"S4_draws",kind="statistics")
    counts = draws.groupby(["model","left","right"]).size().reset_index(name="count")
    save(counts.assign(fraction=counts["count"]/5000),"S4_first",kind="statistics")


def cell_auc(scores, meta):
    """Array axes are subset, parameter, mask cell. Score ties count half."""
    out = []
    for _,g in meta.reset_index().groupby(["rate","rep"]):
        z = scores[:,:,g.index]
        pos = g.y.to_numpy()==1
        d = z[:,:,pos,None]-z[:,:,None,~pos]
        out.append(((d>0).mean(axis=(-2,-1))+.5*(d==0).mean(axis=(-2,-1))))
    return np.stack(out,axis=-1)


def average_rates(values, rates):
    return np.stack([values[...,rates==r].mean(axis=-1) for r in RATES],axis=-1)


def summarize_fits():
    meta = pd.read_csv(ROOT/"metadata/limits/A6_masks.csv").set_index("row")
    original = pd.read_csv(REF/"A5_summary.csv").set_index(["model","size","rate"]).sort_index()
    qwen = original.loc["Four",0].loc[RATES,"auc"].to_numpy()
    records, params = [], []
    for n in SIZES:
        random = {m:[] for m in MODELS}
        sensitivity = {m:[] for m in MODELS}
        for fold in range(5):
            subset = meta[meta.fold==fold]
            keys = subset[["rate","rep"]].drop_duplicates().sort_values(["rate","rep"])
            rates = keys.rate.to_numpy()
            raw = dict(rate=rates,rep=keys.rep.to_numpy())
            for exp,store in [("S3",random),("S5",sensitivity)]:
                tag = f"{exp}_f{fold}_n{n}"
                with np.load(folder("predictions")/(tag+".npz")) as data:
                    np.testing.assert_array_equal(data["row"],subset.index)
                    assert data["ids"].shape==(DRAWS[n] if exp=="S3" else 3,n)
                    for m in MODELS:
                        values = cell_auc(data[m],subset)
                        assert np.all(values[...,rates==100]==.5)
                        raw[exp+"_"+m] = values
                        store[m].append(average_rates(values,rates))
            np.savez_compressed(folder("metrics")/f"auc_f{fold}_n{n}.npz",**raw)
        for m in MODELS:
            observed = original.loc[m,n].loc[RATES,"auc"].to_numpy()
            grid = np.mean(sensitivity[m],axis=(0,1))
            np.testing.assert_allclose(grid[2 if m=="LR" else 0],observed,rtol=0,atol=1e-12)
            for i,auc in enumerate(grid):
                params.extend([n,m,i,r,v,q-v] for r,v,q in zip(RATES,auc,qwen))
            # One random training list per fold vs the mean of three, as used in A5.
            curves = np.array(random[m])[:,:,0,:]
            single = curves.mean(axis=0)
            rng = np.random.default_rng([20261218,n])
            idx = rng.integers(DRAWS[n],size=(5,5000,3))
            triples = curves[np.arange(5)[:,None,None],idx].mean(axis=(0,2))
            np.savez_compressed(folder("statistics")/f"S3_{m}_{n}.npz",
                                indices=idx,single=single,triples=triples)
            for label,dist in [("single",single),("triples",triples)]:
                for r,col,v,q in zip(RATES,dist.T,observed,qwen):
                    records.append([n,m,r,label,v,q,col.mean(),col.std(ddof=1),
                                    *np.quantile(col,[.025,.5,.975]),(col<v).mean(),
                                    (col<q).mean(),(col==q).mean()])
    save(records,"S3_summary","size model rate sampling original Four mean sd q025 median q975 below_original below_Four tie_Four".split())
    save(params,"S5_summary","size model config rate auc delta".split())


def hashes(root):
    return {str(p.relative_to(root)):digest(p) for p in sorted(root.glob("*/stability/*"))
            if p.is_file() and p.name!="manifest.json"}


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    source = digest(ROOT/"metadata/limits/manifest.json")
    if sys.argv[1:]==["verify"]:
        info = json.loads((ROOT/"metadata/stability/manifest.json").read_text())
        assert info["a5"]==source and info["files"]==hashes(ROOT)
        print("Verified",len(info["files"]),"stability files")
    elif len(sys.argv)==1:
        from .stability_figures import plot
        matched()
        paired()
        summarize_fits()
        plot()
        info = dict(a5=source,python=platform.python_version(),platform=platform.platform(),
                    packages={k:version(k) for k in ["numpy","pandas","scipy","scikit-learn","matplotlib","joblib"]},
                    files=hashes(OUT))
        (folder("metadata")/"manifest.json").write_text(json.dumps(info,indent=2)+"\n")
        print("Generated",len(info["files"]),"stability files")
    else:
        raise SystemExit("python -m src.stability [verify]")
