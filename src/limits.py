"""A5 matched training records and A6 visible fields, Cleveland CPU study."""
import json
import logging
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .calibration import digest
from .data import fields, load
from .ml import pipeline
from .results import verify

ROOT = Path("results")
OUT = Path("outputs/limits")
SIZES = (4, 8, 12, 16, 24, 32)
SEED = 20261218
KEY = ["fold", "group", "rate", "rep"]
METRICS = ["auc", "accuracy", "balanced", "fpr", "fnr", "bias", "f1"]


def save(df, name, kind="metrics"):
    folder = OUT / kind / "limits"
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / (name + ".csv"), index=False)


def inputs():
    x, y = load("cleveland")
    m = pd.read_csv(ROOT/"metadata/masks/extensions.csv", dtype={"bits":str}).set_index("row")
    m["fold"] = m.fold.str[-1].astype(int)
    assert (m.y == m.id.map(y)).all() and m.index.is_unique and len(m) == 14241
    hidden = np.array([list(bits) for bits in m.bits]) == "1"
    m["visible"] = 10-hidden.sum(1)
    m["field"] = np.where(m.visible == 1, np.array(fields)[(~hidden).argmax(1)], "")
    rows = x.loc[m.id].set_axis(m.index).mask(hidden)
    assert (rows.count(axis=1) == m.visible).all()
    plans = json.loads((ROOT/"metadata/splits/baseline.json").read_text())
    prompts = json.loads((ROOT/"metadata/prompts/examples.json").read_text())
    subsets = []
    for f in range(5):
        plan = plans[f"cleveland_{f}"]
        assert set(plan["test"]) == set(m[m.fold == f].id)
        assert set(plan["train"]) == set(x.index)-set(plan["test"])
        for j, ex in enumerate(plan["examples8"]):
            assert y.loc[ex].tolist() == [0,1]*4
            for d in (0,1):
                assert prompts[f"shots_8_cleveland_{f}_{2*j+d}"] == ex[::-1 if d else 1]
                assert prompts[f"reversed_4_cleveland_{f}_{2*j+d}"] == ex[:4][::-1 if d else 1]
            rng = np.random.default_rng([SEED,f,j])
            pool = sorted(set(plan["train"])-set(ex))
            extra = [rng.permutation([i for i in pool if y[i] == c])[:12] for c in (0,1)]
            ids = ex + np.column_stack(extra).ravel().tolist()
            assert len(set(ids)) == 32 and set(ids) <= set(plan["train"])
            subsets.extend((f,j,k,i,y[i]) for k,i in enumerate(ids,1))
    subsets = pd.DataFrame(subsets,columns=["fold","group","position","id","y"])
    return x, y, m, rows, subsets


def train(f, j, subset, x, y, test, sizes):
    result = []
    with threadpool_limits(limits=1):
        for n in sizes:
            ids = sorted(subset.id[:n])
            assert y.loc[ids].sum() == n//2
            frame = pd.DataFrame(dict(row=test.index, fold=f, group=j, size=n))
            for name in ("LR","RF"):
                model = pipeline(name,0).fit(x.loc[ids],y.loc[ids])
                frame[name] = model.predict_proba(test)[:,1]
            result.append(frame)
    return pd.concat(result)


def references(m):
    scores = pd.read_csv(ROOT/"predictions/calibration/scores.csv",dtype={"bits":str})
    for col in ["bits","id","fold","y","rate","rep"]:
        assert scores[col].eq(scores.row.map(m[col])).all()
    zero = scores[scores.shots==0].set_index("row")
    four = scores[scores.shots==4].set_index(["row","fold","configuration"])
    eight = pd.read_csv(ROOT/"predictions/ablation/eight_shot.csv").set_index(four.index.names)
    expected = four[four.rate.isin([0,30,60,90])].index
    assert eight.index.is_unique and expected.sort_values().equals(eight.index.sort_values())
    four["Eight"] = eight.z1-eight.z0
    four = four.reset_index().rename(columns={"N":"Four","L":"FourL"})
    four["group"] = four.configuration//2
    base = pd.read_csv(ROOT/"predictions/baseline/supervised.csv",converters={"LR_0":float,"RF_0":float})
    base = base[(base.source=="cleveland") & base.row.isin(m.index)].set_index("row")
    assert base.index.is_unique and base.fold.eq(m.loc[base.index,"fold"]).all()
    fixed = m.assign(LR=base.LR_0,RF=base.RF_0,Zero=zero.N,ZeroL=zero.L)
    assert fixed[["LR","RF","Zero"]].notna().all().all()
    assert len(four)==6*len(m) and four.Four.notna().all()
    return fixed, four


def metrics(y, z, model, w=None):
    h = z >= (.5 if model in ("LR","RF") else 0)
    pos = y==1
    if w is None:
        w = np.ones(len(y))
    tp, fp = w[h & pos].sum(), w[h & ~pos].sum()
    p, n = w[pos].sum(), w[~pos].sum()
    if p and n:
        if len(y) < 100 and np.all(w == 1):
            diff = z[pos,None]-z[~pos]
            auc = ((diff>0)+.5*(diff==0)).mean()
        else:
            auc = roc_auc_score(y,z,sample_weight=w)
    else:
        auc = np.nan
    return [auc,(tp+n-fp)/(n+p), (tp/p+1-fp/n)/2 if p and n else np.nan,
            fp/n if n else np.nan, 1-tp/p if p else np.nan, (tp+fp-p)/(p+n),
            2*tp/(p+tp+fp) if p+tp+fp else np.nan]


def a5(pred, m, four):
    # Reuse the same patient draws as C4. Keep all masks and example orders together.
    draws = np.load(ROOT/"statistics/calibration/patients.npz")
    counts = pd.DataFrame(draws["counts"].astype(float),columns=draws["ids"])
    detail, matrices = [], {}
    def collect(frame, models, size, order):
        for key,g in frame.groupby(KEY):
            y = g.y.to_numpy()
            for model in models:
                z = g[model].to_numpy()
                if np.isnan(z).all():
                    continue
                assert np.isfinite(z).all()
                detail.append([*key,size,order,model,*metrics(y,z,model)])
                f, j, rate, rep = key
                diff = z[y==1,None]-z[y==0]
                a = (diff>0)+.5*(diff==0)
                matrices.setdefault((f,rate,size,model),[]).append(a)

    ordered = pred.join(m[["rate","rep","y"]],on="row").sort_values("row")
    for size,g in ordered.groupby("size"):
        collect(g,["LR","RF"],size,-1)
    for order in (0,1):
        collect(four[four.configuration%2==order].sort_values("row"),["Four","Eight"],0,order)
    detail = pd.DataFrame(detail,columns=KEY+["size","order","model",*METRICS])
    save(detail,"A5_detail")
    summary = detail.groupby(["rate","size","model"])[METRICS].mean()
    save(summary.reset_index(),"A5_summary")
    for model,shots in [("Four",4),("Eight",8)]:
        ref = pd.read_csv(ROOT/"metrics/ablation/C1_C3_prompts.csv")
        ref = ref[(ref.shots==shots)&(ref.variant==("original" if shots==4 else "shots"))]
        actual = summary.xs(model,level="model").droplevel("size")
        cols = ["auc","accuracy","fpr","fnr","bias","f1"]
        np.testing.assert_allclose(actual.loc[ref.rate,cols],ref[cols],atol=1e-12,rtol=0)
    boot = {}
    for f,fold in m[m.rate==0].sort_index().groupby("fold"):
        for _,cell in m[m.fold==f].sort_index().groupby(["rate","rep"]):
            assert cell.id.tolist()==fold.id.tolist()
        pos, neg = [counts[fold[fold.y==c].id].to_numpy() for c in (1,0)]
        for (k,r,n,model),arrays in matrices.items():
            if k != f:
                continue
            pair = np.mean(arrays,axis=0)
            vals = ((pos @ pair)*neg).mean(1)/pos.shape[1]
            key = (r,n,model)
            boot[key] = boot.get(key,0)+np.r_[pair.mean(),vals]/5
    by_set = detail[detail["size"].isin([0,4]) & (detail.model!="Eight")]
    by_set = by_set.groupby(["rate","fold","group","model"]).auc.mean().unstack()
    for model in ["LR","RF"]:
        by_set["delta_"+model] = by_set.Four-by_set[model]
    save(by_set.reset_index(),"A5_matched")
    intervals, archive = [], {}
    for (r,n,model),v in boot.items():
        assert abs(v[0]-summary.loc[(r,n,model),"auc"]) < 1e-12
        if not n:
            continue
        for prompt in ["Four","Eight"]:
            if prompt=="Eight" and (n!=8 or (r,0,prompt) not in boot):
                continue
            delta = boot[r,0,prompt]-v
            archive[f"{prompt}_{model}_n{n}_r{r}"] = delta[1:]
            intervals.append([r,n,prompt,model,delta[0],*np.quantile(delta[1:],[.025,.975])])
    save(pd.DataFrame(intervals,columns=["rate","size","prompt","model","delta","lower","upper"]),
         "A5_intervals","statistics")
    np.savez_compressed(OUT/"statistics/limits/A5_deltas.npz",**archive)
    return summary.reset_index()


def a6(fixed, four):
    prompts = {c:g.set_index('row') for c,g in four.groupby('configuration')}
    detail, coverage = [], []
    for scope, rates in [("all",range(0,100,10)),("paired",[0,30,60,90]),("r90",[90])]:
        panel = fixed[fixed.rate.isin(rates)].copy()
        panel["count"] = panel.visible.clip(upper=3) if scope=="r90" else panel.visible
        panels = [("count",str(k),g) for k,g in panel.groupby("count")]
        panels += [("field",k,g) for k,g in panel[panel.visible==1].groupby("field")]
        for axis,level,g in panels:
            # Nested masks can repeat an identical patient-pattern across rates.
            unique = g.drop_duplicates(["id","bits"])
            coverage.append([scope,axis,level,len(g),len(unique),unique.id.nunique(),
                             unique[unique.y==1].id.nunique()])
            models = ["LR","RF","Zero"] + ([] if scope=="all" else ["ZeroL"])
            for f,cell in unique.groupby("fold"):
                w = 1/cell.groupby("id").id.transform("size").to_numpy()
                for model in models:
                    detail.append([scope,axis,level,f,-1,model,
                                   *metrics(cell.y.to_numpy(),cell[model].to_numpy(),model,w)])
                for c in range(6):
                    for model in (["Four"] if scope=="all" else ["Four","FourL"]):
                        z = prompts[c].loc[cell.index,model].to_numpy()
                        assert np.isfinite(z).all()
                        detail.append([scope,axis,level,f,c,model,*metrics(cell.y.to_numpy(),z,model,w)])
    keys = ["scope","axis","level"]
    save(pd.DataFrame(coverage,columns=keys+["rows","patterns","patients","positive"]),"A6_coverage")
    detail = pd.DataFrame(detail,columns=keys+["fold","configuration","model",*METRICS])
    save(detail,"A6_detail")
    groups = detail.groupby(keys+["model"])
    summary = groups[METRICS].mean()
    summary["valid_auc_cells"] = groups.auc.count()
    summary["cells"] = groups.size()
    summary = summary.reset_index()
    save(summary,"A6_summary")
    return summary


def main():
    from concurrent.futures import ThreadPoolExecutor
    from .limits_figures import plot
    from .calibration import manifest
    verify(ROOT)
    source = ROOT/"metadata/calibration/manifest.json"
    assert manifest(ROOT) == json.loads(source.read_text())["files"]
    logs = OUT/"logs/limits"
    logs.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format="%(message)s",
                        handlers=[logging.FileHandler(logs/"run.log",mode="w"),logging.StreamHandler()])
    x,y,m,rows,sets = inputs()
    fixed,four = references(m)
    save(sets,"A5_subsets","metadata")
    save(m.reset_index(),"A6_masks","metadata")
    logging.info("Validated %d masks, %d nested lists and both prompt orders",len(m),len(sets)//32)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(a6,fixed,four)
        jobs = Parallel(n_jobs=4)(delayed(train)(f,j,g,x,y,rows[m.fold==f],SIZES)
                                  for (f,j),g in sets.groupby(["fold","group"]))
        pred = pd.concat(jobs,ignore_index=True)
        assert len(pred)==len(m)*3*len(SIZES) and not pred.duplicated(["row","group","size"]).any()
        assert pred.fold.eq(pred.row.map(m.fold)).all()
        save(pred,"A5_scores","predictions")
        logging.info("A5 %d paired LR/RF rows, sizes %s",len(pred),SIZES)
        small = a5(pred,m,four)
        visible = pending.result()
    logging.info("A5 prompt replication and 5000 paired draws complete. A6 %d summaries",len(visible))
    plot(small,visible,OUT)
    info = dict(seed=SEED,sizes=SIZES,bootstrap="C4 patients.npz",platform=platform.platform(),
                python=platform.python_version(),original=digest(ROOT/"manifest.json"),c4=digest(source),
                packages={k:version(k) for k in ["numpy","pandas","scipy","scikit-learn","matplotlib","joblib"]},
                models={k:pipeline(k,0)[-1].get_params() for k in ["LR","RF"]},files=hashes(OUT))
    (OUT/"metadata/limits/manifest.json").write_text(json.dumps(info,indent=2,default=str)+"\n")


def hashes(root):
    return {str(p.relative_to(root)):digest(p) for p in sorted(root.glob("*/limits/*"))
            if p.is_file() and p.name!="manifest.json"}


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if sys.argv[1:]==["verify"]:
        info = json.loads((ROOT/"metadata/limits/manifest.json").read_text())
        assert hashes(ROOT)==info["files"]
        assert digest(ROOT/"manifest.json")==info["original"]
        assert digest(ROOT/"metadata/calibration/manifest.json")==info["c4"]
        print("Verified",len(info["files"]),"A5/A6 files")
    elif len(sys.argv)==1:
        main()
    else:
        raise SystemExit("python -m src.limits [verify]")
