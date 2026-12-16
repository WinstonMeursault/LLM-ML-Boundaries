"""C4: post-hoc CPU analysis of archived Cleveland logits."""
import hashlib
import json
import logging
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

ROOT = Path("results")
OUT = Path("outputs/c4")
SEED, DRAWS = 20261216, 5000
SHARED = [0, 30, 60, 90, 100]
CELL = ["shots", "fold", "configuration", "rate", "rep"]
GROUP = ["shots", "rate", "method"]


def save(frame, name, folder="metrics"):
    path = OUT / folder / "calibration" / (name + ".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def inputs():
    meta = ROOT / "metadata"
    masks = pd.read_csv(meta / "masks/extensions.csv", dtype={"bits": str})
    base = pd.read_csv(meta / "masks/baseline.csv", dtype={"bits": str})
    pd.testing.assert_frame_equal(masks.set_index("row")[base.columns],
                                  base[base.id.str.startswith("cleveland-")], check_names=False)
    masks["fold"] = masks.fold.str.removeprefix("cleveland_").astype(int)
    patients = masks[["id", "fold", "y"]].drop_duplicates().copy()
    assert len(patients) == patients.id.nunique() == 303 and patients.y.sum() == 139
    assert not masks.duplicated(["id", "rate", "rep"]).any()
    assert masks.groupby(["rate", "rep"]).size().eq(303).all()
    assert len(masks) == 303 * 47 and masks.bits.str.fullmatch("[01]{10}").all()
    plans = json.loads((meta / "splits/baseline.json").read_text())
    examples = json.loads((meta / "prompts/examples.json").read_text())
    assert examples["reversed_0_zero"] == []
    for fold, g in patients.groupby("fold"):
        plan = plans[f"cleveland_{fold}"]
        assert set(plan["test"]) == set(g.id)
        assert set(plan["train"]) == set(patients.id) - set(g.id)
        for c in range(6):
            ids = plan["examples8"][c // 2][:4]
            assert len(set(ids)) == 4 and set(ids) <= set(plan["train"])
            assert examples[f"reversed_4_cleveland_{fold}_{c}"] == (ids[::-1] if c % 2 else ids)
        split = StratifiedKFold(3, shuffle=True, random_state=SEED + fold)
        for k, (_, test) in enumerate(split.split(g.id, g.y)):
            patients.loc[g.index[test], "subfold"] = k
    patients["subfold"] = patients.subfold.astype(int)
    save(patients, "subfolds", "metadata")
    masks = masks.merge(patients, validate="m:1")
    frames = []
    for shots, label in [(0, "zero"), (4, "four")]:
        expected = masks.merge(pd.DataFrame({"configuration": range(6 if shots else 1)}), how="cross")
        keys = ["row", "fold", "configuration"]
        for rev, prefix in enumerate(["baseline/", "ablation/reversed_"]):
            q = pd.read_csv(ROOT / "predictions" / f"{prefix}{label}_shot.csv")
            if shots:
                q = q[q.source == "cleveland"]
            else:
                assert q[["source", "configuration", "fold"]].isna().all().all()
                q = q.drop(columns="fold").assign(configuration=0).merge(masks[["row", "fold"]], on="row")
            q = q[q.row.isin(masks.row)].set_index(keys)[["z0", "z1"]]
            index = expected[expected.rate.isin(SHARED) if rev else expected.rate >= 0].set_index(keys).index
            assert q.index.is_unique and q.index.sort_values().equals(index.sort_values())
            assert np.isfinite(q.to_numpy()).all()
            expected = expected.join(q.add_suffix("_R" if rev else "_N"), on=keys, validate="1:1")
        frames.append(expected.assign(shots=shots))
    return pd.concat(frames, ignore_index=True)


def supervised(x, y):
    thresholds = np.append(np.unique(x), np.nextafter(x.max(), np.inf))
    h = x[:, None] >= thresholds
    j = h[y == 1].sum(0) * (y == 0).sum() - h[y == 0].sum(0) * y.sum()
    t = min(thresholds[j == j.max()], key=lambda v: (abs(v), -v))

    def loss(params):
        a, b = params
        z = a * x + b
        r = expit(z) - y
        return np.logaddexp(0, (1 - 2*y)*z).sum() + a*a/2, [r @ x + a, r.sum()]

    fit = minimize(loss, [1., 0.], jac=True, bounds=[(1e-6, None), (None, None)])
    assert fit.success, fit.message
    return t, *fit.x


def correct(data):
    data["N"] = data.z1_N - data.z0_N
    data["dR"] = data.z1_R - data.z0_R
    data["R"] = -data.dR
    data["L"] = (data.N - data.dR) / 2
    data["b"] = (data.N + data.dR) / 2
    p = (expit(data.N) + expit(data.R)) / 2
    data["P"] = logit(p.mask(data.L == 0, .5))
    paired = data.L.notna()
    assert paired.sum() == 36057
    assert (np.sign(data.loc[paired, "P"]) == np.sign(data.loc[paired, "L"])).all()
    paired_data = data[paired].copy()
    paired_data["visible"] = paired_data.bits.str.count("0")
    visible = paired_data.groupby(["shots","rate","visible","y"]).b.agg(["size","mean","std"])
    save(visible.reset_index(), "visible")
    params = []
    for key, g in data.groupby(CELL[:3]):
        blank = g[g.rate == 100].N.unique()
        assert len(blank) == 1 and (g[g.bits == "1111111111"].N == blank[0]).all()
        data.loc[g.index, "offset"] = blank[0]
        for k, test in g.groupby("subfold"):
            train = g[(g.rate == 0) & (g.subfold != k)]
            assert not set(train.id).intersection(test.id) and train.id.is_unique
            t, a, b = supervised(train.N.to_numpy(), train.y.to_numpy())
            params.append([*key, k, len(train), test.id.nunique(), t, a, b])
            data.loc[test.index, "J"] = test.N - t
            data.loc[test.index, "S"] = test.N * a + b
    save(pd.DataFrame(params, columns=CELL[:3]+["subfold","n_fit","n_test","threshold","slope","intercept"]),
         "fits", "metadata")
    data["C"] = data.N - data.offset
    for m in "NRCLPJS":
        if m != "J":
            data["p_"+m] = expit(data[m])
        data["h_"+m] = (data[m] >= 0).astype("Int8").mask(data[m].isna())
    save(data, "scores", "predictions")


def auc(y, z):
    diff = z[y == 1, None] - z[y == 0]
    return ((diff > 0) + .5 * (diff == 0)).mean()


def metrics(y, z, normal, method, bins):
    h = z >= 0
    tp = h @ y
    fp, fn = h.sum() - tp, y.sum() - tp
    fpr, fnr = fp / (len(y)-y.sum()), fn / y.sum()
    bias = (fp-fn)/len(y)
    tie = (z == 0).mean()
    strict = ((z > 0) == y).mean()
    acc = (h == y).mean()
    out = dict(auc=auc(y,z), accuracy=acc, balanced=1-(fpr+fnr)/2, f1=2*tp/(2*tp+fp+fn),
               fpr=fpr, fnr=fnr, bias=bias, abs_bias=abs(bias), flip_rate=(h != (normal >= 0)).mean(),
               tie_rate=tie, strict_acc=strict, half_acc=(strict+acc)/2,
               strict_bias=bias-tie, half_bias=bias-tie/2)
    if method == "J":
        return out
    p = expit(z)
    out.update(brier=np.mean((p-y)**2), nll=np.logaddexp(0,(1-2*y)*z).mean())
    for name, idx in [("ece", np.minimum(4,(p*5).astype(int))),
                      ("ece_rank", ((rankdata(p)-.5)*5/len(p)).astype(int))]:
        error = 0.
        for i in np.unique(idx):
            mask = idx == i
            error += abs(p[mask].sum()-y[mask].sum())
            if bins is not None and name == "ece":
                bins.append((i, mask.sum(), p[mask].mean(), y[mask].mean()))
        out[name] = error/len(y)
    return out


def evaluate(data):
    details, reliability, diagnostics, supervised_rows = [], [], [], []
    for key, g in data.groupby(CELL):
        y, n = g.y.to_numpy(), g.N.to_numpy()
        paired = key[3] in SHARED
        for m in ("NCRLP" if paired else "NC"):
            bins = []
            row = metrics(y, g[m].to_numpy(), n, m, bins)
            if m == "C":
                assert row["auc"] == auc(y,n)
            details.append(dict(zip(CELL,key), method=m, **row))
            reliability.extend([*key,m,*b] for b in bins)
        if paired:
            b = g.b.to_numpy()
            rho = np.corrcoef(rankdata(n), rankdata(g.R))[0,1] if g.N.nunique()>1 and g.R.nunique()>1 else np.nan
            diagnostics.append([*key,b.mean(),b.std(),*np.quantile(b,[.05,.25,.5,.75,.95]),
                                b[y==0].mean(),b[y==1].mean(),auc(y,b),rho,(g.h_N == g.h_R).mean()])
        for k, sub in g.groupby("subfold"):
            y, n = sub.y.to_numpy(), sub.N.to_numpy()
            for m in "NJS":
                row = metrics(y, sub[m].to_numpy(), n, m, None)
                assert row["auc"] == auc(y,n)
                supervised_rows.append(dict(zip(CELL,key), subfold=k, method=m, **row))
    save(pd.DataFrame(reliability,columns=CELL+["method","bin","count","confidence","observed"]), "bins")
    diag = pd.DataFrame(diagnostics,columns=CELL+["mean","sd","q05","q25","median","q75","q95",
                                                 "negative","positive","auc_b","rho","agreement"])
    save(diag,"components")
    for rows, prefix in [(details,""), (supervised_rows,"supervised_")]:
        frame = pd.DataFrame(rows)
        save(frame, prefix+"detail")
        metric_names = frame.columns.drop(CELL + ["method", "subfold"], errors="ignore")
        summary = frame.groupby(GROUP)[metric_names].mean().reset_index()
        summary["abs_mean_bias"] = summary.bias.abs()
        save(summary, prefix+"summary")
        if not prefix:
            validate(frame)
            main = summary
    return main


def validate(frame):
    old = ROOT / "metrics"
    normal = pd.read_csv(old / "missingness/A1_detail.csv")
    normal = normal[normal.model.isin(["Zero","Four"])].rename(columns={"init":"configuration"})
    normal["shots"] = normal.model.map({"Zero":0,"Four":4})
    rev = pd.read_csv(old / "ablation/C1_C3_detail.csv").query("variant == 'reversed'").copy()
    rev["configuration"] = rev.config.replace("zero","0").str.split("_").str[-1].astype(int)
    rev["fold"] = rev.fold.str[-1].astype(int)
    cols = ["auc","accuracy","f1","fpr","fnr","bias","tie_rate"]
    for method, reference in [("N", normal), ("R", rev)]:
        if method == "R":
            cols.append("flip_rate")
        expected = reference.set_index(CELL)[cols].sort_index()
        actual = frame[frame.method == method].set_index(CELL)[cols].sort_index()
        pd.testing.assert_frame_equal(actual, expected, atol=1e-12, rtol=0)
        archive = pd.read_csv(old / "ablation/C1_C3_prompts.csv")
        variant = "original" if method == "N" else "reversed"
        ref = archive[archive.variant == variant].set_index(["shots","rate"])[cols].sort_index()
        avg = actual.groupby(["shots","rate"]).mean().loc[ref.index]
        pd.testing.assert_frame_equal(avg,ref,atol=1e-12,rtol=0)
        logging.info("%s %d archived cells reproduced",method,len(actual))


def bootstrap(data, summary):
    rng = np.random.default_rng(SEED)
    patients = data.drop_duplicates("id").sort_values(["fold","y","id"])
    samples = {}
    for fold, g in patients.groupby("fold"):
        weights = []
        for _, group in g.groupby("y"):
            n = len(group)
            weights.append(rng.multinomial(n,np.full(n,1/n),size=DRAWS))
        samples[fold] = (g.id.tolist(), np.column_stack(weights))
    path = OUT / "statistics/calibration"
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / "patients.npz", ids=patients.id.to_numpy(str),
                        counts=np.column_stack([w for _, w in samples.values()]).astype("uint16"))
    columns = ["accuracy","bias","abs_bias","brier","nll","fpr","fnr","auc","abs_mean_bias"]
    effects, intervals = {}, []
    point = summary.set_index(GROUP)[columns]
    for (shots, rate), group in data.groupby(["shots","rate"]):
        for m in ("NCRLP" if rate in SHARED else "NC"):
            block = np.zeros((DRAWS+1,len(columns)))
            for fold, g in group.groupby("fold"):
                ids, counts = samples[fold]
                w = np.vstack([np.ones(len(ids)), counts])
                y = g.drop_duplicates("id").set_index("id").loc[ids,"y"].to_numpy()
                z = g.pivot(index=["configuration","rep"], columns="id", values=m)[ids].to_numpy()
                assert np.isfinite(z).all()
                h = z >= 0
                pos, neg = y==1, y==0
                wp, wn = w[:,pos]/pos.sum(), w[:,neg]/neg.sum()
                # AUC is a weighted positive-negative pair mean, with ties worth half.
                diff = z[:,pos,None] - z[:,None,neg]
                pairs = ((diff>0) + .5*(diff==0)).mean(0)
                bias = (w @ (h-y).T)/len(ids)
                block[:,:-1] += np.column_stack([
                    w @ (h==y).mean(0)/len(ids), bias.mean(1), np.abs(bias).mean(1),
                    w @ ((expit(z)-y)**2).mean(0)/len(ids),
                    w @ np.logaddexp(0,(1-2*y)*z).mean(0)/len(ids),
                    wn @ h[:,neg].mean(0), wp @ (~h[:,pos]).mean(0), ((wp @ pairs)*wn).sum(1)
                ])/len(samples)
            block[:,-1] = abs(block[:,1])
            np.testing.assert_allclose(block[0], point.loc[shots,rate,m], atol=1e-12, rtol=0)
            if m == "N":
                baseline = block
                continue
            delta = block - baseline
            name = f"s{shots}_r{rate}_{m}"
            effects[name] = delta[1:]
            for col, estimate, bounds in zip(columns,delta[0],np.quantile(delta[1:], [.025,.975],axis=0).T):
                intervals.append([shots,rate,m,col,estimate,*bounds])
    np.savez_compressed(path / "deltas.npz", columns=columns, **effects)
    save(pd.DataFrame(intervals,columns=GROUP+["metric","delta","lower","upper"]), "intervals","statistics")


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def manifest(root):
    return {str(p.relative_to(root)):digest(p) for p in sorted(root.glob("*/calibration/*"))
            if p.is_file() and p.name != "manifest.json"}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("C4 requires assertions enabled")
    location = "metadata/calibration/manifest.json"
    if sys.argv[1:] == ["verify"]:
        record = json.loads((ROOT / location).read_text())
        assert record["source"] == digest(ROOT / "manifest.json")
        assert record["files"] == manifest(ROOT)
        from .results import verify
        verify(ROOT)
        print(len(record["files"]), "C4 files verified")
    elif len(sys.argv) == 1:
        from importlib.metadata import version
        from .calibration_figures import plot

        from .results import verify
        verify(ROOT)
        logs = OUT / "logs/calibration"
        logs.mkdir(parents=True,exist_ok=True)
        logging.basicConfig(level=logging.INFO,format="%(message)s",
                            handlers=[logging.FileHandler(logs/"run.log",mode="w"),logging.StreamHandler()])
        data = inputs()
        logging.info("%d normal rows, %d paired reversals",len(data),data.z1_R.count())
        correct(data)
        summary = evaluate(data)
        bootstrap(data, summary)
        plot(data, summary, OUT)
        logging.info("%d paired draws, seed %d. Unweighted estimates reproduced.",DRAWS,SEED)
        logging.info("Completed CPU analysis and figures")
        record = dict(seed=SEED, draws=DRAWS, shared=SHARED, python=platform.python_version(),
                      platform=platform.platform(), source=digest(ROOT / "manifest.json"),
                      packages={k:version(k) for k in ["numpy","pandas","scipy","scikit-learn","matplotlib"]},
                      files=manifest(OUT))
        (OUT / location).write_text(json.dumps(record,indent=2)+"\n")
        print(len(record["files"]), "C4 files generated")
    else:
        raise SystemExit("python -m src.calibration [verify]")
