import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

cfg = json.loads(Path("config.json").read_text())
out = Path("results/pilot")
out.mkdir(parents=True, exist_ok=True)
fields = "age sex cp trestbps chol fbs restecg thalach exang oldpeak".split()


def seed(*keys):
    return int(np.random.SeedSequence([cfg["seed"], *keys]).generate_state(1)[0])


def load(site):
    path = Path("data/raw/heart.zip")
    if not path.exists():
        raw = (Path(os.environ["TEMP"]) / "c2-uci45-audit-1215.zip").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == cfg["sha256"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == cfg["sha256"]
    with ZipFile(path) as z:
        df = pd.read_csv(z.open(f"processed.{site}.data"), header=None, na_values="?")
    df.columns = fields + ["slope", "ca", "thal", "num"]
    df = df.dropna(subset=fields).query("trestbps > 0 and chol > 0").copy()
    assert df.num.isin(range(5)).all() and not df.duplicated(fields).any()
    df.index = [f"{site}-{i+1}" for i in df.index]
    return df[fields].astype(float), df.num.gt(0).astype(int)


def masks(x, kind, rep, rates):
    assert kind in ("A1", "MCAR", "MAR", "MNAR")
    score = np.random.default_rng(seed(1, rep)).logistic(size=x.shape)
    if kind in ("MAR", "MNAR"):
        g = x.copy()
        g["cp"] = x.cp.eq(4).astype(float)
        g["restecg"] = x.restecg.ne(0).astype(float)
        z = ((g - g.mean()) / g.std(ddof=0)).fillna(0).to_numpy()
        score += cfg["beta"] * (z[:, :1] if kind == "MAR" else z)
    ranks = (-score).argsort(axis=0).argsort(axis=0)
    if kind != "A1":
        ranks[:, 0] = len(x)
    for p in rates:
        assert 0 <= p <= 100
        yield p, pd.DataFrame(ranks < round(len(x)*p/100), index=x.index, columns=x.columns)


def pilot():
    x, y = load("cleveland")
    folds = pd.Series(-1, index=x.index)
    for i, (_, test) in enumerate(StratifiedKFold(cfg["folds"], shuffle=True,
                                                  random_state=seed(2)).split(x, y)):
        folds.iloc[test] = i
    train = folds.index[folds != 0]
    pool, query = train_test_split(train, test_size=cfg["pilot_n"], stratify=y.loc[train],
                                   random_state=seed(3))
    rng = np.random.default_rng(seed(4))
    examples = np.array([rng.choice(pool[y.loc[pool] == c], 4, replace=False)
                         for c in (0, 1)]).T.flatten().tolist()
    assert set(examples).isdisjoint(query)
    return x, y, folds, pool, query, examples


if __name__ == "__main__":
    x, y, folds, pool, query, examples = pilot()
    h, hy = load("hungarian")
    assert (len(x), y.sum(), len(h), hy.sum()) == (303, 139, 261, 98)
    assert x.merge(h, on=fields).empty
    folds.rename("fold").to_csv(out/"folds.csv")
    (out/"split.json").write_text(json.dumps(dict(pool=list(pool), query=list(query),
                                                 examples=examples), indent=2))
    for kind in ("A1", "MCAR", "MAR", "MNAR"):
        prev = False
        for p, m in masks(x, kind, 0, range(0, 101, 10)):
            assert (m | ~np.asarray(prev)).all().all()
            assert (m.sum().iloc[1:] == round(len(x)*p/100)).all()
            assert m.age.sum() == (round(len(x)*p/100) if kind == "A1" else 0)
            prev = m
    print("data and masks OK", len(pool), len(query), examples)


run = Path("results/stages123")
sites = ("cleveland", "hungarian")


def panels():
    frames = [load(s) for s in sites]
    x = pd.concat([a for a,b in frames])
    y = pd.concat([b for a,b in frames])
    return x,y


def prepare():
    run.mkdir(parents=True, exist_ok=True)
    x,y = panels()
    blocks, plans = [], {}
    for d,site in enumerate(sites):
        ids = x.index[x.index.str.startswith(site)]
        folds = StratifiedKFold(cfg["folds"], shuffle=True, random_state=seed(2))
        for f,(tr,te) in enumerate(folds.split(ids,y.loc[ids])):
            train, test = ids[tr],ids[te]
            key = f"{site}_{f}"
            samples = []
            for k in range(cfg["formal"]["example_sets"]):
                rng = np.random.default_rng(seed(4,d,f,k))
                ex = np.array([rng.choice(train[y.loc[train]==c],4,replace=False)
                               for c in (0,1)]).T.flatten().tolist()
                assert not set(ex).intersection(test)
                samples.append(ex)
            plans[key] = dict(train=list(train),test=list(test),examples8=samples)
    c = x.loc[x.index.str.startswith(sites[0])]
    for rep in range(cfg["formal"]["repeats"]):
        for p,m in masks(c,"A1",rep,cfg["rates"]):
            if rep and p in (0,100):
                continue
            assert m.sum().eq(round(len(c)*p/100)).all()
            bits = ["".join(map(str,r)) for r in m.to_numpy(dtype=int)]
            blocks.append(pd.DataFrame(dict(id=c.index,rate=p,rep=rep,bits=bits)))
    blocks.append(pd.DataFrame(dict(id=x.index.difference(c.index),rate=0,rep=0,bits="0000000000")))
    files = {"plan.json":json.dumps(plans,indent=2),"inputs.csv":pd.concat(blocks).to_csv(index=False,lineterminator="\n")}
    for name in ["config.json","data.py","ml.py","llm.py","requirements.lock"]:
        files[name] = Path(name).read_text()
    for name,text in files.items():
        dest = run/name
        if dest.exists():
            assert dest.read_text()==text, name
        else:
            dest.write_text(text)
    print("locked", len(plans), len(pd.concat(blocks)), "rows")


def inputs():
    for name in ("data.py","config.json","ml.py","llm.py"):
        assert (run/name).read_text()==Path(name).read_text()
    x,y = panels()
    meta = pd.read_csv(run/"inputs.csv",dtype={"bits":str})
    m = np.array([list(s) for s in meta.bits])=="1"
    rows = x.loc[meta.id].reset_index(drop=True).mask(m)
    return x,y,meta,rows,json.loads((run/"plan.json").read_text())


def indices(meta,key,plan):
    external = ~meta.id.str.startswith(key.split("_")[0])
    return meta.index[meta.id.isin(plan["test"]) | (external & meta.rate.eq(0))]


def save(frame,path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp,index=False)
    tmp.replace(path)
