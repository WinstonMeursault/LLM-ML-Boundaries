"""A5-S3 random subsets and A5-S5 fixed-grid sensitivity, CPU only."""
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
from joblib import Parallel, delayed, parallel_config

from .limits import ROOT, SIZES, inputs
from .ml import pipeline

OUT = Path("outputs/stability")
SEED = 2026121805
DRAWS = dict(zip(SIZES, [500, 500, 200, 200, 100, 100]))
GRID = {
    "LR": [dict(alpha=a) for a in (.01, .1, 1., 10., 100.)],
    "RF": [dict(max_features=f, bootstrap=b, max_depth=d)
           for f,b,d in product(("sqrt", None), (True,False), (None,2))]
}


def folder(kind):
    path = OUT/kind/"stability"
    path.mkdir(parents=True, exist_ok=True)
    return path


def sample(x, y, m, fold):
    pool = x.index.difference(m[m.fold==fold].id)
    groups = [pool[y.loc[pool]==c] for c in (0,1)]
    draws = []
    for i in range(max(DRAWS.values())):
        rng = np.random.default_rng([SEED,fold,i])
        draws.append(np.column_stack([rng.permutation(g)[:16] for g in groups]).ravel())
    return np.array(draws,dtype=str)


def fit_batch(x, y, test, ids, grid):
    result = {k: np.empty((len(ids),len(params),len(test))) for k,params in grid.items()}
    for i, subset in enumerate(ids):
        train = sorted(subset)
        assert len(set(train))==len(train)==2*y.loc[train].sum()
        for name, configs in grid.items():
            for j, params in enumerate(configs):
                pipe = pipeline(name,0)
                pipe[-1].set_params(**params)
                pipe.fit(x.loc[train],y.loc[train])
                result[name][i,j] = pipe.predict_proba(test)[:,1]
    return result


def run():
    start = time.monotonic()
    x,y,m,rows,sets = inputs()
    plans = json.loads((ROOT/"metadata/splits/baseline.json").read_text())
    config = dict(seed=SEED, draws=DRAWS, grid=GRID, defaults={k:pipeline(k,0)[-1].get_params() for k in GRID})
    (folder("metadata")/"settings.json").write_text(json.dumps(config,indent=2)+"\n")
    jobs, pending = [], {}
    for f in range(5):
        sampled = sample(x,y,m,f)
        assert set(sampled.ravel()) <= set(plans[f"cleveland_{f}"]["train"])
        original = sets[sets.fold==f].id.to_numpy(str).reshape(3,32)
        test = rows[m.fold==f]
        for n in SIZES:
            for exp,ids,grid,step in [
                ("S5", original[:,:n], GRID, 3),
                ("S3", sampled[:DRAWS[n],:n], {"LR":[{}],"RF":[{}]}, 10)
            ]:
                tag = f"{exp}_f{f}_n{n}"
                pending[tag] = dict(ids=ids,row=test.index.to_numpy(),
                                    **{k:np.full((len(ids),len(g),len(test)),np.nan) for k,g in grid.items()})
                for i in range(0,len(ids),step):
                    jobs.append((tag,i,delayed(fit_batch)(x,y,test,ids[i:i+step],grid)))
    log = folder("logs")/"training.log"
    with log.open("w") as stream, parallel_config(backend="loky",inner_max_num_threads=1):
        batches = Parallel(n_jobs=8,return_as="generator")(task for _,_,task in jobs)
        for (tag,i,_),block in zip(jobs,batches,strict=True):
            data = pending[tag]
            end = i+len(block["LR"])
            for name,a in block.items():
                data[name][i:end] = a
            if end==len(data["ids"]):
                assert all(((data[k]>=0)&(data[k]<=1)).all() for k in GRID)
                np.savez_compressed(folder("predictions")/(tag+".npz"), **data)
                msg = f"{tag} subsets={end} rows={len(data['row'])} elapsed_s={time.monotonic()-start:.2f}"
                print(msg,flush=True)
                print(msg,file=stream,flush=True)
                del pending[tag]
    assert not pending


if __name__=="__main__":
    run()
