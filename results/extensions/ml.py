import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from data import cfg, masks, out, pilot, seed


def pipeline(name, init):
    models = {
        "LR": LogisticRegression(max_iter=1000),
        "RF": RandomForestClassifier(n_estimators=500, random_state=seed(5)),
        "HGB": HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=seed(6)),
        "SVM": SVC(),
        "KNN": KNeighborsClassifier(),
        "MLP": MLPClassifier(solver="lbfgs", max_iter=5000, random_state=seed(7, init))
    }
    continuous = make_pipeline(SimpleImputer(strategy="median"),
                               "passthrough" if name in ("RF","HGB") else StandardScaler())
    categorical = make_pipeline(SimpleImputer(strategy="most_frequent"),
                                OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    prep = ColumnTransformer([
        ("num", continuous, ["age","trestbps","chol","thalach","oldpeak"]),
        ("bin", SimpleImputer(strategy="most_frequent"), ["sex","fbs","exang"]),
        ("cat", categorical, ["cp","restecg"])
    ])
    return make_pipeline(prep, models[name])


def fit(name, x, y):
    cv = StratifiedKFold(cfg["inner"], shuffle=True, random_state=seed(8))
    runs = []
    for init in range(5 if name == "MLP" else 1):
        pipe = pipeline(name, init)
        params_grid = {"alpha": [1/c for c in cfg["grid"]["LR"]["C"]]} if name == "LR" else cfg["grid"][name]
        grid = {pipe.steps[-1][0]+"__"+k: v for k,v in params_grid.items()}
        result = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, refit=False,
                              error_score="raise").fit(x, y).cv_results_
        runs.append(result["mean_test_score"])
    means = np.mean(runs, axis=0)
    assert np.isfinite(means).all()
    params = result["params"][means.argmax()]
    log = dict(candidates=result["params"], auc_by_init=np.array(runs).tolist(), selected=params)
    return [pipeline(name,i).set_params(**params).fit(x,y) for i in range(len(runs))], log


if __name__ == "__main__":
    x, y, _, pool, query, _ = pilot()
    scores, searches = [], {}
    for name in cfg["grid"]:
        models, searches[name] = fit(name, x.loc[pool], y.loc[pool])
        for init, model in enumerate(models):
            for p, mask in masks(x.loc[pool.union(query)], "A1", 0, cfg["pilot_rates"]):
                test = x.loc[query].mask(mask.loc[query])
                s = model.decision_function(test) if name == "SVM" else model.predict_proba(test)[:,1]
                assert np.isfinite(s).all()
                scores.append(pd.DataFrame(dict(model=name,init=init,rate=p,id=query,y=y.loc[query].values,score=s)))
        print(name, "OK", len(models))
    pd.concat(scores).to_csv(out/"ml.csv",index=False)
    (out/"search.json").write_text(json.dumps(searches,indent=2))


def train_fold(key):
    from data import inputs, indices, run, save
    from threadpoolctl import threadpool_limits
    x,y,meta,rows,plans = inputs()
    plan = plans[key]
    train = plan["train"]
    idx = indices(meta,key,plan)
    path = run/f"ml_{key}.csv"
    if path.exists():
        old = pd.read_csv(path)
        assert old.row.tolist()==list(idx) and old.shape[1]==11
        return
    result, search = {"row":idx}, {}
    with threadpool_limits(limits=1):
        for name in cfg["grid"]:
            models,search[name] = fit(name,x.loc[train],y.loc[train])
            for i,model in enumerate(models):
                test = rows.loc[idx]
                s = model.decision_function(test) if name=="SVM" else model.predict_proba(test)[:,1]
                assert np.isfinite(s).all()
                result[f"{name}_{i}"] = s
            print(key,name,"OK",flush=True)
    (run/f"search_{key}.json").write_text(json.dumps(search,indent=2))
    save(pd.DataFrame(result),path)


def formal():
    from data import inputs
    from joblib import Parallel, delayed
    plans = inputs()[-1]
    Parallel(n_jobs=4)(delayed(train_fold)(k) for k in plans)
    print("CPU DONE")
