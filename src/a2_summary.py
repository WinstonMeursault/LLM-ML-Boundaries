"""Validate and summarize the three A2 missingness mechanisms."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .a2 import dataset, dest, kinds, rates, run, save
from .analysis import metrics

names = "auc accuracy f1 fpr fnr bias tie_rate".split()
colors = ["#166291", "#bf6224", "#338573"]


def qscore(name,idx,rows,before):
    path = f"q_{name}.csv"
    q = pd.read_csv(dest/path,index_col="row")
    assert q.index.equals(idx) and np.isfinite(q.values).all()
    assert q.mass.between(0,1.000001).all()
    copied = q[q.a1_row>=0]
    orig = pd.read_csv(run/path,index_col="row").loc[copied.a1_row]
    np.testing.assert_allclose(before.loc[copied.a1_row],rows.loc[copied.index],rtol=0,atol=0,equal_nan=True)
    np.testing.assert_allclose(copied[orig.columns],orig,atol=1e-12,rtol=0)
    print(name,"scores",len(q),"from A1",len(copied),"top outside labels",(~q.top.isin([15,16])).sum())
    return q.z1-q.z0


def summarize(full):
    x,y,old,before,plans,meta,rows = dataset()
    assert (meta.y.values==y.loc[meta.id].values).all()
    path = dest/("complete" if full else "supervised")
    path.mkdir(exist_ok=True)
    if full:
        zero = qscore("zero",meta.index,rows,before)
    details = []
    for fold,plan in plans.items():
        idx = meta.index[meta.fold==fold]
        assert set(meta.loc[idx,"id"])==set(plan["test"])
        df = pd.read_csv(dest/f"ml_{fold}.csv",index_col="row")
        assert df.index.equals(idx) and df.shape[1]==10 and np.isfinite(df.values).all()
        if full:
            df["Zero_0"] = zero.loc[idx]
            for j in range(6):
                df[f"Four_{j}"] = qscore(f"{fold}_{j}",idx,rows,before)
        for (kind,p,r),g in meta.loc[idx].groupby(["kind","rate","rep"]):
            truth = g.y.to_numpy()
            weights = np.full(len(g),1/len(g))
            assert len(g)==len(plan["test"])
            for col,s in df.loc[g.index].items():
                model,init = col.split("_")
                t = 0 if model in ("SVM","Zero","Four") else .5
                vals = metrics(truth,s.to_numpy(),weights,t)
                details.append([kind,p,r,fold,model,init,*vals])
    raw = pd.DataFrame(details,columns=["kind","rate","rep","fold","model","init",*names])
    assert len(raw)==3*46*5*(17 if full else 10)
    save(raw,path/"detail.csv")
    rep = raw.groupby(["model","kind","rate","rep"])[names].mean()
    rep.to_csv(path/"replicates.csv")
    avg = rep.groupby(["model","kind","rate"]).mean()
    avg.to_csv(path/"metrics.csv")
    rep.groupby(["model","kind","rate"]).std().to_csv(path/"mask_sd.csv")
    base = pd.read_csv(run/"complete/a1.csv").query("rate==0").set_index("model")
    for kind in kinds:
        zero_rows = avg.xs((kind,0),level=("kind","rate"))
        np.testing.assert_allclose(zero_rows,base.loc[zero_rows.index,names],atol=1e-12,rtol=0)
    auc = avg.auc.unstack()[rates]
    auc["mean_drop"] = auc[0]-np.trapezoid(auc.to_numpy(),x=rates)/90
    auc.to_csv(path/"robustness.csv")
    print("All A1 zero points match",len(raw))
    print(auc[[0,50,90,"mean_drop"]].round(4))
    audit = pd.read_csv(dest/"mask_audit.csv").groupby(["kind","rate"]).mean()
    print(audit.xs(50,level="rate").round(4))
    if full:
        plots(avg,path)


def plots(avg,path):
    models = ["LR","RF","Zero","Four"]
    fig,axes = plt.subplots(2,4,figsize=(14,6.5),sharex=True,sharey="row",layout="constrained")
    for col,(model,label) in enumerate(zip(models,["Logistic regression","Random forest","Zero-shot","4-shot"])):
        axes[0,col].set_title(label)
        for kind,color in zip(kinds,colors):
            part = avg.loc[(model,kind)]
            for i,name in enumerate(("auc","bias")):
                axes[i,col].plot(part.index,part[name],marker="o",ms=3,label=kind,color=color)
        axes[1,col].set_xlabel("Eligible fields missing (%)")
        for i,level in enumerate((.5,0)):
            ax = axes[i,col]
            ax.axhline(level,color="#858585",ls="--",lw=1)
            ax.grid(axis="y",alpha=.22)
            ax.spines[["top","right"]].set_visible(False)
            ax.set_xticks([0,30,60,90])
    axes[0,0].set_ylabel("ROC-AUC")
    axes[1,0].set_ylabel("Predicted minus observed\npositive rate")
    axes[0,0].legend(loc="lower left",fontsize=8)
    fig.suptitle("A2    Age always observed   /   Nine fields eligible for masking",fontsize=15)
    fig.savefig(path/"overview.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    summarize("--cpu" not in sys.argv)
