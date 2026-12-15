"""Summarize extensions with the same fold-level metrics as A1."""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analysis import metrics
from .data import fields, run, save, seed
from .extensions import dataset, dest, jobs, rates

names = "auc accuracy f1 fpr fnr bias tie_rate".split()
base = pd.read_csv(run/"complete/a1.csv").set_index(["model","rate"])
out = dest/"summary"
out.mkdir(exist_ok=True)


def measure(g,s,t):
    return metrics(g.y.to_numpy(),s.loc[g.index].to_numpy(),np.full(len(g),1/len(g)),t)


def read(path,idx):
    df = pd.read_csv(path,index_col="row")
    assert df.index.is_unique and np.isfinite(df.values).all()
    return df.loc[idx]


def qscore(path,idx,flip=False):
    df = read(path,idx)
    assert df.mass.between(0,1.00001).all()
    return (df.z1-df.z0)*(-1 if flip else 1)


def errors():
    _,_,m,_,plans = dataset()
    zero = qscore(run/"q_zero.csv",m.index)
    groups = []
    for key in plans:
        g = m[(m.fold==key)&m.rate.isin([0,70,90])]
        high = g[g.rate>0]
        ml = read(run/f"ml_{key}.csv",g.index)
        for j in range(-1,6):
            q = zero if j<0 else qscore(run/f"q_{key}_{j}.csv",g.index)
            for name in ["LR","RF"]:
                h = high.copy()
                h["baseline"],h["prompt"],h["config"] = name,("Zero" if j<0 else "Four"),j
                h["q"],h["ml"] = q.loc[h.index],ml.loc[h.index,name+"_0"]
                lookup = g[g.rate==0].reset_index(names="row").set_index("id").loc[h.id,"row"]
                h["q_full"] = q.loc[lookup].values
                h["ml_full"] = ml.loc[lookup,name+"_0"].values
                h["q_positive"] = h.q>=0
                h["ml_positive"] = h.ml>=.5
                h["q_corrected"] = ((h.q_full>=0)!=h.y)&(h.q_positive==h.y)
                h["ml_corrected"] = ((h.ml_full>=.5)!=h.y)&(h.ml_positive==h.y)
                groups.append(h)
    raw = pd.concat(groups).reset_index(names="row")
    assert len(raw)==303*2*5*7*2
    save(raw,out/"a4_pairs.csv")
    keys = ["rate","prompt","baseline","y","q_positive","ml_positive"]
    counts = raw.groupby(keys).size().rename("n").reset_index()
    counts["share"] = counts.n/counts.groupby(keys[:3]).n.transform("sum")
    save(counts,out/"a4_counts.csv")
    examples = raw.groupby(keys).sample(n=1,random_state=seed(40))
    extra = raw[raw.q_corrected|raw.ml_corrected].groupby(keys[:3]).sample(n=1,random_state=seed(41))
    save(pd.concat([examples,extra]).drop_duplicates(),out/"a4_cases.csv")
    print("A4 checked",len(raw))


def cpu():
    _,_,m,_,plans = dataset()
    curves,paths = [],[]
    for key in plans:
        sub = m[(m.fold==key)&(m.rate<100)]
        sizes = read(dest/f"sizes_{key}.csv",sub.index)
        mech = read(dest/f"mechanism_{key}.csv",sub.index)
        assert sizes.shape[1]==30
        for (p,r),g in sub.groupby(["rate","rep"]):
            for col in sizes:
                model,n,j = col.split("_")
                curves.append([key,p,r,model,n,j,*measure(g,sizes[col],.5)])
            for col in ["rf_native","rf_imputed"]:
                curves.append([key,p,r,col,"full",0,*measure(g,mech[col],.5)])
            a = mech.loc[g.index]
            paths.append([key,p,r,a.change_imputed.mean(),a.change_native.mean(),
                          (a.rf_imputed-a.rf_base).abs().mean(),a.delta_logit.abs().mean(),
                          *a[fields].abs().mean().tolist()])
    raw = pd.DataFrame(curves,columns=["fold","rate","rep","model","size","draw",*names])
    save(raw,out/"cpu_detail.csv")
    avg = raw.groupby(["model","size","rate"])[names].mean()
    np.testing.assert_allclose(avg.loc[("rf_imputed","full")],base.loc["RF"].iloc[:10],rtol=0,atol=1e-10)
    np.testing.assert_allclose(avg.loc[("rf_native","full",0)],base.loc[("RF",0)],atol=1e-10)
    for model in ("LR","RF"):
        for p in range(0,100,10):
            avg.loc[(model,"full",p),:] = base.loc[(model,p)].values
    avg.sort_index().to_csv(out/"a3_d1.csv")
    paths = pd.DataFrame(paths,columns=["fold","rate","rep","leaf_change","native_leaf_change",
                                        "abs_rf_shift","abs_lr_logit_shift",*fields])
    save(paths,out/"d2_detail.csv")
    paths.drop(columns=["fold","rep"]).groupby("rate").mean().to_csv(out/"d2.csv")
    differences = []
    for model in ("LR","RF"):
        for n in ("32","64","128","full"):
            for prompt in ("Zero","Four"):
                for p in range(0,100,10):
                    differences.append([model,n,prompt,p,base.loc[(prompt,p),"auc"]-avg.loc[(model,n,p),"auc"]])
    dif = pd.DataFrame(differences,columns=["baseline","size","prompt","rate","delta"])
    save(dif,out/"a3_differences.csv")
    print(avg.auc.unstack()[[0,50,90]].round(4))
    fig,axes = plt.subplots(2,2,figsize=(11,6.4),layout="constrained")
    limit = dif.delta.abs().max()
    for ax,((model,prompt),g) in zip(axes.flat,dif.groupby(["baseline","prompt"])):
        tab = g.pivot(index="size",columns="rate",values="delta").loc[["32","64","128","full"]]
        im = ax.imshow(tab,aspect="auto",cmap="RdBu",vmin=-limit,vmax=limit)
        ax.set_xticks(range(10),tab.columns)
        ax.set_yticks(range(4),tab.index)
        ax.set_title(("Zero-shot" if prompt=="Zero" else "4-shot")+" minus "+model)
        for (i,j),val in np.ndenumerate(tab.values):
            ax.text(j,i,f"{val:.2f}",ha="center",va="center",fontsize=8,
                    color="white" if abs(val)>.6*limit else "black")
    fig.supxlabel("Missing fields (%)")
    fig.supylabel("Supervised training records")
    fig.colorbar(im,ax=axes,label="ROC-AUC difference",shrink=.8)
    fig.savefig(out/"training.png",dpi=180)
    plt.close(fig)


def gpu(partial=False):
    _,_,m,_,plans = dataset()
    curves,quality = [],[]
    for variant,k,name,ids,idx in jobs(m,plans):
        tag = f"{variant}_{k}_{name}"
        if partial and not (dest/f"q_{tag}.csv").exists():
            continue
        q = pd.read_csv(dest/f"q_{tag}.csv",index_col="row")
        assert q.index.equals(idx) and np.isfinite(q.values).all() and q.mass.between(0,1.00001).all()
        quality.append([tag,len(idx),q.mass.min(),q.mass.mean(),(~q.top.isin([15,16])).sum()])
        score = (q.z1-q.z0)*(-1 if variant=="reversed" else 1)
        if k in (0,4):
            original = qscore(run/f"q_{name}.csv",idx)
        for (fold,p,r),g in m.loc[idx].groupby(["fold","rate","rep"]):
            flips = ((score.loc[g.index]>=0)!=(original.loc[g.index]>=0)).mean() if k in (0,4) else np.nan
            if p==100:
                assert score.loc[g.index].nunique()==1
            curves.append([variant,k,name,fold,p,r,flips,*measure(g,score,0)])
    if partial:
        partial_df = pd.DataFrame(curves,columns=["variant","shots","config","fold","rate","rep","flip_rate",*names])
        print(partial_df.groupby(["variant","shots","rate"]).auc.agg(["mean","count"]).round(4))
        return
    assert len(quality)==122
    save(pd.DataFrame(quality,columns="tag rows min_mass mean_mass other".split()),out/"quality.csv")
    raw = pd.DataFrame(curves,columns=["variant","shots","config","fold","rate","rep","flip_rate",*names])
    save(raw,out/"prompt_detail.csv")
    avg = raw.groupby(["variant","shots","rate"])[["flip_rate",*names]].mean()
    for k,model in [(0,"Zero"),(4,"Four")]:
        for p in rates+[100]:
            avg.loc[("original",k,p),names] = base.loc[(model,p)].values
    avg = avg.sort_index()
    avg.to_csv(out/"prompts.csv")
    print(avg.auc.unstack().round(4))
    fig,axes = plt.subplots(1,3,figsize=(13,4.6),sharey=True,layout="constrained")
    for ax,variant,title in zip(axes,["anonymous","reversed","shots"],["C1   Anonymous fields","C2   Reversed labels","C3   Example count"]):
        for k in [0,4,2,8]:
            if variant!="shots" and k in (2,8):
                continue
            v = "original" if k in (0,4) else variant
            color = {0:"#116897",4:"#c25123",2:"#29805e",8:"#874fa6"}[k]
            ax.plot(rates,avg.loc[(v,k)].loc[rates,"auc"],"o-",label=f"{k}-shot",color=color)
            if variant!="shots":
                ax.plot(rates,avg.loc[(variant,k)].loc[rates,"auc"],"s--",label=f"{k}-shot modified",color=color)
        ax.set(title=title,xlabel="Missing fields (%)",xticks=rates)
        ax.axhline(.5,lw=1,color="gray",ls=":")
        ax.legend(fontsize=8)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("ROC-AUC")
    fig.savefig(out/"prompts.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    for task in sys.argv[1:]:
        {"cpu":cpu,"errors":errors,"gpu":gpu}[task]()
