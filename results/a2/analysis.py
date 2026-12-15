import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data import cfg, out


def crossing(a, b, da, db):
    if da * db >= 0:
        raise ValueError("strict sign change required")
    return a - da*(b-a)/(db-da)


def mixture(y, score, source_n, alpha):
    weights = np.r_[np.full(source_n, (1-alpha)/source_n),
                    np.full(len(y)-source_n, alpha/(len(y)-source_n))]
    return roc_auc_score(y, score, sample_weight=weights)


def validate():
    y = [0,1,0,1]
    s = [0,1,1,0]
    assert [mixture(y,s,2,a) for a in (0,.5,1)] == [1,.5,0]
    assert roc_auc_score(y, [1]*4) == .5
    assert np.isclose(crossing(.4,.5,-.01,.03),.425)
    try:
        crossing(.4,.5,.01,.03)
    except ValueError:
        return
    raise AssertionError("false crossing")


if __name__ == "__main__":
    validate()
    print("synthetic checks OK")
    speed = pd.read_csv(out/"speed.csv")
    scores = pd.read_csv(out/"scores.csv",dtype={"mask":str})
    ml = pd.read_csv(out/"ml.csv")
    keys = ["shots","rate","batch"]
    assert not scores.duplicated(keys+["id"]).any()
    assert not ml.duplicated(["model","init","rate","id"]).any()
    assert set(ml.model) == set(cfg["grid"])
    assert len(ml)==10*len(cfg["pilot_rates"])*cfg["pilot_n"]
    assert len(speed)==len(cfg["pilot_shots"])*len(cfg["pilot_rates"])*len(cfg["batches"])
    assert len(scores)==len(speed)*cfg["pilot_n"]
    assert scores.groupby(["id","rate"])["mask"].nunique().max()==1
    assert scores.groupby("id").y.nunique().max()==1
    assert set(scores.id)==set(ml.id)
    assert scores.groupby(keys).size().eq(cfg["pilot_n"]).all()
    assert ml.groupby(["model","init","rate"]).size().eq(cfg["pilot_n"]).all()
    assert scores["mask"].str.fullmatch("[01]{10}").all()
    assert scores.loc[scores.rate==0,"mask"].eq("0000000000").all()
    assert scores.mass.between(0,1.000001).all()
    assert np.isfinite(ml.score).all()
    times = speed.pivot(index="rate", columns=["shots","batch"], values="seconds")
    print("mixed batch hours", (55104*times[0,8].mean()+336888*times[4,2].mean())/32/3600)
    print("records",len(scores),len(ml))
    print(scores.groupby("shots").agg(min_tokens=("tokens","min"),max_tokens=("tokens","max"),
                                     min_mass=("mass","min"),median_mass=("mass","median")))
    print(speed.to_string(index=False))
    for b in cfg["batches"]:
        means = speed[speed.batch==b].groupby("shots").seconds.mean()/cfg["pilot_n"]
        hours = (55104*means[0]+336888*means[4])/3600
        print("batch",b,"base GPU hours",round(hours,2))


def metrics(y,s,w,threshold):
    pred = s >= threshold
    tn,fp,fn,tp = np.bincount(2*y+pred, weights=w, minlength=4)
    return [roc_auc_score(y,s,sample_weight=w),tp+tn,2*tp/(2*tp+fp+fn),
            fp/(tn+fp),fn/(tp+fn),fp-fn,w[s==threshold].sum()]


def read_q(path,idx):
    df = pd.read_csv(path,index_col="row")
    assert df.index.equals(idx) and df.mass.between(0,1.00001).all()
    assert np.isfinite(df.values).all()
    return df.z1-df.z0


def evaluate(gpu=True, forward_only=False):
    from data import inputs, indices, run
    x,y,meta,rows,plans = inputs()
    dest = run/("forward" if forward_only else "complete" if gpu else "supervised")
    dest.mkdir(exist_ok=True)
    if gpu:
        zero = read_q(run/"q_zero.csv",meta.index)
    core = ["Zero","Four","LR","RF"]
    curves, shifts, pairs = [], [], {}
    names = "auc accuracy f1 fpr fnr bias tie_rate".split()
    for key,plan in plans.items():
        site,fold = key.split("_")
        if forward_only and site != "cleveland":
            continue
        idx = indices(meta,key,plan)
        tr = plan["train"]
        assert set(plan["test"]).isdisjoint(tr)
        assert all(set(ex)<=set(tr) and len(set(ex))==8 for ex in plan["examples8"])
        df = pd.read_csv(run/f"ml_{key}.csv",index_col="row")
        assert df.index.equals(idx) and np.isfinite(df.values).all()
        if gpu:
            df["Zero_0"] = zero.loc[idx]
            for j in range(6):
                df[f"Four_{j}"] = read_q(run/f"q_{key}_{j}.csv",idx)
        m = meta.loc[idx]
        yy = y.loc[m.id].to_numpy()
        same = m.id.isin(plan["test"]).to_numpy()
        base = m.rate.eq(0).to_numpy()
        assert base.sum()==len(x)-len(tr)
        target = y.loc[tr].mean()
        weights = {}
        for std in (0,1):
            for a in range(0,101,10):
                w = np.zeros(len(yy))
                for domain,prob in ((same,1-a/100),(~same,a/100)):
                    use = base & domain
                    if std:
                        for c,frac in enumerate((1-target,target)):
                            group = use & (yy==c)
                            w[group] = prob*frac/group.sum()
                    else:
                        w[use] = prob/use.sum()
                assert np.isclose(w.sum(),1)
                weights[std,a] = w[base]
        for col in df:
            model,init = col.split("_")
            s = df[col].to_numpy()
            t = 0 if model in ("Zero","Four","SVM") else .5
            for (std,a),w in weights.items():
                shifts.append([site,fold,model,init,std,a,*metrics(yy[base],s[base],w,t)])
            if site!="cleveland":
                continue
            for (p,r),g in m[same].groupby(["rate","rep"]):
                v = df.loc[g.index,col].to_numpy()
                truth = y.loc[g.id].to_numpy()
                if p==100:
                    assert np.ptp(v)<1e-10
                curves.append([fold,model,init,p,r,*metrics(truth,v,np.full(len(g),1/len(g)),t)])
                if gpu and model in core and p<100:
                    diff = v[truth==1,None]-v[truth==0]
                    pairs.setdefault((fold,p,model),[]).append((diff>0)+.5*(diff==0))
        print("validated",key,flush=True)
    a = pd.DataFrame(curves,columns=["fold","model","init","rate","rep",*names])
    b = pd.DataFrame(shifts,columns=["source","fold","model","init","standard","external",*names])
    a.to_csv(dest/"a1_detail.csv",index=False)
    b.to_csv(dest/"shift_detail.csv",index=False)
    avg = a.groupby(["model","rate"])[names].mean()
    mix = b.groupby(["source","model","standard","external"])[names].mean()
    np.testing.assert_allclose(avg.xs(0,level="rate"),mix.loc["cleveland"].xs((0,0),level=("standard","external")))
    assert np.allclose(avg.xs(100,level="rate").auc,.5)
    avg.to_csv(dest/"a1.csv")
    mix.to_csv(dest/"shift.csv")
    print(avg.auc.unstack().round(4))
    print(mix.auc.unstack()[[0,100]].round(4))
    if gpu:
        bands(pairs,avg,dest)
    return dest


def bands(pairs,avg,dest):
    from data import seed
    rng = np.random.default_rng(seed(9))
    rates = list(range(0,100,10))
    comparisons = [(a,b) for a in ("Zero","Four") for b in ("LR","RF")]
    cols = [(a,b,p) for a,b in comparisons for p in rates]
    delta = np.array([avg.loc[(a,p),"auc"]-avg.loc[(b,p),"auc"] for a,b,p in cols])
    n = cfg["formal"]["bootstrap"]
    boot = np.zeros((n,len(cols)))
    check = np.zeros(len(cols))
    for i in range(cfg["folds"]):
        fold = str(i)
        matrix = np.array([np.mean(pairs[fold,p,a],axis=0)-np.mean(pairs[fold,p,b],axis=0)
                           for a,b,p in cols])
        check += matrix.mean((1,2))/cfg["folds"]
        pos,neg = matrix.shape[1:]
        u = rng.multinomial(pos,np.full(pos,1/pos),n)
        v = rng.multinomial(neg,np.full(neg,1/neg),n)
        # Average positive-negative comparisons using the same resampled IDs at all rates.
        boot += (u[:,:,None]*v[:,None,:]).reshape(n,-1) @ matrix.reshape(len(cols),-1).T / (pos*neg*cfg["folds"])
    np.testing.assert_allclose(delta,check,atol=1e-12)
    width = np.quantile(np.max(abs(boot-delta),axis=1),.95)
    pd.DataFrame(boot,columns=[f"{a}-{b}-{p}" for a,b,p in cols]).to_csv(dest/"bootstrap.csv",index=False)
    df = pd.DataFrame(cols,columns=["prompt","baseline","rate"])
    df["delta"],df["lower"],df["upper"] = delta,delta-width,delta+width
    df.to_csv(dest/"bands.csv",index=False)
    print("simultaneous halfwidth",width)
    for (a,b),g in df.groupby(["prompt","baseline"]):
        d = g.loc[g.delta.ne(0)]
        print(a,b,"brackets",[(l,r) for l,r,u,v in zip(d.rate,d.rate[1:],d.delta,d.delta[1:]) if u*v<0],
              "supported",g.lower.max()>0 and g.upper.min()<0)
    summary = avg.auc.unstack()[rates]
    summary["mean_drop"] = summary[0]-np.trapezoid(summary.to_numpy(),x=rates)/90
    summary.to_csv(dest/"robustness.csv")


def charts(dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a = pd.read_csv(dest/"a1.csv")
    b = pd.read_csv(dest/"shift.csv")
    palette = {"LR":"#184d80","RF":"#2d9384","Zero":"#b44f24","Four":"#7f479e"}
    fig, axes = plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for ax,title,df,axis in [
         (axes[0,0],"A1   Random missingness",a[a.rate<100],"rate"),
         (axes[0,1],"A1   Predicted minus observed prevalence",a[a.rate<100],"rate"),
         (axes[1,0],"B1   Cleveland to Hungary",b[(b.source=="cleveland") & (b.standard==0)],"external"),
         (axes[1,1],"B3   Hungary to Cleveland",b[(b.source=="hungarian") & (b.standard==0)],"external")]:
        metric = "bias" if ax is axes[0,1] else "auc"
        for name,color in palette.items():
            part = df[df.model==name]
            if not part.empty:
                ax.plot(part[axis],part[metric],".-",lw=2,color=color,label={"Zero":"0-shot","Four":"4-shot"}.get(name,name))
        if metric=="bias":
            ax.axhline(0,color="#67717b",ls=":")
        ax.set(title=title,xlabel="Missing fields (%)" if axis=="rate" else "Target population share (%)",
               ylabel="Positive rate gap" if metric=="bias" else "ROC-AUC")
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0,0].legend(ncol=2,fontsize=9)
    fig.savefig(dest/"overview.png",dpi=180)
    plt.close(fig)
    if not (dest/"bands.csv").exists():
        return
    bands_df = pd.read_csv(dest/"bands.csv")
    fig,axes = plt.subplots(1,2,figsize=(11,4),sharey=True,layout="constrained")
    for ax,prompt in zip(axes,["Zero","Four"]):
        for baseline in ("LR","RF"):
            g = bands_df[(bands_df.prompt==prompt)&(bands_df.baseline==baseline)]
            ax.plot(g.rate,g.delta,"o-",label=f"vs {baseline}",color=palette[baseline],ms=4)
            ax.fill_between(g.rate.to_numpy(),g.lower.to_numpy(),g.upper.to_numpy(),
                            alpha=.14,color=palette[baseline])
        ax.axhline(0,ls="--",color="black",lw=1)
        ax.set(title={"Zero":"Zero-shot","Four":"4-shot"}[prompt],xlabel="Missing fields (%)",ylim=(-.31,.04))
        ax.grid(alpha=.2)
        ax.legend(loc="lower left",ncol=2)
    axes[0].set_ylabel("ROC-AUC difference (Qwen minus baseline)")
    fig.suptitle("A1    Paired differences with simultaneous 95% bands")
    fig.savefig(dest/"differences.png",dpi=180)
    plt.close(fig)
