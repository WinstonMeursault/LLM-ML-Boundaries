"""A5-S6 paired AUC checks with shared patient and demonstration draws."""
import numpy as np
import pandas as pd

from .s6 import OUT, RATES
from .s6_summary import ROOT, summarize

MODELS = ["LR","RF"]
DRAWS = 5000
SEED = 20261222


def pair_scores(z, y):
    # Group, repetition/order, patient. Average pair credits before resampling.
    diff = z[:,:,y==1,None]-z[:,:,None,y==0]
    return ((diff>0)+.5*(diff==0)).mean(1)


def analyze():
    masks = pd.read_csv(ROOT/"metadata/s6/masks.csv")
    cpu = pd.concat([pd.read_csv(ROOT/f"predictions/{file}",converters={"LR":float,"RF":float})
                     for file in ("limits/A5_scores.csv","s6/cpu.csv")])
    cpu = cpu[cpu["size"]==4].set_index(["fold","group","row"])
    old = pd.read_csv(ROOT/"predictions/baseline/four_shot.csv").query("source=='cleveland'")
    old = old.set_index(["fold","configuration","row"])
    pairs = pd.read_csv(OUT/"paired.csv").set_index(["fold","rate","group"]).sort_index()
    patient = np.load(ROOT/"statistics/calibration/patients.npz")
    counts = pd.DataFrame(patient["counts"].astype(float),columns=patient["ids"])
    starts = {"new":3,"all":0}
    rng = np.random.default_rng(SEED)
    boot = {name:np.zeros((DRAWS,len(RATES),2)) for name in starts}
    archive = {"seed":SEED, "rates":RATES, "models":MODELS}
    for f,m in masks.groupby("fold"):
        order = m[m.rate==0].id
        y = m[m.rate==0].y.to_numpy()
        w = counts[order].to_numpy()
        wp,wn = w[:,y==1],w[:,y==0]
        assert (wp.sum(1)==wp.shape[1]).all() and (wn.sum(1)==wn.shape[1]).all()
        weights = (wp[:,:,None]*wn[:,None,:]).reshape(DRAWS,-1)
        weights /= weights.shape[1]
        credits = np.empty((20,len(RATES),2,weights.shape[1]))
        z = []
        for j in range(20):
            for d in (0,1):
                if j<3:
                    q = old.loc[f,2*j+d].loc[m.row]
                else:
                    path = ROOT/f"predictions/s6/gpu/f{f}_g{j:02}_d{d}.csv"
                    q = pd.read_csv(path).set_index("row").loc[m.row]
                z.append((q.z1-q.z0).to_numpy())
        qwen = np.array(z).reshape(20,2,-1)
        for k,r in enumerate(RATES):
            g = m[m.rate==r]
            assert all(s.id.tolist()==order.tolist() for _,s in g.groupby("rep"))
            q = pair_scores(qwen[:,:,m.rate==r].reshape(20,-1,len(y)),y)
            ref = pairs.loc[f,r]
            np.testing.assert_allclose(q.mean((1,2)),ref.Four,atol=1e-12,rtol=0)
            for b,model in enumerate(MODELS):
                idx = pd.MultiIndex.from_product([[f],range(20),g.row])
                vals = cpu.loc[idx,model].to_numpy().reshape(20,-1,len(y))
                base = pair_scores(vals,y)
                np.testing.assert_allclose(base.mean((1,2)),ref[model],atol=1e-12,rtol=0)
                credits[:,k,b] = (q-base).reshape(20,-1)
        # Reuse each within-fold set of draws across rates, models, orders and masks.
        patient_delta = (weights @ credits.reshape(-1,weights.shape[1]).T).reshape(DRAWS,20,len(RATES),2)
        for name,start in starts.items():
            n = 20-start
            times = rng.multinomial(n,np.full(n,1/n),size=DRAWS)
            archive[f"{name}_counts_f{f}"] = times.astype("uint8")
            boot[name] += np.einsum("bg,bgrm->brm",times,patient_delta[:,start:])/(5*n)
    intervals, switches, endpoints = [], [], []
    for name,draws in boot.items():
        archive[name] = draws
        frame = pairs.reset_index()
        frame = frame[frame.group>=starts[name]]
        point = frame.groupby("rate")[["delta_LR","delta_RF"]].mean().to_numpy()
        width = np.quantile(abs(draws-point).max(axis=(1,2)),.95)
        for b,model in enumerate(MODELS):
            curves = draws[:,:,b]
            for k,r in enumerate(RATES):
                vals = frame[frame.rate==r]["delta_"+model]
                a = point[k,b]
                intervals.append([name,model,r,a,*np.quantile(curves[:,k],[.025,.975]),a-width,a+width,
                                  len(vals),(vals>0).sum(),(vals==0).sum(),vals.median()])
            effect = curves[:,0]-curves[:,-1]
            endpoints.append([name,model,point[0,b]-point[-1,b],*np.quantile(effect,[.025,.975]),
                              ((curves[:,0]>0)&(curves[:,-1]<0)).mean()])
            for i,curve in enumerate(curves):
                ix = np.flatnonzero(curve)
                changes = np.flatnonzero(np.diff(np.sign(curve[ix])))
                first = [RATES[ix[changes[0]]],RATES[ix[changes[0]+1]]] if len(changes) else [-1,-1]
                switches.append([name,model,i,len(changes),*first])
    pd.DataFrame(intervals,columns="cohort model rate delta lower upper band_low band_high groups wins ties median".split()).to_csv(OUT/"intervals.csv",index=False)
    pd.DataFrame(endpoints,columns="cohort model change lower upper positive_to_negative".split()).to_csv(OUT/"endpoints.csv",index=False)
    switch = pd.DataFrame(switches,columns="cohort model draw changes left right".split())
    switch.to_csv(OUT/"switches.csv",index=False)
    freq = switch.groupby(["cohort","model","left","right"]).size()/DRAWS
    freq.rename("fraction").to_csv(OUT/"first_switch.csv")
    np.savez_compressed(OUT/"bootstrap.npz",**archive)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summary = pd.read_csv(OUT/"summary.csv").query("cohort=='new'")
    intervals = pd.read_csv(OUT/"intervals.csv").query("cohort=='new'")
    fig,axes = plt.subplots(2,2,figsize=(11,7.2),layout="constrained")
    colors = {"Four":"#bc4727","LR":"#245a96","RF":"#097963"}
    for ax in axes.flat:
        ax.spines[["right","top"]].set_visible(False)
        ax.set_xticks(RATES)
        ax.grid(axis="y",alpha=.2)
        ax.set_xlabel("Missing fields (%)")
    for ax,key,title in [(axes[0,0],"auc","ROC-AUC"),(axes[0,1],"accuracy","Accuracy at the default cutoff")]:
        for model,c in colors.items():
            g = summary[summary.model==model]
            ax.plot(g.rate,g[key],"o-",color=c,label="Qwen 4-shot" if model=="Four" else model,ms=4)
        ax.set_title(title,weight="bold")
        ax.legend(frameon=False,fontsize=9,ncol=3)
    axes[0,0].axhline(.5,color=".5",ls=":")
    for ax,m in zip(axes[1],MODELS):
        g = intervals[intervals.model==m]
        ax.axhline(0,color=".35",ls="--",lw=1)
        ax.fill_between(g.rate,g.band_low,g.band_high,color=colors[m],alpha=.16,label="Simultaneous 95%")
        ax.fill_between(g.rate,g.lower,g.upper,color=colors[m],alpha=.28,label="Pointwise 95%")
        ax.plot(g.rate,g.delta,"o-",color=colors[m],ms=4)
        ax.set_title("AUC difference, Qwen minus "+m,weight="bold")
        ax.set_ylim(-.15,.20)
        ax.legend(frameon=False,fontsize=9,loc="upper right")
    fig.suptitle("A5-S6   |   85 new matched groups across five Cleveland folds",weight="bold")
    fig.savefig(OUT/"s6.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    summarize()
    analyze()
    plot()
