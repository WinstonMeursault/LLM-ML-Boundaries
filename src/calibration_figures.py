"""Descriptive C4 figures. Repeated observations are not independent."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#245584", "#ce5429"]
RATES = [0, 30, 60, 90]


def plot(data, summary, root):
    path = root / "figures/calibration"
    path.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top":False, "axes.spines.right":False,
                         "axes.titleweight":"bold", "font.size":10})

    def finish(name, handles, labels):
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
        fig.tight_layout(rect=(0,0,1,.94))
        fig.savefig(path / (name+".png"), dpi=170)
        plt.close(fig)

    fig, axes = plt.subplots(2,5,figsize=(14,5.6),sharex=True,sharey="col")
    for row, shots in enumerate([0,4]):
        axes[row,0].set_ylabel(f"{shots}-shot")
        for ax, col, title in zip(axes[row],["accuracy","auc","bias","fpr","fnr"],
                                  ["Accuracy","ROC-AUC","Positive rate bias","False positive rate","False negative rate"]):
            ax.grid(axis="y", alpha=.2)
            if col in ["bias","auc"]:
                ax.axhline(0 if col=="bias" else .5, ls=":", color="gray")
            for m, color, style in zip("NL",COLORS,["o-","s--"]):
                g = summary[(summary.shots==shots) & (summary.method==m) & summary.rate.isin(RATES)]
                ax.plot(g.rate,g[col],style,color=color,ms=5)
            ax.set_xticks(RATES)
            if row == 0:
                ax.set_title(title,fontsize=11)
            else:
                ax.set_xlabel("Missing (%)")
            if col in ["fpr","fnr"]:
                ax.set_ylim(0,1)
    finish("decisions",axes[0,0].lines,["Normal","Symmetric logits"])

    paired = data[data.L.notna()]
    fig, axes = plt.subplots(2,3,figsize=(11,6.7))
    for row, shots in enumerate([0,4]):
        g = paired[paired.shots==shots]
        for ax, rate in zip(axes[row],[0,90]):
            for y, color in enumerate(COLORS):
                s = g[(g.rate==rate) & (g.y==y)]
                ax.scatter(s.N,s.dR,s=12,color=color,alpha=.38,edgecolors="none")
            lim = max(abs(g.N).max(),abs(g.dR).max())+.25
            ax.plot([-lim,lim],[-lim,lim],"k--",lw=.9)
            ax.plot([-lim,lim],[lim,-lim],"k:",lw=.9)
            ax.set(xlim=(-lim,lim),ylim=(-lim,lim),xlabel="Normal digit gap",
                   ylabel="Reversed digit gap",title=f"{shots}-shot   /   {rate}% missing")
        ax = axes[row,2]
        rates = RATES+[100]
        ax.boxplot([g[g.rate==r].b for r in rates],tick_labels=rates,showfliers=False,
                   medianprops={"color":COLORS[1],"lw":2})
        ax.axhline(0,ls=":",color="gray")
        ax.set(title=f"{shots}-shot   /   Shared component",xlabel="Missing (%)",ylabel="b")
    finish("components",[*axes[0,0].collections,*axes[0,0].lines],
           ["Negative","Positive","Equal gaps (L = 0)","Opposite gaps (b = 0)"])

    fig, axes = plt.subplots(2,4,figsize=(12,6))
    for row, shots in enumerate([0,4]):
        for j, rate in enumerate([0,90]):
            g = paired[(paired.shots==shots) & (paired.rate==rate)]
            ax, hist = axes[row,2*j:2*j+2]
            ax.plot([0,1],[0,1],":",color="gray")
            hist.axvline(0,color="gray",ls=":")
            for m, color in zip("NL",COLORS):
                p = g["p_"+m]
                bins = g.groupby(np.minimum((p*5).astype(int),4))
                ax.plot(bins["p_"+m].mean(),bins.y.mean(),color=color,lw=1)
                ax.scatter(bins["p_"+m].mean(),bins.y.mean(),s=12+150*bins.size()/len(g),color=color)
                hist.hist(g[m],bins=np.arange(-7.125,7.25,.25),density=True,
                          histtype="step",lw=1.6,color=color)
            ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean probability",ylabel="Observed fraction",
                   title=f"{shots}-shot   /   {rate}% missing")
            hist.set(xlabel="Score (cutoff = 0)",ylabel="Density",title="Decision scores")
    finish("reliability",axes[0,0].lines[1:],["Normal","Symmetric logits"])
