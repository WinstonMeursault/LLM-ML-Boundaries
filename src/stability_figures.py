"""Plots for the post-hoc A5 checks."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .stability_fit import folder


def plot():
    figs = folder("figures")
    stats = folder("statistics")
    bands = pd.read_csv(stats/"S2_bands.csv")
    colors = {"LR":"#215a92","RF":"#08786b"}
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
    fig, axes = plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for j,(m,color) in enumerate(colors.items()):
        grid = bands[bands.model==m]
        d = grid[grid["size"]==4]
        ax = axes[0,j]
        ax.axhline(0,color=".35",lw=1,ls="--")
        ax.fill_between(d.rate,d.matched_low,d.matched_high,color=color,alpha=.16,label="Simultaneous 95%")
        ax.fill_between(d.rate,d.lower,d.upper,color=color,alpha=.3,label="Pointwise 95%")
        ax.plot(d.rate,d.delta,"o-",color=color,ms=4)
        ax.set(title=f"4-shot minus {m} on the same four records",ylim=(-.15,.28),
               ylabel="AUC difference",xticks=d.rate,xlabel="Missing (%)")
        ax.legend(frameon=False,fontsize=9)
        ax = axes[1,j]
        a = grid.pivot(index="size",columns="rate",values="delta")
        ax.imshow(a,aspect="auto",cmap="RdBu_r",vmin=-.2,vmax=.2)
        for r,(_,g) in enumerate(grid.groupby("size")):
            for c,row in enumerate(g.itertuples()):
                star = "*" if row.grid_low>0 or row.grid_high<0 else ""
                ax.text(c,r,f"{row.delta:+.2f}{star}",ha="center",va="center",fontsize=8,
                        color="white" if abs(row.delta)>.115 else "#151515")
        ax.set(xticks=range(10),xticklabels=a.columns,yticks=range(6),yticklabels=a.index,
               xlabel="Missing (%)",ylabel=f"{m} training records",title=f"Fixed 4-shot minus {m}   |   * excludes zero across 120 contrasts")
    fig.savefig(figs/"bands.png",dpi=170)
    plt.close(fig)

    s3 = pd.read_csv(folder("metrics")/"S3_summary.csv")
    s5 = pd.read_csv(folder("metrics")/"S5_summary.csv")
    fig, axes = plt.subplots(2,2,figsize=(11,6.8),layout="constrained")
    for j,(m,color) in enumerate(colors.items()):
        ax = axes[0,j]
        g = s3[(s3.model==m)&(s3["size"]==4)&(s3.sampling=="triples")]
        ax.fill_between(g.rate,g.q025,g.q975,color=color,alpha=.15,label="Random sets, middle 95%")
        ax.plot(g.rate,g["mean"],color=color,label="Random mean")
        ax.plot(g.rate,g.original,"o--",color=color,ms=4,label="Original A5")
        ax.plot(g.rate,g.Four,color="#c44e21",lw=2,label="Fixed Qwen")
        ax.set(title=f"{m} training-set variation   /   four labels",xticks=g.rate,
               xlabel="Missing (%)",ylabel="ROC-AUC",ylim=(.35,.9))
        ax.legend(ncol=2,frameon=False,fontsize=8)
        ax = axes[1,j]
        ax.axhline(0,color=".4",ls="--",lw=1)
        for k,p in s5[(s5.model==m)&(s5["size"]==4)].groupby("config"):
            default = k==(2 if m=="LR" else 0)
            ax.plot(p.rate,p.delta,color=color if default else ".6",lw=2.2 if default else 1,
                    zorder=5 if default else 1,label="A5 default" if default else None)
        ax.set(title=f"4-shot minus {m}   /   all fixed settings",xticks=g.rate,
               xlabel="Missing (%)",ylabel="AUC difference")
        ax.legend(frameon=False)
    fig.savefig(figs/"sensitivity.png",dpi=170)
    plt.close(fig)
