import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(small, visible, root):
    folder = root/"figures/limits"
    folder.mkdir(parents=True,exist_ok=True)
    colors = dict(LR="#215a92",RF="#15917f",Four="#c75322",Eight="#873f93",FourL="#873f93")
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
    ci = pd.read_csv(root/"statistics/limits/A5_intervals.csv")
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    for ax, model in zip(axes,["LR","RF"]):
        g = ci[(ci["size"]==4)&(ci.model==model)&(ci.rate<100)].sort_values("rate")
        ax.fill_between(g.rate,g.lower,g.upper,color=colors[model],alpha=.17)
        ax.plot(g.rate,g.delta,"o-",color=colors[model])
        ax.axhline(0,ls="--",color="#555555")
        ax.set(title=f"4-shot minus {model} trained on the same four records",
               xlabel="Missing (%)",ylabel="ROC-AUC difference",ylim=(-.125,.265),xticks=g.rate)
        ax.grid(axis="y",alpha=.2)
    fig.tight_layout()
    fig.savefig(folder/"matched.png",dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1,4,figsize=(13,3.8),sharey=True)
    for ax,rate in zip(axes,[0,30,60,90]):
        g = small[small.rate==rate]
        for model in ["LR","RF"]:
            a = g[g.model==model]
            ax.plot(a["size"],a.auc,"o-",color=colors[model],label=model)
        ax.axhline(g[g.model=="Four"].auc.item(),color=colors["Four"],ls="--",label="4-shot")
        ax.scatter(8,g[g.model=="Eight"].auc.item(),color=colors["Eight"],marker="D",label="8-shot",zorder=5)
        ax.set(title=f"{rate}% missing",xticks=a["size"],xlabel="Labeled training records")
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Mean ROC-AUC")
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc="upper center",frameon=False)
    fig.tight_layout(rect=(0,0,1,.89))
    fig.savefig(folder/"A5.png",dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(11,4.8))
    paired = visible[visible.scope=="paired"]
    for i,axis in enumerate(["count","field"]):
        ax = axes[i]
        g = paired[paired.axis==axis].pivot(index="level",columns="model",values="auc")
        g = g.loc[sorted(g.index,key=int)] if not i else g.sort_values("LR")
        for j,model in enumerate(["LR","RF","Four","FourL"]):
            label = dict(Four="4-shot",FourL="4-shot symmetric").get(model,model)
            if not i:
                ax.plot(g.index.astype(int),g[model],"o-",ms=4,label=label,color=colors[model])
            else:
                ax.scatter(np.arange(len(g))+(j-1.5)*.15,g[model],s=23,color=colors[model])
        if i:
            ax.set_xticks(range(len(g)),g.index,rotation=40,ha="right")
        ax.axhline(.5,ls=":",color="gray")
        ax.grid(axis="y",alpha=.2)
        ax.set(ylabel="Mean ROC-AUC",title="Only one field visible" if i else "Number of visible fields")
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc="upper center",frameon=False)
    fig.tight_layout(rect=(0,0,1,.91))
    fig.savefig(folder/"A6.png",dpi=170)
    plt.close(fig)
