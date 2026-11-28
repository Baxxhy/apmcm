"""Rebuild the cross-question empirical figure from outcome tables."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
COLORS=["#0072B2","#D55E00","#009E73"]
NAMES=["Flat","Modulated","Two-voice"]
MARK=["o","s","^"]


def plot():
    plt.rcParams.update({"font.family":"DejaVu Serif","font.size":9,"pdf.fonttype":42,
                         "legend.frameon":False,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,3,figsize=(10.4,3.3),layout="constrained")
    q1=pd.read_csv(ROOT/"validation"/"classification_date_metrics.csv").set_index("model")
    methods=["Elastic Net gates","RF gates","Bayes gates"]
    for j, metric in enumerate(["flat_recall","mod_recall","tv_recall"]):
        vals=q1.loc[methods,metric]
        axes[0].bar(np.arange(3)+(j-1)*.25,vals,.24,label=NAMES[j],color=COLORS[j])
    axes[0].set(xticks=range(3),xticklabels=["Elastic net","Forest","Bayes"],ylabel="Recall on a new date",ylim=(0,1))
    axes[0].legend(fontsize=8)
    q2=pd.read_csv(next(ROOT.glob("问题2*/results/effective_ranges.csv"))).query("rule=='combined'")
    for j,c in enumerate(NAMES):
        t=q2[q2.call==c].sort_values("threshold")
        axes[1].errorbar(t.threshold+(j-1)*.005,t.median_m,yerr=[t.median_m-t.low_m,t.high_m-t.median_m],
                         marker=MARK[j],color=COLORS[j],capsize=3)
    axes[1].set(xticks=[.5,.6,.7],xlabel="Fidelity threshold",ylabel="Acoustic range (m)",ylim=(-5,200))
    q3=pd.read_csv(next(ROOT.glob("问题3*/results/ising_scenarios.csv"))).query("context=='commuting' and group_size==8 and distance==100")
    for j,c in enumerate(["control","flat","mod","tv"]):
        t=q3[(q3.call==c)&(q3.outcome.isin(["any","multiple"]))].set_index("outcome").loc[["any","multiple"]]
        axes[2].errorbar(np.arange(2)+(j-1.5)*.1,t["median"],yerr=[t["median"]-t.lo,t.hi-t["median"]],
                         color=(["#666666"]+COLORS)[j],marker=(["D"]+MARK)[j],ls="none",capsize=2)
    axes[2].set(xticks=[0,1],xticklabels=["Any behavior","Two or more"],ylabel="Group response probability",ylim=(-.02,1))
    axes[2].plot([],[],color="#666666",marker="D",ls="none",label="Wave control");axes[2].legend(fontsize=8)
    for ax,t in zip(axes,["a    Call classification","b    Acoustic propagation","c    Playback at 100 m"]):
        ax.set_title(t,loc="left",fontsize=10)
    for ext in ["pdf","png"]: fig.savefig(HERE/f"evidence_figure.{ext}",dpi=300,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    plot()
