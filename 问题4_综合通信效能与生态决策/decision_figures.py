"""Plot final ACE decisions and global sensitivity from the published tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ace import CALLS, OUT

COLORS=["#0072B2","#D55E00","#009E73"]
NAMES=["Flat","Modulated","Two-voice"]
MARKERS=["o","s","^"]


def plot():
    plt.rcParams.update({"font.family":"DejaVu Serif","font.size":9,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42,"legend.frameon":False})
    fig,axs=plt.subplots(2,2,figsize=(9,6.4),layout="constrained")
    dec=pd.read_csv(OUT/"ace_scenarios.csv")
    rad=pd.read_csv(OUT/"connected_radii.csv")
    base=dec.query("context=='commuting' and size==8 and mode=='acoustic_only' and threshold==.5 and loss==0")
    rr=rad.query("context=='commuting' and size==8 and floor==.08 and mode=='acoustic_only' and threshold==.5")
    for j,(c,name) in enumerate(zip(CALLS,NAMES)):
        t=base[base.call==c].sort_values("distance")
        x=t.distance.to_numpy()+(j-1)*2.0
        axs[0,0].errorbar(x,t.ace_median,yerr=[t.ace_median-t.ace_lo,t.ace_hi-t.ace_median],
                          color=COLORS[j],marker=MARKERS[j],capsize=3,label=name)
        t=rr[rr.call==c].sort_values("loss")
        axs[0,1].plot(100*t.loss,t.radius_m_median,c=COLORS[j],marker=MARKERS[j])
        axs[0,1].fill_between(100*t.loss,t.radius_m_lo,t.radius_m_hi,color=COLORS[j],alpha=.10)
    axs[0,0].axhline(.08,ls=":",c="0.35"); axs[0,0].set(xticks=[50,100,150],xlabel="Playback distance (m)",ylabel="ACE (95% posterior interval)")
    axs[0,0].legend();axs[0,1].set(xlabel="Relative loss of fidelity (%)",ylabel="Connected radius (m)",ylim=(0,205))
    t=base[base.distance==100].set_index("call").loc[CALLS]
    ix=np.arange(3)
    axs[1,0].bar(ix-.18,t.pr_best,.34,color="#0072B2",label="Best ACE",edgecolor="white")
    axs[1,0].bar(ix+.18,t.pr_pareto,.34,color="#E69F00",label="Non-dominated",edgecolor="white")
    axs[1,0].set(xticks=ix,xticklabels=NAMES,ylabel="Posterior probability",ylim=(0,1.05));axs[1,0].legend()
    sens=pd.read_csv(OUT/"sobol.csv");sens=sens[(sens.base_n==sens.base_n.max())&(sens.outcome=="radius_m")]
    terms=["acoustic_weights","behavior_weights","threshold","ACE_floor","loss","size","share"]
    names=["Acoustic weights","Behavior weights","Fidelity threshold","ACE floor","Fidelity loss","Group size","Participation"]
    for j,c in enumerate(CALLS):
        r=sens[sens.call==c].set_index("input_group").loc[terms]
        axs[1,1].plot(r.ST,np.arange(len(r))+(j-1)*.16,marker=MARKERS[j],color=COLORS[j],ls="none",ms=4)
    axs[1,1].set(yticks=np.arange(7),yticklabels=names,xlabel="Total-order Sobol index");axs[1,1].invert_yaxis()
    for ax, title in zip(axs.flat, ["a   Effective communication score","b   Acoustic-loss scenarios","c   Strategies at 100 m","d   Radius sensitivity"]):
        ax.set_title(title,loc="left",fontsize=10)
    for ext in ["pdf","png"]:
        fig.savefig(OUT/f"decision_figure.{ext}",dpi=300,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    plot()
