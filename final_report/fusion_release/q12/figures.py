"""Render the three-panel English results figure solely from fusion-release CSV tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
BLUE = "#16678a"
OCHRE = "#ae5616"
INK = "#1c2d36"
CALLS = ["flat", "mod", "tv"]
NAMES = ["Flat", "Modulated", "Two-voice"]


def axes_title(ax, name):
    ax.set_title(name, loc="left", pad=12, fontweight="bold", color=INK)


def confusion(ax):
    table = pd.read_csv(RESULTS / "q1_confusions.csv")
    counts = table[table.model=="random_forest"].set_index("actual").loc[CALLS,CALLS].to_numpy()
    proportion = counts/counts.sum(axis=1,keepdims=True)
    cmap = LinearSegmentedColormap.from_list("call_blues", ["#f6f9fa", "#bad6df", "#216486"])
    ax.imshow(proportion,cmap=cmap,vmin=0,vmax=0.60,aspect="equal")
    for (i,j),f in np.ndenumerate(proportion):
        ax.text(j,i,str(counts[i,j]),ha="center",va="center",
                color="white" if f>.44 else INK,fontsize=11.5,fontweight="bold")
    ax.set(xticks=range(3),yticks=range(3),xticklabels=["Flat","Mod.","Two-voice"],yticklabels=NAMES,
           xlabel="Predicted call",ylabel="Observed call")
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5,3,1),minor=True)
    ax.set_yticks(np.arange(-.5,3,1),minor=True)
    ax.grid(which="minor",color="white",linewidth=2.5)
    ax.tick_params(which="minor",bottom=False,left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    axes_title(ax,"a   Held-date random forest")


def propagation(ax):
    table = pd.read_csv(RESULTS/"q2_ranges.csv").set_index(["model","threshold","call"])
    axes_title(ax,"b   Acoustic range by fidelity criterion")
    ticks, labels = [], []
    for group,tau in enumerate([.5,.6,.7]):
        origin=group*4.45
        ax.text(0,origin-.76,f"Threshold {tau:.2f}",color=INK,fontweight="bold",fontsize=9)
        for i,(call,label) in enumerate(zip(CALLS,NAMES)):
            y=origin+i
            ticks.append(y)
            labels.append(label)
            for model,shift,color,marker in [("isotonic",-.15,BLUE,"o"),("weibull",.15,OCHRE,"D")]:
                row=table.loc[(model,tau,call)]
                xs=[row.lower_m,row.upper_m]
                ax.plot(xs,[y+shift]*2,color=color,lw=1.7,solid_capstyle="round")
                ax.plot([row.range_m],[y+shift],marker=marker,color=color,markeredgecolor="white",
                        markeredgewidth=.55,markersize=6.3)
        if group<2:
            ax.axhline(origin+2.85,color="#d6dee0",lw=.75)
    ax.set(yticks=ticks,yticklabels=labels,xticks=np.arange(0,201,50),xlim=(0,204),
           ylim=(ticks[-1]+.85,-1.1),xlabel="Acoustic range (m)")
    ax.grid(axis="x",color="#d6dee0",linewidth=.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y",length=0)
    handles=[Line2D([0],[0],color=BLUE,marker="o",label="Isotonic · block sensitivity range"),
             Line2D([0],[0],color=OCHRE,marker="D",label="Weibull · 95% credible interval")]
    ax.legend(handles=handles,loc="upper left",bbox_to_anchor=(0,-.11),
              handlelength=1.45,fontsize=8,frameon=False,borderaxespad=0)


def behavior(ax):
    table=pd.read_csv(RESULTS/"q3_cv_scores.csv")
    table=table.query('target=="new_track" and subset=="all"').set_index(["model","scheme"])
    models=["empirical","ridge_chain","chain","ising"]
    for k,m in enumerate(models):
        x=table.loc[(m,"published"),"joint_log_loss"]
        y=table.loc[(m,"regenerated"),"joint_log_loss"]
        ax.plot([x,y],[k,k],lw=1.4,color="#a2b0b7")
        ax.scatter(x,k,marker="o",color=BLUE,s=36,zorder=3)
        ax.scatter(y,k,marker="s",facecolor="white",edgecolor=OCHRE,linewidth=1.4,s=32,zorder=4)
    ax.set(yticks=range(4),yticklabels=["Empirical","Ridge chain","Bayesian chain","Ising"],
           ylim=(3.45,-.46),xlabel="Joint log loss (lower is better)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.grid(axis="x",color="#d6dee0",linewidth=.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y",length=0)
    handles=[Line2D([0],[0],marker="o",lw=0,color=BLUE,label="Published partition"),
             Line2D([0],[0],marker="s",lw=0,markerfacecolor="white",markeredgecolor=OCHRE,label="Regenerated partition")]
    ax.legend(handles=handles,ncol=2,loc="upper left",bbox_to_anchor=(-.01,-.39),frameon=False,
              handlelength=.9,columnspacing=.7,fontsize=7.7,borderaxespad=0)
    axes_title(ax,"c   Eight-state behavior prediction")


def main():
    plt.rcParams.update({"font.size":8.4,"axes.titlesize":10.2,"axes.labelsize":8.7,
                         "font.family":"DejaVu Sans","figure.facecolor":"white","axes.facecolor":"white",
                         "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                         "axes.edgecolor":"#9eabb1","axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
                         "pdf.fonttype":42})
    fig=plt.figure(figsize=(7.8,5.4))
    grid=fig.add_gridspec(2,2,width_ratios=[.94,1.18],height_ratios=[1.08,.78],
                          left=.148,right=.98,top=.915,bottom=.175,wspace=.56,hspace=.88)
    confusion(fig.add_subplot(grid[0,0]))
    propagation(fig.add_subplot(grid[:,1]))
    behavior(fig.add_subplot(grid[1,0]))
    for suffix in ["pdf","png"]:
        fig.savefig(RESULTS/f"fusion_evidence.{suffix}",dpi=350,bbox_inches="tight",pad_inches=.09)
    plt.close(fig)


if __name__=="__main__":
    main()
