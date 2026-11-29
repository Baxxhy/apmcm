"""Rebuild five bilingual figures from released measurements and model outputs."""
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd

from figures_zh import FONT, register_fonts

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "fusion_release/results"
CALLS = ("flat", "mod", "tv")
TEAL, RUST, PLUM = "#167C80", "#BD632C", "#65559B"
INK = "#20343E"


def panel(ax, letter, text):
    ax.set_title(f"{letter}   {text}", loc="left", fontweight="bold", fontsize=10, pad=7)



def coverage(zh, field):
    natural = field.loc[field.Type.eq("call")]
    assert len(natural) == natural.expID.nunique() == 139
    fig, axes = plt.subplots(1,3,figsize=(7.1,2.55),sharex=True,sharey=True,layout="constrained")
    names = ["平直型","调制型","双声型"] if zh else ["Flat","Modulated","Two-voice"]
    for ax,call,color,name in zip(axes,CALLS,[TEAL,RUST,PLUM],names):
        trials = natural[natural.CallType==call]
        cells = trials.groupby(["Distance","Npenguins"]).size().rename("n").reset_index()
        ax.set_axisbelow(True)
        ax.grid(color="#DFE6E7",lw=.6)
        ax.scatter(cells.Distance,cells.Npenguins,s=20*cells.n,facecolor=color,alpha=.80,
                   edgecolor="white",linewidth=.55)
        ax.set(xlim=(-5,210),ylim=(-2,43),xticks=[0,50,100,150,200],yticks=[0,10,20,30,40])
        ax.tick_params(labelsize=8,length=2.5)
        ax.set_title(f"{name}   (n = {len(trials)})",loc="left",fontsize=10,weight="bold",color=color)
    axes[0].set_ylabel("群体规模（只）" if zh else "Group size (birds)")
    axes[1].set_xlabel("播放距离（m）" if zh else "Playback distance (m)")
    for n in (1,3,6):
        axes[0].scatter([],[],s=20*n,facecolor="none",edgecolor=INK,lw=.7,label=str(n))
    axes[0].legend(loc="upper right",frameon=False,ncol=3,columnspacing=.35,handletextpad=.12,
                   handlelength=1.3,fontsize=7.5,title="试验次数" if zh else "Trials",title_fontsize=8)
    return fig

def coefficients(zh):
    data = pd.read_csv(RESULTS / "q1_bayes_coefficients.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.35), sharey=True, layout="constrained")
    names = ["调制型相对平直型", "双声型相对平直型"] if zh else ["Modulated versus flat", "Two-voice versus flat"]
    for ax, name, call, color, letter in zip(axes, names, CALLS[1:], (RUST, PLUM), "ab"):
        g = data[data.vs_flat == call].set_index("feature").loc[["Fpeak","F01","Duration","Q25","Q50","Q75"]]
        y = np.arange(len(g))[::-1]
        ax.axvline(0, color="#8D9BA1", lw=1, ls="--")
        ax.hlines(y, g.low, g.high, lw=2, color=color)
        separated = (g.low > 0) | (g.high < 0)
        ax.scatter(g["median"], y, color=np.where(separated, color, "white"), edgecolor=color, s=35, zorder=4)
        ax.set(yticks=y, yticklabels=g.index, xlim=(-1.4,1.15), ylim=(-.65,5.65), xticks=[-1,-.5,0,.5,1])
        panel(ax, letter, name)
    fig.supxlabel("每增加一个标准差的对数优势比变化" if zh else "Change in log odds per standard deviation", fontsize=9)
    return fig


def endpoint_errors(zh):
    raw = pd.read_csv(RESULTS / "q2_oof_predictions.csv").query("channel == 'equal_arithmetic'").copy()
    raw["error"] = raw.predicted - raw.observed
    lim = np.ceil(raw.error.abs().max()*10)/10
    scale = TwoSlopeNorm(0, -lim, lim)
    cmap = LinearSegmentedColormap.from_list("signed_error", ["#277389","#FAFAF6","#AD4B24"])
    fig, axes = plt.subplots(3, 1, figsize=(7.1,3.55), sharex=True, layout="constrained")
    for ax, model, name in zip(axes, ["isotonic","weibull","exponential"],
                               ["保序","Weibull","指数"] if zh else ["Isotonic","Weibull","Exponential"]):
        err = raw[raw.model == model].pivot(index="call", columns="held_distance_m", values="error").loc[list(CALLS)]
        assert err.shape == (3,7) and not err.isna().any().any()
        im = ax.imshow(err, cmap=cmap, norm=scale, aspect="auto")
        for (r,c), v in np.ndenumerate(err.to_numpy()):
            ax.text(c,r,f"{v:+.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > .67*lim else INK)
        ax.set_yticks(range(3), ["平直","调制","双声"] if zh else ["Flat","Mod.","Two-voice"])
        ax.set_title(name,loc="left",fontsize=9,fontweight="bold",pad=2)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[-1].set_xticks(range(7),err.columns)
    axes[-1].set_xlabel("留出距离（m）" if zh else "Held-out distance (m)")
    bar=fig.colorbar(im,ax=axes,shrink=.75,pad=.025,aspect=19)
    bar.set_label("预测减实测" if zh else "Predicted minus observed")
    return fig


def paired(zh, field):
    cols = ["ResponseYesNo","HeadsUpYesNo","VocalYesNo","ApproachYesNo"]
    counts = []
    for col in cols:
        pairs = field.pivot(index="expID",columns="Type",values=col)
        assert pairs.shape == (139,2) and pairs.notna().all().all()
        counts.append(np.bincount((2*pairs.call+pairs.control).astype(int), minlength=4))
    counts = np.array(counts)
    fig, (ax,bx) = plt.subplots(1,2,figsize=(7.1,2.0),width_ratios=[1.48,1],layout="constrained")
    cmap = LinearSegmentedColormap.from_list("counts", ["#F2F7F6","#87C6C0","#116A74"])
    ax.imshow(counts,cmap=cmap,vmin=0,vmax=139,aspect="auto")
    for (i,j), n in np.ndenumerate(counts):
        ax.text(j,i,str(n),ha="center",va="center",color="white" if n>80 else INK,weight="bold")
    ax.set_xticks(range(4),["均无","仅海浪","仅叫声","均有"] if zh else ["Neither","Wave only","Call only","Both"])
    ax.set_yticks(range(4),["任一行为","抬头","发声","靠近"] if zh else ["Any","Head-up","Vocal","Approach"])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    gain = 100*(counts[:,2]-counts[:,1])/139
    for i, v in enumerate(gain):
        bx.hlines(i,0,v,color="#C8DFDF",lw=4)
        bx.scatter(v,i,s=35,color=TEAL,zorder=3)
        bx.text(v+2,i,f"{v:.1f}",va="center",fontsize=8.5)
    bx.set(xlim=(0,65),ylim=(3.5,-.5),yticks=[],xticks=[0,20,40,60])
    panel(ax,"a","配对群体数" if zh else "Matched groups")
    panel(bx,"b","响应率增量（百分点）" if zh else "Call gain (percentage points)")
    return fig


def waiting(zh, field):
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.1,2.55),layout="constrained")
    names=["抬头","发声","靠近"] if zh else ["Head-up","Vocal","Approach"]
    for i,(prefix,name,color,ls) in enumerate(zip(["HeadsUp","Vocal","Approach"],names,[TEAL,RUST,PLUM],["-","--","-."])):
        event = field[prefix+"YesNo"].eq(1)
        times = field.loc[event,prefix+"Latency"].dropna().sort_values().to_numpy()
        assert len(times) and times.min()>=0 and times.max()<=60
        for stim,offset,marker in [("call",-.14,"o"),("control",.14,"s")]:
            pct=100*event[field.Type.eq(stim)].mean()
            ax.scatter(pct,i+offset,s=44,marker=marker,facecolor=color if stim=="call" else "white",edgecolor=color,zorder=3)
        bx.step(np.r_[0,times,60],np.r_[0,np.arange(1,len(times)+1)/len(times),1],
                where="post",label=f"{name} ({len(times)})",lw=1.8,color=color,ls=ls)
    ax.set(yticks=range(3),yticklabels=names,ylim=(2.5,-.5),xlim=(-3,62),xticks=[0,20,40,60])
    ax.set_xlabel("发生比例（%）" if zh else "Presentations with event (%)")
    for marker,fc,label in [("o",INK,"自然声" if zh else "Call"),("s","white","海浪声" if zh else "Waves")]:
        ax.scatter([],[],marker=marker,facecolor=fc,edgecolor=INK,label=label)
    ax.legend(ncol=2,frameon=False,loc="lower right",fontsize=8)
    bx.set(xlim=(0,60),ylim=(-.03,1.04),xticks=[0,15,30,45,60],yticks=[0,.5,1],yticklabels=["0","50%","100%"])
    bx.set_xlabel("首次响应时延（s）" if zh else "First onset (s)")
    bx.legend(frameon=False,fontsize=7.5,loc="lower right")
    panel(ax,"a","60 秒内是否响应" if zh else "Event within 60 s")
    panel(bx,"b","响应者的累积比例" if zh else "Cumulative share of responders")
    return fig


def disturbance(zh):
    data = pd.read_csv(RESULTS/"q4_radius_summary.csv").query(
        "context == 'standardized' and group_size == 8 and utility == 'ecological' and "
        "threshold == .50 and floor == .08 and propagation == 'isotonic_blocks'")
    fig,axes=plt.subplots(1,3,figsize=(7.1,2.12),sharey=True,layout="constrained")
    for ax,call,color,name in zip(axes,CALLS,[TEAL,RUST,PLUM],["平直型","调制型","双声型"] if zh else ["Flat","Modulated","Two-voice"]):
        y = data[data.call==call].pivot(index="loss",columns="behavior_mapping",values="radius_m_median").sort_index()
        assert y.shape==(5,2) and not y.isna().any().any()
        x=100*y.index
        ax.fill_between(x,y.contract,y.fixed,color=color,alpha=.17)
        ax.plot(x,y.fixed,ls="--",marker="s",mfc="white",ms=4,color=color,label="行为固定" if zh else "Fixed")
        ax.plot(x,y.contract,marker="o",ms=4,color=color,label="行为收缩" if zh else "Contraction")
        ax.set(xticks=[0,10,20],yticks=[0,50,100,150],ylim=(0,184))
        ax.set_title(name,loc="left",color=color,weight="bold")
    axes[0].legend(frameon=False,fontsize=8,loc="upper right")
    axes[0].set_ylabel("决策半径（m）" if zh else "Decision radius (m)")
    fig.supxlabel("模拟保真度损失（%）" if zh else "Simulated fidelity loss (%)",fontsize=9)
    return fig


def main():
    field=pd.read_csv(next((HERE.parents[1]/"data").glob("Data02*.csv")))
    with TemporaryDirectory() as tmp:
        register_fonts(Path(tmp))
        for zh in (False,True):
            with plt.rc_context({"font.family":FONT if zh else "DejaVu Sans","font.size":9,
                                 "axes.spines.right":False,"axes.spines.top":False,
                                 "axes.edgecolor":"#A0ACB0","axes.labelcolor":INK,"text.color":INK,
                                 "xtick.color":INK,"ytick.color":INK,"axes.linewidth":.65}):
                for name, draw in [("coverage",lambda z:coverage(z,field)),("coefficients",coefficients),("signed_errors",endpoint_errors),
                                   ("paired_gain",lambda z:paired(z,field)),("onsets",lambda z:waiting(z,field)),
                                   ("disturbance",disturbance)]:
                    fig=draw(zh)
                    fig.savefig(HERE/"figures"/(name+("_zh" if zh else "")+".pdf"),backend="cairo")
                    plt.close(fig)


if __name__=="__main__":
    main()
