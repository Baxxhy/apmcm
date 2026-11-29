"""Decision radius in three prespecified scenarios, on common axes."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from evaluate import DEFAULT_RESULTS


def render(results):
    radius=pd.read_csv(results/"q4_radius_summary.csv")
    radius=radius[(radius.group_size==8)&(radius.context=="standardized")&
                  (radius.utility=="ecological")&np.isclose(radius.floor,.08)]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.4,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42})
    fig,axes=plt.subplots(1,3,figsize=(8.2,2.45),sharey=True)
    models=[("isotonic_blocks","Equal-weight isotonic","#007178","o",.12),
            ("weibull_posterior","Hierarchical Weibull","#B35A20","s",-.12)]
    selections=[(.5,0,"fixed","Baseline"),(.7,0,"fixed","Strict fidelity criterion"),
                (.5,.2,"contract","20% loss + response contraction")]
    for ax,(tau,loss,mode,label) in zip(axes,selections):
        selected=radius[np.isclose(radius.threshold,tau)&np.isclose(radius.loss,loss)&
                        (radius.behavior_mapping==mode)]
        for model,_,color,marker,shift in models:
            rows=selected[selected.propagation==model].set_index("call").loc[["flat","mod","tv"]]
            y=np.arange(3)[::-1]+shift
            midpoint=rows.radius_m_median.to_numpy()
            left=rows.radius_m_p025.to_numpy()
            right=rows.radius_m_p975.to_numpy()
            ax.hlines(y,left,right,color=color,linewidth=1.4)
            ax.vlines(left,y-.055,y+.055,color=color,linewidth=1)
            ax.vlines(right,y-.055,y+.055,color=color,linewidth=1)
            ax.scatter(midpoint,y,s=24,marker=marker,color=color,zorder=3)
        ax.set(xlim=(-4,205),ylim=(-.4,2.4),xticks=[0,50,100,150,200])
        ax.set_title(label,fontsize=8.4,fontweight="semibold",pad=6)
        ax.grid(axis="x",linestyle=":",color=".82",zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both",length=2.5)
    axes[0].set_yticks([2,1,0],["Flat","Modulated","Two-voice"])
    handles=[Line2D([0],[0],color=color,marker=marker,lw=1.3,ms=5,label=name)
             for _,name,color,marker,_ in models]
    fig.legend(handles=handles,ncol=2,loc="lower center",bbox_to_anchor=(.52,-.015),frameon=False)
    fig.supxlabel("Connected effective communication radius (m)",fontsize=9,y=.15)
    fig.subplots_adjust(top=.83,bottom=.34,left=.10,right=.985,wspace=.20)
    for extension in ["pdf","png"]:
        fig.savefig(results/f"q4_decision_figure.{extension}",dpi=320,bbox_inches="tight",pad_inches=.06)
    plt.close(fig)


if __name__=="__main__":
    render(DEFAULT_RESULTS)
