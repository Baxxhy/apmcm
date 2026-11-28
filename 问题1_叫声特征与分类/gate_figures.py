"""Vector figures for first-question manuscript, generated from the result tables."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.io import wavfile
from scipy.signal import spectrogram
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from call_features import ROOT, OUT, CLASSES, FEATURES, SEED, design

COLORS = ["#0072B2","#D55E00","#009E73"]
NAMES = ["Flat","Modulated","Two-voice"]
UNITS = ["s","Hz","Hz","Hz","Hz","unitless"]


def render():
    calls,x,y=design()
    plt.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
                         "pdf.fonttype":42,"axes.titlelocation":"left"})
    rng=np.random.default_rng(SEED)
    with PdfPages(OUT/"figures.pdf") as book:
        def save(fig):
            book.savefig(fig,bbox_inches="tight")
            plt.close(fig)
        for fields,units,title in [
            (FEATURES,UNITS,"Shared acoustic features"),
            (["Q25","Q75","F02","PulseRate","DeltaF"],["Hz","Hz","Hz","Hz","Hz"],"Additional acoustic measurements")]:
            fig,axes=plt.subplots(2,3,figsize=(10,6),layout="constrained")
            for j,(ax,f,unit) in enumerate(zip(axes.flat,fields,units)):
                for k,name in enumerate(CLASSES):
                    v=calls.loc[calls.CallType==name,f].dropna().to_numpy()
                    if not len(v):
                        ax.text(k,.05,"n/a",ha="center",transform=ax.get_xaxis_transform(),color=".45")
                        continue
                    violin=ax.violinplot(v,[k],widths=.72,showextrema=False)
                    violin["bodies"][0].set(facecolor=COLORS[k],alpha=.18)
                    ax.boxplot(v,positions=[k],widths=.19,showfliers=False,
                               medianprops={"color":"#191919"},whiskerprops={"linewidth":.8})
                    ax.scatter(k+rng.uniform(-.16,.16,len(v)),v,c=COLORS[k],s=8,alpha=.55,zorder=3)
                ax.set(xticks=range(3),xticklabels=NAMES,xlim=(-.5,2.5),ylabel=unit,title=f)
            for ax in list(axes.flat)[len(fields):]:
                ax.set_visible(False)
            fig.suptitle(title,fontsize=14)
            save(fig)
        z=StandardScaler().fit_transform(x)
        pca=PCA(n_components=2).fit(z)
        pc=pca.transform(z)
        pd.DataFrame({"row_id":np.arange(len(y)),"call":calls.CallType,"PC1":pc[:,0],"PC2":pc[:,1]}).to_csv(OUT/"pca_scores.csv",index=False)
        pd.DataFrame(pca.components_.T,index=FEATURES,columns=["PC1","PC2"]).to_csv(OUT/"pca_weights.csv")
        fig,axs=plt.subplots(2,2,figsize=(10,7),layout="constrained")
        radius=pd.read_csv(OUT/"dispersion_distances.csv")
        for k,name in enumerate(NAMES):
            ix=y==k
            axs[0,0].scatter(pc[ix,0],pc[ix,1],color=COLORS[k],s=16,alpha=.65,label=name,marker=["o","^","s"][k])
            axs[0,1].plot(range(len(FEATURES)),np.median(z[ix],0),color=COLORS[k],
                          marker=["o","^","s"][k],label=name)
            rr=radius.loc[radius.call==CLASSES[k],"adjusted_radius"]
            axs[1,1].scatter(k+rng.uniform(-.12,.12,len(rr)),rr,color=COLORS[k],s=12,alpha=.65)
            axs[1,1].plot([k-.15,k+.15],[rr.median()]*2,color="black")
        axs[0,0].set(title="A   Exploratory PCA",xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
                     ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
        axs[0,0].legend(frameon=False,fontsize=8)
        axs[0,1].axhline(0,color=".7",linewidth=.6)
        axs[0,1].set(title="B   Acoustic profile by call type",ylabel="Median standardized value",
                     xticks=range(len(FEATURES)),xticklabels=FEATURES)
        axs[0,1].tick_params(axis="x",rotation=27)
        heat=axs[1,0].imshow(calls[FEATURES].corr(method="spearman"),cmap="RdBu_r",vmin=-1,vmax=1)
        axs[1,0].set(xticks=range(len(FEATURES)),yticks=range(len(FEATURES)),xticklabels=FEATURES,
                     yticklabels=FEATURES,title="C   Spearman correlations")
        axs[1,0].tick_params(axis="x",rotation=36)
        fig.colorbar(heat,ax=axs[1,0],shrink=.8,label="Rank correlation")
        axs[1,1].set(xticks=range(3),xticklabels=NAMES,ylabel="Bias-adjusted centroid distance",
                     title="D   Within-type dispersion")
        save(fig)
        fig,axs=plt.subplots(3,2,figsize=(9,6),layout="constrained")
        for j,(name,pattern) in enumerate(zip(NAMES,["flat","modulated","two-voice"])):
            src=next((ROOT.parent/"data").glob(f"*_{pattern}.wav"))
            sr,a=wavfile.read(src)
            a=a.astype(float)
            if a.ndim==2:
                a=a.mean(1)
            a/=np.abs(a).max()
            t=np.arange(len(a))/sr
            axs[j,0].plot(t,a,color=COLORS[j],lw=.5)
            axs[j,0].set(xlim=(0,t.max()),ylim=(-1.05,1.05),ylabel=name)
            freq,ts,power=spectrogram(a,sr,nperseg=512,noverlap=448)
            im=axs[j,1].pcolormesh(ts,freq/1000,10*np.log10((power/power.max()).clip(1e-9)),
                                    vmin=-60,vmax=0,cmap="magma",rasterized=True,shading="auto")
            axs[j,1].set(xlim=(0,t.max()),ylim=(0,5),ylabel="kHz")
        axs[0,0].set_title("A   Waveform / unit peak")
        axs[0,1].set_title("B   Spectrogram / relative power")
        for ax in axs[-1]:
            ax.set_xlabel("Time (s)")
        fig.colorbar(im,ax=axs[:,1],label="dB re. example maximum",shrink=.8)
        save(fig)
        matrix=pd.read_csv(OUT/"confusion.csv")
        fig,axs=plt.subplots(1,3,figsize=(10,3.5),layout="constrained")
        for ax,name in zip(axs,["Elastic Net gates","Bayes gates","RF gates"]):
            mat=matrix[matrix.model==name][CLASSES].to_numpy()
            ax.imshow(mat/mat.sum(1)[:,None],cmap="Blues",vmin=0,vmax=1)
            for (i,j),v in np.ndenumerate(mat):
                ax.text(j,i,str(v),ha="center",va="center",color="white" if v/mat[i].sum()>.55 else "black")
            ax.set(title=name,xlabel="Predicted",xticks=range(3),yticks=range(3),xticklabels=NAMES,yticklabels=NAMES)
            ax.tick_params(axis="x",rotation=25)
        axs[0].set_ylabel("Observed")
        fig.suptitle("Date-held-out predictions / counts and row-normalized color",fontsize=12)
        save(fig)
        importance=pd.read_csv(OUT/"feature_importance.csv").set_index("feature")
        pp=pd.read_csv(OUT/"gate_coefficients.csv")
        fig,axs=plt.subplots(1,3,figsize=(10.5,4.1),layout="constrained")
        order=list(importance.sort_values("mean_absolute_SHAP").index)
        positions=np.arange(len(order))
        vals=importance.loc[order]
        axs[0].barh(positions,vals.mean_absolute_SHAP,color="#0072B2")
        axs[0].set(xlabel="Mean |SHAP| (probability)",title="A   Elastic Net")
        axs[1].errorbar(vals.permutation_loss_increase,positions,
                        xerr=[vals.permutation_loss_increase-vals.date_boot_lo95,
                              vals.date_boot_hi95-vals.permutation_loss_increase],fmt="o",color="#0072B2")
        axs[1].axvline(0,color=".5",lw=.6)
        axs[1].set(xlabel="Increase in log loss",title="B   Marginal replacement")
        for gate,dy,color,label in [("tv_vs_single",-.10,COLORS[2],"Two-voice vs single"),
                                    ("mod_vs_flat",.10,COLORS[1],"Modulated vs Flat")]:
            v=pp[pp.gate==gate].set_index("parameter").loc[order]
            axs[2].errorbar(v["median"],positions+dy,xerr=[v["median"]-v.lo95,v.hi95-v["median"]],
                            fmt=".",color=color,label=label)
        axs[2].axvline(0,color=".5",lw=.6)
        axs[2].set(xlabel="Coefficient per feature SD",title="C   Bayesian gates")
        axs[2].legend(frameon=False,fontsize=7,loc="lower left",bbox_to_anchor=(0,1.04))
        for ax in axs:
            ax.set(yticks=positions,yticklabels=order)
        save(fig)


if __name__=="__main__":
    render()
