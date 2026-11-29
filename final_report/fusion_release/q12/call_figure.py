"""Peak frequencies from Data01 and the three Supplementary 5 audio examples."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import spectrogram

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "final_report/fusion_release/results"
TYPES = [("flat", "flat", "Flat"), ("mod", "modulated", "Modulated"), ("tv", "two-voice", "Two-voice")]
COLOR, INK = "#176587", "#20303a"


def peak_distribution(ax):
    data = pd.read_csv(next((ROOT / "data").glob("Data01_*.csv")))
    groups = [data.loc[data.CallType.eq(code), "Fpeak"].dropna().to_numpy() for code, _, name in TYPES]
    rng = np.random.default_rng(386)
    for k, peaks in enumerate(groups):
        y = k + .105 + rng.uniform(-.085,.085,len(peaks))
        ax.scatter(peaks,y,s=15,facecolors=COLOR,edgecolors="white",linewidths=.25,alpha=.86,zorder=4)
        box = ax.boxplot(peaks,positions=[k-.15],orientation="horizontal",widths=.18,
                         patch_artist=True,manage_ticks=False,showfliers=False,whis=1.5)
        plt.setp(box["boxes"],facecolor="#d7e8ef",edgecolor=INK,linewidth=.8)
        plt.setp(box["medians"],color=INK,linewidth=1.5)
        plt.setp(box["caps"]+box["whiskers"],color=INK,linewidth=.75)
    ax.set(yticks=range(len(groups)),
           yticklabels=[f"{t[2]}  (n = {len(vals)})" for t,vals in zip(TYPES,groups)],
           ylim=(2.5,-.47),xlim=(150,1325),xticks=np.arange(200,1301,200),xlabel="Peak frequency (Hz)")
    ax.tick_params(axis="y",length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x",linewidth=.55,color="#d8e0e3")
    ax.set_title(f"a   Peak frequencies of {sum(map(len,groups))} measured calls",
                 loc="left",fontweight="bold",pad=8)
    for side in ("top","left","right"):
        ax.spines[side].set_visible(False)


def audio(ax, suffix, title):
    path = next((ROOT / "data").glob(f"Supplementary5*_{suffix}.wav"))
    fs, values = wavfile.read(path)
    assert values.ndim==1 and fs==12000
    f, t, power = spectrogram(values.astype(float),fs=fs,window="hann",nperseg=512,noverlap=448,
                              nfft=512,detrend="constant",scaling="density",mode="psd")
    relative_db = 10*np.log10(np.maximum(power/power.max(),1e-12))
    step=(t[1]-t[0])/2
    df=(f[1]-f[0])/2
    display=f<=5000+df
    image=ax.imshow(relative_db[display],origin="lower",aspect="auto",interpolation="nearest",cmap="magma",
                    vmin=-50,vmax=0,extent=[t[0]-step,t[-1]+step,(f[0]-df)/1000,(f[display][-1]+df)/1000],
                    rasterized=True)
    # A full FFT window does not fit at the clip edges.
    ax.set_facecolor("#f0f1f2")
    ax.set(xlim=(0,len(values)/fs),ylim=(0,5),xticks=[0,.5,1],yticks=range(6),xlabel="Time (s)")
    ax.set_title(title,fontsize=9.8,pad=4)
    for side in ("top","right"):
        ax.spines[side].set_visible(False)
    return image


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.7,"axes.titlesize":10.4,
                         "axes.labelcolor":INK,"axes.edgecolor":"#aab7be","xtick.color":INK,
                         "ytick.color":INK,"text.color":INK,"pdf.fonttype":42})
    fig=plt.figure(figsize=(7.5,5.15))
    peak_distribution(fig.add_axes([.225,.655,.735,.25]))
    fig.text(.09,.528,"b   Supplementary 5 recordings",fontsize=10.4,fontweight="bold")
    fig.text(.09,.485,"One example per call type",fontsize=8.6)
    panels=[]
    for j,(_,suffix,name) in enumerate(TYPES):
        ax=fig.add_axes([.09+.3*j,.2,.269,.235])
        if j==0:
            ax.set_ylabel("Frequency (kHz)")
        else:
            ax.tick_params(axis="y",labelleft=False)
        panels.append(audio(ax,suffix,name))
    cax=fig.add_axes([.36,.083,.30,.017])
    bar=fig.colorbar(panels[0],cax=cax,orientation="horizontal",ticks=[-50,-40,-30,-20,-10,0],
                     extend="min",extendfrac=.045)
    bar.set_label("Power relative to each clip maximum (dB)",labelpad=3)
    bar.ax.tick_params(labelsize=7.6,length=2.5)
    bar.outline.set_linewidth(.5)
    for ext in ("png","pdf"):
        fig.savefig(RESULTS/f"q1_acoustic_figure.{ext}",dpi=360,bbox_inches="tight",pad_inches=.08)
    plt.close(fig)


if __name__=="__main__":
    main()
