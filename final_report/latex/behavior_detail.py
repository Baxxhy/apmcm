"""Draw observed relative to fitted median combination counts in each stimulus group."""
from pathlib import Path
import subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
counts = pd.read_csv(HERE.parent / "fusion_release/results/q3_ppc.csv", dtype={"state": str})
calls = ["control", "flat", "mod", "tv"]
expected = [f"{k:03b}" for k in range(8)]


def draw(chinese):
    names = ["海浪声", "平直型", "调制型", "双声型"] if chinese else ["Waves", "Flat", "Modulated", "Two-voice"]
    settings = {"font.family": "serif", "font.size": 9.7, "axes.linewidth": .65,
                "pdf.fonttype": 42, "axes.unicode_minus": False}
    if chinese:
        font_path = subprocess.check_output(["fc-match","-f","%{file}","AR PL SungtiL GB"],text=True)
        font_manager.fontManager.addfont(font_path)
        families = font_manager.get_font_names()
        settings["font.family"] = next(f for f in ["AR PL SungtiL GB","Noto Serif CJK SC","FandolSong",
                                                  "Noto Sans CJK SC"] if f in families)
    with plt.rc_context(settings):
        fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.38), sharey=True)
        for ax, call, name in zip(axes, calls, names):
            tone = {"control": "#70808E", "flat": "#167C80", "mod": "#BD632C", "tv": "#65559B"}[call]
            group = counts.loc[counts.call.eq(call)].set_index("state").loc[expected]
            y = np.arange(8)
            ax.axvline(0, c=".52", lw=.8, ls="--")
            ax.hlines(y, group.low-group["median"], group.high-group["median"], color=tone, lw=2.1, alpha=.76)
            ax.scatter(group.observed-group["median"], y, s=23, c=tone, edgecolor="white", linewidth=.45, zorder=3)
            ax.set(yticks=y, yticklabels=expected, ylim=(7.55,-.55), xlim=(-12,12), xticks=[-10,0,10],
                   title=f"{name}  ($n={group.observed.sum()}$)")
            ax.title.set_fontsize(10)
            ax.tick_params(direction="out", length=2.2, pad=2.0)
            ax.spines[["top","right"]].set_visible(False)
        axes[0].set_ylabel("行为组合 HVA" if chinese else "HVA pattern")
        fig.supxlabel("次数与各格预测中位数之差" if chinese else "Count minus the predictive median for that cell", fontsize=10, y=.02)
        fig.subplots_adjust(left=.106, right=.992, top=.86, bottom=.22, wspace=.20)
        target = HERE / "figures" / ("behavior_detail_zh.pdf" if chinese else "behavior_detail.pdf")
        fig.savefig(target, metadata={"Title": "Posterior predictive check of group responses"})
        plt.close(fig)


if __name__ == "__main__":
    draw(False)
    draw(True)
