"""Draw channel degradation and leave-distance prediction errors from the frozen Q2 outputs.

Run from any directory with Python, NumPy, pandas, Matplotlib and a Chinese font.
Use --numbers for the reported channel-weight and endpoint sensitivity calculations.
"""
import argparse
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "fusion_release" / "results"
CALLS = ["flat", "mod", "tv"]
CHANNELS = ["spectrogram", "amplitude_spectrum", "envelope"]
MODELS = ["isotonic", "weibull", "exponential"]
DIST = np.array([4, 8, 16, 32, 64, 128, 256])
STYLES = ["-", "--", ":"]
MARKERS = ["o", "s", "^"]
COLORS = ["#24678A", "#C0652E", "#387357"]


def weighted_ranges(grid, channels):
    weights = np.array([[1/3, 1/3, 1/3], [.50, .25, .25], [.25, .50, .25], [.25, .25, .50]])
    for w in weights:
        composite = np.average(channels, axis=1, weights=w)
        for threshold in [.50, .60, .70]:
            assert np.all(composite[:, 0] > threshold) and np.all(composite[:, -1] < threshold)
            radii = [np.interp(threshold, curve[::-1], grid[::-1]) for curve in composite]
            print(w.round(3), threshold, np.round(radii, 1))


def render(chinese, grid, curves, observations, rmse):
    if chinese:
        candidates = ["Noto Sans CJK SC", "Noto Sans CJK JP", "SimHei", "WenQuanYi Zen Hei"]
        try:
            font = next(name for name in candidates if name in font_manager.get_font_names())
        except StopIteration as exc:
            raise RuntimeError("Install a Noto Sans CJK or equivalent Chinese font.") from exc
        call_labels = ["平直型", "调制型", "双声型"]
        channel_labels = ["声谱图", "幅度谱", "包络"]
        model_labels = ["保序", "Weibull", "指数"]
        xlabel, ylabel, error = "距离（米）", "声学相似度", "留距预测误差（RMSE）"
        last = "按距离留出的融合值"
    else:
        font = "DejaVu Sans"
        call_labels = ["Flat", "Modulated", "Two-voice"]
        channel_labels = ["Spectrogram", "Spectrum", "Envelope"]
        model_labels = ["Isotonic", "Weibull", "Exponential"]
        xlabel, ylabel, error = "Distance (m)", "Acoustic similarity", "Held-distance RMSE"
        last = "Held-out composite means"

    with plt.rc_context({"font.family": font, "font.size": 8.8, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42}):
        fig, axs = plt.subplots(2, 2, figsize=(7.1, 4.45), layout="constrained")
        labels = [*call_labels, last]
        for i, ax in enumerate(axs.flat):
            ax.set_xscale("log", base=2)
            ax.set_xticks(DIST, [str(d) for d in DIST])
            ax.set_xlim(3.5, 291)
            ax.set_title(f"({chr(97+i)})  {labels[i]}", loc="left", fontsize=9.5)
            ax.tick_params(length=3)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="0.86", linewidth=.55)
            if i < 3:
                for j, ch in enumerate(CHANNELS):
                    vals = observations.loc[(CALLS[i], ch)].reindex(DIST).to_numpy()
                    ax.plot(grid, curves[i, j], STYLES[j], color=COLORS[j], lw=1.15)
                    ax.plot(DIST, vals, ls="", marker=MARKERS[j], color=COLORS[j],
                            markersize=3.8, markerfacecolor="white", markeredgewidth=.85)
                ax.set_ylim(0, 1.02)
                ax.set_yticks([0, .25, .50, .75, 1])
                ax.set_ylabel(ylabel)
            else:
                for j, name in enumerate(MODELS):
                    ax.plot(DIST, rmse.loc[name].reindex(DIST), STYLES[j], marker=MARKERS[j],
                            ms=3.5, lw=1.2, color=COLORS[j], markerfacecolor="white",
                            label=model_labels[j])
                ax.set_ylabel(error)
                ax.set_ylim(0, .32)
                ax.set_yticks([0, .1, .2, .3])
                ax.legend(loc="upper left", fontsize=7.5, frameon=False, borderaxespad=.2)
            if i in (2, 3):
                ax.set_xlabel(xlabel)
        handles = [Line2D([], [], color=COLORS[j], ls=STYLES[j], lw=1.15,
                          marker=MARKERS[j], ms=3.8, markerfacecolor="white", label=label)
                   for j, label in enumerate(channel_labels)]
        axs[0, 0].legend(handles=handles, loc="lower left", frameon=False,
                         fontsize=7.0, borderaxespad=.2, handlelength=1.8)
        target = HERE / "figures" / ("propagation_checks_zh.pdf" if chinese else "propagation_checks.pdf")
        target.parent.mkdir(exist_ok=True)
        fig.savefig(target, bbox_inches="tight", pad_inches=.04, backend="cairo")
        plt.close(fig)


def main(numbers=False):
    with np.load(RESULTS / "q2_isotonic_full.npz") as archive:
        grid, curves = archive["distance_m"], archive["channel"]
    held = pd.read_csv(RESULTS / "q2_oof_predictions.csv")
    obs = held.query("model == 'isotonic' and channel != 'equal_arithmetic'").set_index(
        ["call", "channel", "held_distance_m"]).observed.sort_index()
    assert len(obs) == 63 and curves.shape == (3, 3, len(grid))
    fused = held.query("channel == 'equal_arithmetic'").copy()
    fused["se"] = (fused.observed - fused.predicted) ** 2
    rmse = np.sqrt(fused.groupby(["model", "held_distance_m"]).se.mean())
    if numbers:
        weighted_ranges(grid, curves)
        print(rmse.unstack().round(4))
        difference = fused.groupby(["held_distance_m", "model"]).se.sum().unstack()
        delta = difference.isotonic - difference.weibull
        print("Endpoint fraction of excess fused SSE:", delta.loc[[4, 256]].sum() / delta.sum())
    render(False, grid, curves, obs, rmse)
    from figures_zh import register_fonts
    with tempfile.TemporaryDirectory() as tmp:
        register_fonts(Path(tmp))
        render(True, grid, curves, obs, rmse)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numbers", action="store_true")
    main(parser.parse_args().numbers)
