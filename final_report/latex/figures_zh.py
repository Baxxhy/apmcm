"""Render three Chinese PDF figures from the English plotting routines.

Run with Python, Matplotlib, NumPy, pandas, SciPy, fontTools, cairocffi,
Fontconfig and Noto Sans CJK SC (regular and bold).
"""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import fitz
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.collections import QuadMesh
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter
from fontTools.ttLib import TTFont
import numpy as np

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parent / "fusion_release"
sys.path[:0] = [str(RELEASE / "q12"), str(RELEASE / "q4")]
import call_figure
import figure as decision_figure
import figures as evidence_figure

FONT = "Noto Sans CJK SC"
LABELS = {
    "Flat": "平直型", "Modulated": "调制型", "Mod.": "调制型", "Two-voice": "双声型",
    "a   Held-date random forest": "a   按录音日留出的随机森林分类",
    "Predicted call": "预测声型", "Observed call": "实际声型",
    "b   Acoustic range by fidelity criterion": "b   不同保真度阈值下的传播距离",
    "Acoustic range (m)": "声学传播距离（m）",
    "Isotonic · block sensitivity range": "保序回归 · 假定分块敏感性范围",
    "Weibull · 95% credible interval": "Weibull · 95% 可信区间",
    "c   Eight-state behavior prediction": "c   八种群体行为状态的预测",
    "Empirical": "经验模型", "Ridge chain": "岭回归条件链", "Bayesian chain": "分层贝叶斯条件链",
    "Joint log loss (lower is better)": "联合对数损失（越低越好）",
    "Published partition": "已发布日期划分", "Regenerated partition": "重新生成日期划分",
    "Baseline": "基准情景", "Strict fidelity criterion": "严格保真度阈值",
    "20% loss + response contraction": "保真度损失 20% 且行为向对照收缩",
    "Equal-weight isotonic": "等权保序回归", "Hierarchical Weibull": "分层 Weibull",
    "Model-based decision radius (m)": "模型决策半径（m）",
    "Peak frequency (Hz)": "峰值频率（Hz）",
    "b   Supplementary 5 recordings": "b   补充材料 5 的录音",
    "One example per call type": "每种声型各取一条示例录音",
    "Time (s)": "时间（s）", "Frequency (kHz)": "频率（kHz）",
    "Power relative to each clip maximum (dB)": "相对各段录音最大值的功率（dB）",
}


def translate(label):
    if label.startswith("Threshold "):
        return label.replace("Threshold ", "阈值 ", 1)
    if match := re.fullmatch(r"(Flat|Modulated|Two-voice)  \(n = (\d+)\)", label):
        return f"{LABELS[match[1]]}（n = {match[2]}）"
    if match := re.fullmatch(r"a   Peak frequencies of (\d+) measured calls", label):
        return f"a   {match[1]} 条叫声的实测峰值频率"
    return LABELS.get(label, label)


def register_fonts(directory):
    # Matplotlib indexes only the first face of many regional TTC collections.
    for weight in ("Regular", "Bold"):
        family, path, index = subprocess.check_output(
            ["fc-match", "-f", "%{family}\n%{file}\n%{index}", f"{FONT}:style={weight}"],
            text=True).splitlines()
        if FONT not in family.split(","):
            raise RuntimeError(f"Install {FONT} ({weight}) before building the figures.")
        with TTFont(path, fontNumber=int(index), lazy=True) as font:
            face = directory / f"NotoSansSC-{weight}.otf"
            font.save(face, reorderTables=False)
        font_manager.fontManager.addfont(str(face))


def vectorize_images(ax):
    # Draw the original heatmap and spectrogram cells as vector rectangles.
    # Their data, origin, color mapping, frequency/time edges and limits persist.
    for image in list(ax.images):
        values = image.get_array()
        left, right, bottom, top = image.get_extent()
        if image.origin == "upper":
            bottom, top = top, bottom
        x = np.linspace(left, right, values.shape[1] + 1)
        y = np.linspace(bottom, top, values.shape[0] + 1)
        limits = ax.get_xlim(), ax.get_ylim()
        # A background in the lowest mapped color prevents white hairlines
        # between adjacent cells in PDF viewers with polygon antialiasing.
        ax.add_patch(Rectangle((left, bottom), right-left, top-bottom,
                               facecolor=image.get_cmap()(0), edgecolor="none",
                               zorder=image.get_zorder()))
        ax.pcolormesh(x, y, values, cmap=image.get_cmap(), norm=image.norm,
                      shading="flat", antialiased=False, zorder=image.get_zorder(),
                      snap=False)
        image.remove()
        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
    for mesh in ax.findobj(QuadMesh):
        mesh.set_edgecolor("face")
        mesh.set_linewidth(.25)
        mesh.set_rasterized(False)


def localize(fig):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            formatter = axis.get_major_formatter()
            labels = formatter.format_ticks(axis.get_ticklocs())
            if any(translate(value) != value for value in labels):
                axis.set_major_formatter(FuncFormatter(
                    lambda value, index, fmt=formatter: translate(fmt(value, index))))
        vectorize_images(ax)
    for label in fig.findobj(Text):
        label.set_text(translate(label.get_text()))
        label.set_fontfamily(FONT)


def main():
    out = HERE / "figures"
    out.mkdir(parents=True, exist_ok=True)
    savefig = Figure.savefig

    with tempfile.TemporaryDirectory() as tmp:
        working = Path(tmp)
        register_fonts(working)
        for name in ("q1_confusions", "q2_ranges", "q3_cv_scores", "q4_radius_summary"):
            filename = name + ".csv"
            (working / filename).symlink_to(RELEASE / "results" / filename)

        def save_chinese_pdf(fig, filename, **kwargs):
            path = Path(filename)
            if path.parent != working:
                raise ValueError(f"Unexpected figure destination: {path}")
            if path.suffix == ".pdf":
                localize(fig)
                savefig(fig, path, backend="cairo", **kwargs)

        # Source scripts read and write in the same directory. Give each a
        # temporary directory containing just its read-only data links.
        with (patch.object(evidence_figure, "RESULTS", working),
              patch.object(call_figure, "RESULTS", working),
              patch.object(Figure, "savefig", save_chinese_pdf)):
            for render in (evidence_figure.main, call_figure.main,
                           lambda: decision_figure.render(working)):
                with matplotlib.rc_context():
                    render()
        for name in ("fusion_evidence", "q1_acoustic_figure", "q4_decision_figure"):
            for source, target in [(working / f"{name}.pdf", out / f"{name}_zh.pdf"),
                                   (RELEASE / "results" / f"{name}.pdf", out / f"{name}.pdf")]:
                with fitz.open(source) as doc:
                    doc.recolor(1)
                    doc.save(target, garbage=4, deflate=True)


if __name__ == "__main__":
    main()
