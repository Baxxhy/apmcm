"""Plot eligible-winner mass from the released Q4 policy and rank tables."""
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures_zh import FONT, register_fonts

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "fusion_release" / "results"


def read_winner_mass():
    policies = pd.read_csv(RESULTS / "q4_policy.csv")
    tiers = policies.query("propagation == 'isotonic_blocks' and group_size == 8 and "
                           "utility == 'ecological' and loss == 0 and "
                           "behavior_mapping == 'fixed' and floor == 0.08")
    winners = pd.read_csv(RESULTS / "q4_eligible_ranks.csv").query("context == 'standardized'")
    rows = winners.merge(tiers[["policy_id", "threshold"]], on="policy_id", validate="many_to_one")
    corners = ["threshold", "distance_m"]
    frame = rows.pivot(index=corners, columns="call", values="pr_best_eligible")[["flat", "mod", "tv"]]
    frame["none"] = rows.groupby(corners).pr_none_eligible.first()
    assert frame.shape == (9, 4) and np.allclose(frame.sum(axis=1), 1)
    return frame


def draw(frame, chinese):
    labels = (["平直型", "调制型", "双声型", "均未达标"] if chinese else
              ["Flat", "Modulated", "Two-voice", "No eligible call"])
    with plt.rc_context({"font.family": FONT if chinese else "DejaVu Sans",
                         "font.size": 9, "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), sharey=True)
        for ax, (tier, group) in zip(axes, frame.groupby(level="threshold")):
            base = np.zeros(len(group))
            for column, tone, label in zip(group, ["#167C80", "#BD632C", "#65559B", "#DEE4E8"], labels):
                mass = group[column].to_numpy()
                ax.bar(range(3), mass, bottom=base, width=.62, color=tone,
                       edgecolor="white", linewidth=.55, label=label)
                base += mass
            ax.set_title(("阈值 " if chinese else "Threshold ") + f"{tier:.2f}")
            ax.set_xticks([0, 1, 2], ["50", "100", "150"])
            ax.set_yticks([0, .5, 1], ["0", "50", "100"])
            ax.set_ylim(0, 1.02)
        axes[0].set_ylabel("抽样占比（%）" if chinese else "Share of draws (%)")
        axes[1].set_xlabel("距离（m）" if chinese else "Distance (m)")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
                   frameon=False, handlelength=1.4)
        fig.subplots_adjust(left=.10, right=.98, wspace=.14, top=.84, bottom=.35)
        target = "decision_detail_eligibility" + ("_zh" if chinese else "") + ".pdf"
        fig.savefig(HERE / "figures" / target, backend="cairo")
        plt.close(fig)


if __name__ == "__main__":
    data = read_winner_mass()
    with tempfile.TemporaryDirectory() as tmp:
        register_fonts(Path(tmp))
        draw(data, False)
        draw(data, True)
