"""Rebuild the reviewed cross-version contrasts from the frozen fusion outputs."""
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "q3"))
from paired_chain import predict

OUT = HERE / "results"
CALLS = ["flat", "mod", "tv"]
CONTEXTS = ["commuting", "searching", "after"]


def pattern_contrasts(field):
    scenario = pd.DataFrame(product(CONTEXTS, ["control", *CALLS]), columns=["Context", "CallType"])
    scenario = scenario.assign(Npenguins=8, Distance=100, PlaybackTrack="new")
    with np.load(OUT / "q3_chain_full.npz") as draws:
        probs = predict(dict(draws), scenario, "new_track", "chain")
    saved = pd.read_csv(OUT / "q3_scenario_probabilities.csv").query("group_size == 8 and distance_m == 100")
    cells = saved.pivot(index=["context", "call"], columns="measure", values="mean")
    state_cols = [f"p{i:03b}" for i in range(8)]
    reference = cells.loc[list(zip(scenario.Context, scenario.CallType)), state_cols]
    np.testing.assert_allclose(probs.mean(axis=0), reference)
    weights = field.query("Type == 'call'").Context.value_counts(normalize=True).loc[CONTEXTS]
    standardized = np.einsum("dcsk,c->dsk", probs.reshape(-1, 3, 4, 8), weights)
    for call, state in [("flat", 6), ("tv", 2), ("mod", 7)]:
        i = CALLS.index(call) + 1
        difference = 100 * (standardized[:, i, state] - standardized[:, 0, state])
        print(call, f"{state:03b}", "posterior mean and pointwise 95% interval (pp)",
              np.round([difference.mean(), *np.quantile(difference, [.025, .975])], 1))


def decision_radii():
    policy = pd.read_csv(OUT / "q4_policy.csv").query(
        "propagation == 'isotonic_blocks' and group_size == 8 and utility == 'ecological' and threshold == .50")
    saved = pd.read_csv(OUT / "q4_radius_summary.csv").query("context == 'standardized'")
    comparisons, splits = [], []
    with np.load(OUT / "q4_draw_sources.npz") as sources:
        chain = sources["q3_chain"]
    halves = [np.sort(np.concatenate([np.flatnonzero(chain == c)[k::2]
                     for c in np.unique(chain)])) for k in (0, 1)]
    assert [len(x) for x in halves] == [800, 800]
    with np.load(OUT / "q4_radius_draws.npz") as draws:
        calls = list(draws["calls"])
        ids = list(draws["policy_id"])
        context = list(draws["contexts"]).index("standardized")
        first = draws["first_failure"]
        grid = draws["distance_m"]
        for loss, mapping, floor in [(0,"fixed",.08), (.2,"fixed",.08), (.2,"contract",.08),
                                     (0,"fixed",.12), (.2,"fixed",.12), (.2,"contract",.12)]:
            (pid,) = policy.loc[(policy.loss == loss) & (policy.behavior_mapping == mapping)
                                & (policy.floor == floor), "policy_id"]
            pos = first[ids.index(pid), :, context].astype(int)
            radius = np.where(pos == 0, 0, grid[np.maximum(pos-1,0)])
            median = np.quantile(radius, .5, axis=0, method="inverted_cdf")
            ordered = median[[calls.index(k) for k in CALLS]]
            target = saved.query("policy_id == @pid").set_index("call").loc[CALLS]
            np.testing.assert_allclose(ordered, target.radius_m_median)
            print("policy", pid, "loss", loss, mapping, "floor", floor, "radii (m)", ordered)

            delta = radius[:,calls.index("mod")] - radius[:,calls.index("tv")]
            low, mid, high = np.quantile(delta, [.025,.5,.975], method="inverted_cdf")
            comparisons.append(dict(policy_id=pid, delta_p025=low, delta_median=mid, delta_p975=high,
                pr_positive=(delta>0).mean(), pr_tie=(delta==0).mean(), pr_negative=(delta<0).mean()))
            for label, values in [(c,radius[:,calls.index(c)]) for c in CALLS] + [("mod_minus_tv",delta)]:
                for q in (.025,.5,.975):
                    a,b = [np.quantile(values[j], q, method="inverted_cdf") for j in halves]
                    splits.append(dict(policy_id=pid, target=label, quantile=q, half_a=a, half_b=b,
                                       absolute_gap_m=abs(a-b)))
    pd.DataFrame(comparisons).to_csv(OUT/"q4_paired_radius_contrasts.csv",index=False)
    pd.DataFrame(splits).to_csv(OUT/"q4_radius_split_stability.csv",index=False)


def date_sensitivity(field):
    pair = field.pivot(index=["Date","expID"], columns="Type", values="ResponseYesNo")
    assert pair.shape == (139,2) and not pair.isna().any().any()
    day = (pair.call-pair.control).groupby(level="Date").agg(["sum","size"])
    rng = np.random.default_rng(20261130)
    ix = rng.integers(len(day),size=(100000,len(day)))
    reps = day["sum"].to_numpy()[ix].sum(1)/day["size"].to_numpy()[ix].sum(1)
    loo = (day["sum"].sum()-day["sum"])/(day["size"].sum()-day["size"])
    print("date-cluster 95% interval and leave-one-date range (pp)",
          100*np.r_[np.quantile(reps,[.025,.975]),loo.min(),loo.max()])


if __name__ == "__main__":
    field = pd.read_csv(next((HERE.parents[1] / "data").glob("Data02_*.csv")))
    date_sensitivity(field)
    pattern_contrasts(field)
    decision_radii()
