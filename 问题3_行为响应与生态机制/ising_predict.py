"""Posterior predictive distributions for a new group and a new natural track."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from scipy.special import softmax

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CALLS = ["control", "flat", "mod", "tv"]
CONTEXTS = ["commuting", "after", "searching"]
BEHAVIORS = ["HeadsUp", "Vocal", "Approach"]
PATTERNS = np.array(list(product([0, 1], repeat=3)))
BASIS = np.column_stack((PATTERNS, PATTERNS[:, 0] * PATTERNS[:, 1],
                         PATTERNS[:, 0] * PATTERNS[:, 2], PATTERNS[:, 1] * PATTERNS[:, 2]))
FEATURES = ["intercept", "natural", "mod_vs_flat", "tv_vs_flat", "after", "searching",
            "natural_after", "natural_searching", "mod_after", "mod_searching", "tv_after",
            "tv_searching", "log_distance", "log_size"]

# Full date groups produced by GroupKFold(5) on Data02 with scikit-learn 1.8.0.
# An explicit manifest makes ties between equal-sized dates reproducible across versions.
DATE_GROUPS = [
    ("08/06/2022", "22/06/2022"),
    ("06/06/2022", "26/06/2022", "27/06/2022"),
    ("10/06/2022", "15/06/2022", "25/06/2022"),
    ("16/06/2022", "28/06/2022"),
    ("07/06/2022", "09/06/2022"),
]


def date_folds(frame):
    specified = [date for group in DATE_GROUPS for date in group]
    if len(specified) != len(set(specified)) or set(frame.Date) != set(specified):
        raise ValueError("The fixed date folds are specific to the twelve Data02 dates")
    for group in DATE_GROUPS:
        test = frame.Date.isin(group).to_numpy()
        yield np.flatnonzero(~test), np.flatnonzero(test)


def design(frame):
    c, s = frame.CallType.to_numpy(), frame.Context.to_numpy()
    if not np.isin(c, CALLS).all() or not np.isin(s, CONTEXTS).all():
        raise ValueError("Unknown call type or activity context")
    if (frame[["Distance", "Npenguins"]] <= 0).any().any():
        raise ValueError("Distance and group size must be positive")
    nat, mod, tv = c != "control", c == "mod", c == "tv"
    after, search = s == "after", s == "searching"
    return np.column_stack([np.ones(len(c)), nat, mod, tv, after, search, nat * after,
                            nat * search, mod * after, mod * search, tv * after, tv * search,
                            np.log(frame.Distance / 100), np.log(frame.Npenguins / 8)])


def load_draws(path=None):
    with np.load(path or RESULTS / "ising_draws.npz") as archive:
        return {key: archive[key] for key in ["beta", "group_sd", "track_sd"]}


def predict(draws, frame, nodes=13):
    """Return draws × conditions × 8, marginalized jointly over random intercepts."""
    X = design(frame)
    energy = (draws["beta"] @ BASIS.T)
    energy = np.einsum("np,spk->snk", X, energy, optimize=True)
    sd = np.hypot(draws["group_sd"][:, None],
                  draws["track_sd"][:, None] * frame.CallType.ne("control").to_numpy())
    activity = PATTERNS.sum(axis=1)
    points, weights = hermgauss(nodes)
    prob = np.zeros_like(energy)
    for point, weight in zip(points, weights):
        prob += (weight / np.sqrt(np.pi)) * softmax(
            energy + np.sqrt(2) * point * sd[:, :, None] * activity, axis=2)
    return prob


def predicted_grid(draws):
    contexts, sizes, distances = CONTEXTS, [2, 8, 20], np.arange(5, 201, 5)
    draw_index = np.linspace(0, len(draws["beta"]) - 1, 1000, dtype=int)
    subset = {k: v[draw_index] for k, v in draws.items()}
    grid = np.empty((len(draw_index), len(contexts), len(sizes), len(CALLS), len(distances), 8),
                    dtype=np.float32)
    for i, ctx in enumerate(contexts):
        for j, size in enumerate(sizes):
            for k, call in enumerate(CALLS):
                frame = pd.DataFrame(dict(Distance=distances, CallType=call, Npenguins=size, Context=ctx))
                grid[:, i, j, k] = predict(subset, frame)
    assert np.max(abs(grid.sum(axis=-1) - 1)) < 1e-6
    np.savez_compressed(RESULTS / "ising_grid.npz", probability=grid, contexts=contexts, sizes=sizes,
                        calls=CALLS, distances=distances, patterns=PATTERNS, draw_index=draw_index)
