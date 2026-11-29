"""Evaluate fixed ridge chains on the five supplied reference folds.

Usage: python chain_order_sensitivity.py Data02.csv C_support.zip results.csv
Only the ZIP fold labels and the archived HVA probabilities are read.
All regressions are fit within a training fold. Log centers and C=0.5 are fixed
before evaluation to match the archive. Residuals are paired by recording day.
"""
import argparse
from itertools import permutations, product
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


STATES = np.array(list(product([0, 1], repeat=3)))
BITS = ["HeadsUpYesNo", "VocalYesNo", "ApproachYesNo"]


def read_data(path, reference_zip):
    frame = pd.read_csv(path)
    with ZipFile(reference_zip) as archive, archive.open("results/q3_cv_combo_predictions.csv") as stream:
        stored = pd.read_csv(stream, dtype={"actual_combination": str})
    stored = stored[stored.model == "ridge_chain"].sort_values("row_id")
    assert np.array_equal(stored.row_id, np.arange(len(frame)))
    assert np.array_equal(stored.date, frame.Date)
    assert np.array_equal(stored.exp_id, frame.expID)
    assert np.array_equal(stored.stimulus, frame.CallType)
    bits = frame[BITS].to_numpy(int)
    actual = np.array(["".join(map(str, row)) for row in bits])
    assert np.array_equal(stored.actual_combination, actual)
    labels = ["p_" + "".join(map(str, row)) for row in STATES]
    return frame, bits, stored.fold.to_numpy(), stored[labels].to_numpy()


def features(frame, interaction):
    call = np.column_stack([(frame.CallType == value) for value in ("flat", "mod", "tv")])
    activity = np.column_stack([(frame.Context == value) for value in ("commuting", "searching")])
    distance = np.log(frame.Distance.to_numpy() / 80)
    size = np.log(frame.Npenguins.to_numpy() / 8)
    x = np.column_stack([call, activity, distance, size])
    return np.column_stack([x, call * distance[:, None]]) if interaction else x


def out_of_fold(frame, folds, x, bits, order):
    probabilities = np.empty((len(frame), len(STATES)))
    for fold in np.unique(folds):
        train, test = folds != fold, folds == fold
        assert set(frame.Date[train]).isdisjoint(frame.Date[test])
        assert set(frame.expID[train]).isdisjoint(frame.expID[test])
        p = np.ones((test.sum(), len(STATES)))
        for j, behavior in enumerate(order):
            previous = list(order[:j])
            xtrain = np.column_stack([x[train], bits[train][:, previous]])
            fitted = LogisticRegression(C=0.50, max_iter=3000).fit(xtrain, bits[train, behavior])
            for i, state in enumerate(STATES):
                history = np.tile(state[previous], (test.sum(), 1))
                xtest = np.column_stack([x[test], history])
                p[:, i] *= fitted.predict_proba(xtest)[:, state[behavior]]
        probabilities[test] = p
    assert np.allclose(probabilities.sum(axis=1), 1)
    return probabilities


def run(data, archive, output):
    frame, bits, folds, archived = read_data(data, archive)
    states = bits @ [4, 2, 1]
    target = np.eye(8)[states]
    dates, day = np.unique(frame.Date, return_inverse=True)
    daily_replications = np.random.default_rng(20261129).multinomial(
        len(dates), np.full(len(dates), 1 / len(dates)), size=10000)
    sample_sizes = daily_replications @ np.bincount(day)
    baseline = None
    rows = []
    for interaction in [False, True]:
        x = features(frame, interaction)
        for order in permutations(range(3)):
            p = out_of_fold(frame, folds, x, bits, order)
            losses = -np.log(p[np.arange(len(frame)), states])
            if baseline is None:
                baseline_error = np.abs(p - archived).max()
                print("Maximum baseline prediction difference from ZIP:", baseline_error)
                assert baseline_error < 1e-4
                baseline = losses
            delta = losses - baseline
            daily_sum = np.bincount(day, weights=delta)
            resamples = (daily_replications @ daily_sum) / sample_sizes
            lo, hi = np.quantile(resamples, [0.025, 0.975])
            rows.append(dict(order="".join("HVA"[j] for j in order),
                             interaction=interaction, n=len(frame), days=len(dates),
                             joint_log_loss=losses.mean(), joint_brier=((p - target)**2).sum(1).mean(),
                             any_brier=((1 - p[:, 0] - (states > 0))**2).mean(),
                             delta_nll_vs_reference=delta.mean(), delta_nll_date_lo=lo, delta_nll_date_hi=hi))
    result = pd.DataFrame(rows)
    result.to_csv(output, index=False)
    print(result.to_string(index=False, float_format=lambda v: f"{v:.6f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "archive", "output"):
        parser.add_argument(name)
    args = parser.parse_args()
    run(args.data, args.archive, args.output)
