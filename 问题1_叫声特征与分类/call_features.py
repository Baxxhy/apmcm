"""Inputs shared by the four first-question programs."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
FEATURES = ["Duration", "F01", "Fpeak", "Q50", "Bandwidth", "Asymmetry"]
CLASSES = ["flat", "mod", "tv"]
GATES = ["tv_vs_single", "mod_vs_flat"]
SEED = 20261128


def load_calls():
    calls = pd.read_csv(next((ROOT.parent / "data").glob("Data01_*.csv")))
    calls["Bandwidth"] = calls["Q75"] - calls["Q25"]
    assert (calls["Bandwidth"] > 0).all()
    calls["Asymmetry"] = (calls["Q75"] + calls["Q25"] - 2 * calls["Q50"]) / calls["Bandwidth"]
    calls["DeltaF"] = calls["F02"] - calls["F01"]
    assert calls[FEATURES].notna().all().all() and set(calls.CallType) == set(CLASSES)
    return calls


def design():
    calls = load_calls()
    x = calls[FEATURES].to_numpy()
    y = pd.Categorical(calls.CallType, categories=CLASSES).codes.astype(int)
    return calls, x, y


def datesplits(calls):
    dates = calls.Date.to_numpy()
    for date in sorted(set(dates)):
        yield date, np.flatnonzero(dates != date), np.flatnonzero(dates == date)


def combine(tv, mod):
    return np.stack(((1 - tv) * (1 - mod), (1 - tv) * mod, tv), axis=-1)


def predictions(model, date, rows, y, p):
    records = pd.DataFrame(p, columns=CLASSES)
    records.insert(0, "actual", np.array(CLASSES)[y[rows]])
    records.insert(0, "row_id", rows)
    records.insert(0, "held_date", date)
    records.insert(0, "model", model)
    return records
