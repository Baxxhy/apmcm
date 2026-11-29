"""Model matrix, fit data and eight-state probabilities for the common-slope chain."""
import hashlib
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from numpy.polynomial.hermite import hermgauss

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULTS = HERE.parent / "results"
PREVIOUS = REPO / "问题3_行为响应与生态机制"
sys.path.insert(0, str(PREVIOUS))
from ising_predict import BASIS, design as ising_design

STATES = np.array(list(product((0, 1), repeat=3)), dtype=int)
FEATURES = ["intercept", "flat", "mod", "tv", "commuting", "searching",
            "log_distance_over_80", "log_size_over_8", "previous_H", "previous_V"]
SD = np.array([2, 1.6, 1.6, 1.6, .75, .75, .65, .65, 1, 1])
BITS = ["HeadsUpYesNo", "VocalYesNo", "ApproachYesNo"]


def read_frames():
    frame = pd.read_csv(next((REPO / "data").glob("Data02_*.csv")))
    dates = pd.read_csv(REPO / "final_report" / "融合方案" / "date_folds.csv").set_index("date")
    folds = frame[["Date", "expID", "CallType", "PlaybackTrack"]].copy()
    folds.insert(0, "row", frame.index)
    for scheme in ("published", "regenerated"):
        folds[scheme] = frame.Date.map(dates[scheme + "_fold"]).astype(int)
        assert folds.groupby("expID")[scheme].nunique().eq(1).all()
    return frame, folds


def split_key(rows):
    return hashlib.sha256(np.asarray(rows, dtype="<i4").tobytes()).hexdigest()[:16]


def base_design(frame):
    call, context = frame.CallType.to_numpy(), frame.Context.to_numpy()
    return np.column_stack([np.ones(len(frame)), *(call == label for label in ("flat", "mod", "tv")),
                            context == "commuting", context == "searching",
                            np.log(frame.Distance / 80), np.log(frame.Npenguins / 8)])


def fit_data(frame, model):
    groups = np.unique(frame.expID)
    natural = frame.CallType.ne("control").to_numpy()
    tracks = np.unique(frame.loc[natural, "PlaybackTrack"].to_numpy(dtype=str))
    track = frame.PlaybackTrack.map(dict(zip(tracks, range(1, len(tracks)+1)))).fillna(1).to_numpy(int)
    group = np.searchsorted(groups, frame.expID) + 1
    bits = frame[BITS].to_numpy(int)
    if model == "chain":
        base = base_design(frame)
        matrices = [np.column_stack([base, bits[:, 0] * (j >= 1), bits[:, 1] * (j == 2)]) for j in range(3)]
        data = dict(N=len(frame), P=len(SD), G=len(groups), K=len(tracks), X=matrices,
                    g=group, tr=track, natural=natural.astype(float), prior_sd=SD, y=bits.T)
    else:
        from fit import stan_data
        data = stan_data(frame, "ising")
        data.update(group=group, track=track, K=len(tracks))
    return data, groups, tracks


def predict(draws, frame, target, model, nodes=13):
    """Marginalize new group; if known, condition on fitted track in the same parameter draw."""
    tracks = {track: i for i, track in enumerate(draws["tracks"])}
    train_index = frame.PlaybackTrack.map(tracks).fillna(-1).to_numpy(int)
    natural = frame.CallType.ne("control").to_numpy()
    use_track = (train_index >= 0) & natural & (target == "existing_track")
    known_offset = draws["st"][:, None] * draws["track_z"][:, train_index.clip(0)] * use_track
    residual_sd = np.hypot(draws["sg"][:, None], draws["st"][:, None] * (natural & ~use_track))
    roots, weights = hermgauss(nodes)
    if model == "ising":
        from scipy.special import softmax
        theta = np.einsum("np,spk->snk", ising_design(frame), draws["beta"], optimize=True)
        energy = theta @ BASIS.T
        result = np.zeros_like(energy)
    else:
        b = draws["b"]
        logits = np.einsum("np,spj->snj", base_design(frame), b[:, :8], optimize=True)
        result = np.zeros((*logits.shape[:2], 8))
        h = b[:, None, 8, 1]
        hv = b[:, None, 8, 2]
        v = b[:, None, 9, 2]
    for x, w in zip(roots, weights / np.sqrt(np.pi)):
        offset = known_offset + np.sqrt(2) * x * residual_sd
        if model == "ising":
            result += w * softmax(energy + offset[:, :, None] * STATES.sum(1), axis=2)
        else:
            hprob = expit(logits[:, :, 0] + offset)
            for H in (0, 1):
                vp = expit(logits[:, :, 1] + offset + H*h)
                for V in (0, 1):
                    ap = expit(logits[:, :, 2] + offset + H*hv + V*v)
                    joint = (hprob if H else 1-hprob) * (vp if V else 1-vp)
                    index = H*4 + V*2
                    result[:, :, index] += w * joint * (1-ap)
                    result[:, :, index+1] += w * joint * ap
    return result
