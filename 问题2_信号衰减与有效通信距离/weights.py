"""Propagation data and weighting rules for the upgraded analysis."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import xlogy

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
CALLS = np.array(["Flat", "Modulated", "Two-voice"])
CHANNELS = np.array(["spectrogram", "amplitude spectrum", "envelope"])
DIST = np.array([4, 8, 16, 32, 64, 128, 256])
GRID = np.arange(4., 257.)


def raw_data():
    """Axes are call, channel, assumed template block, pair row, distance."""
    raw = np.empty((3,3,3,100,7))
    for c in range(3):
        for j in range(3):
            file, = (ROOT.parent / "data").glob(f"Data{3+j*3+c:02}_*.csv")
            frame = pd.read_csv(file)
            if list(frame.columns) != [f"{d}m" for d in DIST] or frame.shape != (300,7):
                raise ValueError(f"Unexpected structure in {file.name}")
            raw[c,j] = frame.to_numpy().reshape(3,100,7)
    valid = raw[np.isfinite(raw)]
    if valid.min() <= 0 or valid.max() >= 1:
        raise ValueError("Raw data contain endpoints or negative correlations. Specify a compatible likelihood.")
    return raw


def objective_weights(block_means):
    """Equal design-cell weight, avoiding 100-fold repeated-pair inflation.
    Work in the original common [0,1] measurement scale, including the entropy shares.
    """
    x = np.moveaxis(block_means, 1, -1).reshape(-1, 3)
    x = x[np.isfinite(x).all(axis=1)]
    corr = np.abs(np.corrcoef(x.T))
    critic = x.std(axis=0, ddof=1) * (1-corr).sum(axis=1)
    critic /= critic.sum()
    p = x / x.sum(axis=0)
    entropy = 1 + xlogy(p,p).sum(axis=0) / np.log(len(p))
    entropy /= entropy.sum()
    combined = np.sqrt(critic*entropy)
    return np.stack([critic, entropy, combined/combined.sum(), np.ones(3)/3])


def block_summary(raw):
    n = np.isfinite(raw).sum(axis=3)
    return np.divide(np.nansum(raw,axis=3), n, out=np.full(n.shape,np.nan), where=n>0)


def stan_data(raw, held=-1, information=1.0):
    rows=[]
    for c,j,b,d in np.ndindex(3,3,3,7):
        if d == held:
            continue
        y=raw[c,j,b,:,d]
        y=y[np.isfinite(y)]
        if y.size:
            rows.append((3*c+j+1,j+1,3*c+b+1,21*c+7*b+d+1,
                         np.log(max(1,DIST[d]-4)),int(d>0),
                         np.log(y).mean(),np.log1p(-y).mean(),
                         information[c,j,b,d] if np.ndim(information) else information))
    cols=list(zip(*rows))
    keys="group channel template_id occasion log_x away log_y log_one_y information".split()
    return dict(N=len(rows), **{k:list(v) for k,v in zip(keys,cols)})
