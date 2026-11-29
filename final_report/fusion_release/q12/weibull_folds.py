"""Fit seven hierarchical Weibull models, holding out an entire distance each time."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "final_report/fusion_release/results"
Q2 = ROOT / "问题2_信号衰减与有效通信距离"
DIST = np.array([4, 8, 16, 32, 64, 128, 256])


def data_cube():
    """call, channel, record, distance; row order is identical to the 9 raw matrices."""
    return np.array([[pd.read_csv(next((ROOT / "data").glob(f"Data{3+c+3*j:02d}_*.csv"))).to_numpy()
                      for j in range(3)] for c in range(3)])


def fit():
    sys.path.insert(0, str(Q2))
    from stan_cache import compiled
    model = compiled(Q2 / "decay.stan")
    cells = np.nanmean(data_cube(), axis=2).reshape(9, 7)
    parameters = {key: [] for key in ("a", "half", "shape")}
    rows = []
    for k, d in enumerate(DIST):
        train = DIST != d
        data = dict(N=54, z=logit(cells[:,train]).ravel(), g=np.repeat(np.arange(1,10),6),
                    x=np.tile(DIST[train]-4,9), flexible=1)
        seed = 36401 + k
        with tempfile.TemporaryDirectory() as tmp:
            fit = model.sample(data=data, seed=seed, chains=4, parallel_chains=4, inits=0,
                               iter_warmup=1000, iter_sampling=1000, adapt_delta=.97, max_treedepth=12,
                               output_dir=tmp, show_progress=False, sig_figs=9)
            for key in parameters:
                parameters[key].append(fit.stan_variable(key).reshape(-1,3,3))
            sm = fit.summary()
            mv = fit.method_variables()
            rows.append((d, " ".join(map(str,DIST[train])), seed, sm.R_hat.max(), sm.ESS_bulk.min(),
                         sm.ESS_tail.min(), int(mv['divergent__'].sum()), int((mv['treedepth__']>=12).sum())))
    np.savez_compressed(OUT / "q2_weibull_held_draws.npz", distances=DIST, raw_means=cells.reshape(3,3,7),
                        **parameters)
    pd.DataFrame(rows, columns=["held_distance_m","train_distance_m","seed","max_rhat","min_bulk_ess",
                                "min_tail_ess","divergences","depth_hits"]).to_csv(OUT/"q2_fold_diagnostics.csv",index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fit()
