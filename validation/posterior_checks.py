"""Recompute rank-normalized convergence diagnostics from chain-ordered exports."""
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent


def recompute():
    inputs = {
        "Q1 gated calls": ("问题1*/results/gate_posterior.npz",["intercept","beta","sigma_day"]),
        "Q2 Hill-Beta": ("问题2*/results/hill_full.npz",["upper_mu","lower_mu","half_m","slope","phi","sd_template","sd_occasion"]),
        "Q3 Ising": ("问题3*/results/ising_draws.npz",["beta","group_sd","track_sd"]),
        "Q3 marginal logistic": ("问题3*/results/mixed_response_draws.npz",["beta","group_sd","track_sd"]),
        "Q3 paired": ("问题3*/results/paired_draws.npz",["cell"]),
        "Q3 hurdle NB": ("问题3*/results/hurdle_draws.npz",["gate","positive","group_sd","track_sd","pre","log_phi"]),
        "Q3 hurdle Poisson": ("问题3*/results/hurdle_poisson_draws.npz",["gate","positive","group_sd","track_sd","pre"]),
        "Q3 cure AFT": ("问题3*/results/cure_aft_draws.npz",["inc_beta","time_beta","shape"]),
    }
    rows=[]
    for name,(pattern,keys) in inputs.items():
        path,=ROOT.glob(pattern)
        with np.load(path) as archive:
            for key in keys:
                draws=archive[key]
                chains=draws.reshape(4,-1,*draws.shape[1:])
                data=az.from_dict(posterior={key:chains})
                rhat=az.rhat(data)[key].values
                bulk=az.ess(data,method="bulk")[key].values
                tail=az.ess(data,method="tail")[key].values
                rows.append(dict(model=name,parameter=key,draws=len(draws),max_rhat=np.max(rhat),
                                 min_ess_bulk=np.min(bulk),min_ess_tail=np.min(tail)))
    tbl=pd.DataFrame(rows)
    tbl.to_csv(HERE/"arviz_diagnostics.csv",index=False)
    print(tbl.groupby("model").agg({"max_rhat":"max","min_ess_bulk":"min","min_ess_tail":"min"}))


if __name__=="__main__":
    recompute()
