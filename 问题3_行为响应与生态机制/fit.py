"""Fit Q3 models. Compiled executables and raw sampler CSVs use temporary storage."""
import argparse
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel

from ising_predict import (BASIS, BEHAVIORS, RESULTS, ROOT, date_folds, design, predicted_grid)


def read_data():
    return pd.read_csv(next((ROOT.parent / "data").glob("Data02*")))


def stan_data(frame, model):
    X = design(frame)
    group = pd.Categorical(frame.expID)
    track = pd.Categorical(frame.PlaybackTrack)
    mask = frame.Type.eq("call").to_numpy(dtype=float)
    flags = frame[[x + "YesNo" for x in BEHAVIORS]].to_numpy(dtype=int)
    scale = np.array([1.6, 1.35, .7, .7, .65, .65, .45, .45, .30, .30, .30, .30, .55, .55])
    d = dict(N=len(frame), P=X.shape[1], X=X, G=len(group.categories), K=len(track.categories),
             group=group.codes.astype(int) + 1, track=track.codes.astype(int) + 1, natural=mask)
    if model == "ising":
        edge_scale = np.array([.95, .65, .32, .32, .30, .30, .20, .20, .13, .13, .13, .13, .25, .25])
        d.update(y=1 + flags @ [4, 2, 1], basis=BASIS.T,
                 prior_scale=np.column_stack([scale]*3 + [edge_scale]*3))
    elif model == "paired":
        outcomes = ["ResponseYesNo"] + [x + "YesNo" for x in BEHAVIORS]
        counts = []
        for name in outcomes:
            pair = frame.pivot(index="expID", columns="Type", values=name)
            counts.append(np.bincount(2 * pair["call"] + pair["control"], minlength=4))
        d = dict(counts=counts)
    elif model == "mixed_response":
        d.update(y=flags.T, prior_scale=scale)
    elif model in ("hurdle", "hurdle_poisson"):
        values = frame[["HeadsUpDuration", "VocalNcalls", "ApproachDuration"]].to_numpy(dtype=int)
        values = np.where(flags == 1, values, 0)
        assert np.array_equal(values > 0, flags.astype(bool))
        d.update(y=values.T, pre_vocal=np.log1p(frame.VocalNcallsBefore).to_numpy(),
                 prior_scale=scale, poisson_vocal=int(model == "hurdle_poisson"))
    elif model == "cure_aft":
        times = frame[[x + "Latency" for x in BEHAVIORS]].to_numpy()
        d.update(event=flags.T, t=np.where(flags, times, 60).T, prior_scale=scale)
    elif model == "chain":
        from model import design as chain_design
        priors = np.array([2,1.6,.8,.8,1,1,.55,.55,.55,.55,.35,.35,1,1,.5,.5])
        d = dict(N=len(frame), P=len(priors), G=d["G"], K=d["K"], g=d["group"],tr=d["track"],
                 natural=mask, prior_sd=np.ones(len(priors)), y=flags.T,
                 X=[chain_design(frame,j,flags[:,0],flags[:,1])*priors for j in range(3)])
    return d


def compiled(model):
    name = {"hurdle_poisson": "hurdle", "chain": "response"}.get(model, model)
    cache = Path(tempfile.gettempdir()) / "apmcm2026-q3-stan"
    cache.mkdir(exist_ok=True)
    source = ROOT / (name + ".stan")
    target = cache / source.name
    if not target.exists() or target.read_bytes() != source.read_bytes():
        shutil.copyfile(source, target)
    return CmdStanModel(stan_file=str(target))


def sample(model, fold, warmup, sampling):
    frame = read_data()
    seed = 30107
    folds = list(date_folds(frame))
    if fold is not None:
        train, test = folds[fold]
        assert set(frame.iloc[train].Date).isdisjoint(frame.iloc[test].Date)
        assert set(frame.iloc[train].expID).isdisjoint(frame.iloc[test].expID)
        frame = frame.iloc[train]
        seed += fold + 1
    prefix = model if fold is None else f"{model}_datefold{fold}"
    RESULTS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        fit = compiled(model).sample(data=stan_data(frame, model), chains=4, parallel_chains=4,
                    iter_warmup=warmup, iter_sampling=sampling, seed=seed, adapt_delta=.94,
                    inits=0, max_treedepth=11, show_progress=False, output_dir=tmp)
        summary = fit.summary()
        diagnostic = fit.method_variables()
        keep = {
            "ising": ["beta", "group_sd", "track_sd"],
            "mixed_response": ["beta", "group_sd", "track_sd"],
            "cure_aft": ["inc_beta", "time_beta", "shape"],
            "hurdle": ["gate", "positive", "group_sd", "track_sd", "log_phi", "pre"],
            "hurdle_poisson": ["gate", "positive", "group_sd", "track_sd", "log_phi", "pre"],
            "paired": ["cell"],
            "chain": ["b", "sg", "st"],
        }[model]
        values = {key: fit.stan_variable(key) for key in keep}
        if model == "chain":
            values["b"] *= np.array([2,1.6,.8,.8,1,1,.55,.55,.55,.55,.35,.35,1,1,.5,.5])[None,:,None]
        np.savez_compressed(RESULTS / (prefix + "_draws.npz"), **values)
        pd.DataFrame([dict(model=prefix, chains=4, warmup=warmup, sampling=sampling,
                     rhat_max=summary.R_hat.max(), bulk_ess_min=summary.ESS_bulk.min(),
                     tail_ess_min=summary.ESS_tail.min(), divergences=int(diagnostic["divergent__"].sum()),
                     depth_limit=int((diagnostic["treedepth__"]>=11).sum()))]).to_csv(
                         RESULTS / (prefix + "_diagnostics.csv"), index=False)
    if model == "ising" and fold is None:
        predicted_grid(values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["ising","mixed_response","hurdle","hurdle_poisson","cure_aft","paired","chain"])
    parser.add_argument("--fold", type=int, choices=range(5))
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--sampling", type=int, default=1000)
    args = parser.parse_args()
    sample(args.model, args.fold, args.warmup, args.sampling)
