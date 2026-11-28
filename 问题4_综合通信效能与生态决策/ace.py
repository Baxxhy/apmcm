"""Combine independent posterior modules for the final communication decision."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from pareto import best_share, connected_radius, pareto_mask

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"
CALLS = ["flat", "mod", "tv"]
CONTEXTS = ["commuting", "searching", "after"]
SIZES = [2, 8, 20]
TAUS = [.50, .60, .70]
FLOORS = [.05, .08, .12]
LOSSES = [0, .05, .10, .15, .20]
VALUES = np.array([.20, .35, .45])
BITS = np.array(list(product(range(2), repeat=3)))


def labels(values):
    return [str(x.decode() if isinstance(x, bytes) else x) for x in values]


def load_inputs(seed=281126):
    acfile, = ROOT.glob("问题2*/results/propagation_posterior.npz")
    befile, = ROOT.glob("问题3*/results/ising_grid.npz")
    with np.load(acfile, allow_pickle=False) as ac, np.load(befile, allow_pickle=False) as be:
        assert labels(ac["calls"]) == ["Flat", "Modulated", "Two-voice"]
        assert labels(ac["channels"]) == ["spectrogram", "amplitude spectrum", "envelope"]
        grid = np.asarray(be["distances"], dtype=float)
        assert np.array_equal(grid, np.arange(5, 201, 5))
        dindex = pd.Index(ac["distance_m"]).get_indexer(grid)
        assert np.all(dindex >= 0)
        a = ac["mu"]
        p = be["probability"]
        count = min(2000, len(a), len(p))
        rng = np.random.default_rng(seed)
        ai = rng.choice(len(a), count, replace=False)
        bi = rng.permutation(len(p))[:count]
        channel = np.take(a[ai], dindex, axis=-1).astype("float64")
        weights = ac["weights"].reshape(3).astype(float)
        uncertain = ac["weight_draws"][ai].astype(float)
        names = labels(be["calls"])
        ctxs = labels(be["contexts"])
        sizes = list(be["sizes"].astype(int))
        pat = be["patterns"]
        patlabels = ["".join(map(str, row)) for row in BITS]
        if pat.ndim == 2:
            assert np.array_equal(pat.astype(int), BITS)
        else:
            assert labels(pat) == patlabels
        prob = p[bi][:, [ctxs.index(c) for c in CONTEXTS]]
        prob = prob[:, :, [sizes.index(n) for n in SIZES]]
        prob = prob[:, :, :, [names.index(c) for c in ["control", *CALLS]]]
        source_b = be["draw_index"][bi]
    assert np.isfinite(channel).all() and ((channel > 0) & (channel <= 1)).all()
    assert prob.min() >= 0 and np.allclose(prob.sum(-1), 1, atol=1e-6)
    assert np.allclose(weights.sum(), 1) and np.allclose(uncertain.sum(-1), 1, atol=1e-6)
    return grid, channel, weights, uncertain, prob, ai, bi, source_b


def fusion(log_channels, weights):
    if weights.ndim == 1:
        return np.exp(np.einsum("scmd,m->scd", log_channels, weights))
    return np.exp(np.einsum("scmd,sm->scd", log_channels, weights))


def describe(arr):
    return np.quantile(arr, [.025, .5, .975], axis=0)


def measures(probabilities):
    return (1-probabilities[..., 0], probabilities[..., BITS.sum(1) >= 2].sum(-1),
            probabilities @ (BITS @ VALUES))


def add_triplet(row, name, values):
    row.update({name + suffix: float(v) for suffix, v in zip(["_lo", "_median", "_hi"], values)})


def evaluate():
    OUT.mkdir(exist_ok=True)
    grid, channel, weights, uncertain, probs, ai, bi, source_b = load_inputs()
    log_channels = np.log(channel)
    f0 = fusion(log_channels, weights)
    selected = np.flatnonzero(np.isin(grid, [50, 100, 150]))
    decision, radii, participants, weight_check, support = [], [], [], [], []
    draw_scores, draw_radii, draw_metadata, rad_keys = [], [], [], []
    raw = pd.read_csv(next((ROOT / "data").glob("Data02*")))
    for ci, ctx in enumerate(CONTEXTS):
        for ni, size in enumerate(SIZES):
            cond = probs[:, ci, ni].astype("float64")
            any_p, multi_p, util = measures(cond)
            p0, m0 = any_p[:, :1], multi_p[:, :1]
            p1, m1 = any_p[:, 1:], multi_p[:, 1:]
            signed = util[:, 1:] - util[:, :1]
            for call in ["control", *CALLS]:
                for idx in selected:
                    rows = raw[(raw.Context==ctx) & (raw.CallType==call) & (raw.Distance==grid[idx])]
                    support.append(dict(context=ctx, size=size, call=call, distance=grid[idx],
                                        n_context_distance=len(rows), n_exact_including_size=int((rows.Npenguins==size).sum())))
            for tau, loss, mode in product(TAUS, LOSSES, ["acoustic_only", "response_retention"]):
                fidelity = (1-loss)*f0
                if mode == "response_retention":
                    eta = np.minimum(1, expit((fidelity-tau)/.06) / expit((f0-.50)/.06))
                else:
                    eta = 1.
                delta = eta * signed
                score = fidelity * np.maximum(delta, 0)
                p = p0 + eta * (p1-p0)
                multi = m0 + eta * (m1-m0)
                eligible = (fidelity >= tau) & (score >= .08)
                for idx in selected:
                    obj = np.stack([fidelity[:,:,idx], p[:,:,idx], multi[:,:,idx]], axis=-1)
                    front = pareto_mask(obj)
                    shares, count = best_share(score[:,:,idx])
                    passing, n_pass = best_share(score[:,:,idx], eligible[:,:,idx])
                    stats = {k: describe(v[:,:,idx]) for k,v in
                             [("fidelity",fidelity),("signed_gain",delta),("ace",score),
                              ("p_any",p),("p_multiple",multi)]}
                    for j,c in enumerate(CALLS):
                        key = dict(context=ctx,size=size,call=c,distance=int(grid[idx]),threshold=tau,
                                   loss=loss,mode=mode,floor=.08)
                        row = dict(**key,pr_best=shares[:,j].mean(),pr_tied_best=(count>1).mean(),
                                   pr_best_eligible=passing[:,j].mean(),pr_none_eligible=(n_pass==0).mean(),
                                   pr_pareto=front[:,j].mean(),pr_positive_gain=(delta[:,j,idx]>0).mean())
                        for k, vals in stats.items():
                            add_triplet(row, k, vals[:,j])
                        decision.append(row)
                        for share in [.25,.50,.75]:
                            # Conditional on a responding group, at least one individual must respond.
                            feasible = size*share >= 1
                            part = dict(**key,conditional_fraction=share,feasible=feasible)
                            vals = size*share*stats["p_any"][:,j] if feasible else [np.nan]*3
                            add_triplet(part,"expected_individuals",vals)
                            participants.append(part)
                    if size == 8 and ctx == "commuting":
                        draw_metadata.append([int(grid[idx]),tau,loss,mode])
                        draw_scores.append(score[:,:,idx].astype("float32"))
                for floor in FLOORS:
                    ok = (fidelity >= tau) & (score >= floor)
                    radius = connected_radius(ok,grid)
                    quant = describe(radius)
                    for j,c in enumerate(CALLS):
                        row = dict(context=ctx,size=size,call=c,threshold=tau,loss=loss,mode=mode,floor=floor,
                                   pr_empty=np.mean(radius[:,j]==0),pr_capped=np.mean(radius[:,j]==grid[-1]),
                                   pr_reentry=(np.diff(ok[:,j,:].astype(int),axis=-1)>0).any(-1).mean())
                        add_triplet(row,"radius_m",quant[:,j])
                        radii.append(row)
                    if size==8 and ctx=="commuting":
                        rad_keys.append([tau,loss,mode,floor])
                        draw_radii.append(radius.astype("int16"))
            if ctx=="commuting" and size==8:
                for name, alt in [("CRITIC_entropy",f0),("template_weight_draws",fusion(log_channels,uncertain)),
                                  ("equal_geometric",fusion(log_channels,np.ones(3)/3)),
                                  ("equal_arithmetic",channel.mean(2))]:
                    for tau in TAUS:
                        sc = alt * np.maximum(signed, 0)
                        radius = connected_radius((alt >= tau) & (sc >= .08),grid)
                        for j,c in enumerate(CALLS):
                            row = dict(weighting=name,call=c,threshold=tau)
                            add_triplet(row,"radius_m",describe(radius[:,j]))
                            weight_check.append(row)
    pd.DataFrame(decision).to_csv(OUT/"ace_scenarios.csv",index=False)
    pd.DataFrame(radii).to_csv(OUT/"connected_radii.csv",index=False)
    pd.DataFrame(participants).to_csv(OUT/"participants.csv",index=False)
    pd.DataFrame(weight_check).to_csv(OUT/"weight_sensitivity.csv",index=False)
    pd.DataFrame(support).to_csv(OUT/"observation_support.csv",index=False)
    pd.DataFrame(draw_metadata,columns=["distance","threshold","loss","mode"]).to_csv(OUT/"ace_draw_keys.csv",index=False)
    pd.DataFrame(rad_keys,columns=["threshold","loss","mode","floor"]).to_csv(OUT/"radius_draw_keys.csv",index=False)
    np.savez_compressed(OUT/"posterior_decisions.npz",scores=np.array(draw_scores),radii=np.array(draw_radii),
                        acoustic_index=ai,behavior_grid_index=bi,behavior_draw_index=source_b,weights=weights)
    return len(ai)


if __name__=="__main__":
    print("Posterior draws integrated:", evaluate())
