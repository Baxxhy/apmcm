"""Recompute matched conditional ACE, continuous radii, ranking and field support."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from paired_predict import BITS, CALLS, CONTEXTS, STIMULI, probabilities, population_probabilities

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RESULTS = ROOT / "final_report/fusion_release/results"
GROUP_SIZES = (2, 8, 20)
LABELS = (*CONTEXTS, "standardized")
REP = np.array([50., 100., 150.])
TAUS = (.50, .60, .70)
LOSSES = (0., .05, .10, .15, .20)
FLOORS = (.05, .08, .12)
VALUES = {"ecological": [.20,.35,.45], "equal": [1/3,1/3,1/3], "approach_priority": [.10,.25,.65]}
FEATURES = ["intercept","flat","mod","tv","commuting","searching","log_distance_over_80",
            "log_size_over_8","previous_H","previous_V"]
BASE = ["propagation","group_size","utility","threshold","loss","behavior_mapping"]
MODELS = ("isotonic_blocks", "weibull_posterior")
QUANTILES = [.025, .50, .975]


def policy_table():
    rows = []
    for m, n, (name, weights) in product(MODELS, GROUP_SIZES, VALUES.items()):
        if name != "ecological" and n != 8:
            continue
        losses = LOSSES if name == "ecological" else [0., .2]
        for tau, loss, mode, floor in product(TAUS, losses, ["fixed", "contract"], FLOORS):
            rows.append((m,n,name,tau,loss,mode,floor))
    policies = pd.DataFrame(rows,columns=BASE+["floor"])
    policies.index.name = "policy_id"
    return policies


def standardize(arr, weights):
    """Append a post-calculation standardization along the context axis."""
    # arr: sample, context, call, distance, [+ outputs]
    standardized = np.einsum("c,sc...->s...",weights,arr,optimize=False)
    return np.concatenate([arr,standardized[:,None]],axis=1)


def coherent_draws(rng, chain, count):
    if count > len(chain):
        raise ValueError("Requested more unique posterior draws than available")
    # Equal per-chain representation, shuffled so halves mix all four chains.
    groups = np.unique(chain)
    strata = np.array_split(np.arange(count),len(groups))
    ids = np.concatenate([rng.choice(np.flatnonzero(chain==c),len(s),replace=False)
                          for c,s in zip(groups,strata)])
    return rng.permutation(ids)


def load_sources(path, count, seed):
    with np.load(path/"q2_fusion_inputs.npz") as f:
        acoustic = dict(f)
    with np.load(path/"q3_chain_full.npz") as f:
        beh = dict(f)
    assert list(beh["features"]) == FEATURES and list(acoustic["calls"]) == list(CALLS)
    assert np.array_equal(acoustic["distance_m"],np.arange(50,2001)/10)
    assert np.allclose(acoustic["channel_weights"],1/3)
    rng = np.random.default_rng(seed)
    qid = coherent_draws(rng,beh["chain_id"],count)
    wid = coherent_draws(rng,acoustic["weibull_chain"],count)
    sources = dict(seed=np.array(seed), q3_draw=qid, q3_chain=beh["chain_id"][qid], q3_sample=beh["sample_id"][qid],
                   q2_weibull_row=wid, q2_weibull_draw_id=acoustic["weibull_draw_id"][wid],
                   q2_weibull_chain=acoustic["weibull_chain"][wid],
                   q2_weibull_iteration=acoustic["weibull_iteration"][wid],
                   q2_block_index=rng.choice(10,(count,3),p=acoustic["block_probability"]),
                   group_standard_normal=rng.normal(size=count),
                   track_standard_normal=rng.normal(size=(count,3)),
                   distance_m=acoustic["distance_m"],calls=np.array(CALLS),contexts=np.array(CONTEXTS))
    return acoustic, beh, sources


def propagation(ac, sources, rows):
    d = ac["distance_m"]
    idx = sources["q2_block_index"][rows]
    iso = ac["iso_fidelity"][np.arange(3)[None,:], idx]
    j = sources["q2_weibull_row"][rows]
    mu = ac["weibull_a"][j,...,None]*np.exp(-np.log(2)*(
             (d-4)/ac["weibull_half"][j,...,None])**ac["weibull_shape"][j,...,None])
    return iso, mu.mean(axis=2)


def retention(f, tau, loss, mode):
    if mode=="fixed" or (tau == .5 and loss == 0):
        return 1.
    return np.minimum(1.,expit(((1-loss)*f-tau)/.06) / expit((f-.5)/.06))


def measures(p):
    return np.concatenate([p@BITS,(1-p[...,0])[...,None]],axis=-1)


def objectives(m, weights, context_weights):
    # m [draw,ctx,stim,d,4]: head, vocal, approach, any.
    delta = m[:,:,1:] - m[:,:,:1]
    signed = np.einsum("...i,i->...", delta[...,:3], weights, optimize=False)
    gain = standardize(np.maximum(0,signed),context_weights)
    signed = standardize(signed,context_weights)
    return gain,signed,standardize(delta[...,2],context_weights)


def connected_failure(fidelity, score, threshold, floor):
    fbad = fidelity < threshold
    sbad = score < floor
    bad = fbad | sbad
    idx = np.argmax(bad,axis=-1)
    # If the first element passes and argmax is zero, no element fails.
    capped = (idx==0) & ~bad[...,0]
    fb = np.take_along_axis(np.broadcast_to(fbad,bad.shape),idx[...,None],axis=-1)[...,0]
    sb = np.take_along_axis(sbad,idx[...,None],axis=-1)[...,0]
    return np.where(capped,fidelity.shape[-1],idx),np.where(capped,0,fb.astype(int)+2*sb)


def support_table(raw, grid):
    records, lookup = [], {}
    for size, context, call in product(GROUP_SIZES,LABELS,CALLS):
        natural = raw[(raw.CallType==call) & ((context=="standardized")|(raw.Context==context))]
        pairctrl = raw[(raw.CallType=="control") & raw.expID.isin(natural.expID)]
        assert len(natural)==len(pairctrl)
        ctrl = raw[(raw.CallType=="control") & ((context=="standardized")|(raw.Context==context))]
        # Native trial d and group size may vary between paired playback observations.
        arrays = {}
        for name, trials in [("call",natural),("paired_control",pairctrl),("all_control",ctrl)]:
            dist = trials.Distance.to_numpy()[:,None]
            eq = dist == grid
            arrays[name+"_exact"] = eq.sum(0)
            arrays[name+"_exact_size"] = (eq & (trials.Npenguins.to_numpy()[:,None]==size)).sum(0)
            arrays[name+"_within10m"] = (np.abs(dist-grid)<=10).sum(0)
        lookup[size,context,call]=arrays
        for i in np.flatnonzero(np.isin(grid,np.unique(raw.Distance))):
            records.append(dict(group_size=size,context=context,call=call,distance_m=grid[i],
                                **{col:int(values[i]) for col,values in arrays.items()}))
    return pd.DataFrame(records),lookup


def generate(results, count, seed, batch):
    ac, beh, sources = load_sources(results,count,seed)
    grid = ac["distance_m"]
    reps = np.searchsorted(grid,REP)
    datafile, = (ROOT/"data").glob("Data02*")
    raw = pd.read_csv(datafile)
    counts = raw.loc[raw.CallType!="control","Context"].value_counts().reindex(CONTEXTS).to_numpy()
    ctxw = counts/counts.sum()
    sources.update(context_weights=ctxw,context_counts=counts)
    policies = policy_table()
    policies.to_csv(results/"q4_policy.csv")
    ip = list(policies.itertuples())
    groups = {n:[r for r in ip if r.group_size==n] for n in GROUP_SIZES}
    failures = np.empty((len(policies),count,len(LABELS),3),dtype=np.uint16)
    reasons = np.empty(failures.shape, dtype=np.uint8)
    obs = np.empty((count,len(GROUP_SIZES),3,4,3,8), dtype=np.float64)
    pop = np.empty_like(obs)
    f_rep = np.empty((count,len(MODELS),3,3), dtype=np.float64)
    for start in range(0,count,batch):
        sl = slice(start,min(count,start+batch))
        qi = sources["q3_draw"][sl]
        group_shift = sources["group_standard_normal"][sl]*beh["sg"][qi]
        track_shift = np.column_stack([np.zeros(len(qi)),sources["track_standard_normal"][sl]*beh["st"][qi,None]])
        F = propagation(ac,sources,sl)
        for k,f in enumerate(F):
            assert np.all(np.diff(f,axis=-1)<=1e-10)
            f_rep[sl,k] = f[...,reps]
        for ni,n in enumerate(GROUP_SIZES):
            m = probabilities(beh["b"][qi],grid,n,group_shift,track_shift)
            obs[sl,ni] = probabilities(beh["b"][qi],REP,n,group_shift,track_shift,patterns=True)
            pop[sl,ni] = population_probabilities(beh["b"][qi],beh["sg"][qi],beh["st"][qi],REP,n)
            assert np.allclose(m[...,reps,:],measures(obs[sl,ni]),atol=1e-12)
            gains = {w:objectives(m,VALUES[w],ctxw)[0] for w in {r.utility for r in groups[n]}}
            last = None
            for row in groups[n]:
                key = (row.propagation,row.utility,row.threshold,row.loss,row.behavior_mapping)
                if key!=last:
                    f = F[MODELS.index(row.propagation)][:,None]
                    f_noise = (1-row.loss)*f
                    score = f_noise * retention(f,row.threshold,row.loss,row.behavior_mapping)*gains[row.utility]
                    last=key
                first, flags = connected_failure(f_noise,score,row.threshold,row.floor)
                failures[row.Index,sl] = first
                reasons[row.Index,sl] = flags
        if start % (batch*10)==0:
            print("Processed paired draws",sl.stop,"/",count,flush=True)
    assert np.allclose(obs.sum(-1),1) and np.allclose(pop.sum(-1),1)
    # Representative probabilities are small enough to retain at double precision.
    np.savez_compressed(results/"q4_draw_sources.npz",**sources)
    np.savez_compressed(results/"q4_draw_predictions.npz",paired=obs,population=pop,fidelity=f_rep,
                        contexts=np.array(CONTEXTS),stimuli=np.array(STIMULI),group_sizes=GROUP_SIZES,
                        distance_m=REP,states=BITS,propagation=np.array(MODELS))
    np.savez_compressed(results/"q4_radius_draws.npz",first_failure=failures,failure_reason=reasons,
                        contexts=np.array(LABELS),calls=np.array(CALLS),policy_id=policies.index.to_numpy(),
                        distance_m=grid)
    return policies,sources,obs,pop,f_rep,failures,reasons,raw
