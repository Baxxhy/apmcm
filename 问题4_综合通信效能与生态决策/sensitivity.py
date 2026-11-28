"""Grouped Sobol indices for independent decision inputs, at posterior-mean response surfaces."""
from itertools import product

import numpy as np
import pandas as pd
from SALib.sample import sobol as saltelli
from SALib.analyze import sobol

from ace import BITS, CALLS, CONTEXTS, OUT, SIZES, VALUES, load_inputs
from pareto import best_share, connected_radius


def sobol_decisions(base=2048):
    grid, channels, _, w_draw, p, *_ = load_inputs()
    # The empirical bootstrap weight vectors are sampled as joint vectors on the simplex.
    # Sorting by PC1 only changes the indexing of this categorical design variable.
    _, _, axes = np.linalg.svd(w_draw-w_draw.mean(0), full_matrices=False)
    w_draw = w_draw[np.argsort(w_draw @ axes[0])]
    log_mu = np.log(channels.mean(0))
    probs = p[:, CONTEXTS.index("commuting")].mean(0).astype(float)
    marg = probs @ BITS
    delta = marg[:,1:] - marg[:,:1]
    p_any = 1-probs[:,1:,:,0]
    names = ["acoustic_bootstrap", "head_preference", "vocal_preference", "tau", "kappa", "loss", "size", "share"]
    groups = ["acoustic_weights","behavior_weights","behavior_weights","threshold","ACE_floor","loss","size","share"]
    problem = dict(num_vars=len(names), names=names, groups=groups,
                   bounds=[[0.,1.], [-np.log(2),np.log(2)], [-np.log(2),np.log(2)],
                           [.5,.7], [.05,.12], [0,.20], [0,1], [.25,.75]])
    records=[]
    for n in [base//2, base]:
        sample = saltelli.sample(problem, n, calc_second_order=False, seed=11286)
        w = w_draw[np.minimum((sample[:,0]*len(w_draw)).astype(int), len(w_draw)-1)]
        v = np.tile(VALUES, (len(w),1))
        v[:,:2] *= np.exp(sample[:,1:3])
        v /= v.sum(1,keepdims=True)
        # For both group sizes, N*q is always compatible with at least one responder.
        sizes=np.where(sample[:,6]<.5,8,20)
        ni=np.where(sizes==8,SIZES.index(8),SIZES.index(20))
        f = np.exp(np.einsum("cmj,im->icj",log_mu,w)) * (1-sample[:,5,None,None])
        gain = np.einsum("icdj,ij->icd",delta[ni],v)
        score = f * np.maximum(0,gain)
        radius = connected_radius((f>=sample[:,3,None,None]) & (score>=sample[:,4,None,None]),grid)
        k = np.flatnonzero(grid==100).item()
        responders = sizes[:,None] * sample[:,7,None] * p_any[ni,:,k]
        share_best, _ = best_share(score[:,:,k])
        for metric, value in [("radius_m",radius),("expected_responders_100m",responders),
                              ("ACE_100m",score[:,:,k]),("best_share_100m",share_best)]:
            for j,call in enumerate(CALLS):
                varying = np.ptp(value[:,j])>1.e-12
                if varying:
                    ind=sobol.analyze(problem,value[:,j],calc_second_order=False,seed=614,
                                      num_resamples=256,print_to_console=False)
                for g,name in enumerate(dict.fromkeys(groups)):
                    record=dict(base_n=n,evaluations=len(sample),call=call,outcome=metric,
                                input_group=name,varying_output=varying)
                    for key in ["S1","S1_conf","ST","ST_conf"]:
                        record[key] = ind[key][g] if varying else np.nan
                    records.append(record)
    frame=pd.DataFrame(records)
    frame.to_csv(OUT/"sobol.csv",index=False)
    return frame


if __name__=="__main__":
    sobol_decisions()
