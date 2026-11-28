"""Matched-pair risk differences and randomization tests for the eight joint patterns."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import binomtest

from ising_predict import BEHAVIORS, CALLS, RESULTS, ROOT


def analyze():
    data = pd.read_csv(next((ROOT.parent / "data").glob("Data02*")))
    rng = np.random.default_rng(20261128)
    counts = []
    with np.load(RESULTS / "paired_draws.npz") as posterior:
        cell = posterior["cell"]
    for j, variable in enumerate(["ResponseYesNo"] + [b+"YesNo" for b in BEHAVIORS]):
        pair = data.pivot(index="expID", columns="Type", values=variable)
        d = (pair["call"]-pair["control"]).values
        boot = rng.choice(d, size=(2000,len(d))).mean(1)
        c = np.bincount(2*pair["call"]+pair.control, minlength=4)
        empirical = (pair["call"].mean(), pair.control.mean(), d.mean())
        # Under the multinomial Jeffreys prior the population risk difference is p10 − p01.
        dq = np.quantile(cell[:,j,2]-cell[:,j,1],[.025,.5,.975])
        counts.append([variable,*c,*empirical,*np.quantile(boot,[.025,.975]),
                       binomtest(c[2],c[1]+c[2]).pvalue,*dq])
    pd.DataFrame(counts, columns=("outcome neither control_only call_only both p_call p_control "
                 "difference bootstrap_low bootstrap_high mcnemar_exact bayes_low bayes_median bayes_high").split()
                 ).to_csv(RESULTS/"paired_effects.csv",index=False)

    data["pattern"] = data[[b+"YesNo" for b in BEHAVIORS]].to_numpy() @ [4,2,1]
    raw = data.query("Type=='call'").set_index("expID")
    paired_control = data.query("Type=='control'").set_index("expID").loc[raw.index]
    rows = []
    for call in ["all"] + CALLS[1:]:
        mask = np.ones(len(raw),bool) if call=="all" else raw.CallType.eq(call)
        a, b = raw.loc[mask,"pattern"].values, paired_control.loc[mask,"pattern"].values
        av, bv = np.eye(8,dtype=int)[a], np.eye(8,dtype=int)[b]
        # Bit-valued Jensen–Shannon divergence equals squared JS distance.
        js = jensenshannon(av.sum(0),bv.sum(0),base=2)**2
        exceed = 0
        nperm = 9999
        for batch in range(0,nperm,250):
            swap = rng.integers(0,2,size=(min(250,nperm-batch), len(a)))
            aa = av.sum(0) + swap@(bv-av)
            bb = bv.sum(0) - swap@(bv-av)
            null = jensenshannon(aa,bb,axis=1,base=2)**2
            exceed += (null>=js-1e-12).sum()
        rows.append((call,len(a),js,(exceed+1)/(nperm+1),nperm))
    stats = pd.DataFrame(rows, columns=["call","pairs","JS_bits","paired_permutation_p","permutations"])
    idx = stats.index[1:]
    ordered = stats.loc[idx].sort_values("paired_permutation_p")
    stats.loc[ordered.index, "holm_within_three_calls"] = np.minimum(1,np.maximum.accumulate(
        ordered.paired_permutation_p.values*np.arange(len(idx),0,-1)))
    stats.to_csv(RESULTS/"joint_js.csv",index=False)


if __name__=="__main__":
    analyze()
