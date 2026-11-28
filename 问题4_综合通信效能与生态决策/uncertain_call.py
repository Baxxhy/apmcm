"""For an unlabelled source, propagate Q1 class uncertainty to Q4 as a separate scenario."""
import sys
import numpy as np
import pandas as pd

from ace import OUT, ROOT

Q1,=ROOT.glob("问题1*/gated_bayes.py")
sys.path.insert(0,str(Q1.parent))
from call_features import FEATURES, load_calls
from gated_bayes import unseen_probabilities


def run():
    measurements = load_calls()[FEATURES]
    keys=pd.read_csv(OUT/"ace_draw_keys.csv")
    subset=keys.query("threshold==.5 and mode=='acoustic_only' and loss==0")
    rng=np.random.default_rng(281135)
    with np.load(OUT/"posterior_decisions.npz") as bundle:
        scores=bundle["scores"]
    with np.load(Q1.parent/"results"/"gate_posterior.npz") as post:
        ix=rng.choice(len(post["intercept"]),scores.shape[1],replace=False)
        rows=[]
        for fraction in [.25,.50,.75]:
            profile=measurements.median()
            profile["Fpeak"]=measurements["Fpeak"].quantile(fraction)
            x=(profile.to_numpy()-post["scaler_mean"])/post["scaler_scale"]
            prob=unseen_probabilities(x[None,:],post["intercept"][ix],post["beta"][ix],post["sigma_day"][ix])[:,0,:]
            assert np.allclose(prob.sum(1),1)
            # Sample one unknown type per hypothetical call, then keep it fixed across distances.
            sampled=np.minimum((rng.random((len(prob),1)) > prob.cumsum(1)).sum(1),2)
            for k,cond in subset.iterrows():
                values=scores[k]
                mixture=(prob*values).sum(1)
                assert np.all(mixture >= values.min(1)-1e-7) and np.all(mixture <= values.max(1)+1e-7)
                single=values[np.arange(len(prob)),sampled]
                rows.append([fraction,profile["Fpeak"],int(cond.distance),*prob.mean(0),
                             *np.quantile(mixture,[.025,.5,.975]),*np.quantile(single,[.025,.5,.975])])
    pd.DataFrame(rows,columns="peak_quantile Fpeak_Hz distance_m p_flat p_mod p_tv mean_ACE_lo mean_ACE_median mean_ACE_hi single_call_lo single_call_median single_call_hi".split()).to_csv(
        OUT/"unlabelled_call_profiles.csv",index=False)


if __name__=="__main__":
    run()
