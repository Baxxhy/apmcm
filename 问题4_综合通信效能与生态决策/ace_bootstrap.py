"""Independent whole-template and paired-playback bootstrap of the fourth-question ACE."""
import os
from pathlib import Path
import sys
from itertools import combinations_with_replacement, product

for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax

from ace import CALLS, CONTEXTS, OUT, ROOT, TAUS, VALUES
from pareto import connected_radius, best_share

Q2, = ROOT.glob("问题2*/bootstrap.py")
Q3, = ROOT.glob("问题3*/ising_predict.py")
sys.path[:0] = [str(Q2.parent), str(Q3.parent)]
from bootstrap import block_hill_mean
from weights import DIST, GRID, block_summary, objective_weights, raw_data
from ising_predict import BASIS, BEHAVIORS, PATTERNS, design

B = 1500
SEED = 2811926
DISTANCE = np.arange(5, 201, 5)
REPRESENTATIVE = np.array([50, 100, 150])
QUANT = [.025, .5, .975]
MAIN_SCALE = np.array([1.6,1.35,.7,.7,.65,.65,.45,.45,.30,.30,.30,.30,.55,.55])
EDGE_SCALE = np.array([.95,.65,.32,.32,.30,.30,.20,.20,.13,.13,.13,.13,.25,.25])
SCALES = np.column_stack([MAIN_SCALE]*3 + [EDGE_SCALE]*3)


def acoustic_table(blocks, sampled):
    """Cache each of ten unordered resamples per call; refit all distances jointly."""
    grid_indices = pd.Index(GRID).get_indexer(DISTANCE)
    assert (grid_indices >= 0).all()
    cache = {}
    for call in range(3):
        for choice in combinations_with_replacement(range(3),3):
            chosen = np.take(blocks[call],choice,axis=1)
            n = np.isfinite(chosen).sum(axis=1)
            avg = np.divide(np.nansum(chosen,axis=1),n,out=np.full(n.shape,np.nan),where=n>0)
            cache[call,choice] = np.stack([block_hill_mean(DIST,m)[grid_indices] for m in avg])
    f = np.empty((len(sampled),3,len(DISTANCE)))
    weights = np.empty((len(sampled),3))
    for s,choices in enumerate(sampled):
        subset = np.stack([np.take(blocks[c],choice,axis=1) for c,choice in enumerate(choices)])
        w = objective_weights(subset)[2]
        mu = np.stack([cache[c,tuple(sorted(choice))] for c,choice in enumerate(choices)])
        f[s] = np.exp(np.einsum("cmj,m->cj",np.log(mu),w))
        weights[s] = w
    return f,weights


def behavior_table(frame, pair_counts):
    """Ridge Ising refit on both observations of every resampled pair."""
    ids, index = np.unique(frame.expID.to_numpy(),return_inverse=True)
    x = design(frame)
    flags = frame[[f"{v}YesNo" for v in BEHAVIORS]].to_numpy(dtype=int)
    obs = BASIS[flags @ [4,2,1]]
    conditions = pd.DataFrame(
        [(*z,8) for z in product(CONTEXTS,["control",*CALLS],DISTANCE)],
        columns=["Context","CallType","Distance","Npenguins"])
    z = design(conditions)
    utilities = PATTERNS @ VALUES

    def objective(par, row_count):
        coef = par.reshape(SCALES.shape)*SCALES
        e = (x @ coef) @ BASIS.T
        shift = e.max(axis=1,keepdims=True)
        weights = np.exp(e-shift)
        total = weights.sum(axis=1)
        p = weights/total[:,None]
        logz = np.log(total)+shift[:,0]
        nll = row_count @ (logz - ((x@coef)*obs).sum(axis=1)) + .5*(par@par)
        grad = (x.T @ ((p@BASIS-obs)*row_count[:,None])) * SCALES
        return nll,grad.ravel()+par

    start = np.zeros(SCALES.size)
    signed = np.empty((len(pair_counts),len(CONTEXTS),3,len(DISTANCE)))
    audit = []
    for i,counts in enumerate(pair_counts):
        args = (counts[index],)
        result = minimize(objective,start,args=args,jac=True,method="L-BFGS-B",
                          options={"ftol":1.e-12,"gtol":1.e-5,"maxiter":360})
        max_grad = np.max(abs(result.jac))
        if not result.success or max_grad > .001:
            raise RuntimeError(f"Insufficient convergence on replicate {i}: {result.message}, {max_grad}")
        if i == 0:
            start = result.x.copy()
        coef = result.x.reshape(SCALES.shape)*SCALES
        expected = (softmax((z@coef)@BASIS.T,axis=1) @ utilities).reshape(len(CONTEXTS),4,-1)
        signed[i] = expected[:,1:] - expected[:,:1]
        audit.append((i,result.nit,max_grad))
        if i and i%250==0:
            print(f"Fitted {i} paired-experiment resamples",flush=True)
    return signed,ids,audit


def verify_saved():
    """Reconstruct all joint score quantiles, ranks and radii from the saved arrays."""
    import json
    scenarios=pd.read_csv(OUT/"ace_bootstrap_scenarios.csv")
    radii=pd.read_csv(OUT/"ace_bootstrap_radii.csv")
    joint=scenarios[scenarios.resampling=="joint"]
    ranges=radii[radii.resampling=="joint"]
    max_diff=0.
    summaries=0
    with np.load(OUT/"ace_bootstrap_draws.npz") as draws:
        assert np.all(draws["pair_multiplicities"].sum(1)==139)
        assert np.isin(draws["template_blocks"],[0,1,2]).all()
        assert np.allclose(draws["weights"].sum(1),1)
        for i,context in enumerate(draws["contexts"]):
            for k,d in enumerate(draws["distances"]):
                scores=draws["score"][:,i,:,k].astype(float)
                fractions=np.zeros_like(scores)
                for j,row in enumerate(scores):
                    maximum=np.max(row)
                    winners=np.flatnonzero(abs(row-maximum)<=1e-12)
                    fractions[j,winners]=1/len(winners)
                for c,call in enumerate(draws["calls"]):
                    check=joint[(joint.context==context)&(joint.distance==d)&(joint.call==call)]
                    target=np.quantile(scores[:,c],QUANT)
                    difference=np.max(np.abs(check[["score_lo","score_median","score_hi"]].to_numpy()-target))
                    assert np.allclose(check.boot_best_share,fractions[:,c].mean())
                    max_diff=max(max_diff,difference)
                    summaries+=len(check)
            for tau in TAUS:
                raw=draws[f"radius_{int(tau*100)}"][:,i]
                for c,call in enumerate(draws["calls"]):
                    row=ranges[(ranges.context==context)&(ranges.call==call)&(ranges.threshold==tau)].iloc[0]
                    assert np.allclose(np.quantile(raw[:,c],QUANT), row[["radius_lo","radius_median","radius_hi"]].to_numpy(dtype=float))
                    assert np.isclose((raw[:,c]==0).mean(),row.boot_empty)
    assert max_diff<1e-6
    checks=dict(seed=SEED,bootstrap_replicates=B,joined_score_draw_values=int(B*3*3*3),
                joined_radius_draw_values=int(B*3*3*3),checked_score_summary_rows=summaries,
                score_quantile_max_abs_difference=float(max_diff),radius_quantile_match=True)
    (OUT/"ace_bootstrap_checks.json").write_text(json.dumps(checks,indent=2)+"\n")

def run():
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(next((ROOT/"data").glob("Data02*")))
    pairs = pd.crosstab(data.expID,data.Type)
    assert np.array_equal(pairs[["call","control"]],np.ones((139,2)))
    pair_rng,source_rng = [np.random.default_rng(v) for v in np.random.SeedSequence(SEED).spawn(2)]
    # Replicate zero is a reference refit using every original pair and every template exactly once.
    counts = np.vstack((np.ones((1,len(pairs)),dtype=int),
                        pair_rng.multinomial(len(pairs),np.full(len(pairs),1/len(pairs)),size=B)))
    templates = np.concatenate((np.tile(np.arange(3),(1,3,1)),source_rng.integers(0,3,(B,3,3))))
    f,w = acoustic_table(block_summary(raw_data()),templates)
    gains,ids,audit = behavior_table(data,counts)
    assert np.array_equal(ids,pairs.index)
    pd.DataFrame(audit,columns=["replicate","optimizer_iterations","max_abs_gradient"]).to_csv(
        OUT/"ace_bootstrap_optimizer.csv",index=False)
    scenarios=[]
    radii=[]
    sel=np.flatnonzero(np.isin(DISTANCE,REPRESENTATIVE))
    base_score=f[0,None,:,:]*np.maximum(gains[0],0)
    bundle={}
    for label,fi,gi in [("joint",f[1:],gains[1:]),("acoustic_only",f[1:],gains[0:1]),
                        ("behavior_only",f[0:1],gains[1:])]:
        score=fi[:,None,:,:]*np.maximum(gi,0)
        if label=="joint":
            bundle["score"]=np.take(score,sel,axis=-1).astype(np.float32)
        assert score.shape==(B,3,3,len(DISTANCE))
        for tau in TAUS:
            eligible=(fi[:,None,:,:]>=tau)&(score>=.08)
            radius=connected_radius(eligible,DISTANCE)
            baseline=connected_radius((f[0,None,:,:]>=tau)&(base_score>=.08),DISTANCE)
            if label=="joint":
                bundle[f"radius_{int(tau*100)}"]=radius.astype(np.int16)
            for ci,context in enumerate(CONTEXTS):
                for j,call in enumerate(CALLS):
                    rr=radius[:,ci,j]
                    radii.append([label,context,8,call,tau,.08,baseline[ci,j],*np.quantile(rr,QUANT),
                                  (rr==0).mean(),(rr==DISTANCE[-1]).mean()])
                for di in sel:
                    sc=score[:,ci,:,di];ok=eligible[:,ci,:,di]
                    best,ties=best_share(sc)
                    admissible,count=best_share(sc,ok)
                    assert np.allclose(best.sum(1),1) and np.allclose(admissible.sum(1)+(count==0),1)
                    for j,call in enumerate(CALLS):
                        scenarios.append([label,context,8,call,DISTANCE[di],tau,.08,base_score[ci,j,di],
                                          *np.quantile(sc[:,j],QUANT),best[:,j].mean(),(ties>1).mean(),
                                          ok[:,j].mean(),admissible[:,j].mean(),(count==0).mean(),
                                          best[:,j].std(ddof=1)/np.sqrt(B)])
    pd.DataFrame(scenarios,columns=["resampling","context","size","call","distance","threshold","floor",
                 "baseline_score","score_lo","score_median","score_hi","boot_best_share","boot_tied_best",
                 "boot_eligible","boot_best_eligible","boot_none_eligible","best_share_mc_se"]).to_csv(
                 OUT/"ace_bootstrap_scenarios.csv",index=False)
    pd.DataFrame(radii,columns=["resampling","context","size","call","threshold","floor","baseline_m",
                 "radius_lo","radius_median","radius_hi","boot_empty","boot_capped"]).to_csv(
                 OUT/"ace_bootstrap_radii.csv",index=False)
    np.savez_compressed(OUT/"ace_bootstrap_draws.npz",**bundle,contexts=np.array(CONTEXTS),calls=np.array(CALLS),
                        distances=REPRESENTATIVE,template_blocks=templates[1:].astype(np.int8),
                        pair_multiplicities=counts[1:].astype(np.int8),experiment_ids=ids,weights=w[1:])
    verify_saved()
    print(f"Saved {B} two-experiment resamples with {len(scenarios)} score rows.",flush=True)


if __name__=="__main__":
    run()
