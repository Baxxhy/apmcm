"""Equal-arithmetic propagation curves, out-of-distance predictions and uncertainty."""
from itertools import combinations_with_replacement
from math import factorial, prod
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.isotonic import IsotonicRegression

from weibull_folds import DIST, OUT, Q2, data_cube

CALLS = np.array(["flat", "mod", "tv"])
CHANNELS = np.array(["spectrogram", "amplitude_spectrum", "envelope"])
TAUS = [.50,.60,.70]
GRID = np.arange(40,2561)/10
Q4_GRID = np.arange(50,2001)/10


def isotonic(counts, means, distances, grid):
    keep = counts > 0
    model = IsotonicRegression(increasing=False,out_of_bounds="clip")
    model.fit(np.log2(distances[keep]),means[keep],sample_weight=counts[keep])
    return model.predict(np.log2(grid))


def exponential(distances, values, grid):
    def curve(params, x):
        low, high, scale = params
        return low + (high - low)*np.exp(-(x-4)/scale)
    params = least_squares(lambda p: curve(p,distances)-values,
                           x0=[.1, np.clip(values[0],.1,.99),100],
                           bounds=([-1,.1,1],[.5,1,1000])).x
    return curve(params,grid)


def weibull(parameters, call, d):
    """Return one equally weighted curve per posterior draw at a common distance or draw-specific distances."""
    a,half,shape = [p[:,call,:] for p in parameters]
    x = np.maximum(0,np.asarray(d)-4)
    if x.ndim:
        x = x[:,None]
    return (a*np.exp(-np.log(2)*(x/half)**shape)).mean(axis=1)


def threshold_curve(grid, curve, tau):
    passing = np.flatnonzero(curve>=tau)
    if not len(passing):
        return grid[0], "below_min"
    i = passing[-1]
    if i == len(grid)-1:
        return grid[-1], "at_least_max"
    return np.interp(tau,curve[i:i+2][::-1],grid[i:i+2][::-1]), "crossed"


def weibull_ranges(parameters, c, tau):
    """Identify the adjacent 0.1m grid points by binary search and interpolate within their segment."""
    n = len(parameters[0])
    left, right = np.zeros(n,dtype=int),np.full(n,len(GRID)-1,dtype=int)
    below = weibull(parameters,c,GRID[0]) < tau
    above = weibull(parameters,c,GRID[-1]) >= tau
    while np.max(right-left)>1:
        middle = (left+right)//2
        passing = weibull(parameters,c,GRID[middle])>=tau
        left = np.where(passing,middle,left)
        right = np.where(passing,right,middle)
    yl, yr = weibull(parameters,c,GRID[left]), weibull(parameters,c,GRID[right])
    frac = np.divide(yl-tau,yl-yr,out=np.zeros(n),where=yl>yr)
    values = GRID[left]+(GRID[right]-GRID[left])*frac.clip(0,1)
    values[below], values[above] = GRID[0], GRID[-1]
    return values,below,above


def all_curves():
    raw = data_cube()
    blocks = raw.reshape(3,3,3,100,7)
    keys = list(combinations_with_replacement(range(3),3))
    counts = np.array([np.bincount(key,minlength=3) for key in keys])
    weights = np.array([factorial(3)/prod(factorial(n) for n in row)/27 for row in counts])
    central = np.flatnonzero((counts==1).all(1)).item()
    f = np.empty((3,10,len(GRID)))
    csv = np.empty((3,3,len(GRID)))
    for k,key in enumerate(keys):
        chosen = np.take(blocks,key,axis=2).reshape(3,3,300,7)
        number = np.isfinite(chosen).sum(axis=2)
        mean = np.divide(np.nansum(chosen,axis=2),number,
                         out=np.full(number.shape,np.nan),where=number>0)
        assert np.all(number[:,:,[0,-1]]>0)
        for c in range(3):
            channels = np.stack([isotonic(number[c,j],mean[c,j],DIST,GRID) for j in range(3)])
            f[c,k] = channels.mean(axis=0)
            if k==central:
                csv[c]=channels
    with np.load(Q2/"weibull.npz") as archived:
        params = [archived[name].reshape(-1,3,3) for name in ("a","h","s")]
        assert np.allclose(archived["mu"].reshape(-1,3,3,7),
                           params[0][...,None]*np.exp(-np.log(2)*((DIST-4)/params[1][...,None])**params[2][...,None]))
    q4_slice = (GRID>=5)&(GRID<=200)
    assert np.array_equal(GRID[q4_slice],Q4_GRID)
    np.savez_compressed(OUT/"q2_fusion_inputs.npz",distance_m=Q4_GRID,calls=CALLS,channels=CHANNELS,
                        iso_fidelity=f[:,:,q4_slice],block_counts=counts,block_probability=weights,
                        central_block_index=central,channel_weights=np.full(3,1/3),
                        weibull_a=params[0],weibull_half=params[1],weibull_shape=params[2],
                        weibull_draw_id=np.arange(len(params[0])),
                        weibull_chain=1+np.arange(len(params[0]))//1100,
                        weibull_iteration=1+np.arange(len(params[0]))%1100)
    np.savez_compressed(OUT/"q2_isotonic_full.npz",distance_m=GRID,channel=csv,fidelity=f)
    return raw,f,weights,counts,central,params


def summarize_ranges(raw,f,weights,counts,central,params):
    rows,points = [],[]
    for c,call in enumerate(CALLS):
        exp_fit = np.mean([exponential(DIST, np.nanmean(raw[c,j],axis=0),GRID) for j in range(3)],axis=0)
        for tau in TAUS:
            v = [threshold_curve(GRID,curve,tau) for curve in f[c]]
            values = np.array([x for x,status in v])
            status = np.array([s for x,s in v])
            order = np.argsort(values)
            low,high = values[order][np.searchsorted(np.cumsum(weights[order]),[.025,.975])]
            rows.append(["isotonic",call,tau,values[central],low,high,"assumed_block_sensitivity",
                         weights[status=="below_min"].sum(),weights[status=="at_least_max"].sum()])
            for k in range(len(weights)):
                points.append([call,tau,k,*counts[k],weights[k],values[k],status[k]])
            post,below,above=weibull_ranges(params,c,tau)
            low,med,high=np.quantile(post,[.025,.5,.975])
            rows.append(["weibull",call,tau,med,low,high,"conditional_posterior",
                         below.mean(),above.mean()])
            est,bound=threshold_curve(GRID,exp_fit,tau)
            rows.append(["exponential",call,tau,est,np.nan,np.nan,"point_only",
                         float(bound=="below_min"),float(bound=="at_least_max")])
    pd.DataFrame(rows, columns=["model","call","threshold","range_m","lower_m","upper_m","uncertainty",
                                "below_domain","above_domain"]).to_csv(OUT/"q2_ranges.csv",index=False)
    pd.DataFrame(points,columns=["call","threshold","block_id","n1","n2","n3","mass","range_m","status"]).to_csv(
        OUT/"q2_block_crossings.csv",index=False)


def score_folds(raw):
    cells = np.nanmean(raw,axis=2)
    counts = np.isfinite(raw).sum(axis=2)
    with np.load(OUT/"q2_weibull_held_draws.npz") as draws:
        assert np.array_equal(draws["distances"],DIST) and np.allclose(draws["raw_means"],cells)
        params = [draws[k] for k in ("a","half","shape")]
    rows = []
    for fold,d in enumerate(DIST):
        train = DIST != d
        observed = cells[:,:,fold]
        a,h,s=[p[fold] for p in params]
        posterior = (a*np.exp(-np.log(2)*((d-4)/h)**s)).mean(axis=0)
        names = ["isotonic","weibull","exponential"]
        for c,call in enumerate(CALLS):
            means = cells[c][:,train]
            size = counts[c][:,train]
            predictions = [
                [isotonic(size[j],means[j],DIST[train],[d])[0] for j in range(3)],
                posterior[c],
                [exponential(DIST[train],means[j],np.array([d]))[0] for j in range(3)]]
            for name, pred in zip(names,predictions):
                levels = [*CHANNELS,"equal_arithmetic"]
                for chan,o,y in zip(levels,np.r_[observed[c],observed[c].mean()],np.r_[pred,np.mean(pred)]):
                    rows.append((name,int(d),call,chan,o,y," ".join(map(str,DIST[train]))))
    table = pd.DataFrame(rows,columns=["model","held_distance_m","call","channel","observed","predicted","train_distances_m"])
    table.to_csv(OUT/"q2_oof_predictions.csv",index=False)
    scores=[]
    for model,t in table.groupby("model",sort=False):
        for target,sub in [("channel",t[t.channel!="equal_arithmetic"]),("equal_arithmetic",t[t.channel=="equal_arithmetic"])]:
            endpoint = sub.held_distance_m.isin([4,256])
            for scope,sel in [("all",sub),("interior",sub[~endpoint]),("endpoints",sub[endpoint])]:
                err=sel.predicted-sel.observed
                scores.append([model,target,scope,len(sel),np.abs(err).mean(),np.sqrt(np.mean(err**2))])
    pd.DataFrame(scores,columns=["model","target","scope","n","mae","rmse"]).to_csv(OUT/"q2_cv_metrics.csv",index=False)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves-only",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    data = all_curves()
    summarize_ranges(*data)
    if not args.curves_only:
        score_folds(data[0])
