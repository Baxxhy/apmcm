"""Independent Euclidean-distance, likelihood-parameter and decision-grid reconstruction."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression, least_squares
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "final_report/fusion_release/results"
DISTANCES = np.array([4,8,16,32,64,128,256])
CALLS = ["flat","mod","tv"]
CHANNELS = ["spectrogram","amplitude_spectrum","envelope"]


def q1():
    path = next((ROOT/"data").glob("Data01_*.csv"))
    meta=json.loads((OUT/"q1_permutation_manifest.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta["source_csv_sha256"]
    data=pd.read_csv(path)
    ordered=["Duration","F01","Fpeak","Q25","Q50","Q75"]
    assert meta["raw_features"]==ordered and meta["n_permutations"]==4999 and meta["seed"]==20261128
    x=data[ordered].to_numpy()
    x=(x-x.mean(0))/x.std(0)
    g=np.array([CALLS.index(c) for c in data.CallType])
    dates=data.Date.to_numpy()
    draws=np.load(OUT/"q1_restricted_labels.npz")["raw6_primary"]
    assert draws.shape==(5000,108) and np.array_equal(draws[0],g)
    rng=np.random.default_rng(20261128)
    days=np.unique(dates)
    rng.multinomial(len(days),np.full(len(days),1/len(days)),size=2000)
    rebuilt=np.tile(g,(4999,1))
    for day in days:
        mask=dates==day
        rebuilt[:,mask]=rng.permuted(rebuilt[:,mask],axis=1)
    assert np.array_equal(rebuilt,draws[1:]) and np.all([np.array_equal(np.sort(draws[:,dates==d],axis=1),
               np.broadcast_to(np.sort(g[dates==d]),draws[:,dates==d].shape)) for d in days])
    assert hashlib.sha256(draws.tobytes()).hexdigest()==meta["permutation_label_sha256"]
    d2=cdist(x,x,"sqeuclidean")
    n=len(x)
    total=d2.sum()/(2*n)
    sizes=np.bincount(g)
    groups=[(draws==k).astype(float) for k in range(3)]
    within=sum(((m @ d2)*m).sum(1)/(2*nk) for nk,m in zip(sizes,groups))
    pseudo_f=((total-within)/2)/(within/(n-3))
    centers=np.array([x[g==k].mean(0) for k in range(3)])
    r=np.linalg.norm(x-centers[g],axis=1)*np.sqrt(sizes[g]/(sizes[g]-1))
    between=sum(nk*((m@r)/nk-r.mean())**2 for nk,m in zip(sizes,groups))
    fdisp=(between/2)/(((r-r.mean())@(r-r.mean())-between)/(n-3))
    table=pd.read_csv(OUT/"q1_permutation_tests.csv").query('version=="raw6_primary"').set_index("test")
    for name,v in [("PERMANOVA",pseudo_f),("PERMDISP",fdisp)]:
        row=table.loc[name]
        assert np.isclose(row.F,v[0],rtol=1e-10) and np.isclose(row.p,(1+(v[1:]>=v[0]-1e-10).sum())/len(v))
        assert row.n_permutations==4999 and row.seed==meta["seed"] and row.features.split()==ordered
    assert np.isclose(table.loc["PERMANOVA","R_squared"],1-within[0]/total)
    return {"dates":len(days),"samples":n,"permutations":len(draws)-1,"within_date_labels_exact":True,
            "paired_tests_recomputed":2}


def exponential_prediction(x,y,d):
    def curve(p,distance):
        return p[0]+(p[1]-p[0])*np.exp(-(distance-4)/p[2])
    result=least_squares(lambda p: curve(p,x)-y,[.1,np.clip(y[0],.1,.99),100.],
                         bounds=([-1,.1,1],[.5,1,1000]))
    return curve(result.x,d)


def ref_iso(x,y,weight,grid):
    valid=weight>0
    monotone=isotonic_regression(y[valid],weights=weight[valid],increasing=False).x
    return np.interp(np.log(grid),np.log(x[valid]),monotone)


def weibull_roots(posterior,tau):
    a,h,s=posterior
    lo=np.full(len(a),4.)
    hi=np.full(len(a),256.)
    for _ in range(37):
        m=(lo+hi)/2
        f=(a*2**(-((m[:,None]-4)/h)**s)).mean(1)
        passing=f>=tau
        lo=np.where(passing,m,lo)
        hi=np.where(passing,hi,m)
    return (lo+hi)/2


def q2():
    from itertools import product
    dist=DISTANCES
    grid=np.arange(40,2561)/10
    blocks=np.array([[pd.read_csv(next((ROOT/"data").glob(f"Data{3+c+3*j:02d}*"))).to_numpy()
                      for j in range(3)] for c in range(3)]).reshape(3,3,3,100,7)
    means=np.nanmean(blocks,axis=(2,3))
    n=np.isfinite(blocks).sum(axis=(2,3))
    oof=pd.read_csv(OUT/"q2_oof_predictions.csv").set_index(["model","call","channel","held_distance_m"])
    wd=np.load(OUT/"q2_weibull_held_draws.npz")
    assert np.array_equal(wd["distances"],dist) and np.allclose(wd["raw_means"],means)
    diagnostics=pd.read_csv(OUT/"q2_fold_diagnostics.csv").set_index("held_distance_m")
    score_diff=[]
    for k,d in enumerate(dist):
        keep=dist!=d
        training=set(dist[keep])
        seen=diagnostics.loc[d]
        assert set(map(int,seen.train_distance_m.split()))==training and seen.divergences==0 and seen.max_rhat<1.01
        for c,call in enumerate(CALLS):
            truth=np.r_[means[c,:,k],means[c,:,k].mean()]
            p={}
            p["isotonic"]=[ref_iso(dist[keep],means[c,j,keep],n[c,j,keep],d) for j in range(3)]
            p["exponential"]=[exponential_prediction(dist[keep],means[c,j,keep],d) for j in range(3)]
            a,h,s=[wd[v][k,:,c] for v in ("a","half","shape")]
            p["weibull"]=(a*np.exp2(-((d-4)/h)**s)).mean(0)
            for name,raw in p.items():
                pred=np.r_[raw,np.mean(raw)]
                for j,channel in enumerate([*CHANNELS,"equal_arithmetic"]):
                    row=oof.loc[(name,call,channel,d)]
                    assert set(map(int,row.train_distances_m.split()))==training and np.isclose(row.observed,truth[j],atol=1e-10)
                    score_diff.append(abs(pred[j]-row.predicted))
    assert len(oof)==252 and max(score_diff)<1e-8
    metrics=pd.read_csv(OUT/"q2_cv_metrics.csv")
    oof=oof.reset_index()
    for row in metrics.itertuples():
        use=(oof.model==row.model)&((oof.channel=="equal_arithmetic")== (row.target=="equal_arithmetic"))
        endpoint=oof.held_distance_m.isin([4,256])
        if row.scope!="all":
            use &= (endpoint==(row.scope=="endpoints"))
        r=(oof.predicted-oof.observed)[use]
        assert len(r)==row.n and np.allclose([np.abs(r).mean(),np.sqrt((r**2).mean())],[row.mae,row.rmse])
    interface=np.load(OUT/"q2_fusion_inputs.npz")
    with np.load(ROOT/"问题2_信号衰减与有效通信距离/weibull.npz") as original:
        for member,key in [("a","a"),("h","half"),("s","shape")]:
            np.testing.assert_array_equal(original[member].reshape(-1,3,3),interface["weibull_"+key])
    assert np.array_equal(interface["distance_m"],np.arange(50,2001)/10)
    assert np.array_equal(interface["calls"],CALLS) and np.array_equal(interface["channels"],CHANNELS)
    assert np.allclose(interface["channel_weights"],np.full(3,1/3))
    full=np.load(OUT/"q2_isotonic_full.npz")
    support=pd.read_csv(OUT/"q2_block_crossings.csv").set_index(["call","threshold","block_id"])
    ranges=pd.read_csv(OUT/"q2_ranges.csv").set_index(["call","threshold","model"])
    multiplicities=Counter(tuple(np.bincount(seq,minlength=3)) for seq in product(range(3),repeat=3))
    assert len(multiplicities)==10
    err=[]
    exact_grid_errors=[]
    for c,call in enumerate(CALLS):
        for k,count in enumerate(interface["block_counts"]):
            assert np.isclose(interface["block_probability"][k],multiplicities[tuple(count)]/27)
            selection=np.repeat(np.arange(3),count)
            raw=np.take(blocks[c],selection,axis=1).reshape(3,300,7)
            good=np.isfinite(raw).sum(1)
            avg=np.divide(np.nansum(raw,axis=1),good,out=np.full(good.shape,np.nan),where=good>0)
            channel=np.array([ref_iso(dist,m,weight,grid) for m,weight in zip(avg,good)])
            curve=channel.mean(0)
            assert np.allclose(interface["iso_fidelity"][c,k],curve[(grid>=5)&(grid<=200)]) and np.allclose(full["fidelity"][c,k],curve)
            for tau in [.5,.6,.7]:
                row=support.loc[(call,tau,k)]
                computed=np.interp(tau,curve[::-1],grid[::-1])
                err.append(abs(row.range_m-computed))
                if k==int(interface["central_block_index"]):
                    assert np.isclose(computed,ranges.loc[(call,tau,"isotonic"),"range_m"])
        for tau in [.5,.6,.7]:
            ref=support.loc[(call,tau),"range_m"]
            observed=ranges.loc[(call,tau,"isotonic")]
            assert np.allclose([ref.min(),ref.max()],[observed.lower_m,observed.upper_m]) and observed.uncertainty=="assumed_block_sensitivity"
            draws=[interface["weibull_"+key][:,c,:] for key in ["a","half","shape"]]
            roots=weibull_roots(draws,tau)
            wb=ranges.loc[(call,tau,"weibull")]
            exact_grid_errors.extend(np.abs(np.quantile(roots,[.025,.5,.975])-[wb.lower_m,wb.range_m,wb.upper_m]))
            ee=np.mean([exponential_prediction(dist,y,grid) for y in means[c]],axis=0)
            assert np.isclose(np.interp(tau,ee[::-1],grid[::-1]),ranges.loc[(call,tau,"exponential"),"range_m"])
    assert max(err)<1e-8 and max(exact_grid_errors)<.001
    return {"held_distances":len(dist),"fold_predictions":len(oof),"metrics_recomputed":len(metrics),
            "assumed_block_crossings":len(err),"max_fold_prediction_error":float(max(score_diff)),
            "max_isotonic_crossing_error_m":float(max(err)),
            "max_exact_vs_grid_weibull_quantile_error_m":float(max(exact_grid_errors)),
            "range_rows":len(ranges),"q4_grid_cells":len(interface["distance_m"])}


def run():
    return {"Q1":q1(),"Q2":q2()}


if __name__=="__main__":
    import warnings
    warnings.filterwarnings("ignore",category=pd.errors.PerformanceWarning)
    record=run()
    (OUT/"q12_verification.json").write_text(json.dumps(record,indent=2),encoding="utf8")
    print(json.dumps(record,indent=2))
