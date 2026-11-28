"""Block-bootstrap weights, fitted curves, domains of threshold crossings and Q4 inputs."""
from itertools import combinations_with_replacement
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit, logit
from weights import OUT, CALLS, CHANNELS, DIST, GRID, raw_data, block_summary, objective_weights
from hill_fit import channel_curves, prediction_interval

RULES=["critic","entropy","combined","equal"]
THRESHOLDS=[.5,.6,.7]
QUANT=[.025,.5,.975]


def combine(mu,w):
    """mu has axes draw, call, channel, distance; w is global or drawwise."""
    w=np.broadcast_to(w,(len(mu),3))
    return np.exp(np.einsum("scjd,sj->scd",np.log(mu),w,optimize=True))


def crossing(fidelity,tau):
    """Left-boundary failure encoded 0; right-censored distances encoded 256."""
    ok=fidelity>=tau
    k=ok.sum(axis=-1)
    i=np.clip(k-1,0,len(GRID)-2)
    a=np.take_along_axis(fidelity,i[...,None],axis=-1)[...,0]
    b=np.take_along_axis(fidelity,(i+1)[...,None],axis=-1)[...,0]
    frac=np.divide(a-tau,a-b,out=np.zeros_like(a),where=a!=b)
    return np.where(k==0,0,np.where(k==len(GRID),GRID[-1],GRID[i]+frac))


def block_hill_mean(x,y):
    """Regularized plug-in refit on template means for cluster-bootstrap sensitivity."""
    mask=np.isfinite(y)
    x=x[mask]; y=y[mask]
    def pred(theta,grid):
        upper=expit(theta[0]); lower=upper*expit(theta[1])
        return lower+(upper-lower)/(1+((grid-4)/np.exp(theta[2]))**np.exp(theta[3]))
    center=np.array([1.6,-2.2,np.log(105),np.log(2)])
    scale=np.array([1.15,.95,.7,.63])
    def residual(theta):
        return np.r_[(pred(theta,x)-y)/.10,(theta-center)/scale]
    theta=least_squares(residual,center,bounds=([-5,-7,1,-2.5],[7,3,8,2.5])).x
    return pred(theta,GRID)


def summarize_range(curves,name):
    rows=[]
    for tau in THRESHOLDS:
        r=crossing(curves,tau)
        best=np.isclose(r,r.max(axis=1,keepdims=True),atol=1.e-6)
        for c,call in enumerate(CALLS):
            q=np.quantile(r[:,c],QUANT)
            rows.append((name,call,tau,*q,(r[:,c]==0).mean(),(r[:,c]==256).mean(),
                         np.mean(best[:,c]/best.sum(axis=1))))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    rng=np.random.default_rng(72135)
    raw=raw_data()
    bm=block_summary(raw)
    w=objective_weights(bm)
    nboot=2000
    # Sample separately within call; use identical indices for every channel and distance.
    idx=rng.integers(0,3,(nboot,3,3))
    wb=np.empty((nboot,4,3))
    lookup={}
    for c in range(3):
        for ids in combinations_with_replacement(range(3),3):
            sub=np.take(bm[c],ids,axis=1)
            n=np.isfinite(sub).sum(axis=1)
            avg=np.divide(np.nansum(sub,axis=1),n,out=np.full(n.shape,np.nan),where=n>0)
            lookup[c,ids]=np.stack([block_hill_mean(DIST,y) for y in avg])
    boot_mu=np.empty((nboot,3,3,len(GRID)),np.float32)
    for i,ids in enumerate(idx):
        blocks=np.stack([np.take(bm[c],inds,axis=1) for c,inds in enumerate(ids)])
        wb[i]=objective_weights(blocks)
        for c in range(3):
            boot_mu[i,c]=lookup[c,tuple(sorted(ids[c]))]
    wrows=[]
    for j,rule in enumerate(RULES):
        for m,channel in enumerate(CHANNELS):
            wrows.append((rule,channel,w[j,m],*np.quantile(wb[:,j,m],QUANT)))
    pd.DataFrame(wrows,columns="rule channel weight block_lo block_median block_hi".split()).to_csv(OUT/"weights.csv",index=False)
    with np.load(OUT/"hill_full.npz") as fit:
        p={key:fit[key] for key in fit.files}
    # Deterministic thinning for the interface only. All 4000 retained draws underlie the diagnostics.
    keep=np.arange(0,len(p["slope"]),2)
    p={k:v[keep] for k,v in p.items()}
    mu=channel_curves(p,GRID)
    # Fixed-weight posterior is the primary estimand. Sampled weights encode separate
    # block-design uncertainty. They are not MCMC parameters or coupled to source identity.
    weights_draw=wb[rng.choice(nboot,len(mu),replace=False) if len(mu)<=nboot else rng.integers(nboot,size=len(mu)),2]
    fidelity=combine(mu,w[2])
    interface_tmp=OUT/".propagation_posterior.tmp.npz"
    np.savez_compressed(interface_tmp,distance_m=GRID,calls=CALLS,channels=CHANNELS,
                        mu=mu,weights=w[2],weight_draws=weights_draw.astype("f4"),
                        fidelity=fidelity.astype("f4"),stan_draw=keep)
    interface_tmp.replace(OUT/"propagation_posterior.npz")
    range_rows=[];aucs=[];curve_rows=[]
    for name,weights in [*zip(RULES,w),("combined_weight_uncertainty",weights_draw),
                         *zip(["spectrogram_only","spectrum_only","envelope_only"],np.eye(3))]:
        f=combine(mu,weights)
        range_rows.extend(summarize_range(f,name))
        aa=np.trapezoid(f,GRID,axis=2)
        for c,call in enumerate(CALLS):
            aucs.append((name,call,*np.quantile(aa[:,c],QUANT),np.mean(aa[:,c]==aa.max(axis=1))))
            if name in ("combined","equal"):
                for d,vals in zip(GRID,np.quantile(f[:,c],QUANT,axis=0).T):
                    curve_rows.append((name,call,d,*vals))
    if (OUT/"hill_repeat_sensitivity.npz").is_file():
        with np.load(OUT/"hill_repeat_sensitivity.npz") as fit:
            prep={k:fit[k][::2] for k in fit.files}
        f_repeat=combine(channel_curves(prep,GRID),w[2])
        range_rows.extend(summarize_range(f_repeat,"crossed_repeat_sensitivity"))
    boot_f=combine(boot_mu,wb[:,2])
    range_rows.extend(summarize_range(boot_f,"block_bootstrap_refit"))
    pd.DataFrame(range_rows,columns="rule call threshold low_m median_m high_m prob_no_cross_at_4 prob_beyond_256 prob_farthest_tie_split".split()).to_csv(OUT/"effective_ranges.csv",index=False)
    pd.DataFrame(aucs,columns="rule call auc_lo_m auc_median_m auc_hi_m prob_highest_auc".split()).to_csv(OUT/"auc.csv",index=False)
    pd.DataFrame(curve_rows,columns="rule call distance_m low median high".split()).to_csv(OUT/"decay_curves.csv",index=False)
    prows=[]
    for c,call in enumerate(CALLS):
        for j,channel in enumerate(CHANNELS):
            for par in ["upper_mu","lower_mu","half_m","slope"]:
                samples=p[par][:,3*c+j]
                prows.append((call,channel,par,*np.quantile(samples,QUANT)))
            prows.append((call,channel,"absolute_midpoint_m",*np.quantile(4+p["half_m"][:,3*c+j],QUANT)))
    pd.DataFrame(prows,columns="call channel parameter low median high".split()).to_csv(OUT/"hill_parameters.csv",index=False)
    ppc=[]
    for k,d in enumerate(DIST):
        pred=prediction_interval(p,d,rng)
        for c,j in np.ndindex(3,3):
            actual=raw[c,j,:,:,k].ravel()
            actual=actual[np.isfinite(actual)]
            lo,med,hi=pred[:,c,j]
            ppc.append((CALLS[c],CHANNELS[j],d,len(actual),actual.mean(),mu[:,c,j,int(d-4)].mean(),
                        lo,med,hi,np.mean((actual>=lo)&(actual<=hi))))
    pd.DataFrame(ppc,columns="call channel distance_m n observed_mean latent_mean pred_low pred_median pred_high raw_coverage".split()).to_csv(OUT/"posterior_checks.csv",index=False)
    audits=[]
    for c,j,b,k in np.ndindex(3,3,3,7):
        y=raw[c,j,b,:,k]; finite=y[np.isfinite(y)]
        audits.append((CALLS[c],CHANNELS[j],b+1,DIST[k],len(finite),100-len(finite),
                       finite.min() if len(finite) else np.nan,finite.max() if len(finite) else np.nan,bm[c,j,b,k]))
    pd.DataFrame(audits,columns="call channel assumed_template distance_m n n_missing minimum maximum mean".split()).to_csv(OUT/"block_audit.csv",index=False)


if __name__=="__main__":
    main()
