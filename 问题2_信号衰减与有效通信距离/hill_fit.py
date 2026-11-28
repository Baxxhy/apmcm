"""Four-chain Stan fit. Run directly, then run bootstrap.py and model_compare.py."""
import argparse
import tempfile

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from stan_cache import compiled
from weights import ROOT, OUT, DIST, raw_data, stan_data

VARS = ["upper_mu", "lower_mu", "half_m", "slope", "phi", "z_template", "sd_template", "sd_occasion"]
NODES, QUAD = np.polynomial.hermite.hermgauss(7)


def channel_curves(p, grid, chunk=64):
    """Expected correlation for the three sampled templates with equal weighting.
    The shared occasion effect is integrated out with Gauss-Hermite quadrature.
    """
    grid=np.asarray(grid,dtype=float)
    if np.any(grid < 4):
        raise ValueError("Hill measurements begin at 4 m")
    n=len(p["half_m"])
    ans=np.empty((n,3,3,len(grid)),dtype=np.float32)
    for i in range(0,n,chunk):
        sl=slice(i,min(i+chunk,n))
        h=hill_baseline(p,grid,sl).reshape(-1,3,3,len(grid))
        z=p["z_template"][sl].reshape(-1,3,3)*p["sd_template"][sl,None,None]
        total=np.zeros_like(h)
        for b in range(3):
            u=logit(h)+z[:,:,b,None,None]
            for node,weight in zip(NODES,QUAD):
                total+=weight*expit(u+np.sqrt(2)*node*p["sd_occasion"][sl,None,None,None])
        ans[sl]=total/(3*np.sqrt(np.pi))
    return ans


def hill_baseline(p,d,sl=slice(None)):
    u,l,h,s=[p[k][sl,:,None] for k in VARS[:4]]
    return l+(u-l)/(1+((np.asarray(d)[None,None,:]-4)/h)**s)


def prediction_interval(p, d, rng):
    """Single future recorded correlation: uniform template, fresh occasion, Beta noise."""
    h=hill_baseline(p,[d])[:,:,0].reshape(-1,3,3)
    n=len(h)
    b=rng.integers(0,3,(n,3))
    t=np.take_along_axis(p["z_template"].reshape(n,3,3),b[:,:,None],axis=2)
    eta=logit(h)+p["sd_template"][:,None,None]*t
    eta+=p["sd_occasion"][:,None,None]*rng.normal(size=(n,3,1))
    mu=expit(eta)
    phi=p["phi"][:,None,:]
    rep=rng.beta(mu*phi,(1-mu)*phi)
    return np.quantile(rep,[.025,.5,.975],axis=0)


def fit_all(args):
    OUT.mkdir(exist_ok=True)
    raw=raw_data()
    information=1.
    if args.crossed_sensitivity:
        from repeat_effects import components
        information,table=components(raw)
        table.to_csv(OUT/"repeat_effects.csv",index=False)
        if args.folds != [-1]:
            raise ValueError("Sensitivity applies to the full design. Use --folds -1.")
    model=compiled(ROOT/"hill_beta.stan")
    for held in args.folds:
        name="full" if held==-1 else f"held_{DIST[held]}"
        if args.crossed_sensitivity:
            name="repeat_sensitivity"
        dest=OUT/f"hill_{name}.npz"
        if args.resume and dest.exists() and (OUT/f"diag_{name}.csv").exists():
            continue
        with tempfile.TemporaryDirectory() as tmp:
            fit=model.sample(data=stan_data(raw,held,information),seed=72134+held,
                iter_warmup=args.warmup,iter_sampling=args.samples,chains=4,parallel_chains=4,
                adapt_delta=.995 if args.crossed_sensitivity else .92,max_treedepth=12,inits=0.2,show_progress=False,show_console=False,
                output_dir=tmp,sig_figs=8)
            sm=fit.summary()
            sm=sm.loc[sm.index!="lp__"]
            mv=fit.method_variables()
            diag={"fit":name,"draws":4*args.samples,"max_rhat":sm.R_hat.max(),
                  "min_bulk_ess":sm.ESS_bulk.min(),"min_tail_ess":sm.ESS_tail.min(),
                  "divergences":int(mv["divergent__"].sum()),"depth_hits":int((mv["treedepth__"]>=12).sum())}
            p={v:fit.stan_variable(v) for v in VARS}
            rng=np.random.default_rng(7421+held)
            if held == -1:
                np.savez_compressed(dest,**p)
            else:
                mu=channel_curves(p,[DIST[held]])[:,:,:,0]
                np.savez_compressed(dest,mu=mu,interval=prediction_interval(p,DIST[held],rng))
            pd.DataFrame([diag]).to_csv(OUT/f"diag_{name}.csv",index=False)
            print(diag,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--warmup",type=int,default=1000)
    parser.add_argument("--samples",type=int,default=1000)
    parser.add_argument("--folds",nargs="+",type=int,default=list(range(-1,7)))
    parser.add_argument("--crossed-sensitivity",action="store_true")
    parser.add_argument("--resume",action="store_true")
    fit_all(parser.parse_args())
