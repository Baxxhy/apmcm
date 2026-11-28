"""Refit original hierarchical decay.stan using the same seven template-balanced folds."""
import tempfile
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from weights import ROOT,OUT,DIST,raw_data,block_summary
from stan_cache import compiled


def main():
    raw=raw_data()
    obs=np.nanmean(block_summary(raw),axis=2).reshape(9,7)
    model=compiled(ROOT/"decay.stan")
    diagnostics=[]
    for flag,name in enumerate(["Exponential","Weibull"]):
        for held,d in enumerate(DIST):
            tr=np.arange(7)!=held
            dat=dict(N=54,z=logit(obs[:,tr]).ravel(),g=np.repeat(np.arange(1,10),6),
                     x=np.tile(DIST[tr]-4,9),flexible=flag)
            with tempfile.TemporaryDirectory() as tmp:
                fit=model.sample(data=dat,chains=4,parallel_chains=4,seed=7844+held+100*flag,
                                 iter_warmup=1000,iter_sampling=1000,adapt_delta=.97,
                                 max_treedepth=12,output_dir=tmp,show_progress=False,inits=0)
                a,h,s=[fit.stan_variable(k) for k in ["a","half","shape"]]
                mu=np.clip(a[:,:,None]*np.exp(-np.log(2)*((DIST-4)/h[:,:,None])**s[:,:,None]),1e-9,1-1e-9)
                med=mu.mean(axis=0)
                pi=np.empty((3,9))
                rng=np.random.default_rng(5472+held+100*flag)
                for row in range(9):
                    c,j=divmod(row,3)
                    y=raw[c,j][:,:,tr]
                    r=logit(y)-logit(med[row,tr])[None,None,:]
                    counts=np.isfinite(r).sum(axis=1,keepdims=True)
                    mass=np.broadcast_to(np.divide(1,counts,out=np.zeros(counts.shape),where=counts>0),r.shape)
                    ok=np.isfinite(r)
                    err=rng.choice(r[ok],size=len(mu),p=mass[ok]/mass[ok].sum())
                    pi[:,row]=np.quantile(expit(logit(mu[:,row,held])+err),[.025,.5,.975])
                np.savez_compressed(OUT/f"{name}_held_{d}.npz",point=med[:,held].reshape(3,3),
                                    interval=pi.reshape(3,3,3))
                sm=fit.summary();sm=sm.loc[sm.index!="lp__"];mv=fit.method_variables()
                diagnostics.append((name,d,sm.R_hat.max(),sm.ESS_bulk.min(),sm.ESS_tail.min(),
                                    int(mv["divergent__"].sum()),int((mv["treedepth__"]>=12).sum())))
                print(name,d,diagnostics[-1],flush=True)
    pd.DataFrame(diagnostics,columns="model held_distance_m max_rhat min_bulk_ess min_tail_ess divergences depth_hits".split()).to_csv(OUT/"baseline_diagnostics.csv",index=False)


if __name__=="__main__":
    main()
