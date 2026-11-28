"""Entire distances are withheld. A held fold contains no measurements from that range."""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.special import expit,logit
from sklearn.isotonic import IsotonicRegression
from weights import ROOT, OUT, CALLS, CHANNELS, DIST, raw_data, block_summary, objective_weights


def link(y):
    return logit(np.clip(y,1e-5,1-1e-5))


def spline_curve(d,y,g):
    """Gaussian additive model on logit correlation and log2 distance.
    A second-difference roughness penalty is selected by training-only GCV.
    The cubic natural spline is continued linearly at boundary knots on the link scale.
    """
    x=np.log2(d); z=link(y); eye=np.eye(len(d))
    # Divided differences account for the two-step gap at an omitted distance.
    differences=np.diff(eye,axis=0)/np.diff(x)[:,None]
    diff=np.diff(differences,axis=0)/np.sqrt((x[2:]-x[:-2])[:,None]/2)
    fits=[]
    for lam in np.geomspace(.01,100,25):
        smooth=np.linalg.solve(eye+lam*diff.T@diff,eye)
        fitted=smooth@z
        score=np.mean((z-fitted)**2)/(1-smooth.trace()/len(z))**2
        fits.append((score,fitted))
    fitted=min(fits,key=lambda pair:pair[0])[1]
    spline=CubicSpline(x,fitted,bc_type="natural")
    xg=np.log2(g); inside=np.clip(xg,x[0],x[-1])
    return expit(spline(inside)+(xg-inside)*spline(inside,1))


def run_curve(name,d,y,g):
    if name=="GAM":
        return spline_curve(d,y,g)
    if name=="Isotonic":
        return IsotonicRegression(increasing=False,out_of_bounds="clip").fit(np.log2(d),y).predict(np.log2(g))
    raise ValueError(f"Unknown nonparametric model {name}")


def main():
    raw=raw_data(); bm=block_summary(raw)
    obs=np.nanmean(bm,axis=2)
    all_rows=[]; fused=[]
    for hold,d in enumerate(DIST):
        train=np.arange(len(DIST))!=hold
        # Fit weights without the held range for comparing fused fidelity scores.
        w=objective_weights(bm[:,:,:,train])[2]
        with np.load(OUT/f"hill_held_{d}.npz") as fold:
            hill_mu=fold["mu"].mean(axis=0)
            hill_pi=fold["interval"]
        for model in ["Hill-Beta","Weibull","Exponential","GAM","Isotonic"]:
            pm=np.empty((3,3))
            for c,j in np.ndindex(3,3):
                if model=="Hill-Beta":
                    pm[c,j]=hill_mu[c,j]
                    lo,_,hi=hill_pi[:,c,j]
                elif model in ("Weibull","Exponential"):
                    with np.load(OUT/f"{model}_held_{d}.npz") as saved:
                        pm[c,j]=saved["point"][c,j]
                        lo,_,hi=saved["interval"][:,c,j]
                else:
                    pred=run_curve(model,DIST[train],obs[c,j,train],DIST)
                    pm[c,j]=pred[hold]
                    # Training residual quantiles: average complete template-distance cell
                    # distributions with equal mass, regardless of the number of usable pairs.
                    y=raw[c,j][:,:,train]
                    r=link(y)-link(pred[train])[None,None,:]
                    n=np.isfinite(r).sum(axis=1,keepdims=True)
                    mass=np.broadcast_to(np.divide(1,n,out=np.zeros(n.shape),where=n>0),r.shape)
                    ok=np.isfinite(r)
                    bounds=np.quantile(r[ok],[.025,.975],method="inverted_cdf",weights=mass[ok])
                    lo,hi=expit(link(pm[c,j])+bounds)
                y=raw[c,j,:,:,hold]
                finite=np.isfinite(y)
                block_cov=np.divide(((y>=lo)&(y<=hi)).sum(axis=1),finite.sum(axis=1),
                                    out=np.full(3,np.nan),where=finite.sum(axis=1)>0)
                all_rows.append((model,int(d),CALLS[c],CHANNELS[j],obs[c,j,hold],pm[c,j],lo,hi,np.nanmean(block_cov)))
            for c in range(3):
                fobs=np.exp(w@np.log(obs[c,:,hold]))
                fpred=np.exp(w@np.log(pm[c]))
                fused.append((model,d,CALLS[c],*w,fobs,fpred))
    results=pd.DataFrame(all_rows,columns="model distance_m call channel observed predicted pred_low pred_high raw_coverage".split())
    results["error"]=results.predicted-results.observed
    results.to_csv(OUT/"held_distance_predictions.csv",index=False)
    f=pd.DataFrame(fused,columns="model distance_m call w_spec w_amp w_env observed predicted".split())
    f.to_csv(OUT/"held_distance_fidelity.csv",index=False)
    scores=[]
    for model,g in results.groupby("model"):
        fg=f[f.model==model]
        pi_width=(g.pred_high-g.pred_low).mean()
        scores.append((model,len(g),np.sqrt(np.mean(g.error**2)),g.error.abs().mean(),
                g.raw_coverage.mean(),pi_width,np.sqrt(np.mean((fg.predicted-fg.observed)**2))))
    pd.DataFrame(scores,columns="model cells cell_mean_rmse cell_mean_mae single_record_95_coverage mean_PI_width fused_rmse".split()).sort_values("cell_mean_rmse").to_csv(OUT/"model_comparison.csv",index=False)
    pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("diag_*.csv"))]).to_csv(OUT/"stan_diagnostics.csv",index=False)


if __name__=="__main__":
    main()
