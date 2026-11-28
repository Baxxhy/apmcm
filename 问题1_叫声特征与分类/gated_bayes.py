"""Four-chain date-hierarchical gated logistic model and held-date prediction."""
from pathlib import Path
import shutil
import tempfile
import logging

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel
from numpy.polynomial.hermite import hermgauss
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from call_features import ROOT, OUT, FEATURES, CLASSES, GATES, SEED, design, datesplits, combine, predictions

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


def compile_model():
    # Keep platform-specific binaries and many chains out of the data package.
    cache = Path(tempfile.gettempdir()) / "apmcm-q1-stan"
    cache.mkdir(exist_ok=True)
    src, dst = ROOT / "gated_calls.stan", cache / "gated_calls.stan"
    if not dst.exists() or dst.read_bytes() != src.read_bytes():
        shutil.copyfile(src, dst)
    return CmdStanModel(stan_file=str(dst))


def unseen_probabilities(z, alpha, beta, sigma, nodes=18):
    """Integrate each independent new-date intercept conditional on each draw."""
    eta = np.einsum("np,spk->snk", z, beta) + alpha[:, None, :]
    points, weights = hermgauss(nodes)
    gate = sum(w * expit(eta + np.sqrt(2) * v * sigma[:, None, :])
               for v, w in zip(points, weights)) / np.sqrt(np.pi)
    return combine(gate[:, :, 0], gate[:, :, 1])


def run():
    calls, x, y = design()
    model = compile_model()
    diags, held, intervals, coefficients = [], [], [], []
    for fold, (date, train, test) in enumerate([("full", np.arange(len(y)), np.arange(len(y))),
                                               *datesplits(calls)]):
        scale = StandardScaler().fit(x[train])
        y_train = y[train]
        day, day_names = pd.factorize(calls.Date.iloc[train], sort=True)
        single = np.flatnonzero(y_train != 2)
        stan_data = dict(N=len(train), P=len(FEATURES), D=len(day_names), X=scale.transform(x[train]),
                         tv=(y_train == 2).astype(int), M=len(single), mono_id=single + 1,
                         modulated=(y_train[single] == 1).astype(int), day=day + 1)
        with tempfile.TemporaryDirectory() as tmp:
            for retained in [1000, 2000, 4000]:
                fit = model.sample(data=stan_data, chains=4, parallel_chains=4, iter_warmup=1000,
                                   iter_sampling=retained, adapt_delta=0.96, seed=SEED+fold, output_dir=tmp,
                                   show_progress=False, refresh=1000, sig_figs=10)
                summary = fit.summary(sig_figs=6)
                pars = summary.drop(index="lp__", errors="ignore")
                sampler = fit.method_variables()
                max_rhat = pars.R_hat.max()
                divs = int(sampler["divergent__"].sum())
                depth = int((sampler["treedepth__"] >= 10).sum())
                if (max_rhat <= 1.01 and not divs and not depth and
                        min(pars.ESS_bulk.min(), pars.ESS_tail.min()) >= 400):
                    break
            diags.append(dict(date=date, iterations_per_chain=retained, chains=4,
                              max_Rhat=max_rhat, min_bulk_ESS=pars.ESS_bulk.min(),
                              min_tail_ESS=pars.ESS_tail.min(), divergences=divs, max_depth_hits=depth))
            alpha, beta, sigma = [fit.stan_variable(k) for k in ["intercept","beta","sigma_day"]]
            if date == "full":
                summary.to_csv(OUT / "bayes_full_summary.csv")
                day_effect = fit.stan_variable("day_effect")
                np.savez_compressed(OUT / "gate_posterior.npz", intercept=alpha, beta=beta,
                                    sigma_day=sigma, day_effect=day_effect, day_names=np.asarray(day_names,dtype=str),
                                    scaler_mean=scale.mean_, scaler_scale=scale.scale_,
                                    features=np.array(FEATURES), classes=np.array(CLASSES), gates=np.array(GATES),
                                    chains=np.repeat(np.arange(1,5),retained))
                for gate,k in enumerate(GATES):
                    for name,v in [("intercept",alpha[:,gate]),("sigma_day",sigma[:,gate]),
                                   *[(f,beta[:,j,gate]) for j,f in enumerate(FEATURES)]]:
                        coefficients.append([k,name,np.mean(v),*np.quantile(v,[.025,.5,.975]),np.mean(v>0)])
                logits = np.einsum("np,spk->snk",stan_data["X"],beta)+alpha[:,None,:]+day_effect[:,day,:]
                gp = expit(logits)
                p = combine(gp[:,:,0],gp[:,:,1])
                rng = np.random.default_rng(SEED)
                simulated = (rng.random(p.shape[:2])[:,:,None]>np.cumsum(p,axis=-1)).sum(axis=-1)
                checks = []
                for name,ix in [("all",np.ones(len(y),bool)),
                                *[(d,calls.Date.to_numpy()==d) for d in day_names]]:
                    for c,lab in enumerate(CLASSES):
                        n = (simulated[:,ix] == c).sum(1)
                        checks.append([name,lab,int((y[ix]==c).sum()),n.mean(),*np.quantile(n,[.025,.975])])
                pd.DataFrame(checks,columns=["date","class","observed","mean_rep","lo95","hi95"]).to_csv(OUT/"bayes_ppc.csv",index=False)
            else:
                p = unseen_probabilities(scale.transform(x[test]),alpha,beta,sigma)
                held.append(predictions("Bayes gates",date,test,y,p.mean(0)))
                for i,row in enumerate(test):
                    for j,k in enumerate(CLASSES):
                        intervals.append([row,date,k,*np.quantile(p[:,i,j],[.025,.5,.975])])
            print(date, diags[-1],flush=True)
    pd.DataFrame(diags).to_csv(OUT/"bayes_diagnostics.csv",index=False)
    pd.DataFrame(coefficients,columns=["gate","parameter","mean","lo95","median","hi95","prob_positive"]).to_csv(OUT/"gate_coefficients.csv",index=False)
    pd.DataFrame(intervals,columns=["row_id","date","class","lo95","median","hi95"]).to_csv(OUT/"bayes_oof_intervals.csv",index=False)
    pd.concat(held).to_csv(OUT/"bayes_oof.csv",index=False)


if __name__ == "__main__":
    run()
