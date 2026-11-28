# The original no-argument analysis remains available for reproducibility.
import sys

if __name__ == "__main__" and sys.argv[1:] == ["--upgrade"]:
    from pathlib import Path
    import subprocess
    root_path = Path(__file__).resolve().parent
    steps = [
        ("hill_fit.py",),
        ("hill_fit.py", "--folds", "-1", "--crossed-sensitivity"),
        ("legacy_compare.py",),
        ("bootstrap.py",),
        ("model_compare.py",),
        ("upgrade_report.py",),
        ("verify_upgrade.py",),
    ]
    for step in steps:
        subprocess.run([sys.executable, *step], cwd=root_path, check=True)
    raise SystemExit(0)

from features import *
from scipy.special import expit,logit
from scipy.stats import norm
from cmdstanpy import CmdStanModel
import arviz as az
import tempfile
from itertools import product
import warnings
model=CmdStanModel(stan_file=str(root/'decay.stan'))
dist=np.array([4,8,16,32,64,128,256])
obs=np.stack([wide.loc[c].values.T for c in types]).reshape(9,7)
rng=np.random.default_rng(114)
diagnostics=[]; validation=[]; comparison=[]
for flag,name in enumerate(['exponential','weibull']):
    for held in [-1,*range(7)]:
        mask=np.arange(7)!=held
        z=logit(obs[:,mask]).flatten()
        dat=dict(N=len(z),z=z,g=np.repeat(np.arange(1,10),mask.sum()),x=np.tile(dist[mask]-4,9),flexible=flag)
        with tempfile.TemporaryDirectory() as tmp:
            fit=model.sample(data=dat,chains=4,parallel_chains=4,seed=114+held+1,inits=0,iter_warmup=800,iter_sampling=1100,adapt_delta=.97,max_treedepth=12,show_progress=False,output_dir=tmp)
            summ=fit.summary()
            diagnostics.append([name,held,summ.R_hat.max(),summ.ESS_bulk.min(),summ.ESS_tail.min(),fit.method_variables()['divergent__'].sum(),(fit.method_variables()['treedepth__']>=12).sum()])
            a,h,s,n=[fit.stan_variable(k) for k in ['a','half','shape','noise']]
            mu=a[:,:,None]*np.exp(-np.log(2)*((dist-4)/h[:,:,None])**s[:,:,None])
            mu=mu.clip(1e-12,1-1e-12)
            rep=expit(logit(mu)+rng.normal(size=mu.shape)*np.tile(n,(1,3))[:,:,None])
            if held<0:
                np.savez_compressed(root/(name+'.npz'),a=a,h=h,s=s,mu=mu,rep=rep)
                ll=norm.logpdf(logit(obs),logit(mu),np.tile(n,(1,3))[:,:,None]).sum(axis=1)
                # cmdstanpy stan_variable stacks the draws of each chain contiguously.
                idata=az.from_dict(posterior={'scale':h.reshape(4,-1,9)},log_likelihood={'distance':ll.reshape(4,-1,7)})
                wa=az.waic(idata)
                comparison.append([name,wa.elpd_waic,wa.se,wa.p_waic,wa.warning])
            else:
                q=np.quantile(rep[:,:,held],[.025,.5,.975],axis=0)
                for j in range(9):
                    validation.append([name,dist[held],types[j//3],dims[j%3],obs[j,held],*q[:,j]])
pd.DataFrame(diagnostics,columns='model held_index Rhat ESSbulk ESStail divergences depth_hits'.split()).to_csv(root/'diagnostics.csv',index=False)
pd.DataFrame(validation,columns='model distance call dimension observed lo median hi'.split()).to_csv(root/'held_distance.csv',index=False)
pd.DataFrame(comparison,columns='model elpd_waic se p_waic warning'.split()).to_csv(root/'waic.csv',index=False)
