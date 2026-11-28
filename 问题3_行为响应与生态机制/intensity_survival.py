"""Two-part intensities and mixture-cure survival summaries for a 60-second trial."""
import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from scipy.special import expit, gammainc, gammaln
from scipy.stats import nbinom, poisson

from behavior_results import interval, posterior, random_sd, representative, subset, table
from ising_predict import BEHAVIORS, CALLS, FEATURES, RESULTS, ROOT, design

MEASURES = ["HeadsUpDuration","VocalNcalls","ApproachDuration"]


def survival_pars(draws,frame):
    X=design(frame)
    pi=expit(np.einsum("np,spj->snj",X,draws["inc_beta"],optimize=True))
    lam=np.exp(np.einsum("np,spj->snj",X,draws["time_beta"],optimize=True))
    k=draws["shape"][:,None,:]
    return pi,lam,k


def survival_summary(pi,lam,k):
    h=(60/lam)**k
    F=-np.expm1(-h)
    median=lam*(-np.log1p(-.5*F))**(1/k)
    # Integral of susceptible survival on [0,60], plus the nonsusceptible mass.
    rmst=60*(1-pi)+pi*lam*np.exp(gammaln(1+1/k))*gammainc(1/k,h)
    return pi*F,median,rmst


def hurdle_pars(draws,frame,j):
    X=design(frame)
    gate=draws["gate"][:,:,j] @ X.T
    positive=draws["positive"][:,:,j] @ X.T
    if j==1:
        pre=np.log1p(frame.VocalNcallsBefore.to_numpy())
        gate+=draws["pre"][:,0,None]*pre; positive+=draws["pre"][:,1,None]*pre
    sd0=random_sd(draws["group_sd"][:,0],draws["track_sd"][:,0],frame)
    sd1=random_sd(draws["group_sd"][:,1],draws["track_sd"][:,1],frame)
    return gate,positive,sd0,sd1,np.exp(draws["log_phi"][:,j,None])


def hurdle_predict(draws,frame,j,use_poisson=False,observed=None):
    gate,positive,sd0,sd1,phi=hurdle_pars(draws,frame,j)
    p=np.zeros_like(gate); avg=np.zeros_like(gate)
    prob=np.zeros_like(gate) if observed is not None else None
    pts,weights=hermgauss(9)
    for pt,wt in zip(pts*np.sqrt(2),weights/np.sqrt(np.pi)):
        p+=wt*expit(gate+pt*sd0)
        mu=np.exp(positive+pt*sd1)
        if use_poisson and j==1:
            positive_mass=-np.expm1(-mu)
            m=mu/positive_mass
            if observed is not None: dens=poisson.pmf(observed,mu)/positive_mass
        else:
            success=phi/(phi+mu)
            positive_mass=-np.expm1(phi*np.log(success))
            if j==1: m=mu/positive_mass
            else: m=(mu*nbinom.cdf(58,phi+1,success)+60*nbinom.sf(59,phi,success))/positive_mass
            if observed is not None:
                dens=nbinom.pmf(observed,phi,success)/positive_mass
                if j!=1: dens=np.where(observed==60,nbinom.sf(59,phi,success)/positive_mass,dens)
        avg+=wt*m
        if observed is not None: prob+=wt*dens
    if observed is not None: prob=np.where(observed>0,p*prob,1-p)
    return p,avg,prob


def main():
    raw=pd.read_csv(next((ROOT.parent/"data").glob("Data02*")))
    frame=representative()
    frame["VocalNcallsBefore"]=int(raw.VocalNcallsBefore.median())
    cure=posterior("cure_aft")
    pi,lam,k=survival_pars(cure,frame)
    p60,med,rmst=survival_summary(pi,lam,k)
    latency=[]; strengths=[]; coefficients=[]
    for j,behavior in enumerate(BEHAVIORS):
        for block in ["inc_beta","time_beta"]:
            for k,term in enumerate(FEATURES):
                coefficients.append(["cure_aft",behavior,block,term,*interval(cure[block][:,k,j])])
        coefficients.append(["cure_aft",behavior,"susceptible_time","Weibull_shape",*interval(cure["shape"][:,j])])
    for i,(ctx,size,call,dist,pre) in enumerate(frame.itertuples(index=False,name=None)):
        cell=raw[(raw.CallType==call)&(raw.Context==ctx)&(raw.Distance==dist)]
        for j,behavior in enumerate(BEHAVIORS):
            events=int(cell[behavior+"YesNo"].sum())
            support=("no_trial" if not len(cell) else "no_observed_event" if not events else "observed")
            any_event=raw.loc[raw.CallType.eq(call),behavior+"YesNo"].any()
            median=interval(med[:,i,j]) if any_event else [np.nan]*3
            latency.append([ctx,size,call,dist,behavior,len(cell),events,support,*interval(pi[:,i,j]),
                            *interval(p60[:,i,j]),*median,*interval(rmst[:,i,j])])
    table(latency,"context group_size call distance behavior n events support pi_lo pi_median pi_hi "
          "p60_lo p60_median p60_hi t_given_event_lo t_given_event_median t_given_event_hi rmst_lo rmst_median rmst_hi",
          "cure_latency_scenarios")
    for name in ["hurdle","hurdle_poisson"]:
        full=posterior(name)
        for j,behavior in enumerate(BEHAVIORS):
            if name=="hurdle_poisson" and j!=1: continue
            for pos,block in enumerate(["gate","positive"]):
                for k,term in enumerate(FEATURES):
                    coefficients.append([name,behavior,block,term,*interval(full[block][:,k,j])])
                if j==1:
                    coefficients.append([name,behavior,block,"log1p_preplay_calls",*interval(full["pre"][:,pos])])
        h=subset(full,8)
        for j,behavior in enumerate(BEHAVIORS):
            if name=="hurdle_poisson" and j!=1: continue
            p,mean,_=hurdle_predict(h,frame,j,name=="hurdle_poisson")
            for i,r in enumerate(frame.itertuples(index=False,name=None)):
                support=raw.loc[raw.CallType.eq(r[2]),behavior+"YesNo"].any()
                strengths.append([*r,name,MEASURES[j],"calls" if j==1 else "seconds",*interval(p[:,i]),
                                 *(interval(mean[:,i]) if support else [np.nan]*3),*interval((p*mean)[:,i])])
    table(strengths,"context group_size call distance pre_vocal model measure unit p_lo p_median p_hi "
          "positive_mean_lo positive_mean_median positive_mean_hi overall_mean_lo overall_mean_median overall_mean_hi",
          "hurdle_scenarios")
    table(coefficients,"model behavior block term lo median hi","intensity_survival_coefficients")

    # Prior predictive draws of group and track intercepts shared across their observed rows;
    # fixed effects are posterior draws, producing population-level posterior replications.
    rng=np.random.default_rng(708)
    rows=[]
    group=pd.Categorical(raw.expID); track=pd.Categorical(raw.PlaybackTrack)
    for name in ["hurdle","hurdle_poisson","cure_aft"]:
        h=subset(posterior(name),4); S=len(next(iter(h.values())))
        if name.startswith("hurdle"):
            g=rng.normal(size=(S,len(group.categories),2))[:,group.codes]
            v=rng.normal(size=(S,len(track.categories),2))[:,track.codes]
            re=g*h["group_sd"][:,None,:]+v*h["track_sd"][:,None,:]*raw.Type.eq("call").values[None,:,None]
        else:
            pi,lam,k=survival_pars(h,raw)
        for j,beh in enumerate(BEHAVIORS):
            active=raw[beh+"YesNo"].eq(1).values
            if name.startswith("hurdle"):
                if j!=1 and name=="hurdle_poisson": continue
                g0,m0,_,_,phi=hurdle_pars(h,raw,j)
                gate=expit(g0+re[:,:,0]);mu=np.exp(m0+re[:,:,1]);pr=phi/(phi+mu)
                dist=poisson(mu) if name=="hurdle_poisson" else nbinom(phi,pr)
                z=dist.cdf(0);u=z+(1-z)*rng.random(z.shape)
                sim=dist.ppf(np.clip(u,0,1-1e-15))
                if j!=1: sim=np.minimum(sim,60)
                sim*=rng.random(sim.shape)<gate
                obs=np.where(active,raw[MEASURES[j]].values,0)
                stat=[("mean",obs.mean(),sim.mean(1)),("n_positive",active.sum(),(sim>0).sum(1)),
                      ("second_moment",np.mean(obs**2),np.mean(sim**2,axis=1))]
                if j!=1: stat.append(("n_at_60",sum(obs==60),(sim==60).sum(1)))
            else:
                t=lam[:,:,j]*rng.weibull(k[:,:,j],size=lam[:,:,j].shape)
                t=np.where(rng.random(t.shape)<pi[:,:,j],t,np.inf)
                obs=np.where(active,raw[beh+"Latency"].values,60)
                stat=[("n_event_60",active.sum(),(t<=60).sum(1)),("rmst",obs.mean(),np.minimum(t,60).mean(1))]
            for label,observed,rep in stat:
                q=interval(rep);rows.append([name,beh,label,observed,*q,q[0]<=observed<=q[2]])
    table(rows,"model behavior statistic observed lo median hi covered","intensity_survival_ppc")


if __name__=="__main__":
    main()
