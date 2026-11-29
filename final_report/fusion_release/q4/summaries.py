"""Summaries of the joint draws retained by evaluate.py."""
from itertools import product

import numpy as np
import pandas as pd

from evaluate import (BASE, BITS, CALLS, GROUP_SIZES, LABELS, MODELS, QUANTILES, REP,
                      VALUES, measures, objectives, retention, standardize, support_table)


def radius_from_failure(first, grid):
    return np.where(first==0,0.,grid[np.maximum(first.astype(int)-1,0)])


def rank(scores, eligible):
    # [draw,context,call,distance]. Allocate equal scores fractionally.
    best = np.max(np.where(eligible,scores,-np.inf),axis=2,keepdims=True)
    tied = eligible & np.isclose(scores,best,rtol=0,atol=1e-12)
    count = tied.sum(axis=2,keepdims=True)
    won = tied / np.maximum(count,1)
    return won, count


def frontier(f,delta,approach):
    y = np.stack(np.broadcast_arrays(f,delta,approach),axis=-1)
    keep = np.ones(y.shape[:-1],dtype=bool)
    for j in range(3):
        for k in range(3):
            if k != j:
                advantage = y[:,:,k] - y[:,:,j]
                dominated = (advantage>=0).all(-1)&(advantage>0).any(-1)
                keep[:,:,j] &= ~dominated
    return keep


def add_q(row,key,quant,idx):
    for s,values in zip(("p025","median","p975"),quant):
        row[f"{key}_{s}"]=float(values[idx])


def representative(results,policies,sources,obs,pop,f,raw):
    ctxw=sources["context_weights"]
    overall, ranks, shares, poprows, mc = [], [], [], [], []
    support_counts, support = support_table(raw,sources["distance_m"])
    support_counts.to_csv(results/"q4_observed_support.csv",index=False)
    reps = np.searchsorted(sources["distance_m"],REP)
    cache = {}
    for n,name in product(GROUP_SIZES,VALUES):
        if n!=8 and name!="ecological":
            continue
        for label,sets in [("paired",obs),("population",pop)]:
            m=measures(sets[:,GROUP_SIZES.index(n)])
            gain,signed,app=objectives(m,VALUES[name],ctxw)
            any0=standardize(m[:,:,:1,:,3],ctxw)
            anydiff=standardize(m[:,:,1:,:,3]-m[:,:,:1,:,3],ctxw)
            cache[n,name,label]=(gain,signed,app,any0,anydiff)
    for key,subset in policies.groupby(BASE,sort=False):
        model,n,utility,tau,loss,mode=key
        common=dict(zip(BASE,key))
        fid=f[:,MODELS.index(model),None]
        modfid=(1-loss)*fid
        eta=retention(fid,tau,loss,mode)
        gain,signed,app,any0,anydiff=cache[n,utility,"paired"]
        score=modfid*eta*gain
        da=eta*app
        net=eta*signed
        p1=any0+eta*anydiff
        front=frontier(modfid,net,da).mean(0)
        winners,count=rank(score,np.ones_like(score,dtype=bool))
        best=winners.mean(0)
        tied=(count>1).mean(0)
        positive=(net>0).mean(0)
        stats=dict(fidelity=modfid, delta_u=net, delta_approach=da, ace=score,
                   p_any=p1, p_any_control=any0, positive_gain=eta*gain)
        quant={k:np.quantile(v,QUANTILES,axis=0) for k,v in stats.items()}
        for si,ci,di in product(range(4),range(3),range(3)):
            ctx,c,d=LABELS[si],CALLS[ci],REP[di]
            row=dict(**common,context=ctx,call=c,distance_m=d,pr_best=best[si,ci,di],
                     pr_tied_best=tied[si,0,di],pr_pareto=front[si,ci,di],pr_positive_gain=positive[si,ci,di])
            for k,q in quant.items():
                idx=(0,ci,di) if k=="fidelity" else (si,0,di) if k=="p_any_control" else (si,ci,di)
                add_q(row,k,q,idx)
            supp=support[n,ctx,c]
            row.update({name:int(supp[name][reps[di]]) for name in
                        ("call_exact","call_exact_size","paired_control_exact","all_control_exact")})
            overall.append(row)
            if utility=="ecological":
                for participation in [.25,.50,.75]:
                    participant=dict(**common,context=ctx,call=c,distance_m=d,share=participation,
                                     feasible=n*participation>=1)
                    multiplier=n*participation if participant["feasible"] else np.nan
                    add_q(participant,"individuals",multiplier*quant["p_any"],(si,ci,di))
                    shares.append(participant)
        for index,policy in subset.iterrows():
            eligible=(modfid>=tau)&(score>=policy.floor)
            ew,ecount=rank(score,eligible)
            ebest=ew.mean(0)
            pn=(ecount==0).mean(0)
            pe=eligible.mean(0)
            assert np.allclose(ebest.sum(axis=1)+pn[:,0],1)
            pt=((ecount>1).mean(0))
            for si,ci,di in product(range(4),range(3),range(3)):
                ranks.append(dict(policy_id=index,context=LABELS[si],call=CALLS[ci],distance_m=REP[di],
                                  pr_eligible=pe[si,ci,di],pr_best_eligible=ebest[si,ci,di],
                                  pr_none_eligible=pn[si,0,di],pr_tied_eligible_best=pt[si,0,di]))
        if n==8 and utility=="ecological" and tau==.5 and loss==0 and mode=="fixed":
            pg,ps,pa,p0,pdiff=cache[n,utility,"population"]
            estimates={"population_ace":modfid*pg,"population_signed_gain":ps,
                       "population_p_any":p0+pdiff,"population_p_control":p0}
            qq={k:np.quantile(v,QUANTILES,axis=0) for k,v in estimates.items()}
            nobs=len(winners)
            half=nobs//2
            half_diff=np.abs(winners[:half].mean(0)-winners[half:].mean(0))
            for si,ci,di in product(range(4),range(3),range(3)):
                info=dict(propagation=model,group_size=n,context=LABELS[si],call=CALLS[ci],distance_m=REP[di])
                pr=best[si,ci,di]
                mc.append(dict(**info,pr_best_estimate=pr,
                     shuffle_mcse=winners[:,si,ci,di].std(ddof=1)/np.sqrt(nobs),
                     absolute_half_sample_difference=half_diff[si,ci,di]))
                r=info.copy()
                for k,q in qq.items():
                    add_q(r,k,q,(si,0 if k=="population_p_control" else ci,di))
                poprows.append(r)
    for name,rows in [("scenario_scores",overall),("eligible_ranks",ranks),("participants",shares),
                      ("population_average",poprows),("monte_carlo",mc)]:
        pd.DataFrame(rows).to_csv(results/("q4_"+name+".csv"),index=False,float_format="%.9g")
    return support


def radius_summary(results,policies,first,reason,grid,support):
    out=[]
    for i,row in policies.iterrows():
        fail=first[i]
        why=reason[i]
        radius=radius_from_failure(fail,grid)
        quant=np.quantile(radius,QUANTILES,axis=0,method="inverted_cdf")
        maxrad=np.max(radius,axis=2,keepdims=True)
        tied=(maxrad==radius)&(maxrad>0)
        count=tied.sum(axis=2,keepdims=True)
        best=(tied/np.maximum(count,1)).mean(0)
        for s,c in product(range(4),range(3)):
            left,right=fail[:,s,c]==0,fail[:,s,c]==len(grid)
            info=dict(policy_id=i,**row.to_dict(),context=LABELS[s],call=CALLS[c],
                      pr_near_fail=left.mean(),pr_right_censored=right.mean(),
                      pr_first_fidelity_only=(why[:,s,c]==1).mean(),pr_first_ace_only=(why[:,s,c]==2).mean(),
                      pr_first_both=(why[:,s,c]==3).mean(),
                      pr_longest_nonempty=best[s,c],pr_all_near_fail=(count[:,s,0]==0).mean())
            add_q(info,"radius_m",quant,(s,c))
            fidx=fail[~right,s,c]
            supp=support[int(row.group_size),LABELS[s],CALLS[c]]
            if len(fidx):
                idx=int(np.quantile(fidx,.5,method="inverted_cdf"))
                info.update(conditional_median_first_failure_m=grid[idx],
                            call_exact_at_median_failure=int(supp["call_exact"][idx]),
                            call_exact_size_at_median_failure=int(supp["call_exact_size"][idx]),
                            call_within10m_at_median_failure=int(supp["call_within10m"][idx]),
                            control_exact_at_median_failure=int(supp["paired_control_exact"][idx]),
                            fraction_failures_with_exact_call_support=(supp["call_exact"][fidx]>0).mean())
            out.append(info)
    pd.DataFrame(out).to_csv(results/"q4_radius_summary.csv",index=False,float_format="%.9g")
