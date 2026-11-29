"""Independent reconstruction of matched Q4 scores, decisions and connected grid radii.

No code from the Q4 production pipeline is imported. Inputs are the acoustic fits,
conditional-chain coefficients, random-number manifest, original field records
and saved decisions. Only the eight-state variable order and declared estimands
are shared with the model.
"""
from itertools import product
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
from scipy.special import expit, roots_hermitenorm

HERE=Path(__file__).resolve().parent
CONTEXT=["commuting","searching","after"]
LABELS=CONTEXT+["standardized"]
NATURAL=["flat","mod","tv"]
STIMULI=["control"]+NATURAL
MODELS=["isotonic_blocks","weibull_posterior"]
WEIGHTS={"ecological":np.array([.2,.35,.45]),"equal":np.full(3,1/3),
         "approach_priority":np.array([.1,.25,.65])}
STATES=np.array(list(product((0,1),repeat=3)))
GROUPKEY=["propagation","group_size","utility","threshold","loss","behavior_mapping"]
Q=[.025,.5,.975]


def load(path):
    with np.load(path) as data:
        return dict(data)


def same(actual,expected,where,tol=8e-8):
    actual,expected=np.asarray(actual,dtype=float),np.asarray(expected,dtype=float)
    if not np.allclose(actual,expected,rtol=0,atol=tol,equal_nan=True):
        raise AssertionError(f"{where}: max error = {np.nanmax(np.abs(np.asarray(actual)-np.asarray(expected)))}")


def source_probabilities(b,d,n,offset,*,margins=False):
    # For each of eight binary response vectors evaluate the three Bernoulli
    # factors directly (separate from the production marginal identities).
    conditions=np.array([[1,call=="flat",call=="mod",call=="tv",ctx=="commuting",ctx=="searching",
                          np.log(dist/80),np.log(n/8)]
                         for ctx,call,dist in product(CONTEXT,STIMULI,d)])
    eta=np.einsum("np,spj->snj",conditions,b[:,:8],optimize=True).reshape(len(b),3,4,len(d),3)
    eta+=offset[:,None,:,None,None]
    heads=expit(eta[...,0])
    vocal={h:expit(eta[...,1]+h*b[:,None,None,None,8,1]) for h in (0,1)}
    approach={(h,v):expit(eta[...,2]+h*b[:,None,None,None,8,2]+v*b[:,None,None,None,9,2])
              for h,v in product((0,1),repeat=2)}
    out=np.zeros((*heads.shape,3 if margins else 8))
    for index,(h,v,a) in enumerate(STATES):
        state=(heads if h else 1-heads)*(vocal[h] if v else 1-vocal[h])*(approach[h,v] if a else 1-approach[h,v])
        if margins:
            for j in np.flatnonzero([h,v,a]):
                out[...,j]+=state
        else:
            out[...,index]=state
    return out


def fidelity(a,src,draws,cols):
    rows=src["q2_weibull_row"][draws]
    dist=a["distance_m"][cols]
    flat=[]
    for j in range(3):
        values=[a["weibull_a"][rows,j,k,None] * 2**(-((dist-4)/a["weibull_half"][rows,j,k,None])
                   **a["weibull_shape"][rows,j,k,None]) for k in range(3)]
        flat.append(np.average(values,axis=0,weights=a["channel_weights"]))
    iso=np.stack([a["iso_fidelity"][j,src["q2_block_index"][draws,j]][:,cols] for j in range(3)],axis=1)
    return np.stack([iso,np.stack(flat,axis=1)],axis=1)


def contract(f,policy):
    if policy.behavior_mapping=="fixed":
        return 1.
    return np.minimum(expit(((1-policy.loss)*f-policy.threshold)/.06)/expit((f-.50)/.06),1)


def contextual(x,w):
    avg=np.average(x,axis=1,weights=w)
    return np.concatenate([x,avg[:,None]],axis=1)


def source_check(a,b,s,p,r,raw):
    grid=np.arange(50,2001)/10
    assert np.array_equal(grid,a["distance_m"]) and np.array_equal(grid,s["distance_m"]) and np.array_equal(grid,r["distance_m"])
    assert p["stimuli"].tolist()==STIMULI and p["contexts"].tolist()==CONTEXT and r["contexts"].tolist()==LABELS
    assert a["calls"].tolist()==NATURAL and p["propagation"].tolist()==MODELS and r["calls"].tolist()==NATURAL
    assert np.array_equal(p["states"],STATES) and np.array_equal(p["distance_m"],[50,100,150])
    assert np.array_equal(p["group_sizes"],[2,8,20]) and s["contexts"].tolist()==CONTEXT and s["calls"].tolist()==NATURAL
    expected=raw.loc[raw.CallType!="control","Context"].value_counts().reindex(CONTEXT).to_numpy()
    same(s["context_weights"],expected/expected.sum(),"context weights")
    assert np.array_equal(s["context_counts"],expected)
    qi,wi=s["q3_draw"],s["q2_weibull_row"]
    assert np.array_equal(s["q3_chain"],b["chain_id"][qi]) and np.array_equal(s["q3_sample"],b["sample_id"][qi])
    for key in ["draw_id","chain","iteration"]:
        assert np.array_equal(s["q2_weibull_"+key],a["weibull_"+key][wi])
    assert len(set(qi))==len(qi) and len(set(wi))==len(wi)
    assert b["features"].tolist()==["intercept","flat","mod","tv","commuting","searching","log_distance_over_80","log_size_over_8","previous_H","previous_V"]
    same(a["channel_weights"],[1/3]*3,"arithmetic equal weights")
    weights=np.array([math.factorial(3)/math.prod(math.factorial(int(x)) for x in row)/27 for row in a["block_counts"]])
    same(a["block_probability"],weights,"block probability")
    assert np.all((s["q2_block_index"]>=0)&(s["q2_block_index"]<len(weights)))
    assert b["sg"].shape==b["st"].shape and s["track_standard_normal"].shape==(len(qi),3)
    return qi,grid


def all_representative_probabilities(b,s,p):
    q=s["q3_draw"]
    B=b["b"][q]
    g=b["sg"][q]*s["group_standard_normal"]
    t=s["track_standard_normal"]*b["st"][q,None]
    offsets=np.column_stack([g, g[:,None]+t])
    observed=p["paired"]
    recovered=np.empty_like(observed)
    for i,n in enumerate(p["group_sizes"]):
        recovered[:,i]=source_probabilities(B,p["distance_m"],n,offsets)
    same(recovered,observed,"paired eight-state recomputation",2e-12)
    # Check secondary population target with independent Hermite quadrature.
    nodes,weights=roots_hermitenorm(15)
    sd=np.column_stack([b["sg"][q], *([np.hypot(b["sg"][q],b["st"][q])]*3)])
    marginal=np.zeros_like(observed)
    for j,n in enumerate(p["group_sizes"]):
        for z,w in zip(nodes,weights):
            marginal[:,j]+=w/np.sqrt(2*np.pi)*source_probabilities(B,p["distance_m"],n,z*sd)
    same(marginal,p["population"],"population eight-state recomputation",2e-12)
    same(recovered.sum(-1),1,"normalization",2e-12)
    return recovered, offsets, float(np.max(abs(recovered-observed)))


def radius_rebuild(a,b,s,r,p,policies,offset):
    indices=np.arange(len(s["q3_draw"]))
    core=policies[(policies.group_size==8)&(policies.utility=="ecological")&
                  policies.threshold.isin([.5,.7])&policies.loss.isin([0,.2])&(policies.floor==.08)]
    core=policies.loc[core.index.union([92,116,119])]
    sampled=np.unique(np.concatenate([np.array_split(indices[s["q3_chain"]==c],4)[j][:1]
                                    for c in np.unique(s["q3_chain"]) for j in range(4)]))
    blocks=[(indices,core),(sampled,policies.drop(index=core.index))]
    counts=[]
    for selected,group in blocks:
        checked=0
        for start in range(0,len(selected),12):
            ids=selected[start:start+12]
            qi=s["q3_draw"][ids]
            f=fidelity(a,s,ids,slice(None))
            for n,rows in group.groupby("group_size"):
                probs=source_probabilities(b["b"][qi],s["distance_m"],n,offset[ids],margins=True)
                diff=probs[:,:,1:]-probs[:,:,:1]
                for utility,sub in rows.groupby("utility"):
                    positive=contextual(np.maximum(diff@WEIGHTS[utility],0),s["context_weights"])
                    for row in sub.itertuples():
                        orig=f[:,MODELS.index(row.propagation),None]
                        fi=(1-row.loss)*orig
                        ace=fi*contract(orig,row)*positive
                        good=(ace>=row.floor)&(fi>=row.threshold)
                        # Append a guaranteed failure beyond the right endpoint.
                        # argmin of booleans selects first False, even when row starts False.
                        boundary=np.argmin(np.concatenate([good,np.zeros((*good.shape[:-1],1),dtype=bool)],axis=-1),axis=-1)
                        safe=np.minimum(boundary,good.shape[-1]-1)[...,None]
                        sound_less=np.take_along_axis(np.broadcast_to(fi,ace.shape),safe,axis=-1)[...,0]<row.threshold
                        benefit_less=np.take_along_axis(ace,safe,axis=-1)[...,0]<row.floor
                        cause=np.where(boundary==good.shape[-1],0,sound_less.astype(int)+2*benefit_less)
                        assert np.array_equal(boundary,r["first_failure"][row.Index,ids]),(row.Index,start,"crossing")
                        assert np.array_equal(cause,r["failure_reason"][row.Index,ids]),(row.Index,start,"cause")
                        checked+=boundary.size
        counts.append(checked)
    return dict(all_draw_policy_ids=core.index.tolist(), all_draw_policies=len(core), all_draw_radii=counts[0], supplemental_policies=len(group),
                stratified_draws=len(sampled), supplementary_radii=counts[1])


def field_support(raw,c,ctx,n):
    call=raw[raw.CallType==c]
    ctrl=raw[raw.CallType=="control"]
    if ctx!="standardized":
        call=call[call.Context==ctx]
    paired=ctrl[ctrl.expID.isin(call.expID)]
    if ctx!="standardized":
        ctrl=ctrl[ctrl.Context==ctx]
    def counts(d):
        result={}
        for name,data in [("call",call),("paired_control",paired),("all_control",ctrl)]:
            dif=np.abs(data.Distance.to_numpy()[:,None]-np.atleast_1d(d))
            result[name+"_exact"]=(dif==0).sum(0)
            result[name+"_within10m"]=(dif<=10).sum(0)
            result[name+"_exact_size"]=((dif==0)&(data.Npenguins.to_numpy()[:,None]==n)).sum(0)
        return result
    return counts


def radius_tables(results,policies,r,raw):
    table=pd.read_csv(results/"q4_radius_summary.csv").set_index(["policy_id","context","call"]).sort_index()
    assert len(table)==len(policies)*4*3 and table.index.is_unique
    grid=r["distance_m"]
    support={}
    for n,c,ctx in product([2,8,20],NATURAL,LABELS):
        support[n,ctx,c]=field_support(raw,c,ctx,n)(grid)
    sup=pd.read_csv(results/"q4_observed_support.csv")
    assert len(sup)==len(support)*len(np.unique(raw.Distance[(raw.Distance>=grid[0])&(raw.Distance<=grid[-1])]))
    for (n,ctx,c),g in sup.groupby(["group_size","context","call"]):
        idx=np.searchsorted(grid,g.distance_m)
        for key,vals in support[n,ctx,c].items():
            assert np.array_equal(vals[idx],g[key])
    for pid,row in policies.iterrows():
        ix=r["first_failure"][pid]
        why=r["failure_reason"][pid]
        lengths=np.where(ix==0,0,grid[np.maximum(ix.astype(int)-1,0)])
        maximum=np.max(lengths,axis=2,keepdims=True)
        win=(lengths==maximum)&(maximum>0)
        winners=win/np.maximum(1,win.sum(2,keepdims=True))
        qs=np.quantile(lengths,Q,axis=0,method="inverted_cdf")
        for j,ctx in enumerate(LABELS):
            for k,c in enumerate(NATURAL):
                saved=table.loc[pid,ctx,c]
                first=ix[:,j,k]
                reason=why[:,j,k]
                same(saved[["radius_m_p025","radius_m_median","radius_m_p975"]].values,qs[:,j,k],"radius summary")
                expected=[(first==0).mean(),(first==len(grid)).mean(),*(np.mean(reason==flag) for flag in [1,2,3]),
                          winners[:,j,k].mean(),np.mean(maximum[:,j,0]==0)]
                columns=["pr_near_fail","pr_right_censored","pr_first_fidelity_only","pr_first_ace_only","pr_first_both",
                         "pr_longest_nonempty","pr_all_near_fail"]
                same(saved[columns].values,expected,"radius class frequencies")
                observed=first[first<len(grid)]
                if len(observed):
                    mid=int(np.quantile(observed,.5,method="inverted_cdf"))
                    counts=support[row.group_size,ctx,c]
                    expected=[grid[mid],counts["call_exact"][mid],counts["call_exact_size"][mid],
                              counts["call_within10m"][mid],counts["paired_control_exact"][mid],
                              (counts["call_exact"][observed]>0).mean()]
                    cols=["conditional_median_first_failure_m","call_exact_at_median_failure","call_exact_size_at_median_failure",
                          "call_within10m_at_median_failure","control_exact_at_median_failure","fraction_failures_with_exact_call_support"]
                    same(saved[cols].values,expected,"support at first failure")
    return len(table),len(sup)


def verify_scores(results,policies,p,s,probs,fid):
    groups=pd.read_csv(results/"q4_scenario_scores.csv").set_index(GROUPKEY+["context","call","distance_m"])
    ranks=pd.read_csv(results/"q4_eligible_ranks.csv").set_index(["policy_id","context","call","distance_m"])
    ii=pd.MultiIndex.from_product([LABELS,NATURAL,p["distance_m"]],names=["context","call","distance_m"])
    w=s["context_weights"]
    cache={}
    for (n,uc),_ in policies.groupby(["group_size","utility"]):
        pr=probs[:,p["group_sizes"].tolist().index(n)]
        u=STATES@WEIGHTS[uc]
        utility=pr@u
        approach=pr[...,STATES[:,2].astype(bool)].sum(-1)
        signed=utility[:,:,1:]-utility[:,:,:1]
        anyprob=1-pr[...,0]
        cache[n,uc]=[contextual(z,w) for z in [np.maximum(signed,0),signed,approach[:,:,1:]-approach[:,:,:1],
                                               anyprob[:,:,:1],anyprob[:,:,1:]-anyprob[:,:,:1]]]
    def rank(values,eligible):
        vals=np.where(eligible,values,-np.inf)
        maxval=vals.max(2,keepdims=True)
        win=eligible & np.isclose(values,maxval,rtol=0,atol=1e-12)
        count=win.sum(2,keepdims=True)
        return (win/np.maximum(count,1)).mean(0),count
    for key,subset in policies.groupby(GROUPKEY,sort=False):
        model,n,uc,tau,loss,mode=key
        f=fid[:,MODELS.index(model),None]
        fi=(1-loss)*f
        row=next(subset.itertuples())
        ret=contract(f,row)
        g,signed,approach,p0,inc=cache[n,uc]
        score=fi*(ret*g)
        net,ad=signed*ret,approach*ret
        anyp=p0+ret*inc
        dims=score.shape
        fields={"fidelity":fi,"ace":score,"delta_u":net,"delta_approach":ad,"p_any":anyp,
                "p_any_control":p0,"positive_gain":ret*g}
        selected=groups.xs(key,level=GROUPKEY).reindex(ii)
        for name,values in fields.items():
            qs=np.quantile(np.broadcast_to(values,dims),Q,axis=0)
            for j,label in enumerate(("p025","median","p975")):
                same(selected[name+"_"+label],qs[j].ravel(),"representative "+name,2e-8)
        obj=np.stack([np.broadcast_to(fi,dims),net,ad],axis=-1)
        # For each focal call compare two other objective vectors directly.
        pareto=np.ones(dims,dtype=bool)
        for focal,challenger in product(range(3),repeat=2):
            if focal==challenger:
                continue
            plus=obj[:,:,challenger]-obj[:,:,focal]
            pareto[:,:,focal]&=~(np.all(plus>=0,axis=-1)&np.any(plus>0,axis=-1))
        same(selected.pr_pareto,pareto.mean(0).ravel(),"pareto")
        best,num=rank(score,np.ones_like(score,bool))
        same(selected.pr_best,best.ravel(),"best")
        same(selected.pr_positive_gain,(net>0).mean(0).ravel(),"signed utility")
        same(selected.pr_tied_best,np.broadcast_to((num>1).mean(0),dims[1:]).ravel(),"tie")
        for pid,policy in subset.iterrows():
            elig=(fi>=tau)&(score>=policy.floor)
            winner,count=rank(score,elig)
            line=ranks.loc[pid].reindex(ii)
            for c,v in [("pr_eligible",elig.mean(0)),("pr_best_eligible",winner),
                        ("pr_none_eligible",(count==0).mean(0)),("pr_tied_eligible_best",(count>1).mean(0))]:
                same(line[c],np.broadcast_to(v,dims[1:]).ravel(),"eligibility "+c)
    assert len(groups)==len(policies.groupby(GROUPKEY))*len(ii) and len(ranks)==len(policies)*len(ii)
    participants=pd.read_csv(results/"q4_participants.csv")
    matched=participants.merge(groups.reset_index(),on=GROUPKEY+["context","call","distance_m"],how="left",validate="many_to_one")
    feasible=matched.group_size*matched.share>=1
    assert np.array_equal(matched.feasible,feasible)
    for col in ["p025","median","p975"]:
        expected=(matched.group_size*matched.share*matched["p_any_"+col]).where(feasible)
        same(matched["individuals_"+col],expected,"individual participants",2e-7)
    # Field counts at the representative conditions are read directly from Data02.
    support=pd.read_csv(results/"q4_observed_support.csv")
    matched=groups.reset_index().merge(support,on=["group_size","context","call","distance_m"],
                                       validate="many_to_one",suffixes=("_reported","_field"))
    assert len(matched)==len(groups)
    for name in ["call_exact","call_exact_size","all_control_exact","paired_control_exact"]:
        assert np.array_equal(matched[name+"_reported"],matched[name+"_field"])
    # One additional marginal predictive target and the ranking Monte Carlo diagnostics.
    poptable=pd.read_csv(results/"q4_population_average.csv")
    mctable=pd.read_csv(results/"q4_monte_carlo.csv")
    pr=p["population"][:,1]
    utility=pr@(STATES@WEIGHTS["ecological"])
    du=utility[:,:,1:]-utility[:,:,:1]
    anyp=1-pr[...,0]
    popgain=contextual(np.maximum(du,0),w)
    signed=contextual(du,w)
    pp=contextual(anyp,w)
    for mi,model in enumerate(MODELS):
        fi=fid[:,mi,None]
        pg=poptable[poptable.propagation==model].set_index(["context","call","distance_m"]).reindex(ii)
        flds={"population_signed_gain":signed,"population_ace":fi*popgain,"population_p_any":pp[:,:,1:],
              "population_p_control":np.broadcast_to(pp[:,:,:1],signed.shape)}
        for name,v in flds.items():
            qs=np.quantile(v,Q,axis=0)
            for j,tag in enumerate(["p025","median","p975"]):
                same(pg[name+"_"+tag],qs[j].ravel(),"population summary")
        score=fi*cache[8,"ecological"][0]
        best=np.isclose(score,score.max(axis=2,keepdims=True),rtol=0,atol=1e-12).astype(float)
        best/=best.sum(axis=2,keepdims=True)
        half=len(best)//2
        mc=mctable[mctable.propagation==model].set_index(["context","call","distance_m"]).reindex(ii)
        for name,z in [("pr_best_estimate",best.mean(0)),("shuffle_mcse",best.std(0,ddof=1)/np.sqrt(len(best))),
                       ("absolute_half_sample_difference",np.abs(best[:half].mean(0)-best[half:].mean(0)))]:
            same(mc[name],z.ravel(),"mc "+name)
    return len(groups),len(ranks),len(participants),len(poptable),len(mctable)


def run(results=None):
    results=Path(results) if results else HERE/"results"
    a,b,s,p,r=[load(results/(name+".npz")) for name in ("q2_fusion_inputs","q3_chain_full","q4_draw_sources",
                                                        "q4_draw_predictions","q4_radius_draws")]
    raw=pd.read_csv(next((HERE.parents[1]/"data").glob("Data02_*.csv")))
    policies=pd.read_csv(results/"q4_policy.csv").set_index("policy_id")
    qi,grid=source_check(a,b,s,p,r,raw)
    preds,offset,perror=all_representative_probabilities(b,s,p)
    fi=fidelity(a,s,np.arange(len(qi)),np.searchsorted(grid,p["distance_m"]))
    same(fi,p["fidelity"],"independent propagation",1e-12)
    radii=radius_rebuild(a,b,s,r,p,policies,offset)
    n_radius,n_support=radius_tables(results,policies,r,raw)
    n_scores,n_eligible,n_part,n_pop,n_mc=verify_scores(results,policies,p,s,preds,fi)
    stats=dict(passed=True,draws=len(qi),representative_paired_values=preds.size,
               representative_population_values=p["population"].size,paired_max_error=perror,
               radius_summary_rows=n_radius,field_support_rows=n_support,
               representative_score_pareto_rows=n_scores,eligibility_ranking_rows=n_eligible,participation_rows=n_part,
               population_summary_rows=n_pop,mc_rows=n_mc,**radii)
    (results/"q4_independent_verification.json").write_text(json.dumps(stats,indent=2))
    return stats


if __name__=="__main__":
    print(run())
