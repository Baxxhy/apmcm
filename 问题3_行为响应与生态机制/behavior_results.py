"""Intervals for the joint/marginal models, raw support, paired contrasts and PPC."""
from itertools import product
import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from numpy.polynomial.hermite import hermgauss

from ising_predict import BASIS, BEHAVIORS, CALLS, CONTEXTS, FEATURES, PATTERNS, RESULTS, ROOT, design


def posterior(name):
    with np.load(RESULTS / (name + "_draws.npz")) as archive:
        return {k:archive[k] for k in archive.files}


def subset(draws, step=4):
    return {k:v[::step] for k,v in draws.items()}


def interval(x):
    return np.quantile(x,[.025,.5,.975],axis=0)


def table(rows, names, filename):
    pd.DataFrame(rows,columns=names.split()).to_csv(RESULTS/(filename+".csv"),index=False)


def representative(sizes=(2,8,20)):
    return pd.DataFrame(product(CONTEXTS,sizes,CALLS,[50,100,150]),
                        columns=["Context","Npenguins","CallType","Distance"])


def random_sd(group_sd,track_sd,frame):
    return np.hypot(group_sd[:,None],track_sd[:,None]*frame.CallType.ne("control").to_numpy())


def mixed_marginals(draws,frame):
    mu = np.einsum("np,spj->snj",design(frame),draws["beta"],optimize=True)
    sd = np.hypot(draws["group_sd"][:,None,:],draws["track_sd"][:,None,:]*
                  frame.CallType.ne("control").to_numpy()[None,:,None])
    nodes,weights = hermgauss(13)
    return sum(w/np.sqrt(np.pi)*expit(mu+np.sqrt(2)*n*sd) for n,w in zip(nodes,weights))


def main():
    raw = pd.read_csv(next((ROOT.parent/"data").glob("Data02*")))
    raw["pattern"] = raw[[b+"YesNo" for b in BEHAVIORS]].to_numpy() @ [4,2,1]
    matched, contrasts, natural_differences, edges, coefficients = [], [], [], [], []
    labels = ["".join(map(str,p)) for p in PATTERNS] + ["any","multiple","all"] + BEHAVIORS
    targets=np.column_stack([np.eye(8),PATTERNS.sum(1)>0,PATTERNS.sum(1)>=2,PATTERNS.sum(1)==3,PATTERNS])
    with np.load(RESULTS/"ising_grid.npz") as grid:
        for ic,ctx in enumerate(grid["contexts"]):
            for iz,size in enumerate(grid["sizes"]):
                for jd,distance in enumerate(grid["distances"]):
                    if distance not in (50,100,150): continue
                    values=grid["probability"][:,ic,iz,:,jd,:] @ targets
                    for i,call in enumerate(CALLS):
                        supported=raw.loc[(raw.CallType==call)&(raw.Context==ctx)&(raw.Distance==distance)]
                        observed=targets[supported.pattern].sum(0)
                        for k,label in enumerate(labels):
                            matched.append([ctx,size,distance,call,label,len(supported),int(observed[k]),
                                            *interval(values[:,i,k])])
                            if not i: continue
                            contrasts.append([ctx,size,distance,call,label,*interval(values[:,i,k]-values[:,0,k])])
                            for ref in range(1,i):
                                natural_differences.append([ctx,size,distance,call,CALLS[ref],label,
                                                           *interval(values[:,i,k]-values[:,ref,k])])
    table(matched,"context group_size distance call outcome observed_n observed_count lo median hi","ising_scenarios")
    table(contrasts,"context group_size distance call outcome lo median hi","ising_control_contrasts")
    table(natural_differences,"context group_size distance call reference outcome lo median hi","ising_call_contrasts")

    draws=posterior("ising")
    frame=representative((8,))
    th=np.einsum("np,spk->snk",design(frame),draws["beta"],optimize=True)
    for i,row in enumerate(frame.itertuples(index=False,name=None)):
        for j,edge in enumerate(["H_V","H_A","V_A"]):
            edges.append([*row,edge,*interval(th[:,i,3+j])])
    table(edges,"context group_size call distance pair logOR_lo logOR_median logOR_hi","ising_conditional_edges")
    mix=posterior("mixed_response")
    for model,pars,names in [("mixed_logistic",mix["beta"],BEHAVIORS),("Ising",draws["beta"],[*BEHAVIORS,"H_V","H_A","V_A"])]:
        for j,label in enumerate(names):
            for i,feat in enumerate(FEATURES):
                coefficients.append([model,label,feat,*interval(pars[:,i,j])])
    table(coefficients,"model parameter predictor lo median hi","behavior_coefficients")
    frame=representative()
    marg=mixed_marginals(subset(mix,2),frame)
    table([[*r,j,*interval(marg[:,i,k])] for i,r in enumerate(frame.itertuples(index=False,name=None))
           for k,j in enumerate(BEHAVIORS)],"context group_size call distance behavior lo median hi","mixed_scenarios")

    # Keep the same group intercept for both trials and the same stimulus effect across its uses.
    rng=np.random.default_rng(703)
    dr=subset(draws); S=len(dr["beta"])
    group=pd.Categorical(raw.expID); track=pd.Categorical(raw.PlaybackTrack)
    r=dr["group_sd"][:,None]*rng.normal(size=(S,len(group.categories)))[:,group.codes]
    r+=dr["track_sd"][:,None]*rng.normal(size=(S,len(track.categories)))[:,track.codes]*raw.Type.eq("call").values
    theta=np.einsum("np,spk->snk",design(raw),dr["beta"],optimize=True)
    theta[:,:,:3]+=r[:,:,None]
    prob=softmax(theta@BASIS.T,axis=-1)
    y=(rng.random((S,len(raw),1))>np.cumsum(prob,axis=-1)[:,:,:-1]).sum(-1)
    ppc=[]
    for call in CALLS:
        mask=raw.CallType.eq(call).values
        for k,patt in enumerate(labels[:8]):
            obs=int((raw.pattern[mask]==k).sum()); q=interval((y[:,mask]==k).sum(1))
            ppc.append([call,patt,obs,*q,bool(q[0]<=obs<=q[2])])
    table(ppc,"call pattern observed lo median hi covered","ising_ppc")


if __name__=="__main__":
    main()
