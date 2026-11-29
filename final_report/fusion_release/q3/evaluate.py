"""Export probability-level validation under both date partitions and each prediction target."""
from itertools import permutations, product
import shutil
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

from paired_chain import BITS, FEATURES, PREVIOUS, REPO, RESULTS, STATES, base_design, predict, read_frames, split_key

sys.path.insert(0, str(REPO / "final_report" / "融合方案"))
import chain_order_sensitivity as ridge

PCOLS = [f"p{k:03b}" for k in range(8)]
SCHEMES = ("published", "regenerated")
TARGETS = ("new_track", "existing_track")


def metrics(p, code):
    return dict(n=len(code), joint_log_loss=-np.log(p[np.arange(len(code)),code]).mean(),
                brier_joint=np.square(p-np.eye(8)[code]).sum(1).mean(),
                brier_any=np.square(1-p[:,0]-(code>0)).mean())


def scoring(data):
    p=data[PCOLS].to_numpy()
    assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)
    return metrics(p,data.code.to_numpy())


def order_predictions(frame, folds):
    bits = frame[BITS].to_numpy(int)
    truth = bits @ [4,2,1]
    outputs, scores = [], []
    primary = {}
    for scheme in SCHEMES:
        f = folds[scheme].to_numpy()
        for interaction in (False,True):
            x = ridge.features(frame, interaction)
            for order in permutations(range(3)):
                name = "".join("HVA"[i] for i in order)
                p = ridge.out_of_fold(frame,f,x,bits,order)
                batch = pd.DataFrame(dict(scheme=scheme,row=frame.index,fold=f,order=name,
                                          interaction=interaction,code=truth))
                outputs.append(pd.concat([batch,pd.DataFrame(p,columns=PCOLS)],axis=1))
                scores.append(dict(scheme=scheme,order=name,interaction=interaction,**metrics(p,truth)))
                if name=="HVA" and not interaction:
                    primary[scheme]=p
    pd.concat(outputs,ignore_index=True).to_csv(RESULTS/"q3_order_predictions.csv",index=False)
    pd.DataFrame(scores).to_csv(RESULTS/"q3_order_scores.csv",index=False)
    return primary


def cv(frame, folds, primary):
    code = frame[BITS].to_numpy(dtype=int) @ [4,2,1]
    tables=[]
    for scheme in SCHEMES:
        for fold in range(1,6):
            test_mask=folds[scheme].to_numpy()==fold
            test, train = frame[test_mask],frame[~test_mask]
            tracks=set(train.loc[train.CallType!="control","PlaybackTrack"])
            seen=test.PlaybackTrack.isin(tracks).to_numpy()
            key=split_key(train.index)
            emp=np.empty((len(test),8))
            for call in frame.CallType.unique():
                counts=np.bincount(code[train.index[train.CallType==call]],minlength=8)+.5
                emp[test.CallType==call]=counts/counts.sum()
            preds={}
            for target in TARGETS:
                preds["empirical",target]=emp
                preds["ridge_chain",target]=primary[scheme][test.index]
            for model in ("chain","ising"):
                with np.load(RESULTS/"q3_posteriors"/f"{model}_{key}.npz") as saved:
                    draws=dict(saved)
                assert np.array_equal(draws["training_row"],train.index)
                for target in TARGETS:
                    preds[model,target]=predict(draws,test,target,model).mean(0)
            ids=pd.DataFrame(dict(scheme=scheme,row=test.index,fold=fold,date=test.Date.values,
                             expID=test.expID.values,call=test.CallType.values,track=test.PlaybackTrack.values,
                             track_seen=seen,code=code[test.index],train_key=key))
            for (model,target),p in preds.items():
                tables.append(pd.concat([ids.assign(model=model,target=target),pd.DataFrame(p,columns=PCOLS)],axis=1))
    rows=pd.concat(tables,ignore_index=True)
    rows.to_csv(RESULTS/"q3_cv_predictions.csv",index=False)
    score=[]
    for (scheme,model,target),g in rows.groupby(["scheme","model","target"]):
        stim=g.call!="control"
        for sample,ix in [("all",np.full(len(g),True)),("seen_natural",stim&g.track_seen),
                          ("unseen_natural",stim&~g.track_seen),("control",~stim)]:
            if ix.sum():
                score.append(dict(scheme=scheme,model=model,target=target,subset=sample,**scoring(g[ix])))
    pd.DataFrame(score).to_csv(RESULTS/"q3_cv_scores.csv",index=False)
    return rows


def paired_losses(rows):
    rng=np.random.default_rng(44821)
    output=[]
    score=rows[PCOLS].to_numpy()
    all_loss=rows[["scheme","target","model","date","row"]].copy()
    all_loss["log_loss"]=-np.log(score[np.arange(len(rows)),rows.code])
    all_loss["brier_any"]=np.square(1-score[:,0]-rows.code.gt(0).to_numpy())
    for (scheme,target),g in all_loss.groupby(["scheme","target"]):
        for metric in ("log_loss","brier_any"):
            wide=g.pivot(index=["date","row"],columns="model",values=metric)
            for model,other in [("ising","chain"),("chain","ridge_chain"),("chain","empirical"),("ridge_chain","empirical")]:
                byday=(wide[model]-wide[other]).groupby("date").agg(["sum","size"])
                mult=rng.multinomial(len(byday), np.full(len(byday),1/len(byday)),size=10000)
                bootstrap=(mult @ byday["sum"].values)/(mult @ byday["size"].values)
                output.append(dict(scheme=scheme,target=target,metric=metric,model=model,reference=other,
                              difference=byday["sum"].sum()/len(wide),lo_date_boot=np.quantile(bootstrap,.025),
                              hi_date_boot=np.quantile(bootstrap,.975),dates=len(byday),replicates=len(bootstrap)))
    pd.DataFrame(output).to_csv(RESULTS/"q3_cv_comparisons.csv",index=False)


def full_predictions(frame):
    with np.load(RESULTS/"q3_chain_full.npz") as saved:
        draws=dict(saved)
    scenario=pd.DataFrame(product(["commuting","searching","after"],[2,8,20],
                        ["control","flat","mod","tv"],[50,100,150]),
                        columns=["Context","Npenguins","CallType","Distance"])
    scenario["PlaybackTrack"]="new"
    by_draw=predict(draws,scenario,"new_track","chain")
    probs=[]
    latent_times=[]
    conditional_means=np.array([frame.loc[frame[bit]==1,bit.replace("YesNo","Latency")].mean() for bit in BITS])
    conditional_medians=np.array([frame.loc[frame[bit]==1,bit.replace("YesNo","Latency")].median() for bit in BITS])
    for i,cond in scenario.iterrows():
        p=by_draw[:,i,:]
        obs=frame[(frame.Context==cond.Context)&(frame.Distance==cond.Distance)&(frame.CallType==cond.CallType)]
        estimates=dict(zip(PCOLS,p.T))
        estimates.update(any=1-p[:,0],multiple=p[:,STATES.sum(1)>=2].sum(1),**dict(zip(BITS,(p@STATES).T)))
        for j,bit in enumerate(BITS):
            behavior=bit.replace("YesNo","")
            event_prob=estimates[bit]
            events=obs.loc[obs[bit]==1,behavior+"Latency"].dropna()
            pool_mean=conditional_means[j]
            rmst=event_prob*pool_mean+(1-event_prob)*60
            # There were no approaches to control anywhere in Data02.
            conditional_identified=bool(frame.loc[frame.CallType==cond.CallType,bit].sum())
            latent_times.append(dict(context=cond.Context,group_size=cond.Npenguins,call=cond.CallType,
                distance_m=cond.Distance,behavior=behavior,n_context_distance=len(obs),observed_events=len(events),
                n_exact_size=len(obs[obs.Npenguins==cond.Npenguins]),p60_mean=event_prob.mean(),
                p60_lo=np.quantile(event_prob,.025),p60_hi=np.quantile(event_prob,.975),
                modeled_conditional_mean_s=pool_mean if conditional_identified else np.nan,
                modeled_conditional_median_s=conditional_medians[j] if conditional_identified else np.nan,
                rmst_mean_s=rmst.mean() if conditional_identified else np.nan,
                rmst_prob_only_lo=np.quantile(rmst,.025) if conditional_identified else np.nan,
                rmst_prob_only_hi=np.quantile(rmst,.975) if conditional_identified else np.nan,
                status="no_recorded_event_for_stimulus" if not conditional_identified else
                       ("observed_event" if len(events) else "no_observed_event_in_cell")))
        for value,vector in estimates.items():
            low,med,high=np.quantile(vector,[.025,.50,.975])
            probs.append(dict(context=cond.Context,group_size=cond.Npenguins,call=cond.CallType,distance_m=cond.Distance,
                   measure=value,mean=vector.mean(),median=med,lo=low,hi=high,
                   n_call_context_distance=len(obs),n_exact_size=len(obs[obs.Npenguins==cond.Npenguins]),
                   n_any=int(obs.ResponseYesNo.sum())))
    pd.DataFrame(latent_times).to_csv(RESULTS/"q3_chain_latency.csv",index=False)
    pd.DataFrame(probs).to_csv(RESULTS/"q3_scenario_probabilities.csv",index=False)
    coeffs=[]
    for j,behavior in enumerate(["H","V","A"]):
        for k,name in enumerate(FEATURES[:8+j]):
            val=draws["b"][:,k,j]
            q=np.quantile(val,[.025,.5,.975])
            coeffs.append(dict(behavior=behavior,term=name,low=q[0],median=q[1],high=q[2],p_positive=np.mean(val>0)))
    for k in ("sg","st"):
        quant=np.quantile(draws[k],[.025,.5,.975])
        coeffs.append(dict(behavior="shared",term=k,low=quant[0],median=quant[1],high=quant[2],p_positive=1))
    pd.DataFrame(coeffs).to_csv(RESULTS/"q3_coefficients.csv",index=False)
    return draws


def full_ppc(frame,draws):
    # Replicate each observed pair and its two recording conditions at their fitted effects.
    pick=np.arange(0,len(draws["sg"]),4)
    b=draws["b"][pick]
    eta=np.einsum("np,spj->snj",base_design(frame),b[:,:8],optimize=True)
    g=np.searchsorted(draws["groups"],frame.expID)
    tr=frame.PlaybackTrack.map(dict(zip(draws["tracks"],range(len(draws["tracks"]))))).fillna(0).to_numpy(int)
    off=draws["sg"][pick,None]*draws["group_z"][pick][:,g]+draws["st"][pick,None]*draws["track_z"][pick][:,tr]*(frame.CallType!="control").to_numpy()
    gen=np.random.default_rng(221139)
    h=gen.random(off.shape)<expit(eta[:,:,0]+off)
    v=gen.random(off.shape)<expit(eta[:,:,1]+off+b[:,None,8,1]*h)
    a=gen.random(off.shape)<expit(eta[:,:,2]+off+b[:,None,8,2]*h+b[:,None,9,2]*v)
    sim=4*h.astype(int)+2*v+a
    actual=frame[BITS].to_numpy(int)@[4,2,1]
    rows=[]
    for call in ["control","flat","mod","tv"]:
        use=(frame.CallType==call).to_numpy()
        for k in range(8):
            c=(sim[:,use]==k).sum(1)
            low,med,hi=np.quantile(c,[.025,.5,.975])
            rows.append(dict(call=call,state=f"{k:03b}",observed=(actual[use]==k).sum(),low=low,median=med,high=hi))
    pd.DataFrame(rows).to_csv(RESULTS/"q3_ppc.csv",index=False)


def supplements():
    source=PREVIOUS/"results"
    names={"paired_effects":"paired_effects", "hurdle_scenarios":"hurdle_scenarios",
           "cure_latency_scenarios":"aft_scenarios", "date_cv_secondary_scores":"secondary_cv",
           "ising_conditional_edges":"ising_edges"}
    for src,dest in names.items():
        shutil.copyfile(source/(src+".csv"),RESULTS/("q3_"+dest+".csv"))


def main():
    frame,folds=read_frames()
    primary=order_predictions(frame,folds)
    rows=cv(frame,folds,primary)
    paired_losses(rows)
    draws=full_predictions(frame)
    full_ppc(frame,draws)
    supplements()


if __name__=="__main__":
    main()
