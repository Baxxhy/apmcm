"""Identical date holdouts for all algorithms. Test observations never enter a fit."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from behavior_results import mixed_marginals, posterior, subset, table
from intensity_survival import MEASURES, hurdle_predict, survival_pars, survival_summary
from ising_predict import BEHAVIORS, CALLS, PATTERNS, RESULTS, ROOT, date_folds, predict
from model import distribution as legacy_chain


def ridge_design(frame):
    return np.column_stack([*(frame.CallType.eq(c).values for c in CALLS[1:]),
                frame.Context.eq("commuting"),frame.Context.eq("searching"),
                np.log(frame.Distance/80),np.log(frame.Npenguins/8)])


def ridge_chain(train,test,train_bits):
    x,xt=ridge_design(train),ridge_design(test)
    p=np.ones((len(test),8))
    for j in range(3):
        model=LogisticRegression(C=.5,max_iter=3000).fit(np.column_stack([x,train_bits[:,:j]]),train_bits[:,j])
        for k,pat in enumerate(PATTERNS):
            features=np.column_stack([xt,np.tile(pat[:j],(len(test),1))])
            p[:,k]*=model.predict_proba(features)[:,pat[j]]
    return p


def validate():
    raw=pd.read_csv(next((ROOT.parent/"data").glob("Data02*")))
    flags=raw[[b+"YesNo" for b in BEHAVIORS]].to_numpy(dtype=int)
    code=flags@np.array([4,2,1])
    joint=[]; marg=[]; timing=[]; intensity=[]; manifest=[]
    for fold,(itr,ite) in enumerate(date_folds(raw)):
        tr,te=raw.iloc[itr],raw.iloc[ite]
        assert set(tr.expID).isdisjoint(te.expID) and set(tr.Date).isdisjoint(te.Date)
        manifest.extend((int(i),fold,raw.Date[i],raw.expID[i]) for i in ite)
        def folded(name,step=4): return subset(posterior(f"{name}_datefold{fold}"),step)
        empirical=np.empty((len(te),8))
        for call in CALLS:
            counts=np.bincount(code[itr][tr.CallType.eq(call)],minlength=8)+.5
            empirical[te.CallType.eq(call)]=counts/counts.sum()
        joint_probs={"Ising":predict(folded("ising"),te).mean(0),
                     "previous_Bayesian_chain":legacy_chain(folded("chain"),te).mean(0),
                     "ridge_chain":ridge_chain(tr,te,flags[itr]),"empirical_by_call":empirical}
        for model,prob in joint_probs.items():
            assert np.max(abs(prob.sum(1)-1))<1e-8
            for idx,p in zip(ite,prob):
                joint.append([idx,fold,raw.Date[idx],raw.expID[idx],model,code[idx],*p])
        mixed=mixed_marginals(folded("mixed_response"),te).mean(0)
        pi,lam,k=survival_pars(folded("cure_aft"),te)
        p60,med,rmst=survival_summary(pi,lam,k)
        # The predictive conditional median is obtained from the posterior mixture CDF.
        low=np.zeros_like(p60[0]);high=np.full_like(low,60.)
        for _ in range(26):
            mid=(low+high)/2
            cdf=(pi*(-np.expm1(-(mid[None,:,:]/lam)**k))).mean(0)
            below=cdf<p60.mean(0)/2
            low=np.where(below,mid,low);high=np.where(below,high,mid)
        cond=(low+high)/2
        for j,beh in enumerate(BEHAVIORS):
            for name,p in [("mixed_logistic",mixed[:,j]),("Ising",(joint_probs["Ising"]@PATTERNS)[:,j])]:
                marg.extend([idx,fold,name,beh,flags[idx,j],pp] for idx,pp in zip(ite,p))
            observed=te[beh+"Latency"].to_numpy()
            positive=flags[ite,j].astype(bool)
            t=np.where(positive,observed,60)
            train_times=tr.loc[flags[itr,j].astype(bool),beh+"Latency"].values
            empirical_rates=tr.groupby("CallType")[beh+"YesNo"].agg(["sum","size"])
            rate=te.CallType.map((empirical_rates["sum"]+.5)/(empirical_rates["size"]+1)).values
            for name,rate60,tm,wait in [("cure_AFT",p60[:,:,j].mean(0),cond[:,j],rmst[:,:,j].mean(0)),
                     ("call_incidence_pooled_time",rate,np.full(len(te),np.median(train_times)),
                         rate*train_times.mean()+(1-rate)*60)]:
                for i,idx in enumerate(ite):
                    timing.append([idx,fold,beh,name,int(positive[i]),t[i],rate60[i],tm[i],wait[i]])
            yy=np.where(positive,te[MEASURES[j]],0)
            models=["hurdle","hurdle_poisson"] if j==1 else ["hurdle"]
            for name in models:
                p,m,pr=hurdle_predict(folded(name,12),te,j,name=="hurdle_poisson",yy)
                for i,idx in enumerate(ite):
                    intensity.append([idx,fold,beh,name,yy[i],p[:,i].mean(),(p*m)[:,i].mean(),pr[:,i].mean()])
    table(manifest,"row fold date expID","date_fold_membership")
    cols=["row","fold","date","expID","model","code"]+[f"p{k:03b}" for k in range(8)]
    # Standard formatting mini-language encodes binary patterns with leading zeros.
    jf=pd.DataFrame(joint,columns=cols)
    jf.to_csv(RESULTS/"date_cv_joint_predictions.csv",index=False)
    summary=[];calibration=[];sets=[];losses=[]
    for model,g in jf.groupby("model"):
        p=g.iloc[:,6:].values; code=g.code.to_numpy(dtype=int); any_y=code>0; any_p=1-p[:,0]
        summary.append([model,-np.log(p[np.arange(len(g)),code]).mean(),
                        np.mean((any_p-any_y)**2),((p-np.eye(8)[code])**2).sum(1).mean()])
        losses.append(pd.DataFrame({"row":g.row,"date":g.date,"model":model,
                                    "log_loss":-np.log(p[np.arange(len(g)),code]),
                                    "brier_any":(any_p-any_y)**2}))
        order=np.argsort(-p,axis=1,kind="stable")
        cumulative=np.cumsum(np.take_along_axis(p,order,axis=1),axis=1)
        rank=np.argmax(order==code[:,None],axis=1)
        for level in [.80,.90,.95]:
            last=np.argmax(cumulative>=level,axis=1)
            sets.append([model,level,np.mean(rank<=last),np.mean(last+1),len(g)])
        for bin_id in range(5):
            mask=np.minimum((any_p*5).astype(int),4)==bin_id
            if mask.any(): calibration.append([model,bin_id/5,(bin_id+1)/5,int(mask.sum()),any_p[mask].mean(),any_y[mask].mean()])
    table(summary,"model joint_log_loss brier_any brier_joint","date_cv_joint_scores")
    table(calibration,"model left right n predicted_any observed_any","date_cv_calibration")
    table(sets,"model nominal_mass observed_coverage mean_number_of_patterns n","date_cv_prediction_sets")
    all_loss=pd.concat(losses,ignore_index=True)
    comparisons=[];rng=np.random.default_rng(796)
    for metric in ["log_loss","brier_any"]:
        wide=all_loss.pivot(index=["date","row"],columns="model",values=metric)
        for other in sorted(set(wide.columns)-{"Ising"}):
            diff=(wide.Ising-wide[other]).groupby("date").agg(["sum","size"])
            samples=rng.integers(len(diff),size=(2000,len(diff)))
            boot=diff["sum"].values[samples].sum(1)/diff["size"].values[samples].sum(1)
            comparisons.append([metric,other,diff["sum"].sum()/diff["size"].sum(),*np.quantile(boot,[.025,.975])])
    table(comparisons,"metric reference Ising_minus_reference lo_date_bootstrap hi_date_bootstrap","date_cv_joint_comparisons")
    mm=pd.DataFrame(marg,columns="row fold model behavior observed predicted".split())
    mm.to_csv(RESULTS/"date_cv_behavior_predictions.csv",index=False)
    tt=pd.DataFrame(timing,columns="row fold behavior model event observed_clipped p60 event_median rmst".split())
    tt.to_csv(RESULTS/"date_cv_latency_predictions.csv",index=False)
    ii=pd.DataFrame(intensity,columns="row fold behavior model observed p_positive expected predictive_mass".split())
    ii.to_csv(RESULTS/"date_cv_intensity_predictions.csv",index=False)
    other=[]
    for (model,beh),g in mm.groupby(["model","behavior"]):
        other.append([model,beh,"brier_incidence",len(g),np.mean((g.predicted-g.observed)**2)])
    for (model,beh),g in tt.groupby(["model","behavior"]):
        events=g.event.eq(1)
        other.extend([[model,beh,"conditional_median_MAE_s",int(events.sum()),
                       abs(g.event_median[events]-g.observed_clipped[events]).mean()],
                      [model,beh,"brier_60s",len(g),np.mean((g.p60-g.event)**2)],
                      [model,beh,"RMST_prediction_RMSE_s",len(g),np.sqrt(np.mean((g.rmst-g.observed_clipped)**2))]])
    for (model,beh),g in ii.groupby(["model","behavior"]):
        other.extend([[model,beh,"intensity_log_loss",len(g),-np.log(np.maximum(g.predictive_mass,1e-300)).mean()],
                      [model,beh,"intensity_MAE",len(g),abs(g.observed-g.expected).mean()]])
    table(other,"model behavior metric n value","date_cv_secondary_scores")


if __name__=="__main__":
    validate()
