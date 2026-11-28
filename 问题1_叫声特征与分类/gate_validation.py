"""Summarize out-of-date performance, clustered uncertainty, reliability and ablations."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
from call_features import OUT, FEATURES, CLASSES, SEED, design, datesplits
from two_stage import tune, GatedModel


def metrics(truth,p):
    conf=np.zeros((3,3),int)
    np.add.at(conf,(truth,p.argmax(1)),1)
    tp=np.diag(conf)
    support=conf.sum(1)
    recall=np.divide(tp,support,out=np.full(3,np.nan),where=support>0)
    denom=support+conf.sum(0)
    f1=np.divide(2*tp,denom,out=np.full(3,np.nan),where=denom>0)
    ll=-np.log(p[np.arange(len(truth)),truth].clip(1e-15,1)).mean()
    return np.r_[tp.sum()/len(truth),recall.mean(),f1.mean(),ll,
                 ((p-np.eye(3)[truth])**2).sum(1).mean(),recall],conf


METRICS=["Accuracy","Balanced_Accuracy","Macro_F1","Log_Loss","Brier","Recall_Flat","Recall_Modulated","Recall_Two_voice"]


def run():
    calls,x,y=design()
    oof=pd.concat([pd.read_csv(OUT/f) for f in ["classical_oof.csv","bayes_oof.csv"]],ignore_index=True)
    oof.to_csv(OUT/"held_date_predictions.csv",index=False)
    bydate=list(calls.groupby("Date").indices.values())
    rng=np.random.default_rng(SEED)
    resamples=[np.concatenate([bydate[i] for i in ids]) for ids in rng.integers(len(bydate),size=(2000,len(bydate)))]
    scores,intervals,confusions,folds,calibration,gates=[],[],[],[],[],[]
    for name,g in oof.groupby("model"):
        g=g.sort_values("row_id")
        assert np.array_equal(g.row_id,np.arange(len(y)))
        assert np.array_equal(g.actual,calls.CallType) and np.array_equal(g.held_date,calls.Date)
        p=g[CLASSES].to_numpy()
        assert np.allclose(p.sum(axis=1),1) and np.min(p)>=0
        vector,conf=metrics(y,p)
        scores.append([name,*vector])
        for j,klass in enumerate(CLASSES):
            confusions.append([name,klass,*conf[j]])
            for b in range(5):
                ix=(np.minimum((p[:,j]*5).astype(int),4)==b)
                if ix.any():
                    calibration.append([name,klass,b/5,(b+1)/5,ix.sum(),p[ix,j].mean(),(y[ix]==j).mean()])
        boot=np.stack([metrics(y[idx],p[idx])[0] for idx in resamples])
        for k,label in enumerate(METRICS):
            intervals.append([name,label,vector[k],*np.nanquantile(boot[:,k],[.025,.975]),np.isfinite(boot[:,k]).sum()])
        for d,tr,te in datesplits(calls):
            vals,c=metrics(y[te],p[te])
            folds.append([name,d,len(te),*c.sum(1),*vals])
        for gate,mask,target,pr in [("tv_vs_single",np.ones(len(y),bool),y==2,p[:,2]),
                                    ("mod_vs_flat",y!=2,y==1,p[:,1]/np.clip(p[:,0]+p[:,1],1e-15,1))]:
            gates.append([name,gate,mask.sum(),roc_auc_score(target[mask],pr[mask]),
                          log_loss(target[mask],pr[mask],labels=[False,True])])
    pd.DataFrame(scores,columns=["model",*METRICS]).to_csv(OUT/"metrics.csv",index=False)
    pd.DataFrame(confusions,columns=["model","actual",*CLASSES]).to_csv(OUT/"confusion.csv",index=False)
    pd.DataFrame(intervals,columns=["model","metric","estimate","date_boot_lo95","date_boot_hi95","valid"]).to_csv(OUT/"cluster_intervals.csv",index=False)
    pd.DataFrame(folds,columns=["model","date","n","n_flat","n_mod","n_tv",*METRICS]).to_csv(OUT/"by_date.csv",index=False)
    pd.DataFrame(calibration,columns=["model","class","bin_lo","bin_hi","n","mean_forecast","observed_fraction"]).to_csv(OUT/"calibration.csv",index=False)
    pd.DataFrame(gates,columns=["model","gate","n","AUC","binary_log_loss"]).to_csv(OUT/"binary_gates.csv",index=False)
    shap=pd.read_csv(OUT/"shap_values.csv").assign(abs_shap=lambda d:d.SHAP.abs())
    byclass=shap.groupby(["feature","class"]).abs_shap.mean().unstack().reindex(FEATURES)
    byclass["mean_absolute_SHAP"]=byclass.mean(axis=1)
    impacts=pd.read_csv(OUT/"oof_permutation.csv").pivot(index="row_id",columns="feature",values="permutation_loss_increase")[FEATURES]
    matrix=impacts.to_numpy()
    boot=np.stack([matrix[idx].mean(0) for idx in resamples])
    byclass["permutation_loss_increase"]=matrix.mean(0)
    byclass["date_boot_lo95"],byclass["date_boot_hi95"]=np.quantile(boot,[.025,.975],axis=0)
    byclass["permutation_rank1_frequency"]=np.equal(boot.argmax(1)[:,None],np.arange(len(FEATURES))).mean(0)
    base=oof[oof.model=="Elastic Net gates"].sort_values("row_id")[CLASSES].to_numpy()
    base_loss=-np.log(base[np.arange(len(y)),y])
    for j,f in enumerate(FEATURES):
        reduced=np.delete(x,j,axis=1)
        probabilities=np.empty_like(base)
        for date,tr,te in datesplits(calls):
            (c,r),_=tune(reduced[tr],y[tr],calls.Date.to_numpy()[tr])
            m=GatedModel(strength=c,l1_ratio=r).fit(reduced[tr],y[tr])
            probabilities[te]=m.predict_proba(reduced[te])
        diff=-np.log(probabilities[np.arange(len(y)),y])-base_loss
        byclass.loc[f,"ablation_log_loss_increase"]=diff.mean()
        si=np.quantile([diff[idx].mean() for idx in resamples],[.025,.975])
        byclass.loc[f,["ablation_lo95","ablation_hi95"]]=si
    byclass.to_csv(OUT/"feature_importance.csv")


if __name__=="__main__":
    run()
