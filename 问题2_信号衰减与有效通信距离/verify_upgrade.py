"""Independent recomputation directly from raw CSV and exported posterior arrays."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def main():
    root=Path(__file__).resolve().parent
    out=root/"results"
    blocks=[]
    nraw=0
    for number in range(3,12):
        call=(number-3)%3
        channel=(number-3)//3
        file,=(root.parent/"data").glob(f"Data{number:02}_*.csv")
        mat=pd.read_csv(file)
        nraw+=int(mat.notna().sum().sum())
        for t in range(3):
            for distance,mean in mat.iloc[t*100:(t+1)*100].mean().items():
                blocks.append((call,t,distance,channel,mean))
    x=pd.DataFrame(blocks,columns=["c","b","d","j","y"]).pivot(index=["c","b","d"],columns="j",values="y")
    corr=x.corr().abs()
    critic=x.std()*(1-corr).sum()
    prob=x/x.sum()
    entropy=1+(prob*np.log(prob)).sum()/np.log(len(prob))
    comb=np.sqrt(critic/critic.sum()*entropy/entropy.sum())
    w=(comb/comb.sum()).to_numpy()
    with np.load(out/"propagation_posterior.npz") as f:
        mu=f["mu"]; fid=f["fidelity"];grid=f["distance_m"]; calls=f["calls"]
        assert mu.shape==(len(fid),3,3,len(grid)) and np.all((mu>0)&(mu<1))
        assert np.all(np.diff(mu,axis=-1)<=1e-6)
        weight_error=float(np.max(np.abs(w-f["weights"])))
        assert weight_error<1e-10 and np.max(abs(f["weight_draws"].sum(axis=1)-1))<2e-6
        f_check=np.prod(mu.astype(float)**w[None,None,:,None],axis=2)
        fusion_error=float(np.max(abs(f_check-fid)))
        assert fusion_error<2e-6
    summary=pd.read_csv(out/"effective_ranges.csv")
    summary=summary[summary.rule=="combined"]
    boundary_error=0
    for c,call in enumerate(calls):
        for tau in [.5,.6,.7]:
            # Independent inverse interpolation on all monotone curves (0 = absent).
            r=np.array([np.interp(tau,curve[::-1],grid[::-1],left=grid[-1],right=0.)
                        for curve in f_check[:,c]])
            row=summary[(summary.call==call)&(summary.threshold==tau)].iloc[0]
            boundary_error=max(boundary_error,float(np.max(abs(np.quantile(r,[.025,.5,.975])-row[["low_m","median_m","high_m"]].to_numpy(float)))))
    assert boundary_error<.002
    auc=pd.read_csv(out/"auc.csv").query("rule=='combined'").set_index("call")
    areas=((f_check[:,:,1:]+f_check[:,:,:-1])/2*np.diff(grid)).sum(axis=2)
    auc_error=max(np.max(np.abs(np.quantile(areas[:,c],[.025,.5,.975])-auc.loc[call,["auc_lo_m","auc_median_m","auc_hi_m"]].to_numpy(float))) for c,call in enumerate(calls))
    assert auc_error<.001
    validation=pd.read_csv(out/"held_distance_predictions.csv")
    assert len(validation)==315 and not validation.duplicated(["model","call","channel","distance_m"]).any()
    scores=pd.read_csv(out/"model_comparison.csv").set_index("model")
    for model,v in validation.groupby("model"):
        assert abs(np.sqrt(((v.observed-v.predicted)**2).mean())-scores.loc[model,"cell_mean_rmse"])<1e-10
    d=pd.read_csv(out/"stan_diagnostics.csv")
    baseline=pd.read_csv(out/"baseline_diagnostics.csv")
    assert len(d)==9 and len(baseline)==14
    assert all(z.divergences.sum()==0 and z.depth_hits.sum()==0 and z.max_rhat.max()<1.01 for z in [d,baseline])
    result={"raw_values":nraw,"template_cells":len(x),"exported_draws":len(fid),
            "validation_records":len(validation),"stan_fits_checked":len(d)+len(baseline),
            "max_weight_error":weight_error,"max_fusion_error":fusion_error,
            "max_range_quantile_error_m":boundary_error,"max_auc_quantile_error_m":float(auc_error)}
    (out/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
