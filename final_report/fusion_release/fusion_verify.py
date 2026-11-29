"""Independent release checks on the original observations and exported model draws."""
from importlib.util import module_from_spec, spec_from_file_location
from itertools import permutations, product
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE / "results"
STATES = np.asarray(list(product([0,1], repeat=3)))
P8 = [f"p{k:03b}" for k in range(8)]


def external_verifier(file):
    spec = spec_from_file_location(file.stem+"_independent",file)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run()


def inputs():
    manifest = pd.read_csv(ROOT/"validation/source_data_hashes.csv")
    assert len(manifest)==11 and len(set(manifest.file))==11
    sha = {}
    for spec in manifest.itertuples(index=False):
        blob=(ROOT/"data"/spec.file).read_bytes()
        sha[spec.file]=hashlib.sha256(blob).hexdigest()
        assert sha[spec.file]==spec.sha256 and len(blob)==spec.bytes
    return sha


def classification():
    frame=pd.read_csv(next((ROOT/"data").glob("Data01*")))
    preds=pd.read_csv(OUT/"q1_classifier_predictions.csv")
    metrics=pd.read_csv(OUT/"q1_classifier_metrics.csv").set_index("model")
    foldmap=pd.read_csv(HERE/"inputs/acoustic_folds.csv")
    cn=["flat","mod","tv"]
    for model,g in preds.groupby("model"):
        g=g.sort_values("row_id")
        assert np.array_equal(g.row_id,frame.index) and np.array_equal(g.fold,foldmap.fold)
        assert np.array_equal(g.actual,frame.CallType) and np.array_equal(g.date,frame.Date)
        assert g.groupby("date").fold.nunique().eq(1).all()
        p=g[cn].to_numpy()
        assert np.allclose(p.sum(1),1) and (p>=0).all()
        y=np.asarray(cn)[p.argmax(1)]
        measures=[accuracy_score(g.actual,y),balanced_accuracy_score(g.actual,y),
                  f1_score(g.actual,y,average="macro"),log_loss(g.actual,p,labels=cn)]
        assert np.allclose(measures,metrics.loc[model,["accuracy","balanced_accuracy","macro_f1","log_loss"]])
        cm=pd.crosstab(g.actual,y).reindex(index=cn,columns=cn,fill_value=0)
        assert np.allclose(np.diag(cm)/cm.sum(axis=1),metrics.loc[model,cn])
    diagnostics=pd.read_csv(OUT/"q1_bayes_diagnostics.csv")
    assert len(diagnostics)==6 and diagnostics.divergences.sum()==0 and diagnostics.max_rhat.max()<1.01
    return {"recording_rows":len(frame),"folds":foldmap.fold.nunique(),"predictions":len(preds),"models":len(metrics)}


def score8(p,truth):
    onehot=np.eye(8)[truth]
    return [-np.log(p[np.arange(len(p)),truth]).mean(),((p-onehot)**2).sum(1).mean(),
            ((1-p[:,0]-(truth>0))**2).mean()]


def behavior():
    df=pd.read_csv(next((ROOT/"data").glob("Data02*")))
    folds=pd.read_csv(OUT/"q3_folds.csv")
    frozen=pd.read_csv(HERE.parent/"融合方案/date_folds.csv").set_index("date")
    pred=pd.read_csv(OUT/"q3_cv_predictions.csv")
    met=pd.read_csv(OUT/"q3_cv_scores.csv").query("subset=='all'").set_index(["scheme","model","target"])
    orders=pd.read_csv(OUT/"q3_order_predictions.csv")
    order_metrics=pd.read_csv(OUT/"q3_order_scores.csv").set_index(["scheme","order","interaction"])
    truth=df[["HeadsUpYesNo","VocalYesNo","ApproachYesNo"]].to_numpy(int)
    code=truth@[4,2,1]
    natural=df.CallType.ne("control")
    pairs=df.assign(natural=natural).groupby("expID").natural.agg(["sum","count"])
    assert len(pairs)==139 and (pairs["sum"]==1).all() and (pairs["count"]==2).all()
    x0=np.column_stack([*(df.CallType==s for s in ["flat","mod","tv"]),
                        df.Context=="commuting",df.Context=="searching",np.log(df.Distance/80),np.log(df.Npenguins/8)])
    max_refit=0.
    for scheme in ["published","regenerated"]:
        f=df.Date.map(frozen[scheme+"_fold"]).to_numpy()
        assert np.array_equal(f,folds[scheme]) and np.array_equal(folds.row,df.index)
        assert folds.groupby("expID")[scheme].nunique().eq(1).all() and folds.groupby("Date")[scheme].nunique().eq(1).all()
        seen=np.zeros(len(df),bool)
        empirical=np.zeros((len(df),8))
        for fold in range(1,6):
            train, test=f!=fold,f==fold
            seen[test]=df.loc[test,"PlaybackTrack"].isin(df.loc[train&natural,"PlaybackTrack"])
            for stim in df.CallType.unique():
                subgroup=df.CallType.eq(stim).to_numpy()
                count=np.bincount(code[train&subgroup],minlength=8)+.5
                empirical[test&subgroup]=count/count.sum()
            key=hashlib.sha256(np.flatnonzero(train).astype("<i4").tobytes()).hexdigest()[:16]
            for model in ("chain","ising"):
                with np.load(OUT/"q3_posteriors"/f"{model}_{key}.npz") as posterior:
                    assert np.array_equal(posterior["training_row"],np.flatnonzero(train))
                    assert set(posterior["tracks"])==set(df.loc[train&natural,"PlaybackTrack"])
        part=pred[pred.scheme==scheme]
        assert set(part.model)=={"chain","ising","ridge_chain","empirical"}
        for (model,target),g in part.groupby(["model","target"]):
            g=g.sort_values("row")
            assert np.array_equal(g.row,df.index) and np.array_equal(g.date,df.Date) and np.array_equal(g.code,code)
            assert np.array_equal(g.fold,f) and np.array_equal(g.track_seen,seen)
            p=g[P8].to_numpy()
            assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)
            assert np.allclose(score8(p,code),met.loc[(scheme,model,target),["joint_log_loss","brier_joint","brier_any"]])
            if model=="empirical":
                np.testing.assert_allclose(p,empirical,atol=1e-13)
            if target=="existing_track":
                new=part[(part.model==model)&(part.target=="new_track")].sort_values("row")[P8].to_numpy()
                np.testing.assert_allclose(p[~seen],new[~seen],atol=1e-12)
        for (order,ix),g in orders[orders.scheme==scheme].groupby(["order","interaction"]):
            g=g.sort_values("row")
            assert np.array_equal(g.row,df.index) and np.array_equal(g.fold,f) and np.array_equal(g.code,code)
            seq=["HVA".index(x) for x in order]
            x=np.column_stack([x0,x0[:,:3]*x0[:,5,None]]) if ix else x0
            probs=g[P8].to_numpy()
            np.testing.assert_allclose(probs.sum(1),1,atol=1e-12)
            np.testing.assert_allclose(score8(probs,code),order_metrics.loc[(scheme,order,ix),["joint_log_loss","brier_joint","brier_any"]])
            for fold in range(1,6):
                tr,te=f!=fold,f==fold
                p=np.ones((te.sum(),8))
                for j,k in enumerate(seq):
                    previous=seq[:j]
                    fitted=LogisticRegression(C=.5,max_iter=3000).fit(np.column_stack([x[tr],truth[tr][:,previous]]),truth[tr,k])
                    eta=np.broadcast_to((fitted.intercept_+x[te]@fitted.coef_[0,:x.shape[1]])[:,None],p.shape).copy()
                    if j:
                        eta+= (STATES[:,previous]@fitted.coef_[0,x.shape[1]:])[None,:]
                    p*=expit(eta*(2*STATES[:,k]-1))
                max_refit=max(max_refit,float(abs(p-probs[te]).max()))
    assert max_refit<1e-7
    min_moved=min(int((folds.published!=folds.regenerated.map(dict(zip(range(1,6),m)))).sum()) for m in permutations(range(1,6)))
    assert min_moved==88
    return {"pairs":len(pairs),"displaced_pairs_after_optimal_relabel":min_moved//2,"heldout_predictions":len(pred),
            "orders_independently_refitted":len(order_metrics),"order_prediction_vectors_checked":len(orders),"maximum_probability_error":max_refit}


def run(section=None):
    sections={"inputs":inputs,"classification":classification,"acoustics":lambda:external_verifier(HERE/"q12/verify.py"),
              "behavior":behavior,"decision":lambda:external_verifier(HERE/"verify_decisions.py")}
    outputs={}
    for name,method in sections.items():
        if not section or section==name:
            outputs[name]=method()
            print(f"Verified {name}",flush=True)
    if section is None:
        record={"status":"PASS","checks":outputs}
        (OUT/"fusion_verification.json").write_text(json.dumps(record,ensure_ascii=False,indent=2,default=lambda v:v.item())+"\n")
    return outputs


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section",choices=["inputs","classification","acoustics","behavior","decision"])
    run(parser.parse_args().section)
