"""Recalculate key first-question results independently from raw rows and saved predictions."""
import json
import hashlib
import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from scipy.special import expit
from scipy.stats import kruskal, mannwhitneyu
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss
from call_features import ROOT, OUT, CLASSES


def run():
    src=next((ROOT.parent/"data").glob("Data01_*.csv"))
    d=pd.read_csv(src)
    outcomes={}
    def check(name,okay):
        outcomes[name]=bool(okay)
        if not okay:
            raise ValueError(name)
    check("108 calls and sixteen dates",len(d)==108 and d.Date.nunique()==16)
    check("ordered positive quartiles",((d.Q25>0)&(d.Q25<=d.Q50)&(d.Q50<=d.Q75)&(d.Q75>d.Q25)).all())
    check("structural F02 eligibility",np.array_equal(d.F02.notna(),d.CallType=="tv"))
    check("documented pulse measurements",d.groupby("CallType").PulseRate.count().reindex(CLASSES).tolist()==[0,34,20])
    check("no duplicate complete rows",int(d.duplicated().sum())==0)
    om=pd.read_csv(OUT/"omnibus.csv").set_index("feature")
    kw=kruskal(*[d[d.CallType==n].Fpeak for n in CLASSES])
    check("peak frequency omnibus",np.isclose(kw.statistic,om.loc["Fpeak","H"]))
    g1,g2=d[d.CallType=="flat"].Fpeak,d[d.CallType=="mod"].Fpeak
    cliff=2*mannwhitneyu(g1,g2).statistic/(len(g1)*len(g2))-1
    expected=pd.read_csv(OUT/"contrasts.csv").query("feature=='Fpeak' and first=='flat' and second=='mod'").iloc[0]
    check("peak frequency Cliff delta",np.isclose(cliff,expected.Cliff_delta))
    annotation=np.select([d.F02.notna(),d.PulseRate.notna()],["tv","mod"],default="flat")
    check("annotation-only rule",int((d.CallType==annotation).sum())==102)
    oof=pd.read_csv(OUT/"held_date_predictions.csv")
    scores=pd.read_csv(OUT/"metrics.csv").set_index("model")
    matrix=pd.read_csv(OUT/"confusion.csv")
    for name,grp in oof.groupby("model"):
        g=grp.sort_values("row_id")
        check(f"{name}: all rows and dates",len(g)==len(d) and g.row_id.is_unique and np.array_equal(g.held_date,d.Date))
        pr=g[CLASSES].to_numpy()
        pred=np.array(CLASSES)[pr.argmax(axis=1)]
        rec=[accuracy_score(d.CallType,pred),balanced_accuracy_score(d.CallType,pred),
             f1_score(d.CallType,pred,average="macro"),log_loss(d.CallType,pr,labels=CLASSES)]
        check(f"{name}: metrics independently recomputed",np.allclose(rec,scores.loc[name,["Accuracy","Balanced_Accuracy","Macro_F1","Log_Loss"]]))
        check(f"{name}: confusion",np.array_equal(confusion_matrix(d.CallType,pred,labels=CLASSES),matrix[matrix.model==name][CLASSES].to_numpy()))
    # Reconstruct the classifier predictions from independent per-feature values on disk.
    sh=pd.read_csv(OUT/"shap_values.csv")
    vals=sh.groupby(["row_id","class"]).agg(phi=("SHAP","sum"),base=("background_probability","first"))
    reconstruction=(vals.phi+vals.base).unstack()[CLASSES]
    actual=oof[oof.model=="Elastic Net gates"].sort_values("row_id")[CLASSES].to_numpy()
    check("SHAP reproduces OOF model probabilities",np.allclose(reconstruction,actual,atol=1e-10))
    diag=pd.read_csv(OUT/"bayes_diagnostics.csv")
    check("all 17 four-chain fits meet diagnostics",len(diag)==17 and (diag.chains==4).all() and diag.max_Rhat.max()<=1.01 and diag.divergences.sum()==0 and diag.max_depth_hits.sum()==0 and min(diag.min_bulk_ESS.min(),diag.min_tail_ESS.min())>=400)
    data=np.load(OUT/"gate_posterior.npz")
    ps=data["beta"]
    check("posterior labels and samples",ps.shape[1:]==(6,2) and len(ps)>=4000 and np.array_equal(data["classes"],CLASSES))
    # Newton–Cotes-free quadrature order check on full-data posterior (mean feature profile).
    draw=data["intercept"]; sigma=data["sigma_day"]
    def integrate(order):
        x,w=hermgauss(order)
        return sum(v*expit(draw+np.sqrt(2)*r*sigma) for r,v in zip(x,w))/np.sqrt(np.pi)
    quadrature_delta=np.max(np.abs(integrate(18).mean(0)-integrate(36).mean(0)))
    check("new-date predictive quadrature agrees to 1e-5",quadrature_delta<1e-5)
    with (OUT/"verification.json").open("w") as f:
        json.dump(dict(input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),checks=outcomes,
                       mean_profile_quadrature_delta=float(quadrature_delta)),f,indent=2,ensure_ascii=False)


if __name__=="__main__":
    run()
