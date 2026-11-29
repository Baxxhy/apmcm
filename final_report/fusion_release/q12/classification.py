"""Raw-feature inference and out-of-date classification on the published recording-day folds."""
from itertools import combinations
from pathlib import Path
import logging
import os
import shutil
import tempfile

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel
from scipy.special import softmax
from scipy.stats import kruskal, mannwhitneyu, rankdata
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RELEASE = Path(__file__).resolve().parents[1]
ROOT, OUT = RELEASE.parents[1], RELEASE / "results"
FEATURES = ["Duration", "F01", "Fpeak", "Q25", "Q50", "Q75"]
CALLS = ["flat", "mod", "tv"]
SEED = 20261126


def holm(series):
    p = series.to_numpy()
    order = p.argsort()
    result = np.empty(len(p))
    result[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return result


def univariate(frame, y):
    rng = np.random.default_rng(SEED)
    days = list(frame.groupby("Date").indices.values())
    rows = []
    counts = np.bincount(y)
    for feature in FEATURES:
        v = frame[feature].to_numpy()
        stat = kruskal(*(v[y == i] for i in range(3)))
        ranks = rankdata(v)
        def score(groups):
            return np.sum(np.bincount(groups, weights=ranks)**2 / counts)
        observed = score(y)
        hits = 0
        for _ in range(4999):
            perm = y.copy()
            for ids in days:
                perm[ids] = rng.permutation(y[ids])
            hits += score(perm) >= observed - 1e-10
        rows.append((feature, "KW", "all", stat.statistic, stat.pvalue, (1+hits)/5000,
                     (stat.statistic - 2)/(len(v)-3)))
    for feature in FEATURES + ["PulseRate"]:
        for a, b in combinations(range(3), 2):
            va, vb = [frame.loc[y==k,feature].dropna() for k in (a,b)]
            if min(len(va),len(vb)) == 0:
                continue
            stat = mannwhitneyu(va,vb,alternative="two-sided")
            rows.append((feature,"MWU",f"{CALLS[a]}-{CALLS[b]}",stat.statistic,stat.pvalue,np.nan,
                         2*stat.statistic/(len(va)*len(vb))-1))
    tests = pd.DataFrame(rows, columns=["feature","test","contrast","statistic","p","within_day_p","effect"])
    tests["holm"] = tests.groupby("test").p.transform(holm)
    overall = tests.test.eq("KW")
    tests.loc[overall, "day_holm"] = holm(tests.loc[overall, "within_day_p"])
    tests.to_csv(OUT/"q1_univariate.csv",index=False)
    names = FEATURES + ["F02","PulseRate"]
    grouped = frame.groupby("CallType")[names]
    summary = grouped.agg(["count","mean","std","median",lambda s:s.quantile(.25),lambda s:s.quantile(.75)]).stack(0,future_stack=True)
    summary.columns = ["n","mean","sd","median","q25","q75"]
    summary.index.names = ["call","feature"]
    summary.to_csv(OUT/"q1_descriptive.csv")


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    logging.getLogger("cmdstanpy").disabled = True
    frame = pd.read_csv(next((ROOT/"data").glob("Data01*")))
    frozen = pd.read_csv(RELEASE/"inputs/acoustic_folds.csv")
    assert np.array_equal(frozen.row_id,frame.index) and np.array_equal(frozen.date,frame.Date)
    assert np.array_equal(frozen.actual,frame.CallType) and frozen.groupby("date").fold.nunique().max()==1
    x, y = frame[FEATURES].to_numpy(), np.searchsorted(CALLS,frame.CallType)
    univariate(frame,y)
    baselines = {"prior":DummyClassifier(strategy="prior"),"ridge":make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)),
                 "shrinkage_LDA":make_pipeline(StandardScaler(),LinearDiscriminantAnalysis(solver="lsqr",shrinkage="auto")),
                 "random_forest":RandomForestClassifier(n_estimators=300,min_samples_leaf=4,max_features=.8,random_state=SEED)}
    records, diagnostics = [], []
    source = next(ROOT.glob("问题1*/calls.stan"))
    with tempfile.TemporaryDirectory() as tmp:
        stan_path = Path(tmp)/"calls.stan"
        shutil.copyfile(source,stan_path)
        # Set APMCM_STAN_CALLS only when reusing a local executable built from this source.
        stan = CmdStanModel(stan_file=str(stan_path),exe_file=os.environ.get("APMCM_STAN_CALLS"))
        for fold in [*sorted(frozen.fold.unique()), 0]:
            train = frozen.fold.ne(fold).to_numpy()
            test = ~train if fold else train
            scale = StandardScaler().fit(x[train])
            if fold:
                models = {n:clone(m).fit(x[train],y[train]).predict_proba(x[test]) for n,m in baselines.items()}
            z = scale.transform(x[train])
            fit = stan.sample(data=dict(N=len(z),P=z.shape[1],X=z,y=y[train]+1),chains=4,parallel_chains=4,
                              iter_warmup=1000,iter_sampling=1000,seed=SEED+int(fold),show_progress=False,
                              output_dir=str(Path(tmp)/f"fold{fold}"))
            a,b = fit.stan_variable("a"),fit.stan_variable("b")
            logits = scale.transform(x[test])@b + a[:,None,:]
            p = softmax(np.concatenate([np.zeros((*logits.shape[:2],1)),logits],axis=-1),axis=-1)
            summary = fit.summary().drop(index="lp__")
            diagnostics.append([fold,summary.R_hat.max(),summary.ESS_bulk.min(),summary.ESS_tail.min(),
                                fit.method_variables()["divergent__"].sum()])
            if fold:
                models["Bayesian_multinomial"] = p.mean(axis=0)
                for name,probs in models.items():
                    for ix,pi in zip(np.flatnonzero(test),probs):
                        records.append([ix,frame.Date[ix],fold,name,CALLS[y[ix]],*pi])
            else:
                rows = []
                for i,f in enumerate(FEATURES):
                    for j,c in enumerate(CALLS[1:]):
                        draws = b[:,i,j]
                        rows.append([f,c,np.median(draws),*np.quantile(draws,[.025,.975]),(draws>0).mean()])
                pd.DataFrame(rows,columns=["feature","vs_flat","median","low","high","pr_positive"]).to_csv(OUT/"q1_bayes_coefficients.csv",index=False)
                rep = (np.random.default_rng(SEED).random(p.shape[:2])[:,:,None] > p.cumsum(axis=-1)).sum(-1)
                ppc = [[c,(y==i).sum(),*np.quantile((rep==i).sum(1),[.025,.5,.975])] for i,c in enumerate(CALLS)]
                pd.DataFrame(ppc,columns=["call","observed","lo","median","hi"]).to_csv(OUT/"q1_bayes_ppc.csv",index=False)
                np.savez_compressed(OUT/"q1_bayes_full.npz",a=a,b=b,mean=scale.mean_,scale=scale.scale_,features=FEATURES)
    preds=pd.DataFrame(records,columns=["row_id","date","fold","model","actual",*CALLS])
    preds.to_csv(OUT/"q1_classifier_predictions.csv",index=False)
    metrics, matrices = [], []
    for model,g in preds.groupby("model",sort=False):
        probs=g[CALLS].to_numpy()
        pred=np.asarray(CALLS)[probs.argmax(1)]
        cm=confusion_matrix(g.actual,pred,labels=CALLS)
        metrics.append([model,accuracy_score(g.actual,pred),balanced_accuracy_score(g.actual,pred),f1_score(g.actual,pred,average="macro"),
                        log_loss(g.actual,probs,labels=CALLS),*(cm.diagonal()/cm.sum(1))])
        matrices.extend([model,c,*row] for c,row in zip(CALLS,cm))
    pd.DataFrame(metrics,columns=["model","accuracy","balanced_accuracy","macro_f1","log_loss",*CALLS]).to_csv(OUT/"q1_classifier_metrics.csv",index=False)
    pd.DataFrame(matrices,columns=["model","actual",*CALLS]).to_csv(OUT/"q1_confusions.csv",index=False)
    pd.DataFrame(diagnostics,columns=["fold_0_full","max_rhat","min_bulk_ess","min_tail_ess","divergences"]).to_csv(OUT/"q1_bayes_diagnostics.csv",index=False)


if __name__=="__main__":
    run()
