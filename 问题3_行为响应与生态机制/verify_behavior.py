"""Independent arithmetic checks for the Q3 outputs."""
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import expit
from scipy.stats import binomtest, nbinom
from sklearn.metrics import log_loss
from intensity_survival import survival_summary
from ising_predict import BASIS, PATTERNS, RESULTS, ROOT, design, load_draws


def verify():
    raw=pd.read_csv(next((ROOT.parent/"data").glob("Data02*")))
    checks=[]
    def record(name,measured,tolerance):
        checks.append((name,measured,tolerance,measured<=tolerance))
    pair=pd.pivot(raw,index="expID",columns="Type",values="ResponseYesNo")
    counts=[int(((pair["call"]==i)&(pair.control==j)).sum()) for i,j in PATTERNS[:4,1:]]
    stored=pd.read_csv(RESULTS/"paired_effects.csv").iloc[0]
    record("paired 2x2 cells",float(np.abs(counts-stored[["neither","control_only","call_only","both"]].values).max()),0)
    record("paired risk difference",abs((pair["call"]-pair.control).mean()-stored.difference),1e-13)
    record("exact McNemar",abs(binomtest(counts[2],sum(counts[1:3])).pvalue-stored.mcnemar_exact),1e-30)
    y=raw[["HeadsUpYesNo","VocalYesNo","ApproachYesNo"]].values@[4,2,1]
    p,q=(np.bincount(y[raw.Type.eq(t)],minlength=8)/139 for t in ["call","control"])
    m=(p+q)/2
    js=sum(np.sum(a[a>0]*np.log2(a[a>0]/m[a>0])) for a in [p,q])/2
    record("JS divergence in bits",abs(js-pd.read_csv(RESULTS/"joint_js.csv").iloc[0].JS_bits),1e-12)
    with np.load(RESULTS/"ising_grid.npz") as g:
        grid=g["probability"]; record("complete grid simplex",float(abs(grid.sum(-1)-1).max()),2e-7)
        pdraw=load_draws();pts,wts=np.polynomial.hermite.hermgauss(31); errors=[]
        for ii in [3,501,930]:
            s=g["draw_index"][ii]
            for cc in range(4):
                f=pd.DataFrame([dict(CallType=g["calls"][cc],Context="commuting",Distance=100,Npenguins=8)])
                theta=design(f)[0]@pdraw["beta"][s]; sd=np.hypot(pdraw["group_sd"][s],(cc!=0)*pdraw["track_sd"][s])
                new=np.zeros(8)
                for pt,w in zip(pts,wts):
                    energy=BASIS@theta+PATTERNS.sum(1)*np.sqrt(2)*pt*sd
                    e=np.exp(energy-energy.max());new+=w*e/e.sum()/np.sqrt(np.pi)
                errors.append(abs(new-grid[ii,0,1,cc,19]).max())
        record("fresh 31-node marginal vs 13-node saved grid",max(errors),2e-4)
    max_rmst_error=0
    with np.load(RESULTS/"cure_aft_draws.npz") as fit:
        x=design(pd.DataFrame([dict(CallType="flat",Context="commuting",Distance=100,Npenguins=8)]))[0]
        for index in [2,300,800,1500,2900]:
            i=expit(x@fit["inc_beta"][index]);scale=np.exp(x@fit["time_beta"][index]);shape=fit["shape"][index]
            p60,mid,rmst=survival_summary(i,scale,shape)
            for j in range(3):
                val=quad(lambda t:1-i[j]+i[j]*np.exp(-(t/scale[j])**shape[j]),0,60)[0]
                max_rmst_error=max(max_rmst_error,abs(val-rmst[j]))
    record("RMST analytic vs direct survival integration",max_rmst_error,2e-6)
    # The upper atom contains the entire NB right tail; zero is removed before normalizing.
    errs=[]
    for mu in [4,12,45,72]:
        for phi in [.65,2.3,8]:
            prob=phi/(phi+mu);yval=np.arange(1,60)
            own=((yval*nbinom.pmf(yval,phi,prob)).sum()+60*nbinom.sf(59,phi,prob))/(1-nbinom.pmf(0,phi,prob))
            analytic=(mu*nbinom.cdf(58,phi+1,prob)+60*nbinom.sf(59,phi,prob))/(1-prob**phi)
            errs.append(abs(own-analytic))
    record("capped positive NB mean vs enumerated mass",max(errs),1e-10)
    dates=pd.read_csv(RESULTS/"date_fold_membership.csv")
    record("each raw trial appears in exactly one fold",len(set(range(len(raw))).symmetric_difference(dates.row))+dates.row.duplicated().sum(),0)
    record("date/paired-group crossings",int((dates.groupby("date").fold.nunique()>1).sum()+(dates.groupby("expID").fold.nunique()>1).sum()),0)
    jf=pd.read_csv(RESULTS/"date_cv_joint_predictions.csv"); scores=pd.read_csv(RESULTS/"date_cv_joint_scores.csv").set_index("model")
    errors=[]
    for name,sub in jf.groupby("model"):
        prob=sub[[f"p{i:03b}" for i in range(8)]].values
        errors.append(abs(log_loss(sub.code,prob,labels=range(8))-scores.loc[name,"joint_log_loss"]))
    record("held-out joint log loss recomputed",max(errors),1e-11)
    result=pd.DataFrame(checks,columns=["check","max_error","tolerance","pass"])
    result.to_csv(RESULTS/"independent_checks.csv",index=False)
    print(result.to_string(index=False))
    if not result["pass"].all(): raise SystemExit(1)


if __name__=="__main__":
    verify()
