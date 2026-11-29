"""Resolve the three acoustic test versions and preserve the reference randomizations."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f_oneway
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "final_report/fusion_release/results"
RAW = ["Duration","F01","Fpeak","Q25","Q50","Q75"]
DERIVED = ["Duration","F01","Fpeak","Q50","Bandwidth","Asymmetry"]
CALLS = ["flat","mod","tv"]


def restricted_labels(labels, dates, legacy):
    blocks = [np.flatnonzero(dates==d) for d in np.unique(dates)]
    count, seed = (1999,27) if legacy else (4999,20261128)
    rng = np.random.default_rng(seed)
    out = np.tile(labels,(count+1,1))
    if legacy:
        for i in range(1,len(out)):
            for group in blocks:
                out[i,group]=rng.permutation(labels[group])
    else:
        # The previous pipeline drew 2,000 date-bootstrap replicates before label permutations.
        # Preserve that RNG position to reproduce its two published feature specifications exactly.
        rng.multinomial(len(blocks),np.full(len(blocks),1/len(blocks)),size=2000)
        for group in blocks:
            out[1:,group]=rng.permuted(out[1:,group],axis=1)
    return out


def partition(data,labels):
    grouped=[data[labels==i] for i in range(3)]
    centers=np.array([group.mean(axis=0) for group in grouped])
    residuals=data-centers[labels]
    within=np.sum(residuals**2)
    total=np.sum(data**2)
    return (total-within)/2/(within/(len(labels)-3)), (total-within)/total, np.linalg.norm(residuals,axis=1)


def paired_tests(data,permutations,legacy):
    n=len(data)
    y=permutations[0]
    counts=np.bincount(y)
    f,r2,radius=partition(data,y)
    if not legacy:
        radius=radius*np.sqrt(counts[y]/(counts[y]-1))
    statistics=np.empty((len(permutations),2))
    for i,labels in enumerate(permutations):
        statistics[i,0],_,permuted_radius=partition(data,labels)
        r=permuted_radius if legacy else radius
        by=[r[labels==k] for k in range(3)]
        if legacy:
            statistics[i,1]=f_oneway(*by).statistic
        else:
            means=np.array([x.mean() for x in by])
            between=np.sum(counts*(means-r.mean())**2)
            within=np.sum((r-means[labels])**2)
            statistics[i,1]=(n-3)*between/(2*within)
    exceed=(statistics[1:] >= statistics[0]-(0 if legacy else 1e-10)).sum(axis=0)
    return statistics[0], (1+exceed)/len(permutations), r2


def run():
    calls=pd.read_csv(next((ROOT/"data").glob("Data01_*.csv")))
    calls["Bandwidth"]=calls.Q75-calls.Q25
    calls["Asymmetry"]=(calls.Q75+calls.Q25-2*calls.Q50)/calls.Bandwidth
    y=pd.Categorical(calls.CallType,categories=CALLS).codes.astype(int)
    dates=calls.Date.to_numpy()
    labels=restricted_labels(y,dates,False)
    old=restricted_labels(y,dates,True)
    rows=[]
    for version,features,draws,legacy in [
        ("raw6_primary",RAW,labels,False),("derived6_new",DERIVED,labels,False),
        ("derived6_legacy",DERIVED,old,True)]:
        z=StandardScaler().fit_transform(calls[features].to_numpy())
        observed,p,r2=paired_tests(z,draws,legacy)
        for i,test in enumerate(["PERMANOVA","PERMDISP"]):
            rows.append([version,test,observed[i],p[i],r2 if i==0 else np.nan,len(draws)-1,
                         27 if legacy else 20261128," ".join(features),
                         "recenter each permutation, unadjusted" if legacy else "fixed, size-corrected centroid radii",
                         len(calls),len(np.unique(dates))])
    pd.DataFrame(rows,columns=["version","test","F","p","R_squared","n_permutations","seed","features",
                               "dispersion_method","calls","dates"]).to_csv(OUT/"q1_permutation_tests.csv",index=False)
    labels=labels.astype(np.uint8)
    old=old.astype(np.uint8)
    np.savez_compressed(OUT/"q1_restricted_labels.npz",raw6_primary=labels,derived6_legacy=old)
    record=dict(classes=CALLS,raw_features=RAW,sensitivity_features=DERIVED,
                main_regime="standardization over all 108 calls, ddof=0; Euclidean distance; labels within recording date",
                source_csv_sha256=hashlib.sha256(next((ROOT/"data").glob("Data01_*.csv")).read_bytes()).hexdigest(),
                seed=20261128, permutation_label_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),
                leading_identity_row=True, bootstrap_rng_prelude=2000, n_permutations=4999)
    (OUT/"q1_permutation_manifest.json").write_text(json.dumps(record,indent=2),encoding="utf8")


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    run()
