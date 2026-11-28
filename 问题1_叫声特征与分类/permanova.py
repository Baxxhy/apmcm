"""Date-restricted permutation tests, effect sizes and acoustic audit."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from call_features import OUT, FEATURES, CLASSES, SEED, design


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    corrected = np.empty_like(p)
    corrected[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return corrected


def run():
    calls,x,y = design()
    dates,day = np.unique(calls.Date,return_inverse=True)
    rng = np.random.default_rng(SEED)
    boot = rng.multinomial(len(dates),np.full(len(dates),1/len(dates)),size=2000)
    labels = np.tile(y,(5000,1))
    for idx in [np.flatnonzero(day==k) for k in range(len(dates))]:
        labels[1:,idx] = rng.permuted(labels[1:,idx],axis=1)
    variables = ["Duration","F01","F02","Fpeak","Q25","Q50","Q75","PulseRate","Bandwidth","Asymmetry","DeltaF"]
    om, contrasts, audit = [],[],[]
    for name in variables:
        v = calls[name].to_numpy()
        groups = [c for c in range(3) if np.any(np.isfinite(v[y==c]))]
        for c in range(3):
            vals = v[(y==c)&np.isfinite(v)]
            row = dict(feature=name,call=CLASSES[c],n=len(vals),missing=int((y==c).sum()-len(vals)))
            if len(vals):
                q1,med,q3 = np.quantile(vals,[.25,.5,.75])
                row.update(mean=vals.mean(),sd=vals.std(ddof=1),median=med,q25=q1,q75=q3,min=vals.min(),
                           max=vals.max(),IQR_flags=int(((vals<q1-1.5*(q3-q1))|(vals>q3+1.5*(q3-q1))).sum()))
            audit.append(row)
        if len(groups)<2:
            continue
        valid = np.isfinite(v)
        w,yy=v[valid],y[valid]
        rank=stats.rankdata(w)
        test=stats.kruskal(*[w[yy==c] for c in groups])
        group_tables = [w[yy==c] for c in groups]
        # Structural subsets retain their original eligibility. PulseRate has
        # only 54 measured rows; its conditional test uses those dates/values.
        if valid.all():
            perm=labels
        else:
            perm=np.tile(yy,(5000,1))
            for k in np.unique(day[valid]):
                ix=np.flatnonzero(day[valid]==k)
                perm[1:,ix]=rng.permuted(perm[1:,ix],axis=1)
        scores=sum(np.sum((perm==c)*rank,axis=1)**2/len(sample) for c,sample in zip(groups,group_tables))
        bp=(1+(scores[1:]>=scores[0]-1e-8).sum())/len(scores)
        eps=(test.statistic-len(groups)+1)/(len(w)-len(groups))
        om.append([name,len(groups),len(w),test.statistic,test.pvalue,bp,eps])
        for a,b in combinations(groups,2):
            ia=np.flatnonzero((y==a)&valid);ib=np.flatnonzero((y==b)&valid)
            z=(rank[yy==a].mean()-rank[yy==b].mean())/np.sqrt(rank.var(ddof=1)*(1/len(ia)+1/len(ib)))
            comp=np.sign(v[ia,None]-v[None,ib])
            cross=np.zeros((len(dates),len(dates)))
            np.add.at(cross,(day[ia,None],day[None,ib]),comp)
            denom=(boot@np.bincount(day[ia],minlength=len(dates)))*(boot@np.bincount(day[ib],minlength=len(dates)))
            sampled=np.einsum("ni,ij,nj->n",boot,cross,boot)/np.where(denom,denom,np.nan)
            contrasts.append([name,CLASSES[a],CLASSES[b],z,2*stats.norm.sf(abs(z)),comp.mean(),
                              *np.nanquantile(sampled,[.025,.975]),np.isfinite(sampled).sum()])
    overall=pd.DataFrame(om,columns=["feature","groups","n","H","p","within_date_p","epsilon_squared_adj"])
    overall["Holm_p"]=holm(overall.p)
    overall["within_date_Holm_p"]=holm(overall.within_date_p)
    overall.to_csv(OUT/"omnibus.csv",index=False)
    pair=pd.DataFrame(contrasts,columns=["feature","first","second","Dunn_z","p","Cliff_delta",
                                         "date_boot_lo95","date_boot_hi95","valid_resamples"])
    pair["Holm_p"]=holm(pair.p)
    pair.to_csv(OUT/"contrasts.csv",index=False)
    pd.DataFrame(audit).to_csv(OUT/"acoustic_audit.csv",index=False)
    calls[FEATURES].corr(method="spearman").to_csv(OUT/"correlations.csv")
    pd.crosstab(calls.Date,calls.CallType).to_csv(OUT/"date_support.csv")
    counts=np.bincount(y)
    code=StandardScaler().fit_transform(x)
    total=np.sum(code**2)
    centers=np.stack([code[y==k].mean(0) for k in range(3)])
    radii=np.linalg.norm(code-centers[y],axis=1)*np.sqrt(counts[y]/(counts[y]-1))
    # H0 for dispersion uses the observed bias-adjusted distances to own
    # centroid. Permute radii against labels within recording date.
    pd.DataFrame(dict(row_id=np.arange(len(y)),date=calls.Date,call=calls.CallType,
                      adjusted_radius=radii)).to_csv(OUT/"dispersion_distances.csv",index=False)
    B=len(labels)
    f=np.empty(B);disp=np.empty(B);r2=np.empty(B)
    centered=radii-radii.mean()
    for i,labs in enumerate(labels):
        ss=sum((code[labs==k].sum(0)**2).sum()/counts[k] for k in range(3))
        f[i]=(ss/2)/((total-ss)/(len(y)-3))
        r2[i]=ss/total
        between=sum(centered[labs==k].sum()**2/counts[k] for k in range(3))
        disp[i]=(between/2)/((np.sum(centered**2)-between)/(len(y)-3))
    multi=[]
    for name,v,frac in [("PERMANOVA",f,r2[0]),("PERMDISP_bias_adjusted_centroid",disp,np.nan)]:
        multi.append([name,v[0],(1+(v[1:]>=v[0]-1e-10).sum())/B,B-1,frac])
    pd.DataFrame(multi,columns=["test","F","within_date_p","permutations","R_squared"]).to_csv(OUT/"multivariate.csv",index=False)
    naive=np.where(calls.F02.notna(),"tv",np.where(calls.PulseRate.notna(),"mod","flat"))
    pd.crosstab(calls.CallType,naive).reindex(index=CLASSES,columns=CLASSES).to_csv(OUT/"annotation_rule.csv")


if __name__=="__main__":
    run()
