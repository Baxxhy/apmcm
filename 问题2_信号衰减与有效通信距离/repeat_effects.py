"""Conditional 10 x 10 crossed repeated-record design, supplementary to conservative main fit."""
import numpy as np
import pandas as pd
from scipy.special import logit
from weights import CALLS,CHANNELS,DIST,OUT,raw_data


def components(raw):
    """Balanced crossed-intercepts ANOVA with nonnegative moment variance estimates.

    Every retained row of a submitted rectangular block must contain all ten columns.
    Row and column identities are local aliases; neither is given a biological ID.
    """
    info=np.ones((3,3,3,7))
    rows=[]
    for c,j,b,k in np.ndindex(info.shape):
        values=raw[c,j,b,:,k].reshape(10,10)
        row_ok=np.isfinite(values)
        if np.any(row_ok.any(axis=1)!=row_ok.all(axis=1)):
            raise ValueError("Incomplete 10-by-10 rows; local balanced variance estimator inapplicable.")
        z=logit(values[row_ok.all(axis=1)])
        r,m=z.shape
        if min(r,m)<2:
            continue
        grand=z.mean()
        row=z.mean(axis=1)
        col=z.mean(axis=0)
        residual=z-row[:,None]-col[None,:]+grand
        ve=np.sum(residual**2)/((r-1)*(m-1))
        vr=max(0,m*np.sum((row-grand)**2)/(r-1)-ve)/m
        vc=max(0,r*np.sum((col-grand)**2)/(m-1)-ve)/r
        varmean=vr/r+vc/m+ve/(r*m)
        neff=(vr+vc+ve)/varmean if varmean>0 else 1
        info[c,j,b,k]=np.clip(neff,1,min(r,m))
        rows.append((CALLS[c],CHANNELS[j],b+1,DIST[k],r,m,vr,vc,ve,neff,info[c,j,b,k]))
    return info,pd.DataFrame(rows,columns="call channel assumed_template distance_m row_repeats column_repeats row_intercept_var column_intercept_var residual_var estimated_effective_n capped_effective_n".split())


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    _,table=components(raw_data())
    table.to_csv(OUT/"repeat_effects.csv",index=False)
