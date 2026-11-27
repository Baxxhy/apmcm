from analysis import *
rng=np.random.default_rng(27)
z=StandardScaler().fit_transform(X)
blocks=list(d.groupby('Date').indices.values())
def statistics(labels):
    centers=np.array([z[labels==k].mean(0) for k in range(3)])
    residual=z-centers[labels]
    within=(residual**2).sum()
    between=(z**2).sum()-within
    radii=np.linalg.norm(residual,axis=1)
    return [between/2/(within/(len(z)-3)),stats.f_oneway(*(radii[labels==k] for k in range(3))).statistic]
observed=np.array(statistics(y));perm=[]
for _ in range(1999):
    labels=y.copy()
    for idx in blocks: labels[idx]=rng.permutation(y[idx])
    perm.append(statistics(labels))
pd.DataFrame({'test':['PERMANOVA','centroid dispersion permutation'],'F':observed,'p_date_blocked':(1+(perm>=observed).sum(0))/2000}).to_csv('multivariate.csv',index=False)
boot=[]
for rep in range(500):
    idx=np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])
    if len(np.unique(y[idx]))<3:continue
    zz=StandardScaler().fit_transform(X[idx])
    model=LogisticRegression(solver='saga',l1_ratio=1,max_iter=3000,random_state=26).fit(zz,y[idx])
    importance=np.ptp(model.coef_,axis=0)
    boot.append(importance)
boot=np.array(boot)
pd.DataFrame({'feature':features,'median_logit_span':np.median(boot,0),'lo':np.quantile(boot,.025,axis=0),'hi':np.quantile(boot,.975,axis=0),'top_fraction':(boot.argmax(1)[:,None]==np.arange(len(features))).mean(0)}).to_csv('bootstrap.csv',index=False)
