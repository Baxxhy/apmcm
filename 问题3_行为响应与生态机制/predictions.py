from model import *
rng=np.random.default_rng(702)
def draws(tag):return dict(np.load(root/(tag+'.npz')))
def interval(x):return np.quantile(x,[.025,.5,.975])
def summary(rows,cols,file):
    frame=pd.DataFrame(rows,columns=cols.split()+['lo','median','hi'])
    frame.to_csv(root/(file+'.csv'),index=False)
    return frame
def scenario(c,ctx,dist,size):return pd.DataFrame(dict(CallType=[c],Context=[ctx],Distance=[dist],Npenguins=[size]))
def outcomes(p):
    return np.column_stack([1-p[:,0],p@patterns,(p[:,patterns.sum(1)>=2]).sum(1)])
labels=['Any',*beh,'Multiple']
if __name__=='__main__':
    main=draws('main');tf=draws('latency');alt=draws('latency_alt')
    joint=[]; probs=[]; latency=[];contrast=[]; curves=[]; params=[]
    for tag in ['main','tight','simple','latency','latency_alt']:
        f=draws(tag)
        for j,b in enumerate(beh):
            for k,n in enumerate(names[:f['b'].shape[1]]):
                if k in [12,14] and j==0 or k in [13,15] and j!=2: continue
                params.append([tag,b,n,*interval(f['b'][:,k,j])])
    summary(params,'model behavior coefficient','coefficients')
    for ctx,dist,size in product(contexts,[50,100,150],[2,8,20]):
        ps={}
        for c in types:
            row=scenario(c,ctx,dist,size)
            p=distribution(main,row)[:,0,:];ps[c]=p
            for l,val in zip(labels,outcomes(p).T):probs.append([ctx,dist,size,c,l,*interval(val)])
            if size!=8:continue
            for code,val in enumerate(p.T):joint.append([ctx,dist,c,format(code,'03b'),*interval(val)])
            for j,b in enumerate(beh):
                xx=design(row,j,np.zeros(1),np.zeros(1))[0,:8]
                mu=tf['b'][:,:,j]@xx
                prob=p@patterns[:,j]
                pool=d[(d.CallType==c)&(d.Context==ctx)]
                cell=pool[pool.Distance==dist]
                support='no stimulus at distance' if not len(cell) else ('no observed response' if not cell[flags[j]].sum() else 'observed response')
                estimable=bool(d[d.CallType==c][flags[j]].sum())
                q=interval(60*expit(mu)) if estimable else [np.nan]*3
                latency.append([ctx,dist,size,c,b,len(cell),cell[flags[j]].sum(),support,*interval(1-prob),*q, np.median(60*expit(alt['b'][:,:,j]@xx)) if estimable else np.nan])
                if ctx=='commuting' and dist==100 and estimable:
                    for t in np.arange(.5,60,.5):
                        survival=1-prob*ndtr((logit(t/60)-mu)/tf['sigma'][:,j])
                        curves.append([c,b,t,*interval(survival)])
        if size==8:
            from itertools import combinations
            for a,b in combinations(types,2):
                diff=outcomes(ps[b])-outcomes(ps[a])
                for l,val in zip(labels,diff.T):contrast.append([ctx,dist,b,a,l,*interval(val)])
                for code,val in enumerate((ps[b]-ps[a]).T):contrast.append([ctx,dist,b,a,format(code,'03b'),*interval(val)])
    summary(probs,'context distance group_size call outcome','probabilities')
    summary(contrast,'context distance call reference outcome','contrasts')
    summary(joint,'context distance call pattern','joint')
    summary(curves,'call behavior time','survival')
    pd.DataFrame(latency,columns='context distance size call behavior observed_n observed_events status no_response_lo no_response_median no_response_hi latency_lo latency_median latency_hi sensitivity_median'.split()).to_csv(root/'latency.csv',index=False)
    # Posterior predictive replications preserve group and track membership.
    S=len(main['sg'])
    g=pd.Categorical(d.expID);tr=pd.Categorical(d.PlaybackTrack)
    offsets=main['sg'][:,None]*rng.normal(size=(S,len(g.categories)))[:,g.codes]+main['st'][:,None]*rng.normal(size=(S,len(tr.categories)))[:,tr.codes]*(d.Type.values=='call')
    simulated=[]
    for j,b in enumerate(beh):
        xx=design(d,j,np.zeros(len(d)),np.zeros(len(d)))
        eta=main['b'][:,:,j]@xx.T+offsets
        for k in range(j):
            eta+=simulated[k]*(main['b'][:,12+k,j,None]+main['b'][:,14+k,j,None]*(d.Type.values=='call'))
        simulated.append(rng.random(eta.shape)<expit(eta))
    code=sum(v*(4>>j) for j,v in enumerate(simulated))
    check=[]
    for c in types:
        mask=d.CallType.eq(c).values
        for i in range(8):
            check.append([c,format(i,'03b'),(d.loc[mask,'pattern']==format(i,'03b')).sum(),*interval((code[:,mask]==i).sum(1))])
    summary(check,'call pattern observed','joint_ppc')
    checks=[]
    for j,b in enumerate(beh):
        sub=d[d[flags[j]]==1];xx=design(sub,j,0*sub.Distance,0*sub.Distance)[:,:8]
        sim=60*expit(tf['b'][:,:,j]@xx.T+tf['sigma'][:,j,None]*rng.normal(size=(S,len(sub))))
        sim[sim<=.5]=0
        for name,fun in [('median',np.median),('mean',np.mean)]:
            checks.append([b,name,fun(sub[b+'Latency']),*interval(fun(sim,axis=1))])
    summary(checks,'behavior statistic observed','latency_ppc')
