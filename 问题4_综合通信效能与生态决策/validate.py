from integrate import *
from scipy.special import expit
def run():
    # Common grid on overlap of the two distance ranges. Connected radius ends at first failure.
    grid=np.arange(5,201,5);rows=[]; noises=[]
    ix=np.arange(0,S,4); fit={key:value[ix] for key,value in b.items()}
    for ctx,c in product(contexts,calls):
        j=calls.index(c)
        frame=pd.DataFrame(dict(Distance=grid,Npenguins=8,CallType=c,Context=ctx))
        pat=distribution(fit,frame)
        p=1-pat[:,:,0]
        util=.5*(p+((pat@patterns)*v[ix,None,:]).sum(-1))
        F=(a[ix,j,None,:]*np.exp(-np.log(2)*((grid[None,:,None]-4)/h[ix,j,None,:])**k[ix,j,None,:])*w[ix,None,:]).sum(-1)
        for tau,loss in product(taus,losses):
            q0=np.clip((F-tau+.05)/.10,0,1)
            q=np.clip(((1-loss)*F-tau+.05)/.10,0,1)
            for target in [.15,.25,.35]:
                ok=q*util>=target
                # 0 means no supported inner radius; 200 right censored.
                radius=np.cumprod(ok,axis=1).sum(axis=1)*5
                rows.append([ctx,c,tau,loss,target,*quant(radius),(radius==0).mean(),(radius==200).mean(),(np.diff(ok.astype(int),axis=1)>0).any(1).mean()])
            for distance in distances:
                col=list(grid).index(distance)
                # If only the acoustically qualified component of baseline behavior is lost.
                pn=p[:,col]*(1-(q0[:,col]-q[:,col]))
                noises.append([ctx,c,tau,loss,distance,*quant(pn),*quant(pn-p[:,col])])
    pd.DataFrame(rows,columns='context call threshold loss target lo median hi no_inner_radius right_censored reentry'.split()).to_csv(root/'cei_radius.csv',index=False)
    pd.DataFrame(noises,columns='context call threshold loss distance lo median hi delta_lo delta_median delta_hi'.split()).to_csv(root/'noise_behavior_scenario.csv',index=False)
    # Design-based complementary check at pooled empirical contexts (different estimand).
    raw=pd.read_csv(next((root.parent/'data').glob('Data02*')))
    g=raw.query("Type=='call'").set_index('expID')
    ctrl=raw.query("Type=='control'").set_index('expID').loc[g.index]
    hb=np.load(paths[1]/'bootstrap.npz')['coefficients']
    rows=[]
    for d,tau in product(distances,taus):
        rel=expit(hb[:,:,0])*np.exp(-np.log(2)*((d-4)/np.exp(hb[:,:,1]))**np.exp(hb[:,:,2]))
        R=np.clip((rel.reshape(128,3,3).mean(-1)-tau+.05)/.10,0,1)
        scores=[];paired=[]
        for it in range(1024):
            idx=rng.integers(len(g),size=len(g));sub=g.iloc[idx]
            p=sub.groupby('CallType')[['ResponseYesNo','HeadsUpYesNo','VocalYesNo','ApproachYesNo']].mean().loc[calls].values
            scores.append(R[it%128]*(p[:,0]+p[:,1:].mean(1))/2)
            paired.append((sub.ResponseYesNo.values-ctrl.iloc[idx].ResponseYesNo.values).mean())
        sc=np.array(scores);win=ranks(sc)
        for j,c in enumerate(calls):rows.append([d,tau,c,*quant(sc[:,j]),win[j],*quant(paired)])
    pd.DataFrame(rows,columns='distance threshold call lo median hi Pr_best paired_lo paired_mid paired_hi'.split()).to_csv(root/'bootstrap_check.csv',index=False)
    # Verify reconstructed upstream margins, predictive checks and Monte Carlo precision.
    obs=pd.read_csv(paths[1]/'propagation_cells.csv').pivot(index=['call','dimension'],columns='distance_m',values='mean')
    oo=np.stack([obs.loc[(c,m)].values for c in ['Flat','Modulated','Two-voice'] for m in ['spectrogram','amplitude spectrum','envelope']])
    ll,uu=np.quantile(z['rep'],[.025,.975],axis=0)
    pp=pd.read_csv(paths[2]/'joint_ppc.csv')
    print('PPC cells covered:',((ll<=oo)&(oo<=uu)).sum(),((pp.lo<=pp.observed)&(pp.observed<=pp.hi)).sum())
    tq=pd.read_csv(paths[2]/'probabilities.csv').query("call!='control'")
    be=pd.read_csv(root/'behavior.csv').query("outcome=='any'").merge(tq.query("outcome=='Any'"),left_on=['call','distance','context','size'],right_on=['call','distance','context','group_size'])
    print('max Q3 reconstruction median difference',abs(be.median_x-be.median_y).max())
    mc=pd.read_csv(root/'mc_check.csv').pivot(index=['distance','context','size','threshold'],columns='half',values=calls)
    print('max split-half rank discrepancy',max((mc[c][0]-mc[c][1]).abs().max() for c in calls))
if __name__=='__main__':run()
