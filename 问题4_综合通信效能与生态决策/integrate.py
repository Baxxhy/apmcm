from inspect_inputs import root,paths
import sys
sys.path.insert(0,str(paths[2]))
from model import distribution,design,patterns,contexts
from scipy.special import expit
from itertools import product
import numpy as np
import pandas as pd
rng=np.random.default_rng(4426)
S=4000
calls=['flat','mod','tv']
distances=[50,100,150]
sizes=[2,8,20]
taus=[.5,.6,.7]
losses=[0,.05,.10,.20]
aidx=rng.choice(4400,S,replace=False)
bidx=rng.choice(5200,S,replace=False)
z=np.load(paths[1]/'weibull.npz')
a,h,k=[z[x][aidx].reshape(S,3,3) for x in ['a','h','s']]
b={key:v[bidx] for key,v in np.load(paths[2]/'main.npz').items()}
w=rng.dirichlet([4,4,4],S)
v=rng.dirichlet([4,4,4],S)
def acoustic(distance):
    return a*np.exp(-np.log(2)*((distance-4)/h)**k)
def quant(x):return np.quantile(x,[.025,.5,.975],axis=0).T
def outcome(c,ctx,d,n,fit=b):
    row=pd.DataFrame(dict(CallType=[c],Context=[ctx],Distance=[d],Npenguins=[n]))
    return distribution(fit,row)[:,0,:]
def ranks(score):
    ties=np.isclose(score,score.max(1)[:,None],atol=1e-12,rtol=0)
    return (ties/ties.sum(1)[:,None]).mean(0)
def frontier(objectives):
    o=np.stack(objectives,-1)
    dominates=(o[:,:,None]>=o[:,None,:]).all(-1)&(o[:,:,None]>o[:,None,:]).any(-1)
    return (~dominates.any(1)).mean(0)
def evaluate():
    rows=[];rad=[];count=[];beh=[];dc=[];validation=[];samples=[];keys=[]
    specs={'equal':(np.ones((S,3))/3,np.ones((S,3))/3),'uncertain':(w,v),
           'envelope':(np.tile([.15,.15,.7],(S,1)),v),'vigilance':(w,np.tile([.7,.15,.15],(S,1))),
           'recruitment':(w,np.tile([.15,.15,.7],(S,1)))}
    for tau,loss in product(taus,losses):
        l=np.full((S,3),4.);u=np.full_like(l,4100.)
        for _ in range(29):
            mid=(l+u)/2
            F=(a*np.exp(-np.log(2)*((mid[:,:,None]-4)/h)**k)*w[:,None,:]).sum(2)
            above=(1-loss)*F>tau;l=np.where(above,mid,l);u=np.where(above,u,mid)
        R=(l+u)/2
        for j,c in enumerate(calls):rad.append([c,tau,loss,*quant(R[:,j]),(R[:,j]<4.001).mean(),(R[:,j]>256).mean()])
    for d,ctx,n in product(distances,contexts,sizes):
        pat=np.stack([outcome(c,ctx,d,n) for c in calls],1)
        p=1-pat[:,:,0];marg=pat@patterns;multi=pat[:,:,patterns.sum(1)>=2].sum(2)
        ctrl=1-outcome('control',ctx,d,n)[:,0]
        for j,c in enumerate(calls):
            for label,val in zip(['any','multiple','head','vocal','approach','any_minus_control'],[p[:,j],multi[:,j],*marg[:,j].T,p[:,j]-ctrl]):
                beh.append([c,d,ctx,n,label,*quant(val)])
        for name,(weights,values) in specs.items():
            F=(acoustic(d)*weights[:,None,:]).sum(2)
            # Utility: half for any group event, half for coverage of valued behaviors.
            utility=.5*p+.5*(marg*values[:,None,:]).sum(2)
            for tau,loss in product(taus,losses if name in ['equal','uncertain'] else [0]):
                f=(1-loss)*F
                # Uniform decision tolerance +/-0.05; sensitivity to a hard gate is reported separately.
                rel=np.clip((f-tau+.05)/.10,0,1)
                score=rel*utility
                low=np.maximum(0,rel+p-1);high=np.minimum(rel,p)
                assert np.all(low<=rel*p+1e-12) and np.all(rel*p<=high+1e-12)
                win=ranks(score);hard=ranks((f>=tau)*utility)
                pareto=frontier([f,p,multi]);ties=(score.max(1)==0).mean()
                for j,c in enumerate(calls):
                    rows.append([c,d,ctx,n,name,tau,loss,*quant(score[:,j]),score[:,j].mean(),(f[:,j]>=tau).mean(),rel[:,j].mean(),win[j],hard[j],pareto[j],ties,low[:,j].mean(),(rel[:,j]*p[:,j]).mean(),high[:,j].mean()])
                    if name=='uncertain' and n==8:
                        for frac in [.25,.5,1]:
                            # conditional on an active group: one responding bird + fraction of remaining group.
                            count.append([c,d,ctx,n,tau,loss,frac,*quant(rel[:,j]*p[:,j]*(1+(n-1)*frac))])
                if name=='uncertain' and n==8:
                    keys.append([d,ctx,n,tau,loss]);samples.append(score.astype('float32'))
                if name=='uncertain' and loss==0:
                    for half,idx in enumerate(np.array_split(np.arange(S),2)):
                        validation.append([d,ctx,n,tau,half,*ranks(score[idx])])
    cols='call distance context size scheme threshold loss lo median hi score_mean Pr_trend_pass tolerance_pass_mean Pr_best Pr_best_hard Pr_pareto Pr_all_zero joint_lower_mean joint_product_mean joint_upper_mean'.split()
    pd.DataFrame(rows,columns=cols).to_csv(root/'decision.csv',index=False)
    pd.DataFrame(rad,columns='call threshold loss lo median hi left4 beyond256'.split()).to_csv(root/'acoustic_radius.csv',index=False)
    pd.DataFrame(count,columns='call distance context size threshold loss fraction_other lo median hi'.split()).to_csv(root/'effective_responders.csv',index=False)
    pd.DataFrame(beh,columns='call distance context size outcome lo median hi'.split()).to_csv(root/'behavior.csv',index=False)
    pd.DataFrame(validation,columns='distance context size threshold half flat mod tv'.split()).to_csv(root/'mc_check.csv',index=False)
    pd.DataFrame(keys,columns='distance context size threshold loss'.split()).to_csv(root/'draw_keys.csv',index=False)
    np.savez_compressed(root/'decision_draws.npz',score=np.array(samples),acoustic_indices=aidx,behavior_indices=bidx,acoustic_weights=w,behavior_weights=v)
if __name__=='__main__':evaluate()
