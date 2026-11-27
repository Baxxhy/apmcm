from features import *
from scipy.special import logit,expit
from scipy.optimize import least_squares
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
dist=np.array([4,8,16,32,64,128,256])
rng=np.random.default_rng(26)
obs=np.stack([wide.loc[c].values.T for c in types]).reshape(9,7)
cv=pd.read_csv(root/'held_distance.csv')
cv['error']=cv['median']-cv.observed
cv['covered']=(cv.observed>=cv.lo)&(cv.observed<=cv.hi)
score=cv.groupby('model').agg(rmse=('error',lambda x:np.sqrt(np.mean(x*x))),mae=('error',lambda x:abs(x).mean()),coverage=('covered','mean'))
score.to_csv(root/'scores.csv')
name=score.rmse.idxmin()
fit=np.load(root/(name+'.npz'))
a,h,s=[fit[k].reshape(-1,3,3) for k in ['a','h','s']]
def quant(x):return np.quantile(x,[.025,.5,.975])
def threshold(w,target):
    lo=np.zeros(a.shape[:2])+4;hi=lo+4096
    for _ in range(28):
        mid=(lo+hi)/2
        value=((w*a)*np.exp(-np.log(2)*((mid[:,:,None]-4)/h)**s)).sum(2)
        lo=np.where(value>target,mid,lo);hi=np.where(value>target,hi,mid)
    return (lo+hi)/2
equal=np.ones(3)/3
schemes={'equal':equal,'critic':weights(wide).values,'spectrum emphasis':[.45,.45,.1],'envelope emphasis':[.15,.15,.7],'uncertain':rng.dirichlet([2,2,2],len(a))[:,None,:]}
ranges=[];params=[]
for scheme,w in {**schemes,**dict(zip(dims,np.eye(3)))}.items():
    for level in [.5,.6,.7,'half']:
        target=(a*w).sum(2)/2 if level=='half' else level
        r=threshold(w,target)
        for j,c in enumerate(types):
            v=r[:,j]
            ranges.append([scheme,level,c,*quant(v),(v<=4.0001).mean(),(v>256).mean(),(v==r.max(1)).mean()])
for j,c in enumerate(types):
    for k,m in enumerate(dims):
        for par,v in [('baseline',a),('half_scale_m',h),('shape',s)]:
            params.append([c,m,par,*quant(v[:,j,k])])
pd.DataFrame(params,columns='call dimension parameter lo median hi'.split()).to_csv(root/'parameters.csv',index=False)
ranges=pd.DataFrame(ranges,columns='weights threshold call lo median hi below_4 above_256 longest_including_ties'.split())
ranges.to_csv(root/'ranges.csv',index=False)
# Wild cluster bootstrap: shared sign across all nine residuals at a held distance.
def curve(p):
    return expit(p[0])*np.exp(-np.log(2)*((dist-4)/np.exp(p[1]))**np.exp(p[2]))
def refit(v,start):
    def res(p):
        prior=(p-[1.5,np.log(128),0])/[1.5,1,.65]
        return np.r_[(logit(curve(p).clip(1e-10,1-1e-10))-logit(v))/.35,prior]
    if name=='exponential':
        return np.r_[least_squares(lambda x:res(np.r_[x,0]),start[:2],bounds=([-4,2],[6,8])).x,0.]
    return least_squares(res,start,bounds=([-4,2,-1.8],[6,8,1.8])).x
base=np.array([refit(row,[1.5,np.log(128),0]) for row in obs])
center=logit(np.array([curve(p) for p in base]));resid=logit(obs)-center
from itertools import product
boot=[]
for signs in product([-1,1],repeat=7):
    sim=expit(center+resid*np.array(signs))
    boot.append([refit(v,p) for v,p in zip(sim,base)])
boot=np.asarray(boot)
np.savez_compressed(root/'bootstrap.npz',coefficients=boot)
rows=[]
for j in range(9):
    for k,val in enumerate([expit(boot[:,j,0]),np.exp(boot[:,j,1]),np.exp(boot[:,j,2])]):
        rows.append([types[j//3],dims[j%3],['baseline','half_scale_m','shape'][k],*quant(val)])
pd.DataFrame(rows,columns='call dimension parameter lo median hi'.split()).to_csv(root/'bootstrap.csv',index=False)
with PdfPages(root/'figures.pdf') as pdf:
    def finish(fig):
        fig.tight_layout();pdf.savefig(fig);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    grid=np.linspace(4,256,180)
    for j,ax in enumerate(axes):
        for k,m in enumerate(dims):
            lines=a[:,j,k,None]*np.exp(-np.log(2)*((grid-4)/h[:,j,k,None])**s[:,j,k,None])
            l,med,u=np.quantile(lines,[.025,.5,.975],axis=0)
            line,=ax.plot(grid,med,label=m);ax.fill_between(grid,l,u,color=line.get_color(),alpha=.12)
            ax.scatter(dist,obs[j*3+k],s=12,color=line.get_color())
        ax.set(title=types[j],xlabel='Distance (m)',ylim=(0,1))
    axes[0].set_ylabel('Correlation with 1 m reference');axes[-1].legend(fontsize=8);finish(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,4))
    for j,ax in enumerate(axes):
        ax.boxplot(h[:,j,:],tick_labels=['TF','Spec','Env']);ax.set(title=types[j],ylabel='Half-decay scale (m)')
    finish(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for j,ax in enumerate(axes):
        ax.scatter(dist,obs[j*3:j*3+3].mean(0),label='Observed')
        for candidate in score.index:
            mu=np.load(root/(candidate+'.npz'))['mu']
            ax.plot(dist,np.median(mu[:,3*j:3*j+3].mean(1),0),label=candidate)
        ax.set(title=types[j],xlabel='Distance (m)',ylabel='Equal-weight fidelity')
    axes[-1].legend();finish(fig)
    fig,ax=plt.subplots()
    for k,level in enumerate([.5,.6,.7,'half']):
        group=ranges[(ranges.weights=='equal')&(ranges.threshold==level)]
        ax.errorbar(np.arange(3)+.09*k,group['median'],yerr=[group['median']-group.lo,group.hi-group['median']],fmt='o',label=str(level))
    ax.set(xticks=np.arange(3)+.14,xticklabels=types,ylabel='Crossing distance (m)');ax.legend();finish(fig)
    fig,ax=plt.subplots();im=ax.imshow(obs.reshape(3,3,7).mean(1),aspect='auto',vmin=0,vmax=1);ax.set(yticks=range(3),yticklabels=types,xticks=range(7),xticklabels=dist,xlabel='Distance (m)');fig.colorbar(im,label='Equal-weight fidelity');finish(fig)
    fig,ax=plt.subplots(figsize=(9,4));ax.boxplot(np.exp(boot[:,:,1]),tick_labels=[c+' '+m for c in types for m in ['TF','Spec','Env']]);ax.tick_params(axis='x',rotation=28);ax.set_ylabel('Distance-block bootstrap half-scale (m)');finish(fig)
    fig,ax=plt.subplots();l,md,u=np.quantile(fit['rep'],[.025,.5,.975],axis=0).reshape(3,-1);ax.errorbar(obs.flatten(),md,yerr=[md-l,u-md],fmt='.',alpha=.5);ax.plot([0,1],[0,1],'k--');ax.set(xlabel='Observed cell correlation',ylabel='Posterior predictive median and 95% interval');finish(fig)
print(name,score,ranges[ranges.weights=='equal'].round(2).to_string(index=False))
