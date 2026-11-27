from analysis import *
from cmdstanpy import CmdStanModel
from scipy.special import softmax
import tempfile
rng=np.random.default_rng(26)
model=CmdStanModel(stan_file='calls.stan')
def sample(tr,te,full=False):
    scale=StandardScaler().fit(X[tr])
    with tempfile.TemporaryDirectory() as out:
        fit=model.sample(data=dict(N=len(tr),P=X.shape[1],X=scale.transform(X[tr]),y=y[tr]+1),chains=4,parallel_chains=4,iter_warmup=400,iter_sampling=600,seed=26+int(tr[0]),show_progress=False,output_dir=out)
        summary=fit.summary()
        diag=summary.loc[summary.index!='lp__']
        diagnostics=[diag.R_hat.max(),diag.ESS_bulk.min(),diag.ESS_tail.min(),fit.method_variables()['divergent__'].sum()]
        b=fit.stan_variable('b');a=fit.stan_variable('a')
        logits=scale.transform(X[te])@b+a[:,None,:]
        p=softmax(np.concatenate([np.zeros((*logits.shape[:2],1)),logits],axis=2),axis=2)
        if full:
            summary.to_csv('stan_summary.csv')
            rows=[]
            for j,f in enumerate(features):
                for k,c in enumerate(classes[1:]):
                    v=b[:,j,k];rows.append([f,c,v.mean(),*np.quantile(v,[.025,.975]),(v>0).mean()])
            pd.DataFrame(rows,columns=['feature','vs_flat','mean','lo95','hi95','Pr_positive']).to_csv('posterior.csv',index=False)
            rep=(rng.random(p.shape[:2])[:,:,None]>p.cumsum(2)).sum(2)
            rows=[]
            for k,c in enumerate(classes):
                count=(rep==k).sum(1);rows.append([c,(y==k).sum(),count.mean(),*np.quantile(count,[.025,.975])])
            pd.DataFrame(rows,columns=['type','observed','rep_mean','lo95','hi95']).to_csv('ppc.csv',index=False)
        return p.mean(0).argmax(1),diagnostics
rows=[];diags=[]
for label,cv in [('repeated',splits),('date',groups)]:
    truth=[];pred=[]
    for i,(tr,te) in enumerate(cv):
        pred_i,diag=sample(tr,te);diags.append([label,i,*diag]);truth.extend(y[te]);pred.extend(pred_i)
    rows.append(metrics(label+' Stan',truth,pred))
_,diag=sample(np.arange(len(y)),np.arange(len(y)),True);diags.append(['full',0,*diag])
pd.DataFrame(rows).to_csv('bayes_validation.csv',index=False)
pd.DataFrame(diags,columns=['design','fold','max_Rhat','min_bulkESS','min_tailESS','divergences']).to_csv('diagnostics.csv',index=False)
