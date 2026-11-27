from model import *
from cmdstanpy import CmdStanModel
from sklearn.model_selection import GroupKFold
import tempfile
diags=[];cv=[]
priors=np.array([2,1.6,.8,.8,1,1,.55,.55,.55,.55,.35,.35,1,1,.5,.5])
def fit_response(tag,train,mode):
    g=pd.Categorical(train.expID);track=pd.Categorical(train.PlaybackTrack)
    h,v=train[flags[0]],train[flags[1]]
    sd=priors.copy()
    if mode=='simple':sd[8:12]=.0001;sd[14:]=.0001
    if mode=='tight':sd[1:]*=.65
    data=dict(natural=train.Type.eq("call").astype(float),N=len(train),P=len(sd),G=len(g.categories),K=len(track.categories),X=[design(train,j,h,v) for j in range(3)],y=train[flags].values.T,g=g.codes+1,tr=track.codes+1,prior_sd=sd)
    # Scale predictor columns, use standard-normal coefficient geometry.
    data['X']=np.array(data['X'])*sd
    data['prior_sd']=np.ones(len(sd))
    fit=sample('response',tag,data)
    fit['b']=fit['b']*sd[None,:,None]
    return fit
def sample(model,tag,data):
    with tempfile.TemporaryDirectory() as tmp:
        f=CmdStanModel(stan_file=str(root/(model+'.stan'))).sample(data=data,chains=4,parallel_chains=4,inits=0,seed=701,iter_warmup=800,iter_sampling=1300,adapt_delta=.97,show_progress=False,output_dir=tmp)
        s=f.summary();diags.append([tag,s.R_hat.max(),s.ESS_bulk.min(),s.ESS_tail.min(),f.method_variables()['divergent__'].sum(),(f.method_variables()['treedepth__']>=10).sum()])
        return {k:f.stan_variable(k) for k in (['b','sg','st'] if model=='response' else ['b','sigma'])}
def save(tag,f):
    np.savez_compressed(root/(tag+'.npz'),**f)
def times(train,alt=False):
    records=[];jj=[];tt=[]
    for j,b in enumerate(beh):
        mask=train[b+'Latency'].notna() if alt else train[b+'YesNo'].eq(1)
        t=train.loc[mask]
        records.extend(design(t,j,0*t.Distance,0*t.Distance)[:,:8]);jj.extend([j+1]*len(t));tt.extend(t[b+'Latency'])
    return dict(N=len(tt),P=8,X=records,time=tt,j=jj)
if __name__=='__main__':
    for mode in ['main','simple','tight']:
        save(mode,fit_response(mode,d,mode))
    save('latency',sample('time','latency',times(d)))
    save('latency_alt',sample('time','latency_alt',times(d,True)))
    for fold,(tr,te) in enumerate(GroupKFold(4,shuffle=True,random_state=26).split(d,groups=d.expID)):
        train=d.iloc[tr];test=d.iloc[te]
        for mode in ['main','simple']:
            f=fit_response(f'{mode}_{fold}',train,mode)
            pred=distribution({k:v[::5] for k,v in f.items()},test).mean(0)
            idx=test[flags].values@np.array([4,2,1]);actual=test.ResponseYesNo
            cv.extend(zip([fold]*len(te),[mode]*len(te),test.expID,test.index,-np.log(pred[np.arange(len(te)),idx]),((1-pred[:,0])-actual)**2))
        tf=sample('time',f'time_{fold}',times(train))
        for j,b in enumerate(beh):
            sub=test[test[b+'YesNo']==1];xx=design(sub,j,sub.Distance*0,sub.Distance*0)[:,:8]
            med=np.median(60*expit(tf['b'][:,:,j]@xx.T),axis=0)
            tab=pd.DataFrame(dict(fold=fold,behavior=b,observed=sub[b+'Latency'],median=med))
            tab.to_csv(root/'time_cv.csv',mode='w' if fold==j==0 else 'a',index=False,header=fold==j==0)
    pd.DataFrame(cv,columns='fold model expID row logloss brier_any'.split()).to_csv(root/'cv.csv',index=False)
    pd.DataFrame(diags,columns='fit Rhat bulkESS tailESS divergences depth_limit'.split()).to_csv(root/'diagnostics.csv',index=False)
